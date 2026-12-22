"""Execute matched offline plans, then replay representative rows through the CLI."""

import json
import os
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

from pr25_budget import check_pair
from pr25_cases import PAIRS, inventory, selected
from pr25_io import append, digest, encode, key, private, publish, read, stream, write
from pr25_profiles import (
    GENERIC,
    PROFILES,
    arguments,
    check_catalog,
    fixture,
    physical,
    require,
)


def choose(mode, disable=False):
    require(mode in ("quick", "standard", "nightly", "exhaustive"), "explicit mode required")
    return mode in ("standard", "nightly") and not disable


def manifest(out, mode, no_dedupe=False):
    rows = list(inventory())
    check_catalog(rows)
    out = private(out)
    require(not (out / "run.json").exists(), "use resume for an existing campaign")
    chosen = [r for r in rows if selected(r, mode)]
    publish(out / "expected.jsonl", "".join(encode(r) for r in rows))
    publish(out / "selected.jsonl", "".join(encode(r) for r in chosen))
    publish(
        out / "selection.jsonl",
        "".join(
            encode(
                {
                    "id": r["id"],
                    "decision": "SELECTED" if selected(r, mode) else "OUT_OF_MODE",
                    "physical": physical(r),
                    "profile": r["device"],
                }
            )
            for r in rows
        ),
    )
    publish(out / "selection-delta.jsonl", "")
    write(out / "profiles.json", PROFILES)
    cfg = {
        "schema": 3,
        "mode": mode,
        "dedupe": choose(mode, no_dedupe),
        "selection": dict(Counter(r["kind"] for r in chosen)),
        "identity": {
            n: digest(out / n)
            for n in ("expected.jsonl", "selected.jsonl", "selection.jsonl", "profiles.json")
        },
    }
    write(out / "run.json", cfg)
    return cfg


def resume(out, mode, no_dedupe=False):
    cfg = read(out / "run.json")
    require((mode, choose(mode, no_dedupe)) == (cfg["mode"], cfg["dedupe"]), "mode changed")
    require(cfg["schema"] == 3 and read(out / "profiles.json") == PROFILES, "changed profiles")
    for n, h in cfg["identity"].items():
        require(digest(out / n) == h, "changed inventory")
    return cfg


def clean_env(generic=False):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            ("KV_", "PF_", "AMD_ENGINE_", "CRIMSON_", "AMD_H20", "RADV_", "MESA_", "override_vram_size")
        )
    }
    env.update(VK_ICD_FILENAMES="/dev/null", VK_DRIVER_FILES="/dev/null", RAYON_NUM_THREADS="2")
    if os.getenv("AMD_ENGINE_MODEL"):
        env["AMD_ENGINE_MODEL"] = os.environ["AMD_ENGINE_MODEL"]
    if generic:
        env.update(GENERIC)
    return env


def request(row):
    return {"id": row["id"], "args": arguments(row), "snapshot": fixture(row)}


def batch(planner, out, stem, requests, *, generic=False, pageable=False):
    inp, dest = out / (stem + ".input.jsonl"), out / (stem + ".jsonl")
    publish(inp, "".join(encode(r) for r in requests))
    started = time.monotonic()
    work = out / (stem + ".partial")
    with inp.open("rb") as src, work.open("xb") as f, (out / (stem + ".stderr")).open("xb") as err:
        env = clean_env(generic)
        if pageable:
            env["CRIMSON_VALIDATION_PAGED_PLE"] = "1"
        subprocess.run([planner], stdin=src, stdout=f, stderr=err, env=env, check=True)
        f.flush()
        os.fsync(f.fileno())
    work.rename(dest)
    return {"seconds": time.monotonic() - started, "input": digest(inp), "output": digest(dest)}


def cli_pair(server, out, row, req, evidence):
    snap = out / "cli-input.json"
    write(snap, req["snapshot"], replace=True)
    cache = out / "must-not-be-created"
    env = clean_env(row["kind"] == "sim")
    for arm in ("off", "on"):
        flags = [] if arm == "off" else ["--disk-cache", str(cache), "--disk-cache-gib", "40"]
        cmd = [str(server), "--print-plan", "--heap-snapshot", str(snap), *req["args"], *flags]
        p = subprocess.run(cmd, capture_output=True, env=env, text=True, timeout=90, check=False)
        expected = evidence[arm]
        got = json.loads(p.stdout)
        require(
            p.returncode == (0 if expected["fits"] else 2) and got == expected,
            f"CLI mismatch {req['id']} {arm} exit={p.returncode} {p.stderr[-300:]}",
        )
        require(not cache.exists(), "print-plan touched cache")
        append(
            out / "cli-checks.jsonl",
            {"id": req["id"], "arm": arm, "exit": p.returncode, "plan_key": key(got)},
        )


def execute(out, mode, planner, server, *, no_dedupe=False):
    """Only publish a complete offline attempt. Keep interrupted work for diagnosis."""
    cfg = resume(out, mode, no_dedupe)
    out = private(out)
    rows = list(stream(out / "expected.jsonl"))
    check_catalog(rows)
    chosen = {r["id"] for r in stream(out / "selected.jsonl")}
    need_all = mode in ("nightly", "exhaustive")
    groups = {
        "plan": [r for r in rows if r["kind"] == "plan" and r["id"] in chosen],
        "sim": [r for r in rows if r["kind"] == "sim" and (need_all or r["id"] in chosen)],
    }
    inputs = {
        "run": cfg,
        "planner": digest(planner),
        "server": digest(server),
        "counts": {k: len(v) for k, v in groups.items()},
        "expectations": "raw-heap-equations-v3",
    }
    committed = out / "offline"
    if committed.is_dir():
        from pr25_review import index_offline

        require(
            private(committed) == committed and read(committed / "inputs.json") == inputs,
            "offline inputs changed",
        )
        _, summary = index_offline(out, {r["id"]: r for r in rows}, chosen, mode)
        require(summary, "incomplete legacy offline attempt, preserve it and use a new manifest")
        return summary
    attempts = private(out / "offline-attempts")
    identity = attempts / "inputs.json"
    if identity.exists():
        require(read(identity) == inputs, "offline inputs changed")
    else:
        write(identity, inputs)
    work = private(Path(tempfile.mkdtemp(dir=attempts, prefix="attempt-")))
    write(work / "inputs.json", inputs)
    summary = execute_pairs(work, mode, groups, planner, server)
    require(
        digest(planner) == inputs["planner"] and digest(server) == inputs["server"], "offline build changed"
    )
    require(not committed.exists(), "another offline attempt completed")
    work.rename(committed)
    fd = os.open(out, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return summary


def execute_pairs(work, mode, groups, planner, server):
    summary = {}
    cli = []
    for kind, cases in groups.items():
        if not cases:
            continue
        requests = [request(r) for r in cases]
        meta = batch(planner, work, kind, requests, generic=kind == "sim")
        totals, seen = Counter(), set()
        with (work / (kind + ".results.jsonl")).open("x") as f:
            for r, req, result in zip(cases, requests, stream(work / (kind + ".jsonl")), strict=True):
                try:
                    status = check_pair(r, result, req["snapshot"])
                except (KeyError, ValueError, TypeError) as e:
                    raise RuntimeError(f"{r['id']}: {e}") from e
                totals[status] += 1
                f.write(
                    encode(
                        {
                            "id": r["id"],
                            "scope": "offline",
                            "status": status,
                            "refs": kind + ".jsonl",
                            "paired": True,
                        }
                    )
                )
                # One replay per target and context (both formats across the CLI),
                # plus one per simulated target. The two arms use separate processes.
                pair = (r["device"], r["ctx"]) if kind == "plan" else (r["device"],)
                fmt = (
                    "q8"
                    if r["ctx"] > 262144
                    or (list(PROFILES).index(r["device"]) + PAIRS.index((r["ctx"], "q8")) // 2) % 2 == 0
                    else "f16"
                )
                if pair not in seen and (
                    kind == "sim"
                    or mode == "quick"
                    or (r["placement"] == "auto" and r["spec"] == "2" and r["kv"] == fmt)
                ):
                    seen.add(pair)
                    cli.append((r, req, result))
        summary[kind] = dict(totals=totals, **meta)
        print(kind, len(cases), totals, round(meta["seconds"], 2), flush=True)
    start = time.monotonic()
    for r, req, result in cli:
        cli_pair(server, work, r, req, result)
    summary.update(cli_pairs=len(cli), cli_seconds=time.monotonic() - start)
    write(work / "summary.json", summary)
    return summary
