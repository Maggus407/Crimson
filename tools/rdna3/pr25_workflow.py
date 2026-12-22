"""Guarded synthetic retrieval or final-slot continuation after the matching native restore."""

import argparse
import os
import time
from pathlib import Path

from pr25_cases import LIFE, SIM_HOST, inventory
from pr25_controls import options, plan
from pr25_guard import Guard, signals
from pr25_http import worker
from pr25_io import append, digest, key, private, read, script_identity, stream, write
from pr25_profiles import GIB, MIB, require
from pr25_retrieval import exercise
from pr25_trial import cleanup, flags_for


def obligations(limits=False):
    if limits:
        from pr25_limits import obligations as boundaries

        yield from boundaries()
        return
    for row in inventory():
        if (
            row["kind"] == "gpu"
            and row["device"] == SIM_HOST
            and row["ctx"] >= 131072
            and row["kv"] == "q8"
            and row["event"] == LIFE[0]
        ):
            yield {
                "kind": "fault",
                "id": f"fault/retrieval/{row['ctx']}",
                "native": row,
                "ctx": row["ctx"],
                "kv": "q8",
                "device": SIM_HOST,
                "dependency": row["id"],
                "mode": "nightly",
                "expect": "Own instrumented disk hit and exact tool continuation when admitted",
                "reason": "Coding follow-up and retrieval at 1, 25, 50, 75 and 99 percent and across ring wrap",
            }


def register(out, mode, *, limits=False):
    require(mode == "nightly", "Nightly required for follow-up controls")
    log = out / "selection-delta.jsonl"
    prior = {r["id"]: r for r in stream(log)} if log.exists() else {}
    for row in obligations(limits):
        if row["id"] in prior:
            require(prior[row["id"]] == row, "changed control")
        else:
            append(log, row)


def measure(g, case, path, paged, prior):
    row = case["native"]
    cache = path / "cache"
    quota = 32 if row["ctx"] > 524288 else 16 if row["ctx"] > 262144 else 8
    flags, env = flags_for(g, row, cache, paged, quota)
    p = plan(g, flags, env, path / "plan.log")
    require(not cache.exists(), "preflight touched cache")
    status = {"disk_hit": False, "evidence": "PLAN", "plan_key": key(p), "short": p["short_bytes"]}
    if not p["fits"] or p["disk_cache"]["mode"] != "stream" or not prior:
        return dict(
            status, status="BLOCKED_HW", reason=p.get("error", "native restore or disk budget unavailable")
        )
    private(cache)
    cell = 12672 if row["kv"] == "q8" else 23232
    free = min(quota * GIB, 2 * (row["ctx"] * cell + 400 * MIB)) + 2 * GIB
    if case["id"].startswith("fault/limit/"):
        from pr25_limits import exercise as run_case

        reason = "exact final-slot restore after full and overflowing prompt refusals"
    else:
        run_case = exercise
        reason = "exact synthetic retrieval and tool restore"
    with worker(g, path, flags, env, free=free) as c:
        result = run_case(c, case, p, cache, path)
    cleanup(cache)
    require(not list(cache.glob("*.part")), "unfinished export")
    return dict(
        status,
        status="PASS",
        disk_hit=True,
        evidence="HTTP",
        reason=reason,
        details=result,
    )


def run(a):
    parent = read(a.parent / "session.json")
    require(
        parent["mode"] == a.mode == "nightly"
        and parent["physical"] == SIM_HOST
        and parent["build"] == digest(a.server),
        "different campaign",
    )
    known = {r["id"]: r for r in stream(a.parent / "results.jsonl")}
    jobs = list(obligations(a.limits))
    if (a.out / "selection-delta.jsonl").exists():
        existing = list(stream(a.out / "selection-delta.jsonl"))
        require(existing == jobs[: len(existing)], "different follow-up campaign")
    if a.ctx:
        require(set(a.ctx) <= {v["ctx"] for v in jobs}, "unknown context")
        jobs = [v for v in jobs if v["ctx"] in a.ctx]
    with Guard(
        out=a.out,
        lock=a.lock,
        device=a.drm,
        index=a.index,
        enabled=a.allow_gpu,
        server=a.server,
        model=a.model,
    ) as g:
        require(parent["device"] == g.name and parent["pci"] == g.pci, "physical device changed")
        register(g.out, a.mode, limits=a.limits)
        log = g.out / "results.jsonl"
        done = {r["id"]: r for r in stream(log)} if log.exists() else {}
        for case in jobs:
            g.stop_check()
            i = case["id"]
            if done.get(i, {}).get("status") == "PASS":
                require(done[i]["run"] == key(parent), "foreign proof")
                continue
            original = known.get(case["dependency"])
            require(
                original
                and original["run"] == key(parent)
                and original["status"] in ("PASS", "EXPECTED_REJECT", "BLOCKED_HW"),
                "untested predecessor",
            )
            prior = (
                original["status"] == "PASS"
                and original["disk_hit"]
                and not (a.parent / original["path"] / "invalid.json").exists()
            )
            label = str(case["ctx"]) + ("-" + case["kv"] if a.limits else "")
            n = 1 + max((int(p.name.rsplit("-", 1)[1]) for p in g.out.glob(f"{label}-[0-9]*")), default=0)
            path = private(g.out / f"{label}-{n:03d}")
            meta = {
                "id": i,
                "attempt": n,
                "mode": a.mode,
                "build": parent["build"],
                "run": key(parent),
                "physical": g.physical,
                "script": script_identity(),
                "path": path.name,
            }
            write(path / "attempt.json", dict(meta, case=case, prior=prior))
            start = time.monotonic()
            print(i, "started", n, flush=True)
            try:
                result = measure(g, case, path, parent["paged"], prior)
                g.preflight()
            except BaseException as e:
                failure = dict(
                    meta,
                    status="BLOCKED_SAFETY" if g.fatal.exists() else "FAIL",
                    reason=str(e)[:500],
                    seconds=time.monotonic() - start,
                )
                write(path / "failure.json", failure)
                append(log, failure)
                raise
            record = dict(meta, **result, seconds=time.monotonic() - start)
            write(path / "result.json", record)
            append(log, record)
            print(i, record["status"], round(record["seconds"], 2), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    signals()
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--mode", required=True, choices=["nightly"])
    p.add_argument("--parent", required=True, type=Path)
    p.add_argument("--ctx", action="append", type=int)
    p.add_argument("--limits", action="store_true", help="Run the separate full-context contract checks")
    run(p.parse_args())
