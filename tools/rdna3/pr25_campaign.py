"""Run one explicitly selected phase of a validation campaign under an exclusive lease."""

import argparse
import os
import time
from collections import Counter
from pathlib import Path

from pr25_cases import SIM_HOST
from pr25_controls import options
from pr25_guard import Guard, signals
from pr25_io import append, digest, key, private, read, script_identity, stream, write
from pr25_offline import choose
from pr25_phases import PHASES, matrix, register
from pr25_profiles import PROFILES, physical, require
from pr25_schedule import prior
from pr25_trial import flags_for, trial


def session(g, a):
    import ast
    import inspect

    import hardware
    from pr25_http import PARAMS, chat, continuation
    from pr25_profiles import GENERIC, PROFILES

    config = {
        "schema": 3,
        "name": a.out.name,
        "mode": a.mode,
        "physical": g.physical,
        "device": g.name,
        "pci": g.pci,
        "build": digest(g.server),
        "paged": a.pageable_ple,
        "reference_version": 3,
        "dedupe": choose(a.mode, a.no_dedupe),
    }
    run = g.out / "session.json"
    policy = {
        "version": 3,
        "hardware": list(hardware.SHARDS),
        "profiles": PROFILES,
        "generic": GENERIC,
        "parameters": PARAMS,
        "generation": key(
            [ast.dump(ast.parse(inspect.getsource(f))) for f in (chat, continuation, flags_for)]
        ),
    }
    inputs = g.out / "inputs.json"
    if inputs.exists():
        require(read(inputs) == policy, "profile, model or workload changed")
    else:
        write(inputs, policy)
    if run.exists():
        require(read(run) == config, "campaign or binary changed")
    else:
        write(run, config)
    return key(config)


def current(g, run):
    totals = Counter()
    completed = {}
    journal = g.out / "results.jsonl"
    logged = {}
    if journal.exists():
        for r in stream(journal):
            slot = (r["id"], r["attempt"])
            require(r["run"] == run and slot not in logged, "duplicate or foreign result")
            logged[slot] = r
    for folder in (g.out / "cases").glob("*"):
        path = folder / "attempt.json"
        if not path.exists():
            continue
        a = read(path)
        require(a["run"] == run, "foreign attempt")
        i = a["id"]
        totals[i] = max(totals[i], a["attempt"])
        result = folder / "result.json"
        if not result.exists() or (folder / "invalid.json").exists() or (folder / "failure.json").exists():
            continue
        r = read(result)
        require(all(r[k] == a[k] for k in ("run", "id", "attempt", "mode")), "wrong receipt")
        entry = logged.get((i, r["attempt"]))
        if entry is None:
            # A crash can happen between the per-case result and the final
            # comparison or ledger commit. Do not treat it as a pass.
            continue
        require(entry == r, "committed result changed")
        if i not in completed or r["attempt"] > completed[i]["attempt"]:
            completed[i] = r
    return totals, {i: r for i, r in completed.items() if r["attempt"] == totals[i]}


def predecessor(row, done):
    parent = row.get("dependency", prior(row))
    return None if done.get(parent, {}).get("status") == "PASS" else parent


def attempt(g, a, run, row, totals, done, *, force=False):
    case = row["id"]
    require(physical(row) == g.physical, "different physical device")
    require(row["kind"] != "sim" or a.simulate_gpu, "simulator must be explicitly enabled")
    previous = done.get(case, {})
    if previous:
        old = read(g.out / previous["path"] / "attempt.json")
        require(old["case"] == row, "a completed case changed")
    if not force and previous.get("status") in ("PASS", "EXPECTED_REJECT", "PLANNED_FIT"):
        return
    blocked = predecessor(row, done)
    if blocked and previous.get("status") == "BLOCKED_HW" and previous.get("blocked_by") == blocked:
        return
    crosscheck = "extra/start/A0" if row.get("calibration") == "A4" else row.get("crosscheck")
    if crosscheck:
        require(
            done.get(crosscheck, {}).get("status") == "PASS",
            "countercheck requires the original measurement",
        )
    totals[case] += 1
    attempt_id = totals[case]
    path = private(g.out / "cases" / (key(case)[:24] + f"-{attempt_id:03d}"))
    base = {
        "id": case,
        "attempt": attempt_id,
        "run": run,
        "mode": a.mode,
        "script": script_identity(),
        "physical": g.physical,
        "profile_name": row["device"],
        "path": str(path.relative_to(g.out)),
    }
    write(
        path / "attempt.json",
        dict(
            base,
            case=row,
            prior=blocked,
            expected={
                "insufficient_heap": "EXPECTED_REJECT with verified shortage and exit 2",
                "insufficient_cache": "successful cold inference, no disk reuse",
                "stream": "own disk hit, exact live parity",
                "diagnostic": "admission only",
            },
        ),
    )
    start = time.monotonic()
    try:
        r = trial(
            g,
            row,
            path,
            base,
            paged=a.pageable_ple,
            dedupe=choose(a.mode, a.no_dedupe) and not force and not row.get("independent", False),
            blocked=blocked,
            admission_only=row.get("diagnostic", False),
        )
        if crosscheck:
            require(r["status"] == "PASS", "independent control did not restore")
            compare_independent(g.out, done[crosscheck], r)
    except BaseException as e:
        status = "BLOCKED_SAFETY" if g.fatal.exists() else "FAIL"
        fail = dict(base, status=status, reason=str(e)[:500], seconds=time.monotonic() - start)
        write(path / "failure.json", fail)
        append(g.out / "results.jsonl", fail)
        raise
    append(g.out / "results.jsonl", r)
    for arm in r.get("arms", {}).values():
        append(g.out / "references.jsonl", arm)
    print(case, r["status"], round(r["seconds"], 2), r.get("proof"), flush=True)
    if not (path / "invalid.json").exists():
        done[case] = r


def compare_independent(root, first, independent):
    from pr25_evidence import Probe, parity

    require(
        first["profile"] == independent["profile"] and first["proof"] == independent["proof"],
        "independent disk comparison failed",
    )
    for k in ("live", "cold"):
        a, b = first["arms"][k], independent["arms"][k]
        require(
            b["action"] == "EXECUTED"
            and b["reason"] == "disabled"
            and parity(Probe.load(root / a["path"]), Probe.load(root / b["path"])),
            "dedupe A/B failed",
        )


def recover(g, a, name, totals, done):
    """Recalculate all invalidated receipts, never just the disputed arm."""
    for flag in sorted((g.out / "cases").glob("*/invalid.json")):
        src = read(flag.parent / "attempt.json")
        i = src["id"]
        if done.get(i, {}).get("attempt", 0) > src["attempt"]:
            continue
        done.pop(i, None)
        attempt(g, a, name, src["case"], totals, done, force=True)
        require(i in done and done[i]["status"] == "PASS", "full independent rerun did not pass")
        append(g.out / "recoveries.jsonl", {"id": i, "old": src["attempt"], "new": done[i]["attempt"]})


def forecast(g, row, a):
    from pr25_controls import plan

    path = private(g.out / "capacity" / key(row["id"])[:24])
    if (path / "receipt.json").exists():
        return
    require(physical(row) == g.physical, "different physical device")
    flags, env = flags_for(
        g,
        row,
        path / "absent",
        a.pageable_ple,
        32 if row["ctx"] > 524288 else 16 if row["ctx"] > 262144 else 8,
    )
    log = path / f"plan-{len(list(path.glob('*.log')))}.log"
    pre = plan(g, flags, env, log, generic=row["kind"] == "sim")
    require(not (path / "absent").exists(), "side effect")
    info = {
        "id": row["id"],
        "mode": a.mode,
        "physical": g.physical,
        "kind": row["kind"],
        "evidence": "PLAN",
        "plan_key": key(pre),
        "short": pre["short_bytes"],
        "expected": pre["disk_cache"]["mode"],
        "fits": pre["fits"],
        "admission": log.with_suffix(".json").name,
        "reason": pre.get("error"),
    }
    write(path / "receipt.json", info)
    append(g.out / "capacity.jsonl", info)
    print(row["id"], info["expected"], info["short"], flush=True)


def run(a):
    jobs = matrix(a.mode, a.physical, a.phase, a.schedule)
    if a.max_ctx:
        jobs = [r for r in jobs if r["ctx"] <= a.max_ctx]
    if a.simulate_gpu and a.simulate_gpu != "all":
        jobs = [r for r in jobs if r["kind"] == "sim" and r["device"] == a.simulate_gpu]
    if a.only:
        require(
            len(set(a.only)) == len(a.only) and set(a.only) <= {r["id"] for r in jobs},
            "unknown, duplicate or unselected case",
        )
        jobs = [r for r in jobs if r["id"] in a.only]
    require(jobs, "empty phase")
    require(a.allow_gpu, "explicit opt-in")
    if any(r["kind"] == "sim" for r in jobs):
        require(a.simulate_gpu, "simulation opt-in required")
    with Guard(
        out=a.out,
        lock=a.lock,
        device=a.drm,
        index=a.index,
        enabled=a.allow_gpu,
        server=a.server,
        model=a.model,
        physical=a.physical,
    ) as g:
        name = session(g, a)
        register(g.out, jobs)
        totals, done = current(g, name)
        for row in jobs:
            g.stop_check()
            if a.phase == "capacity":
                forecast(g, row, a)
                continue
            recover(g, a, name, totals, done)
            attempt(g, a, name, row, totals, done)
            recover(g, a, name, totals, done)
        g.preflight()


def main():
    os.umask(0o077)
    signals()
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--mode", choices=("quick", "standard", "nightly", "exhaustive"), required=True)
    p.add_argument("--no-dedupe", action="store_true")
    names = [d for d, v in PROFILES.items() if v["nominal_mib"] < 24576]
    p.add_argument(
        "--simulate-gpu",
        nargs="?",
        const="all",
        choices=["all", *names],
        help="Enable simulations on a physical XTX, optionally select one profile",
    )
    p.add_argument("--only", action="append", help="Run one selected ID (repeatable, preserves order)")
    p.add_argument("--pageable-ple", action="store_true")
    p.add_argument("--phase", choices=PHASES, required=True)
    p.add_argument("--schedule", type=Path)
    p.add_argument("--physical", default=SIM_HOST)
    p.add_argument("--max-ctx", type=int)
    run(p.parse_args())


if __name__ == "__main__":
    main()
