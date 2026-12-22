"""Predeclared short HTTP cases under the campaign's exclusive GPU lock."""

import argparse
import os
import time
from pathlib import Path

from pr25_cases import LIFE, SIM_HOST, inventory
from pr25_controls import options, plan
from pr25_endings import exercise as ending
from pr25_fault_http import (
    branches,
    corrupt,
    files,
    latest,
    public_private,
    sampled,
    window,
)
from pr25_guard import Guard, signals
from pr25_http import worker
from pr25_io import append, digest, key, private, read, script_identity, stream, write
from pr25_layout import loaded
from pr25_profiles import GIB, require
from pr25_switch import transitions
from pr25_trial import cleanup, flags_for, verify_memory

CHECKS = {
    "window4": (16384, "R03 exact continuation after accepted W4", lambda c, d: window(c, d, 4)),
    "window12": (16384, "R03 exact continuation after automatic W12", lambda c, d: window(c, d, 12)),
    "privacy": (16384, "R10 private requests neither read nor persist state", public_private),
    "corruption": (16384, "R04 damaged final checksum with an unrelated active session", corrupt),
    "sampling": (16384, "Seeded continuation with stop strings and a fresh sampler", sampled),
    "branches": (16384, "R09 edited last question under the same template", branches),
    "pressure": (16384, "R01/R11/R12/R13 admission, refusal, switch and return", transitions),
    "quota": (32768, "R05 live, recently parked and old conversations under a one-file quota", latest),
}


ENDINGS = {
    "stop": (16384, "Actual multi-token stop after seeded sampling", lambda c, d: ending(c, d, True)),
    "eos": (16384, "Natural end of generation before the output limit", lambda c, d: ending(c, d, False)),
}


def controls(paged, *, endings=False):
    native = {
        r["ctx"]: r
        for r in inventory()
        if r["kind"] == "gpu" and r["kv"] == "q8" and r["device"] == SIM_HOST and r["event"] == LIFE[0]
    }
    checks = CHECKS | ENDINGS if endings else CHECKS
    for name, (ctx, reason, _) in checks.items():
        row = dict(native[ctx], spec="default") if name == "window12" else native[ctx]
        yield {
            "id": "fault/http/" + name,
            "kind": "fault",
            "name": name,
            "reason": reason,
            "native": row,
            "paged": paged,
            "device": SIM_HOST,
            "ctx": ctx,
            "kv": row["kv"],
            "expect": "PASS",
            "evidence": "HTTP",
            "dependency": row["id"],
        }


def register(out, paged, *, endings=False):
    p = out / "selection-delta.jsonl"
    log = {v["id"]: v for v in stream(p)} if p.exists() else {}
    for case in controls(paged, endings=endings):
        i = case["id"]
        if i not in log:
            append(p, case)
        else:
            require(log[i] == case, "changed fault control")


def exercise(g, row, folder):
    cache = private(folder / "cache")
    name = row["name"]
    native = row["native"]
    if name == "pressure":
        result = transitions(g, row, folder, cache)
    else:
        quota = 1 if name == "quota" else 8
        args, env = flags_for(g, native, cache, row["paged"], quota)
        if name == "quota":
            args[args.index("--park-budget") + 1] = "2"
        pre = plan(g, args, env, folder / "plan.log")
        if not pre["fits"] or pre["disk_cache"]["mode"] != "stream":
            return "BLOCKED_HW", {"reason": "insufficient capacity", "short": pre["short_bytes"]}
        with worker(g, folder, args, env, free=4 * GIB) as c:
            layout = loaded(native, c.get_meta("loaded"), pre)
            write(folder / "layout.json", layout)
            result = (CHECKS | ENDINGS)[name][2](c, cache)
        result["peak"] = verify_memory(folder)
    result["retired"] = files(cache)
    cleanup(cache)
    require(not files(cache), "unretired state")
    return "PASS", result


def run(a):
    parent = read(a.parent / "session.json")
    require(
        a.mode == parent["mode"] == "nightly"
        and parent["physical"] == SIM_HOST
        and digest(a.server) == parent["build"],
        "wrong parent",
    )
    require(a.simulate_gpu or "pressure" not in a.test, "profile switch requires simulation opt-in")
    endings = any(name in ENDINGS for name in a.test)
    table = {r["name"]: r for r in controls(parent["paged"], endings=endings)}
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
        register(g.out, parent["paged"], endings=endings)
        prior = {r["id"]: r for r in stream(a.parent / "results.jsonl")}
        for name in a.test:
            g.stop_check()
            row = table[name]
            previous = prior.get(row["dependency"])
            require(
                previous
                and previous["status"] == "PASS"
                and previous["run"] == key(parent)
                and previous["disk_hit"]
                and not (a.parent / previous["path"] / "invalid.json").exists(),
                "missing native predecessor",
            )
            index = 1 + len(list(g.out.glob(name + "-[0-9]*")))
            folder = private(g.out / f"{name}-{index:03d}")
            meta = {
                "id": row["id"],
                "mode": a.mode,
                "physical": SIM_HOST,
                "build": parent["build"],
                "run": key(parent),
                "script": script_identity(),
                "attempt": index,
                "path": folder.name,
            }
            write(folder / "attempt.json", dict(meta, case=row))
            start = time.monotonic()
            print(row["id"], index, flush=True)
            try:
                status, details = exercise(g, row, folder)
                g.preflight()
            except BaseException as e:
                fail = dict(
                    meta,
                    status="BLOCKED_SAFETY" if g.fatal.exists() else "FAIL",
                    reason=str(e)[:500],
                    seconds=time.monotonic() - start,
                )
                write(folder / "failure.json", fail)
                append(g.out / "results.jsonl", fail)
                raise
            record = dict(
                meta, status=status, seconds=time.monotonic() - start, evidence="HTTP", details=details
            )
            write(folder / "result.json", record)
            append(g.out / "results.jsonl", record)
            print(row["id"], status, round(record["seconds"], 2), flush=True)


def main():
    os.umask(0o077)
    signals()
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--mode", required=True, choices=["nightly"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--parent", required=True, type=Path)
    p.add_argument("--simulate-gpu", action="store_true")
    p.add_argument("--test", choices=list(CHECKS | ENDINGS), action="append", required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
