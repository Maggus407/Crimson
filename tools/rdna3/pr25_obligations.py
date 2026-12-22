"""Bind the supplemental Nightly controls to one local campaign before using the GPU."""

from pr25_cases import SIM_HOST
from pr25_controls import TESTS
from pr25_edges import GROUPS
from pr25_faults import controls
from pr25_io import append, digest, key, read, stream, write
from pr25_offline import resume
from pr25_phases import matrix
from pr25_profiles import require


def obligations(out, binaries, paged):
    for group, reason in GROUPS.items():
        yield {"id": "edge/offline/" + group, "device": SIM_HOST, "reason": reason, "kind": "cpu"}
    for name, why in (
        (
            "interrupted",
            "Trust complete headers only after the private export process stops at header, partial payload and before publication. Keep the prior entry.",
        ),
        (
            "regressions",
            "Review R01 through R13 with offline Rust and Python fixtures, and keep GPU checks independent.",
        ),
    ):
        yield {
            "id": "fault/cpu/" + name,
            "kind": "cpu",
            "device": "cpu",
            "reason": why,
            "evidence": "CPU",
            "expect": "PASS",
        }
    for group, tests in TESTS.items():
        reason = (
            "tiered shutdown and six-to-one restore with live state"
            if group == "engine"
            else "Guarded physical XTX validation before disk restore"
        )
        for test in tests:
            yield {
                "id": "extra/controls/" + test,
                "build": binaries[group],
                "reason": reason,
                "evidence": "GPU",
                "expect": "PASS",
            }
    for name in ("A", "B", "C-off"):
        yield {
            "id": "extra/compare/" + name,
            "evidence": "HTTP",
            "expect": "exact logits and IDs",
            "reason": "final disabled C, instrumented A and B controls",
        }
    yield {
        "id": "fault/http/refusal",
        "kind": "fault",
        "name": "refusal",
        "mode": "nightly",
        "device": SIM_HOST,
        "ctx": 16384,
        "kv": "q8",
        "reason": "Memory pressure at select and upload admission",
        "evidence": "HTTP",
        "expect": "two 503s at each check, unloaded and healthy with load_refused",
    }
    yield from controls(paged)
    phases = matrix("nightly", SIM_HOST, "all", out / "schedule.json")
    for row in phases:
        if row["id"].startswith("extra/"):
            yield row
    yield next(r for r in matrix("nightly", SIM_HOST, "verify-return") if r["id"] == "extra/after/faults/A4")


def register(out, mode, directory, server, paged):
    require(mode == "nightly" and directory is not None, "Nightly controls require --bin-dir")
    resume(out, mode, not read(out / "run.json")["dedupe"])
    bins = {k: digest(directory / k) for k in TESTS}
    rows = list(obligations(out, bins, paged))
    config = {
        "mode": mode,
        "profiles": bins,
        "candidate": digest(server),
        "paged": paged,
        "controls": key(rows),
    }
    bound = out / "controls.json"
    if bound.exists():
        require(read(bound) == config, "different controls or candidate")
    log = out / "selection-delta.jsonl"
    prior = {r["id"]: r for r in stream(log)}
    require(len({r["id"] for r in rows}) == len(rows), "duplicate control")
    for r in rows:
        require(prior.get(r["id"], r) == r, "changed obligation " + r["id"])
    for r in rows:
        if r["id"] not in prior:
            append(log, r)
    if not bound.exists():
        write(bound, config)
    return {"mode": mode, "registered": len(rows), "server": config["candidate"]}


def verify(out, mode, server, table, extras):
    path = out / "controls.json"
    if mode != "nightly":
        return True
    if not path.exists():
        return False
    config = read(path)
    rows = list(obligations(out, config["profiles"], config["paged"]))
    require(
        config["mode"] == mode and config["candidate"] == digest(server) and config["controls"] == key(rows),
        "changed campaign",
    )
    require(all(r["id"] in extras and table[r["id"]] == r for r in rows), "missing control")
    return True
