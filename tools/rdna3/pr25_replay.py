"""Re-evaluate the entire simulation schedule on captured heaps without touching a GPU."""

from collections import Counter

from pr25_budget import check_pair
from pr25_io import append, digest, key, private, read, stream, write
from pr25_offline import batch
from pr25_profiles import GIB, arguments, raw_snapshot, require
from pr25_schedule import expand, simulation, sort_key


def request(row, snap):
    flags = arguments(row)
    if row["ctx"] <= 65536:
        flags += ["--park-budget", "1"]
    return {"id": row["id"], "args": flags, "snapshot": snap}


def replay(out, mode, planner, path, paged):
    require(mode == "nightly", "observed group refinement requires Nightly")
    capture = read(path)
    snap = raw_snapshot(capture.get("snapshot", capture))
    rows = list(stream(out / "expected.jsonl"))
    sim = {r["id"]: r for r in rows if r["kind"] == "sim"}
    info = read(out / "offline/inputs.json")
    require(info["planner"] == digest(planner), "new planner")
    baseline = read(out / "schedule.json")
    log = out / "selection-delta.jsonl"
    retained = [r for r in stream(log) if r["id"] in sim]
    old = {r["id"] for r in retained}
    require({r["id"] for r in baseline["extra"]} <= old, "missing original additions")
    capture_key = key([snap, info["planner"], paged])
    work = private(out / "replay" / capture_key)
    summary = work / "complete.json"
    if summary.exists():
        record = read(summary)
        require(
            record["output"] == digest(work / "observed.jsonl")
            and record["input"] == digest(work / "observed.input.jsonl"),
            "changed replay",
        )
    else:
        stats = batch(
            planner, work, "observed", [request(r, snap) for r in sim.values()], generic=True, pageable=paged
        )
        counts = Counter()
        for v, r in zip(stream(work / "observed.jsonl"), sim.values(), strict=True):
            check_pair(r, v, snap)
            if paged:
                require(v["on"]["buffers"]["ple_mapping"] == GIB, "validation profile ignored")
            counts[v["on"]["disk_cache"]["mode"]] += 1
        write(summary, dict(stats, snapshot=snap, planner=info["planner"], paged=paged, counts=dict(counts)))
    cfg = expand(rows, stream(work / "observed.jsonl"), mode, old)
    for r in cfg["extra"]:
        r["replay"] = capture_key
        append(log, r)
        retained.append(r)
    retained.sort(key=lambda r: sort_key(sim[r["id"]]))
    # Only IDs and dependencies are necessary on the test device. Retain the
    # machine-specific snapshot and complete group provenance locally.
    compact = {"schema": 3, "mode": mode, "extra": [{"id": r["id"], "prior": r["prior"]} for r in retained]}
    write(work / "groups.json", cfg["groups"], replace=True)
    write(out / "active-grid.json", compact, replace=True)
    active = simulation(mode, out / "active-grid.json")
    require(
        {r["id"] for r in simulation(mode, out / "schedule.json")} <= {r["id"] for r in active},
        "lost selected case",
    )
    return {
        "groups": len(cfg["groups"]),
        "added": len(cfg["extra"]),
        "replay": capture_key,
        "active": len(active),
        "counts": read(summary)["counts"],
    }
