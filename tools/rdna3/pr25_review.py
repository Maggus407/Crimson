"""Join pre-registered IDs to locally retained evidence. Release and run gates are separate."""

import csv
import io
import struct
from collections import Counter
from pathlib import Path

from pr25_audit import audit, receipts
from pr25_cases import inventory, selected
from pr25_integrity import (
    additions,
    all_released,
    bound_offline,
    prerequisite,
    registered_diagnostics,
)
from pr25_io import digest, encode, key, publish, read, stream, write
from pr25_observed import enrich, match_control, observe
from pr25_offline import resume
from pr25_profiles import require
from pr25_telemetry import summary as runtime


def catalogue(out, mode):
    rows = list(stream(out / "expected.jsonl"))
    require(rows == list(inventory()), "inventory changed")
    table = {r["id"]: r for r in rows}
    initial = {i for i, r in table.items() if selected(r, mode)}
    require(initial == {r["id"] for r in stream(out / "selected.jsonl")}, "wrong mode selection")
    extras = additions(out, mode, table, initial)
    return table, initial, extras


def index_offline(out, table, initial, mode):
    path = out / "offline"
    if not (path / "summary.json").exists():
        return {}, {}
    summary = read(path / "summary.json")
    require(
        "plan" in summary and ("sim" in summary) == (mode != "quick"),
        "missing offline partition",
    )
    cli = list(stream(path / "cli-checks.jsonl"))
    arms = {(v["id"], v["arm"]): v for v in cli}
    require(
        len(cli) == len(arms) == summary["cli_pairs"] * 2
        and len({v["id"] for v in cli}) == summary["cli_pairs"],
        "missing or duplicate CLI checks",
    )
    result = {}
    for kind in ("plan", "sim"):
        if kind not in summary:
            continue
        meta = summary[kind]
        require(
            digest(path / (kind + ".input.jsonl")) == meta["input"]
            and digest(path / (kind + ".jsonl")) == meta["output"],
            "offline data changed",
        )
        ids = set()
        totals = Counter()
        for v, r in zip(
            stream(path / (kind + ".jsonl")), stream(path / (kind + ".results.jsonl")), strict=True
        ):
            i = r["id"]
            require(v["id"] == i and i not in ids and table[i]["kind"] == kind, "bad offline ID")
            for arm in ("off", "on"):
                if (i, arm) in arms:
                    c = arms.pop((i, arm))
                    require(
                        c["plan_key"] == key(v[arm]) and c["exit"] == (0 if v[arm]["fits"] else 2),
                        "CLI witness inconsistent with plan",
                    )
            expected = "PLANNED_FIT" if v["on"]["fits"] else "PLANNED_REJECT"
            require(
                r["status"] == expected and r["paired"] and v["off"]["fits"] == v["on"]["fits"],
                "incorrect plan pair status",
            )
            ids.add(i)
            totals[expected] += 1
            if kind == "plan":
                result[i] = {
                    "id": i,
                    "mode": mode,
                    "evidence": "PLAN",
                    "status": "PASS",
                    "reason": expected,
                    "attempt": 1,
                    "path": "offline/plan.jsonl",
                }
        require(dict(totals) == meta["totals"], "plan totals changed")
        if kind == "plan":
            require(ids == {i for i in initial if table[i]["kind"] == "plan"}, "missing plan")
        elif mode in ("nightly", "exhaustive"):
            require(len(ids) == 2400, "missing simulation plans")
        else:
            require(ids == {i for i in initial if table[i]["kind"] == "sim"}, "missing selected simulation")
    require(not arms, "unmatched CLI witnesses")
    return result, summary


def measured(out, mode, table, chosen, locations, server):
    results = []
    last = {}
    refs = []
    timings = []
    parity = []
    sim = []
    seen = set()
    for root in locations:
        root = Path(root).resolve()
        if not (root / "session.json").exists() or not (root / "results.jsonl").exists():
            continue
        session, attempts = receipts(root, {i: table[i] for i in chosen}, mode)
        require(session["dedupe"] == read(out / "run.json")["dedupe"], "dedupe policy changed")
        require(session["build"] == digest(server), "mixed builds")
        require(session["physical"] not in seen, "multiple roots for a single physical board")
        seen.add(session["physical"])
        for (i, n), v in attempts.items():
            row = table[i]
            path = root / v["path"]
            require(v.get("build", session["build"]) == session["build"], "changed build in receipt")
            r = dict(v, root=root.name, build=session["build"])
            if r["invalid"]:
                r.update(status="FAIL", reason="invalidated reference", disk_hit=False)
            elif r["status"] not in ("FAIL", "BLOCKED_SAFETY"):
                try:
                    prerequisite(row, r, last)
                    steps = audit(root, session, row, r, server)
                    match_control(root, row, r, last)
                    if steps:
                        timing = runtime(path, row, r, steps)
                    if steps and r["disk_hit"]:
                        parity.append(dict(id=i, attempt=n, **r["parity"], **r["proof"]))
                        refs.extend(dict(v, attempt=n) for v in r["arms"].values())
                    if steps:
                        timings.append(timing)
                        for label, (_, s) in steps.items():
                            t = s["timings"]
                            timings.append(
                                {
                                    "id": i,
                                    "attempt": n,
                                    "arm": label,
                                    "seconds": s["seconds"],
                                    "reuse": t["cache_n"],
                                    "computed": t["prompt_n"],
                                    "ttft_ms": t["ttft_ms"],
                                    "generation_ms": t["predicted_ms"],
                                    "load_ms": t["load_ms"],
                                    "peak": t["cache_memory"]["peak_bytes"],
                                    "disk": t.get("disk_cache"),
                                }
                            )
                    if row["kind"] == "sim":
                        sim.append(observe(row, r, read(path / "plan.json")))
                except (OSError, ValueError, TypeError, KeyError, IndexError, struct.error) as error:
                    r.update(status="FAIL", reason="evidence: " + str(error), disk_hit=False)
            results.append(r)
            last[i] = r
    return last, results, refs, timings, parity, sim, seen


def coverage(table, initial, extras, latest, available):
    counts, release = Counter(), Counter()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "id",
            "decision",
            "kind",
            "device",
            "ctx",
            "kv",
            "lifecycle",
            "reserve_mib",
            "latest_attempt",
            "mode_status",
            "release_status",
            "evidence",
            "reason",
        ]
    )
    for i, r in table.items():
        state = latest.get(i, {})
        k = r.get("kind", "extra")
        missing = k == "gpu" and r["device"] not in available
        status = state.get("status", "BLOCKED_HW" if missing else "PENDING")
        if status == "PLANNED_FIT" and r.get("diagnostic"):
            status = "PASS"
        decision = "SELECTED" if i in initial else "ADDED" if i in extras else "OUT_OF_MODE"
        active = decision != "OUT_OF_MODE"
        if active:
            counts[status] += 1
        # A release still needs independent exhaustive measurement on real hardware.
        s = status if k == "plan" or status != "PASS" else "PENDING_INDEPENDENT"
        release[s] += 1
        writer.writerow(
            [
                i,
                decision,
                k,
                r.get("device"),
                r.get("ctx"),
                r.get("kv"),
                r.get("event"),
                r.get("reserve_mib"),
                state.get("attempt", 0),
                status if active else "",
                s,
                state.get("evidence"),
                state.get("reason"),
            ]
        )
    return buf.getvalue(), dict(counts), dict(release)


def partitions(table, initial, extras, latest):
    """Keep calibration and other controls outside the 720 GPU and 2400 simulation IDs."""
    groups, hits = {}, Counter()
    for i, row in table.items():
        namespace = i.split("/", 1)[0]
        category = namespace if namespace in ("gpu", "plan") else "supplement"
        if namespace == "sim":
            category = "sim_pressure" if row["reserve_mib"] else "sim_nominal"
        counts = groups.setdefault(category, Counter())
        counts["catalogue"] += 1
        counts["selected"] += i in initial
        counts["additional"] += i in extras
        r = latest.get(i, {})
        status = r.get("status")
        restored = status == "PASS" and bool(r.get("disk_hit"))
        cold = status == "EXPECTED_REJECT" and bool(r.get("live_cold"))
        if restored or cold:
            require(i in initial or i in extras, "measurement not selected")
            if namespace in ("gpu", "sim"):
                require(
                    r["evidence"] == ("GPU" if namespace == "gpu" else "SIM_XTX"),
                    "misclassified continuation",
                )
        if restored:
            hits[namespace] += 1
        counts["disk_hits"] += restored
        counts["cold_after_refusal"] += cold
        counts["plan_refusals"] += r.get("evidence") == "PLAN" and (
            status == "EXPECTED_REJECT" or (status == "PASS" and r.get("reason") == "PLANNED_REJECT")
        )
    return {k: dict(v) for k, v in groups.items()}, dict(hits)


def review(out, mode, server, locations=(), *, planner=None):
    out = Path(out).resolve()
    cfg = read(out / "run.json")
    resume(out, mode, not cfg["dedupe"])
    bound_offline(out, cfg, server, planner)
    table, initial, extras = catalogue(out, mode)
    roots = [Path(p).resolve() for p in (locations or [out / "live"])]
    from pr25_obligations import verify as verify_controls

    controls_ok = verify_controls(out, mode, server, table, extras)
    offline, plans = index_offline(out, table, initial, mode)
    latest, all_rows, refs, times, deltas, sim, available = measured(
        out, mode, table, initial | extras, roots, server
    )
    enrich(out, table, all_rows, sim, planner)
    if (out / "faults/results.jsonl").exists():
        from pr25_fault_audit import records

        for r in records(out, mode, table, server, latest):
            i = r["id"]
            require(i in extras and table[i]["kind"] == "fault", "unknown fault test")
            all_rows.append(r)
            if latest.get(i, {}).get("attempt", 0) < r["attempt"]:
                latest[i] = r
    if (out / "thresholds/results.jsonl").exists():
        from pr25_thresholds import records

        for r in records(out, mode, table, server):
            i = r["id"]
            require(i in extras and i not in latest and table[i]["kind"] == "edge", "conflicting threshold")
            latest[i] = r
            all_rows.append(r)
    for name in ("workflows", "limits"):
        if not (out / name / "results.jsonl").exists():
            continue
        from pr25_workflow_audit import records

        for r in records(out, mode, table, server, latest, limits=name == "limits"):
            i = r["id"]
            require(i in extras and table[i]["kind"] == "fault", "unselected workflow")
            if name == "limits" and r["status"] == "PASS":
                times.append(r.pop("timing"))
                deltas.append(
                    {
                        "id": i,
                        "attempt": r["attempt"],
                        "boundary": r["details"]["proof"],
                        "cold": r["details"]["cold_delta"],
                    }
                )
            all_rows.append(r)
            if latest.get(i, {}).get("attempt", 0) < r["attempt"]:
                latest[i] = r
    supplements = out / "supplementary.jsonl"
    if supplements.exists():
        from pr25_supplement import verify

        for r in verify(out, mode, table, server):
            require(r["id"] in extras and r["id"] not in latest, "conflicting supplement")
            all_rows.append(r)
            latest[r["id"]] = r
            if r.get("after_unload"):
                deltas.append(
                    {"id": r["id"], "attempt": r["attempt"], "disk": r["after_unload"], "status": r["status"]}
                )
    csv_data, counts, release = coverage(table, initial, extras, {**offline, **latest}, available)
    totals, hits = partitions(table, initial, extras, {**offline, **latest})
    m = [
        v
        for i, v in latest.items()
        if i.startswith("gpu/rx7900xtx/1048576/q8/")
        and v["status"] == "PASS"
        and v.get("disk_hit")
        and v["evidence"] == "GPU"
    ]
    summary = {
        "mode": mode,
        "selected": len(initial),
        "added": len(extras),
        "counts": counts,
        "offline": plans,
        "actual_hits": hits,
        "partitions": totals,
        "additional_http_hits": sum(
            v.get("verified_hits", 0) for v in latest.values() if v["status"] == "PASS"
        ),
        "native_1m_hits": len(m),
        "simulation_replays": dict(Counter(v["observed_replay"] for v in sim)),
        "simulation_returns": dict(Counter(v["return_check"] for v in sim if "return_check" in v)),
        "active_physical": sorted(available),
        "reference_actions": dict(Counter(r["action"] for r in refs)),
        "controls": sum(r["reason"] == "first_control" for r in refs),
        "release_counts": release,
        "release_approved": False,
    }
    open_count = sum(n for k, n in counts.items() if k not in ("PASS", "EXPECTED_REJECT"))
    summary["controls_registered"] = controls_ok
    summary["diagnostics_registered"] = registered_diagnostics(out, table, initial | extras, mode)
    summary["all_devices_released"] = all_released(out, roots)
    verified = all(
        v["observed_replay"] == "MATCH" and v.get("return_check", "PASS") == "PASS"
        for v in sim
        if latest.get(v["id"], {}).get("attempt") == v["attempt"]
    )
    summary["complete"] = (
        controls_ok
        and summary["diagnostics_registered"]
        and summary["all_devices_released"]
        and verified
        and not open_count
        and (mode not in ("nightly", "exhaustive") or len(m) == 3)
    )
    publish(out / "coverage.csv", csv_data, replace=True)
    for name, rows in [
        ("results", [*offline.values(), *all_rows]),
        ("references", refs),
        ("timings", times),
        ("parity", deltas),
        ("simulation", sim),
        ("extra-cases", [table[i] for i in sorted(extras)]),
    ]:
        publish(out / (name + ".jsonl"), "".join(map(encode, rows)), replace=True)
    write(out / "review.json", summary, replace=True)
    return summary
