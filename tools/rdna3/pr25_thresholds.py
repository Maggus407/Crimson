"""Live, plan-only boundary checks. Derive each cap from the measured raw heap."""

import argparse
import os
from pathlib import Path

from pr25_budget import check, free
from pr25_cases import SIM_HOST, inventory
from pr25_controls import options, plan
from pr25_guard import Guard, signals
from pr25_io import append, digest, key, private, read, stream, strict, write
from pr25_profiles import MIB, NAMES, require
from pr25_schedule import signature
from pr25_trial import flags_for


def capacities(parent):
    rows = {r["id"]: r for r in inventory() if r["kind"] in ("gpu", "sim")}
    session = read(parent / "session.json")
    require(session["mode"] == "nightly" and session["physical"] == SIM_HOST, "wrong parent")
    seen = set()
    for r in stream(parent / "capacity.jsonl"):
        i = r["id"]
        row = rows[i]
        folder = parent / "capacity" / key(i)[:24]
        require(
            i not in seen
            and r["mode"] == session["mode"]
            and r["physical"] == SIM_HOST
            and r["kind"] == row["kind"]
            and r["evidence"] == "PLAN",
            "foreign capacity receipt",
        )
        seen.add(i)
        path = folder / r["admission"]
        require(
            path.resolve().parent == folder.resolve()
            and path.suffix == ".json"
            and r == read(folder / "receipt.json"),
            "uncommitted capacity check",
        )
        p = read(path)
        require(
            key(p) == r["plan_key"]
            and r["short"] == p["short_bytes"]
            and r["expected"] == p["disk_cache"]["mode"]
            and r["reason"] == p.get("error"),
            "capacity data changed",
        )
        require(
            p["snapshot"]["name"].split(" (RADV ")[0] == "AMD Radeon " + NAMES[SIM_HOST]
            and (p["ctx"], p["kv"]) == (row["ctx"], row["kv"]),
            "different physical layout",
        )
        require(
            [
                strict(s)
                for s in path.with_suffix(".log").read_text().splitlines()
                if s.startswith('{"snapshot":')
            ]
            == [p],
            "missing planner output",
        )
        require(
            check(p, cap=row.get("cap_mib", 0) * MIB or None, generic=row["kind"] == "sim") == r["fits"],
            "incorrect capacity",
        )
        yield row, p


def offsets(p):
    d = p["snapshot"]["device"]
    boundary = p["need"]["device"] + d["size"] - d["budget"] + d["usage"]
    require(boundary <= d["size"], "device cannot hold the reference")
    low = (boundary - 1) // MIB
    for cap in (low - 63, low, low + 1, low + 2, low + 65):
        if 0 < cap <= d["size"] // MIB:
            yield boundary, cap


def alternatives(row, p):
    """Preserve stock admission separately and probe viable long-context fallbacks."""
    if row["event"] != "unload-reload":
        return
    sim = row["kind"] == "sim"
    variants = []
    if not sim:
        variants.append("stock-full")
    if row["ctx"] > 131072 and not p["fits"]:
        if not sim:
            variants.extend(("auto", "minimum-ring"))
        elif row["ctx"] == 1048576:
            variants.append("minimum-ring")
    for policy in variants:
        yield {
            "id": f"edge/admission/{policy}/{row['id']}",
            "mode": "nightly",
            "kind": "edge",
            "expect": "admit only inside all four heap limits, otherwise reject with exact shortage",
            "reason": "Unmodified PLE or alternative placement after a failed admission",
            "device": row["device"],
            "ctx": row["ctx"],
            "kv": row["kv"],
            "cap_mib": row.get("cap_mib"),
            "reference": row["id"],
            "policy": policy,
            "evidence": "PLAN",
        }


def parameters(case, original):
    policy = case.get("policy")
    if policy == "stock-full":
        return dict(original, full_ple=True), []
    if policy == "minimum-ring":
        return dict(original, placement="auto"), ["--kv-hot", "4096", "--park", "0"]
    if policy == "auto":
        return dict(original, placement="auto"), []
    require(policy is None, "unknown admission variant")
    return original, []


def obligations(plans):
    reps = {}
    for row, p in plans:
        yield from alternatives(row, p)
        if row["kind"] == "sim" and p["fits"]:
            sig = signature(p)
            if sig not in reps or row["id"] < reps[sig][0]["id"]:
                reps[sig] = (row, p)
    for sig, (row, p) in sorted(reps.items()):
        for boundary, cap in offsets(p):
            yield {
                "id": f"edge/live/{row['ctx']}/{row['kv']}/{sig[:16]}/{cap}",
                "kind": "edge",
                "mode": "nightly",
                "device": row["device"],
                "host_gpu": SIM_HOST,
                "reference": row["id"],
                "ctx": row["ctx"],
                "kv": row["kv"],
                "cap_mib": cap,
                "reference_layers": p["layers"],
                "reference_need": p["need"]["device"],
                "threshold": boundary,
                "delta_bytes": cap * MIB - boundary,
                "expect": "check physical heap and reselect or refuse at the measured boundary",
                "reason": "Whole MiB and +/-64 MiB around distinct observed layouts",
                "signature": sig,
                "evidence": "PLAN",
            }


def register(out, parent):
    log = out / "selection-delta.jsonl"
    prior = {r["id"]: r for r in stream(log)} if log.exists() else {}
    rows = list(obligations(capacities(parent)))
    require(len({r["id"] for r in rows}) == len(rows), "ambiguous boundary")
    for r in rows:
        if r["id"] in prior:
            require(r == prior[r["id"]], "changed boundary")
        else:
            append(log, r)
    return rows


def assess(case, p):
    cap = case["cap_mib"] * MIB if case["cap_mib"] else None
    fits = check(p, cap=cap, generic=bool(cap))
    require(
        p["snapshot"]["name"].split(" (RADV ")[0] == "AMD Radeon " + NAMES[SIM_HOST]
        and (p["ctx"], p["kv"]) == (case["ctx"], case["kv"])
        and p["automatic"] == (case.get("policy") != "stock-full"),
        "different control",
    )
    policy = case.get("policy")
    if policy == "stock-full":
        require(not p["layers"] and p["buffers"]["ple_mapping"] > 1024 * MIB, "modified stock policy")
    elif policy == "minimum-ring":
        require(
            p["hot"] == p["requested_hot"] == 4096 and p["buffers"]["park_limit"] == 0,
            "ineffective fallback",
        )
    margin = free(p["snapshot"]["device"], cap) - case.get("reference_need", p["need"]["device"])
    if fits and not policy:
        if margin < 0:
            require(
                p["layers"] != case["reference_layers"] or p["need"]["device"] < case["reference_need"],
                "admitted old layout despite deficit",
            )
        elif p["layers"] == case["reference_layers"]:
            require(signature(p) == case["signature"], "same spill choice changed geometry")
        else:
            require(len(p["layers"]) < len(case["reference_layers"]), "unnecessary extra spill")
    return {
        "id": case["id"],
        "status": "PASS" if fits else "EXPECTED_REJECT",
        "mode": "nightly",
        "evidence": "PLAN",
        "physical": SIM_HOST,
        "reason": p.get("error", "independent cap and heap check"),
        "disk_hit": False,
        "margin": margin,
        "layers": p["layers"],
        "short": p["short_bytes"],
        "plan_key": key(p),
    }


def run(a):
    parent = read(a.parent / "session.json")
    require(parent["build"] == digest(a.server) and a.mode == parent["mode"] == "nightly", "different build")
    catalogue = {r["id"]: r for r in inventory() if r["kind"] in ("gpu", "sim")}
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
        cfg = g.out / "session.json"
        if cfg.exists():
            require(read(cfg) == parent, "different campaign")
        else:
            write(cfg, parent)
        jobs = register(g.out, a.parent)
        result = g.out / "results.jsonl"
        done = {r["id"]: r for r in stream(result)} if result.exists() else {}
        for case in jobs:
            g.stop_check()
            i = case["id"]
            if i in done:
                continue
            root = private(g.out / key(i)[:24])
            n = 1 + len(list(root.glob("*.log")))
            stem = key(i)[:24] + f"-{n}"
            row, add = parameters(case, catalogue[case["reference"]])
            quota = 32 if row["ctx"] > 524288 else 16 if row["ctx"] > 262144 else 8
            args, env = flags_for(g, row, root / "absent", parent["paged"], quota)
            if case["cap_mib"]:
                args[args.index("--vram-cap-mib") + 1] = str(case["cap_mib"])
            p = plan(g, args + add, env, root / (stem + ".log"), generic=row["kind"] == "sim")
            require(not (root / "absent").exists(), "side effect")
            r = dict(assess(case, p), attempt=n)
            append(result, r)
            print(i, r["status"], r["margin"], flush=True)
        g.preflight()


def records(out, mode, table, server):
    folder = out / "thresholds"
    session = read(folder / "session.json")
    require(
        session == read(out / "live/session.json")
        and session["mode"] == mode
        and session["build"] == digest(server),
        "different threshold session",
    )
    expected = {r["id"]: r for r in obligations(capacities(out / "live"))}
    require(
        list(stream(folder / "selection-delta.jsonl")) == list(expected.values()), "altered boundary manifest"
    )
    log = list(stream(folder / "guard.jsonl"))
    require(
        log[0]["event"] == "acquired"
        and log[-1]["event"] == "released"
        and all(
            r["pci"] == session["pci"] and r["name"] == session["device"]
            for r in log
            if r["event"] == "acquired"
        ),
        "missing device lease",
    )
    events = {v["log"]: v for v in log if v["event"] == "process"}
    require(len(events) == sum(v["event"] == "process" for v in log), "duplicate boundary process")
    seen = set()
    for r in stream(folder / "results.jsonl"):
        i, n = r["id"], r["attempt"]
        require(n >= 1 and i not in seen and expected[i] == table[i], "undeclared or duplicate threshold")
        seen.add(i)
        stem = key(i)[:24] + f"-{n}"
        raw = folder / key(i)[:24] / (stem + ".json")
        p = read(raw)
        event = events[stem + ".log"]
        require(event["rc"] == (0 if p["fits"] else 2) and not event["watchdog"], "uncorroborated plan exit")
        require(
            r == dict(assess(table[i], p), attempt=n)
            and [
                strict(s)
                for s in raw.with_suffix(".log").read_text().splitlines()
                if s.startswith('{"snapshot":')
            ]
            == [p],
            "changed threshold plan",
        )
        yield dict(r, path=str(raw.relative_to(out)))


if __name__ == "__main__":
    os.umask(0o077)
    signals()
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--mode", required=True, choices=["nightly"])
    p.add_argument("--parent", required=True, type=Path)
    p.add_argument("--simulate-gpu", required=True, action="store_true")
    run(p.parse_args())
