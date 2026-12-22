"""Pre-register and replay the extra Nightly CPU boundary checks, without a GPU."""

import subprocess
from collections import Counter
from pathlib import Path

from pr25_budget import SLOT, check, disk_layout
from pr25_cases import LIFE, SIM_HOST, inventory
from pr25_io import append, digest, encode, key, private, publish, read, stream, write
from pr25_offline import batch, clean_env, resume
from pr25_profiles import GIB, MIB, NAMES, arguments, fixture, raw_snapshot, require

RAM = (24, 32, 48, 64, 96)
DELTAS = (-64 * MIB, -MIB, -1, 0, 1, MIB, 64 * MIB)
BUDGET = {262144: 3, 393216: 5, 524288: 6, 786432: 9, 1048576: 12}
LAYERS = (0, 1, 39, 40)


def item(i, snap, args, **expect):
    return {"id": "edge/offline/" + i, "snapshot": raw_snapshot(snap), "args": args, "expect": expect}


def fixed(rows):
    by_id = {r["id"]: r for r in rows}
    return by_id["gpu/rx7900xtx/16384/q8/unload-reload"]


def fixtures(rows, snapshot=None):
    base = fixed(rows)
    room = fixture(dict(base, bar="split"))
    args = arguments(base)
    for count in LAYERS:
        for order in ["forward", "reversed"]:
            layers = list(range(40))
            a = args + ["--host-expert-layers", str(count)]
            if order == "reversed":
                layers.reverse()
                a += ["--spill-order", ",".join(map(str, layers))]
            yield item(f"layers/{count}/{order}", room, a, layers=layers[:count])
    names = [NAMES[n] for n in (SIM_HOST, "rx7900gre", "rx7800xt", "rx7600xt")]
    for j, name in enumerate(names + ["Unknown", "RX 7900 XT", "RX 7900 XTX-test"]):
        yield item(
            f"name/{j}",
            dict(room, name="AMD Radeon " + name),
            args + ["--auto-host-experts", "--vram-cap-mib", "16384"],
        )
    for row in rows:
        if row["kind"] != "gpu" or row["device"] != SIM_HOST or row["event"] != LIFE[0]:
            continue
        n, k = row["ctx"], row["kv"]
        for gib in RAM:
            yield item(f"ram/{n}/{k}/{gib}", dict(room, ram=gib * GIB), arguments(row))
        if snapshot is not None:
            yield item(f"replay/{n}/{k}", snapshot, arguments(row))
        if n in BUDGET and k == "q8":
            for park in (0, 3):
                for layers in (0, 1):
                    yield item(
                        f"R02/{n}/p{park}/l{layers}",
                        room,
                        arguments(row)
                        + [
                            "--park",
                            str(park),
                            "--host-cache-budget",
                            str(BUDGET[n]),
                            "--host-expert-layers",
                            str(layers),
                        ],
                        r02=True,
                        layers=list(range(layers)),
                    )
    # Isolate each minimum and staging step at the actual host-heap boundary.
    for slots in (1, 6):
        for stage in (4, 8, 16, 32, 64):
            for delta in DELTAS:
                left = slots * SLOT + stage * MIB + delta
                host = dict(room["host"], budget=4 * GIB + room["host"]["usage"] + left)
                yield item(f"peak/{slots}/{stage}/{delta}", dict(room, host=host), args, available=left)


def limits(rows, offline, mode):
    """Nightly covers the distinct load transitions seen in the preplans."""
    by_id = {r["id"]: r for r in rows if r["kind"] == "sim"}
    tried = set()
    for entry in stream(offline / "sim.jsonl"):
        row = by_id[entry["id"]]
        if row["event"] != LIFE[0]:
            continue
        p = entry["on"]
        n, k, t = row["ctx"], row["kv"], row["device"]
        shape = key([t, n, k, p["layers"], p["hot"], p["chunk"], p["batch"], p["fits"]])
        if shape in tried and mode != "exhaustive":
            continue
        tried.add(shape)
        raw = raw_snapshot(p["snapshot"])
        cap = row["cap_mib"] * MIB
        d = raw["device"]
        threshold = p["need"]["device"] + max(0, d["size"] - cap) + d["usage"]
        for delta in DELTAS:
            budget = threshold + delta
            if 0 < budget <= d["size"]:
                snap = dict(raw, device=dict(d, budget=budget))
                stem = f"cap/{t}/{n}/{k}/r{row['reserve_mib']}/{delta}"
                yield item(
                    stem, snap, arguments(row), generic=True, reference_need=p["need"]["device"], delta=delta
                )


def parse_errors():
    for name, args, error in [
        ("manual41", ["--host-expert-layers", "41"], "0 to 40"),
        ("auto0", ["--auto-host-experts", "--host-expert-layers", "0"], "use either"),
        ("duplicate", ["--spill-order", "3,3"], "duplicate layer"),
        ("partial", ["--spill-order", "3,2,1"], "complete permutation"),
        ("range", ["--spill-order", "40"], "layer IDs"),
        ("zero", ["--vram-cap-mib", "0"], "positive MiB"),
        ("overflow", ["--vram-cap-mib", str(1 << 44)], "positive MiB"),
        ("hot", ["--kv-hot", "8192"], "tiered"),
    ]:
        yield name, ["--ctx", "16384", *args], error, True
    for n in (393216, 524288, 786432, 1048576):
        a = ["--ctx", str(n)]
        for label, flags, error in [
            ("f16", ["--experimental-context", "--kv", "f16"], "--kv q8"),
            ("seats", ["--experimental-context", "--kv", "q8", "--seqs", "2"], "--seqs 1"),
            ("opt-in", ["--kv", "q8"], "requires --experimental-context"),
            ("mismatch", ["--experimental-context", "--confirm-context", "123"], "must match"),
        ]:
            yield f"{label}/{n}", a + flags, error, True
        if n >= 786432:
            yield (
                f"confirm/{n}",
                a + ["--experimental-context", "--kv", "q8", "--print-config"],
                "requires --confirm-context",
                False,
            )


def cli(server, folder, base):
    specs = [
        {"id": "edge/offline/cli/" + n, "args": a, "error": e, "plan": p} for n, a, e, p in parse_errors()
    ]
    publish(folder / "cli-negative.input.jsonl", "".join(map(encode, specs)))
    path = folder / "snapshot.json"
    write(path, fixture(base))
    for req in specs:
        cmd = [str(server), *req["args"]]
        if req["plan"]:
            cmd += ["--print-plan", "--heap-snapshot", str(path)]
        env = clean_env()
        p = subprocess.run(cmd, capture_output=True, env=env, text=True, timeout=60, check=False)
        record = {"id": req["id"], "exit": p.returncode, "message": p.stderr[-500:]}
        append(folder / "cli-negative.jsonl", record)
        require(
            record["exit"] == 2 and req["error"] in record["message"] and not p.stdout,
            "bad CLI rejection " + str(record),
        )
    return len(specs)


def validate(req, result):
    require(req["id"] == result["id"], "wrong boundary ID")
    a, b = result["off"], result["on"]
    e = req["expect"]
    args = req["args"]
    cap = int(args[args.index("--vram-cap-mib") + 1]) * MIB if "--vram-cap-mib" in args else None
    for p in (a, b):
        check(p, req["snapshot"], cap, generic=e.get("generic", False))
    for k in ("fits", "ctx", "kv", "layers", "weights", "chunk", "batch", "hot", "placement_order"):
        require(a[k] == b[k], f"optional cache changed {k}")
    if "layers" in e:
        require(b["layers"] == e["layers"], "spill order changed")
    if "available" in e or e.get("r02"):
        left = e.get("available", BUDGET.get(b["ctx"], 0) * GIB - b["buffers"]["host_kv"])
        d = b["disk_cache"]
        require(d["available"] == left, "incorrect residual")
        require((d["points"], d["staging"], d["peak"]) == disk_layout(left), "wrong stage")
        if e.get("r02") and b["ctx"] == 262144:
            require(left == 80 * MIB and d["points"] == 1 and d["staging"] == 16 * MIB, "R02")
    if "reference_need" in e:
        require(b["snapshot"]["device"]["free"] == e["reference_need"] + e["delta"], "boundary offset lost")
    require(
        (b["disk_cache"]["mode"] == "not_admitted") == (not b["fits"]),
        "disk state inconsistent with capacity",
    )
    return {
        "id": req["id"],
        "fits": b["fits"],
        "layers": b["layers"],
        "hot": b["hot"],
        "chunk": b["chunk"],
        "batch": b["batch"],
        "disk": b["disk_cache"]["mode"],
        "slots": b["disk_cache"].get("checkpoint_slots"),
        "stage": b["disk_cache"].get("staging"),
    }


def series(planner, folder, name, requests, generic):
    cases = list(requests)
    require(cases and len(cases) == len({r["id"] for r in cases}), "empty or repeated cases")
    meta = batch(planner, folder, name, cases, generic=generic)
    counts = Counter()
    for req, res in zip(cases, stream(folder / (name + ".jsonl")), strict=True):
        try:
            row = validate(req, res)
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(f"{req['id']}: {error}") from error
        append(folder / (name + ".results.jsonl"), row)
        counts["FIT" if row["fits"] else "REJECT"] += 1
    return dict(meta, counts=dict(counts), rows=len(cases))


GROUPS = {
    "fixtures": "manual layers, heap boundaries, R02 and snapshot replays",
    "limits": "representatives of planned placement transitions",
    "cli": "CLI parser and experimental-context refusal",
}


def edges(out, mode, planner, server, snapshot=None):
    out = Path(out)
    require(mode in ("nightly", "exhaustive"), "edges require explicit long mode")
    cfg = read(out / "run.json")
    resume(out, mode, not cfg["dedupe"])
    rows = list(inventory())
    log = out / "selection-delta.jsonl"
    selected = {r["id"]: r for r in stream(log)}
    for group, reason in GROUPS.items():
        spec = {"id": "edge/offline/" + group, "device": SIM_HOST, "reason": reason, "kind": "cpu"}
        if spec["id"] not in selected:
            append(log, spec)
        else:
            require(selected[spec["id"]] == spec, "changed obligation")
    parent = private(out / "boundaries")
    folder = private(parent / str(len(list(parent.glob("[0-9]*"))) + 1))
    write(
        folder / "provenance.json",
        {
            "mode": mode,
            "planner": digest(planner),
            "server": digest(server),
            "raw": raw_snapshot(snapshot) if snapshot else None,
        },
    )
    result = {"fixtures": series(planner, folder, "fixtures", fixtures(rows, snapshot), False)}
    print(result, flush=True)
    result["limits"] = series(planner, folder, "limits", limits(rows, out / "offline", mode), True)
    result["cli"] = cli(server, folder, fixed(rows))
    write(folder / "complete.json", result)
    return result
