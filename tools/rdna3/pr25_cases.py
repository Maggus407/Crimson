"""Print the mandatory PR25 case inventory as JSONL without opening a device."""

import json
from collections import Counter
from itertools import product

DEVICES = (
    ("rx7900xtx", 24),
    ("rx7900xt", 20),
    ("rx7900gre", 16),
    ("rx7800xt", 16),
    ("rx7700", 16),
    ("rx7700xt", 12),
    ("rx7600xt", 16),
    ("rx7600", 8),
    ("w7900", 48),
    ("w7900-dual", 48),
    ("w7800", 32),
    ("w7800-48", 48),
    ("w7700", 16),
    ("w7600", 8),
    ("w7500", 8),
)
CONTEXTS = (16384, 32768, 65536, 98304, 131072, 262144, 393216, 524288, 786432, 1048576)
PAIRS = [(n, kv) for n in CONTEXTS for kv in (("q8", "f16") if n <= 262144 else ("q8",))]
PLAN = (("shared", "split"), ("stock", "manual", "auto"), ("default", "0", "1", "2", "3"), ("room", "tight"))
LIFE = ("unload-reload", "sigterm-restart", "idle-reload")
RESERVE_MIB = (0, 512, 1024, 2048, 4096)
SIM_HOST = "rx7900xtx"


def inventory():
    for (device, gib), (ctx, kv) in product(DEVICES, PAIRS):
        base = {"device": device, "nominal_gib": gib, "ctx": ctx, "kv": kv, "seqs": 1}
        key = f"{device}/{ctx}/{kv}"
        for bar, policy, spec, pressure in product(*PLAN):
            yield dict(
                base,
                kind="plan",
                bar=bar,
                placement=policy,
                spec=spec,
                pressure=pressure,
                id=f"plan/{key}/{bar}/{policy}/{spec}/{pressure}",
            )
        for event in LIFE:
            yield dict(base, kind="gpu", event=event, id=f"gpu/{key}/{event}")
    # Append a separate namespace. Keep all v1 IDs and their order stable.
    for (device, gib), (ctx, kv), event, reserve in product(DEVICES, PAIRS, LIFE, RESERVE_MIB):
        if gib >= 24:
            continue
        yield {
            "kind": "sim",
            "device": device,
            "nominal_gib": gib,
            "host_gpu": SIM_HOST,
            "ctx": ctx,
            "kv": kv,
            "seqs": 1,
            "event": event,
            "reserve_mib": reserve,
            "cap_mib": gib * 1024 - reserve,
            "placement": "auto",
            "spec": "2",
            "id": f"sim/{SIM_HOST}/{device}/{ctx}/{kv}/{event}/r{reserve}",
        }


def selected(row, mode):
    if mode not in ("quick", "standard", "nightly", "exhaustive"):
        raise ValueError(mode)
    if row.get("kind") not in ("plan", "gpu", "sim"):
        raise ValueError("unknown case kind")
    if mode == "exhaustive":
        return True
    n, dev = row["ctx"], row["device"]
    if row["kind"] == "plan":
        return mode != "quick" or (
            n == 16384 and row["kv"] == "q8" and row["placement"] == "auto" and row["spec"] == "2"
        )
    if row["kind"] == "gpu":
        if dev != "rx7900xtx":
            return False
        if mode == "nightly":
            return True
        if mode == "standard":
            return n <= 131072 and row["kv"] == "q8"
        return n == 16384 and row["kv"] == "q8" and row["event"] == LIFE[0]
    if mode == "quick" or row["event"] != LIFE[0]:
        return False
    if mode == "standard":
        return n == 16384 and row["kv"] == "q8" and row["reserve_mib"] == 0
    if n == 16384 and row["kv"] == "q8":
        return True
    limit = {"rx7900xt": 524288, "rx7800xt": 1048576, "rx7700xt": 131072, "rx7600": 131072}
    return row["reserve_mib"] == 0 and n <= limit.get(dev, 0)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("quick", "standard", "nightly", "exhaustive"))
    args = parser.parse_args()
    seen, counts = set(), Counter()
    for row in inventory():
        if row["id"] in seen:
            raise ValueError(row["id"])
        seen.add(row["id"])
        counts[row["kind"]] += 1
        if args.mode is None or selected(row, args.mode):
            print(json.dumps(row, sort_keys=True))
    if counts != {"plan": 14400, "gpu": 720, "sim": 2400}:
        raise ValueError(counts)


if __name__ == "__main__":
    main()
