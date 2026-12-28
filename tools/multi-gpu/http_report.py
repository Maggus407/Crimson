"""Offline HTTP parity and performance. Pass stock smoke directory, then candidate directories."""

import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path


def rows(base, name):
    return [json.loads(s) for s in (base / (name + ".jsonl")).read_text().splitlines()]


def read(base, name):
    return json.loads((base / (name + ".json")).read_text())


def check(base, kit):
    assert read(base, "done")["ok"]
    assert (base / "kit.sha256").read_bytes() == kit
    sensor = rows(base, "sensors")
    assert len(sensor) > 1
    assert len({tuple(g["reset"] for g in s["gpu"]) for s in sensor}) == 1
    return {
        "swap_delta": sensor[-1]["swap"] - sensor[0]["swap"],
        "peak_vram_mib": [
            max(s["gpu"][i]["vram"] for s in sensor) / 2**20 for i in range(2)
        ],
        "peak_rss_mib": max(s["rss_kib"] for s in sensor) / 1024,
    }


def content(row):
    chunks = row["chunks"]
    if row["case"] == "tool":
        (chunk,) = chunks
        (call,) = chunk["tool_calls"]
        assert call.pop("id")
        assert call["function"]["name"] == "echo_text"
        assert json.loads(call["function"]["arguments"]) == {
            "text": "Köln",
            "tags": ["a", "b"],
        }
    return chunks


def tokens(base, cancelled):
    full = Counter()
    partial = 0
    for t in rows(base, "tokens"):
        ids = tuple(t["ids"])
        assert t["seed"] == 110 and ids
        if t["prompt_n"] == 47 and len(ids) < 256:
            partial += 1
        else:
            full[t["prompt_n"], ids] += 1
    assert partial <= cancelled
    return full


def summary(data):
    ordered = sorted(data)
    return {
        "n": len(data),
        "median": statistics.median(data),
        "min": ordered[0],
        "max": ordered[-1],
        "p95": ordered[(95 * len(data) - 1) // 100],
    }


def metrics(req, mode):
    t = req["timings"]
    # Stock starts gen_s just after prefill (before the first draw).
    # In the split server predicted_ms already excludes the first draw.
    elapsed = t["predicted_ms"]
    if mode in ("stock", "single", "servers"):
        elapsed -= t["ttft_ms"] - t["prompt_ms"]
    assert t["predicted_n"] >= 2 and elapsed > 0
    return {
        "visible_ms": req["first_content_ns"] / 1e6,
        "wall_ms": req["wall_ns"] / 1e6,
        "ttft_ms": t["ttft_ms"],
        "decode_tps": (t["predicted_n"] - 1) * 1000 / elapsed,
        "queue_ms": t["queue_ms"],
    }


def measure(base, reference, oracle, kit):
    config = read(base, "command")
    result = {"mode": config["mode"], "suite": config["suite"], **check(base, kit)}
    requests = rows(base, "requests")
    counts = Counter(r["case"] for r in requests)
    expected = Counter()
    for r in requests:
        k = r["case"]
        if k == "interrupt":
            assert r["cancelled"] and len(r["chunks"]) == 4
            continue
        tag = "decode" if k in ("duoA", "duoB") else k
        truth = reference[tag]
        assert not r["cancelled"] and content(r) == truth["chunks"], (base, k, "bytes")
        t = r["timings"]
        original = truth["timings"]
        assert t["predicted_n"] == original["predicted_n"]
        n = t["prompt_n"] + t["cache_n"]
        assert n == original["prompt_n"] + original["cache_n"]
        if tag == "follow":
            assert t["cache_n"] == 38
        if tag in ("race1", "race2"):
            continue
        (ids,) = oracle[n]
        expected[n, ids] += 1
    # The two race prompts have the same token count. Their log order can vary.
    if config["suite"] == "soak":
        # These cases are serial during the soak. It can stop after race1.
        raced = [tuple(t["ids"]) for t in rows(base, "tokens") if t["prompt_n"] == 30]
        assert len(raced) >= 2 and set(raced[:2]) == set(oracle[30])
        assert counts["race1"] - counts["race2"] in (0, 1)
        for i, k in enumerate(("race1", "race2")):
            assert raced[i::2] == [raced[i]] * counts[k]
            expected[30, raced[i]] += counts[k]
    else:
        assert counts["race1"] == counts["race2"]
        for ids in oracle[30]:
            expected[30, ids] += counts["race1"]
    assert expected.total() == len(requests) - counts["interrupt"]
    assert tokens(base, counts["interrupt"]) == expected, (base, "token ids")
    result["complete"] = expected.total()
    result["cancelled"] = counts["interrupt"]
    result["tokens"] = sum(len(ids) * n for (_, ids), n in expected.items())
    assert (
        counts["warm1"] == counts["warm2"] == (2 if config["suite"] == "agents" else 1)
    )
    match config["suite"]:
        case "smoke":
            assert counts == Counter([*reference, "interrupt", "short"])
        case "duo" | "agents":
            if config["suite"] == "agents":
                assert counts == Counter(
                    warm1=2,
                    warm2=2,
                    duoA=5,
                    duoB=5,
                    long=3,
                    short=4,
                    decode=3,
                    interrupt=1,
                    warm=1,
                    follow=1,
                )
                batches = rows(base, "agents")
                assert len(batches) == 3 and all(b["tokens"] == 576 for b in batches)
                result["agents_ms"] = summary([b["wall_ns"] / 1e6 for b in batches])
            else:
                assert len(requests) == 12
            pairs = rows(base, "duo")
            assert counts["duoA"] == counts["duoB"] == len(pairs) == 5
            assert all(p["tokens"] == 512 for p in pairs)
            result["aggregate_tps"] = summary(
                [p["tokens"] * 1e9 / p["wall_ns"] for p in pairs]
            )
        case "paired":
            assert counts == Counter(["warm1", "warm2", "short", "long", "decode"])
        case "soak":
            cycles = rows(base, "cycles")
            assert all(
                c["loaded"] and c["pending"] == 0 and c["cycle"] == i
                for i, c in enumerate(cycles, 1)
            )
            assert cycles[-1]["seconds"] >= 1800 and counts["reload"] == 1
            pattern = [
                "short",
                "warm",
                "follow",
                "sample",
                "stop",
                "long",
                "tool",
                "interrupt",
                "race1",
                "race2",
                "decode",
            ]
            seq = [r["case"] for r in requests]
            workload = seq[2:-1]
            assert seq[:2] == ["warm1", "warm2"] and seq[-1] == "reload"
            assert workload == (pattern * len(cycles))[: len(workload)]
            assert len(workload) > (len(cycles) - 1) * len(pattern)
            result["cycles"] = len(cycles)
            result["seconds"] = cycles[-1]["seconds"]
        case _:
            raise ValueError(config)
    for k in ("short", "long", "decode", "duoA", "duoB"):
        data = [metrics(r, config["mode"]) for r in requests if r["case"] == k]
        if data:
            result[k] = {key: summary([d[key] for d in data]) for key in data[0]}
    return result


def report(bases):
    control = bases[0]
    cfg = read(control, "command")
    assert cfg["mode"] == "stock" and cfg["suite"] == "smoke"
    verified = {}

    def kit_for(base):
        k = read(base, "command")["kit"]
        assert k == Path(k).name and k.startswith("http")
        directory = base.parent.parent / k
        if directory not in verified:
            kit = (directory / "SHA256SUMS").read_bytes()
            hashes = {}
            for entry in kit.decode().splitlines():
                digest, name = entry.split()
                assert name == Path(name).name and name not in hashes
                assert (
                    hashlib.sha256((directory / name).read_bytes()).hexdigest()
                    == digest
                )
                hashes[name] = digest
            verified[directory] = (
                kit,
                tuple(hashes[x] for x in ("server", "stock", "requests.json")),
            )
        return verified[directory]

    _, baseline = kit_for(control)
    reference = {r["case"]: r for r in rows(control, "requests") if not r["cancelled"]}
    assert len(reference) == 14
    for row in reference.values():
        content(row)
    oracle = {}
    for n, ids in tokens(control, 1):
        oracle.setdefault(n, []).append(ids)
    assert len(oracle[30]) == 2
    results = {}
    for p in bases:
        kit, identity = kit_for(p)
        assert identity == baseline and p.name not in results
        assert read(p, "command")["chunk"] == cfg["chunk"]
        results[p.name] = measure(p, reference, oracle, kit)
    return results


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    print(json.dumps(report(list(map(Path, sys.argv[1:]))), indent=2))
