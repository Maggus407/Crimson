"""Offline comparison of c110 logs. A cancelled request has no published hashes."""

import argparse
import hashlib
import json
import re
from pathlib import Path


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def read(path):
    meta = json.loads((path / "command.json").read_text())
    inputs = lines(path / "input.jsonl")
    info, *answers = lines(path / "out.jsonl")
    assert len(inputs) == len(answers) > 0
    assert info["mode"] == meta["program"][1] and info["chunk"] == int(meta["chunk"])
    events = []
    for line in (path / "trace").read_text().splitlines():
        if not line.startswith("trace "):
            continue
        t = dict(re.findall(r"(\w+)=(\S+)", line))
        t = {k: (int(v) if v.isdigit() else v) for k, v in t.items()}
        assert t["begin"] <= t["submit"] <= t["fence"] <= t["end"]
        events.append(t)
    dual = info["mode"] != "single"
    active = {}
    signatures = []
    rows = []
    epoch = 0
    saved = None
    for v, a in zip(inputs, answers, strict=True):
        if v.get("resume"):
            assert saved and a["warm"]
            epoch += 1
            active[epoch] = saved
            saved = None
        if not a["warm"]:
            epoch += 1
        assert a["warm"] == v.get("warm", False)
        if a["cancelled"]:
            assert "cancel_ms" in v and not a["ids"] and not a["committed"]
            epoch += 1
            signatures.append(None)
            rows.append(None)
            continue
        assert a["ids"] and len(a["ids"]) <= v.get("max_tokens", 1)
        assert a["committed"] == a["prompt"] + len(a["ids"]) - 1
        start = active.get(epoch, 0)
        if "ids" in v:
            assert a["prompt"] == start + len(v["ids"]) + int(a["warm"])
        subset = [
            t
            for t in events
            if t["epoch"] == epoch and start <= t["pos"] < a["committed"]
        ]
        seq = []
        for rank in range(1 + dual):
            s = [t for t in subset if t["rank"] == rank]
            pos = start
            prev = 0
            for t in s:
                assert t["pos"] == pos and t["begin"] >= prev
                assert t["bytes"] == int(dual) * 40976 * t["n"]
                assert (t["decode"] == "true") == (pos >= a["prompt"] - 1)
                assert t["n"] == (
                    1
                    if pos >= a["prompt"] - 1
                    else min(info["chunk"], a["prompt"] - 1 - pos)
                )
                pos += t["n"]
                prev = t["end"]
            assert pos == (a["committed"] if int(meta["audit"]) else a["prompt"] - 1)
            seq.append(s)
        if dual:
            for i, (l, r) in enumerate(zip(*seq, strict=True)):
                assert (l["pos"], l["n"]) == (r["pos"], r["n"]) and l["end"] <= r[
                    "begin"
                ]
                if i >= 2:
                    assert seq[1][i - 2]["end"] <= l["begin"]
                if i and (info["mode"] == "serial" or l["decode"] == "true"):
                    assert seq[1][i - 1]["end"] <= l["begin"]
        hashes = [t["hash"] for t in seq[-1]]
        if int(meta["audit"]):
            assert all(re.fullmatch(r"Some\(\d+\)", h) for h in hashes)
        signatures.append(
            ([a[k] for k in ("prompt", "committed", "ids", "text", "warm")], hashes)
        )
        active[epoch] = a["committed"]
        if v.get("park"):
            assert saved is None
            saved = a["committed"]
        n = len(a["ids"]) - 1
        decode = n * 1e9 / (a.get("last_ns", a["wall_ns"]) - a["first_ns"]) if n else 0
        pf = [[t for t in s if t["decode"] == "false"] for s in seq]
        wall = (pf[-1][-1]["end"] - pf[0][0]["begin"]) if pf[0] else 0
        overlap = (
            sum(
                max(0, min(l["fence"], r["fence"]) - max(l["submit"], r["submit"]))
                for l, r in zip(pf[0][1:], pf[-1])
            )
            if dual
            else 0
        )
        hand = (
            sum(t["end"] - t["fence"] for t in pf[0])
            + sum(t["submit"] - t["begin"] for t in pf[1])
            if dual
            else 0
        )
        rows.append(
            {
                "prompt": a["prompt"],
                "tokens": n + 1,
                "first_ms": a["first_ns"] / 1e6,
                "pf_ms": wall / 1e6,
                "pf_tps": sum(t["n"] for t in pf[0]) * 1e9 / wall if wall else 0,
                "decode_tps": decode,
                "wall_ms": a["wall_ns"] / 1e6,
                "overlap_ms": overlap / 1e6,
                "handoff_cpu_ms": hand / 1e6,
                "rank_ms": [sum(t["fence"] - t["submit"] for t in s) / 1e6 for s in pf],
            }
        )
    sensors = lines(path / "sensors.jsonl")
    result = {
        "name": path.name,
        "mode": info["mode"],
        "loaded_ms": info["loaded_ms"],
        "rows": rows,
        "peak_mib": [
            max(s["gpu"][i]["vram"] for s in sensors) / 2**20 for i in range(2)
        ],
        "rss_mib": max(s.get("rss_kib") or 0 for s in sensors) / 1024,
        "input_sha256": hashlib.sha256((path / "input.jsonl").read_bytes()).hexdigest(),
        "hash_count": sum(len(s[1]) for s in signatures if s and int(meta["audit"])),
    }
    return (
        inputs,
        info["chunk"],
        meta["audit"],
        meta["program"][-1],
        signatures,
    ), result


def compare(paths):
    ref = None
    results = []
    for p in paths:
        signature, metrics = read(p)
        if ref is None:
            ref = signature
        if signature != ref:
            raise ValueError(
                f"{p}: different inputs, configuration, tokens, state or hashes"
            )
        results.append(metrics)
    return results


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = compare(args.paths)
    for x in data:
        print(
            x["name"],
            x["hash_count"],
            [round(v) for v in x["peak_mib"]],
            [
                (
                    r["prompt"],
                    round(r["first_ms"]),
                    round(r["decode_tps"]),
                    round(r["overlap_ms"]),
                )
                for r in x["rows"][-2:]
                if r
            ],
        )
    if args.out:
        args.out.write_text(json.dumps(data, indent=2) + "\n")
