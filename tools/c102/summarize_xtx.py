"""Aggregate independent, paired XTX runs offline, without exposing request data."""
import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_xtx import TIMES, compare, require


def spans(values):
    before, after = zip(*values, strict=True)
    changes = [100 * (y / x - 1) for x, y in values]
    return dict(before=statistics.mean(before), after=statistics.mean(after),
                delta_pct=statistics.mean(changes), min_pct=min(changes), max_pct=max(changes))


def rows(root):
    """Align the per-round times with already validated cases. Skip warm-up."""
    def lines(name):
        return list(map(json.loads, (root / (name + ".jsonl")).read_text().splitlines()))

    pilot, rounds = lines("pilot"), lines("rounds")
    off = 0
    data = []
    for i, record in enumerate(pilot):
        n = record["result"]["timings"]["rounds"]
        part = rounds[off:off+n]
        require(n > 0 and len(part) == n, "truncated rounds")
        off += n
        if i:
            for r in part:
                require(all(math.isfinite(r[k]) and r[k] >= 0
                            for k in ("round_ms", "verify_ms", "draft_ms")), "invalid round time")
            data.append((record["input_hash"], record["budget"], part))
    require(off == len(rounds), "unclaimed rounds")
    return pilot[1]["unix"], data


def profile(root, arm):
    """Per-side signature for each context. Keep flags and file names private."""
    m = json.loads((root / "manifest.json").read_text())
    require(m["name"] == root.name and arm["arm"] == root.name, "incorrect run name")
    require(arm["measured_swap_kib"] == 0, "system swap-out while measuring")
    return (arm["server_sha256"], arm["host"], arm["hot"], arm["batch"], arm["pages"],
            arm["tail"], sorted(m["models"]), m.get("settings", m.get("env")))


def collect(directory, pairs):
    groups, profiles = defaultdict(list), {}
    seen = set()
    for spec in pairs:
        names = spec.split("/")
        require(len(names) == 2, "expected before/after")
        for name in names:
            require(name and Path(name).name == name and name not in (".", "..")
                    and not (directory / name).is_symlink(), "invalid run name")
            require(name not in seen, "run included twice")
            seen.add(name)
        left, right = (directory / k for k in names)
        proof = compare(left, right)
        ctx = proof["before"]["ctx"]
        signature = (profile(left, proof["before"]), profile(right, proof["after"]))
        require(profiles.setdefault(ctx, signature) == signature, "mixed profiles at one context")
        ta, ra = rows(left)
        tb, rb = rows(right)
        require(ta != tb and math.isfinite(ta) and math.isfinite(tb), "ambiguous run order")
        for case, (ha, ba, a), (hb, bb, b) in zip(proof["cases"], ra, rb, strict=True):
            require(ha == hb and ba == bb and len(a) == len(b) == case["rounds"], "bad alignment")
            groups[ctx, case["prompt"], ba].append((case, ha, ta < tb, a, b))
    return groups


def summarize(key, pairs):
    ctx, prompt, budget = key
    cases, hashes, order, a, b = zip(*pairs, strict=True)
    metrics = {k: spans([(v["before"][k], v["after"][k]) for v in cases]) for k in TIMES}
    output = sum(v["output"] for v in cases)
    latency = []
    for requests in (a, b):
        duration = sorted(r["round_ms"] for req in requests for r in req)
        latency.append(dict(p50_ms=statistics.median(duration),
                            p95_ms=duration[math.ceil(0.95 * len(duration)) - 1],
                            max_ms=duration[-1], ge20_ms=sum(t >= 20 for t in duration)))
    wins = sum(r["verify_ms"] < l["verify_ms"]
               for aa, bb in zip(a, b, strict=True)
               for l, r in zip(aa, bb, strict=True))
    throughput = {side: 1000 * output / sum(v[side]["predicted_ms"] for v in cases)
                  for side in ("before", "after")}
    return dict(ctx=ctx, prompt=prompt, budget=budget, pairs=len(cases), unique_inputs=len(set(hashes)),
                baseline_first=sum(order), candidate_first=len(cases) - sum(order),
                output=output, rounds=sum(v["rounds"] for v in cases), verify_faster=wins,
                tokens_per_second=throughput, round_latency=dict(before=latency[0], after=latency[1]),
                timings=metrics)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("pairs", nargs="+", help="run names in baseline/candidate order")
    args = cli.parse_args()
    evidence = collect(args.directory, args.pairs)
    results = [summarize(k, v) for k, v in sorted(evidence.items())]
    print(json.dumps(results, indent=2, allow_nan=False))
