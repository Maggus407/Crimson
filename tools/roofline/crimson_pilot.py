"""Offline Crimson experiment helper. No GPU, network, subprocess or log writes."""

import argparse
import json
import math
import sys
from pathlib import Path


def check(ok, message):
    if not ok:
        raise ValueError(message)


def seconds(value):
    check(
        type(value) in (float, int) and math.isfinite(value) and value >= 0,
        "expected nonnegative finite duration",
    )
    return value


def count(value):
    check(type(value) is int and value >= 0, "invalid count")
    return value


def audit(data):
    env, *rows, end = data
    check(
        env["type"] == "env"
        and end["type"] == "end"
        and not end.get("error")
        and end.get("summary")
        and rows
        and count(end["rows"]) == len(rows),
        "incomplete endpoint log or failed run",
    )
    run = env["run"]
    check(
        run["runner"] == "bench-endpoint" and not run["two_turn"],
        "only single-turn bench-endpoint is supported",
    )
    warm = run["sampling"]["cache_prompt"]
    check(type(warm) is bool, "missing cache policy")
    names, seeds = run["prompts"], run["seeds"]
    check(
        isinstance(names, list)
        and isinstance(seeds, list)
        and names
        and seeds
        and all(isinstance(n, str) and n for n in names)
        and all(count(s) > 0 for s in seeds)
        and len(set(names)) == len(names)
        and len(set(seeds)) == len(seeds)
        and len(names) * len(seeds) == len(rows),
        "invalid prompt or seed coverage",
    )
    expected = run.get("expected_prompt_tokens")
    if expected is not None:
        check(
            isinstance(expected, list) and len(expected) == len(names),
            "invalid token targets",
        )
    result = []
    for i, name in enumerate(names):
        wall = prefill = repeated = 0.0
        hits = 0
        total = None
        for j, seed in enumerate(seeds):
            r = rows[i * len(seeds) + j]
            check(
                r["type"] == "row"
                and not r.get("error")
                and "turn" not in r
                and r["prompt"] == name
                and count(r["seed"]) == seed
                and not r.get("timings", {}).get("image_n"),
                "unexpected row, order or modality",
            )
            new, cached = count(r["prompt_n"]), count(r["cache_n"])
            if total is None:
                total = new + cached
                check(
                    total and (expected is None or count(expected[i]) == total),
                    "unexpected prompt length",
                )
            check(
                new + cached == total and (warm or cached == 0), "inconsistent prefix"
            )
            elapsed = seconds(r["wall_s"])
            check(elapsed > 0, "empty request duration")
            pf = seconds(r["prompt_ms"]) / 1000
            wall += elapsed
            prefill += pf
            if j and not warm:
                repeated += pf
            if j and warm and new == 1 and cached == total - 1 and cached > 0:
                hits += 1
        result.append(
            {
                "prompt": name,
                "tokens": total,
                "requests": len(seeds),
                "cache_requested": warm,
                "request_wall_s": round(wall, 6),
                "prompt_s": round(prefill, 6),
                "cold_repeat_prompt_s": round(repeated, 6),
                "warm_full_repeats": hits,
                "warm_other_repeats": len(seeds) - 1 - hits if warm else 0,
            }
        )
    return sorted(result, key=lambda a: -a["cold_repeat_prompt_s"])


def plan(manifest, budget):
    """Select complete paired development blocks. Never certify, run or drop a block."""
    seconds(budget)
    check(manifest["mode"] == "development", "planner is for development only")
    blocks = manifest["blocks"]
    check(isinstance(blocks, list) and blocks, "empty blocks")
    ids = set()
    for b in blocks:
        key = b["id"]
        check(
            isinstance(key, str) and key.strip() and key not in ids,
            "invalid or duplicate ID",
        )
        ids.add(key)
        check(b["tier"] in ("required", "probe", "expand"), "invalid tier")
        check(seconds(b["a_s"]) > 0 and seconds(b["b_s"]) > 0, "need both sides")
        seconds(b["overhead_s"])
    selected, deferred = [], []
    used = 0.0
    blocked = False
    for tier in ("required", "probe", "expand"):
        for b in blocks:
            if b["tier"] != tier:
                continue
            cost = seconds(b["a_s"] + b["b_s"] + b["overhead_s"])
            entry = {"id": b["id"], "tier": tier, "estimate_s": cost}
            if blocked or used + cost > budget:
                deferred.append(entry)
                if tier == "required":
                    blocked = True
            else:
                selected.append(entry)
                used += cost
        if tier == "probe" and deferred:
            blocked = True
    return {
        "budget_s": budget,
        "estimated_s": used,
        "selected": selected,
        "deferred": deferred,
        "required_complete": not any(b["tier"] == "required" for b in deferred),
        "decision": "planning_only",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser(
        "audit", help="Inspect complete single-turn JSONL logs"
    ).add_argument("logs", nargs="+", type=Path)
    p = subs.add_parser(
        "plan", help="Fit independent paired blocks in a development budget"
    )
    p.add_argument("manifest", type=Path)
    p.add_argument("--seconds", type=float, required=True)
    args = parser.parse_args()
    if args.action == "plan":
        print(
            json.dumps(
                plan(
                    json.loads(args.manifest.read_text(encoding="utf-8")), args.seconds
                ),
                indent=2,
                allow_nan=False,
            )
        )
        return 0
    failed = False
    seen = set()
    for path in args.logs:
        try:
            stat = path.stat()
            key = stat.st_dev, stat.st_ino
            check(key not in seen, "duplicate input file")
            seen.add(key)
            with path.open(encoding="utf-8") as f:
                groups = audit([json.loads(line) for line in f])
            print(
                json.dumps(
                    {
                        "file": str(path),
                        "groups": groups,
                        "scope": "request times only, not GPU time or guaranteed savings",
                    },
                    allow_nan=False,
                )
            )
        except ERRORS as error:
            failed = True
            print(f"{path}: {error}", file=sys.stderr)
    return 2 if failed else 0


ERRORS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    AttributeError,
    OverflowError,
)
if __name__ == "__main__":
    try:
        sys.exit(main())
    except ERRORS as exc:
        sys.exit(str(exc))
