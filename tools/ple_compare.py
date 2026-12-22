"""Generate and score paired JSONL records for the local A/B PLE comparison."""

import hashlib
import json
import statistics
import time

from ple_cases import generate, judge


def cases():
    for kind, i, prompt, opts, expected in generate():
        body = dict(
            messages=[{"role": "user", "content": prompt}],
            cache_prompt=False,
            temperature=0,
            seed=i + 1,
            max_tokens=384 if kind == "code" else 160,
            thinking_budget_tokens=0,
            **opts,
        )
        yield {
            "key": f"{kind}-{i}",
            "kind": kind,
            "body": body,
            "expected": expected,
            "block": 0 if i < (5 if kind == "reason" else 10) else 1,
        }


def measure(call, case, arm):
    body = case["body"]
    ids = call("/tokenize", body)["tokens"]
    start = time.monotonic()
    response = call("/v1/chat/completions", body)
    elapsed = time.monotonic() - start
    usage = response["usage"]
    timings = response["timings"]
    if len(ids) != usage["prompt_tokens"] or timings["cache_n"] != 0:
        raise ValueError(f"{case['key']}: prompt count mismatch or unexpected cache hit")
    choice = response["choices"][0]
    message = choice["message"]
    passed = choice["finish_reason"] != "length" and judge(case["kind"], body, case["expected"], message)
    return {
        "arm": arm,
        "key": case["key"],
        "kind": case["kind"],
        "passed": passed,
        "wall_s": elapsed,
        "prompt_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "response": response,
    }


def pair(rows):
    by_key = {}
    for row in rows:
        arms = by_key.setdefault(row["key"], {})
        if row["arm"] in arms:
            raise ValueError("duplicate observation")
        arms[row["arm"]] = row
    for key, arms in by_key.items():
        if set(arms) != {"A", "B"}:
            raise ValueError(f"{key}: incomplete pair")
        a, b = arms["A"], arms["B"]
        if a["prompt_sha256"] != b["prompt_sha256"]:
            raise ValueError(f"{key}: prompt differs")
        yield {"key": key, "kind": a["kind"], "A": a, "B": b}


def summarize(pairs):
    summary = {}
    for kind in sorted({p["kind"] for p in pairs}):
        rows = [p for p in pairs if p["kind"] == kind]
        results = {"both": 0, "A": 0, "B": 0, "neither": 0}
        for p in rows:
            a, b = p["A"]["passed"], p["B"]["passed"]
            results["both" if a and b else "A" if a else "B" if b else "neither"] += 1
        summary[kind] = {"results": results}
        for arm in "AB":
            ts = [p[arm]["response"]["timings"] for p in rows]
            metrics = {
                k: [t[k] for t in ts]
                for k in ("prompt_per_second", "predicted_per_second", "predicted_n", "ttft_ms")
            }
            metrics["wall_s"] = [p[arm]["wall_s"] for p in rows]
            values = {k: [min(v), statistics.median(v), max(v)] for k, v in metrics.items()}
            drafts = sum(t["draft_n"] for t in ts)
            accepted = sum(t["draft_n_accepted"] for t in ts)
            values.update(drafts=drafts, accepted=accepted, acceptance=accepted / drafts if drafts else None)
            summary[kind][arm] = values
    return summary
