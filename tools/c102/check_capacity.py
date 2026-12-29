"""Offline checks for C102 boundary, append, cancellation and retry records."""
import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_xtx as xtx
from check_xtx import require

FILES = (xtx.FILES - {"pilot.jsonl"}) | {"load.json", "capacity-plan.json", "capacity.jsonl"}
CONTEXT = {500000: 524288, 655360: 786432, 1000000: 1048576}


def check_cases(records, n, ctx):
    require(CONTEXT.get(n) == ctx, "unknown capacity profile")
    names = ["overflow", "cold", "handoff", "append"]
    boundary = n != 655360
    if boundary:
        names += ["rejected", "rejected", "limit"]
    require([x["case"] for x in records] == names + ["disconnect", "resume"], "case order")
    for x in records:
        if x["case"] in ("overflow", "rejected"):
            err = x["error"]
            require(err["code"] == 400 and err["type"] == "exceed_context_size_error",
                    "unexpected rejection")
    if boundary:
        require([r["tokens"] for r in records[4:7]] == [ctx, ctx+1, ctx-1], "boundary probes")
        require(records[6]["usage"]["completion_tokens"] == 1
                and records[6]["usage"]["total_tokens"] == ctx, "last position")
    cold, append, cut, resume = records[1], records[3], records[-2], records[-1]
    require(cold["tokens"] == resume["tokens"] == n, "archive length")
    require(cold["timings"]["cache_n"] == 0, "first request must be cold")
    require(append["timings"]["cache_n"] >= n, "append lost archive")
    require(0 < cut["partial"] < n and 0 <= cut["cancel_ms"] <= 12000, "invalid cancellation")
    require(resume["common"] == cut["partial"] + 1, "wrong retry prefix")
    for key in ("answer", "request", "rendered", "ids", "scores"):
        require(cold[key] == resume[key], "retry drift in " + key)
    for r in (cold, append, resume):
        require(r["stop"] == "stop" and r["answer"].strip(), "incomplete response")
        require(0 <= r["timings"]["cache_n"] <= r["timings"]["prefix_n"] <= r["common"],
                "inconsistent prefix")
        require(r["correct"] == r["scores"].count("correct"), "inconsistent recall")


def handoffs(log, records, n, pages, hot):
    start = re.findall(r"^sweep begin pinned=true pages=(\d+) hot=(\d+) total=(\d+)$", log, re.M)
    end = [int(x) for x in re.findall(r"^sweep handoff positions=(\d+) ns=", log, re.M)]
    total = n - 1
    limit = min(pages * 2048, total)
    require(start == [(str(pages), str(hot), str(total))] * 3, "missing or extra sweep")
    require(end == [limit, records[-2]["partial"], limit] and 0 < end[1] < limit,
            "incomplete or uncancelled handoff")
    h = records[2]
    require(h["decode_at"] == h["prefill"] == total and h["sweep"] == limit, "sweep length")
    require(divmod(total, 8192) == (h["full_batches"], h["rest"]), "incorrect batch geometry")
    return end


def check_tokens(records, tokens, rounds, ctx):
    completed = [q for q in records if "timings" in q]
    require(len(tokens) == len(completed) + 1 and tokens[0] == tokens[-1], "retry tokens")
    require(tokens[-2] == dict(seed=1, prompt_n=records[1]["tokens"], ids=[]),
            "disconnect must have no output")
    offset = 0
    for t, r in zip(tokens[:-2] + tokens[-1:], completed, strict=True):
        usage, times, count = r["usage"], r["timings"], len(t["ids"])
        n = r["tokens"]
        cached = times["cache_n"]
        require(0 <= cached < n and cached == usage["prompt_tokens_details"]["cached_tokens"],
                "cached count")
        require(n == usage["prompt_tokens"] == cached + times["prompt_n"] == t["prompt_n"],
                "prompt count")
        require(0 < count == usage["completion_tokens"] == times["predicted_n"], "answer count")
        require(n + count == usage["total_tokens"] <= ctx, "length exceeds context")
        batch = rounds[offset:offset+times["rounds"]]
        require(batch and len(batch) == times["rounds"] and batch[0]["pos"] == n - 1,
                "missing first or last round")
        require(all(q["seed"] == t["seed"] == 1 and q["prompt_n"] == n for q in batch),
                "round alignment")
        offset += len(batch)
    require(offset == len(rounds), "unclaimed rounds")


def inspect(root):
    def data(name):
        return json.loads((root / (name + ".json")).read_text())

    def lines(name):
        return list(map(json.loads, (root / (name + ".jsonl")).read_text().splitlines()))

    swap = xtx.verify_files(root, files=FILES)
    m, plan, seal = data("manifest"), data("plan"), data("success")
    log = (root / "server.log").read_text()
    env, ctx, n = m["env"], m["ctx"], m["tokens"]
    pages = int(env["PF_KV_SWEEP_PAGES"])
    budget = data("capacity-plan")
    require((ctx, n, pages) == (budget["ctx"], budget["rendered"], budget["pages"]), "budget")
    require(all(budget[k + "_budget_margin"] >= 0 for k in ("device", "ram", "host")),
            "insufficient memory")
    meta = data("models")["data"][0]["meta"]["engine"]
    host = xtx.checks(m, plan, meta, log)
    tail = xtx.overlay(log, env, plan)
    if env.get("CRIMSON_EK_BUDGET") == "1":
        plans = [json.loads(s.removeprefix("engine: placement ")) for s in log.splitlines()
                 if s.startswith("engine: placement ")]
        require(len(plans) == 1 and plans[0]["layers"] == plan["layers"]
                and plans[0]["expert_budget"]["margin"] >= 0, "live budget changed")
    # Use the end of preload as a conservative lower bound on the first request.
    first = seal["finished"] - seal["elapsed"] + data("load")["seconds"]
    require(math.isfinite(first), "invalid load time")
    health = xtx.usage(m, plan, lines("usage"), first * 1e9, swap)
    records, tokens, rounds = lines("capacity"), lines("tokens"), lines("rounds")
    check_cases(records, n, ctx)
    check_tokens(records, tokens, rounds, ctx)
    ends = handoffs(log, records, n, pages, plan["hot"])
    copies = xtx.joined(log, env, completed=ends)
    evidence = []
    for r in records:
        # Cancellation timing, the interrupted position and the physical
        # handoff can differ. The logical prompt and answer cannot.
        evidence.append({k: r.get(k) for k in (
            "case", "request", "rendered", "ids", "tokens", "facts", "error", "answer",
            "stop", "correct", "exact", "usage", "scores", "valid", "decode_at")})
    decisions = [{k: v for k, v in q.items() if not k.endswith("_ms") and k != "t"} for q in rounds]
    summary = dict(arm=root.name, ctx=ctx, prompt=n, host=host, hot=plan["hot"], pages=pages,
                   tail=tail, joined_h2d=copies, rounds=len(rounds), cancel_ms=records[-2]["cancel_ms"],
                   interrupted=ends[1], append_cache=records[3]["timings"]["cache_n"],
                   output=sum(len(t["ids"]) for t in tokens), final_position=n != 655360,
                   recall=[r["correct"] for r in records if "scores" in r],
                   questions=len(records[1]["scores"]), **health)
    return summary, (ctx, sorted(m["models"]), evidence, tokens, decisions)


def compare(paths):
    reference = None
    results = []
    seen = set()
    for path in paths:
        require(path.resolve() not in seen, "run included twice")
        seen.add(path.resolve())
        summary, evidence = inspect(path)
        if reference is None:
            reference = evidence
        require(reference == evidence, "different capacity, model, cases, tokens or decisions")
        results.append(summary)
    require(len(results) >= 2, "need a reference and at least one candidate")
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs="+", type=Path)
    print(json.dumps(compare(cli.parse_args().paths), indent=2, allow_nan=False))
