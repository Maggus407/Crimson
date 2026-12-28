"""Probe two independent 512K slots on a fresh local server, then replay both."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import needle_cases as nc
from long_quality import Local


def cases(size):
    lines, cpt = nc.haystack()
    for index, depth in [(10, 0.15), (11, 0.86)]:
        job = nc.case(lines * 3, cpt, size, "const", depth, "none", index)
        prompt = f"Archive {index}\n" + job["prompt"]
        yield {
            "model": "amd-engine",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0,
            "seed": 1,
            "cache_prompt": True,
        }, job["secrets"][0]


def check(response, expected, size, warm):
    timing = response["timings"]
    tokens = response["usage"]["prompt_tokens"]
    cached = timing["cache_n"]
    answer = response["choices"][0]["message"]["content"].strip()
    if abs(tokens - size) > size * 0.03 or timing["prompt_n"] + cached != tokens:
        raise ValueError(f"unexpected prompt length or accounting: {tokens}, cached {cached}")
    if answer not in (expected, f"**{expected}**", f"`{expected}`"):
        raise ValueError(f"expected {expected}, received {answer!r}")
    if (warm and cached < tokens - 2048) or (not warm and cached):
        raise ValueError(f"unexpected cache reuse: {cached} of {tokens}, warm={warm}")
    return dict(tokens=tokens, cached=cached, answer=answer, warm=warm,
                prefill=timing["prompt_per_second"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tokens", type=int, default=475000)
    args = parser.parse_args()
    if not 10000 <= args.tokens <= 500000:
        parser.error("choose 10000 to 500000 approximate tokens per sequence")
    api = Local(args.port)
    engine = api.send("/v1/models")["data"][0]["meta"]["engine"]
    if engine["seqs"] != 2 or engine["seq_ctx"] != 524288 or engine["park"] != 0:
        parser.error("use --ctx 524288 --experimental-context --seqs 2 --park 0")
    jobs = list(cases(args.tokens))
    cold = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for warm in (False, True):
            pending = [pool.submit(api.send, "/v1/chat/completions", body)
                       for body, _ in jobs]
            for index, (future, (_, expected)) in enumerate(zip(pending, jobs)):
                row = check(future.result(), expected, args.tokens, warm)
                if warm and row["answer"] != cold[index]:
                    raise ValueError("answer changed on replay")
                if not warm:
                    cold.append(row["answer"])
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
