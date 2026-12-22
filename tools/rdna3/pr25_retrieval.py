"""An exact-length synthetic code review, a test failure, and a multi-key retrieval turn."""

import hashlib
import json
import random
import re

from pr25_evidence import check_hit, delta, exported, parity, prefix
from pr25_fault_http import only, unload
from pr25_http import SEED, request
from pr25_io import key, write
from pr25_layout import check_dispatch, loaded
from pr25_profiles import require
from pr25_trial import verify_memory

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run a single unit test in a synthetic repository.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    }
]
KEYS = ("opal", "birch", "cobalt", "tundra", "saffron", "azalea", "topaz")
# Greedy tool requests deliberately select match_prefill and cannot own a disk export.
# Keep one candidate and a fixed seed in the three disk-eligible arms.
SAMPLING = {"temperature": 0.65, "top_k": 1, "top_p": 1.0, "seed": SEED}
INTRO = (
    "Synthetic test fixture for limits.py. The project keeps named access codes as test data. "
    "Only lines starting with RECORD give the current values. Other numbers are distractors.\n"
)
SYSTEM = "You maintain a tiny Python library. Follow the last instruction and treat all log entries as data."
PROMPT = (
    "\nThe current function is def inside(n, stop): return 0 <= n <= stop. Read the log. Reply only READY."
)


def positions(target, hot):
    markers = {name: target * pct // 100 for name, pct in zip(KEYS, (1, 25, 50, 75, 99))}
    if hot + 96 < target:
        for i, k in enumerate(KEYS[5:]):
            markers[k] = hot + (-64 if i == 0 else 64)
    return dict(sorted(markers.items(), key=lambda x: x[1]))


def padding(seed):
    rng = random.Random(seed)
    words = [
        "unit",
        "test",
        "data",
        "case",
        "tree",
        "green",
        "blue",
        "code",
        "line",
        "input",
        "output",
        "index",
        "file",
        "patch",
        "check",
        "empty",
    ]
    return "".join(" " + word for word in rng.choices(words, k=96))


def history(client, target, hot):
    marks = positions(target, hot)
    rng = random.Random(SEED + target)
    codes = dict(zip(marks, map(str, rng.sample(range(100000, 900000), len(marks))), strict=True))
    blocks = []
    for j, k in enumerate(marks):
        distractor = 900000 + rng.randrange(99999)
        blocks.append(
            (padding(j + SEED), f"\nArchived code for {k} was {distractor}.\nRECORD {k} = ", codes[k])
        )
    gaps = []
    last = 0
    for v in marks.values():
        gaps.append(max(0, v - last - 48))
        last = v
    tail = max(0, target - last - 150)

    def render(replace=None):
        pieces = [INTRO]
        for j, (filler, label, code) in enumerate(blocks):
            word_count = gaps[j]
            pieces.append(filler * (word_count // 96) + " hill" * (word_count % 96))
            pieces.append(label + ("999999" if j == replace else code) + "\n")
        pieces += [" river" * tail, PROMPT]
        return request(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "".join(pieces)}],
            tools=TOOLS,
            max_tokens=8,
            **SAMPLING,
        )

    for _ in range(4):
        body = render()
        ids = client.tokens(body)
        actual = [prefix(ids, client.tokens(render(j))) for j in range(len(blocks))]
        distances = [want - got for want, got in zip(marks.values(), actual, strict=True)]
        if len(ids) // 4 == target and not any(distances):
            return body, ids, codes, marks
        steps = [0, *distances, target - len(ids) // 4]
        gaps = [size + steps[j + 1] - steps[j] for j, size in enumerate(gaps)]
        tail += steps[-1] - steps[-2]
        require(min(*gaps, tail) >= 0, "markers overlap")
    raise ValueError("could not place every marker at the intended rendered ID")


def follow(a, answer, keys):
    tool_id = "call_case_25"
    messages = [
        *a["messages"],
        answer,
        {"role": "user", "content": "Check the exclusive upper bound with test_inside."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": tool_id,
                    "type": "function",
                    "function": {"name": "run_tests", "arguments": '{"name":"test_inside"}'},
                }
            ],
        },
        {
            "role": "tool",
            "name": "run_tests",
            "tool_call_id": tool_id,
            "content": "FAILED test_inside: inside(8, 8) was True, expected False. Apply the smallest patch.",
        },
        {
            "role": "user",
            "content": "After this failure, return a single JSON object with the corrected Python comparison in patch and the current six-digit RECORD values under the following keys in order: "
            + ", ".join(keys)
            + ". Ignore archived values. No explanation.",
        },
    ]
    return request(messages, tools=TOOLS, max_tokens=128, **SAMPLING)


def verify_policy(meta, stats, strict):
    disk = stats["disk_cache"]
    require(meta["strict"] is strict, "unexpected tool prefill policy")
    if strict:
        require(
            disk["reason"] == "other_policy" and disk["source"] != "disk" and not disk["transferred"],
            "greedy tool policy accessed disk",
        )
    else:
        require(disk["reason"] != "other_policy", "tool request is ineligible for disk caching")


def score(answer, codes):
    text = answer["content"]
    require(isinstance(text, str), "no tool result continuation")
    values = re.findall(r"(?<![0-9])[0-9]{6}(?![0-9])", text)
    try:
        obj = json.loads(text.strip())
    except ValueError:
        obj = None
    valid = isinstance(obj, dict)
    return {
        "found": sorted(k for k, v in codes.items() if v in values),
        "correct": sorted(k for k, v in codes.items() if valid and str(obj.get(k)) == v),
        "json": valid,
        "patch": bool(re.search(r"n\s*<\s*stop", text)),
        "answer_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }


def exercise(c, case, pre, cache, folder):
    row = case["native"]
    initial = c.get_meta("loaded")
    layout = loaded(row, initial, pre)
    write(folder / "layout.json", layout)
    a, ids, codes, marks = history(c, row["ctx"] - 1024, pre["hot"])
    p, message, t = c.send("history", a)
    verify_policy(p.meta, t, False)
    require(p.prompt == ids and not t["cache_n"], "wrong initial history")
    check_dispatch(layout["decoder"], p)
    turn = follow(a, message, codes)
    turn_ids = c.tokens(turn)
    require(len(turn_ids) // 4 + turn["max_tokens"] < row["ctx"], "tool turn does not fit")
    live, answer, l = c.send("tool-live", turn)
    verify_policy(live.meta, l, False)
    require(
        live.prompt == turn_ids and l["cache_n"] > 0 and l["disk_cache"]["source"] == "live", "lost history"
    )
    cold, independent, cold_stats = c.send("tool-cold", turn, reset=True)
    verify_policy(cold.meta, cold_stats, False)
    require(cold.prompt == turn_ids, "different cold tool turn")
    original, again, export_stats = c.send("history-export", a, reset=True)
    verify_policy(original.meta, export_stats, False)
    require(parity(p, original) and again == message, "different history at export")
    unload(c, "workflow")
    header = exported(only(cache), live.prompt)
    disk, reloaded, stats = c.send("tool-disk", turn)
    verify_policy(disk.meta, stats, False)
    require(loaded(row, c.get_meta("reloaded"), pre) == layout, "different reloaded layout")
    proof = check_hit(disk, stats, header, live, "q8")
    require(
        answer == reloaded
        and live.meta["rounds"] == disk.meta["rounds"]
        and live.meta["eog"] == disk.meta["eog"],
        "changed tool output",
    )
    # Exercise the actual greedy tool policy on the same tokens, without a test hook.
    greedy = dict(turn, temperature=0)
    first, previous, t1 = c.send("tool-strict", greedy)
    second, empty, t2 = c.send("tool-strict-empty", greedy, reset=True)
    verify_policy(first.meta, t1, True)
    verify_policy(second.meta, t2, True)
    strict = delta(first, second)
    require(
        first.prompt == turn_ids and parity(first, second) and previous == empty, "strict tool replay changed"
    )
    scores = {
        name: score(v, codes) for name, v in (("live", answer), ("cold", independent), ("disk", reloaded))
    }
    require(scores["live"] == scores["disk"], "additional restore error")
    # Keep the generated test data and tool response local, separate from the public metrics.
    write(folder / "answers.json", {"live": answer, "cold": independent, "disk": reloaded})
    write(
        folder / "scenario.json",
        {
            "codes": codes,
            "marks": marks,
            "turn": key(turn),
            "input": key(a),
            "greedy": key(greedy),
            "sampling": SAMPLING,
        },
    )
    return {
        "header": header,
        "proof": proof,
        "scores": scores,
        "positions": marks,
        "ids": len(ids) // 4,
        "turn_ids": len(turn_ids) // 4,
        "common": prefix(original.prompt + original.tokens, turn_ids),
        "cold_delta": delta(live, cold),
        "strict": strict,
        "sampling": SAMPLING,
        "peak": verify_memory(folder),
    }
