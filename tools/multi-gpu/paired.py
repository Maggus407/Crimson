"""Report alternating pairs from one kit. Two warm-ups are excluded."""

import argparse
import itertools
import json
from pathlib import Path
from statistics import median

from analyze import compare


def report(paths):
    if not __debug__:
        raise SystemExit("assertions required")
    assert len(paths) % 2 == 0 and len(paths) >= 2
    assert len({p.resolve() for p in paths}) == len(paths)
    assert len({(p / "kit.sha256").read_bytes() for p in paths}) == 1
    meta = [json.loads((p / "command.json").read_text()) for p in paths]
    assert all(not int(m["audit"]) and not int(m["delay"]) for m in meta)
    assert all(a["time"] < b["time"] for a, b in itertools.pairwise(meta))
    data = compare(paths)
    single = []
    dual = []
    for i in range(0, len(data), 2):
        a, b = data[i : i + 2]
        if i % 4:
            a, b = b, a
        assert (a["mode"], b["mode"]) == ("single", "pipeline")
        single.append(a)
        dual.append(b)
    for mode in ("single", "pipeline"):
        settings = {tuple(m["program"]) for m in meta if m["program"][1] == mode}
        assert len(settings) == 1
    rows = []
    for j in range(2, len(data[0]["rows"])):
        one = [r["rows"][j] for r in single]
        two = [r["rows"][j] for r in dual]
        saved = [x["first_ms"] - y["first_ms"] for x, y in zip(one, two, strict=True)]

        def summarize(group, idx=j):
            return {
                k: median(r["rows"][idx][k] for r in group)
                for k in (
                    "first_ms",
                    "pf_ms",
                    "pf_tps",
                    "decode_tps",
                    "wall_ms",
                    "overlap_ms",
                    "handoff_cpu_ms",
                    "tokens",
                )
            }

        row = {
            "prompt": one[0]["prompt"],
            "pairs": len(one),
            "single": summarize(single),
            "pipeline": summarize(dual),
            "first_saved_ms": median(saved),
            "mad_ms": median(abs(x - median(saved)) for x in saved),
            "wins": sum(x > 0 for x in saved),
            "speedup": median(
                x["first_ms"] / y["first_ms"] for x, y in zip(one, two, strict=True)
            ),
        }
        rows.append(row)
    return {"runs": data, "pairs": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    res = report(args.paths)
    print(json.dumps(res["pairs"], indent=2))
    if args.out:
        args.out.write_text(json.dumps(res, indent=2) + "\n")
