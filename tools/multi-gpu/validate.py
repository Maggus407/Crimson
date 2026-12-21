"""Reproduce the cross-run checks for the December R9700 experiment."""

import argparse
import json
from pathlib import Path
from statistics import median

from analyze import compare, lines, read
from paired import report
from run import report_link


def validate(log):
    def group(*names):
        return compare([log / name for name in names])

    groups = [
        group("s1", "p1"),
        group("se1", "pe1", "ce1"),
        group("se2", "pe2"),
        group("ss2", "ps2"),
        group("sv2", "pv2", "finala", "finalb"),
        group("ca2", "cb2", "cc2", "cd2", "ce2", "cf2"),
        group("park1", "park2", "park3"),
        group("ctx1", "ctx2"),
        group("wide1", "wide2"),
        group("few1", "few2"),
        group("more1", "more2"),
    ]
    for name in ("park1", "park2", "park3"):
        sig, _ = read(log / name)
        assert sig[-1][1] == sig[-1][4]  # Uninterrupted and resumed warm turn
    for name in ("refa", "refb"):
        ref = log / name
        assert (ref / "input.jsonl").read_bytes() == (
            log / "finalb" / "input.jsonl"
        ).read_bytes()
        assert "prefill chunk 1024, expert batch 1024" in (ref / "trace").read_text()
        answers = lines(log / "finalb" / "out.jsonl")[1:]
        for row, a in zip(lines(ref / "tokens.jsonl"), answers, strict=True):
            assert row["prompt_n"] == a["prompt"] and row["ids"] == a["ids"]
    names = ["b1", "d1", "d2", "b2", "b3", "d3", "d4", "b4", "b5", "d5"]
    pairs = report([log / n for n in names])
    confirmation = report([log / ("v" + n) for n in names])
    group("b1", "vb1")
    for i in range(1, 10):
        p = log / f"cap{i}"
        t = (p / "trace").read_text()
        assert "weights=" not in t and ("device: need" in t) == (i == 9)
        assert json.loads((p / "done.json").read_text())["status"] == "passed"
    for r in groups:
        print(
            ",".join(x["name"] for x in r),
            r[0]["hash_count"],
            "hashes",
            sum(row["tokens"] for row in r[0]["rows"] if row),
            "tokens",
        )
    for mode in ("single", "pipeline"):
        runs = [r for r in pairs["runs"] if r["mode"] == mode]
        print(
            mode,
            "max sampled VRAM MiB",
            [round(max(r["peak_mib"][i] for r in runs)) for i in (0, 1)],
            "max RSS MiB",
            round(max(r["rss_mib"] for r in runs)),
            "median load ms",
            median(r["loaded_ms"] for r in runs),
        )
    return {
        "groups": groups,
        "paired": pairs,
        "confirmation": confirmation,
        "link": report_link(log / "link"),
    }


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    opt.out.write_text(json.dumps(validate(opt.logs), indent=2) + "\n")
