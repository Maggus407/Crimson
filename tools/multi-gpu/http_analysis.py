"""Recompute the c110 HTTP comparisons from private evidence. No network or GPU."""

import argparse
import json
from pathlib import Path
from statistics import median

from http_report import report, rows, summary


def paired(runs):
    result = {}
    for case in ("short", "long", "decode"):
        for letter, mode in [("a", "stock"), ("h", "handoff"), ("p", "pipeline")]:
            arm = [runs[f"http{letter}{n}"] for n in range(1, 6)]
            assert all(x["mode"] == mode and x["suite"] == "paired" for x in arm)
            data = [x[case] for x in arm]
            metrics = {k: summary([r[k]["median"] for r in data]) for k in data[0]}
            result[f"{case}_{mode}"] = metrics
            if letter == "a":
                continue
            for key, metric in metrics.items():
                if key == "queue_ms":
                    continue
                ratios = []
                for i, r in enumerate(data, 1):
                    a = runs[f"httpa{i}"][case][key]["median"]
                    b = r[key]["median"]
                    ratios.append(b / a if key == "decode_tps" else a / b)
                metric["paired_gain"] = median(ratios)
                metric["wins"] = sum(x > 1 for x in ratios)
    return result


def trace(logs):
    result = {}
    for letter, mode in [("h", "handoff"), ("p", "pipeline")]:
        vectors = []
        for i in range(1, 6):
            (long,) = [
                r
                for r in rows(logs / f"http{letter}{i}", "rounds")
                if r["prompt_n"] == 19506
            ]
            assert long["predicted_n"] == 256 and len(long["round_ms"]) == 255
            vectors.append(long["decode_ns"])
        # Positional schema of the instrumented build. Field four is a byte count.
        keys = (
            "rank0_fence_ns",
            "rank1_fence_ns",
            "after_fence_ns",
            "before_submit_ns",
            "state_bytes",
            "state_ns",
        )
        result[mode] = dict(
            zip(keys, map(median, zip(*vectors, strict=True)), strict=True)
        )
    return result


def communication(link, rate):
    # Sensitivity analysis only. Assume ideal compute scaling and two synchronizations
    # per layer. Real reductions can overlap, use different transports or fuse work.
    samples = rows(link, "out")
    result = {}
    for source in range(2):
        times = [
            r["elapsed_ns"] / r["copies"] / 1e3
            for r in samples
            if r["bytes"] == 8192 and r["source"] == source
        ]
        assert len(times) == 7
        result[f"isolated_8192B_source{source}_us"] = median(times)
    token = 1e6 / rate
    result.update(
        single_step_us=token,
        break_even_sync_us=(token - token / 2) / 80,
        target_1_5x_sync_us=(token / 1.5 - token / 2) / 80,
    )
    return result


def plateau(base):
    samples = rows(base, "sensors")
    # Skip startup and the unload/reload at the end of the run.
    steady = [s for s in samples if 60 <= s["time"] - samples[0]["time"] <= 1780]
    assert len(steady) > 1500
    size = len(steady) // 4

    def window(group):
        return {
            "rss_mib": summary([s["rss_kib"] / 1024 for s in group]),
            "vram_mib": [
                summary([s["gpu"][i]["vram"] / 2**20 for s in group]) for i in range(2)
            ],
        }

    return {
        "first_quarter": window(steady[:size]),
        "last_quarter": window(steady[-size:]),
    }


def analyze(root, soak=True, agents=True):
    logs = root / "server" / "logs"
    names = ["httpf" + x for x in "ahdsrc"] + [
        f"http{x}{i}" for x in "ahp" for i in range(1, 6)
    ]
    if soak:
        names.append("httpsoak")
    if agents:
        names.extend(["httpctrl", "httpagents"])
    runs = report([logs / name for name in names])
    timing = paired(runs)
    data = {
        "paired": timing,
        "long_trace": trace(logs),
        "communication": communication(
            root / "logs" / "link", timing["decode_stock"]["decode_tps"]["median"]
        ),
        "duo_ratio": runs["httpfr"]["aggregate_tps"]["median"]
        / runs["httpfs"]["aggregate_tps"]["median"],
        "totals": {
            key: sum(r[key] for r in runs.values())
            for key in ["complete", "cancelled", "tokens"]
        },
        "runs": runs,
    }
    if soak:
        data["plateau"] = plateau(logs / "httpsoak")
    return data


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--skip-soak", action="store_true")
    parser.add_argument("--skip-agents", action="store_true")
    options = parser.parse_args()
    print(
        json.dumps(
            analyze(options.root, not options.skip_soak, not options.skip_agents),
            indent=2,
        )
    )
