"""Offline-only helpers for c110. No remote execution or accelerator discovery."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median

from analyze import lines, read

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def simulate(steps, slots, a, b, copy):
    """Two private queues and one shared bus. Retire only after the consumer."""
    left = right = bus = 0
    retired = [0] * slots
    events = []
    for i in range(steps):
        slot = i % slots
        start = max(left, retired[slot])
        left = start + a
        bus = max(bus, left) + copy
        reader = max(right, bus)
        right = reader + b
        retired[slot] = right
        events.append((i, slot, start, left, bus, reader, right))
    return events


def selftest():
    subprocess.run([sys.executable, "-IB", str(HERE / "oracle.py")], check=True)
    for slots in (1, 2, 4):
        for a, b in [(11, 1), (1, 11), (3, 3)]:
            events = simulate(65, slots, a, b, 2)
            for i, slot, start, end, ready, reader, done in events:
                assert start < end < ready <= reader < done
                if i >= slots:
                    assert events[i - slots][-1] <= start
                if i:
                    assert events[i - 1][-1] <= reader
            if slots == 1:
                assert done == 65 * (a + 2 + b)
    env = {
        **os.environ,
        "VK_DRIVER_FILES": os.devnull,
        "VK_ICD_FILENAMES": os.devnull,
        "CARGO_NET_OFFLINE": "true",
    }
    subprocess.run(
        [
            "cargo",
            "test",
            "--release",
            "--offline",
            "--locked",
            "-p",
            "engine",
            "--lib",
            "--features",
            "multi-gpu",
            "decode::multi::",
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    for name in ("guard.py", "fixtures.py"):
        shutil.copyfile(HERE / name, out / name)
    shutil.copy2(args.binary, out / "multi")
    if args.reference:
        shutil.copy2(args.reference, out / "crimson-server")
    subprocess.run(
        [sys.executable, "-IB", "fixtures.py", str(ROOT / "bench/workloads")],
        cwd=out,
        check=True,
    )
    (out / "SHA256SUMS").write_text(
        "".join(f"{sha(p)}  {p.name}\n" for p in sorted(out.iterdir()))
    )


def report_link(root):
    windows = lines(root / "out.jsonl")
    assert len(windows) == 238
    results = []
    for rank in [0, 1]:
        for n in sorted({w["bytes"] for w in windows}):
            part = [w for w in windows if w["source"] == rank and w["bytes"] == n]
            assert len(part) == 7
            t = median(w["elapsed_ns"] / w["copies"] for w in part)
            results.append(
                {
                    "rank": rank,
                    "bytes": n,
                    "median_us": t / 1000,
                    "payload_GBps": n / t,
                    "wait_us": 1e6 * median(w["wait_s"] / w["copies"] for w in part),
                }
            )
    return results


def report(args):
    output = args.out
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    for run in sorted(args.logs.iterdir()):
        if not run.is_dir() or not (run / "command.json").exists():
            continue
        command = json.loads((run / "command.json").read_text())
        folder = output / run.name
        folder.mkdir()
        manifest = {p.name: sha(p) for p in run.iterdir() if p.is_file()}
        kit = dict(
            line.split("  ", 1)[::-1]
            for line in (run / "kit.sha256").read_text().splitlines()
        )
        assert kit[command["source"]] == manifest["input.jsonl"]
        manifest["kit"] = kit
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
        trace = (run / "trace").read_text()
        plan = {
            "program": command["program"],
            "chunk": command["chunk"],
            "audit": command["audit"],
            "caps": command.get("caps", ""),
            "admission": [s for s in trace.splitlines() if s.startswith("rank=")],
        }
        (folder / "plan.json").write_text(json.dumps(plan, indent=2))
        if command.get("probe"):
            assert (run / "done.json").is_file() and "weights=" not in trace
            result = {"rejected": command["expect_rejection"]}
        elif command["program"][0] == "./crimson-server":
            result = {
                "reference_tokens": [
                    len(row["ids"]) for row in lines(run / "tokens.jsonl")
                ]
            }
        elif command["program"][1] == "link":
            result = report_link(run)
        else:
            signature, result = read(run)
            (folder / "correctness.json").write_text(
                json.dumps(
                    {
                        "per_request": signature[-1],
                        "check": "trace, positions and commits only. Use analyze.py for cross-run parity.",
                    }
                )
            )
        (folder / "summary.json").write_text(json.dumps(result, indent=2))
    print("Summaries", output)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("selftest").add_argument("--offline", action="store_true")
    prep = sub.add_parser("prepare")
    prep.add_argument("--offline", action="store_true")
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--binary", type=Path, required=True)
    prep.add_argument("--reference", type=Path)
    out = sub.add_parser("report")
    out.add_argument("--logs", type=Path, required=True)
    out.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "selftest":
        selftest()
    elif args.action == "prepare":
        prepare(args)
    else:
        report(args)
