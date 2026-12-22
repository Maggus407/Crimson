"""Short gated controls before any HTTP restore. Synthetic data only."""

import argparse
import json
import os
import random
import time
from pathlib import Path

from pr25_budget import check
from pr25_guard import Guard, signals
from pr25_io import append, digest, private, write
from pr25_profiles import GIB, MIB, require

TESTS = {
    "device": ["device_and_budgets", "upload_download_all_heaps", "arena_alignment", "axpy_and_subgroups"],
    "load": ["upload_and_verify_all"],
    "matvec": ["matvec_all_types"],
    "moe": ["moe_vs_reference"],
    "window": ["window_vs_steps"],
    "spec_parity": ["greedy_depths"],
    "engine": [
        "spec::session::disk::tests::disk_roundtrip",
        "spec::session::disk::tests::faults::window_refusal_and_corrupt_import",
    ],
}


def plan(g, args, env, log, *, disk=True, generic=False):
    """Call the actual server with the exact startup flags, before any upload."""
    cmd = [g.server, *args, "--print-plan"]
    rc, text = g.run(cmd, env, log, timeout=240, accepted=(0, 2))
    plans = [json.loads(line) for line in text.splitlines() if line.startswith('{"snapshot":')]
    require(len(plans) == 1, "missing or ambiguous planner output")
    p = plans[0]
    require(p["snapshot"]["name"].split(" (")[0] in g.name, "wrong planned GPU")
    cap = int(args[args.index("--vram-cap-mib") + 1]) * MIB if "--vram-cap-mib" in args else None
    fits = check(p, cap=cap, generic=generic)
    require(fits == (rc == 0), "unexpected plan exit")
    if disk and fits:
        require(p["disk_cache"]["requested"], "disk check missing")
    if env.get("CRIMSON_VALIDATION_PAGED_PLE") == "1":
        require(
            p["validation"]["pageable_ple"] and p["buffers"]["ple_mapping"] == GIB,
            "pageable working set not active",
        )
    write(log.with_suffix(".json"), p)
    return p


def synthetic(base):
    rng = random.Random(20261221)
    words = [
        "valley",
        "night",
        "forest",
        "bright",
        "road",
        "river",
        "blue",
        "green",
        "cat",
        "stone",
        "garden",
        "gate",
        "lamp",
    ]
    for name, n in (("long", 2600), ("novel", 280), ("copy", 160)):
        text = " ".join(rng.choices(words, k=n)) if name != "copy" else " ".join(words) * 12
        (base / (name + ".txt")).write_text("Repeat only the last eight words.\n" + text)
    write(
        base / "qwen-toolcall.json",
        {
            "messages": [{"role": "user", "content": "Look up city Echo."}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "description": "Lookup by city",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
        },
    )


def control(a):
    out = private(a.out)
    inputs = private(out / "synthetic")
    synthetic(inputs)
    with Guard(
        out=out, lock=a.lock, device=a.drm, index=a.index, enabled=a.allow_gpu, server=a.server, model=a.model
    ) as g:
        env = dict(
            g.env,
            CRIMSON_VALIDATION_PAGED_PLE="1",
            KV_Q8="1",
            PF_F16="1",
            AMD_ENGINE_WORKLOADS=str(inputs),
            PF_MAX_TOK="1024",
            PF_BATCH_TOK="0",
        )
        for spec in ("16384", "65536", "131072"):
            flags = [
                "--ctx",
                spec,
                "--kv",
                "q8",
                "--seqs",
                "1",
                "--spec",
                "2",
                "--disk-cache",
                str(out / "unused"),
            ]
            p = plan(g, flags, env, out / f"control-{spec}.log")
            print("plan", spec, p["fits"], p.get("error"), p["need"], flush=True)
            require(p["fits"] and not (out / "unused").exists(), "control capacity or side effect")
        for name, tests in list(TESTS.items())[list(TESTS).index(a.start) :]:
            t = time.monotonic()
            cmd = [a.bin / name, "--ignored", "--nocapture", "--test-threads=1", "--exact", *tests]
            print("start", name, flush=True)
            rc, text = g.run(cmd, env, out / (name + ".log"), timeout=1800, accepted=(0, 101))
            ok = (
                rc == 0
                and f"test result: ok. {len(tests)} passed;" in text
                and all(f"test {test} ..." in text for test in tests)
            )
            if name == "load":
                ok &= "verified 911 tensors" in text and "mismatches []" in text
            if name == "window":
                ok &= "positions differing from plain decoding: 0" in text
            row = {
                "id": "extra/controls/" + name,
                "passed": ok,
                "seconds": time.monotonic() - t,
                "build": digest(a.bin / name),
                "server": digest(a.server),
                "tests": tests,
            }
            append(out / "controls.jsonl", row)
            print(row, flush=True)
            require(ok, "failed control " + name)
            if a.until == name:
                break
        g.preflight()


def options(parser):
    parser.add_argument("--allow-gpu", action="store_true", required=True)
    parser.add_argument("--drm", required=True)
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--server", type=Path, required=True)


if __name__ == "__main__":
    os.umask(0o077)
    signals()
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--mode", choices=("nightly",), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bin", type=Path, required=True)
    p.add_argument("--start", choices=TESTS, default="device")
    p.add_argument("--until", choices=TESTS, default="engine")
    control(p.parse_args())
