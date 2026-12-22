"""Exercise both lazy admission checks. No request can bypass refusal."""

import argparse
import os
from pathlib import Path

from pr25_controls import options, plan
from pr25_guard import Guard, signals
from pr25_http import request, worker
from pr25_io import digest, private, write
from pr25_profiles import require
from pr25_switch import deny


def test(a):
    with Guard(
        out=a.out,
        lock=a.lock,
        device=a.drm,
        index=a.index,
        enabled=a.allow_gpu,
        server=a.server,
        model=a.model,
    ) as g:
        folder = private(g.out / "probe")
        cache = private(folder / "unused")
        row = {
            "id": "fault/http/refusal",
            "mode": a.mode,
            "build": digest(a.server),
            "expected": "two 503s at each check, unloaded and healthy with load_refused",
        }
        write(folder / "attempt.json", row)
        args = [
            "--ctx",
            "16384",
            "--kv",
            "q8",
            "--seqs",
            "1",
            "--spec",
            "2",
            "--device",
            str(g.index),
            "--offline",
            "--host",
            "127.0.0.1",
            "--host-expert-layers",
            "0",
        ]
        env = dict(g.env, CRIMSON_VALIDATION_PAGED_PLE="1")
        original = plan(g, args, env, folder / "normal.log", disk=False)
        tight = plan(g, args + ["--vram-cap-mib", "19456"], env, folder / "tight.log", disk=False)
        require(
            original["fits"] and not tight["fits"] and tight["short_bytes"]["device"] > 0,
            "unexpected layout prior to pressure",
        )
        with worker(g, folder, args, env, preload=False) as c:
            epoch = c.get_meta("epoch")["engine"]["worker_epoch"]
            body = request([{"role": "user", "content": "Print only the word blue."}], max_tokens=1)
            proof = deny(c, cache, body, 19456, epoch)
        flags = [v["health"].get("load_refused", False) for v in proof]
        success = flags == [True] * 4
        print(row["id"], [v["code"] for v in proof], "load_refused", flags, flush=True)
        write(folder / "result.json", dict(row, status="PASS" if success else "FAIL", attempts=proof))
        require(success, "health did not expose a failed admission")


if __name__ == "__main__":
    os.umask(0o077)
    signals()
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--mode", required=True, choices=["nightly"])
    p.add_argument("--out", required=True, type=Path)
    test(p.parse_args())
