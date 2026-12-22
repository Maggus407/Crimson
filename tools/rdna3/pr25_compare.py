"""Short A, B and C controls with identical measurement-only hooks and synthetic data."""

import argparse
import os
from pathlib import Path

from pr25_controls import options, plan
from pr25_evidence import delta, parity
from pr25_guard import Guard, signals
from pr25_http import chat, continuation, worker
from pr25_io import append, digest, private
from pr25_profiles import require


def run(a):
    with Guard(
        out=a.out,
        lock=a.lock,
        device=a.drm,
        index=a.index,
        enabled=a.allow_gpu,
        server=a.server,
        model=a.model,
    ) as g:
        env = dict(g.env, CRIMSON_VALIDATION_PAGED_PLE="1")
        baseline = None
        for arm, binary in (("A", a.base), ("B", a.upstream), ("C-off", a.server)):
            g.server = binary.resolve(strict=True)
            out = private(g.out / arm)
            flags = [
                "--ctx",
                "16384",
                "--kv",
                "q8",
                "--seqs",
                "1",
                "--spec",
                "2",
                "--offline",
                "--host",
                "127.0.0.1",
                "--device",
                str(g.index),
            ]
            if arm == "B":
                flags += ["--disk-cache", str(private(out / "cache")), "--disk-cache-gib", "1"]
            pre = plan(g, flags, env, out / "preflight.log", disk=False)
            require(pre["fits"], "baseline not admitted")
            print("starting", arm, flush=True)
            with worker(g, out, flags, env) as c:
                loaded = c.get_meta("loaded")["engine"]
                for k in ("layers", "hot", "chunk", "batch", "xtx_prefill"):
                    require(loaded["placement"][k] == pre[k], "control layout mismatch")
                a0, ids, _ = chat(c, 15360)
                p, m, _ = c.send("A", a0)
                require(p.prompt == ids, "different render")
                turn = continuation(a0, m)
                q, _, stats = c.send("T-live", turn)
                require(stats["cache_n"] > 0, "live miss")
                row = {
                    "id": "extra/compare/" + arm,
                    "sha256": digest(g.server),
                    "prompt": p.meta["prompt"],
                    "output": p.meta["output"],
                    "cache_n": stats["cache_n"],
                    "first_equal": True,
                    "turn_equal": True,
                }
                if baseline is None:
                    baseline = (p, q)
                else:
                    row.update(
                        first_equal=parity(baseline[0], p),
                        turn_equal=parity(baseline[1], q),
                        first_delta=delta(baseline[0], p),
                        turn_delta=delta(baseline[1], q),
                    )
                if arm == "B":
                    p2, _, _ = c.send("A-before-unload", a0, reset=True)
                    require(parity(p, p2), "B divergent baseline")
                    c.event("unload-reload", loaded["worker_epoch"])
                    conv = list((out / "cache").glob("*.conv"))
                    row.update(files=len(conv), export_bytes=sum(x.stat().st_size for x in conv))
                    d, _, s = c.send("T-after-unload", turn)
                    row.update(after_unload=delta(q, d), reload_cache_n=s["cache_n"])
                print(row, flush=True)
                append(g.out / "comparisons.jsonl", row)
                if arm == "C-off":
                    require(row["first_equal"] and row["turn_equal"], "disabled cache changed output")
            require(arm == "B" or not (out / "cache").exists(), "side effect with disk off")


if __name__ == "__main__":
    os.umask(0o077)
    signals()
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--mode", choices=("nightly",), required=True)
    for k in ("--base", "--upstream", "--out"):
        p.add_argument(k, type=Path, required=True)
    run(p.parse_args())
