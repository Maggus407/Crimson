"""One integrated replica server versus two stock loopback processes."""

import concurrent.futures
import json
import os
import socket
import time
from pathlib import Path

UUIDS = ["00000000-0500-0000-0000-000000000000", "00000000-8500-0000-0000-000000000000"]


def program(mode, base, chunk, cut, device):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [
        "./stock" if mode == "stock" else "./server",
        "--offline",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--preload",
        "--ctx",
        "131072",
        "--seqs",
        "1",
        "--spec",
        "0",
        "--kv",
        "q8",
        "--prefill",
        "f16",
        "--no-suffix",
        "--park",
        "0",
        "--round-log",
        str(base / "rounds.jsonl"),
        "--test-token-log",
        str(base / "tokens.jsonl"),
    ]
    if mode in ("stock", "single"):
        cmd += ["--device", str(device)]
    else:
        cmd += [
            "--parallel-mode",
            mode,
            "--devices",
            ",".join(reversed(UUIDS)),
        ]
        if mode != "replica":
            cmd += ["--layer-cut", cut]
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PF_", "MG_", "RAYON_", "KV_"))
    }
    env.update(PF_MAX_TOK=chunk, RAYON_NUM_THREADS="6")
    return port, cmd, env


def exercise(ports, base, query, small, save):
    for port in ports:
        for _ in range(160):
            try:
                if small(port, "/health")["loaded"]:
                    break
            except ConnectionRefusedError:
                pass
            time.sleep(0.25)
        else:
            raise TimeoutError("no loaded model")
        (base / f"models-{port}.json").write_text(json.dumps(small(port, "/v1/models")))
    inputs = json.loads(Path("requests.json").read_text())

    def send(index, tag):
        key = "decode" if tag.startswith("duo") else tag
        return query(ports[index % len(ports)], base, tag, inputs[key])

    with concurrent.futures.ThreadPoolExecutor(3) as pool:

        def together(keys):
            start = time.monotonic_ns()
            jobs = [pool.submit(send, i, k) for i, k in keys]
            rows = [j.result() for j in jobs]
            return {
                "wall_ns": time.monotonic_ns() - start,
                "tokens": sum(
                    r["timings"]["predicted_n"] for r in rows if not r["cancelled"]
                ),
            }

        for tag in ("warm1", "warm2"):
            together([(0, tag), (1, tag)])
        for i in range(5):
            pair = together([(0, "duoA"), (1, "duoB")])
            save(base / "duo.jsonl", {"pair": i, **pair})
        for i in range(3):
            # Two helpers share the other server. The integrated worker
            # assigns jobs dynamically from its shared queue.
            batch = together([(0, "long"), (1, "short"), (1, "decode")])
            save(base / "agents.jsonl", {"batch": i, **batch})
        together([(0, "interrupt"), (1, "short")])
        send(0, "warm")
        send(0, "follow")
    for port in ports:
        assert small(port, "/health")["pending"] == 0
        small(port, "/unload", True)
        assert not small(port, "/health")["loaded"]
