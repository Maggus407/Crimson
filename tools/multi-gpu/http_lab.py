"""Loopback-only c110 server checks. No rental or connection management."""

import collections
import concurrent.futures
import fcntl
import http.client
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import guard
from http_agents import UUIDS, exercise, program

LOCK = threading.Lock()


def save(path, obj):
    with LOCK, path.open("a") as out:
        print(json.dumps(obj, ensure_ascii=False), file=out)


def dial(port, method, url, payload=None):
    con = http.client.HTTPConnection("127.0.0.1", port, timeout=100)
    try:
        con.request(
            method,
            url,
            json.dumps(payload) if payload else None,
            {"Content-Type": "application/json"},
        )
        response = con.getresponse()
        if response.status != 200:
            raise RuntimeError((url, response.status, response.read()[:320]))
        return con, response
    except BaseException:
        con.close()
        raise


def small(port, url, post=False):
    con, r = dial(port, "POST" if post else "GET", url)
    try:
        return json.loads(r.read())
    finally:
        con.close()


def query(port, base, tag, request):
    begin = time.monotonic_ns()
    payload = {**request}
    interrupt = payload.pop("cancel_after", None)
    con, r = dial(port, "POST", "/v1/chat/completions", payload)
    stamps = []
    chunks = []
    first_content = None
    timing = None
    done = False
    try:
        if payload["stream"]:
            for line in r:
                if not line.startswith(b"data:"):
                    continue
                if line.strip() == b"data: [DONE]":
                    done = True
                    break
                msg = json.loads(line[5:])
                if "error" in msg:
                    raise ValueError(msg["error"])
                if "timings" in msg:
                    timing = msg["timings"]
                for c in msg.get("choices", []):
                    d = c.get("delta", {})
                    if not any(
                        d.get(k)
                        for k in (
                            "content",
                            "reasoning_content",
                            "reasoning",
                            "tool_calls",
                        )
                    ):
                        continue
                    t = time.monotonic_ns() - begin
                    chunks.append(d)
                    stamps.append(t)
                    if first_content is None and d.get("content"):
                        first_content = t
                if interrupt and len(stamps) >= interrupt:
                    break
        else:
            msg = json.loads(r.read())
            chunks = [msg["choices"][0]["message"]]
            timing = msg["timings"]
            done = True
    finally:
        r.close()
        con.close()
    wall = time.monotonic_ns() - begin
    if not interrupt:
        assert done and timing and timing["predicted_n"] > 0
    else:
        assert not done and len(stamps) >= interrupt
    row = {
        "case": tag,
        "first_content_ns": first_content,
        "stamps": stamps,
        "wall_ns": wall,
        "chunks": chunks,
        "timings": timing,
        "cancelled": bool(interrupt),
    }
    save(base / "requests.jsonl", row)
    return row


def suite(port, base, suite_name):
    for _ in range(160):
        try:
            if small(port, "/health")["loaded"]:
                break
        except ConnectionRefusedError:
            pass
        time.sleep(0.25)
    else:
        raise TimeoutError("no loaded model")
    (base / "models.json").write_text(json.dumps(small(port, "/v1/models")))
    inputs = json.loads(Path("requests.json").read_text())

    def send(key):
        return query(port, base, key, inputs[key])

    for key in ["warm1", "warm2"]:
        send(key)
    if suite_name == "paired":
        for key in ["short", "long", "decode"]:
            send(key)
    elif suite_name == "duo":

        def pair(tag):
            return query(port, base, tag, inputs["decode"])

        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            for i in range(5):
                start = time.monotonic_ns()
                rows = list(pool.map(pair, ["duoA", "duoB"]))
                save(
                    base / "duo.jsonl",
                    {
                        "pair": i,
                        "wall_ns": time.monotonic_ns() - start,
                        "tokens": sum(r["timings"]["predicted_n"] for r in rows),
                    },
                )
    elif suite_name == "smoke":
        for key in [
            "short",
            "long",
            "decode",
            "sample",
            "budget",
            "stop",
            "tool",
            "warm",
            "follow",
            "interrupt",
            "short",
        ]:
            send(key)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            list(pool.map(send, ["race1", "race2"]))
        small(port, "/unload", True)
        assert not small(port, "/health")["loaded"]
        send("reload")
    elif suite_name == "soak":
        start = time.monotonic()
        cycle = 0
        while time.monotonic() - start < 1800:
            for key in [
                "short",
                "warm",
                "follow",
                "sample",
                "stop",
                "long",
                "tool",
                "interrupt",
                "race1",
                "race2",
                "decode",
            ]:
                send(key)
                if time.monotonic() - start >= 1800:
                    break
            cycle += 1
            for _ in range(50):
                state = small(port, "/health")
                if not state["pending"]:
                    break
                time.sleep(0.1)
            assert state["loaded"] and state["pending"] == 0
            save(
                base / "cycles.jsonl",
                {"seconds": time.monotonic() - start, "cycle": cycle, **state},
            )
        small(port, "/unload", True)
        assert not small(port, "/health")["loaded"]
        send("reload")
    else:
        raise ValueError("unknown suite")
    assert small(port, "/health")["loaded"]
    small(port, "/unload", True)
    assert not small(port, "/health")["loaded"]


def main(lock):
    if not __debug__:
        raise SystemExit("assertions required")
    name, mode, suite_name, limit, cut, chunk = sys.argv[1:]
    assert re.fullmatch("[a-z0-9-]+", name)
    assert mode in (
        "stock",
        "single",
        "pipeline",
        "layer",
        "handoff",
        "replica",
        "servers",
    )
    assert suite_name in ("smoke", "paired", "soak", "duo", "agents")
    if mode == "servers" or suite_name == "agents":
        assert suite_name == "agents" and mode in ("replica", "servers")
    deadline = min(float(Path("../deadline").read_text()), float(limit))
    assert deadline - time.time() > (1900 if suite_name == "soak" else 90)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for _ in range(20):
        initial = guard.sample()
        if all(g["busy"] == 0 for g in initial["gpu"]):
            break
        time.sleep(1)
    else:
        raise RuntimeError("busy GPUs")
    info = subprocess.check_output(
        ["vulkaninfo", "--summary"], text=True, stderr=subprocess.DEVNULL
    )
    for i, uuid in enumerate(UUIDS):
        gpu = info.split(f"GPU{i}:")[1].split(f"GPU{i + 1}:")[0]
        assert "Radeon AI PRO R9700 (RADV GFX1201)" in gpu and uuid in gpu
    model = Path(os.environ["AMD_ENGINE_MODEL"])
    assert (
        model.stat().st_size == 20516282464
        and Path(str(model).replace("00001-of", "00002-of")).stat().st_size
        == 11520258240
    )
    base = Path("../logs") / name
    base.mkdir()
    jobs = []
    if mode == "servers":
        for device in [1, 0]:
            child = base / str(device)
            child.mkdir()
            jobs.append(program("stock", child, chunk, cut, device))
    else:
        jobs.append(program(mode, base, chunk, cut, 1))
    ports = [j[0] for j in jobs]
    assert len(set(ports)) == len(ports)
    started = time.monotonic()
    (base / "command.json").write_text(
        json.dumps(
            {
                "cmd": jobs[0][1] if len(jobs) == 1 else [j[1] for j in jobs],
                "mode": mode,
                "suite": suite_name,
                "time": time.time(),
                "chunk": chunk,
                "kit": Path.cwd().name,
            }
        )
    )
    shutil.copyfile("SHA256SUMS", base / "kit.sha256")
    bad = r"device.lost|GPU reset|fence fallback|amdgpu.*(fault|timeout|reset)|GPU fault|failed to submit|VK_ERROR_|panicked at|worker.*disconnected"
    err = base / "trace"
    history = collections.deque([initial["swap"]], 11)
    streak = 0
    with concurrent.futures.ThreadPoolExecutor(1) as pool, err.open("w") as log:
        processes = []
        try:
            for _, cmd, env in jobs:
                processes.append(
                    subprocess.Popen(
                        cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=env
                    )
                )
            if suite_name == "agents":
                client = pool.submit(exercise, ports, base, query, small, save)
            else:
                client = pool.submit(suite, ports[0], base, suite_name)
            while not client.done():
                assert all(p.poll() is None for p in processes)
                s = guard.sample(tuple(p.pid for p in processes))
                save(base / "sensors.jsonl", s)
                streak = streak + 1 if s["swap"] > history[-1] else 0
                history.append(s["swap"])
                assert (
                    streak < 6
                    and (history[-1] - history[0]) * os.sysconf("SC_PAGE_SIZE")
                    <= 128 << 20
                )
                assert all(
                    a["reset"] == b["reset"]
                    for a, b in zip(s["gpu"], initial["gpu"], strict=True)
                )
                assert time.time() < deadline and time.monotonic() - started < (
                    2000 if suite_name == "soak" else 260
                )
                assert not re.search(
                    bad, err.read_text(errors="replace"), re.IGNORECASE
                )
                time.sleep(1)
            client.result()
        finally:
            for p in processes:
                if p.poll() is None:
                    p.terminate()
            for p in processes:
                try:
                    p.wait(5)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
            print(err.read_text(errors="replace")[-420:], flush=True)
        assert all(
            p.returncode in (0, -signal.SIGTERM) for p in processes
        ) and not re.search(bad, err.read_text(errors="replace"), re.IGNORECASE)
    if mode == "servers":
        with (base / "tokens.jsonl").open("xb") as dest:
            for sub in ("1", "0"):
                dest.write((base / sub / "tokens.jsonl").read_bytes())
    (base / "done.json").write_text(
        json.dumps({"seconds": time.monotonic() - started, "ok": True})
    )
    print(name, "complete", round(time.monotonic() - started, 2), flush=True)


if __name__ == "__main__":
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, guard.stop)
    with Path("../pair.lock").open("a") as lock:
        main(lock)
