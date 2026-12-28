"""Private two-R9700 lab runner. Expects a Linux directory with both devices."""

import collections
import concurrent.futures
import fcntl
import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path


def field(path, key):
    return next(
        int(s.split()[1])
        for s in Path(path).read_text().splitlines()
        if s.split()[0] == key
    )


def device(bus):
    path = Path(f"/sys/bus/pci/devices/0000:{bus}:00.0")

    def read(name):
        return (path / name).read_text().strip()

    return {
        "bus": bus,
        "vram": int(read("mem_info_vram_used")),
        "total": int(read("mem_info_vram_total")),
        "gtt": int(read("mem_info_gtt_used")),
        "busy": int(read("gpu_busy_percent")),
        "speed": read("current_link_speed"),
        "width": read("current_link_width"),
        "level": read("power_dpm_force_performance_level"),
        "clock": read("pp_dpm_sclk"),
        "reset": read("gpu_reset_counter")
        if (path / "gpu_reset_counter").exists()
        else None,
    }


def sample(pid=None):
    pids = pid if isinstance(pid, tuple) else (() if pid is None else (pid,))
    if pid is not None:
        assert 1 <= len(set(pids)) == len(pids) <= 2
        assert all(isinstance(n, int) and n > 0 for n in pids)
    allowed = {str(n) for n in pids}
    devices = [device(k) for k in ("05", "85")]
    for f in Path("/proc").glob("[0-9]*/fd/*"):
        try:
            link = str(f.readlink())
        except OSError:
            continue
        if link.startswith("/dev/dri/") and f.parts[2] not in allowed:
            raise RuntimeError(f"GPU in use {f}")
    for d in devices:
        assert d["level"] == "auto" and d["total"] - d["vram"] >= 4160 << 20, d
        if pid is None:
            assert d["vram"] < 1 << 30, d
    available = field("/proc/meminfo", "MemAvailable:")
    assert available >= (24 if pid else 46) * 1024**2
    assert shutil.disk_usage(".").free >= 100 << 30
    cg = Path("/sys/fs/cgroup")
    if (cg / "memory.max").exists() and (
        limit := (cg / "memory.max").read_text().strip()
    ) != "max":
        assert int(limit) - int((cg / "memory.current").read_text()) >= 24 << 30
    rss = 0 if pids else None
    for child in pids:
        try:
            assert not field(f"/proc/{child}/status", "VmSwap:")
            rss += field(f"/proc/{child}/status", "VmRSS:")
        except (FileNotFoundError, StopIteration):
            if len(pids) > 1:
                raise
            rss = None
    return {
        "rss_kib": rss,
        "time": time.time(),
        "gpu": devices,
        "available": available,
        "swap": field("/proc/vmstat", "pswpout"),
    }


def stop(sig, frame):
    raise SystemExit(128 + sig)


def reference(port, source, dest):
    """Cold greedy requests to the unchanged offline server. Never follow redirects."""
    for line in Path(source).read_text().splitlines():
        v = json.loads(line)
        if "text" not in v:
            continue
        req = {
            "messages": [{"role": "user", "content": v["text"]}],
            "model": "amd-engine",
            "temperature": 0,
            "presence_penalty": 0,
            "max_tokens": v["max_tokens"],
            "cache_prompt": False,
            "stream": False,
        }
        for attempt in range(90):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
            try:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    json.dumps(req),
                    {"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                data = resp.read()
                if resp.status != 200:
                    raise ValueError((resp.status, data[:200]))
                with (dest / "responses.jsonl").open("a") as out:
                    print(json.dumps(json.loads(data)), file=out)
                break
            except ConnectionRefusedError:
                if attempt == 89:
                    raise
                time.sleep(0.25)
            finally:
                conn.close()


def main(lock):
    if not __debug__:
        raise SystemExit("assertions required")
    name, source, mode, order, cut, chunk, ctx, audit, *extra = sys.argv[1:]
    delay = extra[0] if extra else "0"
    caps = extra[1] if len(extra) == 2 else ""
    assert len(extra) <= 2
    assert re.fullmatch("[a-z0-9-]+", name)
    probe = mode in ("probe", "reject")
    reject = mode == "reject"
    if probe:
        mode = "pipeline"
    assert mode in ("single", "serial", "pipeline", "reference", "link") and order in (
        "a",
        "b",
        "ab",
        "ba",
    )
    ids = {
        "a": "00000000-0500-0000-0000-000000000000",
        "b": "00000000-8500-0000-0000-000000000000",
    }
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    base = sample()
    for _ in range(20):
        if not any(d["busy"] for d in base["gpu"]):
            break
        time.sleep(1)
        base = sample()
    assert not any(d["busy"] for d in base["gpu"])
    info = subprocess.check_output(
        ["vulkaninfo", "--summary"], text=True, stderr=subprocess.DEVNULL
    )
    assert info.count("Radeon AI PRO R9700 (RADV GFX1201)") >= 2
    assert all(info.count(u) == 1 for u in ids.values())
    shard = Path(os.environ["AMD_ENGINE_MODEL"])
    assert (
        shard.stat().st_size == 20516282464
        and Path(str(shard).replace("00001-of", "00002-of")).stat().st_size
        == 11520258240
    )
    dest = Path("../logs") / name
    dest.mkdir()
    cmd = ["./multi", mode, ",".join(ids[i] for i in order), cut, ctx]
    server = mode == "reference"
    if server:
        assert order in ("a", "b")
        index = "ab".index(order)
        assert ids[order] in info.split(f"GPU{index}:")[1].split(f"GPU{index + 1}:")[0]
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        cmd = [
            "./crimson-server",
            "--offline",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ctx",
            ctx,
            "--device",
            str(index),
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
            str(dest / "rounds.jsonl"),
            "--test-token-log",
            str(dest / "tokens.jsonl"),
        ]
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PF_", "MG_", "RAYON_", "KV_"))
    }
    env.update(PF_MAX_TOK=chunk, PF_F16="1", RAYON_NUM_THREADS="6")
    if probe:
        env["MG_PROBE"] = "1"
    if int(audit):
        env["MG_AUDIT"] = "1"
    if int(delay):
        env["MG_DELAY_MS"] = delay
    if caps:
        env["MG_CAPS_MIB"] = caps
    (dest / "command.json").write_text(
        json.dumps(
            {
                "program": cmd,
                "probe": probe,
                "expect_rejection": reject,
                "chunk": chunk,
                "audit": audit,
                "source": source,
                "kit": str(Path.cwd()),
                "delay": delay,
                "caps": caps,
                "time": time.time(),
            }
        )
    )
    shutil.copyfile(source, dest / "input.jsonl")
    shutil.copyfile("SHA256SUMS", dest / "kit.sha256")
    started = time.monotonic()
    deadline = Path("../deadline")
    if not deadline.exists():
        deadline.write_text(str(time.time() + 7200))
    assert float(deadline.read_text()) > time.time() + 30
    prev = base["swap"]
    streak = 0
    history = collections.deque([prev], 11)
    bad = r"device.lost|GPU reset|fence fallback|amdgpu.*(fault|timeout|reset)|GPU fault|failed to submit|VK_ERROR_|panicked at"
    err = dest / "trace"
    with (
        concurrent.futures.ThreadPoolExecutor(1) as pool,
        open(source) as inp,
        (dest / "out.jsonl").open("w") as out,
        err.open("w") as log,
        (dest / "sensors.jsonl").open("w") as sensors,
    ):
        print(json.dumps(base), file=sensors, flush=True)
        p = subprocess.Popen(cmd, stdin=inp, stdout=out, stderr=log, env=env)
        try:
            client = pool.submit(reference, port, source, dest) if server else None
            while p.poll() is None:
                if client and client.done():
                    client.result()
                    break
                s = sample(p.pid)
                print(json.dumps(s), file=sensors, flush=True)
                streak = streak + 1 if s["swap"] > prev else 0
                prev = s["swap"]
                history.append(prev)
                assert (
                    streak < 6
                    and (prev - history[0]) * os.sysconf("SC_PAGE_SIZE") <= 128 << 20
                )
                assert all(
                    a["reset"] == b["reset"] for a, b in zip(s["gpu"], base["gpu"])
                )
                assert time.monotonic() - started < 1200 and time.time() < float(
                    deadline.read_text()
                )
                assert not re.search(
                    bad, err.read_text(errors="replace"), re.IGNORECASE
                )
                time.sleep(1)
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(5)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
            print(err.read_text(errors="replace")[-660:])
        if server:
            assert client.done() and p.returncode in (0, -signal.SIGTERM)
            client.result()
            assert (dest / "tokens.jsonl").stat().st_size > 0
        if probe:
            trace = err.read_text(errors="replace")
            assert "weights=" not in trace
            if reject:
                assert (
                    p.returncode == 1 and "device: need " in trace and "short " in trace
                )
            else:
                assert trace.count("heap_need=") == 2
        assert (server or reject or p.returncode == 0) and not re.search(
            bad, err.read_text(errors="replace"), re.IGNORECASE
        )
    status = dest / "done.tmp"
    status.write_text(
        json.dumps(
            {
                "duration": time.monotonic() - started,
                "status": "passed",
                "exit": p.returncode,
            }
        )
    )
    status.replace(dest / "done.json")
    print(name, "complete", round(time.monotonic() - started, 2), flush=True)


if __name__ == "__main__":
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    with Path("../pair.lock").open("a") as lock:
        main(lock)
