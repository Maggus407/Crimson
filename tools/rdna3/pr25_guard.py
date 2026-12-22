"""Process-local validation guard. No device activation until deliberate GPU opt-in."""

import fcntl
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import hardware
import supervise
from pr25_io import append, private, write
from pr25_profiles import GIB, MIB, NAMES, SIM_HOST, require

CG = Path("/sys/fs/cgroup")
FAULT = re.compile(
    supervise.FAULT.pattern + r"|GPU hang|VK_ERROR_DEVICE_LOST|VM_L2_PROTECTION_FAULT", re.IGNORECASE
)


def number(path):
    return int(path.read_text().strip())


def fields(path):
    return {k: int(n) for k, n in re.findall(r"^([a-zA-Z_]+):?\s+(\d+)", path.read_text(), re.MULTILINE)}


def sample(dev):
    m = fields(Path("/proc/meminfo"))
    stats = fields(CG / "memory.stat")
    clean = min(stats["file"], stats["active_file"] + stats["inactive_file"])
    clean -= sum(stats[k] for k in ("shmem", "file_dirty", "file_writeback", "unevictable"))
    return {
        "vram": number(dev / "mem_info_vram_used"),
        "gtt": number(dev / "mem_info_gtt_used"),
        "busy": number(dev / "gpu_busy_percent"),
        "available": m["MemAvailable"] * 1024,
        "swap": number(CG / "memory.swap.current"),
        "oom": fields(CG / "memory.events")["oom"],
        "charged": max(0, number(CG / "memory.current") - max(0, clean)),
        "pswpout": fields(Path("/proc/vmstat"))["pswpout"],
        "clock": time.monotonic(),
    }


def env_for(model, index):
    # No inherited workload, command overrides, credentials or benchmark flags.
    env = {
        k: os.environ[k]
        for k in ("PATH", "HOME", "VK_DRIVER_FILES", "LANG", "XDG_RUNTIME_DIR", "LD_LIBRARY_PATH")
        if k in os.environ
    }
    env.update(
        AMD_ENGINE_MODEL=str(model), AMD_ENGINE_DEVICE=str(index), RAYON_NUM_THREADS="2", OMP_NUM_THREADS="1"
    )
    return env


class Guard:
    def __init__(self, *, out, lock, device, index, enabled, server, model, physical=SIM_HOST):
        require(enabled and type(index) is int and index >= 0, "explicit GPU permission and index required")
        self.dev = Path(device)
        require(re.fullmatch(r"/sys/class/drm/card\d+/device", str(self.dev)), "explicit DRM card required")
        self.out, self.lock = private(out), Path(lock).resolve()
        self.server = Path(server).resolve(strict=True)
        self.index, self.physical = index, physical
        self.env = env_for(Path(model).resolve(strict=True), index)
        self.fatal = self.out / "SAFETY_STOP"
        self.fd = None

    def stop_check(self):
        for d in (self.out, self.out.parent, self.lock.parent):
            for mark in ("STOP", "SAFETY_STOP"):
                require(not (d / mark).exists(), "validation stopped")

    def __enter__(self):
        self.fd = self.lock.open("r+")
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.preflight()
            card = "XTX" if self.physical == SIM_HOST else "selected"
            if card == "selected":
                hardware.CARDS[card] = re.escape(NAMES[self.physical])
            args = SimpleNamespace(server=self.server, device=self.index, family=card)
            self.name, self.pci = hardware.check_card(args, self.env, self.dev)
            label = self.name.split(": ", 1)[-1].split(" (RADV ")[0]
            require(label == "AMD Radeon " + NAMES[self.physical], "wrong physical model")
            require(self.dev.resolve().name == self.pci, "wrong bus")
            if self.physical == SIM_HOST:
                require(
                    hardware.read(self.dev / "device") == "0x744c"
                    and number(self.dev / "mem_info_vram_total") > 23000 * MIB,
                    "expected XTX",
                )
            self.total = number(self.dev / "mem_info_vram_total")
            append(
                self.out / "guard.jsonl",
                {
                    "event": "acquired",
                    "name": self.name,
                    "pci": self.pci,
                    "limits": {f: hardware.read(CG / f) for f in ("cpu.max", "memory.max", "memory.high")},
                    "clocks": hardware.read(self.dev / "power_dpm_force_performance_level"),
                    "total": self.total,
                    "sample": sample(self.dev),
                },
            )
        except BaseException:
            self.fd.close()
            raise
        return self

    def __exit__(self, *args):
        try:
            # RADV can retire mappings asynchronously after exit (also after test panics).
            start = time.monotonic()
            while True:
                state = sample(self.dev)
                if state["vram"] < 512 * MIB and state["gtt"] < 512 * MIB and state["busy"] < 10:
                    break
                if time.monotonic() - start >= 25:
                    self.safety_stop("adapter did not return to idle after child exit")
                    break
                time.sleep(0.5)
            append(
                self.out / "guard.jsonl",
                {"event": "released", "sample": state, "retirement": time.monotonic() - start},
            )
            self.stop_check()
        finally:
            self.fd.close()

    def preflight(self, free=2 * GIB):
        self.stop_check()
        require(self.fd is not None and not self.fd.closed, "no GPU lease")
        require(shutil.disk_usage(self.out).free > free, "insufficient disk headroom")
        until = time.monotonic() + 25
        while True:
            s = sample(self.dev)
            if s["vram"] < 512 * MIB and s["gtt"] < 512 * MIB and s["busy"] < 10:
                break
            require(time.monotonic() < until, "GPU not idle or delayed release")
            time.sleep(0.5)
        hardware.idle(self.dev)
        require(s["available"] > 8000 * MIB and not s["swap"] and not s["oom"], "RAM/swap precheck")
        for p in Path("/proc").glob("[0-9]*/comm"):
            name = hardware.read(p) or ""
            require(
                not re.fullmatch(r"(crimson-server|llama-server|ollama|vllm)", name),
                "competing model process",
            )
        return s

    def safety_stop(self, reason):
        if not self.fatal.exists():
            write(self.fatal, {"reason": str(reason), "time": time.time()})
        if self.out.parent != self.out and not (self.out.parent / "SAFETY_STOP").exists():
            write(self.out.parent / "SAFETY_STOP", {"reason": str(reason), "time": time.time()})

    @contextmanager
    def process(self, cmd, env, log, *, timeout=1800, free=2 * GIB):
        baseline = self.preflight(free)
        info, failed = {}, []
        ended = threading.Event()
        t = time.monotonic()
        with log.open("xb") as f, log.with_suffix(".samples").open("x") as samples:
            p = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)

            def watch():
                watch = supervise.Watchdog()
                try:
                    while p.poll() is None:
                        self.stop_check()
                        s = sample(self.dev)
                        print(*(s[k] for k in s), file=samples, flush=True)
                        require(s["vram"] < self.total - 256 * MIB, "VRAM safety bound")
                        require(
                            s["available"] > 4096 * MIB and s["charged"] < 12288 * MIB, "host safety bound"
                        )
                        require(
                            not s["swap"]
                            and s["oom"] == baseline["oom"]
                            and s["pswpout"] - baseline["pswpout"] < 32768,
                            "swap or OOM",
                        )
                        require(not FAULT.search(log.read_text(errors="replace")), "device fault")
                        watch.check(p, info, timeout)
                        if ended.wait(0.45):
                            return
                except BaseException as e:  # noqa: BLE001 - watchdog failures must stop the child
                    failed.append(e)
                    self.safety_stop(e)
                    supervise.stop(p)

            thread = threading.Thread(target=watch, daemon=True)
            thread.start()
            try:
                yield p
            finally:
                try:
                    if p.poll() is None:
                        supervise.stop(p)
                finally:
                    ended.set()
                    thread.join(45)
                if thread.is_alive() or FAULT.search(log.read_text(errors="replace")):
                    self.safety_stop("fault or stalled supervision")
                append(
                    self.out / "guard.jsonl",
                    {
                        "event": "process",
                        "log": log.name,
                        "pid": p.pid,
                        "rc": p.returncode,
                        "seconds": time.monotonic() - t,
                        "before": baseline,
                        "after": sample(self.dev),
                        "watchdog": info,
                    },
                )
                if failed:
                    raise failed[0]
                self.stop_check()

    def run(self, cmd, env, log, *, timeout=900, accepted=(0,)):
        with self.process(cmd, env, log, timeout=timeout) as p:
            rc = p.wait()
        require(rc in accepted, f"{log.name} exited {rc}")
        return rc, log.read_text(errors="replace")


def signals():
    def stop(sig, frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, stop)
