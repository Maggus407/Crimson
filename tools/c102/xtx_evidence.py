"""Check the evidence seal, resource limits and counter continuity for C102 runs."""
import hashlib
import json
from pathlib import Path

MIB = 1 << 20
FILES = {"manifest.json", "server.log", "models.json", "plan.json", "usage.jsonl",
         "kernel.log", "tokens.jsonl", "rounds.jsonl", "pilot.jsonl"}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def verify_files(root, files=FILES):
    require(not (root / "failure.json").exists(), "failed worker")
    seal = json.loads((root / "success.json").read_text())
    hashes = seal["hashes"]
    require(files <= hashes.keys(), "missing evidence")
    for name, expected in hashes.items():
        path = root / name
        require(Path(name).name == name and not path.is_symlink(), "invalid evidence name")
        with path.open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == expected, "changed " + name)
    require(not (root / "kernel.log").read_text().strip(), "kernel log is not empty")
    return seal["swapout"]


def usage(m, plan, samples, first_ns, swapout):
    snap = plan["snapshot"]
    device, bar = snap["device"], snap["bar"]
    capacity = device["size"] + (bar["size"] if bar["index"] != device["index"] else 0)
    # The driver's rounded heap sum can exceed usable DRM VRAM.
    # Older resident traces omit DRM size. Exclude the entire separate
    # BAR in that case, reporting only a lower bound for this XTX.
    total = m.get("vram_bytes", device["size"])
    require(device["size"] <= total <= capacity, "board size")
    keep = max(m.get("reserve", 256 * MIB), plan["buffers"]["device_keep"])
    free = total - max(int(t["mem_info_vram_used"]) for t in samples)
    require(free >= keep and len({t["resets"] for t in samples}) == 1, "VRAM or reset")
    require(all(not t["swap"] and t["available"] >= 24 << 30 and
                t["power_dpm_force_performance_level"] == "auto" for t in samples),
            "swap, RAM or clock")
    before = [t for t in samples if t["unix_ns"] <= first_ns]
    require(before and len(before) < len(samples), "missing measurement samples")
    during = samples[-1]["swap_out"] - before[-1]["swap_out"]
    require(0 <= during <= swapout, "inconsistent swap counters")
    return dict(min_free_mib=round(free / MIB, 1), lower_bound="vram_bytes" not in m,
                keep_mib=keep // MIB,
                peak_c=max(int(t["temp2_input"]) for t in samples) / 1000,
                system_swap_kib=swapout // 1024, measured_swap_kib=during // 1024)
