"""Cross-check process samples, decoder retirement and per-case cache timings offline."""

import math

from pr25_evidence import Probe, delta, parity
from pr25_io import read, strict
from pr25_layout import check_dispatch, loaded
from pr25_profiles import MIB, require


def retired(path, row, first):
    event = read(path / "first/event.json")
    s = event["sample"]
    require(
        event["event"] == row["event"]
        and math.isfinite(event["seconds"])
        and event["seconds"] > 0
        and s["vram"] < 512 * MIB
        and s["gtt"] < 512 * MIB
        and s["busy"] < 10
        and not s["oom"]
        and not s["swap"],
        "missing release",
    )
    if row["event"] != "sigterm-restart":
        m = read(path / "first/released.json")["engine"]
        require(
            m["worker_epoch"] == first["engine"]["worker_epoch"] + 1 and "resources" not in m,
            "missing worker retirement",
        )
    return event


def load_pair(path, row, p, r):
    profile = row.get("calibration") != "A1"
    first = read(path / "first/loaded.json")
    phase = "restart" if row["event"] == "sigterm-restart" else "first"
    after = read(path / phase / "reloaded.json")
    layout = loaded(row, first, p, profile=profile)
    require(layout == r["profile"] == loaded(row, after, p, profile=profile), "loaded layout mismatch")
    event = retired(path, row, first)
    if r.get("disk_hit"):
        require(r["event_seconds"] == event["seconds"], "incorrect release time")
    return layout


def declined(path, row, p, r, steps):
    """Prove that the optional cache was refused while inference still worked."""
    layout = load_pair(path, row, p, r)
    require(layout["disk"]["mode"] == "miss_budget", "optional cache not declined")
    a = Probe.load(steps["A-budget"][0])
    check_dispatch(layout["decoder"], a)
    q = Probe.load(steps["T-budget"][0])
    t = steps["T-budget"][1]["timings"]
    require(
        a.meta["prompt"] == row.get("target", row["ctx"] - 1024)
        and q.prompt.startswith(a.prompt)
        and q.meta["prompt"] == t["prompt_n"] > a.meta["prompt"]
        and a.meta["adapter_sha256"] == q.meta["adapter_sha256"]
        and not (a.meta["reused"] or q.meta["reused"] or t["cache_n"])
        and t["disk_cache"]["source"] == "cold",
        "cache wrongly used or control changed",
    )
    if layout["disk"]["checkpoint_slots"] == 0:
        require("save_skipped_budget" in (path / "first/server.log").read_text(), "unproven skip")
    require(r["evidence"] == ("SIM_XTX" if row["kind"] == "sim" else "GPU"), "unproven runtime")


def strict_control(path, steps, cold, live, controls):
    if parity(cold, live):
        require("strict" not in controls, "unexpected strict control")
        return
    warm = Probe.load(steps["T-strict"][0])
    empty = Probe.load(steps["T-strict-empty"][0])
    counters = {
        "delta": delta(warm, empty),
        "reused": warm.meta["reused"],
        "compared_normal": delta(cold, empty),
    }
    require(
        warm.meta["strict"]
        and empty.meta["strict"]
        and not empty.meta["reused"]
        and parity(warm, empty)
        and warm.prompt == live.prompt
        and counters == controls["strict"] == read(path / "strict.json"),
        "missing strict countercheck",
    )


def sample_bounds(source):
    peaks = {"vram": 0, "gtt": 0, "charged": 0, "available_min": 2**64}
    count = 0
    prev = None
    with source.open() as f:
        for line in f:
            a = line.split()
            vram, gtt, busy, available, swap, oom, charged, pswpout = map(int, a[:-1])
            tick = float(a[-1])
            require(
                math.isfinite(tick)
                and (prev is None or tick > prev)
                and 0 <= busy <= 100
                and min(vram, gtt, charged, pswpout) >= 0
                and not (swap or oom)
                and available > 4096 * MIB
                and charged < 12288 * MIB,
                "invalid guard sample",
            )
            prev = tick
            count += 1
            for k, v in (("vram", vram), ("gtt", gtt), ("charged", charged)):
                peaks[k] = max(peaks[k], v)
            peaks["available_min"] = min(peaks["available_min"], available)
    require(count, "missing process samples")
    return dict(peaks, samples=count)


def summary(path, row, r, steps):
    """Times are nested. The transfer and hash clocks overlap the lifecycle clock."""
    process = {}
    events = []
    peak = 0
    for _, data in steps.values():
        t = data["timings"]
        b = t["cache_memory"]
        require(0 <= b["total_bytes"] <= b["peak_bytes"] <= b["budget_bytes"], "memory counters")
        peak = max(peak, b["peak_bytes"])
        require(math.isfinite(data["seconds"]) and data["seconds"] > 0, "invalid response time")
    require(peak == r["peak"], "wrong cache peak")
    for phase in ("first", "restart") if row["event"] == "sigterm-restart" else ("first",):
        folder = path / phase
        startup = read(folder / "startup.json")["seconds"]
        require(math.isfinite(startup) and startup > 0, "invalid startup duration")
        process[phase] = dict(startup_s=startup, **sample_bounds(folder / "server.samples"))
        for line in (folder / "server.log").read_text().splitlines():
            if line.startswith("engine: disk cache: {"):
                item = strict(line.split("cache: ", 1)[1])
                if item.get("event") in ("identity", "export"):
                    events.append(dict(item, phase=phase))
    event = read(path / "first/event.json")
    if r["disk_hit"]:
        h = read(path / "header.json")
        require(
            any(
                x["event"] == "export"
                and x["phase"] == "first"
                and x["reason"] == "saved"
                and x["bytes"] == h["bytes"]
                and x["transferred"] == h["payload"]
                and x["tokens"] == h["tokens"]
                and x["points"] == len(h["points"])
                and x["end_win"] == h["end_win"]
                and x["end_new"] == h["end_new"]
                for x in events
            ),
            "no matching server export",
        )
    return {
        "id": r["id"],
        "attempt": r["attempt"],
        "arm": "lifecycle",
        "seconds": r["seconds"],
        "peak": peak,
        "process": process,
        "event": event,
        "disk_events": events,
        "inclusive": True,
    }
