"""Independent heap and peak cross-checks, in bytes. No device discovery."""

from pr25_profiles import GIB, MIB, raw_snapshot, require, verify_generic

SLOT = 66213888
STAGES = (64, 32, 16, 8, 4)


def free(h, cap=None):
    """Apply a cap once to the raw physical heap. A cap cannot add memory."""
    require(cap is None or (type(cap) is int and 0 < cap < 2**64), "invalid cap")
    return max(0, h["budget"] - max(0, h["size"] - (cap or h["size"])) - h["usage"])


def disk_layout(room):
    for k in range(6, 0, -1):
        for stage in STAGES:
            peak = k * SLOT + stage * MIB
            if peak <= room:
                return k, stage * MIB, peak
    return 0, 0, 0


def check(plan, raw=None, cap=None, *, generic=False):
    """Assert the decoded physical inequality independently of 'fits' and exit status."""
    s = raw_snapshot(plan["snapshot"])
    require(raw is None or raw_snapshot(raw) == s, "snapshot drift")
    require(plan["snapshot"]["cap_bytes"] == cap, "unexpected effective cap")
    split = s["device"]["index"] != s["bar"]["index"]
    available = {"ram": s["ram"]}
    for k in ("device", "bar", "host"):
        available[k] = free(s[k], None if k == "host" else cap)
        require(available[k] == plan["snapshot"][k]["free"], "cap accounting")
    b, w = plan["buffers"], plan["weights"]
    require(plan["seqs"] == 1 and plan["kv"] in ("q8", "f16"), "unexpected geometry")
    n, hot = plan["ctx"], plan["hot"]
    cell = 544 if plan["kv"] == "q8" else 1024
    resident = n * 22 * cell if hot < n else 0
    require(b["host_kv"] == resident and b["ring_planes"] == 22 * hot * cell, "KV bytes")
    require(b["pooled_keys"] == 11 * (n // 4) * 256, "pooled key bytes")
    require(b["checkpoints"] % SLOT == 0 and b["checkpoints"] <= 24 * SLOT, "slot accounting")
    require(b["system_keep"] == 4 * GIB and b["driver_slack"] >= 8 * MIB, "lost reserve")
    require(b["device_keep"] >= 64 * MIB and b["staging"] == 128 * MIB, "upload reserves")
    require(b["park_target"] <= b["park_limit"], "shelf")
    live = resident + b["vision_host"]
    upload = b["staging"]
    tower = upload if b["vision_host"] else 0
    optional = b["checkpoints"] + b["park_target"]
    keep = b["system_keep"]
    limit = b["host_cache_limit"]
    if plan.get("disk_cache", {}).get("mode") in ("stream", "miss_budget"):
        d = plan["disk_cache"]
        room = max(
            0,
            min(
                available["host"] - w["host"] - live - keep,
                s["ram"] - w["host"] - live - keep - b["vision_ram"] - b["gather_ram"] - b["ple_mapping"],
                (limit if limit is not None else 2**64 - 1) - resident,
            ),
        )
        points, staging, peak = disk_layout(room)
        require(
            (points, staging, peak, room) == (d["points"], d["staging"], d["peak"], d["available"]),
            "disk peak",
        )
        require(d["checkpoint_slots"] == b["checkpoints"] // SLOT, "checkpoint slots")
        require(d["mode"] == ("stream" if peak else "miss_budget"), "disk budget mode")
        optional = max(optional, peak)
    require(resident + optional == b["cache_target"], "wrong cache target")
    require(limit is None or b["cache_target"] <= limit, "host cache cap exceeded")
    reserve = (
        max(
            b["weight_reserve"],
            b["decoder_including_kv"] + b["prefill"] + b["vision_device"] + b["device_keep"],
        )
        + b["driver_slack"]
    )
    bar = b["bar"] + w["bar"]
    serving = live + max(tower + (keep if resident else 0), optional + (keep if resident + optional else 0))
    need = {
        "device": w["device"] + reserve + (0 if split else bar),
        "bar": bar if split else 0,
        "host": w["host"] + max(upload + b["weight_reserve"], serving),
        "ram": w["host"]
        + keep
        + b["ple_mapping"]
        + max(upload, live + max(tower, optional + b["vision_ram"] + b["gather_ram"])),
    }
    require(need == plan["need"], f"heap equation {need} != {plan['need']}")
    short = {k: max(0, value - available[k]) for k, value in need.items()}
    require(short == plan["short_bytes"], "shortage accounting")
    expected = not any(short.values())
    require(expected == plan["fits"], "unjustified admission or refusal")
    if not expected:
        reason = plan["error"]
        require(any(f"need {need[k]} bytes" in reason for k in short if short[k]), "unexplained refusal")
    if generic:
        verify_generic(plan)
    return expected


def check_pair(row, result, raw):
    require(row["id"] == result["id"], "mixed case IDs")
    a, b = result["off"], result["on"]
    sim = row["kind"] == "sim"
    for plan in (a, b):
        check(plan, raw, row["cap_mib"] * MIB if sim else None, generic=sim)
        require((plan["ctx"], plan["kv"]) == (row["ctx"], row["kv"]), "row mismatch")
        if row["device"] != "rx7900xtx":
            require(not plan["xtx_prefill"], "target selected XTX prefill")
    if row["spec"] == "0":
        require(a == b, "spec 0 persisted")
    for k in ["fits", "layers", "weights", "hot", "chunk", "batch", "spec", "xtx_prefill", "placement_order"]:
        require(a[k] == b[k], f"disk changes {k}")
    require("disk_cache" not in a, "cache off affected")
    return "PLANNED_FIT" if b["fits"] else "PLANNED_REJECT"
