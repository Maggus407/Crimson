"""An isolated cold/live/park/export/reload test. Only reference arms can be shared."""

import re
import time
from contextlib import ExitStack

from pr25_controls import plan
from pr25_evidence import check_hit, delta, exported, parity
from pr25_http import chat, continuation, worker
from pr25_io import key, private, read, stream, write
from pr25_layout import check_dispatch, loaded, reference
from pr25_parking import check_control, control_flags, parking
from pr25_profiles import GIB, MIB, arguments, environment, require
from pr25_refs import References


def flags_for(g, row, cache, paged, quota):
    flags = arguments(row, live=True)
    flags[flags.index("--device") + 1] = str(g.index)
    flags += ["--hash-weights", "--disk-cache", str(cache), "--disk-cache-gib", str(quota)]
    if row["ctx"] <= 65536:
        flags += ["--park-budget", "1"]
    if row.get("r02"):
        flags += ["--host-cache-budget", "3", "--park", str(row["park"])]
    env = dict(g.env, **environment(row))
    if paged and not row.get("full_ple"):
        env["CRIMSON_VALIDATION_PAGED_PLE"] = "1"
    if row.get("calibration") == "A1":
        for k in ("PF_MAX_TOK", "PF_BATCH_TOK", "PF_XTX_PREFILL", "CRIMSON_W12"):
            env.pop(k, None)
    if row.get("calibration") == "A3":
        env["override_vram_size"] = str(row["nominal_gib"] * 1024)
    return flags, env


def cleanup(cache):
    # Never clean arbitrary inputs, unknown names, user files or failed exports.
    for p in cache.glob("crimson-*.conv"):
        require(
            re.fullmatch(r"crimson-[0-9a-f]{64}\.conv", p.name)
            and not p.is_symlink()
            and p.stat().st_nlink == 1,
            "unexpected artifact",
        )
        p.unlink()


def verify_memory(folder):
    peak = 0
    for f in folder.glob("*/requests.jsonl"):
        for t in stream(f):
            v = t["timings"]["cache_memory"]
            require(v and v["total_bytes"] <= v["peak_bytes"] <= v["budget_bytes"], "host cap exceeded")
            peak = max(v["peak_bytes"], peak)
    return peak


def measurements(g, row, folder, flags, env, pre, refs, quota, free):
    case = row["id"]
    event = row["event"]
    cache = folder / "cache"
    profile = row.get("calibration") != "A1"
    arms = {}
    with ExitStack() as stack:
        c = stack.enter_context(worker(g, folder, flags, env, idle=event == "idle-reload", free=free))
        initial = c.get_meta("loaded")
        layout = loaded(row, initial, pre, profile=profile)
        check_control(row, layout["limits"])
        write(folder / "layout.json", layout)
        epoch = initial["engine"]["worker_epoch"]
        a, ids, _ = chat(c, row.get("target", row["ctx"] - 1024))
        b, _, _ = chat(c, 6000, 1)
        orig, msg, t0 = c.send("A-ram", a)
        require(orig.prompt == ids and not t0["cache_n"], "initial rendering")
        turn = continuation(a, msg)
        turn_ids = c.tokens(turn)
        require(len(turn_ids) // 4 + turn["max_tokens"] < row["ctx"], "turn overflow")
        spec = reference(row, g.server, layout, orig, turn_ids, quota)
        _, _, bt = c.send("B", b)
        warm, _, wt = c.send("T-ram", turn)
        require(warm.prompt == turn_ids, "RAM prompt mismatch")
        ram = parking(pre, layout, bt, wt, required=row.get("require_park", False))
        write(folder / "ram.json", ram)

        def fresh(label):
            probe, message, _ = c.send(label, a, reset=True)
            require(parity(orig, probe) and msg == message, f"non-deterministic A {delta(orig, probe)}")
            return probe

        def exact_live():
            fresh("A-live")
            probe, _, t = c.send("T-live", turn)
            require(
                probe.prompt == turn_ids and t["cache_n"] > 0 and t["disk_cache"]["source"] == "live",
                "live reuse",
            )
            return probe

        live, arms["live"] = refs.measure(case, folder, "live", spec, exact_live)
        cold, arms["cold"] = refs.measure(
            case, folder, "cold", spec, lambda: c.send("T-cold", turn, reset=True)[0]
        )
        require(cold.prompt == live.prompt == turn_ids, "reference input mismatch")
        controls = {"ram": delta(live, warm), "cold": delta(live, cold)}
        write(folder / "parity.json", controls)
        if ram["unparked"]:
            require(parity(live, warm), f"RAM/live divergence {controls['ram']}")
        before = fresh("A-disk")
        c.event(event, epoch)
        files = list(cache.glob("*.conv"))
        require(len(files) == 1 and not list(cache.glob("*.part")), "no unique committed export")
        header = exported(files[0], turn_ids)
        write(folder / "header.json", header)
        require(header["point"] > 0, "no continuation point")
        if event == "sigterm-restart":
            c = stack.enter_context(worker(g, folder, flags, env, phase="restart", preload=False, free=free))
        disk, _, t = c.send("T-disk", turn)
        after = c.get_meta("reloaded")
        reloaded = loaded(row, after, pre, profile=profile)
        write(folder / "reloaded.json", reloaded)
        if reloaded != layout or before.meta["adapter_sha256"] != disk.meta["adapter_sha256"]:
            raise ValueError("reload changed measured profile")
        diff = delta(live, disk)
        write(folder / "direct.json", diff)
        proof = check_hit(disk, t, header, live, row["kv"])
        require(
            before.meta["end_window"] == header["end_win"] or header["tokens"] != before.meta["fed"],
            "wrong original window flag",
        )
        require(
            live.meta["eog"] == disk.meta["eog"] and live.meta["rounds"] == disk.meta["rounds"],
            "speculative rounds differ",
        )
        require(t["disk_cache"]["staging"] in {m * MIB for m in (4, 8, 16, 32, 64)}, "staging")
        if not parity(cold, live):
            # Compare a matching-prompt replay with an empty strict reference.
            # Both run after the verified event to avoid perturbing persistence.
            replay, _, warm_stat = c.send("T-strict", turn, strict=True)
            fresh_cold, _, _ = c.send("T-strict-empty", turn, strict=True, reset=True)
            strict = {
                "delta": delta(replay, fresh_cold),
                "reused": warm_stat["cache_n"],
                "compared_normal": delta(cold, fresh_cold),
            }
            write(folder / "strict.json", strict)
            require(parity(replay, fresh_cold), f"strict replay diverged {strict}")
            controls["strict"] = strict
    return {
        "arms": arms,
        "profile": layout,
        "disk_hit": True,
        "stable": True,
        "proof": proof,
        "parity": dict(controls, disk=diff),
        "ram": ram,
        "peak": verify_memory(folder),
        "event_seconds": read(folder / "first/event.json")["seconds"],
        "export_bytes": header["bytes"],
    }


def trial(g, row, folder, base, *, paged, dedupe, blocked=None, admission_only=False):
    started = time.monotonic()
    case = row["id"]
    print("case", case, flush=True)
    cache = folder / "cache"
    require(not cache.exists(), "existing cache")
    # Two distinct exports (A and T) can coexist until clean termination.
    quota = 32 if row["ctx"] > 524288 else 16 if row["ctx"] > 262144 else 8
    flags, env = flags_for(g, row, cache, paged, quota)
    flags = control_flags(row, flags)
    pre = plan(
        g, flags, env, folder / "plan.log", generic=row["kind"] == "sim" and row.get("calibration") != "A1"
    )
    require(not cache.exists(), "print-plan wrote cache")
    check_control(row, pre["buffers"])
    result = dict(
        base,
        plan_key=key(pre),
        short=pre["short_bytes"],
        fits=pre["fits"],
        disk_hit=False,
        kind=row["kind"],
        evidence="PLAN",
    )
    if row.get("calibration") == "A3":
        size = pre["snapshot"]["device"]["size"]
        if size > row["nominal_gib"] * GIB or size < (row["nominal_gib"] - 1) * GIB:
            result.update(status="BLOCKED_ENV", reason="RADV override ineffective")
    if "status" in result:
        pass
    elif not pre["fits"]:
        require(any(result["short"].values()), "unexplained refusal")
        result.update(status="EXPECTED_REJECT", reason=pre["error"])
    elif admission_only:
        result.update(status="PLANNED_FIT", reason="diagnostic plan only")
    elif blocked:
        result.update(status="BLOCKED_HW", reason="predecessor", blocked_by=blocked)
    elif pre["disk_cache"]["mode"] == "miss_budget":
        private(cache)
        details = declined_cache(g, row, folder, flags, env, pre)
        result.update(
            details,
            status="EXPECTED_REJECT",
            reason="insufficient disk staging",
            evidence="SIM_XTX" if row["kind"] == "sim" else "GPU",
        )
        cleanup(cache)
    else:
        private(cache)
        # Byte upper bound for this shape, plus metadata, checksums and operating margin.
        peak = row["ctx"] * (12672 if row["kv"] == "q8" else 23232) + (400 * MIB)
        free = min(quota * GIB, peak * 2) + 2 * GIB
        refs = References(g.out, base["run"], dedupe)
        try:
            details = measurements(g, row, folder, flags, env, pre, refs, quota, free)
        except ValueError:
            # Retire disputed proofs now. Only a new guarded attempt may
            # recalculate them. Do not retry on a live or faulted device.
            refs.dispute(case, "inconsistent_measurement")
            raise
        result.update(
            details,
            status="PASS",
            reason="verified own export, hit and parity",
            evidence="SIM_XTX" if row["kind"] == "sim" else "GPU",
        )
        cleanup(cache)
        result["seconds"] = time.monotonic() - started
        refs.commit(result, folder)
        return result
    result.update(seconds=time.monotonic() - started)
    write(folder / "result.json", result)
    return result


def declined_cache(g, row, folder, flags, env, pre):
    """Prove a serving plan with a declined optional cache, without a false hit."""
    cache = folder / "cache"
    require(pre["disk_cache"]["available"] < pre["disk_cache"]["minimum"], "not a budget miss")
    with ExitStack() as stack:
        c = stack.enter_context(worker(g, folder, flags, env, idle=row["event"] == "idle-reload"))
        m = c.get_meta("loaded")
        layout = loaded(row, m, pre, profile=row.get("calibration") != "A1")
        require(layout["disk"]["mode"] == "miss_budget", "budget changed on load")
        a, ids, _ = chat(c, row.get("target", row["ctx"] - 1024))
        p, msg, _ = c.send("A-budget", a)
        check_dispatch(layout["decoder"], p)
        require(p.prompt == ids, "shortened budget control")
        turn = continuation(a, msg)
        actual = c.tokens(turn)
        c.event(row["event"], m["engine"]["worker_epoch"])
        require(not list(cache.glob("*.part")), "temporary still present")
        if row["event"] == "sigterm-restart":
            c = stack.enter_context(worker(g, folder, flags, env, phase="restart", preload=False))
        q, _, stats = c.send("T-budget", turn)
        require(
            actual == q.prompt and stats["cache_n"] == 0 and stats["disk_cache"]["source"] == "cold",
            "cache not declined",
        )
        require(
            loaded(row, c.get_meta("reloaded"), pre, profile=row.get("calibration") != "A1") == layout,
            "reload changed layout",
        )
    if layout["disk"]["checkpoint_slots"] == 0:
        require(
            not list(cache.glob("*.conv"))
            and "save_skipped_budget" in (folder / "first/server.log").read_text(),
            "missing budget refusal",
        )
    return {"profile": layout, "peak": verify_memory(folder), "live_cold": True}
