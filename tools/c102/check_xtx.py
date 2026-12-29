"""Verify and compare two private C102 cold-start runs. No server, model or GPU access."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path


MIB = 1 << 20
TIMES = ("prompt_ms", "predicted_ms", "ttft_ms", "total_ms", "elapsed_ms")
PROFILE = dict(kv="q8", seqs=1, spec=2, chunk=2048, batch=8192, xtx_prefill=True, fits=True)
ENGINE = dict(kv="q8_0", seqs=1, spec_depth=2, prefill_format="f16", xtx_prefill=True,
              suffix=[None, 8, 6], margins=[0.5, 1.0])
COUNTS = ("rounds", "predicted_n", "draft_n", "draft_n_accepted", "draft_n_short_miss")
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


def directory(log, env, plan):
    """Check table dimensions and the alternating host and promoted states."""
    entries = re.findall(
        r"^engine: fixed expert directory offset=(\d+) bytes=(\d+) host_layers=(\d+)$", log, re.M)
    final = re.findall(
        r"^engine: fixed expert directory switches=(\d+) local=(true|false)$", log, re.M)
    enabled = env.get("CRIMSON_EK_DIRECTORY") == "1"
    require(len(entries) == len(final) == int(enabled), "directory lifetime")
    require(log.count("fixed expert directory ") == 2 * int(enabled), "directory diagnostics")
    if enabled:
        at, used, layers = map(int, entries[0])
        count, local = final[0]
        require(layers == len(plan["layers"]) and 4 <= layers <= 9
                and used == layers * 3 * 256 * 8, "expert addresses")
        require(at % 256 == 0 and at + 65536 == plan["buffers"]["prefill"], "directory budget")
        require((int(count) % 2 == 1) == (local == "true"), "directory state")
        return int(count)
    return 0


def overlay(log, env, plan):
    """Distinguish empty tail controls from the extended replica."""
    b = plan["buffers"]
    tails = re.findall(r"^engine: KV tail start=(\d+) capacity=(\d+) groups=(\d+) payload=(\d+)$",
                       log, re.M)
    requested = env.get("PF_C102_OVERLAY") == "1"
    filled = env.get("CRIMSON_EK_TAIL") == "1"
    require(log.count("engine: KV tail ") == len(tails) == int(filled), "overlay log")
    if not requested:
        require(not filled and not b.get("sweep_tail"), "unexpected tail")
        return 0
    ctx, hot = plan["ctx"], plan["hot"]
    pages = int(env["PF_KV_SWEEP_PAGES"])
    levels = {
        (524288, 16384, 280): (61440, 4, 4096),
        (1048576, 16384, 512): (105472, 6, 2048),
        (1048576, 32768, 512): (105472, 6, 2048),
        (524288, 32768, 280): (61440, 4, 4096),
        (1048576, 65536, 512): (105472, 6, 2048),
    }
    shape = ctx, hot, pages
    require(shape in levels, "unverified shape")
    width, layers, slots = levels[shape]
    actual = plan["layers"]
    require(b["slots_per_cache"] == slots and layers <= len(actual) <= 9
            and actual == list(range(len(actual))), "tail layers")
    ring, index = hot * 1088, ctx * 64 + 2048
    require(b["host_kv"] == 11 * ctx * 1088 and b["kv"] == 11 * (ring + index), "complete KV")
    owner, start = 10 * (width * 1088 + index), 10 * (ring + index)
    capacity = owner - start
    require(b["sweep_tail"] == capacity and capacity >= index, "tail size")
    required = b["kv"] + b["slot_bytes"] + capacity
    require(required <= b["decoder_including_kv"], "tail admission")
    plane = pages * 2048 * 544
    marker = (f"sweep layout requested_pages={pages} effective_pages={pages} "
              f"pool_bytes={plane*2} owner={owner} k=0..{plane} v={plane}..{plane*2} "
              f"indexer={10*width*1088} ring={hot} ")
    require(log.count(marker) == 1, "mismatched allocation")
    if not filled:
        return 0
    require(env.get("CRIMSON_EK_DIRECTORY") == "1" and env["CRIMSON_EK"] in ("adaptive", "move128", "move64"),
            "tail policy")
    groups = capacity // 1703936
    require(tuple(map(int, tails[0])) == (start, capacity, groups, groups * 1703936),
            "expert tail payload")
    return groups


def transfers(log, env):
    mode = env.get("CRIMSON_EK")
    moving = mode in ("move64", "move128")
    interval = 64 if mode == "move64" else 128
    moves, hits = [], []
    loaded, last, returned = 0, interval, False
    for label, event in re.findall(r"^engine: (move64|move128) ((?:at=|applied ).*)$", log, re.M):
        require(moving and label == mode, "unexpected cadence")
        if event.startswith("at="):
            match = re.fullmatch(r"at=(\d+) groups=(\d+) payload_bytes=(\d+) directory_bytes=(\d+) .*", event)
            require(match, "malformed move")
            pos, n, payload, table = map(int, match.groups())
            require(not returned and pos >= last + interval, "move order")
            require(n > 0 and payload == n * 1703936 and table <= 65536, "group transfer size")
            # Each key has three 64-bit addresses. The first promotion
            # clears an extra spare, the only rollback restores it.
            returned = loaded > 0 and table == (2 * n - 1) * 24
            if returned:
                require(n <= loaded + 1, "rollback budget")
            else:
                require(table == (2 * n + int(loaded == 0)) * 24, "patched keys")
                require(n <= interval // 8 and (interval == 128 or loaded+n <= 32), "move budget")
            loaded += n
            last = pos
            moves.append((pos, n, payload, table))
        else:
            match = re.fullmatch(r"applied tokens=(\d+) fixed_hits=(\d+) hits=(\d+) copies=(\d+)", event)
            require(match, "malformed hits")
            row = tuple(map(int, match.groups()))
            require(row[-1] == loaded and (not loaded or last <= row[0]), "move count")
            if not loaded:
                require(row[1] == row[2], "unexplained hits")
            hits.append(row)
            loaded, last, returned = 0, interval, False
    require(not loaded and moving == bool(hits), "incomplete moves")
    packed = [tuple(map(int, p)) for p in re.findall(
        r"^engine: packed expert routes windows=(\d+) bytes=(\d+)$", log, re.M)]
    if env.get("CRIMSON_EK_BATCH_LOG") == "1":
        require(moving and env.get("CRIMSON_EK_DIRECTORY") == "1", "packed logger")
        require(len(packed) == len(hits), "packed requests")
        for windows, size in packed:
            require(windows > 0 and windows * 1280 <= size <= windows * 5120
                    and size % 1280 == 0, "packed route size")
    else:
        require(not packed, "unexpected packed logger")
    return dict(moves=moves, hits=hits, packed=packed, period=interval if moving else 0)


def checks(m, plan, engine, log):
    ctx = m["ctx"]
    h = m.get("host_layers", 0)
    env = m.get("env", m.get("settings"))
    require("7900 XTX" in plan["snapshot"]["name"], "unexpected device")
    batch = 16384 if env.get("PF_C102_BIG") == "1" else 8192
    if batch == 16384:
        require(not h and ctx in (65536, 131072) and "XTX prefill enabled (2048/16384" in log,
                "unexpected wide batch")
    require(all(plan.get(k) == v for k, v in dict(PROFILE, batch=batch).items()), "plan")
    require(engine["prefill_batch_tokens"] == batch and engine["prefill_chunk_tokens"] == 2048,
            "actual batch geometry")
    require(all(engine.get(k) == v for k, v in ENGINE.items()), "server metadata")
    require(engine["ctx"] == plan["ctx"] == ctx and engine["kv_hot"] == plan["hot"]
            and plan["layers"] == list(range(h)) and engine["host_expert_layers"] == h,
            "inconsistent placement")
    require(env["PF_BATCH_TOK"] == str(batch) and env["PF_MAX_TOK"] == "2048"
            and env["PF_XTX_PREFILL"] == "1", "unexpected profile")
    require(env.get("PF_C102_TILE") != "diag" and not re.search(r"^DIAG ", log, re.M),
            "decoder diagnostics")
    require(not any(k in env for k in ("PF_TRACE", "PF_RF", "PF_C102_SAMPLE", "PF_C102_LATENCY")),
            "diagnostic timings")
    require("released all tracked buffers" in log and "incomplete" not in log, "shutdown")
    directory(log, env, plan)
    for flag, msg in [
        ("PF_XTX_ATTN", "XTX compact attention"),
        ("PF_C102_SCORE", "XTX split indexer enabled"),
        ("PF_XTX_DENSE", "XTX dense grids enabled"),
        ("PF_XTX_KV", "XTX register attention layout verified"),
        ("PF_C102_DELTA", "XTX blocked GDN enabled"),
        ("CRIMSON_GDN_WINDOW", "XTX two-row GDN window enabled"),
        ("CRIMSON_GDN_EDGES", "XTX GDN window convolution and normalization enabled"),
        ("CRIMSON_SESSION_MOVE", "moved completed session sequence"),
        ("CRIMSON_SESSION_PREP", "sequence prepared with suffix index"),
        ("PF_XTX_WIDE_SELECT", "XTX exact radix selection enabled"),
        ("PF_C102_STREAM", "XTX concurrent KV history start="),
    ]:
        require((env.get(flag) == "1") == (msg in log), "activation " + flag)
    routes = set(re.findall(r"^engine: XTX routed (\w+) spec=(\d+)$", log, re.M))
    require(bool(routes) == (env.get("PF_XTX_ROUTED") == "1"), "routed activation")
    if routes:
        for name, spec in routes:
            ty = name.removeprefix("ek_")
            require((ty == "xtx_mvr_q4_k" and spec in ("128", "256")) or
                    (ty == "xtx_mvr_iq4_xs" and spec in ("8", "16")), "routed spec")
        for role, spec in (("iq4_xs", "16"), ("q4_k", "128")):
            key = "xtx_mvr_" + role, spec
            require(key in routes, "routed direct " + role)
            if h and env.get("CRIMSON_EK") in ("adaptive", "move128", "move64"):
                require(("ek_" + key[0], spec) in routes, "routed table " + role)
    for flag, role in [("PF_XTX_GU_WG", "gate/up"), ("PF_XTX_DOWN", "down")]:
        marker = "XTX direct expert " + role + " wg="
        if flag in env:
            require(env[flag] in ("64", "128") and marker + env[flag] in log, "tile " + role)
        else:
            require(marker not in log, "unexpected tile " + role)
    reuses = re.findall(r"^crimson: one-shot command reuses=(\d+)$", log, re.M)
    requested = env.get("CRIMSON_RECORD_POOL") in ("once", "ready")
    require(len(reuses) == int(requested) and all(int(v) > 0 for v in reuses), "command reuse")
    require((env.get("CRIMSON_RECORD_POOL") == "ready") ==
            ("prepared verify windows=4 commit=1" in log), "verify preparation")
    require((env.get("CRIMSON_DRAFT_POOL") == "ready") ==
            ("prepared drafts=12 " in log), "draft preparation")
    recycled = re.findall(r"prefill command reuses=\[(\d+), (\d+), (\d+), (\d+)\]", log)
    require(len(recycled) == int(env.get("CRIMSON_PREFILL_POOL") == "1"), "prefill pool")
    if recycled:
        normal, independent, history, attention = map(int, recycled[0])
        require(independent == history == attention and normal + independent > 0, "prefill recycling")
        require(bool(history) == (env.get("PF_C102_STREAM") == "1"), "history recycling")
    ple = re.findall(r"PLE host reuses=(\d+) retained=(\d+) rayon=(\w+)", log)
    requested = env.get("CRIMSON_PLE_POOL") in ("1", "rayon")
    require(len(ple) == int(requested), "PLE pool")
    if ple:
        count, held, parallel = ple[0]
        require(int(count) > 0 and 0 <= int(held) <= plan["buffers"]["gather_ram"], "gather budget")
        require((parallel == "true") == (env["CRIMSON_PLE_POOL"] == "rayon"), "gather workers")
    if h:
        require(m["reserve"] >= 3136 * MIB and m["headroom"] >= 0, "long budget")
        require(env["PF_KV_BUDGET"] == "1", "live guard")
        if env.get("CRIMSON_EK_BUDGET") == "1":
            budget = plan["expert_budget"]
            require(plan["automatic"] and budget["host_layers"] == h
                    and budget["margin"] >= m["headroom"]
                    and budget.get("overlay_bytes", 0) == plan["buffers"].get("sweep_tail", 0),
                    "automatic budget")
    else:
        require(plan["hot"] == ctx <= 131072 and not plan["weights"]["host"],
                "resident profile")
    return h


def joined(log, env, *, completed=None):
    """Charge completed transfers once. Supply fenced positions on cancellation."""
    measured = [(int(n), int(b)) for n, b in re.findall(
        r"^engine: XTX joined history layers=(\d+) h2d_bytes=(\d+)$", log, re.M)]
    if env.get("PF_C102_STREAM") != "1":
        require(not measured, "unexpected parallel copies")
        return 0
    expected = []
    windows = re.findall(r"^sweep begin pinned=true pages=(\d+) hot=\d+ total=(\d+)$", log, re.M)
    if completed is None:
        completed = [int(total) for _, total in windows]
    for (pages, total), n in zip(windows, completed, strict=True):
        require(pages == env["PF_KV_SWEEP_PAGES"], "unexpected sweep capacity")
        require(0 <= n <= int(total), "impossible handoff")
        pages = int(pages)
        layers = byte_count = 0
        for start in range(0, n, 8192):
            end = min(start + 8192, n)
            active = (end + 2047) // 2048
            if active > pages:
                break
            pinned = 2048 * min(active, (pages - active) // 9)
            # K and V are Q8, two 272-byte heads per cell and plane.
            size = max(0, start - pinned) * 2 * 2 * 272
            if end - start > 2048 and size >= 8 * MIB:
                layers += 10
                byte_count += size * 10
        if layers:
            expected.append((layers, byte_count))
    require(expected and measured == expected, "parallel history copy count")
    return sum(size for _, size in measured)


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


def read(root):
    swap = verify_files(root)

    def data(name):
        return json.loads((root / (name + ".json")).read_text())

    def lines(name):
        return list(map(json.loads, (root / (name + ".jsonl")).read_text().splitlines()))

    m, plan = data("manifest"), data("plan")
    log = (root / "server.log").read_text()
    engine = data("models")["data"][0]["meta"]["engine"]
    h = checks(m, plan, engine, log)
    records, tokens, rounds = lines("pilot"), lines("tokens"), lines("rounds")
    require(len(records) == 1 + len(m["cases"].split(",")) > 1, "missing request")
    env = m.get("env", m.get("settings"))
    binary, = [v for k, v in m["hashes"].items() if Path(k).name == "crimson-server"]
    health = usage(m, plan, lines("usage"), records[1]["unix"] * 1e9, swap)
    info = dict(arm=root.name, server_sha256=binary, ctx=m["ctx"], host=h, hot=plan["hot"], batch=plan["batch"],
                pages=int(env.get("PF_KV_SWEEP_PAGES", 0)), joined_h2d=joined(log, env),
                tail=overlay(log, env, plan), **transfers(log, env), **health)
    if env.get("CRIMSON_EK_DIRECTORY") == "1":
        # Cold prompts alternate restore and promotion. The 64-token
        # warm-up cannot promote. Count matrix bytes, excluding updates
        # to the address table and separately logged in-answer moves.
        switches = directory(log, env, plan)
        promotions = (switches + 1) // 2
        require(promotions < len(records), "too many expert copies")
        info.update(directory_switches=switches, promotions=promotions,
                    promoted_bytes=promotions * (472 + info["tail"]) * 1703936)
    idx = 0
    rows = []
    for pos, (r, t) in enumerate(zip(records, tokens, strict=True)):
        ans = r["result"]
        met = ans["timings"]
        n, seed, length = r["n"], r["case"], met["predicted_n"]
        require(n == met["prompt_n"] == t["prompt_n"] and seed == t["seed"],
                "prompt length or seed")
        require(0 < length == len(t["ids"]) <= r["budget"] and n+length <= m["ctx"], "length")
        require(met["cache_n"] == met["prefix_n"] == 0 and met["resume"] == "reset", "warm hit")
        if pos == 0:
            require(length == r["budget"] == 64, "warm-up")
        for field in ("input_hash", "request_hash"):
            require(re.fullmatch(r"[a-f0-9]{64}", r[field]), field)
        chunk = rounds[idx:idx + met["rounds"]]
        idx += len(chunk)
        require(len(chunk) == met["rounds"] and all(z["prompt_n"] == n and z["seed"] == seed
                                                    for z in chunk), "round alignment")
        order = [{k: v for k, v in z.items() if k != "t" and not k.endswith("_ms")} for z in chunk]
        evidence = dict(ids=t["ids"], rounds=order, counters=[met[k] for k in COUNTS],
                        result=[ans[k] for k in ("answer", "stop", "usage")])
        key = (n, seed, r["budget"], r["input_hash"], r["request_hash"])
        times = {k: (ans if k == "elapsed_ms" else met)[k] for k in TIMES}
        require(all(math.isfinite(v) and v > 0 for v in times.values()), "invalid timing")
        rows.append((key, evidence, times))
    require(idx == len(rounds), "unclaimed rounds")
    if info["period"]:
        require([h[0] for h in info["hits"]] == [len(t["ids"]) for t in tokens[1:]], "switch counts")
    return info, sorted(m["models"]), rows


def compare(left, right):
    a, ma, before = read(left)
    b, mb, after = read(right)
    require(ma == mb and a["ctx"] == b["ctx"], "different model or context")
    if a.get("hits") and b.get("hits") and a["host"] == b["host"] and a["hot"] == b["hot"]:
        if a["tail"] == b["tail"]:
            require([v[:2] for v in a["hits"]] == [v[:2] for v in b["hits"]], "fixed hits differ")
            if a["period"] == b["period"]:
                require(a["hits"] == b["hits"] and a["moves"] == b["moves"], "expert movement differs")
    cases = []
    for i, (x, y) in enumerate(zip(before, after, strict=True)):
        require(x[0] == y[0], f"request {i} differs")
        for field, value in x[1].items():
            require(y[1][field] == value, f"request {i} differs in {field}")
        if i:
            cases.append(dict(prompt=x[0][0], seed=x[0][1], output=len(x[1]["ids"]),
                              rounds=len(x[1]["rounds"]), before=x[2], after=y[2],
                              delta_pct={k: round(100 * (y[2][k]/v-1), 3)
                                         for k, v in x[2].items()}))
    return dict(before=a, after=b, cases=cases)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("before", type=Path)
    cli.add_argument("after", type=Path)
    args = cli.parse_args()
    print(json.dumps(compare(args.before, args.after), indent=2, allow_nan=False))
