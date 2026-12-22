"""Audit fault probes separately from mandatory per-lifecycle measurements."""

import hashlib
import struct

from pr25_audit import requests
from pr25_budget import check
from pr25_cases import LIFE, SIM_HOST, inventory
from pr25_evidence import Probe, check_hit, parity, prefix
from pr25_faults import controls
from pr25_io import digest, key, read, stream, strict
from pr25_layout import check_dispatch, loaded
from pr25_profiles import GIB, MIB, require
from pr25_supplement import safe
from pr25_trial import verify_memory


def predecessor(case, receipt, latest):
    p = latest.get(case["dependency"], {})
    require(
        p.get("status") == "PASS"
        and p["disk_hit"]
        and p["evidence"] == "GPU"
        and all(p[k] == receipt[k] for k in ("physical", "run", "build")),
        "unverified native predecessor",
    )


def unloads(path, name):
    root = path / "first"
    expected = {
        "privacy": ["public", "private"],
        "branches": ["left", "right", "left-hit", "right-hit"],
        "corruption": ["original"],
        "pressure": ["previous"],
    }.get(name, ["window" if name.startswith("window") else name])
    events = list(stream(root / "events.jsonl"))
    require([e["label"] for e in events] == expected, "wrong unload sequence")
    for label, event in zip(expected, events, strict=True):
        before = read(root / (label + "-before.json"))["engine"]
        m = read(root / (label + "-released.json"))["engine"]
        s = event["sample"]
        require(
            "resources" in before
            and "resources" not in m
            and before["worker_epoch"] == event["epoch"] == m["worker_epoch"] - 1
            and s["vram"] < 512 * MIB
            and s["gtt"] < 512 * MIB
            and not s["oom"]
            and not s["swap"],
            "worker not released",
        )


def preflight(path, case, stem="plan"):
    p = read(path / (stem + ".json"))
    lines = (path / (stem + ".log")).read_text().splitlines()
    require(
        (p["ctx"], p["kv"]) == (case["ctx"], case["kv"])
        and [strict(line) for line in lines if line.startswith('{"snapshot":')] == [p],
        "wrong fault preflight",
    )
    return p


def measured_peak(path, layout):
    target = layout["limits"]["cache_target"]
    disk = layout["disk"]
    budgets = {
        r["timings"]["cache_memory"]["budget_bytes"]
        for log in path.glob("*/requests.jsonl")
        for r in stream(log)
    }
    require(budgets == {target}, "missing or different cache budget")
    peak = verify_memory(path)
    if not peak:
        require(
            target == disk["checkpoint_slots"] == disk["park_target"] == 0 and disk["mode"] == "miss_budget",
            "unexpected zero cache peak",
        )
    return peak


def reopen(path, obs, details):
    h = details["header"]
    ids = (obs.prompt + obs.tokens)[: 4 * h["tokens"]]
    require(hashlib.sha256(ids).hexdigest() == h["ids_sha256"], "wrong exported branch")


def validate_switch(root, case, details):
    require(not check(preflight(root, case, "pinned"), cap=19456 * MIB), "pinned plan was not negative")
    unloads(root / "start", "pressure")
    attempts = list(stream(root / "start/first/refusals.jsonl"))
    require(attempts == details["refusals"] and len(attempts) == 4, "missing refusals")
    for j, v in enumerate(attempts):
        state = v["health"]
        require(
            v["phase"] == ("select" if j < 2 else "upload")
            and v["code"] == 503
            and v["reason"]
            and v["attempt"] == 1 + j % 2
            and v["epoch"] == attempts[0]["epoch"]
            and not state["pending"]
            and state["load_refused"]
            and state["status"] == "ok"
            and not state["loaded"],
            "unsafe lazy-load refusal",
        )
    native = dict(case["native"], placement="auto")
    sims = {
        v["device"]: v
        for v in inventory()
        if v["kind"] == "sim"
        and v["ctx"] == 16384
        and v["kv"] == "q8"
        and v["event"] == LIFE[0]
        and v["reserve_mib"] == 0
    }
    steps = requests(root / "start")
    live = Probe.load(steps["base-live"][0])
    header = read(root / "header.json")
    reopen(root, Probe.load(steps["export"][0]), {"header": header})
    original = None
    for name in (
        "start",
        "fresh",
        "manual",
        "batch",
        "ring",
        "generic",
        "rx7900gre",
        "rx7800xt",
        "rx7600xt",
        "return",
    ):
        folder = root / name
        row = sims.get(name, native)
        if name == "manual":
            row = dict(native, placement="manual")
        p = preflight(folder, case)
        pressure = 19456 * MIB if name == "fresh" else None
        cap = row["cap_mib"] * MIB if name in sims else pressure
        if not check(p, cap=cap, generic=name in sims):
            require(
                name in sims
                and details[name]["outcome"] == "capacity"
                and details[name]["reason"] == p["error"],
                "missing admitted transition",
            )
            continue
        layout = loaded(row, read(folder / "first/loaded.json"), p, pressure=pressure)
        require(layout == read(folder / "layout.json"), "switch layout")
        measured_peak(folder, layout)
        d = layout["decoder"]
        logs = requests(folder)
        if name in ("start", "return"):
            if name == "start":
                original = layout
            require(layout == original, "failed return")
            label = "recovered" if name == "start" else "return"
            path, data = logs[label]
            observed = check_hit(Probe.load(path), data["timings"], header, live, "q8")
            require(observed == details[label], "switch did not restore")
        else:
            path, data = logs["incompatible"]
            probe = Probe.load(path)
            check_dispatch(d, probe)
            disk = data["timings"]["disk_cache"]
            require(
                (
                    layout["layers"] != original["layers"]
                    or any(d[k] != original["decoder"][k] for k in ("batch", "chunk", "hot", "xtx_prefill"))
                )
                and probe.prompt == live.prompt
                and not probe.meta["reused"]
                and disk["source"] == "cold"
                and disk["reason"] == "incompatible"
                and disk["transferred"] == 0
                and disk == details[name]["report"],
                "layout not separated",
            )
    return 2


def check_case(path, case, d):
    name = case["name"]
    require(not list(path.rglob("*.conv")) and not list(path.rglob("*.part")), "cache still present")
    if name == "pressure":
        return validate_switch(path, case, d)
    pre = preflight(path, case)
    require(check(pre) and pre["disk_cache"]["mode"] == "stream", "bad admission")
    layout = loaded(case["native"], read(path / "first/loaded.json"), pre)
    require(layout == read(path / "layout.json"), "unexpected decoder")
    require(measured_peak(path, layout) == d["peak"] > 0, "changed peak")
    logs = requests(path)

    def obs(k):
        return Probe.load(logs[k][0])

    def stats(k):
        return logs[k][1]["timings"]

    def hit(k, r):
        return check_hit(obs(k), stats(k), d["header"], obs(r), "q8")

    def equal(x, y):
        require(parity(obs(x), obs(y)), f"{x} different from {y}")

    unloads(path, name)
    if name.startswith("window"):
        v = obs("export-window")
        equal("base-live", "export-window")
        reopen(path, v, d)
        require(
            v.meta["end_window"]
            and v.meta["rounds"][-1][3] > 0
            and d["header"]["end_win"]
            and v.meta["verify"] == d["width"] == int(name[6:])
            and d["header"]["point"] == v.meta["fed"]
            and hit("restored-window", "after-window") == d["hit"],
            "window not restored",
        )
    elif name == "privacy":
        equal("public", "base-A")
        reopen(path, obs("public"), d)
        require(
            len(d["observations"]) == 2
            and all(
                r["disk"]["reason"] == "private"
                and r["disk"]["source"] == "cold"
                and r["disk"]["transferred"] == 0
                for r in d["observations"]
            )
            and d["before"].keys() <= d["after"].keys()
            and hit("public-again", "base-live") == d["hit"],
            "privacy violation",
        )
    elif name == "corruption":
        equal("base-A", "original")
        equal("damaged", "cold")
        equal("other-follow", "retained")
        reopen(path, obs("original"), d)
        t = stats("damaged")
        require(
            d["corruption_offset"] + 1 == d["header"]["bytes"]
            and not t["cache_n"]
            and t["disk_cache"]["reason"] == "corrupt"
            and stats("retained")["unparked"],
            "unverified corruption fallback",
        )
        return 0
    elif name in ("stop", "eos"):
        from pr25_endings import verify

        verify(path, logs, d, name == "stop")
    elif name == "sampling":
        equal("base-A", "original")
        reopen(path, obs("original"), d)
        require(
            d["seed"] == 90625
            and hit("sampled", "base-live") == d["hit"]
            and logs["sampled"][1]["finish"] == logs["base-live"][1]["finish"],
            "sampling mismatch",
        )
    elif name == "quota":
        reopen(path, obs("conversation-2"), d)
        equal("quota-A", "conversation-2")
        versions = [obs("conversation-" + str(j)) for j in range(3)]
        require(
            all(stats("conversation-" + n)["parked"] for n in ("1", "2"))
            and all(
                v.meta["prompt"] == case["ctx"] - 1024
                and v.meta["reused"] <= max((prefix(v.prompt, old.prompt) for old in versions[:j]), default=0)
                for j, v in enumerate(versions)
            )
            and all(
                prefix(v.prompt, earlier.prompt) < 1024
                for j, v in enumerate(versions)
                for earlier in versions[:j]
            )
            and hit("latest", "quota-live") == d["hit"]
            and stats("latest")["disk_cache"]["source"] == "disk"
            and stats("latest")["cache_n"] == d["header"]["point"] > 0
            and GIB // 2 < d["header"]["bytes"] <= GIB,
            "unverified quota",
        )
    elif name == "branches":
        from pr25_fault_http import shared_checkpoint

        left, right = obs("left"), obs("right")
        common = prefix(left.prompt, right.prompt)
        require(
            d["entries"] >= 2
            and common < min(left.meta["prompt"], right.meta["prompt"])
            and common + 64 >= max(left.meta["prompt"], right.meta["prompt"]),
            "missing short branch edit",
        )
        shared = shared_checkpoint(d["headers"]["left"], common, right.meta["prompt"])
        reset = path / "first" / (str(obs("right-independent").meta["index"]) + ".reset")
        require(
            d["shared"] == shared
            and shared["point"] <= common
            and reset.read_text() == "fresh\n"
            and not left.meta["reused"]
            and not obs("left-independent").meta["reused"]
            and check_hit(right, stats("right"), shared, obs("right-independent"), "q8") == d["replay"]
            and check_hit(obs("right-independent"), stats("right-independent"), shared, right, "q8")
            == d["replay"],
            "mismatched reuse of the common branch checkpoint",
        )
        for arm in ("left", "right"):
            equal(arm + "-hit", arm + "-live")
            equal(arm, arm + "-independent")
            h = d["headers"][arm]
            reopen(path, obs(arm + "-independent"), {"header": h})
            t = stats(arm + "-hit")
            require(
                t["disk_cache"]["source"] == "disk"
                and t["cache_n"] == d["arms"][arm]["point"] == obs(arm).meta["fed"] > 0
                and check_hit(obs(arm + "-hit"), t, h, obs(arm + "-live"), "q8") == d["arms"][arm],
                "branch not restored",
            )
        # Two prefix replays of the right-hand history, then two branch-specific hits.
        return 4
    else:
        raise ValueError("unrecognized check")
    return 1


def records(out, mode, table, server, latest):
    root = out / "faults"
    session = read(out / "live/session.json")
    registered = {v["id"]: v for v in controls(session["paged"], endings=True)}
    manifest = list(stream(root / "selection-delta.jsonl"))
    selected = {v["id"]: v for v in manifest}
    require(
        len(manifest) == len(selected) and all(registered[i] == v for i, v in selected.items()),
        "changed fault manifest",
    )
    seen = set()
    log = list(stream(root / "guard.jsonl"))
    require(
        log
        and log[0]["event"] == "acquired"
        and log[-1]["event"] == "released"
        and all(
            v["pci"] == session["pci"] and v["name"] == session["device"]
            for v in log
            if v["event"] == "acquired"
        ),
        "wrong hardware",
    )
    for r in stream(root / "results.jsonl"):
        i = r["id"]
        pair = (i, r["attempt"])
        require(
            pair not in seen
            and type(r["attempt"]) is int
            and r["attempt"] > 0
            and r["status"] in ("PASS", "BLOCKED_HW", "FAIL", "BLOCKED_SAFETY")
            and r["mode"] == mode == "nightly"
            and r["build"] == session["build"] == digest(server)
            and selected[i] == table[i]
            and r["path"] == f"{table[i]['name']}-{r['attempt']:03d}"
            and session["physical"] == r["physical"] == SIM_HOST
            and r["run"] == key(session),
            "bad fault receipt",
        )
        seen.add(pair)
        path = safe(root, r["path"])
        spec = read(path / "attempt.json")
        require(
            spec["case"] == table[i] and all(r[k] == spec[k] for k in r.keys() & spec.keys()),
            "wrong fault row",
        )
        failure = (path / "failure.json").exists()
        require(
            read(path / ("failure.json" if failure else "result.json")) == r
            and failure == (r["status"] in ("FAIL", "BLOCKED_SAFETY")),
            "conflicting fault",
        )
        if r["status"] == "PASS":
            try:
                require(r["evidence"] == "HTTP", "incorrect evidence")
                predecessor(table[i], r, latest)
                r["verified_hits"] = check_case(path, table[i], r["details"])
                r["reason"] = table[i]["reason"]
            except (OSError, ValueError, TypeError, KeyError, IndexError, struct.error) as error:
                r.update(status="FAIL", reason="evidence: " + str(error))
        yield dict(r, root="faults")
