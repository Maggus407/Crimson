"""Independently audit primary receipts from a private validation tree."""

import hashlib
import math
from pathlib import Path

from pr25_budget import check
from pr25_evidence import Probe, check_hit, delta, parity, prefix
from pr25_io import digest, key, read, stream, strict
from pr25_layout import check_dispatch, reference
from pr25_parking import check_control, parking
from pr25_profiles import GIB, MIB, NAMES, physical, require
from pr25_refs import References, fingerprint, proof_key
from pr25_telemetry import declined, load_pair, strict_control


def receipts(root, registered, mode):
    """Match by full case ID, explicit mode, build, source and attempt number."""
    root = Path(root).resolve()
    session = read(root / "session.json")
    require(session["mode"] == mode, "mode changed")
    require(
        session["schema"] == session["reference_version"] == 3
        and (mode in ("nightly", "standard") or not session["dedupe"]),
        "invalid session",
    )
    real = "AMD Radeon " + NAMES[session["physical"]]
    require(session["device"].split(": ", 1)[-1].split(" (RADV ")[0] == real, "wrong native adapter")
    guards = list(stream(root / "guard.jsonl"))
    require(
        guards
        and guards[0]["event"] == "acquired"
        and all(
            v["pci"] == session["pci"] and v["name"] == session["device"]
            for v in guards
            if v["event"] == "acquired"
        ),
        "physical device changed",
    )
    run = key(session)
    records = {}
    for v in stream(root / "results.jsonl"):
        i = v["id"]
        require(i in registered and v["mode"] == mode and v["run"] == run, "unregistered evidence")
        require(type(v["attempt"]) is int and v["attempt"] > 0, "bad attempt")
        slot = i, v["attempt"]
        require(slot not in records, "duplicate result")
        path = root / v["path"]
        require(not path.is_symlink() and path.resolve().parent == root / "cases", "wrong case directory")
        attempt = read(path / "attempt.json")
        require(
            all(attempt[k] == v[k] for k in ("id", "mode", "attempt", "path", "run", "physical", "script")),
            "receipt conflicts with attempt",
        )
        expected = registered[i]
        row = attempt["case"]
        require(
            row == expected
            and session["physical"] == physical(row) == v["physical"]
            and v["profile_name"] == row["device"],
            "wrong target or physical hardware",
        )
        failure = (path / "failure.json").exists()
        require(read(path / ("failure.json" if failure else "result.json")) == v, "conflicting receipt")
        require(not failure or v["status"] in ("FAIL", "BLOCKED_SAFETY"), "failed attempt passed")
        require(
            failure
            or v["status"] in ("BLOCKED_HW", "BLOCKED_ENV")
            or v["evidence"] in ("PLAN", "SIM_XTX" if row["kind"] == "sim" else "GPU"),
            "wrong evidence category",
        )
        records[slot] = dict(v, invalid=(path / "invalid.json").exists())
    return session, records


def capacity(path, row, v):
    p = read(path / "plan.json")
    check_control(row, p["buffers"])
    log = (path / "plan.log").read_text()
    require(
        [strict(s) for s in log.splitlines() if s.startswith('{"snapshot":')] == [p], "raw preflight changed"
    )
    require(
        p["snapshot"]["name"].split(" (RADV ")[0] == "AMD Radeon " + NAMES[v["physical"]],
        "wrong planned device",
    )
    sim = row["kind"] == "sim"
    if row.get("calibration") == "A3":
        size = p["snapshot"]["device"]["size"]
        require(
            ((row["nominal_gib"] - 1) * GIB <= size <= row["nominal_gib"] * GIB)
            == (v["status"] != "BLOCKED_ENV"),
            "invalid RADV override evidence",
        )
    require(
        v["kind"] == row["kind"]
        and v["plan_key"] == key(p)
        and v["short"] == p["short_bytes"]
        and (p["ctx"], p["kv"]) == (row["ctx"], row["kv"]),
        "wrong admission receipt",
    )
    fits = check(p, cap=row["cap_mib"] * MIB if sim else None, generic=sim and row.get("calibration") != "A1")
    require(fits == v["fits"], "wrong plan status")
    if v["status"] == "EXPECTED_REJECT":
        if not fits:
            require(
                v["evidence"] == "PLAN"
                and not v["disk_hit"]
                and v["reason"] == p["error"]
                and any(v["short"].values())
                and not (path / "first").exists(),
                "not a capacity refusal",
            )
        else:
            require(
                p["disk_cache"]["available"] < p["disk_cache"]["minimum"]
                and v["live_cold"]
                and not v["disk_hit"],
                "no declined optional cache",
            )
    if v["status"] == "PASS":
        require(
            fits and v["disk_hit"] and v["stable"] and v["evidence"] == ("SIM_XTX" if sim else "GPU"),
            "missing device proof",
        )
    if v["status"] == "PLANNED_FIT":
        require(fits and row.get("diagnostic") and v["evidence"] == "PLAN", "plan is not a GPU test")
    return p


def requests(path):
    path = path.resolve()
    logs = {}
    files = set()
    for src in sorted(path.glob("*/requests.jsonl")):
        for record in stream(src):
            name = record["label"]
            proof = src.parent / record["probe"]
            require(
                name not in logs and proof.resolve().parent == src.parent and proof not in files,
                "duplicate or unsafe probe",
            )
            files.add(proof)
            t = record["timings"]
            u = record["usage"]
            require(
                u["prompt_tokens"] == t["prompt_n"] + t["cache_n"]
                and u["completion_tokens"] == t["predicted_n"]
                and u["prompt_tokens_details"]["cached_tokens"] == t["cache_n"]
                and u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"],
                "HTTP usage disagrees with engine",
            )
            logs[name] = proof, record
    return logs


def arm_proof(refs, path, spec, r, arm):
    value = r["arms"][arm]
    require(value["arm"] == arm and value["case"] == r["id"] and value["run"] == r["run"], "foreign arm")
    raw = proof_key(r["run"], arm, spec)
    if value["action"] == "REFERENCE_REUSED":
        require(value["key"] == fingerprint(raw) and value["source"] != r["id"], "invalid reference")
        group = value["key"]
        require(refs.enabled and not (refs.index / (group + ".blocked")).exists(), "ineligible reference")
        src, probe = refs.original(refs.index / (group + ".json"), raw, r["id"], arm)
        obs, confirmed = refs.confirm(refs.index / (group + ".checked"), src, probe, raw, r["id"], arm, group)
        require(confirmed == value, "different source")
    else:
        require(value["action"] == "EXECUTED" and value["source"] == r["id"], "unknown arm action")
        f = refs.path(value["path"])
        require(f.parent == path / "first" and digest(f) == value["sha256"], "bad original probe")
        if value["key"]:
            require(
                value["key"] == fingerprint(raw) and refs.path(value["claim"]).read_bytes() == raw,
                "bad typed claim",
            )
        obs = Probe.load(f)
    require(obs.prompt == spec["input"]["rendered"], "arm prompt mismatch")
    return obs


def audit(root, session, row, r, server):
    require(
        not r["invalid"]
        and r["status"] in {"PASS", "PLANNED_FIT", "EXPECTED_REJECT", "BLOCKED_ENV", "BLOCKED_HW"},
        "invalid attempt",
    )
    path = root / r["path"]
    p = capacity(path, row, r)
    if r["status"] != "PASS":
        if r["status"] == "EXPECTED_REJECT" and p["fits"]:
            require(digest(server) == session["build"], "binary changed")
            steps = requests(path)
            declined(path, row, p, r, steps)
            return steps
        return
    require(digest(server) == session["build"], "binary changed")
    layout = load_pair(path, row, p, r)
    check_control(row, layout["limits"])
    restart = row["event"] == "sigterm-restart"
    steps = requests(path)
    a = Probe.load(steps["A-ram"][0])
    check_dispatch(layout["decoder"], a)
    require(
        a.meta["prompt"] == row.get("target", row["ctx"] - 1024) and not a.meta["reused"],
        "primary length mismatch",
    )
    before = Probe.load(steps["A-disk"][0])
    disk = Probe.load(steps["T-disk"][0])
    require(
        parity(before, a)
        and not before.meta["reused"]
        and disk.meta["adapter_sha256"] == a.meta["adapter_sha256"],
        "non-independent export",
    )
    require((path / ("restart" if restart else "first")) == disk.path.parent, "wrong reload process")
    header = read(path / "header.json")
    payload = (before.prompt + before.tokens)[: 4 * header["tokens"]]
    require(
        len(payload) == 4 * header["tokens"]
        and header["tokens"] <= before.meta["fed"]
        and hashlib.sha256(payload).hexdigest() == header["ids_sha256"]
        and header["common"] == min(prefix(payload, disk.prompt), disk.meta["prompt"] - 1),
        "file is not the measured conversation",
    )
    require(
        header["bytes"] == r["export_bytes"]
        and header["point"] == max(x for x in header["points"] if x <= header["common"]),
        "wrong best point",
    )
    quota = 32 if row["ctx"] > 524288 else 16 if row["ctx"] > 262144 else 8
    claim = reference(row, server, layout, a, disk.prompt, quota)
    refs = References(root, r["run"], session["dedupe"])
    live = arm_proof(refs, path, claim, r, "live")
    cold = arm_proof(refs, path, claim, r, "cold")
    require(
        delta(live, disk) == r["parity"]["disk"]
        and delta(live, cold) == r["parity"]["cold"]
        and live.meta["eog"] == disk.meta["eog"]
        and live.meta["rounds"] == disk.meta["rounds"],
        "incorrect parity or speculation evidence",
    )
    if row.get("independent") or not session["dedupe"]:
        require(
            all(v["action"] == "EXECUTED" and v["reason"] == "disabled" for v in r["arms"].values()),
            "unauthorized shared proof",
        )
    require(live.meta["reused"] > 0 and cold.meta["reused"] == 0, "incorrect reference state")
    require(
        check_hit(disk, steps["T-disk"][1]["timings"], header, live, row["kv"]) == r["proof"],
        "disk evidence mismatch",
    )
    ram = parking(
        p,
        layout,
        steps["B"][1]["timings"],
        steps["T-ram"][1]["timings"],
        required=row.get("require_park", False),
    )
    warm = Probe.load(steps["T-ram"][0])
    require(
        ram == r["ram"] == read(path / "ram.json")
        and warm.prompt == live.prompt
        and warm.meta["reused"] == ram["reused"]
        and delta(live, warm) == r["parity"]["ram"],
        "unverified RAM control",
    )
    if ram["unparked"]:
        require(parity(live, warm), "unverified RAM reuse")
    strict_control(path, steps, cold, live, r["parity"])
    require(
        not list((path / "cache").glob("*.conv")) and not list((path / "cache").glob("*.part")),
        "cache not retired",
    )
    require(math.isfinite(r["seconds"]) and r["seconds"] > 0, "duration missing")
    return steps
