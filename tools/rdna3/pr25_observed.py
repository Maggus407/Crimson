"""Join synthetic estimates, raw device limits, decoder evidence and return controls."""

import subprocess
from collections import defaultdict

from pr25_budget import check
from pr25_io import digest, encode, key, read, stream, strict
from pr25_offline import clean_env
from pr25_profiles import GIB, MIB, PROFILES, raw_snapshot, require
from pr25_replay import request
from pr25_schedule import signature

FIELDS = (
    "fits",
    "ctx",
    "hot",
    "kv",
    "seqs",
    "spec",
    "chunk",
    "batch",
    "xtx_prefill",
    "layers",
    "weights",
    "expert_cache_bytes",
)


def stage(row):
    name = row["id"]
    if name.startswith("extra/cal/"):
        return "extra/cal/A4"
    if name.startswith("extra/a3/"):
        return "extra/a3/A4"
    short = row["ctx"] == 16384 and row["kv"] == "q8"
    return "extra/after/" + ("sim-short" if short else "simulate") + "/A4"


def match_control(root, row, r, earlier):
    """Compare the original and the fresh process again during local review."""
    from pr25_campaign import compare_independent

    source = "extra/start/A0" if row.get("calibration") == "A4" else row.get("crosscheck")
    if source:
        original = earlier.get(source, {})
        require(
            original.get("status") == "PASS"
            and original["run"] == r["run"]
            and original["path"] != r["path"]
            and r["status"] == "PASS",
            "missing earlier independent comparison",
        )
        compare_independent(root, original, r)
        r["crosschecked"] = source


def observe(row, r, p):
    s = p["snapshot"]
    generic = row.get("calibration") != "A1"
    shape = {k: p[k] for k in FIELDS}
    raw = raw_snapshot(s)
    kernels = None
    if "profile" in r:
        decoder = r["profile"]["decoder"]
        kernels = {
            k: decoder[k]
            for k in (
                "verify_cols",
                "mtp_depth",
                "prefill",
                "xtx_prefill",
                "expert_replica",
                "window_prefill",
            )
        }
    return {
        "id": r["id"],
        "attempt": r["attempt"],
        "mode": r["mode"],
        "path": r["path"],
        "physical": r["physical"],
        "target": row["device"],
        "target_policy": PROFILES[row["device"]],
        "cap": row["cap_mib"],
        "reserve": row["reserve_mib"],
        "cap_bytes": s["cap_bytes"],
        "snapshot": s,
        "raw": raw,
        "actual_kernels": kernels,
        "plan": shape,
        "plan_key": key(p),
        "profile": r.get("profile"),
        "status": r["status"],
        "short": p["short_bytes"],
        "evidence": r["evidence"],
        "generic": generic,
        "paged": p["buffers"]["ple_mapping"] == GIB,
        "decoder_checked": bool(kernels),
        "disk_mode": p["disk_cache"]["mode"],
        "signature": signature(p) if generic and p["fits"] else None,
        "return_id": stage(row) if r["mode"] == "nightly" else None,
        "observed_replay": "PENDING",
    }


def match_plan(q, observed, pair):
    require(q["id"] == pair["id"] == observed["id"], "mixed replay IDs")
    for p in (pair["off"], pair["on"]):
        check(p, q["snapshot"], observed["cap"] * MIB, generic=observed["generic"])
    require("disk_cache" not in pair["off"], "unmatched off plan")
    require(all(pair["off"][k] == pair["on"][k] for k in FIELDS), "disk changed decoder")
    require(key(pair["on"]) == observed["plan_key"], "measured heap replay differs from device plan")
    observed["observed_replay"] = "MATCH"
    observed["replayed_pair"] = key(pair)


def enrich(out, table, attempts, sim, planner):
    if not sim:
        return
    src = out / "offline/sim.jsonl"
    baseline = {v["id"]: v["on"] for v in stream(src)} if src.is_file() else {}
    order = {(v["id"], v["attempt"]): index for index, v in enumerate(attempts)}
    latest = {v["id"]: v for v in attempts}
    groups = defaultdict(list)
    for obs in sim:
        i = obs["id"]
        row = table[i]
        ref = baseline.get(row.get("primary", i))
        obs["synthetic_delta"] = None
        if ref:
            obs["synthetic_plan"] = key(ref)
            obs["synthetic_delta"] = {k: ref[k] for k in FIELDS if ref[k] != obs["plan"][k]}
            obs["synthetic_disk_mode"] = ref["disk_cache"]["mode"]
            obs["synthetic_ple"] = ref["buffers"]["ple_mapping"]
        target = obs["return_id"]
        if target:
            ctrl = latest.get(target, {})
            valid = (
                ctrl.get("status") == "PASS"
                and ctrl.get("crosschecked") == "extra/start/A0"
                and order[(target, ctrl["attempt"])] > order[(i, obs["attempt"])]
            )
            obs["return_check"] = "PASS" if valid else "PENDING"
            if valid:
                obs["return_attempt"] = ctrl["attempt"]
        groups[obs["generic"], obs["paged"]].append(obs)
    if planner is None:
        return
    require(digest(planner) == read(out / "offline/inputs.json")["planner"], "unverified planner")
    for (generic, paged), rows in groups.items():
        env = clean_env(generic)
        if paged:
            env["CRIMSON_VALIDATION_PAGED_PLE"] = "1"
        requests = [request(table[v["id"]], v["raw"]) for v in rows]
        result = subprocess.run(
            [planner],
            input="".join(map(encode, requests)),
            capture_output=True,
            text=True,
            env=env,
            check=True,
            timeout=300,
        )
        for q, observed, line in zip(requests, rows, result.stdout.splitlines(), strict=True):
            match_plan(q, observed, strict(line))
