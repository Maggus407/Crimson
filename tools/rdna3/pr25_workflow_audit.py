"""Independently join the code and retrieval control to its native measurement."""

import hashlib

from pr25_audit import requests
from pr25_budget import check
from pr25_cases import SIM_HOST
from pr25_evidence import Probe, check_hit, delta, parity, prefix
from pr25_integrity import released
from pr25_io import digest, key, read, stream, strict
from pr25_layout import check_dispatch, loaded
from pr25_profiles import require
from pr25_retrieval import SAMPLING, positions, score, verify_policy
from pr25_supplement import safe
from pr25_trial import verify_memory
from pr25_workflow import obligations


def verify_turn(folder, case, data, pre):
    from pr25_fault_audit import measured_peak, unloads

    root = folder / "first"
    layout = read(folder / "layout.json")
    unloads(folder, "workflow")
    require(measured_peak(folder, layout) == data["peak"], "changed tool memory counters")
    for label in ("loaded", "reloaded"):
        require(
            layout == loaded(case["native"], read(root / (label + ".json")), pre), "workflow layout changed"
        )
    logs = requests(folder)
    scenario = read(folder / "scenario.json")
    answers = read(folder / "answers.json")
    require(
        set(answers) == {"live", "disk", "cold"} and answers["live"] == answers["disk"],
        "different workflow responses",
    )
    target = case["ctx"] - 1024
    marks = positions(target, pre["hot"])
    codes = scenario["codes"]
    require(
        data["ids"] == target
        and marks == data["positions"] == scenario["marks"]
        and marks.keys() == codes.keys()
        and len(set(codes.values())) == len(codes),
        "bad marker positions",
    )
    scores = {name: score(v, codes) for name, v in answers.items()}
    require(scores == data["scores"], "changed scores")
    probes = {name: Probe.load(a[0]) for name, a in logs.items()}
    require(
        scenario["sampling"] == data["sampling"] == SAMPLING and scenario["greedy"] != scenario["turn"],
        "wrong tool sampler",
    )
    for label, probe in probes.items():
        verify_policy(probe.meta, logs[label][1]["timings"], label in ("tool-strict", "tool-strict-empty"))
    a = probes["history"]
    b = probes["history-export"]
    check_dispatch(layout["decoder"], a)
    live, cold, disk = [probes["tool-" + name] for name in ("live", "cold", "disk")]
    require(
        parity(a, b) and a.meta["prompt"] == target and not a.meta["reused"] and not b.meta["reused"],
        "different history",
    )
    require(
        not cold.meta["reused"]
        and live.meta["reused"]
        and cold.prompt == live.prompt
        and data["cold_delta"] == delta(live, cold),
        "cold workflow mismatch",
    )
    first, second = probes["tool-strict"], probes["tool-strict-empty"]
    require(
        not list(root.glob("*.strict"))
        and not second.meta["reused"]
        and first.prompt == live.prompt
        and parity(first, second)
        and data["strict"] == delta(first, second),
        "strict comparison failed",
    )
    header = data["header"]
    history = b.prompt + b.tokens
    fed = history[: 4 * header["tokens"]]
    require(
        len(fed) == 4 * header["tokens"] and header["ids_sha256"] == hashlib.sha256(fed).hexdigest(),
        "different file",
    )
    limit = min(prefix(live.prompt, fed), live.meta["prompt"] - 1)
    require(
        max(x for x in header["points"] if x <= limit) == header["point"]
        and header["common"] == limit
        and data["turn_ids"] == live.meta["prompt"]
        and data["common"] == prefix(history, live.prompt),
        "bad continuation point",
    )
    require(
        data["proof"] == check_hit(disk, logs["tool-disk"][1]["timings"], header, live, "q8")
        and live.meta["rounds"] == disk.meta["rounds"]
        and live.meta["eog"] == disk.meta["eog"]
        and verify_memory(folder) == data["peak"],
        "wrong proof",
    )


def records(out, mode, table, server, latest, *, limits=False):
    base = out / ("limits" if limits else "workflows")
    session = read(out / "live/session.json")
    require(
        session["mode"] == mode == "nightly"
        and session["physical"] == SIM_HOST
        and session["build"] == digest(server),
        "mixed retrieval campaigns",
    )
    expected = {r["id"]: r for r in obligations(limits)}
    require(
        list(stream(base / "selection-delta.jsonl")) == list(expected.values()), "changed workflow manifest"
    )
    log = list(stream(base / "guard.jsonl"))
    require(
        released(base)
        and log[0]["event"] == "acquired"
        and all(
            v["pci"] == session["pci"] and v["name"] == session["device"]
            for v in log
            if v["event"] == "acquired"
        ),
        "wrong hardware",
    )
    seen = set()
    for r in stream(base / "results.jsonl"):
        i = r["id"]
        case = expected[i]
        k = (i, r["attempt"])
        require(
            k not in seen
            and type(r["attempt"]) is int
            and r["attempt"] > 0
            and case == table[i]
            and r["mode"] == mode
            and r["physical"] == SIM_HOST
            and r["run"] == key(session)
            and r["build"] == session["build"],
            "unknown workflow",
        )
        seen.add(k)
        folder = safe(base, r["path"])
        pre = read(folder / "attempt.json")
        require(
            pre["case"] == case and all(pre[n] == r[n] for n in pre.keys() & r.keys()),
            "changed workflow attempt",
        )
        failure = r["status"] in ("FAIL", "BLOCKED_SAFETY")
        require(read(folder / ("failure.json" if failure else "result.json")) == r, "incorrect report")
        if not failure:
            p = read(folder / "plan.json")
            require(
                key(p) == r["plan_key"]
                and (p["ctx"], p["kv"]) == (case["ctx"], case["kv"])
                and p["snapshot"]["cap_bytes"] is None
                and p["snapshot"]["name"] == session["device"].split(": ", 1)[-1].split(", ", 1)[0]
                and r["short"] == p["short_bytes"]
                and [
                    strict(line)
                    for line in (folder / "plan.log").read_text().splitlines()
                    if line.startswith('{"snapshot":')
                ]
                == [p],
                "changed preflight",
            )
            fits = check(p) and p["disk_cache"]["mode"] == "stream"
            prior = latest[case["dependency"]]
            require(prior["physical"] == SIM_HOST and prior["run"] == r["run"], "wrong native campaign")
            available = prior["status"] == "PASS" and prior["disk_hit"] and prior["evidence"] == "GPU"
            if r["status"] == "PASS":
                require(
                    fits and pre["prior"] and available and r["disk_hit"] and r["evidence"] == "HTTP",
                    "missing prior restore",
                )
                if limits:
                    from pr25_limits import audit

                    r["timing"] = audit(folder, case, r, p)
                else:
                    verify_turn(folder, case, r["details"], p)
                r["verified_hits"] = 1
            else:
                require(
                    r["status"] == "BLOCKED_HW" and not r["disk_hit"] and (not fits or not available),
                    "unexpected block",
                )
        yield dict(r, root=base.name)
