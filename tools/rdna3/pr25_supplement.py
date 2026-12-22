"""Audit predeclared supplemental controls. Never infer a disk hit from a status row."""

import re
from collections import Counter
from pathlib import Path

from pr25_budget import check
from pr25_cases import SIM_HOST
from pr25_controls import TESTS
from pr25_edges import GROUPS, parse_errors, validate
from pr25_io import append, digest, read, stream
from pr25_profiles import MIB, require


def safe(root, sub):
    p = root / sub
    require(
        not p.is_symlink() and p.resolve().is_relative_to(root.resolve()) and p.is_dir(),
        "evidence outside run",
    )
    return p


def files(path):
    data = {}
    for p in path.rglob("*"):
        require(not p.is_symlink() and (p.is_dir() or p.is_file()), "unsafe evidence")
        if p.is_file():
            require(p.suffix not in (".conv", ".part"), "raw state in evidence")
            data[str(p.relative_to(path))] = digest(p)
    return data


def controls(root, *, expected=None):
    guard = list(stream(root / "guard.jsonl"))
    require(
        guard[0]["event"] == "acquired"
        and "RX 7900 XTX" in guard[0]["name"]
        and guard[-1]["event"] == "released",
        "missing hardware guard",
    )
    s = guard[-1]["sample"]
    require(
        s["busy"] < 10 and s["vram"] < 512 * MIB and s["gtt"] < 512 * MIB and not s["oom"] and not s["swap"],
        "device not released",
    )
    require(
        all(
            v["rc"] == (expected or {}).get(v["log"], 0) and not v.get("watchdog")
            for v in guard
            if v["event"] == "process"
        ),
        "guard process error",
    )
    return guard


def health(root, hashes, mode):
    guard = controls(root, expected={"tight.log": 2})
    require(
        [v["log"] for v in guard if v["event"] == "process"] == ["normal.log", "tight.log", "server.log"],
        "missing health control",
    )
    probe = safe(root, "probe")
    trial = read(probe / "attempt.json")
    row = read(probe / "result.json")
    require(
        trial["id"] == "fault/http/refusal"
        and trial["mode"] == mode
        and trial["build"] == hashes["C-off"]
        and row["status"] == "PASS"
        and all(trial[k] == row[k] for k in trial),
        "changed health control",
    )
    tight = read(probe / "tight.json")
    require(
        check(read(probe / "normal.json"))
        and not check(tight, cap=19456 * MIB)
        and tight["short_bytes"]["device"] > 0,
        "invalid pressure",
    )
    first = safe(probe, "first")
    attempts = list(stream(first / "refusals.jsonl"))
    epoch = read(first / "epoch.json")["engine"]["worker_epoch"]
    require(
        attempts == row["attempts"] and len(attempts) == 4 and not list(first.glob("*.probe")),
        "incomplete refusal control",
    )
    for j, v in enumerate(attempts):
        state = v["health"]
        phase = "select" if j < 2 else "upload"
        engine = read(first / f"{phase}-{j % 2}.json")["engine"]
        require(
            v["phase"] == phase
            and v["code"] == 503
            and v["attempt"] == 1 + j % 2
            and v["cap_mib"] == 19456
            and "device: need" in v["reason"]["error"]["message"]
            and v["epoch"] == epoch == engine["worker_epoch"]
            and "resources" not in engine
            and state["load_refused"]
            and state["status"] == "ok"
            and not state["pending"]
            and not state["loaded"],
            "health refusal not proven",
        )
    yield {
        "id": trial["id"],
        "evidence": "HTTP",
        "build": trial["build"],
        "reason": "503 twice at selection and twice before upload, load_refused and same live worker",
    }


def engine(root, hashes, table):
    guard = controls(root)
    require(any(v.get("log") == "engine.log" for v in guard), "missing engine process")
    results = list(stream(root / "controls.jsonl"))
    if "extra/controls/device_and_budgets" in table:
        require(
            [v["log"] for v in guard if v["event"] == "process"]
            == [f"control-{n}.log" for n in (16384, 65536, 131072)] + [k + ".log" for k in TESTS],
            "incomplete control sequence",
        )
        for (name, tests), r in zip(TESTS.items(), results, strict=True):
            logged = (root / (name + ".log")).read_text()
            require(
                r["id"] == "extra/controls/" + name
                and r["server"] == hashes["C-off"]
                and r["tests"] == tests
                and r["passed"]
                and 0 < r["seconds"] < 1800
                and f"test result: ok. {len(tests)} passed; 0 failed" in logged,
                "failed control " + name,
            )
            if name == "load":
                require("verified 911 tensors" in logged and "mismatches []" in logged, "upload mismatch")
            if name == "window":
                require("positions differing from plain decoding: 0" in logged, "window mismatch")
            for test in tests:
                i = "extra/controls/" + test
                require(
                    table[i]["build"] == r["build"] and logged.count("test " + test + " ...") == 1,
                    "wrong control binary or test",
                )
                if name != "engine":
                    yield {
                        "id": i,
                        "evidence": "GPU",
                        "build": r["build"],
                        "reason": "guarded " + name + " control",
                    }
    require(
        sum(v["id"] == "extra/controls/engine" and v["passed"] and 0 < v["seconds"] < 1800 for v in results)
        == 1,
        "engine control failed",
    )
    for n in (16384, 65536, 131072):
        require(check(read(root / f"control-{n}.json")), "insufficient control budget")
    log = (root / "engine.log").read_text()
    require(
        "test result: ok. 2 passed; 0 failed" in log
        and "RX 7900 XTX" in log
        and all(
            "hot=" + str(h) + " vision=" + v + " points=" in log
            for h, v in [(131072, "true"), (4096, "true"), (4096, "false")]
        ),
        "missing disk layouts",
    )
    w = re.search(r"accepted=([1-4]) verify=4 points=\[([\d, ]+)\] bytes=(\d+)", log)
    require(w and len(w[2].split(",")) == 6, "verify window untested")
    size = int(w[3])
    require(
        all(
            re.search(rf"read failure at byte {n}, recovered [1-9]\d* tokens", log)
            for n in (0, size // 2, size - 1)
        ),
        "no recovered corruption",
    )
    for test in TESTS["engine"]:
        i = "extra/controls/" + test
        require(
            log.count("test " + test + " ...") == 1 and table[i]["build"] == hashes["engine"],
            "different binary or test",
        )
        yield {"id": i, "evidence": "GPU", "build": hashes["engine"], "reason": "guarded engine control"}


def cpu(root, mode, hashes):
    summary = read(root / "complete.json")
    info = read(root / "provenance.json")
    require(
        info["mode"] == mode and info["planner"] == hashes["planner"] and info["server"] == hashes["C-off"],
        "wrong boundary binaries",
    )
    for group in GROUPS:
        if group == "cli":
            errors = list(parse_errors())
            attempts = list(stream(root / "cli-negative.jsonl"))
            require(len(attempts) == summary["cli"] == len(errors), "missing CLI attempt")
            for r, (name, _, error, _) in zip(attempts, errors, strict=True):
                require(
                    r["id"] == "edge/offline/cli/" + name and r["exit"] == 2 and error in r["message"],
                    "wrong CLI rejection",
                )
            n = len(errors)
        else:
            req = root / (group + ".input.jsonl")
            data = root / (group + ".jsonl")
            stats = summary[group]
            require(digest(req) == stats["input"] and digest(data) == stats["output"], "edge proof changed")
            ids = set()
            counts = Counter()
            for a, b, c in zip(
                stream(req), stream(data), stream(root / (group + ".results.jsonl")), strict=True
            ):
                require(a["id"] not in ids and validate(a, b) == c, "duplicate or altered fixture")
                ids.add(a["id"])
                counts["FIT" if c["fits"] else "REJECT"] += 1
            n = len(ids)
            require(n == stats["rows"] > 0 and stats["counts"] == dict(counts), "incomplete series")
        yield {
            "id": "edge/offline/" + group,
            "evidence": "CPU" if group == "cli" else "PLAN",
            "reason": f"verified {n} individual checks",
            "checks": n,
        }


def regression(root, require_health):
    if require_health or (root / "r13-server.log").exists() or (root / "r13-budget.log").exists():
        for kind, name in [
            ("budget", "r13_recheck_reports_only_capacity_refusals"),
            ("server", "r13_repeated_placement_refusals_are_visible_in_health"),
        ]:
            log = (root / f"r13-{kind}.log").read_text()
            require(name in log and "test result: ok. 1 passed; 0 failed" in log, "missing R13 regression")
    for w in (1, 4, 6, 16):
        body = (root / f"disk-{w}.log").read_text()
        require(
            "test result: ok. 12 passed; 0 failed" in body
            and "crash::interrupted_real_export_keeps_previous_conversation" in body
            and all(
                f"interrupted at {n} payload bytes, previous and subsequent turns verified" in body
                for n in (0, 4194304, 4197304)
            ),
            "missing interrupted export",
        )
        for case in (
            "r01_profiles",
            "r05_live",
            "r06_score",
            "r07_full",
            "r09_similar",
            "bounded_header",
            "corruption_reordering",
            "permissions_symlinks",
            "no_clobber_or_leak",
            "changed_last_byte",
            "cli_limits",
        ):
            require("::" + case in body, "missing regression " + case)
    budget = (root / "budget.log").read_text()
    runner = (root / "runner.log").read_text()
    require(
        "r02_rounded_slot_limit_and_disk_peak ... ok" in budget
        and "0 failed" in budget
        and runner.strip().endswith("OK")
        and re.search(r"Ran ([1-9]\d*) tests", runner),
        "missing budget or runner checks",
    )
    for name in ("interrupted", "regressions"):
        yield {
            "id": "fault/cpu/" + name,
            "evidence": "CPU",
            "reason": "file tests with 1/4/6/16 worker threads, R02 and runner checks",
        }


def inspect(out, mode, table, server, entry):
    require(entry["mode"] == mode and mode in ("nightly", "exhaustive"), "wrong proof mode")
    path = safe(out, entry["path"])
    hashes = entry["binaries"]
    require(hashes["C-off"] == digest(server) and entry["files"] == files(path), "changed evidence")
    kind = entry["type"]
    if kind == "controls":
        rows = engine(path, hashes, table)
    elif kind == "abc":
        from pr25_comparison_audit import comparison

        rows = comparison(path, hashes)
    elif kind == "edges":
        rows = cpu(path, mode, hashes)
    elif kind == "cpu":
        rows = regression(path, "extra/controls/device_and_budgets" in table)
    elif kind == "health":
        rows = health(path, hashes, mode)
    else:
        raise ValueError("unknown evidence type")
    for proof in rows:
        registered = table[proof["id"]]
        require(registered.get("evidence", proof["evidence"]) == proof["evidence"], "wrong source")
        yield dict(
            proof,
            mode=mode,
            attempt=1,
            status=proof.get("status", "PASS"),
            disk_hit=False,
            physical=SIM_HOST if kind not in ("edges", "cpu") else None,
            path=entry["path"],
        )


def verify(out, mode, table, server):
    types = set()
    for entry in stream(out / "supplementary.jsonl"):
        require(entry["type"] not in types, "duplicate receipt source")
        types.add(entry["type"])
        yield from inspect(out, mode, table, server, entry)


def attach(out, mode, server, kind, path, **binaries):
    """Attach existing local evidence below the private output directory."""
    from pr25_review import catalogue

    out = Path(out).resolve()
    table, _, extras = catalogue(out, mode)
    cfg = read(out / "run.json")
    require(mode == cfg["mode"], "mode changed")
    hashes = {name: digest(binary) for name, binary in binaries.items() if binary}
    hashes["C-off"] = digest(server)
    path = Path(path).resolve()
    relative = str(path.relative_to(out))
    require(relative != "." and safe(out, relative) == path, "expect a dedicated subdirectory")
    entry = {"mode": mode, "type": kind, "path": relative, "binaries": hashes, "files": files(path)}
    proof = list(inspect(out, mode, table, server, entry))
    require(proof and all(r["id"] in extras for r in proof), "undeclared supplement")
    log = out / "supplementary.jsonl"
    if log.exists():
        for previous in stream(log):
            if previous["type"] == kind:
                require(previous == entry, "conflicting supplement")
                return proof
    append(log, entry)
    return proof
