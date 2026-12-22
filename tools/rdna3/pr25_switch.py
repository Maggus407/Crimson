"""An isolated profile transition. Only these deliberate switches share a directory."""

import time
from contextlib import contextmanager

from pr25_cases import LIFE, inventory
from pr25_controls import plan
from pr25_evidence import exported
from pr25_fault_http import again, files, hit, only, pair, unload
from pr25_http import call, request, worker
from pr25_io import append, private, publish, write
from pr25_layout import check_dispatch, loaded
from pr25_profiles import GIB, MIB, require
from pr25_trial import flags_for


def deny(c, cache, body, cap, epoch):
    attempts = []
    before = files(cache)
    for step in ("select", "upload"):
        mark = c.root / (step + ".mib")
        publish(mark, str(cap) + "\n")
        for j in range(2):
            reason = call(c.port, "/v1/chat/completions", body, status=503, timeout=240)
            deadline = time.monotonic() + 10
            while True:
                state = call(c.port, "/health")
                if state["pending"] == 0:
                    break
                require(time.monotonic() < deadline, "pending after admission refusal")
                time.sleep(0.1)
            label = f"{step}-{j}"
            require("device: need" in reason["error"]["message"], "unexplained refusal")
            meta = c.get_meta(label)["engine"]
            require(
                not state["loaded"]
                and state["status"] == "ok"
                and meta["worker_epoch"] == epoch
                and "resources" not in meta,
                "refusal poisoned worker",
            )
            require(
                before == files(cache) and not (c.root / f"{c.n}.probe").exists(),
                "refusal mutated a candidate",
            )
            record = {
                "phase": step,
                "attempt": j + 1,
                "cap_mib": cap,
                "code": 503,
                "reason": reason,
                "epoch": epoch,
                "health": state,
            }
            append(c.root / "refusals.jsonl", record)
            attempts.append(record)
        mark.unlink()
    return attempts


@contextmanager
def visit(g, case, base, cache, name, row, *, cap=None, envs=None, more=()):
    path = private(base / name)
    flags, env = flags_for(g, row, cache, case["paged"], 8)
    flags += list(more)
    if cap is not None:
        flags += ["--vram-cap-mib", str(cap)]
    env.update(envs or {})
    before = files(cache)
    pre = plan(g, flags, env, path / "plan.log", generic=row["kind"] == "sim")
    require(files(cache) == before, "preflight touched an existing conversation")
    if not pre["fits"]:
        yield None, pre
        return
    with worker(g, path, flags, env, free=4 * GIB) as c:
        layout = loaded(row, c.get_meta("loaded"), pre, pressure=cap * MIB if cap else None)
        write(path / "layout.json", layout)
        yield c, layout


def read_only(c):
    # Disallow exporting a derivative of the sole switched fixture.
    r = request([{"role": "user", "content": "Print only the word green."}], max_tokens=4)
    c.send("strict", r, strict=True)


def transitions(g, case, base, cache):
    native = dict(case["native"], placement="auto")
    cap = 19456
    flags, env = flags_for(g, dict(native, placement="stock"), cache, case["paged"], 8)
    tight = plan(g, flags + ["--vram-cap-mib", str(cap)], env, base / "pinned.log")
    require(not tight["fits"] and tight["short_bytes"]["device"] > 0, "pinned layout would not be refused")
    proofs = {}
    with visit(g, case, base, cache, "start", native) as (c, layout):
        require(c and not layout["layers"], "initial automatic placement is not resident")
        a, p, turn, reference, answer = pair(c)
        check_dispatch(layout["decoder"], p)
        again(c, a, p, "export")
        unload(c, "previous")
        old = only(cache)
        header = exported(old, reference.prompt)
        write(base / "header.json", header)
        epoch = c.get_meta("epoch")["engine"]["worker_epoch"]
        proofs["refusals"] = deny(c, cache, turn, cap, epoch)
        require(
            all(v["health"].get("load_refused") for v in proofs["refusals"]), "missing admission refusal flag"
        )
        proofs["recovered"] = hit(c, "recovered", turn, reference, header, answer)
        require(not c.health(True).get("load_refused"), "failed to clear refusal")
        read_only(c)
    require(only(cache) == old, "unexpected cross-contamination")
    prior = files(cache)
    sims = {
        v["device"]: v
        for v in inventory()
        if v["kind"] == "sim"
        and v["ctx"] == 16384
        and v["kv"] == "q8"
        and v["event"] == LIFE[0]
        and v["reserve_mib"] == 0
    }
    changes = [
        ("fresh", native, {"cap": cap}),
        ("manual", dict(native, placement="manual"), {}),
        ("ring", native, {"envs": {"KV_HOT": "15360"}}),
        ("batch", native, {"envs": {"PF_BATCH_TOK": "4096"}}),
        (
            "generic",
            native,
            {"envs": {"PF_MAX_TOK": "1024", "PF_BATCH_TOK": "0", "PF_XTX_PREFILL": "0", "CRIMSON_W12": "0"}},
        ),
    ]
    changes.extend((d, sims[d], {}) for d in ("rx7900gre", "rx7800xt", "rx7600xt"))
    for name, row, opts in changes:
        with visit(g, case, base, cache, name, row, **opts) as (c, other):
            if c is None:
                require(other["short_bytes"] and any(other["short_bytes"].values()), "undeclared rejection")
                proofs[name] = {"outcome": "capacity", "reason": other["error"]}
                continue
            d = other["decoder"]
            require(
                other["layers"] != layout["layers"]
                or any(d[k] != layout["decoder"][k] for k in ("chunk", "batch", "hot", "xtx_prefill")),
                "switch changed only a profile label",
            )
            if name in ("fresh", "manual"):
                require(d["host_weights_bytes"] > 0 and other["layers"], "no actual placement change")
            if name == "ring":
                require(
                    d["hot"] == 15360
                    and other["layers"] == layout["layers"]
                    and all(d[k] == layout["decoder"][k] for k in ("batch", "chunk", "xtx_prefill")),
                    "ring test changed math policy",
                )
            if name == "batch":
                require(
                    d["batch"] == 4096 and d["chunk"] == layout["decoder"]["chunk"], "missing batch switch"
                )
            q, _, stats = c.send("incompatible", turn)
            check_dispatch(d, q)
            t = stats["disk_cache"]
            require(
                q.prompt == reference.prompt
                and not stats["cache_n"]
                and t["source"] == "cold"
                and t["reason"] == "incompatible"
                and not t["transferred"]
                and files(cache) == prior,
                "incompatible state used",
            )
            proofs[name] = {
                "outcome": "incompatible",
                "layers": other["layers"],
                "profile": d["target_profile"],
                "batch": d["batch"],
                "chunk": d["chunk"],
                "report": t,
            }
            read_only(c)
        require(files(cache) == prior, "changed original profile on close")
    with visit(g, case, base, cache, "return", native) as (c, restored):
        require(c and restored == layout and only(cache) == old, "return to different profile")
        proofs["return"] = hit(c, "return", turn, reference, header, answer)
        read_only(c)
    require(only(cache) == old, "lost original profile")
    return proofs
