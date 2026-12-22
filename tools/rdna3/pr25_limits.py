"""An independent near-full continuation and two rejected lengths per native KV shape."""

import hashlib

from pr25_cases import LIFE, SIM_HOST, inventory
from pr25_evidence import check_hit, delta, exported, parity, prefix
from pr25_fault_http import files, only
from pr25_http import call, chat, continuation
from pr25_io import append, key, publish, write
from pr25_layout import check_dispatch, loaded
from pr25_profiles import require
from pr25_trial import verify_memory


def obligations():
    for row in inventory():
        if row["kind"] != "gpu" or row["device"] != SIM_HOST or row["event"] != LIFE[0]:
            continue
        n = row["ctx"]
        yield {
            "kind": "fault",
            "id": f"fault/limit/{n}/{row['kv']}",
            "native": row,
            "ctx": n,
            "kv": row["kv"],
            "device": SIM_HOST,
            "dependency": row["id"],
            "mode": "nightly",
            "history": n - 96,
            "turn": n - 1,
            "reject": [n, n + 1],
            "expect": "HTTP 400 for full and overflowing prompts, exact disk parity in the last slot",
            "reason": "Exercise the output boundary without losing the unloaded state",
        }


def continuation_at(client, history, answer, n):
    body = continuation(history, answer)
    body["max_tokens"] = 1
    last = body["messages"][-1]
    text = last["content"]
    extra = 0
    for _ in range(5):
        last["content"] = "Read" + " hill" * extra + ".\n" + text
        ids = client.tokens(body)
        missing = n - len(ids) // 4
        if not missing:
            return body, ids
        extra += missing
        require(0 <= extra <= 96, "unexpected size of final append")
    raise ValueError("could not fill final input")


def validate_error(response, ctx, n):
    msg = f"the prompt ({n} tokens) leaves no room for output in a context of {ctx} tokens"
    require(
        response == {"error": {"code": 400, "message": msg, "type": "exceed_context_size_error"}},
        "wrong rejection reason",
    )


def verify_rejections(events, ctx, epoch, size):
    require([e["n"] for e in events] == [ctx, ctx + 1], "incomplete boundary control")
    base = events[0]["before"]
    require(
        base["epoch"] == epoch
        and base["loaded"] is False
        and base["probes"] == 4
        and len(base["files"]) == 1
        and next(iter(base["files"].values()))[1] == size,
        "incorrect unloaded state",
    )
    for e in events:
        require(e["status"] == 400 and e["before"] == e["after"] == base, "rejection changed state")
        validate_error(e["response"], ctx, e["n"])


def check_full(c, case, a, msg, cache):
    def state(label):
        health = c.health(False, 8)
        m = c.get_meta(label)["engine"]
        require("resources" not in m, "rejected request loaded the model")
        return {
            "epoch": m["worker_epoch"],
            "loaded": health["loaded"],
            "files": files(cache),
            "probes": len(list(c.root.glob("*.probe"))),
        }

    log = []
    for n in case["reject"]:
        req, ids = continuation_at(c, a, msg, n)
        publish(c.root / f"{n}.ids", ids)
        before = state(f"{n}-before")
        response = call(c.port, "/v1/chat/completions", req, status=400)
        after = state(f"{n}-after")
        event = {
            "n": n,
            "status": 400,
            "response": response,
            "before": before,
            "after": after,
            "input_sha256": hashlib.sha256(ids).hexdigest(),
            "request": key(req),
        }
        append(c.root / "rejections.jsonl", event)
        log.append(event)
    return log


def exercise(c, case, pre, cache, folder):
    row = case["native"]
    initial = c.get_meta("loaded")
    layout = loaded(row, initial, pre)
    write(folder / "layout.json", layout)
    a, ids, _ = chat(c, case["history"])
    orig, msg, _ = c.send("history", a)
    require(orig.prompt == ids and not orig.meta["reused"], "wrong history")
    check_dispatch(layout["decoder"], orig)
    turn, turn_ids = continuation_at(c, a, msg, case["turn"])
    live, answer, l = c.send("T-live", turn)
    require(
        live.prompt == turn_ids
        and live.meta["output"] == 1
        and l["cache_n"] > 0
        and l["disk_cache"]["source"] == "live",
        "expected the last token from the live session",
    )
    cold, _, _ = c.send("T-cold", turn, reset=True)
    require(cold.prompt == turn_ids, "different empty replay")
    recreated, again, _ = c.send("history-export", a, reset=True)
    require(parity(orig, recreated) and again == msg, "different export input")
    epoch = initial["engine"]["worker_epoch"]
    c.event(row["event"], epoch)
    header = exported(only(cache), live.prompt)
    write(folder / "header.json", header)
    events = check_full(c, case, a, msg, cache)
    verify_rejections(events, case["ctx"], epoch + 1, header["bytes"])
    disk, reloaded, t = c.send("T-disk", turn)
    require(loaded(row, c.get_meta("reloaded"), pre) == layout, "different reloaded layout")
    proof = check_hit(disk, t, header, live, row["kv"])
    require(
        answer == reloaded
        and live.meta["rounds"] == disk.meta["rounds"]
        and live.meta["eog"] == disk.meta["eog"],
        "changed final output",
    )
    result = {
        "profile": layout,
        "header": header,
        "proof": proof,
        "history": len(ids) // 4,
        "turn": len(turn_ids) // 4,
        "common": prefix(orig.prompt + orig.tokens, turn_ids),
        "rejections": key(events),
        "cold_delta": delta(live, cold),
    }
    if not parity(live, cold):
        first, _, _ = c.send("T-strict", turn, strict=True)
        second, _, _ = c.send("T-strict-empty", turn, strict=True, reset=True)
        require(parity(first, second), "strict boundary mismatch")
        result["strict"] = {
            "delta": delta(first, second),
            "reused": first.meta["reused"],
            "compared_normal": delta(cold, second),
        }
        write(folder / "strict.json", result["strict"])
    result["peak"] = verify_memory(folder)
    return result


def audit(folder, case, r, p):
    """Reconstruct the successful final turn from both probe files, release and error responses."""
    from pr25_audit import requests
    from pr25_evidence import Probe
    from pr25_io import digest, read, stream
    from pr25_telemetry import load_pair, strict_control, summary

    ctx = case["ctx"]
    row = case["native"]
    data = r["details"]
    root = folder / "first"
    initial = read(root / "loaded.json")["engine"]
    epoch = initial["worker_epoch"] + 1
    layout = load_pair(folder, row, p, data)
    require(layout == read(folder / "layout.json"), "unverified last-slot layout")
    logs = requests(folder)
    probes = {label: Probe.load(a[0]) for label, a in logs.items()}
    a, b, live, cold, disk = [probes[k] for k in ("history", "history-export", "T-live", "T-cold", "T-disk")]
    check_dispatch(layout["decoder"], a)
    require(
        parity(a, b)
        and not a.meta["reused"]
        and not b.meta["reused"]
        and data["history"] == a.meta["prompt"] == case["history"] == ctx - 96,
        "invalid history",
    )
    require(
        logs["T-live"][1]["timings"]["disk_cache"]["source"] == "live"
        and live.meta["reused"] > 0
        and not cold.meta["reused"]
        and cold.prompt == live.prompt
        and data["turn"] == live.meta["prompt"] == case["turn"] == ctx - 1
        and data["cold_delta"] == delta(live, cold)
        and live.meta["rounds"] == disk.meta["rounds"]
        and live.meta["eog"] == disk.meta["eog"],
        "invalid reference",
    )
    for label in ("T-live", "T-cold", "T-disk"):
        item = logs[label][1]
        require(
            item["usage"]["total_tokens"] == ctx
            and item["usage"]["completion_tokens"] == 1
            and probes[label].meta["output"] == 1
            and item["finish"] == logs["T-live"][1]["finish"],
            "wrong usage at final slot",
        )
    strict_control(folder, logs, cold, live, data)
    history = b.prompt + b.tokens
    h = read(folder / "header.json")
    fed = history[: 4 * h["tokens"]]
    bound = min(prefix(fed, live.prompt), ctx - 2)
    require(
        data["header"] == h
        and h["tokens"] == b.meta["fed"]
        and len(fed) == 4 * h["tokens"]
        and h["ids_sha256"] == hashlib.sha256(fed).hexdigest()
        and data["common"] == prefix(history, live.prompt)
        and h["common"] == bound
        and h["point"] == max((i for i in h["points"] if i <= bound), default=0)
        and 0 < ctx - 1 - h["point"] <= 96,
        "unproven final prefix",
    )
    events = list(stream(root / "rejections.jsonl"))
    require(data["rejections"] == key(events), "changed rejection log")
    verify_rejections(events, ctx, epoch, h["bytes"])
    for event in events:
        n = event["n"]
        tokens = root / f"{n}.ids"
        require(
            not tokens.is_symlink()
            and tokens.stat().st_size == 4 * n
            and digest(tokens) == event["input_sha256"]
            and tokens.read_bytes().startswith(fed),
            "incorrect rejected length or prefix",
        )
        for point in ("before", "after"):
            m = read(root / f"{n}-{point}.json")["engine"]
            require(m["worker_epoch"] == epoch and "resources" not in m, "model reloaded on invalid turn")
    t = logs["T-disk"][1]["timings"]
    require(
        data["proof"] == check_hit(disk, t, h, live, row["kv"]) and verify_memory(folder) == data["peak"],
        "missing final disk hit",
    )
    timing = summary(folder, row, dict(r, peak=data["peak"]), logs)
    timing.update(
        disk=t["disk_cache"],
        reuse=t["cache_n"],
        computed=t["prompt_n"],
        ttft_ms=t["ttft_ms"],
        turn_seconds=logs["T-disk"][1]["seconds"],
    )
    return timing
