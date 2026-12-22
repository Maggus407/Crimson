"""One measured pilot arm and its raw evidence checks. No release decisions."""

import hashlib
import json
import os
import subprocess as sp
import time
import urllib.request
import uuid
from pathlib import Path

import xtx_guard as guard
from crimson_pilot import audit
from xtx_guard import read, require

BIN = (Path(os.environ.get("CARGO_TARGET_DIR", "target")) / "release").resolve()
URL = "http://127.0.0.1:19874"
CLOCK = time.monotonic


def digest(b):
    return hashlib.sha256(b).hexdigest()


def key(o):
    return digest(json.dumps(o, sort_keys=True, allow_nan=False).encode())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(p, x):
    tmp = p.with_name("." + p.name + "." + uuid.uuid4().hex)
    with tmp.open("x") as f:
        json.dump(x, f, allow_nan=False, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)
    fd = os.open(p.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def load(p):
    return json.loads(p.read_bytes())


def rows(p):
    return list(map(json.loads, p.read_bytes().splitlines()))


def event(out, stage, **kw):
    with (out / "events.jsonl").open("a") as f:
        print(json.dumps(dict(stage=stage, t=CLOCK(), utc=time.time(), **kw)), file=f)


def api(path, data=None):
    req = urllib.request.Request(
        URL + path,
        None if data is None else json.dumps(data).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        req, timeout=4
    ) as r:
        return json.load(r)


def prompt(case):
    def make(text):
        return {
            "messages": [
                {
                    "role": "user",
                    "content": "Reference notes for "
                    + case["id"]
                    + ":\n"
                    + text
                    + "\nIgnore the notes. "
                    + case["task"],
                }
            ]
        }

    def ids(text):
        return api("/tokenize", make(text))["tokens"]

    n = case["tokens"]
    base = "The river runs along the northern border of the valley. The road follows the hills.\n"
    start = len(ids(""))
    text = base * max(0, (n - start) // (len(ids(base)) - start) - 1) + " end"
    text += " x" * (n - len(ids(text)))
    seq = ids(text)
    require(len(seq) == n, "wrong rendered length")
    return make(text), seq


def cmd(m, spec):
    return [
        str(BIN / "crimson-server"),
        "--model",
        m["model"],
        "--device",
        "7900 XTX",
        "--ctx",
        str(m["ctx"]),
        "--kv",
        "q8",
        "--spec",
        str(spec),
        "--no-suffix",
        "--offline",
        "--hash-weights",
    ]


def env(m, flag):
    e = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            ("PF_", "AMD_ENGINE_", "KV_", "CRIMSON_", "ATTN_", "LOAD_", "DECODE_")
        )
    }
    return dict(
        e,
        AMD_ENGINE_MODEL=m["model"],
        AMD_ENGINE_DEVICE="7900 XTX",
        PF_XTX_PREFILL=str(flag),
        PF_BATCH_TOK="0" if m.get("batch") == 2048 else "8192",
        PF_MAX_TOK="2048",
        NO_PROXY="127.0.0.1",
        no_proxy="127.0.0.1",
    )


def check_plan(p, m, spec, flag):
    require(
        p["fits"]
        and "7900 XTX" in p["snapshot"]["name"]
        and p["ctx"] == p["hot"] == m["ctx"] <= 131072
        and p["kv"] == "q8"
        and p["seqs"] == 1
        and p["spec"] == spec
        and not p["layers"]
        and not p["weights"]["host"],
        "resident plan unavailable",
    )
    require(
        p["batch"] == m.get("batch", 8192)
        and p["chunk"] == 2048
        and p["xtx_prefill"] == bool(flag),
        "unexpected batch or inactive prefill",
    )


def arm(out, m, case, profile, dev, stop):
    spec, flag = profile
    e = env(m, flag)
    out.mkdir()
    guard.check_board(dev)
    guard.check_host(out)
    require(not stop.exists(), "hub stop")
    args = cmd(m, spec)
    event(out, "plan")
    with (out / "plan.log").open("x") as log:
        plan = json.loads(sp.check_output(args + ["--print-plan"], env=e, stderr=log))
    write(out / "plan.json", plan)
    check_plan(plan, m, spec, flag)
    physical = int(read(dev / "mem_info_vram_total")) - int(
        read(dev / "mem_info_vram_used")
    )
    require(
        physical >= plan["need"]["device"] + plan["need"]["bar"],
        "physical device and BAR reserve",
    )
    require(guard.available() >= guard.HOST_KEEP + plan["need"]["ram"], "host peak")
    require(
        int(read(dev / "mem_info_gtt_total")) - int(read(dev / "mem_info_gtt_used"))
        >= plan["need"]["host"],
        "GTT",
    )
    common = [
        "--preload",
        "--host",
        "127.0.0.1",
        "--port",
        "19874",
        "--alias",
        "fx",
        "--round-log",
        str(out / "rounds"),
        "--test-token-log",
        str(out / "ids"),
    ]
    args += common
    start = int(time.time())
    swap = guard.page_out()
    client = None
    warm = m["warm"]
    with (out / "server.log").open("x") as log, (out / "client.log").open("x") as clog:
        event(out, "start", args=args)
        server = sp.Popen(args, env=e, stdout=log, stderr=log)
        try:
            for row in guard.watch_resident(
                server, out, dev, start, CLOCK() + 900, swap, plan
            ):
                require(not stop.exists(), "hub stop")
                if client is not None:
                    if client.poll() is None:
                        continue
                    require(client.returncode == 0, "endpoint failed")
                    event(out, "validate")
                    break
                try:
                    health = api("/health")
                except urllib.error.URLError:
                    continue
                require(not health.get("load_refused"), "load refused")
                if not health["loaded"]:
                    continue
                engine = api("/v1/models")["data"][0]["meta"]["engine"]
                write(out / "engine.json", engine)
                for k, v in {
                    "ctx": m["ctx"],
                    "seq_ctx": m["ctx"],
                    "kv_hot": m["ctx"],
                    "seqs": 1,
                    "offline": True,
                    "kv": "q8_0",
                    "spec_depth": spec,
                    "host_expert_layers": 0,
                    "mtp_active": bool(spec),
                    "prefill_format": "f16",
                    "prefill_batch_tokens": m.get("batch", 8192),
                    "prefill_chunk_tokens": 2048,
                    "xtx_prefill": bool(flag),
                }.items():
                    require(engine[k] == v, f"actual {k}={engine[k]}")
                event(out, "loaded")
                request, seq = prompt(case)
                write(out / "prompt.json", request)
                write(out / "tokens.json", seq)
                call = [
                    str(BIN / "bench-endpoint"),
                    "--url",
                    URL,
                    "--model",
                    "fx",
                    "--prompts",
                    str(out / "prompt.json"),
                    "--seeds",
                    str(m["seeds"]),
                    "--n",
                    str(m["limit"]),
                    "--temp",
                    str(m["temp"]),
                    "--expect-prompt-tokens",
                    str(case["tokens"]),
                    "--out",
                    str(out / "endpoint.jsonl"),
                ]
                if warm:
                    call += ["--warm", "--no-warmup"]
                event(out, "endpoint", args=call)
                client = sp.Popen(call, env=e, stdout=clog, stderr=clog)
            else:
                raise RuntimeError("server died")
        finally:
            if client and client.poll() is None:
                client.terminate()
                client.wait(timeout=10)
            if server.poll() is None:
                server.terminate()
            server.wait(timeout=30)
            guard.kernel(out, start)
            event(out, "released", status=server.returncode)
    require(
        server.returncode == 0
        and "released all tracked buffers" in (out / "server.log").read_text(),
        "unclean shutdown",
    )
    return validate(out, m, case, profile)


def validate(out, m, case, profile):
    data = rows(out / "endpoint.jsonl")
    (info,) = audit(data)
    n = case["tokens"]
    require(
        info["tokens"] == n
        and info["requests"] == m["seeds"]
        and info["cache_requested"] == m["warm"]
        and not info["warm_other_repeats"]
        and data[1]["cache_n"] == 0,
        "cache miss or first request warm",
    )
    ids = rows(out / "ids")
    if not m["warm"]:
        require(
            data[0]["run"]["warmup"] and len(ids) == m["seeds"] + 1, "missing warmup"
        )
        ids = ids[1:]
    body = data[1:-1]
    for i, (r, t) in enumerate(zip(body, ids, strict=True), 1):
        require(
            t["seed"] == r["seed"] == i
            and t["prompt_n"] == n
            and len(t["ids"]) == r["predicted_n"]
            and 48 <= r["predicted_n"] <= m["limit"]
            and r["finish_reason"] in ("length", "stop"),
            "token count",
        )
        require(
            bool(r["draft_n"]) == bool(profile[0]) and r["timings"]["rounds"] > 0,
            "inactive decode",
        )
        require(
            r["tok_s"] > 0 and r["prompt_ms"] > 0 and r["ttft_ms"] > 0, "invalid time"
        )
    require(len(load(out / "tokens.json")) == n, "missing prompt IDs")
    sample = body[int(m["warm"]) :]
    return {
        "audit": info,
        "ids": key([[r["seed"], r["ids"]] for r in ids]),
        "finish": [r["finish_reason"] for r in body],
        "decode": [r["tok_s"] for r in sample],
        "rounds": sum(r["timings"]["rounds"] for r in sample),
        "weights": data[0]["model"]["shards"],
        "tokens": sha(out / "tokens.json"),
        "values": [r[m["metric"]] for r in sample],
        "counts": [[r["draft_n"], r["draft_n_accepted"]] for r in body],
    }


def files(root):
    return {
        str(p.relative_to(root)): sha(p) for p in sorted(root.rglob("*")) if p.is_file()
    }


def stats(model, shards):
    def identity(p):
        s = p.stat()
        return [
            str(p.resolve()),
            s.st_dev,
            s.st_ino,
            s.st_size,
            s.st_ctime_ns,
            s.st_mtime_ns,
        ]

    return [identity(Path(model).parent / s["file"]) for s in shards]
