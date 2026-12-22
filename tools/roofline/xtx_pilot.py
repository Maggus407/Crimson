"""Bounded local bench-endpoint development comparisons. Never grants release."""

import argparse
import fcntl
import json
import math
import os
import subprocess as sp
import uuid
from contextlib import ExitStack
from pathlib import Path
from statistics import median

import xtx_guard as guard
from xtx_guard import require
from xtx_pilot_arm import (
    BIN,
    CLOCK,
    arm,
    check_plan,
    cmd,
    digest,
    env,
    event,
    files,
    key,
    load,
    sha,
    stats,
    validate,
    write,
)

HUB = Path.home() / ".local/state/crimson-hub"


def check_manifest(m):
    for k in (
        "campaign",
        "session",
        "hypothesis",
        "path",
        "metric",
        "minimum",
        "adverse",
        "memory",
        "exceptions",
        "acceptance",
        "cases",
        "job",
        "model",
    ):
        require(m[k], k)
    uuid.UUID(m["job"])
    require(
        Path(m["model"]).is_absolute() and Path(m["model"]).is_file(),
        "absolute local model required",
    )
    require(
        m["ctx"] in (16384, 32768, 65536, 98304, 131072)
        and isinstance(m["warm"], bool)
        and type(m["limit"]) is int
        and type(m["seeds"]) is int
        and m["limit"] >= 48
        and m["seeds"] > int(m["warm"])
        and 0 < m["minimum"] < 1
        and 0 <= m["temp"] <= 2,
        "invalid limits",
    )
    require(
        m["path"] in ("aa", "decode", "prefill")
        and m["metric"] == ("ttft_ms" if m["path"] == "prefill" else "tok_s"),
        "unsupported metric",
    )
    a, b = m["A"], m["B"]
    require(
        m.get("batch", 8192) == 8192 or (m["batch"] == 2048 and a[1] == b[1] == 0),
        "unsupported batch",
    )
    require(all(s in (0, 2) and f in (0, 1) for s, f in (a, b)), "profile")
    require(
        [i for i in range(2) if a[i] != b[i]]
        == {"aa": [], "decode": [0], "prefill": [1]}[m["path"]],
        "vary one axis",
    )
    require(m["path"] != "prefill" or not m["warm"], "cold TTFT required")
    require(
        m["path"] != "decode" or m["seeds"] - int(m["warm"]) >= 2,
        "need multiple decode measurements",
    )
    require(
        m["path"] != "prefill" or all(c["tokens"] >= 4097 for c in m["cases"]),
        "batch not exercised",
    )
    seen = set()
    for i, c in enumerate(m["cases"]):
        k = c["id"], c["repeat"]
        require(
            k not in seen
            and c["task"]
            and c["order"] == ("AB", "BA")[i % 2]
            and 256 <= c["tokens"] <= m["ctx"] - m["limit"],
            "duplicate, order, task or context",
        )
        seen.add(k)


def source():
    def git(*args):
        return sp.check_output(["git", *args])

    paths = git("ls-files", "--others", "--exclude-standard", "-z").decode().split("\0")
    return {
        "commit": git("rev-parse", "HEAD").decode().strip(),
        "diff": digest(git("diff", "--binary", "HEAD")),
        "extra": {p: sha(Path(p)) for p in paths if p and Path(p).is_file()},
        "bins": {
            p: sha(BIN / p) for p in ("crimson-server", "bench-env", "bench-endpoint")
        },
        "lock": sha(Path("Cargo.lock")),
    }


def identity(m):
    data = json.loads(sp.check_output([BIN / "bench-env", m["model"]], env=env(m, 1)))
    return {
        "source": source(),
        "runner": {
            str(p): sha(p)
            for p in (
                Path(__file__),
                Path(__file__).with_name("xtx_pilot_arm.py"),
                Path(guard.__file__),
                Path(__file__).with_name("crimson_pilot.py"),
                Path(__file__).with_name("sensors.py"),
            )
        },
        "system": data["system"],
        "model": data["model"],
        "files": stats(m["model"], data["model"]["shards"]),
        "flags": {
            k: v
            for k, v in env(m, 1).items()
            if k.startswith(("VK_", "RADV", "MESA", "PF_", "AMD_", "LD_"))
        },
    }


def compare(a, b, m):
    require(
        a["tokens"] == b["tokens"]
        and a["ids"] == b["ids"]
        and a["finish"] == b["finish"]
        and a["weights"] == b["weights"],
        "output or prompt mismatch",
    )
    if m["path"] != "decode":
        require(a["counts"] == b["counts"], "MTP counts changed")
    return median(
        (y / x if m["metric"] == "tok_s" else x / y) - 1
        for x, y in zip(a["values"], b["values"], strict=True)
    )


def verify(root, k, m, c):
    r = load(root / (k + ".json"))
    require(
        r["block"] == k
        and r["seal"] == key({a: b for a, b in r.items() if a != "seal"}),
        "receipt damaged",
    )
    p = root / r["attempt"]
    require(p.parent == root and files(p) == r["files"], "evidence damaged")
    a, b = [validate(p / x, m, c, m[x]) for x in "AB"]
    require(compare(a, b, m) == r["effect"], "inconsistent effect")
    return r


def verdict(m, done):
    if (
        len(done) != len(m["cases"])
        or len({c["id"] for c in m["cases"]}) < 2
        or m["path"] == "aa"
    ):
        return "offen"
    if any(
        r["rounds"] < 16 or (m["path"] == "prefill" and r["decode_effect"] <= -0.02)
        for r in done
    ):
        return "offen"
    if all(r["effect"] >= m["minimum"] for r in done):
        return "weiter prüfen"
    if not m.get("other_benefit", True) and all(
        r["effect"] <= -m["minimum"] for r in done
    ):
        return "zurückstellen"
    return "offen"


def offline(m, heap):
    check_manifest(m)
    refused = False
    for k in "AB":
        spec, flag = m[k]
        result = sp.run(
            cmd(m, spec) + ["--print-plan", "--heap-snapshot", str(heap)],
            env=env(m, flag),
            stdout=sp.PIPE,
            check=False,
        )
        if result.returncode not in (0, 2):
            result.check_returncode()
        p = json.loads(result.stdout)
        if result.returncode == 2:
            require(
                p.get("fits") is False and p.get("error"), "unexplained plan refusal"
            )
            print(k, "refused", p["error"])
            refused = True
            continue
        check_plan(p, m, spec, flag)
        print(k, p["need"], p["buffers"]["kv"], p["buffers"]["checkpoints"])
    if refused:
        raise SystemExit(2)


def lock(stack, p):
    f = stack.enter_context(p.open("a"))
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)


def execute(m, root, budget, calibrate):
    check_manifest(m)
    start = CLOCK()
    root.mkdir(parents=True, exist_ok=True)
    require(not root.stat().st_mode & 0o077, "private output required")
    stop = HUB / "jobs" / m["job"] / "handoff/STOP"
    with ExitStack() as stack:
        lock(stack, root / "run.lock")
        require(
            not (root / "failure.json").exists(),
            "diagnose failure and change prerequisites before retry",
        )
        event(root, "queue")
        for name in ["job-" + m["job"], "gpu"]:
            lock(stack, HUB / (name + ".lock"))
        stack.enter_context(guard.reserve())
        reserved = CLOCK()
        event(root, "hash")
        ident = identity(m)
        event(root, "hashed")
        campaign = key([m, ident])
        write(root / (campaign + ".manifest"), [m, ident])
        done = []
        pending = []
        for c in m["cases"]:
            k = key([campaign, c])
            if (root / (k + ".json")).exists():
                done.append(verify(root, k, m, c))
            else:
                pending.append((k, c))
        event(root, "resume", complete=len(done), todo=len(pending))
        resumed = len(done)
        dev = None
        for k, c in pending:
            if stop.exists() or (root / "STOP").exists():
                break
            history = [r["seconds"] for r in done if r["tokens"] == c["tokens"]]
            if not history and "forecast_s" in c:
                require(
                    c.get("basis")
                    and math.isfinite(c["forecast_s"])
                    and c["forecast_s"] > 0,
                    "invalid forecast",
                )
                history.append(c["forecast_s"])
            eta = max(history) * 1.25 + 3 if history else None
            elapsed = CLOCK() - start
            event(
                root,
                "next",
                block=k,
                case=c,
                used=elapsed,
                estimate=eta,
                range_s=[min(history), eta] if history else None,
                remaining_ids=[x["id"] for _, x in pending[len(done) - resumed :]],
                remaining=len(m["cases"]) - len(done),
            )
            if (
                elapsed >= budget
                or (eta is None and not calibrate)
                or (eta and elapsed + eta + (12 if dev is None else 0) > budget)
            ):
                break
            p = root / (k + "-" + uuid.uuid4().hex)
            p.mkdir()
            try:
                if dev is None:
                    event(root, "preflight")
                    dev = guard.preflight(root, m["model"])
                if (
                    CLOCK() - start + (eta or 0) > budget
                    or stop.exists()
                    or (root / "STOP").exists()
                ):
                    break
                begin = CLOCK()
                event(root, "block", block=k)
                pair = {}
                for x in c["order"]:
                    pair[x] = arm(p / x, m, c, m[x], dev, stop)
                    require(
                        stats(m["model"], ident["model"]["shards"]) == ident["files"],
                        "model changed",
                    )
                    require(source() == ident["source"], "build changed")
                effect = compare(pair["A"], pair["B"], m)
                require(
                    pair["A"]["weights"] == ident["model"]["shards"],
                    "weight hashes changed",
                )
                decode_effect = median(
                    b / a - 1
                    for a, b in zip(
                        pair["A"]["decode"], pair["B"]["decode"], strict=True
                    )
                )
                event(root, "write")
                r = {
                    "attempt": p.name,
                    "block": k,
                    "measurements": {
                        x: key([k, x, pair[x]["tokens"], ident]) for x in pair
                    },
                    "files": files(p),
                    "effect": effect,
                    "decode_effect": decode_effect,
                    "rounds": min(x["rounds"] for x in pair.values()),
                    "tokens": c["tokens"],
                    "seconds": CLOCK() - begin,
                }
                write(root / (k + ".json"), dict(r, seal=key(r)))
                done.append(verify(root, k, m, c))
                event(root, "paired", block=k, effect=effect)
                print(c["id"], effect, r["seconds"], flush=True)
            except BaseException as exc:
                write(
                    root / "failure.json",
                    {
                        "attempt": p.name,
                        "error": repr(exc),
                        "complete": len(done),
                        "t": CLOCK(),
                    },
                )
                event(root, "failed", error=repr(exc))
                raise
            if eta is None:
                break
        answer = {
            "result": verdict(m, done),
            "campaign": campaign,
            "blocks": [r["block"] for r in done],
            "remaining": len(m["cases"]) - len(done),
            "reused": resumed,
            "next": "budget or calibration"
            if len(done) < len(m["cases"])
            else "independent confirmation or diagnosis",
            "elapsed": CLOCK() - start,
            "reserved": CLOCK() - reserved,
            "queue": reserved - start,
        }
        event(root, "decision", **answer)
        print(answer, flush=True)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--heap", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--seconds", type=int)
    p.add_argument("--calibrate", action="store_true")
    a = p.parse_args()
    m = load(a.manifest)
    if a.heap:
        offline(m, a.heap)
    elif a.out and a.seconds and a.seconds > 0:
        execute(m, a.out.resolve(), a.seconds, a.calibrate)
    else:
        p.error("use --heap FILE or --out DIR --seconds N")


if __name__ == "__main__":
    main()
