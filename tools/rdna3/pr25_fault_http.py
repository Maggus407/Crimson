"""Independent, synthetic HTTP fault and branch probes for the disk store."""

import copy
import hashlib
import re
import time

from pr25_evidence import check_hit, delta, exported, parity, prefix
from pr25_http import call, chat, continuation, release
from pr25_io import append, publish
from pr25_profiles import GIB, require


def files(cache):
    require(not list(cache.glob("*.part")), "temporary still present")
    found = {}
    for path in sorted(cache.glob("*.conv")):
        st = path.lstat()
        require(
            path.is_file()
            and not path.is_symlink()
            and st.st_nlink == 1
            and st.st_mode & 0o7777 == 0o600
            and re.fullmatch(r"crimson-[0-9a-f]{64}\.conv", path.name),
            "unsafe cache file",
        )
        found[path.name] = [st.st_ino, st.st_size, st.st_mtime_ns]
    return found


def unload(c, label):
    epoch = c.get_meta(label + "-before")["engine"]["worker_epoch"]
    start = time.monotonic()
    require(call(c.port, "/unload", {}).get("ok"), "unload failed")
    c.health(False, 300)
    after = c.get_meta(label + "-released")["engine"]
    require(epoch + 1 == after["worker_epoch"] and "resources" not in after, "missing release")
    sample = release(c.guard)
    append(
        c.root / "events.jsonl",
        {"label": label, "epoch": epoch, "sample": sample, "seconds": time.monotonic() - start},
    )


def only(cache):
    found = files(cache)
    require(len(found) == 1, "one export required")
    return cache / next(iter(found))


def pair(c, case="base", target=15360, *, sample=False, variant=0):
    a, ids, _ = chat(c, target, variant=variant)
    p, m, _ = c.send(case + "-A", a)
    require(p.prompt == ids and p.meta["reused"] == 0, "initial conversation")
    turn = continuation(a, m)
    if sample:
        turn.update(temperature=0.65, top_k=32, top_p=0.9, stop=["\n\n", "<synthetic-end>"], seed=90625)
    live, answer, t = c.send(case + "-live", turn)
    require(t["cache_n"] > 0 and t["disk_cache"]["source"] == "live", "cold reference")
    return a, p, turn, live, answer


def again(c, a, p, label):
    restored, _, _ = c.send(label, a, reset=True)
    require(parity(restored, p), "initial passage changed")


def hit(c, case, turn, live, header, answer):
    actual, msg, t = c.send(case, turn)
    proof = check_hit(actual, t, header, live, "q8")
    require(
        answer == msg
        and actual.meta["rounds"] == live.meta["rounds"]
        and actual.meta["eog"] == live.meta["eog"],
        "completion changed",
    )
    return proof


def public_private(c, cache):
    # A private request with a matching prefix may neither read nor touch the
    # previous public file. A later shutdown must also not persist its suffix.
    a, p, turn, live, answer = pair(c)
    again(c, a, p, "public")
    unload(c, "public")
    path = only(cache)
    before = files(cache)
    header = exported(path, live.prompt)
    private = copy.deepcopy(turn)
    private["messages"][-1]["content"] = "Repeat only the synthetic label Pluto four times."
    private["cache_prompt"] = False
    observations = []
    for n in range(2):
        result = call(c.port, "/v1/chat/completions", private)
        t = result["timings"]
        d = t["disk_cache"]
        require(
            d["reason"] == "private"
            and d["source"] == "cold"
            and not t["cache_n"]
            and not d["transferred"]
            and result["usage"]["prompt_tokens_details"]["cached_tokens"] == 0,
            "private request reused state",
        )
        require(
            not (c.root / f"{c.n}.probe").exists() and files(cache) == before, "private request persisted"
        )
        observations.append({"number": n, "usage": result["usage"], "disk": d})
    unload(c, "private")
    require(files(cache) == before, "private unload touched cache")
    first = hit(c, "public-again", turn, live, header, answer)
    # This second isolated control ends with a private request and SIGTERM.
    other, _, _ = chat(c, 8000, variant=3)
    response = call(c.port, "/v1/chat/completions", dict(other, cache_prompt=False))
    require(
        response["timings"]["disk_cache"]["reason"] == "private" and not (c.root / f"{c.n}.probe").exists(),
        "private probe escaped",
    )
    c.quit()
    release(c.guard)
    after = files(cache)
    require(path.name in after, "lost the original public conversation")
    for name in after:
        h = exported(cache / name, live.prompt)
        require(h["tokens"] in (header["tokens"], live.meta["fed"]), "unrecognized private export")
    return {"observations": observations, "before": before, "after": after, "header": header, "hit": first}


def corrupt(c, cache):
    a, p, turn, live, _ = pair(c)
    cold, _, _ = c.send("cold", turn, reset=True)
    again(c, a, p, "original")
    unload(c, "original")
    path = only(cache)
    header = exported(path, live.prompt)
    with path.open("r+b", buffering=0) as f:
        f.seek(-1, 2)
        byte = f.read(1)[0]
        f.seek(-1, 2)
        f.write(bytes([byte ^ 1]))
    other, ids, _ = chat(c, 7600, variant=1)
    q, m, _ = c.send("other", other)
    require(q.prompt == ids, "control render changed")
    probe = continuation(other, m)
    reference, _, _ = c.send("other-follow", probe)
    again(c, other, q, "other-active")
    fallback, _, t = c.send("damaged", turn)
    disk = t["disk_cache"]
    require(
        disk["reason"] == "corrupt"
        and disk["source"] == "cold"
        and disk["expected"] == header["point"]
        and not t["cache_n"]
        and not path.exists(),
        "corrupt state accepted or retained",
    )
    require(parity(cold, fallback), "corrupt import altered the cold output")
    resumed, _, u = c.send("retained", probe)
    require(u["unparked"] and u["cache_n"] and parity(reference, resumed), "lost unrelated RAM history")
    return {
        "header": header,
        "corruption_offset": header["bytes"] - 1,
        "reason": disk,
        "fallback": delta(cold, fallback),
        "retained": delta(reference, resumed),
        "reused": u["cache_n"],
    }


def latest(c, cache):
    # At 18,500 tokens a normal three-point export is below half a GiB.
    # Use the full target so the limit cannot keep two such histories.
    length = 32768 - 1024
    _, final, turn, live, answer = pair(c, "quota", length, variant=2)
    versions = []
    for step in (0, 1, 2):
        a, ids, _ = chat(c, length, variant=step)
        p, m, t = c.send("conversation-" + str(step), a, reset=step == 0)
        if step:
            require(t["parked"] and not t["park_refused"], "quota fixture lacks three sessions")
        require(p.prompt == ids, "different input")
        versions.append((p, m, a))
    require(parity(p, final) and continuation(a, m) == turn, "newest quota control changed")
    ids = c.tokens(turn)
    unload(c, "quota")
    path = only(cache)
    h = exported(path, ids)
    last = (p.prompt + p.tokens)[: 4 * h["tokens"]]
    require(
        h["tokens"] == p.meta["fed"]
        and h["ids_sha256"] == hashlib.sha256(last).hexdigest()
        and GIB // 2 < h["bytes"] <= GIB,
        "least recent session survived",
    )
    proof = hit(c, "latest", turn, live, h, answer)
    return {"header": h, "count": len(versions), "reused": proof["point"], "hit": proof}


def shared_checkpoint(h, common, length):
    limit = min(common, length - 1, h["tokens"])
    point = max((x for x in h["points"] if x <= limit), default=0)
    require(point > 0, "missing shared checkpoint")
    return dict(h, point=point, common=limit)


def branch_replay(c, tree, first, metrics, h):
    # The left file exists for both right-hand runs. Drop RAM state only.
    # The cold control for all other histories still requires zero reuse.
    publish(c.root / f"{c.n}.reset", "fresh\n")
    repeated, _, stats = c.send("right-independent", tree)
    original = check_hit(first, metrics, h, repeated, "q8")
    replay = check_hit(repeated, stats, h, first, "q8")
    require(replay == original, "inconsistent right-hand replay")
    return replay


def branches(c, cache):
    base, _, _ = chat(c, 14592)
    variants = []
    headers = {}
    for label, word in (("left", "amber"), ("right", "maple")):
        tree = copy.deepcopy(base)
        tree["messages"][-1]["content"] += f"\nBegin with {word}."
        p, m, stats = c.send(label, tree)
        turn = continuation(tree, m)
        live, result, _ = c.send(label + "-live", turn)
        # Compare from the branch point before T, never from a saved copy of T.
        if label == "left":
            require(not stats["cache_n"], "left branch should start cold")
            left = p
            again(c, tree, p, label + "-independent")
        else:
            shared = shared_checkpoint(headers["left"], prefix(left.prompt, p.prompt), p.meta["prompt"])
            require(shared == exported(only(cache), p.prompt), "different shared branch point")
            replay = branch_replay(c, tree, p, stats, shared)
        unload(c, label)
        ids = live.prompt
        header = max((exported(cache / n, ids) for n in files(cache)), key=lambda h: h["point"])
        require(
            header["point"] == p.meta["fed"] and header["point"] >= p.meta["prompt"] - 1,
            "no branch-specific point",
        )
        headers[label] = header
        variants.append((label, turn, live, result, header))
    require(len(files(cache)) >= 2, "similar branches collapsed")
    proof = {}
    for label, turn, ref, answer, head in variants:
        proof[label] = hit(c, label + "-hit", turn, ref, head, answer)
        unload(c, label + "-hit")
    return {
        "arms": proof,
        "entries": len(files(cache)),
        "headers": headers,
        "shared": shared,
        "replay": replay,
    }


def sampled(c, cache):
    a, p, turn, live, answer = pair(c, sample=True)
    again(c, a, p, "original")
    unload(c, "sampling")
    header = exported(only(cache), live.prompt)
    proof = hit(c, "sampled", turn, live, header, answer)
    return {"header": header, "hit": proof, "seed": turn["seed"], "output": live.meta["output"]}


def window(c, cache, width):
    a, p, turn, end, answer = pair(c)
    m = end.meta
    require(
        m["verify"] == width and m["end_window"] and m["rounds"][-1][3] > 0,
        "fixture did not end in a real accepted window",
    )
    follow = continuation(turn, answer)
    live, msg, _ = c.send("after-window", follow)
    again(c, a, p, "independent")
    fresh, reply, _ = c.send("export-window", turn)
    require(
        fresh.meta["end_window"]
        and fresh.meta["rounds"] == m["rounds"]
        and reply == answer
        and parity(fresh, end),
        "different verify history",
    )
    unload(c, "window")
    header = exported(only(cache), live.prompt)
    require(
        header["end_win"] and header["point"] == header["tokens"] == m["fed"],
        "file did not retain the last window",
    )
    proof = hit(c, "restored-window", follow, live, header, msg)
    return {"header": header, "hit": proof, "width": width, "last_round": m["rounds"][-1]}
