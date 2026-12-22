"""Distinguish a generated end token from an intentional text stop and a disconnected client."""

import hashlib

from pr25_evidence import Probe, check_hit, exported, parity, words
from pr25_fault_http import again, only, pair, unload
from pr25_http import call
from pr25_io import read, write
from pr25_profiles import require


def choose_stop(pieces):
    """Use a real internal boundary of the independent seeded completion."""
    full = "".join(pieces)
    for begin in range(1, len(pieces) - 3):
        prefix = "".join(pieces[:begin])
        for count in (3, 2):
            marker = "".join(pieces[begin : begin + count])
            if (
                prefix.strip()
                and marker.strip()
                and full.find(marker) == len(prefix)
                and all(pieces[begin : begin + count])
            ):
                return {"start": begin, "count": count, "text": marker, "visible": prefix}
    raise ValueError("no distinguishable stop across a token boundary")


def verify_text(selected, pieces):
    require(selected == choose_stop(pieces), "different stop marker or visible prefix")


def exercise(c, cache, stop):
    a, p, turn, reference, base = pair(c, sample=stop)
    fixture = {"kind": "stop" if stop else "eos"}
    if stop:
        pieces = [call(c.port, "/detokenize", {"tokens": [t]})["content"] for t in words(reference.tokens)]
        require(base["content"] == "".join(pieces), "unverified stop baseline")
        chosen = choose_stop(pieces)
        turn["stop"] = [chosen["text"]]
        fixture.update(pieces=pieces, chosen=chosen, seed=turn["seed"])
    else:
        turn["messages"][-1]["content"] = (
            "Answer with just the word OK. End your reply immediately after that word."
        )
        turn["max_tokens"] = 128
    again(c, a, p, "independent")
    live, answer, l = c.send("ending-live", turn, expect_text_stop=stop)
    require(l["disk_cache"]["source"] == "live" and l["cache_n"] > 0, "missing warm control")
    if stop:
        require(
            answer["content"] == chosen["visible"]
            and reference.tokens.startswith(live.tokens)
            and live.meta["output"] >= chosen["start"] + chosen["count"],
            "missing stop-string match",
        )
    else:
        require(live.meta["eog"] and live.meta["output"] < turn["max_tokens"], "EOS not observed")
    again(c, a, p, "original")
    unload(c, fixture["kind"])
    header = exported(only(cache), live.prompt)
    disk, reloaded, t = c.send("ending-disk", turn, expect_text_stop=stop)
    proof = check_hit(disk, t, header, live, "q8")
    require(
        answer == reloaded
        and live.meta["rounds"] == disk.meta["rounds"]
        and live.meta["eog"] == disk.meta["eog"],
        "ending changed after reload",
    )
    fixture.update(live=answer, disk=reloaded)
    write(c.root / "endings.json", fixture)
    return {
        "header": header,
        "hit": proof,
        "kind": fixture["kind"],
        "output": live.meta["output"],
        "eog": live.meta["eog"],
        "cancelled": live.meta["cancelled"],
    }


def verify(path, logs, d, stop):
    fixture = read(path / "first/endings.json")
    require(fixture["kind"] == d["kind"] == ("stop" if stop else "eos"), "incorrect ending fixture")
    require(fixture["live"] == fixture["disk"], "different visible response")

    def probe(name):
        filename, item = logs[name]
        if name.startswith("ending-"):
            require(item["finish"] == "stop", "expected an actual stop")
            p = Probe.matched_stop(filename, item["finish"]) if stop else Probe.load(filename)
            require(
                p.meta["eog"] == d["eog"] == (not stop)
                and p.meta["cancelled"] == d["cancelled"] == stop
                and p.meta["output"] == item["usage"]["completion_tokens"] == d["output"],
                "stop state or generated length differs",
            )
            return p
        return Probe.load(filename)

    a = probe("base-A")
    b = probe("original")
    h = d["header"]
    before = (b.prompt + b.tokens)[: 4 * h["tokens"]]
    require(
        parity(a, b)
        and parity(a, probe("independent"))
        and a.meta["prompt"] == 15360
        and not a.meta["reused"]
        and not b.meta["reused"]
        and h["tokens"] == b.meta["fed"]
        and h["ids_sha256"] == hashlib.sha256(before).hexdigest(),
        "wrong exported history",
    )
    live = probe("ending-live")
    disk = probe("ending-disk")
    require(
        live.prompt.startswith(before)
        and logs["ending-live"][1]["timings"]["disk_cache"]["source"] == "live"
        and live.meta["rounds"] == disk.meta["rounds"]
        and check_hit(disk, logs["ending-disk"][1]["timings"], h, live, "q8") == d["hit"],
        "unverified ending hit",
    )
    if stop:
        base = probe("base-live")
        chosen = fixture["chosen"]
        verify_text(chosen, fixture["pieces"])
        require(
            fixture["seed"] == 90625
            and len(fixture["pieces"]) == base.meta["output"]
            and base.prompt == live.prompt
            and base.tokens.startswith(live.tokens)
            and fixture["live"]["content"] == chosen["visible"]
            and chosen["start"] + chosen["count"] <= d["output"] < base.meta["output"],
            "unverified seeded stop",
        )
    else:
        require(d["output"] < 128 and not d["cancelled"], "incorrect natural EOS")
