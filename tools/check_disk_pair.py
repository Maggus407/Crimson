#!/usr/bin/env python3
"""Check an isolated two-slot loopback server across orderly restarts.

Start with an empty private disk-cache directory. Run prime, restart the
server unchanged, then run restore. Restart once more for pair. Reference
files contain only lengths, configuration and SHA-256 digests.
"""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
from pathlib import Path
import threading


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def request(port, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    try:
        if body is None:
            conn.request("GET", "/v1/models")
        else:
            conn.request("POST", "/v1/chat/completions", json.dumps(body),
                         {"Content-Type": "application/json"})
        response = conn.getresponse()
        require(response.status == 200, f"HTTP {response.status}")
        return json.load(response)
    finally:
        conn.close()


def prompt(k):
    theme = {"a": "Amber", "b": "Birch"}[k]
    m = ord(k)
    rows = "".join(
        f"{theme} run {i:04}: received {(i*m+19)%397:03} pieces, "
        f"inspected {(37*i+9*m)%217:03}, shelf {chr(65+(i+m)%26)}.\n"
        for i in range(350 + 11 * (m-97))
    )
    action = (
        "Write a Python function to validate these rows and output totals per shelf. "
        "Include tests and an explanation." if k == "a" else
        "Write a detailed quality control guide for this batch in German. "
        "Include the run label in the first sentence."
    )
    return f"Warehouse {theme}. Here is the full log.\n{rows}\n{action}"


def payload(k):
    return dict(model="amd-engine", messages=[dict(role="user", content=prompt(k))],
                max_tokens=128, temperature=0, seed=101 + ord(k) - 97, cache_prompt=True,
                reasoning_effort="none", chat_template_kwargs=dict(enable_thinking=False))


def check(k, response, expected, reference=None):
    t = response["timings"]
    disk = t["disk_cache"]
    n = response["usage"]["prompt_tokens"]
    cached = t["cache_n"]
    source = disk["source"]
    require(n > 4096 and 0 <= cached < n and cached + t["prompt_n"] == n,
            f"{k} prompt accounting")
    require((cached, t["prompt_n"]) == (disk["reused"], disk["computed"]),
            f"{k} cache accounting")
    require(source == expected, f"{k} expected {expected}, got {source} ({disk['reason']})")
    if expected == "disk":
        require(disk["reason"] == "hit" and disk["point"] == cached > 0
                and disk["transferred"] > 0, f"{k} missing transfer")
    elif expected == "cold":
        require(cached == disk["transferred"] == 0, f"{k} not cold")
    else:
        require(cached == n-1 and disk["transferred"] == 0, f"{k} repeat missed RAM")
    choices = response["choices"]
    require(t["predicted_n"] > 0 and (choices[0]["message"]["content"] or "").strip(),
            f"{k} empty response")
    record = dict(input=digest(payload(k)), output=digest(choices),
                  prompt=n, predicted=t["predicted_n"])
    if reference is not None:
        require(record == reference, f"{k} differs from uninterrupted reference")
    return record


def compare(port, phase, reference):
    engine = request(port)["data"][0]["meta"]["engine"]
    require(engine["seqs"] == 2 and engine["seq_ctx"] >= 16384, "need two 16K or larger slots")
    require(engine["placement"]["disk_cache"]["mode"] == "stream", "disk cache not admitted")
    settings = {k: engine[k] for k in ("seqs", "seq_ctx", "kv_hot", "kv", "spec_depth", "margins")}
    if phase == "prime":
        require(not reference.exists(), "choose a new reference file")
        ref = {"settings": settings}
    else:
        ref = json.loads(reference.read_text())
        require(settings == ref["settings"] and all(k in ref for k in "ab"),
                "configuration or reference mismatch")
    order = "ab" if phase == "prime" else "ba"
    if phase == "pair":
        gate = threading.Barrier(2, timeout=10)

        def together(k):
            body = payload(k)
            gate.wait()
            return request(port, body)

        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            first = list(pool.map(together, order))
        require(all(r["timings"]["pair_rounds"] > 0 for r in first),
                "requests did not decode together")
    else:
        first = [request(port, payload(k)) for k in order]
    seats = {}
    for k, reply in zip(order, first):
        t = reply["timings"]
        expect = "cold" if phase == "prime" else "disk"
        ref[k] = check(k, reply, expect, ref.get(k))
        seats[k] = t["seq"]
        print(f"{k} slot={t['seq']} {expect} reused={t['cache_n']}/{ref[k]['prompt']}")
    require(set(seats.values()) == {0, 1}, "slot collision")
    for k in order:
        again = request(port, payload(k))
        check(k, again, "live", ref[k])
        require(again["timings"]["seq"] == seats[k], "repeat switched slots")
    if phase == "prime":
        with reference.open("x") as f:
            json.dump(ref, f, sort_keys=True, indent=2)
            f.write("\n")
    print(f"{phase} ok, both histories match")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prime", "restore", "pair"))
    parser.add_argument("reference", type=Path)
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()
    require(1 <= args.port <= 65535, "invalid port")
    compare(args.port, args.phase, args.reference)


if __name__ == "__main__":
    main()
