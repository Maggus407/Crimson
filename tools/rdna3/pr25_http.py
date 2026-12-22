"""Loopback-only HTTP session and exact synthetic continuations."""

import http.client
import json
import random
import socket
import struct
import time
from contextlib import contextmanager

from pr25_evidence import Probe
from pr25_guard import sample
from pr25_io import append, encode, private, publish, write
from pr25_profiles import GIB, MIB, require

SEED = 250312
PARAMS = {
    "model": "amd-engine",
    "max_tokens": 24,
    "temperature": 0,
    "seed": SEED,
    "top_k": 1,
    "top_p": 1.0,
    "stream": False,
    "cache_prompt": True,
    "chat_template_kwargs": {"enable_thinking": False},
}


def available_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def call(port, endpoint, data=None, *, status=200, timeout=1800):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        c.request(
            "GET" if data is None else "POST",
            endpoint,
            body=None if data is None else encode(data).encode(),
            headers={"Content-Type": "application/json"},
        )
        response = c.getresponse()
        payload = response.read()
        require(response.status == status, f"HTTP {endpoint} expected {status}, got {response.status}")
        return json.loads(payload)
    finally:
        c.close()


def release(g, timeout=30):
    end = time.monotonic() + timeout
    while True:
        g.stop_check()
        s = sample(g.dev)
        if s["vram"] < 512 * MIB and s["gtt"] < 512 * MIB and s["busy"] < 10:
            return s
        require(time.monotonic() < end, "GPU resources were not released")
        time.sleep(0.25)


class Client:
    def __init__(self, g, p, port, root):
        self.guard, self.process, self.port, self.root = g, p, port, root
        self.n = 0

    def health(self, loaded, timeout=900):
        end = time.monotonic() + timeout
        last = None
        while time.monotonic() < end:
            self.guard.stop_check()
            require(self.process.poll() is None, "worker quit before health")
            try:
                last = call(self.port, "/health", timeout=5)
                require(not last.get("load_refused"), "load refused")
                if last["loaded"] == loaded and last["status"] == "ok" and not last["pending"]:
                    return last
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(0.25)
        raise TimeoutError("health transition timeout")

    def get_meta(self, label):
        m = call(self.port, "/v1/models")["data"][0]["meta"]
        write(self.root / (label + ".json"), m)
        return m

    def tokens(self, req):
        v = call(self.port, "/tokenize", req)["tokens"]
        return struct.pack(f"<{len(v)}I", *v)

    def send(self, label, req, *, reset=False, strict=False, expect_text_stop=False):
        if strict:
            publish(self.root / f"{self.n}.strict", "fresh\n")
        if reset:
            publish(self.root / f"{self.n}.reset", "fresh\n")
        start = time.monotonic()
        result = call(self.port, "/v1/chat/completions", req)
        seconds = time.monotonic() - start
        t = result["timings"]
        msg = result["choices"][0]["message"]
        evidence = self.root / f"{self.n}.probe"
        if expect_text_stop:
            require(req.get("stop"), "no stop configured")
            p = Probe.matched_stop(evidence, result["choices"][0]["finish_reason"])
        else:
            p = Probe.load(evidence)
        if strict:
            require(
                p.meta.get("strict") and t["disk_cache"]["reason"] == "other_policy",
                "unverified strict prefill",
            )
        require(
            p.meta["index"] == self.n
            and t["cache_n"] == p.meta["reused"]
            and t["prompt_n"] + t["cache_n"] == p.meta["prompt"]
            and t["predicted_n"] == p.meta["output"],
            "HTTP/engine count mismatch",
        )
        if reset:
            require(t["cache_n"] == 0, "fresh history was not cold")
        self.n += 1
        data = {
            "label": label,
            "probe": p.path.name,
            "seconds": seconds,
            "usage": result["usage"],
            "finish": result["choices"][0]["finish_reason"],
            "timings": t,
        }
        append(self.root / "requests.jsonl", data)
        print(
            label,
            "seconds",
            round(seconds, 2),
            "computed",
            t["prompt_n"],
            "reused",
            t["cache_n"],
            t.get("disk_cache", {}).get("source"),
            t.get("disk_cache", {}).get("reason"),
            flush=True,
        )
        return p, msg, t

    def event(self, event, epoch):
        start = time.monotonic()
        if event == "sigterm-restart":
            self.quit()
        else:
            if event == "unload-reload":
                require(call(self.port, "/unload", {}).get("ok"), "unload not confirmed")
            else:
                require(event == "idle-reload", "bad lifecycle")
            self.health(False, 300)
            m = self.get_meta("released")["engine"]
            require(m["worker_epoch"] == epoch + 1 and "resources" not in m, "missing epoch/teardown")
        metrics = release(self.guard)
        write(
            self.root / "event.json", {"event": event, "seconds": time.monotonic() - start, "sample": metrics}
        )

    def quit(self):
        require(self.process.poll() is None, "server already exited")
        self.process.terminate()
        require(self.process.wait(timeout=480) == 0, "abnormal SIGTERM")


@contextmanager
def worker(g, folder, flags, env, *, phase="first", idle=False, preload=True, free=2 * GIB):
    root = private(folder / phase)
    port = available_port()
    args = [g.server, *flags, "--port", str(port)]
    if preload:
        args += ["--preload"]
    if idle:
        args += ["--idle-unload", "15"]
    env = dict(env, CRIMSON_VALIDATION_DIR=str(root))
    start = time.monotonic()
    with g.process(args, env, root / "server.log", timeout=7200, free=free) as p:
        c = Client(g, p, port, root)
        c.health(preload)
        write(root / "startup.json", {"seconds": time.monotonic() - start})
        try:
            yield c
        finally:
            if p.poll() is None:
                c.quit()
            release(g)


def request(messages, **kwargs):
    return {**PARAMS, "messages": messages, **kwargs}


def chat(client, target, variant=0, *, retrieval=False):
    """Fixed synthetic sections. Count actual rendered roles and special tokens."""
    rng = random.Random(SEED + variant)
    # Each space-prefixed filler must occupy one stock token. An extra BPE
    # token every few hundred words can exceed the slack in a million-token row.
    vocab = (
        "amber road coral purple shell path quartz ladder cloud wind cliff tree",
        "paper code test build error check line patch fixed case equal input",
        "apple pear peach berry lime orange lemon plum grape fruit tea milk",
        "maple forest cedar lake stream boat bridge moss bark sand beach rain",
    )
    system = "You are a synthetic log reader. Follow only the final instruction."
    if variant:
        system = "Check a synthetic inventory list. Reply with the requested words."
    prompt = "\nCopy these words repeatedly without explanation until stopped.\n"
    prompt += "amber lake quiet tree blue stone " * 10
    parts = []
    last = 0
    markers = []
    for i, frac in enumerate((0.01, 0.25, 0.5, 0.75, 0.99)):
        n = int((target - 512) * frac)
        seq = rng.choices(vocab[(variant + i) % 4].split(), k=128)
        words = (seq * ((n - last) // 128 + 1))[: n - last]
        marker = f"{rng.randrange(100000, 999999)}"
        parts.append(" ".join(words) + f"\nLog {i} has code {marker}.\n")
        last = n
        markers.append(marker)
    if retrieval:
        prompt = "\nReturn codes 0 through 4 in order. Separate by spaces."
    base = "Synthetic record.\n" + "".join(parts)

    def fill(k):
        return request(
            [{"role": "system", "content": system}, {"role": "user", "content": base + " hill" * k + prompt}]
        )

    extra = 0
    for _ in range(5):
        body = fill(extra)
        ids = client.tokens(body)
        missing = target - len(ids) // 4
        if not missing:
            return body, ids, markers
        extra += missing
        require(extra >= 0, "target too small")
    raise ValueError("could not reach requested token count")


def continuation(a, message):
    require(
        message.get("role") == "assistant" and isinstance(message.get("content"), str),
        "missing assistant text",
    )
    return request(
        [
            *a["messages"],
            message,
            {"role": "user", "content": "Continue the list for one more line, starting with the word amber."},
        ]
    )
