"""Private binary evidence. No plaintext in metrics, status or exceptions."""

import hashlib
import math
import struct
from dataclasses import dataclass
from pathlib import Path

from pr25_io import strict
from pr25_profiles import require

VOCAB = 248320
BLOCK = 4 << 20


def words(b):
    return (v for (v,) in struct.iter_unpack("<I", b))


def prefix(a, b):
    return next((i for i, (l, r) in enumerate(zip(words(a), words(b))) if l != r), min(len(a), len(b)) // 4)


def delta(a, b):
    return {
        "first_logit": None if a.logits == b.logits else prefix(a.logits, b.logits),
        "first_token": None if a.tokens == b.tokens else prefix(a.tokens, b.tokens),
        "first_input": None if a.prompt == b.prompt else prefix(a.prompt, b.prompt),
    }


def parity(a, b):
    return a.prompt == b.prompt and a.logits == b.logits and a.tokens == b.tokens


@dataclass(frozen=True)
class Probe:
    path: Path
    meta: dict
    prompt: bytes
    tokens: bytes
    logits: bytes

    @classmethod
    def load(cls, path):
        return cls._read(path, False)

    @classmethod
    def matched_stop(cls, path, finish):
        """Only for the explicit stop-string fixture. Never valid for reference reuse."""
        require(finish == "stop", "unconfirmed text stop")
        return cls._read(path, True)

    @classmethod
    def _read(cls, path, stopped):
        path = Path(path)
        require(not path.is_symlink() and path.is_file() and path.stat().st_size <= 32 << 20, "bad probe")
        with path.open("rb") as f:
            require(f.read(8) == b"PR25EV03", "probe magic")
            (n,) = struct.unpack("<I", f.read(4))
            require(0 < n < 8 << 20, "probe metadata size")
            m = strict(f.read(n))
            require(m["version"] == 3 and m["cancelled"] is stopped, "unexpected interruption state")
            if stopped:
                require(m["eog"] is False, "natural end instead of matched text")
            require(
                m["logits"] == VOCAB and 0 < m["prompt"] <= 1 << 20 and 0 < m["output"] <= 1 << 20,
                "probe shape",
            )
            prompt = f.read(4 * m["prompt"])
            tokens = f.read(4 * m["output"])
            logits = f.read(4 * VOCAB)
            require(len(logits) == 4 * VOCAB and not f.read(1), "truncated or extended evidence")
            require(all(math.isfinite(x) for (x,) in struct.iter_unpack("<f", logits)), "nonfinite logits")
            require(all(t < VOCAB for t in words(tokens)), "bad output ID")
            require(0 <= m["reused"] < m["prompt"], "reuse out of bounds")
        return cls(path, m, prompt, tokens, logits)


def exported(path, turn):
    """Independently verify file length, header identity and best eligible point."""
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "missing export")
    length = path.stat().st_size
    with path.open("rb") as f:
        fixed = f.read(80)
        require(fixed[:8] == b"CRMDK003", "wrong export version")
        n, np, k, p, h, c, flags, block, payload = struct.unpack_from("<8IQ", fixed, 40)
        require(
            8 <= n <= 1 << 20
            and 0 < np <= n
            and 1 <= k <= 6
            and p <= 2
            and h <= n
            and c <= n
            and flags < 4
            and block == BLOCK,
            "bad export dimensions",
        )
        body = f.read((k + p + h + 2 * c + n) * 4)
        sha = hashlib.sha256(b"Crimson/header/v3" + fixed + body).digest()
        require(f.read(32) == sha and path.name == "crimson-" + sha.hex() + ".conv", "export identity")
        require(length == f.tell() + payload + 32 * ((payload + block - 1) // block), "export size")
        points = list(words(body[: 4 * k]))
        require(points == sorted(set(points)) and points[0] >= 8 and points[-1] == n, "bad export points")
        ids = body[-4 * n :]
        limit = min(prefix(turn, ids), len(turn) // 4 - 1)
        point = max((x for x in points if x <= limit), default=0)
        return {
            "point": point,
            "points": points,
            "tokens": n,
            "common": limit,
            "bytes": length,
            "payload": payload,
            "end_win": bool(flags & 1),
            "end_new": bool(flags & 2),
            "ids_sha256": hashlib.sha256(ids).hexdigest(),
        }


def check_hit(disk, source, header, live, kv):
    h = header
    d = source["disk_cache"]
    p = h["point"]
    cell = 544 if kv == "q8" else 1024
    payload = 66213888 * len(h["points"]) + 11 * (2 * h["tokens"] * cell + (h["tokens"] // 4) * 256)
    require(payload == h["payload"], "unexpected decoder layout")
    require(d["source"] == "disk" and d["reason"] == "hit", "no proven disk hit")
    require(
        d["ram"] == 0
        and 0 < p <= h["common"]
        and p == d["expected"] == d["point"] == d["reused"] == source["cache_n"] == disk.meta["reused"],
        "wrong resume point",
    )
    require(d["bytes"] == h["bytes"] and d["transferred"] == payload, "transfer mismatch")
    require(source["prompt_n"] + p == disk.meta["prompt"], "prompt accounting")
    require(parity(live, disk), f"disk/live divergence {delta(live, disk)}")
    return {
        "hit": True,
        "point": p,
        "transferred": payload,
        "prompt_n": source["prompt_n"],
        "exact_logits": True,
        "exact_tokens": True,
    }
