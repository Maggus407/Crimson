"""Private, append-only evidence and versioned, typed reference keys."""

import hashlib
import json
import math
import os
import stat
import struct
import tempfile
from pathlib import Path

from pr25_profiles import require


def private(path):
    path = Path(path)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = path.lstat()
    require(
        stat.S_ISDIR(st.st_mode) and st.st_uid == os.geteuid() and stat.S_IMODE(st.st_mode) == 0o700,
        "private directory required",
    )
    return path.resolve()


def canonical(v):
    """Fixed widths, explicit types, ordered object fields and UTF-8 byte lengths."""

    def size(n):
        return struct.pack("<Q", n)

    if v is None:
        return b"n"
    if type(v) is bool:
        return b"t" if v else b"f"
    if type(v) is int:
        require(-(2**63) <= v < 2**64, "canonical integer overflow")
        return b"u" + size(v) if v >= 0 else b"i" + struct.pack("<q", v)
    if type(v) is float:
        require(math.isfinite(v), "nonfinite")
        return b"d" + struct.pack("<d", v)
    if isinstance(v, str):
        s = v.encode("utf-8")
        return b"s" + size(len(s)) + s
    if isinstance(v, bytes):
        return b"b" + size(len(v)) + v
    if isinstance(v, (list, tuple)):
        return b"a" + size(len(v)) + b"".join(map(canonical, v))
    require(isinstance(v, dict) and all(type(k) is str for k in v), "string keys required")
    return b"m" + size(len(v)) + b"".join(canonical(k) + canonical(v[k]) for k in sorted(v))


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key(v):
    return hashlib.sha256(b"Crimson/runs/v3\0" + canonical(v)).hexdigest()


def encode(row):
    return json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"


def strict(text):
    def pairs(fields):
        obj = dict(fields)
        require(len(fields) == len(obj), "duplicate JSON key")
        return obj

    return json.loads(text, object_pairs_hook=pairs, parse_constant=lambda x: require(False, x))


def read(path):
    return strict(Path(path).read_text())


def stream(path):
    with Path(path).open() as f:
        for line in f:
            yield strict(line)


def publish(path, data, *, replace=False):
    """A complete fsynced file, with an atomic commit in the destination directory."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(data if isinstance(data, bytes) else data.encode())
            f.flush()
            os.fsync(f.fileno())
            if replace:
                os.replace(temp, path)
            else:
                os.link(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write(path, row, **kw):
    publish(path, encode(row), **kw)


def append(path, row):
    with Path(path).open("a") as f:
        f.write(encode(row))
        f.flush()
        os.fsync(f.fileno())


def script_identity():
    # Split test kits can reuse unchanged modules from an earlier directory.
    import sys

    files = set()
    for name, module in tuple(sys.modules.items()):
        if name.startswith("pr25") or name in {
            "__main__",
            "hardware",
            "supervise",
            "device_tests",
            "manifest",
        }:
            path = getattr(module, "__file__", None)
            if path and Path(path).is_file():
                files.add(Path(path).resolve())
    return key({path.name: digest(path) for path in files})
