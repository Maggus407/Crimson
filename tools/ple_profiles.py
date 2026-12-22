"""Local PLE preflight. Only 'fetch' can access the network. No global overrides."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
REV = "93903a4ac761af2b3f55e5f42e42a5264031f542"
NAME = "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
SHA = "0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec"
ROWS = 160003584
PROFILES = {
    "A": ("bundled", "IQ4_NL", 72),
    "B": ("replacement", "Q8_0", 136),
    "C": ("replacement", "BF16", 256),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(root):
    args = ["hf", "download", REPO, NAME, "--revision", REV, "--cache-dir", str(root)]
    if not shutil.which("hf"):
        args = ["uv", "tool", "run", "--from", "huggingface_hub", *args]
    output = subprocess.check_output(args, text=True).splitlines()
    return Path(output[-1].removeprefix("path="))


def fetch(root, candidates=(), get=download, expected=SHA, size=ROWS * 136):
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".crimson-ple.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for folder in (root, root / "crimson-retry"):
            model = folder / ("models--" + REPO.replace("/", "--"))
            files = [*candidates, model / "snapshots" / REV / NAME, model / "blobs" / expected]
            candidates = ()
            for p in files:
                if p.is_file() and p.stat().st_size >= size and digest(p) == expected:
                    return p.absolute()
            if any(p.exists() for p in files[-2:]):
                continue  # never overwrite an invalid cached file
            if shutil.disk_usage(root).free < size + 2**30:
                raise OSError("insufficient free space for PLE download")
            path = get(folder)
            if path.is_file() and path.stat().st_size >= size and digest(path) == expected:
                return path.absolute()
        raise ValueError("invalid or missing Q8_0 table")


def options(profile, table):
    env = os.environ.copy()
    env.pop("AMD_ENGINE_NGRAM", None)
    if profile not in PROFILES or (profile == "A") != (table is None):
        raise ValueError("A uses bundled weights, B and C require an explicit file")
    if table is not None and not table.is_file():
        raise FileNotFoundError(table)
    return (["--ngram", str(table.absolute())] if table else []), env


def validate(profile, meta):
    source, fmt, stride = PROFILES[profile]
    if (meta["source"], meta["format"], meta["row_bytes"], meta["bytes"]) != (
        source,
        fmt,
        stride,
        ROWS * stride,
    ):
        raise ValueError("wrong PLE metadata")
    if not 0 <= meta["offset"] <= meta["mapped_bytes"] - meta["bytes"]:
        raise ValueError("truncated PLE")
    if profile == "B" and meta["file_sha256"] != SHA:
        raise ValueError("unexpected Q8_0 file identity")


def preflight(binary, profile, table):
    args, env = options(profile, table)
    for check in ("quant-check", "info"):
        subprocess.run([binary, *args, check], env=env, check=True, stdout=sys.stderr)
    raw = subprocess.check_output([binary, "server", *args, "--print-config", "--hash-weights"], env=env)
    config = json.loads(raw)
    validate(profile, config["ngram"])
    return config


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=["fetch", *PROFILES])
    p.add_argument("--table", type=Path)
    p.add_argument("--binary", default="target/release/crimson")
    a = p.parse_args()
    if a.profile == "fetch":
        cache = Path(os.getenv("HF_HOME", Path.home() / ".cache/huggingface"))
        candidates = [Path.home() / "Downloads" / Path(NAME).name]
        if a.table:
            candidates.insert(0, a.table)
        if os.getenv("AMD_ENGINE_NGRAM"):
            candidates.append(Path(os.environ["AMD_ENGINE_NGRAM"]))
        print(fetch(Path(os.getenv("HF_HUB_CACHE", cache / "hub")), candidates))
    else:
        print(json.dumps(preflight(a.binary, a.profile, a.table)))
