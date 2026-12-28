"""Offline checks with installed Qwen weights. No Vulkan, listener or rental."""

import argparse
import json
import os
import subprocess
from pathlib import Path


def check(release):
    # Synthetic UUIDs are used only by the server's print-config exit.
    env = dict(
        os.environ,
        VK_DRIVER_FILES=os.devnull,
        VK_ICD_FILENAMES=os.devnull,
        PF_F16="1",
        PF_MAX_TOK="1024",
    )
    server = release / "crimson-server"
    example = release / "examples" / "multi"
    previews = []
    for n in (2, 3, 4, 7, 8, 16, 39):
        ids = ",".join(f"{i:032x}" for i in range(1, n + 1))
        for mode in ("layer", "handoff", "pipeline", "replica"):
            args = [
                server,
                "--offline",
                "--print-config",
                "--ctx",
                "131072",
                "--spec",
                "0",
                "--park",
                "0",
                "--no-suffix",
                "--kv",
                "q8",
                "--prefill",
                "f16",
                "--devices",
                ids,
                "--parallel-mode",
                mode,
            ]
            result = subprocess.run(
                args, env=env, capture_output=True, check=True, timeout=60
            )
            cfg = json.loads(result.stdout)["parallel"]
            assert cfg["preview"] and cfg["ranks"] == n and cfg["mode"] == mode
            assert cfg["concurrency"] == (n if mode == "replica" else 1)
            assert len(cfg["cuts"]) == (0 if mode == "replica" else n - 1)
            if mode != "replica":
                assert cfg["cuts"][0] >= 2
                assert all(
                    a < b
                    for a, b in zip(cfg["cuts"], cfg["cuts"][1:] + [40], strict=True)
                )
            previews.append(cfg)

    def estimate(gib, handoff=False, ram=64, reject=None):
        mode = "estimate-handoff" if handoff else "estimate"
        caps = ",".join(str(s * 1024) for s in gib)
        args = [example, mode, caps, str(ram * 1024), "131072"]
        result = subprocess.run(
            args, env=env, text=True, capture_output=True, check=False, timeout=60
        )
        if reject:
            assert result.returncode > 0 and reject in result.stderr, result.stderr
            return {"expected_rejection": reject, "mode": mode, "caps_gib": gib}
        result.check_returncode()
        data = json.loads(result.stdout)
        assert data["offline"] and data["mode"] == mode
        assert len(data["cuts"]) == len(gib) - 1
        assert all(
            0 < b <= s * 2**30 for b, s in zip(data["device_bytes"], gib, strict=True)
        )
        assert data["ram_bytes"] <= ram * 2**30
        return {**data, "caps_gib": gib}

    uniform = estimate([16] * 3)
    mixed = estimate([8, 16, 16])
    assert mixed["cuts"][0] < uniform["cuts"][0]
    results = [
        uniform,
        mixed,
        estimate([16] * 4),
        estimate([16] * 7),
        estimate([16] * 8),
        estimate([8] * 16, ram=128),
        estimate([24, 16, 16], handoff=True),
        estimate([16] * 4, handoff=True, reject="no feasible layer placement"),
        estimate([16] * 7, ram=32, reject="shared RAM need"),
    ]
    return {"offline": True, "previews": previews, "estimates": results}


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    print(json.dumps(check(parser.parse_args().release.resolve()), indent=2))
