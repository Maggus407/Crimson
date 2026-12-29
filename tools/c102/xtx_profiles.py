"""Print or check C102's local XTX profiles offline. Never launch the server.

The model, port, log destinations, guard and live budget checks belong to
the test runner. Use check_xtx.py separately for run integrity and parity.
"""
import argparse
import json
import shlex
from pathlib import Path

CONTEXTS = (65536, 131072, 524288, 1048576)
DAILY = (65536, 131072, 262144)


def profile(ctx, reference=False, *, code=False, daily=False, mmproj=None):
    """Match the measured command, except for run-specific arguments."""
    if daily:
        if ctx not in DAILY or code or reference:
            raise ValueError("--daily needs 65536, 131072 or 262144 and excludes --code and --reference")
    elif ctx == 262144:
        raise ValueError("use --daily for 262144")
    elif ctx not in CONTEXTS:
        raise ValueError("unmeasured capacity")
    if mmproj is not None and (not daily or not mmproj or mmproj.startswith("-")
                               or any(c in mmproj for c in "\0\r\n")):
        raise ValueError("--mmproj needs --daily and a projector path")
    long = ctx >= 524288
    large = ctx == 1048576
    if code and (reference or not large):
        raise ValueError("--code requires --ctx 1048576 and excludes --reference")
    args = ["--offline", "--device", "7900 XTX", "--ctx", str(ctx)]
    if long:
        args.append("--experimental-context")
    args.extend(["--kv", "q8", "--seqs", "1"])
    if daily:
        # Keep the automatic draft policy and the projector's allocation priority.
        if mmproj is not None:
            args.extend(["--mmproj", mmproj])
    else:
        args.extend(["--spec", "3" if code else "2"])
    env = dict(PF_XTX_PREFILL="1", PF_BATCH_TOK="8192", PF_MAX_TOK="2048")
    if not reference:
        env.update(PF_XTX_ATTN="1", PF_XTX_KV="1", PF_C102_SCORE="1",
                   PF_XTX_WIDE_SELECT="1", PF_C102_DELTA="1", CRIMSON_RECORD_POOL="ready",
                   CRIMSON_PREFILL_POOL="1", CRIMSON_DRAFT_POOL="ready",
                   CRIMSON_GDN_WINDOW="1", CRIMSON_GDN_EDGES="1",
                   CRIMSON_SESSION_MOVE="1", CRIMSON_SESSION_PREP="1")
    if long:
        hot = (65536 if large else 90112) if reference else 16384
        args.extend(["--kv-hot", str(hot)])
        if reference:
            args.extend(["--host-expert-layers", "8"])
        else:
            args.append("--auto-host-experts")
            env.update(PF_C102_STREAM="1", PF_C102_OVERLAY="1", CRIMSON_EK_BUDGET="1",
                       CRIMSON_EK_DIRECTORY="1", CRIMSON_EK_TAIL="1")
        env.update(PF_KV_BUDGET="1", PF_STAGE_EXTEND="1", CRIMSON_EK="adaptive",
                   CRIMSON_EK_HANDOFF="1", CRIMSON_EK_SLOT_REUSE="1",
                   CRIMSON_EK_RECYCLE="0" if reference else "1",
                   PF_KV_SWEEP="bounded" if large else "pinned",
                   PF_KV_SWEEP_PAGES="512" if large and not reference else "280")
        if large:
            args.extend(["--confirm-context", str(ctx)])
            env.update(KV_SLOTS="2048", PF_KV_BOUNDED_TRACE="1")
    else:
        args.append("--preload")
    if daily:
        env.update(CRIMSON_XTX_DAILY="1", ATTN_SCORE_WIN="1")
    if code:
        env["CRIMSON_XTX_CODE"] = "1"
        args.extend(["--margins", "0.5,1,2"])
    args.extend(["--host", "127.0.0.1"])
    if long:
        args.append("--preload")
    return {"args": args, "env": env}


def check_manifest(m, expected):
    """Check all measured settings while ignoring local files, port and proxy."""
    if ("env" in m) == ("settings" in m):
        raise ValueError("missing or ambiguous settings")
    raw = m.get("env", m.get("settings"))
    local = {"AMD_ENGINE_MODEL", "AMD_ENGINE_DEVICE", "NO_PROXY", "no_proxy"}
    if raw.get("AMD_ENGINE_DEVICE") != "7900 XTX" or not raw.get("AMD_ENGINE_MODEL"):
        raise ValueError("wrong device or missing model")
    env = {k: v for k, v in raw.items() if k not in local}
    if env != expected["env"]:
        raise ValueError("unexpected engine settings")
    cmd = m["command"]
    if not cmd or Path(cmd[0]).name != "crimson-server":
        raise ValueError("unexpected executable")
    args = []
    remaining = {"--port", "--round-log", "--test-token-log"}
    parts = iter(cmd[1:])
    for arg in parts:
        if arg not in remaining:
            args.append(arg)
            continue
        remaining.remove(arg)
        value = next(parts, None)
        if not value or value.startswith("--"):
            raise ValueError("missing local argument")
    if remaining or args != expected["args"] or str(m["ctx"]) != args[args.index("--ctx") + 1]:
        raise ValueError("unexpected server arguments or context")


def command(measured, mode):
    """Emit a single command for review. No shell is invoked by this tool."""
    if mode not in ("plan", "serve"):
        raise ValueError("unknown command")
    settings = [f"{k}={v}" for k, v in sorted(measured["env"].items())]
    args = list(measured["args"])
    if mode == "plan":
        args.remove("--preload")
        args.append("--print-plan")
    return shlex.join(["env", *settings, "./crimson-server", *args])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ctx", type=int, required=True, choices=sorted(set(CONTEXTS + DAILY)))
    parser.add_argument("--command", choices=["plan", "serve"],
                        help="print a shell command for the extracted XTX bundle")
    parser.add_argument("--daily", action="store_true", help="use automatic solo decoding at 64K, 128K or 256K")
    parser.add_argument("--mmproj", metavar="PATH", help="include a projector path with --daily")
    parser.add_argument("--code", action="store_true", help="opt into the 1M XTX coding profile")
    parser.add_argument("--reference", action="store_true", help="use the original C102 baseline")
    parser.add_argument("runs", type=Path, nargs="*", help="optional recorded run directories")
    args = parser.parse_args()
    try:
        measured = profile(args.ctx, args.reference, code=args.code, daily=args.daily, mmproj=args.mmproj)
    except ValueError as exc:
        parser.error(str(exc))
    for folder in args.runs:
        check_manifest(json.loads((folder / "manifest.json").read_text()), measured)
    if args.command:
        print(command(measured, args.command))
    else:
        print(json.dumps(measured, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
