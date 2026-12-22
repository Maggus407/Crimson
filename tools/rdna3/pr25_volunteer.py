"""Private hardware validation. No downloads, uploads or remote endpoints."""

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

from pr25_cases import LIFE, inventory
from pr25_io import digest, private, read, strict, write
from pr25_profiles import GIB, NAMES, raw_snapshot, require

REASONS = ("verified_restore", "heap_shortage", "optional_cache_declined")
DEFAULT = Path("target/release/crimson-server")


def fixture(device):
    require(device in NAMES, "unknown physical model")
    return next(
        v
        for v in inventory()
        if v["kind"] == "gpu"
        and v["device"] == device
        and v["event"] == LIFE[0]
        and v["ctx"] == 16384
        and v["kv"] == "q8"
    )


def checked(data):
    """Fixed fields and fixed enums. Reject free text even inside the heap records."""
    fields = {"schema", "device", "driver", "build", "profile", "id", "reason", "snapshot"}
    require(
        type(data) is dict and data.keys() == fields and type(data["schema"]) is int and data["schema"] == 1,
        "unsupported report",
    )
    device = data["device"]
    row = fixture(device)
    require(
        data["id"] == row["id"] and data["profile"] == ("auto" if row["nominal_gib"] < 24 else "stock"),
        "wrong test",
    )
    require(type(data["build"]) is str and re.fullmatch("[0-9a-f]{64}", data["build"]), "invalid build")
    driver = data["driver"]
    require(
        driver is None
        and data["reason"] != "verified_restore"
        or type(driver) is int
        and 0 <= driver < 2**32,
        "invalid driver",
    )
    require(data["reason"] in REASONS, "unknown result")
    value = data["snapshot"]
    require(type(value) is dict and type(value.get("version")) is int, "invalid version")
    s = raw_snapshot(value)
    require(
        s == value and s["name"] == "AMD Radeon " + NAMES[device] and 0 < s["ram"] <= 4096 * GIB,
        "unbounded snapshot",
    )
    for name in ("device", "bar", "host"):
        h = s[name]
        require(h["index"] < 16 and h["usage"] <= h["size"] <= 1024 * GIB, "unbounded heap")
    require(s["device"]["size"] <= (row["nominal_gib"] + 1) * GIB, "not this card")
    return data


def redacted(session, row, receipt, plan):
    dev = row["device"]
    require(
        session["physical"] == dev
        and row == fixture(dev)
        and session["mode"] == "quick"
        and not session["paged"],
        "not a native volunteer case",
    )
    require(
        receipt["id"] == row["id"]
        and receipt["physical"] == dev
        and receipt["status"] in ("PASS", "EXPECTED_REJECT"),
        "no exportable result",
    )
    snapshot = raw_snapshot(plan["snapshot"])
    require(
        plan["snapshot"]["cap_bytes"] is None
        and snapshot["name"].split(" (RADV ")[0] == "AMD Radeon " + NAMES[dev],
        "unexpected override",
    )
    snapshot["name"] = "AMD Radeon " + NAMES[dev]
    if receipt["status"] == "PASS":
        require(receipt["disk_hit"] and receipt["evidence"] == "GPU", "missing hardware proof")
        reason = "verified_restore"
    else:
        reason = "optional_cache_declined" if plan["fits"] else "heap_shortage"
    return checked(
        {
            "schema": 1,
            "device": dev,
            "driver": receipt.get("profile", {}).get("driver"),
            "build": session["build"],
            "profile": "auto" if row["nominal_gib"] < 24 else "stock",
            "id": row["id"],
            "reason": reason,
            "snapshot": snapshot,
        }
    )


def preview(out, server):
    from pr25_audit import audit, receipts

    out = out.resolve()
    row = fixture(read(out / "session.json")["physical"])
    session, records = receipts(out, {row["id"]: row}, "quick")
    require(session["build"] == digest(server) and len(records) == 1, "wrong binary or case count")
    r = next(iter(records.values()))
    audit(out, session, row, r, server)
    p = read(out / r["path"] / "plan.json")
    data = redacted(session, row, r, p)
    write(out / "preview.json", data, replace=True)
    print("Review preview.json locally. It contains only the allowed fields.")


def local_check(server, model):
    print("Read-only local precheck. No GPU was opened.")
    for name, state in (
        ("Python >= 3.11", sys.version_info >= (3, 11)),
        ("Linux", sys.platform == "linux"),
        ("vulkaninfo", shutil.which("vulkaninfo")),
        ("test server", server.is_file() and os.access(server, os.X_OK)),
        ("first GGUF shard", model and model.is_file()),
    ):
        print(f"  {name:<20} {'found' if state else 'missing'}")


def run(a):
    from pr25_campaign import attempt, current, session
    from pr25_guard import Guard, signals

    row = fixture(a.physical)
    require(a.mode == "quick" and a.allow_gpu and a.index >= 0, "native quick check needs explicit consent")
    require(not a.out.exists(), "use a new folder for the private check")
    require(a.model.is_file() and a.server.is_file() and a.lock.is_file(), "missing model, server or lock")
    signals()
    a.no_dedupe = True
    a.pageable_ple = False
    a.simulate_gpu = False
    with Guard(
        out=a.out,
        lock=a.lock,
        device=a.drm,
        index=a.index,
        enabled=a.allow_gpu,
        server=a.server,
        model=a.model,
        physical=a.physical,
    ) as g:
        name = session(g, a)
        totals, done = current(g, name)
        attempt(g, a, name, row, totals, done)
        g.preflight()
    preview(a.out, a.server)


def replay(src, out):
    require(src.is_file() and not src.is_symlink() and src.stat().st_size <= 8192, "unexpected preview")
    with src.open("rb") as f:
        raw = f.read(8193)
    require(len(raw) <= 8192, "oversized preview")
    data = checked(strict(raw.decode("utf-8")))
    target = private(out)
    write(target / "snapshot-v1.json", data["snapshot"])
    print("Stored a local v1 snapshot for offline planning. Hardware coverage is unchanged.")


def main():
    os.umask(0o077)
    if sys.argv[1:2] == ["matrix"]:
        from pr25_campaign import main as launch

        if not {"--help", "-h"}.intersection(sys.argv) and not {"--physical", "--mode", "--phase"} <= set(
            sys.argv
        ):
            raise SystemExit("matrix requires --physical, --mode and --phase")
        del sys.argv[1]
        return launch()
    p = argparse.ArgumentParser(
        description=__doc__,
        epilog="For a separate matrix use matrix --physical DEVICE --mode MODE --phase PHASE and all GPU guard options. No automatic escalation.",
    )
    commands = p.add_subparsers(dest="action")
    pre = commands.add_parser("check", help="local requirements only")
    pre.add_argument("--server", type=Path, default=DEFAULT)
    pre.add_argument("--model", type=Path, default=os.environ.get("AMD_ENGINE_MODEL"))
    short = commands.add_parser("short", help="one explicit native 16K Q8 unload and reload")
    short.add_argument("--mode", required=True, choices=["quick"])
    short.add_argument("--physical", choices=NAMES, required=True)
    short.add_argument("--allow-gpu", action="store_true", required=True)
    short.add_argument("--index", type=int, required=True)
    short.add_argument("--drm", type=Path, required=True)
    short.add_argument("--model", type=Path, required=True)
    short.add_argument("--server", type=Path, required=True)
    short.add_argument("--lock", type=Path, required=True)
    short.add_argument("--out", type=Path, required=True)
    clean = commands.add_parser("preview", help="recheck one short result and write a local preview")
    clean.add_argument("--server", type=Path, required=True)
    clean.add_argument("--out", type=Path, required=True)
    load = commands.add_parser("import", help="validate a reviewed preview as an offline snapshot")
    load.add_argument("--file", type=Path, required=True)
    load.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.action is None:
        p.print_help()
        local_check(DEFAULT, Path(os.environ["AMD_ENGINE_MODEL"]) if os.getenv("AMD_ENGINE_MODEL") else None)
    elif a.action == "check":
        local_check(a.server, a.model)
    elif a.action == "short":
        run(a)
    elif a.action == "preview":
        preview(a.out, a.server)
    elif a.action == "import":
        replay(a.file, a.out)


if __name__ == "__main__":
    main()
