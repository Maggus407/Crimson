"""PR25 validation. A mode and an explicit action are always required."""

import argparse
import os
import sys
from pathlib import Path

from pr25_offline import execute, manifest


def main():
    os.umask(0o077)
    if sys.argv[1:2] == ["run"]:
        from pr25_campaign import main as launch

        del sys.argv[1]
        return launch()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "manifest",
            "offline",
            "schedule",
            "register",
            "limits",
            "endings",
            "pr-sizes",
            "park-control",
            "ram-f16",
            "thresholds",
            "edges",
            "run",
            "attach",
            "review",
        ),
    )
    parser.add_argument("--proof", type=Path)
    parser.add_argument("--bin-dir", type=Path)
    parser.add_argument("--pageable-ple", action="store_true")
    parser.add_argument("--kind", choices=("abc", "controls", "edges", "cpu", "health"))
    for binary in ("base", "upstream", "engine"):
        parser.add_argument("--" + binary, type=Path)
    parser.add_argument("--snapshot", type=Path, help="Raw snapshot or captured plan for offline edges")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--live", action="append", type=Path, default=[])
    parser.add_argument("--mode", choices=("quick", "standard", "nightly", "exhaustive"), required=True)
    parser.add_argument("--no-dedupe", action="store_true")
    parser.add_argument(
        "--planner", type=Path, help="Offline planner. Pass explicitly for measured heap replay during review"
    )
    parser.add_argument("--server", type=Path, default=Path("target/release/crimson-server"))
    a = parser.parse_args()
    planner = (a.planner or Path("target/release/examples/pr25_plan")).resolve()
    if a.action == "manifest":
        print(manifest(a.out, a.mode, a.no_dedupe))
    elif a.action == "offline":
        print(execute(a.out, a.mode, planner, a.server.resolve(), no_dedupe=a.no_dedupe))
    elif a.action == "schedule":
        from pr25_schedule import generate

        primary = generate(a.out, a.mode)
        print(primary)
        if a.snapshot:
            from pr25_replay import replay

            print(replay(a.out, a.mode, planner, a.snapshot, a.pageable_ple))
    elif a.action == "register":
        from pr25_obligations import register

        print(register(a.out, a.mode, a.bin_dir, a.server.resolve(), a.pageable_ple))
        from pr25_workflow import register as register_workflows

        register_workflows(a.out, a.mode)
        register_workflows(a.out, a.mode, limits=True)
        from pr25_faults import register as register_faults

        register_faults(a.out, a.pageable_ple, endings=True)
    elif a.action == "endings":
        from pr25_faults import register as register_faults
        from pr25_io import read

        if a.mode != "nightly" or read(a.out / "run.json")["mode"] != a.mode:
            parser.error("endings require a Nightly manifest")
        register_faults(a.out, read(a.out / "controls.json")["paged"], endings=True)
    elif a.action == "limits":
        from pr25_io import read
        from pr25_workflow import register as register_workflows

        if a.mode != "nightly" or read(a.out / "run.json")["mode"] != a.mode:
            parser.error("limits require a Nightly manifest")
        register_workflows(a.out, a.mode, limits=True)
    elif a.action in ("pr-sizes", "park-control", "ram-f16"):
        from pr25_cases import SIM_HOST
        from pr25_io import read
        from pr25_phases import matrix, register

        if a.mode != "nightly" or read(a.out / "run.json")["mode"] != a.mode:
            parser.error("these additional controls require a Nightly manifest")
        rows = matrix(a.mode, SIM_HOST, a.action)
        register(a.out, rows)
        print({"registered": len(rows)})
    elif a.action == "thresholds":
        from pr25_io import read
        from pr25_thresholds import register

        if a.mode != "nightly" or read(a.out / "run.json")["mode"] != a.mode:
            parser.error("thresholds require a Nightly manifest and a completed capacity phase")
        print({"registered": len(register(a.out, a.out / "live"))})
    elif a.action == "edges":
        from pr25_edges import edges
        from pr25_io import read

        s = read(a.snapshot) if a.snapshot else {}
        print(edges(a.out, a.mode, planner, a.server.resolve(), s.get("snapshot", s) or None))
    elif a.action == "attach":
        from pr25_supplement import attach

        if not (a.kind and a.proof):
            parser.error("attach requires --kind and --proof")
        print(
            attach(
                a.out,
                a.mode,
                a.server.resolve(),
                a.kind,
                a.proof,
                A=a.base,
                B=a.upstream,
                engine=a.engine,
                planner=a.planner if a.kind == "edges" else None,
            )
        )
    elif a.action == "review":
        from pr25_review import review

        print(review(a.out, a.mode, a.server.resolve(), a.live, planner=planner if a.planner else None))


if __name__ == "__main__":
    main()
