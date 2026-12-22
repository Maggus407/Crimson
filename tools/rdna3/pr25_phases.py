"""Named phases, with explicit controls and stable long-context prerequisites."""

from pr25_cases import LIFE, SIM_HOST, inventory
from pr25_io import append, stream
from pr25_profiles import require
from pr25_schedule import native, simulation, sort_key

PHASES = (
    "short",
    "baseline",
    "calibration",
    "sim-short",
    "native",
    "simulate",
    "capacity",
    "a3",
    "target",
    "pr-sizes",
    "park-control",
    "ram-f16",
    "r02",
    "verify-return",
    "return",
    "all",
)


def extra(row, name, reason, **changes):
    return dict(row, primary=row["id"], id="extra/" + name, reason=reason, independent=True, **changes)


def matrix(mode, device, phase, schedule=None):
    rows = native(mode, device)
    short = [r for r in rows if r["ctx"] == 16384 and r["kv"] == "q8"]
    if phase == "native":
        return rows
    if phase == "short":
        return short
    require(device == SIM_HOST or phase == "all", "this phase requires a physical XTX")
    if phase == "sim-short":
        return simulation(mode, schedule, short=True)
    if phase == "all" and (device != SIM_HOST or mode == "quick"):
        return rows
    if phase in ("simulate", "capacity"):
        sim = simulation(mode, schedule)
        return sim if phase == "simulate" else sorted(rows + sim, key=sort_key)
    if phase == "all" and mode != "nightly":
        first = short + simulation(mode, schedule, short=True)
        queued = {r["id"] for r in first}
        return first + [r for r in rows + simulation(mode, schedule) if r["id"] not in queued]
    require(mode == "nightly", "additional controls are registered in Nightly")
    base = short[0]
    stock = lambda name: extra(
        base,
        name,
        "native auto-solo and unmodified XTX controls",
        spec="default",
        calibration=name.split("/")[-1],
    )
    reps = {20: "rx7900xt", 16: "rx7800xt", 12: "rx7700xt", 8: "rx7600"}
    sim = {
        (r["device"], r["ctx"], r["reserve_mib"]): r
        for r in inventory()
        if r["kind"] == "sim" and r["event"] == LIFE[0] and r["kv"] == "q8"
    }
    if phase == "baseline":
        return [extra(base, "independent/short", "short deduplication A/B", crosscheck=base["id"])]
    if phase == "park-control":
        row = sim["rx7900xt", 16384, 1024]
        return [
            extra(
                row,
                "parking/r1024",
                "Independent positive shelf control next to a zero parking budget",
                crosscheck=row["id"],
                require_park=True,
            )
        ]
    if phase == "verify-return":
        return [stock("after/" + stage + "/A4") for stage in ("sim-short", "native", "simulate", "faults")]
    if phase == "return":
        return [
            stock("end/A4"),
            extra(base, "end/full-ple", "final unchanged memory policy", spec="default", full_ple=True),
        ]
    if phase == "calibration":
        out = [
            extra(base, "start/full-ple", "unchanged memory policy", spec="default", full_ple=True),
            stock("start/A0"),
        ]
        for size in (20, 16, 12, 8):
            for reserve in (0, 1024):
                row = sim[reps[size], 16384, reserve]
                for arm in ("A1", "A2", "A3"):
                    out.append(
                        extra(
                            row,
                            f"cal/{size}/r{reserve}/{arm}",
                            "R11 XTX cap, conservative kernels and process-local nominal RADV size",
                            calibration=arm,
                            diagnostic=bool(reserve),
                        )
                    )
        return [*out, stock("cal/A4")]
    if phase == "a3":
        # The nominal short A3 controls ran during calibration. Add every
        # required rung to find the longest actually admissible Q8 restore.
        result = []
        for n in (32768, 65536, 98304, 131072, 262144, 393216, 524288, 786432, 1048576):
            for size, dev in reps.items():
                prev = {32768: "cal/" + str(size) + "/r0/A3"}.get(n)
                if not prev:
                    from pr25_cases import CONTEXTS

                    prev = f"a3/{size}/{CONTEXTS[CONTEXTS.index(n) - 1]}"
                result.append(
                    extra(
                        sim[dev, n, 0],
                        f"a3/{size}/{n}",
                        "longest admitted RADV override",
                        calibration="A3",
                        dependency="extra/" + prev,
                    )
                )
        return [*result, stock("a3/A4")]
    if phase == "target":
        n = (524288, 1048576)
        return [
            extra(r, f"native/exact-{target}", "exact filled prompt", target=target, dependency=r["id"])
            for r in rows
            if r["event"] == LIFE[0] and r["ctx"] in n
            for target in [500000 if r["ctx"] == 524288 else 1000000]
        ]
    if phase == "ram-f16":
        row = next(r for r in rows if r["ctx"] == 65536 and r["kv"] == "f16" and r["event"] == LIFE[0])
        return [
            extra(
                row,
                "parking/f16-2GiB",
                "Repeat the 65536 F16 A/B/A comparison with enough shelf space",
                dependency=row["id"],
                require_park=True,
                shelf_gib=2,
            )
        ]
    if phase == "pr-sizes":
        row = next(r for r in rows if r["ctx"] == 262144 and r["kv"] == "q8" and r["event"] == LIFE[0])
        return [
            extra(
                row,
                f"native/pr-{target}",
                "Original PR prompt length with a fresh synthetic turn and stock weights",
                target=target,
                dependency=row["id"],
            )
            for target in (48251, 132353, 252703)
        ]
    if phase == "r02":
        row = next(r for r in rows if r["ctx"] == 262144 and r["kv"] == "q8")
        return [
            extra(
                row,
                f"R02/3GiB/{policy}/p{park}",
                "one checkpoint and 16 MiB staging",
                r02=True,
                park=park,
                placement=policy,
                dependency=row["id"],
            )
            for policy in ("stock", "manual")
            for park in (3, 0)
        ]
    require(phase == "all", "unknown phase")
    order = (
        "short",
        "baseline",
        "calibration",
        "sim-short",
        "native",
        "target",
        "r02",
        "simulate",
        "a3",
        "return",
    )
    jobs = {}
    for name in order:
        for row in matrix(mode, device, name, schedule):
            jobs.setdefault(row["id"], row)
        if name in ("sim-short", "native", "simulate"):
            control = stock("after/" + name + "/A4")
            jobs[control["id"]] = control
    return list(jobs.values())


def register(base, rows):
    """Record supplemental obligations before any measurement, including resume."""
    path = base / "selection-delta.jsonl"
    old = {x["id"]: x for x in stream(path)} if path.exists() else {}
    for row in rows:
        if not row["id"].startswith("extra/"):
            continue
        if row["id"] in old:
            require(old[row["id"]] == row, "changed control definition")
        else:
            append(path, row)
            old[row["id"]] = row
