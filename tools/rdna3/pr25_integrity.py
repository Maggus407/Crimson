"""Cross-cutting campaign checks. An audit can only consume existing registrations."""

from pr25_cases import SIM_HOST
from pr25_io import digest, read, stream
from pr25_profiles import MIB, require
from pr25_schedule import prior


def additions(out, mode, table, initial):
    extra = {}
    for entry in stream(out / "selection-delta.jsonl"):
        i = entry["id"]
        require(i not in initial and i not in extra, "duplicate supplemental ID")
        extra[i] = entry
        if i not in table:
            require(i.startswith(("extra/", "edge/", "fault/", "perf/")), "unknown namespace")
            table[i] = entry
        else:
            require(mode == "nightly" and table[i]["kind"] == "sim", "illegal selection expansion")
            require(entry["prior"] == prior(table[i]), "wrong predecessor")
    schedule = out / "schedule.json"
    if mode != "nightly":
        return set(extra)
    wanted = initial | set(extra)
    registered = {i: e for i, e in extra.items() if i.startswith("sim/")}
    require(not registered or schedule.is_file(), "missing simulation schedule")
    if not schedule.is_file():
        return set(extra)
    cfg = read(schedule)
    require(cfg["schema"] == 3 and cfg["mode"] == mode, "schedule mismatch")
    original = {r["id"]: r for r in cfg["extra"]}
    require(
        len(original) == len(cfg["extra"]) and all(registered.get(i) == v for i, v in original.items()),
        "lost registered simulation",
    )
    for i, entry in registered.items():
        parent = prior(table[i])
        require(parent is None or parent in wanted, "missing prerequisite")
        if i in original:
            groups = cfg["groups"]
        else:
            token = entry["replay"]
            require(len(token) == 64 and all(c in "0123456789abcdef" for c in token), "bad replay identity")
            groups = read(out / "replay" / token / "groups.json")
        if entry["reason"] == "new layout":
            require(i in groups.get(entry["signature"], ()), "layout not witnessed")
        else:
            child = entry["child"]
            require(
                entry["reason"] == "required predecessor"
                and child in wanted
                and table[child]["kind"] == "sim",
                "unregistered child",
            )
            ancestor = prior(table[child])
            while ancestor and ancestor != i:
                ancestor = prior(table[ancestor])
            require(ancestor == i, "unrelated predecessor")
    return set(extra)


def prerequisite(row, receipt, earlier):
    """Check execution order before allowing a positive device measurement."""
    parent = row.get("dependency", prior(row))
    if receipt["status"] == "BLOCKED_HW":
        require(
            parent
            and receipt["blocked_by"] == parent
            and earlier.get(parent, {}).get("status") != "PASS"
            and receipt["fits"]
            and not receipt["disk_hit"],
            "unjustified hardware block",
        )
    if parent and (receipt.get("disk_hit") or receipt.get("live_cold")):
        previous = earlier.get(parent, {})
        require(
            previous.get("status") == "PASS"
            and previous.get("disk_hit")
            and previous["run"] == receipt["run"]
            and previous["physical"] == receipt["physical"],
            "missing positive predecessor",
        )


def bound_offline(out, cfg, server, planner):
    path = out / "offline/inputs.json"
    if not path.is_file():
        require(not (out / "offline/summary.json").exists(), "missing offline identity")
        return
    inputs = read(path)
    expected = cfg["selection"]
    require(
        inputs["run"] == cfg
        and inputs["server"] == digest(server)
        and (planner is None or inputs["planner"] == digest(planner))
        and inputs["counts"]
        == {
            "plan": expected["plan"],
            "sim": 2400 if cfg["mode"] in ("nightly", "exhaustive") else expected.get("sim", 0),
        },
        "offline build or selection mismatch",
    )


def released(root):
    guard = root / "guard.jsonl"
    if not guard.is_file() or any((p / "SAFETY_STOP").exists() for p in (root, root.parent)):
        return False
    logs = list(stream(guard))
    if not logs or logs[-1]["event"] != "released":
        return False
    active = False
    for v in logs:
        if v["event"] == "acquired":
            require(not active, "overlapping leases")
            active = True
        elif v["event"] == "released":
            state = v["sample"]
            require(
                active
                and state["vram"] < 512 * MIB
                and state["gtt"] < 512 * MIB
                and state["busy"] < 10
                and not state["swap"]
                and not state["oom"],
                "unsafe hardware retirement",
            )
            active = False
        else:
            require(active and v["event"] == "process", "unleased process")
            require(v["watchdog"] == {}, "watchdog signalled during lease")
    return not active


def all_released(out, roots):
    """Include the separate HTTP, planner, and attached measurement leases in the gate."""
    if not roots or (out / "SAFETY_STOP").exists() or not all(released(p) for p in roots):
        return False
    supplemental = {
        out / name
        for name in ("faults", "thresholds", "workflows", "limits")
        if any((out / name / f).exists() for f in ("guard.jsonl", "results.jsonl", "SAFETY_STOP"))
    }
    if (out / "supplementary.jsonl").exists():
        from pr25_supplement import safe

        supplemental.update(
            safe(out, entry["path"])
            for entry in stream(out / "supplementary.jsonl")
            if entry["type"] in ("health", "abc", "controls")
        )
    if not supplemental:
        return True
    if not (out / "live/session.json").is_file():
        return False
    session = read(out / "live/session.json")
    for folder in sorted(supplemental):
        if not released(folder):
            return False
        require(
            all(
                v["name"] == session["device"] and v["pci"] == session["pci"]
                for v in stream(folder / "guard.jsonl")
                if v["event"] == "acquired"
            ),
            "supplement measured on a different device",
        )
    return True


def registered_diagnostics(out, table, active, mode):
    if mode != "nightly":
        return True
    from pr25_faults import controls as http
    from pr25_thresholds import capacities, obligations
    from pr25_workflow import obligations as workflows

    live = out / "live"
    if not (live / "capacity").is_dir():
        return False
    plans = list(capacities(live))
    expected = {i for i in active if i.startswith(("sim/", f"gpu/{SIM_HOST}/"))}
    require({r["id"] for r, _ in plans} <= expected, "unselected capacity diagnostic")
    if len(plans) != len(expected):
        return False
    if not (out / "controls.json").exists():
        return False
    controls = [
        *workflows(),
        *workflows(limits=True),
        *obligations(plans),
        *http(read(out / "controls.json")["paged"], endings=True),
    ]
    return all(r["id"] in active and table[r["id"]] == r for r in controls)
