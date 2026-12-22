"""Cross-check A → B → T for actual RAM reuse, runtime refusal or disabled parking."""

from pr25_profiles import GIB, require


def control_flags(row, flags):
    """Only the independent control gets a larger shelf. Never mutate the base invocation."""
    if "shelf_gib" not in row:
        return flags
    require(
        row["independent"]
        and row["require_park"]
        and row["shelf_gib"] == 2
        and row["primary"] == "gpu/rx7900xtx/65536/f16/unload-reload"
        and flags.count("--park-budget") == 1,
        "invalid shelf control",
    )
    i = flags.index("--park-budget") + 1
    require(flags[i] == "1", "unexpected original shelf limit")
    return [*flags[:i], str(row["shelf_gib"]), *flags[i + 1 :]]


def check_control(row, buffers):
    if "shelf_gib" in row:
        require(buffers["park_limit"] == row["shelf_gib"] * GIB, "wrong shelf limit")


def refusal(b, limit):
    events = [e for e in b.get("cache_events", []) if e["kind"] == "park"]
    require(len(events) == 1, "missing park refusal evidence")
    event = events[0]
    require(
        event["result"] == "refused"
        and event["tokens"] > 0
        and event["budget_bytes"] == limit
        and event["before_bytes"] == 0
        and event["reason"] in ("shelf_budget", "host_budget", "host_cache_budget")
        and (event["reason"] != "shelf_budget" or event["minimum_bytes"] > limit),
        "incorrect park refusal evidence",
    )


def parking(pre, layout, b, t, *, required=False):
    limit = layout["limits"]["park_target"]
    slots = layout["policy"]["park"]
    require(
        limit == layout["disk"]["park_target"] and (limit > 0) == (slots > 0), "inconsistent parking policy"
    )
    require(
        b["cache_n"] == 0 and not b["unparked"] and b["disk_cache"]["source"] == "cold",
        "B must start a separate conversation",
    )
    require(not required or t["unparked"], "missing required RAM restore")
    if t["unparked"]:
        require(
            slots > 0
            and b["parked"]
            and not b["park_refused"]
            and b["cache_memory"]["shelf_bytes"] > 0
            and t["cache_n"] > 0
            and t["disk_cache"]["source"] == "parked"
            and t["resume"] == "parked",
            "unpark accounting",
        )
    else:
        require(
            not b["parked"] and t["cache_n"] == 0 and t["disk_cache"]["source"] == "cold",
            "unexplained RAM miss",
        )
        if slots == 0:
            # When the planner allocates the last possible slot to active
            # checkpoints there is no shelf and no attempted park to refuse.
            require(
                pre["buffers"]["park_target"] == pre["disk_cache"]["park_target"] == limit == 0
                and all(
                    not x["parked"] and not x["park_refused"] and not x["cache_memory"]["shelf_bytes"]
                    for x in (b, t)
                ),
                "unproven zero parking budget",
            )
        else:
            require(b["park_refused"], "expected A in RAM")
            refusal(b, limit)
    return {
        "parked": b["parked"],
        "refused": b["park_refused"],
        "unparked": t["unparked"],
        "reused": t["cache_n"],
        "resume": t["resume"],
    }
