"""Select distinct math paths and close the per-profile predecessor sets."""

from collections import defaultdict

from pr25_cases import CONTEXTS, LIFE, inventory, selected
from pr25_io import append, key, read, stream, write
from pr25_profiles import VERSION, require, verify_generic


def signature(p):
    # Same binary and physical XTX, F16 generic prefill with W4 verification.
    verify_generic(p)
    return key(
        dict(
            version=VERSION,
            kernel="generic",
            prefill="f16",
            verify=4,
            **{
                n: p[n]
                for n in (
                    "ctx",
                    "kv",
                    "hot",
                    "seqs",
                    "layers",
                    "weights",
                    "chunk",
                    "batch",
                    "xtx_prefill",
                    "spec",
                    "expert_cache_bytes",
                )
            },
        )
    )


def prior(row):
    pos = CONTEXTS.index(row["ctx"])
    if pos == 0:
        return None
    return row.get("primary", row["id"]).replace(f"/{row['ctx']}/", f"/{CONTEXTS[pos - 1]}/")


def sort_key(row):
    return (
        row["ctx"],
        row["kv"] != "q8",
        row.get("reserve_mib", 0),
        row["device"],
        LIFE.index(row["event"]),
        row["id"],
    )


def expand(rows, plans, mode, retained=()):
    """The reported grouping is a prediction, never a successful GPU test."""
    sim = {v["id"]: v for v in rows if v["kind"] == "sim"}
    wanted = {i for i, v in sim.items() if selected(v, mode)}
    expected = set(sim) if mode in ("nightly", "exhaustive") else wanted
    require(set(retained) <= expected, "unknown retained simulation")
    wanted.update(retained)
    groups = defaultdict(list)
    seen = set()
    for rec in plans:
        i = rec["id"]
        require(i in expected and i not in seen, "unexpected or duplicate simulation plan")
        seen.add(i)
        row = sim[i]
        p = rec["on"]
        require((p["ctx"], p["kv"]) == (row["ctx"], row["kv"]), "simulation plan mismatch")
        if p["fits"] and row["event"] == LIFE[0]:
            groups[signature(p)].append(i)
    require(expected == seen, "missing simulation plans")
    additions = {}
    if mode == "nightly":
        # Only the lexicographically first suitable ID per unrepresented class.
        for sig, ids in sorted(groups.items()):
            if not wanted.intersection(ids):
                additions[min(ids)] = {"reason": "new layout", "signature": sig}
        for i in sorted(wanted.union(additions)):
            parent = prior(sim[i])
            while parent and parent not in wanted:
                require(parent in sim, "missing predecessor")
                additions.setdefault(parent, {"reason": "required predecessor", "child": i})
                parent = prior(sim[parent])
    return {
        "schema": 3,
        "mode": mode,
        "groups": {k: sorted(v) for k, v in sorted(groups.items())},
        "extra": [
            dict(id=i, prior=prior(sim[i]), **additions[i])
            for i in sorted(additions, key=lambda i: sort_key(sim[i]))
        ],
    }


def generate(out, mode):
    from pr25_offline import resume

    run = read(out / "run.json")
    resume(out, mode, not run["dedupe"])
    rows = list(stream(out / "expected.jsonl"))
    path = out / "offline/sim.jsonl"
    plans = stream(path) if path.exists() else ()
    cfg = expand(rows, plans, mode)
    path = out / "schedule.json"
    if path.exists():
        require(read(path) == cfg, "simulation grouping changed")
    else:
        write(path, cfg)
    old = {r["id"]: r for r in stream(out / "selection-delta.jsonl")}
    for row in cfg["extra"]:
        if row["id"] in old:
            require(old[row["id"]] == row, "conflicting case registration")
        else:
            append(out / "selection-delta.jsonl", row)
    return {"mode": mode, "new": len(cfg["extra"]), "groups": len(cfg["groups"])}


def simulation(mode, path, short=False):
    sim = {r["id"]: r for r in inventory() if r["kind"] == "sim"}
    chosen = {i for i, r in sim.items() if selected(r, mode)}
    if mode == "nightly" and not short:
        require(path is not None, "nightly requires the offline grouping")
        cfg = read(path)
        require(cfg["schema"] == 3 and cfg["mode"] == mode, "schedule mismatch")
        for r in cfg["extra"]:
            require(
                r["id"] in sim and r["id"] not in chosen and r["prior"] == prior(sim[r["id"]]),
                "invalid addition",
            )
            chosen.add(r["id"])
    jobs = []
    for i in chosen:
        r = sim[i]
        if not short or r["ctx"] == 16384 and r["kv"] == "q8":
            require(prior(r) is None or prior(r) in chosen, "missing precursor")
            jobs.append(r)
    return sorted(jobs, key=sort_key)


def native(mode, device):
    result = []
    for row in inventory():
        if row["kind"] != "gpu" or row["device"] != device or not selected(row, mode):
            continue
        result.append(row)
    return sorted(result, key=sort_key)
