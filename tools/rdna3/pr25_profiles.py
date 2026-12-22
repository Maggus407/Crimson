"""PR25-v3. The simulation changes policy and budgets, never hardware identity."""

from pr25_cases import DEVICES, LIFE, PAIRS, RESERVE_MIB, SIM_HOST

MIB = 1 << 20
GIB = 1 << 30
VERSION = 3
NAMES = dict(
    zip(
        dict(DEVICES),
        (
            "RX 7900 XTX",
            "RX 7900 XT",
            "RX 7900 GRE",
            "RX 7800 XT",
            "RX 7700",
            "RX 7700 XT",
            "RX 7600 XT",
            "RX 7600",
            "PRO W7900",
            "PRO W7900 Dual Slot",
            "PRO W7800",
            "PRO W7800 48GB",
            "PRO W7700",
            "PRO W7600",
            "PRO W7500",
        ),
        strict=True,
    )
)
# See https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html .
# Unknown means no capability claim, even when a conservative simulation runs.
FAMILY = dict(zip(NAMES, (0, 0, 0, 1, 1, 1, 2, 2, 0, 0, 0, 0, 1, None, None), strict=True))
PROFILES = {
    d: {
        "profile_version": VERSION,
        "target_profile": d,
        "nominal_mib": gib * 1024,
        "name": "AMD Radeon " + NAMES[d],
        "family": None if FAMILY[d] is None else f"gfx110{FAMILY[d]}",
        "path": "native" if d == SIM_HOST else "conservative",
        "allowed_kernels": ["generic", "xtx"] if d == SIM_HOST else ["generic"],
        "prefill": "f16",
        "chunk": "auto" if d == SIM_HOST else 1024,
        "batch": "auto" if d == SIM_HOST else 1024,
        "mtp": 2,
        "verify": "auto" if d == SIM_HOST else 4,
        "ring": "auto",
        "placement": "stock" if d == SIM_HOST else "auto",
    }
    for d, gib in DEVICES
}
GENERIC = {"PF_MAX_TOK": "1024", "PF_BATCH_TOK": "0", "PF_XTX_PREFILL": "0", "CRIMSON_W12": "0"}
MANUAL = {20: 12, 16: 22, 12: 32, 8: 40}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def profile(d, supplied=None):
    require(d in PROFILES, "unknown profile")
    p = PROFILES[d]
    require(supplied is None or supplied == p, "unknown profile revision or family")
    return p.copy()


def physical(row):
    d = row["device"]
    p = profile(d)
    require(row["nominal_gib"] * 1024 == p["nominal_mib"], "nominal budget mismatch")
    require((row["ctx"], row["kv"]) in PAIRS and row["seqs"] == 1, "unsupported geometry")
    kind = row["kind"]
    require(kind in ("gpu", "sim", "plan"), "unknown case kind")
    if kind == "sim":
        require(row["host_gpu"] == SIM_HOST and row["nominal_gib"] < 24, "invalid simulator host")
        r = row["reserve_mib"]
        require(r in RESERVE_MIB and row["cap_mib"] == p["nominal_mib"] - r > 0, "invalid cap")
        require(row["spec"] == "2" and row["placement"] == "auto", "invalid simulation policy")
        return SIM_HOST
    require("host_gpu" not in row, "unexpected host")
    return d if kind == "gpu" else None


def raw_snapshot(v):
    require(
        v.get("version") == 1 and isinstance(v.get("name"), str) and v["name"].strip(),
        "invalid snapshot or name",
    )
    keys = ("device", "bar", "host")

    def num(x, key, bits=64):
        n = x.get(key)
        require(type(n) is int and 0 <= n < 2**bits, f"invalid {key}")
        return n

    out = {"version": 1, "name": v["name"], "ram": num(v, "ram")}
    for k in keys:
        h = v.get(k)
        require(isinstance(h, dict), "missing raw heap")
        b = {key: num(h, key) for key in ("size", "budget", "usage")}
        require(0 < b["size"] and b["budget"] <= b["size"], "invalid heap budget")
        out[k] = dict(index=num(h, "index", 32), **b)
    d, b, h = (out[k] for k in keys)
    require(h["index"] not in (d["index"], b["index"]), "shared host")
    require(d["index"] != b["index"] or d == b, "inconsistent shared BAR")
    return out


def fixture(row, ram=None):
    """Fixed before admission. The simulated cap is separate from utilization."""
    physical(row)
    sim = row["kind"] == "sim"
    split = sim or row.get("bar") == "split"
    tight = row.get("pressure") == "tight"

    def heap(i, size, used=0):
        return {"index": i, "size": size, "budget": size, "usage": used}

    usage = (512 + 256 * PAIRS.index((row["ctx"], row["kv"]))) if tight else 64
    size = ((24 if sim else row["nominal_gib"]) * 1024 - (256 if split else 0)) * MIB
    device = heap(0, size, usage * MIB)
    return raw_snapshot(
        {
            "version": 1,
            "name": profile(row["device"])["name"],
            "ram": (ram or (24 if tight else 64)) * GIB,
            "device": device,
            "bar": heap(2, 256 * MIB, 4 * MIB) if split else device.copy(),
            "host": heap(1, (16 if tight else 32) * GIB, 128 * MIB),
        }
    )


def arguments(row, *, live=False):
    """Never pass a simulated target name to Vulkan."""
    real = physical(row)
    n = row["ctx"]
    a = ["--ctx", str(n), "--kv", row["kv"], "--seqs", "1"]
    if n > 262144:
        a += ["--experimental-context"]
    if n >= 786432 and live:
        a += ["--confirm-context", str(n)]
    spec = row.get("spec", "2")
    if spec != "default":
        a += ["--spec", spec]
    policy = row.get("placement", "stock" if row["nominal_gib"] >= 24 else "auto")
    require(policy in ("manual", "auto", "stock"), "unknown placement")
    if policy == "manual":
        a += ["--host-expert-layers", str(MANUAL.get(row["nominal_gib"], 1))]
    elif policy == "auto":
        a += ["--auto-host-experts"]
    if row["kind"] == "sim":
        a += ["--vram-cap-mib", str(row["cap_mib"])]
    if live:
        require(real is not None, "offline case cannot run live")
        a += ["--device", NAMES[real], "--offline", "--host", "127.0.0.1"]
    return a


def environment(row):
    if row["kind"] == "sim":
        physical(row)
        return dict(GENERIC, CRIMSON_VALIDATION_PROFILE=f"v{VERSION}/{row['device']}")
    return {}


def verify_generic(p):
    require(
        (p.get("chunk"), p.get("batch"), p.get("xtx_prefill")) == (1024, 1024, False),
        "conservative profile ineffective",
    )
    if "verify_cols" in p:
        require(
            p["verify_cols"] == 4 and p["mtp_depth"] == 2 and not p["expert_replica"],
            "unexpected XTX specialization",
        )


def check_catalog(rows):
    from collections import Counter

    require(len({r["id"] for r in rows}) == len(rows) == 17520, "bad inventory")
    require(
        Counter(r["kind"] for r in rows) == {"plan": 14400, "gpu": 720, "sim": 2400},
        "bad inventory partitions",
    )
    counts = Counter()
    for r in rows:
        physical(r)
        if r["kind"] == "sim":
            counts[r["device"], r["ctx"], r["kv"], r["event"], r["reserve_mib"]] += 1
    for d, gib in DEVICES:
        if gib < 24:
            for n, kv in PAIRS:
                for event in LIFE:
                    for m in RESERVE_MIB:
                        require(counts[d, n, kv, event, m] == 1, "incomplete simulation grid")
