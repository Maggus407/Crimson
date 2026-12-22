"""Cross-check measured decoder, preflight and reload. Build typed reference inputs."""

import hardware
from pr25_budget import check
from pr25_http import PARAMS
from pr25_io import digest
from pr25_profiles import (
    GIB,
    MIB,
    VERSION,
    environment,
    physical,
    require,
    verify_generic,
)


def take(values, names):
    return {n: values[n] for n in names.split()}


def loaded(row, meta, plan, *, profile=True, pressure=None):
    e = meta["engine"]
    a = e["placement"]
    resources = e["resources"]
    d = resources["disk_cache"]
    require(
        (e["ngram"]["primary_sha256"], e["ngram"]["file_sha256"]) == hardware.SHARDS, "unknown model or PLE"
    )
    kind = row["kind"]
    sim = kind == "sim"
    require(physical(row) and e["offline"] and e["seqs"] == 1, "wrong serving policy")
    require(
        d["active"] and d["schema"] == 3 and resources["hardware"] == plan["snapshot"]["name"],
        "unverified disk compatibility",
    )
    require(
        d["target_profile"] == environment(row).get("CRIMSON_VALIDATION_PROFILE", ""), "unexpected emulation"
    )
    if sim and profile:
        verify_generic(d)
    require(
        a["fits"] and check(a, cap=row["cap_mib"] * MIB if sim else pressure, generic=sim and profile),
        "loaded plan not admitted",
    )
    for k in ("ctx", "hot", "kv", "batch", "chunk", "xtx_prefill"):
        require(d[k] == a[k] == plan[k], f"effective {k} changed")
    for k in ("layers", "weights", "seqs", "spec", "automatic", "expert_cache_bytes"):
        require(a[k] == plan[k], f"physical {k} changed")
    require(
        a["buffers"]["host_kv"] == e["resident_host_kv_bytes"]
        and d["cache_target"] == a["buffers"]["cache_target"],
        "wrong cache allocation",
    )
    pools = resources["pools"]
    for k, v in a["weights"].items():
        actual = pools.get(k, {}).get("weights", 0)
        require(actual == v, f"physical {k} weights {actual} != {v}")
    require(bool(d["host_weights_bytes"]) == bool(a["layers"]), "missing offloaded weights")
    by_layer = d["host_layer_bytes"]
    require(
        sorted(map(int, by_layer)) == sorted(a["layers"])
        and sum(by_layer.values()) == d["host_weights_bytes"],
        "actual spill layers differ",
    )
    return {
        "adapter": resources["hardware"],
        "driver": resources["driver"],
        "decoder": {k: v for k, v in d.items() if k != "bind_ms"},
        "weight_bytes": a["weights"],
        "layers": a["layers"],
        "disk": {k: v for k, v in a["disk_cache"].items() if k != "available"},
        "limits": take(
            a["buffers"],
            "park_target cache_target park_limit host_cache_limit "
            "host_kv checkpoints device_keep system_keep ple_mapping",
        ),
        "policy": take(
            e,
            "spec_depth suffix margins call_margins shortlist park mtp_active "
            "prefill_format prefill_dense_correction prefill_expert_correction",
        ),
    }


def reference(row, server, layout, initial, turn, quota):
    d = layout["decoder"]
    check_dispatch(d, initial)
    spec = {"deterministic": True, "independent": True, "loaded": True}
    # This binary embeds the SPIR-V modules. The actual adapter digest covers
    # device/driver UUIDs and the Vulkan implementation, not the ordinal.
    build = digest(server)
    spec["software"] = {
        "build": build,
        "features": [
            "disk-validation",
            "blocking-wait",
            "pageable-ple-v1" if layout["limits"]["ple_mapping"] == GIB else "full-ple",
        ],
        "model": list(hardware.SHARDS),
        "shaders": build,
    }
    spec["physical"] = {
        "adapter": initial.meta["adapter_sha256"],
        "driver": layout["driver"],
        "mode": row["kind"],
        "target": row["device"],
        "profile_version": VERSION,
        "kernels": take(d, "expert_replica window_prefill xtx_prefill prefill verify_cols"),
    }
    l = take(d, "ctx hot kv slots chunk batch prefill")
    l.update(
        layers=layout["layers"],
        weights=layout["weight_bytes"],
        precision=d["prefill"],
        mtp=d["mtp_depth"],
        verify=d["verify_cols"],
        bridge=layout["policy"]["suffix"],
        policy=layout["policy"],
        limits=dict(
            layout["limits"],
            cap_mib=row.get("cap_mib"),
            reserve_mib=row.get("reserve_mib"),
            arm=row.get("calibration", "base"),
        ),
        staging=layout["disk"]["staging"],
        quota=quota * GIB,
        checkpoint=d["checkpoint_capacity"],
        disk=layout["disk"],
        decoder=d,
    )
    spec["layout"] = l
    spec["input"] = {
        "rendered": turn,
        "images": [],
        "history": [initial.prompt, initial.tokens],
        "append": turn[len(initial.prompt) :],
        "seed": PARAMS["seed"],
        "sampling": PARAMS,
        "stops": [],
        "length": PARAMS["max_tokens"],
        "criterion": "f32bits+ids",
    }
    return spec


def check_dispatch(d, initial):
    observed = initial.meta["conv_dispatches"]
    expected = "xtx" if d["xtx_prefill"] else "generic"
    require(
        observed[expected] > 0 and observed[expected] == sum(observed.values()),
        "unexpected prefill dispatch path",
    )
    require(initial.meta["verify"] == d["verify_cols"], "actual verification width changed")
