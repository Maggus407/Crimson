"""Verify the comparison arms separately, recording even a failing historical reload."""

from pr25_audit import requests
from pr25_budget import check
from pr25_evidence import Probe, delta, parity
from pr25_io import read, stream
from pr25_profiles import require
from pr25_supplement import controls, safe


def comparison(root, hashes):
    controls(root)
    metrics = list(stream(root / "comparisons.jsonl"))
    first = None
    for name, row in zip(("A", "B", "C-off"), metrics, strict=True):
        arm = safe(root, name)
        i = "extra/compare/" + name
        require(
            row["id"] == i
            and row["sha256"] == hashes[name]
            and row["first_equal"]
            and row["turn_equal"]
            and row["prompt"] == 15360
            and row["output"] == 24,
            "invalid comparison",
        )
        p = read(arm / "preflight.json")
        require(
            check(p) and p["ctx"] == 16384 and p["kv"] == "q8" and "RX 7900 XTX" in p["snapshot"]["name"],
            "invalid comparison geometry",
        )
        require(name == "B" or "disk_cache" not in p, "disk enabled on a disabled control")
        steps = requests(arm)
        probes = [Probe.load(steps[k][0]) for k in ("A", "T-live")]
        require(
            probes[0].meta["prompt"] == 15360
            and probes[0].meta["reused"] == 0
            and probes[1].meta["reused"] == row["cache_n"] > 0,
            "invalid initial state",
        )
        if first is None:
            first = probes
        require(all(parity(a, b) for a, b in zip(probes, first, strict=True)), "comparison differs")
        result = {"id": i, "evidence": "HTTP", "build": hashes[name], "reason": "exact initial and turn bits"}
        if name == "B":
            disk = Probe.load(steps["T-after-unload"][0])
            require(
                row["files"] == 1
                and row["export_bytes"] > 0
                and disk.meta["reused"] == row["reload_cache_n"] > 0
                and disk.meta["reused"] == probes[1].meta["reused"]
                and disk.prompt == probes[1].prompt
                and row["after_unload"] == delta(probes[1], disk)
                and steps["T-after-unload"][1]["timings"]["cache_n"] == disk.meta["reused"]
                and parity(Probe.load(steps["A-before-unload"][0]), first[0]),
                "unverified B reload",
            )
            count = disk.meta["reused"]
            text = (steps["T-after-unload"][0].parent / "server.log").read_text()
            require(
                f"disk cache: read {count} tokens ({count} usable, 0 were in memory)" in text,
                "B reload has no read receipt",
            )
            result.update(after_unload=row["after_unload"], reused=count, export_bytes=row["export_bytes"])
            if not parity(disk, first[1]):
                result.update(status="FAIL", reason="original B reload divergence")
        yield result
