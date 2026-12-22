"""Offline PR25 runner tests. They never open a Vulkan device or invoke a server."""

import copy
import struct
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from pr25_budget import SLOT, disk_layout, free
from pr25_cases import inventory, selected
from pr25_evidence import VOCAB, Probe, delta, parity
from pr25_io import canonical, encode, private
from pr25_offline import choose
from pr25_profiles import (
    GENERIC,
    GIB,
    MIB,
    check_catalog,
    environment,
    fixture,
    physical,
    profile,
    raw_snapshot,
    verify_generic,
)
from pr25_refs import GROUPS, References, proof_key

ROWS = list(inventory())


class Selection(unittest.TestCase):
    def test_inventory(self):
        check_catalog(ROWS)
        for mode, counts in [
            ("quick", (60, 1, 0)),
            ("standard", (14400, 15, 10)),
            ("nightly", (14400, 48, 96)),
            ("exhaustive", (14400, 720, 2400)),
        ]:
            found = Counter(r["kind"] for r in ROWS if selected(r, mode))
            self.assertEqual(tuple(found[k] for k in ("plan", "gpu", "sim")), counts)
            self.assertEqual(choose(mode), mode in ("nightly", "standard"))
            self.assertFalse(choose(mode, True))
        self.assertRaises(ValueError, choose, None)

    def test_profiles(self):
        sim = ROWS[-1]
        self.assertEqual(physical(sim), "rx7900xtx")
        for field, v in [
            ("host_gpu", "rx7900xt"),
            ("device", "unknown"),
            ("kind", "fake"),
            ("nominal_gib", 32),
            ("reserve_mib", 1),
            ("cap_mib", 0),
        ]:
            self.assertRaises(ValueError, physical, dict(sim, **{field: v}))
        p = profile("w7600")
        self.assertRaises(ValueError, profile, "w7600", dict(p, family="gfx1201"))
        self.assertRaises(ValueError, verify_generic, {"chunk": 2048, "batch": 8192, "xtx_prefill": True})
        for d in ("rx7900gre", "rx7800xt", "rx7600xt"):
            v = environment(next(r for r in ROWS if r["device"] == d and r["kind"] == "sim"))
            self.assertTrue(GENERIC.items() <= v.items())
            self.assertIn(d, v["CRIMSON_VALIDATION_PROFILE"])
        self.assertEqual(environment(next(r for r in ROWS if r["kind"] == "gpu")), {})

    def test_raw_and_cap(self):
        s = fixture(ROWS[0])
        self.assertEqual(raw_snapshot(s), s)
        self.assertRaises(ValueError, raw_snapshot, dict(s, version=2))
        self.assertRaises(ValueError, raw_snapshot, dict(s, bar=dict(s["bar"], usage=0)))
        self.assertRaises(ValueError, raw_snapshot, dict(s, host={"size": 42}))
        self.assertRaises(ValueError, raw_snapshot, dict(s, ram=1 << 65))
        h = {"size": 24 * GIB, "budget": 22 * GIB, "usage": GIB}
        self.assertEqual(free(h, 16 * GIB), 13 * GIB)
        self.assertRaises(ValueError, free, h, 0)
        self.assertEqual(disk_layout(80 * MIB), (1, 16 * MIB, SLOT + 16 * MIB))
        for k in range(1, 7):
            for m in (4, 8, 16, 32, 64):
                n = k * SLOT + m * MIB
                self.assertEqual(disk_layout(n), (k, m * MIB, n))
                self.assertLess(disk_layout(n - 1)[2], n)
                self.assertEqual(disk_layout(n + 1)[2], n)


def spec():
    s = {g: {name: "explicit" for name in fields} for g, fields in GROUPS.items()}
    s.update(deterministic=True, loaded=True, independent=True)
    s["input"].update(rendered=struct.pack("<I", 42), criterion="f32bits+ids")
    return s


def fake(path, bits=0):
    meta = {"version": 3, "cancelled": False, "logits": VOCAB, "prompt": 1, "output": 1, "reused": 0}
    meta.update(adapter_sha256="fixture", rounds=[], eog=False, verify=4)
    data = encode(meta).encode()
    path.write_bytes(
        b"PR25EV03"
        + struct.pack("<I", len(data))
        + data
        + struct.pack("<III", 42, 7, bits)
        + bytes((VOCAB - 1) * 4)
    )
    return Probe.load(path)


class Dedup(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.base = Path(t.name)

    def trial(self, case, arm="live", payload=None, *, bits=0, commit=True, enabled=True, run="r"):
        folder = private(self.base / "cases" / case)
        cache = References(self.base, run, enabled)
        obs, row = cache.measure(
            case,
            folder,
            arm,
            spec() if payload is None else payload,
            lambda: fake(folder / "current.probe", bits),
        )
        if commit:
            cache.commit(
                {
                    "id": case,
                    "run": run,
                    "status": "PASS",
                    "stable": True,
                    "disk_hit": True,
                    "arms": {arm: row},
                },
                folder,
            )
        return obs, row

    def test_every_field_bound_and_explicit_types(self):
        p = spec()
        first = proof_key("r", "live", p)
        self.assertNotEqual(first, proof_key("r", "cold", p))
        self.assertNotEqual(first, proof_key("r2", "live", p))
        for group, names in GROUPS.items():
            for n in names:
                v = copy.deepcopy(p)
                v[group][n] = b"x" if n == "rendered" else "changed"
                if n != "criterion":
                    self.assertNotEqual(first, proof_key("r", "live", v), n)
                del v[group][n]
                self.assertRaises(KeyError, proof_key, "r", "live", v)
        self.assertEqual(canonical({"b": 1, "a": 2}), canonical({"a": 2, "b": 1}))
        self.assertEqual(len({canonical(x) for x in [False, 0, 0.0, "0", b"0", [0], {"n": 0}]}), 7)
        self.assertRaises(ValueError, canonical, float("nan"))

    def test_committed_original_then_control_then_reuse(self):
        self.trial("interrupted", commit=False)
        self.assertEqual(self.trial("a")[1]["reason"], "first_original")
        self.assertEqual(self.trial("b")[1]["reason"], "first_control")
        for c in ("c", "d"):
            row = self.trial(c)[1]
            self.assertEqual((row["source"], row["action"]), ("a", "REFERENCE_REUSED"))
        self.assertEqual(self.trial("e", enabled=False)[1]["action"], "EXECUTED")
        for arm in ("ram", "disk", "latency", "release", "reload", "fault", "capacity"):
            self.assertEqual(self.trial(arm, arm)[1]["action"], "EXECUTED")
        self.assertEqual(self.trial("f", run="new")[1]["action"], "EXECUTED")
        q = spec()
        q["layout"]["layers"] = [1]
        self.assertEqual(self.trial("g", payload=q)[1]["action"], "EXECUTED")
        q["input"].pop("stops")
        self.assertEqual(self.trial("h", payload=q)[1]["reason"], "unverifiable")

    def test_corruption_and_mismatch(self):
        a, _ = self.trial("a")
        b, proof = self.trial("b", bits=1)
        self.assertEqual(proof["reason"], "control_divergence")
        self.assertFalse(parity(a, b))
        self.assertEqual(delta(a, b)["first_logit"], 0)
        self.assertTrue((a.path.parent / "invalid.json").exists())
        self.assertEqual(self.trial("c")[1]["reason"], "locked")
        a, _ = self.trial("d", "cold")
        self.trial("e", "cold")
        self.trial("f", "cold")
        a.path.write_bytes(b"short")
        self.assertEqual(self.trial("g", "cold")[1]["reason"], "invalid_source")
        self.assertTrue((self.base / "cases" / "f" / "invalid.json").exists())

    def test_no_chain(self):
        _, row = self.trial("origin")
        self.trial("control")
        _, alias = self.trial("alias")
        index = self.base / "refs" / (row["key"] + ".json")
        index.write_text(encode(alias))
        self.assertEqual(self.trial("after")[1]["reason"], "invalid_source")

    def test_bad_control_record_invalidates_dependants(self):
        _, row = self.trial("origin")
        self.trial("control")
        self.trial("alias")
        checked = self.base / "refs" / (row["key"] + ".checked")
        checked.write_text("[]")
        self.assertEqual(self.trial("later")[1]["reason"], "invalid_source")
        self.assertTrue((self.base / "cases/alias/invalid.json").exists())

    def test_old_control_digest_does_not_create_new_reference(self):
        _, row = self.trial("origin")
        self.trial("control")
        self.trial("alias")
        checked = self.base / "refs" / (row["key"] + ".checked")
        checked.write_text(encode({"source_sha": "different"}))
        self.assertEqual(self.trial("later")[1]["reason"], "invalid_source")
        self.assertEqual(self.trial("repeat")[1]["reason"], "locked")

    def test_disagreement_after_reuse_retires_group(self):
        self.trial("origin")
        self.trial("control")
        self.trial("earlier")
        cache = References(self.base, "r", True)
        folder = private(self.base / "cases/later")
        _, arm = cache.measure("later", folder, "live", spec(), lambda: self.fail("unexpected recompute"))
        self.assertEqual(arm["action"], "REFERENCE_REUSED")
        cache.dispute("later", "disk/live divergence")
        for case in ("origin", "control", "earlier"):
            self.assertTrue((self.base / "cases" / case / "invalid.json").exists())
        self.assertEqual(self.trial("repeat")[1]["reason"], "locked")


if __name__ == "__main__":
    unittest.main()
