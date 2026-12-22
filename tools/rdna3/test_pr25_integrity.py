"""Negative report fixtures for coverage, missing controls and prerequisite order."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pr25_cases import SIM_HOST, inventory
from pr25_integrity import prerequisite, released
from pr25_io import append, write
from pr25_offline import execute, manifest
from pr25_review import catalogue, coverage


class EvidenceIntegrity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_only_xtx_and_all_simulations_exactly_672_missing(self):
        table = {r["id"]: r for r in inventory()}
        proofs = {
            i: {"status": "PASS", "evidence": "SIM_XTX" if r["kind"] == "sim" else "GPU"}
            for i, r in table.items()
            if r["kind"] == "sim" or (r["kind"] == "gpu" and r["device"] == SIM_HOST)
        }
        self.assertEqual(len(proofs), 2400 + 48)
        _, mode, release = coverage(table, set(proofs), set(), proofs, {SIM_HOST})
        self.assertEqual(mode, {"PASS": 2448})
        self.assertEqual(release, {"BLOCKED_HW": 672, "PENDING_INDEPENDENT": 2448, "PENDING": 14400})

    def test_schedule_must_not_fabricate_an_unregistered_control(self):
        manifest(self.root, "nightly")
        write(self.root / "schedule.json", {"mode": "nightly", "schema": 3, "extra": []})
        table, _, extras = catalogue(self.root, "nightly")
        self.assertFalse(extras)
        self.assertNotIn("extra/cal/A4", table)

    def test_control_hits_never_inflate_inventory_or_native_counts(self):
        from pr25_review import partitions

        table = {r["id"]: r for r in inventory()}
        native = next(i for i in table if i.startswith("gpu/rx7900xtx/"))
        nominal = next(i for i, r in table.items() if r.get("reserve_mib") == 0)
        stress = next(i for i, r in table.items() if r.get("reserve_mib") == 1024)
        control = "extra/cal/20/r0/A2"
        independent = "extra/independent/short"
        table[control] = {"kind": "sim", "reserve_mib": 0}
        table[independent] = {"kind": "gpu"}
        hit = {"status": "PASS", "disk_hit": True, "evidence": "GPU"}
        latest = {
            control: dict(hit, evidence="SIM_XTX"),
            independent: hit,
            native: hit,
            nominal: dict(hit, status="FAIL", evidence="SIM_XTX"),
            stress: {"status": "EXPECTED_REJECT", "live_cold": True, "evidence": "SIM_XTX"},
        }
        counts, hits = partitions(table, {native, nominal}, {stress, control, independent}, latest)
        self.assertEqual(hits, {"gpu": 1, "extra": 2})
        self.assertEqual(
            {k: v["catalogue"] for k, v in counts.items()},
            {"plan": 14400, "gpu": 720, "sim_nominal": 480, "sim_pressure": 1920, "supplement": 2},
        )
        self.assertEqual(counts["sim_pressure"]["cold_after_refusal"], 1)
        self.assertEqual(counts["sim_pressure"]["additional"], 1)
        self.assertEqual(counts["sim_nominal"]["selected"], 1)
        self.assertEqual(counts["sim_nominal"]["disk_hits"], 0)
        latest[native] = dict(hit, evidence="SIM_XTX")
        with self.assertRaisesRegex(ValueError, "misclassified"):
            partitions(table, {native, nominal}, {stress, control, independent}, latest)

    def test_no_new_native_target_by_delta(self):
        manifest(self.root, "nightly")
        extra = next(v for v in inventory() if v["kind"] == "gpu" and v["device"] != SIM_HOST)
        append(self.root / "selection-delta.jsonl", extra)
        self.assertRaises(ValueError, catalogue, self.root, "nightly")

    def test_invalid_fallback_group_not_selected(self):
        manifest(self.root, "nightly")
        extra = next(
            v for v in inventory() if v["kind"] == "sim" and v["ctx"] == 131072 and v["reserve_mib"] == 4096
        )
        append(
            self.root / "selection-delta.jsonl", {"id": extra["id"], "reason": "new layout", "prior": None}
        )
        self.assertRaises(ValueError, catalogue, self.root, "nightly")

    def test_device_ladder_requires_same_physical_predecessor(self):
        row = {"id": "gpu/rx7900xtx/32768/q8/unload-reload", "ctx": 32768}
        i = "gpu/rx7900xtx/16384/q8/unload-reload"
        receipt = {"status": "PASS", "disk_hit": True, "run": "r", "physical": SIM_HOST}
        for earlier in (
            {},
            {i: dict(receipt, run="other")},
            {i: dict(receipt, disk_hit=False)},
            {i: dict(receipt, physical="rx7800xt")},
        ):
            self.assertRaises(ValueError, prerequisite, row, receipt, earlier)
        prerequisite(row, receipt, {i: receipt})
        unavailable = dict(receipt, status="BLOCKED_HW", fits=True, disk_hit=False, blocked_by=i)
        prerequisite(row, unavailable, {})
        self.assertRaises(ValueError, prerequisite, row, unavailable, {i: receipt})

    def test_release_is_distinct_from_a_completed_case(self):
        path = self.root / "guard.jsonl"
        append(path, {"event": "acquired"})
        self.assertFalse(released(self.root))
        state = {"vram": 100, "gtt": 0, "oom": 0, "swap": 0, "busy": 0}
        append(path, {"event": "released", "sample": state})
        self.assertTrue(released(self.root))
        append(path, {"event": "acquired"})
        append(path, {"event": "released", "sample": dict(state, busy=98)})
        self.assertRaises(ValueError, released, self.root)

    def test_interrupted_offline_work_is_never_published(self):
        manifest(self.root, "nightly")
        planner = self.root / "planner"
        server = self.root / "server"
        planner.write_bytes(b"fixture")
        server.write_bytes(b"build")

        def partial(path, *args):
            (path / "plan.partial").write_bytes(b"partial")
            raise InterruptedError

        with patch("pr25_offline.execute_pairs", side_effect=partial) as run:
            for attempt in range(2):
                self.assertRaises(InterruptedError, execute, self.root, "nightly", planner, server)
                self.assertFalse((self.root / "offline").exists())
                saved = list(self.root.glob("offline-attempts/*/plan.partial"))
                self.assertEqual(len(saved), attempt + 1)
            planner.write_bytes(b"new")
            self.assertRaises(ValueError, execute, self.root, "nightly", planner, server)
            self.assertEqual(run.call_count, 2)


if __name__ == "__main__":
    unittest.main()
