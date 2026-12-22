"""Resume, selection and evidence checks using synthetic local receipts only."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pr25_audit import receipts
from pr25_campaign import current, predecessor, session
from pr25_cases import LIFE, SIM_HOST, selected
from pr25_io import append, private, strict, write
from pr25_phases import matrix
from pr25_profiles import arguments
from pr25_review import coverage
from pr25_schedule import prior, simulation


class Proofs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.server = self.root / "candidate"
        self.server.write_bytes(b"fixture")
        self.ctx = SimpleNamespace(
            out=self.root,
            physical=SIM_HOST,
            server=self.server,
            name="0: AMD Radeon RX 7900 XTX (RADV NAVI31), 23.8 GiB",
            pci="0000:03:00.0",
        )
        self.params = SimpleNamespace(out=self.root, mode="nightly", pageable_ple=True, no_dedupe=False)
        self.run = session(self.ctx, self.params)
        self.case = matrix("nightly", SIM_HOST, "short")[0]
        self.identity = self.case["id"]
        self.table = {self.identity: self.case}
        self.dir = private(self.root / "cases" / "attempt")
        self.entry = {
            "mode": "nightly",
            "run": self.run,
            "physical": SIM_HOST,
            "script": "test",
            "attempt": 1,
            "profile_name": SIM_HOST,
            "path": "cases/attempt",
            "id": self.identity,
        }
        self.row = dict(self.entry, status="PASS", evidence="GPU")
        append(self.root / "guard.jsonl", {"name": self.ctx.name, "pci": self.ctx.pci, "event": "acquired"})
        write(self.dir / "attempt.json", dict(self.entry, case=self.case))
        write(self.dir / "result.json", self.row)

    def verify(self):
        return receipts(self.root, self.table, "nightly")

    def commit(self, row=None):
        append(self.root / "results.jsonl", row or self.row)

    def test_partial_or_failed_cannot_satisfy_resume(self):
        self.assertEqual(current(self.ctx, self.run)[1], {})
        self.commit()
        self.assertEqual(current(self.ctx, self.run)[1][self.identity], self.row)
        write(self.dir / "failure.json", dict(self.row, status="FAIL"))
        self.assertRaises(ValueError, self.verify)
        self.assertFalse(current(self.ctx, self.run)[1])

    def test_duplicates_and_other_mode(self):
        self.commit()
        self.assertIn((self.identity, 1), self.verify()[1])
        self.assertRaises(ValueError, receipts, self.root, self.table, "standard")
        self.assertRaises(ValueError, receipts, self.root, {}, "nightly")
        self.commit()
        self.assertRaises(ValueError, self.verify)
        self.assertRaises(ValueError, current, self.ctx, self.run)
        self.assertRaises(ValueError, strict, '{"id":"a","id":"a"}')

    def test_simulation_cannot_be_native(self):
        altered = dict(self.row, evidence="SIM_XTX")
        write(self.dir / "result.json", altered, replace=True)
        self.commit(altered)
        self.assertRaises(ValueError, self.verify)

    def test_incomplete_and_conflicting(self):
        self.commit(dict(self.row, status="EXPECTED_REJECT"))
        self.assertRaises(ValueError, self.verify)
        self.assertRaises(ValueError, current, self.ctx, self.run)
        _, mode, release = coverage(self.table, set(self.table), set(), {}, set())
        self.assertEqual(mode, {"BLOCKED_HW": 1})
        self.assertEqual(release, mode)
        _, mode, release = coverage(self.table, set(self.table), set(), {}, {SIM_HOST})
        self.assertEqual(mode, {"PENDING": 1})
        _, mode, release = coverage(self.table, set(), set(), {}, set())
        self.assertFalse(mode)
        self.assertEqual(release, {"BLOCKED_HW": 1})

    def test_no_resume_under_changed_inputs(self):
        self.assertEqual(self.run, session(self.ctx, self.params))
        with patch("pr25_http.PARAMS", {"seed": 33}):
            self.assertRaises(ValueError, session, self.ctx, self.params)
        self.params.no_dedupe = True
        self.assertRaises(ValueError, session, self.ctx, self.params)
        self.params.no_dedupe = False
        self.server.write_bytes(b"changed")
        self.assertRaises(ValueError, session, self.ctx, self.params)


class Phases(unittest.TestCase):
    def test_device_threshold_uses_budget_reduction_once(self):
        from pr25_profiles import MIB
        from pr25_thresholds import offsets

        d = {"size": 24 * 1024 * MIB, "budget": 24 * 1024 * MIB - 39 * MIB, "usage": MIB}
        for shift in (-1, 0, 1):
            p = {"snapshot": {"device": d}, "need": {"device": 20000 * MIB + shift}}
            probes = list(offsets(p))
            self.assertEqual(len(probes), 5)
            self.assertEqual({b for b, _ in probes}, {20040 * MIB + shift})
            below, above = probes[1:3]
            self.assertLess(below[1] * MIB, below[0])
            self.assertGreaterEqual(above[1] * MIB, above[0])
            self.assertEqual(probes[-1][1] - probes[0][1], 128)

    def test_synthetic_long_fill_counts_real_target(self):
        from pr25_http import chat

        class Fixture:
            def tokens(self, request):
                text = request["messages"][1]["content"]
                # The stock tokenizer splits a former filler into two IDs.
                length = text.count(" ") + text.count(" melon") + 120
                return bytes(length * 4)

        for n in (15360, 261120, 500000, 1000000, 1047552):
            _, ids, codes = chat(Fixture(), n)
            self.assertEqual(len(ids), 4 * n)
            self.assertEqual(len(set(codes)), 5)

    def test_supplements_are_fixed_before_hardware(self):
        from pr25_controls import TESTS
        from pr25_obligations import register, verify
        from pr25_offline import manifest
        from pr25_review import catalogue

        with tempfile.TemporaryDirectory() as dest:
            root = Path(dest)
            server = root / "candidate"
            for name in (*TESTS, "candidate"):
                (root / name).write_bytes(name.encode())
            manifest(root, "nightly")
            write(root / "schedule.json", {"mode": "nightly", "schema": 3, "extra": []})
            self.assertFalse(verify(root, "nightly", server, {}, set()))
            before = register(root, "nightly", root, server, False)
            self.assertEqual(register(root, "nightly", root, server, False), before)
            self.assertRaises(ValueError, register, root, "nightly", root, server, True)
            table, _, extras = catalogue(root, "nightly")
            self.assertTrue(verify(root, "nightly", server, table, extras))
            self.assertRaises(
                ValueError, verify, root, "nightly", server, table, extras - {"fault/http/refusal"}
            )
            server.write_bytes(b"replaced")
            self.assertRaises(ValueError, verify, root, "nightly", server, table, extras)

    def test_stages_and_long_prompts(self):
        rows = matrix("nightly", SIM_HOST, "native")
        self.assertEqual([x["event"] for x in rows[:3]], list(LIFE))
        self.assertEqual(len(rows), 48)
        self.assertEqual(len(matrix("nightly", SIM_HOST, "sim-short")), 50)
        controls = matrix("nightly", SIM_HOST, "verify-return")
        a0 = matrix("nightly", SIM_HOST, "calibration")[1]
        self.assertEqual(len({r["id"] for r in controls}), 4)
        for r in controls:
            self.assertEqual(r["calibration"], "A4")
            self.assertEqual(dict(r, id=a0["id"], calibration="A0"), a0)
        for r in rows:
            args = arguments(r, live=True)
            self.assertEqual("--experimental-context" in args, r["ctx"] > 262144)
            self.assertEqual("--confirm-context" in args, r["ctx"] >= 786432)
            if r["ctx"] > 16384:
                p = prior(r)
                self.assertEqual(predecessor(r, {}), p)
                self.assertEqual(predecessor(r, {p: {"status": "EXPECTED_REJECT"}}), p)
                self.assertIsNone(predecessor(r, {p: {"status": "PASS"}}))
        for mode in ("quick", "standard"):
            self.assertRaises(ValueError, matrix, mode, SIM_HOST, "calibration")

    def test_unknown_simulation_and_duplicate_case(self):
        with tempfile.TemporaryDirectory() as dest:
            cfg = Path(dest) / "schedule.json"
            write(cfg, {"mode": "nightly", "schema": 3, "extra": [{"id": "invalid", "prior": None}]})
            self.assertRaises(ValueError, simulation, "nightly", cfg)
            sim = matrix("nightly", SIM_HOST, "sim-short")[0]
            write(cfg, {"mode": "nightly", "schema": 3, "extra": [dict(sim, prior=None)]}, replace=True)
            self.assertRaises(ValueError, simulation, "nightly", cfg)

    def test_canonical_mode_sets(self):
        for mode, n in [("quick", 1), ("standard", 15), ("nightly", 48)]:
            rows = matrix(mode, SIM_HOST, "native")
            self.assertEqual(len(rows), n)
            self.assertEqual(len({x["id"] for x in rows}), n)
        self.assertFalse(matrix("nightly", "rx7800xt", "native"))
        self.assertRaises(ValueError, matrix, "nightly", "rx7800xt", "capacity")

    def test_all_phases_visit_each_selected_id_once(self):
        for mode, counts in [("quick", (1, 0)), ("standard", (15, 10)), ("exhaustive", (48, 2400))]:
            with self.subTest(mode=mode):
                rows = matrix(mode, SIM_HOST, "all")
                ids = [row["id"] for row in rows]
                self.assertEqual(len(ids), len(set(ids)))
                self.assertEqual(tuple(sum(r["kind"] == k for r in rows) for k in ("gpu", "sim")), counts)
                self.assertTrue(all(selected(row, mode) for row in rows))
                self.assertEqual(rows[: min(counts[0], 3)], matrix(mode, SIM_HOST, "short"))
                for pos, row in enumerate(rows):
                    if parent := prior(row):
                        self.assertIn(parent, ids[:pos])

    def test_reject_unknown_kind_in_every_mode(self):
        for mode in ("quick", "standard", "nightly", "exhaustive"):
            with self.subTest(mode=mode):
                self.assertRaises(ValueError, selected, {"kind": "unknown"}, mode)

    def test_early_simulation_checks_the_physical_board(self):
        self.assertRaises(ValueError, matrix, "standard", "rx7800xt", "sim-short")
        self.assertRaises(ValueError, matrix, "nightly", "rx7900xt", "sim-short")


if __name__ == "__main__":
    unittest.main()
