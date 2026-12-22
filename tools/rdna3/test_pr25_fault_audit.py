"""A completed case cannot substitute for its prerequisite, unload or hardware lease."""

import tempfile
import unittest
from pathlib import Path

from pr25_integrity import released
from pr25_io import append, write


class ExtraEvidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "faults"
        self.folder.mkdir()
        self.idle = {"vram": 100, "gtt": 0, "oom": 0, "swap": 0, "busy": 0}
        self.board = {"pci": "0000:01:00.0", "name": "0: unit test board"}

    def lease(self, root, **replace):
        path = root / "guard.jsonl"
        append(path, dict(self.board, event="acquired"))
        append(path, dict({"event": "process", "watchdog": {}}, **replace))
        append(path, {"event": "released", "sample": self.idle})

    def test_idle_lease_cannot_hide_a_watchdog_error(self):
        self.lease(self.folder, watchdog={"error": "timeout"})
        with self.assertRaisesRegex(ValueError, "watchdog"):
            released(self.folder)

    def test_parent_safety_stop_prevents_complete_gate(self):
        self.lease(self.folder)
        self.assertTrue(released(self.folder))
        write(self.root / "SAFETY_STOP", {"reason": "other child"})
        self.assertFalse(released(self.folder))

    def test_zero_cache_target_is_a_real_measurement(self):
        from pr25_fault_audit import measured_peak

        first = self.folder / "first"
        first.mkdir()
        log = first / "requests.jsonl"
        layout = {
            "limits": {"cache_target": 0},
            "disk": {"mode": "miss_budget", "checkpoint_slots": 0, "park_target": 0},
        }
        with self.assertRaisesRegex(ValueError, "missing or different cache budget"):
            measured_peak(self.folder, layout)
        counters = {"total_bytes": 0, "peak_bytes": 0, "budget_bytes": 0}
        append(log, {"timings": {"cache_memory": counters}})
        self.assertEqual(measured_peak(self.folder, layout), 0)
        with self.assertRaisesRegex(ValueError, "zero cache"):
            measured_peak(self.folder, dict(layout, disk=dict(layout["disk"], mode="stream")))
        with self.assertRaisesRegex(ValueError, "missing or different cache budget"):
            measured_peak(self.folder, dict(layout, limits={"cache_target": 4096}))
        append(log, {"timings": {"cache_memory": dict(counters, peak_bytes=1)}})
        with self.assertRaisesRegex(ValueError, "host cap exceeded"):
            measured_peak(self.folder, layout)

    def test_supplements_must_retire_on_the_same_board(self):
        from pr25_integrity import all_released

        live = self.root / "live"
        live.mkdir()
        self.lease(live)
        write(live / "session.json", {"device": self.board["name"], "pci": self.board["pci"]})
        append(self.folder / "results.jsonl", {})
        self.assertFalse(all_released(self.root, [live]))
        self.lease(self.folder)
        self.assertTrue(all_released(self.root, [live]))
        path = self.folder / "guard.jsonl"
        append(path, dict(self.board, pci="0000:02:00.0", event="acquired"))
        append(path, {"event": "released", "sample": self.idle})
        with self.assertRaisesRegex(ValueError, "different device"):
            all_released(self.root, [live])

    def test_fault_requires_an_audited_native_unload(self):
        from pr25_fault_audit import predecessor

        row = {"dependency": "gpu/example"}
        receipt = {"run": "same", "physical": "rx7900xtx", "build": "A"}
        original = dict(receipt, status="PASS", evidence="GPU", disk_hit=True)
        predecessor(row, receipt, {"gpu/example": original})
        for change in (
            {"evidence": "SIM_XTX"},
            {"disk_hit": False},
            {"status": "FAIL"},
            {"run": "old"},
            {"physical": "rx7800xt"},
            {"build": "B"},
        ):
            with self.assertRaisesRegex(ValueError, "predecessor"):
                predecessor(row, receipt, {"gpu/example": dict(original, **change)})

    def test_private_turn_requires_both_unloads_in_order(self):
        from pr25_fault_audit import unloads

        path = self.folder / "first"
        path.mkdir()
        log = path / "events.jsonl"
        log.touch()
        for index, label in enumerate(["public", "private"]):
            with self.assertRaisesRegex(ValueError, "unload sequence"):
                unloads(self.folder, "privacy")
            append(log, {"label": label, "epoch": index, "sample": self.idle})
            write(path / (label + "-before.json"), {"engine": {"resources": {}, "worker_epoch": index}})
            write(path / (label + "-released.json"), {"engine": {"worker_epoch": index + 1}})
        unloads(self.folder, "privacy")
        append(log, {"label": "private", "epoch": 1, "sample": self.idle})
        with self.assertRaisesRegex(ValueError, "unload sequence"):
            unloads(self.folder, "privacy")
