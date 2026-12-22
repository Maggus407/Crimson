"""An offline report cannot borrow a later control or claim a missing release."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pr25_io import key, write
from pr25_observed import FIELDS, enrich, match_control, match_plan, stage
from pr25_telemetry import retired, sample_bounds
from pr25_thresholds import alternatives, parameters


class ObservedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_return_must_follow_and_match(self):
        case = {"id": "sim/short", "ctx": 16384, "kv": "q8", "attempt": 1}
        ctrl = {"id": stage(case), "attempt": 1, "status": "PASS", "crosschecked": "extra/start/A0"}
        obs = dict(case, generic=True, paged=False, return_id=ctrl["id"])
        table = {case["id"]: case}
        for seq, status in (
            ([case], "PENDING"),
            ([ctrl, case], "PENDING"),
            ([case, dict(ctrl, crosschecked="foreign")], "PENDING"),
            ([case, ctrl], "PASS"),
            ([case, ctrl, dict(ctrl, attempt=2, status="FAIL")], "PENDING"),
        ):
            result = obs.copy()
            enrich(self.root, table, seq, [result], None)
            self.assertEqual(result["return_check"], status)
        self.assertEqual(stage(dict(case, kv="f16")), "extra/after/simulate/A4")
        self.assertEqual(stage(dict(case, id="extra/cal/12/r0/A1")), "extra/cal/A4")
        self.assertEqual(stage(dict(case, id="extra/a3/12/65536")), "extra/a3/A4")

    def test_control_cannot_point_to_itself(self):
        r = {"status": "PASS", "run": "same", "path": "self"}
        self.assertRaises(
            ValueError, match_control, self.root, {"calibration": "A4"}, r, {"extra/start/A0": r}
        )

    def test_long_fallback_retains_caps_and_original_case(self):
        row = {
            "id": "gpu/native",
            "ctx": 1048576,
            "kv": "q8",
            "device": "rx7900xtx",
            "event": "unload-reload",
            "kind": "gpu",
            "placement": "stock",
        }
        rows = list(alternatives(row, {"fits": False}))
        self.assertEqual([x["policy"] for x in rows], ["stock-full", "auto", "minimum-ring"])
        self.assertTrue(parameters(rows[0], row)[0]["full_ple"])
        self.assertEqual(parameters(rows[1], row)[0]["placement"], "auto")
        self.assertEqual(row["placement"], "stock")
        self.assertEqual(len(list(alternatives(row, {"fits": True}))), 1)
        sim = dict(row, id="sim/case", kind="sim", device="rx7900xt", cap_mib=19456, placement="auto")
        (only,) = alternatives(sim, {"fits": False})
        original, flags = parameters(only, sim)
        self.assertEqual(only["cap_mib"], sim["cap_mib"])
        self.assertEqual(original, sim)
        self.assertEqual(flags, ["--kv-hot", "4096", "--park", "0"])
        self.assertFalse(list(alternatives(sim, {"fits": True})))
        self.assertFalse(list(alternatives(dict(sim, event="idle-reload"), {"fits": False})))

    def test_offline_plan_must_agree_in_full(self):
        plan = dict.fromkeys(FIELDS, 1)
        on = dict(plan, disk_cache={"mode": "stream"})
        q = {"id": "same", "snapshot": {}}
        o = {"id": "same", "generic": True, "cap": 16384, "plan_key": key(on)}
        v = {"id": "same", "off": plan, "on": on}
        # The heap inequalities are tested separately. Here even a valid
        # yet different plan must fail to confirm a device measurement.
        with patch("pr25_observed.check", return_value=True) as check:
            match_plan(q, o, v)
            self.assertEqual(o["observed_replay"], "MATCH")
            self.assertEqual(check.call_count, 2)
            for changed in (
                dict(v, id="other"),
                dict(v, off=on),
                dict(v, off=dict(plan, chunk=2)),
                dict(v, on=dict(on, disk_cache={"mode": "miss_budget"})),
            ):
                self.assertRaises(ValueError, match_plan, q, o, changed)

    def test_guard_sample_bounds(self):
        p = self.root / "watch"
        sample = "10 21 3 8589934592 0 0 2097152 5 1.0\n"
        p.write_text(sample + "91 20 100 5368709120 0 0 4194304 8 1.7\n")
        self.assertEqual(
            sample_bounds(p),
            {"vram": 91, "gtt": 21, "available_min": 5368709120, "charged": 4194304, "samples": 2},
        )
        for bad in ("", sample + sample, sample.replace(" 0 0 ", " 0 1 "), sample.replace("1.0", "nan")):
            p.write_text(bad)
            self.assertRaises(ValueError, sample_bounds, p)

    def test_retirement_epoch_and_release(self):
        d = self.root / "first"
        d.mkdir()
        state = {"vram": 0, "gtt": 0, "oom": 0, "swap": 0, "busy": 0}
        e = {"event": "idle-reload", "seconds": 3, "sample": state}
        write(d / "event.json", e)
        previous = {"engine": {"worker_epoch": 17}}
        for epoch, extras in ((17, {}), (19, {}), (18, {"resources": {}})):
            write(d / "released.json", {"engine": dict(worker_epoch=epoch, **extras)}, replace=True)
            self.assertRaises(ValueError, retired, self.root, e, previous)
        write(d / "released.json", {"engine": {"worker_epoch": 18}}, replace=True)
        self.assertEqual(retired(self.root, e, previous), e)
        write(d / "event.json", dict(e, sample=dict(state, vram=1 << 29)), replace=True)
        self.assertRaises(ValueError, retired, self.root, e, previous)


if __name__ == "__main__":
    unittest.main()
