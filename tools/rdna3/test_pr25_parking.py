"""An intentional zero parking budget is distinct from an unexplained RAM miss."""

import unittest
from copy import deepcopy

from pr25_cases import SIM_HOST
from pr25_parking import parking
from pr25_phases import matrix


class ParkingTest(unittest.TestCase):
    def test_control_uses_its_own_shelf_and_requires_reuse(self):
        (row,) = matrix("nightly", SIM_HOST, "park-control")
        self.assertEqual(row["crosscheck"], "sim/rx7900xtx/rx7900xt/16384/q8/unload-reload/r1024")
        self.assertTrue(row["independent"] and row["require_park"])
        self.assertEqual(row["primary"], row["crosscheck"])
        with self.assertRaisesRegex(ValueError, "required RAM"):
            parking(self.plan, self.layout, self.b, self.t, required=True)
        for mode in ("standard", "quick", "exhaustive"):
            with self.assertRaises(ValueError):
                matrix(mode, SIM_HOST, "park-control")

    def setUp(self):
        self.plan = {"buffers": {"park_target": 0}, "disk_cache": {"park_target": 0}}
        self.layout = {"policy": {"park": 0}, "limits": {"park_target": 0}, "disk": {"park_target": 0}}
        self.b = {
            "cache_n": 0,
            "parked": False,
            "park_refused": False,
            "unparked": False,
            "resume": "reset",
            "disk_cache": {"source": "cold"},
            "cache_memory": {"shelf_bytes": 0},
        }
        self.t = deepcopy(self.b)

    def test_planned_disabled_requires_cold_with_empty_shelf(self):
        proof = parking(self.plan, self.layout, self.b, self.t)
        self.assertFalse(proof["unparked"])
        self.assertFalse(proof["refused"])
        self.assertEqual(proof["reused"], 0)
        for obj in [self.b, self.t]:
            for changes in (
                {"cache_n": 1024},
                {"parked": True},
                {"park_refused": True},
                {"unparked": True},
                {"disk_cache": {"source": "live"}},
                {"cache_memory": {"shelf_bytes": 512}},
            ):
                with self.subTest(changes=changes):
                    args = (dict(obj, **changes), self.t) if obj is self.b else (self.b, dict(obj, **changes))
                    with self.assertRaises(ValueError):
                        parking(self.plan, self.layout, *args)

    def test_config_must_agree_and_an_enabled_miss_needs_a_refusal(self):
        for obj, key in [
            (self.plan["buffers"], "park_target"),
            (self.plan["disk_cache"], "park_target"),
            (self.layout["limits"], "park_target"),
            (self.layout["disk"], "park_target"),
            (self.layout["policy"], "park"),
        ]:
            obj[key] = 1
            with self.assertRaises(ValueError):
                parking(self.plan, self.layout, self.b, self.t)
            obj[key] = 0
        self.enable()
        with self.assertRaises(ValueError):
            parking(self.plan, self.layout, self.b, self.t)
        self.b["park_refused"] = True
        with self.assertRaisesRegex(ValueError, "refusal evidence"):
            parking(self.plan, self.layout, self.b, self.t)
        event = {
            "kind": "park",
            "result": "refused",
            "reason": "shelf_budget",
            "minimum_bytes": 1100,
            "budget_bytes": 1000,
            "tokens": 6500,
            "before_bytes": 0,
        }
        self.b["cache_events"] = [dict(event, minimum_bytes=1000)]
        with self.assertRaisesRegex(ValueError, "refusal evidence"):
            parking(self.plan, self.layout, self.b, self.t)
        self.b["cache_events"] = [event]
        self.assertTrue(parking(self.plan, self.layout, self.b, self.t)["refused"])

    def test_native_f16_additional_budget_never_changes_regular_ids(self):
        from pr25_parking import check_control, control_flags

        (row,) = matrix("nightly", SIM_HOST, "ram-f16")
        self.assertTrue(row["require_park"] and row["independent"])
        self.assertEqual(row["dependency"], "gpu/rx7900xtx/65536/f16/unload-reload")
        args = ["--park-budget", "1"]
        self.assertEqual(control_flags(row, args), ["--park-budget", "2"])
        self.assertEqual(args, ["--park-budget", "1"])
        for r in matrix("nightly", SIM_HOST, "native"):
            self.assertEqual(control_flags(r, args), args)
        with self.assertRaises(ValueError):
            control_flags(dict(row, independent=False), args)
        with self.assertRaises(ValueError):
            check_control(row, {"park_limit": 1 << 30, "park_target": 1 << 30})
        check_control(row, {"park_limit": 2 << 30, "park_target": 2 << 30})

    def enable(self):
        self.plan = {"buffers": {"park_target": 1000}, "disk_cache": {"park_target": 1000}}
        self.layout = {"policy": {"park": 3}, "limits": {"park_target": 1000}, "disk": {"park_target": 1000}}

    def test_real_ram_hit_requires_a_prior_park(self):
        self.enable()
        self.t.update(unparked=True, cache_n=15383, resume="parked", disk_cache={"source": "parked"})
        with self.assertRaises(ValueError):
            parking(self.plan, self.layout, self.b, self.t)
        self.b.update(parked=True, cache_memory={"shelf_bytes": 950})
        self.assertTrue(parking(self.plan, self.layout, self.b, self.t)["unparked"])
        self.t["cache_n"] = 0
        with self.assertRaises(ValueError):
            parking(self.plan, self.layout, self.b, self.t)
