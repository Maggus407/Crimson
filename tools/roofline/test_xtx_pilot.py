"""Small non-GPU fixtures for exact resume and early decisions."""

import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import xtx_pilot as fx
from crimson_pilot import plan


class Pilot(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "model"
        self.model.write_bytes(b"old")
        self.m = {
            k: "fixture"
            for k in (
                "campaign",
                "session",
                "hypothesis",
                "adverse",
                "memory",
                "exceptions",
                "acceptance",
            )
        }
        self.m.update(
            other_benefit=False,
            job="12345678-0000-4000-8000-000000000001",
            model=str(self.model),
            path="decode",
            metric="tok_s",
            A=[0, 1],
            B=[2, 1],
            minimum=0.08,
            limit=96,
            warm=True,
            seeds=3,
            temp=1,
            ctx=65536,
            cases=[
                {"id": k, "repeat": 0, "task": k, "order": order, "tokens": 4096}
                for k, order in [("code", "AB"), ("math", "BA")]
            ],
        )
        self.out = self.root / "out"
        self.out.mkdir(mode=0o700)
        self.calls = []
        self.shader = "s0"
        self.bad = False
        self.abort = False
        self.shards = [{"file": "model"}]
        for obj, name, value in [
            (fx, "HUB", self.root),
            (fx.guard, "reserve", nullcontext),
            (fx.guard, "preflight", lambda *_: None),
            (fx, "source", lambda: {"shader": self.shader}),
            (
                fx,
                "identity",
                lambda m: {
                    "model": {"shards": self.shards},
                    "files": fx.stats(m["model"], self.shards),
                    "source": fx.source(),
                },
            ),
            (fx, "arm", self.arm),
            (fx, "validate", self.validate),
        ]:
            patcher = patch.object(obj, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def validate(self, p, m, c, profile):
        return {
            "finish": ["length"],
            "weights": self.shards,
            "rounds": 100,
            "decode": [1.0],
            "tokens": "p",
            "ids": p.joinpath("ids").read_text(),
            "values": [1.3 if profile[0] else 1],
        }

    def arm(self, p, m, c, profile, *_):
        if self.abort and self.calls:
            raise RuntimeError("after A")
        self.calls.append(p.name)
        p.mkdir()
        (p / "ids").write_text("bad" if self.bad and p.name == "B" else "ok")
        return self.validate(p, m, c, profile)

    def go(self, seconds=300, calibrate=True):
        fx.execute(self.m, self.out, seconds, calibrate)

    def test_abort(self):
        self.abort = True
        with self.assertRaisesRegex(RuntimeError, "after A"):
            self.go()
        self.assertEqual(list(self.out.glob("*.json")), [self.out / "failure.json"])
        with self.assertRaisesRegex(RuntimeError, "diagnose"):
            self.go()

    def test_corruption(self):
        self.go()
        next(self.out.glob("*/B/ids")).write_text("damaged")
        with self.assertRaisesRegex(RuntimeError, "evidence"):
            self.go()

    def test_repeated_id(self):
        self.m["cases"][1]["id"] = "code"
        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            self.go()

    def test_resume_and_identity(self):
        self.go(calibrate=False)
        self.assertEqual(self.calls, [])
        self.go()
        self.assertEqual(self.calls, ["A", "B"])
        self.go()
        self.go()
        self.assertEqual(self.calls, list("ABBA"))
        self.shader = "s1"
        self.go()
        self.model.write_bytes(b"new")
        self.go()
        self.m["limit"] = 128
        self.go()
        self.m["session"] = "independent"
        self.go()
        self.assertEqual(self.calls, list("ABBAABABABAB"))

    def test_budget(self):
        self.m["cases"][0].update(forecast_s=100, basis="measured")
        self.go(seconds=95)
        self.assertEqual(self.calls, [])

    def test_parity_before_speed(self):
        self.bad = True
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            self.go()

    def test_gate(self):
        for values, expected in [
            ([0.2, 0.3], "weiter prüfen"),
            ([-0.21, -0.19], "zurückstellen"),
            ([0.4, -0.17], "offen"),
            ([0.7], "offen"),
            ([0.01, 0.02], "offen"),
        ]:
            self.assertEqual(
                fx.verdict(
                    self.m,
                    [{"rounds": 40, "decode_effect": 0, "effect": v} for v in values],
                ),
                expected,
            )

    def test_tier(self):
        d = {
            "mode": "development",
            "blocks": [
                {"tier": t, "id": t, "a_s": s, "b_s": s, "overhead_s": 1}
                for t, s in [("required", 60), ("probe", 1)]
            ],
        }
        self.assertFalse(plan(d, 120)["selected"])
        d["mode"] = "release"
        with self.assertRaises(ValueError):
            plan(d, 120)

    def test_side_effect(self):
        self.m["path"] = "prefill"
        rows = [{"effect": 0.15, "rounds": 40, "decode_effect": -0.03}] * 2
        self.assertEqual(fx.verdict(self.m, rows), "offen")

    def test_critical_regression(self):
        # Archived short K2 -> K1, paired by prompt, first three seeds.
        values = [-0.10002055, -0.13592744, -0.13051857, -0.15705862]
        self.m["cases"] = [{"id": i} for i in ("code", "de", "en", "ru")]
        data = [{"rounds": 40, "effect": v, "decode_effect": v} for v in values]
        self.assertEqual(fx.verdict(self.m, data), "zurückstellen")
        self.m["other_benefit"] = True
        self.assertEqual(fx.verdict(self.m, data), "offen")

    def test_warm_miss(self):
        from crimson_pilot import audit

        start = {
            "type": "env",
            "run": {
                "runner": "bench-endpoint",
                "two_turn": False,
                "sampling": {"cache_prompt": True},
                "prompts": ["q"],
                "seeds": [1, 2],
            },
        }
        row = {
            "type": "row",
            "prompt": "q",
            "prompt_n": 4096,
            "cache_n": 0,
            "seed": 1,
            "wall_s": 1,
            "prompt_ms": 1,
        }
        end = {"type": "end", "rows": 2, "summary": [True]}
        log = [start, row, dict(row, seed=2), end]
        self.assertEqual(audit(log)[0]["warm_other_repeats"], 1)
        log[2].update(prompt_n=1, cache_n=4095)
        self.assertEqual(audit(log)[0]["warm_full_repeats"], 1)

    def test_no_hidden_fallback(self):
        plan = {
            "snapshot": {"name": "7900 XTX"},
            "fits": True,
            "ctx": 65536,
            "hot": 65536,
            "kv": "q8",
            "seqs": 1,
            "spec": 2,
            "layers": [],
            "weights": {"host": 0},
            "batch": 2048,
            "chunk": 2048,
            "xtx_prefill": False,
        }
        with self.assertRaisesRegex(RuntimeError, "batch"):
            fx.check_plan(plan, self.m, 2, 1)
        plan.update(batch=8192, xtx_prefill=True, layers=[0])
        with self.assertRaisesRegex(RuntimeError, "resident"):
            fx.check_plan(plan, self.m, 2, 1)
