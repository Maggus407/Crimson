"""An admitted decoder with no disk room must still use the registered prompt."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pr25_cases import SIM_HOST
from pr25_io import stream
from pr25_phases import PHASES, matrix, register
from pr25_telemetry import declined
from pr25_trial import declined_cache


class Targets(unittest.TestCase):
    def setUp(self):
        self.target = matrix("nightly", SIM_HOST, "target")[0]
        self.layout = {"disk": {"mode": "miss_budget", "checkpoint_slots": 1}, "decoder": {}}
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_declined_cache_still_renders_exact_prompt(self):
        plan = {"disk_cache": {"available": 0, "minimum": 1}}
        with (
            patch("pr25_trial.worker") as worker,
            patch("pr25_trial.loaded", return_value=self.layout),
            patch("pr25_trial.chat", side_effect=InterruptedError) as chat,
        ):
            client = worker.return_value.__enter__.return_value
            with self.assertRaises(InterruptedError):
                declined_cache(None, self.target, self.root, [], {}, plan)
            chat.assert_called_once_with(client, 500000)

    def test_wrong_budget_prompt_is_not_a_valid_exact_control(self):
        def replay(n):
            def probe(size):
                return SimpleNamespace(
                    prompt=b"word" * size,
                    meta={"prompt": size, "adapter_sha256": "a", "reused": 0},
                )

            t = {"prompt_n": n + 50, "disk_cache": {"source": "cold"}, "cache_n": 0}
            steps = {"A-budget": ("a",), "T-budget": ("t", {"timings": t})}
            with (
                patch("pr25_telemetry.load_pair", return_value=self.layout),
                patch("pr25_telemetry.check_dispatch"),
                patch("pr25_telemetry.Probe.load", side_effect=[probe(n), probe(n + 50)]),
            ):
                declined(self.root, self.target, None, {"evidence": "GPU"}, steps)

        with self.assertRaisesRegex(ValueError, "control changed"):
            replay(self.target["ctx"] - 1024)
        replay(500000)

    def test_extra_pr_sizes_preserve_the_native_prerequisite(self):
        self.assertIn("pr-sizes", PHASES)
        rows = matrix("nightly", SIM_HOST, "pr-sizes")
        self.assertEqual([r["target"] for r in rows], [48251, 132353, 252703])
        self.assertEqual(len({r["id"] for r in rows}), 3)
        for r in rows:
            self.assertTrue(r["independent"])
            self.assertEqual(r["dependency"], "gpu/rx7900xtx/262144/q8/unload-reload")
            self.assertEqual(r["primary"], r["dependency"])
            self.assertLessEqual(r["target"] + 1024, r["ctx"])
        for m in ("quick", "standard", "exhaustive"):
            with self.assertRaises(ValueError):
                matrix(m, SIM_HOST, "pr-sizes")
        register(self.root, rows)
        register(self.root, rows)
        self.assertEqual(list(stream(self.root / "selection-delta.jsonl")), rows)
        with self.assertRaises(ValueError):
            register(self.root, [dict(rows[0], target=50000)])


if __name__ == "__main__":
    unittest.main()
