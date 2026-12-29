import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import summarize_xtx as x


def request(before, after, faster):
    def timing(ms):
        return {k: ms for k in x.TIMES}

    def durations(ms):
        return [dict(round_ms=ms, verify_ms=ms, draft_ms=0) for _ in range(2)]

    case = dict(before=timing(before), after=timing(after), output=4, rounds=2)
    return case, "same hash", faster, durations(before/2), durations(after/2)


class XtxSeries(unittest.TestCase):
    def test_equal_weight_by_pair_and_round_distribution(self):
        sample = x.summarize((65536, 64000, 512), [
            request(20, 10, True), request(60, 75, False)])
        self.assertEqual(sample["timings"]["total_ms"], dict(
            before=40, after=42.5, delta_pct=-12.5, min_pct=-50, max_pct=25))
        self.assertEqual(sample["tokens_per_second"]["before"], 100)
        self.assertEqual(sample["rounds"], 4)
        self.assertEqual(sample["verify_faster"], 2)
        self.assertEqual(sample["unique_inputs"], 1)
        self.assertEqual(sample["baseline_first"], 1)
        self.assertEqual(sample["candidate_first"], 1)
        self.assertEqual(sample["round_latency"]["before"],
                         dict(p50_ms=20, p95_ms=30, max_ms=30, ge20_ms=2))

    def test_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as root:
            for spec in ("/a", "a/..", "a/b/c", "x", "a/a", "./a"):
                with self.assertRaises(ValueError):
                    x.collect(Path(root), [spec])
            p = Path(root) / "p"
            p.symlink_to(root)
            with self.assertRaises(ValueError):
                x.collect(Path(root), ["a/p"])

    def test_mixed_profiles_and_duplicate_runs(self):
        proof = dict(before=dict(ctx=65536), after={}, cases=[])
        with tempfile.TemporaryDirectory() as root, patch.object(x, "compare", return_value=proof), \
                patch.object(x, "profile", side_effect=[1, 2, 1, 3, 1, 2]), \
                patch.object(x, "rows", side_effect=[(1, []), (2, []), (3, []), (4, [])]):
            with self.assertRaisesRegex(ValueError, "mixed profiles"):
                x.collect(Path(root), ["a/b", "c/d"])
            with self.assertRaisesRegex(ValueError, "included twice"):
                x.collect(Path(root), ["a/b", "b/c"])

    def test_exclude_system_swap(self):
        with tempfile.TemporaryDirectory() as root:
            d = Path(root)
            (d / "manifest.json").write_text(x.json.dumps(dict(name=d.name)))
            with self.assertRaisesRegex(ValueError, "swap-out"):
                x.profile(d, dict(arm=d.name, measured_swap_kib=4))


if __name__ == "__main__":
    unittest.main()
