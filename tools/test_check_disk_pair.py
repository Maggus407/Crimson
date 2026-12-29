"""Reject misleading disk hits without loading a model or starting a server."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_disk_pair as pair


def response(source="disk", cached=9099):
    disk = dict(source=source, point=cached if source == "disk" else 0,
                reason="hit" if source == "disk" else "no_gain",
                transferred=12345 if source == "disk" else 0,
                reused=cached, computed=9100-cached)
    return dict(usage={"prompt_tokens": 9100},
                timings=dict(cache_n=cached, prompt_n=9100-cached,
                             predicted_n=128, disk_cache=disk),
                choices=[dict(message={"content": "Answer"}, finish_reason="length")])


class Restart(unittest.TestCase):
    def test_partial_disk_hit_then_live_repeat(self):
        ref = pair.check("a", response("cold", 0), "cold")
        pair.check("a", response("disk", 8192), "disk", ref)
        pair.check("a", response("live"), "live", ref)
        self.assertNotEqual(pair.payload("a"), pair.payload("b"))

    def test_counts_source_and_transfer(self):
        for key, value in [("point", 1), ("reason", "miss_budget"),
                           ("source", "live"), ("transferred", 0),
                           ("reused", 15), ("computed", 0)]:
            bad = response()
            bad["timings"]["disk_cache"][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                pair.check("a", bad, "disk")
        for bad, want in [(response("disk", 0), "disk"),
                          (response("cold", 0), "disk"),
                          (response("cold", 4), "cold"),
                          (response("live", 4096), "live")]:
            with self.assertRaises(ValueError):
                pair.check("a", bad, want)

    def test_input_output_length_and_stop_reason_are_bound(self):
        ref = pair.check("a", response("cold", 0), "cold")
        with self.assertRaises(ValueError):
            pair.check("b", response(), "disk", ref)
        for key in ("input", "output", "prompt", "predicted"):
            with self.assertRaises(ValueError):
                pair.check("a", response(), "disk", {**ref, key: None})
        bad = response()
        bad["choices"][0]["finish_reason"] = "stop"
        with self.assertRaises(ValueError):
            pair.check("a", bad, "disk", ref)


if __name__ == "__main__":
    unittest.main()
