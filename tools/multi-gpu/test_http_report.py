"""Small CPU-only negative controls for the offline HTTP verifier."""

import json
import tempfile
import unittest
from pathlib import Path

from http_report import content, metrics, tokens


class Report(unittest.TestCase):
    def test_equivalent_decode_intervals(self):
        timing = {
            "ttft_ms": 105,
            "prompt_ms": 100,
            "predicted_ms": 505,
            "queue_ms": 0,
            "predicted_n": 51,
        }
        row = {
            "timings": timing,
            "first_content_ns": 200_000_000,
            "wall_ns": 650_000_000,
        }
        self.assertEqual(metrics(row, "stock")["decode_tps"], 100)
        timing["predicted_ms"] = 500
        self.assertEqual(metrics(row, "handoff")["decode_tps"], 100)
        timing["predicted_ms"] = 0
        with self.assertRaises(AssertionError):
            metrics(row, "pipeline")

    def test_only_ignore_the_random_tool_id(self):
        def tool(tag, city):
            call = {
                "id": tag,
                "type": "function",
                "function": {
                    "name": "echo_text",
                    "arguments": json.dumps({"text": city, "tags": ["a", "b"]}),
                },
            }
            return content({"case": "tool", "chunks": [{"tool_calls": [call]}]})

        self.assertEqual(tool("1", "Köln"), tool("2", "Köln"))
        with self.assertRaises(AssertionError):
            tool("1", "Berlin")

    def test_preserve_duplicate_completions_and_bound_partial_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            complete = {"seed": 110, "prompt_n": 47, "ids": [4] * 256}
            short = {**complete, "ids": [4] * 42}
            (root / "tokens.jsonl").write_text(
                "\n".join(map(json.dumps, [complete, short, complete]))
            )
            self.assertEqual(tokens(root, 1)[47, tuple([4] * 256)], 2)
            with self.assertRaises(AssertionError):
                tokens(root, 0)


if __name__ == "__main__":
    unittest.main()
