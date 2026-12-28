"""Accounting and grading checks for the two-history probe. No server needed."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from context_pair import check


def reply(tokens, cached, answer="89197"):
    return {
        "usage": {"prompt_tokens": tokens},
        "timings": {"cache_n": cached, "prompt_n": tokens - cached,
                    "prompt_per_second": 4000},
        "choices": [{"message": {"content": answer}}],
    }


class Pair(unittest.TestCase):
    def test_independent_answers_and_reuse(self):
        for cached in (0, 475354):
            for text in ("89197", "**89197**", "`89197`"):
                row = check(reply(475355, cached, text), "89197", 475000, cached > 0)
                self.assertEqual(row["cached"], cached)
        for text in ("97116", "891970", "97116 or 89197"):
            with self.assertRaises(ValueError):
                check(reply(475355, 0, text), "89197", 475000, False)

    def test_rejects_recomputation_and_truncation(self):
        for cached in (0, 43008):
            with self.assertRaises(ValueError):
                check(reply(475355, cached), "89197", 475000, True)
        with self.assertRaises(ValueError):
            check(reply(250000, 0), "89197", 475000, False)
        with self.assertRaises(ValueError):
            check(reply(475355, 1), "89197", 475000, False)


if __name__ == "__main__":
    unittest.main()
