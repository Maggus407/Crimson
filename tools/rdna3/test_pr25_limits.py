"""Short last-token continuations, registration and rejection evidence without a GPU."""

import tempfile
import unittest
from pathlib import Path

from pr25_cases import LIFE, PAIRS
from pr25_http import request
from pr25_io import stream
from pr25_limits import continuation_at, obligations, validate_error, verify_rejections
from pr25_workflow import register


class Fixture:
    def tokens(self, body):
        return bytes(4 * (16330 + body["messages"][-1]["content"].count(" hill")))


def rejection(n):
    msg = f"the prompt ({n} tokens) leaves no room for output in a context of 16384 tokens"
    return {"error": {"code": 400, "type": "exceed_context_size_error", "message": msg}}


class Contract(unittest.TestCase):
    def test_limit_matrix_keeps_each_kv_and_lifecycle_separate(self):
        rows = list(obligations())
        self.assertEqual([(r["ctx"], r["kv"]) for r in rows], PAIRS)
        self.assertEqual(len({r["id"] for r in rows}), 16)
        for v in rows:
            self.assertEqual(v["dependency"], v["native"]["id"])
            self.assertEqual(v["native"]["event"], LIFE[0])
            self.assertEqual(v["native"]["kv"], v["kv"])
            self.assertEqual(v["native"]["device"], "rx7900xtx")
            self.assertEqual(v["turn"], v["ctx"] - 1)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            register(root, "nightly")
            register(root, "nightly", limits=True)
            register(root, "nightly", limits=True)
            saved = list(stream(root / "selection-delta.jsonl"))
            self.assertEqual(len(saved), 22)
            self.assertEqual(saved[6:], rows)
            self.assertRaises(ValueError, register, root, "standard", limits=True)

    def test_final_token_is_real_room(self):
        a = request([{"role": "user", "content": "test"}])
        msg = {"role": "assistant", "content": "amber"}
        for n in (16383, 16384, 16385):
            t, ids = continuation_at(Fixture(), a, msg, n)
            self.assertEqual(len(ids), 4 * n)
            self.assertEqual(t["messages"][:-1], [*a["messages"], msg])
            self.assertEqual(t["max_tokens"], 1)
        self.assertRaises(ValueError, continuation_at, Fixture(), a, msg, 16000)

    def test_reject_ordinary_errors_and_different_lengths(self):
        for n in (16384, 16385):
            validate_error(rejection(n), 16384, n)
            self.assertRaises(ValueError, validate_error, rejection(n), 16384, n + 1)
            bad = rejection(n)
            bad["error"]["type"] = "invalid_request_error"
            self.assertRaises(ValueError, validate_error, bad, 16384, n)

    def test_rejections_do_not_advance_the_worker_or_replace_the_file(self):
        state = {
            "epoch": 7,
            "files": {"crimson-" + 64 * "a" + ".conv": [9, 20000, 666]},
            "loaded": False,
            "probes": 4,
        }
        bad = [
            {"n": n, "status": 400, "response": rejection(n), "before": state, "after": state}
            for n in (16384, 16385)
        ]
        verify_rejections(bad, 16384, 7, 20000)
        self.assertRaises(ValueError, verify_rejections, bad[:1], 16384, 7, 20000)
        self.assertRaises(ValueError, verify_rejections, bad, 16384, 7, 10000)
        for field, value in (("loaded", True), ("epoch", 8), ("files", {}), ("probes", 5)):
            wrong = [bad[0], dict(bad[1], after=dict(state, **{field: value}))]
            self.assertRaises(ValueError, verify_rejections, wrong, 16384, 7, 20000)


if __name__ == "__main__":
    unittest.main()
