"""Token-position and response scoring controls. No model or GPU required."""

import json
import re
import struct
import unittest

from pr25_retrieval import follow, history, positions, score, verify_policy
from pr25_workflow import obligations


class Fixture:
    def tokens(self, request):
        text = request["messages"][1]["content"]
        words = re.findall(r"[a-zA-Z]+|[0-9]|[^\w\s]", text)
        # One artificial role/template header and trailer; markers are embedded
        # in the actual token stream. Reference IDs fit in a little-endian u32.
        ids = [12] * 32 + [ord(w[0]) for w in words] + [4] * 8
        return struct.pack(f"<{len(ids)}I", *ids)


class Workflow(unittest.TestCase):
    def test_strict_greedy_tools_cannot_use_disk(self):
        state = {"reason": "other_policy", "source": "live", "transferred": 0}
        verify_policy({"strict": True}, {"disk_cache": state}, True)
        for edit in ({"reason": "hit"}, {"source": "disk"}, {"transferred": 1}):
            with self.assertRaises(ValueError):
                verify_policy({"strict": True}, {"disk_cache": dict(state, **edit)}, True)
        for strict in (True, False):
            with self.assertRaises(ValueError):
                verify_policy({"strict": strict}, {"disk_cache": state}, False)

    def test_disk_arms_do_not_request_strict_greedy_tools(self):
        body, _, codes, _ = history(Fixture(), 15360, 6144)
        turn = follow(body, {"role": "assistant", "content": "READY"}, codes)
        for r in (body, turn):
            self.assertTrue(r["tools"] and r["cache_prompt"])
            self.assertGreater(r["temperature"], 0)
            self.assertEqual((r["top_k"], r["seed"]), (1, 250312))
        self.assertEqual(body["temperature"], turn["temperature"])
        self.assertEqual(body["tools"], turn["tools"])

    def test_exact_record_positions(self):
        client = Fixture()
        n, hot = 16384 - 1024, 6144
        a, ids, codes, marks = history(client, n, hot)
        self.assertEqual(len(ids), 4 * n)
        self.assertEqual(len(marks), 7)
        self.assertEqual(sorted(set(marks.values()) - set(positions(n, n).values())), [hot - 64, hot + 64])
        for k, pos in marks.items():
            first = struct.unpack_from("<I", ids, pos * 4)[0]
            self.assertEqual(first, ord(codes[k][0]))
        t = follow(a, {"role": "assistant", "content": "READY"}, codes)
        self.assertEqual(t["messages"][:2], a["messages"])
        call, result = t["messages"][-3:-1]
        self.assertEqual(result["tool_call_id"], call["tool_calls"][0]["id"])
        self.assertIn("FAILED", result["content"])

    def test_markers_are_scored_independently_of_parity(self):
        codes = {"opal": "172367", "birch": "147258"}
        ok = score({"content": json.dumps(dict(codes, patch="0 <= n < stop"))}, codes)
        self.assertTrue(ok["json"] and ok["patch"])
        self.assertEqual(ok["correct"], sorted(codes))
        self.assertEqual(
            ok,
            score({"content": json.dumps(dict(codes, patch="0 <= n < stop"))}, dict(reversed(codes.items()))),
        )
        wrong = score({"content": '{"birch":172367,"opal":147258}'}, codes)
        self.assertEqual(wrong["found"], sorted(codes))
        self.assertFalse(wrong["correct"])
        self.assertFalse(score({"content": "1723670"}, codes)["found"])

    def test_selection_follows_native_ladder(self):
        rows = list(obligations())
        self.assertEqual([r["ctx"] for r in rows], [131072, 262144, 393216, 524288, 786432, 1048576])
        self.assertTrue(all(r["dependency"] == r["native"]["id"] for r in rows))
        self.assertEqual(len({r["id"] for r in rows}), len(rows))


if __name__ == "__main__":
    unittest.main()
