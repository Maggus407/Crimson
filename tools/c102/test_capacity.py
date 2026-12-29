from copy import deepcopy
import unittest

import check_capacity as c


def cases():
    error = dict(type="exceed_context_size_error", code=400)
    cold = dict(case="cold", tokens=500000, scores=["correct", "obsolete"], correct=1,
                timings=dict(cache_n=0, prefix_n=0), common=0, stop="stop", answer="x",
                ids="hash", request="request", rendered="rendered")
    return [
        dict(case="overflow", error=error), cold,
        dict(case="handoff", decode_at=499999, sweep=499999, prefill=499999,
             full_batches=61, rest=287),
        dict(cold, case="append", tokens=500098, common=500010,
             timings=dict(cache_n=500010, prefix_n=500010)),
        dict(case="rejected", tokens=524288, error=error),
        dict(case="rejected", tokens=524289, error=error),
        dict(case="limit", tokens=524287, usage=dict(completion_tokens=1, total_tokens=524288)),
        dict(case="disconnect", cancel_ms=50, partial=40960),
        dict(cold, case="resume", common=40961)]


class Capacity(unittest.TestCase):
    def test_quality_and_boundary(self):
        c.check_cases(cases(), 500000, 524288)
        for i, key, value in [(0, "error", dict(type="other", code=400)), (1, "correct", 2),
                              (3, "common", 9), (4, "tokens", 524287), (5, "tokens", 524288),
                              (6, "tokens", 524288), (7, "partial", 0), (7, "cancel_ms", -1),
                              (8, "answer", "y"), (8, "request", "other")]:
            with self.subTest(case=i, key=key), self.assertRaises(ValueError):
                data = cases()
                data[i][key] = value
                c.check_cases(data, 500000, 524288)

    def test_fenced_positions(self):
        start = "sweep begin pinned=true pages=280 hot=16384 total=499999\n"
        end = "sweep handoff positions={} ns=999\n"
        log = "".join(start + end.format(n) for n in (499999, 40960, 499999))
        self.assertEqual(c.handoffs(log, cases(), 500000, 280, 16384), [499999, 40960, 499999])
        for bad in [log + start, log.replace("40960", "0"), log.replace("40960", "81920")]:
            with self.assertRaises(ValueError):
                c.handoffs(bad, cases(), 500000, 280, 16384)

    def test_partial_transfer_accounting(self):
        start = "sweep begin pinned=true pages=280 hot=16384 total=131071\n"
        proof = "engine: XTX joined history layers=80 h2d_bytes=3721134080\n"
        env = dict(PF_KV_SWEEP_PAGES="280", PF_C102_STREAM="1")
        log = start + proof + start + start + proof
        ends = [131071, 40960, 131071]
        self.assertEqual(c.xtx.joined(log, env, completed=ends), 2 * 3721134080)
        for values in [ends[:2], [131071] * 3, [-1, 0, 0], [131072, 40960, 131071]]:
            with self.assertRaises(ValueError):
                c.xtx.joined(log, env, completed=values)

    def test_cached_and_cancelled_counts(self):
        def row(cache):
            return dict(tokens=80, timings=dict(cache_n=cache, prompt_n=80-cache, rounds=1,
                                             predicted_n=1),
                        usage=dict(prompt_tokens=80, prompt_tokens_details=dict(cached_tokens=cache),
                                   completion_tokens=1, total_tokens=81))

        records = [dict(case="overflow"), row(0), row(73), row(0)]
        answers = [dict(seed=1, prompt_n=80, ids=ids) for ids in [[3], [6], [], [3]]]
        rounds = [dict(seed=1, prompt_n=80, pos=79) for i in range(3)]
        c.check_tokens(records, answers, rounds, 128)
        for group, i, change in [(0, 2, {"tokens": 73}), (1, 2, {"ids": [8]}),
                                 (1, 3, {"ids": [5]}), (2, 1, {"pos": 78})]:
            with self.assertRaises(ValueError):
                data = deepcopy([records, answers, rounds])
                data[group][i].update(change)
                c.check_tokens(*data, 128)


if __name__ == "__main__":
    unittest.main()
