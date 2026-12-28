"""MG10/11 CPU fixtures only. No tensor-parallel execution in the Rust decoder."""

import math
import random
import struct
import unittest


def groups(keys, values, ranks, interleaved):
    """Query groups are contiguous. The interleaved fixture uses key = value % keys."""
    if min(keys, values, ranks) < 1 or keys % ranks or values % keys:
        raise ValueError("whole KV groups required")
    per_rank = keys // ranks
    return [
        [
            v
            for v in range(values)
            if (v % keys if interleaved else v // (values // keys)) // per_rank == r
        ]
        for r in range(ranks)
    ]


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def ffn(x, gate, up, down, channels):
    """Column-split gate/up and the matching rows of the down projection."""
    out = [0.0] * len(x)
    for i in channels:
        g = f32(math.fsum(a * b for a, b in zip(x, gate[i], strict=True)))
        u = f32(math.fsum(a * b for a, b in zip(x, up[i], strict=True)))
        act = f32(g / (1 + math.exp(-g)) * u)
        for j, w in enumerate(down[i]):
            out[j] = f32(out[j] + f32(w * act))
    return out


def dispatch(tokens, owners, topk):
    """Keep the original token and top-k slot order for exact recombination."""
    buckets = [[], []]
    for row, routes in enumerate(tokens):
        if len(routes) != topk or len({e for e, _ in routes}) != topk:
            raise ValueError("missing or duplicate route")
        for slot, (expert, weight) in enumerate(routes):
            if (
                not 0 <= expert < len(owners)
                or owners[expert] not in (0, 1)
                or not math.isfinite(weight)
            ):
                raise ValueError("invalid expert or weight")
            buckets[owners[expert]].append((row, slot, expert, weight))
    return buckets


def gather(buckets, count, topk):
    ordered = [[None] * topk for _ in range(count)]
    for bucket in buckets:
        for i, k, e, w in bucket:
            if not (0 <= i < count and 0 <= k < topk) or ordered[i][k] is not None:
                raise ValueError("invalid or duplicate slot")
            ordered[i][k] = (e, w)
    if any(None in row for row in ordered):
        raise ValueError("lost expert output")
    return ordered


class Oracle(unittest.TestCase):
    def test_heads(self):
        self.assertEqual(groups(2, 16, 2, False), [list(range(8)), list(range(8, 16))])
        self.assertEqual(
            groups(16, 32, 2, True),
            [
                list(range(8)) + list(range(16, 24)),
                list(range(8, 16)) + list(range(24, 32)),
            ],
        )
        for shape in ((3, 16, 2), (2, 15, 2), (2, 16, 3), (0, 16, 2)):
            with self.assertRaises(ValueError):
                groups(*shape, False)

    def test_dense_ffn(self):
        gen = random.Random(110)

        def row():
            return [f32(gen.uniform(-0.2, 0.2)) for _ in range(32)]

        x = row()
        gate, up, down = ([row() for _ in range(512)] for _ in range(3))
        left = ffn(x, gate, up, down, range(256))
        right = ffn(x, gate, up, down, range(256, 512))
        merged = [f32(a + b) for a, b in zip(left, right, strict=True)]
        full = ffn(x, gate, up, down, range(512))
        for col in range(len(x)):
            expected = 0
            for i in range(512):
                g = sum(x[j] * gate[i][j] for j in range(len(x)))
                u = sum(x[j] * up[i][j] for j in range(len(x)))
                expected += down[i][col] * u * g / (1 + math.exp(-g))
            self.assertAlmostEqual(expected, full[col], delta=1e-6)
            self.assertAlmostEqual(expected, merged[col], delta=1e-6)

    def test_experts(self):
        tokens = [
            [((row + slot * 7) % 256, 0.125) for slot in range(8)] for row in range(129)
        ]
        for owners in [
            [0] * 256,
            [1] * 256,
            [e % 2 for e in range(256)],
            [0] * 255 + [1],
        ]:
            a, b = dispatch(tokens, owners, 8)
            self.assertEqual(len(a) + len(b), 129 * 8)
            self.assertEqual(gather([b[::-1], a[::-1]], 129, 8), tokens)
            with self.assertRaises(ValueError):
                gather([(a + b)[1:]], 129, 8)
            with self.assertRaises(ValueError):
                gather([a, b, a + b], 129, 8)
        with self.assertRaises(ValueError):
            dispatch([[(7, 0.125)] * 8], [0] * 256, 8)


if __name__ == "__main__":
    unittest.main()
