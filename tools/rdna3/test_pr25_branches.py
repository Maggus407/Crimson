"""An empty RAM shelf still admits a previously committed common disk prefix."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pr25_fault_http import branch_replay, shared_checkpoint


class Branches(unittest.TestCase):
    def test_only_the_best_point_before_divergence_is_eligible(self):
        h = {"point": 14619, "common": 14619, "tokens": 14619, "points": [2048, 14336, 14619]}
        want = shared_checkpoint(h, 14587, 14596)
        self.assertEqual((want["point"], want["common"]), (14336, 14587))
        self.assertEqual(h["point"], 14619)
        other = shared_checkpoint(h, 14336, 14336)
        self.assertEqual(other["point"], 2048)
        self.assertRaises(ValueError, shared_checkpoint, h, 17, 60)

    def test_replay_resets_ram_and_requires_disk(self):
        c = SimpleNamespace(n=5, root=Path("first"))
        p = object()
        h = {"point": 14336}
        with patch("pr25_fault_http.publish") as mark, patch("pr25_fault_http.check_hit") as check:
            with patch.object(c, "send", create=True, return_value=(p, {}, {})) as send:
                branch_replay(c, {}, p, {}, h)
            mark.assert_called_once_with(c.root / "5.reset", "fresh\n")
            send.assert_called_once_with("right-independent", {})
            self.assertEqual(check.call_count, 2)
            for args in check.call_args_list:
                self.assertIs(args.args[2], h)
