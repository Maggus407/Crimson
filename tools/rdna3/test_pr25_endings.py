"""An intentional text stop can never qualify as a normal reference probe."""

import json
import struct
import tempfile
import unittest
from pathlib import Path

from pr25_endings import choose_stop, verify_text
from pr25_evidence import VOCAB, Probe
from pr25_faults import controls


class Endings(unittest.TestCase):
    def test_only_confirmed_stop_can_read_cancelled_output(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "0.probe"
            meta = {
                "version": 3,
                "cancelled": True,
                "eog": False,
                "logits": VOCAB,
                "prompt": 1,
                "output": 1,
                "reused": 0,
            }

            def write():
                blob = json.dumps(meta).encode()
                path.write_bytes(
                    b"PR25EV03"
                    + struct.pack("<I", len(blob))
                    + blob
                    + struct.pack("<II", 13, 77)
                    + bytes(4 * VOCAB)
                )

            write()
            self.assertRaises(ValueError, Probe.load, path)
            self.assertRaises(ValueError, Probe.matched_stop, path, "length")
            self.assertTrue(Probe.matched_stop(path, "stop").meta["cancelled"])
            meta["eog"] = True
            write()
            self.assertRaises(ValueError, Probe.matched_stop, path, "stop")
            meta["cancelled"] = False
            write()
            self.assertRaises(ValueError, Probe.matched_stop, path, "stop")
            self.assertTrue(Probe.load(path).meta["eog"])

    def test_choose_real_multi_token_stop(self):
        chunks = ["red", " tree", " blue", " lake", " cloud", " mountain", " sky", " rain", " leaf", " lake"]
        data = choose_stop(chunks)
        self.assertGreaterEqual(data["count"], 2)
        self.assertEqual("".join(chunks).split(data["text"], 1)[0], data["visible"])
        verify_text(data, chunks)
        self.assertRaises(ValueError, verify_text, dict(data, visible="wrong"), chunks)
        self.assertRaises(ValueError, choose_stop, ["x"] * 12)

    def test_additional_ids_do_not_replace_sampling(self):
        old = list(controls(True))
        new = list(controls(True, endings=True))
        self.assertEqual(new[: len(old)], old)
        self.assertEqual([r["id"] for r in new[len(old) :]], ["fault/http/stop", "fault/http/eos"])
        self.assertEqual(len({x["id"] for x in new}), 10)
