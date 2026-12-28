"""Exercise the two process arrangements without starting a GPU or a listener."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from http_agents import exercise, program
from http_lab import save
from http_report import rows


class Agents(unittest.TestCase):
    def test_command_lines(self):
        with patch("http_agents.socket.socket") as sock:
            sock.return_value.__enter__.return_value.getsockname.return_value = (
                "127.0.0.1",
                1234,
            )
            for device in [0, 1]:
                port, cmd, env = program("stock", Path("logs"), "1024", "20", device)
                self.assertEqual(port, 1234)
                self.assertEqual(cmd[-2:], ["--device", str(device)])
                self.assertEqual(env["PF_MAX_TOK"], "1024")
            _, cmd, _ = program("replica", Path("logs"), "1024", "20", 1)
            self.assertNotIn("--layer-cut", cmd)
            self.assertNotIn("--device", cmd)
            self.assertIn("replica", cmd)

    def test_both_arrangements_drain(self):
        for ports in [[1], [1, 2]]:
            state = dict.fromkeys(ports, True)
            counts = {
                "long": 256,
                "short": 64,
                "decode": 256,
                "interrupt": 0,
                "warm": 3,
                "follow": 3,
                "warm1": 3,
                "warm2": 4,
            }

            def small(port, path, post=False, state=state):
                if post:
                    self.assertEqual(path, "/unload")
                    state[port] = False
                return {"pending": 0, "loaded": state[port]}

            def query(port, base, tag, payload, state=state):
                self.assertTrue(state[port])
                save(base / "sent.jsonl", {"port": port, "case": tag})
                return {
                    "timings": {"predicted_n": payload},
                    "cancelled": tag == "interrupt",
                }

            with tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                with patch.object(Path, "read_text", return_value=json.dumps(counts)):
                    exercise(ports, base, query, small, save)
                self.assertFalse(any(state.values()))
                self.assertEqual([x["tokens"] for x in rows(base, "duo")], [512] * 5)
                self.assertEqual([x["tokens"] for x in rows(base, "agents")], [576] * 3)
                jobs = rows(base, "sent")
                self.assertEqual(len(jobs), 27)
                self.assertEqual(
                    Counter(j["port"] for j in jobs if j["case"].startswith("duo")),
                    Counter(ports * (10 // len(ports))),
                )


if __name__ == "__main__":
    unittest.main()
