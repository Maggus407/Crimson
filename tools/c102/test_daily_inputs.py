import json
from pathlib import Path
import unittest

import daily_inputs as inputs


class TestDailyInputs(unittest.TestCase):
    def test_hash_inventory(self):
        rows = json.loads(Path(inputs.__file__).with_name("daily_hashes.json").read_bytes())
        self.assertEqual(len(rows), 45)
        for task in inputs.TASKS:
            for size in inputs.CHAT:
                for repeat in range(3):
                    entry = inputs.fixture(task, size, repeat)
                    keys = {"input_ids", "request"}
                    if task != "chat":
                        keys.add("source")
                    self.assertEqual(set(entry), keys)
                    for digest in entry.values():
                        self.assertRegex(digest, r"^[a-f0-9]{64}$")
        for key in ("request", "input_ids"):
            self.assertEqual(len({entry[key] for entry in rows.values()}), len(rows))

    def test_exact_conversations(self):
        for size in inputs.CHAT:
            for repeat in range(3):
                req = inputs.request("chat", size, repeat)
                self.assertEqual(req["seed"], 42)
                self.assertEqual(req["temperature"], 0)
                self.assertEqual(req["max_tokens"], 256)
                self.assertFalse(req["cache_prompt"])
                self.assertFalse(req["chat_template_kwargs"]["enable_thinking"])
                self.assertEqual([x["role"] for x in req["messages"]], ["user", "assistant"] * 2 + ["user"])
                self.assertEqual(req["messages"][0]["content"].count("filed observation"), inputs.CHAT[size][0])
                self.assertIn(inputs.QUESTIONS[repeat], req["messages"][-1]["content"])

    def test_source_required(self):
        for task in ("python", "english"):
            for bad in (None, b"", b"almost the right prompt"):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    inputs.request(task, 250000, 1, bad)
        with self.assertRaises(ValueError):
            inputs.request("chat", 2048, 2, b"unexpected")
        for case in (("chat", 2048, -1), ("chat", 2048, 3), ("chat", 2049, 0), ("en", 2048, 0)):
            with self.assertRaises(ValueError):
                inputs.request(*case)

    def test_cut_boundaries(self):
        lines = [f"record {i}\n" for i in range(4000)]
        text = "".join(lines)
        for size in (2048, 8192, 65024):
            self.assertEqual(inputs.shorten(size, text), text)
        for size, skip, pad in ((128000, 141, 30), (250000, 553, 22)):
            expected = lines[:2999] + ["record 2999" + " ." * pad + "\n"] + lines[3000 + skip:]
            self.assertEqual(inputs.shorten(size, text), "".join(expected))
            with self.assertRaises(ValueError):
                inputs.shorten(size, "short\n")


if __name__ == "__main__":
    unittest.main()
