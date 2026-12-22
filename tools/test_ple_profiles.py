import hashlib
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import ple_profiles as ple


class Profiles(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.table = self.root / "table"
        self.table.write_bytes(b"good")

    def get(self, fn):
        return ple.fetch(self.root, (), fn, hashlib.sha256(b"good").hexdigest(), 4)

    def test_cli_path_formats(self):
        for prefix in ("", "path="):
            with patch("subprocess.check_output", return_value=f"{prefix}{self.table}\n"):
                self.assertEqual(ple.download(self.root), self.table)

    def test_cache_hit_is_offline(self):
        self.assertEqual(ple.fetch(self.root, [self.table], self.fail, ple.digest(self.table), 4), self.table)

    def test_aborted_download_releases_lock(self):
        with self.assertRaises(InterruptedError):
            self.get(lambda _: (_ for _ in ()).throw(InterruptedError()))
        self.assertEqual(self.get(lambda _: self.table), self.table)

    def test_concurrent_fetch(self):
        def nested(_):
            with self.assertRaises(BlockingIOError):
                self.get(self.fail)
            return self.table

        self.get(nested)

    def test_same_name_changed_content_and_missing(self):
        calls = []

        def invalid(root):
            calls.append(root)
            return self.table

        for missing in (False, True):
            self.table.write_bytes(b"fake")
            if missing:
                self.table.unlink()
            calls.clear()
            with self.assertRaises(ValueError):
                self.get(invalid)
            self.assertEqual(len(set(calls)), 2)

    @patch.dict(os.environ, AMD_ENGINE_NGRAM="bad")
    def test_override_is_child_only(self):
        for arm in ple.PROFILES:
            args, env = ple.options(arm, None if arm == "A" else self.table)
            self.assertNotIn("AMD_ENGINE_NGRAM", env)
            self.assertEqual(bool(args), arm != "A")
        self.assertEqual(os.environ["AMD_ENGINE_NGRAM"], "bad")
        for arm, path in [("A", self.table), ("B", None), ("C", None)]:
            with self.assertRaises(ValueError):
                ple.options(arm, path)

    def test_profile_bounds_and_identity(self):
        for arm, (source, fmt, stride) in ple.PROFILES.items():
            n = ple.ROWS * stride
            v = {
                "source": source,
                "format": fmt,
                "row_bytes": stride,
                "bytes": n,
                "offset": 192,
                "mapped_bytes": n + 192,
                "file_sha256": ple.SHA,
            }
            ple.validate(arm, v)
            for change in ({"mapped_bytes": n + 191}, {"row_bytes": 0}, {"format": "F16"}):
                with self.assertRaises(ValueError):
                    ple.validate(arm, v | change)
            if arm == "B":
                with self.assertRaises(ValueError):
                    ple.validate(arm, v | {"file_sha256": "0" * 64})


class Comparison(unittest.TestCase):
    def test_pairs_require_unique_matching_prompts(self):
        from ple_compare import cases, pair

        self.assertEqual(len(list(cases())), 110)
        a = {"key": "k", "kind": "json", "arm": "A", "prompt_sha256": "hash"}
        b = a | {"arm": "B"}
        self.assertEqual(len(list(pair([b, a]))), 1)
        for rows in ([a], [a, a, b], [a, b | {"prompt_sha256": "other"}]):
            with self.assertRaises(ValueError):
                list(pair(rows))

    def test_json_types_and_extra_calls(self):
        from ple_cases import judge

        self.assertFalse(judge("json", {}, {"key": 1}, {"content": '{"key":true}'}))
        self.assertFalse(judge("reason", {}, 1, {"content": "1", "tool_calls": [{}]}))


if __name__ == "__main__":
    unittest.main()
