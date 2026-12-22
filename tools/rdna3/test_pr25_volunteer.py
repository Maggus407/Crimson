"""Private preview tests. No device discovery or model processing."""

import contextlib
import copy
import io
import subprocess
import tempfile
import unittest
from pathlib import Path

from pr25_io import encode, read
from pr25_profiles import GIB
from pr25_volunteer import checked, fixture, redacted, replay


class Volunteer(unittest.TestCase):
    def setUp(self):
        target = "rx7900xtx"
        row = fixture(target)
        s = {"name": "AMD Radeon RX 7900 XTX (RADV SECRET)", "ram": 32 * GIB, "version": 1, "cap_bytes": None}
        for n, index, size in (("device", 0, 23 * GIB), ("bar", 2, GIB // 4), ("host", 1, 16 * GIB)):
            s[n] = {
                "index": index,
                "size": size,
                "budget": size - 1,
                "usage": 42,
                "free": 32,
                "private": "SECRET",
            }
        session = {"physical": target, "mode": "quick", "paged": False, "build": "a" * 64, "pci": "SECRET"}
        r = {
            "id": row["id"],
            "physical": target,
            "status": "PASS",
            "disk_hit": True,
            "evidence": "GPU",
            "profile": {"driver": 123, "path": "SECRET"},
            "reason": "SECRET",
        }
        self.clean = redacted(session, row, r, {"snapshot": s, "fits": True})

    def test_allowed_fields_and_snapshot_only(self):
        text = encode(self.clean)
        self.assertNotIn("SECRET", text)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root / "incoming.json"
            path.write_text(text)
            with contextlib.redirect_stdout(io.StringIO()):
                replay(path, root / "out")
            self.assertEqual(list((root / "out").iterdir()), [root / "out/snapshot-v1.json"])
            self.assertEqual(read(root / "out/snapshot-v1.json"), self.clean["snapshot"])
            for raw in ('{"schema":1,"schema":1}', "a" * 8193):
                path.write_text(raw)
                self.assertRaises(ValueError, replay, path, root / "bad")

    def test_reject_unknown_nested_and_unbounded_fields(self):
        for path, bad in (
            ("host", "secret"),
            ("reason", "raw log"),
            ("profile", "custom"),
            ("build", "invalid"),
            ("driver", True),
            ("driver", -1),
            ("snapshot.version", True),
            ("snapshot.uuid", "secret"),
            ("snapshot.ram", 1 << 60),
            ("snapshot.device.pci", "secret"),
            ("snapshot.host.usage", 1 << 54),
            ("snapshot.host.index", 50),
            ("snapshot.device.index", True),
            ("snapshot.bar.size", 0),
            ("snapshot.name", "AMD Radeon RX 7800 XT"),
            ("id", "gpu/unknown/0/q8/unload-reload"),
        ):
            value = copy.deepcopy(self.clean)
            names = path.split(".")
            dest = value
            for key in names[:-1]:
                dest = dest[key]
            dest[names[-1]] = bad
            with self.subTest(path=path):
                self.assertRaises(ValueError, checked, value)

    def test_default_and_incomplete_user_consent(self):
        script = Path(__file__).resolve().parents[2] / "crimson-hardware-validation.sh"
        default = subprocess.run([script], capture_output=True, check=True, text=True)
        self.assertIn("No GPU was opened", default.stdout)
        for args in (["short"], ["matrix"], ["short", "--physical", "rx7800xt", "--mode", "quick"]):
            result = subprocess.run([script, *args], capture_output=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn(b"Vulkan selection", result.stderr)


if __name__ == "__main__":
    unittest.main()
