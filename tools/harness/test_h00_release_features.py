"""Verify the exact additive allowlist for the XTX release build."""

import json
import unittest

import h00_release_features as release


def stream(policy, overlap, *, inject=None, omit=None):
    for name in sorted(release.REQUIRED - {omit}):
        features = []
        if policy == "blocking" and name == "gpu":
            features.append("blocking-wait")
        if overlap and name in ("engine", "gpu"):
            features.extend(("kv-overlap", "kv-sweep"))
        if inject and name == inject[0]:
            features.append(inject[1])
        binary = {"cli": "crimson", "server": "crimson-server"}.get(name)
        yield json.dumps({
            "reason": "compiler-artifact",
            "manifest_path": str(release.CRATES / name / "Cargo.toml"),
            "features": features,
            "executable": binary,
            "target": {"name": binary or name, "kind": ["bin" if binary else "lib"]},
        })
    yield json.dumps({"reason": "build-finished", "success": True})


class ReleaseFeatures(unittest.TestCase):
    def test_explicit_combinations_only(self):
        for wait in ("poll", "blocking"):
            for overlap in (False, True):
                result = release.verify(stream(wait, overlap), wait, kv_overlap=overlap)
                self.assertEqual(set(result["features"]), release.REQUIRED)
                with self.assertRaises(SystemExit):
                    release.verify(stream(wait, not overlap), wait, kv_overlap=overlap)
                with self.assertRaises(SystemExit):
                    release.verify(stream(wait, overlap, omit="gpu"), wait, kv_overlap=overlap)
                for extra in [("agent", "native"), ("engine", "kv-replay"), ("gpu", "queue-probe")]:
                    with self.assertRaises(SystemExit):
                        release.verify(stream(wait, overlap, inject=extra), wait, kv_overlap=overlap)
        with self.assertRaises(SystemExit):
            release.verify(stream("blocking", True), "poll", kv_overlap=True)
        with self.assertRaises(SystemExit):
            release.verify(stream("poll", True), "poll")


if __name__ == "__main__":
    unittest.main()
