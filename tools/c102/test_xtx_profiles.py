import shlex
import unittest

import xtx_profiles as x


def example(ctx=1048576, reference=False):
    p = x.profile(ctx, reference)
    return dict(ctx=ctx, env=dict(p["env"], AMD_ENGINE_MODEL="test", AMD_ENGINE_DEVICE="7900 XTX"),
                command=["crimson-server", *p["args"], "--port", "1", "--round-log", "r",
                         "--test-token-log", "t"])


class TestXtxProfiles(unittest.TestCase):
    def test_commands_use_exact_settings_and_separate_planning_from_load(self):
        for ctx in x.CONTEXTS:
            p = x.profile(ctx)
            for mode in ("plan", "serve"):
                words = shlex.split(x.command(p, mode))
                split = words.index("./crimson-server")
                self.assertEqual(words[0], "env")
                self.assertEqual(dict(item.split("=", 1) for item in words[1:split]), p["env"])
                expected = list(p["args"])
                if mode == "plan":
                    expected.remove("--preload")
                    expected.append("--print-plan")
                self.assertEqual(words[split + 1:], expected)
            self.assertEqual(p, x.profile(ctx))
        with self.assertRaises(ValueError):
            x.command(p, "")

    def test_short_profiles_avoid_host_and_history_flags(self):
        for ctx in (65536, 131072):
            for reference in (True, False):
                p = x.profile(ctx, reference)
                self.assertNotIn("--experimental-context", p["args"])
                self.assertNotIn("--kv-hot", p["args"])
                self.assertNotIn("PF_C102_STREAM", p["env"])
                self.assertNotIn("CRIMSON_EK", p["env"])
                self.assertEqual(not reference, "PF_XTX_ATTN" in p["env"])
                raw = example(ctx, reference)
                raw["settings"] = raw.pop("env")
                x.check_manifest(raw, p)

    def test_separate_capacity_and_reference(self):
        with self.assertRaises(ValueError):
            x.profile(1000000)
        for ctx, old_ring, pages in ((524288, "90112", "280"), (1048576, "65536", "512")):
            before, after = x.profile(ctx, True), x.profile(ctx)
            self.assertEqual(before["env"]["PF_KV_SWEEP_PAGES"], "280")
            self.assertEqual(after["env"]["PF_KV_SWEEP_PAGES"], pages)
            self.assertIn(old_ring, before["args"])
            self.assertIn("--host-expert-layers", before["args"])
            self.assertNotIn("PF_C102_OVERLAY", before["env"])
            self.assertIn("16384", after["args"])
            self.assertIn("--auto-host-experts", after["args"])
            for p in (before, after):
                self.assertEqual("--confirm-context" in p["args"], ctx == 1048576)
            x.check_manifest(example(ctx), after)
            with self.assertRaises(ValueError):
                x.check_manifest(example(ctx, True), after)

    def test_independent_results_and_reject_drift(self):
        p = x.profile(1048576)
        for change in (
                lambda m: m.update(ctx=524288),
                lambda m: m["env"].update(PF_C102_STREAM="0"),
                lambda m: m["env"].update(PF_TRACE="1"),
                lambda m: m["env"].update(AMD_ENGINE_DEVICE="other"),
                lambda m: m["command"].extend(["--port", "2"]),
                lambda m: m["command"].pop(),
                lambda m: m["command"].remove("--auto-host-experts")):
            raw = example()
            change(raw)
            with self.assertRaises(ValueError):
                x.check_manifest(raw, p)
        self.assertEqual(p, x.profile(1048576))
