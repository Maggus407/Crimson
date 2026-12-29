import shlex
import unittest

import xtx_profiles as x


def example(ctx=1048576, reference=False, **kwargs):
    p = x.profile(ctx, reference, **kwargs)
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

    def test_daily_keeps_the_automatic_policy_and_does_not_change_old_commands(self):
        for ctx in (65536, 131072, 262144):
            p = x.profile(ctx, daily=True)
            regular = x.profile(131072)
            self.assertEqual(p["env"], dict(regular["env"], CRIMSON_XTX_DAILY="1", ATTN_SCORE_WIN="1"))
            self.assertEqual(p["args"], ["--offline", "--device", "7900 XTX", "--ctx", str(ctx),
                                         "--kv", "q8", "--seqs", "1", "--preload", "--host", "127.0.0.1"])
            x.check_manifest(example(ctx, daily=True), p)
            for flag in ("reference", "code"):
                with self.assertRaises(ValueError):
                    x.profile(ctx, daily=True, **{flag: True})
        for ctx in (65535, 262143, 524288, 1048576):
            with self.assertRaises(ValueError):
                x.profile(ctx, daily=True)
        with self.assertRaises(ValueError):
            x.profile(262144)
        with self.assertRaises(ValueError):
            x.check_manifest(example(131072), x.profile(131072, daily=True))

    def test_daily_projector_is_one_literal_argument_for_both_commands(self):
        path = "model dir/a'b $(echo x).gguf"
        p = x.profile(262144, daily=True, mmproj=path)
        x.check_manifest(example(262144, daily=True, mmproj=path), p)
        with self.assertRaises(ValueError):
            x.check_manifest(example(262144, daily=True, mmproj="other"), p)
        for mode in ("plan", "serve"):
            words = shlex.split(x.command(p, mode))
            self.assertEqual(words[words.index("--mmproj") + 1], path)
            self.assertEqual("--print-plan" in words, mode == "plan")
            self.assertEqual("--preload" in words, mode == "serve")
        for invalid in ("", "--model", "p\nq", "p\rq", "p\x00q"):
            with self.assertRaises(ValueError):
                x.profile(131072, daily=True, mmproj=invalid)
        with self.assertRaises(ValueError):
            x.profile(131072, mmproj=path)

    def test_code_requires_the_1m_candidate_and_exact_settings(self):
        for ctx in x.CONTEXTS:
            with self.assertRaises(ValueError):
                x.profile(ctx, True, code=True)
            if ctx != 1048576:
                with self.assertRaises(ValueError):
                    x.profile(ctx, code=True)
        old = x.profile(1048576)
        new = x.profile(1048576, code=True)
        self.assertNotIn("CRIMSON_XTX_CODE", old["env"])
        self.assertEqual(new["env"], dict(old["env"], CRIMSON_XTX_CODE="1"))
        self.assertEqual(old["args"][old["args"].index("--spec") + 1], "2")
        args = list(old["args"])
        args[args.index("--spec") + 1] = "3"
        pos = args.index("--host")
        args[pos:pos] = ["--margins", "0.5,1,2"]
        self.assertEqual(new["args"], args)
        x.check_manifest(example(code=True), new)
        for raw, expected in [(example(), new), (example(code=True), old)]:
            with self.assertRaises(ValueError):
                x.check_manifest(raw, expected)
        for mode in ("plan", "serve"):
            cmd = shlex.split(x.command(new, mode))
            self.assertIn("CRIMSON_XTX_CODE=1", cmd)
            self.assertEqual(cmd[cmd.index("--margins") + 1], "0.5,1,2")
            self.assertEqual("--print-plan" in cmd, mode == "plan")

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
