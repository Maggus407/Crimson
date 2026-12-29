import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import check_xtx as x


class PairedXtx(unittest.TestCase):
    def test_directory_lifetime(self):
        plan = dict(layers=list(range(4)), buffers=dict(prefill=804482048))
        env = dict(CRIMSON_EK_DIRECTORY="1")
        start = "engine: fixed expert directory offset=804416512 bytes=24576 host_layers=4\n"
        stop = "engine: fixed expert directory switches=15 local=true\n"
        good = start + stop
        self.assertEqual(x.directory(good, env, plan), 15)
        self.assertEqual(x.directory(good.replace("15 local=true", "0 local=false"), env, plan), 0)
        self.assertEqual(x.directory("", {}, plan), 0)
        for log in ["", start, stop, good + stop, good.replace("24576", "24575"),
                    good.replace("15 local", "14 local"), good.replace("host_layers=4", "host_layers=5"),
                    good.replace("804416512", "804416768")]:
            with self.assertRaises(ValueError):
                x.directory(log, env, plan)
        with self.assertRaises(ValueError):
            x.directory(good, {}, plan)

    def test_code_tail_charged_once_after_the_existing_indexer(self):
        plan = dict(ctx=1048576, hot=16384, layers=list(range(6)),
                    buffers=dict(sweep_tail=1132855296, decoder_including_kv=2349461504,
                                 kv=934303744, host_kv=12549357568, slot_bytes=109669120,
                                 slots_per_cache=2048))
        env = dict(PF_KV_SWEEP_PAGES="512", PF_C102_OVERLAY="1", CRIMSON_XTX_CODE="1",
                   CRIMSON_EK_TAIL="1", CRIMSON_EK_DIRECTORY="1", CRIMSON_EK="adaptive")
        log = ("sweep layout requested_pages=512 effective_pages=512 pool_bytes=1140850688 "
               "owner=1982222336 k=0..570425344 v=570425344..1140850688 "
               "indexer=1147535360 ring=16384 copy=queue-eligible\n"
               "engine: KV tail start=849367040 capacity=1132855296 "
               "groups=664 payload=1131413504\n")
        self.assertEqual(x.overlay(log, env, plan), 664)
        for bad in [dict(env, CRIMSON_XTX_CODE="0"), dict(env, CRIMSON_EK_TAIL="0")]:
            with self.assertRaises(ValueError):
                x.overlay(log, bad, plan)
        for bad in [log.replace("664", "568"), log.replace("1982222336", "1818644480")]:
            with self.assertRaises(ValueError):
                x.overlay(bad, env, plan)
        plan["buffers"]["sweep_tail"] -= 96 * 1703936
        with self.assertRaises(ValueError):
            x.overlay(log, env, plan)

    def test_tail_control_and_overflow(self):
        plan = dict(ctx=524288, hot=32768, layers=list(range(4)),
                    buffers=dict(sweep_tail=311951360, decoder_including_kv=1450000000,
                                 kv=11*(32768*1088+33556480), host_kv=11*524288*1088,
                                 slot_bytes=202033920, slots_per_cache=4096))
        env = dict(PF_KV_SWEEP_PAGES="280", PF_C102_OVERLAY="1",
                   CRIMSON_EK_DIRECTORY="1", CRIMSON_EK="adaptive")
        start = ("sweep layout requested_pages=280 effective_pages=280 pool_bytes=623902720 "
                 "owner=1004032000 k=0..311951360 v=311951360..623902720 "
                 "indexer=668467200 ring=32768 copy=queue-eligible\n")
        tail = ("engine: KV tail start=692080640 capacity=311951360 "
                "groups=183 payload=311820288\n")
        self.assertEqual(x.overlay(start, env, plan), 0)
        with self.assertRaises(ValueError):
            x.overlay(start + tail, env, plan)
        env["CRIMSON_EK_TAIL"] = "1"
        self.assertEqual(x.overlay(start + tail, env, plan), 183)
        self.assertEqual(x.overlay(start + tail, dict(env, CRIMSON_EK="move128"), plan), 183)
        for key, value in [("CRIMSON_EK_DIRECTORY", "0"), ("CRIMSON_EK", "fixed")]:
            with self.assertRaises(ValueError):
                x.overlay(start + tail, dict(env, **{key: value}), plan)
        for log in [start, tail, start + tail.replace("183", "184"),
                    start + tail.replace("080640", "080639"),
                    start.replace("1004032000", "1004032001") + tail]:
            with self.assertRaises(ValueError):
                x.overlay(log, env, plan)

    def test_short_overlay_endpoints(self):
        for ctx, width, hot, pages, layers, slots, expected in [
            (524288, 61440, 16384, 280, 4, 4096, 287),
            (1048576, 105472, 32768, 512, 6, 2048, 464),
            (1048576, 105472, 16384, 512, 6, 2048, 568),
        ]:
            env = dict(PF_KV_SWEEP_PAGES=str(pages), PF_C102_OVERLAY="1",
                       CRIMSON_EK_TAIL="1", CRIMSON_EK_DIRECTORY="1", CRIMSON_EK="adaptive")
            index = ctx*64+2048
            plane = pages*2048*544
            ring = hot*1088
            owner = 10*(width*1088+index)
            start = 10*(ring+index)
            capacity = owner-start
            total = 11*(ring+index)
            plan = dict(ctx=ctx, hot=hot, layers=list(range(layers)), buffers=dict(
                kv=total, slot_bytes=1<<27, sweep_tail=capacity, host_kv=ctx*11*1088,
                slots_per_cache=slots, decoder_including_kv=total+capacity+(1<<27)))
            log = (f"sweep layout requested_pages={pages} effective_pages={pages} "
                   f"pool_bytes={plane*2} owner={owner} k=0..{plane} v={plane}..{plane*2} "
                   f"indexer={10*width*1088} ring={hot} end\n"
                   f"engine: KV tail start={start} capacity={capacity} groups={expected} "
                   f"payload={expected*1703936}\n")
            self.assertEqual(x.overlay(log, env, plan), expected)
            with self.assertRaises(ValueError):
                x.overlay(log.replace(f"start={start}", f"start={start-256}"), env, plan)

    def test_early_transfer_bounds(self):
        env = dict(CRIMSON_EK="move64")
        log = ("engine: move64 at=128 groups=8 payload_bytes=13631488 directory_bytes=408 wall_us=930\n"
               "engine: move64 applied tokens=512 fixed_hits=8018 hits=8619 copies=8\n")
        self.assertEqual(x.transfers(log, env)["hits"][0][-1], 8)
        for invalid in [log.replace("at=128", "at=127"), log.replace("move64", "move128"),
                        log.replace("groups=8", "groups=9"), log+log.replace("move64","move128")]:
            with self.assertRaises(ValueError):
                x.transfers(invalid, env)

    def test_packed_transfers(self):
        env = dict(CRIMSON_EK="move128", CRIMSON_EK_BATCH_LOG="1", CRIMSON_EK_DIRECTORY="1")
        log = ("engine: move128 at=258 groups=16 payload_bytes=27262976 directory_bytes=792 wall_us=930\n"
               "engine: packed expert routes windows=212 bytes=814080\n"
               "engine: move128 applied tokens=512 fixed_hits=8018 hits=8619 copies=16\n")
        self.assertEqual(x.transfers(log, env)["hits"], [(512, 8018, 8619, 16)])
        for old, new in [("16 payload", "15 payload"), ("27262976", "27262975"),
                         ("792", "791"), ("814080", "814081"), ("212", "5")]:
            with self.assertRaises(ValueError):
                x.transfers(log.replace(old, new), env)
        with self.assertRaises(ValueError):
            x.transfers(log, {})

    def test_joined_bytes(self):
        env = dict(PF_KV_SWEEP_PAGES="280", PF_C102_STREAM="1")
        begin = "sweep begin pinned=true pages=280 hot=61440 total=131071\n"
        proof = "engine: XTX joined history layers=80 h2d_bytes=3721134080\n"
        self.assertEqual(x.joined(begin + proof, env), 3721134080)
        for actual in [begin, begin + proof + proof, begin + proof.replace("4080", "4081"),
                       begin + proof.replace("layers=80", "layers=81")]:
            with self.assertRaises(ValueError):
                x.joined(actual, env)
        with self.assertRaises(ValueError):
            x.joined(begin + proof, {})
        self.assertEqual(x.joined(begin, {}), 0)

    def test_missing_and_changed_record(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            hashes = {}
            for name in x.FILES:
                (root / name).write_bytes(b"")
                hashes[name] = hashlib.sha256(b"").hexdigest()
            seal = root / "success.json"
            seal.write_text(json.dumps(dict(swapout=0, hashes=hashes)))
            self.assertEqual(x.verify_files(root), 0)
            (root / "tokens.jsonl").write_text("1")
            with self.assertRaises(ValueError):
                x.verify_files(root)
            del hashes["tokens.jsonl"]
            seal.write_text(json.dumps(dict(swapout=0, hashes=hashes)))
            with self.assertRaises(ValueError):
                x.verify_files(root)

    def test_runtime_activation(self):
        plan = dict(x.PROFILE, layers=[], hot=65536, ctx=65536, weights=dict(host=0),
                    snapshot=dict(name="Radeon RX 7900 XTX"))
        env = dict(PF_MAX_TOK="2048", PF_BATCH_TOK="8192", PF_XTX_PREFILL="1")
        m = dict(ctx=65536, env=env)
        e = dict(x.ENGINE, ctx=65536, kv_hot=65536, host_expert_layers=0,
                 prefill_batch_tokens=8192, prefill_chunk_tokens=2048)
        log = "engine: released all tracked buffers\n"
        self.assertEqual(x.checks(m, plan, e, log), 0)
        for tag in ("GAP", "D", "W"):
            with self.assertRaises(ValueError):
                x.checks(m, plan, e, log + f"DIAG {tag} probe\n")
        for key, value, line in [
            ("CRIMSON_RECORD_POOL", "once", "crimson: one-shot command reuses=2"),
            ("CRIMSON_GDN_WINDOW", "1", "engine: XTX two-row GDN window enabled"),
            ("CRIMSON_SESSION_MOVE", "1", "engine: moved completed session sequence"),
        ]:
            with self.assertRaises(ValueError):
                x.checks(m, plan, e, log + line)
            env[key] = value
            with self.assertRaises(ValueError):
                x.checks(m, plan, e, log)
            self.assertEqual(x.checks(m, plan, e, log + line), 0)
            del env[key]

    def test_reserve_and_measured_swap(self):
        mib = x.MIB
        d = dict(index=1, size=24576*mib)
        plan = dict(snapshot=dict(device=d, bar=d), buffers=dict(device_keep=3500*mib))
        m = dict(vram_bytes=d["size"], reserve=3136*mib)
        t = dict(mem_info_vram_used=d["size"]-3500*mib, swap=0, resets="0",
                 available=24 << 30, swap_out=8192, power_dpm_force_performance_level="auto",
                 unix_ns=1, temp2_input=75000)
        end = dict(t, unix_ns=2, swap_out=12288)
        health = x.usage(m, plan, [t, end], 1, 12288)
        self.assertEqual(health["measured_swap_kib"], 4)
        self.assertEqual(health["min_free_mib"], 3500)
        for bad in [dict(swap=1), dict(resets="1"), dict(available=(24 << 30)-1),
                    dict(mem_info_vram_used=t["mem_info_vram_used"]+1),
                    dict(power_dpm_force_performance_level="high"), dict(swap_out=0)]:
            with self.assertRaises(ValueError):
                x.usage(m, plan, [t, dict(end, **bad)], 1, 12288)

    def test_parity_before_timing(self):
        identity = (65536, 1, 1, "input", "request")
        evidence = dict(ids=[5], rounds=[1], counters=[1], result=["ok"])
        times = dict.fromkeys(x.TIMES, 1.0)
        good = (identity, evidence, times)

        def result(last, context=131072):
            return dict(ctx=context), ["weights"], [good, last]

        base = result(good)
        fast = result((identity, evidence, dict.fromkeys(x.TIMES, 0.9)))
        with patch.object(x, "read", side_effect=[base, fast]):
            self.assertEqual(x.compare(None, None)["cases"][0]["delta_pct"]["total_ms"], -10)
        bad = [result(good, 65536), result((identity[:-1] + ("other",), evidence, times))]
        for k in evidence:
            bad.append(result((identity, dict(evidence, **{k: [0]}), times)))
        for trial in bad:
            with patch.object(x, "read", side_effect=[base, trial]), self.assertRaises(ValueError):
                x.compare(None, None)


if __name__ == "__main__":
    unittest.main()
