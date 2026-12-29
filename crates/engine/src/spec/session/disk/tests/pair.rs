//! Both prompts cross a 4K Q8 ring. Compare against a continuously loaded
//! decoder, including the first logits of an extension and of a retry.
use super::*;
use std::io::Read;

struct History {
    head: Stored,
    blocks: Vec<u8>,
}

impl History {
    fn restore(
        &self,
        d: &mut Decoder,
        s: &mut Session,
        ids: &[u32],
        pinned: Option<usize>,
        corrupt: bool,
    ) -> DiskImport {
        let point = self.head.reach(ids) as u32;
        assert!(point > 4096);
        let mut data = self.blocks.as_slice();
        let result = s
            .disk_restore_beside(d, &self.head, point, 0, pinned, |b| {
                data.read_exact(b).unwrap();
                !corrupt || !data.is_empty()
            })
            .unwrap();
        if result == DiskImport::Busy {
            assert_eq!(data.len(), self.blocks.len());
        } else {
            assert!(data.is_empty());
        }
        result
    }
}

#[test]
#[ignore = "requires an admitted dual Q8 decoder on the selected GPU"]
fn two_seats_survive_a_corrupt_neighbor() {
    roundtrip(false);
}

#[test]
#[ignore = "requires an admitted dual Q8 decoder on the selected GPU"]
fn fixed_pair_reuses_one_transfer_block() {
    roundtrip(true);
}

// Exercise the constrained path with real tiered planes small enough for a
// developer test. Leave production eligibility and both memory floors intact.
fn fixed_budget(gpu: &gpu::Gpu, ple: u64) -> crate::budget::MirrorBudget {
    use crate::budget::{Cost, Snapshot};
    use crate::decode::{DISK_BLOCK, HOST_KEEP, checkpoint_capacity, resident_host_bytes};
    let c = Cost {
        host_kv: resident_host_bytes(32768, 4096, true, 2),
        host_keep: HOST_KEEP,
        checkpoints: checkpoint_capacity(2),
        reserve: 1 << 30,
        mirror_seats: 2,
        mirror_staging: DISK_BLOCK,
        ple,
        ..Cost::default()
    };
    let mut snap = Snapshot::read(gpu, None).unwrap();
    let heap = &mut snap.raw[2];
    heap.budget = heap.budget.min(heap.usage + c.host_kv + (3 << 30));
    let plan = crate::weights::Plan {
        placements: vec![],
        arenas: vec![],
    };
    let a = c.price(plan, Vec::new(), &snap).unwrap();
    let m = a.fixed_mirror().expect("constrained admission");
    assert_eq!(m.staging, DISK_BLOCK);
    m
}

fn roundtrip(fixed: bool) {
    let w = model::Weights::open(gguf::locate::model_path()).unwrap();
    let gpu = gpu::Gpu::new().unwrap();
    let (dw, _) = crate::weights::load(&gpu, &w.model, 1 << 30).unwrap();
    let open = || {
        let mirror = fixed.then(|| fixed_budget(&gpu, w.ngram.bytes));
        let mut d = Decoder::with_seqs_budget(
            &gpu,
            &dw,
            32768,
            w.cfg.rms_eps,
            w.cfg.rope_freq_base as f32,
            false,
            true,
            4096,
            false,
            2,
            mirror,
        )
        .unwrap();
        if let Some(m) = mirror {
            m.check_before_pin(&gpu).unwrap();
            let h = d.host_cache_memory();
            assert_eq!(
                h.total_bytes,
                h.resident_kv_bytes + m.checkpoints + m.staging
            );
            assert_eq!(h.budget_bytes, Some(h.total_bytes));
        } else {
            d.set_host_cache_budget(Some(2 << 30)).unwrap();
        }
        let s = Session::for_decoder(&d);
        (d, s)
    };
    let run = |dec: &mut Decoder, s: &mut Session, ids: &[u32]| {
        let cfg = Config {
            n: 24,
            depth: Depth::SERVING,
            params: SampleParams::greedy(),
            eog: &[],
            tamper: None,
            first_logits: true,
            prompt_window: true,
            prefill: true,
            ckpt_every: 2048,
            ckpt_gen: 0,
            park: 0,
            on_tokens: None,
            cancel: None,
            round_log: false,
            suffix: None,
            images: &[],
        };
        generate_in(&w, dec, s, ids, None, cfg).unwrap()
    };
    let a: Vec<_> = (0..6811).map(|i| (i * 37 + 5) % 31007).collect();
    let b: Vec<_> = (0..5783).map(|i| (i * 91 + 11) % 29003).collect();
    let prime = |d: &mut Decoder, s: &mut Session| {
        let answer = run(d, s, &a);
        run(d, s, &b);
        assert_eq!((s.resident(), s.parked()), (2, 0));
        if fixed {
            // Resume from the prompt checkpoint. Only the normal layout
            // retains a second checkpoint after the generated answer.
            [a.as_slice(), &[18, 19, 20, 21]].concat()
        } else {
            [a.as_slice(), &answer.tokens, &[18, 19, 20, 21]].concat()
        }
    };
    let (mut d, mut s) = open();
    let more = prime(&mut d, &mut s);
    let want_a = run(&mut d, &mut s, &more);
    let want_b = run(&mut d, &mut s, &b);
    s.destroy(&mut d);
    d.destroy();

    let (mut d, mut s) = open();
    assert_eq!(prime(&mut d, &mut s), more);
    let mut files = Vec::new();
    s.disk_visit(&mut d, |s, d, rank| {
        let head = s.disk_live(d, 4096)?.unwrap();
        if fixed {
            assert_eq!(head.points.len(), 1);
            assert_eq!(
                head.points[0] as usize,
                if rank == 0 { b.len() } else { a.len() } - 1
            );
            assert!(!s.disk_export(d, &head, |_| false)?);
        }
        assert_eq!(rank, files.len());
        let mut blocks = Vec::new();
        assert!(s.disk_export(d, &head, |b| {
            if fixed {
                assert!(b.len() <= crate::decode::DISK_BLOCK as usize);
            }
            blocks.extend_from_slice(b);
            true
        })?);
        files.push(History { head, blocks });
        Ok(())
    })
    .unwrap();
    assert_eq!(files.len(), 2);
    let (fa, fb) = (&files[1], &files[0]);
    s.destroy(&mut d);
    d.destroy();

    let (mut d, mut s) = open();
    assert!(matches!(
        fa.restore(&mut d, &mut s, &more, None, false),
        DiskImport::Hit { .. }
    ));
    let got_a = run(&mut d, &mut s, &more);
    assert_eq!(got_a.stats.reused, fa.head.reach(&more));
    faults::equal(&want_a, &got_a);
    let pinned = Some(d.seq_active());
    assert_eq!(
        fb.restore(&mut d, &mut s, &b, pinned, true),
        DiskImport::Corrupt
    );
    assert_eq!(s.resident(), 1);
    let reach = s.reach(&d, &more);
    assert!(reach >= a.len() - 1);
    assert!(matches!(
        fb.restore(&mut d, &mut s, &b, pinned, false),
        DiskImport::Hit { .. }
    ));
    let got_b = run(&mut d, &mut s, &b);
    assert_eq!(got_b.stats.reused, fb.head.reach(&b));
    faults::equal(&want_b, &got_b);
    assert_eq!(s.resident(), 2);
    assert_eq!(
        fa.restore(&mut d, &mut s, &more, None, false),
        DiskImport::Busy
    );
    assert_eq!(s.reach(&d, &more), reach);
    let again = run(&mut d, &mut s, &more);
    assert_eq!(again.stats.reused, reach);
    faults::equal(&want_a, &again);
    if fixed {
        let h = d.host_cache_memory();
        assert_eq!(h.total_bytes, h.peak_bytes);
        assert_eq!(h.budget_bytes, Some(h.peak_bytes));
        assert_eq!(h.refusals, 0);
    }
    s.destroy(&mut d);
    d.destroy();
    dw.free(&gpu);
}
