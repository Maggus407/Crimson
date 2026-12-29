//! Small GPU fixture. Long contexts use the bounded streaming HTTP harness.
use super::*;

pub(super) fn equal(a: &Generated, b: &Generated) {
    let (a0, b0) = (
        a.first_logits.as_ref().unwrap(),
        b.first_logits.as_ref().unwrap(),
    );
    assert_eq!(a0.len(), N_VOCAB as usize);
    assert_eq!(b0.len(), a0.len());
    assert_eq!(
        a0.iter()
            .zip(b0)
            .position(|(a, b)| !a.is_finite() || a.to_bits() != b.to_bits()),
        None
    );
    assert_eq!(a.tokens, b.tokens);
}

fn reset(d: &mut Decoder, s: &mut Session) {
    std::mem::take(s).destroy(d);
    d.reset().unwrap();
    d.shortlist_clear_ring();
}

#[test]
#[ignore = "requires an admitted 16K Q8 decoder on the selected GPU"]
fn window_refusal_and_corrupt_import() {
    let w = model::Weights::open(gguf::locate::model_path()).unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap();
    let gpu = gpu::Gpu::new().unwrap();
    let (dw, _) = crate::weights::load(&gpu, &w.model, 1 << 30).unwrap();
    let decoder = || {
        Decoder::with_kv(
            &gpu,
            &dw,
            16384,
            w.cfg.rms_eps,
            w.cfg.rope_freq_base as f32,
            false,
            true,
        )
        .unwrap()
    };
    let mut d = decoder();
    let mut s = Session::default();
    let run = |d: &mut Decoder, s: &mut Session, ids: &[u32], window: bool| {
        let mut accept = |batch: &[u32]| !window || batch.len() == 1;
        let cfg = Config {
            n: if window { 64 } else { 24 },
            depth: Depth::fixed(3),
            params: SampleParams::greedy(),
            eog: &[],
            tamper: None,
            first_logits: true,
            prompt_window: true,
            prefill: true,
            ckpt_every: 2048,
            ckpt_gen: 0,
            park: 3,
            on_tokens: Some(&mut accept),
            cancel: None,
            round_log: true,
            suffix: None,
            images: &[],
        };
        let g = generate_in(&w, d, s, ids, None, cfg).unwrap();
        if window {
            assert!(g.stats.log.last().is_some_and(|r| r.accepted > 0));
            assert!(d.after_window());
        }
        g
    };
    let a: Vec<_> = tok
        .encode(" amber lake quiet tree blue stone", false)
        .into_iter()
        .cycle()
        .take(14001)
        .collect();
    let b: Vec<_> = (0..2511).map(|i| (i * 91 + 11) % 29003).collect();
    let generated = run(&mut d, &mut s, &a, true);
    let mut turn = a.clone();
    turn.extend(&generated.tokens);
    turn.extend([41; 300]);
    let want = run(&mut d, &mut s, &turn, false);
    reset(&mut d, &mut s);
    let same = run(&mut d, &mut s, &a, true);
    equal(&generated, &same);
    s.marks.headers = vec![2048, 4096, 6144];
    let stored = s.disk_live(&mut d, 4096).unwrap().unwrap();
    let end = *stored.points.last().unwrap();
    assert!(stored.end_win && stored.end_new);
    assert_eq!(stored.points.len(), 6);
    let mut data = vec![];
    assert!(
        s.disk_export(&mut d, &stored, |part| {
            data.extend_from_slice(part);
            true
        })
        .unwrap()
    );
    assert_eq!(data.len() as u64, d.disk_bytes(end, 6).unwrap());
    eprintln!(
        "accepted={} verify={} points={:?} bytes={}",
        same.stats.log.last().unwrap().accepted,
        d.verify_cols(),
        stored.points,
        data.len()
    );
    reset(&mut d, &mut s);
    let other = run(&mut d, &mut s, &b, false);
    let mut next = b.clone();
    next.extend(&other.tokens);
    next.extend([43; 23]);
    let expect = run(&mut d, &mut s, &next, false);
    // Disabled parking or a strict shelf budget: never even ask for data.
    for park in [0, 3] {
        reset(&mut d, &mut s);
        run(&mut d, &mut s, &b, false);
        s.set_park_budget(1);
        let before = (s.fed, d.checkpoints(), d.after_window());
        let res = s
            .disk_restore(&mut d, &stored, end, park, |_| panic!("premature import"))
            .unwrap();
        assert_eq!(res, DiskImport::Busy);
        assert_eq!(before, (s.fed, d.checkpoints(), d.after_window()));
        equal(&expect, &run(&mut d, &mut s, &next, false));
    }
    for bad in [0, data.len() / 2, data.len() - 1] {
        reset(&mut d, &mut s);
        run(&mut d, &mut s, &b, false);
        let mut off = 0;
        let res = s
            .disk_restore(&mut d, &stored, end, 3, |buf| {
                buf.copy_from_slice(&data[off..off + buf.len()]);
                off += buf.len();
                off <= bad
            })
            .unwrap();
        assert_eq!(res, DiskImport::Corrupt);
        assert_eq!((s.fed, s.parked(), d.checkpoints().len()), (0, 1, 0));
        let g = run(&mut d, &mut s, &next, false);
        assert!(g.stats.reused >= b.len() - 1);
        equal(&expect, &g);
        eprintln!(
            "read failure at byte {bad}, recovered {} tokens",
            g.stats.reused
        );
    }
    s.destroy(&mut d);
    d.destroy();
    // Import six saved points into one slot. The discarded ranges still go
    // through the reader. A rollback must not inherit the original end flag.
    for point in [stored.points[1], end] {
        let mut d = decoder();
        d.set_host_cache_budget(Some(80 << 20)).unwrap();
        let mut s = Session::default();
        let mut off = 0;
        let res = s
            .disk_restore(&mut d, &stored, point, 0, |buf| {
                buf.copy_from_slice(&data[off..off + buf.len()]);
                off += buf.len();
                true
            })
            .unwrap();
        assert_eq!(off, data.len());
        assert_eq!(
            res,
            DiskImport::Hit {
                point,
                staging: 16 << 20,
                slots: 1
            }
        );
        assert_eq!(d.after_window(), point == end);
        assert_eq!(s.fed, point as usize);
        assert_eq!(s.seq.len(), s.fed); // No invented next MTP token.
        if point == end {
            equal(&want, &run(&mut d, &mut s, &turn, false));
        }
        assert!(d.host_cache_memory().peak_bytes <= 80 << 20);
        s.destroy(&mut d);
        d.destroy();
    }
    dw.free(&gpu);
}
