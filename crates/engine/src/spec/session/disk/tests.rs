use super::*;
mod faults;
mod pair;
#[test]
fn stored_reach_and_replacement() {
    let s = Stored {
        tokens: (0..1000).collect(),
        np: 900,
        points: vec![100, 899, 1000],
        ..Default::default()
    };
    let longer: Vec<u32> = (0..1200).collect();
    assert_eq!(s.reach(&longer), 1000);
    // the last prompt token is always decoded again
    assert_eq!(s.reach(&longer[..1000]), 899);
    let mut other = longer.clone();
    other[899] = 7;
    assert_eq!(s.reach(&other), 899);
    other[898] = 7;
    assert_eq!(s.reach(&other), 100);
    assert_eq!((s.reach(&longer[..50]), s.reach(&[])), (0, 0));
    let new = |tokens: Vec<u32>| Stored {
        np: tokens.len(),
        points: vec![],
        tokens,
        ..Default::default()
    };
    assert!(!s.continued_by(&new(other)));
    assert!(!s.continued_by(&new((0..700).collect())));
    assert!(!s.continued_by(&new(vec![])));
}

#[test]
fn stored_points_cover_the_answer_the_prompt_and_the_protected() {
    let all: Vec<u32> = (1..=20).map(|i| i * 100).collect();
    // a short answer, then a long one: the end of the prompt stays
    assert_eq!(select(&all, &[], 1901), [1800, 1900, 2000]);
    assert_eq!(select(&all, &[], 1001), [900, 1000, 1900, 2000]);
    // the last prompt token is decoded again, so a checkpoint behind it is no use
    assert_eq!(select(&all, &[], 1000), [800, 900, 1900, 2000]);
    assert_eq!(
        select(&all, &[100, 200, 300, 1950, 2000], 1001),
        [200, 300, 900, 1000, 1900, 2000]
    );
    assert_eq!(select(&all[..2], &[100], 150), [100, 200]);
    assert!(select(&[], &[1], 5).is_empty());
}

#[test]
#[ignore = "needs the GPU"]
fn disk_roundtrip() {
    let w = model::Weights::open(gguf::locate::model_path()).unwrap();
    let gpu = gpu::Gpu::new().unwrap();
    let (dw, _) = crate::weights::load(&gpu, &w.model, 1 << 30).unwrap();
    for (hot, vision) in [(131072, true), (4096, true), (4096, false)] {
        let (eps, rope) = (w.cfg.rms_eps, w.cfg.rope_freq_base as f32);
        let mut dec =
            Decoder::with_vision(&gpu, &dw, 131072, eps, rope, false, true, hot, vision).unwrap();
        let generate = |dec: &mut Decoder, s: &mut Session, ids: &[u32]| {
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
                park: 3,
                on_tokens: None,
                cancel: None,
                round_log: false,
                suffix: None,
                images: &[],
            };
            generate_in(&w, dec, s, ids, None, cfg).unwrap()
        };
        let save = |dec: &mut Decoder, s: &mut Session| {
            let report = |where_: &str, dec: &Decoder, s: &Session| {
                eprintln!(
                    "hot={hot} vision={vision} {where_} live={:?} shelf={} room={} budget={:?} cache={:?}",
                    dec.disk_points(),
                    s.parked(),
                    dec.disk_room().unwrap(),
                    gpu.budget(gpu::Heap::Host).unwrap(),
                    dec.host_cache_memory()
                );
            };
            report("before", dec, s);
            let st = s.disk_live(dec, 1024).unwrap().expect("storable");
            report("selected", dec, s);
            let mut data: Vec<Vec<u8>> = Vec::new();
            let mut sink = |b: &[u8]| {
                data.push(b.to_vec());
                true
            };
            let ok = s.disk_export(dec, &st, &mut sink).unwrap();
            report("exported", dec, s);
            assert!(ok, "export refused for {:?}", st.points);
            let n: usize = data.iter().map(Vec::len).sum();
            let len = *st.points.last().unwrap();
            assert_eq!(dec.disk_bytes(len, st.points.len()), Some(n as u64));
            (st, data)
        };
        let load = |dec: &mut Decoder, s: &mut Session, f: &(Stored, Vec<Vec<u8>>), bad: bool| {
            // The import need not have the same headroom as the export.
            use std::io::Read;
            let mut it = f.1.iter().map(|b| b.as_slice());
            let mut chunk = it.next().unwrap();
            s.disk_import(dec, &f.0, |mut b| {
                while !b.is_empty() {
                    if chunk.is_empty() {
                        chunk = it.next().unwrap()
                    }
                    let n = b.len().min(chunk.len());
                    chunk.read_exact(&mut b[..n]).unwrap();
                    b = &mut b[n..];
                }
                !(bad && chunk.is_empty() && it.len() == 0)
            })
            .unwrap()
        };
        let bits = |g: &Generated| -> Vec<u32> {
            let l = g.first_logits.as_ref().unwrap();
            l.iter().map(|x| x.to_bits()).collect()
        };
        let first: Vec<u32> = (0..8707).map(|i| (i * 37 + 5) % 31007).collect();
        let other: Vec<u32> = (0..6001).map(|i| (i * 91 + 11) % 29003).collect();
        let mut s = Session::default();
        let a = generate(&mut dec, &mut s, &first);
        // the next turn, and the first prompt cut short: resumes at two different checkpoints
        let mut turn = first.clone();
        turn.extend(&a.tokens);
        turn.extend((0..300).map(|i| (i * 53 + 1) % 9001));
        let short: Vec<u32> = [&first[..7000], &other[..40]].concat();
        // the first conversation is parked behind another one: both must come back
        generate(&mut dec, &mut s, &other);
        assert_eq!(s.parked(), 1);
        let live = save(&mut dec, &mut s);
        assert!(s.disk_next_parked(&mut dec).unwrap());
        let parked = save(&mut dec, &mut s);
        assert!(!s.disk_next_parked(&mut dec).unwrap());
        assert_eq!(live.0.tokens[..6000], other[..6000]);
        assert_eq!(parked.0.tokens[..first.len()], first);
        // what memory alone gives
        let mut want = Vec::new();
        for p in [&turn, &short] {
            s.clear();
            dec.reset().unwrap();
            assert!(load(&mut dec, &mut s, &parked, false));
            want.push((s.reach(&dec, p), p));
        }
        s.clear();
        dec.reset().unwrap();
        let fresh = {
            generate(&mut dec, &mut s, &first);
            generate(&mut dec, &mut s, &turn)
        };
        // poison every cache, then load over it
        generate(&mut dec, &mut s, &vec![7; 12000]);
        std::mem::take(&mut s).destroy(&mut dec);
        assert!(!load(&mut dec, &mut s, &parked, true));
        assert_eq!((s.resident(), dec.checkpoints().len()), (0, 0));
        assert!(load(&mut dec, &mut s, &parked, false));
        assert_eq!(s.reach(&dec, &turn), parked.0.reach(&turn));
        let g = generate(&mut dec, &mut s, &turn);
        assert_eq!(g.stats.reused, parked.0.reach(&turn));
        assert!(g.stats.reused >= first.len() - 1);
        assert_eq!((bits(&g), &g.tokens), (bits(&fresh), &fresh.tokens));
        for (reach, p) in &want {
            assert_eq!(*reach, parked.0.reach(p));
        }
        // live state was parked by the caller, both conversations go on
        assert_eq!(s.park_live(&mut dec, 3).unwrap(), ParkOutcome::Parked);
        s.clear();
        assert!(load(&mut dec, &mut s, &live, false));
        let mut more = other.clone();
        more.extend([5; 40]);
        let g = generate(&mut dec, &mut s, &more);
        assert!(g.stats.reused >= other.len() - 1);
        let g = generate(&mut dec, &mut s, &turn);
        assert!(g.stats.reused >= first.len() - 1);
        eprintln!("hot={hot} vision={vision} points={:?}", parked.0.points);
        s.destroy(&mut dec);
        dec.destroy();
    }
    dw.free(&gpu);
}

#[test]
fn verify_window_only_for_exact_end() {
    for win in [false, true] {
        for new in [false, true] {
            let s = Stored {
                tokens: vec![0; 100],
                points: vec![64, 100],
                np: 90,
                end_win: win,
                end_new: new,
                ..Default::default()
            };
            assert_eq!(s.end_actions(100), (win, new));
            assert_eq!(s.end_actions(64), (false, false));
            assert!(s.valid());
        }
    }
}
