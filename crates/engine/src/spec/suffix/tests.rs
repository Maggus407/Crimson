use super::*;

#[test]
fn regions() {
    let p = SuffixPolicy::auto([10, 11, 12, 13]);
    let r = |toks: &[u32]| p.track(Region::Answer, toks);
    // a thinking prompt ends inside <think>; thinking off renders an empty block
    assert_eq!(r(&[1, 10, 2]), Region::Think);
    assert_eq!(r(&[1, 10, 11, 2]), Region::Answer);
    assert_eq!(r(&[10, 11, 5, 12, 6, 6]), Region::Call);
    assert_eq!(r(&[10, 11, 12, 6, 13, 7]), Region::Answer);
    // earlier turns do not count, the last marker does
    assert_eq!(r(&[12, 13, 10]), Region::Think);
    assert_eq!(p.min_k[Region::Think as usize], None);
    assert_eq!(p.min_k[Region::Call as usize], Some(6));
    let u = SuffixPolicy::uniform(5);
    assert_eq!(u.track(Region::Answer, &[10, 12]), Region::Answer);
    assert_eq!(u.min_k, [Some(5); 3]);
}

#[test]
fn longest_most_recent_match() {
    let mut s = SuffixIndex::default();
    // "1 2 3 4 9" then "5 2 3 4 7", then "2 3 4": the 3-gram 2 3 4 last continued with 7
    s.feed(&[1, 2, 3, 4, 9, 5, 2, 3, 4, 7, 6, 2, 3, 4]);
    assert_eq!(
        s.propose(3),
        Some(Proposal {
            k: 3,
            tokens: vec![7, 6, 2]
        })
    );
    // a longer suffix wins over a more recent short one: "1 2 3 4" only occurs at the start
    let mut s = SuffixIndex::default();
    s.feed(&[1, 2, 3, 4, 9, 8, 5, 2, 3, 4, 7, 0, 1, 2, 3, 4]);
    assert_eq!(
        s.propose(2),
        Some(Proposal {
            k: 4,
            tokens: vec![9, 8]
        })
    );
}

#[test]
fn no_self_match_and_bounds() {
    let mut s = SuffixIndex::default();
    s.feed(&[1, 2, 3]);
    assert_eq!(s.propose(4), None);
    s.feed(&[4]);
    assert_eq!(
        s.propose(4),
        None,
        "the suffix itself is not an earlier occurrence"
    );
    // a repeated token: 5 5 5 5 → the gram 5 5 5 ending at position 2 continues with one 5
    let mut s = SuffixIndex::default();
    s.feed(&[5, 5, 5, 5]);
    assert_eq!(
        s.propose(8),
        Some(Proposal {
            k: 3,
            tokens: vec![5]
        })
    );
    assert_eq!(s.propose(0), None);
}

/// Cost at the serving context: 131,072 tokens of a repetitive stream fed one by one with a
/// proposal after each (`--release -- --ignored --nocapture`).
#[test]
#[ignore = "timing"]
fn cost_at_full_context() {
    let n = 131_072usize;
    let toks: Vec<u32> = (0..n as u64)
        .map(|i| ((i * 2_654_435_761) >> 7) as u32 % 4000)
        .collect();
    let mut s = SuffixIndex::default();
    let t = std::time::Instant::now();
    let mut hits = 0;
    for &x in &toks {
        s.feed(&[x]);
        hits += s.propose(8).is_some() as usize;
    }
    let per = t.elapsed().as_secs_f64() / n as f64;
    for m in [12_557, n] {
        let t = std::time::Instant::now();
        let ix = SuffixIndex::over(toks[..m].to_vec());
        let ms = 1e3 * t.elapsed().as_secs_f64();
        println!("index over {} tokens: {ms:.2} ms", ix.len());
    }
    let t = std::time::Instant::now();
    s.truncate(n / 2);
    s.propose(8);
    println!(
        "{:.2} µs per token (feed + propose), {hits} hits; rebuild of {} tokens after a cut {:.1} ms",
        1e6 * per,
        n / 2,
        1e3 * t.elapsed().as_secs_f64()
    );
}

#[test]
fn over_equals_feed() {
    let toks: Vec<u32> = (0..3000u64)
        .map(|i| ((i * 2_654_435_761) >> 7) as u32 % 12)
        .collect();
    for cut in [0, 1, 3, 4, 9, 1500, 2999] {
        let (mut a, mut b) = (
            SuffixIndex::over(toks[..cut].to_vec()),
            SuffixIndex::default(),
        );
        b.feed(&toks[..cut]);
        let mut hits = 0;
        for &t in &toks[cut..] {
            let (pa, pb) = (a.propose(3), b.propose(3));
            assert_eq!(pa, pb, "cut {cut}, length {}", a.len());
            hits += pa.is_some() as usize;
            a.feed(&[t]);
            b.feed(&[t]);
        }
        assert!(cut > 2000 || hits > 1000, "cut {cut}: {hits} proposals");
    }
}

#[test]
fn feed_after_propose_and_truncate() {
    let mut s = SuffixIndex::default();
    s.feed(&[1, 2, 3, 4, 5, 6]);
    assert_eq!(s.propose(2), None);
    s.feed(&[1, 2, 3]);
    assert_eq!(
        s.propose(2),
        Some(Proposal {
            k: 3,
            tokens: vec![4, 5]
        })
    );
    s.feed(&[4]);
    assert_eq!(
        s.propose(9),
        Some(Proposal {
            k: 4,
            tokens: vec![5, 6, 1, 2, 3, 4]
        })
    );
    // back to before the repeat: nothing to match, and the old grams are gone
    s.truncate(6);
    assert_eq!(s.propose(2), None);
    s.feed(&[9, 1, 2, 3]);
    assert_eq!(
        s.propose(1),
        Some(Proposal {
            k: 3,
            tokens: vec![4]
        })
    );
}

/// TODO DC11: an index marked over a prompt, fed and asked as a generation does, then rolled back,
/// is the index over the prompt — maps, tokens and the next proposals; extended, it is the index over
/// the longer prompt.
#[test]
fn rollback_is_the_prompt_index() {
    let toks: Vec<u32> = (0..4000u64)
        .map(|i| ((i * 2_654_435_761) >> 7) as u32 % 12)
        .collect();
    let (prompt, produced, next) = (&toks[..2500], &toks[2500..3100], &toks[3100..]);
    let mut a = SuffixIndex::over(prompt.to_vec());
    a.mark();
    for &t in produced {
        a.propose(4);
        a.feed(&[t]);
    }
    a.rollback();
    let b = SuffixIndex::over(prompt.to_vec());
    assert_eq!((&a.toks, a.done), (&b.toks, b.done));
    assert!(a.maps == b.maps, "the maps differ after the rollback");
    a.extend(next);
    let c = SuffixIndex::over([prompt, next].concat());
    assert_eq!((&a.toks, a.done), (&c.toks, c.done));
    assert!(a.maps == c.maps, "the extended maps differ");
}

/// Two marks: the previous prompt and this one; rolled back twice, the index is the previous prompt's.
#[test]
fn rollback_two_marks() {
    let toks: Vec<u32> = (0..3000u64)
        .map(|i| ((i * 2_654_435_761) >> 7) as u32 % 9)
        .collect();
    let mut a = SuffixIndex::over(toks[..1000].to_vec());
    a.mark();
    a.extend(&toks[1000..2000]);
    a.mark();
    for &t in &toks[2000..2400] {
        a.propose(4);
        a.feed(&[t]);
    }
    a.rollback();
    assert!(a.maps == SuffixIndex::over(toks[..2000].to_vec()).maps);
    assert_eq!(a.marked(), Some(1000));
    a.rollback();
    let b = SuffixIndex::over(toks[..1000].to_vec());
    assert_eq!((a.len(), a.done, a.marked()), (b.len(), b.done, None));
    assert!(a.maps == b.maps);
}

#[test]
fn suffix_preparation_preserves_rewrites_and_buffer_ownership() {
    for room in [0, 512] {
        let mut session = super::super::Session::default();
        let base: Vec<u32> = (0..4096).map(|i| (i * 13 + 19) % 103).collect();
        let mut append = base.clone();
        append.extend(3..170);
        let mut rewrite = base.clone();
        rewrite.extend(170..312);
        for prompt in [base.clone(), append, rewrite, base, vec![36; 4096]] {
            let (mut index, seq) = session.index_for(&prompt, room).join().unwrap();
            assert_eq!(index.tokens(), prompt);
            assert!(index.toks.capacity() >= prompt.len() + room);
            if let Some(mut seq) = seq {
                assert_ne!(seq.as_ptr(), index.tokens().as_ptr());
                assert_eq!(seq, prompt);
                let storage = seq.as_ptr();
                seq.extend(std::iter::repeat_n(5, room));
                assert_eq!(seq.as_ptr(), storage);
                seq[0] = 900;
                assert_eq!(index.tokens(), prompt);
            } else {
                assert_eq!(room, 0);
            }
            index.mark();
            let mut reference = SuffixIndex::over(prompt.clone());
            let storage = index.tokens().as_ptr();
            for id in prompt.iter().take(512) {
                index.feed(&[*id]);
                reference.feed(&[*id]);
                assert_eq!(index.propose(8), reference.propose(8));
            }
            if room != 0 {
                assert_eq!(index.tokens().as_ptr(), storage);
            }
            session.keep_index(Some(index));
        }
    }
}

#[test]
fn discarded_preparation_keeps_no_session_state() {
    let mut session = super::super::Session::default();
    let first = session.index_for(&[3; 64], 64);
    drop(first.join().unwrap());
    assert!(session.index.is_none());
    let (fresh, seq) = session.index_for(&[5; 64], 64).join().unwrap();
    assert_eq!(fresh.tokens(), [5; 64]);
    assert_eq!(seq.unwrap(), [5; 64]);
}

#[test]
fn long_answer_checks_the_same_range_and_keeps_real_copies() {
    let source: Vec<u32> = (0..23).collect();
    for len in 8..=18 {
        let mut a = SuffixIndex::over(source.clone());
        a.mark();
        a.feed(&[100]);
        a.feed(&source[..len]);
        let p = a.propose(3).unwrap();
        assert_eq!(p.k, KMAX);
        assert_eq!(p.tokens, &source[len..len + 3]);
        assert_eq!(a.confirm_answer_match(p.k), len >= 2 * KMAX);
        assert_eq!(a.propose(3), Some(p));
        a.rollback();
        assert_eq!(a.tokens(), source);
        assert!(a.propose(3).is_none());
    }
}

#[test]
fn long_answer_does_not_mix_a_newer_short_match_with_an_old_copy() {
    let mut ids: Vec<u32> = (0..19).collect();
    ids.extend(8..16);
    ids.extend([100, 101, 102]);
    ids.extend(0..16);
    let mut a = SuffixIndex::over(ids);
    let p = a.propose(3).unwrap();
    assert_eq!(p.tokens, [100, 101, 102]);
    assert!(!a.confirm_answer_match(p.k));
}
