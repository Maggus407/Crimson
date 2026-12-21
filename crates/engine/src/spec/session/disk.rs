//! Conversations that outlive the process: [`Session::disk_live`] names what can be written when the
//! card is given up, [`Session::disk_import`] makes it the live sequence of a later process. The
//! normal prefix search then goes on from it. Files, checksums and their policy are the caller's.
use super::*;

/// A sequence as it is stored: `tokens` of `points.last()` cells (image cells by their identity),
/// and the lengths at which it can be resumed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stored {
    pub tokens: Vec<u32>,
    /// Length of its last prompt, at most `tokens.len()`.
    pub np: usize,
    pub points: Vec<u32>,
}

impl Stored {
    /// Prompt tokens a request saves by resuming here.
    pub fn reach(&self, ident: &[u32]) -> usize {
        let c = common(ident, &self.tokens).min(ident.len().saturating_sub(1));
        let r = self.points.iter().rev().find(|&&p| p as usize <= c);
        r.map_or(0, |&p| p as usize)
    }

    /// Whether `new` goes on from this one's last prompt, so that this one is not needed any more.
    /// The end of a prompt (the opened turn of the assistant) is rendered anew by the next request.
    pub fn continued_by(&self, new: &Stored) -> bool {
        common(&self.tokens, &new.tokens) + 64 >= self.np
    }
}

/// Checkpoints per file: each is 66 MB.
const POINTS: usize = 6;

/// The two newest, for a request that goes on from the answer. The two newest inside the last prompt
/// (`np` tokens): the answer is often rendered anew without its reasoning, or the question is changed,
/// and a long answer leaves many checkpoints behind them. Then those a shared system part ends at.
fn select(points: &[u32], keep: &[u32], np: usize) -> Vec<u32> {
    let mut v = points[points.len().saturating_sub(2)..].to_vec();
    let prompt = points.iter().rev().filter(|&&p| (p as usize) < np).take(2);
    let kept = points.iter().rev().filter(|p| keep.contains(p));
    for p in prompt.chain(kept) {
        if v.len() < POINTS && !v.contains(p) {
            v.push(*p);
        }
    }
    v.sort_unstable();
    v
}

impl Session {
    /// Prompt tokens a request with this identity can keep from what is in memory.
    pub fn reach(&self, dec: &Decoder, ident: &[u32]) -> usize {
        let cap = ident.len().saturating_sub(1);
        let same = common(ident, &self.seq[..self.fed]).min(cap);
        let live = if self.fed > 0 && self.fed <= same {
            self.fed
        } else {
            dec.checkpoint_at(same as u32).map_or(0, |c| c as usize)
        };
        let parked = self.shelf.iter().filter_map(|s| {
            let c = common(ident, &s.seq).min(cap);
            s.p.checkpoint_at(c as u32).map(|c| c as usize)
        });
        parked.max().unwrap_or(0).max(live)
    }

    /// The live sequence, with a checkpoint at its end first. `None` = shorter than `min`, or not
    /// a state that can be stored.
    pub fn disk_live(&mut self, dec: &mut Decoder, min: usize) -> Result<Option<Stored>> {
        if !self.spec || self.fed < min.max(8) || !self.away.is_empty() {
            return Ok(None);
        }
        let next = self.seq.get(self.fed).copied();
        if next.is_some() {
            checkpoint(dec, &mut Stats::default(), self.fed, next, &[])?;
        }
        let points = select(&dec.disk_points(), &self.marks.keep_lens(self.fed), self.np);
        let Some(&len) = points.last() else {
            return Ok(None);
        };
        let len = len as usize;
        Ok((len >= min && len <= self.fed).then(|| Stored {
            tokens: self.seq[..len].to_vec(),
            np: self.np.min(len),
            points,
        }))
    }

    /// Writes what [`Session::disk_live`] described.
    pub fn disk_export(
        &mut self,
        dec: &mut Decoder,
        s: &Stored,
        sink: impl FnMut(&[u8]) -> bool,
    ) -> Result<bool> {
        dec.disk_export(&s.points, sink)
    }

    /// Replaces the live sequence, which is lost, by the parked one that was used last. `false` =
    /// none is left. For a session about to end: the shelf shrinks.
    pub fn disk_next_parked(&mut self, dec: &mut Decoder) -> Result<bool> {
        let Some(i) = (0..self.shelf.len()).max_by_key(|&i| self.shelf[i].used) else {
            return Ok(false);
        };
        let s = self.shelf.remove(i);
        self.clear();
        dec.unpark(s.p)?;
        (self.seq, self.fed) = (s.seq, dec.checkpoints().last().map_or(0, |&l| l as usize));
        self.seq.truncate(self.fed);
        (self.spec, self.np, self.marks) = (s.spec, s.np.min(self.fed), s.marks);
        if self.fed > 0 {
            dec.restore(self.fed as u32)?;
        }
        Ok(true)
    }

    /// Makes `s` the live sequence. The caller has parked what was there. `source` fills each piece
    /// in the order they were written; `false` from it leaves an empty session.
    pub fn disk_import(
        &mut self,
        dec: &mut Decoder,
        s: &Stored,
        source: impl FnMut(&mut [u8]) -> bool,
    ) -> Result<bool> {
        self.clear();
        if !dec.disk_import(&s.points, source)? {
            return Ok(false);
        }
        self.seq.clone_from(&s.tokens);
        // Nothing reads the token behind a settled checkpoint, but parking expects one.
        self.seq.push(0);
        (self.fed, self.np, self.spec) = (s.tokens.len(), s.np, true);
        Ok(true)
    }
}

/// What a request is compared by: its prompt with the image cells named by their content.
pub fn identity(prompt: &[u32], images: &[ImageCells<'_>]) -> Vec<u32> {
    images::Plan::new(prompt, images).ident(prompt).to_vec()
}

#[test]
fn stored_reach_and_replacement() {
    let s = Stored {
        tokens: (0..1000).collect(),
        np: 900,
        points: vec![100, 899, 1000],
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
    };
    assert!(s.continued_by(&new(other)));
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
            let st = s.disk_live(dec, 1024).unwrap().expect("storable");
            let mut data: Vec<Vec<u8>> = Vec::new();
            let mut sink = |b: &[u8]| {
                data.push(b.to_vec());
                true
            };
            assert!(s.disk_export(dec, &st, &mut sink).unwrap());
            let n: usize = data.iter().map(Vec::len).sum();
            let len = *st.points.last().unwrap();
            assert_eq!(dec.disk_bytes(len, st.points.len()), Some(n as u64));
            (st, data)
        };
        let load = |dec: &mut Decoder, s: &mut Session, f: &(Stored, Vec<Vec<u8>>), bad: bool| {
            let mut it = f.1.iter();
            s.disk_import(dec, &f.0, |b| {
                b.copy_from_slice(it.next().unwrap());
                !(bad && it.len() == 0)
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
        s.park_live(&mut dec, 3).unwrap();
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
