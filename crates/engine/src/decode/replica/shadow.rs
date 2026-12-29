//! Diagnostic only. No device addresses or ownership of model data.
use super::{EXPERTS, SLOTS, selection, tail::Pinned};

const PERIOD: usize = 128;
const CAP: usize = 16;
// Early reviews share a per-answer budget. Returning every changed
// group plus the spare is always permitted, even at the limit.
const EARLY_LOADS: usize = 32;

pub(super) struct Shadow {
    pub(super) pinned: Pinned,
    pub(super) short: bool,
    fixed: Vec<bool>,
    pub(super) live: Vec<bool>,
    trial: Vec<bool>,
    scores: Vec<i32>,
    spare: usize,
    elapsed: usize,
    limit: usize,
    pub(super) force_return: bool,
    pub(super) stopped: bool,
    pub done: usize,
    pub fixed_hits: usize,
    pub hits: usize,
    pub copies: usize,
}

impl Shadow {
    pub fn new(host: usize, limit: usize) -> Option<Self> {
        let masks = selection::masks(host)?;
        // Last element of the independently seeded mask permutation in c102/replay.py.
        let spare = match host {
            4 => 132,
            5 => 171,
            6 => 194,
            7 => 202,
            8 => 226,
            9 => 271,
            _ => return None,
        };
        let fixed: Vec<_> = (0..host * EXPERTS)
            .map(|i| masks[i / EXPERTS][i % EXPERTS / 64] >> (i % 64) & 1 != 0)
            .collect();
        if !fixed[spare] || fixed.iter().filter(|&&b| b).count() != SLOTS {
            return None;
        }
        let mut trial = fixed.clone();
        trial[spare] = false;
        Some(Self {
            pinned: Pinned::default(),
            short: false,
            live: fixed.clone(),
            trial,
            scores: vec![0; fixed.len()],
            fixed,
            spare,
            elapsed: 0,
            limit,
            force_return: false,
            stopped: false,
            done: 0,
            fixed_hits: 0,
            hits: 0,
            copies: 0,
        })
    }

    pub(super) fn name(&self) -> &'static str {
        if self.force_return {
            "return128"
        } else if self.short {
            "move64"
        } else {
            "move128"
        }
    }

    fn period(&self) -> usize {
        if self.short { PERIOD / 2 } else { PERIOD }
    }

    /// The caller discards the shadow on any missing or inconsistent window.
    pub fn observe(
        &mut self,
        cols: usize,
        ids: &[u32],
        taken: usize,
        produced: usize,
    ) -> Option<()> {
        if !(1..=4).contains(&cols)
            || !(1..=cols).contains(&taken)
            || self.done.checked_add(taken)? != produced
            || produced > self.limit
        {
            return None;
        }
        let host = self.fixed.len() / EXPERTS;
        let width = cols * 8;
        let routes = ids.get(..host * width)?;
        for (layer, row) in routes.chunks_exact(width).enumerate() {
            let mut seen = [0u64; 4];
            for &id in row {
                let id = id as usize;
                let word = seen.get_mut(id / 64)?;
                let bit = 1u64 << (id % 64);
                if *word & bit != 0 {
                    continue;
                }
                *word |= bit;
                let key = layer * EXPERTS + id;
                if self.pinned.has(key) {
                    self.hits += 1;
                    self.fixed_hits += 1;
                    continue;
                }
                self.hits += usize::from(self.live[key]);
                self.fixed_hits += usize::from(self.fixed[key]);
                if !self.stopped {
                    self.scores[key] += 1;
                }
            }
        }
        self.done = produced;
        if !self.stopped {
            self.elapsed += taken;
            if self.elapsed >= self.period() {
                self.review();
                self.elapsed = 0;
                self.scores.fill(0);
            }
        }
        Some(())
    }

    fn gain(&self) -> i32 {
        self.scores
            .iter()
            .enumerate()
            .map(|(i, &s)| s * (i32::from(self.trial[i]) - i32::from(self.fixed[i])))
            .sum()
    }

    fn review(&mut self) {
        let active = self.live != self.fixed;
        let delta = self.gain();
        if active && (delta <= 0 || self.force_return) {
            self.copies += loads(&self.live, &self.fixed);
            self.live.clone_from(&self.fixed);
            self.stopped = true;
            return;
        }
        let cap = if self.short {
            (CAP / 2).min(EARLY_LOADS.saturating_sub(self.copies))
        } else {
            CAP
        };
        if cap == 0 || self.limit - self.done < self.period() {
            return;
        }
        self.trial.clone_from(&self.live);
        if !active {
            self.trial[self.spare] = false;
        }
        let (mut victims, mut incoming): (Vec<_>, Vec<_>) = (0..self.trial.len())
            .filter(|&i| !self.pinned.has(i))
            .partition(|&i| self.trial[i]);
        victims.sort_unstable_by_key(|&i| (self.scores[i], i));
        incoming.sort_unstable_by_key(|&i| (-self.scores[i], i));
        for (new, old) in incoming.into_iter().zip(victims).take(cap) {
            if self.scores[new] <= self.scores[old] + 1 {
                break;
            }
            self.trial[old] = false;
            self.trial[new] = true;
        }
        let cost = loads(&self.live, &self.trial);
        if delta.min(self.gain()) > (cost + loads(&self.trial, &self.fixed)) as i32 {
            self.copies += cost;
            self.live.clone_from(&self.trial);
        } else if active {
            self.trial.clone_from(&self.live);
        }
    }
}

fn loads(from: &[bool], to: &[bool]) -> usize {
    from.iter().zip(to).filter(|(a, b)| !**a && **b).count()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn supported_masks_and_invalid_windows() {
        for h in 4..=9 {
            let mut s = Shadow::new(h, 512).unwrap();
            assert!(s.observe(1, &[], 1, 1).is_none());
            assert!(s.observe(1, &vec![256; h * 8], 1, 1).is_none());
            assert!(s.observe(1, &vec![0; h * 8], 1, 2).is_none());
            assert_eq!(s.done, 0);
        }
        assert!(Shadow::new(3, 512).is_none());
        assert!(Shadow::new(10, 512).is_none());
    }
    #[test]
    fn pinned_groups_count_in_both_policies_and_never_move() {
        for (h, n) in [(4, 183), (4, 287), (6, 255), (6, 464), (6, 568)] {
            let mut s = Shadow::new(h, 1024).unwrap();
            s.pinned = Pinned(super::super::suffix::suffix(h, n).unwrap());
            let keys = || 0..h * EXPERTS;
            // Put a pinned key at every rank of every column. Duplicates
            // in a window are only charged once.
            let mut routes = Vec::new();
            for layer in 0..h {
                let key = keys()
                    .find(|&i| i / EXPERTS == layer && s.pinned.has(i))
                    .unwrap();
                routes.extend([u32::try_from(key % EXPERTS).unwrap(); 32]);
            }
            s.observe(4, &routes, 4, 4).unwrap();
            assert_eq!((s.fixed_hits, s.hits), (h, h));
            assert!(s.scores.iter().all(|&v| v == 0));
            let original = s.fixed.clone();
            for (step, force) in [(0, false), (1, false), (2, false), (3, true)] {
                // Even if presented with corrupt, maximally attractive
                // pinned scores, only the unpinned subset can be loaded.
                for i in keys() {
                    s.scores[i] = if s.pinned.has(i) {
                        9999
                    } else if !original[i] {
                        100 + (i % 7) as i32
                    } else {
                        0
                    };
                }
                s.force_return = force;
                s.done = (step + 1) * PERIOD;
                let before = s.copies;
                s.review();
                assert!(keys().all(|i| !s.pinned.has(i) || (!s.live[i] && !s.trial[i])));
                if step == 0 {
                    // The initial observation only proposes a trial. A
                    // second interval must confirm it before any move.
                    assert_eq!(s.copies, 0);
                    assert_eq!(s.live, original);
                    assert_ne!(s.trial, original);
                } else if !force {
                    assert_eq!(s.copies - before, CAP);
                    assert_eq!(s.live.iter().filter(|&&b| b).count(), SLOTS - 1);
                    assert_ne!(s.live, original);
                }
            }
            assert!(s.stopped);
            assert_eq!(s.live, original);
        }
    }

    #[test]
    fn early_confirmation_stops_new_loads_and_allows_full_return() {
        for (h, n) in [(4, 183), (4, 287), (6, 255), (6, 464), (6, 568)] {
            let mut s = Shadow::new(h, 4096).unwrap();
            s.short = true;
            s.pinned = Pinned(super::super::suffix::suffix(h, n).unwrap());
            let mut hot = Vec::new();
            for layer in 0..h {
                let from = layer * EXPERTS;
                let choices: Vec<_> = (0..EXPERTS)
                    .filter(|&i| !s.fixed[from + i] && !s.pinned.has(from + i))
                    .map(|i| i as u32)
                    .take(16)
                    .collect();
                assert_eq!(choices.len(), 16);
                hot.extend(choices);
            }
            for step in 1..=1024 {
                let before = s.copies;
                s.observe(2, &hot, 2, step * 2).unwrap();
                assert!(s.copies - before <= 8);
                assert!(s.copies <= EARLY_LOADS);
                if step < 64 {
                    assert_eq!(s.copies, 0);
                }
                if step == 64 {
                    assert_eq!(s.copies, 8);
                }
                if step >= 160 {
                    assert_eq!(s.copies, EARLY_LOADS);
                }
            }
            s.force_return = true;
            for step in 1025..=1056 {
                s.observe(2, &hot, 2, step * 2).unwrap();
            }
            assert!(s.stopped);
            assert_eq!(s.live, s.fixed);
            assert_eq!(s.copies, 2 * EARLY_LOADS + 1);
            for step in 1057..=2048 {
                s.observe(2, &hot, 2, step * 2).unwrap();
            }
            assert_eq!(s.copies, 2 * EARLY_LOADS + 1);
        }
    }

    #[test]
    fn final_direct_step_counts_one_column() {
        let mut s = Shadow::new(8, 3).unwrap();
        let row: Vec<u32> = (0..8).cycle().take(8 * 8).collect();
        s.observe(2, &row.repeat(2), 2, 2).unwrap();
        let initial = s.fixed_hits;
        assert!(initial > 0);
        s.observe(1, &row, 1, 3).unwrap();
        assert_eq!(
            (s.done, s.hits, s.fixed_hits, s.copies),
            (3, 2 * initial, 2 * initial, 0)
        );
        assert!(s.observe(1, &row, 1, 4).is_none());
    }
    #[test]
    fn deduplicate_columns_and_charge_rollback_once() {
        let mut s = Shadow::new(8, 1024).unwrap();
        let routes = |mask: &[bool], value: bool| -> Vec<u32> {
            mask.chunks_exact(EXPERTS)
                .flat_map(|row| {
                    let ids: Vec<_> = (0..EXPERTS)
                        .filter(|&i| row[i] == value)
                        .take(8)
                        .map(|i| i as u32)
                        .collect();
                    ids.repeat(2)
                })
                .collect()
        };
        let hot = routes(&s.fixed, false);
        for i in 1..=128 {
            s.observe(2, &hot, 2, i * 2).unwrap();
        }
        assert_eq!((s.hits, s.fixed_hits, s.copies), (0, 0, CAP));
        assert_eq!(s.live.iter().filter(|&&v| v).count(), SLOTS - 1);
        let cold = routes(&s.fixed, true);
        let mut probe = Shadow::new(8, 1024).unwrap();
        probe.force_return = true;
        for i in 1..=256 {
            probe.observe(2, &hot, 2, i * 2).unwrap();
            if i == 128 {
                assert_eq!(probe.live, s.live);
            }
        }
        assert!(probe.hits > probe.fixed_hits && probe.stopped);
        assert_eq!(probe.live, probe.fixed);
        assert_eq!(probe.copies, 2 * CAP + 1);
        for i in 129..=192 {
            s.observe(2, &cold, 2, i * 2).unwrap();
        }
        assert!(s.stopped);
        assert_eq!(s.live, s.fixed);
        assert_eq!(s.copies, 2 * CAP + 1);
        assert_eq!(s.fixed_hits, 64 * 8 * 8);
        for i in 193..=512 {
            s.observe(2, &hot, 2, i * 2).unwrap();
        }
        assert_eq!(s.copies, 2 * CAP + 1);
    }
}
