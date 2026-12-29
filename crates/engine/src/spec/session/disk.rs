//! Conversations that outlive the process: [`Session::disk_live`] names what can be written when the
//! card is given up, [`Session::disk_import`] makes it the live sequence of a later process. The
//! normal prefix search then goes on from it. Files, checksums and their policy are the caller's.
use super::*;
use crate::decode::{DISK_POINTS as POINTS, DiskImport};

/// A sequence as it is stored: `tokens` of `points.last()` cells (image cells by their identity),
/// and the lengths at which it can be resumed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stored {
    pub tokens: Vec<u32>,
    /// Length of its last prompt, at most `tokens.len()`.
    pub np: usize,
    pub points: Vec<u32>,
    // Only meaningful when the last checkpoint is the original sequence end.
    pub end_win: bool,
    pub end_new: bool,
    pub pins: Vec<u32>,
    pub headers: Vec<u32>,
    /// Prefill cuts matter for any subsequent strict request, including in RAM.
    pub chunks: Vec<(u32, u32)>,
}

impl Stored {
    /// Prompt tokens a request saves by resuming here.
    pub fn reach(&self, ident: &[u32]) -> usize {
        let c = common(ident, &self.tokens).min(ident.len().saturating_sub(1));
        let r = self.points.iter().rev().find(|&&p| p as usize <= c);
        r.map_or(0, |&p| p as usize)
    }

    /// Only an unambiguous duplicate is superseded. Even equal tokens can have
    /// different protected points or different prefill arithmetic.
    pub fn continued_by(&self, new: &Stored) -> bool {
        self == new
    }

    pub fn valid(&self) -> bool {
        let n = self.tokens.len();
        let in_bounds = |p: &u32| *p > 0 && *p as usize <= n;
        (8..=1 << 20).contains(&n)
            && (1..=n).contains(&self.np)
            && (1..=POINTS).contains(&self.points.len())
            && self.points.first().is_some_and(|p| *p >= 8)
            && self.points.last() == Some(&(n as u32))
            && self.points.is_sorted_by(|a, b| a < b)
            && self.pins.len() <= 2
            && self.pins.iter().all(in_bounds)
            && self
                .pins
                .first()
                .is_none_or(|p| self.pins.get(1) != Some(p))
            && self.headers.len() <= n
            && self.headers.iter().all(in_bounds)
            && self.headers.is_sorted_by(|a, b| a < b)
            && self.chunks.len() <= n
            && self.chunks.iter().all(|(a, b)| a < b && in_bounds(b))
            && self.chunks.windows(2).all(|p| p[0].1 <= p[1].0)
            && images::valid_stored(&self.tokens)
    }
}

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
    /// Currently evaluated prefix, previous prompt length and recorded batched
    /// prefill ranges. A generated but unevaluated token is excluded.
    pub fn prefix_geometry(&self) -> (usize, usize, &[std::ops::Range<usize>]) {
        (self.fed, self.np, &self.marks.chunks)
    }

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
        let other = self.disk_other_reach(dec, ident);
        parked.max().unwrap_or(0).max(live).max(other)
    }

    /// The live sequence, with a checkpoint at its end first. `None` = shorter than `min`, or not
    /// a state that can be stored.
    pub fn disk_live(&mut self, dec: &mut Decoder, min: usize) -> Result<Option<Stored>> {
        if !self.spec || self.fed < min.max(8) || !self.disk_layout(dec) {
            return Ok(None);
        }
        let end = self.fed as u32;
        let (_, win, new) = self.disk_end.take().unwrap_or_else(|| {
            (
                self.fed,
                dec.after_window(),
                dec.checkpoint_at(end) != Some(end),
            )
        });
        if !dec.prompt_only
            && let Some(next) = self.seq.get(self.fed).copied()
        {
            // An inexpensive early slot must not be the only state we can ever save.
            checkpoint(dec, &mut Stats::default(), self.fed, Some(next), &[])?;
            if dec.checkpoint_at(end) != Some(end)
                && let Some(&victim) = dec.checkpoints().first()
                && !(dec.seq_count() == 2 && victim as usize + 1 == self.np)
            {
                dec.checkpoint_drop(victim);
                checkpoint(dec, &mut Stats::default(), self.fed, Some(next), &[])?;
            }
        }
        let mut points = select(&dec.disk_points(), &self.marks.keep_lens(self.fed), self.np);
        // The worker is tearing down. Only selected slots are still useful.
        // If they exhaust the budget leave room for at least one integrity block.
        dec.disk_retain(&points);
        while points.len() > 1 && dec.disk_room()? < crate::decode::DISK_BLOCK {
            points.remove(0);
            dec.disk_retain(&points);
        }
        let Some(&len) = points.last() else {
            return Ok(None);
        };
        let len = len as usize;
        if len < min || len > self.fed || self.np == 0 {
            return Ok(None);
        }
        let kept = |values: &[usize]| {
            values
                .iter()
                .copied()
                .filter(|&p| p > 0 && p <= len)
                .map(|p| p as u32)
                .collect()
        };
        let stored = Stored {
            tokens: self.seq[..len].to_vec(),
            np: self.np.min(len),
            points,
            end_win: len == self.fed && win,
            end_new: len == self.fed && new,
            pins: kept(&self.marks.pins),
            headers: kept(&self.marks.headers),
            chunks: self
                .marks
                .chunks
                .iter()
                .filter(|r| r.end <= len)
                .map(|r| (r.start as u32, r.end as u32))
                .collect(),
        };
        Ok(stored.valid().then_some(stored))
    }

    /// Writes what [`Session::disk_live`] described.
    pub fn disk_export(
        &mut self,
        dec: &mut Decoder,
        s: &Stored,
        sink: impl FnMut(&[u8]) -> bool,
    ) -> Result<bool> {
        if !s.valid() || self.seq.get(..s.tokens.len()) != Some(s.tokens.as_slice()) {
            return Ok(false);
        }
        dec.disk_retain(&s.points);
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
        let old_end = s.seq.len();
        dec.unpark(s.p)?;
        (self.seq, self.fed) = (s.seq, dec.checkpoints().last().map_or(0, |&l| l as usize));
        self.seq.truncate(self.fed);
        (self.spec, self.np, self.marks) = (s.spec, s.np.min(self.fed), s.marks);
        if self.fed > 0 {
            dec.restore(self.fed as u32)?;
            self.disk_end = Some((
                old_end,
                self.fed == old_end && s.end_win,
                self.fed == old_end && s.end_new,
            ));
        }
        Ok(true)
    }

    /// A failed reservation or park preserves the live sequence. A failed
    /// read leaves it parked, available through the normal prefix search.
    pub fn disk_restore(
        &mut self,
        dec: &mut Decoder,
        s: &Stored,
        target: u32,
        park: usize,
        source: impl FnMut(&mut [u8]) -> bool,
    ) -> Result<DiskImport> {
        self.disk_restore_beside(dec, s, target, park, None, source)
    }

    /// Restore into a free seat before considering a parked replacement.
    /// The caller has booked any running generation and supplies its seat.
    pub fn disk_restore_beside(
        &mut self,
        dec: &mut Decoder,
        s: &Stored,
        target: u32,
        park: usize,
        running: Option<usize>,
        source: impl FnMut(&mut [u8]) -> bool,
    ) -> Result<DiskImport> {
        if !s.valid() || !s.points.contains(&target) {
            return Ok(DiskImport::Corrupt);
        }
        let Some(seat) = self.disk_destination(dec, running, park) else {
            return Ok(DiskImport::Busy);
        };
        let result = dec.disk_import(
            &s.points,
            target,
            |d| {
                if seat != d.seq_active() {
                    let end = self.live_end();
                    if self.fed != 0 && end.is_none() {
                        return Ok(false);
                    }
                    self.turn(d, seat, end)?;
                }
                if self.fed != 0 && self.park_live(d, park)? != ParkOutcome::Parked {
                    return Ok(false);
                }
                self.clear();
                self.index = None;
                Ok(true)
            },
            source,
        )?;
        if let DiskImport::Hit { .. } = result {
            self.disk_ready = dec.seq_count() == 2;
            let len = target as usize;
            self.seq.extend_from_slice(&s.tokens[..len]);
            (self.fed, self.np, self.spec) = (len, s.np.min(len), true);
            let kept = |v: &[u32]| {
                v.iter()
                    .copied()
                    .filter(|p| *p <= target)
                    .map(|p| p as usize)
                    .collect()
            };
            self.marks.pins = kept(&s.pins);
            self.marks.headers = kept(&s.headers);
            self.marks.chunks = s
                .chunks
                .iter()
                .filter(|(_, end)| *end <= target)
                .map(|(start, end)| *start as usize..*end as usize)
                .collect();
            let (step, drop) = s.end_actions(target);
            if step {
                dec.step_first(target);
            }
            if drop {
                dec.checkpoint_drop(target);
            }
        }
        Ok(result)
    }

    /// Import into an empty session. The caller must explicitly park a live session.
    pub fn disk_import(
        &mut self,
        dec: &mut Decoder,
        s: &Stored,
        source: impl FnMut(&mut [u8]) -> bool,
    ) -> Result<bool> {
        let Some(&target) = s.points.last() else {
            return Ok(false);
        };
        Ok(matches!(
            self.disk_restore(dec, s, target, 0, source)?,
            DiskImport::Hit { .. }
        ))
    }
}

impl Stored {
    fn end_actions(&self, target: u32) -> (bool, bool) {
        let exact = target as usize == self.tokens.len();
        (exact && self.end_win, exact && self.end_new)
    }
}

/// What a request is compared by: its prompt with the image cells named by their content.
pub fn identity(prompt: &[u32], images: &[ImageCells<'_>]) -> Vec<u32> {
    images::Plan::new(prompt, images).ident(prompt).to_vec()
}

#[cfg(test)]
mod tests;
