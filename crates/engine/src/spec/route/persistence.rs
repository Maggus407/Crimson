//! A disk entry describes one conversation. Selection happens before any
//! reader can mutate the decoder, and teardown visits each resident once.
use super::*;

// (seat, fed tokens, last use). Never replace an active generation.
fn destination(
    seats: &[(usize, usize, u64)],
    running: Option<usize>,
    park: usize,
) -> Option<usize> {
    seats
        .iter()
        .filter(|s| Some(s.0) != running && (s.1 == 0 || park > 0))
        .min_by_key(|s| (s.1 != 0, s.2))
        .map(|s| s.0)
}

// The active seat is visited first, then the second seat, then the shelf
// in descending order of use. Keep the actual recency for quota eviction.
fn ranks(uses: &[u64]) -> Vec<usize> {
    let mut order: Vec<_> = (0..uses.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(uses[i]));
    let mut result = vec![0; uses.len()];
    for (rank, i) in order.into_iter().enumerate() {
        result[i] = rank;
    }
    result
}

impl Session {
    pub(in crate::spec) fn disk_layout(&self, dec: &Decoder) -> bool {
        let live = dec.seq_active();
        dec.pair_other().is_none()
            && self.pinned == 0
            && match dec.seq_count() {
                1 => self.away.is_empty(),
                2 => {
                    self.away.len() == 2
                        && self.away[live].is_none()
                        && self.away[1 - live].is_some()
                }
                _ => false,
            }
    }

    pub(in crate::spec) fn disk_destination(
        &self,
        dec: &Decoder,
        running: Option<usize>,
        park: usize,
    ) -> Option<usize> {
        if !self.disk_layout(dec) || running.is_some_and(|s| s >= dec.seq_count()) {
            return None;
        }
        let live = dec.seq_active();
        if self.away.is_empty() {
            return running.is_none().then_some(live);
        }
        let other = self.away[1 - live].as_ref()?;
        destination(
            &[
                (live, self.fed, self.used),
                (1 - live, other.fed, other.used),
            ],
            running,
            park,
        )
    }

    /// Avoid reading a file if the other resident already has the prefix.
    pub(in crate::spec) fn disk_other_reach(&self, dec: &Decoder, ident: &[u32]) -> usize {
        if self.away.is_empty() || !self.disk_layout(dec) {
            return 0;
        }
        let i = 1 - dec.seq_active();
        let a = self.away[i].as_ref().expect("checked resident layout");
        if !a.spec || a.fed == 0 {
            return 0;
        }
        let cap = ident.len().saturating_sub(1);
        let same = common(ident, &a.seq[..a.fed]).min(cap);
        if same == a.fed {
            a.fed
        } else {
            dec.seq_checkpoint_at(i, same as u32).unwrap_or_default() as usize
        }
    }

    /// Orderly teardown only. Each callback sees just the active sequence.
    /// Finish both residents before allowing an unpark to overwrite either.
    pub fn disk_visit(
        &mut self,
        dec: &mut Decoder,
        mut visit: impl FnMut(&mut Self, &mut Decoder, usize) -> Result<()>,
    ) -> Result<()> {
        if !self.disk_layout(dec) {
            return Ok(());
        }
        let n = dec.seq_count();
        let order = if n == 1 {
            (0..=self.parked()).collect()
        } else {
            // disk_next_parked walks the shelf in park order. Ranking
            // instead uses the request each of those conversations served.
            let mut parked: Vec<_> = self.shelf.iter().collect();
            parked.sort_unstable_by_key(|s| std::cmp::Reverse(s.used));
            let other = self.away[1 - dec.seq_active()].as_ref().unwrap();
            let mut times = vec![
                if self.fed == 0 { 0 } else { self.used },
                if other.fed == 0 { 0 } else { other.used },
            ];
            times.extend(parked.iter().map(|s| s.marks.last_request));
            ranks(&times)
        };
        for (i, rank) in order.into_iter().enumerate() {
            if i >= n {
                if !self.disk_next_parked(dec)? {
                    break;
                }
            } else if i > 0 {
                self.clear();
                self.index = None;
                self.turn(dec, 1 - dec.seq_active(), None)?;
            }
            visit(self, dec, rank)?;
            if n == 2 {
                // A finished export cannot starve the other seat's staging.
                dec.disk_retain(&[]);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_empty_seats_first_and_never_park_a_running_job() {
        let seats = [(0, 123, 1), (1, 0, 2)];
        assert_eq!(destination(&seats, None, 0), Some(1));
        assert_eq!(destination(&seats, None, 8), Some(1));
        assert_eq!(destination(&seats, Some(1), 0), None);
        assert_eq!(destination(&seats, Some(1), 8), Some(0));
        let full = [(1, 400, 6), (0, 123, 1)];
        assert_eq!(destination(&full, None, 0), None);
        assert_eq!(destination(&full, None, 8), Some(0));
        assert_eq!(destination(&full, Some(0), 8), Some(1));
    }

    #[test]
    fn quota_follows_last_use_across_both_seats_and_shelf() {
        assert_eq!(ranks(&[1, 5, 3, 2]), [3, 0, 1, 2]);
        assert_eq!(ranks(&[0, 3, 2]), [2, 0, 1]);
        assert_eq!(ranks(&[4, 4]), [0, 1]);
    }
}
