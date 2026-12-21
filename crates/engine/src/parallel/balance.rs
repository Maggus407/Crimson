//! Contiguous placement. Speeds are relative, not inferred from memory size.
use super::*;

impl Layout<'_> {
    /// Minimize the slowest stage, breaking ties by total squared stage time.
    /// The caller can exclude intervals that do not fit the device's heaps.
    pub fn balance(
        self,
        speeds: &[u32],
        mut fits: impl FnMut(usize, Range<usize>) -> bool,
    ) -> Result<Vec<usize>, String> {
        let n = speeds.len();
        if self.first_cut == 0
            || self.first_cut > self.layers
            || n == 0
            || n - 1 > self.layers - self.first_cut
            || speeds.contains(&0)
        {
            return Err("need a positive speed and a legal nonempty span per device".into());
        }
        // State at each boundary is the best prefix ending there. Minimize
        // maximum stage time first. A second pass optimizes the tie breaker
        // under this bound, even if a later stage dominates the maximum.
        let len = self.layers.checked_add(1).ok_or("layer count overflow")?;
        let mut edges = Vec::new();
        let mut best = vec![f64::INFINITY; len];
        best[0] = 0.;
        for (rank, &speed) in speeds.iter().enumerate() {
            let mut candidates = Vec::new();
            let mut next = vec![f64::INFINITY; len];
            for (start, &score) in best.iter().enumerate().filter(|(_, s)| s.is_finite()) {
                let lo = if rank + 1 == n {
                    self.layers
                } else {
                    (start + 1).max(self.first_cut)
                };
                let hi = self.layers - (n - rank - 1);
                for (end, slot) in next.iter_mut().enumerate().take(hi + 1).skip(lo) {
                    if fits(rank, start..end) {
                        let time = (end - start) as f64 / f64::from(speed);
                        candidates.push((start, end, time));
                        *slot = slot.min(score.max(time));
                    }
                }
            }
            if candidates.is_empty() {
                return Err(format!("no feasible layer placement through device {rank}"));
            }
            edges.push(candidates);
            best = next;
        }
        let limit = best[self.layers];
        let mut parent = Vec::new();
        best.fill(f64::INFINITY);
        best[0] = 0.;
        for candidates in edges {
            let mut prev = vec![0; len];
            let mut next = vec![f64::INFINITY; len];
            for (start, end, time) in candidates {
                let score = best[start] + time * time;
                if time <= limit && score < next[end] {
                    next[end] = score;
                    prev[end] = start;
                }
            }
            best = next;
            parent.push(prev);
        }
        let mut end = self.layers;
        let mut cuts = Vec::new();
        for row in parent.iter().skip(1).rev() {
            end = row[end];
            cuts.push(end);
        }
        cuts.reverse();
        Ok(cuts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const STACK: Layout<'static> = Layout {
        layers: 40,
        first_cut: 2,
        planes: &[4],
        alignment: 1,
        vocabulary: 123,
        can_migrate: true,
    };
    #[test]
    fn balance_uneven_and_constrained() {
        for n in [1, 2, 3, 4, 7, 8, 16, 39] {
            let cuts = STACK.balance(&vec![1; n], |_, _| true).unwrap();
            let plan = STACK.compile(&cuts, 16, n > 1).unwrap();
            assert_eq!(plan.ranks.len(), n);
            assert!(
                plan.ranks
                    .iter()
                    .all(|p| p.prefill.len() <= 40usize.div_ceil(n))
            );
        }
        assert_eq!(STACK.balance(&[1, 2, 1], |_, _| true).unwrap(), [10, 30]);
        assert_eq!(
            STACK
                .balance(&[1, 1, 1], |i, r| r.len() <= [8, 18, 14][i])
                .unwrap(),
            [8, 26]
        );
        assert!(
            STACK
                .balance(&[1; 4], |i, r| i != 2 || r.is_empty())
                .is_err()
        );
        for v in [vec![], vec![1, 0], vec![1; 40]] {
            assert!(STACK.balance(&v, |_, _| true).is_err());
        }
    }
}
