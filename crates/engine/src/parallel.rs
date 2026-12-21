//! Model-independent placement and packet sizing for contiguous decoder stacks.
//! The adapter defines its legal boundaries, tensor planes and state migration.
//! This module neither knows the checkpoint family nor opens a GPU.
use std::ops::Range;
mod balance;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout<'a> {
    pub layers: usize,
    pub vocabulary: u32,
    /// The complete input embedding/injection must be on the first stage.
    pub first_cut: usize,
    /// Bytes per real token for each plane, in producer/consumer order.
    pub planes: &'a [u64],
    pub alignment: usize,
    /// The adapter can export the complete state for the owned layers.
    pub can_migrate: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Partition {
    pub prefill: Range<usize>,
    pub resident: Range<usize>,
    pub decode: Option<Range<usize>>,
}

#[derive(Clone, Debug)]
pub struct Schedule {
    pub ranks: Vec<Partition>,
    pub vocabulary: u32,
    pub chunk: usize,
    alignment: usize,
    row_bytes: usize,
    pub migrate: bool,
}

impl Layout<'_> {
    pub fn compile(self, cuts: &[usize], chunk: usize, migrate: bool) -> Result<Schedule, String> {
        if self.layers == 0
            || self.vocabulary == 0
            || self.first_cut == 0
            || self.first_cut > self.layers
            || self.planes.is_empty()
            || self
                .planes
                .iter()
                .any(|&width| width == 0 || !width.is_multiple_of(4))
            || self.alignment == 0
            || chunk == 0
            || !chunk.is_multiple_of(self.alignment)
        {
            return Err("invalid decoder layout or chunk".into());
        }
        if migrate && (!self.can_migrate || cuts.is_empty()) {
            return Err(
                "state migration requires multiple stages and an adapter supporting it".into(),
            );
        }
        let bytes = self
            .planes
            .iter()
            .try_fold(0u64, |sum, w| sum.checked_add(*w))
            .and_then(|n| usize::try_from(n).ok())
            .ok_or("row byte overflow")?;
        if bytes
            .checked_mul(chunk)
            .is_none_or(|n| n > isize::MAX as usize)
        {
            return Err("chunk byte overflow".into());
        }
        let mut at = 0;
        let mut ranks = Vec::new();
        for end in cuts.iter().copied().chain([self.layers]) {
            if end <= at || end > self.layers || end < self.first_cut {
                return Err("illegal layer boundary".into());
            }
            let prefill = at..end;
            let resident = if migrate && at == 0 {
                0..self.layers
            } else {
                prefill.clone()
            };
            let decode = (!migrate || at == 0).then(|| resident.clone());
            ranks.push(Partition {
                prefill,
                resident,
                decode,
            });
            at = end;
        }
        Ok(Schedule {
            ranks,
            vocabulary: self.vocabulary,
            chunk,
            alignment: self.alignment,
            row_bytes: bytes,
            migrate,
        })
    }
}

impl Schedule {
    pub fn packet_bytes(&self, rows: usize) -> Option<usize> {
        (1..=self.chunk)
            .contains(&rows)
            .then(|| self.row_bytes * rows)
    }
    /// Last token is a decode step. Padding of prefill never enters the prefix.
    pub fn fits(&self, base: usize, len: usize, ctx: usize) -> bool {
        len <= ctx
            && len > base
            && (len - base - 1)
                .checked_next_multiple_of(self.alignment)
                .is_some_and(|padded| padded <= ctx - base)
    }
    /// Small prompts can run entirely on the full replica.
    pub fn split_prompt(&self, len: usize) -> bool {
        self.ranks.len() > 1 && (!self.migrate || len.saturating_sub(1) > self.chunk)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const DENSE: Layout<'static> = Layout {
        layers: 7,
        vocabulary: 123,
        first_cut: 1,
        planes: &[12],
        alignment: 8,
        can_migrate: false,
    };

    #[test]
    fn synthetic_dense_is_independent_of_stage_count() {
        let layer = |i: usize, x: [i32; 3]| [x[0] + x[2], x[0] - x[1] + i as i32, x[1] + 2 * x[2]];
        let rows: Vec<_> = (0..35).map(|i| [i, -i, i * 3]).collect();
        let expected: Vec<_> = rows
            .iter()
            .map(|&x| (0..7).fold(x, |v, i| layer(i, v)))
            .collect();
        for cuts in [&[][..], &[3], &[1, 5]] {
            let schedule = DENSE.compile(cuts, 16, false).unwrap();
            let mut out = Vec::new();
            for batch in rows.chunks(schedule.chunk) {
                let mut values = batch.to_vec();
                for rank in &schedule.ranks {
                    assert_eq!(rank.decode.as_ref(), Some(&rank.prefill));
                    let mut packet = Vec::new();
                    for &x in &values {
                        let y = rank.prefill.clone().fold(x, |v, i| layer(i, v));
                        packet.extend(y.into_iter().flat_map(i32::to_le_bytes));
                    }
                    assert_eq!(Some(packet.len()), schedule.packet_bytes(values.len()));
                    values = packet
                        .chunks_exact(12)
                        .map(|b| {
                            std::array::from_fn(|i| {
                                i32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap())
                            })
                        })
                        .collect();
                }
                out.extend(values);
            }
            assert_eq!(out, expected);
        }
    }

    #[test]
    fn routed_decoder_preserves_experts_and_history_across_handoff() {
        // A different ABI with two planes and data-dependent expert choices.
        // Every layer owns a running sum. A missing or duplicate transfer
        // changes both the expert selected and the next output.
        let model = Layout {
            layers: 11,
            vocabulary: 251,
            first_cut: 3,
            planes: &[8, 4],
            alignment: 4,
            can_migrate: true,
        };
        let run = |plan: Schedule| {
            let mut state = vec![[0u64; 11]; plan.ranks.len()];
            let mut route = Vec::new();
            let mut output = Vec::new();
            for pos in 0..61 {
                let mut value = pos + 7;
                if pos == 47 && plan.migrate {
                    for (i, part) in plan.ranks.iter().enumerate().skip(1) {
                        let suffix = part.prefill.clone();
                        let source = state[i];
                        state[0][suffix.clone()].copy_from_slice(&source[suffix]);
                    }
                }
                for (rank, part) in plan.ranks.iter().enumerate() {
                    let layers = if pos < 47 {
                        &part.prefill
                    } else if let Some(decode) = &part.decode {
                        decode
                    } else {
                        continue;
                    };
                    for layer in layers.clone() {
                        assert!(part.resident.contains(&layer));
                        let history = &mut state[rank][layer];
                        let expert = (value + *history) % 5;
                        route.push(expert);
                        value = (value * (expert + 1) + *history + layer as u64) % 251;
                        *history += value;
                    }
                }
                output.push(value);
            }
            (route, output)
        };
        let expected = run(model.compile(&[], 12, false).unwrap());
        for cut in 3..model.layers {
            for migrate in [false, true] {
                let plan = model.compile(&[cut], 12, migrate).unwrap();
                assert_eq!(plan.packet_bytes(11), Some(132));
                assert_eq!(run(plan), expected);
            }
        }
        assert_eq!(
            run(model.compile(&[3, 4, 6, 8, 9, 10], 12, true).unwrap()),
            expected
        );
        assert!(model.compile(&[2], 12, true).is_err());
    }

    #[test]
    fn invalid_layouts_and_boundaries() {
        for c in [&[0][..], &[7], &[8], &[3, 3], &[4, 3]] {
            assert!(DENSE.compile(c, 16, false).is_err());
        }
        assert!(DENSE.compile(&[3], 16, true).is_err());
        assert!(DENSE.compile(&[3], 15, false).is_err());
        for planes in [&[][..], &[0], &[7], &[u64::MAX - 3, 4], &[1 << 62]] {
            assert!(Layout { planes, ..DENSE }.compile(&[3], 16, false).is_err());
        }
        let plan = Layout {
            can_migrate: true,
            ..DENSE
        }
        .compile(&[2], 16, true)
        .unwrap();
        assert_eq!(plan.ranks[0].resident, 0..7);
        assert!(plan.ranks[1].decode.is_none());
        assert!(!plan.split_prompt(17));
        assert!(plan.split_prompt(18));
        assert!(plan.fits(0, 32, 32));
        assert!(!plan.fits(1, 32, 32));
        assert!(plan.packet_bytes(0).is_none());
        assert!(plan.packet_bytes(17).is_none());
    }
}
