//! Copy the next groups of the frozen ranking to disjoint storage
//! released by the prefill indexers. No changes to the first 472 slots.
use super::*;

const GROUP: u64 = (416 << 20) / EXPERTS as u64;

pub(super) struct Tail<'a> {
    buf: &'a Buffer,
    start: u64,
    used: u64,
    capacity: u64,
    pub(super) extra: &'static [[u64; 4]],
}

/// Pinned groups never enter the mutable directory edit set. With
/// an empty suffix this is also the ordinary 472-slot experiment.
#[derive(Clone, Copy, Default)]
pub(super) struct Pinned(pub(super) &'static [[u64; 4]]);

impl Pinned {
    pub(super) fn has(self, key: usize) -> bool {
        self.0
            .get(key / EXPERTS)
            .is_some_and(|row| row[key % EXPERTS / 64] >> (key % 64) & 1 != 0)
    }
}

fn count(masks: &[[u64; 4]], bytes: u64) -> Result<&'static [[u64; 4]]> {
    let extra = suffix::suffix(masks.len(), bytes / GROUP).ok_or_else(invalid)?;
    let mut n = 0;
    for (a, b) in masks.iter().flatten().zip(extra.iter().flatten()) {
        if a & b != 0 {
            return Err(invalid());
        }
        n += u64::from(b.count_ones());
    }
    if extra.len() != masks.len() || n != bytes / GROUP || n == 0 {
        return Err(invalid());
    }
    Ok(extra)
}

impl<'a> Tail<'a> {
    pub(super) fn open(
        d: &'a Decoder<'_>,
        masks: &[[u64; 4]],
        mode: Option<&str>,
        persistent: bool,
    ) -> Result<Option<Self>> {
        if std::env::var("CRIMSON_EK_TAIL").as_deref() != Ok("1") {
            return Ok(None);
        }
        if !persistent || !matches!(mode, Some("adaptive" | "move128" | "move64")) || d.sweeping() {
            return Err(invalid());
        }
        let (buf, start, capacity) = d.sweep_tail().ok_or_else(invalid)?;
        let extra = count(masks, capacity)?;
        if start.checked_add(capacity) != Some(buf.size)
            || buf.addr.checked_add(buf.size).is_none()
            || !start.is_multiple_of(gpu::ALIGN)
        {
            return Err(invalid());
        }
        Ok(Some(Self {
            buf,
            start,
            capacity,
            extra,
            used: 0,
        }))
    }

    pub(super) fn selected(&self, layer: usize, id: usize) -> bool {
        self.extra[layer][id / 64] & (1u64 << (id % 64)) != 0
    }

    pub(super) fn part(&mut self, len: u64) -> Result<(&'a Buffer, u64)> {
        let at = self.start + self.used;
        self.used = self
            .used
            .checked_add(len)
            .filter(|n| *n <= self.capacity)
            .ok_or_else(invalid)?;
        Ok((self.buf, at))
    }

    pub(super) fn check(&self) -> Result<()> {
        if self.used != (self.capacity / GROUP) * GROUP {
            return Err(invalid());
        }
        eprintln!(
            "engine: KV tail start={} capacity={} groups={} payload={}",
            self.start,
            self.capacity,
            self.used / GROUP,
            self.used
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_ranked_suffix_cost_and_overlap() {
        let profiles = (4..=9)
            .map(|h| (h, 183, 131072))
            .chain((6..=9).map(|h| (h, 255, 0)))
            .chain((4..=9).map(|h| (h, 287, 1179648)))
            .chain((6..=9).map(|h| (h, 464, 393216)))
            .chain((6..=9).map(|h| (h, 568, 1441792)));
        for (h, n, slack) in profiles {
            let original = selection::masks(h).unwrap();
            let extra = count(original, n * GROUP + slack).unwrap();
            assert!(count(original, n * GROUP - 1).is_err());
            assert!(count(original, (n + 1) * GROUP).is_err());
            assert!(count(extra, n * GROUP).is_err());
            let total: u32 = original
                .iter()
                .flatten()
                .zip(extra.iter().flatten())
                .map(|(a, b)| (a | b).count_ones())
                .sum();
            assert_eq!(u64::from(total), SLOTS as u64 + n);
            let mut offsets = 0u64;
            for layer in extra {
                for stride in [136u64, 136, 144] {
                    for &word in layer {
                        offsets += u64::from(word.count_ones()) * (stride << 20) / 256;
                    }
                }
            }
            assert_eq!(offsets, n * GROUP);
        }
        assert!(count(selection::masks(5).unwrap(), 255 * GROUP).is_err());
        assert!(count(selection::masks(4).unwrap(), 255 * GROUP).is_err());
        assert!(count(selection::masks(9).unwrap(), 0).is_err());
    }
}
