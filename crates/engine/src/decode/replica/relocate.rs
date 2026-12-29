//! Only used by the opt-in single-worker experiment. Physical slots keep
//! the original (non-contiguous) Gate/Up/Down offsets for their entire life.
use super::*;

const BYTES: [u64; 3] = [136 << 12, 136 << 12, 144 << 12];

#[derive(Clone, Debug, PartialEq)]
struct Layout {
    // Layer-major expert key, or the spare slot.
    owners: Vec<Option<usize>>,
}

impl Layout {
    fn new(masks: &[[u64; 4]]) -> Option<Self> {
        let owners: Vec<_> = (0..masks.len() * EXPERTS)
            .filter(|&key| masks[key / EXPERTS][key % EXPERTS / 64] >> (key % 64) & 1 != 0)
            .map(Some)
            .collect();
        (owners.len() == SLOTS).then_some(Self { owners })
    }

    // plan keeps every retained key in its original slot. Each eviction
    // restores three host addresses and each arrival installs three device
    // addresses. Include the spare even when no replacement fills it.
    fn edits<'a>(&'a self, next: &'a Self) -> impl Iterator<Item = (usize, Option<usize>)> + 'a {
        self.owners
            .iter()
            .zip(&next.owners)
            .enumerate()
            .filter(|(_, (old, new))| old != new)
            .flat_map(|(slot, (&old, &new))| {
                old.map(|key| (key, None))
                    .into_iter()
                    .chain(new.map(|key| (key, Some(slot))))
            })
    }

    fn plan(&self, desired: &[bool], expected: usize) -> Option<(Self, Vec<(usize, usize)>)> {
        let mut next = self.clone();
        let mut pending = desired.to_vec();
        for owner in &mut next.owners {
            if let Some(key) = *owner {
                if *pending.get(key)? {
                    pending[key] = false;
                } else {
                    *owner = None;
                }
            }
        }
        let mut moves = Vec::new();
        let mut free = next
            .owners
            .iter_mut()
            .enumerate()
            .filter(|(_, key)| key.is_none());
        for (key, &load) in pending.iter().enumerate() {
            if load {
                let (slot, owner) = free.next()?;
                *owner = Some(key);
                moves.push((slot, key));
            }
        }
        if free.count() > 1 || moves.len() != expected {
            return None;
        }
        Some((next, moves))
    }
}

pub(super) struct Relocate<'g> {
    // Borrow the exact weight buffers validated when constructing the initial copy.
    sources: Vec<(&'g Buffer, u64)>,
    offsets: Vec<[u64; 3]>,
    original: Layout,
    current: Layout,
    pub(super) pinned: tail::Pinned,
    directory_at: u64,
    reusable: Option<Commands<'g>>,
}

fn entry(key: usize, part: usize) -> usize {
    ((key / EXPERTS * 3 + part) * EXPERTS + key % EXPERTS) * 8
}

impl<'g> Relocate<'g> {
    pub fn new(
        masks: &[[u64; 4]],
        sources: Vec<(&'g Buffer, u64)>,
        base: u64,
        directory: &[u8],
        directory_at: u64,
        reusable: Option<Commands<'g>>,
        pinned: tail::Pinned,
    ) -> Result<Self> {
        let original = Layout::new(masks).ok_or_else(invalid)?;
        if (!pinned.0.is_empty() && pinned.0.len() != masks.len())
            || original.owners.iter().flatten().any(|&key| pinned.has(key))
            || sources.len() != 3 * masks.len()
            || directory.len() != sources.len() * ROW_BYTES as usize
        {
            return Err(invalid());
        }
        let mut offsets = Vec::with_capacity(SLOTS);
        let mut ranges = Vec::new();
        for key in original.owners.iter().flatten() {
            let mut slot = [0; 3];
            for part in 0..3 {
                let at = entry(*key, part);
                let addr = u64::from_ne_bytes(directory[at..at + 8].try_into().unwrap());
                slot[part] = addr.checked_sub(base).ok_or_else(invalid)?;
                ranges.push((slot[part], BYTES[part]));
            }
            offsets.push(slot);
        }
        ranges.sort_unstable();
        let mut end = 0;
        for (at, len) in ranges {
            if at != end {
                return Err(invalid());
            }
            end = end.checked_add(len).ok_or_else(invalid)?;
        }
        if end != PAYLOAD {
            return Err(invalid());
        }
        Ok(Self {
            sources,
            offsets,
            directory_at,
            reusable,
            pinned,
            current: original.clone(),
            original,
        })
    }

    pub fn reset(&mut self) {
        self.current.clone_from(&self.original);
    }

    pub fn apply(
        &mut self,
        gpu: &'g Gpu,
        dst: &Buffer,
        desired: &[bool],
        expected: usize,
        // Diagnostic only. Some(true) requires the original slot order.
        probe: Option<bool>,
        name: &str,
    ) -> Result<(u64, usize)> {
        let start = std::time::Instant::now();
        if desired.len() * 3 != self.sources.len() * EXPERTS
            || self.directory_at < PAYLOAD
            || self
                .directory_at
                .checked_add(DIRECTORY_BYTES)
                .is_none_or(|end| end > dst.size)
        {
            return Err(invalid());
        }
        let (next, moves) = self.current.plan(desired, expected).ok_or_else(invalid)?;
        if probe == Some(true) && next != self.original {
            return Err(invalid());
        }
        let mut patches = Vec::with_capacity((2 * expected + 1) * 3);
        for (key, slot) in self.current.edits(&next) {
            // A corrupt recommendation may never redirect a pinned entry,
            // even on rollback. Fail before any copy is recorded.
            if self.pinned.has(key) {
                return Err(invalid());
            }
            for (part, len) in BYTES.into_iter().enumerate() {
                let addr = match slot {
                    Some(i) => dst.addr + self.offsets[i][part],
                    None => {
                        let (src, offset) = self.sources[key / EXPERTS * 3 + part];
                        src.addr + offset + (key % EXPERTS) as u64 * len
                    }
                };
                patches.push((
                    self.directory_at + entry(key, part) as u64,
                    addr.to_ne_bytes(),
                ));
            }
        }
        // All previous readers have fenced. No other queue or decoder may
        // access the arena until this single submission has completed.
        let planned = start.elapsed();
        let mut rec = if probe.is_some() {
            gpu.record_sections()?
        } else if let Some(cmd) = self.reusable.take() {
            cmd.rerecord()?
        } else {
            gpu.record(false)?
        };
        rec.barrier();
        // Host intervals are disjoint. Include the initial barrier in setup
        // and the trailing barrier and timestamp in each recorded section.
        let setup = start.elapsed();
        let mut bytes = 0;
        for (slot, key) in moves {
            for (part, len) in BYTES.into_iter().enumerate() {
                let (src, offset) = self.sources[key / EXPERTS * 3 + part];
                bytes += rec.copy_bytes(
                    src,
                    offset + (key % EXPERTS) as u64 * len,
                    dst,
                    self.offsets[slot][part],
                    len,
                );
            }
        }
        rec.barrier();
        rec.section("expert_copy");
        let copies = start.elapsed();
        for (at, addr) in &patches {
            rec.update_words(dst, *at, addr);
        }
        rec.barrier();
        rec.section("directory");
        let updated = start.elapsed();
        let cmd = rec.finish()?;
        let finished = start.elapsed();
        let before = gpu.clock();
        let timings = gpu.run(&cmd)?;
        let ran = start.elapsed();
        let host = gpu.clock() - before;
        // gpu.run has fenced all reads of the old recording. Only the
        // standard move path reuses its command buffer across requests.
        if probe.is_none() {
            self.reusable = Some(cmd);
        } else {
            drop(cmd);
        }
        let released = start.elapsed();
        if let Some(restored) = probe {
            let t = timings.ok_or_else(invalid)?;
            eprintln!(
                "engine: return128 restored={restored} plan_us={} record_us={} setup_us={} copies_us={} update_us={} finish_us={} submit_us={:.2} wait_us={:.2} gpu_copy_us={:.2} gpu_directory_us={:.2} gpu_total_us={:.2}",
                planned.as_micros(),
                (finished - planned).as_micros(),
                (setup - planned).as_micros(),
                (copies - setup).as_micros(),
                (updated - copies).as_micros(),
                (finished - updated).as_micros(),
                host.submit_s * 1e6,
                host.wait_s * 1e6,
                t.each[0].1,
                t.each[1].1,
                t.total_us
            );
        }
        if probe.is_none() {
            // No GPU timestamps in the regular experiment. The durations
            // bracket the same submission, including command buffer release.
            eprintln!(
                "engine: {name} host plan_us={} setup_us={} copies_us={} update_us={} finish_us={} run_us={} submit_us={:.2} wait_us={:.2} recycle_us={}",
                planned.as_micros(),
                (setup - planned).as_micros(),
                (copies - setup).as_micros(),
                (updated - copies).as_micros(),
                (finished - updated).as_micros(),
                (ran - finished).as_micros(),
                host.submit_s * 1e6,
                host.wait_s * 1e6,
                (released - ran).as_micros()
            );
        }
        self.current = next;
        Ok((bytes, patches.len() * 8))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn directory_edits_follow_slot_ownership() {
        for h in 4..=9 {
            let original = Layout::new(selection::masks(h).unwrap()).unwrap();
            let index = |layout: &Layout| {
                let mut slots = vec![None; h * EXPERTS];
                for (i, key) in layout.owners.iter().enumerate() {
                    if let Some(k) = key {
                        slots[*k] = Some(i);
                    }
                }
                slots
            };
            let fixed = index(&original);
            let mut actual = fixed.clone();
            let mut current = original;
            for step in 0..5 {
                let mut desired: Vec<_> = actual.iter().map(Option::is_some).collect();
                if step == 4 {
                    desired = fixed.iter().map(Option::is_some).collect();
                } else {
                    for (i, _) in actual
                        .iter()
                        .enumerate()
                        .filter(|(_, x)| x.is_some())
                        .skip(step * 37)
                        .take(16 + usize::from(step == 0))
                    {
                        desired[i] = false;
                    }
                    for (i, _) in actual
                        .iter()
                        .enumerate()
                        .filter(|(_, x)| x.is_none())
                        .skip(step * 41)
                        .take(16)
                    {
                        desired[i] = true;
                    }
                }
                let loads = desired
                    .iter()
                    .zip(&actual)
                    .filter(|(want, slot)| **want && slot.is_none())
                    .count();
                let (next, _) = current.plan(&desired, loads).unwrap();
                for (key, slot) in current.edits(&next) {
                    assert_ne!(actual[key].is_some(), slot.is_some());
                    actual[key] = slot;
                }
                assert_eq!(actual, index(&next));
                assert_eq!(next.edits(&next).count(), 0);
                current = next;
            }
        }
    }

    #[test]
    fn layout_swap_and_return() {
        for h in 4..=9 {
            let original = Layout::new(selection::masks(h).unwrap()).unwrap();
            let mut fixed = vec![false; h * EXPERTS];
            for &key in original.owners.iter().flatten() {
                fixed[key] = true;
            }
            let mut desired = fixed.clone();
            for key in original.owners.iter().flatten().take(17) {
                desired[*key] = false;
            }
            for key in (0..fixed.len()).filter(|&i| !fixed[i]).take(16) {
                desired[key] = true;
            }
            assert!(original.plan(&desired, 15).is_none());
            let (next, changes) = original.plan(&desired, 16).unwrap();
            assert_eq!(changes.len(), 16);
            assert_eq!(next.owners.iter().flatten().count(), 471);
            assert_eq!(next.owners[17..], original.owners[17..]);
            let (restored, back) = next.plan(&fixed, 17).unwrap();
            assert_eq!(back.len(), 17);
            assert_eq!(restored, original);
            assert!(next.plan(&vec![true; fixed.len()], 0).is_none());
            assert!(next.plan(&vec![false; fixed.len()], 0).is_none());
        }
    }

    #[test]
    fn all_rows_are_disjoint() {
        assert_eq!(BYTES.iter().sum::<u64>() * SLOTS as u64, PAYLOAD);
        let mut entries: Vec<_> = (0..9 * EXPERTS)
            .flat_map(|key| (0..3).map(move |part| entry(key, part)))
            .collect();
        entries.sort_unstable();
        assert!(
            entries
                .iter()
                .enumerate()
                .all(|(i, &offset)| offset == i * 8)
        );
    }
}
