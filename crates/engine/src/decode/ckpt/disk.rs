//! Whole conversations to and from disk: the cells below `len` and several checkpoints, moved through
//! one small staging buffer. Lengths and offsets always come from this decoder, never from the file.
use super::*;

mod budget;
pub use budget::{DISK_BLOCK, DISK_POINTS, DiskBudget, disk_budget};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiskImport {
    Hit {
        point: u32,
        staging: u64,
        slots: usize,
    },
    Budget,
    Busy,
    Corrupt,
}

fn keep_points(points: &[u32], target: u32, count: usize) -> &[u32] {
    let end = points.partition_point(|p| *p <= target);
    &points[end.saturating_sub(count)..end]
}

impl Decoder<'_> {
    pub fn expert_replica_active(&self) -> bool {
        self.replica.is_some()
    }

    /// Checkpoints that carry the complete state on their own, ascending.
    pub(crate) fn disk_points(&self) -> Vec<u32> {
        self.slots
            .iter()
            .filter(|s| s.h_src == HSrc::Plain { next: s.len } && s.len >= 8 && s.mtp_pos == s.len)
            .map(|s| s.len)
            .collect()
    }

    /// One conversation's checkpoints and cells. Transfers use the active
    /// seat's planes, even when two seats share the decoder.
    pub fn disk_bytes(&self, len: u32, points: usize) -> Option<u64> {
        if self.sweeping()
            || self.seq_count() > 2
            || self.pair.is_some()
            || self.split.is_some()
            || !(8..self.ctx).contains(&len)
            || !(1..=DISK_POINTS).contains(&points)
        {
            return None;
        }
        let cells = self
            .disk_planes(len)
            .iter()
            .try_fold(0u64, |sum, p| sum.checked_add(p.2))?;
        (points as u64)
            .checked_mul(self.checkpoint_bytes())?
            .checked_add(cells)
    }

    /// The cells below `len` of every cache, in the same order in both directions. Those of a tiered
    /// cache are read from and written to its host planes, which hold them in logical order.
    fn disk_planes(&self, len: u32) -> Vec<(&Buffer, u64, u64)> {
        let c = self.cache_layout();
        let cells = u64::from(len) * AttnCache::cell_bytes(self.kv_q8);
        let mut parts = Vec::with_capacity(3 * self.caches.len());
        for (i, cache) in self.caches.iter().enumerate() {
            let (kv, k, v) = if c.tiered() {
                (&self.hosts[i], c.hk(), c.hv())
            } else {
                (cache, c.k(), c.v())
            };
            parts.extend([
                (kv, k, cells),
                (kv, v, cells),
                (cache, c.pooled(), u64::from(len / 4) * 256),
            ]);
        }
        parts
    }

    /// Hands the state to `sink` piece by piece. `Ok(false)` = nothing lost, but nothing saved
    /// either: no memory for the staging buffer, or `sink` gave up.
    pub(crate) fn disk_export(
        &mut self,
        points: &[u32],
        mut sink: impl FnMut(&[u8]) -> bool,
    ) -> Result<bool> {
        let Some(&len) = points.last() else {
            return Ok(false);
        };
        if self.disk_bytes(len, points.len()).is_none()
            || !points.is_sorted_by(|a, b| a < b)
            || points.iter().any(|p| !self.disk_points().contains(p))
        {
            return Ok(false);
        }
        let room = self.disk_room()?;
        let room = self.fixed_stage.as_ref().map_or(room, |b| room.min(b.size));
        let staging = disk_budget(room, points.len(), false).staging;
        let Some(mut buf) = self.disk_stage(staging)? else {
            return Ok(false);
        };
        let mut run = || {
            if self.kv_hot < self.ctx {
                self.tier_sync(len)?;
            }
            let slot = |l: &u32| {
                let s = self.slots.iter().find(|s| s.len == *l);
                let b = &s.expect("no checkpoint at this length").buf;
                (b, 0, b.size)
            };
            let mut parts: Vec<_> = points.iter().map(slot).collect();
            parts.extend(self.disk_planes(len));
            for (cuts, n) in pieces(&parts, staging) {
                self.gpu.once(|r| {
                    for &(b, off, at, n) in &cuts {
                        r.copy(b, off, &buf, at, n);
                    }
                })?;
                // SAFETY: once waited for completion and this staging buffer is private.
                if !sink(unsafe { &buf.bytes_mut()[..n as usize] }) {
                    return Ok(false);
                }
            }
            Ok(true)
        };
        let result = run();
        self.disk_return(buf);
        result
    }

    /// Reserve all destination slots and staging *before* parking. A callback returning false
    /// leaves the live decoder unchanged. Once parked, only fully verified state is published.
    pub(crate) fn disk_import(
        &mut self,
        points: &[u32],
        target: u32,
        prepare: impl FnOnce(&mut Self) -> Result<bool>,
        mut source: impl FnMut(&mut [u8]) -> bool,
    ) -> Result<DiskImport> {
        let Some(&len) = points.last() else {
            return Ok(DiskImport::Corrupt);
        };
        if self.disk_bytes(len, points.len()).is_none()
            || !points.contains(&target)
            || points[0] < 8
            || !points.is_sorted_by(|a, b| a < b)
        {
            return Ok(DiskImport::Corrupt);
        }
        let desired = points.partition_point(|p| *p <= target);
        let desired = desired.min(budget::import_points(&self.host_cache, self.seq_count()));
        let budget = disk_budget(self.disk_room()?, desired, true);
        let lens = keep_points(points, target, budget.points);
        let Some(mut buf) = self.disk_stage(budget.staging)? else {
            return Ok(DiskImport::Budget);
        };
        let mut reserved = Vec::new();
        let result = (|| {
            if !self.disk_reserve(lens, &mut reserved)? {
                return Ok(DiskImport::Budget);
            }
            if !prepare(self)? {
                return Ok(DiskImport::Busy);
            }
            self.reset()?;
            let slot_size = self.checkpoint_bytes();
            // The input order is fixed by the file. Authenticate discarded checkpoints too.
            let mut parts: Vec<_> = points
                .iter()
                .map(|p| {
                    let b = reserved.iter().find(|s| s.len == *p).map(|s| &s.buf);
                    (b, 0, slot_size)
                })
                .collect();
            parts.extend(
                self.disk_planes(len)
                    .into_iter()
                    .map(|(b, o, n)| (Some(b), o, n)),
            );
            for (cuts, n) in pieces(&parts, budget.staging) {
                // SAFETY: the previous buffer use has completed and the worker is exclusive.
                if !source(unsafe { &mut buf.bytes_mut()[..n as usize] }) {
                    return Ok(DiskImport::Corrupt);
                }
                self.gpu.once(|r| {
                    for &(b, off, at, n) in &cuts {
                        if let Some(b) = b {
                            r.copy(&buf, at, b, off, n);
                        }
                    }
                })?;
            }
            Ok(DiskImport::Hit {
                point: target,
                staging: budget.staging,
                slots: lens.len(),
            })
        })();
        self.disk_return(buf);
        if matches!(result, Ok(DiskImport::Hit { .. })) {
            self.slots = reserved;
            if self.kv_hot < self.ctx {
                self.tier_replaced(target);
            }
            self.restore(target)?;
        } else {
            for s in reserved {
                if self.prompt_only {
                    self.slot_free.push(s.buf);
                } else {
                    self.free_cache(s.buf);
                }
            }
            if result.as_ref().is_ok_and(|r| *r == DiskImport::Corrupt) {
                if self.kv_hot < self.ctx {
                    self.tier_replaced(0);
                }
                self.reset()?;
            }
        }
        result
    }
}

fn refused<T>(r: Result<T>) -> Result<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(gpu::Error::OutOfBudget {
            heap: Heap::Host, ..
        }) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Cuts (buffer, offset, bytes) into transfer windows. Each copy is a tuple of
/// (buffer, offset, offset in the piece, bytes), and its size.
#[allow(clippy::type_complexity)]
fn pieces<B: Copy>(
    parts: &[(B, u64, u64)],
    size_limit: u64,
) -> Vec<(Vec<(B, u64, u64, u64)>, u64)> {
    let mut out = Vec::new();
    let (mut cur, mut fill) = (Vec::new(), 0);
    for &(b, off, size) in parts {
        let mut at = 0;
        while at < size {
            let n = (size - at).min(size_limit - fill);
            cur.push((b, off + at, fill, n));
            (at, fill) = (at + n, fill + n);
            if fill == size_limit {
                out.push((std::mem::take(&mut cur), fill));
                fill = 0;
            }
        }
    }
    if fill > 0 {
        out.push((cur, fill));
    }
    out
}

#[test]
fn pieces_cover_every_byte_once_and_in_order() {
    const PIECE: u64 = 64 << 20;
    let (a, b, c) = ("a", "b", "c");
    let parts = [
        (&a, 7, PIECE - 256),
        (&b, 0, 2 * PIECE + 512),
        (&c, 9, 256),
        (&a, 0, 0),
    ];
    let p = pieces(&parts, PIECE);
    let total: u64 = parts.iter().map(|p| p.2).sum();
    assert_eq!(p.iter().map(|p| p.1).sum::<u64>(), total);
    assert!(p[..p.len() - 1].iter().all(|p| p.1 == PIECE));
    let mut want = parts.iter().filter(|p| p.2 > 0).copied();
    let (mut cur, mut left) = (want.next().unwrap(), parts[0].2);
    for (cuts, n) in &p {
        let mut at = 0;
        for &(b, off, dst, len) in cuts {
            if left == 0 {
                cur = want.next().unwrap();
                left = cur.2;
            }
            assert_eq!((b, off, dst), (cur.0, cur.1 + cur.2 - left, at));
            (at, left) = (at + len, left - len);
        }
        assert_eq!(at, *n);
    }
    assert!(left == 0 && want.next().is_none());
    assert!(pieces::<&str>(&[], PIECE).is_empty());
}

#[test]
fn single_slot_keeps_the_requested_boundary() {
    let all = [8, 1024, 2048, 8192, 9000, 12000];
    for (i, p) in all.iter().enumerate() {
        assert_eq!(keep_points(&all, *p, 1), &all[i..=i]);
        assert_eq!(keep_points(&all, *p, 6), &all[..=i]);
    }
    for len in [
        u32::MAX as u64 - 1,
        u32::MAX as u64,
        1 << 32,
        (1 << 32) + 1,
        13 << 30,
    ] {
        for stage in [64, 32, 16, 8, 4].map(|n| n << 20) {
            let v = pieces(&[((), 0, len)], stage);
            assert_eq!(v.iter().map(|p| p.1).sum::<u64>(), len);
            assert!(v.iter().all(|p| p.1 <= stage));
        }
    }
}
