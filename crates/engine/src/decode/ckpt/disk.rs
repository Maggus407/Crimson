//! Whole conversations to and from disk: the cells below `len` and several checkpoints, moved through
//! one small staging buffer. Lengths and offsets always come from this decoder, never from the file.
use super::*;

/// Bytes per piece. Both directions cut the same byte stream at the same places.
const PIECE: u64 = 64 << 20;

impl Decoder<'_> {
    /// Checkpoints that carry the complete state on their own, ascending.
    pub(crate) fn disk_points(&self) -> Vec<u32> {
        self.slots
            .iter()
            .filter(|s| s.h_src == HSrc::Plain { next: s.len } && s.mtp_pos == s.len)
            .map(|s| s.len)
            .collect()
    }

    /// Size of `points` checkpoints and the cells below `len`; `None` = not a length this decoder
    /// can hold, or more than one resident sequence.
    pub fn disk_bytes(&self, len: u32, points: usize) -> Option<u64> {
        if self.sweeping() || self.seq_count() != 1 || !(8..self.ctx).contains(&len) || points == 0
        {
            return None;
        }
        let cells = self.disk_planes(len).iter().map(|p| p.2).sum::<u64>();
        Some(points as u64 * self.checkpoint_bytes() + cells)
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
        let len = *points.last().expect("a checkpoint");
        let Some(mut buf) = self.disk_staging()? else {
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
            for (cuts, n) in pieces(&parts) {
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
        self.free_cache(buf);
        result
    }

    /// The reverse, over whatever the decoder holds: park that first. After `Ok(false)` the decoder
    /// is reset and empty. Afterwards it stands at the last of `points`.
    pub(crate) fn disk_import(
        &mut self,
        points: &[u32],
        mut source: impl FnMut(&mut [u8]) -> bool,
    ) -> Result<bool> {
        let len = *points.last().expect("a checkpoint");
        assert!(points.len() <= CKPT_SLOTS && points.is_sorted_by(|a, b| a < b));
        self.reset()?;
        let Some(mut buf) = self.disk_staging()? else {
            return Ok(false);
        };
        let result = self.disk_slots(points).and_then(|ok| {
            if !ok {
                return Ok(false);
            }
            let mut parts: Vec<_> = (self.slots.iter())
                .map(|s| (&s.buf, 0, s.buf.size))
                .collect();
            parts.extend(self.disk_planes(len));
            for (cuts, n) in pieces(&parts) {
                // SAFETY: the copies out of this private buffer have completed.
                if !source(unsafe { &mut buf.bytes_mut()[..n as usize] }) {
                    return Ok(false);
                }
                self.gpu.once(|r| {
                    for &(b, off, at, n) in &cuts {
                        r.copy(&buf, at, b, off, n);
                    }
                })?;
            }
            Ok(true)
        });
        self.free_cache(buf);
        let done = matches!(result, Ok(true));
        if self.kv_hot < self.ctx {
            self.tier_replaced(if done { len } else { 0 });
        }
        if done {
            self.restore(len)?;
        } else {
            self.reset()?;
        }
        result
    }

    fn disk_staging(&mut self) -> Result<Option<Buffer>> {
        refused(
            self.cache_room(PIECE, HOST_KEEP, false)
                .and_then(|_| self.cache_buffer(PIECE)),
        )
    }

    /// Empty checkpoints at `points`, to be filled. `false` = host memory is short.
    fn disk_slots(&mut self, points: &[u32]) -> Result<bool> {
        for &len in points {
            let buf = match self.slot_free.pop() {
                Some(b) => b,
                None => {
                    let n = self.checkpoint_bytes();
                    let room = self.cache_room(n, HOST_KEEP, false);
                    match refused(room.and_then(|_| self.cache_buffer(n)))? {
                        Some(b) => b,
                        None => return Ok(false),
                    }
                }
            };
            self.slots.push(Slot {
                len,
                h_src: HSrc::Plain { next: len },
                mtp_pos: len,
                buf,
            });
        }
        Ok(true)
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

/// Cuts `parts` (buffer, offset, bytes) into pieces of at most [`PIECE`] bytes: the copies of each as
/// (buffer, offset, offset in the piece, bytes), and its size.
#[allow(clippy::type_complexity)]
fn pieces<'b, B>(parts: &[(&'b B, u64, u64)]) -> Vec<(Vec<(&'b B, u64, u64, u64)>, u64)> {
    let mut out = Vec::new();
    let (mut cur, mut fill) = (Vec::new(), 0);
    for &(b, off, size) in parts {
        let mut at = 0;
        while at < size {
            let n = (size - at).min(PIECE - fill);
            cur.push((b, off + at, fill, n));
            (at, fill) = (at + n, fill + n);
            if fill == PIECE {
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
    let (a, b, c) = ("a", "b", "c");
    let parts = [
        (&a, 7, PIECE - 256),
        (&b, 0, 2 * PIECE + 512),
        (&c, 9, 256),
        (&a, 0, 0),
    ];
    let p = pieces(&parts);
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
    assert!(pieces::<&str>(&[]).is_empty());
}
