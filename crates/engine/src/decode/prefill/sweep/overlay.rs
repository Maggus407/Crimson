//! One physical allocation, two lifetimes. During cold prefill all ten
//! indexers follow the full history arena. After the fenced handoff every
//! decode view ends before the tail, including its raw indexer keys.
//! The complete Q8 mirror, MTP cache, slot tables and context limit remain.
use super::*;

pub(super) fn requested() -> bool {
    cfg!(feature = "kv-overlap") && std::env::var("PF_C102_OVERLAY").as_deref() == Ok("1")
}

fn unavailable() -> gpu::Error {
    gpu::Error::Missing("unsupported KV overlay".into())
}

fn overlay(ctx: u32, hot: u32, pages: u32, bounded: bool) -> Result<Layout> {
    measured_overlay(ctx, hot, pages, bounded, Decoder::xtx_code())
}

// Append a disjoint suffix *after* the unmodified prefill layout. Every
// byte is included in both Device::buffer and the preflight extra. Keep K,
// V, every index, the decode views and both history copies exactly in place.
fn measured_overlay(ctx: u32, hot: u32, pages: u32, bounded: bool, extra: bool) -> Result<Layout> {
    let owner = match (ctx, hot, pages, bounded) {
        (524288, 16384 | 32768, 280, false) => 61440,
        (1048576, 16384 | 32768 | 65536, 512, true) => 105472,
        _ => return Err(unavailable()),
    };
    let mut l = Layout::for_mode(ctx, owner, pages, bounded)?;
    if extra {
        if (ctx, hot, pages, bounded) != (1048576, 16384, 512, true) {
            return Err(unavailable());
        }
        let append = 96u64 * 1703936;
        l.bytes = l
            .bytes
            .checked_add(append)
            .filter(|&n| n <= gpu::ARENA_MAX)
            .ok_or_else(unavailable)?;
        l.validate(0, l.plane, l.rings, l.bytes)?;
    }
    let ring = AttnCache::host_bytes(hot, true);
    // For copy i the source minus destination is physical_rings -
    // (i+1)*ring. This is smallest at the last layer. If the gap
    // covers a whole indexer, each copy is disjoint from its source
    // and all unread sources, even with a small decode ring.
    let gap = l
        .rings
        .checked_sub(ring * u64::from(LAYERS))
        .ok_or_else(unavailable)?;
    if gap < l.index || !ring.is_multiple_of(gpu::ALIGN) {
        return Err(unavailable());
    }
    l.decode_ring = ring;
    let (at, bytes) = region(l);
    if !at.is_multiple_of(gpu::ALIGN)
        || !bytes.is_multiple_of(gpu::ALIGN)
        || at != u64::from(LAYERS) * AttnCache::bytes_hot(ctx, true, hot)
        || l.moves().count() != LAYERS as usize
    {
        return Err(unavailable());
    }
    Ok(l)
}

pub(super) fn plan(ctx: u32, hot: u32, pages: u32, bounded: bool) -> Result<Layout> {
    if requested() {
        overlay(ctx, hot, pages, bounded)
    } else if bounded {
        Layout::for_mode(ctx, hot, pages, true)
    } else {
        Layout::new(ctx, hot, pages)
    }
}

fn region(l: Layout) -> (u64, u64) {
    let at = (l.decode_ring + l.index) * u64::from(LAYERS);
    (at, l.bytes - at)
}

impl Decoder<'_> {
    /// Extra bytes beyond the ten logical cache views. Admission charges
    /// these once, including when there are no expert copies.
    pub(crate) fn sweep_extra(ctx: u32, hot: u32, q8: bool, seqs: usize) -> Result<u64> {
        if !requested() {
            return Ok(0);
        }
        #[cfg(feature = "kv-sweep")]
        if q8
            && seqs == 1
            && let Some((true, pages, bounded)) = layout::configured()?
        {
            return Ok(region(overlay(ctx, hot, pages, bounded)?).1);
        }
        let _ = (ctx, hot, q8, seqs);
        Err(unavailable())
    }

    /// Base of the decode-only tail. Recording the copy at startup is
    /// allowed, submitting it is guarded by promote_experts after a fence.
    pub(in crate::decode) fn sweep_tail(&self) -> Option<(&Buffer, u64, u64)> {
        let p = self.sweep.as_ref()?;
        let (at, n) = region(p.layout);
        if n == 0 || p.buf.size != p.layout.bytes {
            return None;
        }
        Some((&p.buf, at, n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn extra_experts_are_separate_and_charged() {
        let base = measured_overlay(1048576, 16384, 512, true, false).unwrap();
        let more = measured_overlay(1048576, 16384, 512, true, true).unwrap();
        assert_eq!(more.rings, base.rings);
        assert_eq!(more.plane, base.plane);
        assert_eq!(more.index, base.index);
        assert!(more.moves().eq(base.moves()));
        assert_eq!(more.bytes, base.bytes + 96 * 1703936);
        assert!(more.bytes <= gpu::ARENA_MAX);
        assert!(
            more.validate(0, more.plane, more.rings, more.bytes - 1)
                .is_err()
        );
        assert!(more.validate(0, more.plane, more.rings, more.bytes).is_ok());
        assert!(
            more.moves()
                .all(|(s, d)| s + more.index <= base.bytes && d + more.index <= region(base).0)
        );
        assert_eq!(region(base).0, region(more).0);
        assert_eq!(region(more).1 / 1703936, 664);
        contents(more);
        for (c, h, p, b) in [
            (524288, 16384, 280, false),
            (1048576, 32768, 512, true),
            (1048576, 16384, 280, true),
            (1048576, 65536, 512, true),
            (1048576, 16384, 512, false),
        ] {
            assert!(measured_overlay(c, h, p, b, true).is_err());
        }
    }

    // A unit is one aligned block, not a byte. Use the actual in-place
    // move order and then overwrite both neighbors of every indexer.
    fn contents(l: Layout) {
        let block = |n: u64| {
            assert_eq!(n % gpu::ALIGN, 0);
            (n / gpu::ALIGN) as usize
        };
        let mut memory = vec![0u32; block(l.bytes)];
        let width = block(l.index);
        for (i, (a, _)) in l.moves().enumerate() {
            for j in 0..width {
                memory[block(a) + j] = (1 + i * width + j) as u32;
            }
        }
        for (a, b) in l.moves() {
            memory.copy_within(block(a)..block(a + l.index), block(b));
        }
        for (_, b) in l.moves() {
            memory[block(b - l.decode_ring)..block(b)].fill(0);
        }
        memory[block(region(l).0)..].fill(u32::MAX);
        for (i, (_, b)) in l.moves().enumerate() {
            for j in 0..width {
                assert_eq!(memory[block(b) + j], (1 + i * width + j) as u32);
            }
        }
    }

    #[test]
    fn move_every_indexer_before_first_replica_write() {
        for (c, h, p, b, physical, count) in [
            (524288, 16384, 280, false, 61440, 287),
            (524288, 32768, 280, false, 61440, 183),
            (1048576, 16384, 512, true, 105472, 568),
            (1048576, 32768, 512, true, 105472, 464),
            (1048576, 65536, 512, true, 105472, 255),
        ] {
            let l = overlay(c, h, p, b).unwrap();
            assert!(Decoder::batch_fits_ring(2048, 8192, h));
            if l.decode_ring < l.index {
                assert!(region(l).0 <= l.rings);
            }
            let original = Layout::for_mode(c, physical, p, b).unwrap();
            let (at, n) = region(l);
            assert_eq!(l.bytes, original.bytes);
            assert_eq!(at, 10 * AttnCache::bytes_hot(c, true, h));
            assert_eq!(n / 1_703_936, count);
            assert_eq!(n, 10 * u64::from(physical - h) * 1088);
            assert_eq!(at + n, l.bytes);
            assert_eq!(l.moves().count(), 10);
            assert_eq!(original.moves().count(), 9);
            assert_eq!(region(original).1, 0);
            let mut last = 0;
            for (i, (src, dst)) in l.moves().enumerate() {
                assert_eq!(src, l.rings + i as u64 * l.index);
                assert!(last <= dst && dst + l.index <= src && dst + l.index <= at);
                assert_eq!(dst, i as u64 * (l.decode_ring + l.index) + l.decode_ring);
                assert!(src + l.index <= l.bytes);
                last = dst + l.index;
            }
            assert_eq!(last, at);
            contents(l);
            assert!(overlay(c, h, p, !b).is_err());
            assert!(overlay(c, h - 1024, p, b).is_err());
            assert!(overlay(c, h, p + 1, b).is_err());
            assert!(overlay(c, physical, p, b).is_err());
            assert!(overlay(c / 2, h, p, b).is_err());
        }
    }
}
