//! Reunite each later stage's committed state with the first before decode.
//! The first device holds the complete model. Only its prefill is truncated.
//! Never send virtual addresses or uncommitted padding across devices.
use super::*;

struct Slice<'a>(&'a Buffer, u64, u64);

pub(super) fn capacity(span: Range<usize>, len: u32) -> u64 {
    span.map(|i| {
        if is_attn(i) {
            2 * AttnCache::cell_bytes(true) * u64::from(len)
                + u64::from(len / 4) * 256
                + 8 * 128 * 2
        } else {
            GdnState::BYTES
        }
    })
    .sum()
}

fn parts<'a>(
    dec: &'a Decoder<'_>,
    span: Range<usize>,
    len: u32,
    source: bool,
) -> Check<Vec<Slice<'a>>> {
    if len < 8 || len >= dec.ctx || !dec.kv_q8 || dec.kv_hot != dec.ctx {
        return Err("unsupported state length or KV layout".into());
    }
    let mut result = Vec::new();
    let mut idx = 0;
    for (i, l) in dec.layers.iter().enumerate() {
        let global = if source { i + span.start } else { i };
        match &l.mixer {
            Mixer::Gdn(_, base) if span.contains(&global) => {
                let buf = &dec.states.buffer;
                result.push(Slice(buf, base - buf.addr, GdnState::BYTES));
            }
            Mixer::Attn(_, c) => {
                let buf = &dec.caches[idx];
                idx += 1;
                if !span.contains(&global) {
                    continue;
                }
                let cells = u64::from(len) * AttnCache::cell_bytes(true);
                if c.base != buf.addr || c.tiered() {
                    return Err("unexpected cache mapping".into());
                }
                for (offset, n) in [
                    (c.k(), cells),
                    (c.v(), cells),
                    (c.pooled(), u64::from(len / 4) * 256),
                    (c.ring(), 8 * 128 * 2),
                ] {
                    result.push(Slice(buf, offset - buf.addr, n));
                }
            }
            _ => {}
        }
    }
    Ok(result)
}

pub(super) fn transfer(
    dec: &Decoder<'_>,
    span: Range<usize>,
    len: u32,
    source: bool,
    data: &mut Vec<u8>,
) -> Check<()> {
    let slices = parts(dec, span.clone(), len, source)?;
    let size = capacity(span, len);
    if size != slices.iter().map(|s| s.2).sum::<u64>()
        || size > gpu::ARENA_MAX
        || (!source && data.len() != size as usize)
    {
        return Err("unexpected handoff extent".into());
    }
    let g = dec.gpu;
    g.check_budget(Heap::Host, size, HOST_KEEP)
        .map_err(|e| e.to_string())?;
    let mut staging = crate::pending::buffer(g, Heap::Host, size).map_err(|e| e.to_string())?;
    if !source {
        // SAFETY: fresh coherent host allocation, submitted only after writing.
        parallel_copy(unsafe { staging.bytes_mut() }, data);
    }
    g.once(|r| {
        r.barrier();
        let mut offset = 0;
        for Slice(b, at, n) in slices {
            if source {
                r.copy(b, at, &staging, offset, n);
            } else {
                r.copy(&staging, offset, b, at, n);
            }
            offset += n;
        }
        if source {
            r.barrier_host()
        } else {
            r.barrier()
        }
    })
    .map_err(|e| e.to_string())?;
    if source {
        data.resize(size as usize, 0);
        // SAFETY: coherent readback, host barrier and completed fence above.
        parallel_copy(data, unsafe { staging.bytes_mut() });
    }
    Ok(())
}
