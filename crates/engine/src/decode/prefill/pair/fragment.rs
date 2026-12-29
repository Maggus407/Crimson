//! Direct WMMA indexing is optional even on a wave32 XTX. Check the
//! subgroup layout before creating either resident or mapped kernels.
use super::*;
use crate::pending::{Pending, buffer};

args!(Check { out: u64 });

fn matches(raw: &[u8]) -> bool {
    raw.len() == 32 * 4 && raw.chunks_exact(4).all(|v| v == 1u32.to_le_bytes())
}

fn probe(g: &Gpu) -> Result<bool> {
    let k = g.kernel(
        "pf_xtx_fragment_layout",
        kernels::PF_XTX_FRAGMENT_LAYOUT,
        32,
        &[],
    )?;
    let k = Pending::new(k, |k| g.destroy_kernel(k));
    let out = buffer(g, gpu::Heap::Host, 32 * 4)?;
    g.once(|r| {
        r.fill(&out, 0, out.size, 0);
        r.barrier();
        r.dispatch(&k, [1, 1, 1], &Check { out: out.addr });
        r.barrier_host();
    })?;
    let mut raw = [0; 32 * 4];
    g.download(&out, 0, &mut raw)?;
    Ok(matches(&raw))
}

pub(in crate::decode::prefill) fn enabled(g: &Gpu) -> Result<bool> {
    if std::env::var("PF_XTX_KV").as_deref() != Ok("1") {
        return Ok(false);
    }
    let passed = probe(g)?;
    if passed {
        eprintln!("engine: XTX register attention layout verified");
    } else {
        eprintln!("engine: unknown cooperative matrix layout, using compact attention");
    }
    Ok(passed)
}

#[cfg(test)]
mod tests {
    #[test]
    fn require_every_lane() {
        let mut raw = 1u32.to_le_bytes().repeat(32);
        assert!(super::matches(&raw));
        assert!(!super::matches(&raw[..124]));
        for i in 0..raw.len() {
            raw[i] ^= 0x80;
            assert!(!super::matches(&raw));
            raw[i] ^= 0x80;
        }
    }
}
