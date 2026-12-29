//! Shared scratch and total device memory for the decode plan.
use super::*;

pub(super) fn step_scratch(ab: impl IntoIterator<Item = u64>) -> u64 {
    let mut sizes: Vec<u64> = Vec::new();
    sizes.extend(HcFusedScratch::BYTES);
    sizes.extend(GdnScratch::BYTES);
    sizes.extend(ab);
    sizes.extend(MoeScratch::BYTES);
    sizes.extend([
        8192 * 4,
        8192 * 4,
        2048 * 4,
        16,
        16,
        2048 * 4,
        8192 * 4,
        2048 * 4,
        N_VOCAB as u64 * 4,
        cand_bytes(N_VOCAB),
        WIN_BYTES,
        8192 * 4,
        8192 * 4,
        4 * 4096 * 4,
    ]);
    sizes.extend(HcScratch::BYTES);
    sizes.iter().map(|s| s.next_multiple_of(256)).sum()
}

/// Requested bytes for the shared decoder and its resident seats prior to
/// prefill, shortlist and host checkpoint allocations (text worker).
pub fn text_buffers(ctx: u32, hot: u32, q8: bool, seqs: usize) -> Result<u64> {
    check_layout(ctx, hot, q8, seqs)?;
    let seats = seqs as u64;
    let n = (0..N_LAYER).filter(|&i| !is_attn(i)).count() as u64;
    let slots = crate::attn::seq_slots(ctx, hot, seqs);
    let mut cache = AttnCache::bytes_hot(ctx, q8, hot);
    if slots > 0 {
        cache += AttnCache::slot_bytes(ctx, q8, slots);
    }
    let stores: u64 = GdnStore::BYTES
        .iter()
        .map(|b| b.next_multiple_of(256))
        .sum();
    let mut seat = n * (GdnState::BYTES.next_multiple_of(256) + stores)
        + STORE_BYTES
        + (N_LAYER as u64 - n + 1) * cache;
    if seqs > 1 {
        seat += seat::HOME
            .iter()
            .map(|b| b.next_multiple_of(256))
            .sum::<u64>();
    }
    let overflow = || gpu::Error::Missing("resident buffer size overflow".into());
    let mut total = seats
        .checked_mul(seat)
        .and_then(|v| v.checked_add(STEP_BYTES + step_scratch(AttnScratch::bytes(ctx))))
        .ok_or_else(overflow)?;
    Scratch::alloc(ctx, MAX_COLS as u64, &mut |size| {
        total = total
            .checked_add(size.next_multiple_of(256))
            .ok_or_else(overflow)?;
        Ok(0)
    })?;
    let tail = Decoder::sweep_extra(ctx, hot, q8, seqs)?;
    total
        .checked_add(resident_host_bytes(ctx, hot, q8, seqs))
        .and_then(|n| n.checked_add(tail))
        .ok_or_else(overflow)
}
