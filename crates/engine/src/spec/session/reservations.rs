//! Request-local checkpoint reservations for prompts, expert batches and generation.
use super::*;

// A tight host budget can run out before the physical checkpoint table
// fills. Rotate unprotected checkpoints within each long history's share
// so the first prompt cannot consume every buffer before the second starts.
// The allocator still enforces the hard limit, including parked histories.
fn pair_target(budget: Option<u64>, resident: u64) -> usize {
    let per_pair = crate::decode::checkpoint_capacity(2) / CKPT_SLOTS as u64;
    let available = budget.unwrap_or(u64::MAX).saturating_sub(resident);
    (available / per_pair).min(CKPT_SLOTS as u64) as usize
}

/// The checkpoint that makes room for one at `len` when the slots are full.
fn replaced(dec: &Decoder, len: usize, keep: &[usize]) -> Option<u32> {
    let l = dec.checkpoints();
    if l.contains(&(len as u32)) {
        return None;
    }
    let target = if dec.ctx == 524288 && dec.seq_count() == 2 {
        let memory = dec.host_cache_memory();
        pair_target(memory.budget_bytes, memory.resident_kv_bytes)
    } else {
        CKPT_SLOTS
    };
    if l.len() < target {
        return None;
    }
    shelf::checkpoint_victim(&l, |p| keep.contains(&(p as usize))).map(|i| l[i])
}

/// [`Decoder::checkpoint`] with the bookkeeping; a checkpoint that finds no host memory is skipped.
/// When the slots are full, the checkpoint whose loss joins the two smallest neighbouring gaps makes
/// room — but never one in `keep` (the end of this request's prompt, the most likely place for the next
/// request to resume, and since DC9 the ends of the two prompts before and the end of the system
/// message) and never the newest.
pub(in crate::spec) fn checkpoint(
    dec: &mut Decoder,
    st: &mut Stats,
    len: usize,
    mtp_tok: Option<u32>,
    keep: &[usize],
) -> Result<()> {
    if dec.prompt_only {
        // Intermediate cuts still have to settle pending decoder steps.
        return dec.settle(len as u32, mtp_tok);
    }
    let replace = replaced(dec, len, keep);
    allow_host_refusal(take_checkpoint(dec, st, len, mtp_tok, replace))?;
    Ok(())
}

/// Replace only this seat's prior prompt, after its last possible restore.
/// Generation and in-batch checkpoints must leave the prompt intact.
pub(in crate::spec) fn prompt_checkpoint(
    dec: &mut Decoder,
    st: &mut Stats,
    len: usize,
    tok: Option<u32>,
    keep: &[usize],
) -> Result<()> {
    if !dec.prompt_only {
        return checkpoint(dec, st, len, tok, keep);
    }
    dec.checkpoint_trim(0, true);
    take_checkpoint(dec, st, len, tok, None)
}

/// [`checkpoint`] for a position inside the expert batch that is decoded next
/// ([`Decoder::checkpoint_ahead`]).
pub(in crate::spec) fn checkpoint_ahead(
    dec: &mut Decoder,
    st: &mut Stats,
    len: usize,
    mtp: bool,
    keep: &[usize],
) -> Result<()> {
    if dec.prompt_only {
        return Ok(());
    }
    if let Some(l) = replaced(dec, len, keep) {
        dec.checkpoint_drop(l);
    }
    if allow_host_refusal(dec.checkpoint_ahead(len as u32, mtp))?.is_some() {
        st.ckpts += 1;
    }
    Ok(())
}

#[test]
fn tight_pair_budget_rotates_before_either_table_is_full() {
    let resident = crate::decode::resident_host_bytes(524288, 65536, true, 2);
    assert_eq!(pair_target(Some(13 << 30), resident), 10);
    assert_eq!(pair_target(Some(15 << 30), resident), CKPT_SLOTS);
    assert_eq!(pair_target(None, resident), CKPT_SLOTS);
    assert_eq!(pair_target(Some(resident), resident), 0);
}
