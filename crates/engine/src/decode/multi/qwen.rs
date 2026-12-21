//! ABI for the current Qwen4 kernels. Check the real adapter's dimensions
//! before constructing any rank. Other adapters must supply their own layout.
use super::*;
use crate::parallel::Layout;

pub(super) const WIDTHS: [u64; 3] = [8192 * 4, 2048 * 4, 4 * 4];
pub const ROW_BYTES: usize = (WIDTHS[0] + WIDTHS[1] + WIDTHS[2]) as usize;
pub(super) const LAYOUT: Layout<'static> = Layout {
    layers: N_LAYER,
    vocabulary: N_VOCAB,
    first_cut: 2,
    planes: &WIDTHS,
    alignment: 64,
    can_migrate: true,
};

pub(super) fn validate(w: &model::Weights) -> Check<()> {
    let c = &w.cfg;
    let planes = [
        (c.n_embd * c.hc * 4) as u64,
        (c.n_embd * 4) as u64,
        (c.hc * 4) as u64,
    ];
    if c.n_layer != LAYOUT.layers
        || c.vocab != LAYOUT.vocabulary as usize
        || c.ple_layer + 1 != LAYOUT.first_cut
        || c.ple_ngram != 3
        || planes != WIDTHS
        || c.recurrent.len() != c.n_layer
        || c.recurrent
            .iter()
            .enumerate()
            .any(|(i, &r)| r == is_attn(i))
    {
        return Err("checkpoint does not match the Qwen4 parallel kernel layout".into());
    }
    Ok(())
}
