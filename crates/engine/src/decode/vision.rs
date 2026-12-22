//! Sequences with images (TODO V6): the M-RoPE position of every cell.
//!
//! An image of `nx × ny` embeddings takes `nx · ny` cells but advances the text position by `max(nx, ny)`
//! only, and its cells carry (t, y, x). So in such a sequence the position attention rotates by is not
//! the cell index. The positions live in one table on the card, indexed by cell, that `attn_prep` reads
//! (`MROPE` form); everything else keeps counting in cells.

use super::*;

impl Decoder<'_> {
    /// Whether the decoder was built for sequences with images ([`Decoder::with_vision`]).
    pub fn vision(&self) -> bool {
        self.mpos.is_some()
    }

    // A one-row image may advance by exactly its cell count.
    pub(crate) fn set_image_prompt(&mut self, present: bool) {
        self.image_prompt = present;
    }

    /// Sets the positions of the cells from `cell0` on: `pos` for the first `pos.len()` of them, and every
    /// later cell as text continuing at position `next`. Call it before those cells are decoded (and
    /// with `cell0` at a multiple of 4 when cells before it changed: a block's pooled key is rotated by
    /// the position of its first cell). Cells before `cell0` keep what they had.
    pub fn set_positions(&mut self, cell0: u32, pos: &[[u32; 3]], next: u32) {
        let ctx = self.ctx;
        let end = cell0 + pos.len() as u32;
        assert!(end <= ctx && next <= end, "positions beyond the context");
        let (old_end, old_delta) = self.mpos_tail;
        let delta = end - next;
        // SAFETY: the GPU is idle between the decoder's calls
        let b = unsafe {
            self.mpos
                .as_mut()
                .expect("decoder built without vision")
                .bytes_mut()
        };
        let mut put = |cell: u32, p: [u32; 3]| {
            for (a, v) in p.iter().enumerate() {
                b[cell as usize * 16 + 4 * a..][..4].copy_from_slice(&v.to_le_bytes());
            }
        };
        for (i, &p) in pos.iter().enumerate() {
            put(cell0 + i as u32, p);
        }
        // the tail: only what does not already hold `cell - delta`
        let tail_end = if delta != old_delta {
            ctx
        } else {
            old_end.max(end)
        };
        for cell in end..tail_end {
            put(cell, [cell - delta; 3]);
        }
        self.mpos_tail = (end, delta);
    }

    /// The prefill scratch (after [`Decoder::prefill_alloc`]) as scratch for the vision tower
    /// (`Vit::encode_in`): nothing of a sequence lives there between requests except, after a prompt
    /// that was cancelled between two chunks, the hidden row the next chunk's MTP cells start from
    /// ([`Decoder::chunk_row_live`]).
    pub fn prefill_scratch(&self) -> Option<&gpu::Buffer> {
        self.pf.as_ref().map(|p| &p.buf)
    }

    /// Whether the prefill scratch holds state the next call reads (see [`Decoder::prefill_scratch`]):
    /// [`Decoder::chunk_row_keep`] moves it out before the scratch is lent.
    pub fn chunk_row_live(&self) -> bool {
        matches!(self.h_src, HSrc::Chunk { .. })
    }

    /// Moves the hidden row of the last prefill chunk out of the prefill scratch into the step's
    /// final residual, where a plain step leaves it (as [`Decoder::checkpoint`] does): the scratch
    /// then holds nothing of the sequence and can be lent, and the sequence goes on as before.
    pub fn chunk_row_keep(&mut self) -> Result<()> {
        if let HSrc::Chunk { next } = self.h_src {
            let pf = self.pf.as_ref().unwrap();
            let sc = &self.scratch.buffer;
            let src = self.pf_last.1 + (self.pf_last.0 as u64 - 1) * 8192 * 4 - pf.buf.addr;
            let dst = self.res_final - sc.addr;
            self.gpu.once(|r| r.copy(&pf.buf, src, sc, dst, 8192 * 4))?;
            self.h_src = HSrc::Plain { next };
        }
        Ok(())
    }
}
