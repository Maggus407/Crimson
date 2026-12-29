//! Debug access to the full sampler and hidden row.
use super::*;

impl Decoder<'_> {
    /// Debug / test: one MTP step for token `tok` at `pos` with the host-given hidden row `h` (8192).
    /// Returns the greedy draft, the logits and h_out.
    pub fn mtp_debug(
        &mut self,
        tok: u32,
        pos: u32,
        h: &[f32],
    ) -> Result<(SampleOut, Vec<f32>, Vec<f32>)> {
        assert_eq!(h.len(), 8192);
        self.tier_before(tier::MTP, pos, 1)?;
        if self.cmd_mtp.is_none() {
            let st = self.step.addr;
            let mut r = self.gpu.record(false)?;
            let h_out = self.record_mtp_step(
                &mut r,
                st + STEP_MTP_TOK,
                st + STEP_MTP_POS,
                st + STEP_MTP_H,
                MtpRun::Draft(st + STEP_MTP_OUT),
            );
            assert_eq!(h_out, self.s.m_res[1]);
            r.barrier_host();
            self.cmd_mtp = Some(r.finish()?);
        }
        // SAFETY: the GPU is idle between submissions.
        let b = unsafe { self.step.bytes_mut() };
        b[STEP_MTP_TOK as usize..][..4].copy_from_slice(&tok.to_le_bytes());
        b[STEP_MTP_POS as usize..][..4].copy_from_slice(&pos.to_le_bytes());
        let o = STEP_MTP_H as usize;
        for (i, v) in h.iter().enumerate() {
            b[o + 4 * i..o + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        self.gpu.run(self.cmd_mtp.as_ref().unwrap())?;
        let o = STEP_MTP_OUT as usize;
        let so = SampleOut::from_bytes(&b[o..o + SampleOut::BYTES as usize]);
        let mut hb = vec![0u8; 8192 * 4];
        self.gpu.download(
            &self.scratch.buffer,
            self.s.m_res[1] - self.scratch.buffer.addr,
            &mut hb,
        )?;
        let f = |b: &[u8]| -> Vec<f32> {
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        Ok((so, self.logits()?, f(&hb)))
    }
}
