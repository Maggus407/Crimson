use super::*;
impl<'g> Decoder<'g> {
    /// Execute the final prompt token exactly once, with the full target
    /// head and no sampler. No token, history entry or random draw is produced.
    #[cfg(feature = "probe4")]
    pub(crate) fn score_step(
        &mut self,
        tok: u32,
        pos: u32,
        ple: &[f32],
        labels: [u32; 2],
        full: bool,
    ) -> Result<[f32; 2]> {
        if pos >= self.ctx
            || tok >= N_VOCAB
            || labels[0] == labels[1]
            || labels.iter().any(|&v| v >= N_VOCAB)
            || !self.records("head")
            || self.awaiting != 0
            || ple.len() != 2048
        {
            return Err(gpu::Error::Missing("invalid score step".into()));
        }
        self.flush()?;
        self.tier_before(tier::TRUNK, pos, 1)?;
        let (cmd, _, _) = self.record_step(false, Some(labels), false, None)?;
        // SAFETY: all preceding work has completed. run waits for the
        // host barrier and fence before the output words are read.
        let b = unsafe { self.step.bytes_mut() };
        b[..4].copy_from_slice(&pos.to_le_bytes());
        b[4..8].copy_from_slice(&tok.to_le_bytes());
        for (dst, v) in b[STEP_PLE as usize..].chunks_exact_mut(4).zip(ple) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        self.gpu.run(&cmd)?;
        self.h_src = HSrc::Plain { next: pos + 1 };
        let pair = if full {
            let all = self.logits()?;
            labels.map(|id| all[id as usize])
        } else {
            std::array::from_fn(|i| {
                let j = STEP_OUT as usize + 4 * i;
                f32::from_le_bytes(b[j..j + 4].try_into().unwrap())
            })
        };
        if !pair.into_iter().all(f32::is_finite) || !(pair[0] - pair[1]).is_finite() {
            return Err(gpu::Error::Missing("non-finite scores".into()));
        }
        Ok(pair)
    }

    /// Reads the logits of the last step after in-place sampler penalties.
    pub fn logits(&self) -> Result<Vec<f32>> {
        let mut b = vec![0u8; N_VOCAB as usize * 4];
        self.gpu.download(
            &self.scratch.buffer,
            self.s.logits - self.scratch.buffer.addr,
            &mut b,
        )?;
        Ok(b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }
}
