//! Synchronous one-token execution.
use super::*;

impl<'g> Decoder<'g> {
    /// Decodes token `tok` at position `pos` and samples the next one. `ple` = the gathered PLE embedding
    /// of this position (2048 floats). Returns the sampler output and the timings if `timed`.
    pub fn step(
        &mut self,
        tok: u32,
        pos: u32,
        ple: &[f32],
        p: &SampleParams,
    ) -> Result<(SampleOut, Option<gpu::Timings>)> {
        assert!(
            pos < self.ctx,
            "position {pos} beyond the context {}",
            self.ctx
        );
        assert_eq!(ple.len(), 2048);
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        self.flush()?;
        self.tier_before(tier::TRUNK, pos, 1)?;
        // A direct final token bypasses the verify window. Its transient
        // recording must never outlive the private diagnostic buffer.
        let diagnostic = if self.shadow_active() {
            let start = std::time::Instant::now();
            let empty = if self.timed || self.span {
                None
            } else {
                self.replica.as_mut().unwrap().direct_empty.take()
            };
            let reused = empty.is_some();
            let cmd = self.record_step(false, None, true, empty)?.0;
            Some((cmd, reused, start.elapsed()))
        } else {
            None
        };
        let tw = std::time::Instant::now();
        // SAFETY: the GPU is idle between steps (run waits for completion).
        let b = unsafe { self.step.bytes_mut() };
        b[0..4].copy_from_slice(&pos.to_le_bytes());
        b[4..8].copy_from_slice(&tok.to_le_bytes());
        let o = STEP_PLE as usize;
        for (i, v) in ple.iter().enumerate() {
            b[o + 4 * i..o + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        let o = STEP_PARAMS as usize;
        b[o..o + p.as_bytes().len()].copy_from_slice(p.as_bytes());
        self.host.write_s += tw.elapsed().as_secs_f64();
        let t = self.gpu.run(
            diagnostic
                .as_ref()
                .map(|(cmd, _, _)| cmd)
                .unwrap_or_else(|| self.cmd.as_ref().unwrap()),
        )?;
        self.h_src = HSrc::Plain { next: pos + 1 };
        let o = STEP_OUT as usize;
        let tr = std::time::Instant::now();
        let out = SampleOut::from_bytes(&b[o..o + SampleOut::BYTES as usize]);
        self.host.readback_s += tr.elapsed().as_secs_f64();
        if let Some((cmd, reused, recorded)) = diagnostic {
            let ran = tw.elapsed();
            // The fence has completed. Clear all embedded addresses before
            // observing routes, which can retire the private log immediately.
            if self.timed || self.span {
                drop(cmd);
            } else {
                self.replica.as_mut().unwrap().direct_empty = Some(cmd.rerecord()?.finish()?);
            }
            let recycled = tw.elapsed() - ran;
            self.observe_direct_step()?;
            eprintln!(
                "engine: direct routes reused={reused} record_us={} step_us={} recycle_us={}",
                recorded.as_micros(),
                ran.as_micros(),
                recycled.as_micros()
            );
        }
        Ok((out, t))
    }

    /// [`Decoder::step`] for a token whose prediction is not needed (every prompt token but the last):
    /// the same step without the LM head (417 MB of weights) and the sampler. All state (KV, indexer,
    /// GDN, PLE history) and the final residual (the MTP block's hidden row) are written exactly as by
    /// `step`; the logits and the sampler output keep their old contents.
    pub fn step_quiet(&mut self, tok: u32, pos: u32, ple: &[f32]) -> Result<Option<gpu::Timings>> {
        assert!(
            pos < self.ctx,
            "position {pos} beyond the context {}",
            self.ctx
        );
        assert_eq!(ple.len(), 2048);
        assert_eq!(self.awaiting, 0, "accept() the last window first");
        self.flush()?;
        self.tier_before(tier::TRUNK, pos, 1)?;
        if self.cmd_quiet.is_none() {
            let (c, _, res_final) = self.record(true)?;
            assert_eq!(res_final, self.res_final);
            self.cmd_quiet = Some(c);
        }
        // SAFETY: the GPU is idle between steps (run waits for completion).
        let b = unsafe { self.step.bytes_mut() };
        b[0..4].copy_from_slice(&pos.to_le_bytes());
        b[4..8].copy_from_slice(&tok.to_le_bytes());
        let o = STEP_PLE as usize;
        for (i, v) in ple.iter().enumerate() {
            b[o + 4 * i..o + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        let t = self.gpu.run(self.cmd_quiet.as_ref().unwrap())?;
        self.h_src = HSrc::Plain { next: pos + 1 };
        Ok(t)
    }
}
