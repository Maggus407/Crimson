//! Keep the existing address-based MTP cache, including its invalidation.
//! At startup only record keys that can follow a prepared verify window.
//! No activation is read or written until the normal fenced submission.
use super::*;

const STEP: u64 = 8192 * 4;

fn key(window: u64, confirmed: u32, depth: u32) -> (u64, u32, u32) {
    assert!((1..=MAX_COLS as u32).contains(&confirmed));
    (
        window + u64::from(confirmed - 1) * STEP,
        confirmed - 1,
        depth,
    )
}

impl<'g> Decoder<'g> {
    pub(super) fn record_drafts(
        &self,
        r: &mut Recorder<'g>,
        window: u64,
        h0: u64,
        n_catch: u32,
        depth: usize,
    ) {
        let st = self.step.addr;
        let slot = |i: u64| st + STEP_MTP_POS + 16 * i;
        for k in 1..=n_catch as u64 {
            self.record_mtp_step(
                r,
                st + STEP_WIN_TOK + 4 * k,
                slot(k - 1),
                window + (k - 1) * 8192 * 4,
                MtpRun::Cell,
            );
        }
        let (mut t, mut h) = (st + STEP_MTP_TOK, h0);
        for i in 0..depth.max(1) as u64 {
            let run = if depth == 0 {
                MtpRun::Cell
            } else {
                MtpRun::Draft(st + STEP_MTP_OUT + i * STEP_MTP_OUT_STRIDE)
            };
            h = self.record_mtp_step(r, t, slot(n_catch as u64 + i), h, run);
            // the next draft step reads this step's pick straight from its sampler output
            t = st + STEP_MTP_OUT + i * STEP_MTP_OUT_STRIDE;
        }
        r.barrier_host();
    }

    pub(in crate::decode) fn prepare_drafts(&mut self) -> Result<()> {
        if std::env::var("CRIMSON_DRAFT_POOL").as_deref() != Ok("ready")
            || self.cmd_win.iter().any(Option::is_none)
            || !(self.kv_hot == self.ctx || self.fixed_directory())
        {
            return Ok(());
        }
        let start = std::time::Instant::now();
        let initial = self.cmd_draft.len();
        let Some((_, window)) = self.cmd_win[0].as_ref() else {
            return Ok(());
        };
        let base = *window;
        if !self.cmd_win.iter().flatten().all(|(_, addr)| *addr == base) {
            return Ok(());
        }
        let max_depth = if Self::xtx_code() && self.ctx == 1048576 && self.fixed_directory() {
            3
        } else {
            2
        };
        for confirmed in 1..=MAX_COLS as u32 {
            for depth in 0..=max_depth {
                let key = key(base, confirmed, depth);
                if self.cmd_draft.contains_key(&key) {
                    continue;
                }
                let mut r = self.gpu.record(false)?;
                self.record_drafts(&mut r, base, key.0, key.1, depth as usize);
                self.cmd_draft.insert(key, r.finish()?);
            }
        }
        eprintln!(
            "engine: prepared drafts={} us={}",
            self.cmd_draft.len() - initial,
            start.elapsed().as_micros()
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_window_keys_and_catch_up_bounds() {
        let mut keys = std::collections::BTreeSet::new();
        let base = 1u64 << 38;
        for n in 1..=MAX_COLS as u32 {
            for depth in 0..=3 {
                let k = key(base, n, depth);
                assert!(keys.insert(k));
                assert_eq!(k, (base + u64::from(n - 1) * 8192 * 4, n - 1, depth));
                assert!(STEP_MTP_POS + 16 * u64::from(k.1 + depth.max(1)) <= STEP_MTP_TOK);
                assert!(STEP_MTP_OUT + STEP_MTP_OUT_STRIDE * u64::from(depth) <= STEP_MTP_H);
            }
        }
        assert_eq!(keys.len(), MAX_COLS * 4);
    }
}
