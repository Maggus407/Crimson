//! Reuse idle prefill storage for exact routed weights. A single worker owns
//! the decoder and fences each submission before the next phase begins.
use super::*;
use std::time::Instant;
mod directory;
mod recycle;
mod relocate;
mod selection;
mod shadow;
mod suffix;
mod tail;

const EXPERTS: usize = 256;
const SLOTS: usize = 472;
const PAYLOAD: u64 = SLOTS as u64 * ((416 << 20) / EXPERTS as u64);
const ROW_BYTES: u64 = EXPERTS as u64 * 8;
pub(super) const DIRECTORY_BYTES: u64 = 64 << 10;
const REQUIRED: u64 = PAYLOAD + DIRECTORY_BYTES;

pub(super) struct Replica<'g> {
    pool: Option<recycle::Pool<'g>>,
    copy: Commands<'g>,
    // With a persistent directory the GPU address never changes. A
    // separate fenced command restores the host-only table before reuse.
    stable: Option<directory::Stable<'g>>,
    // Empty while the matvec recorder owns the directory.
    tables: Vec<(u64, u64)>,
    previous: Option<usize>,
    last_ns: u64,
    moves: Option<Box<relocate::Relocate<'g>>>,
    pub(super) direct_empty: Option<Commands<'g>>,
    return_probe: bool,
    short: bool,
    shadow_host: Option<usize>,
    shadow: Option<Box<shadow::Shadow>>,
}

impl Replica<'_> {
    fn active(&self) -> bool {
        self.stable
            .as_ref()
            .map_or_else(|| self.tables.is_empty(), |s| s.local)
    }
}

fn eligible(ctx: u32, name: &str, room: u64, mode: Option<&str>) -> bool {
    matches!(ctx, 524288 | 1048576)
        && name.contains("7900 XTX")
        && room >= REQUIRED
        && matches!(
            mode,
            None | Some("adaptive" | "shadow128" | "move128" | "move64" | "return128")
        )
}

fn worth_copying(limit: usize, previous: Option<usize>, last_ns: u64) -> bool {
    // At most 0.5 ms of expected savings per confirmed interval, charged
    // against the previous copy time (at least 32 ms) and 2 ms of overhead.
    let intervals = previous
        .unwrap_or(128)
        .min(limit)
        .min(256)
        .saturating_sub(1);
    limit >= 256 && intervals as u64 * 500_000 > last_ns.max(32_000_000).saturating_add(2_000_000)
}

fn invalid() -> gpu::Error {
    gpu::Error::Missing("incompatible host expert layout".into())
}

impl<'g> Decoder<'g> {
    /// Called by the text worker after allocating prefill scratch. Preserve
    /// manual placement, including the order of the host layers.
    pub fn configure_expert_replica(&mut self, weights: &'g DeviceWeights) -> Result<()> {
        let Some(pf) = self.pf.as_ref() else {
            return Ok(());
        };
        let mode = std::env::var_os("CRIMSON_EK");
        if !eligible(
            self.ctx,
            &self.gpu.name,
            pf.buf.size,
            mode.as_deref().map(|m| m.to_str().unwrap_or("")),
        ) || !Self::xtx_prefill_for(&self.gpu.name, pf_max(), pf_batch())
            || self.vision()
            || self.seq_count() != 1
            || !self.kv_q8
            || !self.k.mv.rows_kernels
            || !self.k.mv.shapes.mvr
            || self.replica.is_some()
            || pf.buf.addr.checked_add(REQUIRED).is_none()
        {
            return Ok(());
        }
        let host = self
            .layers
            .iter()
            .filter(|l| l.moe.gu_host || l.moe.down_host)
            .count();
        // The extra placements need explicit opt-in while their transfer
        // cost and long-context stability are under investigation.
        if host < 7 && mode.is_none() {
            return Ok(());
        }
        let Some(masks) = selection::masks(host) else {
            return Ok(());
        };
        match self.configure_table(weights, masks, mode.as_deref().and_then(|s| s.to_str())) {
            Err(gpu::Error::Missing(why)) => {
                eprintln!("engine: using original expert addresses ({why})");
                Ok(())
            }
            result => result,
        }
    }

    pub(crate) fn expert_answer_length(&mut self, n: usize) {
        if let Some(r) = &mut self.replica {
            r.previous = Some(n);
            self.finish_shadow(Some(n));
        }
    }

    pub(crate) fn promote_experts(&mut self, limit: usize) -> Result<()> {
        self.finish_shadow(None);
        // A short append can bypass bulk prefill. Never reuse a previous
        // answer's placement as the initial mask for a new generation.
        if self
            .replica
            .as_ref()
            .is_some_and(|r| r.moves.is_some() && r.active())
        {
            self.restore_experts()?;
        }
        let Some(r) = &self.replica else {
            return Ok(());
        };
        if r.active()
            || self.awaiting != 0
            || !self.ahead.is_empty()
            || !worth_copying(limit, r.previous, r.last_ns)
        {
            return Ok(());
        }
        #[cfg(feature = "kv-sweep")]
        if self.sweeping() {
            return Ok(());
        }
        let start = Instant::now();
        self.chunk_row_keep()?;
        self.gpu.run(&self.replica.as_ref().unwrap().copy)?;
        if let Some(moves) = self.replica.as_mut().unwrap().moves.as_mut() {
            moves.reset();
        }
        self.pf_last = (0, 0);
        self.switch_tables(true)?;
        self.replica.as_mut().unwrap().last_ns =
            start.elapsed().as_nanos().try_into().unwrap_or(u64::MAX);
        let host = self.replica.as_ref().unwrap().shadow_host;
        if let Some(host) = host
            && self.replica.as_ref().is_some_and(|r| r.active())
            && self.elog.is_none()
            && let Some(mut shadow) = shadow::Shadow::new(host, limit)
        {
            let replica = self.replica.as_ref().unwrap();
            shadow.force_return = replica.return_probe;
            shadow.short = replica.short;
            if let Some(moves) = replica.moves.as_ref() {
                shadow.pinned = moves.pinned;
            }
            match self.set_expert_log(1) {
                Ok(()) => {
                    if self.replica.as_ref().unwrap().stable.is_some() {
                        self.pack_private_routes(host);
                    }
                    self.replica.as_mut().unwrap().shadow = Some(Box::new(shadow));
                }
                Err(err) => match err.host_cache_allocation((N_LAYER * MAX_COLS * 8 * 4) as u64) {
                    gpu::Error::OutOfBudget { .. } | gpu::Error::NoMemoryType(_) => {
                        eprintln!("engine: shadow128 skipped, no host log storage")
                    }
                    other => return Err(other),
                },
            }
        }
        Ok(())
    }

    pub(super) fn shadow_active(&self) -> bool {
        self.replica.as_ref().is_some_and(|r| r.shadow.is_some())
    }

    pub(super) fn observe_direct_step(&mut self) -> Result<()> {
        let Some(s) = self.replica.as_ref().and_then(|r| r.shadow.as_ref()) else {
            return Ok(());
        };
        let produced = s.done + 1;
        self.elog_read(1);
        let routes = self.take_expert_ids();
        self.observe_experts(routes.as_ref(), 1, produced)
    }

    pub(crate) fn observe_experts(
        &mut self,
        e: Option<&ExpertIds>,
        taken: usize,
        produced: usize,
    ) -> Result<()> {
        let Some(r) = self.replica.as_mut() else {
            return Ok(());
        };
        let Some(s) = r.shadow.as_mut() else {
            return Ok(());
        };
        let before = s.copies;
        if e.and_then(|e| s.observe(e.cols as usize, &e.ids, taken, produced))
            .is_none()
        {
            if r.moves.is_some() {
                self.restore_experts()?;
            } else {
                self.finish_shadow(None);
            }
            return Ok(());
        }
        let count = s.copies - before;
        if count == 0 || r.moves.is_none() {
            return Ok(());
        }
        if self.awaiting != 0 || !self.ahead.is_empty() || !r.active() {
            return Err(invalid());
        }
        #[cfg(feature = "kv-sweep")]
        if self.sweeping() {
            return Err(invalid());
        }
        let r = self.replica.as_mut().unwrap();
        let s = r.shadow.as_ref().unwrap();
        let start = Instant::now();
        let (bytes, directory_bytes) = r.moves.as_mut().unwrap().apply(
            self.gpu,
            &self.pf.as_ref().ok_or_else(invalid)?.buf,
            &s.live,
            count,
            s.force_return.then_some(s.stopped),
            s.name(),
        )?;
        eprintln!(
            "engine: {} at={produced} groups={count} payload_bytes={bytes} directory_bytes={} wall_us={}",
            s.name(),
            directory_bytes,
            start.elapsed().as_micros()
        );
        Ok(())
    }

    fn finish_shadow(&mut self, produced: Option<usize>) {
        let Some(s) = self.replica.as_mut().and_then(|r| r.shadow.take()) else {
            return;
        };
        // Only a private diagnostic log was installed. Drop its recordings before the buffer.
        let _ = self.set_expert_log(0);
        if produced == Some(s.done) && s.done > 0 {
            let (label, action) = if self.replica.as_ref().unwrap().moves.is_some() {
                (s.name(), "applied")
            } else {
                ("shadow128", "simulated")
            };
            eprintln!(
                "engine: {label} {action} tokens={} fixed_hits={} hits={} copies={}",
                s.done, s.fixed_hits, s.hits, s.copies
            );
        } else {
            eprintln!("engine: shadow128 incomplete, discarded");
        }
    }

    pub(super) fn restore_experts(&mut self) -> Result<()> {
        self.finish_shadow(None);
        if self.replica.as_ref().is_some_and(|r| r.active()) {
            self.switch_tables(false)?;
        }
        Ok(())
    }

    fn swap_tables(&mut self) {
        std::mem::swap(
            &mut self.k.mv.expert_tables,
            &mut self.replica.as_mut().unwrap().tables,
        );
    }

    fn switch_tables(&mut self, local: bool) -> Result<()> {
        if let Some(s) = &mut self.replica.as_mut().unwrap().stable {
            assert_ne!(s.local, local);
            if !local {
                self.gpu.run(&s.restore)?;
            }
            // Promotion finished both its payload and its directory. On
            // restore, leave the state local until the host map is visible.
            s.local = local;
            s.changes += 1;
            return Ok(());
        }
        debug_assert_eq!(self.k.mv.expert_tables.is_empty(), local);
        self.swap_tables();
        // Invalidate all address-bearing recordings. On failure roll back
        // before any further use. Never let prefill overwrite a live table.
        if let Err(e) = self.rerecord_every() {
            self.swap_tables();
            if matches!(e, gpu::Error::DeviceLost(_)) {
                return Err(e);
            }
            self.rerecord_every()?;
            if !local {
                return Err(e);
            }
            eprintln!("engine: using original expert addresses ({e})");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_measured_profiles_fit() {
        let gpu = "AMD Radeon RX 7900 XTX (RADV NAVI31)";
        for ctx in [524288, 1048576] {
            assert!(eligible(ctx, gpu, REQUIRED, None));
            assert!(eligible(ctx, gpu, REQUIRED, Some("shadow128")));
            assert!(eligible(ctx, gpu, REQUIRED, Some("move128")));
            assert!(eligible(ctx, gpu, REQUIRED, Some("move64")));
            assert!(!eligible(ctx, gpu, REQUIRED - 1, None));
            assert!(!eligible(ctx, gpu, REQUIRED, Some("fixed")));
            assert!(!eligible(ctx, "RX 7900 XT", REQUIRED, None));
        }
        for ctx in [131072, 262144, 786432] {
            assert!(!eligible(ctx, gpu, REQUIRED, None));
        }
    }

    #[test]
    fn skip_short_or_unprofitable_copies() {
        for n in [26, 41, 68, 128, 255] {
            assert!(!worth_copying(n, None, 0));
        }
        for n in [256, 512, 2048] {
            assert!(worth_copying(n, None, 0));
        }
        assert!(!worth_copying(512, Some(12), 0));
        assert!(!worth_copying(512, Some(69), 0));
        assert!(worth_copying(512, Some(70), 0));
        assert!(!worth_copying(512, Some(512), u64::MAX));
    }

    #[test]
    fn exact_expert_and_directory_budget() {
        for host in 0..=40 {
            let masks = selection::masks(host);
            assert_eq!(masks.is_some(), (4..=9).contains(&host));
            if let Some(m) = masks {
                assert_eq!(m.len(), host);
                let count = m
                    .iter()
                    .flatten()
                    .map(|x| x.count_ones() as usize)
                    .sum::<usize>();
                assert_eq!(count, SLOTS);
                assert_eq!(PAYLOAD, 804257792);
                assert!(PAYLOAD + 3 * host as u64 * ROW_BYTES <= REQUIRED);
            }
        }
    }
}
