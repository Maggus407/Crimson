//! One active Q8 history, cold text only. During prefill the ten indexers
//! occupy the end of the allocation. Decode views interleave ring and indexer.
//! MTP and slot buffers keep their normal addresses throughout.
use super::*;

pub(super) const PAGE: u32 = 2048;
const LAYERS: u32 = 10;
pub(super) const CELL: u64 = 544;
mod history;
mod layout;
mod overlay;

// The separate replay build lets a loopback client close its socket at a
// chosen point in a real request. No waiting, injection or forced cancellation.
#[cfg(feature = "kv-replay")]
fn cancel_marker(phase: &str, w: Window) {
    if std::env::var_os("PF_KV_CANCEL_PROBE").is_some() {
        let t = crate::decode::trace::mono();
        eprintln!(
            "kv cancel probe {phase} {} {} {} {t:.9}",
            w.start, w.end, w.pin
        );
    }
}

pub(super) use layout::Layout;

impl Decoder<'_> {
    /// Validate explicit sweep settings before listening, without a GPU.
    /// A pinned sweep without a page count can fall back at load.
    pub fn check_sweep_layout(
        ctx: u32,
        hot: u32,
        q8: bool,
        seqs: usize,
        vision: bool,
    ) -> Result<()> {
        #[cfg(not(feature = "kv-sweep"))]
        let _ = (ctx, hot, q8, seqs, vision);
        #[cfg(feature = "kv-sweep")]
        if let Some((_, pages, bounded)) = layout::configured()?
            && (std::env::var_os("PF_KV_SWEEP_PAGES").is_some() || overlay::requested())
        {
            layout::check_profile(q8, seqs, vision)?;
            overlay::plan(ctx, hot, pages, bounded)?;
        }
        Ok(())
    }

    #[cfg(feature = "kv-sweep")]
    pub(crate) fn check_sweep_options() -> Result<()> {
        layout::configured().map(|_| ())
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Window {
    pub(super) start: u32,
    pub(super) end: u32,
    pub(super) pin: u32,
}

impl Window {
    #[cfg(any(test, feature = "kv-sweep"))]
    pub(super) fn plan(
        start: u32,
        end: u32,
        previous: u32,
        pinned: bool,
        pages: u32,
    ) -> Option<Self> {
        if end > 1048576 {
            return None;
        }
        let d = end.div_ceil(PAGE);
        let pin = if pinned {
            d.min(pages.checked_sub(d)? / (LAYERS - 1)) * PAGE
        } else {
            0
        };
        (start < end && d <= pages && start.min(pin) <= previous).then_some(Self {
            start,
            end,
            pin,
        })
    }
    pub(super) fn physical(self, pos: u32, i: u32) -> u32 {
        if pos < self.pin {
            (pos / PAGE * LAYERS + i) * PAGE + pos % PAGE
        } else {
            pos + (LAYERS - 1) * self.pin
        }
    }
}

pub(in crate::decode) struct Pool {
    pub(in crate::decode) buf: Buffer,
    #[cfg(feature = "kv-sweep")]
    pub(super) pinned: bool,
    active: Option<Window>,
    #[cfg(feature = "kv-overlap")]
    joined: std::cell::Cell<(u64, u64)>,
    compact: bool,
    pub(super) layout: Layout,
}

mod allocate;

impl Pool {
    fn live_plane(&self) -> u64 {
        if self.compact {
            8 * u64::from(LAYERS) * layout::PAGE_BYTES
        } else {
            self.layout.plane
        }
    }
    pub(super) fn workspace(&self, n: u32) -> Option<(u64, u64)> {
        let w = self.active?;
        if !self.compact || w.start != 0 || w.end != n || w.pin < n || n > 16384 {
            return None;
        }
        Some((
            self.buf.addr.checked_add(2 * self.live_plane())?,
            self.buf.addr.checked_add(self.layout.rings)?,
        ))
    }
    fn index_at(&self, i: usize) -> u64 {
        assert!(i < LAYERS as usize);
        self.layout.rings + self.layout.index * i as u64
    }
}

impl Decoder<'_> {
    pub(crate) fn sweeping(&self) -> bool {
        self.sweep.as_ref().is_some_and(|p| p.active.is_some())
    }

    pub(in crate::decode) fn sweep_index(&self, i: usize) -> Option<(&Buffer, u64)> {
        let pool = self.sweep.as_ref()?;
        pool.active?;
        (i < LAYERS as usize).then(|| (&pool.buf, pool.index_at(i)))
    }

    /// Called only from the one-slot prompt driver, after the exact batch
    /// boundaries are known. Any warm continuation uses the ordinary ring.
    #[cfg(feature = "kv-sweep")]
    pub(crate) fn sweep_step(&mut self, start: u32, n: u32, total: u32) -> Result<()> {
        let Some(pool) = &self.sweep else {
            return Ok(());
        };
        if pool.layout.bounded && std::env::var_os("PF_KV_BOUNDED_TRACE").is_some() {
            eprintln!("bounded batch start={start} n={n} total={total}");
        }
        // The compact batch uses the same page mapping, with eight
        // physical chunks per submission instead of four.
        let compact = borrow::enabled(pf_batch())
            && start == 0
            && n <= total
            && n > 8192
            && n <= 16384
            && matches!(self.kv_hot, 61440 | 90112)
            && pool.layout.pages == 280
            && pool.pinned
            && !pool.layout.bounded;
        let normal = borrow::storage(pf_batch()) == 4 * PAGE && n <= 8192;
        if (total <= self.kv_hot && !pool.layout.bounded && !compact)
            || total > self.ctx
            || pf_max() != PAGE
            || (!normal && !compact)
            || self.pf_sel.is_some()
        {
            return self.sweep_finish();
        }
        if start != 0 && !self.sweeping() {
            return Ok(());
        }
        self.prefill_alloc()?;
        let pool = self.sweep.as_mut().unwrap();
        // The entire submitted batch must fit. At the first oversized batch,
        // fence and compact the mirrored prefix before recording any new keys.
        // Subsequent batches use the tiered reader (including direct host
        // reads on stage misses). Never restart a sweep inside this prompt.
        if pool.layout.bounded
            && start
                .checked_add(n)
                .is_some_and(|end| end.div_ceil(PAGE) > pool.layout.pages)
        {
            let pages = pool.layout.pages;
            self.sweep_finish()?;
            eprintln!("sweep tiered start={start} total={total} pages={pages}");
            return Ok(());
        }
        let previous = pool.active.map_or(0, |w| w.pin);
        let Some(w) = Window::plan(
            start,
            start
                .checked_add(n)
                .ok_or_else(|| gpu::Error::Missing("sweep overflow".into()))?,
            previous,
            pool.pinned,
            pool.layout.pages,
        ) else {
            return self.sweep_finish();
        };
        if pool.active.map_or(0, |w| w.end) != start || w.end > total {
            return self.sweep_finish();
        }
        if compact && (w.pin < n || pool.active.is_some()) {
            return Err(gpu::Error::Missing("cold KV pin required".into()));
        }
        // Cold large first submission has finished, including every reader of
        // the loan. Before adding pages, move V to its standard 280-page base.
        if pool.compact && !compact {
            let from = pool.live_plane();
            let to = pool.layout.plane;
            let len = u64::from(previous) * CELL * u64::from(LAYERS);
            if previous != start.next_multiple_of(PAGE)
                || len > from
                || from + len > to
                || to + len > pool.layout.rings
            {
                return Err(gpu::Error::Missing("invalid pinned V expansion".into()));
            }
            self.gpu.once(|r| {
                r.barrier();
                r.copy_bytes(&pool.buf, from, &pool.buf, to, len);
                r.barrier();
            })?;
        }
        pool.compact = compact;
        let pf = self.pf.as_mut().unwrap();
        let Some(pair) = pf.pair.as_mut() else {
            return Ok(());
        };
        if pair.stats.is_some() {
            return Ok(());
        }
        if let Some(local) = &mut pair.local {
            local.pin = w.pin;
            local.v = pool.buf.addr + pool.live_plane();
        } else {
            let k = pool.buf.addr;
            pair.local = Some(pair::Local::new(self.gpu, k, k + pool.live_plane(), w.pin)?);
            eprintln!(
                "sweep begin pinned={} pages={} hot={} total={total}",
                pool.pinned, pool.layout.pages, self.kv_hot
            );
        }
        if survey::enabled() {
            eprintln!(
                "kv_window {} {} {} {} {} {} {}",
                w.start,
                w.end,
                w.pin,
                pool.layout.pages,
                pool.buf.addr,
                pool.buf.addr + pool.live_plane(),
                pool.buf.addr + pool.layout.rings
            );
        }
        pool.active = Some(w);
        #[cfg(feature = "kv-replay")]
        cancel_marker("batch", w);
        Ok(())
    }

    /// All batches have fenced. Compact indexers toward lower addresses
    /// before the first ring write. A smaller decode ring also requires
    /// the last indexer to move, before giving the tail to the replica.
    pub(crate) fn sweep_finish(&mut self) -> Result<()> {
        let Some(pool) = &self.sweep else {
            return Ok(());
        };
        let Some(w) = pool.active else { return Ok(()) };
        let n = w.end;
        #[cfg(feature = "kv-replay")]
        cancel_marker("handoff", w);
        // Observe the existing synchronous submissions without adding GPU
        // timestamps or logging between stages. Wait time includes wake-up.
        let profile = std::env::var("CRIMSON_EK_HANDOFF").as_deref() == Ok("1");
        let start = std::time::Instant::now();
        let initial = self.gpu.clock();
        survey::once(self.gpu, self.kv_trace(), "index", n, |r| {
            let mut bytes = 0;
            r.barrier();
            for (src, dst) in pool.layout.moves() {
                bytes += r.copy_bytes(&pool.buf, src, &pool.buf, dst, pool.layout.index);
                r.barrier();
            }
            bytes
        })?;
        let index = (start.elapsed(), self.gpu.clock());
        self.tier_copy(tier::TRUNK, n.saturating_sub(self.kv_hot), n, false)?;
        let ring = (start.elapsed(), self.gpu.clock());
        let mut timing = tier::SlotTiming::default();
        if self.kv_slots != 0 {
            self.slots_clear(tier::TRUNK, profile.then_some(&mut timing))?;
        }
        let slots = (start.elapsed(), self.gpu.clock());
        self.slot_top[tier::TRUNK] = 0;
        self.tier[tier::TRUNK] = tier::Tier::mirrored(n, self.kv_hot);
        self.packed_prefix = 0;
        self.clear_sweep();
        #[cfg(feature = "kv-replay")]
        cancel_marker("complete", w);
        let elapsed = start.elapsed();
        eprintln!("sweep handoff positions={n} ns={}", elapsed.as_nanos());
        if profile {
            for (phase, duration, clock) in [
                ("index", index.0, index.1 - initial),
                ("ring", ring.0 - index.0, ring.1 - index.1),
                ("slots", slots.0 - ring.0, slots.1 - ring.1),
            ] {
                eprintln!(
                    "engine: handoff phase={phase} wall_ns={} runs={} submit_ns={:.0} wait_ns={:.0} stamps_ns={:.0}",
                    duration.as_nanos(),
                    clock.runs,
                    clock.submit_s * 1e9,
                    clock.wait_s * 1e9,
                    clock.stamps_s * 1e9
                );
            }
            eprintln!(
                "engine: handoff slot_allocate_ns={} slot_free_ns={} slot_budget_ns={}",
                timing.allocate_ns, timing.free_ns, timing.budget_ns
            );
            eprintln!(
                "engine: handoff finalize_ns={}",
                (elapsed - slots.0).as_nanos()
            );
        }
        Ok(())
    }

    pub(in crate::decode) fn clear_sweep(&mut self) {
        if let Some(pool) = &mut self.sweep {
            #[cfg(feature = "kv-overlap")]
            pool.finish_history();
            pool.active = None;
            pool.compact = false;
            if let Some(l) = self
                .pf
                .as_mut()
                .and_then(|pf| pf.pair.as_mut())
                .and_then(|p| p.local.take())
            {
                for k in [l.prep, l.read, l.dense] {
                    self.gpu.destroy_kernel(k);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
