use super::*;

impl Pool {
    pub(in crate::decode) fn allocate(
        g: &Gpu,
        ctx: u32,
        hot: u32,
        q8: bool,
        seqs: usize,
        vision: bool,
    ) -> Result<Option<Self>> {
        #[cfg(feature = "kv-sweep")]
        let config = layout::configured()?;
        #[cfg(not(feature = "kv-sweep"))]
        let config: Option<(bool, u32, bool)> = None;
        let Some((_pinned, pages, bounded)) = config else {
            return Ok(None);
        };
        let strict = overlay::requested() || std::env::var_os("PF_KV_SWEEP_PAGES").is_some();
        let fallback = |e| {
            if strict {
                Err(e)
            } else {
                eprintln!("sweep unavailable: {e:?}");
                Ok(None)
            }
        };
        if let Err(e) = layout::check_profile(q8, seqs, vision) {
            return fallback(e);
        }
        if !g.name.contains("RX 7900 XTX") {
            return fallback(gpu::Error::Missing("KV sweep requires RX 7900 XTX".into()));
        }
        let layout = overlay::plan(ctx, hot, pages, bounded);
        let plan = match layout {
            Ok(plan) => plan,
            Err(e) => return fallback(e),
        };
        let buf = match g.buffer(Heap::Device, plan.bytes) {
            Ok(b) => b,
            Err(e @ gpu::Error::OutOfBudget { .. }) => return fallback(e),
            Err(e) => return Err(e),
        };
        if let Err(e) = plan.validate(buf.addr, plan.plane, plan.rings, buf.size) {
            g.free(buf);
            return Err(e);
        }
        let copy = "serial";
        #[cfg(feature = "kv-overlap")]
        let copy = if g.has_copy_queue() {
            "queue-eligible"
        } else {
            copy
        };
        let heaps = [Heap::Device, Heap::Bar, Heap::Host].map(|h| g.heap_index(h).ok());
        eprintln!(
            "sweep layout requested_pages={pages} effective_pages={pages} pool_bytes={} owner={} k=0..{} v={}..{} indexer={} ring={hot} copy={copy} heaps={heaps:?}",
            2 * plan.plane,
            buf.size,
            plan.plane,
            plan.plane,
            2 * plan.plane,
            plan.rings
        );
        Ok(Some(Self {
            buf,
            #[cfg(feature = "kv-sweep")]
            pinned: _pinned,
            active: None,
            compact: false,
            #[cfg(feature = "kv-overlap")]
            joined: Default::default(),
            layout: plan,
        }))
    }
}
