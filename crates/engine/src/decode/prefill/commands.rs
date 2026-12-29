//! A small pool of idle Vulkan command buffers. Reuse starts with an
//! implicit reset. Nothing here can submit a previous recording, even
//! after an expert switch or a change to the window's physical KV layout.
use super::*;
use std::cell::Cell;

#[derive(Clone, Copy)]
pub(super) enum Part {
    Batch = 0,
    #[cfg(feature = "kv-overlap")]
    Independent,
    #[cfg(feature = "kv-overlap")]
    History,
    #[cfg(feature = "kv-overlap")]
    Attention,
}

pub(in crate::decode) struct Pool<'g> {
    idle: [Cell<Option<Commands<'g>>>; 4],
    hits: [Cell<u64>; 4],
}

impl Pool<'_> {
    pub(in crate::decode) fn configured(gpu: &Gpu) -> Option<Box<Self>> {
        (cfg!(feature = "kv-overlap")
            && !cfg!(feature = "kernel-tuning")
            && gpu.scratch_enabled()
            && xtx::enabled(gpu)
            && std::env::var("CRIMSON_PREFILL_POOL").as_deref() == Ok("1"))
        .then(|| {
            Box::new(Self {
                idle: Default::default(),
                hits: Default::default(),
            })
        })
    }
}

impl Drop for Pool<'_> {
    fn drop(&mut self) {
        eprintln!(
            "engine: prefill command reuses={:?}",
            self.hits.each_ref().map(Cell::get)
        );
    }
}

impl<'g> Decoder<'g> {
    fn pool(&self) -> Option<&Pool<'g>> {
        self.pf_pool
            .as_deref()
            .filter(|_| !self.timed && !self.span && !trace::on() && !profile::enabled())
    }

    pub(super) fn begin_prefill(&self, part: Part) -> Result<Recorder<'g>> {
        if let Some(pool) = self.pool()
            && let Some(c) = pool.idle[part as usize].take()
        {
            let r = c.rerecord()?;
            let hits = &pool.hits[part as usize];
            hits.set(hits.get() + 1);
            return Ok(r);
        }
        self.gpu.record(self.timed)
    }

    // Only called after a successful fence covering all readers. A
    // failed record, submit or wait never puts the command back.
    pub(super) fn retire_prefill(&self, part: Part, c: Commands<'g>) {
        if let Some(pool) = self.pool() {
            pool.idle[part as usize].set(Some(c));
        }
    }
}
