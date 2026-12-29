//! Single-entry cache for synchronous one-shot calls. Keep an allocation,
//! never a replayable Commands or any of its bookkeeping.
use super::*;
use std::cell::Cell;

#[derive(Default)]
pub(crate) struct ScratchCommand {
    idle: Cell<Option<vk::CommandBuffer>>,
    hits: Cell<u64>,
}

impl ScratchCommand {
    pub(crate) fn configured(name: &str) -> Option<Self> {
        (!cfg!(feature = "transfer-profile")
            && name.contains("RX 7900 XTX")
            && matches!(
                std::env::var("CRIMSON_RECORD_POOL").as_deref(),
                Ok("once" | "ready")
            ))
        .then(Self::default)
    }
}

impl Drop for ScratchCommand {
    fn drop(&mut self) {
        // The parent command pool releases its idle allocation.
        eprintln!("crimson: one-shot command reuses={}", self.hits.get());
    }
}

impl Gpu {
    /// Whether this device opted into pooling untimed command buffers.
    pub fn scratch_enabled(&self) -> bool {
        self.scratch_command.is_some()
    }

    /// Record a fresh command stream and wait for its completion. Ownership
    /// leaves the slot before beginning a recording, including nested calls.
    pub fn once(&self, f: impl FnOnce(&mut Recorder<'_>)) -> Result<()> {
        let mut r = if let Some(slot) = &self.scratch_command
            && let Some(cb) = slot.idle.take()
        {
            // Begin implicitly resets all previous commands and references.
            let r = self.begin_owned(cb, false)?;
            slot.hits.set(slot.hits.get() + 1);
            r
        } else {
            self.record(false)?
        };
        f(&mut r);
        let mut c = r.finish()?;
        self.run(&c)?;
        if let Some(slot) = &self.scratch_command
            && slot.idle.get().is_none()
        {
            // Only a successful fence can reach here. If an inner call
            // already filled the slot, c is freed on drop as usual.
            slot.idle.set(Some(c.cb));
            c.cb = vk::CommandBuffer::null();
        }
        Ok(())
    }
}
