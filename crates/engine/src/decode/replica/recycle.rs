//! Keep storage across invalidations, never the right to submit an old recording.
//! The single-sequence decoder fences each submission. A retired recording
//! may reference destroyed resources, so its only exit is a fresh begin
//! (implicit Vulkan reset) or destruction with the replica.
use super::*;
use std::cell::{Cell, RefCell};

const DRAFT_LIMIT: usize = 16;

struct Spares<T, const LIMIT: usize> {
    idle: RefCell<Vec<T>>,
    hits: Cell<usize>,
    misses: Cell<usize>,
}

impl<T, const LIMIT: usize> Spares<T, LIMIT> {
    fn new() -> Self {
        Self {
            idle: RefCell::new(Vec::new()),
            hits: Cell::new(0),
            misses: Cell::new(0),
        }
    }

    fn keep(&self, value: T) {
        let mut idle = self.idle.borrow_mut();
        if idle.len() < LIMIT {
            idle.push(value);
        }
    }

    fn take(&self) -> Option<T> {
        let item = self.idle.borrow_mut().pop();
        let count = if item.is_some() {
            &self.hits
        } else {
            &self.misses
        };
        count.set(count.get() + 1);
        item
    }
}

pub(super) struct Pool<'g> {
    windows: Spares<Commands<'g>, MAX_COLS>,
    drafts: Spares<Commands<'g>, DRAFT_LIMIT>,
}

impl Pool<'_> {
    pub(super) fn enabled() -> Option<Self> {
        (std::env::var("CRIMSON_EK_RECYCLE").as_deref() == Ok("1")).then(|| Self {
            windows: Spares::new(),
            drafts: Spares::new(),
        })
    }
}

impl Drop for Pool<'_> {
    fn drop(&mut self) {
        eprintln!(
            "engine: recycle windows={} fresh_windows={} drafts={} fresh_drafts={}",
            self.windows.hits.get(),
            self.windows.misses.get(),
            self.drafts.hits.get(),
            self.drafts.misses.get()
        );
    }
}

impl<'g> Decoder<'g> {
    fn spares(&self) -> Option<&Pool<'g>> {
        if self.timed || self.span {
            return None;
        }
        self.replica.as_ref()?.pool.as_ref()
    }

    pub(in crate::decode) fn recycling(&self) -> bool {
        self.spares().is_some()
    }

    pub(in crate::decode) fn recycled_window(&self) -> Result<Option<Recorder<'g>>> {
        self.spares()
            .and_then(|p| p.windows.take())
            .map(Commands::rerecord)
            .transpose()
    }

    pub(in crate::decode) fn recycled_draft(&self) -> Result<Option<Recorder<'g>>> {
        self.spares()
            .and_then(|p| p.drafts.take())
            .map(Commands::rerecord)
            .transpose()
    }

    pub(in crate::decode) fn retire_windows(
        &self,
        windows: [Option<(Commands<'g>, u64)>; MAX_COLS],
    ) {
        if let Some(pool) = self.spares() {
            for (cmd, _) in windows.into_iter().flatten() {
                pool.windows.keep(cmd);
            }
        }
    }

    pub(in crate::decode) fn invalidate_drafts(&mut self) {
        if !self.timed
            && !self.span
            && let Some(pool) = self.replica.as_ref().and_then(|r| r.pool.as_ref())
        {
            for (_, cmd) in self.cmd_draft.drain() {
                pool.drafts.keep(cmd);
            }
        } else {
            self.cmd_draft.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_and_consumed_once() {
        let pool = Spares::<_, 2>::new();
        assert_eq!(pool.take(), None);
        for id in 1..=3 {
            pool.keep(id);
        }
        assert_eq!(pool.take(), Some(2));
        assert_eq!(pool.take(), Some(1));
        assert_eq!(pool.take(), None);
        assert_eq!((pool.hits.get(), pool.misses.get()), (2, 2));
    }
}
