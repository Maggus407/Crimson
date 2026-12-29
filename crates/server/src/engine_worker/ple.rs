//! Pin the host n-gram shard in the background so the worker can already
//! serve requests. On unload the worker joins the thread before unlocking.
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Instant;

pub(super) fn pin(w: Arc<model::Weights>) -> JoinHandle<bool> {
    thread::spawn(move || {
        let t = Instant::now();
        if gpu::paged_ple() {
            return false;
        }
        let bytes = w.model.files[w.ple_table.t.shard].mmap.len() as u64;
        if gpu::available_ram().is_some_and(|free| free < bytes.saturating_add(1 << 30)) {
            eprintln!(
                "engine: n-gram table not locked (insufficient available RAM for the shard and 1 GiB reserve)"
            );
            return false;
        }
        let r = w.model.lock(&w.ple_table.t);
        match &r {
            Ok(()) => eprintln!(
                "engine: n-gram table locked in RAM after {:.1} s",
                t.elapsed().as_secs_f64()
            ),
            #[cfg(windows)]
            Err(e) => eprintln!("engine: n-gram table not locked ({e})"),
            #[cfg(not(windows))]
            Err(e) => eprintln!(
                "engine: n-gram table not locked ({e}); raise LimitMEMLOCK for this service"
            ),
        }
        r.is_ok()
    })
}
