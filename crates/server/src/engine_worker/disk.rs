//! Optional single-worker conversation cache. Open the private store at startup,
//! bind it only after a successful load, and write only during orderly teardown.
use super::{Options, failure, run::Shop};
use crate::worker::{Failure, GenRequest, GenStats};
use engine::decode::{CKPT_SLOTS, DISK_BLOCK, Decoder, DiskImport, checkpoint_capacity};
use engine::spec::{Session, Stored};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime};

mod directory;
mod format;
mod identity;
mod store;

type Key = [u8; 32];
const MIN: usize = 4096;
const TOKENS_PER_S: f64 = 4500.;
const BYTES_PER_S: f64 = 1.5e9;

struct State {
    index: store::Index,
    key: Key,
    writable: bool,
}

pub(crate) struct Disk {
    dir: directory::Directory,
    model: Key,
    mappings: Vec<model::gguf::MappingGuard>,
    max: u64,
    state: Mutex<Option<State>>,
}

pub(crate) fn unsupported(opt: &Options, native: bool) -> Option<&'static str> {
    if native {
        Some("native checkpoints own persistence")
    } else if !matches!(opt.seqs, 1 | 2) {
        Some("requires --seqs 1 or 2")
    } else if opt.depth.drafts() == 0 {
        Some("requires speculation")
    } else if opt.side_enabled() {
        Some("H20 side path active")
    } else {
        None
    }
}

impl Disk {
    pub(crate) fn open(path: PathBuf, max: u64, w: &model::Weights) -> io::Result<Self> {
        let dir = directory::Directory::open(path)?;
        let mappings = w
            .model
            .files
            .iter()
            .map(|f| f.mapping_guard())
            .collect::<io::Result<Vec<_>>>()?;
        let t = Instant::now();
        let model = identity::model(w)?;
        if !mappings.iter().all(|m| m.unchanged()) {
            return Err(io::Error::other("weights changed during identification"));
        }
        eprintln!(
            "engine: disk cache: {}",
            json!({"event":"identity","seconds":t.elapsed().as_secs_f64()})
        );
        Ok(Self {
            dir,
            model,
            mappings,
            max,
            state: Mutex::new(None),
        })
    }
    pub(super) fn bind(
        &self,
        opt: &Options,
        g: &gpu::Gpu,
        dw: &engine::weights::DeviceWeights,
        dec: &Decoder,
        tower: Option<&crate::tower::Tower>,
    ) -> Value {
        let mut state = self.state.lock().unwrap();
        let prior = state.take();
        if !self.mappings.iter().all(|m| m.unchanged()) {
            return json!({"active":false,"reason":"weights_changed"});
        }
        let t = Instant::now();
        let Some((key, mut profile)) = identity::runtime(self.model, opt, g, dw, dec, tower) else {
            eprintln!("engine: disk cache: missing runtime identity");
            return json!({"active":false,"reason":"identity"});
        };
        let Ok(mut index) = store::Index::scan(&self.dir, self.max, key) else {
            eprintln!("engine: disk cache: directory unavailable");
            return json!({"active":false,"reason":"directory"});
        };
        if let Some(old) = prior
            && old.key == key
        {
            index.rates = old.index.rates;
        }
        *state = Some(State {
            index,
            key,
            writable: true,
        });
        profile["active"] = json!(true);
        profile["bind_ms"] = json!(t.elapsed().as_secs_f64() * 1000.);
        eprintln!("engine: disk cache: {profile}");
        profile
    }

    pub(super) fn measured(&self, s: &mut GenStats) {
        let Some(r) = &mut s.session.disk_cache else {
            return;
        };
        let hit = r["reason"] == "hit";
        let source = if s.cache_n == 0 {
            "cold"
        } else if s.unparked {
            "parked"
        } else if hit && r["point"].as_u64() == Some(s.cache_n as u64) {
            "disk"
        } else if s
            .session
            .checkpoint
            .as_ref()
            .is_some_and(|c| c["load"] == "hit")
        {
            "native"
        } else {
            "live"
        };
        r["source"] = json!(source);
        r["reused"] = json!(s.cache_n);
        r["computed"] = json!(s.prompt_n);
        r["prompt_ms"] = json!(s.prompt_s * 1000.);
        r["first_ms"] = json!(s.first_s * 1000.);
        r["total_ms"] = json!(s.total_s * 1000.);
        if r["reason"] != "private"
            && let Some(state) = self.state.lock().unwrap().as_mut()
        {
            let bytes = if hit {
                r["transferred"].as_u64().unwrap_or(0)
            } else {
                0
            };
            state.index.rates.record(
                bytes,
                r["restore_s"].as_f64().unwrap_or(0.),
                s.prompt_n,
                s.prompt_s,
            );
        }
    }
}

fn skip(reason: &str, have: usize) -> Value {
    json!({"reason":reason,"ram":have,"expected":0,"point":0,"bytes":0,"transferred":0})
}

pub(super) fn restore(
    shop: &mut Shop<'_, '_, '_>,
    req: &GenRequest,
    rows: &[crate::tower::Rows],
    beside: Option<&engine::spec::Gen<'_>>,
) -> gpu::Result<Option<Value>> {
    let Some(disk) = &shop.opt.disk else {
        return Ok(None);
    };
    if !req.cache_prompt {
        return Ok(Some(skip("private", 0)));
    }
    let mut guard = disk.state.lock().unwrap();
    if !disk.mappings.iter().all(|m| m.unchanged()) {
        *guard = None;
        return Ok(Some(skip("weights_changed", 0)));
    }
    let Some(State {
        key,
        index,
        writable,
    }) = guard.as_mut()
    else {
        return Ok(Some(skip("unbound", 0)));
    };
    // A read-only or foreign session must not leak into a later final export.
    // A new load creates a new, empty session and can safely write again.
    if req.checkpoint
        || req.checkpoint_read_only
        || req.swarm.is_some()
        || req.swarm_pair.is_some()
        || req.side().is_some()
        || req.match_prefill
    {
        *writable = false;
        return Ok(Some(skip("other_policy", 0)));
    }
    let start = Instant::now();
    let ident = engine::spec::identity(&req.prompt, &crate::tower::cells(&req.images, rows));
    // Gen::start_beside normally books this state just after restore.
    // Import can switch seats first, so publish the active position now.
    if let Some(first) = beside
        && shop.dec.seq_active() == first.seq()
    {
        first.book(shop.sess);
    }
    let have = shop.sess.reach(shop.dec, &ident);
    if req.prompt.len() < MIN {
        return Ok(Some(skip("short", have)));
    }
    let Some(mut c) = index.best(&disk.dir, *key, &ident, have, |n, k| {
        shop.dec.disk_bytes(n, k)
    }) else {
        let reason = if index.invalid {
            "invalid_header"
        } else if index.incompatible {
            "incompatible"
        } else {
            "no_gain"
        };
        return Ok(Some(skip(reason, have)));
    };
    let open = start.elapsed().as_secs_f64();
    let room = shop.dec.disk_room()?;
    let t = Instant::now();
    let result = shop.sess.disk_restore_beside(
        shop.dec,
        &c.head.stored,
        c.point,
        shop.park,
        beside.map(|first| first.seq()),
        |b| c.blocks.get(&mut c.file, b),
    )?;
    let transfer_s = t.elapsed().as_secs_f64();
    let (reason, point, stage, slots) = match result {
        DiskImport::Hit {
            point,
            staging,
            slots,
        } => {
            index.finish(&disk.dir, &c, true);
            ("hit", point, staging, slots)
        }
        DiskImport::Budget => ("miss_budget", 0, 0, 0),
        DiskImport::Busy => ("park_refused", 0, 0, 0),
        DiskImport::Corrupt => {
            index.finish(&disk.dir, &c, false);
            ("corrupt", 0, 0, 0)
        }
    };
    let report = json!({"reason":reason,"ram":have,"expected":c.point,"point":point,
        "staging":stage,"slots":slots,"available":room,"minimum":checkpoint_capacity(1)/CKPT_SLOTS as u64+DISK_BLOCK,
        "bytes":c.head.bytes,"transferred":c.blocks.bytes,"open_s":open,
        "restore_s":start.elapsed().as_secs_f64(),"io_s":c.blocks.io_s,"hash_s":c.blocks.hash_s,
        "copy_and_resume_s":(transfer_s-c.blocks.io_s-c.blocks.hash_s).max(0.),
        "end_win":c.head.stored.end_win,"end_new":c.head.stored.end_new});
    eprintln!("engine: disk cache: {report}");
    Ok(Some(report))
}

#[derive(Default)]
struct Save {
    reason: &'static str,
    bytes: u64,
    transferred: u64,
    io_s: f64,
    hash_s: f64,
}
impl Save {
    fn skip(reason: &'static str) -> Self {
        Self {
            reason,
            ..Self::default()
        }
    }
}

/// Reserve a timestamp for every history before visiting either seat.
pub(super) fn save(disk: &Disk, dec: &mut Decoder, sess: &mut Session) -> Result<(), Failure> {
    if !disk.mappings.iter().all(|m| m.unchanged()) {
        eprintln!("engine: disk cache: weights changed during service, skipping export");
        return Ok(());
    }
    let mut guard = disk.state.lock().unwrap();
    let Some(State {
        key,
        index,
        writable: true,
    }) = guard.as_mut()
    else {
        return Ok(());
    };
    let Ok(top) = index.reserve_times(sess.parked() + dec.seq_count()) else {
        return Ok(());
    };
    sess.disk_visit(dec, |sess, dec, rank| {
        let start = Instant::now();
        if let Some(s) = sess.disk_live(dec, MIN)?
            && let Some(payload) = dec.disk_bytes(s.tokens.len() as u32, s.points.len())
        {
            let used = top - Duration::from_millis(rank as u64);
            let room = dec.disk_room()?;
            let save = index
                .save(&disk.dir, disk.max, *key, &s, payload, used, |sink| {
                    sess.disk_export(dec, &s, sink)
                })?;
            eprintln!(
                "engine: disk cache: {}",
                json!({"event":"export","rank":rank,"reason":save.reason,
                "bytes":save.bytes,"transferred":save.transferred,"io_s":save.io_s,"hash_s":save.hash_s,
                "available_before_release":room,"min_staging":engine::decode::DISK_BLOCK,"points":s.points.len(),
                "tokens":s.tokens.len(),"end_win":s.end_win,"end_new":s.end_new,
                "total_s":start.elapsed().as_secs_f64()})
            );
        } else if sess.prefix_geometry().0 >= MIN {
            let room = dec.disk_room()?;
            let minimum = checkpoint_capacity(1) / CKPT_SLOTS as u64 + DISK_BLOCK;
            let reason = if room < minimum && dec.checkpoints().is_empty() {
                "save_skipped_budget"
            } else {
                "no_eligible_checkpoint"
            };
            eprintln!(
                "engine: disk cache: {}",
                json!({"event":"export","rank":rank,
                "reason":reason,"available":room,"minimum":minimum,"transferred":0})
            );
        }
        Ok(())
    }).map_err(failure)
}

#[cfg(test)]
mod tests;
