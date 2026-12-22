//! Controlled, single-seat synthetic validation only. No API accepts commands
//! or paths. The harness must opt in and own a new private evidence directory.
use super::*;
use std::io::{self, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);

fn marked(n: u64, name: &str) -> bool {
    root()
        .is_ok_and(|d| std::fs::read(d.join(format!("{n}.{name}"))).is_ok_and(|v| v == b"fresh\n"))
}

pub(super) fn policy(mut req: GenRequest) -> GenRequest {
    if crate::worker::capture_logits(&req) && marked(NEXT.load(Ordering::Relaxed), "strict") {
        req.match_prefill = true;
    }
    req
}

/// Simulate loss of capacity before selection or its pre-upload recheck.
/// A test can only restrict the existing budget, never increase it.
pub(in crate::engine_worker) fn budget(
    mut cap: Option<u64>,
    phase: &str,
) -> io::Result<Option<u64>> {
    let d = root()?;
    for step in ["select", "upload"] {
        match std::fs::read_to_string(d.join(format!("{step}.mib"))) {
            Ok(s) => {
                let bytes = s
                    .trim()
                    .parse::<u64>()
                    .ok()
                    .filter(|n| *n > 0)
                    .and_then(|n| n.checked_mul(1 << 20))
                    .ok_or(io::ErrorKind::InvalidInput)?;
                cap = Some(bytes.min(cap.unwrap_or(u64::MAX)));
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => (),
            Err(e) => return Err(e),
        }
        if step == phase {
            break;
        }
    }
    Ok(cap)
}

fn root() -> io::Result<PathBuf> {
    let d =
        PathBuf::from(std::env::var_os("CRIMSON_VALIDATION_DIR").ok_or(io::ErrorKind::NotFound)?);
    let st = d.symlink_metadata()?;
    if !d.is_absolute()
        || !st.is_dir()
        || st.uid() != rustix::process::geteuid().as_raw()
        || st.mode() & 0o7777 != 0o700
    {
        return Err(io::ErrorKind::PermissionDenied.into());
    }
    Ok(d)
}

pub(in crate::engine_worker) fn before(shop: &mut Shop<'_, '_, '_>) -> gpu::Result<()> {
    let Ok(d) = root() else { return Ok(()) };
    let n = NEXT.load(Ordering::Relaxed);
    if shop.opt.seqs == 1
        && shop.opt.snapshot.is_none()
        && std::fs::read(d.join(format!("{n}.reset"))).is_ok_and(|v| v == b"fresh\n")
    {
        let mut fresh = Session::for_decoder(shop.dec);
        let budget = shop
            .opt
            .placement
            .report
            .as_ref()
            .and_then(|r| r.lock().unwrap()["buffers"]["park_target"].as_u64())
            .unwrap_or(shop.opt.park_budget);
        fresh.set_park_budget(budget);
        std::mem::replace(shop.sess, fresh).destroy(shop.dec);
        shop.dec.reset()?;
        shop.dec.shortlist_clear_ring();
        eprintln!("engine: validation reset {n}");
    }
    Ok(())
}

pub(super) fn record(
    req: &GenRequest,
    g: &Generated,
    gpu: &Gpu,
    dec: &Decoder,
    sess: &Session,
) -> io::Result<()> {
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = root()?;
    let logits = g
        .first_logits
        .as_deref()
        .ok_or(io::ErrorKind::InvalidData)?;
    let adapter = gpu.cache_identity().ok_or(io::ErrorKind::InvalidData)?;
    let (fed, np, cuts) = sess.prefix_geometry();
    let (generic, fused) = dec.take_prefill_dispatches();
    let ranges: Vec<_> = cuts.iter().map(|r| (r.start, r.end)).collect();
    let stats = &g.stats;
    let log: Vec<_> = stats
        .log
        .iter()
        .map(|r| (r.pos, r.drafted, r.verified, r.accepted))
        .collect();
    let meta = serde_json::to_vec(&serde_json::json!({
        "version":3,"index":n,"prompt":req.prompt.len(),"output":g.tokens.len(),"logits":logits.len(),
        "adapter_sha256":crate::profile::sha256(&adapter),"reused":stats.reused,
        "rounds":log,"accepted":stats.accepted,"drafted":stats.drafted,"eog":g.eog,
        "end_window":dec.after_window(),"cancelled":g.cancelled,"resident":sess.resident(),
        "checkpoints":dec.checkpoints(),"verify":dec.verify_cols(),
        "fed":fed,"np":np,"chunks":ranges,"strict":req.match_prefill,
        "conv_dispatches":{"generic":generic,"xtx":fused}
    }))?;
    let mut f = io::BufWriter::new(
        std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(dir.join(format!("{n}.probe")))?,
    );
    f.write_all(b"PR25EV03")?;
    f.write_all(&(meta.len() as u32).to_le_bytes())?;
    f.write_all(&meta)?;
    for v in req.prompt.iter().chain(&g.tokens) {
        f.write_all(&v.to_le_bytes())?;
    }
    for v in logits {
        f.write_all(&v.to_bits().to_le_bytes())?;
    }
    f.flush()?;
    f.get_ref().sync_all()
}
