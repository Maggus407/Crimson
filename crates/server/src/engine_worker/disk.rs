//! Conversations on disk (`--disk-cache DIR`): written when the card is given up, read back when a
//! later process gets a request that goes on from one of them. Serving itself writes nothing.
//! A file that does not check out is deleted and the prompt is decoded as if it had never existed.
use super::snapshot::fingerprint;
use super::{Options, failure, run::Shop};
use crate::worker::{Failure, GenRequest};
use engine::decode::Decoder;
use engine::spec::{Session, Stored};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Instant, SystemTime};

mod identity;
pub(crate) use identity::{file_identity, key, switches};

const MAGIC: &[u8; 8] = b"CRMDK002";
const FIXED: usize = 8 + 32 + 4 * 3 + 8;
/// Shorter conversations are decoded again in less than a second.
const MIN: usize = 4096;
/// The longest context the engine offers. The decoder's own limit is checked before a file is read.
const MAX: usize = 1 << 20;
/// Measured prefill speed, and a cautious read speed, to decide whether a file is worth it.
const TOKENS_PER_S: f64 = 4500.0;
const BYTES_PER_S: f64 = 1.5e9;

struct Entry {
    path: PathBuf,
    bytes: u64,
    used: SystemTime,
    stored: Stored,
}

pub(crate) struct Disk {
    dir: PathBuf,
    max: u64,
    key: [u8; 32],
    _lock: File,
    files: Mutex<Vec<Entry>>,
}

/// `len` cells and `points` checkpoints → payload bytes, as this decoder lays them out.
type Layout<'a> = &'a dyn Fn(u32, usize) -> Option<u64>;

fn u32s(v: &[u32]) -> impl Iterator<Item = u8> + '_ {
    v.iter().flat_map(|x| x.to_le_bytes())
}

fn head(key: &[u8; 32], s: &Stored, payload: u64) -> Vec<u8> {
    let mut b = Vec::with_capacity(FIXED + 4 * (s.tokens.len() + s.points.len()) + 32);
    b.extend(MAGIC);
    b.extend(key);
    b.extend(u32s(&[
        s.tokens.len() as u32,
        s.np as u32,
        s.points.len() as u32,
    ]));
    b.extend(payload.to_le_bytes());
    b.extend(u32s(&s.points).chain(u32s(&s.tokens)));
    let digest = Sha256::digest(&b);
    b.extend(digest);
    b
}

/// The header of a file, which names the conversation; the reader stands at the payload then.
fn read_head(file: &mut File, key: &[u8; 32]) -> Option<(Stored, u64)> {
    let mut fixed = [0; FIXED];
    file.read_exact(&mut fixed).ok()?;
    if &fixed[..8] != MAGIC || fixed[8..40] != *key {
        return None;
    }
    let at = |i: usize| u32::from_le_bytes(fixed[i..i + 4].try_into().unwrap()) as usize;
    let (n, np, k) = (at(40), at(44), at(48));
    let payload = u64::from_le_bytes(fixed[52..].try_into().unwrap());
    if n > MAX || np > n || !(1..=engine::decode::CKPT_SLOTS).contains(&k) {
        return None;
    }
    let mut rest = vec![0; 4 * (k + n) + 32];
    file.read_exact(&mut rest).ok()?;
    let (body, digest) = rest.split_at(4 * (k + n));
    let hash = Sha256::new().chain_update(fixed).chain_update(body);
    if digest != &hash.finalize()[..] {
        return None;
    }
    let mut ids = body
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let points: Vec<u32> = ids.by_ref().take(k).collect();
    let tokens: Vec<u32> = ids.collect();
    if !points.is_sorted_by(|a, b| a < b) || points[k - 1] as usize != n {
        return None;
    }
    Some((Stored { tokens, np, points }, payload))
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().min(16))
}

fn put(file: &mut File, piece: &[u8]) -> io::Result<()> {
    file.write_all(piece)?;
    file.write_all(&fingerprint(piece, threads())?)
}

fn get(file: &mut File, piece: &mut [u8]) -> bool {
    let mut digest = [0; 32];
    file.read_exact(piece).is_ok()
        && file.read_exact(&mut digest).is_ok()
        && fingerprint(piece, threads()).is_ok_and(|d| d == digest)
}

impl Disk {
    /// Opens the directory for this process alone and drops what no longer applies.
    pub(crate) fn open(dir: PathBuf, max: u64, key: [u8; 32]) -> io::Result<Disk> {
        use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&dir)?;
        let lock = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .mode(0o600)
            .open(dir.join("lock"))?;
        lock.try_lock().map_err(io::Error::other)?;
        let mut files = Vec::new();
        for e in fs::read_dir(&dir)? {
            let path = e?.path();
            let ours = |x: &str| path.extension().is_some_and(|e| e == x);
            if !(ours("conv") || ours("part")) || !path.symlink_metadata()?.is_file() {
                continue;
            }
            match ours("conv").then(|| read_entry(&path, &key)).flatten() {
                Some(e) => files.push(e),
                None if written_here(&path) => fs::remove_file(&path)?,
                None => {}
            }
        }
        let bytes: u64 = files.iter().map(|e: &Entry| e.bytes).sum();
        eprintln!(
            "engine: disk cache: {} conversations, {} MiB in {}",
            files.len(),
            bytes >> 20,
            dir.display()
        );
        Ok(Disk {
            dir,
            max,
            key,
            _lock: lock,
            files: Mutex::new(files),
        })
    }

    /// Writes one conversation through `export`, which hands the pieces to the function it is given.
    /// `Ok(false)` = not written.
    fn save<E>(
        &self,
        s: &Stored,
        payload: u64,
        export: impl FnOnce(&mut dyn FnMut(&[u8]) -> bool) -> Result<bool, E>,
    ) -> Result<bool, E> {
        use std::os::unix::fs::OpenOptionsExt;
        let mut files = self.files.lock().unwrap();
        let now = SystemTime::now();
        if let Some(e) = files.iter_mut().find(|e| e.stored.tokens == s.tokens) {
            e.touch(now);
            return Ok(true);
        }
        let head = head(&self.key, s, payload);
        if head.len() as u64 + payload > self.max {
            return Ok(false);
        }
        let nanos = now
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = self.dir.join(format!("{nanos:x}.conv"));
        let part = path.with_extension("part");
        let file = fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&part);
        let mut failed = None;
        let written = match file.and_then(|mut f| f.write_all(&head).map(|()| f)) {
            Err(e) => {
                failed = Some(e);
                Ok(false)
            }
            Ok(mut f) => {
                let mut left = payload;
                let r = export(&mut |piece| {
                    left = left.wrapping_sub(piece.len() as u64);
                    failed = put(&mut f, piece).err();
                    failed.is_none()
                });
                r.map(|ok| ok && left == 0)
            }
        };
        let bytes = fs::metadata(&part).map_or(0, |m| m.len());
        if !matches!(written, Ok(true)) || fs::rename(&part, &path).is_err() {
            if let Some(e) = failed {
                eprintln!("engine: disk cache: cannot write: {e}");
            }
            let _ = fs::remove_file(&part);
            return written.map(|_| false);
        }
        files.retain(|e| !e.stored.continued_by(s) || e.remove());
        files.push(Entry {
            path,
            bytes,
            used: now,
            stored: s.clone(),
        });
        files.sort_by_key(|e| e.used);
        while files.iter().map(|e| e.bytes).sum::<u64>() > self.max {
            files.remove(0).remove();
        }
        Ok(true)
    }

    /// The conversation that saves this request the most over the `have` tokens memory gives it, if
    /// reading it is clearly faster than decoding: its header, its file at the payload, its path.
    fn best(
        &self,
        ident: &[u32],
        have: usize,
        layout: Layout<'_>,
    ) -> Option<(Stored, File, PathBuf)> {
        let mut files = self.files.lock().unwrap();
        loop {
            let (gain, i) = (files.iter().enumerate())
                .map(|(i, e)| (e.stored.reach(ident).saturating_sub(have), i))
                .max()?;
            let decode = gain as f64 / TOKENS_PER_S;
            if gain < 1024 || decode < 1.5 * files[i].bytes as f64 / BYTES_PER_S {
                return None;
            }
            // read again: the file may have changed since the start
            let open = || {
                let mut f = File::open(&files[i].path).ok()?;
                let (stored, payload) = read_head(&mut f, &self.key)?;
                let len = *stored.points.last()?;
                (stored == files[i].stored && layout(len, stored.points.len()) == Some(payload))
                    .then_some((stored, f))
            };
            if let Some((stored, f)) = open() {
                files[i].touch(SystemTime::now());
                return Some((stored, f, files[i].path.clone()));
            }
            files.remove(i).remove();
        }
    }

    fn forget(&self, path: &Path) {
        let mut files = self.files.lock().unwrap();
        files.retain(|e| e.path != path || e.remove());
    }
}

impl Entry {
    fn touch(&mut self, now: SystemTime) {
        self.used = now;
        if let Ok(f) = fs::OpenOptions::new().append(true).open(&self.path) {
            let _ = f.set_modified(now);
        }
    }

    /// Deletes the file. Always `false`: for `retain`.
    fn remove(&self) -> bool {
        let _ = fs::remove_file(&self.path);
        false
    }
}

/// Whether a file starts like ours, in any format version: nothing else is ever deleted.
fn written_here(path: &Path) -> bool {
    let mut start = [0; 5];
    File::open(path).is_ok_and(|mut f| f.read_exact(&mut start).is_ok()) && start == MAGIC[..5]
}

fn read_entry(path: &Path, key: &[u8; 32]) -> Option<Entry> {
    let mut f = File::open(path).ok()?;
    let meta = f.metadata().ok()?;
    let (stored, _) = read_head(&mut f, key)?;
    Some(Entry {
        path: path.into(),
        bytes: meta.len(),
        used: meta.modified().ok()?,
        stored,
    })
}

pub(crate) fn supported(opt: &Options) -> bool {
    opt.seqs == 1 && opt.depth.drafts() > 0 && !opt.side_enabled()
}

/// Before a request is taken up: brings its conversation back if a file reaches further than memory.
pub(super) fn restore(
    shop: &mut Shop<'_, '_, '_>,
    req: &GenRequest,
    rows: &[crate::tower::Rows],
) -> gpu::Result<()> {
    let Some(disk) = &shop.opt.disk else {
        return Ok(());
    };
    if !req.cache_prompt || req.match_prefill || req.side().is_some() || req.prompt.len() < MIN {
        return Ok(());
    }
    let start = Instant::now();
    let ident = engine::spec::identity(&req.prompt, &crate::tower::cells(&req.images, rows));
    let have = shop.sess.reach(shop.dec, &ident);
    let dec = &*shop.dec;
    let Some((stored, mut file, path)) = disk.best(&ident, have, &|l, k| dec.disk_bytes(l, k))
    else {
        return Ok(());
    };
    shop.sess.park_live(shop.dec, shop.park)?;
    let mut bad = false;
    let ok = shop.sess.disk_import(shop.dec, &stored, |piece| {
        bad = !get(&mut file, piece);
        !bad
    })?;
    if bad {
        eprintln!("engine: disk cache: a damaged file was dropped");
        disk.forget(&path);
    }
    eprintln!(
        "engine: disk cache: {} {} tokens ({} usable, {have} were in memory) in {:.2} s",
        if ok { "read" } else { "could not read" },
        stored.tokens.len(),
        stored.reach(&ident),
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

/// When the card is given up: the live conversation, then the parked ones.
pub(super) fn save(disk: &Disk, dec: &mut Decoder, sess: &mut Session) -> Result<(), Failure> {
    loop {
        let start = Instant::now();
        if let Some(s) = sess.disk_live(dec, MIN).map_err(failure)?
            && let Some(bytes) = dec.disk_bytes(s.tokens.len() as u32, s.points.len())
        {
            let ok = disk
                .save(&s, bytes, |sink| sess.disk_export(dec, &s, sink))
                .map_err(failure)?;
            eprintln!(
                "engine: disk cache: {} {} tokens, {} MiB in {:.2} s",
                if ok { "saved" } else { "could not save" },
                s.tokens.len(),
                bytes >> 20,
                start.elapsed().as_secs_f64()
            );
        }
        if !sess.disk_next_parked(dec).map_err(failure)? {
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests;
