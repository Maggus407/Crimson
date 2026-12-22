//! SHA-256 of model files with a cache shared by the server and benchmarks.
//!
//! The cache lives in `~/.cache/amd-engine/sha256.json` and is keyed by the
//! canonical path. A digest is reused only while the file identity still
//! matches: size, modification time, and on Unix device, inode and change
//! time. A changed file is hashed again. A fresh identity never reuses an
//! older digest, so replacing a file with one of the same size and mtime but
//! a new inode still forces a hash.

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::fs::{File, Metadata, OpenOptions};
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

const CHUNK: usize = 1024 * 1024;
static TEMP: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, PartialEq, Eq)]
struct Identity {
    size: u64,
    mtime_ns: u64,
    ctime_ns: Option<u64>,
    dev: Option<u64>,
    ino: Option<u64>,
}

impl Identity {
    fn of(metadata: &Metadata) -> Option<Self> {
        let nanos = metadata
            .modified()
            .ok()?
            .duration_since(UNIX_EPOCH)
            .ok()?
            .as_nanos();
        let mtime_ns = u64::try_from(nanos).ok()?;
        #[cfg(unix)]
        let (ctime_ns, dev, ino) = {
            use std::os::unix::fs::MetadataExt;
            let seconds = u64::try_from(metadata.ctime()).ok()?;
            let nanos = u64::try_from(metadata.ctime_nsec()).ok()?;
            (
                Some(seconds.checked_mul(1_000_000_000)?.checked_add(nanos)?),
                Some(metadata.dev()),
                Some(metadata.ino()),
            )
        };
        #[cfg(not(unix))]
        let (ctime_ns, dev, ino) = (None, None, None);
        Some(Self {
            size: metadata.len(),
            mtime_ns,
            ctime_ns,
            dev,
            ino,
        })
    }

    fn value(&self) -> Value {
        let mut value = json!({"size": self.size, "mtime_ns": self.mtime_ns});
        if let Some(ctime) = self.ctime_ns {
            value["ctime_ns"] = json!(ctime);
        }
        if let Some(dev) = self.dev {
            value["dev"] = json!(dev);
        }
        if let Some(ino) = self.ino {
            value["ino"] = json!(ino);
        }
        value
    }

    fn matches(&self, entry: &Value) -> bool {
        entry
            .get("sha256")
            .and_then(Value::as_str)
            .is_some_and(|s| s.len() == 64)
            && entry["size"] == json!(self.size)
            && entry["mtime_ns"] == json!(self.mtime_ns)
            && self.ctime_ns.is_none_or(|v| entry["ctime_ns"] == json!(v))
            && self.dev.is_none_or(|v| entry["dev"] == json!(v))
            && self.ino.is_none_or(|v| entry["ino"] == json!(v))
    }
}

fn cache_path() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    Some(Path::new(&home).join(".cache/amd-engine/sha256.json"))
}

fn key(path: &Path, range: Option<(usize, usize)>) -> Option<String> {
    let canonical = std::fs::canonicalize(path).ok()?;
    let text = canonical.to_str()?.to_string();
    Some(match range {
        Some((offset, len)) => format!("range:{text}:{offset}:{len}"),
        None => text,
    })
}

fn lock_at(cache: &Path) -> Option<File> {
    let dir = cache.parent()?;
    std::fs::create_dir_all(dir).ok()?;
    let name = cache.file_name()?;
    let mut file = std::ffi::OsString::from(name);
    file.push(".lock");
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join(file))
        .ok()?;
    lock.lock().ok()?;
    Some(lock)
}

fn load(cache: &Path) -> Map<String, Value> {
    std::fs::read(cache)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default()
}

fn save(cache: &Path, entries: &Map<String, Value>) {
    let Some(dir) = cache.parent() else {
        return;
    };
    let n = TEMP.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!(
        ".{}.{}.{n}.tmp",
        cache.file_name().unwrap_or_default().to_string_lossy(),
        std::process::id()
    ));
    let saved = serde_json::to_vec_pretty(entries)
        .ok()
        .and_then(|bytes| std::fs::write(&tmp, bytes).ok())
        .and_then(|()| {
            std::fs::rename(&tmp, cache).ok().or_else(|| {
                std::fs::remove_file(cache).ok()?;
                std::fs::rename(&tmp, cache).ok()
            })
        });
    if saved.is_none() {
        let _ = std::fs::remove_file(&tmp);
    }
}

fn lookup_at(cache: &Path, key: &str, identity: &Identity) -> Option<String> {
    let _lock = lock_at(cache)?;
    load(cache)
        .get(key)
        .filter(|entry| identity.matches(entry))
        .and_then(|entry| entry["sha256"].as_str())
        .map(str::to_string)
}

fn store_at(cache: &Path, key: &str, identity: &Identity, digest: &str) {
    let Some(_lock) = lock_at(cache) else {
        return;
    };
    let mut entries = load(cache);
    if entries
        .get(key)
        .is_some_and(|entry| identity.matches(entry) && entry["sha256"] == json!(digest))
    {
        return;
    }
    let mut entry = identity.value();
    entry["sha256"] = json!(digest);
    entries.insert(key.to_string(), entry);
    save(cache, &entries);
}

fn lookup(cache: Option<&Path>, key: &str, identity: &Identity) -> Option<String> {
    lookup_at(cache?, key, identity)
}

fn store(cache: Option<&Path>, key: &str, identity: &Identity, digest: &str) {
    if let Some(cache) = cache {
        store_at(cache, key, identity, digest);
    }
}

fn hex(hash: Sha256) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(64);
    for byte in hash.finalize() {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn digest(bytes: &[u8]) -> String {
    hex(Sha256::new().chain_update(bytes))
}

fn identity(path: &Path, metadata: Option<&Metadata>) -> Option<Identity> {
    match metadata {
        Some(metadata) => Identity::of(metadata),
        None => std::fs::metadata(path).ok().and_then(|m| Identity::of(&m)),
    }
}

fn sha256_file_in(cache: Option<&Path>, path: &Path) -> Option<String> {
    let before = std::fs::metadata(path).ok().and_then(|m| Identity::of(&m));
    let key = key(path, None);
    if let (Some(identity), Some(key)) = (before.as_ref(), key.as_deref())
        && let Some(hit) = lookup(cache, key, identity)
    {
        return Some(hit);
    }
    let mut file = File::open(path).ok()?;
    let mut hash = Sha256::new();
    let mut buf = vec![0u8; CHUNK];
    loop {
        let n = file.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    let digest = hex(hash);
    let after = std::fs::metadata(path).ok().and_then(|m| Identity::of(&m));
    if after == before
        && let (Some(identity), Some(key)) = (after.as_ref(), key.as_deref())
    {
        store(cache, key, identity, &digest);
    }
    Some(digest)
}

/// SHA-256 of a file, cached by path and file identity.
pub fn sha256_file(path: &Path) -> Option<String> {
    sha256_file_in(cache_path().as_deref(), path)
}

fn sha256_bytes_in(
    cache: Option<&Path>,
    path: &Path,
    metadata: Option<&Metadata>,
    bytes: &[u8],
) -> String {
    let identity = identity(path, metadata);
    let key = key(path, None);
    if let (Some(identity), Some(key)) = (identity.as_ref(), key.as_deref())
        && let Some(hit) = lookup(cache, key, identity)
    {
        return hit;
    }
    let digest = digest(bytes);
    if let (Some(identity), Some(key)) = (identity.as_ref(), key.as_deref()) {
        store(cache, key, identity, &digest);
    }
    digest
}

/// SHA-256 of an already mapped file, cached by its identity. Pass the
/// metadata of the descriptor that supplied `bytes` when available.
pub fn sha256_bytes(path: &Path, metadata: Option<&Metadata>, bytes: &[u8]) -> String {
    sha256_bytes_in(cache_path().as_deref(), path, metadata, bytes)
}

fn sha256_file_and_range_in(
    cache: Option<&Path>,
    path: &Path,
    metadata: Option<&Metadata>,
    bytes: &[u8],
    offset: usize,
    len: usize,
) -> (String, String) {
    let end = offset.checked_add(len).expect("range overflows usize");
    assert!(end <= bytes.len(), "range exceeds the mapped file");
    let identity = identity(path, metadata);
    let whole_key = key(path, None);
    let range_key = key(path, Some((offset, len)));
    let cached = |key: &Option<String>| -> Option<String> {
        let identity = identity.as_ref()?;
        lookup(cache, key.as_deref()?, identity)
    };
    let whole = cached(&whole_key);
    let payload = cached(&range_key);
    match (whole, payload) {
        (Some(whole), Some(payload)) => (whole, payload),
        (Some(whole), None) => {
            let payload = digest(&bytes[offset..end]);
            if let (Some(identity), Some(key)) = (identity.as_ref(), range_key.as_deref()) {
                store(cache, key, identity, &payload);
            }
            (whole, payload)
        }
        (None, Some(payload)) => {
            let whole = digest(bytes);
            if let (Some(identity), Some(key)) = (identity.as_ref(), whole_key.as_deref()) {
                store(cache, key, identity, &whole);
            }
            (whole, payload)
        }
        (None, None) => {
            let (whole, payload) = sha256_mapped_and_range(bytes, offset, len);
            if let Some(identity) = identity.as_ref() {
                if let Some(key) = whole_key.as_deref() {
                    store(cache, key, identity, &whole);
                }
                if let Some(key) = range_key.as_deref() {
                    store(cache, key, identity, &payload);
                }
            }
            (whole, payload)
        }
    }
}

/// Read both digests directly from the current mapping in one pass. Persistence
/// needs a fresh content identity even when benchmark metadata is available.
pub fn sha256_mapped_and_range(bytes: &[u8], offset: usize, len: usize) -> (String, String) {
    let (header, rest) = bytes.split_at(offset);
    let (data, trailer) = rest.split_at(len);
    let mut whole = Sha256::new().chain_update(header);
    let mut payload = Sha256::new();
    for chunk in data.chunks(CHUNK) {
        whole.update(chunk);
        payload.update(chunk);
    }
    (hex(whole.chain_update(trailer)), hex(payload))
}

/// SHA-256 of the whole mapped file and of one byte range. The cache stores
/// both under separate keys; missing parts are computed in a single pass.
pub fn sha256_file_and_range(
    path: &Path,
    metadata: Option<&Metadata>,
    bytes: &[u8],
    offset: usize,
    len: usize,
) -> (String, String) {
    sha256_file_and_range_in(cache_path().as_deref(), path, metadata, bytes, offset, len)
}

#[cfg(test)]
mod tests;
