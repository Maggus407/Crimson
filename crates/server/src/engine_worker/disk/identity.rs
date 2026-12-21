//! What a file is valid for: the program, the weights and the options that shape the state.
use sha2::{Digest, Sha256};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::Path;

/// Binds a file to the program, the weights and everything that shapes the state.
pub(crate) fn key(w: &model::Weights, settings: &str) -> io::Result<[u8; 32]> {
    let mut hash = Sha256::new().chain_update(settings);
    for f in &w.model.files {
        identify(&mut hash, &f.path)?;
        hash.update(&f.mmap[..f.mmap.len().min(1 << 20)]);
    }
    let mut exe = File::open("/proc/self/exe")?;
    let mut buf = vec![0; 1 << 20];
    loop {
        match exe.read(&mut buf)? {
            0 => break,
            n => hash.update(&buf[..n]),
        }
    }
    Ok(hash.finalize().into())
}

/// Hashing 32 GB of weights would cost more than any file here saves.
fn identify(hash: &mut Sha256, path: &Path) -> io::Result<()> {
    use std::os::unix::fs::MetadataExt;
    let m = fs::metadata(path)?;
    hash.update(format!(
        "{} {} {} {}.{};",
        m.dev(),
        m.ino(),
        m.len(),
        m.mtime(),
        m.mtime_nsec()
    ));
    Ok(())
}

pub(crate) fn file_identity(path: &Path) -> io::Result<String> {
    let mut hash = Sha256::new();
    identify(&mut hash, path)?;
    Ok(format!("{:?}", hash.finalize()))
}

/// The engine's environment switches that are set. Many change the arithmetic of the state, and new ones
/// come and go, so all of these families count: a needless miss only costs one decoded prompt.
pub(crate) fn switches(vars: impl Iterator<Item = (OsString, OsString)>) -> String {
    const FAMILIES: [&str; 13] = [
        "PF_", "KV_", "MV", "ATTN_", "GDN_", "HC_", "MOE_", "MTP_", "KT_", "WIN_", "DUO_",
        "DECODE_", "CRIMSON_",
    ];
    const NAMES: [&str; 2] = ["AMD_ENGINE_NO_WMMA", "AMD_ENGINE_DEVICE"];
    let mut set: Vec<String> = vars
        .filter(|(k, _)| {
            let k = k.to_string_lossy();
            FAMILIES.iter().any(|f| k.starts_with(f)) || NAMES.contains(&&*k)
        })
        .map(|(k, v)| format!("{k:?}={v:?};"))
        .collect();
    set.sort();
    set.concat()
}
