//! Extra system RAM bound for opt-in placement. The default allocator and
//! previously supported shared-memory path keep their existing budgets.

#[cfg(any(target_os = "linux", test))]
use std::path::Path;

/// Limited-RAM validation must be explicitly requested at build and execution.
pub fn paged_ple() -> bool {
    cfg!(all(target_os = "linux", feature = "validation-paged-ple"))
        && std::env::var("CRIMSON_VALIDATION_PAGED_PLE").as_deref() == Ok("1")
}

/// Only clean, backed, evictable pages. Do not count swap, shared memory, dirty
/// pages or unclassified slabs. Leave a margin for kernel accounting races.
#[cfg(any(target_os = "linux", test))]
fn reclaimable(stat: &str) -> Option<u64> {
    let value = |k: &str| {
        stat.lines().find_map(|s| {
            let (key, v) = s.split_once(' ')?;
            (key == k).then(|| v.trim().parse::<u64>().ok()).flatten()
        })
    };
    let tracked = value("inactive_file")?.checked_add(value("active_file")?)?;
    let mut clean = tracked.min(value("file")?);
    for k in ["shmem", "file_dirty", "file_writeback", "unevictable"] {
        clean = clean.saturating_sub(value(k)?);
    }
    Some(clean.saturating_sub(512 << 20))
}

pub fn placement_ram() -> Option<u64> {
    let available = super::available_ram()?;
    #[cfg(target_os = "linux")]
    {
        let groups = std::fs::read_to_string("/proc/self/cgroup").ok()?;
        let root = Path::new("/sys/fs/cgroup");
        if let Some(path) = groups.lines().find_map(|s| s.strip_prefix("0::/")) {
            return bounded(
                available,
                root,
                Path::new(path),
                |file| match std::fs::read_to_string(file) {
                    Ok(s) => Some(s),
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                    Err(_) => Some(String::new()),
                },
            );
        }
    }
    Some(available)
}

#[cfg(any(target_os = "linux", test))]
fn bounded(
    mut available: u64,
    root: &Path,
    path: &Path,
    read: impl Fn(&Path) -> Option<String>,
) -> Option<u64> {
    // A container can expose only the root of its own cgroup namespace.
    let path = if path
        .components()
        .all(|c| matches!(c, std::path::Component::Normal(_)))
    {
        path
    } else {
        Path::new("")
    };
    for part in path.ancestors() {
        let dir = root.join(part);
        let mut limit = None;
        for file in ["memory.max", "memory.high"] {
            if let Some(v) = read(&dir.join(file))
                && v.trim() != "max"
            {
                let bytes = v.trim().parse::<u64>().ok()?;
                limit = Some(limit.unwrap_or(u64::MAX).min(bytes));
            }
        }
        if let Some(limit) = limit {
            let used = read(&dir.join("memory.current"))?
                .trim()
                .parse::<u64>()
                .ok()?;
            let credit = if paged_ple() {
                read(&dir.join("memory.stat"))
                    .and_then(|v| reclaimable(&v))
                    .unwrap_or_default()
            } else {
                0
            };
            available = available.min(limit.saturating_sub(used.saturating_sub(credit)));
        }
    }
    Some(available)
}

#[test]
fn respect_nested_memory_limits() {
    let check = |used: &str, parent: &str| {
        bounded(100, Path::new("/cg"), Path::new("a/b"), |p| {
            Some(
                match p.to_str()? {
                    "/cg/a/b/memory.high" => "80",
                    "/cg/a/b/memory.max" => "max",
                    "/cg/a/b/memory.current" => used,
                    "/cg/a/memory.max" => parent,
                    "/cg/a/memory.current" => "20",
                    _ => return None,
                }
                .into(),
            )
        })
    };
    assert_eq!(check("10", "max"), Some(70));
    assert_eq!(check("10", "45"), Some(25));
    assert_eq!(check("99", "100"), Some(0));
    assert_eq!(check("bad", "100"), None);
    assert_eq!(
        bounded(100, Path::new("/cg"), Path::new(""), |_| None),
        Some(100)
    );
}

#[test]
fn paged_ple_credits_only_clean_file_memory() {
    let stat = "file 2147483648\nactive_file 536870912\ninactive_file 1073741824\nshmem 512\nfile_writeback 1024\nfile_dirty 2048\nunevictable 4096";
    assert_eq!(
        reclaimable(stat),
        Some((1 << 30) - 512 - 1024 - 2048 - 4096)
    );
    assert_eq!(reclaimable(&stat.replace("shmem ", "missing ")), None);
    assert_eq!(reclaimable(&stat.replace("4096", "2147483648")), Some(0));
}
