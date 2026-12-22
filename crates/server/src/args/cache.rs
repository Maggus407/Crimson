//! Validate resident host budgets and KV formats before opening a device.

pub fn check_ring(ctx: u32, q8: bool, explicit: bool) -> Result<(), String> {
    use engine::attn::AttnCache;
    if ctx > 131072 && !explicit && std::env::var_os("KV_HOT").is_none() {
        let n = engine::attn::kv_slots(ctx, 0);
        let ring = AttnCache::bytes_hot(ctx, q8, engine::attn::HOT_MIN);
        if ring + AttnCache::slot_bytes(ctx, q8, n) > AttnCache::bytes(131072, true) {
            return Err(format!("KV_SLOTS = {n}: no room for an automatic hot ring"));
        }
    }
    Ok(())
}

pub fn kv_format(ctx: u32, explicit: Option<&str>) -> Result<bool, String> {
    match explicit {
        None => Ok(ctx > 65536),
        Some("q8") => Ok(true),
        Some("f16") => Ok(false),
        Some(o) => Err(format!("--kv {o}: q8 or f16")),
    }
}

pub fn kv_hot(ctx: u32, value: &str) -> Result<u32, String> {
    if ctx <= 131072 {
        return Err("--kv-hot requires a tiered --ctx above 131072".into());
    }
    ring_cells(ctx, value)
}

pub fn ring_cells(ctx: u32, value: &str) -> Result<u32, String> {
    value
        .parse::<u32>()
        .ok()
        .filter(|&n| (engine::attn::HOT_MIN..ctx).contains(&n) && n.is_multiple_of(1024))
        .ok_or_else(|| {
            format!(
                "--kv-hot {value}: expected a multiple of 1024 from 4096 to {}",
                ctx - 1024
            )
        })
}

/// Validate against the mandatory resident planes before opening the device.
pub fn host_cache_budget(gib: &str, resident: u64) -> Result<u64, String> {
    let n = gib
        .parse::<u64>()
        .ok()
        .filter(|v| (1..=1024).contains(v))
        .ok_or("--host-cache-budget: GiB, 1 to 1024")?
        << 30;
    if n < resident {
        return Err(format!(
            "--host-cache-budget {gib} GiB cannot fit the resident KV planes ({} MiB required before checkpoints)",
            resident.div_ceil(1 << 20)
        ));
    }
    Ok(n)
}
