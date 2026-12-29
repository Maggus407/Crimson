//! Explicit single-sequence XTX experiment. Try only measured full-history
//! profiles. Lower spill means fewer PCIe reads; never adjust the user's KV
//! allocation, masks, batch size or sequence count to get there.
use super::*;
use std::ops::RangeInclusive;

const MAX: usize = 9;

// The tested profiles differ in both the ring size and the transfer regime.
// Admission, including the live reserve, may still force more host layers.
fn minimum(
    ctx: u32,
    hot: u32,
    slots: u32,
    sweep: Option<&str>,
    pages: Option<&str>,
) -> Result<usize, String> {
    match (ctx, hot, slots, sweep, pages) {
        (524288, 61440, 4096, Some("pinned"), Some("280")) => Ok(4),
        (524288, 90112, 4096, Some("pinned"), Some("280"))
        | (1048576, 65536, 2048, Some("bounded"), Some("280")) => Ok(5),
        (1048576, 105472, 2048, Some("bounded"), Some("512")) => Ok(6),
        _ => Err("unsupported automatic expert budget profile".into()),
    }
}

// A shorter decode ring is legal only with the matching physical
// prefill allocation. Never infer this from an apparently small hot size.
fn overlay_minimum(
    ctx: u32,
    hot: u32,
    slots: u32,
    sweep: Option<&str>,
    pages: Option<&str>,
) -> Result<usize, String> {
    match (ctx, hot, slots, sweep, pages) {
        (524288, 16384 | 32768, 4096, Some("pinned"), Some("280")) => Ok(4),
        (1048576, 16384 | 32768 | 65536, 2048, Some("bounded"), Some("512")) => Ok(6),
        _ => Err("unsupported KV overlay profile".into()),
    }
}

fn candidates(minimum: usize, committed: Option<usize>) -> Result<RangeInclusive<usize>, String> {
    match committed {
        None => Ok(minimum..=MAX),
        Some(n) if (minimum..=MAX).contains(&n) => Ok(n..=n),
        Some(_) => Err("unsupported committed expert layout".into()),
    }
}

pub(super) fn requested(opt: &Options) -> bool {
    opt.placement.auto && std::env::var("CRIMSON_EK_BUDGET").as_deref() == Ok("1")
}

pub(super) fn choose(
    opt: &Options,
    name: &str,
    r: Runtime,
    batch: u32,
    slots: u32,
    s: &Snapshot,
    mut try_count: impl FnMut(Option<usize>) -> Result<Admission, String>,
) -> Result<Admission, String> {
    let get = |key: &str| std::env::var(key).ok();
    let overlay = get("PF_C102_OVERLAY").as_deref() == Some("1");
    let supplement = get("CRIMSON_EK_TAIL").as_deref() == Some("1");
    let directory = get("CRIMSON_EK_DIRECTORY").as_deref() == Some("1");
    let mode = get("CRIMSON_EK");
    let select = if overlay { overlay_minimum } else { minimum };
    let first = select(
        r.ctx,
        r.hot,
        slots,
        get("PF_KV_SWEEP").as_deref(),
        get("PF_KV_SWEEP_PAGES").as_deref(),
    )?;
    let depth_ok = if Decoder::xtx_code() {
        opt.code_layout()
            && (r.ctx, r.hot) == (opt.ctx, opt.hot)
            && slots == 2048
            && directory
            && supplement
            && overlay
            && mode.as_deref() == Some("adaptive")
    } else {
        opt.depth.drafts() == 2
    };
    if !Decoder::xtx_expert_budget_for(name, r.chunk, batch)
        || opt.disk_requested
        || !opt.placement.fixed_hot
        || opt.placement.order.is_some()
        || s.cap.is_some()
        || r.vision.is_some()
        || !r.q8
        || r.seqs != 1
        || !depth_ok
        || get("PF_KV_BUDGET").as_deref() != Some("1")
        || (supplement && !(overlay && directory))
        || !(mode.as_deref() == Some("adaptive")
            || (directory && matches!(mode.as_deref(), Some("move64" | "move128"))))
    {
        return Err("unsupported automatic expert budget profile".into());
    }
    let mut last = String::new();
    for n in candidates(first, opt.placement.committed.get().copied())? {
        match try_count(Some(n)).and_then(|a| a.sweep_margin(s).map(|_| a)) {
            Ok(a) if (a.cost.sweep_tail != 0) == overlay => return Ok(a),
            Ok(_) => return Err("unavailable KV overlay allocation".into()),
            Err(e) => last = format!("at {n} host layers: {e}"),
        }
    }
    Err(last)
}

pub(super) fn describe(report: &mut Value, a: &Admission, s: &Snapshot) -> Result<(), String> {
    report["expert_budget"] = json!({
        "growth": a.sweep_growth()?,
        "overlay_bytes": a.cost.sweep_tail,
        "margin": a.sweep_margin(s)?,
        "host_layers": a.layers.len(),
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_measured_counts_and_no_migration_after_commit() {
        for first in 4..=6 {
            assert_eq!(candidates(first, None).unwrap(), first..=9);
            for n in first..=9 {
                assert_eq!(candidates(first, Some(n)).unwrap(), n..=n);
            }
            for n in [0, first - 1, 10, 40] {
                assert!(candidates(first, Some(n)).is_err());
            }
        }
    }

    #[test]
    fn overlay_requires_both_the_physical_and_logical_shape() {
        let p = Some("pinned");
        let b = Some("bounded");
        let a = Some("280");
        let large = Some("512");
        assert_eq!(overlay_minimum(524288, 32768, 4096, p, a).unwrap(), 4);
        assert_eq!(overlay_minimum(1048576, 65536, 2048, b, large).unwrap(), 6);
        assert_eq!(overlay_minimum(524288, 16384, 4096, p, a).unwrap(), 4);
        for hot in [16384, 32768, 65536] {
            assert_eq!(overlay_minimum(1048576, hot, 2048, b, large).unwrap(), 6);
        }
        for bad in [
            overlay_minimum(524288, 8192, 4096, p, a),
            overlay_minimum(1048576, 8192, 2048, b, large),
            overlay_minimum(524288, 61440, 4096, p, a),
            overlay_minimum(524288, 32768, 4096, b, a),
            overlay_minimum(524288, 32768, 2048, p, a),
            overlay_minimum(1048576, 65536, 2048, b, a),
            overlay_minimum(1048576, 65536, 4096, b, large),
            overlay_minimum(786432, 65536, 2048, b, large),
        ] {
            assert!(bad.is_err());
        }
    }

    #[test]
    fn explicit_page_and_ring_pairs() {
        let p = Some("pinned");
        let b = Some("bounded");
        let base = Some("280");
        let large = Some("512");
        assert_eq!(minimum(524288, 61440, 4096, p, base).unwrap(), 4);
        assert_eq!(minimum(524288, 90112, 4096, p, base).unwrap(), 5);
        assert_eq!(minimum(1048576, 65536, 2048, b, base).unwrap(), 5);
        assert_eq!(minimum(1048576, 105472, 2048, b, large).unwrap(), 6);
        for bad in [
            minimum(524288, 61440, 2048, p, base),
            minimum(524288, 90112, 4096, p, large),
            minimum(1048576, 65536, 2048, b, large),
            minimum(1048576, 105472, 2048, p, large),
            minimum(1048576, 105472, 2048, None, large),
            minimum(1048576, 105472, 2048, b, None),
            minimum(786432, 105472, 2048, b, large),
        ] {
            assert!(bad.is_err());
        }
    }
}
