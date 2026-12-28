//! One price calculation for CPU previews, device selection and final admission.
use super::*;
use crate::{
    budget::{Runtime, Snapshot},
    weights,
};

pub(super) fn staging(count: usize) -> u64 {
    if count > 1 {
        u64::from(pf_max()) * ROW_BYTES as u64
    } else {
        0
    }
}

pub(super) fn price(
    p: &Plan,
    w: &model::Weights,
    index: usize,
    span: Range<usize>,
    name: &str,
    s: &Snapshot,
) -> Check<crate::budget::Admission> {
    let primary = p.handoff && index == 0;
    let resident = if primary { 0..N_LAYER } else { span.clone() };
    let plan = weights::rank_plan(&w.model, resident);
    let staging = staging(p.devices.len());
    let rt = Runtime {
        ctx: p.ctx,
        hot: p.ctx,
        q8: true,
        seqs: 1,
        chunk: pf_max(),
        shortlist: 0,
        row: 0,
        ple: w
            .model
            .tensor(weights::HOST_ONLY[0])
            .ok_or("missing PLE")?
            .n_bytes(),
        reserve: 0,
        cache_limit: Some(0),
        park: 0,
        vision: None,
    };
    // Conservatively charge the full single decoder. Only local layer KV
    // planes are allocated. One live packet per stage, plus copy capacity.
    let mut cost = rt.cost_on(Some(name), pf_max())?;
    // A single optional in-memory parked prefix. Bound the raw KV, pooled
    // keys and one recurrent checkpoint before either worker uploads.
    let planes = (span.clone().filter(|&i| is_attn(i)).count() + 1) as u64;
    let park = planes * (2 * AttnCache::cell_bytes(true) + 64) * u64::from(p.ctx)
        + checkpoint_capacity(1) / CKPT_SLOTS as u64;
    if p.handoff {
        let state = handoff::capacity(
            if primary {
                span.end..N_LAYER
            } else {
                span.clone()
            },
            p.ctx,
        );
        cost.host_kv += state + staging;
        cost.gather_ram += state;
    } else {
        cost.host_kv += staging + park;
    }
    cost.gather_ram += 2 * staging + u64::from(pf_max()) * 8192;
    cost.price(plan, vec![], s)
}

// Preflight uses the same weight packer and heap charges as the worker.
// Snapshots do not authorize a load. Each live rank rechecks before upload.
pub(super) fn fit(p: &Plan, w: &model::Weights, speeds: &[u32]) -> Check<Vec<usize>> {
    let mut devices = Vec::new();
    for (i, &id) in p.devices.iter().enumerate() {
        let gpu = Gpu::open_uuid(id).map_err(|e| e.to_string())?;
        if !gpu.name.contains("RADV") {
            return Err("requires AMD RADV".into());
        }
        devices.push((
            gpu.name.clone(),
            Snapshot::read(&gpu, p.caps.get(i).copied())?,
        ));
    }
    choose(p, w, speeds, &devices)
}

fn choose(
    p: &Plan,
    w: &model::Weights,
    speeds: &[u32],
    devices: &[(String, Snapshot)],
) -> Check<Vec<usize>> {
    let fits = |i: usize, span: Range<usize>| {
        let (name, s) = &devices[i];
        price(p, w, i, span, name, s)
            .and_then(|a| a.check(s))
            .is_ok()
    };
    let ideal = Plan::balanced_cuts(speeds)?;
    let schedule = qwen::LAYOUT.compile(&ideal, pf_max() as usize, p.handoff)?;
    if schedule
        .ranks
        .into_iter()
        .enumerate()
        .all(|(i, r)| fits(i, r.prefill))
    {
        return Ok(ideal);
    }
    qwen::LAYOUT.balance(speeds, fits)
}

/// CPU-only estimate for empty device heaps with full resizable BAR.
pub struct Estimate {
    pub cuts: Vec<usize>,
    pub device: Vec<u64>,
    pub ram: u64,
}

impl Plan {
    /// Evaluate the real checkpoint and layer packer without opening Vulkan.
    /// No physical identifiers are returned or forwarded to workers.
    pub fn estimate(
        w: &model::Weights,
        caps: Vec<u64>,
        ram: u64,
        ctx: u32,
        handoff: bool,
    ) -> Check<Estimate> {
        let speeds = vec![1; caps.len()];
        let cuts = Self::balanced_cuts(&speeds)?;
        let mut p = Self {
            devices: (1..=caps.len())
                .map(|i| (i as u128).to_le_bytes())
                .collect(),
            model: w.model.files[0].path.clone(),
            ctx,
            cuts,
            caps,
            handoff,
            delay_ms: 0,
            audit: false,
        };
        p.validate()?;
        qwen::validate(w)?;
        let heap = |size| gpu::HeapBudget {
            size,
            budget: size,
            usage: 0,
        };
        let devices = p
            .caps
            .iter()
            .map(|&cap| {
                (
                    "generic".into(),
                    Snapshot {
                        indices: [0, 0, 1],
                        raw: [heap(cap), heap(cap), heap(ram)],
                        ram,
                        cap: Some(cap),
                    },
                )
            })
            .collect::<Vec<_>>();
        p.cuts = choose(&p, w, &speeds, &devices)?;
        let mut device = Vec::new();
        let mut total = 0u64;
        for (i, part) in p.check()?.ranks.into_iter().enumerate() {
            let (name, s) = &devices[i];
            let a = price(&p, w, i, part.prefill, name, s)?;
            a.check(s)?;
            device.push(a.need[0]);
            let need = if i == 0 {
                a.system
            } else {
                a.system
                    .checked_sub(a.cost.ple)
                    .ok_or("invalid PLE charge")?
            };
            total = total.checked_add(need).ok_or("RAM overflow")?;
        }
        if total > ram {
            return Err(format!("shared RAM need {total}, free {ram}"));
        }
        Ok(Estimate {
            cuts: p.cuts,
            device,
            ram: total,
        })
    }
}
