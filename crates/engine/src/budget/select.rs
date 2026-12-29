//! Weight placement against one immutable heap snapshot.
use super::*;

impl Admission {
    /// Report a capacity shortfall on the repriced layout only. Invalid snapshots
    /// and pricing errors are distinct from a recoverable load refusal.
    pub fn recheck_reported(
        self,
        s: &Snapshot,
        rejected: impl FnOnce(&Self),
    ) -> Result<Self, String> {
        s.validate()?;
        let a = self.cost.price(self.plan, self.layers, s)?;
        a.check_capacity(s).inspect_err(|_| rejected(&a))?;
        Ok(a)
    }
}

/// Only immutable tensor placements are memoized. Never share admissions, free
/// memory, model mappings or decoder state across rows of a snapshot replay.
pub struct Plans<'a> {
    model: &'a Model,
    cache: Option<std::collections::HashMap<(u64, bool, bool), Plan>>,
}

impl<'a> Plans<'a> {
    pub fn new(model: &'a Model) -> Self {
        Self { model, cache: None }
    }
    pub fn replay(model: &'a Model) -> Self {
        Self {
            model,
            cache: Some(Default::default()),
        }
    }
    fn get(&mut self, order: &SpillOrder, bar: bool, n: usize, mtp: bool) -> Plan {
        let build = || order.serving_plan(self.model, bar, n, mtp);
        let Some(cache) = &mut self.cache else {
            return build();
        };
        let mask = order.layers(n).iter().fold(0, |bits, i| bits | (1u64 << i));
        cache.entry((mask, bar, mtp)).or_insert_with(build).clone()
    }
}

impl Cost {
    /// None selects the smallest feasible spill. An explicit count never changes.
    pub fn choose(
        &self,
        model: &Model,
        s: &Snapshot,
        count: Option<usize>,
        order: &SpillOrder,
    ) -> Result<Admission, String> {
        self.choose_serving(model, s, count, order, true)
    }

    pub fn choose_serving(
        &self,
        model: &Model,
        s: &Snapshot,
        count: Option<usize>,
        order: &SpillOrder,
        mtp: bool,
    ) -> Result<Admission, String> {
        self.choose_reported(model, s, count, order, mtp, |_| {})
    }

    /// Expose the final rejected layout for diagnostics. A caller never owns
    /// an unchecked admission, even when printing the failed plan.
    pub fn choose_reported(
        &self,
        model: &Model,
        s: &Snapshot,
        count: Option<usize>,
        order: &SpillOrder,
        mtp: bool,
        rejected: impl FnMut(&Admission),
    ) -> Result<Admission, String> {
        self.choose_prepared(&mut Plans::new(model), s, count, order, mtp, rejected)
    }

    pub fn choose_prepared(
        &self,
        plans: &mut Plans<'_>,
        s: &Snapshot,
        count: Option<usize>,
        order: &SpillOrder,
        mtp: bool,
        mut rejected: impl FnMut(&Admission),
    ) -> Result<Admission, String> {
        s.validate()?;
        let max = count.unwrap_or(decode::N_LAYER);
        if max > decode::N_LAYER {
            return Err("host expert layers must be 0 to 40".into());
        }
        let shared = s.indices[0] == s.indices[1];
        let mut last = String::new();
        for n in count.unwrap_or(0)..=max {
            // Hold the experiment's weight placement fixed across changes in
            // free visible VRAM. Leave BAR for mapped serving inputs.
            let fixed =
                cfg!(feature = "kv-sweep") && std::env::var("PF_KV_BUDGET").as_deref() == Ok("1");
            let mut p = plans.get(order, !fixed, n, mtp);
            if !fixed
                && !shared
                && p.bytes(Heap::Bar) + self.bar.max(weights::BAR_KEEP) > s.effective(1).free()
            {
                p = plans.get(order, false, n, mtp);
            }
            let a = self.price(p, order.layers(n), s)?;
            if let Err(e) = a.check(s) {
                if n == max || a.need[0] <= s.effective(0).free() {
                    rejected(&a);
                }
                if a.need[0] <= s.effective(0).free() {
                    return Err(format!("at {n} host layers: {e}"));
                }
                last = e;
            } else {
                return Ok(a);
            }
        }
        Err(last)
    }
}

impl Cost {
    /// Device bytes beyond the weights. BAR shares the heap only with full ReBAR.
    pub fn device_reserve(&self, shared: bool) -> Result<u64, String> {
        let local = self.decoder + self.prefill + self.vision_device + self.keep.bytes();
        local
            .max(self.reserve)
            .checked_add(if shared { self.bar } else { 0 })
            .and_then(|v| v.checked_add(DRIVER_SLACK))
            .ok_or("device size overflow".into())
    }
}
