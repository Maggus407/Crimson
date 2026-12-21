//! Independent real replicas. Admit all devices and shared RAM before upload.
use super::*;

impl Session {
    fn prepare_copies(plan: Plan, w: Arc<model::Weights>) -> Check<Vec<(Plan, Prepared)>> {
        plan.validate_replicas()?;
        let mut prepared = Vec::new();
        let mut ram = Ram::default();
        for (i, &id) in plan.devices.iter().enumerate() {
            let mut single = plan.clone();
            single.devices = vec![id];
            single.caps = plan.caps.get(i).copied().into_iter().collect();
            let ready = Self::admit(&single, w.clone())?;
            ram.include(
                ready.ram.private,
                ready.ram.shared,
                ready.ram.free.ok_or("missing RAM estimate")?,
            )?;
            prepared.push((single, ready));
        }
        Ok(prepared)
    }
    pub fn probe_copies(plan: Plan, w: Arc<model::Weights>) -> Check<()> {
        Self::prepare_copies(plan, w).map(drop)
    }
    pub fn open_copies(plan: Plan, w: Arc<model::Weights>) -> Check<Vec<Self>> {
        Self::prepare_copies(plan, w)?
            .into_iter()
            .map(|(p, r)| Self::load(p, r))
            .collect()
    }
}
