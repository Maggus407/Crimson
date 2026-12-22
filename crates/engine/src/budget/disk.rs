//! Optional disk transfers occur after the uploader and never overlap serving.
//! The pinned history, tower, and existing parked buffers still count.
use super::*;

pub struct DiskPlan {
    /// Host cache including resident KV, checkpoints, shelf and transport overlap.
    pub cache_target: u64,
    pub transfer: decode::DiskBudget,
    /// Optional maximum beyond the resident KV, jointly limited by heap, RAM and user.
    pub room: u64,
    pub host_peak: u64,
    pub ram_peak: u64,
}

impl Admission {
    pub fn disk_plan(&self, s: &Snapshot, limit: Option<u64>) -> DiskPlan {
        let c = &self.cost;
        let host = self.plan.bytes(Heap::Host);
        let base = host + c.host_kv + c.vision_host + c.host_keep;
        let system = base
            .saturating_add(c.vision_ram)
            .saturating_add(c.gather_ram)
            .saturating_add(c.ple);
        let room = s
            .effective(2)
            .free()
            .saturating_sub(base)
            .min(s.ram.saturating_sub(system))
            .min(limit.unwrap_or(u64::MAX).saturating_sub(c.host_kv));
        let transfer = decode::disk_budget(room, decode::DISK_POINTS, true);
        // Keep the unrounded remainder when a whole slot plus staging fits.
        // On final export deselected slots are reclaimable. On import the worker
        // also subtracts currently active and parked slots before reservation.
        let cache_target = c.host_kv + (c.checkpoints + c.park_target).max(transfer.peak);
        let (host_peak, ram_peak) = if transfer.points == 0 {
            (self.need[2], self.system)
        } else {
            (
                self.need[2].max(base + transfer.peak),
                self.system.max(system + transfer.peak),
            )
        };
        DiskPlan {
            cache_target,
            transfer,
            room,
            host_peak,
            ram_peak,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn r02_rounded_slot_limit_and_disk_peak() {
        let mib = 1 << 20;
        let cap = 3072 * mib;
        let slot = 66_213_888;
        let c = Cost {
            host_kv: 2992 * mib,
            host_keep: 4096 * mib,
            checkpoints: slot,
            ..Cost::default()
        };
        let base = c.host_kv + c.host_keep;
        let a = Admission {
            plan: Plan {
                placements: vec![],
                arenas: vec![],
            },
            layers: vec![],
            cost: c,
            need: [0, 0, base + slot],
            system: base + slot,
        };
        let heap = HeapBudget {
            size: 32 << 30,
            budget: 32 << 30,
            usage: 0,
        };
        let mut s = Snapshot {
            indices: [0, 1, 2],
            raw: [heap; 3],
            ram: 64 << 30,
            cap: None,
        };
        let d = a.disk_plan(&s, Some(cap));
        assert_eq!(d.transfer.staging, 16 * mib);
        assert_eq!(d.cache_target, c.host_kv + slot + 16 * mib);
        assert_eq!(d.host_peak, d.cache_target + c.host_keep);
        assert!(d.cache_target <= cap);
        for boundary in [0, 1, 2] {
            for delta in [-1, 0, 1] {
                let free = (slot + 4 * mib).checked_add_signed(delta).unwrap();
                s.raw[2].budget = if boundary == 0 {
                    base + free
                } else {
                    heap.budget
                };
                s.ram = if boundary == 1 { base + free } else { 64 << 30 };
                let limit = if boundary == 2 { c.host_kv + free } else { cap };
                let d = a.disk_plan(&s, Some(limit));
                assert_eq!(d.transfer.points, usize::from(delta >= 0));
                assert!(d.host_peak <= s.effective(2).free() && d.ram_peak <= s.ram);
                assert!(d.cache_target <= limit);
            }
        }
    }
}
