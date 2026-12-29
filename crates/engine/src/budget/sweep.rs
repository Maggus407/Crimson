//! Preflight for opt-in full-history sweeps. Physical board growth includes
//! separately budgeted BAR, but never a second copy of shared-heap buffers.
use super::*;

impl Admission {
    /// Amount passed to the live DRM check before the first upload.
    pub fn sweep_growth(&self) -> Result<u64, String> {
        self.need[0]
            .checked_sub(self.cost.keep.bytes())
            .and_then(|d| d.checked_add(self.need[1]))
            .ok_or("invalid sweep growth".into())
    }

    /// Keep a larger user reserve when configured. The live snapshot already
    /// caps free device bytes at the kernel counter. Keep the final DRM
    /// check on upload even after a successful prediction or recheck.
    pub fn sweep_margin(&self, snapshot: &Snapshot) -> Result<u64, String> {
        self.check(snapshot)?;
        sweep_margin(snapshot, self.cost.keep.bytes(), self.sweep_growth()?)
    }
}

fn sweep_margin(snapshot: &Snapshot, keep: u64, growth: u64) -> Result<u64, String> {
    #[cfg(not(feature = "kv-sweep"))]
    {
        let _ = (snapshot, keep, growth);
        Err("expert budget requires kv-sweep".into())
    }
    #[cfg(feature = "kv-sweep")]
    {
        let device = snapshot.effective(0);
        let split = snapshot.indices[0] != snapshot.indices[1];
        let visible = if split { snapshot.raw[1].size } else { 0 };
        let total = device
            .size
            .checked_add(visible)
            .ok_or("invalid board size")?;
        let reserve = Gpu::sweep_reserve(total).max(keep);
        let need = growth.checked_add(reserve).ok_or("sweep budget overflow")?;
        device
            .free()
            .checked_sub(need)
            .ok_or_else(|| format!("sweep: need {need} bytes, free {}", device.free()))
    }
}

#[cfg(all(test, feature = "kv-sweep"))]
mod tests {
    use super::*;
    const MIB: u64 = 1 << 20;
    fn board(split: bool) -> Snapshot {
        let heap = |n| HeapBudget {
            size: n * MIB,
            budget: n * MIB,
            usage: 0,
        };
        let device = heap(if split { 23552 } else { 24576 });
        Snapshot {
            indices: [0, if split { 1 } else { 0 }, 2],
            raw: [
                device,
                if split { heap(1024) } else { device },
                heap(32 * 1024),
            ],
            ram: 64 << 30,
            cap: None,
        }
    }

    #[test]
    fn exact_boundary_and_stronger_keep() {
        for split in [true, false] {
            let s = board(split);
            let growth = s.raw[0].size - 3136 * MIB;
            assert_eq!(sweep_margin(&s, 256 * MIB, growth), Ok(0));
            assert!(sweep_margin(&s, 256 * MIB, growth + 1).is_err());
            assert!(sweep_margin(&s, 3136 * MIB + 1, growth).is_err());
            assert!(sweep_margin(&s, 0, u64::MAX).is_err());
        }
    }
}
