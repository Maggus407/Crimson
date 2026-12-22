//! Staging and checkpoint reservations use the same arithmetic in admission and on reload.
use super::*;

/// A physical transfer is an integral number of independent integrity blocks, except at EOF.
pub const DISK_BLOCK: u64 = 4 << 20;
pub const DISK_POINTS: usize = 6;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiskBudget {
    pub points: usize,
    pub staging: u64,
    pub peak: u64,
}

/// Room is the smaller of the remaining host cache and physical budgets, after reserves.
/// On import, protect the most useful point first. On final export the slots already exist.
pub fn disk_budget(room: u64, wanted: usize, import: bool) -> DiskBudget {
    let slot = checkpoint_capacity(1) / CKPT_SLOTS as u64;
    let wanted = wanted.min(DISK_POINTS);
    for points in (1..=wanted).rev() {
        let checkpoint = if import { points as u64 * slot } else { 0 };
        for staging in [64, 32, 16, 8, 4].map(|m| m << 20) {
            let peak = checkpoint + staging;
            if peak <= room {
                return DiskBudget {
                    points,
                    staging,
                    peak,
                };
            }
        }
        if !import {
            break;
        }
    }
    DiskBudget::default()
}

impl Decoder<'_> {
    pub fn disk_room(&self) -> Result<u64> {
        let h = self.host_cache_memory();
        let spare = h.free_checkpoint_bytes + h.spare_kv_bytes;
        let heap = self
            .gpu
            .budget(Heap::Host)?
            .free()
            .min(gpu::placement_ram().unwrap_or_default())
            .saturating_add(spare)
            .saturating_sub(HOST_KEEP);
        let limit = h
            .budget_bytes
            .unwrap_or(u64::MAX)
            .saturating_sub(h.total_bytes - spare);
        Ok(heap.min(limit))
    }

    /// Final teardown only. Return unselected checkpoints to the reclaimable set.
    pub(crate) fn disk_retain(&mut self, keep: &[u32]) {
        for p in self.checkpoints() {
            if !keep.contains(&p) {
                self.checkpoint_drop(p);
            }
        }
    }

    fn disk_free(&self) -> Result<u64> {
        Ok(self
            .gpu
            .budget(Heap::Host)?
            .free()
            .min(gpu::placement_ram().unwrap_or_default()))
    }

    /// Dropping spare buffers can reduce reported usage and budget together
    /// until the driver retires their backing pages. Only poll the counters
    /// after releasing our own spares. Never retry a failed allocation.
    fn disk_buffer(&mut self, size: u64) -> Result<Option<Buffer>> {
        if size == 0 || size > self.disk_room()? {
            return Ok(None);
        }
        let before = self.host_cache.total_bytes;
        let free = self.disk_free()?;
        let room = refused(self.cache_room_in(size, HOST_KEEP, false, free))?;
        let released = self.host_cache.total_bytes < before;
        if room.is_none() && !released {
            return Ok(None);
        }
        for ms in [0, 1, 4, 16, 32, 64, 128, 256] {
            if ms != 0 {
                if !released {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(ms));
            }
            if self.disk_free()? >= size + HOST_KEEP {
                return refused(self.cache_buffer(size));
            }
        }
        Ok(None)
    }

    pub(super) fn disk_stage(&mut self, size: u64) -> Result<Option<Buffer>> {
        self.disk_buffer(size)
    }

    pub(super) fn disk_reserve(&mut self, lens: &[u32], reserved: &mut Vec<Slot>) -> Result<bool> {
        for &len in lens {
            let buf = match self.slot_free.pop() {
                Some(b) => b,
                None => {
                    let n = self.checkpoint_bytes();
                    let Some(b) = self.disk_buffer(n)? else {
                        return Ok(false);
                    };
                    b
                }
            };
            reserved.push(Slot {
                len,
                h_src: HSrc::Plain { next: len },
                mtp_pos: len,
                buf,
            });
        }
        Ok(true)
    }
}

#[test]
fn disk_peak_edges() {
    let slot = checkpoint_capacity(1) / CKPT_SLOTS as u64;
    assert_eq!(slot, 66_213_888);
    for (ctx, gib, mib) in [
        (262144, 3, 2992),
        (393216, 5, 4488),
        (524288, 6, 5984),
        (786432, 9, 8976),
        (1048576, 12, 11968),
    ] {
        let host = resident_host_bytes(ctx, 65536, true, 1);
        assert_eq!(host, mib << 20);
        let room = (gib << 30) - host;
        let b = disk_budget(room, 6, true);
        assert!(b.points >= 1 && b.peak <= room);
        if ctx == 262144 {
            assert_eq!((b.points, b.staging), (1, 16 << 20));
        }
    }
    for k in 1..=6 {
        for stage in [4, 8, 16, 32, 64].map(|m| m << 20) {
            let bytes = slot * k as u64 + stage;
            for delta in [0, 1] {
                assert_eq!(
                    disk_budget(bytes + delta, k, true),
                    DiskBudget {
                        points: k,
                        staging: stage,
                        peak: bytes
                    }
                );
            }
            assert!(disk_budget(bytes - 1, k, true).peak < bytes);
        }
    }
    assert_eq!(
        disk_budget(slot + DISK_BLOCK - 1, 6, true),
        DiskBudget::default()
    );
    assert_eq!(disk_budget(DISK_BLOCK - 1, 6, false), DiskBudget::default());
    assert_eq!(disk_budget(u64::MAX, usize::MAX, true).points, 6);
}
