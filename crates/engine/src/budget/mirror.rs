//! A discrete Vulkan host heap can be much smaller than available system RAM.
//! Keep the physical and cgroup floor even when the mirror is the entire cache.
use super::*;

// Keep two GiB on the separate heap as well as charging any vision staging.
// The physical RAM check independently includes HOST_KEEP, PLE and gather.
const HEAP_KEEP: u64 = 2 << 30;

/// A checked load with a fixed memory footprint. Only admission can create it.
#[derive(Clone, Copy, Debug)]
pub struct MirrorBudget {
    resident: u64,
    seats: usize,
    pub(crate) checkpoints: u64,
    pub(crate) staging: u64,
    heap: u64,
    ram: u64,
    pub(crate) heap_floor: u64,
    pin_floor: u64,
    vision: bool,
}

impl MirrorBudget {
    pub(crate) fn check(
        self,
        gpu: &Gpu,
        bytes: u64,
        vision: bool,
        seats: usize,
    ) -> gpu::Result<()> {
        if bytes != self.resident || vision != self.vision || seats != self.seats {
            return Err(gpu::Error::Missing("host mirror layout changed".into()));
        }
        // Upload has finished. The host history, tower and PLE pin are still
        // ahead of us. Repeat both checks before allocating the first plane.
        check_ram(self.ram, gpu::placement_ram())?;
        gpu.check_budget(Heap::Host, self.heap, 0)
    }

    /// Recheck the actual tower and mirror allocations before the n-gram pin.
    pub fn check_before_pin(self, gpu: &Gpu) -> gpu::Result<()> {
        check_ram(self.pin_floor, gpu::placement_ram())?;
        gpu.check_budget(Heap::Host, 0, self.heap_floor)
    }
}

fn check_ram(required: u64, available: Option<u64>) -> gpu::Result<()> {
    let free = available.ok_or_else(|| gpu::Error::Missing("available RAM unknown".into()))?;
    if free < required {
        return Err(gpu::Error::Missing(format!(
            "fixed KV mirror requires {required} bytes of system RAM, {free} available"
        )));
    }
    Ok(())
}

impl Admission {
    pub fn fixed_mirror(&self) -> Option<MirrorBudget> {
        let c = self.cost;
        (c.mirror_seats != 0).then_some(MirrorBudget {
            resident: c.host_kv,
            seats: c.mirror_seats,
            checkpoints: c.checkpoints,
            staging: c.mirror_staging,
            heap: self.need[2],
            ram: self.system,
            heap_floor: c.heap_keep(),
            pin_floor: c.host_keep + c.ple + c.vision_ram + c.gather_ram,
            vision: c.vision_host != 0,
        })
    }
}

impl Cost {
    /// Only the two large Q8 layouts with all weights resident can opt in.
    /// The caller excludes parking and automatic layer placement. Disk I/O
    /// can only use the prompt buffers and one shared, prepaid block.
    pub fn allow_fixed_mirror(&mut self, r: &Runtime, disk: bool) {
        let eligible = matches!((r.ctx, r.seqs), (524288, 2) | (1048576, 1))
            && r.q8
            && r.park == 0
            && self.host_kv > 0
            && self.park_target == 0;
        self.mirror_seats = if eligible { r.seqs } else { 0 };
        self.mirror_staging = 0;
        if eligible && disk {
            let minimum = decode::checkpoint_capacity(r.seqs) / decode::CKPT_SLOTS as u64;
            if self.checkpoints >= minimum + decode::DISK_BLOCK {
                self.mirror_staging = decode::DISK_BLOCK;
            }
        }
    }

    /// Actual GTT headroom. The system RAM calculation always uses host_keep.
    pub fn heap_keep(&self) -> u64 {
        if self.mirror_seats != 0 {
            HEAP_KEEP.max(self.reserve).min(self.host_keep)
        } else {
            self.host_keep
        }
    }

    pub(super) fn host_layout(
        &self,
        s: &Snapshot,
        host_weights: u64,
        live: u64,
        tower: u64,
    ) -> (Self, u64, u64) {
        // The decoder checks HOST_KEEP even for untiered optional buffers.
        // Price whole checkpoint slots first, then use spare room for parking.
        let heap_room = s
            .effective(2)
            .free()
            .saturating_sub(host_weights + live + self.host_keep);
        let ram_room = s
            .ram
            .saturating_sub(self.ple)
            .saturating_sub(self.gather_ram)
            .saturating_sub(host_weights + live + self.vision_ram + self.host_keep);
        let room = heap_room.min(ram_room);
        let slot = decode::checkpoint_capacity(1) / decode::CKPT_SLOTS as u64;
        let mut cost = *self;
        cost.checkpoints = room.min(self.checkpoints) / slot * slot;
        cost.park_target = self.park_target.min(room - cost.checkpoints);
        if cost.park_target < slot {
            cost.park_target = 0;
        }
        let serving = cost.serving_host(s, host_weights, live, tower);
        // A tight heap can still afford one exact prompt boundary per seat.
        // Allocate the whole set before the projector or fall back to KV only.
        let extra = cost.prompt_buffers(
            self.checkpoints,
            ram_room.min(s.effective(2).free().saturating_sub(serving)),
        );
        // Prompt buffers exist during projector upload as well as generation.
        (cost, serving + extra, tower + extra)
    }

    fn serving_host(&mut self, s: &Snapshot, weights: u64, live: u64, tower: u64) -> u64 {
        let cache = self.checkpoints + self.park_target;
        let tower_keep = if self.host_kv > 0 { self.host_keep } else { 0 };
        let cache_keep = if cache > 0 {
            self.host_keep
        } else {
            tower_keep
        };
        let normal = live + (tower + tower_keep).max(cache + cache_keep);
        // Check the whole peak. The ordinary plan can afford a small
        // checkpoint and still lack room for the projector's staging buffers.
        // Otherwise increasing the free heap by one slot can break admission.
        let free = s.effective(2).free();
        let short_disk = self.mirror_staging != 0
            && free
                < live
                    + self.host_keep
                    + self.mirror_staging
                    + decode::checkpoint_capacity(self.mirror_seats) / decode::CKPT_SLOTS as u64;
        if self.mirror_seats != 0
            && weights == 0
            && self.host_kv > 0
            && self.park_target == 0
            && (short_disk || ((cache == 0 || cache < tower) && free < normal))
        {
            return live + tower + self.heap_keep();
        }
        self.mirror_seats = 0;
        self.mirror_staging = 0;
        normal
    }

    /// No borrowing from the system or Vulkan floors. An incomplete pair
    /// would give the first request an advantage over the other sequence.
    fn prompt_buffers(&mut self, checkpoint_limit: u64, room: u64) -> u64 {
        if self.mirror_seats == 0 {
            return 0;
        }
        let size = decode::checkpoint_capacity(self.mirror_seats) / decode::CKPT_SLOTS as u64;
        self.checkpoints = if size <= checkpoint_limit.min(room) {
            size
        } else {
            0
        };
        if self.checkpoints == 0 || self.checkpoints + self.mirror_staging > room {
            self.mirror_staging = 0;
        }
        self.checkpoints + self.mirror_staging
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const MIB: u64 = 1 << 20;

    fn snapshot(free: u64) -> Snapshot {
        Snapshot {
            indices: [0, 1, 2],
            raw: [HeapBudget {
                size: free,
                budget: free,
                usage: 0,
            }; 3],
            ram: 30 << 30,
            cap: None,
        }
    }

    #[test]
    fn only_a_constrained_mirror_can_use_the_separate_heap_floor() {
        let base = Cost {
            host_kv: 11968 * MIB,
            host_keep: decode::HOST_KEEP,
            reserve: 1 << 30,
            mirror_seats: 2,
            ..Cost::default()
        };
        let full = base.host_kv + base.host_keep;
        let mut c = base;
        assert_eq!(c.serving_host(&snapshot(full), 0, c.host_kv, 0), full);
        assert_eq!(c.mirror_seats, 0);
        let low = snapshot(15950 * MIB);
        for (weights, cache) in [(0, MIB), (MIB, 0)] {
            let mut c = base;
            c.checkpoints = cache;
            assert_eq!(c.serving_host(&low, weights, c.host_kv, 0), full + cache);
            assert_eq!(c.mirror_seats, 0);
        }
        let mut c = base;
        let vision = 951 * MIB;
        let live = c.host_kv + vision;
        let tower = 128 * MIB;
        assert_eq!(
            c.serving_host(&low, 0, live, tower),
            live + tower + HEAP_KEEP
        );
        assert_eq!(c.mirror_seats, 2);
        let pair = decode::checkpoint_capacity(2) / decode::CKPT_SLOTS as u64;
        assert_eq!(c.prompt_buffers(pair - 1, pair), 0);
        assert_eq!(c.prompt_buffers(pair, pair - 1), 0);
        assert_eq!(c.prompt_buffers(pair, pair), pair);
        assert_eq!(c.host_keep, 4 << 30);
        c.reserve = 3 << 30;
        assert_eq!(c.heap_keep(), 3 << 30);
    }

    #[test]
    fn partial_checkpoint_room_cannot_mask_the_vision_upload_peak() {
        let tower = 128 * MIB;
        let slot = decode::checkpoint_capacity(1) / decode::CKPT_SLOTS as u64;
        let live = (11968 + 951) * MIB;
        for seats in [1, 2] {
            let base = Cost {
                host_kv: 11968 * MIB,
                vision_host: 951 * MIB,
                vision_ram: 512 * MIB,
                checkpoints: 8 * slot,
                mirror_seats: seats,
                host_keep: decode::HOST_KEEP,
                reserve: 1 << 30,
                ..Cost::default()
            };
            let fixed = live + HEAP_KEEP + tower;
            let ordinary = live + base.host_keep;
            for rem in [0, slot - 1, slot, 2 * slot, tower - 1, tower, tower + 1] {
                let free = ordinary + rem;
                let (c, peak, _) = base.host_layout(&snapshot(free), 0, live, tower);
                assert!(peak <= free);
                if rem < tower {
                    assert_eq!(c.mirror_seats, seats);
                    assert_eq!(c.checkpoints, seats as u64 * slot);
                    assert_eq!(peak, fixed + c.checkpoints);
                } else {
                    assert_eq!(c.mirror_seats, 0);
                    assert_eq!(peak, ordinary + tower);
                }
            }
        }
    }

    #[test]
    fn missing_or_insufficient_live_ram_refuses_the_mirror() {
        let need = 28546 * MIB;
        assert!(check_ram(need, None).is_err());
        assert!(check_ram(need, Some(need - 1)).is_err());
        check_ram(need, Some(need)).unwrap();
    }
}
