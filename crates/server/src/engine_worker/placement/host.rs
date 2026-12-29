//! Distinguish the driver heap, available RAM and the optional cache limit.
use super::Options;
use engine::budget::Cost;

pub(super) fn mirror_candidate(opt: &Options) -> bool {
    opt.park == 0 && !opt.placement.auto && opt.host_expert_layers == 0 && !gpu::paged_ple()
}

pub(super) fn note(c: &Cost, park: u64, need: u64, ram: u64) -> Option<&'static str> {
    if c.host_kv == 0 {
        return None;
    }
    if need > ram {
        return Some(
            "Insufficient system RAM. The n-gram mapping and projector are outside --host-cache-budget.",
        );
    }
    if c.mirror_staging != 0 {
        return Some(
            "Fixed KV mirror with one prompt checkpoint per slot and one shared disk transfer block. No intermediate checkpoints or parking. System RAM keeps its full reserve.",
        );
    }
    if c.mirror_seats != 0 && c.checkpoints > 0 {
        return Some(
            "Fixed KV mirror with one prompt checkpoint per slot. No intermediate checkpoints or parking. System RAM keeps its full reserve.",
        );
    }
    if c.mirror_seats != 0 {
        return Some(
            "Fixed KV mirror only. No optional checkpoints or parking. System RAM keeps its full reserve.",
        );
    }
    if c.park_target < park {
        return Some(
            "Parking capacity reduced. --host-cache-budget includes parked KV, resident KV and checkpoints. Allow separate RAM for the n-gram mapping and projector.",
        );
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optional_loads_keep_the_standard_reserve() {
        let mut opt = Options::serving();
        opt.park = 0;
        assert_eq!(mirror_candidate(&opt), !gpu::paged_ple());
        opt.park = 1;
        assert!(!mirror_candidate(&opt));
        opt.park = 0;
        opt.disk_requested = true;
        assert_eq!(mirror_candidate(&opt), !gpu::paged_ple());
        opt.disk_requested = false;
        opt.placement.auto = true;
        assert!(!mirror_candidate(&opt));
        opt.placement.auto = false;
        opt.host_expert_layers = 1;
        assert!(!mirror_candidate(&opt));
    }

    #[test]
    fn cache_warning_accounts_for_the_shared_limit_once() {
        let gib = 1 << 30;
        let mut c = Cost {
            host_kv: 12 * gib,
            park_target: 8 * gib,
            ..Cost::default()
        };
        assert_eq!(note(&c, 8 * gib, 48 * gib, 60 * gib), None);
        assert!(
            note(&c, 16 * gib, 48 * gib, 60 * gib)
                .unwrap()
                .contains("Parking")
        );
        assert!(
            note(&c, 16 * gib, 48 * gib, 32 * gib)
                .unwrap()
                .contains("Insufficient")
        );
        c.mirror_seats = 2;
        c.park_target = 0;
        assert!(note(&c, 0, 28 * gib, 30 * gib).unwrap().contains("Fixed"));
        c.checkpoints = 128 << 20;
        assert!(
            note(&c, 0, 28 * gib, 30 * gib)
                .unwrap()
                .contains("per slot")
        );
    }
}
