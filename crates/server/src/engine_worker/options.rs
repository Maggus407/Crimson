//! How the engine thread is set up.

use crate::tower::VisionOptions;
use engine::spec;
use std::time::Duration;

pub struct Options {
    /// Last load hit the device or host budget. Cleared on the next successful load.
    pub(crate) load_refused: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub(crate) shutdown: std::sync::Arc<std::sync::atomic::AtomicBool>,
    pub(crate) snapshot: Option<super::snapshot::Snapshot>,
    /// Conversations kept across restarts (`--disk-cache`).
    pub(crate) disk_requested: bool,
    pub(crate) disk: Option<super::disk::Disk>,
    pub resources: crate::engine_worker::resources::Shared,
    pub worker_epoch: std::sync::Arc<std::sync::atomic::AtomicU64>,
    pub chunk: std::sync::Arc<std::sync::atomic::AtomicU32>,
    pub batch: std::sync::Arc<std::sync::atomic::AtomicU32>,
    /// Cells of a sequence: up to 131072 on the card or more (tiered K/V cache) — with several resident
    /// sequences what each of them has (`engine::decode::seq_room`).
    pub ctx: u32,
    /// Cells per K/V plane on the card (`ctx`, or the ring of a tiered cache).
    pub hot: u32,
    /// Resident sequences (TODO MA2): conversations kept on the card side by side; 1 = one, the
    /// others wait in host memory.
    pub seqs: usize,
    /// Q8_0 K/V cells (the serving format at 131072) instead of F16.
    pub kv_q8: bool,
    /// MTP drafts per round (0 = no speculation) and the margin gate of the second draft.
    pub depth: spec::Depth,
    /// Try the XTX solo profile at load time, after mandatory allocations.
    pub(crate) auto_solo: bool,
    /// Suffix drafts (TODO C3 / C4); `None` = off.
    pub suffix: Option<spec::suffix::SuffixPolicy>,
    /// Static draft-head shortlist size (0 = full head) on top of a ring of 8,192 recent tokens.
    pub shortlist: usize,
    /// Free the card after this long without a request (`None` = keep the model loaded).
    pub idle: Option<Duration>,
    /// Load the model when the thread starts instead of with the first request (TODO TT5): that
    /// request then does not wait for the load. A load the card refuses is reported and tried again
    /// by the first request.
    pub preload: bool,
    /// Bytes that must stay free in each heap on top of the weights when loading.
    pub reserve: u64,
    /// Number of parked conversations and their shared byte budget.
    pub park: usize,
    pub park_budget: u64,
    /// All host KV and checkpoint buffers, including spares and temporary overlap.
    pub host_cache_budget: Option<u64>,
    /// Number of trunk blocks with routed experts in host memory.
    pub host_expert_layers: usize,
    pub placement: super::placement::Placement,
    /// Append one JSON line per generation round to this file (TODO B6); `None` = off.
    pub round_log: Option<std::path::PathBuf>,
    /// Parity tests only: the token IDs of every answer, which are its text.
    pub token_log: Option<std::path::PathBuf>,
    pub(crate) test_schedule: bool,
    /// Image input (TODO V7): the mmproj file; `None` = text only, nothing of vision is built.
    pub vision: Option<VisionOptions>,
    /// `<|im_start|>` and the token of the role `system` behind it: where a prompt's system part ends,
    /// a checkpoint is kept ([`super::marks::header_marks`], TODO DC9 / TT1); `None` = unknown.
    pub turn_start: Option<u32>,
    pub system_role: Option<u32>,
}

impl Options {
    pub(crate) fn describe_sequences(&self, out: &mut serde_json::Value) {
        use serde_json::json;
        out["seq_ctx"] = json!(self.ctx);
        out["total_ctx"] = json!(u64::from(self.ctx) * self.seqs as u64);
        out["max_decode_width"] = json!(self.seqs.min(2));
        out["experimental_seqs"] = json!(self.seqs > 2);
        if engine::decode::Decoder::xtx_code() {
            out["xtx_code"] = json!(true);
        }
        if engine::decode::Decoder::xtx_daily() {
            out["xtx_daily"] = json!(true);
        }
    }

    /// Automatic solo serving with all experts resident. A projector
    /// keeps its usual VRAM priority over wider text verification.
    pub(super) fn daily_layout(&self) -> bool {
        self.auto_solo
            && self.solo_candidate()
            && !self.disk_requested
            && self.shortlist == 40960
            && matches!(
                (self.ctx, self.hot),
                (65536, 65536) | (131072, 131072) | (262144, 106496)
            )
    }

    /// The depth and placement for the opt-in code profile. The live plan
    /// checks the actual GPU, KV allocation and expert budget separately.
    pub(super) fn code_layout(&self) -> bool {
        self.ctx == 1048576
            && self.hot == 16384
            && self.seqs == 1
            && self.kv_q8
            && self.placement.auto
            && self.vision.is_none()
            && !self.disk_requested
            && !self.side_enabled()
            && self.depth == spec::Depth::Margins3([0.5, 1.0, 2.0])
    }

    pub(crate) fn side_enabled(&self) -> bool {
        self.seqs == 1
            && self.kv_q8
            && self.vision.is_none()
            && std::env::var("AMD_H20_SIDE").as_deref() == Ok("1")
    }

    // Explicit W12 may also use a second seat. A manual
    // expert split is fixed even when the automatic planner is disabled.
    pub(super) fn allow_wide(&self) -> bool {
        matches!(self.seqs, 1 | 2)
            && self.kv_q8
            && self.host_expert_layers == 0
            && !self.placement.enabled()
            && self.depth.drafts() > 0
            && self.suffix.is_some()
    }

    pub(crate) fn solo_candidate(&self) -> bool {
        // The solo XTX profile (12-column verifier, three drafts) is slower than the two-draft
        // default on the Windows AMD driver; CRIMSON_W12=1 still requests it there.
        !cfg!(windows)
            && self.allow_wide()
            && self.seqs == 1
            && self.ctx <= 262144
            && !self.side_enabled()
            && self.depth == spec::Depth::SERVING
            && self.suffix.is_some_and(|s| s.marks.is_some())
    }

    pub(super) fn request_depth(&self, side: bool, wide: bool, stops: bool) -> spec::Depth {
        if side {
            spec::Depth::Off
        } else if wide && !stops {
            spec::Depth::XTX_SOLO
        } else {
            self.depth
        }
    }

    /// The measured serving configuration (TODO 6.6 / 7.7): 131072 cells in Q8_0, depth 2 with the
    /// margin gate 0.5 / 1, shortlist 40,960.
    pub fn serving() -> Options {
        Options {
            snapshot: None,
            disk_requested: false,
            disk: None,
            shutdown: Default::default(),
            chunk: Default::default(),
            batch: Default::default(),
            resources: Default::default(),
            worker_epoch: Default::default(),
            load_refused: Default::default(),
            ctx: 131072,
            hot: engine::attn::kv_hot(131072, true),
            seqs: 1,
            kv_q8: true,
            depth: spec::Depth::SERVING,
            auto_solo: false,
            suffix: None,
            shortlist: 40960,
            idle: None,
            preload: false,
            reserve: 1 << 30,
            park: spec::Config::PARK,
            park_budget: spec::Config::PARK_BUDGET,
            host_cache_budget: None,
            host_expert_layers: 0,
            placement: Default::default(),
            round_log: None,
            token_log: None,
            test_schedule: false,
            vision: None,
            turn_start: None,
            system_role: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spec::Depth;

    #[test]
    fn auto_depth_requires_a_wide_window_and_keeps_stop_accounting() {
        let options = Options::serving();
        assert_eq!(options.request_depth(false, true, false), Depth::XTX_SOLO);
        assert_eq!(options.request_depth(false, true, true), Depth::SERVING);
        assert_eq!(options.request_depth(false, false, false), Depth::SERVING);
        assert_eq!(options.request_depth(true, true, false), Depth::Off);
    }

    #[test]
    fn daily_requires_the_automatic_resident_solver() {
        let options = || {
            let mut opt = Options::serving();
            opt.suffix = Some(spec::suffix::SuffixPolicy::auto([1, 2, 3, 4]));
            opt.auto_solo = true;
            opt
        };
        for (ctx, hot) in [(65536, 65536), (131072, 131072), (262144, 106496)] {
            let mut opt = options();
            opt.ctx = ctx;
            opt.hot = hot;
            assert!(opt.daily_layout());
            opt.vision = Some(crate::tower::VisionOptions {
                mmproj: "projector.gguf".into(),
                max_tokens: 1024,
                reserve: 256 << 20,
            });
            assert!(opt.daily_layout());
        }
        for change in [
            |o: &mut Options| o.ctx = 1048576,
            |o: &mut Options| o.hot = 61440,
            |o: &mut Options| o.seqs = 2,
            |o: &mut Options| o.kv_q8 = false,
            |o: &mut Options| o.auto_solo = false,
            |o: &mut Options| o.disk_requested = true,
            |o: &mut Options| o.host_expert_layers = 1,
            |o: &mut Options| o.placement.auto = true,
            |o: &mut Options| o.depth = Depth::XTX_SOLO,
            |o: &mut Options| o.suffix = None,
            |o: &mut Options| o.shortlist = 32768,
        ] {
            let mut opt = options();
            change(&mut opt);
            assert!(!opt.daily_layout());
        }
    }

    #[test]
    fn code_layout_requires_exact_depth_and_placement() {
        let options = || {
            let mut opt = Options::serving();
            opt.ctx = 1048576;
            opt.hot = 16384;
            opt.placement.auto = true;
            opt.depth = Depth::Margins3([0.5, 1.0, 2.0]);
            opt
        };
        assert!(options().code_layout());
        for change in [
            |o: &mut Options| o.ctx = 524288,
            |o: &mut Options| o.hot = 32768,
            |o: &mut Options| o.seqs = 2,
            |o: &mut Options| o.kv_q8 = false,
            |o: &mut Options| o.placement.auto = false,
            |o: &mut Options| o.disk_requested = true,
            |o: &mut Options| o.depth = Depth::SERVING,
            |o: &mut Options| o.depth = Depth::Fixed(3),
            |o: &mut Options| o.depth = Depth::Margins3([0.5, 1.0, 1.0]),
        ] {
            let mut opt = options();
            change(&mut opt);
            assert!(!opt.code_layout());
        }
    }

    #[test]
    fn wide_requires_unpinned_q8_speculation() {
        let mut opt = Options::serving();
        assert!(!opt.allow_wide());
        opt.suffix = Some(spec::suffix::SuffixPolicy::auto([1, 2, 3, 4]));
        for n in 1..=5 {
            opt.seqs = n;
            assert_eq!(opt.allow_wide(), n <= 2);
        }
        opt.seqs = 2;
        opt.host_expert_layers = 1;
        assert!(!opt.allow_wide());
        opt.host_expert_layers = 0;
        opt.placement.cap = Some(1024);
        assert!(!opt.allow_wide());
        opt.placement.cap = None;
        opt.kv_q8 = false;
        assert!(!opt.allow_wide());
        opt.kv_q8 = true;
        opt.depth = Depth::Off;
        assert!(!opt.allow_wide());
    }

    #[test]
    fn projector_allows_auto_solo_only_for_eligible_profiles() {
        let mut opt = Options::serving();
        opt.vision = Some(crate::tower::VisionOptions {
            mmproj: "projector.gguf".into(),
            max_tokens: 1024,
            reserve: 4000 << 20,
        });
        opt.suffix = Some(spec::suffix::SuffixPolicy::auto([1, 2, 3, 4]));
        assert_eq!(opt.solo_candidate(), !cfg!(windows));
        opt.seqs = 2;
        assert!(!opt.solo_candidate());
        opt.seqs = 1;
        opt.placement.cap = Some(1024);
        assert!(!opt.solo_candidate());
    }

    #[test]
    fn incompatible_profiles_keep_their_decoder() {
        let mut opt = Options::serving();
        assert!(!opt.solo_candidate());
        opt.suffix = Some(spec::suffix::SuffixPolicy::auto([1, 2, 3, 4]));
        assert_eq!(opt.solo_candidate(), !opt.side_enabled() && !cfg!(windows));
        opt.seqs = 2;
        assert!(!opt.solo_candidate());
        opt.seqs = 1;
        opt.kv_q8 = false;
        assert!(!opt.solo_candidate());
        opt.kv_q8 = true;
        opt.ctx = 524288;
        assert!(!opt.solo_candidate());
        opt.ctx = 131072;
        opt.host_expert_layers = 2;
        assert!(!opt.solo_candidate());
        opt.host_expert_layers = 0;
        opt.depth = Depth::Off;
        assert!(!opt.solo_candidate());
    }
}
