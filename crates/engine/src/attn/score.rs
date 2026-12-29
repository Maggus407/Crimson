use super::*;

impl AttnKernels {
    pub(super) fn xtx_score_grid(blocks: u32, scan: u32, iq: u64, pooled: u64) -> bool {
        // A 256K ring uses a 32K-block scan through 131,072 tokens.
        // Its score scratch keeps the stride of the full 64K-block plane.
        let full = matches!(blocks, 16_384 | 32_768 | 65_536 | 262_144) && scan == blocks;
        let partial = blocks == 65_536 && scan == 32_768;
        (full || partial) && iq.is_multiple_of(16) && pooled.is_multiple_of(8)
    }

    pub(super) fn xtx_score_kernels(
        gpu: &Gpu,
        xp: bool,
        xp_sparse: bool,
    ) -> Result<Option<[Kernel; 4]>> {
        if xp
            || xp_sparse
            || !(crate::decode::Decoder::xtx_code() || crate::decode::Decoder::xtx_daily())
            || !crate::decode::Decoder::xtx_expert_budget_for(
                &gpu.name,
                crate::decode::pf_max(),
                crate::decode::pf_batch(),
            )
        {
            return Ok(None);
        }
        let create = |cols| gpu.kernel("attn_score_win", kernels::XTX_SCORE_WIN, 32, &[cols]);
        let kernels = [create(1)?, create(2)?, create(3)?, create(4)?];
        eprintln!("engine: XTX four-lane decode scorer ready");
        Ok(Some(kernels))
    }

    /// Keep reference and tuning experiments independent of the opt-in.
    fn xtx_select(gpu: &Gpu, xp: bool, xp_sparse: bool) -> bool {
        !xp && !xp_sparse
            && !cfg!(feature = "kernel-tuning")
            && std::env::var("PF_XTX_WIDE_SELECT").as_deref() == Ok("1")
            && Self::xtx_profile(gpu)
    }

    fn xtx_profile(gpu: &Gpu) -> bool {
        crate::decode::Decoder::xtx_prefill_for(
            &gpu.name,
            crate::decode::pf_max(),
            crate::decode::pf_batch(),
        )
    }

    /// `pf_attn_score` with split or single-f16 queries and `kt` pairs of key tiles per workgroup.
    pub fn score_mm_kernel(gpu: &Gpu, split: bool, kt: u32) -> Result<Kernel> {
        if split
            && kt == 1
            && !cfg!(feature = "kernel-tuning")
            && std::env::var("PF_C102_SCORE").as_deref() == Ok("1")
            && Self::xtx_profile(gpu)
        {
            let k = gpu.kernel("pf_xtx_score", kernels::PF_XTX_SCORE, 32, &[])?;
            eprintln!("engine: XTX split indexer enabled");
            return Ok(k);
        }
        gpu.kernel(
            "pf_attn_score",
            kernels::PF_ATTN_SCORE,
            32,
            &[split as u32, kt],
        )
    }

    pub(super) fn selection_kernels(
        gpu: &Gpu,
        xp: bool,
        xp_sparse: bool,
    ) -> Result<(Kernel, Kernel, [Kernel; 2])> {
        let xtx = Self::xtx_select(gpu, xp, xp_sparse);
        let (topk, combine) = if xp {
            (
                gpu.kernel("xp_attn_topk", kernels::XP_ATTN_TOPK, 32, &[])?,
                gpu.kernel("xp_attn_combine", kernels::XP_ATTN_COMBINE, 32, &[])?,
            )
        } else {
            (
                if xtx {
                    eprintln!("engine: XTX exact radix selection enabled");
                    gpu.kernel("pf_xtx_topk", kernels::PF_XTX_TOPK, 32, &[])?
                } else {
                    gpu.kernel("attn_topk", kernels::ATTN_TOPK, 32, &[])?
                },
                gpu.kernel("attn_combine", kernels::ATTN_COMBINE, 32, &[])?,
            )
        };
        let sliced = if xtx {
            gpu.kernel("pf_xtx_topk_wide", kernels::PF_XTX_TOPK_WIDE, 32, &[])?
        } else {
            gpu.kernel("attn_topk_wide1", kernels::ATTN_TOPK_WIDE1, 32, &[])?
        };
        let merge = if xtx {
            const _: () = assert!(TOP_BLOCKS == 512);
            gpu.kernel("pf_xtx_topk_merge", kernels::PF_XTX_TOPK_MERGE, 32, &[])?
        } else {
            gpu.kernel("attn_topk_wide2", kernels::ATTN_TOPK_WIDE2, 32, &[])?
        };
        Ok((topk, combine, [sliced, merge]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn four_lane_layout_only_for_measured_aligned_score_windows() {
        let eligible = AttnKernels::xtx_score_grid;
        for (blocks, scan) in [
            (16384, 16384),
            (32768, 32768),
            (65536, 32768),
            (65536, 65536),
            (262144, 262144),
        ] {
            assert!(eligible(blocks, scan, 16, 8));
            assert!(eligible(blocks, scan, 2048, 8192));
            assert!(!eligible(blocks, scan, 16, 4));
            for i in [4, 8, 12] {
                assert!(!eligible(blocks, scan, i, 8));
            }
            for n in [0, scan - 1, scan + 1] {
                assert!(!eligible(blocks, n, 16, 8));
            }
        }
        for n in [8192, 131072, 262143, 262145] {
            assert!(!eligible(n, n, 16, 8));
        }
        for stride in [16384, 131072, 262144] {
            assert!(!eligible(stride, 32768, 16, 8));
        }
    }
}
