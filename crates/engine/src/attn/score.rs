use super::*;

impl AttnKernels {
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
