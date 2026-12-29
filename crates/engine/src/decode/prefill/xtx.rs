//! Automatic V7 F16 prefill. Keep the prepared BA producer and reader together.
use super::*;

pub(super) fn enabled(gpu: &Gpu) -> bool {
    eligible(Some(&gpu.name), pf_max(), pf_batch())
}

// A plan without a device name must cover either device. Named plans and
// the live allocation only include staging when the kernels can use it.
pub(super) fn eligible(name: Option<&str>, chunk: u32, batch: u32) -> bool {
    chunk == 2048
        && chunk::v7_layout(name, batch)
        && prefill_format() == PrefillFormat::F16
        && matches!(
            std::env::var("PF_XTX_PREFILL").as_deref(),
            Err(std::env::VarError::NotPresent) | Ok("1")
        )
        && [
            "PF_EXACT",
            "PF_GDN_PREP",
            "PF_GDN_WG",
            "PF_HC_FUSE",
            "PF_HC_FUSE_ABL",
            "PF_SINGLE",
            "PF_EXP_GU",
            "PF_MOE_MV",
            "PF_LAYERS",
        ]
        .iter()
        .all(|key| std::env::var_os(key).is_none())
}

pub(super) struct Fused {
    pub(super) conv: Kernel,
    pub(super) norm: Kernel,
}

impl Fused {
    pub(super) fn new(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            conv: gpu.kernel(
                "pf_xtx_gdn_conv_gate",
                kernels::PF_XTX_GDN_CONV_GATE,
                32,
                &[4, 1],
            )?,
            norm: gpu.kernel(
                "pf_xtx_gdn_norm_pack",
                kernels::PF_XTX_GDN_NORM_PACK,
                32,
                &[],
            )?,
        })
    }

    pub(super) fn projection(&self, role: &str, n: u32) -> Option<gemm::Form> {
        if n != 2048 {
            return None;
        }
        let ahead = match role {
            "gemm_f16:qkvz" | "gemm_f16:ssm_out" => 2,
            "gemm_f16:ba" => 4,
            _ => return None,
        };
        Some(gemm::Form {
            wm: 1,
            xrows: false,
            ahead,
        })
    }
}

pub(super) fn upmix(gpu: &Gpu) -> Result<(Kernel, [u32; 4])> {
    Ok((
        gpu.kernel(
            "pf_xtx_hc_register",
            kernels::PF_XTX_HC_REGISTER,
            32,
            &[64, 1, 1, 2],
        )?,
        [2, 2, 1, 1],
    ))
}
pub(super) fn delta(gpu: &Gpu) -> Result<(Kernel, u32)> {
    if std::env::var("PF_C102_DELTA").as_deref() == Ok("1") {
        let k = gpu.kernel("pf_xtx_gdn_block", kernels::PF_XTX_GDN_BLOCK, 32, &[])?;
        eprintln!("engine: XTX blocked GDN enabled");
        return Ok((k, 8));
    }
    Ok((
        gpu.kernel(
            "pf_xtx_gdn_pair",
            kernels::PF_XTX_GDN_PAIR,
            32,
            &[256, 2, 3, 0],
        )?,
        4,
    ))
}

/// Charge the full extra tail to both planning and live allocation. Keep
/// the interval separate from every writer, including the batch output.
pub(super) fn directory(
    name: Option<&str>,
    ctx: u32,
    tiered: bool,
    chunk: u32,
    batch: u32,
) -> Option<u64> {
    (cfg!(feature = "kv-overlap")
        && tiered
        && matches!(ctx, 524288 | 1048576)
        && batch == 8192
        && eligible(name, chunk, batch)
        && std::env::var("CRIMSON_EK_DIRECTORY").as_deref() == Ok("1")
        && matches!(
            std::env::var("CRIMSON_EK").as_deref(),
            Ok("adaptive" | "move128" | "move64")
        ))
    .then_some(crate::decode::replica::DIRECTORY_BYTES)
}

impl Prefill {
    pub(in crate::decode) fn expert_directory(&self) -> Option<u64> {
        self.a.directory
    }

    pub(super) fn plan(ctx: u32, hot: u32, chunk: u32, batch: u32) -> (Addrs, PrefillPlan) {
        Self::plan_on(None, ctx, hot, chunk, batch)
    }
}

impl Decoder<'_> {
    /// Opt in as one unit. Server admission also checks the device, depth,
    /// batch, full history and overlay geometry before allocating anything.
    pub fn xtx_code() -> bool {
        cfg!(all(feature = "kv-overlap", not(feature = "kernel-tuning")))
            && std::env::var("CRIMSON_XTX_CODE").as_deref() == Ok("1")
    }

    /// The shorter XTX profiles keep the server's automatic draft policy.
    /// This flag cannot change host placement or the number of draft rows.
    pub fn xtx_daily() -> bool {
        cfg!(all(feature = "kv-overlap", not(feature = "kernel-tuning")))
            && std::env::var("CRIMSON_XTX_DAILY").as_deref() == Ok("1")
    }

    /// The extra decode pipelines require the same device and batch as the daily profile.
    pub(crate) fn daily_kernels(name: &str) -> bool {
        Self::xtx_daily() && Self::xtx_expert_budget_for(name, super::pf_max(), super::pf_batch())
    }

    /// Whether the admitted layout selects the V7 F16 kernels. The public
    /// field identifies the kernel family, independently of the card name.
    pub fn xtx_prefill_for(name: &str, chunk: u32, batch: u32) -> bool {
        eligible(Some(name), chunk, batch)
    }

    /// Only the single-card RX 7900 XTX profile was measured for this policy.
    pub fn xtx_expert_budget_for(name: &str, chunk: u32, batch: u32) -> bool {
        cfg!(feature = "kv-overlap")
            && batch == 8192
            && chunk::is_xtx(name)
            && Self::xtx_prefill_for(name, chunk, batch)
    }

    /// Use the same device test for planning, memory reports and actual allocation.
    pub fn prefill_batch_plan_on(
        name: Option<&str>,
        ctx: u32,
        hot: u32,
        chunk: u32,
        batch: u32,
    ) -> PrefillPlan {
        Prefill::plan_on(name, ctx, hot, chunk, batch).1
    }
}
