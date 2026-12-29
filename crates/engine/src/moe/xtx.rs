//! Direct, device-resident IQ4_XS gate, up and SwiGLU for the daily profile.

use super::*;

const ROWS: u32 = 16;
const MATRIX_BYTES: u64 = 512 * 8 * 136;

#[repr(C)]
#[derive(Clone, Copy)]
struct GateArgs {
    gate: u64,
    up: u64,
    x: u64,
    h: u64,
    ids: u64,
}
unsafe impl Args for GateArgs {}

fn native(m: Mat) -> bool {
    m.ty == GgmlType::IQ4_XS && m.stride == MATRIX_BYTES && m.addr.is_multiple_of(8)
}

pub(super) fn pipeline(gpu: &Gpu) -> Result<Option<Kernel>> {
    if !crate::decode::Decoder::daily_kernels(&gpu.name) {
        return Ok(None);
    }
    let kernel = gpu.kernel("xtx_moe_gu", kernels::XTX_MOE_GU, 64, &[])?;
    eprintln!("engine: XTX resident IQ4_XS gate and up enabled");
    Ok(Some(kernel))
}

impl MoeKernels {
    pub(super) fn gate_up(
        &self,
        r: &mut Recorder<'_>,
        mv: &MatVec,
        w: &MoeW,
        s: &MoeScratch,
        x: u64,
        cols: u32,
    ) -> bool {
        let Some(kernel) = &self.gate_up else {
            return false;
        };
        // Leave single-token steps, profiled variants and every table or
        // host layout to the ordinary matvec dispatch, including MTP.
        if cols == 1
            || w.gu_host
            || !mv.rows_kernels
            || !mv.shapes.mvr
            || mv.shapes.dedup
            || mv.shapes.mvr_lut != 1
            || mv.shapes.mvr_rpg[0] != 32
            || !mv.expert_tables.is_empty()
            || !native(w.gate)
            || !native(w.up)
            || !x.is_multiple_of(16)
        {
            return false;
        }
        r.dispatch(
            kernel,
            [FF / ROWS, cols * N_USED, 1],
            &GateArgs {
                gate: w.gate.addr,
                up: w.up.addr,
                x,
                h: s.h,
                ids: s.ids,
            },
        );
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_the_native_aligned_pair_can_be_combined() {
        let m = Mat {
            ty: GgmlType::IQ4_XS,
            addr: 0x1008,
            stride: 557_056,
        };
        assert!(native(m));
        assert!(!native(Mat { addr: 0x1004, ..m }));
        assert!(!native(Mat {
            stride: 557_064,
            ..m
        }));
        assert!(!native(Mat {
            ty: GgmlType::Q5_K,
            ..m
        }));
        assert_eq!(FF % ROWS, 0);
        assert_eq!(std::mem::size_of::<GateArgs>(), 40);
    }
}
