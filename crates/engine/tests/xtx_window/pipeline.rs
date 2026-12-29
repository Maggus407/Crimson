//! Verify the complete lazy-commit path, including every byte of the
//! scratch, output and guard regions. The parent test covers the f64 oracle.
use super::*;

#[repr(C)]
#[derive(Clone, Copy)]
struct Conv {
    step: u64,
    x: u64,
    w: u64,
    win: u64,
    qkv: u64,
    store: u64,
    eps: f32,
    cols: u32,
    stride: u32,
    pad: u32,
}
// SAFETY: six u64 addresses followed by four scalar words, no padding.
unsafe impl Args for Conv {}

#[repr(C)]
#[derive(Clone, Copy)]
struct Norm {
    o: u64,
    z: u64,
    gamma: u64,
    y: u64,
    eps: f32,
    zs: u32,
    qkv: u64,
    ba: u64,
    stq: u64,
    stb: u64,
}
// SAFETY: two runs of four u64 addresses separated by two scalar words.
unsafe impl Args for Norm {}

const P: usize = GUARD / 4;
// state, window, previous inputs, convolved QKV, commit QKV, commit
// gates, raw output, normalized output, projection, taps, gates, bias, norm
const SIZES: [usize; 13] = [
    SW,
    3 * 8192,
    4 * 8192,
    4 * 8192,
    4 * 8192,
    4 * 64,
    OW,
    OW,
    4 * 12288,
    4 * 8192 + 4,
    4 * 64,
    64,
    128,
];

fn template() -> ([usize; 13], Vec<f32>) {
    let mut at = [0; 13];
    let mut src = Vec::new();
    for (i, &n) in SIZES.iter().enumerate() {
        at[i] = src.len() + P;
        src.resize(at[i] + n + P, f32::from_bits(MARK));
        if matches!(i, 3 | 6 | 7) {
            continue;
        }
        let amplitude = match i {
            0 => 0.04,
            1 | 2 => 0.1,
            5 | 10 => 4.,
            8 | 9 => 0.3,
            _ => 1.,
        };
        let row = &mut src[at[i]..at[i] + n];
        row.copy_from_slice(&vec_in(3456 + at[i] as u32, n, amplitude));
        if i == 11 {
            for x in &mut row[32..] {
                *x = -x.abs() - 0.05;
            }
        }
    }
    (at, src)
}

#[test]
#[ignore = "requires local XTX"]
fn full_window_and_commit_store_are_bit_identical() {
    let g = Gpu::new().unwrap();
    assert!(g.name.contains("7900 XTX") && !g.integrated);
    let mut st = Staging::new(&g, 8 << 20).unwrap();
    let (at, input) = template();
    let bytes = 4 * input.len() as u64;
    let buf = |n| g.buffer(Heap::Device, n).unwrap();
    let (header, data, original) = (buf(16), buf(bytes), buf(bytes));
    put(&g, &mut st, &original, 0, &input);
    let ptr = |i: usize| data.addr + 4 * at[i] as u64;
    let kernel = |name, code| g.kernel(name, code, 32, &[]).unwrap();
    let shaders = [
        (
            kernel("gdn_conv_win", kernels::GDN_CONV_WIN),
            kernel("gdn_delta_win", kernels::GDN_DELTA_WIN),
            kernel("gdn_gnorm", kernels::GDN_GNORM),
            4,
        ),
        (
            kernel("xtx_gdn_conv_win", kernels::XTX_GDN_CONV_WIN),
            kernel("xtx_gdn_verify", kernels::XTX_GDN_VERIFY),
            kernel("xtx_gdn_norm", kernels::XTX_GDN_NORM),
            32,
        ),
    ];
    let mut expected = vec![0u8; bytes as usize];
    let mut actual = expected.clone();
    for cols in 0..=4u32 {
        for n in [0u32, 1, 2, 3, 4, 7] {
            put(&g, &mut st, &header, 0, &[0., 0., f32::from_bits(n), 0.]);
            for (i, (conv, delta, norm, grid)) in shaders.iter().enumerate() {
                g.once(|r| {
                    r.copy(&original, 0, &data, 0, bytes);
                    r.barrier();
                    r.dispatch(
                        conv,
                        [64, 1, 1],
                        &Conv {
                            step: header.addr,
                            x: ptr(8),
                            // Exercise the scalar load with a four-byte offset.
                            w: ptr(9) + if cols == 2 { 4 } else { 0 },
                            win: ptr(1),
                            qkv: ptr(3),
                            store: ptr(2),
                            eps: 1e-6,
                            cols,
                            stride: 12288,
                            pad: 0,
                        },
                    );
                    r.barrier();
                    r.dispatch(
                        delta,
                        [*grid, 32, 1],
                        &Window {
                            state: ptr(0),
                            step: header.addr,
                            qkv: ptr(3),
                            ba: ptr(10),
                            prev: ptr(4),
                            old_ba: ptr(5),
                            dt: ptr(11),
                            a: ptr(11) + 128,
                            out: ptr(6),
                            cols,
                            pad: 0,
                        },
                    );
                    if cols > 0 {
                        r.barrier();
                        let keep = n != 7;
                        r.dispatch(
                            norm,
                            [32, cols, 1],
                            &Norm {
                                o: ptr(6),
                                z: ptr(8) + 8192 * 4,
                                gamma: ptr(12),
                                y: ptr(7),
                                eps: 1e-6,
                                zs: 12288,
                                qkv: ptr(3),
                                ba: ptr(10),
                                stq: if keep { ptr(4) } else { 0 },
                                stb: if keep { ptr(5) } else { 0 },
                            },
                        );
                    }
                    r.barrier();
                })
                .unwrap();
                g.download(&data, 0, &mut actual).unwrap();
                if i == 0 {
                    for (field, &size) in SIZES.iter().enumerate() {
                        let valid = match field {
                            3 => cols as usize * 8192,
                            6 | 7 => cols as usize * 4096,
                            _ => size,
                        };
                        guards(
                            &actual[(at[field] - P) * 4..(at[field] + size + P) * 4],
                            valid * 4,
                        );
                        assert!(
                            actual[at[field] * 4..(at[field] + valid) * 4]
                                .chunks_exact(4)
                                .all(|v| f32::from_le_bytes(v.try_into().unwrap()).is_finite())
                        );
                    }
                    expected.copy_from_slice(&actual);
                } else if let Some(byte) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
                    panic!(
                        "columns={cols} accepted={n} first mismatch at word {}",
                        byte / 4
                    );
                }
            }
        }
    }
    for b in [header, data, original] {
        g.free(b);
    }
    st.destroy(&g);
    for (conv, delta, norm, _) in shaders {
        for k in [conv, delta, norm] {
            g.destroy_kernel(k);
        }
    }
    for heap in [Heap::Device, Heap::Bar, Heap::Host] {
        assert_eq!(g.held(heap).buffers, 0);
    }
}
