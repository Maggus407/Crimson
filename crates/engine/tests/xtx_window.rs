//! Cold, partial, fully accepted and commit-only GDN windows. Compare
//! all state entries and outputs to the original shader and a separate
//! f64 recurrence. Check untouched output columns and both guard regions.
#[path = "xtx_window/pipeline.rs"]
mod pipeline;
use gpu::kernels;
use gpu::{Args, Buffer, Gpu, Heap, Staging};
#[repr(C)]
#[derive(Clone, Copy)]
struct Window {
    state: u64,
    step: u64,
    qkv: u64,
    ba: u64,
    prev: u64,
    old_ba: u64,
    dt: u64,
    a: u64,
    out: u64,
    cols: u32,
    pad: u32,
}
// SAFETY: nine consecutive u64 addresses followed by two u32 fields, no padding.
unsafe impl Args for Window {}
fn mix(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}
const GUARD: usize = 256;
const MARK: u32 = 0x7fcdaaaa;
const SW: usize = 32 * 128 * 128;
const OW: usize = 4096 * 4;

fn put(g: &Gpu, st: &mut Staging, b: &Buffer, offset: u64, data: &[f32]) {
    st.upload_with(g, b, offset, 4 * data.len() as u64, |o, p| {
        for (i, d) in p.chunks_exact_mut(4).enumerate() {
            d.copy_from_slice(&data[o as usize / 4 + i].to_le_bytes());
        }
        Ok(())
    })
    .unwrap();
    st.flush(g).unwrap();
}
fn vec_in(key: u32, len: usize, amp: f32) -> Vec<f32> {
    (0..len)
        .map(|i| amp * (mix(i as u32 + key) as i32 as f32 / 2147483648.))
        .collect()
}
fn guards(v: &[u8], len: usize) {
    assert!(
        v[..GUARD]
            .chunks_exact(4)
            .chain(v[GUARD + len..].chunks_exact(4))
            .all(|v| v == MARK.to_le_bytes())
    );
}

fn rel_l2(actual: &[u8], expected: &[f64]) -> f64 {
    let (mut d, mut z) = (0., 0.);
    assert_eq!(actual.len(), 4 * expected.len());
    for (a, e) in actual.chunks_exact(4).zip(expected) {
        let av = f32::from_le_bytes(a.try_into().unwrap()) as f64;
        d += (av - e) * (av - e);
        z += e * e;
    }
    let ratio = (d / z.max(1e-30)).sqrt();
    assert!(ratio < 2e-6, "reference rel-L2 {ratio}");
    ratio
}
fn oracle(
    state: &[f32],
    qkv: &[f32],
    ba: &[f32],
    dt: &[f32],
    a: &[f32],
    n: u32,
    cols: u32,
) -> (Vec<f64>, Vec<f64>) {
    let mut scratch: Vec<f64> = state.iter().map(|&x| x as f64).collect();
    let mut out = vec![0.; cols as usize * 4096];
    let mut committed = scratch.clone();
    for (active, start, width) in [(false, 0, n.min(4)), (true, 4, cols)] {
        for j in 0..32 {
            for col in 0..width as usize {
                let t = col + start;
                let b = 1. / (1. + (-ba[t * 64 + j] as f64).exp());
                let x = ba[t * 64 + 32 + j] as f64 + dt[j] as f64;
                let d = ((if x > 20. { x } else { x.exp().ln_1p() }) * a[j] as f64).exp();
                let off = t * 8192 + (j % 16) * 128;
                let k = &qkv[off + 2048..off + 2048 + 128];
                let q = &qkv[off..off + 128];
                for r in 0..128 {
                    let p = j * 128 + r;
                    let v = qkv[t * 8192 + 4096 + p] as f64;
                    let row = &mut scratch[p * 128..(p + 1) * 128];
                    let mut dot = 0.;
                    for l in 0..128 {
                        row[l] *= d;
                        dot += row[l] * k[l] as f64;
                    }
                    let delta = (v - dot) * b;
                    let mut y = 0.;
                    for l in 0..128 {
                        row[l] += k[l] as f64 * delta;
                        y += row[l] * q[l] as f64;
                    }
                    if active {
                        out[4096 * col + p] = y / 128f64.sqrt();
                    }
                }
            }
        }
        if !active {
            committed.copy_from_slice(&scratch);
        }
    }
    (committed, out)
}
#[test]
#[ignore = "requires local XTX"]
fn commit_and_window_match_every_column() {
    let g = Gpu::new().unwrap();
    assert!(g.name.contains("7900 XTX") && !g.integrated);
    let mut st = Staging::new(&g, 8 << 20).unwrap();
    let buf = |n| g.buffer(Heap::Device, n).unwrap();
    let sg = GUARD as u64;
    let bs = SW as u64 * 4 + 2 * sg;
    let bo = OW as u64 * 4 + 2 * sg;
    let state = buf(bs);
    let template = buf(bs);
    let output = buf(bo);
    let step = buf(16);
    let qkv = buf(8192 * 8 * 4);
    let ba = buf(64 * 8 * 4);
    let bias = buf(64 * 4);
    let s = vec_in(2303, SW, 0.07);
    let mut q = vec_in(120351, 8192 * 8, 0.15);
    for (i, v) in q.iter_mut().enumerate() {
        if i % 8192 >= 4096 {
            *v *= 4.;
        }
    }
    let mut b = vec_in(511, 64 * 8, 6.);
    for i in 0..8 {
        b[64 * i + 40] = 25.;
        b[64 * i + 41] = -25.;
        b[64 * i + 3] = 0.;
    }
    let mut c = vec_in(411, 64, 1.);
    for val in &mut c[32..] {
        *val = -0.7 * val.abs() - 0.02;
    }
    put(&g, &mut st, &qkv, 0, &q);
    put(&g, &mut st, &ba, 0, &b);
    put(&g, &mut st, &bias, 0, &c);
    let mut temp = vec![f32::from_bits(MARK); bs as usize / 4];
    temp[GUARD / 4..GUARD / 4 + SW].copy_from_slice(&s);
    put(&g, &mut st, &template, 0, &temp);
    let ks = [
        (
            g.kernel("gdn_delta_win", kernels::GDN_DELTA_WIN, 32, &[])
                .unwrap(),
            4,
        ),
        (
            g.kernel("xtx_gdn_verify", kernels::XTX_GDN_VERIFY, 32, &[])
                .unwrap(),
            32,
        ),
    ];
    let mut worst = 0f64;
    for cols in 0..=4u32 {
        for n in [0u32, 1, 2, 3, 4, 7] {
            let tag = format!("{cols}c{n}");
            put(&g, &mut st, &step, 0, &[0., 0., f32::from_bits(n), 0.]);
            let args = Window {
                state: state.addr + sg,
                step: step.addr,
                qkv: qkv.addr + 8192 * 4 * 4,
                ba: ba.addr + 64 * 4 * 4,
                prev: qkv.addr,
                old_ba: ba.addr,
                dt: bias.addr,
                a: bias.addr + 128,
                out: output.addr + sg,
                cols,
                pad: 0,
            };
            let valid = cols as usize * 4096 * 4;
            let mut sa = vec![0u8; bs as usize];
            let mut sr = sa.clone();
            let mut oa = vec![0u8; bo as usize];
            let mut or = oa.clone();
            for (i, (k, grid)) in ks.iter().enumerate() {
                g.once(|r| {
                    r.copy(&template, 0, &state, 0, bs);
                    r.fill(&output, 0, bo, MARK);
                    r.barrier();
                    r.dispatch(k, [*grid, 32, 1], &args);
                    r.barrier();
                })
                .unwrap();
                g.download(&state, 0, &mut sa).unwrap();
                g.download(&output, 0, &mut oa).unwrap();
                guards(&sa, SW * 4);
                guards(&oa, valid);
                if i == 0 {
                    sr.copy_from_slice(&sa);
                    or.copy_from_slice(&oa);
                    let (es, eo) = oracle(&s, &q, &b, &c[..32], &c[32..], n, cols);
                    let rs = rel_l2(&sa[GUARD..GUARD + SW * 4], &es);
                    let ro = rel_l2(&oa[GUARD..GUARD + valid], &eo);
                    worst = worst.max(rs).max(ro);
                } else {
                    for (name, actual, reference) in [("state", &sa, &sr), ("out", &oa, &or)] {
                        if let Some(byte) = actual.iter().zip(reference).position(|(a, b)| a != b) {
                            panic!("window {tag} {name} mismatch at word {}", byte / 4);
                        }
                    }
                }
            }
        }
    }
    println!("30 windows, worst CPU relative L2 {worst:e}");
    for b in [state, template, output, step, qkv, ba, bias] {
        g.free(b);
    }
    st.destroy(&g);
    for (k, _) in ks {
        g.destroy_kernel(k);
    }
    for h in [Heap::Device, Heap::Bar, Heap::Host] {
        assert_eq!(g.held(h).buffers, 0);
    }
}
