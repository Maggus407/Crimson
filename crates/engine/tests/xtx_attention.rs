//! Model-free XTX checks for the two Q8 prefill address layouts. Compare every
//! partial, guard words and untouched padding with the original shader, then
//! check selected heads against a CPU implementation of the weighted sum.
//! Run ignored GPU tests serially. The 1M case uses about 1.1 GiB of VRAM.
use gpu::{Args, Buffer, Gpu, Heap, Staging, kernels};
#[path = "xtx_attention/reference.rs"]
mod reference;
use reference::{mix, packed, query};

const GROUPS: u32 = 17;
const GUARD: usize = 256;
const CAP: usize = 64 * 16 * GROUPS as usize * 258 * 4;

#[repr(C)]
#[derive(Clone, Copy)]
struct Pair {
    step: u64,
    selection: u64,
    q: u64,
    kc: u64,
    vc: u64,
    part: u64,
    scale: f32,
    cols: u32,
    unused: [u64; 6],
}
unsafe impl Args for Pair {}
#[repr(C)]
#[derive(Clone, Copy)]
struct Mapped {
    pair: Pair,
    pin: u32,
    layer: u32,
}
unsafe impl Args for Mapped {}
const _: () = assert!(size_of::<Pair>() == 104 && size_of::<Mapped>() == 112);

fn put(g: &Gpu, st: &mut Staging, b: &Buffer, word: impl Fn(usize) -> u32) {
    st.upload_with(g, b, 0, b.size, |at, region| {
        for (i, dst) in region.chunks_exact_mut(4).enumerate() {
            dst.copy_from_slice(&word(at as usize / 4 + i).to_le_bytes());
        }
        Ok(())
    })
    .unwrap();
    st.flush(g).unwrap();
}

fn run(pages: u32, old: &[u8], new: &[u8], regs: &[u8], cases: &[(u32, u32)]) {
    let g = Gpu::new().unwrap();
    assert!(g.name.contains("7900 XTX") && !g.integrated);
    let mut st = Staging::new(&g, 8 << 20).unwrap();
    let baseline = g.kernel("reference", old, 32, &[0, 0]).unwrap();
    let candidate = g.kernel("compact", new, 32, &[]).unwrap();
    let register = g.kernel("register", regs, 32, &[]).unwrap();
    let buf = |n| g.buffer(Heap::Device, n).unwrap();
    let cells = if pages == 0 { 131072 } else { pages * 2048 };
    let kc = buf(u64::from(cells) * 544);
    let vc = buf(kc.size);
    let q = buf(64 * 4096 * 4);
    let sel = buf(64 * 516 * 4);
    let step = buf(256);
    let out = buf((CAP + GUARD * 2) as u64);
    put(&g, &mut st, &kc, |i| packed(i, 71));
    put(&g, &mut st, &vc, |i| packed(i, 196));
    put(&g, &mut st, &q, |i| query(i).to_bits());
    let mut actual = vec![0u8; out.size as usize];
    let mut expected = actual.clone();
    for &(pos, cols) in cases {
        let d = (pos + cols).div_ceil(2048);
        let pin = if pages == 0 {
            0
        } else {
            d.min((pages - d) / 9) * 2048
        };
        assert!(pos + cols + 9 * pin <= cells);
        let args = Mapped {
            pair: Pair {
                step: step.addr,
                selection: sel.addr,
                q: q.addr,
                kc: kc.addr,
                vc: vc.addr,
                part: out.addr + GUARD as u64,
                scale: 1. / 16.,
                cols,
                unused: [0; 6],
            },
            pin,
            layer: mix(pos) % 10,
        };
        let mut ids = vec![u32::MAX; 64 * 516];
        for c in 0..cols {
            let nv = (pos + c + 1) / 4;
            let n = nv.min(512);
            let start = (516 * c) as usize;
            for k in 0..n {
                let lo = k * nv / n;
                let hi = (k + 1) * nv / n;
                ids[start + k as usize] = lo + mix(k * 321 + c * 9311 + pos) % (hi - lo);
            }
            ids[start + 512] = n;
        }
        put(&g, &mut st, &sel, |i| ids[i]);
        g.upload(&mut st, &step, 0, &pos.to_le_bytes()).unwrap();
        let grid = [GROUPS, cols * 2, 1];
        for (ix, kernel) in [&baseline, &candidate, &register].into_iter().enumerate() {
            let bytes = if ix == 0 { &mut expected } else { &mut actual };
            g.once(|r| {
                r.fill(&out, 0, out.size, 0xcdcdcdcd);
                r.barrier();
                if pages == 0 {
                    r.dispatch(kernel, grid, &args.pair);
                } else {
                    r.dispatch(kernel, grid, &args);
                }
                r.barrier();
            })
            .unwrap();
            g.download(&out, 0, bytes).unwrap();
            let end = GUARD + cols as usize * 16 * GROUPS as usize * 258 * 4;
            assert!(
                bytes[..GUARD]
                    .iter()
                    .chain(&bytes[end..])
                    .all(|x| *x == 0xcd)
            );
            if ix == 0 {
                continue;
            }
            let diff = actual
                .chunks_exact(4)
                .zip(expected.chunks_exact(4))
                .position(|(a, b)| a != b);
            assert_eq!(diff, None, "{pages} pages, pos {pos} cols {cols}");
            reference::check(&args, pos, &ids, &actual);
        }
    }
    for b in [kc, vc, q, sel, step, out] {
        g.free(b);
    }
    st.destroy(&g);
    for k in [baseline, candidate, register] {
        g.destroy_kernel(k);
    }
    for h in [Heap::Device, Heap::Bar, Heap::Host] {
        assert_eq!(g.held(h).buffers, 0);
    }
}

#[test]
#[ignore = "requires local XTX"]
fn compact_resident() {
    run(
        0,
        kernels::PF_ATTN_INDEPENDENT,
        kernels::PF_XTX_ATTN,
        kernels::REGS_PF_XTX_ATTN,
        &[
            (0, 1),
            (3, 2),
            (119, 13),
            (2047, 33),
            (2051, 63),
            (8192, 64),
            (57344, 64),
            (114688, 64),
            (131007, 64),
            (131071, 1),
        ],
    );
}

#[cfg(feature = "kv-sweep")]
#[test]
#[ignore = "requires local XTX and full sweep buffers"]
fn compact_sweep() {
    let shaders = (
        kernels::SWEEP_PF_ATTN_INDEPENDENT,
        kernels::SWEEP_PF_XTX_ATTN,
        kernels::SWEEP_REGS_PF_XTX_ATTN,
    );
    run(
        280,
        shaders.0,
        shaders.1,
        shaders.2,
        &[
            (57312, 64),
            (81908, 39),
            (196605, 51),
            (499712, 64),
            (499998, 1),
            (524224, 64),
            (573376, 64),
        ],
    );
    run(
        512,
        shaders.0,
        shaders.1,
        shaders.2,
        &[
            (104419, 63),
            (573427, 35),
            (655296, 64),
            (786369, 63),
            (917492, 29),
            (999936, 64),
            (1048512, 64),
            (1048575, 1),
        ],
    );
}
