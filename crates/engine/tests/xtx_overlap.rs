//! Model-free exercise of the joined history path. In each iteration
//! queue zero produces the step and an independent selection. Queue one
//! copies fresh scores from host memory. The tail needs both the step and
//! the copied scores. Invalid reuse of either sequence changes the answer.
#![cfg(feature = "kv-overlap")]

use engine::attn::{AttnKernels, TOP_BLOCKS};
use gpu::{Args, Gpu, Heap, Staging, kernels};

#[repr(C)]
#[derive(Clone, Copy)]
struct History {
    src_k: u64,
    dst_k: u64,
    src_v: u64,
    dst_v: u64,
    items: u32,
    pad: u32,
}
unsafe impl Args for History {}

#[test]
#[ignore = "requires local XTX and PF_C102_STREAM=1"]
fn same_family_join_consumes_both_inputs() {
    const COLS: u32 = 64;
    const STRIDE: u32 = 32768;
    const WIDTH: usize = TOP_BLOCKS as usize + 4;
    const GUARD: u32 = 0xabab_abab;
    let g = Gpu::new().unwrap();
    assert!(g.has_copy_queue());
    let shader = g
        .kernel("pf_xtx_history", kernels::PF_XTX_HISTORY, 32, &[])
        .unwrap();
    let ak = AttnKernels::with_xp(&g, false).unwrap();
    let bytes = u64::from(COLS * STRIDE) * 4;
    let host = g.buffer(Heap::Host, bytes).unwrap();
    let dev = |size| g.buffer(Heap::Device, size).unwrap();
    let step = dev(256);
    let history = dev(bytes);
    let own = dev(bytes);
    let out = dev(2 * COLS as u64 * WIDTH as u64 * 4);
    let mut raw = vec![0; out.size as usize];
    let word = |b: &[u8], i: usize| u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
    for r in 0..24u32 {
        // Alternate between two visible lengths, both exactly in range.
        let pos = if r % 2 == 0 { 65536 } else { 131008 };
        let begin = 100 + 719 * (r % 18);
        let mut init = g.record(false).unwrap();
        init.fill(&out, 0, out.size, GUARD);
        init.fill(&host, 0, host.size, 0);
        init.fill(&history, 0, history.size, 0x7f7f_ffff);
        init.fill(&step, 0, 4, 0);
        init.barrier();
        for c in 0..COLS {
            let at = u64::from(c * STRIDE + begin + c) * 4;
            init.fill(&host, at, u64::from(TOP_BLOCKS - 1) * 4, 0x4000_0000);
            // The final slot goes to this block only when visible.
            init.fill(&host, u64::from(c * STRIDE + 20480) * 4, 4, 0x4040_0000);
        }
        init.barrier();
        g.run(&init.finish().unwrap()).unwrap();

        let mut compute = g.record(false).unwrap();
        compute.fill(&own, 0, own.size, 0x3f80_0000);
        compute.fill(&step, 0, 4, pos);
        compute.barrier();
        let k_bytes = u64::from(TOP_BLOCKS) * 4;
        ak.record_topk(
            &mut compute,
            step.addr,
            own.addr,
            out.addr,
            out.addr + k_bytes,
            STRIDE,
            COLS,
        );
        let compute = compute.finish().unwrap();
        let mut copy = g.record(false).unwrap();
        copy.barrier();
        if r & 2 == 0 {
            for off in [0, bytes / 2] {
                copy.copy(&host, off, &history, off, bytes / 2);
            }
        } else {
            copy.dispatch(
                &shader,
                [2, 2, 1],
                &History {
                    src_k: host.addr,
                    dst_k: history.addr,
                    src_v: host.addr + bytes / 2,
                    dst_v: history.addr + bytes / 2,
                    items: (bytes / 32) as u32,
                    pad: 0,
                },
            );
        }
        copy.barrier();
        let copy = copy.finish().unwrap();
        let mut tail = g.record(false).unwrap();
        tail.barrier();
        let second = out.addr + out.size / 2;
        ak.record_topk(
            &mut tail,
            step.addr,
            history.addr,
            second,
            second + k_bytes,
            STRIDE,
            COLS,
        );
        tail.barrier();
        let tail = tail.finish().unwrap();
        g.run_copy_join(&compute, &copy, &tail).unwrap();
        g.download(&out, 0, &mut raw).unwrap();
        for col in 0..COLS {
            let a = col as usize * WIDTH;
            let b = a + COLS as usize * WIDTH;
            for i in 0..TOP_BLOCKS as usize {
                assert_eq!(word(&raw, a + i), i as u32);
                let idx = match (r % 2, i) {
                    (0, 0) => 0,
                    (0, _) => begin + col + i as u32 - 1,
                    (_, 511) => 20480,
                    _ => begin + col + i as u32,
                };
                assert_eq!(word(&raw, b + i), idx, "trial {r} col {col} i {i}");
            }
            for at in [a, b] {
                assert_eq!(word(&raw, at + 512), TOP_BLOCKS);
                for i in 513..WIDTH {
                    assert_eq!(word(&raw, at + i), GUARD);
                }
            }
        }
    }
    g.destroy_kernel(shader);
    ak.destroy(&g);
    for b in [step, host, history, own, out] {
        g.free(b);
    }
    for h in [Heap::Device, Heap::Host, Heap::Bar] {
        assert_eq!(g.held(h).buffers, 0);
    }
}

/// Keep the pitches and offsets of the two planes independent. Read back
/// every byte, including both guards, the hole and the last partial stripe.
#[test]
#[ignore = "requires local XTX and PF_C102_STREAM=1"]
fn vector_history_keeps_both_tails_and_guards() {
    const SIZE: usize = 12 << 20;
    const GUARD: u8 = 0xed;
    let g = Gpu::new().unwrap();
    assert!(g.has_copy_queue());
    let shader = g
        .kernel("pf_xtx_history", kernels::PF_XTX_HISTORY, 32, &[])
        .unwrap();
    let host = g.buffer(Heap::Host, SIZE as u64).unwrap();
    let dst = g.buffer(Heap::Device, SIZE as u64).unwrap();
    let own = g.buffer(Heap::Device, 256).unwrap();
    let src: Vec<_> = (0..SIZE as u32)
        .map(|n| ((n ^ (n >> 5)).wrapping_mul(0x9e3779b9) >> 24) as u8)
        .collect();
    let mut st = Staging::new(&g, 1 << 20).unwrap();
    g.upload(&mut st, &host, 0, &src).unwrap();
    st.destroy(&g);
    let mut got = vec![GUARD; SIZE];
    let mut expected = got.clone();
    for items in [
        1,
        34,
        63,
        64,
        65,
        448,
        511,
        512,
        513,
        1023,
        1024,
        1025,
        8192 * 34,
        8193 * 34,
    ] {
        let n = items as usize * 16;
        let (sk, sv) = (32, (6 << 20) + 544);
        let (dk, dv) = (544 * 3, (7 << 20) + 256);
        expected.fill(GUARD);
        expected[dk..dk + n].copy_from_slice(&src[sk..sk + n]);
        expected[dv..dv + n].copy_from_slice(&src[sv..sv + n]);
        g.once(|r| {
            r.fill(&dst, 0, dst.size, 0xeded_eded);
            r.barrier();
        })
        .unwrap();
        let mut compute = g.record(false).unwrap();
        compute.fill(&own, 0, own.size, items);
        let mut copy = g.record(false).unwrap();
        copy.barrier();
        copy.dispatch(
            &shader,
            [2, 2, 1],
            &History {
                src_k: host.addr + sk as u64,
                dst_k: dst.addr + dk as u64,
                src_v: host.addr + sv as u64,
                dst_v: dst.addr + dv as u64,
                items,
                pad: 0,
            },
        );
        copy.barrier();
        let mut tail = g.record(false).unwrap();
        tail.barrier();
        g.run_copy_join(
            &compute.finish().unwrap(),
            &copy.finish().unwrap(),
            &tail.finish().unwrap(),
        )
        .unwrap();
        g.download(&dst, 0, &mut got).unwrap();
        if let Some(at) = got.iter().zip(&expected).position(|(a, b)| a != b) {
            panic!(
                "items {items} byte {at} got {} expected {}",
                got[at], expected[at]
            );
        }
    }
    g.destroy_kernel(shader);
    for b in [host, dst, own] {
        g.free(b);
    }
    for h in [Heap::Device, Heap::Host, Heap::Bar] {
        assert_eq!(g.held(h).buffers, 0);
    }
}
