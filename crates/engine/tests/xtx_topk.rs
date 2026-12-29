//! Model-free reference for the two XTX radix paths. Exercise with
//! PF_XTX_WIDE_SELECT=1 and with the standard selection in separate runs.
use engine::attn::{AttnKernels, TOP_BLOCKS};
use gpu::{Gpu, Heap, Staging};

const COLS: u32 = 4;
const FILL: u32 = 0xcaca_caca;
const WIDTH: usize = (TOP_BLOCKS + 4) as usize;

fn key(col: u32, i: u32) -> u32 {
    let v = i.wrapping_mul(0x9e37_79b9).rotate_left(11);
    match col {
        0 => 0,                   // real zeros must win over the merge padding
        1 => 0x4010_0000 + v % 3, // only the last digit can break a tie
        2 if i < 511 => 0x7f7f_ffff,
        2 => v % 31,                  // the cutoff is in the saturated low bin
        3 => 0x7000_0000 + v % 65537, // saturation on the high side
        _ => unreachable!(),
    }
}

fn expected(pos: u32) -> Vec<u32> {
    let mut out = vec![FILL; COLS as usize * WIDTH];
    for col in 0..COLS {
        let n = (pos + col + 1) / 4;
        let k = TOP_BLOCKS.min(n) as usize;
        let mut keys: Vec<_> = (0..n).map(|i| (u32::MAX - key(col, i), i)).collect();
        if k < keys.len() {
            keys.select_nth_unstable(k);
            keys.truncate(k);
        }
        keys.sort_unstable_by_key(|&(_, i)| i);
        let row = &mut out[col as usize * WIDTH..];
        for (j, (_, idx)) in keys.into_iter().enumerate() {
            row[j] = idx;
        }
        row[TOP_BLOCKS as usize] = k as u32;
    }
    out
}

#[test]
#[ignore = "requires local XTX"]
fn exact_topk_preserves_ties_counts_and_padding() {
    let g = Gpu::new().unwrap();
    let ak = AttnKernels::with_xp(&g, false).unwrap();
    let mut st = Staging::new(&g, 4 << 20).unwrap();
    let step = g.buffer(Heap::Device, 256).unwrap();
    let score = g.buffer(Heap::Device, 8 << 20).unwrap();
    let out = g
        .buffer(Heap::Device, COLS as u64 * WIDTH as u64 * 4)
        .unwrap();
    for (pos, stride) in [
        (0, 2048),
        (2047, 2048),
        (2051, 2048),
        (8192, 8192),
        (63997, 16384),
        (131068, 32768),
        (0, 262144),
        (2046, 262144),
        (64000, 262144),
        (131068, 262144),
        (131071, 65536),
        (131072, 262144),
        (131072 + 2046, 65536),
        (261117, 65536),
        (262142, 131072),
        (393214, 262144),
        (524286, 262144),
        (499997, 131072),
        (655357, 196608),
        (999997, 262144),
        (1048572, 262144),
        (2097148, 524288),
    ] {
        let pos: u32 = pos;
        assert!((pos + COLS) / 4 <= stride);
        st.upload(&g, &step, 0, &pos.to_le_bytes()).unwrap();
        st.upload_with(&g, &score, 0, u64::from(COLS * stride) * 4, |off, bytes| {
            for (j, word) in bytes.chunks_exact_mut(4).enumerate() {
                let idx = (off / 4) as u32 + j as u32;
                word.copy_from_slice(&key(idx / stride, idx % stride).to_le_bytes());
            }
            Ok(())
        })
        .unwrap();
        st.flush(&g).unwrap();
        g.once(|r| {
            r.fill(&out, 0, out.size, FILL);
            r.barrier();
            ak.record_topk(
                r,
                step.addr,
                score.addr,
                out.addr,
                out.addr + u64::from(TOP_BLOCKS) * 4,
                stride,
                COLS,
            );
            r.barrier();
        })
        .unwrap();
        let mut raw = vec![0; out.size as usize];
        g.download(&out, 0, &mut raw).unwrap();
        for (i, (word, want)) in raw.chunks_exact(4).zip(expected(pos)).enumerate() {
            let got = u32::from_le_bytes(word.try_into().unwrap());
            assert_eq!(got, want, "position {pos} word {i}");
        }
    }
    st.destroy(&g);
    ak.destroy(&g);
    for b in [step, score, out] {
        g.free(b);
    }
    for h in [Heap::Device, Heap::Host, Heap::Bar] {
        assert_eq!(g.held(h).buffers, 0);
    }
}
