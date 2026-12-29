//! Synthetic Q8 planes with exactly representable operands. GPU accumulation
//! can round differently from f64. The V pass also rounds weights to f16.
use super::*;

pub(super) fn mix(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}

pub(super) fn query(i: usize) -> f32 {
    ((mix(i as u32) % 33) as i32 - 16) as f32 / 8.0
}

pub(super) fn packed(i: usize, seed: u32) -> u32 {
    let v = mix(i as u32 + seed);
    if i % 68 < 4 {
        let scale = |x: u32| 0x2400 - (x % 4) * 1024;
        return scale(v) | (scale(v >> 2) << 16);
    }
    let bytes = v & 0x1f1f1f1f;
    // Sign extend four independent five-bit values.
    bytes | ((bytes & 0x10101010) * 14)
}

fn value(cell: u32, head: u32, d: usize, seed: u32) -> f64 {
    let start = (cell * 2 + head / 8) as usize * 68;
    let scales = packed(start + d / 64, seed);
    let scale = quant::f16_to_f32((scales >> (16 * ((d / 32) & 1))) as u16);
    let code = packed(start + 4 + d / 4, seed).to_le_bytes()[d % 4] as i8;
    f64::from(scale) * f64::from(code)
}

/// Reconstruct column zero independently. Check every chunk and every output
/// dimension of heads from both K/V planes against a double precision softmax.
pub(super) fn check(args: &Mapped, pos: u32, ids: &[u32], output: &[u8]) {
    let get = |i: usize| {
        let off = GUARD + 4 * i;
        f32::from_le_bytes(output[off..off + 4].try_into().unwrap()) as f64
    };
    let mut cells: Vec<u32> = ids[..ids[512] as usize]
        .iter()
        .flat_map(|&b| 4 * b..4 * b + 4)
        .chain((pos + 1) / 4 * 4..pos + 1)
        .collect();
    for c in &mut cells {
        if *c < args.pin {
            *c = (*c / 2048 * 10 + args.layer) * 2048 + *c % 2048;
        } else {
            *c += args.pin * 9;
        }
    }
    let mut worst = [0.0f64; 3];
    for h in [0u32, 7, 8, 15] {
        for chunk in 0..GROUPS as usize {
            let at = (h as usize * GROUPS as usize + chunk) * 258;
            let block =
                &cells[(chunk * 128).min(cells.len())..((chunk + 1) * 128).min(cells.len())];
            if block.is_empty() {
                assert_eq!(get(at), f64::NEG_INFINITY);
                assert_eq!(get(at + 1), 0.);
                continue;
            }
            let scores: Vec<_> = block
                .iter()
                .map(|&cell| {
                    (0..256)
                        .map(|d| {
                            let q = query(h as usize * 256 + d);
                            f64::from(q) * value(cell, h, d, 71)
                        })
                        .sum::<f64>()
                        / 16.0
                })
                .collect();
            let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            // Same metric as attn_sparse's CPU check. The separate comparison
            // against the old GPU product is bitwise, including padding.
            let error = (get(at) - peak).abs() / peak.abs().max(1.0);
            worst[0] = worst[0].max(error);
            assert!(error < 1e-5, "peak {pos} {h} {chunk} {error}");
            let weights: Vec<_> = scores.iter().map(|v| (v - peak).exp()).collect();
            let sum = weights.iter().sum::<f64>();
            worst[1] = worst[1].max((get(at + 1) - sum).abs() / sum);
            assert!((get(at + 1) - sum).abs() <= 2e-6 * sum);
            for d in 0..256 {
                let v = weights
                    .iter()
                    .zip(block)
                    .map(|(&w, &c)| w * value(c, h, d, 196))
                    .sum::<f64>()
                    / sum;
                let actual = get(at + 2 + d) / get(at + 1);
                worst[2] = worst[2].max((actual - v).abs());
                // f16 rounding of unnormalized weights before the V product.
                // All test values have magnitude <= 1/4.
                assert!(
                    (actual - v).abs() < 1.3e-4,
                    "{pos} head {h} chunk {chunk} dim {d}: {actual} vs {v}"
                );
            }
        }
    }
    println!(
        "CPU parity pos={pos} peak={:.3e} sum={:.3e} value={:.3e}",
        worst[0], worst[1], worst[2]
    );
}
