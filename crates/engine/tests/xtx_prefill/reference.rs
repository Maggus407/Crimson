//! Independent scalar f64 recurrence. Check across row and head boundaries
//! using the same normalized convolution outputs and prepared f32 gates.
//! The caller also checks every bit against the unfused GPU implementation.

fn value(data: &[u8], i: usize) -> f64 {
    f32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap()) as f64
}

pub(super) fn check(n: u32, refs: &[Vec<u8>; 3], gates: &[u8], initial: fn(usize) -> f32) {
    let [conv, out, final_state] = refs;
    let mut worst = 0.0f64;
    let mut compare = |got: f64, want: f64| {
        let err = (got - want).abs() / (1.0 + want.abs());
        assert!(err <= 2e-6, "scan n={n}: actual {got}, CPU {want}");
        worst = worst.max(err);
    };
    for head in 0..32 {
        for r in [0, 3, 4, 15, 16, 63, 64, 127] {
            let row = head * 128 + r;
            let mut s: [f64; 128] = std::array::from_fn(|i| initial(row * 128 + i) as f64);
            for t in 0..n as usize {
                let b = value(gates, t * 64 + head);
                let decay = value(gates, t * 64 + head + 32);
                let q = t * 8192 + (head % 16) * 128;
                let k = q + 2048;
                let v = value(conv, t * 8192 + 4096 + row);
                let mut pred = 0.0;
                for (i, x) in s.iter_mut().enumerate() {
                    *x *= decay;
                    pred += *x * value(conv, k + i);
                }
                let delta = (v - pred) * b;
                let mut y = 0.0;
                for (i, x) in s.iter_mut().enumerate() {
                    *x += delta * value(conv, k + i);
                    y += *x * value(conv, q + i);
                }
                compare(value(out, t * 4096 + row), y / 128.0f64.sqrt());
            }
            for (i, x) in s.into_iter().enumerate() {
                compare(value(final_state, row * 128 + i), x);
            }
        }
    }
    eprintln!("scan CPU n={n} max scaled error={worst:.3e}");
}
