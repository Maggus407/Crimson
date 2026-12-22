//! Same log partition for saved logits and the compact teacher-forced score.
pub fn log_partition(l: &[f32]) -> f64 {
    assert!(l.iter().all(|v| v.is_finite()), "non-finite logits");
    let m = l.iter().cloned().fold(f32::MIN, f32::max) as f64;
    l.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln() + m
}

#[test]
fn shifted_logits_preserve_target_loss() {
    for shift in [-1000., 0., 1000.] {
        let row = [shift, shift, shift];
        assert!((log_partition(&row) - shift as f64 - 3f64.ln()).abs() < 1e-10);
    }
}
