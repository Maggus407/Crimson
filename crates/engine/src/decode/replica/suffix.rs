//! Extra copies beyond the independently verified 472-slot masks.
//! Restrict the single frozen ranking to host layers before taking a
//! prefix. All the bitmaps below are constants. No per-request sort.
use super::{EXPERTS, SLOTS};

mod order;

const fn ranked<const H: usize>(skip: usize, n: usize) -> [[u64; 4]; H] {
    let mut bits = [[0u64; 4]; H];
    let (mut seen, mut i) = (0usize, 0usize);
    while seen < skip + n {
        let k = order::KEYS[i] as usize;
        i += 1;
        if k >= H * EXPERTS {
            continue;
        }
        if seen >= skip {
            let word = &mut bits[k / EXPERTS][k % EXPERTS / 64];
            let flag = 1u64 << (k % 64);
            assert!(*word & flag == 0);
            *word |= flag;
        }
        seen += 1;
    }
    bits
}

macro_rules! mask {
    ($h:literal, $n:literal) => {{
        const MASK: [[u64; 4]; $h] = ranked::<$h>(SLOTS, $n);
        Some(&MASK)
    }};
}

pub(super) fn suffix(host: usize, n: u64) -> Option<&'static [[u64; 4]]> {
    match (host, n) {
        (4, 183) => mask!(4, 183),
        (5, 183) => mask!(5, 183),
        (6, 183) => mask!(6, 183),
        (7, 183) => mask!(7, 183),
        (8, 183) => mask!(8, 183),
        (9, 183) => mask!(9, 183),
        (6, 255) => mask!(6, 255),
        (7, 255) => mask!(7, 255),
        (8, 255) => mask!(8, 255),
        (9, 255) => mask!(9, 255),
        (4, 287) => mask!(4, 287),
        (5, 287) => mask!(5, 287),
        (6, 287) => mask!(6, 287),
        (7, 287) => mask!(7, 287),
        (8, 287) => mask!(8, 287),
        (9, 287) => mask!(9, 287),
        (6, 464) => mask!(6, 464),
        (7, 464) => mask!(7, 464),
        (8, 464) => mask!(8, 464),
        (9, 464) => mask!(9, 464),
        (6, 568) => mask!(6, 568),
        (7, 568) => mask!(7, 568),
        (8, 568) => mask!(8, 568),
        (9, 568) => mask!(9, 568),
        (6, 664) => mask!(6, 664),
        (7, 664) => mask!(7, 664),
        (8, 664) => mask!(8, 664),
        (9, 664) => mask!(9, 664),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::super::selection;
    use super::*;

    fn check<const H: usize>() {
        assert_eq!(ranked::<H>(0, SLOTS), selection::masks(H).unwrap());
        let mut last = [[0u64; 4]; H];
        for n in [183u64, 255, 287, 464, 568, 664] {
            if H < 6 && !matches!(n, 183 | 287) {
                assert!(suffix(H, n).is_none());
                continue;
            }
            let row = suffix(H, n).unwrap();
            assert_eq!(row, ranked::<H>(SLOTS, n as usize));
            for (prev, next) in last.iter().flatten().zip(row.iter().flatten()) {
                assert_eq!(*prev & *next, *prev);
            }
            last.copy_from_slice(row);
        }
    }

    #[test]
    fn original_masks_precede_every_supplement() {
        let mut seen = [false; 9 * EXPERTS];
        for &k in order::KEYS {
            assert!(!std::mem::replace(&mut seen[k as usize], true));
        }
        check::<4>();
        check::<5>();
        check::<6>();
        check::<7>();
        check::<8>();
        check::<9>();
    }
}
