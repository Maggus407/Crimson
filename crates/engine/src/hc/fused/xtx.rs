//! Register and workgroup limits of the optional XTX mixer pipelines.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Tile {
    Down,
    Up,
}

impl Tile {
    pub(super) fn select(
        shape: HcShape,
        part_a: bool,
        ty: GgmlType,
        pointers: u64,
    ) -> Option<Self> {
        // The aligned vec4 loads are only valid when every base is aligned.
        // Strides between columns (8192, 2048 and 264 f32s) preserve it.
        if shape.xp || !pointers.is_multiple_of(16) {
            return None;
        }
        match (part_a, ty) {
            (true, GgmlType::Q8_0) if shape.down_rpg == HcShape::DEFAULT.down_rpg => {
                Some(Self::Down)
            }
            (false, GgmlType::Q6_K) => Some(Self::Up),
            _ => None,
        }
    }

    fn columns(n: u32) -> u32 {
        if n == 4 { 2 } else { n }
    }

    pub(super) fn grid(self, rows: u32, cols: u32) -> [u32; 3] {
        match self {
            Self::Down => [rows.div_ceil(3), 1, cols / Self::columns(cols)],
            // Four output positions per workgroup, sixteen lanes per dot.
            Self::Up => [2048 / 4, 1, 1],
        }
    }

    pub(super) fn kernel(self, gpu: &Gpu, cols: u32) -> Result<Kernel> {
        match self {
            Self::Down => gpu.kernel(
                "xtx_hc_down_q8_0",
                kernels::XTX_HC_DOWN_Q8_0,
                32,
                &[32, Self::columns(cols), 3],
            ),
            Self::Up => gpu.kernel("xtx_hc_up_q6_k", kernels::XTX_HC_UP_Q6_K, 32, &[16, cols]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_aligned_native_shapes_use_the_daily_tiles() {
        use GgmlType::{Q5_K, Q6_K, Q8_0};
        let shape = HcShape::DEFAULT;
        let select = |down, ty| Tile::select(shape, down, ty, 0x1000);
        assert_eq!(select(true, Q8_0), Some(Tile::Down));
        assert_eq!(select(false, Q6_K), Some(Tile::Up));
        for (down, ty) in [(true, Q8_0), (false, Q6_K)] {
            for addr in [4, 8, 12] {
                assert_eq!(Tile::select(shape, down, ty, addr), None);
            }
            assert_eq!(
                Tile::select(HcShape { xp: true, ..shape }, down, ty, 0),
                None
            );
        }
        assert_eq!(select(false, Q8_0), None);
        assert_eq!(select(true, Q6_K), None);
        assert_eq!(select(true, Q5_K), None);
        assert_eq!(
            Tile::select(
                HcShape {
                    down_rpg: 5,
                    ..shape
                },
                true,
                Q8_0,
                0
            ),
            None
        );
    }

    #[test]
    fn tiles_cover_exactly_the_requested_columns() {
        for cols in 1..=4 {
            for rows in [256, 260] {
                let [x, y, z] = Tile::Down.grid(rows, cols);
                assert_eq!(y, 1);
                assert_eq!(z * Tile::columns(cols), cols);
                assert!((x - 1) * 3 < rows && x * 3 >= rows);
                assert_eq!(Tile::Up.grid(rows, cols), [512, 1, 1]);
            }
        }
        assert_eq!(Tile::Down.grid(260, 4), [87, 1, 2]);
    }
}
