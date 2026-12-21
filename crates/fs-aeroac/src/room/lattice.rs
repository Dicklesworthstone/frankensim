//! Unfolding between parallel planes. The original interval is cell
//! zero. Cells ±1 contain the two first reflections.

/// Number of encounters with the near and far walls for an image at
/// 2 n L + (-1)^flipped x. This is the pair index of the impulse solver.
pub fn wall_hits(n: i32, flipped: bool) -> [u32; 2] {
    [n.abs_diff(i32::from(flipped)), n.unsigned_abs()]
}

/// The same multiplicities when enumerating cells by reflection order.
pub fn cell_hits(cell: i32) -> [u32; 2] {
    let flipped = cell % 2 != 0;
    wall_hits(cell.div_euclid(2) + i32::from(flipped), flipped)
}

/// Image of a point measured from the near plane, in metres.
pub fn coordinate(cell: i32, length: f64, point: f64) -> f64 {
    f64::from(cell) * length + if cell % 2 == 0 { point } else { length - point }
}

#[test]
fn g1_unfolded_coordinate_and_wall_order() {
    for n in -8..=8 {
        for flipped in [false, true] {
            let cell = 2 * n - i32::from(flipped);
            let [left, right] = cell_hits(cell);
            assert_eq!(left + right, cell.unsigned_abs());
            assert_eq!(left > right, cell < 0 && flipped);
            assert_eq!(right > left, cell > 0 && flipped);
            let x = 2. * f64::from(n) * 3.5 + if flipped { -1.25 } else { 1.25 };
            assert_eq!(coordinate(cell, 3.5, 1.25), x);
        }
    }
}
