//! A symmetric positive definite system that is its own mirror image in two directions, solved as four small ones.
//!
//! A round lid, a rectangular floor on equal columns, a square room's cross-section: a grid that is its own mirror
//! image in x and in y carries four kinds of field, even or odd across each axis, and an operator with the same
//! symmetry never turns one kind into another. In a basis of such fields the matrix falls into four blocks of about a
//! quarter of its size. A block is kept as its inverse, so a solve is four products of a small full matrix and a vector:
//! more multiplications than substitution through a narrow band when the grid is large, but none that waits on the one before.
//!
//! The answer is the band solve's to rounding, in other last bits. A matrix without the symmetry is refused.

use super::{Band, Csr};
use crate::ordered_sums::CrossRows;
use std::collections::BTreeMap;

/// The signs of the four kinds at an unknown, its image in x, its image in y, and its image in both.
const SIGNS: [[f64; 4]; 4] = [[1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 1.0, -1.0], [1.0, 1.0, -1.0, -1.0], [1.0, -1.0, -1.0, 1.0]];
/// The largest departure from the mirror image that an entry may have, relative to the largest entry.
const TOLERANCE: f64 = 1e-9;

#[derive(Clone, Debug)]
pub(crate) struct MirrorSolve {
    unknowns: usize,
    /// Each unknown with its images in x, in y and in both; `unknowns` stands in for one that is there already.
    orbits: Vec<[u32; 4]>,
    /// The inverse of each kind's block over the orbits, zero where an orbit has no field of that kind.
    inverse: [CrossRows; 4],
    part: [Vec<f64>; 4],
    answer: [Vec<f64>; 4],
    /// The right-hand side and then the answer, with a zero behind them.
    field: Vec<f64>,
}

impl MirrorSolve {
    /// `images[0][u]` is where the mirror in x sends unknown `u` and with which sign, `images[1][u]` the mirror in y.
    /// None when the matrix is not its own image in both.
    pub(crate) fn new(matrix: &Csr, images: [&[(usize, f64)]; 2]) -> Option<MirrorSolve> {
        let n = matrix.n;
        let absent = u32::try_from(n).ok()?;
        if images.iter().any(|m| m.len() != n || m.iter().any(|&(to, sign)| to >= n || sign.abs() != 1.0)) { return None; }
        let largest = matrix.val.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let entry = |i: usize, j: usize| {
            let row = matrix.ptr[i]..matrix.ptr[i + 1];
            matrix.col[row.clone()].iter().position(|&c| c == j).map_or(0.0, |at| matrix.val[row.start + at])
        };
        for mirror in images {
            for i in 0..n {
                let (to, sign) = mirror[i];
                if mirror[to] != (i, sign) { return None; }
                for at in matrix.ptr[i]..matrix.ptr[i + 1] {
                    let (other, turn) = mirror[matrix.col[at]];
                    if (entry(to, other) - sign * turn * matrix.val[at]).abs() > TOLERANCE * largest { return None; }
                }
            }
        }
        // Where each unknown sits: its orbit and its place there.
        let mut seat = vec![(usize::MAX, 0); n];
        let mut orbits = Vec::new();
        // An orbit has no field of a kind that would have to equal its own negative.
        let mut kept: [Vec<bool>; 4] = Default::default();
        for u in 0..n {
            if seat[u].0 != usize::MAX { continue; }
            let ((x, sx), (y, sy)) = (images[0][u], images[1][u]);
            let (both, turn) = images[1][x];
            let members = [(u, 1.0), (x, sx), (y, sy), (both, sx * turn)];
            let mut orbit = [absent; 4];
            for (place, &(member, _)) in members.iter().enumerate() {
                if members[..place].iter().any(|m| m.0 == member) { continue; }
                orbit[place] = u32::try_from(member).ok()?;
                seat[member] = (orbits.len(), place);
            }
            for (kind, kept) in SIGNS.iter().zip(&mut kept) {
                kept.push((0..4).all(|i| (0..i).all(|j| members[i].0 != members[j].0 || kind[i] * members[i].1 == kind[j] * members[j].1)));
            }
            // A sign at an image is folded into the field below only where all its members are plain images.
            if members.iter().zip(orbit).any(|(m, o)| o != absent && m.1 < 0.0) { return None; }
            orbits.push(orbit);
        }
        let m = orbits.len();
        let mut inverse: [CrossRows; 4] = Default::default();
        for ((kind, kept), inverse) in SIGNS.iter().zip(&kept).zip(&mut inverse) {
            let mut block = vec![BTreeMap::new(); m];
            for i in 0..n {
                let (oi, pi) = seat[i];
                for at in matrix.ptr[i]..matrix.ptr[i + 1] {
                    let (oj, pj) = seat[matrix.col[at]];
                    if oj <= oi && kept[oi] && kept[oj] { *block[oi].entry(oj).or_insert(0.0) += kind[pi] * kind[pj] * matrix.val[at]; }
                }
            }
            for (o, row) in block.iter_mut().enumerate().filter(|(o, _)| !kept[*o]) { row.insert(o, 1.0); }
            let factor = Band::factor(&block).ok()?;
            let mut full = vec![0.0; m * m];
            for (o, row) in full.chunks_exact_mut(m).enumerate().filter(|(o, _)| kept[*o]) {
                row[o] = 1.0;
                factor.solve(row);
            }
            *inverse = CrossRows::new(m, m, &full);
        }
        let empty = || std::array::from_fn(|_| vec![0.0; m]);
        Some(MirrorSolve { unknowns: n, orbits, inverse, part: empty(), answer: empty(), field: vec![0.0; n + 1] })
    }

    /// The solution in place of the right-hand side.
    pub(crate) fn solve(&mut self, x: &mut [f64]) {
        assert_eq!(x.len(), self.unknowns, "a value per unknown");
        self.field[..self.unknowns].copy_from_slice(x);
        self.field[self.unknowns] = 0.0;
        let [even, odd_x, odd_y, odd_both] = &mut self.part;
        let parts = even.iter_mut().zip(odd_x).zip(odd_y).zip(odd_both);
        for (orbit, (((even, odd_x), odd_y), odd_both)) in self.orbits.iter().zip(parts) {
            let [a, b, c, d] = orbit.map(|i| self.field[i as usize]);
            let (up, up_odd, down, down_odd) = (a + b, a - b, c + d, c - d);
            *even = up + down;
            *odd_x = up_odd + down_odd;
            *odd_y = up - down;
            *odd_both = up_odd - down_odd;
        }
        for ((inverse, part), answer) in self.inverse.iter().zip(&self.part).zip(&mut self.answer) { inverse.products(part, answer); }
        let [even, odd_x, odd_y, odd_both] = &self.answer;
        let answers = even.iter().zip(odd_x).zip(odd_y).zip(odd_both);
        for (orbit, (((even, odd_x), odd_y), odd_both)) in self.orbits.iter().zip(answers) {
            let (up, up_odd, down, down_odd) = (even + odd_y, odd_x + odd_both, even - odd_y, odd_x - odd_both);
            let [a, b, c, d] = orbit.map(|i| i as usize);
            // Absent images write the spare cell; the first member is always there.
            self.field[b] = up - up_odd;
            self.field[c] = down + down_odd;
            self.field[d] = down - down_odd;
            self.field[a] = up + up_odd;
        }
        x.copy_from_slice(&self.field[..self.unknowns]);
    }
}

#[cfg(test)]
mod tests {
    use super::MirrorSolve;
    use crate::{Band, Csr};
    use std::collections::BTreeMap;

    /// A floor on elastic ground, `across` by `along` bays, with a stiffer patch at `patch` and, as last unknowns,
    /// three rigid motions (rise, tilt in x, tilt in y) of a slab tied to every bay.
    fn floor(across: i64, along: i64, patch: Option<(i64, i64)>) -> (Vec<BTreeMap<usize, f64>>, [Vec<(usize, f64)>; 2]) {
        let at = |i: i64, j: i64| (i.abs() <= across && j.abs() <= along).then(|| ((j + along) * (2 * across + 1) + i + across) as usize);
        let bays = ((2 * across + 1) * (2 * along + 1)) as usize;
        let mut rows = vec![BTreeMap::new(); bays + 3];
        let mut images: [Vec<(usize, f64)>; 2] = [vec![(0, 1.0); bays], vec![(0, 1.0); bays]];
        for j in -along..=along {
            for i in -across..=across {
                let u = at(i, j).unwrap();
                images[0][u] = (at(-i, j).unwrap(), 1.0);
                images[1][u] = (at(i, -j).unwrap(), 1.0);
                *rows[u].entry(u).or_insert(0.0) += 0.3 + if patch == Some((i, j)) { 2.0 } else { 0.0 };
                for v in [at(i + 1, j), at(i, j + 1)].into_iter().flatten() {
                    for (a, b, k) in [(u, u, 1.0), (v, v, 1.0), (u, v, -1.0), (v, u, -1.0)] { *rows[a].entry(b).or_insert(0.0) += k; }
                }
                let tie = [(u, 1.0), (bays, -1.0), (bays + 1, -0.2 * i as f64), (bays + 2, -0.2 * j as f64)];
                for (a, x) in tie { for (b, y) in tie { *rows[a].entry(b).or_insert(0.0) += 0.1 * x * y; } }
            }
        }
        // The slab also stands on ground of its own.
        for motion in 0..3 { *rows[bays + motion].entry(bays + motion).or_insert(0.0) += 0.5; }
        images[0].extend([(bays, 1.0), (bays + 1, -1.0), (bays + 2, 1.0)]);
        images[1].extend([(bays, 1.0), (bays + 1, 1.0), (bays + 2, -1.0)]);
        (rows, images)
    }

    #[test]
    fn a_floor_on_elastic_ground_sinks_as_the_whole_solve_says() {
        for (across, along) in [(4, 3), (1, 5), (0, 2)] {
            let (rows, images) = floor(across, along, None);
            let band = Band::factor(&rows).unwrap();
            let mut parts = MirrorSolve::new(&Csr::from_rows(&rows), [&images[0], &images[1]]).expect("a floor with two mirrors");
            for turn in 0..3 {
                // Loads without any symmetry of their own.
                let mut whole: Vec<f64> = (0..rows.len()).map(|u| ((7 * u + 3 * turn) % 11) as f64 - 4.0).collect();
                let mut quarter = whole.clone();
                band.solve(&mut whole);
                parts.solve(&mut quarter);
                let deepest = whole.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                for (a, b) in whole.iter().zip(&quarter) { assert!((a - b).abs() < 1e-11 * deepest, "{across}x{along}: {a} against {b}"); }
            }
        }
    }

    #[test]
    fn a_floor_with_one_stiff_bay_off_centre_is_refused() {
        let (rows, images) = floor(4, 3, Some((2, 1)));
        assert!(MirrorSolve::new(&Csr::from_rows(&rows), [&images[0], &images[1]]).is_none());
        let (rows, images) = floor(4, 3, Some((0, 0)));
        assert!(MirrorSolve::new(&Csr::from_rows(&rows), [&images[0], &images[1]]).is_some());
    }
}
