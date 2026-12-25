//! Flux between neighbouring cells of a sheet whose property changes from cell to cell.
//!
//! Heat through a wall of graded insulation, water through soil of uneven permeability, internal friction in a plate
//! that thins towards its rim: what passes between two cells is their difference times the mean of the two cells'
//! property, so that nothing is lost or made between them, and the loss is a sum of squares, one for each pair.
//!
//! The matrix of the even sheet and the list of cell values give both, entry by entry through the matrix's index lists
//! (`Csr::mass_flux_correction`, `Csr::mass_flux_quadratic`). Here the weights are multiplied out once and the pairs
//! that lie the same number of places apart run as one loop. Same sums in another order, so other last bits.

use super::Csr;
use std::collections::BTreeMap;

/// Neighbouring pairs `first + t`, `first + t + apart`, each with its weight.
#[derive(Clone, Debug)]
struct Pairs {
    first: usize,
    apart: usize,
    weights: Vec<f64>,
}

#[derive(Clone, Debug)]
pub(crate) struct UnevenFlux {
    /// What the unevenness adds to a row of the even sheet's matrix, over that row's own value.
    extra: Csr,
    pairs: Vec<Pairs>,
    /// Cells that also exchange with a fixed surrounding, and their weight.
    outside: Vec<(usize, f64)>,
}

impl UnevenFlux {
    /// For the even sheet's `matrix` (positive on its diagonal, negative between neighbours) and the cells' values.
    /// None when the matrix is not symmetric or a value is not positive.
    pub(crate) fn new(matrix: &Csr, value: &[f64]) -> Option<UnevenFlux> {
        if value.len() != matrix.n || value.iter().any(|v| !(*v > 0.0 && v.is_finite())) { return None; }
        let row = |i: usize| (matrix.ptr[i]..matrix.ptr[i + 1]).map(|p| (matrix.col[p], matrix.val[p]));
        let mut extra = vec![BTreeMap::new(); matrix.n];
        let mut by_distance: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
        let mut outside = Vec::new();
        for i in 0..matrix.n {
            let mut sum = 0.0;
            for (j, weight) in row(i) {
                sum += weight;
                if j == i { continue; }
                if !row(j).any(|(back, w)| back == i && w == weight) { return None; }
                let change = 0.5 * weight * (value[j] - value[i]) / value[i];
                *extra[i].entry(j).or_insert(0.0) += change;
                *extra[i].entry(i).or_insert(0.0) -= change;
                if j > i { by_distance.entry(j - i).or_default().push((i, -weight * (0.5 * value[i] + 0.5 * value[j]))); }
            }
            if sum != 0.0 { outside.push((i, sum * value[i])); }
        }
        let mut pairs: Vec<Pairs> = Vec::new();
        for (apart, list) in by_distance {
            let start = pairs.len();
            for (i, weight) in list {
                match pairs[start..].last_mut() {
                    // A short gap costs less as pairs of no weight than as another loop.
                    Some(run) if i - (run.first + run.weights.len()) < 8 => {
                        run.weights.resize(i - run.first, 0.0);
                        run.weights.push(weight);
                    }
                    _ => pairs.push(Pairs { first: i, apart, weights: vec![weight] }),
                }
            }
        }
        Some(UnevenFlux { extra: Csr::from_rows(&extra), pairs, outside })
    }

    /// `out += s` times what the unevenness adds to the even sheet's flux out of each cell, over the cell's value.
    pub(crate) fn add_extra(&self, x: &[f64], s: f64, out: &mut [f64]) { self.extra.mul_add(x, s, out); }

    /// The sum over all pairs of weight times squared difference, and of the outside's weight times the square.
    pub(crate) fn loss(&self, x: &[f64]) -> f64 {
        let mut lanes = [0.0; 4];
        let mut rest = 0.0;
        for Pairs { first, apart, weights } in &self.pairs {
            let (a, b) = (&x[*first..][..weights.len()], &x[first + apart..][..weights.len()]);
            let ((fours, last), (a4, a1), (b4, b1)) = (weights.as_chunks::<4>(), a.as_chunks::<4>(), b.as_chunks::<4>());
            for ((w, a), b) in fours.iter().zip(a4).zip(b4) {
                for k in 0..4 {
                    let d = a[k] - b[k];
                    lanes[k] += w[k] * d * d;
                }
            }
            for ((w, a), b) in last.iter().zip(a1).zip(b1) { rest += w * (a - b) * (a - b); }
        }
        for &(i, weight) in &self.outside { rest += weight * x[i] * x[i]; }
        (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) + rest
    }
}

#[cfg(test)]
mod tests {
    use super::UnevenFlux;
    use crate::Csr;
    use std::collections::BTreeMap;

    /// Cells on a grid of `across` by `along`, joined to their neighbours; `cold` cells also touch the outside.
    fn wall(across: usize, along: usize, missing: &[usize], cold: &[usize]) -> Csr {
        let mut rows = vec![BTreeMap::new(); across * along];
        for i in 0..across * along {
            for j in [(i % across + 1 < across).then_some(i + 1), (i + across < across * along).then_some(i + across)].into_iter().flatten() {
                if missing.contains(&i) || missing.contains(&j) { continue; }
                for (a, b) in [(i, j), (j, i)] {
                    *rows[a].entry(b).or_insert(0.0) -= 1.0;
                    *rows[a].entry(a).or_insert(0.0) += 1.0;
                }
            }
            if cold.contains(&i) { *rows[i].entry(i).or_insert(0.0) += 1.0; }
        }
        Csr::from_rows(&rows)
    }

    #[test]
    fn a_graded_wall_passes_the_same_heat_through_every_layer() {
        // Conductivity 1, 3, 5, 7 across four layers: the means between them are 2, 4, 6. A flux of 12 needs drops of 6, 3 and 2,
        // and wastes 12 * 11 in all. Entered: the conductivities. Not entered: the drops' losses.
        let conductivity = [1.0, 3.0, 5.0, 7.0];
        let matrix = wall(4, 1, &[], &[]);
        let flux = UnevenFlux::new(&matrix, &conductivity).unwrap();
        let warmth = [11.0, 5.0, 2.0, 0.0];
        assert_eq!(flux.loss(&warmth), 12.0 * 11.0);
        let mut out = [0.0; 4];
        matrix.mul_add(&warmth, 1.0, &mut out);
        flux.add_extra(&warmth, 1.0, &mut out);
        for ((out, k), through) in out.iter().zip(conductivity).zip([12.0, 0.0, 0.0, -12.0]) { assert!((out * k - through).abs() < 1e-12, "{out} times {k}"); }
    }

    #[test]
    fn both_sums_are_the_entry_by_entry_ones() {
        let matrix = wall(9, 7, &[21, 22, 31, 40], &[0, 1, 2, 62]);
        let mut seed = 3_u64;
        let mut any = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 40) as f64 / (1_u64 << 24) as f64 };
        let value: Vec<f64> = (0..63).map(|_| 0.2 + any()).collect();
        let (w, wp): (Vec<f64>, Vec<f64>) = ((0..63).map(|_| any() - 0.5).collect(), (0..63).map(|_| any() - 0.5).collect());
        let x: Vec<f64> = w.iter().zip(&wp).map(|(a, b)| a - b).collect();
        let flux = UnevenFlux::new(&matrix, &value).unwrap();
        let mut extra = vec![0.0; 63];
        flux.add_extra(&x, 1.0, &mut extra);
        for (i, extra) in extra.iter().enumerate() {
            assert!((extra - matrix.mass_flux_correction(i, &w, &wp, &value) / value[i]).abs() < 1e-13, "cell {i}");
        }
        assert!((flux.loss(&x) / matrix.mass_flux_quadratic(&x, &value) - 1.0).abs() < 1e-13);
        // Everything equally warm: nothing flows, and only the cells that touch the outside lose anything.
        assert!((flux.loss(&[2.0; 63]) - 4.0 * [0, 1, 2, 62].iter().map(|&i| value[i]).sum::<f64>()).abs() < 1e-12);
    }

    #[test]
    fn a_wall_that_passes_heat_one_way_only_is_refused() {
        let mut rows = vec![BTreeMap::from([(0, 1.0), (1, -1.0)]), BTreeMap::from([(0, -0.5), (1, 0.5)])];
        assert!(UnevenFlux::new(&Csr::from_rows(&rows), &[1.0, 2.0]).is_none());
        rows[1] = BTreeMap::from([(0, -1.0), (1, 1.0)]);
        assert!(UnevenFlux::new(&Csr::from_rows(&rows), &[1.0, 2.0]).is_some());
        assert!(UnevenFlux::new(&Csr::from_rows(&rows), &[1.0, 0.0]).is_none());
    }
}
