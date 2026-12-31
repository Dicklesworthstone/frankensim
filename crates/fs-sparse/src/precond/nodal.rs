//! Smoothed aggregation for systems with several unknowns per node whose softest
//! motions are known, such as elasticity and its six rigid motions.
//!
//! [`super::SaAmg`] builds its coarse levels from the constant vector alone. A
//! coarse level of an elastic part must also be able to rotate: without the
//! rotations it is far too stiff in bending, and conjugate gradients need
//! thousands of iterations on a thin plate. Here whole nodes are aggregated and
//! every aggregate keeps all the given motions (Vanek, Mandel and Brezina,
//! Computing 56 (1996) 179-196).

use super::{Precond, add_scaled};
use crate::Csr;
use crate::direct::{DirectOrdering, LdltFactor, LdltOptions, SymbolicLdlt};
use crate::ops::{dot_sparse_nofma, spgemm, symmetrize, transpose};
use std::borrow::Cow;

/// At or below this size a level is factored instead of coarsened.
const DIRECT_UNKNOWNS: usize = 600;
/// Two nodes are coupled when the norm of their block exceeds this fraction of
/// the geometric mean of their diagonal blocks' norms. Halved on every level.
const STRENGTH: f64 = 0.08;
/// A motion that keeps less than this fraction of its size, once the motions
/// before it are taken out, adds nothing to an aggregate.
const DEPENDENT: f64 = 1e-8;

struct Level<'a> {
    a: Cow<'a, Csr>,
    /// Where the diagonal entry stands in each row.
    diagonal: Vec<usize>,
    prolong: Csr,
    restrict: Csr,
}

/// One symmetric V-cycle: a forward Gauss-Seidel sweep, the correction of the
/// next level, a backward sweep. It is symmetric positive definite whenever the
/// matrix is, so conjugate gradients may use it. It changes how many iterations
/// a solve needs and nothing about what the caller accepts as solved.
pub struct NodalAmg<'a> {
    levels: Vec<Level<'a>>,
    coarsest: LdltFactor,
    /// Unknowns on every level, the finest first.
    pub level_sizes: Vec<usize>,
}

impl<'a> NodalAmg<'a> {
    /// Build the levels for the symmetric positive definite matrix `a`.
    ///
    /// Node `i` owns the rows `nodes[i]..nodes[i + 1]`. `motions` holds, for
    /// every row, its value in each of the `M` motions that `a` resists least.
    /// `None` means that no such cycle exists for this matrix: a diagonal entry
    /// is not positive, the levels do not shrink, or the coarsest one is not
    /// positive definite. Every choice is made in index order, so the same input
    /// gives the same bits.
    ///
    /// # Errors
    /// What `checkpoint` returns. It is called several times on every level.
    ///
    /// # Panics
    /// `nodes` or `motions` does not describe the rows of a square `a`.
    pub fn new<const M: usize, E>(
        a: &'a Csr,
        nodes: &[usize],
        motions: &[[f64; M]],
        mut checkpoint: impl FnMut() -> Result<(), E>,
    ) -> Result<Option<NodalAmg<'a>>, E> {
        assert_eq!(a.nrows(), a.ncols(), "the matrix must be square");
        assert_eq!(motions.len(), a.nrows(), "one row of motions per unknown");
        assert!(
            nodes.first() == Some(&0)
                && nodes.last() == Some(&a.nrows())
                && nodes.is_sorted_by(|first, next| first < next),
            "the nodes must divide the rows"
        );
        let mut current = Cow::Borrowed(a);
        let mut nodes = nodes.to_vec();
        let mut motions = motions.to_vec();
        let mut strength = STRENGTH;
        let mut levels = Vec::new();
        let mut level_sizes = Vec::new();
        loop {
            checkpoint()?;
            let n = current.nrows();
            level_sizes.push(n);
            let Some(diagonal) = positive_diagonal(&current) else {
                return Ok(None);
            };
            if n <= DIRECT_UNKNOWNS {
                let coarsest = symmetrize(&current);
                let factor = SymbolicLdlt::analyze(&coarsest, DirectOrdering::Amd)
                    .and_then(|symbolic| symbolic.factor(&coarsest, &LdltOptions::default()));
                return Ok(factor
                    .ok()
                    .filter(|factor| factor.inertia().positive == n)
                    .map(|coarsest| NodalAmg {
                        levels,
                        coarsest,
                        level_sizes,
                    }));
            }
            let (aggregate, count) = aggregate(&current, &nodes, strength);
            let (tentative, coarse_nodes, coarse_motions) =
                tentative(&nodes, &aggregate, count, &motions);
            if tentative.ncols() * 10 >= n * 9 {
                return Ok(None);
            }
            checkpoint()?;
            let prolong = smoothed(&current, &diagonal, &tentative);
            checkpoint()?;
            let restrict = transpose(&prolong);
            let applied = spgemm(&current, &prolong);
            checkpoint()?;
            let coarse = spgemm(&restrict, &applied);
            levels.push(Level {
                a: std::mem::replace(&mut current, Cow::Owned(coarse)),
                diagonal,
                prolong,
                restrict,
            });
            nodes = coarse_nodes;
            motions = coarse_motions;
            strength *= 0.5;
        }
    }

    /// Entries of all levels' matrices over those of the finest.
    #[must_use]
    pub fn operator_complexity(&self) -> f64 {
        let count = |level: &Level<'_>| level.a.nnz() as f64;
        self.levels.first().map_or(1.0, |finest| {
            self.levels.iter().map(count).sum::<f64>() / count(finest)
        })
    }

    fn cycle(&self, depth: usize, r: &[f64], z: &mut [f64]) {
        let Some(level) = self.levels.get(depth) else {
            z.copy_from_slice(r);
            self.coarsest.solve_in_place(z);
            return;
        };
        let n = r.len();
        // Forward sweep from zero. What it leaves is minus the upper triangle
        // times z, so the sweep and its residual read the matrix once.
        z.fill(0.0);
        for i in 0..n {
            let (columns, values) = level.a.row(i);
            let at = level.diagonal[i];
            z[i] = (r[i] - dot_sparse_nofma(&values[..at], &columns[..at], z)) / values[at];
        }
        let mut left = vec![0.0; n];
        for (i, left) in left.iter_mut().enumerate() {
            let (columns, values) = level.a.row(i);
            let after = level.diagonal[i] + 1;
            *left = -dot_sparse_nofma(&values[after..], &columns[after..], z);
        }
        let mut coarse_r = vec![0.0; level.prolong.ncols()];
        level.restrict.spmv(&left, &mut coarse_r);
        let mut coarse_z = vec![0.0; coarse_r.len()];
        self.cycle(depth + 1, &coarse_r, &mut coarse_z);
        level.prolong.spmv(&coarse_z, &mut left);
        for (z, correction) in z.iter_mut().zip(&left) {
            *z += correction;
        }
        for i in (0..n).rev() {
            let (columns, values) = level.a.row(i);
            let (at, after) = (level.diagonal[i], level.diagonal[i] + 1);
            let others = dot_sparse_nofma(&values[..at], &columns[..at], z)
                + dot_sparse_nofma(&values[after..], &columns[after..], z);
            z[i] = (r[i] - others) / values[at];
        }
    }
}

impl Precond for NodalAmg<'_> {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        self.cycle(0, r, z);
    }
}

fn positive_diagonal(a: &Csr) -> Option<Vec<usize>> {
    (0..a.nrows())
        .map(|i| {
            let (columns, values) = a.row(i);
            let at = columns.binary_search(&i).ok()?;
            (values[at] > 0.0 && values[at].is_finite()).then_some(at)
        })
        .collect()
}

/// Strongly coupled nodes and the strength of each coupling, per node.
fn couplings(a: &Csr, nodes: &[usize], threshold: f64) -> Vec<Vec<(usize, f64)>> {
    let count = nodes.len() - 1;
    let mut node_of = vec![0; a.nrows()];
    for node in 0..count {
        node_of[nodes[node]..nodes[node + 1]].fill(node);
    }
    let mut sum = vec![0.0; count];
    let mut own = vec![0.0; count];
    let mut rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(count);
    for node in 0..count {
        let mut touched = Vec::new();
        for row in nodes[node]..nodes[node + 1] {
            let (columns, values) = a.row(row);
            for (&column, &value) in columns.iter().zip(values) {
                let other = node_of[column];
                if sum[other] == 0.0 {
                    touched.push(other);
                }
                sum[other] += value * value;
            }
        }
        touched.sort_unstable();
        touched.dedup();
        own[node] = f64::sqrt(sum[node]);
        rows.push(
            touched
                .iter()
                .map(|&other| (other, f64::sqrt(sum[other])))
                .collect(),
        );
        for other in touched {
            sum[other] = 0.0;
        }
    }
    for (node, row) in rows.iter_mut().enumerate() {
        for (other, strength) in row.iter_mut() {
            *strength /= f64::sqrt(own[node] * own[*other]);
        }
        row.retain(|&(other, strength)| other != node && strength > threshold);
    }
    rows
}

/// The aggregate of every node, and how many there are. A node whose neighbours
/// are all free founds one with them; the rest join the neighbour in such an
/// aggregate that holds them most strongly; what is left founds its own.
fn aggregate(a: &Csr, nodes: &[usize], threshold: f64) -> (Vec<usize>, usize) {
    const FREE: usize = usize::MAX;
    let near = couplings(a, nodes, threshold);
    let mut of = vec![FREE; near.len()];
    let mut count = 0;
    for (node, row) in near.iter().enumerate() {
        if of[node] == FREE && !row.is_empty() && row.iter().all(|&(other, _)| of[other] == FREE) {
            of[node] = count;
            for &(other, _) in row {
                of[other] = count;
            }
            count += 1;
        }
    }
    let founded = of.clone();
    for (node, row) in near.iter().enumerate() {
        if of[node] == FREE {
            let mut strongest = 0.0;
            for &(other, strength) in row {
                if founded[other] != FREE && strength > strongest {
                    strongest = strength;
                    of[node] = founded[other];
                }
            }
        }
    }
    for (node, row) in near.iter().enumerate() {
        if of[node] == FREE {
            of[node] = count;
            for &(other, _) in row {
                if of[other] == FREE {
                    of[other] = count;
                }
            }
            count += 1;
        }
    }
    (of, count)
}

/// The motions of every aggregate, made orthonormal: the prolongation before it
/// is smoothed, the coarse nodes, and the motions in the coarse unknowns.
fn tentative<const M: usize>(
    nodes: &[usize],
    aggregate: &[usize],
    count: usize,
    motions: &[[f64; M]],
) -> (Csr, Vec<usize>, Vec<[f64; M]>) {
    let mut rows_of = vec![Vec::new(); count];
    for (node, &aggregate) in aggregate.iter().enumerate() {
        rows_of[aggregate].extend(nodes[node]..nodes[node + 1]);
    }
    let mut entries: Vec<(usize, Vec<f64>)> = vec![(0, Vec::new()); motions.len()];
    let mut coarse_nodes = vec![0];
    let mut coarse_motions = Vec::new();
    for rows in &rows_of {
        let first = coarse_motions.len();
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(M);
        for motion in 0..M {
            let mut column: Vec<f64> = rows.iter().map(|&row| motions[row][motion]).collect();
            let size = norm(&column);
            let mut parts = [0.0; M];
            // Twice, so that rounding in the first pass does not leave the
            // rotations of a small aggregate far from orthogonal.
            for _ in 0..2 {
                for (unit, part) in basis.iter().zip(&mut parts) {
                    let shared: f64 = unit.iter().zip(&column).map(|(u, c)| u * c).sum();
                    *part += shared;
                    for (c, u) in column.iter_mut().zip(unit) {
                        *c -= shared * u;
                    }
                }
            }
            let rest = norm(&column);
            for (unit, part) in parts.iter().enumerate().take(basis.len()) {
                let coarse: &mut [f64; M] = &mut coarse_motions[first + unit];
                coarse[motion] = *part;
            }
            if rest > DEPENDENT * size {
                let mut coarse = [0.0; M];
                coarse[motion] = rest;
                coarse_motions.push(coarse);
                basis.push(column.iter().map(|c| c / rest).collect());
            }
        }
        for (k, &row) in rows.iter().enumerate() {
            entries[row] = (first, basis.iter().map(|unit| unit[k]).collect());
        }
        // An aggregate none of whose rows moves needs no coarse node.
        if coarse_motions.len() > first {
            coarse_nodes.push(coarse_motions.len());
        }
    }
    let mut row_ptr = vec![0];
    let (mut columns, mut values) = (Vec::new(), Vec::new());
    for (first, row) in entries {
        columns.extend(first..first + row.len());
        values.extend(row);
        row_ptr.push(columns.len());
    }
    let size = coarse_motions.len();
    let prolong = Csr::from_parts(motions.len(), size, row_ptr, columns, values);
    (prolong, coarse_nodes, coarse_motions)
}

fn norm(values: &[f64]) -> f64 {
    f64::sqrt(values.iter().map(|v| v * v).sum())
}

/// One damped Jacobi step on every column: `P - w D^-1 A P`, `w` 4/3 over the
/// largest eigenvalue of `D^-1 A`. The power iteration only estimates that
/// eigenvalue. A poor estimate makes a poorer coarse level; it cannot make the
/// cycle indefinite, whose sweeps are Gauss-Seidel.
fn smoothed(a: &Csr, diagonal: &[usize], tentative: &Csr) -> Csr {
    let n = a.nrows();
    let inverse: Vec<f64> = (0..n).map(|i| 1.0 / a.row(i).1[diagonal[i]]).collect();
    let mut x: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.3 * ((i * 59) % 97) as f64 / 97.0)
        .collect();
    let mut y = vec![0.0; n];
    let mut largest = 1.0;
    for _ in 0..15 {
        let size = norm(&x);
        for x in &mut x {
            *x /= size;
        }
        a.spmv(&x, &mut y);
        for ((x, y), inverse) in x.iter_mut().zip(&y).zip(&inverse) {
            *x = y * inverse;
        }
        largest = norm(&x);
    }
    let applied = spgemm(a, tentative);
    let (mut row_ptr, mut columns, mut values) = (vec![0], Vec::new(), Vec::new());
    for (i, inverse) in inverse.iter().enumerate() {
        let (row, entries) = applied.row(i);
        columns.extend_from_slice(row);
        values.extend(entries.iter().map(|value| value * inverse));
        row_ptr.push(columns.len());
    }
    let step = Csr::from_parts(n, tentative.ncols(), row_ptr, columns, values);
    add_scaled(tentative, &step, -(4.0 / 3.0) / (1.1 * largest))
}

#[cfg(test)]
mod tests {
    use super::NodalAmg;
    use crate::precond::{Precond, pcg};
    use crate::{Coo, Csr};
    use std::convert::Infallible;

    struct Diagonal(Vec<f64>);
    impl Precond for Diagonal {
        fn apply(&self, r: &[f64], z: &mut [f64]) {
            for ((z, r), d) in z.iter_mut().zip(r).zip(&self.0) {
                *z = r / d;
            }
        }
    }

    /// A bar of `size` cells held at x = 0, every node tied by unit springs to
    /// its neighbours along the edges and the face diagonals. The springs feel no
    /// rigid motion, translation or rotation, to first order.
    fn lattice(size: [usize; 3]) -> (Csr, Vec<usize>, Vec<[f64; 6]>) {
        let count = [size[0] + 1, size[1] + 1, size[2] + 1];
        let free =
            |p: [usize; 3]| (p[0] > 0).then(|| ((p[0] - 1) * count[1] + p[1]) * count[2] + p[2]);
        let unknowns = 3 * size[0] * count[1] * count[2];
        let mut coo = Coo::new(unknowns, unknowns);
        let mut motions = vec![[0.0; 6]; unknowns];
        for x in 0..count[0] {
            for y in 0..count[1] {
                for z in 0..count[2] {
                    let here = [x, y, z];
                    if let Some(node) = free(here) {
                        let [x, y, z] = here.map(|v| v as f64 / size[0] as f64);
                        motions[3 * node] = [1.0, 0.0, 0.0, 0.0, z, -y];
                        motions[3 * node + 1] = [0.0, 1.0, 0.0, -z, 0.0, x];
                        motions[3 * node + 2] = [0.0, 0.0, 1.0, y, -x, 0.0];
                    }
                    for step in [
                        [1_i32, 0, 0],
                        [0, 1, 0],
                        [0, 0, 1],
                        [1, 1, 0],
                        [1, -1, 0],
                        [1, 0, 1],
                        [1, 0, -1],
                        [0, 1, 1],
                        [0, 1, -1],
                    ] {
                        let there: Option<Vec<usize>> = (0..3)
                            .map(|k| {
                                here[k]
                                    .checked_add_signed(step[k] as isize)
                                    .filter(|&v| v < count[k])
                            })
                            .collect();
                        let Some(there) = there else { continue };
                        let ends = [free(here), free([there[0], there[1], there[2]])];
                        let square: i32 = step.iter().map(|s| s * s).sum();
                        for (i, a) in ends.iter().enumerate() {
                            for (j, b) in ends.iter().enumerate() {
                                let (Some(a), Some(b)) = (a, b) else { continue };
                                let sign = if i == j { 1.0 } else { -1.0 };
                                for k in 0..3 {
                                    for l in 0..3 {
                                        let value =
                                            f64::from(step[k] * step[l]) / f64::from(square);
                                        coo.push(3 * a + k, 3 * b + l, sign * value);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let nodes = (0..=unknowns / 3).map(|node| 3 * node).collect();
        (coo.assemble(), nodes, motions)
    }

    fn cycle<'a>(a: &'a Csr, nodes: &[usize], motions: &[[f64; 6]]) -> NodalAmg<'a> {
        NodalAmg::new(a, nodes, motions, || Ok::<_, Infallible>(()))
            .unwrap()
            .expect("a held lattice has a cycle")
    }

    #[test]
    fn g1_a_thin_plate_bends_in_few_iterations_on_two_meshes() {
        let mut counts = Vec::new();
        for size in [[24, 12, 1], [48, 24, 2]] {
            let (a, nodes, motions) = lattice(size);
            let n = a.nrows();
            let b: Vec<f64> = (0..n).map(|i| f64::from(u8::from(i % 3 == 2))).collect();
            let amg = cycle(&a, &nodes, &motions);
            assert!(amg.level_sizes.len() >= 2, "{:?}", amg.level_sizes);
            assert!(amg.operator_complexity() < 3.0);
            let mut quick = vec![0.0; n];
            let few = pcg(&a, &b, &mut quick, &amg, 1e-9, 4_000);
            let diagonal = Diagonal((0..n).map(|i| a.get(i, i)).collect());
            let mut slow = vec![0.0; n];
            let many = pcg(&a, &b, &mut slow, &diagonal, 1e-9, 20_000);
            assert!(few.converged && many.converged, "{few:?} {many:?}");
            assert!(few.iters * 6 < many.iters, "{few:?} {many:?}");
            let largest = slow.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            for (quick, slow) in quick.iter().zip(&slow) {
                assert!((quick - slow).abs() < 1e-5 * largest);
            }
            counts.push(few.iters);
        }
        assert!(counts[1] < 2 * counts[0], "{counts:?}");
    }

    #[test]
    fn g0_the_cycle_is_symmetric_and_positive() {
        let (a, nodes, motions) = lattice([20, 6, 2]);
        let amg = cycle(&a, &nodes, &motions);
        let n = a.nrows();
        let vector = |seed: usize| -> Vec<f64> {
            (0..n)
                .map(|i| ((i * seed + 13) % 101) as f64 / 101.0 - 0.5)
                .collect()
        };
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let (u, v) = (vector(37), vector(71));
        let (mut mu, mut mv) = (vec![0.0; n], vec![0.0; n]);
        amg.apply(&u, &mut mu);
        amg.apply(&v, &mut mv);
        let scale = f64::sqrt(dot(&u, &mu) * dot(&v, &mv));
        assert!(dot(&u, &mu) > 0.0 && dot(&v, &mv) > 0.0);
        assert!((dot(&mu, &v) - dot(&u, &mv)).abs() < 1e-12 * scale);
        let mut again = vec![0.0; n];
        cycle(&a, &nodes, &motions).apply(&u, &mut again);
        assert_eq!(mu, again, "the same input gives the same bits");
    }

    #[test]
    fn g4_a_stop_is_passed_on_and_an_indefinite_matrix_has_no_cycle() {
        let (a, nodes, motions) = lattice([20, 6, 2]);
        let mut left = 3;
        let stopped = NodalAmg::new(&a, &nodes, &motions, || {
            left -= 1;
            if left == 0 { Err("stop") } else { Ok(()) }
        });
        assert_eq!(stopped.err(), Some("stop"));
        let mut coo = Coo::new(2, 2);
        coo.push(0, 0, 1.0);
        coo.push(1, 1, -1.0);
        let indefinite = coo.assemble();
        let none = NodalAmg::new(&indefinite, &[0, 2], &[[1.0], [1.0]], || {
            Ok::<_, Infallible>(())
        });
        assert!(none.unwrap().is_none());
    }
}
