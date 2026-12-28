//! The sparse backend (FS-K7, FE B-W1-ACNET-09, plan §6.9): a complex
//! symmetric nodal matrix `Y = B + iC` factored as the real symmetric
//! matrix of twice its order, by `fs-sparse`'s `LDLᵀ`.
//!
//! With `x = u + iv` and `b = f + ig`, `Y x = b` is
//!
//! ```text
//! [ B   C ] [  u ]   [ f ]
//! [ C  -B ] [ -v ] = [ g ]
//! ```
//!
//! which is symmetric because `Y` is. Its real and imaginary unknowns are
//! interleaved: each entry of `Y` is a `2 x 2` block `[[b, c], [c, -b]]`.
//!
//! # Ordering
//!
//! The fill-reducing order is taken on the graph of `Y` itself, a quarter of
//! the embedding's entries, and each node is then expanded to its adjacent
//! pair. The pair stays in one supernode, so the fill of the embedding is
//! exactly the fill of eliminating `Y`: `4 (nnz(L_Y) - n) + 3 n`
//! ([`SparseFactorStats`]). Within a supernode the factor takes `1 x 1` and
//! `2 x 2` pivots under `fs-sparse`'s threshold test, and delays a column
//! that has no acceptable one; the counts are reported.
//!
//! # Singularity
//!
//! The embedding's eigenvalues come in `±` pairs, so its inertia is `(n, n)`
//! for every nonsingular `Y` and says nothing more. The test is the dense
//! backend's: a pivot that is exactly zero, or a 1-norm condition estimate
//! above [`crate::CONDITION_LIMIT`], is refused with its near-null nodes.
//!
//! # Refinement
//!
//! The threshold test lets one pivot grow the factor's entries a hundredfold,
//! so every solve takes one step of iterative refinement against `Y`.

use crate::rank::{CONDITION_LIMIT, ConditionMethod, SHIFTS, Singular, UNIT_ROUNDOFF, near_null};
use fs_la::eigen_complex::inverse_norm_1_with;
use fs_math::c64::C64;
use fs_sparse::Csr;
use fs_sparse::direct::{
    DirectLimits, DirectOrdering, LdltError, LdltFactor, LdltOptions, SymbolicLdlt,
};

/// Largest numeric payload of one sparse factorization, in bytes.
pub const SPARSE_FACTOR_BYTES_MAX: usize = 4 << 30;
/// Largest dense frontal matrix of one sparse factorization.
const FRONT_MAX: usize = 1 << 14;
/// Largest number of stored entries of the symbolic factor.
const SYMBOLIC_ENTRIES_MAX: usize = 1 << 28;

const LIMITS: DirectLimits = DirectLimits {
    max_symbolic_entries: SYMBOLIC_ENTRIES_MAX,
    max_analysis_work: usize::MAX,
    max_numeric_work: usize::MAX,
    max_front_dim: FRONT_MAX,
};

/// A square complex matrix in compressed sparse rows: columns ascending in
/// each row, every diagonal entry stored, and an entry's mirror stored
/// whenever the entry is.
#[derive(Debug, Clone, PartialEq)]
pub struct SparseMatrix {
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    values: Vec<C64>,
}

impl SparseMatrix {
    /// The sum of `entries` `(row, column, value)`, all below `n`, each
    /// off-diagonal one given with its mirror. Entries at one place are added
    /// in the order given, from zero, as the dense assembly adds them. A
    /// stored zero stays in the pattern.
    pub(crate) fn from_entries(n: usize, mut entries: Vec<(usize, usize, C64)>) -> Self {
        entries.extend((0..n).map(|i| (i, i, C64::ZERO)));
        entries.sort_by_key(|&(r, c, _)| (r, c));
        let mut row_ptr = vec![0; n + 1];
        let mut col_idx: Vec<usize> = Vec::new();
        let mut values: Vec<C64> = Vec::new();
        let mut at = None;
        for (r, c, v) in entries {
            if at != Some((r, c)) {
                at = Some((r, c));
                col_idx.push(c);
                values.push(C64::ZERO);
                row_ptr[r + 1] += 1;
            }
            if let Some(sum) = values.last_mut() {
                *sum = *sum + v;
            }
        }
        for r in 0..n {
            row_ptr[r + 1] += row_ptr[r];
        }
        Self {
            row_ptr,
            col_idx,
            values,
        }
    }

    /// The matrix's order.
    #[must_use]
    pub fn n(&self) -> usize {
        self.row_ptr.len() - 1
    }

    /// Stored entries, both triangles.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Row `r` as `(column, value)`, columns ascending.
    pub fn row(&self, r: usize) -> impl Iterator<Item = (usize, C64)> + '_ {
        let at = self.row_ptr[r]..self.row_ptr[r + 1];
        self.col_idx[at.clone()]
            .iter()
            .copied()
            .zip(self.values[at].iter().copied())
    }

    /// The entry at `(r, c)`; zero when none is stored.
    #[must_use]
    pub fn get(&self, r: usize, c: usize) -> C64 {
        let at = self.row_ptr[r]..self.row_ptr[r + 1];
        self.col_idx[at.clone()]
            .binary_search(&c)
            .map_or(C64::ZERO, |k| self.values[at.start + k])
    }

    /// The largest magnitude, the largest `|a_rc - a_cr|` and where it is
    /// (first in row order above the diagonal).
    pub(crate) fn asymmetry(&self) -> (f64, f64, (usize, usize)) {
        let scale = self.values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let (mut asym, mut worst) = (0.0_f64, (0, 0));
        for r in 0..self.n() {
            for (c, v) in self.row(r).filter(|&(c, _)| c > r) {
                let d = (v - self.get(c, r)).abs();
                if d > asym {
                    (asym, worst) = (d, (r, c));
                }
            }
        }
        (scale, asym, worst)
    }

    /// The largest column sum of magnitudes.
    fn norm_1(&self) -> f64 {
        let mut sums = vec![0.0_f64; self.n()];
        for (&c, v) in self.col_idx.iter().zip(&self.values) {
            sums[c] += v.abs();
        }
        sums.into_iter().fold(0.0_f64, f64::max)
    }

    /// The matrix with `shift` added to its diagonal.
    fn shifted(&self, shift: f64) -> Self {
        let mut out = self.clone();
        for r in 0..self.n() {
            for k in self.row_ptr[r]..self.row_ptr[r + 1] {
                if self.col_idx[k] == r {
                    out.values[k] = out.values[k] + C64::from_re(shift);
                }
            }
        }
        out
    }

    /// The real embedding with node `order[k]` at rows `2k` and `2k + 1`.
    fn embedded(&self, order: &[usize]) -> Csr {
        let n = self.n();
        let mut position = vec![0; n];
        for (k, &u) in order.iter().enumerate() {
            position[u] = k;
        }
        let entries = 4 * self.nnz();
        let mut row_ptr = Vec::with_capacity(2 * n + 1);
        let mut col_idx = Vec::with_capacity(entries);
        let mut values = Vec::with_capacity(entries);
        row_ptr.push(0);
        let mut blocks: Vec<(usize, C64)> = Vec::new();
        for &u in order {
            blocks.clear();
            blocks.extend(self.row(u).map(|(c, v)| (position[c], v)));
            blocks.sort_unstable_by_key(|&(k, _)| k);
            for imaginary in [false, true] {
                for &(k, v) in &blocks {
                    let (first, second) = if imaginary {
                        (v.im, -v.re)
                    } else {
                        (v.re, v.im)
                    };
                    col_idx.extend([2 * k, 2 * k + 1]);
                    values.extend([first, second]);
                }
                row_ptr.push(col_idx.len());
            }
        }
        Csr::from_parts(2 * n, 2 * n, row_ptr, col_idx, values)
    }
}

/// A nodal matrix as its backend takes it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum NodalMatrix {
    /// Row-major.
    Dense(Vec<C64>),
    Sparse(SparseMatrix),
}

/// What a sparse factorization did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseFactorStats {
    /// Order of the complex matrix; the factored embedding's is twice it.
    pub unknowns: usize,
    /// Stored entries of the complex matrix.
    pub nnz_matrix: usize,
    /// Entries of the triangular factor that eliminating the complex matrix
    /// in this order would fill, its unit diagonal included.
    pub nnz_l_complex: usize,
    /// Entries of the embedding's triangular factor before any delayed pivot,
    /// its unit diagonal included.
    pub nnz_l_symbolic: usize,
    /// The same as factored.
    pub nnz_l: usize,
    /// `1 x 1` pivots taken.
    pub pivots_1x1: usize,
    /// `2 x 2` pivots taken.
    pub pivots_2x2: usize,
    /// Columns passed to a parent front for want of an acceptable pivot,
    /// counted once per front.
    pub pivots_delayed: usize,
    /// Peak numeric payload in bytes.
    pub peak_factor_bytes: usize,
}

/// The factor of one [`SparseMatrix`].
#[derive(Debug, Clone)]
pub(crate) struct SparseFactor {
    order: Vec<usize>,
    ldlt: LdltFactor,
    pub(crate) stats: SparseFactorStats,
}

/// Why a sparse factorization gave no factor.
#[derive(Debug)]
pub(crate) enum SparseRefusal {
    Cancelled,
    Singular(Singular),
    /// The assembled sums overflowed.
    NonFinite,
    TooLarge {
        what: &'static str,
        count: usize,
        limit: usize,
    },
}

impl From<LdltError> for SparseRefusal {
    fn from(e: LdltError) -> Self {
        let large = |what, count, limit| Self::TooLarge { what, count, limit };
        match e {
            LdltError::Cancelled => Self::Cancelled,
            LdltError::SymbolicBudget { entries, cap } => {
                large("entries of the sparse factor", entries, cap)
            }
            LdltError::FrontBudget { dimension, cap } => large(
                "order of a dense front of the sparse factor",
                dimension,
                cap,
            ),
            LdltError::WorkLimit { required, cap, .. } => {
                large("work units of the sparse factorization", required, cap)
            }
            LdltError::FactorBudget {
                estimated_bytes,
                cap,
            } => large("bytes of the sparse factor", estimated_bytes, cap),
            // The embedding is square, its pattern symmetric and its options
            // constant, so only its values can be refused here.
            LdltError::NonFiniteEntry { .. }
            | LdltError::NotSquare { .. }
            | LdltError::StructurallyAsymmetric { .. }
            | LdltError::PatternMismatch
            | LdltError::InvalidOptions { .. }
            | LdltError::PivotBreakdown { .. } => Self::NonFinite,
        }
    }
}

/// The order and symbolic factor of one pattern.
struct Analysis {
    order: Vec<usize>,
    symbolic: SymbolicLdlt,
    nnz_l_complex: usize,
}

impl Analysis {
    fn new(a: &SparseMatrix, cancelled: &impl Fn() -> bool) -> Result<Self, LdltError> {
        let n = a.n();
        let graph = Csr::from_parts(
            n,
            n,
            a.row_ptr.clone(),
            a.col_idx.clone(),
            vec![1.0; a.nnz()],
        );
        let quotient =
            SymbolicLdlt::analyze_bounded(&graph, DirectOrdering::Amd, &LIMITS, cancelled)?;
        let order = quotient.permutation().to_vec();
        // The order is already chosen: `Natural` keeps it, up to an
        // equivalent postorder.
        let symbolic = SymbolicLdlt::analyze_bounded(
            &a.embedded(&order),
            DirectOrdering::Natural,
            &LIMITS,
            cancelled,
        )?;
        Ok(Self {
            order,
            symbolic,
            nnz_l_complex: quotient.nnz_l(),
        })
    }

    fn factor(
        &self,
        a: &SparseMatrix,
        max_bytes: usize,
        cancelled: &impl Fn() -> bool,
    ) -> Result<SparseFactor, LdltError> {
        let options = LdltOptions {
            // Only an exact zero stops the elimination; a small pivot is the
            // condition estimate's to judge, as on the dense backend.
            zero_pivot_rel: 1e-100,
            max_factor_bytes: Some(max_bytes),
            ..LdltOptions::default()
        };
        let ldlt =
            self.symbolic
                .factor_bounded(&a.embedded(&self.order), &options, &LIMITS, cancelled)?;
        let s = ldlt.stats();
        let stats = SparseFactorStats {
            unknowns: a.n(),
            nnz_matrix: a.nnz(),
            nnz_l_complex: self.nnz_l_complex,
            nnz_l_symbolic: self.symbolic.nnz_l(),
            nnz_l: s.nnz_l,
            pivots_1x1: s.pivots_1x1,
            pivots_2x2: s.pivots_2x2,
            pivots_delayed: s.pivots_delayed,
            peak_factor_bytes: s.peak_factor_bytes,
        };
        Ok(SparseFactor {
            order: self.order.clone(),
            ldlt,
            stats,
        })
    }
}

impl SparseFactor {
    /// Factor the complex symmetric `a`, of order 1 or more, or say why not.
    /// Symmetry is the caller's to check.
    pub(crate) fn new(
        a: &SparseMatrix,
        cancelled: &impl Fn() -> bool,
    ) -> Result<Self, SparseRefusal> {
        Self::within(a, SPARSE_FACTOR_BYTES_MAX, cancelled)
    }

    fn within(
        a: &SparseMatrix,
        max_bytes: usize,
        cancelled: &impl Fn() -> bool,
    ) -> Result<Self, SparseRefusal> {
        let n = a.n();
        let norm = a.norm_1();
        let analysis = Analysis::new(a, cancelled)?;
        match analysis.factor(a, max_bytes, cancelled) {
            Ok(factor) => {
                let inverse =
                    inverse_norm_1_with(n, |b, adjoint| factor.once_polled(b, adjoint, cancelled))?;
                let condition_estimate = norm * inverse;
                if condition_estimate <= CONDITION_LIMIT {
                    return Ok(factor);
                }
                Err(SparseRefusal::Singular(Singular::new(
                    condition_estimate,
                    ConditionMethod::HagerHigham1Norm,
                    near_null(n, |b| factor.once_polled(b, false, cancelled))?,
                )))
            }
            Err(LdltError::PivotBreakdown { .. }) => {
                let unit = if norm > 0.0 {
                    norm * UNIT_ROUNDOFF
                } else {
                    1.0
                };
                let mut mode = Vec::new();
                for shift in SHIFTS {
                    match analysis.factor(&a.shifted(unit * shift), max_bytes, cancelled) {
                        Ok(factor) => {
                            mode = near_null(n, |b| factor.once_polled(b, false, cancelled))?;
                            break;
                        }
                        Err(LdltError::PivotBreakdown { .. }) => {}
                        Err(e) => return Err(e.into()),
                    }
                }
                Err(SparseRefusal::Singular(Singular::new(
                    f64::INFINITY,
                    ConditionMethod::ExactZeroPivot,
                    mode,
                )))
            }
            Err(e) => Err(e.into()),
        }
    }

    /// `A x = b` from the factor alone, in place.
    fn once(&self, b: &mut [C64]) {
        let mut v = vec![0.0; 2 * b.len()];
        for (pair, &u) in v.as_chunks_mut::<2>().0.iter_mut().zip(&self.order) {
            *pair = [b[u].re, b[u].im];
        }
        self.ldlt.solve_in_place(&mut v);
        for (&[re, im], &u) in v.as_chunks::<2>().0.iter().zip(&self.order) {
            b[u] = C64::new(re, -im);
        }
    }

    /// [`Self::once`], or the solve with the adjoint: `Aᴴ = conj(A)` for a
    /// symmetric `A`, so its solve is the conjugate of one with `conj(b)`.
    fn once_polled(
        &self,
        b: &mut [C64],
        adjoint: bool,
        cancelled: &impl Fn() -> bool,
    ) -> Result<(), SparseRefusal> {
        if cancelled() {
            return Err(SparseRefusal::Cancelled);
        }
        let flip = |b: &mut [C64]| {
            if adjoint {
                for z in b {
                    *z = z.conj();
                }
            }
        };
        flip(b);
        self.once(b);
        flip(b);
        Ok(())
    }

    /// `a x = b` in place, with one step of iterative refinement. `a` is the
    /// matrix this factor was made from.
    pub(crate) fn solve(&self, a: &SparseMatrix, b: &mut [C64]) {
        let mut x = b.to_vec();
        self.once(&mut x);
        let mut correction: Vec<C64> = (0..a.n())
            .map(|r| a.row(r).fold(b[r], |acc, (c, v)| acc - v * x[c]))
            .collect();
        self.once(&mut correction);
        for ((out, x), d) in b.iter_mut().zip(x).zip(correction) {
            *out = x + d;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(re: f64, im: f64) -> C64 {
        C64::new(re, im)
    }

    /// A symmetric tridiagonal matrix of order `n`, diagonally dominant.
    fn chain(n: usize) -> SparseMatrix {
        let mut entries = Vec::new();
        for i in 0..n {
            entries.push((i, i, c(3.0, -4.0)));
            if i > 0 {
                entries.push((i, i - 1, c(-1.0, 1.5)));
                entries.push((i - 1, i, c(-1.0, 1.5)));
            }
        }
        SparseMatrix::from_entries(n, entries)
    }

    #[test]
    fn entries_at_one_place_are_summed_and_every_diagonal_is_stored() {
        let m = SparseMatrix::from_entries(
            3,
            vec![
                (2, 0, c(1.0, 0.0)),
                (0, 2, c(1.0, 0.0)),
                (2, 0, c(0.5, 2.0)),
                (0, 0, c(4.0, 1.0)),
            ],
        );
        assert_eq!((m.n(), m.nnz()), (3, 5));
        assert_eq!(m.get(2, 0), c(1.5, 2.0));
        assert_eq!(m.get(1, 1), C64::ZERO);
        assert_eq!(m.get(1, 0), C64::ZERO);
        assert_eq!(m.asymmetry().2, (0, 2));
        let row: Vec<usize> = m.row(0).map(|(c, _)| c).collect();
        assert_eq!(row, [0, 2]);
    }

    #[test]
    fn a_solve_recovers_a_known_vector_and_its_adjoint() {
        let a = chain(40);
        let x: Vec<C64> = (0..40).map(|i| c(f64::from(i) - 7.0, 0.25)).collect();
        let times = |conjugate: bool| -> Vec<C64> {
            (0..40)
                .map(|r| {
                    a.row(r).fold(C64::ZERO, |acc, (k, v)| {
                        acc + if conjugate { v.conj() } else { v } * x[k]
                    })
                })
                .collect()
        };
        let factor = SparseFactor::new(&a, &|| false).expect("a factor");
        let worst = |b: &[C64]| {
            b.iter()
                .zip(&x)
                .fold(0.0, |m, (&b, &x)| (b - x).abs().max(m))
        };
        let mut b = times(false);
        factor.solve(&a, &mut b);
        assert!(worst(&b) < 1e-13, "{}", worst(&b));
        let mut b = times(true);
        factor.once_polled(&mut b, true, &|| false).expect("solved");
        assert!(worst(&b) < 1e-12, "{}", worst(&b));
    }

    #[test]
    fn a_singular_matrix_a_byte_cap_and_a_cancellation_give_no_factor() {
        // Two nodes joined only to each other: their common mode is null.
        let y = c(2.0, -1.0);
        let floating =
            SparseMatrix::from_entries(2, vec![(0, 0, y), (0, 1, -y), (1, 0, -y), (1, 1, y)]);
        match SparseFactor::new(&floating, &|| false) {
            Err(SparseRefusal::Singular(s)) => {
                assert_eq!(s.mode.len(), 2);
                assert!((s.mode[0] - s.mode[1]).abs() < 1e-9, "{:?}", s.mode);
            }
            other => panic!("{other:?}"),
        }
        let a = chain(40);
        assert!(matches!(
            SparseFactor::within(&a, 1_000, &|| false),
            Err(SparseRefusal::TooLarge { limit: 1_000, .. })
        ));
        assert!(matches!(
            SparseFactor::new(&a, &|| true),
            Err(SparseRefusal::Cancelled)
        ));
    }
}
