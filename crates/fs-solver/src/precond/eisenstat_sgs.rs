//! Zero-extra-memory Eisenstat Symmetric Gauss--Seidel (SGS / SSOR) preconditioner
//! and split-preconditioned Conjugate Gradient driver (`[S]` Solid, always available).
//!
//! Inspired by MuJoCo 4.1.0 (`1554e7d3d`, `effSolveSGS`) and Eisenstat (1981),
//! *"Efficient Implementation of a Class of Preconditioned Conjugate Gradient
//! Methods"*, SIAM J. Sci. Stat. Comput. 2(1):1--4.
//!
//! # Mathematical Formulation
//!
//! For a symmetric positive definite (SPD) matrix `A = L + D + L^T` with strictly
//! positive diagonal `D_ii > 0` and relaxation parameter `omega in (0, 2)`
//! (default `omega = 1.0`), define:
//!
//! ```text
//! D_omega = (1 / omega) * D
//! E       = D_omega + L
//! E^T     = D_omega + L^T
//! A       = E + E^T + (D - 2 * D_omega)
//!         = E + E^T + ((omega - 2) / omega) * D
//! ```
//!
//! The split-preconditioned symmetric operator is:
//!
//! ```text
//! A_hat y = E^{-1} A E^{-T} y
//!         = E^{-T} y + E^{-1} (y + (D - 2 * D_omega) * E^{-T} y)
//! ```
//!
//! Evaluated in two triangular sweeps directly over the caller's `&Csr` (or
//! borrowed [`RawCsrView`]) with **zero extra matrix memory** (`extra_matrix_bytes() == 0`)
//! and no separate sparse matrix-vector product inside the CG loop:
//!
//! 1. Backward solve `t = E^{-T} y`, simultaneously forming `w = y + ((omega - 2) / omega) * D * t`.
//! 2. Forward solve `u = E^{-1} w`.
//! 3. Return `A_hat y = t + u`.
//!
//! [`pcg_eisenstat_sgs`] runs `D_omega`-scaled split-preconditioned CG on
//! `A_hat (E^T x) = E^{-1} b`, accumulating `x <- x + alpha * t` directly in the
//! original coordinates so its Krylov iterates match standard PCG with
//! `M = (1 / (2 - omega)) * E * D_omega^{-1} * E^T` while halving sparse matrix traffic.
//!
//! # Determinism & Allocation
//!
//! - `#![forbid(unsafe_code)]`.
//! - Plain IEEE-754 arithmetic with zero `.mul_add` / FMA contractions.
//! - Inner products and norms reuse [`crate::dot`] and [`crate::norm2`] (fixed-shape
//!   chunked deterministic reduction).
//! - [`EisenstatSgs`] holds zero heap allocations (`extra_matrix_bytes() == 0`).
//! - [`EisenstatWorkspace`] holds only caller-owned `O(n)` vector scratch (`6 * n` `f64`s).

#![forbid(unsafe_code)]

use core::fmt;
use core::mem::size_of;

use fs_sparse::Csr;
use fs_sparse::precond::Precond;

use crate::krylov::StallDiagnosis;
use crate::{dot, norm2};

/// Default SSOR relaxation factor (`omega = 1.0`, exact Symmetric Gauss--Seidel).
pub const DEFAULT_OMEGA: f64 = 1.0_f64;

/// Default relative symmetry tolerance when validating full-stored symmetric CSR inputs.
pub const DEFAULT_SYMMETRY_TOL: f64 = 1.0e-12_f64;

/// Storage layout of the borrowed symmetric sparse CSR matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CsrStorage {
    /// Both lower (`col < row`), diagonal (`col == row`), and upper (`col > row`) entries stored.
    FullSymmetric,
    /// Only lower triangle (`col <= row`) stored; diagonal must be the final entry of each row.
    LowerTriangle,
}

/// Borrowed raw CSR slices for callers that do not own an [`fs_sparse::Csr`].
///
/// Validated strictly on construction of [`EisenstatSgs::from_raw_csr`] with zero copying.
#[derive(Debug, Clone, Copy)]
pub struct RawCsrView<'a> {
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns (must equal `nrows`).
    pub ncols: usize,
    /// Row pointer array of length `nrows + 1`, starting at `0`, monotone, ending at `col_idx.len()`.
    pub row_ptr: &'a [usize],
    /// Strictly ascending column indices within each row.
    pub col_idx: &'a [usize],
    /// Finite scalar coefficients aligned with `col_idx`.
    pub values: &'a [f64],
}

impl<'a> RawCsrView<'a> {
    /// Construct a borrowed view of a square or rectangular CSR matrix.
    #[must_use]
    pub const fn new(
        nrows: usize,
        ncols: usize,
        row_ptr: &'a [usize],
        col_idx: &'a [usize],
        values: &'a [f64],
    ) -> Self {
        Self {
            nrows,
            ncols,
            row_ptr,
            col_idx,
            values,
        }
    }

    #[inline]
    fn row(&self, r: usize) -> (&'a [usize], &'a [f64]) {
        let start = self.row_ptr[r];
        let end = self.row_ptr[r + 1];
        (&self.col_idx[start..end], &self.values[start..end])
    }

    #[inline]
    fn get(&self, r: usize, c: usize) -> f64 {
        let (cols, vals) = self.row(r);
        match cols.binary_search(&c) {
            Ok(pos) => vals[pos],
            Err(_) => 0.0_f64,
        }
    }
}

/// Typed refusal errors for [`EisenstatSgs`] validation, operator application, and PCG solves.
#[derive(Debug, Clone, PartialEq)]
pub enum EisenstatError {
    /// Relaxation factor `omega` was not finite or outside the open interval `(0, 2)`.
    InvalidOmega {
        /// Rejected relaxation factor.
        omega: f64,
    },
    /// Symmetry tolerance was not finite or negative.
    InvalidSymmetryTolerance {
        /// Rejected tolerance.
        tol: f64,
    },
    /// Relative residual solve tolerance was not finite or not strictly positive.
    InvalidSolveTolerance {
        /// Rejected tolerance.
        tol: f64,
    },
    /// Matrix was not square (`nrows != ncols`).
    NonSquare {
        /// Row count.
        nrows: usize,
        /// Column count.
        ncols: usize,
    },
    /// `row_ptr.len()` did not equal `nrows + 1`.
    InvalidRowPtrLength {
        /// Required length (`nrows + 1`).
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
    /// `row_ptr[0]` was nonzero.
    RowPtrDoesNotStartAtZero {
        /// Observed first entry.
        first: usize,
    },
    /// `row_ptr` decreased between consecutive rows.
    RowPtrNotMonotone {
        /// Row index where `row_ptr[row] > row_ptr[row + 1]`.
        row: usize,
        /// `row_ptr[row]`.
        start: usize,
        /// `row_ptr[row + 1]`.
        end: usize,
    },
    /// Final `row_ptr` entry did not equal `col_idx.len()`.
    RowPtrEndMismatch {
        /// Final entry of `row_ptr`.
        row_ptr_end: usize,
        /// Length of `col_idx`.
        col_idx_len: usize,
    },
    /// `col_idx` and `values` had different lengths.
    ColValLengthMismatch {
        /// Length of `col_idx`.
        col_idx_len: usize,
        /// Length of `values`.
        values_len: usize,
    },
    /// A stored column index was `>= ncols`.
    ColumnOutOfBounds {
        /// Row containing the offending entry.
        row: usize,
        /// Out-of-bounds column index.
        col: usize,
        /// Column count.
        ncols: usize,
    },
    /// Column indices within a row were not strictly ascending (unsorted or duplicate).
    ColumnsNotStrictlyAscending {
        /// Row containing the offending pair.
        row: usize,
        /// Prior column index.
        prev: usize,
        /// Next column index (`<= prev`).
        next: usize,
    },
    /// A [`CsrStorage::LowerTriangle`] matrix contained an entry with `col > row`.
    UpperEntryInLowerStorage {
        /// Row index.
        row: usize,
        /// Offending column index (`> row`).
        col: usize,
    },
    /// Matrix contained a `NaN` or infinite value.
    NonFiniteEntry {
        /// Row index.
        row: usize,
        /// Column index.
        col: usize,
        /// Rejected value.
        value: f64,
    },
    /// Row had no stored diagonal entry `(row, row)`.
    MissingDiagonal {
        /// Row missing its diagonal.
        row: usize,
    },
    /// Diagonal entry was zero, negative, or non-finite.
    NonPositiveDiagonal {
        /// Row with non-positive diagonal.
        row: usize,
        /// Rejected diagonal coefficient.
        value: f64,
    },
    /// Full-stored matrix violated symmetry beyond `sym_tol`.
    AsymmetricEntry {
        /// Row index `i`.
        row: usize,
        /// Column index `j`.
        col: usize,
        /// `A[i, j]`.
        a_ij: f64,
        /// `A[j, i]`.
        a_ji: f64,
        /// Tolerance bound applied at `(i, j)`.
        allowed: f64,
    },
    /// Input, output, or scratch vector length did not equal matrix dimension `n`.
    DimensionMismatch {
        /// Descriptive buffer name.
        buffer: &'static str,
        /// Expected length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
    /// Input vector contained a `NaN` or infinite element.
    NonFiniteVector {
        /// Descriptive buffer name.
        buffer: &'static str,
        /// First non-finite index.
        index: usize,
        /// Rejected value.
        value: f64,
    },
    /// CG encountered non-positive curvature `p^T A_hat p <= 0` (matrix is not SPD).
    NotPositiveDefinite {
        /// One-based CG iteration.
        iter: usize,
        /// Observed quadratic form value.
        curvature: f64,
    },
    /// Numerical breakdown (`NaN`, infinity, or negative preconditioned norm squared).
    Breakdown {
        /// Zero- or one-based CG iteration.
        iter: usize,
        /// Non-finite or invalid scalar quantity.
        value: f64,
    },
}

impl fmt::Display for EisenstatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidOmega { omega } => {
                write!(f, "SSOR relaxation omega={omega} must be finite in (0, 2)")
            }
            Self::InvalidSymmetryTolerance { tol } => {
                write!(f, "symmetry tolerance {tol} must be finite and >= 0")
            }
            Self::InvalidSolveTolerance { tol } => {
                write!(f, "solve tolerance {tol} must be finite and > 0")
            }
            Self::NonSquare { nrows, ncols } => {
                write!(f, "matrix must be square, got {nrows}x{ncols}")
            }
            Self::InvalidRowPtrLength { expected, actual } => {
                write!(
                    f,
                    "row_ptr length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::RowPtrDoesNotStartAtZero { first } => {
                write!(f, "row_ptr[0] must be 0, got {first}")
            }
            Self::RowPtrNotMonotone { row, start, end } => {
                write!(f, "row_ptr not monotone at row {row}: {start} > {end}")
            }
            Self::RowPtrEndMismatch {
                row_ptr_end,
                col_idx_len,
            } => write!(
                f,
                "row_ptr last entry {row_ptr_end} != col_idx length {col_idx_len}"
            ),
            Self::ColValLengthMismatch {
                col_idx_len,
                values_len,
            } => write!(
                f,
                "col_idx length {col_idx_len} != values length {values_len}"
            ),
            Self::ColumnOutOfBounds { row, col, ncols } => {
                write!(f, "row {row} column {col} out of bounds for ncols={ncols}")
            }
            Self::ColumnsNotStrictlyAscending { row, prev, next } => write!(
                f,
                "row {row} columns not strictly ascending: {prev} followed by {next}"
            ),
            Self::UpperEntryInLowerStorage { row, col } => {
                write!(f, "lower-triangle CSR contains upper entry ({row}, {col})")
            }
            Self::NonFiniteEntry { row, col, value } => {
                write!(f, "non-finite matrix entry ({row}, {col}) = {value}")
            }
            Self::MissingDiagonal { row } => write!(f, "row {row} is missing its diagonal entry"),
            Self::NonPositiveDiagonal { row, value } => {
                write!(
                    f,
                    "row {row} diagonal entry {value} must be strictly positive"
                )
            }
            Self::AsymmetricEntry {
                row,
                col,
                a_ij,
                a_ji,
                allowed,
            } => write!(
                f,
                "asymmetric entry ({row}, {col}): A_ij={a_ij}, A_ji={a_ji}, allowed diff={allowed}"
            ),
            Self::DimensionMismatch {
                buffer,
                expected,
                actual,
            } => write!(
                f,
                "vector {buffer} length mismatch: expected {expected}, got {actual}"
            ),
            Self::NonFiniteVector {
                buffer,
                index,
                value,
            } => write!(f, "vector {buffer}[{index}] is non-finite ({value})"),
            Self::NotPositiveDefinite { iter, curvature } => write!(
                f,
                "CG encountered non-positive curvature {curvature} at iteration {iter}"
            ),
            Self::Breakdown { iter, value } => {
                write!(
                    f,
                    "CG numerical breakdown (scalar={value}) at iteration {iter}"
                )
            }
        }
    }
}

impl core::error::Error for EisenstatError {}

#[derive(Debug, Clone, Copy)]
enum MatrixRef<'a> {
    Csr(&'a Csr),
    Raw(RawCsrView<'a>),
}

impl<'a> MatrixRef<'a> {
    #[inline]
    fn nrows(self) -> usize {
        match self {
            Self::Csr(m) => m.nrows(),
            Self::Raw(v) => v.nrows,
        }
    }

    #[inline]
    fn ncols(self) -> usize {
        match self {
            Self::Csr(m) => m.ncols(),
            Self::Raw(v) => v.ncols,
        }
    }

    #[inline]
    fn row(self, r: usize) -> (&'a [usize], &'a [f64]) {
        match self {
            Self::Csr(m) => m.row(r),
            Self::Raw(v) => v.row(r),
        }
    }

    #[inline]
    fn get(self, r: usize, c: usize) -> f64 {
        match self {
            Self::Csr(m) => m.get(r, c),
            Self::Raw(v) => v.get(r, c),
        }
    }
}

/// Caller-owned reusable `O(n)` vector scratch workspace for [`pcg_eisenstat_sgs`]
/// and [`pcg_jacobi`].
///
/// Allocates zero matrix entries (`extra_matrix_bytes() == 0`).
#[derive(Debug, Clone, Default)]
pub struct EisenstatWorkspace {
    rt: Vec<f64>,
    p: Vec<f64>,
    t: Vec<f64>,
    w: Vec<f64>,
    q: Vec<f64>,
    r_true: Vec<f64>,
}

impl EisenstatWorkspace {
    /// Allocate workspace vectors sized for a system of dimension `n`.
    #[must_use]
    pub fn new(n: usize) -> Self {
        Self {
            rt: vec![0.0_f64; n],
            p: vec![0.0_f64; n],
            t: vec![0.0_f64; n],
            w: vec![0.0_f64; n],
            q: vec![0.0_f64; n],
            r_true: vec![0.0_f64; n],
        }
    }

    /// Resize all scratch vectors to length `n` without allocating extra matrix storage.
    pub fn resize(&mut self, n: usize) {
        self.rt.resize(n, 0.0_f64);
        self.p.resize(n, 0.0_f64);
        self.t.resize(n, 0.0_f64);
        self.w.resize(n, 0.0_f64);
        self.q.resize(n, 0.0_f64);
        self.r_true.resize(n, 0.0_f64);
    }

    /// Current vector length `n`.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rt.len()
    }

    /// Returns `true` when sized for `n == 0`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rt.is_empty()
    }

    /// Extra sparse-matrix memory held by the workspace (always `0` bytes).
    #[must_use]
    pub const fn extra_matrix_bytes(&self) -> usize {
        0
    }

    /// Logical `O(n)` vector scratch bytes (`6 * n * size_of::<f64>()`).
    #[must_use]
    pub fn vector_scratch_bytes(&self) -> usize {
        6 * self.rt.len() * size_of::<f64>()
    }

    /// Allocated capacity in bytes across the six `O(n)` scratch vectors.
    #[must_use]
    pub fn allocated_vector_bytes(&self) -> usize {
        (self.rt.capacity()
            + self.p.capacity()
            + self.t.capacity()
            + self.w.capacity()
            + self.q.capacity()
            + self.r_true.capacity())
            * size_of::<f64>()
    }

    fn ensure_len(&mut self, n: usize) {
        if self.rt.len() != n {
            self.resize(n);
        }
    }
}

/// Convergence report returned by [`pcg_eisenstat_sgs`] and [`pcg_jacobi`].
///
/// `true_rel_residual` is ALWAYS the explicitly recomputed Euclidean relative
/// residual `||b - A x||_2 / ||b||_2` (never an unchecked recurrence estimate).
#[derive(Debug, Clone, PartialEq)]
pub struct PcgReport {
    /// Whether `true_rel_residual <= tol`.
    pub converged: bool,
    /// Number of CG iterations performed.
    pub iters: usize,
    /// Explicitly recomputed `||b - A x||_2 / ||b||_2` (`0.0` when `||b||_2 == 0`).
    pub true_rel_residual: f64,
    /// Extra matrix bytes allocated beyond the caller's input CSR (always `0`).
    pub extra_matrix_bytes: usize,
    /// Logical `O(n)` vector scratch bytes used by the solve (`6 * n * 8`).
    pub vector_scratch_bytes: usize,
    /// Explicitly recomputed relative residual values recorded at check points.
    pub history: Vec<f64>,
    /// Structured stall diagnosis when `!converged`.
    pub diagnosis: Option<StallDiagnosis>,
}

/// Zero-extra-memory Symmetric Gauss--Seidel / SSOR preconditioner supporting
/// Eisenstat's split-preconditioned operator directly over a borrowed CSR matrix.
///
/// Holds **zero** heap allocations (`extra_matrix_bytes() == 0`).
#[derive(Debug, Clone, Copy)]
pub struct EisenstatSgs<'a> {
    matrix: MatrixRef<'a>,
    storage: CsrStorage,
    omega: f64,
}

impl<'a> EisenstatSgs<'a> {
    /// Validate and wrap a full-stored symmetric SPD [`fs_sparse::Csr`] using
    /// [`DEFAULT_SYMMETRY_TOL`].
    pub fn from_csr(matrix: &'a Csr, omega: f64) -> Result<Self, EisenstatError> {
        Self::from_csr_with_storage(
            matrix,
            CsrStorage::FullSymmetric,
            omega,
            DEFAULT_SYMMETRY_TOL,
        )
    }

    /// Validate and wrap an [`fs_sparse::Csr`] with explicit [`CsrStorage`] and
    /// relative symmetry tolerance (ignored for [`CsrStorage::LowerTriangle`]).
    pub fn from_csr_with_storage(
        matrix: &'a Csr,
        storage: CsrStorage,
        omega: f64,
        sym_tol: f64,
    ) -> Result<Self, EisenstatError> {
        validate_params(omega, sym_tol)?;
        let mat = MatrixRef::Csr(matrix);
        validate_matrix_contents(mat, storage, sym_tol)?;
        Ok(Self {
            matrix: mat,
            storage,
            omega,
        })
    }

    /// Strictly validate raw CSR slices (`row_ptr`, `col_idx`, `values`) and wrap
    /// them with zero allocation and zero copying.
    pub fn from_raw_csr(
        view: RawCsrView<'a>,
        storage: CsrStorage,
        omega: f64,
        sym_tol: f64,
    ) -> Result<Self, EisenstatError> {
        validate_params(omega, sym_tol)?;
        validate_raw_csr_structure(view)?;
        let mat = MatrixRef::Raw(view);
        validate_matrix_contents(mat, storage, sym_tol)?;
        Ok(Self {
            matrix: mat,
            storage,
            omega,
        })
    }

    /// Matrix dimension `n` (`nrows == ncols`).
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.matrix.nrows()
    }

    /// Relaxation parameter `omega in (0, 2)`.
    #[must_use]
    pub const fn omega(&self) -> f64 {
        self.omega
    }

    /// Declared CSR triangle storage mode.
    #[must_use]
    pub const fn storage(&self) -> CsrStorage {
        self.storage
    }

    /// Extra sparse-matrix bytes owned by this preconditioner (always `0`).
    #[must_use]
    pub const fn extra_matrix_bytes(&self) -> usize {
        0
    }

    /// Return the strictly positive diagonal entry `D_{r,r}` without storing a copy.
    #[inline]
    #[must_use]
    pub fn diag(&self, row: usize) -> f64 {
        let (cols, vals) = self.matrix.row(row);
        match self.storage {
            CsrStorage::LowerTriangle => vals[vals.len() - 1],
            CsrStorage::FullSymmetric => {
                let pos = cols
                    .binary_search(&row)
                    .expect("validated symmetric CSR must contain diagonal");
                vals[pos]
            }
        }
    }

    /// FMA-free symmetric matrix-vector product `y = A * x`.
    pub fn spmv(&self, x: &[f64], y: &mut [f64]) -> Result<(), EisenstatError> {
        let n = self.nrows();
        check_len("x", n, x.len())?;
        check_len("y", n, y.len())?;
        self.spmv_unchecked(x, y);
        Ok(())
    }

    fn spmv_unchecked(&self, x: &[f64], y: &mut [f64]) {
        let n = self.nrows();
        match self.storage {
            CsrStorage::FullSymmetric => {
                for (r, out) in y.iter_mut().enumerate().take(n) {
                    let (cols, vals) = self.matrix.row(r);
                    let mut acc = 0.0_f64;
                    for (&c, &v) in cols.iter().zip(vals) {
                        acc += v * x[c];
                    }
                    *out = acc;
                }
            }
            CsrStorage::LowerTriangle => {
                y.fill(0.0_f64);
                for r in 0..n {
                    let (cols, vals) = self.matrix.row(r);
                    let xr = x[r];
                    let last = cols.len() - 1;
                    let mut sum = 0.0_f64;
                    for k in 0..last {
                        let c = cols[k];
                        let v = vals[k];
                        sum += v * x[c];
                        y[c] += v * xr;
                    }
                    y[r] += sum + vals[last] * xr;
                }
            }
        }
    }

    /// Solve `(D / omega + L) * x = x` **in place** with zero scratch allocation.
    pub fn forward_solve_in_place(&self, buf: &mut [f64]) -> Result<(), EisenstatError> {
        check_len("buf", self.nrows(), buf.len())?;
        self.forward_solve_in_place_unchecked(buf);
        Ok(())
    }

    fn forward_solve_in_place_unchecked(&self, buf: &mut [f64]) {
        let n = self.nrows();
        let omega = self.omega;
        for r in 0..n {
            let (cols, vals) = self.matrix.row(r);
            let mut sum = 0.0_f64;
            let mut diag = 0.0_f64;
            for (&c, &v) in cols.iter().zip(vals) {
                if c < r {
                    sum += v * buf[c];
                } else if c == r {
                    diag = v;
                    break;
                }
            }
            buf[r] = (buf[r] - sum) * (omega / diag);
        }
    }

    /// Solve `(D / omega + L^T) * x = x` **in place** with zero scratch allocation.
    pub fn backward_solve_in_place(&self, buf: &mut [f64]) -> Result<(), EisenstatError> {
        check_len("buf", self.nrows(), buf.len())?;
        self.backward_solve_in_place_unchecked(buf);
        Ok(())
    }

    fn backward_solve_in_place_unchecked(&self, buf: &mut [f64]) {
        let n = self.nrows();
        let omega = self.omega;
        match self.storage {
            CsrStorage::FullSymmetric => {
                for r in (0..n).rev() {
                    let (cols, vals) = self.matrix.row(r);
                    let mut sum = 0.0_f64;
                    let mut diag = 0.0_f64;
                    for (&c, &v) in cols.iter().zip(vals).rev() {
                        if c > r {
                            sum += v * buf[c];
                        } else if c == r {
                            diag = v;
                            break;
                        }
                    }
                    buf[r] = (buf[r] - sum) * (omega / diag);
                }
            }
            CsrStorage::LowerTriangle => {
                for r in (0..n).rev() {
                    let (cols, vals) = self.matrix.row(r);
                    let last = cols.len() - 1;
                    let diag = vals[last];
                    let xr = buf[r] * (omega / diag);
                    buf[r] = xr;
                    for k in 0..last {
                        buf[cols[k]] -= vals[k] * xr;
                    }
                }
            }
        }
    }

    /// Backward solve `t = E^{-T} y` and form Eisenstat's right-hand side
    /// `w = y + ((omega - 2) / omega) * D * t` in a single sweep over the CSR matrix.
    fn backward_solve_with_eisenstat_rhs(&self, y: &[f64], t: &mut [f64], w: &mut [f64]) {
        let n = self.nrows();
        let omega = self.omega;
        let c_omega = (omega - 2.0_f64) / omega;
        match self.storage {
            CsrStorage::FullSymmetric => {
                for r in (0..n).rev() {
                    let (cols, vals) = self.matrix.row(r);
                    let mut sum = 0.0_f64;
                    let mut diag = 0.0_f64;
                    for (&c, &v) in cols.iter().zip(vals).rev() {
                        if c > r {
                            sum += v * t[c];
                        } else if c == r {
                            diag = v;
                            break;
                        }
                    }
                    let tr = (y[r] - sum) * (omega / diag);
                    t[r] = tr;
                    w[r] = y[r] + c_omega * (diag * tr);
                }
            }
            CsrStorage::LowerTriangle => {
                t.copy_from_slice(y);
                for r in (0..n).rev() {
                    let (cols, vals) = self.matrix.row(r);
                    let last = cols.len() - 1;
                    let diag = vals[last];
                    let tr = t[r] * (omega / diag);
                    t[r] = tr;
                    w[r] = y[r] + c_omega * (diag * tr);
                    for k in 0..last {
                        t[cols[k]] -= vals[k] * tr;
                    }
                }
            }
        }
    }

    /// Apply standalone symmetric Gauss--Seidel / SSOR preconditioner **in place**:
    /// `buf <- (2 - omega) * (D_omega + L^T)^{-1} * D_omega * (D_omega + L)^{-1} * buf`.
    ///
    /// For `omega = 1.0`, this is exact `(D + L^T)^{-1} * D * (D + L)^{-1} * buf`.
    /// Performs zero heap allocations and requires no scratch vector.
    pub fn apply_sgs_in_place(&self, buf: &mut [f64]) -> Result<(), EisenstatError> {
        let n = self.nrows();
        check_len("buf", n, buf.len())?;
        self.forward_solve_in_place_unchecked(buf);
        let factor = (2.0_f64 - self.omega) / self.omega;
        for (r, slot) in buf.iter_mut().enumerate().take(n) {
            *slot *= factor * self.diag(r);
        }
        self.backward_solve_in_place_unchecked(buf);
        Ok(())
    }

    /// Out-of-place standalone SGS / SSOR apply `z <- M_SSOR^{-1} * r` with zero scratch.
    pub fn apply_sgs(&self, r: &[f64], z: &mut [f64]) -> Result<(), EisenstatError> {
        let n = self.nrows();
        check_len("r", n, r.len())?;
        check_len("z", n, z.len())?;
        z.copy_from_slice(r);
        self.apply_sgs_in_place(z)
    }

    /// Apply Eisenstat's symmetric split-preconditioned operator
    /// `out = (D_omega + L)^{-1} * A * (D_omega + L^T)^{-1} * y` reading only the
    /// borrowed CSR matrix plus a single caller-owned `scratch` vector of length `n`.
    ///
    /// Zero extra matrix memory is allocated or read.
    pub fn apply_eisenstat_op(
        &self,
        y: &[f64],
        out: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), EisenstatError> {
        let n = self.nrows();
        check_len("y", n, y.len())?;
        check_len("out", n, out.len())?;
        check_len("scratch", n, scratch.len())?;
        self.backward_solve_with_eisenstat_rhs(y, scratch, out);
        self.forward_solve_in_place_unchecked(out);
        for (o, &s) in out.iter_mut().zip(scratch.iter()) {
            *o += s;
        }
        Ok(())
    }
}

impl Precond for EisenstatSgs<'_> {
    fn apply(&self, r: &[f64], z: &mut [f64]) {
        if self.apply_sgs(r, z).is_err() {
            z.fill(f64::NAN);
        }
    }
}

/// Solve `A * x = b` via Eisenstat split-preconditioned Conjugate Gradient using
/// zero extra matrix memory and caller-owned `O(n)` vector [`EisenstatWorkspace`].
///
/// The input slice `x` supplies the initial guess (commonly all zeros) and is
/// overwritten with the final iterate. Convergence is certified against the
/// explicitly recomputed Euclidean relative residual `||b - A x||_2 / ||b||_2 <= tol`.
pub fn pcg_eisenstat_sgs(
    sgs: &EisenstatSgs<'_>,
    b: &[f64],
    x: &mut [f64],
    tol: f64,
    max_iters: usize,
    ws: &mut EisenstatWorkspace,
) -> Result<PcgReport, EisenstatError> {
    let n = sgs.nrows();
    validate_solve_inputs(n, b, x, tol)?;
    ws.ensure_len(n);
    let vec_bytes = ws.vector_scratch_bytes();

    let (b_norm, r0_norm, rel0) = match prepare_pcg(sgs, b, x, tol, &mut ws.r_true, vec_bytes)? {
        Ok(vals) => vals,
        Err(early) => return Ok(early),
    };
    let mut history = vec![rel0];

    let inv_omega = 1.0_f64 / sgs.omega();
    let mut rho = init_eisenstat_direction(sgs, inv_omega, &ws.r_true, &mut ws.rt, &mut ws.p)?;
    let rho_init = rho;
    let mut rho_ref = rho;
    let mut ratio = (r0_norm * r0_norm) / rho;
    let tol_b_sq = (tol * b_norm) * (tol * b_norm);
    let mut restarted = false;

    for iter in 1..=max_iters {
        let rho_new = eisenstat_cg_step(sgs, inv_omega, rho, iter, x, ws)?;

        let should_check = rho_new == 0.0_f64
            || ratio * rho_new <= 16.0_f64 * tol_b_sq
            || rho_new <= 1.0e-4_f64 * rho_ref
            || iter == max_iters;

        if should_check {
            compute_true_residual(sgs, b, x, &mut ws.r_true);
            let true_norm = norm2(&ws.r_true);
            let true_rel = true_norm / b_norm;
            if !true_rel.is_finite() {
                return Err(EisenstatError::Breakdown {
                    iter,
                    value: true_rel,
                });
            }
            history.push(true_rel);
            if true_rel <= tol {
                return Ok(converged_report(iter, true_rel, vec_bytes, history));
            }
            if rho_new == 0.0_f64 || (!restarted && rho_new <= 1.0e-30_f64 * rho_init) {
                if restarted || iter == max_iters {
                    return Ok(stalled_report(
                        iter,
                        true_rel,
                        vec_bytes,
                        history,
                        StallDiagnosis::Plateau,
                    ));
                }
                restarted = true;
                match init_eisenstat_direction(sgs, inv_omega, &ws.r_true, &mut ws.rt, &mut ws.p) {
                    Ok(fresh) => {
                        rho = fresh;
                        rho_ref = fresh;
                        ratio = (true_norm * true_norm) / fresh;
                        continue;
                    }
                    Err(_) => {
                        return Ok(stalled_report(
                            iter,
                            true_rel,
                            vec_bytes,
                            history,
                            StallDiagnosis::Plateau,
                        ));
                    }
                }
            }
            rho_ref = rho_new;
            ratio = (true_norm * true_norm) / rho_new.max(f64::MIN_POSITIVE);
        }

        let beta = rho_new / rho;
        for (pi, &wi) in ws.p.iter_mut().zip(&ws.w) {
            *pi = wi + beta * *pi;
        }
        rho = rho_new;
    }

    let final_rel = history.last().copied().unwrap_or(rel0);
    let diag = diagnose_stall(&history);
    Ok(stalled_report(
        max_iters, final_rel, vec_bytes, history, diag,
    ))
}

fn init_eisenstat_direction(
    sgs: &EisenstatSgs<'_>,
    inv_omega: f64,
    r_true: &[f64],
    rt: &mut [f64],
    p: &mut [f64],
) -> Result<f64, EisenstatError> {
    rt.copy_from_slice(r_true);
    sgs.forward_solve_in_place_unchecked(rt);
    for (i, (pi, &rti)) in p.iter_mut().zip(rt.iter()).enumerate() {
        *pi = (sgs.diag(i) * inv_omega) * rti;
    }
    let rho = dot(rt, p);
    if !rho.is_finite() || rho <= 0.0_f64 {
        return Err(EisenstatError::Breakdown {
            iter: 0,
            value: rho,
        });
    }
    Ok(rho)
}

fn eisenstat_cg_step(
    sgs: &EisenstatSgs<'_>,
    inv_omega: f64,
    rho: f64,
    iter: usize,
    x: &mut [f64],
    ws: &mut EisenstatWorkspace,
) -> Result<f64, EisenstatError> {
    sgs.backward_solve_with_eisenstat_rhs(&ws.p, &mut ws.t, &mut ws.w);
    ws.q.copy_from_slice(&ws.w);
    sgs.forward_solve_in_place_unchecked(&mut ws.q);
    for (qi, &ti) in ws.q.iter_mut().zip(&ws.t) {
        *qi += ti;
    }
    let pq = dot(&ws.p, &ws.q);
    if !pq.is_finite() || pq <= 0.0_f64 {
        return Err(EisenstatError::NotPositiveDefinite {
            iter,
            curvature: pq,
        });
    }
    let alpha = rho / pq;
    for (i, (((xi, &ti), (rti, &qi)), wi)) in x
        .iter_mut()
        .zip(&ws.t)
        .zip(ws.rt.iter_mut().zip(&ws.q))
        .zip(ws.w.iter_mut())
        .enumerate()
    {
        *xi += alpha * ti;
        *rti -= alpha * qi;
        *wi = (sgs.diag(i) * inv_omega) * *rti;
    }
    let rho_new = dot(&ws.rt, &ws.w);
    if !rho_new.is_finite() || rho_new < 0.0_f64 {
        return Err(EisenstatError::Breakdown {
            iter,
            value: rho_new,
        });
    }
    Ok(rho_new)
}

fn converged_report(
    iters: usize,
    true_rel_residual: f64,
    vector_scratch_bytes: usize,
    history: Vec<f64>,
) -> PcgReport {
    PcgReport {
        converged: true,
        iters,
        true_rel_residual,
        extra_matrix_bytes: 0,
        vector_scratch_bytes,
        history,
        diagnosis: None,
    }
}

fn stalled_report(
    iters: usize,
    true_rel_residual: f64,
    vector_scratch_bytes: usize,
    history: Vec<f64>,
    diagnosis: StallDiagnosis,
) -> PcgReport {
    PcgReport {
        converged: false,
        iters,
        true_rel_residual,
        extra_matrix_bytes: 0,
        vector_scratch_bytes,
        history,
        diagnosis: Some(diagnosis),
    }
}

/// Jacobi (diagonal) preconditioned Conjugate Gradient baseline using the exact
/// same borrowed matrix, deterministic inner products, zero extra matrix memory,
/// and explicitly recomputed Euclidean stopping criterion `||b - A x||_2 / ||b||_2 <= tol`.
pub fn pcg_jacobi(
    sgs: &EisenstatSgs<'_>,
    b: &[f64],
    x: &mut [f64],
    tol: f64,
    max_iters: usize,
    ws: &mut EisenstatWorkspace,
) -> Result<PcgReport, EisenstatError> {
    let n = sgs.nrows();
    validate_solve_inputs(n, b, x, tol)?;
    ws.ensure_len(n);
    let vec_bytes = ws.vector_scratch_bytes();

    let (b_norm, _, rel0) = match prepare_pcg(sgs, b, x, tol, &mut ws.rt, vec_bytes)? {
        Ok(vals) => vals,
        Err(early) => return Ok(early),
    };
    let mut history = vec![rel0];

    for (i, ((wi, pi), &ri)) in ws.w.iter_mut().zip(ws.p.iter_mut()).zip(&ws.rt).enumerate() {
        let z = ri / sgs.diag(i);
        *wi = z;
        *pi = z;
    }
    let mut rho = dot(&ws.rt, &ws.w);
    if !rho.is_finite() || rho <= 0.0_f64 {
        return Err(EisenstatError::Breakdown {
            iter: 0,
            value: rho,
        });
    }

    for iter in 1..=max_iters {
        sgs.spmv_unchecked(&ws.p, &mut ws.q);
        let pq = dot(&ws.p, &ws.q);
        if !pq.is_finite() || pq <= 0.0_f64 {
            return Err(EisenstatError::NotPositiveDefinite {
                iter,
                curvature: pq,
            });
        }
        let alpha = rho / pq;
        for ((xi, &pi), (ri, &qi)) in x.iter_mut().zip(&ws.p).zip(ws.rt.iter_mut().zip(&ws.q)) {
            *xi += alpha * pi;
            *ri -= alpha * qi;
        }

        if norm2(&ws.rt) <= 2.0_f64 * tol * b_norm || iter == max_iters {
            compute_true_residual(sgs, b, x, &mut ws.r_true);
            let true_rel = norm2(&ws.r_true) / b_norm;
            if !true_rel.is_finite() {
                return Err(EisenstatError::Breakdown {
                    iter,
                    value: true_rel,
                });
            }
            history.push(true_rel);
            if true_rel <= tol {
                return Ok(converged_report(iter, true_rel, vec_bytes, history));
            }
        }

        for (i, (wi, &ri)) in ws.w.iter_mut().zip(&ws.rt).enumerate() {
            *wi = ri / sgs.diag(i);
        }
        let rho_new = dot(&ws.rt, &ws.w);
        if !rho_new.is_finite() || rho_new < 0.0_f64 {
            return Err(EisenstatError::Breakdown {
                iter,
                value: rho_new,
            });
        }
        if rho_new == 0.0_f64 {
            compute_true_residual(sgs, b, x, &mut ws.r_true);
            let true_rel = norm2(&ws.r_true) / b_norm;
            return Ok(if true_rel <= tol {
                converged_report(iter, true_rel, vec_bytes, history)
            } else {
                stalled_report(iter, true_rel, vec_bytes, history, StallDiagnosis::Plateau)
            });
        }
        let beta = rho_new / rho;
        for (pi, &wi) in ws.p.iter_mut().zip(&ws.w) {
            *pi = wi + beta * *pi;
        }
        rho = rho_new;
    }

    let final_rel = history.last().copied().unwrap_or(rel0);
    let diag = diagnose_stall(&history);
    Ok(stalled_report(
        max_iters, final_rel, vec_bytes, history, diag,
    ))
}

fn prepare_pcg(
    sgs: &EisenstatSgs<'_>,
    b: &[f64],
    x: &mut [f64],
    tol: f64,
    r_buf: &mut [f64],
    vec_bytes: usize,
) -> Result<Result<(f64, f64, f64), PcgReport>, EisenstatError> {
    if sgs.nrows() == 0 {
        return Ok(Err(converged_report(0, 0.0_f64, 0, vec![0.0_f64])));
    }
    let b_norm = norm2(b);
    if !b_norm.is_finite() {
        return Err(EisenstatError::Breakdown {
            iter: 0,
            value: b_norm,
        });
    }
    if b_norm == 0.0_f64 {
        x.fill(0.0_f64);
        return Ok(Err(converged_report(0, 0.0_f64, vec_bytes, vec![0.0_f64])));
    }
    compute_true_residual(sgs, b, x, r_buf);
    let r0_norm = norm2(r_buf);
    let rel0 = r0_norm / b_norm;
    if rel0 <= tol {
        return Ok(Err(converged_report(0, rel0, vec_bytes, vec![rel0])));
    }
    Ok(Ok((b_norm, r0_norm, rel0)))
}

fn compute_true_residual(sgs: &EisenstatSgs<'_>, b: &[f64], x: &[f64], out: &mut [f64]) {
    let all_zero = x.iter().all(|&v| v == 0.0_f64);
    if all_zero {
        out.copy_from_slice(b);
        return;
    }
    sgs.spmv_unchecked(x, out);
    for (r, &bi) in out.iter_mut().zip(b) {
        *r = bi - *r;
    }
}

fn diagnose_stall(history: &[f64]) -> StallDiagnosis {
    if history.len() >= 2 {
        let last = history[history.len() - 1];
        let prev = history[history.len() - 2];
        if !last.is_finite() {
            return StallDiagnosis::Breakdown;
        }
        if prev > 0.0_f64 && (last - prev).abs() <= 0.05_f64 * prev {
            return StallDiagnosis::Plateau;
        }
    }
    StallDiagnosis::BudgetExhausted
}

fn validate_params(omega: f64, sym_tol: f64) -> Result<(), EisenstatError> {
    if !(omega.is_finite() && omega > 0.0_f64 && omega < 2.0_f64) {
        return Err(EisenstatError::InvalidOmega { omega });
    }
    if !(sym_tol.is_finite() && sym_tol >= 0.0_f64) {
        return Err(EisenstatError::InvalidSymmetryTolerance { tol: sym_tol });
    }
    Ok(())
}

fn validate_raw_csr_structure(view: RawCsrView<'_>) -> Result<(), EisenstatError> {
    if view.nrows != view.ncols {
        return Err(EisenstatError::NonSquare {
            nrows: view.nrows,
            ncols: view.ncols,
        });
    }
    let expected_rp = view
        .nrows
        .checked_add(1)
        .ok_or(EisenstatError::InvalidRowPtrLength {
            expected: usize::MAX,
            actual: view.row_ptr.len(),
        })?;
    if view.row_ptr.len() != expected_rp {
        return Err(EisenstatError::InvalidRowPtrLength {
            expected: expected_rp,
            actual: view.row_ptr.len(),
        });
    }
    if view.col_idx.len() != view.values.len() {
        return Err(EisenstatError::ColValLengthMismatch {
            col_idx_len: view.col_idx.len(),
            values_len: view.values.len(),
        });
    }
    if view.row_ptr[0] != 0 {
        return Err(EisenstatError::RowPtrDoesNotStartAtZero {
            first: view.row_ptr[0],
        });
    }
    let last_rp = view.row_ptr[view.nrows];
    if last_rp != view.col_idx.len() {
        return Err(EisenstatError::RowPtrEndMismatch {
            row_ptr_end: last_rp,
            col_idx_len: view.col_idx.len(),
        });
    }
    for row in 0..view.nrows {
        let start = view.row_ptr[row];
        let end = view.row_ptr[row + 1];
        if start > end {
            return Err(EisenstatError::RowPtrNotMonotone { row, start, end });
        }
    }
    for row in 0..view.nrows {
        let start = view.row_ptr[row];
        let end = view.row_ptr[row + 1];
        let cols = &view.col_idx[start..end];
        let mut prev: Option<usize> = None;
        for &col in cols {
            if col >= view.ncols {
                return Err(EisenstatError::ColumnOutOfBounds {
                    row,
                    col,
                    ncols: view.ncols,
                });
            }
            if let Some(p) = prev
                && p >= col
            {
                return Err(EisenstatError::ColumnsNotStrictlyAscending {
                    row,
                    prev: p,
                    next: col,
                });
            }
            prev = Some(col);
        }
    }
    Ok(())
}

fn validate_matrix_contents(
    mat: MatrixRef<'_>,
    storage: CsrStorage,
    sym_tol: f64,
) -> Result<(), EisenstatError> {
    let n = mat.nrows();
    if n != mat.ncols() {
        return Err(EisenstatError::NonSquare {
            nrows: n,
            ncols: mat.ncols(),
        });
    }
    for row in 0..n {
        let (cols, vals) = mat.row(row);
        let d_row_raw = mat.get(row, row);
        let sqrt_d_row = if d_row_raw.is_finite() && d_row_raw > 0.0_f64 {
            d_row_raw.sqrt()
        } else {
            0.0_f64
        };
        let mut diag: Option<f64> = None;
        for (&col, &val) in cols.iter().zip(vals) {
            if !val.is_finite() {
                return Err(EisenstatError::NonFiniteEntry {
                    row,
                    col,
                    value: val,
                });
            }
            if col == row {
                diag = Some(val);
            } else if col > row {
                if storage == CsrStorage::LowerTriangle {
                    return Err(EisenstatError::UpperEntryInLowerStorage { row, col });
                }
                let mirror = mat.get(col, row);
                let d_col_raw = mat.get(col, col);
                let diag_scale = if d_col_raw.is_finite() && d_col_raw > 0.0_f64 {
                    sqrt_d_row * d_col_raw.sqrt()
                } else {
                    0.0_f64
                };
                let scale = 1.0_f64
                    .max(val.abs())
                    .max(mirror.abs())
                    .max(diag_scale);
                let allowed = sym_tol * scale;
                if (val - mirror).abs() > allowed {
                    return Err(EisenstatError::AsymmetricEntry {
                        row,
                        col,
                        a_ij: val,
                        a_ji: mirror,
                        allowed,
                    });
                }
            } else if storage == CsrStorage::FullSymmetric {
                // Also catch a nonzero lower entry whose upper mirror is absent.
                let mirror = mat.get(col, row);
                let d_col_raw = mat.get(col, col);
                let diag_scale = if d_col_raw.is_finite() && d_col_raw > 0.0_f64 {
                    sqrt_d_row * d_col_raw.sqrt()
                } else {
                    0.0_f64
                };
                let scale = 1.0_f64
                    .max(val.abs())
                    .max(mirror.abs())
                    .max(diag_scale);
                let allowed = sym_tol * scale;
                if (val - mirror).abs() > allowed {
                    return Err(EisenstatError::AsymmetricEntry {
                        row,
                        col,
                        a_ij: val,
                        a_ji: mirror,
                        allowed,
                    });
                }
            }
        }
        let d = diag.ok_or(EisenstatError::MissingDiagonal { row })?;
        if !(d.is_finite() && d > 0.0_f64) {
            return Err(EisenstatError::NonPositiveDiagonal { row, value: d });
        }
    }
    Ok(())
}

fn validate_solve_inputs(n: usize, b: &[f64], x: &[f64], tol: f64) -> Result<(), EisenstatError> {
    if !(tol.is_finite() && tol > 0.0_f64) {
        return Err(EisenstatError::InvalidSolveTolerance { tol });
    }
    check_len("b", n, b.len())?;
    check_len("x", n, x.len())?;
    check_finite("b", b)?;
    check_finite("x", x)?;
    Ok(())
}

#[inline]
fn check_len(buffer: &'static str, expected: usize, actual: usize) -> Result<(), EisenstatError> {
    if actual != expected {
        return Err(EisenstatError::DimensionMismatch {
            buffer,
            expected,
            actual,
        });
    }
    Ok(())
}

#[inline]
fn check_finite(buffer: &'static str, values: &[f64]) -> Result<(), EisenstatError> {
    for (index, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(EisenstatError::NonFiniteVector {
                buffer,
                index,
                value,
            });
        }
    }
    Ok(())
}
