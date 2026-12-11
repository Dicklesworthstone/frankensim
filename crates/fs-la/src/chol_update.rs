//! Dense forward rank-1 Cholesky update and downdate (`L * L^T +/- x * x^T`).
//!
//! Implements the incremental Cholesky mechanics used by the primal Newton
//! contact solver (MuJoCo 4.1.1 `engine_util_solve.c:mju_cholUpdate` and
//! `engine_solver.c:5363-5492`, bead `frankensim-mujoco-robotics-k6d9k.30`):
//! - Row-major lower-triangular factor `L` (`A = L * L^T`, matching
//!   [`crate::factor::Cholesky`]).
//! - Orthogonal Givens rotations for rank-1 updates (`+ x * x^T`) with
//!   overflow/underflow-safe hypotenuse computation.
//! - Bojanczyk–Brent–van Dooren–de Hoog mixed hyperbolic rotations for rank-1
//!   downdates (`- x * x^T`), using difference-of-squares `(lkk - |xk|) * (lkk + |xk|)`
//!   to avoid catastrophic cancellation near singular pivots.
//! - Cumulative downdate cancellation guard (`MAX_DOWNDATE_F64 = 32`,
//!   `MAX_DOWNDATE_F32 = 8`) forcing clean refactorization on cap or
//!   non-positive pivot.
//! - Flop-model refactorization gate `10 * U_quad > L_flops` and matching dense
//!   cone-folding gate `10 * U_cone > L_flops`.
//!
//! Strictly pure safe Rust (`#![forbid(unsafe_code)]`), zero `.mul_add` / FMA,
//! deterministic strict-mode `fs_math::det::sqrt` for `f64`, zero interior
//! mutability or hash maps.

#![forbid(unsafe_code)]

use core::fmt;

use fs_math::det::sqrt as det_sqrt_f64;

/// Maximum accumulated rank-1 downdates before forcing refactorization in `f64`
/// (MuJoCo `PRIMAL_MAX_DOWNDATE = 32`).
pub const MAX_DOWNDATE_F64: usize = 32;

/// Maximum accumulated rank-1 downdates before forcing refactorization in `f32`
/// (MuJoCo `PRIMAL_MAX_DOWNDATE = 8` under `mjUSESINGLE`).
pub const MAX_DOWNDATE_F32: usize = 8;

/// Default minimum admissible diagonal pivot squared in `f64` (MuJoCo `mjMINVAL`).
pub const DEFAULT_MIN_DIAG_F64: f64 = 1.0e-15;

/// Default minimum admissible diagonal pivot squared in `f32`.
pub const DEFAULT_MIN_DIAG_F32: f32 = 1.0e-15_f32;

/// Flop-model multiplier comparing incremental rank-1 updates against full
/// Cholesky refactorization (`10 * U_quad > L_flops`, MuJoCo `engine_solver.c:5405`).
pub const FLOP_GATE_MULTIPLIER: u64 = 10;

/// Sign of a symmetric rank-1 modification `A_new = A +/- x * x^T`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UpdateKind {
    /// Positive rank-1 update (`A + x * x^T`) via orthogonal Givens rotations.
    Update,
    /// Negative rank-1 downdate (`A - x * x^T`) via mixed hyperbolic rotations.
    Downdate,
}

/// Reason an incremental Cholesky tracker triggered a full refactorization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RefactorReason {
    /// Cumulative downdates reached `max_downdates` (`32` for `f64`, `8` for `f32`).
    DowndateCap,
    /// A diagonal pivot fell below `min_diag` (or turned non-finite) during a rank-1 step.
    NonPositivePivot,
    /// Batch flop heuristic `10 * U_quad > L_flops` preferred a single full refactorization.
    FlopGate {
        /// Sum of row update cost estimates `U_quad` for the batch.
        u_quad: u64,
        /// Full dense Cholesky flop estimate `L_flops = n*(n+1)*(2n+1)/6`.
        l_flops: u64,
    },
}

/// Outcome returned by a managed incremental Cholesky step or batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UpdateOutcome {
    /// Applied incrementally via rank-1 rotations without refactorizing.
    Incremental {
        /// Total rank-1 modifications applied (updates + downdates).
        applied: usize,
        /// Number of downdates applied in this step/batch.
        downdates: usize,
    },
    /// Performed a full refactorization (from rebuilt `H` when supplied).
    Refactorized(RefactorReason),
}

/// Typed validation and numerical failure for dense rank-1 Cholesky updates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CholUpdateError {
    /// Matrix buffer length did not match `n * n` (or `n * n` overflowed `usize`).
    InvalidMatrixLength {
        /// Expected number of entries (`n * n`, or `usize::MAX` on overflow).
        expected: usize,
        /// Supplied slice length.
        actual: usize,
    },
    /// Vector buffer length did not match `n`.
    InvalidVectorLength {
        /// Expected vector length `n`.
        expected: usize,
        /// Supplied slice length.
        actual: usize,
    },
    /// `min_diag` must be finite and strictly positive.
    InvalidMinDiag,
    /// `max_downdates` must be at least 1.
    InvalidMaxDowndates,
    /// Input matrix or update vector contained a NaN or infinite entry.
    NonFiniteInput,
    /// Matrix or factor diagonal was not strictly positive definite at `index`.
    NotSpd {
        /// Zero-based diagonal index that failed positivity.
        index: usize,
    },
}

impl fmt::Display for CholUpdateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMatrixLength { expected, actual } => {
                write!(
                    f,
                    "dense matrix length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::InvalidVectorLength { expected, actual } => {
                write!(
                    f,
                    "dense vector length mismatch: expected {expected}, got {actual}"
                )
            }
            Self::InvalidMinDiag => f.write_str("min_diag must be finite and strictly positive"),
            Self::InvalidMaxDowndates => f.write_str("max_downdates must be at least 1"),
            Self::NonFiniteInput => f.write_str("non-finite floating-point entry in input"),
            Self::NotSpd { index } => {
                write!(
                    f,
                    "matrix is not positive definite at diagonal index {index}"
                )
            }
        }
    }
}

impl core::error::Error for CholUpdateError {}

// ---------------------------------------------------------------------------
// Flop-model helpers (MuJoCo engine_solver.c:4712, 5123-5133, 5323, 5405)
// ---------------------------------------------------------------------------

/// Dense Cholesky flop estimate `sum_{r=0}^{n-1} (r + 1)^2 = n*(n+1)*(2*n+1)/6`.
///
/// Equals twice the dense Cholesky MAC count so it is directly comparable to
/// sparse `L_flops = sum rownnz(r)^2` and `10 * U_quad`.
#[must_use]
pub fn dense_cholesky_flops(n: usize) -> u64 {
    let nu = n as u128;
    let total = nu * (nu + 1) * (2 * nu + 1) / 6;
    u64::try_from(total).unwrap_or(u64::MAX)
}

/// Rank-1 Cholesky update flop estimate for a vector whose first nonzero entry
/// sits at `first_nonzero_col` (`(n - k) * (n - k + 1) / 2`, skipping leading zeros).
#[must_use]
pub fn dense_row_update_cost(n: usize, first_nonzero_col: Option<usize>) -> u64 {
    let Some(first) = first_nonzero_col else {
        return 0;
    };
    if first >= n {
        return 0;
    }
    let rem = (n - first) as u128;
    let cost = rem * (rem + 1) / 2;
    u64::try_from(cost).unwrap_or(u64::MAX)
}

/// Index of the first nonzero element in an `f64` slice, or `None` if all zeros.
#[must_use]
pub fn first_nonzero_col_f64(x: &[f64]) -> Option<usize> {
    x.iter().position(|&v| v != 0.0)
}

/// Index of the first nonzero element in an `f32` slice, or `None` if all zeros.
#[must_use]
pub fn first_nonzero_col_f32(x: &[f32]) -> Option<usize> {
    x.iter().position(|&v| v != 0.0_f32)
}

/// MuJoCo flop-model gate: returns `true` when `10 * u_quad > l_flops`,
/// meaning a single dense Cholesky refactorization beats incremental rank-1 updates.
#[must_use]
pub const fn should_refactor_dense(u_quad: u64, l_flops: u64) -> bool {
    u_quad.saturating_mul(FLOP_GATE_MULTIPLIER) > l_flops
}

/// Dense elliptic cone-folding gate (`HessianConeFoldFaster`): returns `true`
/// when `10 * u_cone > l_flops`, favoring folding `J_c^T V^T V J_c` into `H`
/// followed by one factorization over updating `L -> L_cone`.
#[must_use]
pub const fn should_fold_cones_dense(u_cone: u64, l_flops: u64) -> bool {
    u_cone.saturating_mul(FLOP_GATE_MULTIPLIER) > l_flops
}

// ---------------------------------------------------------------------------
// Internal helpers (zero .mul_add / FMA)
// ---------------------------------------------------------------------------

fn check_matrix_len(len: usize, n: usize) -> Result<usize, CholUpdateError> {
    let expected = n
        .checked_mul(n)
        .ok_or(CholUpdateError::InvalidMatrixLength {
            expected: usize::MAX,
            actual: len,
        })?;
    if len != expected {
        return Err(CholUpdateError::InvalidMatrixLength {
            expected,
            actual: len,
        });
    }
    Ok(expected)
}

fn check_vec_len(len: usize, n: usize) -> Result<(), CholUpdateError> {
    if len != n {
        return Err(CholUpdateError::InvalidVectorLength {
            expected: n,
            actual: len,
        });
    }
    Ok(())
}

#[inline]
fn hypot_f64(a: f64, b: f64) -> f64 {
    let aa = a.abs();
    let bb = b.abs();
    if aa == 0.0 {
        return bb;
    }
    if bb == 0.0 {
        return aa;
    }
    if aa >= bb {
        let t = bb / aa;
        aa * det_sqrt_f64(1.0 + t * t)
    } else {
        let t = aa / bb;
        bb * det_sqrt_f64(1.0 + t * t)
    }
}

#[inline]
fn hypot_f32(a: f32, b: f32) -> f32 {
    let aa = a.abs();
    let bb = b.abs();
    if aa == 0.0_f32 {
        return bb;
    }
    if bb == 0.0_f32 {
        return aa;
    }
    if aa >= bb {
        let t = bb / aa;
        aa * (1.0_f32 + t * t).sqrt()
    } else {
        let t = aa / bb;
        bb * (1.0_f32 + t * t).sqrt()
    }
}

fn add_outer_lower_f64(h: &mut [f64], x: &[f64], n: usize, sign: f64) {
    let Some(first) = first_nonzero_col_f64(x) else {
        return;
    };
    for r in first..n {
        let xr = x[r];
        if xr != 0.0 {
            let s = sign * xr;
            let row_off = r * n;
            for c in first..=r {
                h[row_off + c] += s * x[c];
            }
        }
    }
}

fn add_outer_lower_f32(h: &mut [f32], x: &[f32], n: usize, sign: f32) {
    let Some(first) = first_nonzero_col_f32(x) else {
        return;
    };
    for r in first..n {
        let xr = x[r];
        if xr != 0.0_f32 {
            let s = sign * xr;
            let row_off = r * n;
            for c in first..=r {
                h[row_off + c] += s * x[c];
            }
        }
    }
}

fn lower_is_finite_f64(a: &[f64], n: usize) -> bool {
    for r in 0..n {
        let row_off = r * n;
        for c in 0..=r {
            if !a[row_off + c].is_finite() {
                return false;
            }
        }
    }
    true
}

fn lower_is_finite_f32(a: &[f32], n: usize) -> bool {
    for r in 0..n {
        let row_off = r * n;
        for c in 0..=r {
            if !a[row_off + c].is_finite() {
                return false;
            }
        }
    }
    true
}

fn copy_lower_f64(src: &[f64], dst: &mut [f64], n: usize) {
    for r in 0..n {
        let row_off = r * n;
        for c in 0..=r {
            dst[row_off + c] = src[row_off + c];
        }
        for c in (r + 1)..n {
            dst[row_off + c] = 0.0;
        }
    }
}

fn copy_lower_f32(src: &[f32], dst: &mut [f32], n: usize) {
    for r in 0..n {
        let row_off = r * n;
        for c in 0..=r {
            dst[row_off + c] = src[row_off + c];
        }
        for c in (r + 1)..n {
            dst[row_off + c] = 0.0_f32;
        }
    }
}

fn first_deficient_pivot_f64(
    a: &[f64],
    n: usize,
    min_diag: f64,
    l_out: &mut [f64],
) -> (usize, Option<usize>) {
    let mut rank = n;
    let mut first_bad = None;
    for j in 0..n {
        let j_off = j * n;
        for c in (j + 1)..n {
            l_out[j_off + c] = 0.0;
        }
        let mut d = a[j_off + j];
        for k in 0..j {
            let ljk = l_out[j_off + k];
            d -= ljk * ljk;
        }
        if !(d >= min_diag && d.is_finite()) {
            rank -= 1;
            if first_bad.is_none() {
                first_bad = Some(j);
            }
            l_out[j_off + j] = det_sqrt_f64(min_diag);
            for i in (j + 1)..n {
                l_out[i * n + j] = 0.0;
            }
        } else {
            let piv = det_sqrt_f64(d);
            l_out[j_off + j] = piv;
            let inv = 1.0 / piv;
            for i in (j + 1)..n {
                let i_off = i * n;
                let mut s = a[i_off + j];
                for k in 0..j {
                    s -= l_out[i_off + k] * l_out[j_off + k];
                }
                l_out[i_off + j] = s * inv;
            }
        }
    }
    (rank, first_bad)
}

fn first_deficient_pivot_f32(
    a: &[f32],
    n: usize,
    min_diag: f32,
    l_out: &mut [f32],
) -> (usize, Option<usize>) {
    let mut rank = n;
    let mut first_bad = None;
    for j in 0..n {
        let j_off = j * n;
        for c in (j + 1)..n {
            l_out[j_off + c] = 0.0_f32;
        }
        let mut d = a[j_off + j];
        for k in 0..j {
            let ljk = l_out[j_off + k];
            d -= ljk * ljk;
        }
        if !(d >= min_diag && d.is_finite()) {
            rank -= 1;
            if first_bad.is_none() {
                first_bad = Some(j);
            }
            l_out[j_off + j] = min_diag.sqrt();
            for i in (j + 1)..n {
                l_out[i * n + j] = 0.0_f32;
            }
        } else {
            let piv = d.sqrt();
            l_out[j_off + j] = piv;
            let inv = 1.0_f32 / piv;
            for i in (j + 1)..n {
                let i_off = i * n;
                let mut s = a[i_off + j];
                for k in 0..j {
                    s -= l_out[i_off + k] * l_out[j_off + k];
                }
                l_out[i_off + j] = s * inv;
            }
        }
    }
    (rank, first_bad)
}

// ---------------------------------------------------------------------------
// Low-level pure f64 kernels
// ---------------------------------------------------------------------------

/// Compute a canonical lower-triangular Cholesky factor `A = L * L^T` in `f64`
/// (zero `.mul_add` / FMA, reads only the lower triangle of `a`, zeros strict upper
/// entries of `l_out`).
///
/// Pivots below `min_diag` are clamped to `sqrt(min_diag)` with zeroed subdiagonal
/// column, returning the exact numerical rank (`== n` when strictly SPD).
pub fn chol_factor_dense_f64(
    a: &[f64],
    n: usize,
    min_diag: f64,
    l_out: &mut [f64],
) -> Result<usize, CholUpdateError> {
    check_matrix_len(a.len(), n)?;
    check_matrix_len(l_out.len(), n)?;
    if !(min_diag.is_finite() && min_diag > 0.0) {
        return Err(CholUpdateError::InvalidMinDiag);
    }
    if !lower_is_finite_f64(a, n) {
        return Err(CholUpdateError::NonFiniteInput);
    }
    let (rank, _) = first_deficient_pivot_f64(a, n, min_diag, l_out);
    Ok(rank)
}

/// Solve `L * L^T * x = rhs` in place (`f64`, zero `.mul_add` / FMA).
pub fn chol_solve_dense_f64(l: &[f64], n: usize, rhs: &mut [f64]) -> Result<(), CholUpdateError> {
    check_matrix_len(l.len(), n)?;
    check_vec_len(rhs.len(), n)?;
    for i in 0..n {
        let diag = l[i * n + i];
        if !(diag.is_finite() && diag > 0.0) {
            return Err(CholUpdateError::NotSpd { index: i });
        }
    }
    for i in 0..n {
        let row_off = i * n;
        let mut s = rhs[i];
        for (k, &rk) in rhs.iter().enumerate().take(i) {
            s -= l[row_off + k] * rk;
        }
        rhs[i] = s / l[row_off + i];
    }
    for i in (0..n).rev() {
        let mut s = rhs[i];
        for (k, &rk) in rhs.iter().enumerate().skip(i + 1) {
            s -= l[k * n + i] * rk;
        }
        rhs[i] = s / l[i * n + i];
    }
    Ok(())
}

/// In-place dense forward rank-1 Cholesky modification `L * L^T +/- x * x^T` (`f64`).
///
/// Consumes `x` as scratch workspace (overwritten during rotation propagation).
/// Leading zeros in `x` are skipped automatically. Returns the numerical rank
/// (`== n` when every pivot remained finite and `>= min_diag`); when `rank < n`,
/// deficient pivots are clamped to `sqrt(min_diag)` and the caller should
/// refactorize cleanly.
pub fn chol_update_dense_f64(
    l: &mut [f64],
    x: &mut [f64],
    n: usize,
    kind: UpdateKind,
    min_diag: f64,
) -> Result<usize, CholUpdateError> {
    check_matrix_len(l.len(), n)?;
    check_vec_len(x.len(), n)?;
    if !(min_diag.is_finite() && min_diag > 0.0) {
        return Err(CholUpdateError::InvalidMinDiag);
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(CholUpdateError::NonFiniteInput);
    }
    let min_pivot = det_sqrt_f64(min_diag);
    let mut rank = n;
    for k in 0..n {
        let xk = x[k];
        if xk == 0.0 {
            continue;
        }
        let lkk = l[k * n + k];
        if !(lkk.is_finite() && lkk > 0.0) {
            return Err(CholUpdateError::NotSpd { index: k });
        }
        match kind {
            UpdateKind::Update => {
                let r_raw = hypot_f64(lkk, xk);
                let r = if r_raw.is_finite() && r_raw >= min_pivot {
                    r_raw
                } else {
                    rank -= 1;
                    min_pivot
                };
                let c = lkk / r;
                let s = xk / r;
                l[k * n + k] = r;
                for (i, xi_slot) in x.iter_mut().enumerate().skip(k + 1) {
                    let idx = i * n + k;
                    let lik = l[idx];
                    let xi = *xi_slot;
                    l[idx] = c * lik + s * xi;
                    *xi_slot = -s * lik + c * xi;
                }
            }
            UpdateKind::Downdate => {
                let axk = xk.abs();
                let tmp_raw = (lkk - axk) * (lkk + axk);
                let tmp = if tmp_raw.is_finite() && tmp_raw >= min_diag {
                    tmp_raw
                } else {
                    rank -= 1;
                    min_diag
                };
                let r = det_sqrt_f64(tmp);
                let c0 = r / lkk;
                let s0 = xk / lkk;
                let inv_c0 = 1.0 / c0;
                l[k * n + k] = r;
                for (i, xi_slot) in x.iter_mut().enumerate().skip(k + 1) {
                    let idx = i * n + k;
                    let lik = l[idx];
                    let xi = *xi_slot;
                    let m = (lik - s0 * xi) * inv_c0;
                    l[idx] = m;
                    *xi_slot = c0 * xi - s0 * m;
                }
            }
        }
    }
    Ok(rank)
}

/// Reconstruct the full symmetric matrix `A = L * L^T` from a lower-triangular factor (`f64`).
pub fn reconstruct_llt_f64(l: &[f64], n: usize) -> Result<Vec<f64>, CholUpdateError> {
    check_matrix_len(l.len(), n)?;
    let mut out = vec![0.0_f64; n * n];
    for i in 0..n {
        let i_off = i * n;
        for j in 0..=i {
            let j_off = j * n;
            let mut s = 0.0_f64;
            for k in 0..=j {
                s += l[i_off + k] * l[j_off + k];
            }
            out[i_off + j] = s;
            out[j_off + i] = s;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Low-level pure f32 kernels
// ---------------------------------------------------------------------------

/// Compute a canonical lower-triangular Cholesky factor `A = L * L^T` in `f32`
/// (zero `.mul_add` / FMA, reads only lower triangle of `a`, zeros strict upper).
pub fn chol_factor_dense_f32(
    a: &[f32],
    n: usize,
    min_diag: f32,
    l_out: &mut [f32],
) -> Result<usize, CholUpdateError> {
    check_matrix_len(a.len(), n)?;
    check_matrix_len(l_out.len(), n)?;
    if !(min_diag.is_finite() && min_diag > 0.0_f32) {
        return Err(CholUpdateError::InvalidMinDiag);
    }
    if !lower_is_finite_f32(a, n) {
        return Err(CholUpdateError::NonFiniteInput);
    }
    let (rank, _) = first_deficient_pivot_f32(a, n, min_diag, l_out);
    Ok(rank)
}

/// Solve `L * L^T * x = rhs` in place (`f32`, zero `.mul_add` / FMA).
pub fn chol_solve_dense_f32(l: &[f32], n: usize, rhs: &mut [f32]) -> Result<(), CholUpdateError> {
    check_matrix_len(l.len(), n)?;
    check_vec_len(rhs.len(), n)?;
    for i in 0..n {
        let diag = l[i * n + i];
        if !(diag.is_finite() && diag > 0.0_f32) {
            return Err(CholUpdateError::NotSpd { index: i });
        }
    }
    for i in 0..n {
        let row_off = i * n;
        let mut s = rhs[i];
        for (k, &rk) in rhs.iter().enumerate().take(i) {
            s -= l[row_off + k] * rk;
        }
        rhs[i] = s / l[row_off + i];
    }
    for i in (0..n).rev() {
        let mut s = rhs[i];
        for (k, &rk) in rhs.iter().enumerate().skip(i + 1) {
            s -= l[k * n + i] * rk;
        }
        rhs[i] = s / l[i * n + i];
    }
    Ok(())
}

/// In-place dense forward rank-1 Cholesky modification `L * L^T +/- x * x^T` (`f32`).
pub fn chol_update_dense_f32(
    l: &mut [f32],
    x: &mut [f32],
    n: usize,
    kind: UpdateKind,
    min_diag: f32,
) -> Result<usize, CholUpdateError> {
    check_matrix_len(l.len(), n)?;
    check_vec_len(x.len(), n)?;
    if !(min_diag.is_finite() && min_diag > 0.0_f32) {
        return Err(CholUpdateError::InvalidMinDiag);
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(CholUpdateError::NonFiniteInput);
    }
    let min_pivot = min_diag.sqrt();
    let mut rank = n;
    for k in 0..n {
        let xk = x[k];
        if xk == 0.0_f32 {
            continue;
        }
        let lkk = l[k * n + k];
        if !(lkk.is_finite() && lkk > 0.0_f32) {
            return Err(CholUpdateError::NotSpd { index: k });
        }
        match kind {
            UpdateKind::Update => {
                let r_raw = hypot_f32(lkk, xk);
                let r = if r_raw.is_finite() && r_raw >= min_pivot {
                    r_raw
                } else {
                    rank -= 1;
                    min_pivot
                };
                let c = lkk / r;
                let s = xk / r;
                l[k * n + k] = r;
                for (i, xi_slot) in x.iter_mut().enumerate().skip(k + 1) {
                    let idx = i * n + k;
                    let lik = l[idx];
                    let xi = *xi_slot;
                    l[idx] = c * lik + s * xi;
                    *xi_slot = -s * lik + c * xi;
                }
            }
            UpdateKind::Downdate => {
                let axk = xk.abs();
                let tmp_raw = (lkk - axk) * (lkk + axk);
                let tmp = if tmp_raw.is_finite() && tmp_raw >= min_diag {
                    tmp_raw
                } else {
                    rank -= 1;
                    min_diag
                };
                let r = tmp.sqrt();
                let c0 = r / lkk;
                let s0 = xk / lkk;
                let inv_c0 = 1.0_f32 / c0;
                l[k * n + k] = r;
                for (i, xi_slot) in x.iter_mut().enumerate().skip(k + 1) {
                    let idx = i * n + k;
                    let lik = l[idx];
                    let xi = *xi_slot;
                    let m = (lik - s0 * xi) * inv_c0;
                    l[idx] = m;
                    *xi_slot = c0 * xi - s0 * m;
                }
            }
        }
    }
    Ok(rank)
}

// ---------------------------------------------------------------------------
// Managed incremental Cholesky tracker (f64)
// ---------------------------------------------------------------------------

/// Stateful dense forward Cholesky factorization tracker (`A = L * L^T`, `f64`)
/// with cumulative downdate cancellation guard (`MAX_DOWNDATE_F64 = 32`),
/// non-positive pivot refactorization, and `10 * U_quad > L_flops` batch gate.
#[derive(Clone, Debug)]
pub struct IncrementalCholesky {
    n: usize,
    h: Vec<f64>,
    l: Vec<f64>,
    scratch: Vec<f64>,
    downdate_count: usize,
    max_downdates: usize,
    min_diag: f64,
    l_flops: u64,
    h_dirty: bool,
    refactor_count: usize,
    update_count: usize,
}

impl IncrementalCholesky {
    /// Factor an `n x n` row-major SPD matrix (lower triangle read) with default
    /// `MAX_DOWNDATE_F64 = 32` and `DEFAULT_MIN_DIAG_F64 = 1e-15`.
    pub fn from_dense(a: &[f64], n: usize) -> Result<Self, CholUpdateError> {
        Self::from_dense_with_options(a, n, MAX_DOWNDATE_F64, DEFAULT_MIN_DIAG_F64)
    }

    /// Factor an `n x n` row-major SPD matrix with explicit downdate cap and pivot floor.
    pub fn from_dense_with_options(
        a: &[f64],
        n: usize,
        max_downdates: usize,
        min_diag: f64,
    ) -> Result<Self, CholUpdateError> {
        let entries = check_matrix_len(a.len(), n)?;
        if max_downdates == 0 {
            return Err(CholUpdateError::InvalidMaxDowndates);
        }
        if !(min_diag.is_finite() && min_diag > 0.0) {
            return Err(CholUpdateError::InvalidMinDiag);
        }
        if !lower_is_finite_f64(a, n) {
            return Err(CholUpdateError::NonFiniteInput);
        }
        let mut h = vec![0.0_f64; entries];
        copy_lower_f64(a, &mut h, n);
        let mut l = vec![0.0_f64; entries];
        let (rank, first_bad) = first_deficient_pivot_f64(&h, n, min_diag, &mut l);
        if rank < n {
            return Err(CholUpdateError::NotSpd {
                index: first_bad.unwrap_or(0),
            });
        }
        Ok(Self {
            n,
            h,
            l,
            scratch: vec![0.0_f64; n],
            downdate_count: 0,
            max_downdates,
            min_diag,
            l_flops: dense_cholesky_flops(n),
            h_dirty: false,
            refactor_count: 0,
            update_count: 0,
        })
    }

    /// Matrix dimension `n`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.n
    }

    /// Lower-triangular Cholesky factor `L` (row-major `n x n`, strict upper zeroed).
    #[must_use]
    pub fn l_factor(&self) -> &[f64] {
        &self.l
    }

    /// Maintained symmetric lower triangle `H` (row-major `n x n`, strict upper zeroed).
    #[must_use]
    pub fn matrix_lower(&self) -> &[f64] {
        &self.h
    }

    /// Number of accumulated downdates since the last clean refactorization.
    #[must_use]
    pub const fn downdate_count(&self) -> usize {
        self.downdate_count
    }

    /// Configured downdate cap triggering automatic refactorization.
    #[must_use]
    pub const fn max_downdates(&self) -> usize {
        self.max_downdates
    }

    /// Total automatic or explicit full refactorizations performed after construction.
    #[must_use]
    pub const fn refactor_count(&self) -> usize {
        self.refactor_count
    }

    /// Total rank-1 update/downdate operations applied since construction.
    #[must_use]
    pub const fn update_count(&self) -> usize {
        self.update_count
    }

    /// Whether `H` has received at least one subtractive downdate since its last clean rebuild.
    #[must_use]
    pub const fn is_matrix_dirty(&self) -> bool {
        self.h_dirty
    }

    /// Precomputed dense Cholesky flop estimate `n*(n+1)*(2*n+1)/6`.
    #[must_use]
    pub const fn l_flops(&self) -> u64 {
        self.l_flops
    }

    /// Re-initialize from a fresh `n x n` SPD matrix, reusing existing heap buffers
    /// whenever `n * n` fits in their retained capacities and resetting all telemetry
    /// counters identically to [`Self::from_dense_with_options`].
    pub fn reinit_from_dense_with_options(
        &mut self,
        a: &[f64],
        n: usize,
        max_downdates: usize,
        min_diag: f64,
    ) -> Result<(), CholUpdateError> {
        let entries = check_matrix_len(a.len(), n)?;
        if max_downdates == 0 {
            return Err(CholUpdateError::InvalidMaxDowndates);
        }
        if !(min_diag.is_finite() && min_diag > 0.0) {
            return Err(CholUpdateError::InvalidMinDiag);
        }
        if !lower_is_finite_f64(a, n) {
            return Err(CholUpdateError::NonFiniteInput);
        }
        self.h.clear();
        self.h.resize(entries, 0.0_f64);
        copy_lower_f64(a, &mut self.h, n);
        self.l.clear();
        self.l.resize(entries, 0.0_f64);
        let (rank, first_bad) = first_deficient_pivot_f64(&self.h, n, min_diag, &mut self.l);
        if rank < n {
            self.n = 0;
            return Err(CholUpdateError::NotSpd {
                index: first_bad.unwrap_or(0),
            });
        }
        self.n = n;
        self.scratch.clear();
        self.scratch.resize(n, 0.0_f64);
        self.downdate_count = 0;
        self.max_downdates = max_downdates;
        self.min_diag = min_diag;
        self.l_flops = dense_cholesky_flops(n);
        self.h_dirty = false;
        self.refactor_count = 0;
        self.update_count = 0;
        Ok(())
    }

    /// Re-initialize from a fresh `n x n` SPD matrix without reallocating buffers.
    pub fn reset_from_dense(&mut self, a: &[f64]) -> Result<(), CholUpdateError> {
        check_matrix_len(a.len(), self.n)?;
        if !lower_is_finite_f64(a, self.n) {
            return Err(CholUpdateError::NonFiniteInput);
        }
        let mut candidate_l = vec![0.0_f64; self.l.len()];
        let (rank, first_bad) =
            first_deficient_pivot_f64(a, self.n, self.min_diag, &mut candidate_l);
        if rank < self.n {
            return Err(CholUpdateError::NotSpd {
                index: first_bad.unwrap_or(0),
            });
        }
        copy_lower_f64(a, &mut self.h, self.n);
        self.l.copy_from_slice(&candidate_l);
        self.downdate_count = 0;
        self.h_dirty = false;
        self.refactor_count += 1;
        Ok(())
    }

    /// Refactorize `L` directly from the maintained lower triangle `H` in place.
    pub fn refactor_from_h(&mut self) -> Result<(), CholUpdateError> {
        let (rank, first_bad) =
            first_deficient_pivot_f64(&self.h, self.n, self.min_diag, &mut self.l);
        if rank < self.n {
            return Err(CholUpdateError::NotSpd {
                index: first_bad.unwrap_or(0),
            });
        }
        self.downdate_count = 0;
        self.refactor_count += 1;
        Ok(())
    }

    /// Apply a single rank-1 update or downdate, automatically refactorizing from `H`
    /// when cumulative downdates hit `max_downdates` (downdate `#32` by default) or
    /// when a pivot drops below `min_diag`.
    pub fn apply_rank1(
        &mut self,
        x: &[f64],
        kind: UpdateKind,
    ) -> Result<UpdateOutcome, CholUpdateError> {
        check_vec_len(x.len(), self.n)?;
        if x.iter().any(|v| !v.is_finite()) {
            return Err(CholUpdateError::NonFiniteInput);
        }
        let sign = match kind {
            UpdateKind::Update => 1.0,
            UpdateKind::Downdate => -1.0,
        };
        add_outer_lower_f64(&mut self.h, x, self.n, sign);
        if kind == UpdateKind::Downdate {
            self.h_dirty = true;
            if self.downdate_count + 1 >= self.max_downdates {
                self.update_count += 1;
                self.refactor_from_h()?;
                return Ok(UpdateOutcome::Refactorized(RefactorReason::DowndateCap));
            }
        }
        self.scratch.copy_from_slice(x);
        let rank =
            chol_update_dense_f64(&mut self.l, &mut self.scratch, self.n, kind, self.min_diag)?;
        self.update_count += 1;
        if rank < self.n {
            self.refactor_from_h()?;
            return Ok(UpdateOutcome::Refactorized(
                RefactorReason::NonPositivePivot,
            ));
        }
        let downdates = usize::from(kind == UpdateKind::Downdate);
        self.downdate_count += downdates;
        Ok(UpdateOutcome::Incremental {
            applied: 1,
            downdates,
        })
    }

    /// Apply a single rank-1 modification using caller-supplied `rebuild_h` to
    /// eliminate subtractive drift in `H` whenever `DowndateCap` or `NonPositivePivot`
    /// triggers refactorization.
    pub fn apply_rank1_with_rebuild<F>(
        &mut self,
        x: &[f64],
        kind: UpdateKind,
        rebuild_h: F,
    ) -> Result<UpdateOutcome, CholUpdateError>
    where
        F: FnOnce(&mut [f64]),
    {
        check_vec_len(x.len(), self.n)?;
        if x.iter().any(|v| !v.is_finite()) {
            return Err(CholUpdateError::NonFiniteInput);
        }
        if kind == UpdateKind::Downdate && self.downdate_count + 1 >= self.max_downdates {
            self.update_count += 1;
            self.rebuild_and_factor(rebuild_h)?;
            return Ok(UpdateOutcome::Refactorized(RefactorReason::DowndateCap));
        }
        let sign = match kind {
            UpdateKind::Update => 1.0,
            UpdateKind::Downdate => -1.0,
        };
        add_outer_lower_f64(&mut self.h, x, self.n, sign);
        if kind == UpdateKind::Downdate {
            self.h_dirty = true;
        }
        self.scratch.copy_from_slice(x);
        let rank =
            chol_update_dense_f64(&mut self.l, &mut self.scratch, self.n, kind, self.min_diag)?;
        self.update_count += 1;
        if rank < self.n {
            self.rebuild_and_factor(rebuild_h)?;
            return Ok(UpdateOutcome::Refactorized(
                RefactorReason::NonPositivePivot,
            ));
        }
        let downdates = usize::from(kind == UpdateKind::Downdate);
        self.downdate_count += downdates;
        Ok(UpdateOutcome::Incremental {
            applied: 1,
            downdates,
        })
    }

    /// Apply a batch of rank-1 modifications with both the cumulative downdate
    /// guard (`max_downdates`) and the flop-model gate `10 * U_quad > L_flops`.
    pub fn apply_batch(
        &mut self,
        ops: &[(&[f64], UpdateKind)],
    ) -> Result<UpdateOutcome, CholUpdateError> {
        let (u_quad, ndowndate_step) = self.validate_batch(ops)?;
        if ops.is_empty() {
            return Ok(UpdateOutcome::Incremental {
                applied: 0,
                downdates: 0,
            });
        }
        for &(x, kind) in ops {
            let sign = match kind {
                UpdateKind::Update => 1.0,
                UpdateKind::Downdate => -1.0,
            };
            add_outer_lower_f64(&mut self.h, x, self.n, sign);
        }
        if ndowndate_step > 0 {
            self.h_dirty = true;
        }
        self.update_count += ops.len();
        if ndowndate_step > 0 && self.downdate_count + ndowndate_step >= self.max_downdates {
            self.refactor_from_h()?;
            return Ok(UpdateOutcome::Refactorized(RefactorReason::DowndateCap));
        }
        if should_refactor_dense(u_quad, self.l_flops) {
            let (rank, first_bad) =
                first_deficient_pivot_f64(&self.h, self.n, self.min_diag, &mut self.l);
            if rank < self.n {
                return Err(CholUpdateError::NotSpd {
                    index: first_bad.unwrap_or(0),
                });
            }
            self.downdate_count += ndowndate_step;
            self.refactor_count += 1;
            return Ok(UpdateOutcome::Refactorized(RefactorReason::FlopGate {
                u_quad,
                l_flops: self.l_flops,
            }));
        }
        for &(x, kind) in ops {
            self.scratch.copy_from_slice(x);
            let rank =
                chol_update_dense_f64(&mut self.l, &mut self.scratch, self.n, kind, self.min_diag)?;
            if rank < self.n {
                self.refactor_from_h()?;
                return Ok(UpdateOutcome::Refactorized(
                    RefactorReason::NonPositivePivot,
                ));
            }
        }
        self.downdate_count += ndowndate_step;
        Ok(UpdateOutcome::Incremental {
            applied: ops.len(),
            downdates: ndowndate_step,
        })
    }

    /// Apply a batch of rank-1 modifications, invoking `rebuild_h` for clean
    /// matrix reconstruction when `DowndateCap` triggers or a dirty `H` loses rank.
    pub fn apply_batch_with_rebuild<F>(
        &mut self,
        ops: &[(&[f64], UpdateKind)],
        rebuild_h: F,
    ) -> Result<UpdateOutcome, CholUpdateError>
    where
        F: FnOnce(&mut [f64]),
    {
        let (u_quad, ndowndate_step) = self.validate_batch(ops)?;
        if ops.is_empty() {
            return Ok(UpdateOutcome::Incremental {
                applied: 0,
                downdates: 0,
            });
        }
        self.update_count += ops.len();
        if ndowndate_step > 0 && self.downdate_count + ndowndate_step >= self.max_downdates {
            self.rebuild_and_factor(rebuild_h)?;
            return Ok(UpdateOutcome::Refactorized(RefactorReason::DowndateCap));
        }
        for &(x, kind) in ops {
            let sign = match kind {
                UpdateKind::Update => 1.0,
                UpdateKind::Downdate => -1.0,
            };
            add_outer_lower_f64(&mut self.h, x, self.n, sign);
        }
        if ndowndate_step > 0 {
            self.h_dirty = true;
        }
        if should_refactor_dense(u_quad, self.l_flops) {
            let (rank, first_bad) =
                first_deficient_pivot_f64(&self.h, self.n, self.min_diag, &mut self.l);
            if rank < self.n {
                if self.h_dirty {
                    self.rebuild_and_factor(rebuild_h)?;
                    return Ok(UpdateOutcome::Refactorized(
                        RefactorReason::NonPositivePivot,
                    ));
                }
                return Err(CholUpdateError::NotSpd {
                    index: first_bad.unwrap_or(0),
                });
            }
            self.downdate_count += ndowndate_step;
            self.refactor_count += 1;
            return Ok(UpdateOutcome::Refactorized(RefactorReason::FlopGate {
                u_quad,
                l_flops: self.l_flops,
            }));
        }
        for &(x, kind) in ops {
            self.scratch.copy_from_slice(x);
            let rank =
                chol_update_dense_f64(&mut self.l, &mut self.scratch, self.n, kind, self.min_diag)?;
            if rank < self.n {
                self.rebuild_and_factor(rebuild_h)?;
                return Ok(UpdateOutcome::Refactorized(
                    RefactorReason::NonPositivePivot,
                ));
            }
        }
        self.downdate_count += ndowndate_step;
        Ok(UpdateOutcome::Incremental {
            applied: ops.len(),
            downdates: ndowndate_step,
        })
    }

    /// Solve `A * x = rhs` in place using the current lower factor `L`.
    pub fn solve(&self, rhs: &mut [f64]) -> Result<(), CholUpdateError> {
        chol_solve_dense_f64(&self.l, self.n, rhs)
    }

    /// Reconstruct the symmetric matrix `L * L^T` for oracle comparison.
    #[must_use]
    pub fn reconstruct_dense(&self) -> Vec<f64> {
        reconstruct_llt_f64(&self.l, self.n).expect("internal factor shape is invariant")
    }

    fn validate_batch(
        &self,
        ops: &[(&[f64], UpdateKind)],
    ) -> Result<(u64, usize), CholUpdateError> {
        let mut u_quad = 0_u64;
        let mut ndowndate_step = 0_usize;
        for &(x, kind) in ops {
            check_vec_len(x.len(), self.n)?;
            if x.iter().any(|v| !v.is_finite()) {
                return Err(CholUpdateError::NonFiniteInput);
            }
            if kind == UpdateKind::Downdate {
                ndowndate_step += 1;
            }
            u_quad = u_quad.saturating_add(dense_row_update_cost(self.n, first_nonzero_col_f64(x)));
        }
        Ok((u_quad, ndowndate_step))
    }

    fn rebuild_and_factor<F>(&mut self, rebuild_h: F) -> Result<(), CholUpdateError>
    where
        F: FnOnce(&mut [f64]),
    {
        rebuild_h(&mut self.h);
        if !lower_is_finite_f64(&self.h, self.n) {
            return Err(CholUpdateError::NonFiniteInput);
        }
        let (rank, first_bad) =
            first_deficient_pivot_f64(&self.h, self.n, self.min_diag, &mut self.l);
        if rank < self.n {
            return Err(CholUpdateError::NotSpd {
                index: first_bad.unwrap_or(0),
            });
        }
        self.downdate_count = 0;
        self.h_dirty = false;
        self.refactor_count += 1;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Managed incremental Cholesky tracker (f32, MAX_DOWNDATE_F32 = 8)
// ---------------------------------------------------------------------------

/// Stateful dense forward Cholesky tracker in `f32` defaulting to
/// `MAX_DOWNDATE_F32 = 8` for single-precision cancellation protection.
#[derive(Clone, Debug)]
pub struct IncrementalCholeskyF32 {
    n: usize,
    h: Vec<f32>,
    l: Vec<f32>,
    scratch: Vec<f32>,
    downdate_count: usize,
    max_downdates: usize,
    min_diag: f32,
    l_flops: u64,
    refactor_count: usize,
}

impl IncrementalCholeskyF32 {
    /// Factor an `n x n` row-major SPD matrix in `f32` with `MAX_DOWNDATE_F32 = 8`.
    pub fn from_dense(a: &[f32], n: usize) -> Result<Self, CholUpdateError> {
        Self::from_dense_with_options(a, n, MAX_DOWNDATE_F32, DEFAULT_MIN_DIAG_F32)
    }

    /// Factor an `n x n` row-major SPD matrix in `f32` with explicit cap and floor.
    pub fn from_dense_with_options(
        a: &[f32],
        n: usize,
        max_downdates: usize,
        min_diag: f32,
    ) -> Result<Self, CholUpdateError> {
        let entries = check_matrix_len(a.len(), n)?;
        if max_downdates == 0 {
            return Err(CholUpdateError::InvalidMaxDowndates);
        }
        if !(min_diag.is_finite() && min_diag > 0.0_f32) {
            return Err(CholUpdateError::InvalidMinDiag);
        }
        if !lower_is_finite_f32(a, n) {
            return Err(CholUpdateError::NonFiniteInput);
        }
        let mut h = vec![0.0_f32; entries];
        copy_lower_f32(a, &mut h, n);
        let mut l = vec![0.0_f32; entries];
        let (rank, first_bad) = first_deficient_pivot_f32(&h, n, min_diag, &mut l);
        if rank < n {
            return Err(CholUpdateError::NotSpd {
                index: first_bad.unwrap_or(0),
            });
        }
        Ok(Self {
            n,
            h,
            l,
            scratch: vec![0.0_f32; n],
            downdate_count: 0,
            max_downdates,
            min_diag,
            l_flops: dense_cholesky_flops(n),
            refactor_count: 0,
        })
    }

    /// Lower-triangular Cholesky factor `L` (`n x n` row-major).
    #[must_use]
    pub fn l_factor(&self) -> &[f32] {
        &self.l
    }

    /// Accumulated downdates since the last clean refactorization.
    #[must_use]
    pub const fn downdate_count(&self) -> usize {
        self.downdate_count
    }

    /// Configured downdate cap (`8` by default).
    #[must_use]
    pub const fn max_downdates(&self) -> usize {
        self.max_downdates
    }

    /// Total refactorizations performed since construction.
    #[must_use]
    pub const fn refactor_count(&self) -> usize {
        self.refactor_count
    }

    /// Dense Cholesky flop estimate `n*(n+1)*(2*n+1)/6`.
    #[must_use]
    pub const fn l_flops(&self) -> u64 {
        self.l_flops
    }

    /// Apply a single rank-1 `f32` update or downdate, triggering automatic
    /// refactorization at `downdate_count + 1 >= max_downdates` (`#8` by default)
    /// or on non-positive pivot.
    pub fn apply_rank1(
        &mut self,
        x: &[f32],
        kind: UpdateKind,
    ) -> Result<UpdateOutcome, CholUpdateError> {
        check_vec_len(x.len(), self.n)?;
        if x.iter().any(|v| !v.is_finite()) {
            return Err(CholUpdateError::NonFiniteInput);
        }
        let sign = match kind {
            UpdateKind::Update => 1.0_f32,
            UpdateKind::Downdate => -1.0_f32,
        };
        add_outer_lower_f32(&mut self.h, x, self.n, sign);
        if kind == UpdateKind::Downdate && self.downdate_count + 1 >= self.max_downdates {
            let (rank, first_bad) =
                first_deficient_pivot_f32(&self.h, self.n, self.min_diag, &mut self.l);
            if rank < self.n {
                return Err(CholUpdateError::NotSpd {
                    index: first_bad.unwrap_or(0),
                });
            }
            self.downdate_count = 0;
            self.refactor_count += 1;
            return Ok(UpdateOutcome::Refactorized(RefactorReason::DowndateCap));
        }
        self.scratch.copy_from_slice(x);
        let rank =
            chol_update_dense_f32(&mut self.l, &mut self.scratch, self.n, kind, self.min_diag)?;
        if rank < self.n {
            let (ref_rank, first_bad) =
                first_deficient_pivot_f32(&self.h, self.n, self.min_diag, &mut self.l);
            if ref_rank < self.n {
                return Err(CholUpdateError::NotSpd {
                    index: first_bad.unwrap_or(0),
                });
            }
            self.downdate_count = 0;
            self.refactor_count += 1;
            return Ok(UpdateOutcome::Refactorized(
                RefactorReason::NonPositivePivot,
            ));
        }
        let downdates = usize::from(kind == UpdateKind::Downdate);
        self.downdate_count += downdates;
        Ok(UpdateOutcome::Incremental {
            applied: 1,
            downdates,
        })
    }

    /// Solve `A * x = rhs` in place using the current `f32` lower factor `L`.
    pub fn solve(&self, rhs: &mut [f32]) -> Result<(), CholUpdateError> {
        chol_solve_dense_f32(&self.l, self.n, rhs)
    }
}
