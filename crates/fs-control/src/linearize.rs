//! Operating-point linearization, exact ZOH/Tustin discretization, small dense
//! linear algebra, and Algebraic Riccati Equation solvers (DARE & indefinite CARE)
//! for predictive ([`crate::mpc`]) and robust $H_\infty$ ([`crate::hinf`]) control.
//!
//! # Determinism & Safety
//!
//! - `#![forbid(unsafe_code)]`.
//! - All transcendental and square-root operations route through [`fs_math::det`].
//! - Zero external numerical dependencies; deterministic index-ordered loops.

#![forbid(unsafe_code)]

use fs_math::det;

#[cfg(feature = "component")]
use fs_exec::Cx;
#[cfg(feature = "component")]
use fs_ports::component::{PortSpec, PortTangent, Proposal};

use crate::ControlError;

/// Small dense row-major matrix used by linearization, MPC, and $H_\infty$ synthesis.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseMat {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl DenseMat {
    /// Allocate a zero-filled `rows x cols` matrix.
    #[must_use]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Construct from row-major data, checking length and finiteness.
    ///
    /// # Errors
    /// [`ControlError::InvalidParameter`] if length mismatches or any entry is non-finite.
    pub fn from_row_major(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self, ControlError> {
        if data.len() != rows.saturating_mul(cols) {
            return Err(ControlError::InvalidParameter {
                what: "matrix data length does not match rows * cols",
            });
        }
        if !data.iter().all(|v| v.is_finite()) {
            return Err(ControlError::InvalidParameter {
                what: "matrix entries must be finite",
            });
        }
        Ok(Self { rows, cols, data })
    }

    /// Construct an `n x n` identity matrix.
    #[must_use]
    pub fn eye(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.set(i, i, 1.0);
        }
        m
    }

    /// Construct a diagonal matrix from `diag`.
    ///
    /// # Errors
    /// [`ControlError::InvalidParameter`] if any entry is non-finite.
    pub fn diag(diag: &[f64]) -> Result<Self, ControlError> {
        if !diag.iter().all(|v| v.is_finite()) {
            return Err(ControlError::InvalidParameter {
                what: "diagonal entries must be finite",
            });
        }
        let n = diag.len();
        let mut m = Self::zeros(n, n);
        for (i, &v) in diag.iter().enumerate() {
            m.set(i, i, v);
        }
        Ok(m)
    }

    /// Number of rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Raw row-major slice.
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Entry `(r, c)`.
    #[inline]
    #[must_use]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    /// Mutate entry `(r, c)`.
    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.cols + c] = val;
    }

    /// Add `delta` to entry `(r, c)`.
    #[inline]
    pub fn add_assign_at(&mut self, r: usize, c: usize, delta: f64) {
        self.data[r * self.cols + c] += delta;
    }

    /// Matrix transpose.
    #[must_use]
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                out.set(c, r, self.get(r, c));
            }
        }
        out
    }

    /// Symmetrize a square matrix as `0.5 * (self + self^T)`.
    #[must_use]
    pub fn symmetrize(&self) -> Self {
        debug_assert_eq!(self.rows, self.cols);
        let n = self.rows;
        let mut out = Self::zeros(n, n);
        for r in 0..n {
            for c in 0..n {
                out.set(r, c, 0.5 * (self.get(r, c) + self.get(c, r)));
            }
        }
        out
    }

    /// Scale all entries by `alpha`.
    #[must_use]
    pub fn scale(&self, alpha: f64) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|&v| v * alpha).collect(),
        }
    }

    /// Elementwise addition `self + other`.
    ///
    /// # Errors
    /// [`ControlError::InvalidParameter`] on shape mismatch.
    pub fn add(&self, other: &Self) -> Result<Self, ControlError> {
        if self.rows != other.rows || self.cols != other.cols {
            return Err(ControlError::InvalidParameter {
                what: "matrix addition shape mismatch",
            });
        }
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data: self
                .data
                .iter()
                .zip(&other.data)
                .map(|(&a, &b)| a + b)
                .collect(),
        })
    }

    /// Elementwise subtraction `self - other`.
    ///
    /// # Errors
    /// [`ControlError::InvalidParameter`] on shape mismatch.
    pub fn sub(&self, other: &Self) -> Result<Self, ControlError> {
        if self.rows != other.rows || self.cols != other.cols {
            return Err(ControlError::InvalidParameter {
                what: "matrix subtraction shape mismatch",
            });
        }
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data: self
                .data
                .iter()
                .zip(&other.data)
                .map(|(&a, &b)| a - b)
                .collect(),
        })
    }

    /// Matrix-matrix product `self * other`.
    ///
    /// # Errors
    /// [`ControlError::InvalidParameter`] on inner dimension mismatch.
    pub fn mul(&self, other: &Self) -> Result<Self, ControlError> {
        if self.cols != other.rows {
            return Err(ControlError::InvalidParameter {
                what: "matrix multiplication inner dimension mismatch",
            });
        }
        let mut out = Self::zeros(self.rows, other.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let aik = self.get(i, k);
                if aik == 0.0 {
                    continue;
                }
                for j in 0..other.cols {
                    out.add_assign_at(i, j, aik * other.get(k, j));
                }
            }
        }
        Ok(out)
    }

    /// Matrix-vector product `self * x`.
    ///
    /// # Errors
    /// [`ControlError::InvalidParameter`] if `x.len() != self.cols`.
    pub fn mul_vec(&self, x: &[f64]) -> Result<Vec<f64>, ControlError> {
        if x.len() != self.cols {
            return Err(ControlError::InvalidParameter {
                what: "matrix-vector product length mismatch",
            });
        }
        let mut y = vec![0.0; self.rows];
        for (i, yi) in y.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (j, &xj) in x.iter().enumerate() {
                sum += self.get(i, j) * xj;
            }
            *yi = sum;
        }
        Ok(y)
    }

    /// Induced infinity norm (maximum absolute row sum).
    #[must_use]
    pub fn inf_norm(&self) -> f64 {
        let mut max_row = 0.0_f64;
        for r in 0..self.rows {
            let mut sum = 0.0;
            for c in 0..self.cols {
                sum += self.get(r, c).abs();
            }
            if sum > max_row {
                max_row = sum;
            }
        }
        max_row
    }

    /// Frobenius norm `sqrt(sum a_ij^2)`.
    #[must_use]
    pub fn frobenius_norm(&self) -> f64 {
        let mut scale = 0.0_f64;
        for &v in &self.data {
            let a = v.abs();
            if a > scale {
                scale = a;
            }
        }
        if scale == 0.0 {
            return 0.0;
        }
        let inv = 1.0 / scale;
        let mut ssq = 0.0;
        for &v in &self.data {
            let t = v * inv;
            ssq += t * t;
        }
        scale * det::sqrt(ssq)
    }

    /// Extract submatrix `[r0..r0+nr, c0..c0+nc]`.
    #[must_use]
    pub fn submatrix(&self, r0: usize, c0: usize, nr: usize, nc: usize) -> Self {
        let mut out = Self::zeros(nr, nc);
        for r in 0..nr {
            for c in 0..nc {
                out.set(r, c, self.get(r0 + r, c0 + c));
            }
        }
        out
    }

    /// Copy `block` into `self` starting at `(r0, c0)`.
    pub fn set_submatrix(&mut self, r0: usize, c0: usize, block: &Self) {
        for r in 0..block.rows {
            for c in 0..block.cols {
                self.set(r0 + r, c0 + c, block.get(r, c));
            }
        }
    }

    /// True when every entry is finite.
    #[must_use]
    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|v| v.is_finite())
    }
}

/// Solve `A X = B` by partial-pivoting LU with one step of iterative refinement.
///
/// # Errors
/// [`ControlError::InvalidParameter`] on shape mismatch or [`ControlError::NumericalRange`]
/// if `A` is singular or produces non-finite entries.
pub fn solve_lu(a: &DenseMat, b: &DenseMat) -> Result<DenseMat, ControlError> {
    let n = a.rows();
    if n != a.cols() || b.rows() != n {
        return Err(ControlError::InvalidParameter {
            what: "solve_lu requires square A matching B rows",
        });
    }
    if n == 0 {
        return Ok(DenseMat::zeros(0, b.cols()));
    }
    let m = b.cols();
    let mut lu = a.data.clone();
    let mut piv: Vec<usize> = (0..n).collect();
    let mut row_scale = vec![0.0_f64; n];
    for i in 0..n {
        let mut s = 0.0_f64;
        for j in 0..n {
            let v = lu[i * n + j].abs();
            if v > s {
                s = v;
            }
        }
        if !(s.is_finite() && s > 0.0) {
            return Err(ControlError::NumericalRange {
                what: "singular or zero row in LU factorization",
            });
        }
        row_scale[i] = 1.0 / s;
    }

    for k in 0..n {
        let mut best_row = k;
        let mut best_val = 0.0_f64;
        for i in k..n {
            let scaled = lu[i * n + k].abs() * row_scale[i];
            if scaled > best_val {
                best_val = scaled;
                best_row = i;
            }
        }
        if !(best_val.is_finite() && best_val > 1e-14) {
            return Err(ControlError::NumericalRange {
                what: "singular pivot in LU factorization",
            });
        }
        if best_row != k {
            for j in 0..n {
                lu.swap(k * n + j, best_row * n + j);
            }
            piv.swap(k, best_row);
            row_scale.swap(k, best_row);
        }
        let diag = lu[k * n + k];
        for i in (k + 1)..n {
            let factor = lu[i * n + k] / diag;
            lu[i * n + k] = factor;
            for j in (k + 1)..n {
                lu[i * n + j] -= factor * lu[k * n + j];
            }
        }
    }

    let apply_lu = |rhs: &DenseMat| -> Result<DenseMat, ControlError> {
        let mut x = DenseMat::zeros(n, m);
        for col in 0..m {
            let mut y = vec![0.0; n];
            for i in 0..n {
                let mut sum = rhs.get(piv[i], col);
                for j in 0..i {
                    sum -= lu[i * n + j] * y[j];
                }
                y[i] = sum;
            }
            for i in (0..n).rev() {
                let mut sum = y[i];
                for j in (i + 1)..n {
                    sum -= lu[i * n + j] * x.get(j, col);
                }
                let v = sum / lu[i * n + i];
                if !v.is_finite() {
                    return Err(ControlError::NumericalRange {
                        what: "non-finite solution in LU back-substitution",
                    });
                }
                x.set(i, col, v);
            }
        }
        Ok(x)
    };

    let mut x = apply_lu(b)?;
    // One iterative refinement pass to recover cancellation digits.
    let ax = a.mul(&x)?;
    let res = b.sub(&ax)?;
    if let Ok(dx) = apply_lu(&res) {
        let candidate = x.add(&dx)?;
        if candidate.is_finite() {
            x = candidate;
        }
    }
    Ok(x)
}

/// Invert a square matrix via [`solve_lu`].
///
/// # Errors
/// Propagates [`solve_lu`] errors.
pub fn invert(a: &DenseMat) -> Result<DenseMat, ControlError> {
    if a.rows() != a.cols() {
        return Err(ControlError::InvalidParameter {
            what: "invert requires a square matrix",
        });
    }
    solve_lu(a, &DenseMat::eye(a.rows()))
}

/// Lower-triangular Cholesky factor `L` such that `L * L^T = A` for SPD `A`.
///
/// # Errors
/// [`ControlError::InvalidParameter`] if `A` is non-square or [`ControlError::NumericalRange`]
/// if `A` is not positive definite.
pub fn cholesky(a: &DenseMat) -> Result<DenseMat, ControlError> {
    let n = a.rows();
    if n != a.cols() {
        return Err(ControlError::InvalidParameter {
            what: "cholesky requires a square matrix",
        });
    }
    let mut l = DenseMat::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.5 * (a.get(i, j) + a.get(j, i));
            for k in 0..j {
                sum -= l.get(i, k) * l.get(j, k);
            }
            if i == j {
                if !(sum.is_finite() && sum > 0.0) {
                    return Err(ControlError::NumericalRange {
                        what: "matrix is not symmetric positive definite",
                    });
                }
                l.set(i, j, det::sqrt(sum));
            } else {
                let ljj = l.get(j, j);
                let val = sum / ljj;
                if !val.is_finite() {
                    return Err(ControlError::NumericalRange {
                        what: "non-finite entry in Cholesky factor",
                    });
                }
                l.set(i, j, val);
            }
        }
    }
    Ok(l)
}

/// Solve `(L L^T) x = b` given lower-triangular Cholesky factor `L`.
///
/// # Errors
/// [`ControlError::InvalidParameter`] on dimension mismatch or [`ControlError::NumericalRange`]
/// on non-finite output.
pub fn cholesky_solve_vec(l: &DenseMat, b: &[f64]) -> Result<Vec<f64>, ControlError> {
    let n = l.rows();
    if n != l.cols() || b.len() != n {
        return Err(ControlError::InvalidParameter {
            what: "cholesky_solve_vec dimension mismatch",
        });
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = b[i];
        for j in 0..i {
            sum -= l.get(i, j) * y[j];
        }
        let val = sum / l.get(i, i);
        if !val.is_finite() {
            return Err(ControlError::NumericalRange {
                what: "non-finite forward Cholesky solve",
            });
        }
        y[i] = val;
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for j in (i + 1)..n {
            sum -= l.get(j, i) * x[j];
        }
        let val = sum / l.get(i, i);
        if !val.is_finite() {
            return Err(ControlError::NumericalRange {
                what: "non-finite backward Cholesky solve",
            });
        }
        x[i] = val;
    }
    Ok(x)
}

/// Overdetermined least-squares solve `min_X ||A X - B||_F` (`m >= n`) via
/// Householder QR reflections (avoids squaring condition number).
///
/// # Errors
/// [`ControlError::InvalidParameter`] on bad dimensions or [`ControlError::NumericalRange`]
/// if `A` is rank-deficient.
pub fn householder_qr_solve(a: &DenseMat, b: &DenseMat) -> Result<DenseMat, ControlError> {
    let m = a.rows();
    let n = a.cols();
    if m < n || b.rows() != m {
        return Err(ControlError::InvalidParameter {
            what: "householder_qr_solve requires m >= n and matching B rows",
        });
    }
    let k_rhs = b.cols();
    let mut r = a.clone();
    let mut qb = b.clone();

    for k in 0..n {
        let mut norm_sq = 0.0;
        for i in k..m {
            let v = r.get(i, k);
            norm_sq += v * v;
        }
        let norm = det::sqrt(norm_sq);
        if !(norm.is_finite() && norm > 1e-14) {
            return Err(ControlError::NumericalRange {
                what: "rank-deficient matrix in Householder QR",
            });
        }
        let x0 = r.get(k, k);
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;
        let mut v = vec![0.0; m - k];
        v[0] = v0;
        let mut v_norm_sq = v0 * v0;
        for i in (k + 1)..m {
            let val = r.get(i, k);
            v[i - k] = val;
            v_norm_sq += val * val;
        }
        if v_norm_sq <= 0.0 {
            continue;
        }
        let beta = 2.0 / v_norm_sq;
        for j in k..n {
            let mut dot = 0.0;
            for i in k..m {
                dot += v[i - k] * r.get(i, j);
            }
            let s = beta * dot;
            for i in k..m {
                r.add_assign_at(i, j, -s * v[i - k]);
            }
        }
        for j in 0..k_rhs {
            let mut dot = 0.0;
            for i in k..m {
                dot += v[i - k] * qb.get(i, j);
            }
            let s = beta * dot;
            for i in k..m {
                qb.add_assign_at(i, j, -s * v[i - k]);
            }
        }
    }

    let mut x = DenseMat::zeros(n, k_rhs);
    for col in 0..k_rhs {
        for i in (0..n).rev() {
            let mut sum = qb.get(i, col);
            for j in (i + 1)..n {
                sum -= r.get(i, j) * x.get(j, col);
            }
            let diag = r.get(i, i);
            if !(diag.is_finite() && diag.abs() > 1e-14) {
                return Err(ControlError::NumericalRange {
                    what: "rank-deficient R factor in Householder QR",
                });
            }
            let val = sum / diag;
            if !val.is_finite() {
                return Err(ControlError::NumericalRange {
                    what: "non-finite solution in Householder QR",
                });
            }
            x.set(i, col, val);
        }
    }
    Ok(x)
}

/// Deterministic cyclic Jacobi eigenvalues (ascending) of a real symmetric matrix.
///
/// # Errors
/// [`ControlError::InvalidParameter`] if non-square or non-finite.
pub fn sym_eigenvalues(a: &DenseMat) -> Result<Vec<f64>, ControlError> {
    let n = a.rows();
    if n != a.cols() || !a.is_finite() {
        return Err(ControlError::InvalidParameter {
            what: "sym_eigenvalues requires a finite square matrix",
        });
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut s = a.symmetrize();
    let max_sweeps = 60;
    for _ in 0..max_sweeps {
        let mut off_norm = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let v = s.get(p, q).abs();
                if v > off_norm {
                    off_norm = v;
                }
            }
        }
        let diag_scale = (0..n)
            .map(|i| s.get(i, i).abs())
            .fold(1.0_f64, f64::max);
        if off_norm <= 1e-14 * diag_scale {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = s.get(p, q);
                if apq.abs() <= 1e-15 * diag_scale {
                    continue;
                }
                let app = s.get(p, p);
                let aqq = s.get(q, q);
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + det::hypot(1.0, tau))
                } else {
                    -1.0 / (-tau + det::hypot(1.0, tau))
                };
                let c = 1.0 / det::hypot(1.0, t);
                let sn = t * c;
                for k in 0..n {
                    if k != p && k != q {
                        let akp = s.get(k, p);
                        let akq = s.get(k, q);
                        let nkp = c * akp - sn * akq;
                        let nkq = sn * akp + c * akq;
                        s.set(k, p, nkp);
                        s.set(p, k, nkp);
                        s.set(k, q, nkq);
                        s.set(q, k, nkq);
                    }
                }
                let npp = app - t * apq;
                let nqq = aqq + t * apq;
                s.set(p, p, npp);
                s.set(q, q, nqq);
                s.set(p, q, 0.0);
                s.set(q, p, 0.0);
            }
        }
    }
    let mut eigs: Vec<f64> = (0..n).map(|i| s.get(i, i)).collect();
    eigs.sort_by(f64::total_cmp);
    Ok(eigs)
}

/// Real eigenvalues `(re, im)` of a general small square real matrix via
/// Householder Hessenberg reduction and implicit double-shift Francis QR.
///
/// # Errors
/// [`ControlError::InvalidParameter`] if non-square/non-finite or
/// [`ControlError::NumericalRange`] if QR fails to converge within budget.
pub fn real_eigenvalues(a: &DenseMat) -> Result<Vec<(f64, f64)>, ControlError> {
    let n = a.rows();
    if n != a.cols() || !a.is_finite() {
        return Err(ControlError::InvalidParameter {
            what: "real_eigenvalues requires a finite square matrix",
        });
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    if n == 1 {
        return Ok(vec![(a.get(0, 0), 0.0)]);
    }

    // 1. Reduce to upper Hessenberg H = Q^T A Q via Householder reflections.
    let mut h = a.clone();
    for k in 0..(n.saturating_sub(2)) {
        let mut norm_sq = 0.0;
        for i in (k + 1)..n {
            let v = h.get(i, k);
            norm_sq += v * v;
        }
        let norm = det::sqrt(norm_sq);
        if norm == 0.0 {
            continue;
        }
        let x0 = h.get(k + 1, k);
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let len = n - (k + 1);
        let mut v = vec![0.0; len];
        v[0] = x0 - alpha;
        let mut v_sq = v[0] * v[0];
        for i in 1..len {
            v[i] = h.get(k + 1 + i, k);
            v_sq += v[i] * v[i];
        }
        if v_sq <= 0.0 {
            continue;
        }
        let beta = 2.0 / v_sq;
        // Left multiply H <- (I - beta v v^T) H
        for j in k..n {
            let mut dot = 0.0;
            for i in 0..len {
                dot += v[i] * h.get(k + 1 + i, j);
            }
            let s = beta * dot;
            for i in 0..len {
                h.add_assign_at(k + 1 + i, j, -s * v[i]);
            }
        }
        // Right multiply H <- H (I - beta v v^T)
        for i in 0..n {
            let mut dot = 0.0;
            for j in 0..len {
                dot += h.get(i, k + 1 + j) * v[j];
            }
            let s = beta * dot;
            for j in 0..len {
                h.add_assign_at(i, k + 1 + j, -s * v[j]);
            }
        }
        for i in (k + 2)..n {
            h.set(i, k, 0.0);
        }
    }

    // 2. Francis implicit double-shift QR iteration.
    let mut eigs = Vec::with_capacity(n);
    let mut hi = n - 1;
    let mut total_iters = 0usize;
    let max_iters = 80 * n.max(1);
    let mut stuck_iters = 0usize;
    let h_scale = h.inf_norm().max(1e-300);

    while hi > 0 {
        // Check for deflation from bottom up.
        let mut lo = hi;
        while lo > 0 {
            let s = h.get(lo - 1, lo - 1).abs() + h.get(lo, lo).abs();
            let tol = 1e-13 * if s > 0.0 { s } else { h_scale };
            if h.get(lo, lo - 1).abs() <= tol {
                h.set(lo, lo - 1, 0.0);
                break;
            }
            lo -= 1;
        }
        if lo == hi {
            eigs.push((h.get(hi, hi), 0.0));
            hi -= 1;
            stuck_iters = 0;
            continue;
        }
        if lo + 1 == hi {
            let a11 = h.get(lo, lo);
            let a12 = h.get(lo, hi);
            let a21 = h.get(hi, lo);
            let a22 = h.get(hi, hi);
            let tr = 0.5 * (a11 + a22);
            let diff = 0.5 * (a11 - a22);
            let disc = diff * diff + a12 * a21;
            if disc >= 0.0 {
                let sq = det::sqrt(disc);
                eigs.push((tr + sq, 0.0));
                eigs.push((tr - sq, 0.0));
            } else {
                let sq = det::sqrt(-disc);
                eigs.push((tr, sq));
                eigs.push((tr, -sq));
            }
            if hi < 2 {
                return Ok(eigs);
            }
            hi -= 2;
            stuck_iters = 0;
            continue;
        }

        total_iters += 1;
        stuck_iters += 1;
        if total_iters > max_iters {
            return Err(ControlError::NumericalRange {
                what: "Francis QR eigensolver exceeded iteration budget",
            });
        }

        let (s_tr, t_det) = if stuck_iters % 10 == 0 {
            // Exceptional Wilkinson-like real shift to break symmetry cycles.
            let w = h.get(hi, hi - 1).abs() + h.get(hi - 1, hi - 2).abs();
            (1.5 * w, 0.75 * w * w)
        } else {
            let a11 = h.get(hi - 1, hi - 1);
            let a12 = h.get(hi - 1, hi);
            let a21 = h.get(hi, hi - 1);
            let a22 = h.get(hi, hi);
            (a11 + a22, a11 * a22 - a12 * a21)
        };

        // First column of (H^2 - s H + t I) in active subblock [lo..=hi].
        let h00 = h.get(lo, lo);
        let h01 = h.get(lo, lo + 1);
        let h10 = h.get(lo + 1, lo);
        let h11 = h.get(lo + 1, lo + 1);
        let h21 = h.get(lo + 2, lo + 1);
        let mut x = h00 * h00 + h01 * h10 - s_tr * h00 + t_det;
        let mut y = h10 * (h00 + h11 - s_tr);
        let mut z = h10 * h21;

        for k in lo..hi {
            let nr = if k + 2 <= hi { 3 } else { 2 };
            let vec_k = if nr == 3 { [x, y, z] } else { [x, y, 0.0] };
            let norm = det::sqrt(
                vec_k[0] * vec_k[0] + vec_k[1] * vec_k[1] + vec_k[2] * vec_k[2],
            );
            if norm > 0.0 {
                let alpha = if vec_k[0] >= 0.0 { -norm } else { norm };
                let mut v = vec_k;
                v[0] -= alpha;
                let v_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                if v_sq > 0.0 {
                    let beta = 2.0 / v_sq;
                    let col_start = if k > lo { k - 1 } else { lo };
                    for j in col_start..=hi {
                        let mut dot = 0.0;
                        for r in 0..nr {
                            dot += v[r] * h.get(k + r, j);
                        }
                        let sc = beta * dot;
                        for r in 0..nr {
                            h.add_assign_at(k + r, j, -sc * v[r]);
                        }
                    }
                    let row_end = (k + nr).min(hi);
                    for i in lo..=row_end {
                        let mut dot = 0.0;
                        for c in 0..nr {
                            dot += h.get(i, k + c) * v[c];
                        }
                        let sc = beta * dot;
                        for c in 0..nr {
                            h.add_assign_at(i, k + c, -sc * v[c]);
                        }
                    }
                }
            }
            if k + 1 < hi {
                x = h.get(k + 1, k);
                y = h.get(k + 2, k);
                z = if k + 3 <= hi { h.get(k + 3, k) } else { 0.0 };
            }
        }
    }
    if hi == 0 && eigs.len() < n {
        eigs.push((h.get(0, 0), 0.0));
    }
    Ok(eigs)
}

/// Spectral radius `max |lambda_i|` of a square matrix.
///
/// # Errors
/// Propagates [`real_eigenvalues`] errors.
pub fn spectral_radius(a: &DenseMat) -> Result<f64, ControlError> {
    let eigs = real_eigenvalues(a)?;
    Ok(eigs
        .into_iter()
        .map(|(re, im)| det::hypot(re, im))
        .fold(0.0_f64, f64::max))
}

/// Largest real part `max Re(lambda_i)` of a square matrix (Hurwitz iff `< 0`).
///
/// # Errors
/// Propagates [`real_eigenvalues`] errors.
pub fn max_real_eigenvalue(a: &DenseMat) -> Result<f64, ControlError> {
    let eigs = real_eigenvalues(a)?;
    Ok(eigs
        .into_iter()
        .map(|(re, _)| re)
        .fold(f64::NEG_INFINITY, f64::max))
}

/// Matrix exponential `exp(A)` via scaling-and-squaring and `[6/6]` Padé approximant.
///
/// # Errors
/// [`ControlError::InvalidParameter`] if non-square/non-finite or [`ControlError::NumericalRange`]
/// if Padé denominator is singular.
pub fn expm(a: &DenseMat) -> Result<DenseMat, ControlError> {
    let n = a.rows();
    if n != a.cols() || !a.is_finite() {
        return Err(ControlError::InvalidParameter {
            what: "expm requires a finite square matrix",
        });
    }
    let norm = a.inf_norm();
    let mut s = 0usize;
    let mut scale = 1.0;
    while norm * scale > 0.5 && s < 40 {
        scale *= 0.5;
        s += 1;
    }
    let b = a.scale(scale);
    let eye = DenseMat::eye(n);
    let b2 = b.mul(&b)?;
    let b4 = b2.mul(&b2)?;
    let b6 = b4.mul(&b2)?;

    const C0: f64 = 1.0;
    const C1: f64 = 0.5;
    const C2: f64 = 5.0 / 44.0;
    const C3: f64 = 1.0 / 66.0;
    const C4: f64 = 1.0 / 792.0;
    const C5: f64 = 1.0 / 15_840.0;
    const C6: f64 = 1.0 / 665_280.0;

    let even = eye
        .scale(C0)
        .add(&b2.scale(C2))?
        .add(&b4.scale(C4))?
        .add(&b6.scale(C6))?;
    let odd_inner = eye.scale(C1).add(&b2.scale(C3))?.add(&b4.scale(C5))?;
    let odd = b.mul(&odd_inner)?;
    let num = even.add(&odd)?;
    let den = even.sub(&odd)?;
    let mut e = solve_lu(&den, &num)?;
    for _ in 0..s {
        e = e.mul(&e)?;
    }
    Ok(e)
}

/// Result of solving the Discrete Algebraic Riccati Equation (DARE).
#[derive(Clone, Debug, PartialEq)]
pub struct DareSolution {
    /// Unique stabilizing symmetric positive-semidefinite solution `P`.
    pub p: DenseMat,
    /// Optimal state-feedback LQR gain `K = (R + B^T P B)^-1 B^T P A`.
    pub k: DenseMat,
    /// Direct DARE residual `||P - (A^T P A - A^T P B K + Q)||_inf`.
    pub residual_inf: f64,
    /// Closed-loop spectral radius `rho(A - B K)` (strictly `< 1`).
    pub closed_loop_spectral_radius: f64,
    /// Doubling iterations performed.
    pub iterations: usize,
}

/// Solve the Discrete Algebraic Riccati Equation:
/// `P = A^T P A - A^T P B (R + B^T P B)^-1 B^T P A + Q`
/// using the Structure-Preserving Doubling Algorithm (SDA).
///
/// # Errors
/// [`ControlError::InvalidParameter`] on shape/symmetry violations or
/// [`ControlError::NumericalRange`] if no stabilizing SPD/PSD solution exists.
pub fn solve_dare(
    a: &DenseMat,
    b: &DenseMat,
    q: &DenseMat,
    r: &DenseMat,
) -> Result<DareSolution, ControlError> {
    let n = a.rows();
    let m = b.cols();
    if a.cols() != n || b.rows() != n || q.rows() != n || q.cols() != n || r.rows() != m || r.cols() != m {
        return Err(ControlError::InvalidParameter {
            what: "DARE matrix dimension mismatch",
        });
    }
    let q_sym = q.symmetrize();
    let r_sym = r.symmetrize();
    // Require R > 0 and Q >= 0.
    let r_eigs = sym_eigenvalues(&r_sym)?;
    if r_eigs.first().copied().unwrap_or(0.0) <= 0.0 {
        return Err(ControlError::InvalidParameter {
            what: "DARE requires strictly positive definite R",
        });
    }
    let q_eigs = sym_eigenvalues(&q_sym)?;
    if q_eigs.first().copied().unwrap_or(0.0) < -1e-10 * (1.0 + q_sym.inf_norm()) {
        return Err(ControlError::InvalidParameter {
            what: "DARE requires positive semidefinite Q",
        });
    }

    let r_inv = invert(&r_sym)?;
    let bt = b.transpose();
    let mut ak = a.clone();
    let mut gk = b.mul(&r_inv)?.mul(&bt)?;
    let mut hk = q_sym.clone();
    let eye = DenseMat::eye(n);
    let mut iters = 0usize;

    for iter in 1..=80 {
        iters = iter;
        let w = eye.add(&gk.mul(&hk)?)?;
        let winv_a = solve_lu(&w, &ak)?;
        let winv_g = solve_lu(&w, &gk)?;
        let a_next = ak.mul(&winv_a)?;
        let g_next = gk.add(&ak.mul(&winv_g)?.mul(&ak.transpose())?)?.symmetrize();
        let h_next = hk.add(&ak.transpose().mul(&hk)?.mul(&winv_a)?)?.symmetrize();
        if !h_next.is_finite() {
            return Err(ControlError::NumericalRange {
                what: "DARE doubling overflowed",
            });
        }
        let dh = h_next.sub(&hk)?.inf_norm();
        let h_scale = 1.0 + h_next.inf_norm();
        ak = a_next;
        gk = g_next;
        hk = h_next;
        if dh <= 1e-13 * h_scale && ak.inf_norm() <= 1e-11 {
            break;
        }
    }

    let p = hk.symmetrize();
    let p_eigs = sym_eigenvalues(&p)?;
    if p_eigs.first().copied().unwrap_or(0.0) < -1e-8 * (1.0 + p.inf_norm()) {
        return Err(ControlError::NumericalRange {
            what: "DARE produced non-PSD solution",
        });
    }

    let bt_p = bt.mul(&p)?;
    let s_mat = r_sym.add(&bt_p.mul(b)?)?.symmetrize();
    let k = solve_lu(&s_mat, &bt_p.mul(a)?)?;
    let a_cl = a.sub(&b.mul(&k)?)?;
    let rho = spectral_radius(&a_cl)?;
    if !(rho.is_finite() && rho < 1.0 - 1e-12) {
        return Err(ControlError::NumericalRange {
            what: "DARE solution is not stabilizing (rho >= 1)",
        });
    }

    let at_p_a = a.transpose().mul(&p)?.mul(a)?;
    let at_p_b_k = a.transpose().mul(&p)?.mul(b)?.mul(&k)?;
    let rhs = at_p_a.sub(&at_p_b_k)?.add(&q_sym)?;
    let residual_inf = p.sub(&rhs)?.inf_norm();
    let tol = 1e-7 * (1.0 + p.inf_norm() + rhs.inf_norm());
    if !(residual_inf.is_finite() && residual_inf <= tol) {
        return Err(ControlError::NumericalRange {
            what: "DARE residual exceeded tolerance",
        });
    }

    Ok(DareSolution {
        p,
        k,
        residual_inf,
        closed_loop_spectral_radius: rho,
        iterations: iters,
    })
}

/// Result of solving a (possibly indefinite-quadratic) Continuous Algebraic Riccati Equation:
/// `A^T X + X A - X R X + Q = 0`.
#[derive(Clone, Debug, PartialEq)]
pub struct CareSolution {
    /// Stabilizing symmetric positive-semidefinite solution `X`.
    pub x: DenseMat,
    /// Direct CARE residual `||A^T X + X A - X R X + Q||_inf`.
    pub residual_inf: f64,
    /// Largest closed-loop real eigenvalue of `A - R X` (strictly `< 0`).
    pub max_closed_loop_real_eig: f64,
    /// Sign-function iterations performed.
    pub iterations: usize,
}

/// Solve the Continuous Algebraic Riccati Equation `A^T X + X A - X R X + Q = 0`
/// (admitting indefinite symmetric `R`, as required by DGKF $H_\infty$ synthesis)
/// using the Frobenius-scaled Hamiltonian matrix sign function and Householder QR.
///
/// # Errors
/// [`ControlError::InvalidParameter`] on shape violations or
/// [`ControlError::NumericalRange`] if the Hamiltonian has imaginary-axis eigenvalues
/// or no stabilizing PSD solution exists.
pub fn solve_care_indefinite(
    a: &DenseMat,
    r_mat: &DenseMat,
    q_mat: &DenseMat,
) -> Result<CareSolution, ControlError> {
    let n = a.rows();
    if a.cols() != n
        || r_mat.rows() != n
        || r_mat.cols() != n
        || q_mat.rows() != n
        || q_mat.cols() != n
    {
        return Err(ControlError::InvalidParameter {
            what: "CARE matrix dimension mismatch",
        });
    }
    let r_sym = r_mat.symmetrize();
    let q_sym = q_mat.symmetrize();

    // Form 2n x 2n Hamiltonian H = [[A, -R], [-Q, -A^T]].
    let n2 = 2 * n;
    let mut ham = DenseMat::zeros(n2, n2);
    ham.set_submatrix(0, 0, a);
    ham.set_submatrix(0, n, &r_sym.scale(-1.0));
    ham.set_submatrix(n, 0, &q_sym.scale(-1.0));
    ham.set_submatrix(n, n, &a.transpose().scale(-1.0));

    // Reject if any Hamiltonian eigenvalue lies on or near the imaginary axis.
    let h_eigs = real_eigenvalues(&ham)?;
    let h_scale = ham.inf_norm().max(1.0);
    let min_abs_re = h_eigs
        .iter()
        .map(|(re, _)| re.abs())
        .fold(f64::INFINITY, f64::min);
    if !(min_abs_re.is_finite() && min_abs_re > 1e-9 * h_scale) {
        return Err(ControlError::NumericalRange {
            what: "Hamiltonian has eigenvalues on or near the imaginary axis",
        });
    }

    // Frobenius-scaled Newton iteration for S = sign(H).
    let mut s = ham;
    let mut iters = 0usize;
    for iter in 1..=60 {
        iters = iter;
        let s_inv = invert(&s)?;
        let nf = s.frobenius_norm();
        let nfi = s_inv.frobenius_norm();
        let c = if nf > 0.0 && nfi > 0.0 {
            det::sqrt(nfi / nf).clamp(1e-6, 1e6)
        } else {
            1.0
        };
        let s_next = s.scale(0.5 * c).add(&s_inv.scale(0.5 / c))?;
        if !s_next.is_finite() {
            return Err(ControlError::NumericalRange {
                what: "CARE sign iteration diverged",
            });
        }
        let diff = s_next.sub(&s)?.inf_norm();
        s = s_next;
        if diff <= 1e-13 * (1.0 + s.inf_norm()) {
            break;
        }
    }

    let s2_err = s.mul(&s)?.sub(&DenseMat::eye(n2))?.inf_norm();
    if !(s2_err.is_finite() && s2_err <= 1e-7) {
        return Err(ControlError::NumericalRange {
            what: "CARE matrix sign function failed idempotence check",
        });
    }

    // (S + I) [I; X] = 0 => [W12; W22] X = -[W11; W21].
    let w = s.add(&DenseMat::eye(n2))?;
    let lhs = w.submatrix(0, n, n2, n);
    let rhs = w.submatrix(0, 0, n2, n).scale(-1.0);
    let x = householder_qr_solve(&lhs, &rhs)?.symmetrize();

    let x_eigs = sym_eigenvalues(&x)?;
    if x_eigs.first().copied().unwrap_or(0.0) < -1e-7 * (1.0 + x.inf_norm()) {
        return Err(ControlError::NumericalRange {
            what: "CARE solution is not positive semidefinite",
        });
    }

    let a_cl = a.sub(&r_sym.mul(&x)?)?;
    let max_re = max_real_eigenvalue(&a_cl)?;
    if !(max_re.is_finite() && max_re < -1e-9) {
        return Err(ControlError::NumericalRange {
            what: "CARE solution is not stabilizing (closed-loop not Hurwitz)",
        });
    }

    let res_mat = a
        .transpose()
        .mul(&x)?
        .add(&x.mul(a)?)?
        .sub(&x.mul(&r_sym)?.mul(&x)?)?
        .add(&q_sym)?;
    let residual_inf = res_mat.inf_norm();
    let x_n = x.inf_norm();
    let bound = 1e-6 * (1.0 + a.inf_norm() * x_n + q_sym.inf_norm() + r_sym.inf_norm() * x_n * x_n);
    if !(residual_inf.is_finite() && residual_inf <= bound) {
        return Err(ControlError::NumericalRange {
            what: "CARE residual exceeded tolerance",
        });
    }

    Ok(CareSolution {
        x,
        residual_inf,
        max_closed_loop_real_eig: max_re,
        iterations: iters,
    })
}

/// Linearized state-space plant `(A, B, C, D)` around an operating point `(x_eq, u_eq)`.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearModel {
    /// State matrix (`n x n`).
    pub a: DenseMat,
    /// Input matrix (`n x m`).
    pub b: DenseMat,
    /// Output matrix (`p x n`).
    pub c: DenseMat,
    /// Feedthrough matrix (`p x m`).
    pub d: DenseMat,
    /// Operating-point state `x_eq`.
    pub x_eq: Vec<f64>,
    /// Operating-point input `u_eq`.
    pub u_eq: Vec<f64>,
    /// Operating-point output `y_eq`.
    pub y_eq: Vec<f64>,
    /// Sample period [s] for discrete models, or `None` for continuous-time models.
    pub dt_s: Option<f64>,
    /// Equilibrium residual `||f(x_eq, u_eq)||_inf` (continuous) or `||f(x_eq, u_eq) - x_eq||_inf` (discrete).
    pub equilibrium_residual: f64,
}

impl LinearModel {
    /// Number of states `n`.
    #[must_use]
    pub const fn state_dim(&self) -> usize {
        self.a.rows()
    }

    /// Number of inputs `m`.
    #[must_use]
    pub const fn input_dim(&self) -> usize {
        self.b.cols()
    }

    /// Number of outputs `p`.
    #[must_use]
    pub const fn output_dim(&self) -> usize {
        self.c.rows()
    }

    /// Exact zero-order-hold discretization of a continuous-time model over `dt_s`.
    ///
    /// # Errors
    /// [`ControlError::InvalidParameter`] if already discrete or `dt_s <= 0`.
    pub fn discretize_zoh(&self, dt_s: f64) -> Result<Self, ControlError> {
        if self.dt_s.is_some() {
            return Err(ControlError::InvalidParameter {
                what: "discretize_zoh requires a continuous-time LinearModel",
            });
        }
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "sample period dt_s must be finite and positive",
            });
        }
        let n = self.state_dim();
        let m = self.input_dim();
        let mut block = DenseMat::zeros(n + m, n + m);
        block.set_submatrix(0, 0, &self.a.scale(dt_s));
        block.set_submatrix(0, n, &self.b.scale(dt_s));
        let e = expm(&block)?;
        Ok(Self {
            a: e.submatrix(0, 0, n, n),
            b: e.submatrix(0, n, n, m),
            c: self.c.clone(),
            d: self.d.clone(),
            x_eq: self.x_eq.clone(),
            u_eq: self.u_eq.clone(),
            y_eq: self.y_eq.clone(),
            dt_s: Some(dt_s),
            equilibrium_residual: self.equilibrium_residual * dt_s,
        })
    }

    /// Bilinear (Tustin) discretization of a continuous-time state-space system over `dt_s`:
    /// `s = (2/dt) (z - 1) / (z + 1)`.
    ///
    /// # Errors
    /// [`ControlError::InvalidParameter`] if already discrete or `dt_s <= 0`, or
    /// [`ControlError::NumericalRange`] if `I - (dt/2) A` is singular.
    pub fn discretize_tustin(&self, dt_s: f64) -> Result<Self, ControlError> {
        if self.dt_s.is_some() {
            return Err(ControlError::InvalidParameter {
                what: "discretize_tustin requires a continuous-time LinearModel",
            });
        }
        if !(dt_s.is_finite() && dt_s > 0.0) {
            return Err(ControlError::InvalidParameter {
                what: "sample period dt_s must be finite and positive",
            });
        }
        let n = self.state_dim();
        let eye = DenseMat::eye(n);
        let half_dt = 0.5 * dt_s;
        let m_minus = eye.sub(&self.a.scale(half_dt))?;
        let m_plus = eye.add(&self.a.scale(half_dt))?;
        let ad = solve_lu(&m_minus, &m_plus)?;
        let bd = solve_lu(&m_minus, &self.b.scale(dt_s))?;
        // Tustin output equations:
        //   x_k_bar = x_k + (dt/2) (A x_k + B u_k) => x_k = (I - (dt/2)A)^-1 (...)
        // Standard state-space realization:
        //   z_k+1 = Ad z_k + Bd u_k,  y_k = C (I - (dt/2)A)^-1 z_k + (D + (dt/2) C (I - (dt/2)A)^-1 B) u_k
        // Using sqrt(dt) scaling on B/C keeps Bd/Cd balanced.
        let m_inv = invert(&m_minus)?;
        let cd = self.c.mul(&m_inv)?;
        let dd = self
            .d
            .add(&self.c.mul(&m_inv)?.mul(&self.b.scale(half_dt))?)?;
        Ok(Self {
            a: ad,
            b: bd,
            c: cd,
            d: dd,
            x_eq: self.x_eq.clone(),
            u_eq: self.u_eq.clone(),
            y_eq: self.y_eq.clone(),
            dt_s: Some(dt_s),
            equilibrium_residual: self.equilibrium_residual * dt_s,
        })
    }
}

/// Linearize continuous-time nonlinear dynamics `xdot = f(x, u)` and output `y = h(x, u)`
/// around operating point `(x_eq, u_eq)` using central differences.
///
/// # Errors
/// Propagates callback errors or [`ControlError::InvalidParameter`] on invalid dimensions/steps.
pub fn linearize_continuous<F, H>(
    mut dynamics: F,
    mut output: H,
    x_eq: &[f64],
    u_eq: &[f64],
    step_rel: f64,
) -> Result<LinearModel, ControlError>
where
    F: FnMut(&[f64], &[f64]) -> Result<Vec<f64>, ControlError>,
    H: FnMut(&[f64], &[f64]) -> Result<Vec<f64>, ControlError>,
{
    if !(step_rel.is_finite() && step_rel > 0.0 && step_rel < 1e-1) {
        return Err(ControlError::InvalidParameter {
            what: "linearization step_rel must lie in (0, 0.1)",
        });
    }
    let n = x_eq.len();
    let m = u_eq.len();
    let f0 = dynamics(x_eq, u_eq)?;
    let y_eq = output(x_eq, u_eq)?;
    if f0.len() != n {
        return Err(ControlError::InvalidParameter {
            what: "dynamics vector length must match state dimension",
        });
    }
    let p = y_eq.len();
    let eq_res = f0.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);

    let mut a = DenseMat::zeros(n, n);
    let mut b = DenseMat::zeros(n, m);
    let mut c = DenseMat::zeros(p, n);
    let mut d = DenseMat::zeros(p, m);

    let mut x_buf = x_eq.to_vec();
    for j in 0..n {
        let eps = step_rel * x_eq[j].abs().max(1.0);
        x_buf[j] = x_eq[j] + eps;
        let fp = dynamics(&x_buf, u_eq)?;
        let yp = output(&x_buf, u_eq)?;
        x_buf[j] = x_eq[j] - eps;
        let fm = dynamics(&x_buf, u_eq)?;
        let ym = output(&x_buf, u_eq)?;
        x_buf[j] = x_eq[j];
        let inv2 = 0.5 / eps;
        for i in 0..n {
            a.set(i, j, (fp[i] - fm[i]) * inv2);
        }
        for i in 0..p {
            c.set(i, j, (yp[i] - ym[i]) * inv2);
        }
    }

    let mut u_buf = u_eq.to_vec();
    for j in 0..m {
        let eps = step_rel * u_eq[j].abs().max(1.0);
        u_buf[j] = u_eq[j] + eps;
        let fp = dynamics(x_eq, &u_buf)?;
        let yp = output(x_eq, &u_buf)?;
        u_buf[j] = u_eq[j] - eps;
        let fm = dynamics(x_eq, &u_buf)?;
        let ym = output(x_eq, &u_buf)?;
        u_buf[j] = u_eq[j];
        let inv2 = 0.5 / eps;
        for i in 0..n {
            b.set(i, j, (fp[i] - fm[i]) * inv2);
        }
        for i in 0..p {
            d.set(i, j, (yp[i] - ym[i]) * inv2);
        }
    }

    if !(a.is_finite() && b.is_finite() && c.is_finite() && d.is_finite()) {
        return Err(ControlError::NumericalRange {
            what: "non-finite Jacobian entry during continuous linearization",
        });
    }
    Ok(LinearModel {
        a,
        b,
        c,
        d,
        x_eq: x_eq.to_vec(),
        u_eq: u_eq.to_vec(),
        y_eq,
        dt_s: None,
        equilibrium_residual: eq_res,
    })
}

/// Linearize discrete-time nonlinear step map `x_{k+1} = step(x_k, u_k)` and output
/// `y_k = h(x_k, u_k)` around operating point `(x_eq, u_eq)` over sample period `dt_s`.
///
/// # Errors
/// Propagates callback errors or [`ControlError::InvalidParameter`] on invalid inputs.
pub fn linearize_discrete<F, H>(
    mut step: F,
    mut output: H,
    x_eq: &[f64],
    u_eq: &[f64],
    dt_s: f64,
    step_rel: f64,
) -> Result<LinearModel, ControlError>
where
    F: FnMut(&[f64], &[f64]) -> Result<Vec<f64>, ControlError>,
    H: FnMut(&[f64], &[f64]) -> Result<Vec<f64>, ControlError>,
{
    if !(dt_s.is_finite() && dt_s > 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "discrete linearization requires positive finite dt_s",
        });
    }
    let mut model = linearize_continuous(&mut step, &mut output, x_eq, u_eq, step_rel)?;
    let x_next_eq = step(x_eq, u_eq)?;
    let eq_res = x_next_eq
        .iter()
        .zip(x_eq)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    model.dt_s = Some(dt_s);
    model.equilibrium_residual = eq_res;
    Ok(model)
}

/// Extract the exact port input-to-output Jacobian `J_port = d(outputs)/d(inputs)`
/// of any [`PortTangent`] component at `(state, inputs, dt_s)` by querying its
/// native `jvp` implementation along each input basis direction.
///
/// The returned matrix has shape `(n_out x n_in)` where `n_in` and `n_out` are
/// summed from `component.ports()`.
///
/// # Errors
/// [`ControlError::InvalidParameter`] if `inputs` length mismatches declared ports
/// or `dt_s <= 0`; [`ControlError::NumericalRange`] if the component returns an
/// error or non-finite tangent.
#[cfg(feature = "component")]
pub fn port_jacobian_via_jvp<C: PortTangent>(
    component: &C,
    state: &C::State,
    dt_s: f64,
    inputs: &[f64],
    cx: &Cx<'_>,
) -> Result<DenseMat, ControlError> {
    if !(dt_s.is_finite() && dt_s > 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "port_jacobian_via_jvp requires positive finite dt_s",
        });
    }
    let n_in: usize = component.ports().iter().map(PortSpec::input_width).sum();
    let n_out: usize = component.ports().iter().map(PortSpec::output_width).sum();
    if n_in == 0 || n_out == 0 || inputs.len() != n_in {
        return Err(ControlError::InvalidParameter {
            what: "component port input length mismatch for JVP Jacobian extraction",
        });
    }
    if !inputs.iter().all(|v| v.is_finite()) {
        return Err(ControlError::InvalidParameter {
            what: "component operating-point inputs must be finite",
        });
    }
    let mut jac = DenseMat::zeros(n_out, n_in);
    let mut d_in = vec![0.0_f64; n_in];
    let mut d_out = vec![0.0_f64; n_out];
    for j in 0..n_in {
        d_in[j] = 1.0;
        d_out.fill(0.0);
        component
            .jvp(state, dt_s, inputs, &d_in, &mut d_out, cx)
            .map_err(|_| ControlError::NumericalRange {
                what: "component PortTangent::jvp failed during operating-point linearization",
            })?;
        for (i, &val) in d_out.iter().enumerate() {
            if !val.is_finite() {
                return Err(ControlError::NumericalRange {
                    what: "component PortTangent::jvp produced non-finite derivative",
                });
            }
            jac.set(i, j, val);
        }
        d_in[j] = 0.0;
    }
    Ok(jac)
}

/// Linearize a [`PortTangent`] component at an operating point `(state_eq, inputs_eq)`
/// over sample period `dt_s`, using the component's own [`PortTangent::jvp`] for the
/// exact input-to-output Jacobian `D` and [`fs_ports::component::Component::propose`]
/// for state transition sensitivities `(A, B, C)`.
///
/// The caller supplies `state_to_vec` / `vec_to_state` to project the component's
/// typed state into the contiguous `n`-dimensional linearization coordinates, and
/// `input_indices` to select which port-input channels are controlled inputs `u`
/// (holding all remaining port inputs fixed at `inputs_eq`).
///
/// # Errors
/// [`ControlError::InvalidParameter`] on invalid dimensions/indices, or
/// [`ControlError::NumericalRange`] if `propose` refuses/shortens the step or
/// produces non-finite entries.
#[cfg(feature = "component")]
#[allow(clippy::too_many_arguments)]
pub fn linearize_component_with_jvp<C, ToVec, FromVec>(
    component: &C,
    state_eq: &C::State,
    inputs_eq: &[f64],
    input_indices: &[usize],
    dt_s: f64,
    step_rel: f64,
    cx: &Cx<'_>,
    mut state_to_vec: ToVec,
    mut vec_to_state: FromVec,
) -> Result<LinearModel, ControlError>
where
    C: PortTangent,
    C::State: Clone,
    ToVec: FnMut(&C::State) -> Vec<f64>,
    FromVec: FnMut(&[f64]) -> Result<C::State, ControlError>,
{
    if !(dt_s.is_finite() && dt_s > 0.0 && step_rel.is_finite() && step_rel > 0.0) {
        return Err(ControlError::InvalidParameter {
            what: "linearize_component_with_jvp requires positive finite dt_s and step_rel",
        });
    }
    let n_in_total: usize = component.ports().iter().map(PortSpec::input_width).sum();
    let p: usize = component.ports().iter().map(PortSpec::output_width).sum();
    if inputs_eq.len() != n_in_total || input_indices.is_empty() || p == 0 {
        return Err(ControlError::InvalidParameter {
            what: "invalid port dimensions or empty control input selection",
        });
    }
    if input_indices.iter().any(|&idx| idx >= n_in_total) {
        return Err(ControlError::InvalidParameter {
            what: "input index out of bounds for component ports",
        });
    }

    // 1. Exact D matrix via the component's native PortTangent::jvp.
    let d_full = port_jacobian_via_jvp(component, state_eq, dt_s, inputs_eq, cx)?;
    let m = input_indices.len();
    let mut d = DenseMat::zeros(p, m);
    for (col, &src_col) in input_indices.iter().enumerate() {
        for row in 0..p {
            d.set(row, col, d_full.get(row, src_col));
        }
    }

    // 2. Nominal step at (state_eq, inputs_eq) for equilibrium residual & y_eq.
    let x_eq = state_to_vec(state_eq);
    let n = x_eq.len();
    if n == 0 || !x_eq.iter().all(|v| v.is_finite()) {
        return Err(ControlError::InvalidParameter {
            what: "linearize_component_with_jvp requires non-empty finite state vector",
        });
    }
    let mut next_eq = state_eq.clone();
    let mut y_eq = vec![0.0_f64; p];
    match component.propose(state_eq, dt_s, inputs_eq, &mut next_eq, &mut y_eq, cx) {
        Ok(Proposal::Step(_)) => {}
        _ => {
            return Err(ControlError::NumericalRange {
                what: "component refused nominal linearization step",
            });
        }
    }
    let x_next_eq = state_to_vec(&next_eq);
    let eq_res = x_next_eq
        .iter()
        .zip(&x_eq)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    // 3. State sensitivities A, C via central differences on Component::propose.
    let mut a = DenseMat::zeros(n, n);
    let mut c = DenseMat::zeros(p, n);
    let mut x_buf = x_eq.clone();
    let mut next_p = state_eq.clone();
    let mut next_m = state_eq.clone();
    let mut y_p = vec![0.0_f64; p];
    let mut y_m = vec![0.0_f64; p];
    for j in 0..n {
        let eps = step_rel * x_eq[j].abs().max(1.0);
        x_buf[j] = x_eq[j] + eps;
        let st_p = vec_to_state(&x_buf)?;
        match component.propose(&st_p, dt_s, inputs_eq, &mut next_p, &mut y_p, cx) {
            Ok(Proposal::Step(_)) => {}
            _ => {
                return Err(ControlError::NumericalRange {
                    what: "component refused +state perturbation step",
                });
            }
        }
        let xp = state_to_vec(&next_p);
        x_buf[j] = x_eq[j] - eps;
        let st_m = vec_to_state(&x_buf)?;
        match component.propose(&st_m, dt_s, inputs_eq, &mut next_m, &mut y_m, cx) {
            Ok(Proposal::Step(_)) => {}
            _ => {
                return Err(ControlError::NumericalRange {
                    what: "component refused -state perturbation step",
                });
            }
        }
        let xm = state_to_vec(&next_m);
        x_buf[j] = x_eq[j];
        let inv2 = 0.5 / eps;
        for i in 0..n {
            a.set(i, j, (xp[i] - xm[i]) * inv2);
        }
        for i in 0..p {
            c.set(i, j, (y_p[i] - y_m[i]) * inv2);
        }
    }

    // 4. Input-to-state matrix B via central differences on selected port inputs.
    let mut b = DenseMat::zeros(n, m);
    let mut u_buf = inputs_eq.to_vec();
    let u_eq: Vec<f64> = input_indices.iter().map(|&idx| inputs_eq[idx]).collect();
    for (col, &src_col) in input_indices.iter().enumerate() {
        let eps = step_rel * inputs_eq[src_col].abs().max(1.0);
        u_buf[src_col] = inputs_eq[src_col] + eps;
        match component.propose(state_eq, dt_s, &u_buf, &mut next_p, &mut y_p, cx) {
            Ok(Proposal::Step(_)) => {}
            _ => {
                return Err(ControlError::NumericalRange {
                    what: "component refused +input perturbation step",
                });
            }
        }
        let xp = state_to_vec(&next_p);
        u_buf[src_col] = inputs_eq[src_col] - eps;
        match component.propose(state_eq, dt_s, &u_buf, &mut next_m, &mut y_m, cx) {
            Ok(Proposal::Step(_)) => {}
            _ => {
                return Err(ControlError::NumericalRange {
                    what: "component refused -input perturbation step",
                });
            }
        }
        let xm = state_to_vec(&next_m);
        u_buf[src_col] = inputs_eq[src_col];
        let inv2 = 0.5 / eps;
        for i in 0..n {
            b.set(i, col, (xp[i] - xm[i]) * inv2);
        }
    }

    if !(a.is_finite() && b.is_finite() && c.is_finite() && d.is_finite()) {
        return Err(ControlError::NumericalRange {
            what: "non-finite entry during component JVP linearization",
        });
    }
    Ok(LinearModel {
        a,
        b,
        c,
        d,
        x_eq,
        u_eq,
        y_eq,
        dt_s: Some(dt_s),
        equilibrium_residual: eq_res,
    })
}
