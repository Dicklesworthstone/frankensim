#![forbid(unsafe_code)]
//! Projected-Newton box-constrained SPD quadratic programming (`mju_boxQP`) with
//! incremental rank-1 Cholesky row/column insertion and deletion.
//!
//! Solves:
//!
//! ```text
//! min_x  0.5 * x^T * H * x + g^T * x
//! s.t.   lower[i] <= x[i] <= upper[i]   for i = 0..n
//! ```
//!
//! where `H` is symmetric positive definite (`n × n`, row-major), `lower[i]` may be
//! `-inf` (or `lower = None` for no lower bounds), `upper[i]` may be `+inf` (or
//! `upper = None` for no upper bounds), and `lower[i] == upper[i]` pins variable `i`
//! cleanly without error.
//!
//! # Method (safe-Rust port of MuJoCo `mju_boxQPoption` / `7394a8672`)
//!
//! Each outer iteration partitions coordinates into clamped (binding at a bound with
//! outward gradient, or fixed `lower == upper`) and free subsets:
//! - When the active-set delta is small (`nclamp < old_nfree` and
//!   `nclamp + 2 * nunclamp <= max(2, nfree / 8)`), the lower-triangular Cholesky
//!   factor `R` of `H[free, free]` is maintained in-place via rank-1 Givens/hyperbolic
//!   updates (`chol_delete` in reverse order, `chol_insert` in forward order), falling
//!   back automatically to a full Cholesky refactor if numerical rank degrades.
//! - Computes the exact projected Newton step in the free subspace and runs a
//!   projected Armijo backtracking line search using `||R^T * delta||^2` in `O(nfree^2)`
//!   (closed-form `step * (1 - 0.5 * step) * (-s^T g)` whenever unclipped).
//! - Warmstartable: initializes from caller-provided `x` (clamped into `[lower, upper]`).
//! - Zero warm heap allocations when reusing [`BoxQpWorkspace`].
//! - Strictly deterministic IEEE-754 arithmetic (zero `.mul_add`, zero `HashMap`/`HashSet`).

use core::fmt;
use fs_exec::Cx;
use fs_math::det;

/// Refusal error for [`solve_box_qp`] and [`solve_box_qp_with_cx`].
#[derive(Clone, Debug, PartialEq)]
pub enum BoxQpError {
    /// Problem dimension `n == 0`.
    EmptyProblem,
    /// A required input slice or option contained `NaN` or an invalid infinity.
    NonFiniteInput {
        /// Human-readable field label.
        field: &'static str,
    },
    /// Slice length did not match `n` or `n * n`.
    LengthMismatch {
        /// Human-readable field label.
        field: &'static str,
        /// Expected length.
        expected: usize,
        /// Observed length.
        actual: usize,
    },
    /// Hessian `H` failed symmetry tolerance `|H[i,j] - H[j,i]| > sym_tol * scale`.
    AsymmetricHessian {
        /// Row index.
        row: usize,
        /// Column index.
        col: usize,
        /// Observed asymmetry `|H[row, col] - H[col, row]|`.
        asymmetry: f64,
    },
    /// Lower bound exceeded upper bound (`lower[i] > upper[i]`).
    CrossedBounds {
        /// Coordinate index.
        index: usize,
        /// Lower bound.
        lower: f64,
        /// Upper bound.
        upper: f64,
    },
    /// Solver option lay outside its valid mathematical domain.
    InvalidOption {
        /// Option name.
        field: &'static str,
    },
    /// Cooperative cancellation requested via [`Cx::checkpoint`].
    Cancelled,
}

impl fmt::Display for BoxQpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyProblem => f.write_str("box QP problem size n must be positive"),
            Self::NonFiniteInput { field } => write!(f, "box QP input `{field}` is non-finite"),
            Self::LengthMismatch {
                field,
                expected,
                actual,
            } => write!(
                f,
                "box QP `{field}` length mismatch: expected {expected}, got {actual}"
            ),
            Self::AsymmetricHessian {
                row,
                col,
                asymmetry,
            } => write!(
                f,
                "box QP Hessian is asymmetric at ({row}, {col}): |H_ij - H_ji| = {asymmetry:.3e}"
            ),
            Self::CrossedBounds {
                index,
                lower,
                upper,
            } => write!(
                f,
                "box QP crossed bounds at index {index}: lower {lower} > upper {upper}"
            ),
            Self::InvalidOption { field } => write!(f, "box QP invalid option `{field}`"),
            Self::Cancelled => f.write_str("box QP solve cancelled via Cx"),
        }
    }
}

impl std::error::Error for BoxQpError {}

/// Termination status of [`solve_box_qp`] (mirrors MuJoCo `mjtStatusBoxQP`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BoxQpStatus {
    /// Hessian restricted to the free subspace was not strictly positive definite.
    NotSpd,
    /// Newton direction failed the descent test (`s^T g >= 0`).
    NoDescent,
    /// Reached `options.max_iter` without meeting `min_grad_sq`.
    MaxIter,
    /// Projected Armijo line search reached `options.min_step`.
    MaxLineSearchIter,
    /// Free-subspace squared gradient norm satisfied `||g_free||^2 <= min_grad_sq`.
    TolGrad,
    /// No coordinates clamped; exact unconstrained Newton optimum reached.
    Unbounded,
    /// All coordinates clamped at optimal bounds (`nfree == 0`).
    AllClamped,
}

impl BoxQpStatus {
    /// Returns `true` when the solver reached a certified KKT stationary point.
    #[must_use]
    pub const fn is_converged(self) -> bool {
        matches!(self, Self::TolGrad | Self::Unbounded | Self::AllClamped)
    }
}

/// Tuning knobs for [`solve_box_qp`] (defaults match MuJoCo `mju_boxQP`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxQpOptions {
    /// Maximum projected-Newton outer iterations (default `100`).
    pub max_iter: usize,
    /// Stopping threshold on squared free-subspace gradient norm `||g_free||^2` (default `1e-16`).
    pub min_grad_sq: f64,
    /// Line-search step shrink factor in `(0, 1)` (default `0.5`).
    pub backtrack: f64,
    /// Minimum Armijo line-search step before reporting `MaxLineSearchIter` (default `1e-22`).
    pub min_step: f64,
    /// Armijo sufficient-decrease fraction in `(0, 1)` (default `0.1`).
    pub armijo: f64,
    /// Minimum positive Cholesky diagonal pivot squared `diag >= min_pivot` (default `1e-15`).
    pub min_pivot: f64,
    /// Relative Hessian symmetry tolerance (default `1e-12`).
    pub symmetry_tol: f64,
}

impl Default for BoxQpOptions {
    fn default() -> Self {
        Self {
            max_iter: 100,
            min_grad_sq: 1.0e-16,
            backtrack: 0.5,
            min_step: 1.0e-22,
            armijo: 0.1,
            min_pivot: 1.0e-15,
            symmetry_tol: 1.0e-12,
        }
    }
}

impl BoxQpOptions {
    /// Validate option ranges.
    pub fn validate(self) -> Result<(), BoxQpError> {
        if self.max_iter == 0 {
            return Err(BoxQpError::InvalidOption { field: "max_iter" });
        }
        if !self.min_grad_sq.is_finite() || self.min_grad_sq < 0.0 {
            return Err(BoxQpError::InvalidOption {
                field: "min_grad_sq",
            });
        }
        if !self.backtrack.is_finite() || !(self.backtrack > 0.0 && self.backtrack < 1.0) {
            return Err(BoxQpError::InvalidOption { field: "backtrack" });
        }
        if !self.min_step.is_finite() || self.min_step <= 0.0 || self.min_step > 1.0 {
            return Err(BoxQpError::InvalidOption { field: "min_step" });
        }
        if !self.armijo.is_finite() || !(self.armijo > 0.0 && self.armijo < 1.0) {
            return Err(BoxQpError::InvalidOption { field: "armijo" });
        }
        if !self.min_pivot.is_finite() || self.min_pivot <= 0.0 {
            return Err(BoxQpError::InvalidOption { field: "min_pivot" });
        }
        if !self.symmetry_tol.is_finite() || self.symmetry_tol < 0.0 {
            return Err(BoxQpError::InvalidOption {
                field: "symmetry_tol",
            });
        }
        Ok(())
    }
}

/// Diagnostic summary returned by [`solve_box_qp`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxQpReport {
    /// Termination status.
    pub status: BoxQpStatus,
    /// Number of outer projected-Newton iterations executed.
    pub iterations: usize,
    /// Number of full Cholesky factorizations performed.
    pub factorizations: usize,
    /// Number of incremental rank-1 Cholesky deletions (`chol_delete`) applied.
    pub rank1_deletes: usize,
    /// Number of incremental rank-1 Cholesky insertions (`chol_insert`) applied.
    pub rank1_inserts: usize,
    /// Final free-subspace dimension.
    pub nfree: usize,
    /// Final quadratic objective `0.5 * x^T * H * x + g^T * x`.
    pub objective: f64,
    /// Final squared free-subspace gradient norm `||g_free||^2`.
    pub free_grad_norm_sq: f64,
}

/// Reusable caller-owned scratch eliminating heap allocations on warm [`solve_box_qp`] calls.
#[derive(Clone, Debug, Default)]
pub struct BoxQpWorkspace {
    chol_r: Vec<f64>,
    grad: Vec<f64>,
    search: Vec<f64>,
    candidate: Vec<f64>,
    temp: Vec<f64>,
    clamped: Vec<bool>,
    old_clamped: Vec<bool>,
    index: Vec<usize>,
    last_nfree: usize,
}

impl BoxQpWorkspace {
    /// Pre-allocate workspace storage for problems up to dimension `max_n`.
    #[must_use]
    pub fn new(max_n: usize) -> Self {
        let mut ws = Self::default();
        ws.ensure_capacity(max_n);
        ws
    }

    /// Grow internal buffers if needed to accommodate dimension `n`.
    pub fn ensure_capacity(&mut self, n: usize) {
        let nn = n.saturating_mul(n);
        if self.chol_r.len() < nn {
            self.chol_r.resize(nn, 0.0);
        }
        if self.grad.len() < n {
            self.grad.resize(n, 0.0);
            self.search.resize(n, 0.0);
            self.candidate.resize(n, 0.0);
            self.temp.resize(n, 0.0);
            self.clamped.resize(n, false);
            self.old_clamped.resize(n, false);
            self.index.resize(n, 0);
        }
    }

    /// Borrow the active free-variable index map from the most recent solve (length `report.nfree`).
    #[must_use]
    pub fn free_indices(&self) -> &[usize] {
        &self.index[..self.last_nfree]
    }

    /// Borrow the lower-triangular Cholesky factor `R` (`R * R^T = H[free, free]`, stride `nfree`)
    /// from the most recent solve.
    #[must_use]
    pub fn chol_factor(&self) -> &[f64] {
        &self.chol_r[..self.last_nfree * self.last_nfree]
    }

    /// Safe pointer-and-capacity fingerprint proving zero warm heap allocations.
    #[must_use]
    pub fn allocation_fingerprint(&self) -> [usize; 16] {
        [
            self.chol_r.as_ptr() as usize,
            self.chol_r.capacity(),
            self.grad.as_ptr() as usize,
            self.grad.capacity(),
            self.search.as_ptr() as usize,
            self.search.capacity(),
            self.candidate.as_ptr() as usize,
            self.candidate.capacity(),
            self.temp.as_ptr() as usize,
            self.temp.capacity(),
            self.clamped.as_ptr() as usize,
            self.clamped.capacity(),
            self.old_clamped.as_ptr() as usize,
            self.old_clamped.capacity(),
            self.index.as_ptr() as usize,
            self.index.capacity(),
        ]
    }
}

/// Solve the SPD box-constrained QP `min 0.5 * x^T * H * x + g^T * x` subject to
/// `lower <= x <= upper`, starting from the warmstart guess in `x` and writing the
/// solution back into `x`.
///
/// Performs zero heap allocations when `ws` is already sized for `n = g.len()`.
///
/// # Errors
/// Refuses empty problems, mismatched slice lengths, non-finite inputs, asymmetric `H`,
/// crossed bounds (`lower[i] > upper[i]`), or invalid options.
pub fn solve_box_qp(
    h: &[f64],
    g: &[f64],
    lower: Option<&[f64]>,
    upper: Option<&[f64]>,
    options: BoxQpOptions,
    x: &mut [f64],
    ws: &mut BoxQpWorkspace,
) -> Result<BoxQpReport, BoxQpError> {
    solve_box_qp_core(h, g, lower, upper, options, x, ws, None)
}

/// Cancellable variant of [`solve_box_qp`] polling `cx.checkpoint()` on every outer
/// projected-Newton iteration.
///
/// # Errors
/// Returns [`BoxQpError::Cancelled`] if `cx` is cancelled, plus all validation errors of
/// [`solve_box_qp`].
#[allow(clippy::too_many_arguments)]
pub fn solve_box_qp_with_cx(
    h: &[f64],
    g: &[f64],
    lower: Option<&[f64]>,
    upper: Option<&[f64]>,
    options: BoxQpOptions,
    x: &mut [f64],
    ws: &mut BoxQpWorkspace,
    cx: &Cx<'_>,
) -> Result<BoxQpReport, BoxQpError> {
    solve_box_qp_core(h, g, lower, upper, options, x, ws, Some(cx))
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn solve_box_qp_core(
    h: &[f64],
    g: &[f64],
    lower: Option<&[f64]>,
    upper: Option<&[f64]>,
    options: BoxQpOptions,
    x: &mut [f64],
    ws: &mut BoxQpWorkspace,
    cx: Option<&Cx<'_>>,
) -> Result<BoxQpReport, BoxQpError> {
    options.validate()?;
    let n = g.len();
    if n == 0 {
        return Err(BoxQpError::EmptyProblem);
    }
    let nn = n.checked_mul(n).ok_or(BoxQpError::LengthMismatch {
        field: "H",
        expected: usize::MAX,
        actual: h.len(),
    })?;
    if h.len() != nn {
        return Err(BoxQpError::LengthMismatch {
            field: "H",
            expected: nn,
            actual: h.len(),
        });
    }
    if x.len() != n {
        return Err(BoxQpError::LengthMismatch {
            field: "x",
            expected: n,
            actual: x.len(),
        });
    }
    if let Some(lo) = lower
        && lo.len() != n
    {
        return Err(BoxQpError::LengthMismatch {
            field: "lower",
            expected: n,
            actual: lo.len(),
        });
    }
    if let Some(hi) = upper
        && hi.len() != n
    {
        return Err(BoxQpError::LengthMismatch {
            field: "upper",
            expected: n,
            actual: hi.len(),
        });
    }

    // Validate finiteness, Hessian symmetry, and bound consistency up front.
    let mut h_scale = 1.0_f64;
    for &v in h {
        if !v.is_finite() {
            return Err(BoxQpError::NonFiniteInput { field: "H" });
        }
        h_scale = h_scale.max(v.abs());
    }
    for &v in g {
        if !v.is_finite() {
            return Err(BoxQpError::NonFiniteInput { field: "g" });
        }
    }
    for &v in x.iter() {
        if !v.is_finite() {
            return Err(BoxQpError::NonFiniteInput { field: "x" });
        }
    }
    let sym_limit = options.symmetry_tol * h_scale;
    for i in 0..n {
        for j in (i + 1)..n {
            let diff = (h[i * n + j] - h[j * n + i]).abs();
            if diff > sym_limit {
                return Err(BoxQpError::AsymmetricHessian {
                    row: i,
                    col: j,
                    asymmetry: diff,
                });
            }
        }
    }
    if let Some(lo) = lower {
        for &v in lo {
            if v.is_nan() || v == f64::INFINITY {
                return Err(BoxQpError::NonFiniteInput { field: "lower" });
            }
        }
    }
    if let Some(hi) = upper {
        for &v in hi {
            if v.is_nan() || v == f64::NEG_INFINITY {
                return Err(BoxQpError::NonFiniteInput { field: "upper" });
            }
        }
    }
    if let (Some(lo), Some(hi)) = (lower, upper) {
        for i in 0..n {
            if lo[i] > hi[i] {
                return Err(BoxQpError::CrossedBounds {
                    index: i,
                    lower: lo[i],
                    upper: hi[i],
                });
            }
        }
    }

    ws.ensure_capacity(n);
    ws.last_nfree = 0;

    let has_any_bound = lower.is_some_and(|lo| lo.iter().any(|&v| v > f64::NEG_INFINITY))
        || upper.is_some_and(|hi| hi.iter().any(|&v| v < f64::INFINITY));

    // Unbounded fast path: exact unconstrained Newton step.
    if !has_any_bound {
        if let Some(c) = cx
            && c.checkpoint().is_err()
        {
            return Err(BoxQpError::Cancelled);
        }
        for i in 0..n {
            for j in 0..=i {
                ws.chol_r[i * n + j] = 0.5 * (h[i * n + j] + h[j * n + i]);
            }
            ws.index[i] = i;
        }
        let rank = chol_factor(&mut ws.chol_r, n, options.min_pivot);
        if rank != n {
            ws.last_nfree = 0;
            return Ok(BoxQpReport {
                status: BoxQpStatus::NotSpd,
                iterations: 0,
                factorizations: 1,
                rank1_deletes: 0,
                rank1_inserts: 0,
                nfree: n,
                objective: f64::NAN,
                free_grad_norm_sq: f64::NAN,
            });
        }
        chol_solve(&ws.chol_r, g, &mut ws.temp, n);
        let mut obj = 0.0;
        for i in 0..n {
            x[i] = -ws.temp[i];
            obj += x[i] * g[i];
        }
        obj *= 0.5;
        ws.last_nfree = n;
        return Ok(BoxQpReport {
            status: BoxQpStatus::Unbounded,
            iterations: 0,
            factorizations: 1,
            rank1_deletes: 0,
            rank1_inserts: 0,
            nfree: n,
            objective: obj,
            free_grad_norm_sq: 0.0,
        });
    }

    // Clamp warmstart guess into the feasible box.
    for i in 0..n {
        let mut xi = x[i];
        if let Some(lo) = lower
            && xi < lo[i]
        {
            xi = lo[i];
        }
        if let Some(hi) = upper
            && xi > hi[i]
        {
            xi = hi[i];
        }
        x[i] = xi;
    }

    let mut status = BoxQpStatus::NoDescent;
    let mut nfree = n;
    let mut factorizations = 0usize;
    let mut rank1_deletes = 0usize;
    let mut rank1_inserts = 0usize;
    let mut value = 0.0_f64;
    let mut norm2 = 0.0_f64;
    let mut iter = 0usize;

    while iter < options.max_iter {
        if let Some(c) = cx
            && c.checkpoint().is_err()
        {
            return Err(BoxQpError::Cancelled);
        }

        // Gradient `grad = H * x + g` and initial objective.
        mul_sym_vec(&mut ws.grad[..n], h, x, n);
        if iter == 0 {
            value = 0.5 * plain_dot(&x[..n], &ws.grad[..n]) + plain_dot(&x[..n], g);
        }
        for i in 0..n {
            ws.grad[i] += g[i];
        }
        let old_value = value;

        // Partition into clamped vs free sets.
        let old_nfree = nfree;
        nfree = 0;
        for i in 0..n {
            let fixed = match (lower, upper) {
                (Some(lo), Some(hi)) => lo[i] == hi[i],
                _ => false,
            };
            let at_lo = lower.is_some_and(|lo| x[i] == lo[i] && ws.grad[i] > 0.0);
            let at_hi = upper.is_some_and(|hi| x[i] == hi[i] && ws.grad[i] < 0.0);
            let is_clamped = fixed || at_lo || at_hi;
            ws.clamped[i] = is_clamped;
            if !is_clamped {
                nfree += 1;
            }
        }

        if nfree == 0 {
            status = BoxQpStatus::AllClamped;
            norm2 = 0.0;
            ws.last_nfree = 0;
            break;
        }

        // Update Cholesky factor incrementally or perform full refactor.
        let mut rank = nfree;
        let mut factorize = iter == 0;
        if iter > 0 {
            let mut nclamp = 0usize;
            let mut nunclamp = 0usize;
            for i in 0..n {
                if ws.clamped[i] && !ws.old_clamped[i] {
                    nclamp += 1;
                } else if !ws.clamped[i] && ws.old_clamped[i] {
                    nunclamp += 1;
                }
            }
            if nclamp + nunclamp > 0 {
                let threshold = 2usize.max(nfree / 8);
                if nclamp < old_nfree && nclamp + 2 * nunclamp <= threshold {
                    let mut m = old_nfree;
                    let mut rank_ok = true;

                    // Delete newly clamped coordinates in reverse free-index order.
                    for p in (0..m).rev() {
                        if ws.clamped[ws.index[p]] {
                            if chol_delete(&mut ws.chol_r, &mut ws.temp, m, p, options.min_pivot)
                                != m - 1
                            {
                                rank_ok = false;
                                break;
                            }
                            for j in p..(m - 1) {
                                ws.index[j] = ws.index[j + 1];
                            }
                            m -= 1;
                            rank1_deletes += 1;
                        }
                    }

                    // Insert newly unclamped coordinates in ascending coordinate order.
                    if nunclamp > 0 && rank_ok {
                        let mut p = 0usize;
                        for i in 0..n {
                            if !ws.clamped[i] {
                                if ws.old_clamped[i] {
                                    let inserted = chol_insert(
                                        &mut ws.chol_r,
                                        &mut ws.temp,
                                        &mut ws.search,
                                        h,
                                        n,
                                        &ws.index,
                                        m,
                                        p,
                                        i,
                                        options.min_pivot,
                                    );
                                    if inserted != Some(m + 1) {
                                        rank_ok = false;
                                        break;
                                    }
                                    for j in (p + 1..=m).rev() {
                                        ws.index[j] = ws.index[j - 1];
                                    }
                                    ws.index[p] = i;
                                    m += 1;
                                    rank1_inserts += 1;
                                }
                                p += 1;
                            }
                        }
                    }

                    if !rank_ok {
                        factorize = true;
                    }
                } else {
                    factorize = true;
                }
            }
        }

        if factorize {
            let mut j = 0usize;
            for i in 0..n {
                if !ws.clamped[i] {
                    ws.index[j] = i;
                    j += 1;
                }
            }
            for r in 0..nfree {
                let ir = ws.index[r];
                for c in 0..=r {
                    let ic = ws.index[c];
                    ws.chol_r[r * nfree + c] = 0.5 * (h[ir * n + ic] + h[ic * n + ir]);
                }
            }
            rank = chol_factor(&mut ws.chol_r, nfree, options.min_pivot);
            factorizations += 1;
        }

        ws.old_clamped[..n].copy_from_slice(&ws.clamped[..n]);
        ws.last_nfree = nfree;

        if rank != nfree {
            status = BoxQpStatus::NotSpd;
            break;
        }

        // Check free-subspace gradient norm.
        norm2 = 0.0;
        for i in 0..nfree {
            let gi = ws.grad[ws.index[i]];
            ws.temp[i] = gi;
            norm2 += gi * gi;
        }
        if norm2 <= options.min_grad_sq {
            status = if nfree == n {
                BoxQpStatus::Unbounded
            } else {
                BoxQpStatus::TolGrad
            };
            break;
        }

        // Solve `H[free, free] * temp = grad_free` via cached lower-triangular Cholesky `R`.
        chol_solve_in_place(&ws.chol_r, &mut ws.temp, nfree);
        let mut sdotg = 0.0;
        for i in 0..nfree {
            let si = -ws.temp[i];
            ws.search[i] = si;
            sdotg += si * ws.grad[ws.index[i]];
        }
        if !(sdotg < 0.0) {
            status = BoxQpStatus::NoDescent;
            break;
        }

        // Projected Armijo backtracking line search in the free subspace.
        let mut step = 1.0_f64;
        let mut accepted = false;
        loop {
            let mut clipped = false;
            for i in 0..nfree {
                let idx = ws.index[i];
                let mut c = x[idx] + step * ws.search[i];
                if let Some(lo) = lower
                    && c < lo[idx]
                {
                    c = lo[idx];
                    clipped = true;
                }
                if let Some(hi) = upper
                    && c > hi[idx]
                {
                    c = hi[idx];
                    clipped = true;
                }
                ws.candidate[i] = c;
            }

            let reduction = if !clipped {
                -step * (1.0 - 0.5 * step) * sdotg
            } else {
                for v in &mut ws.temp[..nfree] {
                    *v = 0.0;
                }
                let mut ddotg = 0.0;
                for i in 0..nfree {
                    let idx = ws.index[i];
                    let di = ws.candidate[i] - x[idx];
                    if di != 0.0 {
                        ddotg += di * ws.grad[idx];
                        let row = &ws.chol_r[i * nfree..i * nfree + i + 1];
                        for (dst, &r_ik) in ws.temp[..=i].iter_mut().zip(row) {
                            *dst += di * r_ik;
                        }
                    }
                }
                let r_norm_sq = plain_dot(&ws.temp[..nfree], &ws.temp[..nfree]);
                -ddotg - 0.5 * r_norm_sq
            };

            let cand_value = old_value - reduction;
            let improvement = -reduction / (step * sdotg);
            if improvement >= options.armijo {
                value = cand_value;
                accepted = true;
                break;
            }
            step *= options.backtrack;
            if step < options.min_step {
                status = BoxQpStatus::MaxLineSearchIter;
                break;
            }
        }

        if !accepted {
            break;
        }
        for i in 0..nfree {
            x[ws.index[i]] = ws.candidate[i];
        }
        iter += 1;
    }

    if iter >= options.max_iter && status == BoxQpStatus::NoDescent {
        status = BoxQpStatus::MaxIter;
    }

    Ok(BoxQpReport {
        status,
        iterations: iter,
        factorizations,
        rank1_deletes,
        rank1_inserts,
        nfree,
        objective: value,
        free_grad_norm_sq: norm2,
    })
}

// ---------------------------------------------------------------------------
// Dense lower-triangular Cholesky + rank-1 incremental insert/delete kernels
// ---------------------------------------------------------------------------

#[inline]
fn plain_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for (&x, &y) in a.iter().zip(b) {
        s += x * y;
    }
    s
}

/// Symmetric matrix-vector product `res = 0.5 * (H + H^T) * vec`, matching the
/// exact symmetrized Hessian factored by `chol_factor` and `chol_insert`.
fn mul_sym_vec(res: &mut [f64], h: &[f64], vec: &[f64], n: usize) {
    for i in 0..n {
        let mut s = h[i * n + i] * vec[i];
        let vi = vec[i];
        for k in 0..i {
            let hij = 0.5 * (h[i * n + k] + h[k * n + i]);
            s += hij * vec[k];
            if vi != 0.0 {
                res[k] += hij * vi;
            }
        }
        res[i] = s;
    }
}

/// In-place lower-triangular Cholesky `A = L * L^T` (stride `n`), returning rank (`n` iff SPD).
fn chol_factor(l: &mut [f64], n: usize, min_pivot: f64) -> usize {
    let mut rank = n;
    for j in 0..n {
        let row_j = j * n;
        let mut tmp = l[row_j + j];
        for k in 0..j {
            let ljk = l[row_j + k];
            tmp -= ljk * ljk;
        }
        if !(tmp >= min_pivot) {
            l[row_j + j] = det::sqrt(min_pivot);
            rank -= 1;
            continue;
        }
        let ljj = det::sqrt(tmp);
        l[row_j + j] = ljj;
        let inv_ljj = 1.0 / ljj;
        for i in (j + 1)..n {
            let row_i = i * n;
            let mut sum = l[row_i + j];
            for k in 0..j {
                sum -= l[row_i + k] * l[row_j + k];
            }
            l[row_i + j] = sum * inv_ljj;
        }
    }
    rank
}

/// Solve `L * L^T * out = rhs` using lower-triangular factor `L` (stride `n`).
fn chol_solve(l: &[f64], rhs: &[f64], out: &mut [f64], n: usize) {
    out[..n].copy_from_slice(&rhs[..n]);
    chol_solve_in_place(l, out, n);
}

/// Solve `L * L^T * x = x` in place using lower-triangular factor `L` (stride `n`).
fn chol_solve_in_place(l: &[f64], x: &mut [f64], n: usize) {
    // Forward substitution: L * y = b.
    for i in 0..n {
        let row = i * n;
        let mut sum = x[i];
        for j in 0..i {
            sum -= l[row + j] * x[j];
        }
        x[i] = sum / l[row + i];
    }
    // Backward substitution: L^T * u = y.
    for i in (0..n).rev() {
        let mut sum = x[i];
        for j in (i + 1)..n {
            sum -= l[j * n + i] * x[j];
        }
        x[i] = sum / l[i * n + i];
    }
}

/// Rank-1 Cholesky update (`flg_plus = true`: `L L^T + x x^T`) or downdate
/// (`flg_plus = false`: `L L^T - x x^T`) in place, returning effective rank.
fn chol_update(l: &mut [f64], x: &mut [f64], n: usize, flg_plus: bool, min_pivot: f64) -> usize {
    let mut rank = n;
    for k in 0..n {
        let xk = x[k];
        if xk == 0.0 {
            continue;
        }
        let lkk = l[k * n + k];
        let tmp = if flg_plus {
            lkk * lkk + xk * xk
        } else {
            lkk * lkk - xk * xk
        };
        let clamped = if tmp >= min_pivot {
            tmp
        } else {
            rank -= 1;
            min_pivot
        };
        let r = det::sqrt(clamped);
        let c = r / lkk;
        let inv_c = 1.0 / c;
        let s = xk / lkk;
        let ss = if flg_plus { s } else { -s };
        l[k * n + k] = r;
        for i in (k + 1)..n {
            let lik = l[i * n + k];
            let xi = x[i];
            let new_lik = (lik + ss * xi) * inv_c;
            l[i * n + k] = new_lik;
            x[i] = c * xi - s * new_lik;
        }
    }
    rank
}

/// Delete row and column `p` from an `m × m` lower-triangular Cholesky factor `R`,
/// packing it to `(m - 1) × (m - 1)` and returning the updated rank.
fn chol_delete(r: &mut [f64], temp: &mut [f64], m: usize, p: usize, min_pivot: f64) -> usize {
    let m1 = m - 1;
    // Shift rows 1..p to stride m - 1.
    for i in 1..p {
        for j in 0..=i {
            r[i * m1 + j] = r[i * m + j];
        }
    }
    for v in &mut temp[..p] {
        *v = 0.0;
    }
    // Shift rows p+1..m to rows p..m-1 and extract deleted column p into temp.
    for i in (p + 1)..m {
        for j in 0..p {
            r[(i - 1) * m1 + j] = r[i * m + j];
        }
        temp[i - 1] = r[i * m + p];
        for j in (p + 1)..=i {
            r[(i - 1) * m1 + (j - 1)] = r[i * m + j];
        }
    }
    chol_update(r, temp, m1, true, min_pivot)
}

/// Insert coordinate `idx` at position `p` into an `m × m` lower-triangular Cholesky
/// factor `R`, expanding it to `(m + 1) × (m + 1)` and returning `Some(rank)` (or
/// `None` if the new Schur diagonal falls below `min_pivot`).
#[allow(clippy::too_many_arguments)]
fn chol_insert(
    r: &mut [f64],
    temp: &mut [f64],
    rowp: &mut [f64],
    h: &[f64],
    n: usize,
    index: &[usize],
    m: usize,
    p: usize,
    idx: usize,
    min_pivot: f64,
) -> Option<usize> {
    // Solve L_11 * l_21 = h_21 for new row p (entries 0..p).
    for j in 0..p {
        let mut s = 0.5 * (h[idx * n + index[j]] + h[index[j] * n + idx]);
        if j > 0 {
            s -= plain_dot(&r[j * m..j * m + j], &rowp[..j]);
        }
        rowp[j] = s / r[j * m + j];
    }

    // New diagonal entry l_22.
    let diag = h[idx * n + idx] - plain_dot(&rowp[..p], &rowp[..p]);
    if !(diag >= min_pivot) {
        return None;
    }
    let l22 = det::sqrt(diag);
    rowp[p] = l22;

    // New column p below diagonal: l_32 = (h_32 - L_31 * l_21) / l_22.
    for v in &mut temp[..=p] {
        *v = 0.0;
    }
    let inv_l22 = 1.0 / l22;
    for i in p..m {
        let hij = 0.5 * (h[index[i] * n + idx] + h[idx * n + index[i]]);
        temp[i + 1] = (hij - plain_dot(&r[i * m..i * m + p], &rowp[..p])) * inv_l22;
    }

    // Expand R from stride m to stride m + 1 in-place (backward pass).
    let m1 = m + 1;
    for i in (p..m).rev() {
        for j in (p..=i).rev() {
            r[(i + 1) * m1 + (j + 1)] = r[i * m + j];
        }
        r[(i + 1) * m1 + p] = temp[i + 1];
        for j in (0..p).rev() {
            r[(i + 1) * m1 + j] = r[i * m + j];
        }
    }
    for j in 0..=p {
        r[p * m1 + j] = rowp[j];
    }
    for i in (1..p).rev() {
        for j in (0..=i).rev() {
            r[i * m1 + j] = r[i * m + j];
        }
    }

    Some(chol_update(r, temp, m1, false, min_pivot))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Xorshift64(u64);
    impl Xorshift64 {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
            let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            lo + (hi - lo) * u
        }
    }

    fn verify_kkt(
        h: &[f64],
        g: &[f64],
        lo: Option<&[f64]>,
        hi: Option<&[f64]>,
        x: &[f64],
        tol: f64,
    ) {
        let n = g.len();
        let mut grad = vec![0.0; n];
        mul_sym_vec(&mut grad, h, x, n);
        for i in 0..n {
            grad[i] += g[i];
            let l = lo.map_or(f64::NEG_INFINITY, |a| a[i]);
            let u = hi.map_or(f64::INFINITY, |a| a[i]);
            assert!(x[i] >= l - tol && x[i] <= u + tol, "bound violated at {i}");
            if l == u {
                continue;
            }
            if (x[i] - l).abs() <= tol {
                assert!(grad[i] >= -tol, "lower KKT violated at {i}: grad={}", grad[i]);
            } else if (x[i] - u).abs() <= tol {
                assert!(grad[i] <= tol, "upper KKT violated at {i}: grad={}", grad[i]);
            } else {
                assert!(
                    grad[i].abs() <= tol,
                    "free KKT violated at {i}: grad={}",
                    grad[i]
                );
            }
        }
    }

    fn random_spd(rng: &mut Xorshift64, n: usize, diag_shift: f64) -> Vec<f64> {
        let mut a = vec![0.0; n * n];
        for v in &mut a {
            *v = rng.uniform(-1.0, 1.0);
        }
        let mut h = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut s = 0.0;
                for k in 0..n {
                    s += a[k * n + i] * a[k * n + j];
                }
                if i == j {
                    s += diag_shift;
                }
                h[i * n + j] = s;
                h[j * n + i] = s;
            }
        }
        h
    }

    #[test]
    fn random_spd_box_qps_satisfy_kkt_exercise_rank1_and_zero_alloc_warm() {
        let mut rng = Xorshift64(0x1234_5678_9abc_def0);
        let n = 24;
        let mut ws = BoxQpWorkspace::new(n);
        let fp0 = ws.allocation_fingerprint();

        let mut total_deletes = 0usize;
        let mut total_inserts = 0usize;
        for trial in 0..40 {
            let h = random_spd(&mut rng, n, 0.5);
            let g: Vec<f64> = (0..n).map(|_| rng.uniform(-5.0, 5.0)).collect();
            let lo: Vec<f64> = (0..n)
                .map(|i| if i % 7 == 0 { f64::NEG_INFINITY } else { rng.uniform(-1.0, 0.0) })
                .collect();
            let hi: Vec<f64> = (0..n)
                .map(|i| {
                    if i % 9 == 0 {
                        f64::INFINITY
                    } else if i == 5 {
                        lo[i] // fixed equality coordinate!
                    } else {
                        rng.uniform(0.1, 1.5)
                    }
                })
                .collect();

            // Cold start from zero.
            let mut x_cold = vec![0.0; n];
            let rep_cold = solve_box_qp(
                &h,
                &g,
                Some(&lo),
                Some(&hi),
                BoxQpOptions::default(),
                &mut x_cold,
                &mut ws,
            )
            .expect("cold solve");
            assert!(
                rep_cold.status.is_converged(),
                "trial {trial}: status={:?}",
                rep_cold.status
            );
            verify_kkt(&h, &g, Some(&lo), Some(&hi), &x_cold, 1.0e-7);
            total_deletes += rep_cold.rank1_deletes;
            total_inserts += rep_cold.rank1_inserts;

            // Warmstart from exact solution converges in 0 steps!
            let mut x_warm = x_cold.clone();
            let rep_warm = solve_box_qp(
                &h,
                &g,
                Some(&lo),
                Some(&hi),
                BoxQpOptions::default(),
                &mut x_warm,
                &mut ws,
            )
            .expect("warm solve");
            assert!(rep_warm.status.is_converged());
            assert_eq!(rep_warm.iterations, 0, "warmstart at optimum must finish in 0 iters");
            assert_eq!(x_warm, x_cold);

            // Warmstart with slight single-bound perturbation exercises rank-1 insert/delete!
            let mut g_pert = g.clone();
            g_pert[0] += 0.25;
            let mut x_pert = x_cold.clone();
            let rep_pert = solve_box_qp(
                &h,
                &g_pert,
                Some(&lo),
                Some(&hi),
                BoxQpOptions::default(),
                &mut x_pert,
                &mut ws,
            )
            .expect("pert solve");
            assert!(rep_pert.status.is_converged());
            verify_kkt(&h, &g_pert, Some(&lo), Some(&hi), &x_pert, 1.0e-7);
            total_deletes += rep_pert.rank1_deletes;
            total_inserts += rep_pert.rank1_inserts;
        }
        assert!(
            total_deletes + total_inserts > 0,
            "expected rank-1 incremental Cholesky updates to activate on n=24 QPs"
        );
        assert_eq!(ws.allocation_fingerprint(), fp0, "warm solves must not reallocate");
    }

    #[test]
    fn unbounded_all_clamped_not_spd_and_refusals() {
        let mut ws = BoxQpWorkspace::new(4);
        // Unbounded exact Newton.
        let h = [4.0, 1.0, 1.0, 3.0];
        let g = [-2.0, -5.0];
        let mut x = [99.0, -99.0];
        let rep = solve_box_qp(&h, &g, None, None, BoxQpOptions::default(), &mut x, &mut ws)
            .unwrap();
        assert_eq!(rep.status, BoxQpStatus::Unbounded);
        verify_kkt(&h, &g, None, None, &x, 1.0e-12);

        // All clamped at lower bound.
        let g_pos = [10.0, 10.0];
        let lo = [0.0, 0.0];
        let mut x2 = [1.0, 1.0];
        let rep2 = solve_box_qp(
            &h,
            &g_pos,
            Some(&lo),
            None,
            BoxQpOptions::default(),
            &mut x2,
            &mut ws,
        )
        .unwrap();
        assert_eq!(rep2.status, BoxQpStatus::AllClamped);
        assert_eq!(x2, [0.0, 0.0]);

        // Indefinite Hessian reports NotSpd cleanly.
        let h_bad = [1.0, 2.0, 2.0, 1.0];
        let mut x3 = [0.0, 0.0];
        let rep3 =
            solve_box_qp(&h_bad, &g, None, None, BoxQpOptions::default(), &mut x3, &mut ws)
                .unwrap();
        assert_eq!(rep3.status, BoxQpStatus::NotSpd);

        // Refusals: NaN, asymmetric, crossed bounds, empty.
        assert!(matches!(
            solve_box_qp(&[], &[], None, None, BoxQpOptions::default(), &mut [], &mut ws),
            Err(BoxQpError::EmptyProblem)
        ));
        assert!(matches!(
            solve_box_qp(
                &[4.0, 1.0, 2.0, 3.0],
                &g,
                None,
                None,
                BoxQpOptions::default(),
                &mut x3,
                &mut ws
            ),
            Err(BoxQpError::AsymmetricHessian { .. })
        ));
        assert!(matches!(
            solve_box_qp(
                &h,
                &[f64::NAN, 0.0],
                None,
                None,
                BoxQpOptions::default(),
                &mut x3,
                &mut ws
            ),
            Err(BoxQpError::NonFiniteInput { field: "g" })
        ));
        assert!(matches!(
            solve_box_qp(
                &h,
                &g,
                Some(&[2.0, 0.0]),
                Some(&[1.0, 5.0]),
                BoxQpOptions::default(),
                &mut x3,
                &mut ws
            ),
            Err(BoxQpError::CrossedBounds { index: 0, .. })
        ));
    }
}
