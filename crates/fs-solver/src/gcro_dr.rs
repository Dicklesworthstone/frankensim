//! Recycled GMRES with smallest-singular-value / harmonic-Ritz-class deflation
//! (`GCRO-DR`, Parks et al., *SIAM J. Sci. Comput.* 28 (2006), 1651–1674).
//!
//! Designed for sequences of slowly-varying or shifted linear systems
//! `A^{(j)} x^{(j)} = b^{(j)}` (frequency sweeps, continuation steps,
//! topology-optimization loops):
//! - Maintains a bounded recycled search subspace `U_k` (`k <= MAX_RECYCLE_DIM`)
//!   whose images `C_k = A U_k` are refreshed and orthonormalized at the start
//!   of each solve so `x_0` immediately annihilates the recycled modes.
//! - Every converged or halted solve recomputes the TRUE Euclidean relative
//!   residual `||b - Ax||_2 / ||b||_2` and exposes
//!   [`crate::krylov::ResidualClaim::TrueEuclidean`].
//! - If a recycled cycle stalls (reduces residual by less than 10%), the stale
//!   recycled subspace is discarded automatically and the solver falls back to
//!   fresh Arnoldi — preventing subspace poisoning after large operator shifts.
//! - Memory footprint `O((m + k) n)` is checked explicitly against `max_bytes`
//!   prior to allocation.

#![forbid(unsafe_code)]

use crate::fallible_linear::FallibleLinearOp;
use crate::krylov::{ResidualClaim, SolveReport, StallDiagnosis};
use crate::nystrom::{symmetric_jacobi_eigen, thin_mgs2_qr};
use crate::op::LinearOp;
use crate::op::parallel::{dot, norm2};
use fs_exec::Cx;

/// Hard ceiling on recycled subspace dimension `k`.
pub const MAX_GCRODR_RECYCLE: usize = 16;

/// Hard ceiling on Arnoldi restart dimension `m`.
pub const MAX_GCRODR_RESTART: usize = 40;

/// Default memory ceiling for GCRO-DR bases (64 MiB).
pub const DEFAULT_GCRODR_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Typed refusal surface for [`GcroDrState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GcroDrError {
    /// Operator / RHS dimension mismatch or zero dimension.
    DimensionMismatch,
    /// Restart `m` or recycle `k` violates bounds (`1 <= m <= 40`, `k <= 16`, `k < m`).
    InvalidDimensions,
    /// Tolerance must be finite and strictly positive.
    InvalidTolerance,
    /// Required basis bytes exceed declared `max_bytes` ceiling.
    MemoryBudgetExceeded {
        /// Required workspace bytes.
        required_bytes: usize,
        /// Caller-declared byte limit.
        max_bytes: usize,
    },
}

impl core::fmt::Display for GcroDrError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "GCRO-DR recycled GMRES: {self:?}")
    }
}

impl std::error::Error for GcroDrError {}

/// Structured refusal returned by [`GcroDrState::run_fallible`] and
/// [`GcroDrState::run_fallible_fn`].
#[derive(Debug)]
pub enum GcroDrFallibleError<E> {
    /// Dimension, tolerance, or budget refusal from GCRO-DR configuration.
    GcroDr(GcroDrError),
    /// Cooperative cancellation was requested through [`Cx`].
    Cancelled,
    /// The linear operator returned a concrete owner refusal.
    Operator(E),
    /// The operator produced a non-finite entry despite returning `Ok(())`.
    NonFiniteOperator,
}

impl<E: core::fmt::Display> core::fmt::Display for GcroDrFallibleError<E> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::GcroDr(e) => write!(f, "{e}"),
            Self::Cancelled => f.write_str("GCRO-DR recycled GMRES cancelled"),
            Self::Operator(e) => write!(f, "GCRO-DR linear operator refused: {e}"),
            Self::NonFiniteOperator => f.write_str("GCRO-DR linear operator produced non-finite output"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for GcroDrFallibleError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::GcroDr(e) => Some(e),
            Self::Operator(e) => Some(e),
            _ => None,
        }
    }
}

/// Explicit controls and budgets for [`GcroDrState`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GcroDrConfig {
    /// Arnoldi restart length `m` (`1..=MAX_GCRODR_RESTART`).
    pub restart: usize,
    /// Recycled deflation subspace dimension `k` (`0..=MAX_GCRODR_RECYCLE`).
    /// Setting `recycle_dim = 0` disables recycling (plain restarted GMRES).
    pub recycle_dim: usize,
    /// Discard recycled subspace if a cycle fails to shrink residual below
    /// `stall_discard_ratio * prev_residual` (default `0.90`).
    pub stall_discard_ratio: f64,
    /// Explicit memory ceiling [bytes] checked before allocation.
    pub max_bytes: usize,
}

impl Default for GcroDrConfig {
    fn default() -> Self {
        Self {
            restart: 24,
            recycle_dim: 8,
            stall_discard_ratio: 0.90,
            max_bytes: DEFAULT_GCRODR_MAX_BYTES,
        }
    }
}

impl GcroDrConfig {
    /// Validate GCRO-DR controls.
    ///
    /// # Errors
    /// Returns [`GcroDrError::InvalidDimensions`] on invalid `restart`,
    /// `recycle_dim`, or `stall_discard_ratio`.
    pub fn validate(self) -> Result<Self, GcroDrError> {
        if self.restart == 0
            || self.restart > MAX_GCRODR_RESTART
            || self.recycle_dim > MAX_GCRODR_RECYCLE
            || !self.stall_discard_ratio.is_finite()
            || !(0.0 < self.stall_discard_ratio && self.stall_discard_ratio <= 1.0)
        {
            return Err(GcroDrError::InvalidDimensions);
        }
        Ok(self)
    }
}

/// Reusable recycled search basis `U_k` carried across sequential linear solves.
#[derive(Debug, Clone, Default)]
pub struct RecycledSubspace {
    dim: usize,
    u_cols: Vec<Vec<f64>>,
    /// Number of times a stale basis was automatically discarded due to stall.
    pub discard_count: usize,
}

impl RecycledSubspace {
    /// Empty subspace ready to absorb deflation directions from the first solve.
    #[must_use]
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            u_cols: Vec::new(),
            discard_count: 0,
        }
    }

    /// Number of retained deflation directions.
    #[must_use]
    pub fn len(&self) -> usize {
        self.u_cols.len()
    }

    /// True if no recycled directions are currently held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.u_cols.is_empty()
    }

    /// Explicitly clear retained directions (e.g., at a mesh refinement jump).
    pub fn clear(&mut self) {
        self.u_cols.clear();
    }
}

/// Resumable GCRO-DR recycled GMRES solver state.
#[derive(Debug, Clone)]
pub struct GcroDrState {
    /// Current iterate.
    pub x: Vec<f64>,
    config: GcroDrConfig,
    bnorm: f64,
    rel: f64,
    /// Total inner operator applications spent in Arnoldi + recycled refresh.
    pub iters: usize,
    /// True Euclidean relative residual after each completed cycle.
    pub history: Vec<f64>,
}

impl GcroDrState {
    /// Start a GCRO-DR solve of `A x = b` from `x_0 = 0`.
    ///
    /// # Errors
    /// Returns [`GcroDrError`] on empty `b`, invalid dimensions, or memory
    /// budget exceedance.
    pub fn new(b: &[f64], config: GcroDrConfig) -> Result<Self, GcroDrError> {
        let config = config.validate()?;
        let n = b.len();
        if n == 0 {
            return Err(GcroDrError::DimensionMismatch);
        }
        let basis_vecs = config.restart + config.recycle_dim * 2 + 4;
        let required_bytes = n
            .checked_mul(basis_vecs)
            .and_then(|v| v.checked_mul(core::mem::size_of::<f64>()))
            .ok_or(GcroDrError::MemoryBudgetExceeded {
                required_bytes: usize::MAX,
                max_bytes: config.max_bytes,
            })?;
        if required_bytes > config.max_bytes {
            return Err(GcroDrError::MemoryBudgetExceeded {
                required_bytes,
                max_bytes: config.max_bytes,
            });
        }
        let bnorm = norm2(b).max(f64::MIN_POSITIVE);
        Ok(Self {
            x: vec![0.0_f64; n],
            config,
            bnorm,
            rel: 1.0,
            iters: 0,
            history: Vec::new(),
        })
    }

    /// True Euclidean relative residual from the latest cycle end.
    #[must_use]
    pub fn rel_residual(&self) -> f64 {
        self.rel
    }

    /// Typed residual claim (`ResidualClaim::TrueEuclidean`).
    #[must_use]
    pub fn residual_claim(&self) -> ResidualClaim {
        ResidualClaim::TrueEuclidean(self.rel)
    }

    /// Run up to `max_cycles` GCRO-DR cycles on `A x = b` (or `A^T x = b`),
    /// reading and updating `subspace` across cycles and across sequential
    /// solves.
    ///
    /// # Errors
    /// Returns [`GcroDrError::DimensionMismatch`] or
    /// [`GcroDrError::InvalidTolerance`].
    pub fn run<A: LinearOp>(
        &mut self,
        a: &A,
        b: &[f64],
        subspace: &mut RecycledSubspace,
        tol: f64,
        max_cycles: usize,
        transposed: bool,
    ) -> Result<SolveReport, GcroDrError> {
        let mut apply = |x: &[f64], y: &mut [f64]| -> Result<(), core::convert::Infallible> {
            if transposed {
                a.apply_transpose(x, y);
            } else {
                a.apply(x, y);
            }
            Ok(())
        };
        match self.run_core(a.n(), b, subspace, tol, max_cycles, None, false, &mut apply) {
            Ok(report) => Ok(report),
            Err(GcroDrFallibleError::GcroDr(e)) => Err(e),
            Err(GcroDrFallibleError::Cancelled)
            | Err(GcroDrFallibleError::Operator(_))
            | Err(GcroDrFallibleError::NonFiniteOperator) => {
                unreachable!("infallible run_core cannot return cancellation or operator error")
            }
        }
    }

    /// Run up to `max_cycles` GCRO-DR cycles on a [`FallibleLinearOp`] with
    /// cooperative [`Cx`] cancellation and direct owner error propagation.
    ///
    /// # Errors
    /// Returns [`GcroDrFallibleError`] on invalid dimensions/tolerance,
    /// cooperative cancellation, operator refusal, or non-finite output.
    pub fn run_fallible<A: FallibleLinearOp>(
        &mut self,
        a: &A,
        b: &[f64],
        subspace: &mut RecycledSubspace,
        tol: f64,
        max_cycles: usize,
        transposed: bool,
        cx: &Cx<'_>,
    ) -> Result<SolveReport, GcroDrFallibleError<A::Error>> {
        self.run_fallible_fn(a.n(), b, subspace, tol, max_cycles, cx, |x, y, cx| {
            if transposed {
                a.apply_transpose(x, y, cx)
            } else {
                a.apply(x, y, cx)
            }
        })
    }

    /// Run up to `max_cycles` GCRO-DR cycles over a fallible matrix-free
    /// closure with cooperative [`Cx`] cancellation.
    ///
    /// # Errors
    /// Returns [`GcroDrFallibleError`] on invalid dimensions/tolerance,
    /// cooperative cancellation, closure refusal, or non-finite output.
    #[allow(clippy::too_many_arguments)]
    pub fn run_fallible_fn<E, F>(
        &mut self,
        n: usize,
        b: &[f64],
        subspace: &mut RecycledSubspace,
        tol: f64,
        max_cycles: usize,
        cx: &Cx<'_>,
        mut apply: F,
    ) -> Result<SolveReport, GcroDrFallibleError<E>>
    where
        F: FnMut(&[f64], &mut [f64], &Cx<'_>) -> Result<(), E>,
    {
        self.run_core(
            n,
            b,
            subspace,
            tol,
            max_cycles,
            Some(cx),
            true,
            &mut |x, y| apply(x, y, cx),
        )
    }

    /// Run up to `max_cycles` GCRO-DR cycles over a fallible matrix-free
    /// closure whose caller enforces its own cancellation gate (such as
    /// `fs_exec::CancelGate`), failing closed on operator refusal or non-finite
    /// output.
    ///
    /// # Errors
    /// Returns [`GcroDrFallibleError`] on invalid dimensions/tolerance,
    /// closure refusal, or non-finite output.
    #[allow(clippy::too_many_arguments)]
    pub fn run_fallible_closure<E, F>(
        &mut self,
        n: usize,
        b: &[f64],
        subspace: &mut RecycledSubspace,
        tol: f64,
        max_cycles: usize,
        mut apply: F,
    ) -> Result<SolveReport, GcroDrFallibleError<E>>
    where
        F: FnMut(&[f64], &mut [f64]) -> Result<(), E>,
    {
        self.run_core(n, b, subspace, tol, max_cycles, None, true, &mut apply)
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn run_core<E, F>(
        &mut self,
        n: usize,
        b: &[f64],
        subspace: &mut RecycledSubspace,
        tol: f64,
        max_cycles: usize,
        cx: Option<&Cx<'_>>,
        nonfinite_as_error: bool,
        apply: &mut F,
    ) -> Result<SolveReport, GcroDrFallibleError<E>>
    where
        F: FnMut(&[f64], &mut [f64]) -> Result<(), E>,
    {
        if n != self.x.len() || b.len() != n {
            return Err(GcroDrFallibleError::GcroDr(GcroDrError::DimensionMismatch));
        }
        if !tol.is_finite() || tol <= 0.0 {
            return Err(GcroDrFallibleError::GcroDr(GcroDrError::InvalidTolerance));
        }
        if let Some(c) = cx {
            c.checkpoint().map_err(|_| GcroDrFallibleError::Cancelled)?;
        }
        if subspace.dim != n {
            subspace.dim = n;
            subspace.clear();
        }

        let mut scratch = vec![0.0_f64; n];
        let mut u_cols: Vec<Vec<f64>> = Vec::new();
        let mut c_cols: Vec<Vec<f64>> = Vec::new();

        // Refresh incoming recycled subspace U_k -> (U_k, C_k = A U_k) with C_k^T C_k = I_k.
        if self.config.recycle_dim > 0 && !subspace.u_cols.is_empty() {
            let (u_ref, c_ref, matvecs) = refresh_recycled_pair_fallible(
                &subspace.u_cols,
                n,
                cx,
                nonfinite_as_error,
                apply,
                self.config.recycle_dim,
            )?;
            self.iters += matvecs;
            u_cols = u_ref;
            c_cols = c_ref;
        }

        // Initial true residual + immediate projection onto C_k.
        if self.x.iter().all(|&xi| xi == 0.0) {
            scratch.fill(0.0);
        } else {
            if let Some(c) = cx {
                c.checkpoint().map_err(|_| GcroDrFallibleError::Cancelled)?;
            }
            apply(&self.x, &mut scratch).map_err(GcroDrFallibleError::Operator)?;
            if scratch.iter().any(|v| !v.is_finite()) {
                if nonfinite_as_error {
                    return Err(GcroDrFallibleError::NonFiniteOperator);
                }
                self.rel = f64::NAN;
                self.history.push(f64::NAN);
                return Ok(build_report(
                    self.iters,
                    &self.history,
                    self.residual_claim(),
                    tol,
                ));
            }
        }
        let mut r: Vec<f64> = b.iter().zip(&scratch).map(|(bi, ai)| bi - ai).collect();
        if !c_cols.is_empty() {
            for (ci, ui) in c_cols.iter().zip(&u_cols) {
                let alpha = dot(ci, &r);
                for (xi, &uij) in self.x.iter_mut().zip(ui) {
                    *xi += alpha * uij;
                }
                for (ri, &cij) in r.iter_mut().zip(ci) {
                    *ri -= alpha * cij;
                }
            }
        }
        let mut beta = norm2(&r);
        self.rel = beta / self.bnorm;
        if self.rel < tol {
            self.history.push(self.rel);
            subspace.u_cols = u_cols;
            return Ok(build_report(self.iters, &self.history, self.residual_claim(), tol));
        }

        let m = self.config.restart;
        for _cycle in 0..max_cycles {
            if let Some(c) = cx {
                c.checkpoint().map_err(|_| GcroDrFallibleError::Cancelled)?;
            }
            let prev_rel = self.rel;
            let k = u_cols.len();
            let used_recycle = k > 0;

            // Ensure r is orthogonal to C_k before starting Arnoldi.
            if k > 0 {
                for (ci, ui) in c_cols.iter().zip(&u_cols) {
                    let alpha = dot(ci, &r);
                    if alpha != 0.0 {
                        for (xi, &uij) in self.x.iter_mut().zip(ui) {
                            *xi += alpha * uij;
                        }
                        for (ri, &cij) in r.iter_mut().zip(ci) {
                            *ri -= alpha * cij;
                        }
                    }
                }
                beta = norm2(&r);
                self.rel = beta / self.bnorm;
                if self.rel < tol {
                    self.history.push(self.rel);
                    break;
                }
            }

            if !beta.is_finite() || beta == 0.0 {
                break;
            }
            let mut v0 = vec![0.0_f64; n];
            let inv_beta = 1.0 / beta;
            for (v0i, &ri) in v0.iter_mut().zip(&r) {
                *v0i = ri * inv_beta;
            }

            // Augmented Arnoldi: A V_p = C_k B_{k x p} + V_{p+1} H_{(p+1) x p}.
            let mut v_basis: Vec<Vec<f64>> = Vec::with_capacity(m + 1);
            v_basis.push(v0);
            let mut b_mat = vec![0.0_f64; k * m];
            let mut h_raw = vec![0.0_f64; (m + 1) * m];
            // Separate Givens-triangularized copy of H for cheap online convergence detection.
            let mut h_giv = vec![0.0_f64; (m + 1) * m];
            let mut cs = vec![0.0_f64; m];
            let mut sn = vec![0.0_f64; m];
            let mut g_rhs = vec![0.0_f64; m + 1];
            g_rhs[0] = beta;

            let mut p = 0usize;
            for j in 0..m {
                if let Some(c) = cx {
                    c.checkpoint().map_err(|_| GcroDrFallibleError::Cancelled)?;
                }
                let mut w = vec![0.0_f64; n];
                apply(&v_basis[j], &mut w).map_err(GcroDrFallibleError::Operator)?;
                self.iters += 1;
                if w.iter().any(|v| !v.is_finite()) {
                    if nonfinite_as_error {
                        return Err(GcroDrFallibleError::NonFiniteOperator);
                    }
                    self.rel = f64::NAN;
                    self.history.push(f64::NAN);
                    return Ok(build_report(
                        self.iters,
                        &self.history,
                        self.residual_claim(),
                        tol,
                    ));
                }
                // Twice-orthogonalize against C_k.
                for _pass in 0..2 {
                    for (i, ci) in c_cols.iter().enumerate() {
                        let bij = dot(ci, &w);
                        b_mat[i * m + j] += bij;
                        for (wk, &cik) in w.iter_mut().zip(ci) {
                            *wk -= bij * cik;
                        }
                    }
                }
                // Twice-orthogonalize against V_{0..=j}.
                for _pass in 0..2 {
                    for (i, vi) in v_basis.iter().enumerate() {
                        let hij = dot(vi, &w);
                        h_raw[i * m + j] += hij;
                        for (wk, &vik) in w.iter_mut().zip(vi) {
                            *wk -= hij * vik;
                        }
                    }
                }
                let hj1 = norm2(&w);
                h_raw[(j + 1) * m + j] = hj1;

                // Mirror column j into Givens Hessenberg.
                for i in 0..=j {
                    h_giv[i * m + j] = h_raw[i * m + j];
                }
                h_giv[(j + 1) * m + j] = hj1;
                for i in 0..j {
                    let t = cs[i] * h_giv[i * m + j] + sn[i] * h_giv[(i + 1) * m + j];
                    h_giv[(i + 1) * m + j] =
                        -sn[i] * h_giv[i * m + j] + cs[i] * h_giv[(i + 1) * m + j];
                    h_giv[i * m + j] = t;
                }
                let denom = fs_math::det::sqrt(
                    h_giv[j * m + j] * h_giv[j * m + j] + hj1 * hj1,
                );
                if denom == 0.0 || !denom.is_finite() {
                    break;
                }
                cs[j] = h_giv[j * m + j] / denom;
                sn[j] = hj1 / denom;
                h_giv[j * m + j] = denom;
                h_giv[(j + 1) * m + j] = 0.0;
                g_rhs[j + 1] = -sn[j] * g_rhs[j];
                g_rhs[j] *= cs[j];

                p = j + 1;
                if hj1 <= 1.0e-15 || (g_rhs[j + 1].abs() / self.bnorm) < tol {
                    // Still push a dummy zero/unit vector only if needed; v_basis has p vectors.
                    if hj1 > 1.0e-15 {
                        let inv = 1.0 / hj1;
                        for wk in &mut w {
                            *wk *= inv;
                        }
                        v_basis.push(w);
                    }
                    break;
                }
                let inv = 1.0 / hj1;
                for wk in &mut w {
                    *wk *= inv;
                }
                v_basis.push(w);
            }

            if p == 0 {
                break;
            }

            // Solve min ||beta e_1 - H y_2|| by back-substitution on h_giv.
            let mut y2 = vec![0.0_f64; p];
            for i in (0..p).rev() {
                let mut acc = g_rhs[i];
                for j in (i + 1)..p {
                    acc -= h_giv[i * m + j] * y2[j];
                }
                let diag = h_giv[i * m + i];
                y2[i] = if diag.abs() > 1.0e-30 { acc / diag } else { 0.0 };
            }
            // Exact top-block coupling: y_1 = -B_{k x p} y_2.
            let mut y1 = vec![0.0_f64; k];
            for i in 0..k {
                let mut acc = 0.0_f64;
                for j in 0..p {
                    acc += b_mat[i * m + j] * y2[j];
                }
                y1[i] = -acc;
            }

            // Update x += U_k y_1 + V_p y_2.
            for (ui, &y1i) in u_cols.iter().zip(&y1) {
                if y1i != 0.0 {
                    for (xi, &uij) in self.x.iter_mut().zip(ui) {
                        *xi += y1i * uij;
                    }
                }
            }
            for (vj, &y2j) in v_basis.iter().take(p).zip(&y2) {
                if y2j != 0.0 {
                    for (xi, &vji) in self.x.iter_mut().zip(vj) {
                        *xi += y2j * vji;
                    }
                }
            }

            // Recompute TRUE Euclidean residual b - A x.
            if let Some(c) = cx {
                c.checkpoint().map_err(|_| GcroDrFallibleError::Cancelled)?;
            }
            apply(&self.x, &mut scratch).map_err(GcroDrFallibleError::Operator)?;
            if scratch.iter().any(|v| !v.is_finite()) {
                if nonfinite_as_error {
                    return Err(GcroDrFallibleError::NonFiniteOperator);
                }
                self.rel = f64::NAN;
                self.history.push(f64::NAN);
                return Ok(build_report(
                    self.iters,
                    &self.history,
                    self.residual_claim(),
                    tol,
                ));
            }
            for (ri, (&bi, &ai)) in r.iter_mut().zip(b.iter().zip(&scratch)) {
                *ri = bi - ai;
            }
            beta = norm2(&r);
            self.rel = beta / self.bnorm;
            self.history.push(self.rel);

            // Calibration fallback: discard stale recycled basis if cycle stalled.
            if used_recycle && self.rel > prev_rel * self.config.stall_discard_ratio {
                u_cols.clear();
                c_cols.clear();
                subspace.discard_count += 1;
            } else if self.config.recycle_dim > 0 {
                // Extract next recycled subspace U_k (minimizing ||A z|| / ||z|| over span(U_k, V_p)).
                let next_u = extract_smallest_modes(
                    &u_cols,
                    &v_basis[..p],
                    &b_mat,
                    &h_raw,
                    k,
                    p,
                    m,
                    self.config.recycle_dim,
                );
                if self.rel < tol {
                    u_cols = next_u;
                    break;
                }
                let (u_ref, c_ref, matvecs) = refresh_recycled_pair_fallible(
                    &next_u,
                    n,
                    cx,
                    nonfinite_as_error,
                    apply,
                    self.config.recycle_dim,
                )?;
                self.iters += matvecs;
                u_cols = u_ref;
                c_cols = c_ref;
            }

            if self.rel < tol {
                break;
            }
        }

        subspace.u_cols = u_cols;
        Ok(build_report(
            self.iters,
            &self.history,
            self.residual_claim(),
            tol,
        ))
    }
}

/// Given candidate search vectors `u_in`, compute `W = A U`, run thin MGS2 QR
/// `W = C R`, and back-solve `U_new = U R^{-1}` so `A U_new = C` and `C^T C = I`.
fn refresh_recycled_pair_fallible<E, F>(
    u_in: &[Vec<f64>],
    n: usize,
    cx: Option<&Cx<'_>>,
    nonfinite_as_error: bool,
    apply: &mut F,
    max_k: usize,
) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>, usize), GcroDrFallibleError<E>>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<(), E>,
{
    let take = u_in.len().min(max_k);
    if take == 0 {
        return Ok((Vec::new(), Vec::new(), 0));
    }
    let mut w_cols: Vec<Vec<f64>> = Vec::with_capacity(take);
    let mut u_used: Vec<&Vec<f64>> = Vec::with_capacity(take);
    for u in u_in.iter().take(take) {
        if let Some(c) = cx {
            c.checkpoint().map_err(|_| GcroDrFallibleError::Cancelled)?;
        }
        let mut w = vec![0.0_f64; n];
        apply(u, &mut w).map_err(GcroDrFallibleError::Operator)?;
        if w.iter().all(|v| v.is_finite()) {
            w_cols.push(w);
            u_used.push(u);
        } else if nonfinite_as_error {
            return Err(GcroDrFallibleError::NonFiniteOperator);
        }
    }
    let matvecs = w_cols.len();
    // Orthonormalize w_cols into c_cols while tracking the exact invertible R factor
    // only for kept columns.
    let mut c_cols: Vec<Vec<f64>> = Vec::with_capacity(matvecs);
    let mut u_kept: Vec<Vec<f64>> = Vec::with_capacity(matvecs);

    for (w_orig, u_orig) in w_cols.into_iter().zip(u_used) {
        let orig_norm = norm2(&w_orig);
        if orig_norm <= 1.0e-15 || !orig_norm.is_finite() {
            continue;
        }
        let mut w = w_orig;
        let mut u = u_orig.clone();
        for _pass in 0..2 {
            for (ci, ui) in c_cols.iter().zip(&u_kept) {
                let r_ij = dot(ci, &w);
                for (wk, &cik) in w.iter_mut().zip(ci) {
                    *wk -= r_ij * cik;
                }
                for (uk, &uik) in u.iter_mut().zip(ui) {
                    *uk -= r_ij * uik;
                }
            }
        }
        let diag = norm2(&w);
        if diag.is_finite() && diag > 1.0e-12 * orig_norm && diag > 1.0e-15 {
            let inv = 1.0 / diag;
            for wk in &mut w {
                *wk *= inv;
            }
            for uk in &mut u {
                *uk *= inv;
            }
            c_cols.push(w);
            u_kept.push(u);
        }
    }
    Ok((u_kept, c_cols, matvecs))
}

/// Extract up to `target_k` orthonormal search directions minimizing
/// `||A z||_2 / ||z||_2` over `Z = [U_k, V_p]` using exact QR + symmetric
/// Jacobi on the tiny projected normal operator `(G R_z^{-1})^T (G R_z^{-1})`.
#[allow(clippy::too_many_arguments)]
fn extract_smallest_modes(
    u_cols: &[Vec<f64>],
    v_cols: &[Vec<f64>],
    b_mat: &[f64],
    h_raw: &[f64],
    k: usize,
    p: usize,
    m: usize,
    target_k: usize,
) -> Vec<Vec<f64>> {
    let total = k + p;
    if total == 0 || target_k == 0 {
        return Vec::new();
    }
    let n = v_cols[0].len();

    // Build combined search matrix Z = [U_k, V_p] (total columns).
    let mut z_cols: Vec<Vec<f64>> = Vec::with_capacity(total);
    for u in u_cols.iter().take(k) {
        z_cols.push(u.clone());
    }
    for v in v_cols.iter().take(p) {
        z_cols.push(v.clone());
    }

    // Orthonormalize Z = Q_z R_z (Q_z has r <= total columns, R_z is r x total).
    let (q_z, r_z) = thin_mgs2_qr(&z_cols, 1.0e-12);
    let r = q_z.len();
    if r == 0 {
        return Vec::new();
    }

    // Build G of shape (k + p + 1) x total:
    //   top k rows: [I_k | B_{k x p}]
    //   bottom (p+1) rows: [0 | H_{(p+1) x p}]
    let g_rows = k + p + 1;
    let mut g_mat = vec![0.0_f64; g_rows * total];
    for i in 0..k {
        g_mat[i * total + i] = 1.0;
        for j in 0..p {
            g_mat[i * total + (k + j)] = b_mat[i * m + j];
        }
    }
    for i in 0..=p {
        for j in 0..p {
            g_mat[(k + i) * total + (k + j)] = h_raw[i * m + j];
        }
    }

    // Solve R_z X = I_r on the first r independent columns (if r == total, R_z is
    // upper triangular square; otherwise use pseudo-inverse via R_z^T (R_z R_z^T)^{-1}).
    // Forming T = G * R_z^+ gives A Q_z = W T with exact orthogonality W^T W = I.
    let t_mat = if r == total {
        // Upper triangular back-substitution: solve R_z^T Y^T = G^T -> T = G R_z^{-1}.
        let mut t = vec![0.0_f64; g_rows * r];
        for row in 0..g_rows {
            for j in 0..r {
                let mut acc = g_mat[row * total + j];
                for i in 0..j {
                    acc -= t[row * r + i] * r_z[i * total + j];
                }
                let diag = r_z[j * total + j];
                t[row * r + j] = if diag.abs() > 1.0e-14 { acc / diag } else { 0.0 };
            }
        }
        t
    } else {
        // General rank-deficient fallback: compute symmetric Gram S = R_z R_z^T (r x r),
        // eigendecompose S = E D E^T, and form R_z^+ = R_z^T E D^{-1} E^T.
        let mut s_mat = vec![0.0_f64; r * r];
        for i in 0..r {
            for j in i..r {
                let mut acc = 0.0_f64;
                for col in 0..total {
                    acc += r_z[i * total + col] * r_z[j * total + col];
                }
                s_mat[i * r + j] = acc;
                s_mat[j * r + i] = acc;
            }
        }
        let (s_evals, s_evec) = symmetric_jacobi_eigen(&s_mat, r, 48);
        let s_max = s_evals.iter().copied().fold(0.0_f64, f64::max);
        let mut s_inv = vec![0.0_f64; r * r];
        for a in 0..r {
            if s_evals[a] > 1.0e-12 * s_max {
                let inv = 1.0 / s_evals[a];
                for i in 0..r {
                    for j in 0..r {
                        s_inv[i * r + j] += s_evec[i * r + a] * s_evec[j * r + a] * inv;
                    }
                }
            }
        }
        // R_z^+ (total x r) = R_z^T * s_inv.
        let mut r_pinv = vec![0.0_f64; total * r];
        for col in 0..total {
            for j in 0..r {
                let mut acc = 0.0_f64;
                for i in 0..r {
                    acc += r_z[i * total + col] * s_inv[i * r + j];
                }
                r_pinv[col * r + j] = acc;
            }
        }
        let mut t = vec![0.0_f64; g_rows * r];
        for row in 0..g_rows {
            for j in 0..r {
                let mut acc = 0.0_f64;
                for col in 0..total {
                    acc += g_mat[row * total + col] * r_pinv[col * r + j];
                }
                t[row * r + j] = acc;
            }
        }
        t
    };

    // Normal matrix N = T^T T (r x r, symmetric PSD): smallest eigenvalues correspond
    // to smallest ||A z||_2 / ||z||_2 directions (the slowest Krylov modes!).
    let mut normal = vec![0.0_f64; r * r];
    for i in 0..r {
        for j in i..r {
            let mut acc = 0.0_f64;
            for row in 0..g_rows {
                acc += t_mat[row * r + i] * t_mat[row * r + j];
            }
            normal[i * r + j] = acc;
            normal[j * r + i] = acc;
        }
    }
    let (evals, evecs) = symmetric_jacobi_eigen(&normal, r, 64);
    let mut order: Vec<usize> = (0..r).collect();
    // Ascending sort: pick the `keep` SMALLEST modes.
    order.sort_by(|&i, &j| evals[i].total_cmp(&evals[j]).then_with(|| i.cmp(&j)));

    let keep = target_k.min(r);
    let mut next_u = Vec::with_capacity(keep);
    for &idx in order.iter().take(keep) {
        let mut u = vec![0.0_f64; n];
        for i in 0..r {
            let coeff = evecs[i * r + idx];
            if coeff != 0.0 {
                for (uk, &qik) in u.iter_mut().zip(&q_z[i]) {
                    *uk += coeff * qik;
                }
            }
        }
        let un = norm2(&u);
        if un > 1.0e-14 {
            let inv = 1.0 / un;
            for uk in &mut u {
                *uk *= inv;
            }
            next_u.push(u);
        }
    }
    next_u
}

fn build_report(
    iters: usize,
    history: &[f64],
    residual_claim: ResidualClaim,
    tol: f64,
) -> SolveReport {
    let rel_residual = residual_claim.value();
    let converged = rel_residual.is_finite() && rel_residual < tol;
    let diagnosis = if converged {
        None
    } else if !rel_residual.is_finite() || history.iter().any(|v| !v.is_finite()) {
        Some(StallDiagnosis::Breakdown)
    } else if history.len() >= 10 {
        let last = history[history.len() - 1];
        let prev = history[history.len() - 10];
        if (last - prev).abs() <= 0.05 * prev.max(f64::MIN_POSITIVE) {
            Some(StallDiagnosis::Plateau)
        } else {
            Some(StallDiagnosis::BudgetExhausted)
        }
    } else {
        Some(StallDiagnosis::BudgetExhausted)
    };
    match diagnosis {
        Some(diag) => SolveReport::from_claim_with_diagnosis(
            iters,
            residual_claim,
            tol,
            history.to_vec(),
            diag,
        ),
        None => SolveReport::from_claim(iters, residual_claim, tol, history.to_vec()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::krylov::GmresState;

    /// Non-symmetric convection-diffusion-like operator with a cluster of small
    /// eigenvalues (which punish restarted GMRES) plus a smooth shift parameter
    /// modeling a frequency/parameter sweep.
    struct ShiftedNonSymOp {
        n: usize,
        shift: f64,
        small_modes: Vec<(Vec<f64>, f64)>,
    }

    impl ShiftedNonSymOp {
        fn new(n: usize, shift: f64) -> Self {
            let mut small_modes = Vec::new();
            // 6 stubborn near-zero modes (eigenvalues ~ 1e-3..6e-3 vs bulk ~ 2.0).
            for s in 0..6 {
                let mut u = vec![0.0_f64; n];
                for (i, ui) in u.iter_mut().enumerate() {
                    let a = core::f64::consts::PI * ((s + 1) as f64) * ((i + 1) as f64)
                        / ((n + 1) as f64);
                    *ui = a.sin();
                }
                let un = norm2(&u);
                for ui in &mut u {
                    *ui /= un;
                }
                let target_eig = 1.0e-3 * ((s + 1) as f64);
                small_modes.push((u, target_eig));
            }
            Self {
                n,
                shift,
                small_modes,
            }
        }
    }

    impl LinearOp for ShiftedNonSymOp {
        fn n(&self) -> usize {
            self.n
        }
        fn apply(&self, x: &[f64], y: &mut [f64]) {
            // Base nonsymmetric diagonal + skew-symmetric tridiagonal (bulk ~ 2 + shift).
            let base = 2.0 + self.shift;
            for i in 0..self.n {
                let left = if i > 0 { x[i - 1] } else { 0.0 };
                let right = if i + 1 < self.n { x[i + 1] } else { 0.0 };
                y[i] = base * x[i] + 0.15 * right - 0.15 * left;
            }
            // Pull the 6 small modes down to tiny eigenvalues.
            for (u, target) in &self.small_modes {
                let drop = (*target - base) * dot(u, x);
                for (yi, &ui) in y.iter_mut().zip(u) {
                    *yi += drop * ui;
                }
            }
        }
        fn apply_transpose(&self, x: &[f64], y: &mut [f64]) {
            let base = 2.0 + self.shift;
            for i in 0..self.n {
                let left = if i > 0 { x[i - 1] } else { 0.0 };
                let right = if i + 1 < self.n { x[i + 1] } else { 0.0 };
                y[i] = base * x[i] - 0.15 * right + 0.15 * left;
            }
            for (u, target) in &self.small_modes {
                let drop = (*target - base) * dot(u, x);
                for (yi, &ui) in y.iter_mut().zip(u) {
                    *yi += drop * ui;
                }
            }
        }
    }

    #[test]
    fn gcro_dr_recycles_small_modes_across_shifted_sweep_and_beats_plain_gmres() {
        let n = 120;
        let tol = 1.0e-9;
        let shifts = [0.0, 0.005, 0.010, 0.015, 0.020];
        let mut subspace = RecycledSubspace::new(n);

        let mut total_gmres_iters = 0usize;
        let mut total_gcro_iters = 0usize;
        let mut last_gmres = 0usize;
        let mut last_gcro = 0usize;

        for (idx, &shift) in shifts.iter().enumerate() {
            let op = ShiftedNonSymOp::new(n, shift);
            let b: Vec<f64> = (0..n)
                .map(|i| (((i + 1) as f64) * 0.17 + (idx as f64) * 0.3).sin() + 0.25)
                .collect();

            // Fresh restarted GMRES(12).
            let mut gmres = GmresState::new(&b, 12);
            let rep_g = gmres.run(&op, &b, tol, 40, false);
            assert!(rep_g.converged, "GMRES failed at shift {shift}: {rep_g:?}");
            total_gmres_iters += rep_g.iters;
            last_gmres = rep_g.iters;

            // Recycled GCRO-DR(m=12, k=6).
            let mut gcro = GcroDrState::new(
                &b,
                GcroDrConfig {
                    restart: 12,
                    recycle_dim: 6,
                    stall_discard_ratio: 0.90,
                    max_bytes: DEFAULT_GCRODR_MAX_BYTES,
                },
            )
            .unwrap();
            let rep_r = gcro.run(&op, &b, &mut subspace, tol, 40, false).unwrap();
            assert!(rep_r.converged, "GCRO-DR failed at shift {shift}: {rep_r:?}");
            assert!(rep_r.residual_claim().is_true_euclidean());
            assert!(rep_r.rel_residual < tol);

            // Independent residual check.
            let mut ax = vec![0.0_f64; n];
            op.apply(&gcro.x, &mut ax);
            let diff: Vec<f64> = b.iter().zip(&ax).map(|(bi, ai)| bi - ai).collect();
            let true_rel = norm2(&diff) / norm2(&b);
            assert!(true_rel < tol * 2.0, "true residual mismatch: {true_rel:.3e}");

            total_gcro_iters += rep_r.iters;
            last_gcro = rep_r.iters;
        }

        assert!(
            total_gcro_iters < total_gmres_iters,
            "GCRO-DR should reduce total sweep matvecs: gcro={total_gcro_iters} vs gmres={total_gmres_iters}"
        );
        assert!(
            last_gcro < last_gmres,
            "warm GCRO-DR should beat fresh GMRES on shifted solve: last_gcro={last_gcro} vs last_gmres={last_gmres}"
        );
    }

    #[test]
    fn gcro_dr_enforces_memory_cap_and_transposed_solve_parity() {
        let op = ShiftedNonSymOp::new(40, 0.01);
        let b: Vec<f64> = (0..40).map(|i| (i as f64 * 0.21).cos()).collect();
        assert!(matches!(
            GcroDrState::new(
                &b,
                GcroDrConfig {
                    max_bytes: 32,
                    ..GcroDrConfig::default()
                }
            ),
            Err(GcroDrError::MemoryBudgetExceeded { .. })
        ));

        let mut subspace = RecycledSubspace::new(40);
        let mut gcro = GcroDrState::new(&b, GcroDrConfig::default()).unwrap();
        let rep = gcro.run(&op, &b, &mut subspace, 1.0e-10, 20, true).unwrap();
        assert!(rep.converged);
        let mut atx = vec![0.0_f64; 40];
        op.apply_transpose(&gcro.x, &mut atx);
        let diff: Vec<f64> = b.iter().zip(&atx).map(|(bi, ai)| bi - ai).collect();
        assert!(norm2(&diff) / norm2(&b) < 1.0e-9);
    }
}
