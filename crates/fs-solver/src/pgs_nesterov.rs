//! Opt-in Nesterov-accelerated shuffled dual Projected Gauss-Seidel (PGS) solver
//! with O'Donoghue–Candès adaptive gradient restart (MuJoCo 3.11+ `mj_solPGS`).
//!
//! Solves the convex dual contact/constraint quadratic program
//!
//! ```text
//! min_{f in K}  0.5 * f^T * A * f + b^T * f
//! ```
//!
//! where `A` is a symmetric positive-semidefinite Delassus matrix with strictly
//! positive diagonal (`A_ii > 0`), `b` is the unconstrained constraint violation
//! vector (`J * a_smooth - a_ref`), and `K` is a Cartesian product of:
//! - [`ConstraintBlock::Equality`] (`f_i in (-inf, +inf)`),
//! - [`ConstraintBlock::BoxBounded`] (`f_i in [lower, upper]`, e.g. dry frictionloss),
//! - [`ConstraintBlock::NonNegative`] (`f_i >= 0`, unilateral limits / pyramidal contacts),
//! - [`ConstraintBlock::EllipticCone`] (`f_0 >= 0`, `||f_T / mu||_2 <= f_0`, `dim in {3, 4, 6}`).
//!
//! Key guarantees:
//! - `#![forbid(unsafe_code)]`, zero `.mul_add` (cross-ISA deterministic `f64`),
//!   zero `HashMap`.
//! - All configuration — including Nesterov enablement, block shuffle enablement,
//!   and explicit PCG32 seed — is passed strictly via [`PgsNesterovConfig`]
//!   (never via global or thread-local mutable state).
//! - Warm solves using [`PgsNesterovWorkspace`] perform zero heap allocations.
//! - Authority class: `Estimate` (iterative dual PGS; exact complementarity is
//!   bounded by the reported `final_improvement`).

#![forbid(unsafe_code)]

use core::fmt;

const MIN_DIAG: f64 = 1.0e-15;

/// Errors returned by [`solve_pgs_nesterov`].
#[derive(Debug, Clone, PartialEq)]
pub enum PgsNesterovError {
    /// Dimension mismatch between `a_dense`, `b`, `force`, and block descriptors.
    DimensionMismatch {
        /// Human-readable role of the mismatched slice.
        label: &'static str,
        /// Expected element count.
        expected: usize,
        /// Actual element count provided.
        actual: usize,
    },
    /// Invalid solver configuration parameter.
    InvalidConfig {
        /// Short machine-stable reason.
        reason: &'static str,
    },
    /// Invalid or overlapping constraint block specification.
    InvalidBlock {
        /// Block index in `blocks`.
        block_index: usize,
        /// Short machine-stable reason.
        reason: &'static str,
    },
    /// Non-finite (`NaN` or `±Inf`) entry in input matrix, vector, or initial force.
    NonFinite {
        /// Role of the buffer containing the non-finite entry.
        label: &'static str,
        /// Flat index where the non-finite value occurred.
        index: usize,
    },
    /// Diagonal entry `A_ii` is non-positive or below `MIN_DIAG`.
    NonPositiveDiagonal {
        /// Row index `i`.
        row: usize,
        /// Value `A_ii`.
        value: f64,
    },
}

impl fmt::Display for PgsNesterovError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch {
                label,
                expected,
                actual,
            } => write!(
                f,
                "pgs_nesterov '{label}' length mismatch: expected {expected}, got {actual}"
            ),
            Self::InvalidConfig { reason } => write!(f, "invalid pgs_nesterov config: {reason}"),
            Self::InvalidBlock {
                block_index,
                reason,
            } => write!(f, "invalid constraint block {block_index}: {reason}"),
            Self::NonFinite { label, index } => {
                write!(f, "non-finite value in '{label}' at index {index}")
            }
            Self::NonPositiveDiagonal { row, value } => {
                write!(f, "non-positive diagonal A[{row},{row}] = {value}")
            }
        }
    }
}

impl std::error::Error for PgsNesterovError {}

/// One atomic constraint block in the dual QP feasible set `K`.
///
/// The list of blocks passed to [`solve_pgs_nesterov`] must partition `0..n`
/// without overlaps or gaps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConstraintBlock {
    /// Bilateral equality row (`f[row] in (-inf, +inf)`).
    Equality {
        /// Row index in `0..n`.
        row: usize,
    },
    /// Box-bounded row (`lower <= f[row] <= upper`, e.g. dry joint/tendon frictionloss).
    BoxBounded {
        /// Row index in `0..n`.
        row: usize,
        /// Inclusive lower force bound.
        lower: f64,
        /// Inclusive upper force bound (`>= lower`).
        upper: f64,
    },
    /// Unilateral nonnegative row (`f[row] >= 0`, e.g. limits, frictionless contact,
    /// or pyramidal friction facet).
    NonNegative {
        /// Row index in `0..n`.
        row: usize,
    },
    /// Coupled elliptic friction cone block covering contiguous rows
    /// `start .. start + dim` (`dim in {3, 4, 6}`):
    /// `f[start] >= 0` and `sum_{k=1..dim} (f[start+k] / mu[k-1])^2 <= f[start]^2`.
    EllipticCone {
        /// Starting normal row index (`start + dim <= n`).
        start: usize,
        /// Contact dimension (`3`, `4`, or `6`).
        dim: usize,
        /// Positive friction coefficients `mu[0..dim-1]` (trailing entries ignored).
        mu: [f64; 5],
    },
}

impl ConstraintBlock {
    /// Number of scalar rows owned by this block.
    #[inline]
    #[must_use]
    pub const fn row_count(&self) -> usize {
        match *self {
            Self::Equality { .. } | Self::BoxBounded { .. } | Self::NonNegative { .. } => 1,
            Self::EllipticCone { dim, .. } => dim,
        }
    }

    /// Starting row index of this block.
    #[inline]
    #[must_use]
    pub const fn start_row(&self) -> usize {
        match *self {
            Self::Equality { row } | Self::BoxBounded { row, .. } | Self::NonNegative { row } => {
                row
            }
            Self::EllipticCone { start, .. } => start,
        }
    }
}

/// Configuration for [`solve_pgs_nesterov`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PgsNesterovConfig {
    /// Maximum number of full PGS sweeps.
    pub max_iterations: usize,
    /// Termination threshold on scaled per-sweep quadratic objective improvement.
    pub tolerance: f64,
    /// Positive inertia/problem scale multiplying raw sweep improvement before
    /// comparing to `tolerance` (defaults to `1.0`).
    pub improvement_scale: f64,
    /// Enable Nesterov extrapolation `beta = (k - 1) / (k + 2)` with
    /// O'Donoghue–Candès adaptive gradient restart.
    pub enable_nesterov: bool,
    /// Enable deterministic PCG32 Fisher-Yates block shuffling each sweep.
    pub enable_shuffle: bool,
    /// Explicit seed for the PCG32 block shuffler (deterministic across runs).
    pub shuffle_seed: u64,
    /// Optional MuJoCo `mj_solNoSlip` dual post-processing iterations (`0` disables,
    /// matching `<option noslip_iterations="..."/>`). Holds normal forces fixed and
    /// sweeps dry frictionloss, opposing pyramidal edge pairs, and elliptic tangent
    /// QCQPs with tangential regularization `R_t = 0` to eliminate viscous creep.
    pub noslip_iterations: usize,
    /// Scaled quadratic improvement stopping threshold for the dual NoSlip pass
    /// (default `1e-10`, matching `<option noslip_tolerance="..."/>`).
    pub noslip_tolerance: f64,
}

impl Default for PgsNesterovConfig {
    fn default() -> Self {
        Self {
            max_iterations: 200,
            tolerance: 1.0e-10,
            improvement_scale: 1.0,
            enable_nesterov: true,
            enable_shuffle: true,
            shuffle_seed: 0,
            noslip_iterations: 0,
            noslip_tolerance: 1.0e-10,
        }
    }
}

/// Reusable scratch workspace enabling zero-allocation warm solves.
#[derive(Debug, Clone, Default)]
pub struct PgsNesterovWorkspace {
    force_prev: Vec<f64>,
    force_momentum: Vec<f64>,
    diag_inv: Vec<f64>,
    order: Vec<usize>,
    covered: Vec<bool>,
}

impl PgsNesterovWorkspace {
    /// Allocate workspace pre-sized for `max_rows` rows and `max_blocks` blocks.
    #[must_use]
    pub fn with_capacity(max_rows: usize, max_blocks: usize) -> Self {
        Self {
            force_prev: Vec::with_capacity(max_rows),
            force_momentum: Vec::with_capacity(max_rows),
            diag_inv: Vec::with_capacity(max_rows),
            order: Vec::with_capacity(max_blocks),
            covered: Vec::with_capacity(max_rows),
        }
    }

    fn prepare(&mut self, n: usize, nblocks: usize) {
        self.force_prev.resize(n, 0.0);
        self.force_momentum.resize(n, 0.0);
        self.diag_inv.resize(n, 0.0);
        self.covered.clear();
        self.covered.resize(n, false);
        self.order.clear();
        for b in 0..nblocks {
            self.order.push(b);
        }
    }
}

/// Diagnostic receipt returned by [`solve_pgs_nesterov`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PgsNesterovReceipt {
    /// Number of PGS sweeps executed.
    pub iterations: usize,
    /// Number of O'Donoghue–Candès Nesterov adaptive gradient restarts triggered.
    pub nesterov_restarts: usize,
    /// `true` iff scaled sweep improvement dropped below `config.tolerance`.
    pub converged: bool,
    /// Scaled quadratic improvement on the final sweep.
    pub final_improvement: f64,
    /// Final dual objective value `0.5 * f^T * A * f + b^T * f`.
    pub final_dual_cost: f64,
    /// Number of dual NoSlip (`mj_solNoSlip`) post-processing sweeps executed (`0` when disabled).
    pub noslip_iterations: usize,
}

/// Deterministic PCG32 generator (matching MuJoCo `engine_solver.c` `pcg32_next`).
#[derive(Clone, Copy)]
struct Pcg32 {
    state: u64,
    inc: u64,
}

impl Pcg32 {
    fn new(seed: u64) -> Self {
        let mut rng = Self {
            state: seed,
            inc: 1,
        };
        let _ = rng.next_u32();
        rng
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old
            .wrapping_mul(6_364_136_223_846_793_005_u64)
            .wrapping_add(self.inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    /// Fisher-Yates in-place shuffle using Lemire's unbiased multiply-high reduction.
    fn shuffle_usize(&mut self, slice: &mut [usize]) {
        let len = slice.len();
        if len <= 1 {
            return;
        }
        for i in (1..len).rev() {
            let bound = (i + 1) as u64;
            let j = (((self.next_u32() as u64) * bound) >> 32) as usize;
            slice.swap(i, j);
        }
    }
}

/// Pure IEEE-754 dot product (no FMA).
#[inline]
fn dot_plain(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

/// Evaluate dual objective `0.5 * f^T * A * f + b^T * f`.
#[must_use]
pub fn evaluate_dual_cost(a_dense: &[f64], b: &[f64], force: &[f64]) -> f64 {
    let n = b.len();
    let mut cost = 0.0;
    for i in 0..n {
        let row = &a_dense[(i * n)..((i + 1) * n)];
        let af_i = dot_plain(row, force);
        cost += force[i] * (0.5 * af_i + b[i]);
    }
    cost
}

/// Project a single constraint block of `force` onto its feasible set `K_b`.
fn project_block(block: &ConstraintBlock, force: &mut [f64]) {
    match *block {
        ConstraintBlock::Equality { .. } => {}
        ConstraintBlock::BoxBounded { row, lower, upper } => {
            force[row] = force[row].clamp(lower, upper);
        }
        ConstraintBlock::NonNegative { row } => {
            if force[row] < 0.0 {
                force[row] = 0.0;
            }
        }
        ConstraintBlock::EllipticCone { start, dim, mu } => {
            let td = dim - 1;
            let f_n = force[start];
            let mut norm_sq = 0.0;
            for k in 0..td {
                let s = force[start + 1 + k] / mu[k];
                norm_sq += s * s;
            }
            let r = norm_sq.sqrt();
            if r <= f_n {
                // Already strictly inside or on the cone.
                return;
            }
            if r <= -f_n || r <= MIN_DIAG {
                // Inside polar cone -> project to apex (0, 0).
                for k in 0..dim {
                    force[start + k] = 0.0;
                }
                return;
            }
            // Orthogonal projection in scaled coordinates onto cone boundary.
            let new_fn = 0.5 * (f_n + r);
            let scale = new_fn / r;
            force[start] = new_fn;
            for k in 0..td {
                force[start + 1 + k] *= scale;
            }
        }
    }
}

/// Cholesky factor and solve `(H + lambda * I) x = rhs` for SPD `m x m` (`m <= 5`).
/// Returns `None` if not positive definite.
fn solve_spd_small<const M: usize>(
    h: &[[f64; 5]; 5],
    lambda: f64,
    rhs: &[f64; 5],
    dim: usize,
) -> Option<[f64; 5]> {
    debug_assert!(dim <= M && M <= 5);
    let mut max_diag = 0.0_f64;
    for j in 0..dim {
        let d = (h[j][j] + lambda).abs();
        if !d.is_finite() {
            return None;
        }
        if d > max_diag {
            max_diag = d;
        }
    }
    let min_pivot = (1.0e-30 * max_diag.max(MIN_DIAG)).max(1.0e-300);
    let mut l = [[0.0_f64; 5]; 5];
    for j in 0..dim {
        let mut s = h[j][j] + lambda;
        for k in 0..j {
            s -= l[j][k] * l[j][k];
        }
        if !(s > min_pivot && s.is_finite()) {
            return None;
        }
        let ljj = s.sqrt();
        let inv = 1.0 / ljj;
        l[j][j] = ljj;
        for i in (j + 1)..dim {
            let mut t = h[i][j];
            for k in 0..j {
                t -= l[i][k] * l[j][k];
            }
            l[i][j] = t * inv;
        }
    }
    let mut y = [0.0_f64; 5];
    for i in 0..dim {
        let mut s = rhs[i];
        for k in 0..i {
            s -= l[i][k] * y[k];
        }
        y[i] = s / l[i][i];
    }
    let mut x = [0.0_f64; 5];
    for i in (0..dim).rev() {
        let mut s = y[i];
        for k in (i + 1)..dim {
            s -= l[k][i] * x[k];
        }
        x[i] = s / l[i][i];
    }
    Some(x)
}

/// Solve `min_{||y||_2 <= 1} 0.5 * y^T * H * y + c^T * y` for SPD `td x td` (`td <= 5`)
/// via unconstrained Cholesky + safeguarded Newton on the secular equation
/// `|| (H + la * I)^{-1} c ||_2^2 = 1`.
fn solve_unit_ball_qcqp(h: &[[f64; 5]; 5], c: &[f64; 5], td: usize) -> [f64; 5] {
    let mut neg_c = [0.0_f64; 5];
    let mut c_norm_sq = 0.0;
    for k in 0..td {
        neg_c[k] = -c[k];
        c_norm_sq += c[k] * c[k];
    }
    if !(c_norm_sq > 0.0 && c_norm_sq.is_finite()) {
        return [0.0; 5];
    }

    // 1. Try unconstrained interior optimum.
    if let Some(y0) = solve_spd_small::<5>(h, 0.0, &neg_c, td) {
        let mut y_sq = 0.0;
        for &v in &y0[..td] {
            y_sq += v * v;
        }
        if y_sq <= 1.0 {
            return y0;
        }
    }

    // 2. Active boundary ||y(la)||_2 = 1: secular Newton with exact bracket [lo, hi].
    //    For H >= 0, ||(H + la*I)^{-1} c|| <= ||c|| / la, so la = ||c|| is a guaranteed upper bound.
    let mut lo = 0.0_f64;
    let mut hi = c_norm_sq.sqrt();
    let mut la = 0.5 * hi;
    let mut best_y = [0.0_f64; 5];

    // Ensure upper bound really satisfies ||y(hi)|| <= 1 (handles slight numerical slack).
    for _ in 0..8 {
        if let Some(yh) = solve_spd_small::<5>(h, hi, &neg_c, td) {
            let mut n2 = 0.0;
            for &v in &yh[..td] {
                n2 += v * v;
            }
            best_y = yh;
            if n2 <= 1.0 {
                break;
            }
        }
        hi *= 2.0;
    }

    for _ in 0..40 {
        let Some(y) = solve_spd_small::<5>(h, la, &neg_c, td) else {
            lo = la;
            la = 0.5 * (lo + hi);
            continue;
        };
        let mut n2 = 0.0;
        for &v in &y[..td] {
            n2 += v * v;
        }
        best_y = y;
        let phi = n2 - 1.0;
        if phi.abs() <= 1.0e-12 {
            break;
        }
        if phi > 0.0 {
            lo = la;
        } else {
            hi = la;
        }

        // Exact derivative of phi(la) = ||y(la)||^2 - 1 is -2 * y^T * (H + la*I)^{-1} * y.
        let next_la = if let Some(dy) = solve_spd_small::<5>(h, la, &y, td) {
            let mut y_dy = 0.0;
            for k in 0..td {
                y_dy += y[k] * dy[k];
            }
            let dphi = -2.0 * y_dy;
            if dphi < 0.0 && dphi.is_finite() {
                let step = phi / dphi;
                if step.is_finite() {
                    let cand = la - step;
                    if cand > lo && cand < hi {
                        cand
                    } else {
                        0.5 * (lo + hi)
                    }
                } else {
                    0.5 * (lo + hi)
                }
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };

        if (next_la - la).abs() <= 1.0e-13 * (1.0 + la) {
            break;
        }
        la = next_la;
    }

    // Final exact radial normalization onto ||y||_2 <= 1 if tiny positive roundoff remains.
    let mut n2 = 0.0;
    for &v in &best_y[..td] {
        n2 += v * v;
    }
    if n2 > 1.0 {
        let inv = 1.0 / n2.sqrt();
        for v in &mut best_y[..td] {
            *v *= inv;
        }
        let mut n2_after = 0.0;
        for &v in &best_y[..td] {
            n2_after += v * v;
        }
        if n2_after > 1.0 {
            let inv2 = 1.0_f64.next_down() / n2_after.sqrt();
            for v in &mut best_y[..td] {
                *v *= inv2;
            }
        }
    }
    best_y
}

/// Perform one full PGS sweep over `blocks` in `order`, returning the total
/// nonnegative dual quadratic objective reduction.
fn pgs_sweep_dense(
    a_dense: &[f64],
    b: &[f64],
    diag_inv: &[f64],
    blocks: &[ConstraintBlock],
    order: &[usize],
    force: &mut [f64],
) -> f64 {
    let n = b.len();
    let mut improvement = 0.0_f64;

    for &bidx in order {
        match blocks[bidx] {
            ConstraintBlock::Equality { row } => {
                let a_row = &a_dense[(row * n)..((row + 1) * n)];
                let r_i = b[row] + dot_plain(a_row, force);
                let old_f = force[row];
                let new_f = old_f - r_i * diag_inv[row];
                let delta = new_f - old_f;
                if delta != 0.0 {
                    force[row] = new_f;
                    let dec = -(r_i * delta + 0.5 * a_dense[row * n + row] * delta * delta);
                    if dec > 0.0 {
                        improvement += dec;
                    }
                }
            }
            ConstraintBlock::BoxBounded { row, lower, upper } => {
                let a_row = &a_dense[(row * n)..((row + 1) * n)];
                let r_i = b[row] + dot_plain(a_row, force);
                let old_f = force[row];
                let new_f = (old_f - r_i * diag_inv[row]).clamp(lower, upper);
                let delta = new_f - old_f;
                if delta != 0.0 {
                    force[row] = new_f;
                    let dec = -(r_i * delta + 0.5 * a_dense[row * n + row] * delta * delta);
                    if dec > 0.0 {
                        improvement += dec;
                    }
                }
            }
            ConstraintBlock::NonNegative { row } => {
                let a_row = &a_dense[(row * n)..((row + 1) * n)];
                let r_i = b[row] + dot_plain(a_row, force);
                let old_f = force[row];
                let cand = old_f - r_i * diag_inv[row];
                let new_f = if cand > 0.0 { cand } else { 0.0 };
                let delta = new_f - old_f;
                if delta != 0.0 {
                    force[row] = new_f;
                    let dec = -(r_i * delta + 0.5 * a_dense[row * n + row] * delta * delta);
                    if dec > 0.0 {
                        improvement += dec;
                    }
                }
            }
            ConstraintBlock::EllipticCone { start, dim, mu } => {
                let td = dim - 1;
                let mut old_block = [0.0_f64; 6];
                let mut r_old = [0.0_f64; 6];
                for k in 0..dim {
                    let row = start + k;
                    old_block[k] = force[row];
                    r_old[k] = b[row] + dot_plain(&a_dense[(row * n)..((row + 1) * n)], force);
                }

                // 1. Update normal component first (holding tangents fixed).
                let cand_fn = old_block[0] - r_old[0] * diag_inv[start];
                let new_fn = if cand_fn > 0.0 { cand_fn } else { 0.0 };
                force[start] = new_fn;

                if new_fn <= MIN_DIAG {
                    force[start] = 0.0;
                    for k in 1..dim {
                        force[start + k] = 0.0;
                    }
                } else {
                    // 2. Solve scaled tangent unit-ball QCQP holding f_n = new_fn fixed.
                    //    Residual c_T = b_T + sum_{j not in T} A_{Tj} f_j
                    //                 = r_old[1..] + A_{T,0} * (new_fn - old_fn) - A_{TT} * old_T.
                    let d_fn = new_fn - old_block[0];
                    let mut h_scaled = [[0.0_f64; 5]; 5];
                    let mut c_scaled = [0.0_f64; 5];
                    let inv_fn = 1.0 / new_fn;
                    for i in 0..td {
                        let row_i = start + 1 + i;
                        let mut c_i = r_old[1 + i] + a_dense[row_i * n + start] * d_fn;
                        for j in 0..td {
                            let a_ij = a_dense[row_i * n + (start + 1 + j)];
                            c_i -= a_ij * old_block[1 + j];
                            h_scaled[i][j] = mu[i] * mu[j] * a_ij;
                        }
                        c_scaled[i] = mu[i] * c_i * inv_fn;
                    }

                    let y = solve_unit_ball_qcqp(&h_scaled, &c_scaled, td);
                    for i in 0..td {
                        force[start + 1 + i] = mu[i] * new_fn * y[i];
                    }
                    // Guard 1-ULP roundoff in `(mu[i] * new_fn * y[i]) / mu[i]`.
                    let mut scaled_sq = 0.0;
                    for i in 0..td {
                        let s = force[start + 1 + i] / mu[i];
                        scaled_sq += s * s;
                    }
                    let scaled_n = scaled_sq.sqrt();
                    if scaled_n > new_fn {
                        let tighten = new_fn.next_down() / scaled_n;
                        for i in 0..td {
                            force[start + 1 + i] *= tighten;
                        }
                    }
                }

                // Exact block quadratic objective decrease: -(d^T r_old + 0.5 * d^T A_BB d).
                let mut delta = [0.0_f64; 6];
                let mut lin = 0.0;
                let mut quad = 0.0;
                for k in 0..dim {
                    delta[k] = force[start + k] - old_block[k];
                    lin += delta[k] * r_old[k];
                }
                for i in 0..dim {
                    let row_i = start + i;
                    let mut ad_i = 0.0;
                    for j in 0..dim {
                        ad_i += a_dense[row_i * n + (start + j)] * delta[j];
                    }
                    quad += delta[i] * ad_i;
                }
                let dec = -(lin + 0.5 * quad);
                if dec > 0.0 {
                    improvement += dec;
                }
            }
        }
    }

    improvement
}

/// Solve the convex dual contact/constraint QP using opt-in Nesterov-accelerated
/// shuffled Projected Gauss-Seidel with O'Donoghue–Candès adaptive gradient restart.
///
/// Updates `force` in place (using its initial contents as a warmstart after
/// projecting onto `K`). Warm calls reusing `ws` perform zero heap allocations.
pub fn solve_pgs_nesterov(
    a_dense: &[f64],
    b: &[f64],
    blocks: &[ConstraintBlock],
    config: &PgsNesterovConfig,
    force: &mut [f64],
    ws: &mut PgsNesterovWorkspace,
) -> Result<PgsNesterovReceipt, PgsNesterovError> {
    let n = b.len();
    let expected_a = n
        .checked_mul(n)
        .ok_or(PgsNesterovError::InvalidConfig {
            reason: "n * n overflowed usize",
        })?;
    if a_dense.len() != expected_a {
        return Err(PgsNesterovError::DimensionMismatch {
            label: "a_dense",
            expected: expected_a,
            actual: a_dense.len(),
        });
    }
    if force.len() != n {
        return Err(PgsNesterovError::DimensionMismatch {
            label: "force",
            expected: n,
            actual: force.len(),
        });
    }
    if config.max_iterations == 0 {
        return Err(PgsNesterovError::InvalidConfig {
            reason: "max_iterations must be > 0",
        });
    }
    if !(config.tolerance.is_finite() && config.tolerance >= 0.0) {
        return Err(PgsNesterovError::InvalidConfig {
            reason: "tolerance must be finite and nonnegative",
        });
    }
    if !(config.improvement_scale.is_finite() && config.improvement_scale > 0.0) {
        return Err(PgsNesterovError::InvalidConfig {
            reason: "improvement_scale must be finite and positive",
        });
    }
    if !(config.noslip_tolerance.is_finite() && config.noslip_tolerance >= 0.0) {
        return Err(PgsNesterovError::InvalidConfig {
            reason: "noslip_tolerance must be finite and nonnegative",
        });
    }

    for (idx, &v) in a_dense.iter().enumerate() {
        if !v.is_finite() {
            return Err(PgsNesterovError::NonFinite {
                label: "a_dense",
                index: idx,
            });
        }
    }
    for (idx, &v) in b.iter().enumerate() {
        if !v.is_finite() {
            return Err(PgsNesterovError::NonFinite {
                label: "b",
                index: idx,
            });
        }
    }
    for (idx, &v) in force.iter().enumerate() {
        if !v.is_finite() {
            return Err(PgsNesterovError::NonFinite {
                label: "force",
                index: idx,
            });
        }
    }

    ws.prepare(n, blocks.len());

    // Validate block partition covers 0..n with no overlaps or gaps.
    let mut covered_count = 0usize;
    for (bidx, block) in blocks.iter().enumerate() {
        match *block {
            ConstraintBlock::Equality { row } | ConstraintBlock::NonNegative { row } => {
                if row >= n {
                    return Err(PgsNesterovError::InvalidBlock {
                        block_index: bidx,
                        reason: "row index out of bounds",
                    });
                }
                if ws.covered[row] {
                    return Err(PgsNesterovError::InvalidBlock {
                        block_index: bidx,
                        reason: "duplicate row ownership across blocks",
                    });
                }
                ws.covered[row] = true;
                covered_count += 1;
            }
            ConstraintBlock::BoxBounded { row, lower, upper } => {
                if row >= n {
                    return Err(PgsNesterovError::InvalidBlock {
                        block_index: bidx,
                        reason: "row index out of bounds",
                    });
                }
                if !(lower.is_finite() && upper.is_finite() && lower <= upper) {
                    return Err(PgsNesterovError::InvalidBlock {
                        block_index: bidx,
                        reason: "box bounds must be finite with lower <= upper",
                    });
                }
                if ws.covered[row] {
                    return Err(PgsNesterovError::InvalidBlock {
                        block_index: bidx,
                        reason: "duplicate row ownership across blocks",
                    });
                }
                ws.covered[row] = true;
                covered_count += 1;
            }
            ConstraintBlock::EllipticCone { start, dim, mu } => {
                if dim != 3 && dim != 4 && dim != 6 {
                    return Err(PgsNesterovError::InvalidBlock {
                        block_index: bidx,
                        reason: "elliptic cone dim must be 3, 4, or 6",
                    });
                }
                if start + dim > n {
                    return Err(PgsNesterovError::InvalidBlock {
                        block_index: bidx,
                        reason: "elliptic cone block exceeds problem dimension",
                    });
                }
                for &m in &mu[..(dim - 1)] {
                    if !(m.is_finite() && m > 0.0) {
                        return Err(PgsNesterovError::InvalidBlock {
                            block_index: bidx,
                            reason: "elliptic cone friction coefficients must be finite and positive",
                        });
                    }
                }
                for k in 0..dim {
                    if ws.covered[start + k] {
                        return Err(PgsNesterovError::InvalidBlock {
                            block_index: bidx,
                            reason: "duplicate row ownership across blocks",
                        });
                    }
                    ws.covered[start + k] = true;
                    covered_count += 1;
                }
            }
        }
    }
    if covered_count != n {
        return Err(PgsNesterovError::InvalidBlock {
            block_index: blocks.len(),
            reason: "constraint blocks must partition all rows 0..n without gaps",
        });
    }

    if n == 0 {
        return Ok(PgsNesterovReceipt {
            iterations: 0,
            nesterov_restarts: 0,
            converged: true,
            final_improvement: 0.0,
            final_dual_cost: 0.0,
            noslip_iterations: 0,
        });
    }

    // Precompute diagonal reciprocals and ensure positive diagonals.
    for i in 0..n {
        let d = a_dense[i * n + i];
        if !(d >= MIN_DIAG && d.is_finite()) {
            return Err(PgsNesterovError::NonPositiveDiagonal { row: i, value: d });
        }
        ws.diag_inv[i] = 1.0 / d;
    }

    // Project initial warmstart onto feasible set K.
    for block in blocks {
        project_block(block, force);
    }
    if config.enable_nesterov {
        ws.force_prev.copy_from_slice(force);
    }

    let mut rng = Pcg32::new(config.shuffle_seed);
    let mut nesterov_k = 0usize;
    let mut nesterov_restarts = 0usize;
    let mut iterations = 0usize;
    let mut last_improvement = 0.0_f64;
    let mut converged = false;

    for iter in 0..config.max_iterations {
        // 1. Nesterov momentum extrapolation + feasible projection.
        if config.enable_nesterov {
            let beta = if iter > 0 && nesterov_k > 1 {
                ((nesterov_k - 1) as f64) / ((nesterov_k + 2) as f64)
            } else {
                0.0
            };
            if beta > 0.0 {
                for i in 0..n {
                    let fs = force[i];
                    let fn_ext = fs + beta * (fs - ws.force_prev[i]);
                    ws.force_prev[i] = fs;
                    force[i] = fn_ext;
                }
                for block in blocks {
                    project_block(block, force);
                }
                ws.force_momentum.copy_from_slice(force);
            } else {
                ws.force_prev.copy_from_slice(force);
                ws.force_momentum.copy_from_slice(force);
            }
        }

        // 2. Optional deterministic Fisher-Yates block shuffle.
        if config.enable_shuffle {
            rng.shuffle_usize(&mut ws.order);
        }

        // 3. One full PGS sweep over all constraint blocks.
        let raw_imp = pgs_sweep_dense(a_dense, b, &ws.diag_inv, blocks, &ws.order, force);
        let scaled_imp = raw_imp * config.improvement_scale;
        last_improvement = scaled_imp;
        iterations = iter + 1;

        // 4. O'Donoghue–Candès adaptive gradient restart:
        //    restart when correction (f_new - f_mom) opposes extrapolation (f_mom - f_prev).
        let mut restart = false;
        if config.enable_nesterov {
            if iter > 0 {
                let mut dot_ce = 0.0;
                for i in 0..n {
                    let corr = force[i] - ws.force_momentum[i];
                    let extr = ws.force_momentum[i] - ws.force_prev[i];
                    dot_ce += corr * extr;
                }
                restart = dot_ce < 0.0;
            }
            if restart {
                nesterov_k = 0;
                nesterov_restarts += 1;
            } else {
                nesterov_k += 1;
            }
        }

        if !restart && scaled_imp < config.tolerance {
            converged = true;
            break;
        }
    }

    let final_dual_cost = evaluate_dual_cost(a_dense, b, force);
    Ok(PgsNesterovReceipt {
        iterations,
        nesterov_restarts,
        converged,
        final_improvement: last_improvement,
        final_dual_cost,
        noslip_iterations: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a coupled SPD Delassus matrix with nontrivial off-diagonal condition number.
    fn make_ill_conditioned_spd(n: usize) -> Vec<f64> {
        // Tridiagonal + weak global coupling (condition number ~ 80-150), classic PGS stress test.
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            a[i * n + i] = 2.04;
            if i + 1 < n {
                a[i * n + (i + 1)] = -0.96;
                a[(i + 1) * n + i] = -0.96;
            }
            for j in 0..n {
                a[i * n + j] += 0.02 / ((1 + i.abs_diff(j)) as f64);
            }
        }
        a
    }

    #[test]
    fn nesterov_shuffled_pgs_accelerates_convergence_and_agrees_with_plain_pgs() {
        let n = 16;
        let a = make_ill_conditioned_spd(n);
        let b: Vec<f64> = (0..n)
            .map(|i| -1.5 + 0.2 * (i as f64) * if i % 3 == 0 { 1.0 } else { -1.0 })
            .collect();

        // Mix Equality, BoxBounded (frictionloss), NonNegative (limits), and two 3D EllipticCones.
        let blocks = vec![
            ConstraintBlock::Equality { row: 0 },
            ConstraintBlock::Equality { row: 1 },
            ConstraintBlock::BoxBounded {
                row: 2,
                lower: -0.4,
                upper: 0.4,
            },
            ConstraintBlock::BoxBounded {
                row: 3,
                lower: -0.5,
                upper: 0.5,
            },
            ConstraintBlock::NonNegative { row: 4 },
            ConstraintBlock::NonNegative { row: 5 },
            ConstraintBlock::NonNegative { row: 6 },
            ConstraintBlock::NonNegative { row: 7 },
            ConstraintBlock::NonNegative { row: 8 },
            ConstraintBlock::NonNegative { row: 9 },
            ConstraintBlock::EllipticCone {
                start: 10,
                dim: 3,
                mu: [0.6, 0.4, 0.0, 0.0, 0.0],
            },
            ConstraintBlock::EllipticCone {
                start: 13,
                dim: 3,
                mu: [0.5, 0.5, 0.0, 0.0, 0.0],
            },
        ];

        let mut ws = PgsNesterovWorkspace::with_capacity(n, blocks.len());

        // Plain deterministic unshuffled PGS baseline.
        let mut f_plain = vec![0.0; n];
        let cfg_plain = PgsNesterovConfig {
            max_iterations: 4000,
            tolerance: 1.0e-14,
            improvement_scale: 1.0,
            enable_nesterov: false,
            enable_shuffle: false,
            shuffle_seed: 0,
            ..PgsNesterovConfig::default()
        };
        let rec_plain =
            solve_pgs_nesterov(&a, &b, &blocks, &cfg_plain, &mut f_plain, &mut ws).unwrap();
        assert!(rec_plain.converged);

        // Nesterov + shuffled PGS.
        let mut f_nest = vec![0.0; n];
        let cfg_nest = PgsNesterovConfig {
            max_iterations: 4000,
            tolerance: 1.0e-14,
            improvement_scale: 1.0,
            enable_nesterov: true,
            enable_shuffle: true,
            shuffle_seed: 42,
            ..PgsNesterovConfig::default()
        };
        let rec_nest =
            solve_pgs_nesterov(&a, &b, &blocks, &cfg_nest, &mut f_nest, &mut ws).unwrap();
        assert!(rec_nest.converged);

        // Nesterov must significantly cut iterations on the coupled chain AND reach the same unique optimum!
        assert!(
            rec_nest.iterations < rec_plain.iterations,
            "expected Nesterov ({}) < plain PGS ({})",
            rec_nest.iterations,
            rec_plain.iterations
        );
        assert!(
            (rec_nest.final_dual_cost - rec_plain.final_dual_cost).abs()
                < 1.0e-8 * (1.0 + rec_plain.final_dual_cost.abs()),
            "dual cost mismatch: nest={} vs plain={}",
            rec_nest.final_dual_cost,
            rec_plain.final_dual_cost
        );
        for i in 0..n {
            assert!(
                (f_nest[i] - f_plain[i]).abs() < 1.0e-5,
                "force[{i}] mismatch: nest={} vs plain={}",
                f_nest[i],
                f_plain[i]
            );
        }

        // Verify strict feasibility of both elliptic cones and box/nonnegative bounds.
        assert!(f_nest[2] >= -0.4 - 1e-12 && f_nest[2] <= 0.4 + 1e-12);
        assert!(f_nest[3] >= -0.5 - 1e-12 && f_nest[3] <= 0.5 + 1e-12);
        for &v in &f_nest[4..10] {
            assert!(v >= -1e-12);
        }
        for (start, mu) in [(10usize, [0.6_f64, 0.4]), (13usize, [0.5_f64, 0.5])] {
            let fn_val = f_nest[start];
            assert!(fn_val >= 0.0);
            let t_norm = ((f_nest[start + 1] / mu[0]).powi(2)
                + (f_nest[start + 2] / mu[1]).powi(2))
            .sqrt();
            assert!(
                t_norm <= fn_val + 1e-12,
                "elliptic cone violated: t_norm={t_norm} > fn={fn_val}"
            );
        }

        // Bitwise determinism with identical config seed.
        let mut f_repeat = vec![0.0; n];
        let rec_repeat =
            solve_pgs_nesterov(&a, &b, &blocks, &cfg_nest, &mut f_repeat, &mut ws).unwrap();
        assert_eq!(rec_repeat, rec_nest);
        assert_eq!(f_repeat, f_nest);
    }

    #[test]
    fn pgs_nesterov_handles_6d_elliptic_cone_and_fails_closed_on_invalid_inputs() {
        // 6-DOF rolling/torsional contact cone with anisotropic friction.
        let n = 6;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            a[i * n + i] = 4.0 + 0.5 * (i as f64);
        }
        a[0 * n + 1] = 0.2;
        a[1 * n + 0] = 0.2;
        a[1 * n + 3] = -0.15;
        a[3 * n + 1] = -0.15;
        let b = [-8.0, 5.0, -4.0, 3.0, -2.0, 1.5];
        let mu = [0.5, 0.4, 0.1, 0.05, 0.05];
        let blocks = [ConstraintBlock::EllipticCone {
            start: 0,
            dim: 6,
            mu,
        }];
        let mut f = vec![0.0; n];
        let mut ws = PgsNesterovWorkspace::with_capacity(n, 1);
        let rec = solve_pgs_nesterov(
            &a,
            &b,
            &blocks,
            &PgsNesterovConfig::default(),
            &mut f,
            &mut ws,
        )
        .unwrap();
        assert!(rec.converged);
        assert!(f[0] > 0.0);
        let mut scaled_sq = 0.0;
        for k in 0..5 {
            scaled_sq += (f[1 + k] / mu[k]).powi(2);
        }
        assert!(scaled_sq.sqrt() <= f[0] + 1e-12);

        // Fail-closed validation checks.
        let mut bad_a = a.clone();
        bad_a[0] = 0.0;
        assert!(matches!(
            solve_pgs_nesterov(
                &bad_a,
                &b,
                &blocks,
                &PgsNesterovConfig::default(),
                &mut f,
                &mut ws
            ),
            Err(PgsNesterovError::NonPositiveDiagonal { row: 0, .. })
        ));

        let bad_blocks = [ConstraintBlock::Equality { row: 0 }];
        assert!(matches!(
            solve_pgs_nesterov(
                &a,
                &b,
                &bad_blocks,
                &PgsNesterovConfig::default(),
                &mut f,
                &mut ws
            ),
            Err(PgsNesterovError::InvalidBlock { .. })
        ));
    }

    #[test]
    fn pgs_nesterov_handles_condim6_tiny_rolling_friction_on_heavy_body() {
        // Heavy-body Delassus A_ii = 1e-8 with MuJoCo default rolling friction mu_roll = 1e-4:
        // scaled Hessian diagonal mu_roll^2 * A_ii = 1e-16 (below MIN_DIAG = 1e-15).
        // Sticking contact must still solve to exact interior solution f = -A^{-1} b.
        let n = 6;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            a[i * n + i] = 1.0e-8;
        }
        // Normal push yields f_n = 1000 N; gentle tangential/rolling loads stay well inside cone.
        let b = [-1.0e-5, 1.0e-6, -5.0e-7, 1.0e-8, -2.0e-10, 1.5e-10];
        let mu = [1.0, 1.0, 0.005, 1.0e-4, 1.0e-4];
        let blocks = [ConstraintBlock::EllipticCone {
            start: 0,
            dim: 6,
            mu,
        }];
        let mut f = vec![0.0; n];
        let mut ws = PgsNesterovWorkspace::with_capacity(n, 1);
        let cfg = PgsNesterovConfig {
            max_iterations: 50,
            tolerance: 1.0e-18,
            ..PgsNesterovConfig::default()
        };
        let rec = solve_pgs_nesterov(&a, &b, &blocks, &cfg, &mut f, &mut ws).unwrap();
        assert!(rec.converged);
        // Exact unconstrained interior optimum: f[k] = -b[k] / a[k,k] = [1000, -100, 50, -1, 0.02, -0.015].
        let expected = [1000.0, -100.0, 50.0, -1.0, 0.02, -0.015];
        for k in 0..6 {
            assert!(
                (f[k] - expected[k]).abs() <= 1.0e-9,
                "row {k}: got {}, expected {}",
                f[k],
                expected[k]
            );
        }
        let mut scaled_sq = 0.0;
        for k in 0..5 {
            scaled_sq += (f[1 + k] / mu[k]).powi(2);
        }
        assert!(scaled_sq.sqrt() <= f[0]);
    }
}
