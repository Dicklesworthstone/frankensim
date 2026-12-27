//! Opt-in `Estimate`-authority unified primal Newton + `primalnoslip` solver
//! (bead `frankensim-mujoco-robotics-k6d9k.30`; MuJoCo 4.1.1 `engine_solver.c`
//! and `engine_core_constraint.c:4609-4661`).
//!
//! # Decisive duality policy
//! Exact **non-associated** Signorini–Coulomb
//! ([`crate::frictional_multicontact::solve_frictional_contacts`]) remains the
//! default `f64` referee solver. This module is strictly **opt-in** and stamps
//! every receipt with:
//! - [`NumericalKind::Estimate`],
//! - [`ColorRank::Estimated`] (`Color::Estimated`),
//! - `model_form = "soft-normal associated-cone"`.
//!
//! Use [`audit_normal_dilation_discrepancy`] to measure the exact model-form
//! normal-dilation difference (`d_normal ~ mu * ||jar_T||`) between this
//! associated-cone solver and the non-associated Signorini–Coulomb referee.
//!
//! # Mechanisms
//! 1. Unified [`ContactDim`] (`Normal1`, `Slide3`, `Spin4`, `Roll6`) with
//!    5-tuple friction `[slide1, slide2, spin, roll1, roll2]` and both
//!    [`ConeEncoding::Elliptic`] and [`ConeEncoding::Pyramidal`] encodings.
//! 2. Closed-form rank-`(dim - 1)` elliptic cone Hessian factor
//!    [`primal_cone_factor`] (`H_c = V^T * V = -d f / d jar`, 2D rotation for
//!    `dim = 3`, Householder reflector for `dim = 4, 6`).
//! 3. Incremental dense forward (`fs_la::chol_update`) and sparse reverse
//!    (`fs_sparse::chol_update`) rank-1 Cholesky updates with `MAX_DOWNDATE = 32`
//!    cancellation guard, `10 * U_quad > L_flops` refactor gate, and adaptive
//!    cone-folding gates (`HessianConeFoldFaster`).
//! 4. 3-tier 1D piecewise-smooth linesearch ([`linesearch_1d`]: Newton ->
//!    Illinois-damped safeguarded secant clipped to `[0.1, 0.9]` -> midpoint
//!    bisection) with cancellation-free `cost(alpha) - cost(0)` evaluation,
//!    plus Hager–Zhang CG fallback ([`hager_zhang_beta`], `eta = 0.01`).
//! 5. Opt-in `primalnoslip` proximal outer loop (`new_shift = R * f` for
//!    elliptic/frictionloss, antisymmetric `+/- 0.5 * R * (f_pos - f_neg)` for
//!    pyramidal), adaptive inner forcing tolerance
//!    `max(tol, min(0.1 * prox_imp, 1e-3))`, pre-shift linearized predictor
//!    `primal_prox_predict`, final polish to `tol`, and diagonal
//!    scale-normalized Newton step + [`solve_elliptic_qcqp_scaled`] for badly
//!    scaled `condim = 6` contacts with tiny rolling friction.
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`), zero `.mul_add` / FMA,
//! deterministic `fs_math::det::sqrt`, zero `HashMap`/`HashSet`/`RefCell`.

#![forbid(unsafe_code)]

use core::fmt;

use fs_evidence::{Color, ColorRank, NumericalKind};
use fs_la::chol_update::{
    DEFAULT_MIN_DIAG_F64, IncrementalCholesky, MAX_DOWNDATE_F64, UpdateKind, chol_factor_dense_f64,
    chol_solve_dense_f64, chol_update_dense_f64, dense_row_update_cost, first_nonzero_col_f64,
    should_fold_cones_dense,
};
use fs_math::det::{hypot as det_hypot, sqrt as det_sqrt};
use fs_simd::wide4::{mul_mat_t_vec_strip_f64, mul_mat_vec_block_f64, sqr_mat_td_tile4_f64};
use fs_sparse::chol_update::{
    DEFAULT_MIN_DIAG as SPARSE_MIN_DIAG, ReverseCholeskyPattern, SparseIncrementalCholesky,
    SparseRank1Op, SparseUpdateKind, chol_factor_sparse_reverse, chol_solve_sparse_reverse,
    chol_update_sparse_reverse, should_fold_cones_sparse,
};
use fs_sparse::direct::amd_order;
use fs_sparse::ops::{
    dot_sparse_nofma, dot_sparse_x2, dot_sparse_x3, permute_csr_cols_two_pass,
    permute_lower_csr_two_pass,
};
use fs_sparse::{Coo, Csr};
pub use fs_solver::pgs_nesterov::{PgsNesterovConfig, PgsNesterovReceipt};
use fs_solver::pgs_nesterov::{
    ConstraintBlock, PgsNesterovError, PgsNesterovWorkspace, evaluate_dual_cost, solve_pgs_nesterov,
};

use crate::frictional_multicontact::{
    FrictionalContact, FrictionalContactConfig, NormalVelocityLaw, compute_inertia_scale,
    solve_frictional_contacts,
};

/// Stable machine-readable estimator identifier stamped onto [`Color::Estimated`].
pub const PRIMAL_PROXIMAL_ESTIMATOR_ID: &str = "fs-contact::primal_proximal";

/// Machine-readable model-form label declaring soft-normal associated-cone physics.
pub const PRIMAL_PROXIMAL_MODEL_FORM: &str = "soft-normal associated-cone";

/// Machine-readable model-form label declaring soft-normal non-associated dual-PGS physics.
pub const DUAL_PGS_MODEL_FORM: &str = "soft-normal non-associated dual-PGS";

/// Default 5-tuple friction `[slide1, slide2, spin, roll1, roll2]` (MuJoCo convention).
pub const DEFAULT_FRICTION_TUPLE: FrictionTuple = [1.0_f64, 1.0, 0.005, 0.0001, 0.0001];

/// Hager–Zhang conjugate-gradient dynamic truncation constant `eta`
/// (MuJoCo `engine_solver.c:5561`).
pub const HAGER_ZHANG_ETA: f64 = 0.01;

/// Lower clipping bound for safeguarded Illinois-damped secant fraction.
pub const SECANT_CLIP_LO: f64 = 0.1;

/// Upper clipping bound for safeguarded Illinois-damped secant fraction.
pub const SECANT_CLIP_HI: f64 = 0.9;

/// Minimum admissible scalar denominator matching MuJoCo `mjMINVAL`.
pub const MIN_VAL: f64 = 1.0e-15;

/// Relative convergence tolerance on `||y||^2` for [`solve_elliptic_qcqp_scaled`].
pub const QCQP_REL_TOL: f64 = 1.0e-12;

/// 5-tuple friction coefficients `[slide1, slide2, spin, roll1, roll2]`.
pub type FrictionTuple = [f64; 5];

// ---------------------------------------------------------------------------
// Public contact dimension, encoding, state, config, error types
// ---------------------------------------------------------------------------

/// Unified MuJoCo contact dimensionality (`condim in {1, 3, 4, 6}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum ContactDim {
    /// Frictionless normal-only contact (`condim = 1`, 0 friction components).
    Normal1 = 1,
    /// Sliding 3D contact (`condim = 3`, `[slide1, slide2]`).
    Slide3 = 3,
    /// Sliding + torsional spin contact (`condim = 4`, `[slide1, slide2, spin]`).
    Spin4 = 4,
    /// Full 6D contact (`condim = 6`, `[slide1, slide2, spin, roll1, roll2]`).
    Roll6 = 6,
}

impl ContactDim {
    /// Convert a raw integer `condim` (`1`, `3`, `4`, or `6`) to [`ContactDim`].
    #[must_use]
    pub const fn from_raw(dim: usize) -> Option<Self> {
        match dim {
            1 => Some(Self::Normal1),
            3 => Some(Self::Slide3),
            4 => Some(Self::Spin4),
            6 => Some(Self::Roll6),
            _ => None,
        }
    }

    /// Physical contact-frame row count (`1`, `3`, `4`, or `6`).
    #[must_use]
    pub const fn dim(self) -> usize {
        self as usize
    }

    /// Number of tangential/spin/roll friction components (`dim - 1`: `0, 2, 3, 5`).
    #[must_use]
    pub const fn friction_dim(self) -> usize {
        self.dim() - 1
    }

    /// Number of scalar constraint rows under [`ConeEncoding::Elliptic`].
    #[must_use]
    pub const fn elliptic_rows(self) -> usize {
        self.dim()
    }

    /// Number of scalar constraint rows under [`ConeEncoding::Pyramidal`]
    /// (`1` for `Normal1`, `2 * (dim - 1)` otherwise).
    #[must_use]
    pub const fn pyramidal_rows(self) -> usize {
        match self {
            Self::Normal1 => 1,
            _ => 2 * self.friction_dim(),
        }
    }

    /// Number of scalar solver rows for the requested [`ConeEncoding`].
    #[must_use]
    pub const fn rows_for(self, encoding: ConeEncoding) -> usize {
        match encoding {
            ConeEncoding::Elliptic => self.elliptic_rows(),
            ConeEncoding::Pyramidal => self.pyramidal_rows(),
        }
    }
}

/// Friction cone discretization used by the primal solver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ConeEncoding {
    /// Smooth exact second-order elliptic cone (SOCP/associated-cone regularization).
    #[default]
    Elliptic,
    /// Polyhedral inscribed pyramid (`2 * (dim - 1)` unilateral facet rows).
    Pyramidal,
}

/// Per-row constraint zone status matching MuJoCo `mjtConstraintState`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConstraintState {
    /// Inactive / separating (`force = 0`).
    Satisfied,
    /// Sticking / active quadratic penalty (`force = -D * jar`).
    Quadratic,
    /// Saturated negative Huber frictionloss (`force = +floss`).
    LinearNeg,
    /// Saturated positive Huber frictionloss (`force = -floss`).
    LinearPos,
    /// Sliding on the curved middle zone of an elliptic friction cone.
    Cone,
}

/// Elliptic contact zone tag (top = separating, bottom = sticking, middle = cone).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EllipticZone {
    /// `N >= mu * T` (or `T == 0 && N >= 0`): zero force.
    Top,
    /// `mu * N + T <= 0` (or `T == 0 && N < 0`): quadratic sticking force.
    Bottom,
    /// `-T / mu < N < mu * T`: sliding on elliptic cone boundary.
    Middle,
}

/// Primary descent algorithm for the inner primal solve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PrimalSolverMode {
    /// Active-set Newton with rank-1 Cholesky updates and CG fallback on rank loss.
    #[default]
    Newton,
    /// Metric-preconditioned Hager–Zhang nonlinear conjugate gradient (`eta = 0.01`).
    ConjugateGradient,
}

/// Factorization layout for Newton Hessian maintenance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HessianBackend {
    /// Dense forward `L * L^T +/- x * x^T` (`fs_la::chol_update::IncrementalCholesky`).
    #[default]
    Dense,
    /// Sparse reverse `L^T * L +/- x * x^T` (`fs_sparse::chol_update::SparseIncrementalCholesky`).
    Sparse,
}

/// Termination status of the 3-tier 1D piecewise-smooth linesearch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LineSearchStatus {
    /// Converged to `|d0| < gtol` (or floating-point bracket floor) with `cost < 0`.
    Converged,
    /// Search direction norm was below `MIN_VAL`.
    DirectionTooSmall,
    /// Initial `alpha = 0` already met `|d0| < gtol`.
    InitialConvergence,
    /// Could not bracket the minimizer within `max_iterations`.
    CouldNotBracket,
    /// Iteration cap exhausted inside bracket, returning best improving endpoint.
    BudgetExhaustedImproved,
    /// Iteration cap exhausted with no strictly negative shifted cost.
    NoImprovement,
    /// Reached numerical precision floor with no strictly negative shifted cost.
    PrecisionFloorNoImprovement,
}

/// One scalar evaluation point `(alpha, cost(alpha) - cost(0), d1, d2)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineSearchPoint {
    /// Step length `alpha`.
    pub alpha: f64,
    /// Shifted objective `cost(alpha) - cost(0)` (exact `0.0` at `alpha = 0`).
    pub cost: f64,
    /// First directional derivative `d cost / d alpha`.
    pub deriv1: f64,
    /// Second directional derivative `d^2 cost / d alpha^2` (`> 0`).
    pub deriv2: f64,
}

/// Result of [`linesearch_1d`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineSearchOutcome {
    /// Accepted step length (`0.0` if no improvement).
    pub alpha: f64,
    /// Positive cost decrease `-(cost(alpha) - cost(0))` (`0.0` if rejected).
    pub improvement: f64,
    /// Scaled final slope `|deriv1| * slope_scale`.
    pub scaled_slope: f64,
    /// Number of 1D evaluations performed.
    pub evaluations: usize,
    /// Number of Illinois-damped safeguarded secant evaluations performed.
    pub secant_steps: usize,
    /// Number of midpoint bisection evaluations performed.
    pub midpoint_steps: usize,
    /// Termination classification.
    pub status: LineSearchStatus,
}

/// Closed-form rank-`(dim - 1)` elliptic cone Hessian factor `V` satisfying
/// `V^T * V = H_c = d^2 phi / d jar^2 = -d f / d jar` without allocating a `6x6` `H`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConeHessianFactor {
    /// Row-major packed entries (`rows * dim <= 30`). Row `r > 0` always has `values[r * dim] == 0.0`.
    pub values: [f64; 30],
    /// Number of active factor rows (`0..=dim - 1`).
    pub rows: usize,
    /// Physical contact dimension (`3`, `4`, or `6`).
    pub dim: usize,
}

impl ConeHessianFactor {
    /// Borrow row `r` (`0 <= r < self.rows`) of length `self.dim`.
    #[must_use]
    pub fn row(&self, r: usize) -> &[f64] {
        debug_assert!(r < self.rows);
        let start = r * self.dim;
        &self.values[start..(start + self.dim)]
    }

    /// Materialize the dense symmetric `dim x dim` Hessian `H_c = V^T * V`
    /// into a fixed `[f64; 36]` buffer (diagnostic/oracle helper only).
    #[must_use]
    pub fn materialize_hessian(&self) -> [f64; 36] {
        let mut h = [0.0_f64; 36];
        let d = self.dim;
        for r in 0..self.rows {
            let row = self.row(r);
            for a in 0..d {
                let va = row[a];
                for b in 0..d {
                    h[a * d + b] += va * row[b];
                }
            }
        }
        h
    }
}

/// One scalar equality constraint row (`J * qacc - aref = 0`, soft compliance `R > 0`).
#[derive(Clone, Debug, PartialEq)]
pub struct EqualityRow {
    /// Jacobian row of length `nv`.
    pub jacobian: Vec<f64>,
    /// Target reference `aref`.
    pub aref: f64,
    /// Positive compliance regularization `R > 0` (`D = 1 / R`).
    pub compliance: f64,
}

/// One scalar Huber dry-frictionloss row (`|f| <= frictionloss`, compliance `R > 0`).
#[derive(Clone, Debug, PartialEq)]
pub struct FrictionLossRow {
    /// Jacobian row of length `nv`.
    pub jacobian: Vec<f64>,
    /// Target reference `aref`.
    pub aref: f64,
    /// Positive compliance regularization `R > 0` (`D = 1 / R`).
    pub compliance: f64,
    /// Nonnegative force bound `floss >= 0`.
    pub limit: f64,
}

/// One contact constraint in physical contact-frame coordinates
/// `[normal, slide1, slide2, spin, roll1, roll2]`.
#[derive(Clone, Debug, PartialEq)]
pub struct PrimalContact {
    /// Contact dimensionality (`1`, `3`, `4`, or `6`).
    pub dim: ContactDim,
    /// Elliptic second-order cone or inscribed pyramid encoding.
    pub encoding: ConeEncoding,
    /// 5-tuple friction `[slide1, slide2, spin, roll1, roll2]` (first `dim - 1` must be `> 0`).
    pub friction: FrictionTuple,
    /// Normal compliance regularization `R0 > 0` (`D0 = 1 / R0`).
    pub normal_compliance: f64,
    /// Normal-to-tangential impedance ratio (`R1 = R0 / impratio`, `> 0`, default `1.0`).
    pub impratio: f64,
    /// Row-major `dim x nv` physical contact-frame Jacobian.
    pub jacobian: Vec<f64>,
    /// Physical contact-frame reference targets `aref[0..dim]` (trailing slots ignored).
    pub aref: [f64; 6],
    /// Nonnegative normal adhesion capacity `a >= 0` `[N]` (translated friction cone
    /// `f_N >= -a` and `||f_T / mu||_2 <= f_N + a` with compression-invariant penetration;
    /// `0.0` recovers the exact standard unilateral cone).
    pub adhesion: f64,
}

impl PrimalContact {
    /// Builder helper returning a copy of this contact with the specified adhesion `[N]`.
    #[must_use]
    pub const fn with_adhesion(mut self, adhesion: f64) -> Self {
        self.adhesion = adhesion;
        self
    }

    /// Compute elliptic regularized scalar `mu`, compliance vector `R[0..dim]`,
    /// and stiffness weights `D[0..dim]` matching MuJoCo `engine_core_constraint.c:3204-3256`.
    pub fn elliptic_weights(&self) -> Result<([f64; 6], [f64; 6], f64), PrimalProximalError> {
        validate_contact_scalars(self, 0)?;
        let mut r = [0.0_f64; 6];
        let mut d = [0.0_f64; 6];
        let r0 = self.normal_compliance;
        let d0 = 1.0 / r0;
        r[0] = r0;
        d[0] = d0;
        if self.dim == ContactDim::Normal1 {
            return Ok((r, d, 0.0));
        }
        let f0 = self.friction[0];
        let r1 = r0 / self.impratio;
        let mu = if (self.impratio - 1.0).abs() == 0.0 {
            f0
        } else {
            f0 * det_sqrt(r1 / r0)
        };
        if !(r1.is_finite() && r1 > 0.0 && mu.is_finite() && mu > 0.0) {
            return Err(PrimalProximalError::InvalidContact {
                index: 0,
                reason: "regularized elliptic R1 or mu underflowed/overflowed",
            });
        }
        r[1] = r1;
        d[1] = 1.0 / r1;
        let num = (r1 * f0) * f0;
        for j in 1..self.dim.friction_dim() {
            let fj = self.friction[j];
            let rj = num / (fj * fj);
            let dj = 1.0 / rj;
            if !(rj.is_finite() && rj > 0.0 && dj.is_finite() && dj > 0.0) {
                return Err(PrimalProximalError::InvalidContact {
                    index: 0,
                    reason: "anisotropic friction compliance R[j] out of finite f64 range",
                });
            }
            r[j + 1] = rj;
            d[j + 1] = dj;
        }
        Ok((r, d, mu))
    }

    /// Compute pyramidal facet compliance `R_py = 2 * mu^2 * R0`, stiffness `D_py = 1 / R_py`,
    /// and regularized `mu` (MuJoCo `engine_core_constraint.c:3159-3176`).
    pub fn pyramidal_weight(&self) -> Result<(f64, f64, f64), PrimalProximalError> {
        validate_contact_scalars(self, 0)?;
        if self.dim == ContactDim::Normal1 {
            let r0 = self.normal_compliance;
            return Ok((r0, 1.0 / r0, 0.0));
        }
        let r0 = self.normal_compliance;
        let f0 = self.friction[0];
        let r1 = r0 / self.impratio;
        let mu = if (self.impratio - 1.0).abs() == 0.0 {
            f0
        } else {
            f0 * det_sqrt(r1 / r0)
        };
        let r_py = 2.0 * (mu * mu) * r0;
        let d_py = 1.0 / r_py;
        if !(r_py.is_finite() && r_py > 0.0 && d_py.is_finite() && d_py > 0.0) {
            return Err(PrimalProximalError::InvalidContact {
                index: 0,
                reason: "pyramidal facet compliance out of finite f64 range",
            });
        }
        Ok((r_py, d_py, mu))
    }
}

/// Complete unconstrained-plus-constraint primal problem description.
///
/// Minimizes `0.5 * (a - a_smooth)^T * M_tilde * (a - a_smooth) + sum phi_i(J_i a - aref_i)`
/// where `M_tilde = mass_matrix + metric_addition.unwrap_or(0)` (supporting full
/// discrete effective metrics `M + h*D + h^2*K` without forming Delassus `AR`)
/// and `M_tilde * a_smooth = qfrc_smooth`.
#[derive(Clone, Debug)]
pub struct PrimalProblem<'a> {
    /// Generalized velocity / acceleration dimension `nv`.
    pub nv: usize,
    /// Symmetric positive-definite mass matrix `M` (row-major `nv x nv`, lower triangle read).
    pub mass_matrix: &'a [f64],
    /// Optional symmetric positive-semidefinite discrete metric addition `S = h*D + h^2*K`
    /// (row-major `nv x nv`, lower triangle added onto `M` to form `M_tilde`).
    pub metric_addition: Option<&'a [f64]>,
    /// Unconstrained generalized force vector `qfrc_smooth` (`M_tilde * a_smooth`), length `nv`.
    pub qfrc_smooth: &'a [f64],
    /// Optional warmstart initial `qacc` (length `nv`); defaults to `M_tilde \ qfrc_smooth`.
    pub initial_qacc: Option<&'a [f64]>,
    /// Equality constraints (`ne` scalar rows).
    pub equalities: &'a [EqualityRow],
    /// Dry Huber frictionloss constraints (`nf` scalar rows).
    pub friction_loss: &'a [FrictionLossRow],
    /// Unified `condim in {1, 3, 4, 6}` contacts.
    pub contacts: &'a [PrimalContact],
}

/// Configuration knobs for [`solve_primal_proximal`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrimalSolverConfig {
    /// Inner descent algorithm (`Newton` default, or `ConjugateGradient`).
    pub mode: PrimalSolverMode,
    /// Hessian factorization layout (`Dense` forward or `Sparse` reverse).
    pub backend: HessianBackend,
    /// Inertia-scaled inner convergence tolerance (`scale * grad`, `scale * imp`, decrement).
    pub tolerance: f64,
    /// Total inner iteration budget across all outer proximal passes.
    pub max_iterations: usize,
    /// Linesearch slope factor relative to current inner tolerance (`gtol = inner_tol * ls_tolerance`).
    pub ls_tolerance: f64,
    /// Maximum 1D evaluations per linesearch call.
    pub ls_iterations: usize,
    /// Opt-in `primalnoslip` proximal outer loop (`false` by default).
    pub enable_primal_noslip: bool,
    /// Maximum outer proximal multiplier shifts when `enable_primal_noslip` is `true`.
    pub noslip_iterations: usize,
    /// Outer shift-energy stopping tolerance `0.5 * scale * sum D * ds^2`.
    pub noslip_tolerance: f64,
    /// Cumulative rank-1 downdate cap triggering clean refactorization (`32` default).
    pub max_downdates: usize,
    /// Trigger diagonal Jacobi equilibration `(S * H * S)` whenever `max(H_ii) / min(H_ii)`
    /// exceeds this ratio (guards badly scaled `condim = 6` small rolling friction).
    pub diagonal_equilibration_threshold: f64,
    /// Opt-in skip of the unconstrained `qacc_smooth = Mtilde^{-1} qfrc_smooth` pre-solve
    /// when a caller-supplied `initial_qacc` warmstart is provided on a constrained problem
    /// (MuJoCo `mj_effSkipQaccSmooth`, H3; default `false` retains cost-guarded warmstart).
    pub skip_qacc_smooth: bool,
    /// Opt-in non-associated Signorini–Coulomb normal-complementarity outer loop for
    /// elliptic contacts (`false` by default; enabled by MJCF/URDF robotics imports).
    ///
    /// Eliminates associated-cone normal dilation (`jar_n + R_0 f_n = +||f_j (jar_t + R_t f_t)||`)
    /// on sliding elliptic contacts by shifting each elliptic contact's normal reference by
    /// `-s_t` via a safeguarded Aitken/secant outer loop.
    pub enable_non_associated_normal: bool,
    /// Maximum outer normal-shift iterations when `enable_non_associated_normal` is `true`
    /// (`24` default).
    pub non_associated_iterations: usize,
}

impl Default for PrimalSolverConfig {
    fn default() -> Self {
        Self {
            mode: PrimalSolverMode::Newton,
            backend: HessianBackend::Dense,
            tolerance: 1.0e-10,
            max_iterations: 200,
            ls_tolerance: 0.01,
            ls_iterations: 50,
            enable_primal_noslip: false,
            noslip_iterations: 0,
            noslip_tolerance: 1.0e-12,
            max_downdates: MAX_DOWNDATE_F64,
            diagonal_equilibration_threshold: 1.0e6,
            skip_qacc_smooth: false,
            enable_non_associated_normal: false,
            non_associated_iterations: 24,
        }
    }
}

impl PrimalSolverConfig {
    /// Construct an opt-in `primalnoslip` configuration with given outer budget and tolerance.
    #[must_use]
    pub fn with_primal_noslip(noslip_iterations: usize, noslip_tolerance: f64) -> Self {
        Self {
            enable_primal_noslip: true,
            noslip_iterations,
            noslip_tolerance,
            max_iterations: 400.max(noslip_iterations.saturating_mul(6)),
            ..Self::default()
        }
    }
}

/// Honest epistemic & telemetry receipt emitted by [`solve_primal_proximal`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrimalProximalReceipt {
    /// Numerical certificate kind — always [`NumericalKind::Estimate`].
    pub authority: NumericalKind,
    /// Three-color epistemic rank — always [`ColorRank::Estimated`].
    pub color_rank: ColorRank,
    /// Explicit model-form identifier — always [`PRIMAL_PROXIMAL_MODEL_FORM`].
    pub model_form: &'static str,
    /// Effective inner solver mode used at termination.
    pub solver_mode: PrimalSolverMode,
    /// Active Hessian backend (`Dense` or `Sparse`).
    pub backend: HessianBackend,
    /// Number of inner Newton/CG steps taken.
    pub inner_iterations: usize,
    /// Number of outer `primalnoslip` multiplier shifts evaluated.
    pub outer_iterations: usize,
    /// Total 1D linesearch function evaluations across the solve.
    pub linesearch_evaluations: usize,
    /// Total incremental rank-1 Cholesky updates/downdates executed.
    pub rank1_updates: usize,
    /// Total full Hessian Cholesky refactorizations performed.
    pub refactorizations: usize,
    /// Number of pre-shift linearized predictor steps (`primal_prox_predict`) accepted.
    pub predictor_steps_accepted: usize,
    /// Unscaled Euclidean gradient norm `||M_tilde a - qfrc_smooth - J^T f||_2`.
    pub final_gradient_norm: f64,
    /// Inertia-scaled gradient norm `scale * ||grad||_2`.
    pub final_scaled_gradient: f64,
    /// Final Newton decrement `max(0, 0.5 * scale * grad^T * H^{-1} * grad)` (`0.0` in CG mode).
    pub final_newton_decrement: f64,
    /// Final outer shift energy `0.5 * scale * sum D * ds^2` (`0.0` when `primalnoslip` disabled).
    pub final_prox_improvement: f64,
    /// Maximum active-row shift increment `max |ds|` on the last outer pass.
    pub final_max_shift_delta: f64,
    /// Worst elliptic/pyramidal friction-cone violation `max(0, ||f_T / mu||_2 - (f_n + adhesion))`.
    pub max_cone_violation: f64,
    /// Total realized tensile pull-off force `sum max(0, -f_n)` across adhesive contacts `[N]`.
    pub total_adhesion_pull: f64,
    /// Dynamic inverse inertia trace `1 / max(MIN_VAL, trace(M_tilde))`.
    pub inertia_scale: f64,
    /// Whether `Newton` fell back to Hager–Zhang `ConjugateGradient` due to rank loss.
    pub fell_back_to_cg: bool,
    /// Whether `HessianConeFoldFaster` selected folded cone refactorization at least once.
    pub cone_fold_used: bool,
    /// Whether caller-supplied `initial_qacc` strictly lowered the initial primal objective
    /// relative to unconstrained `qacc_smooth` (MuJoCo cost-comparison guard) and was adopted.
    pub warmstart_accepted: bool,
    /// Whether the unconstrained `qacc_smooth = Mtilde^{-1} qfrc_smooth` pre-solve was
    /// skipped via `cfg.skip_qacc_smooth` (H3).
    pub qacc_smooth_skipped: bool,
    /// Active sparse reverse Cholesky factor nonzeros `nnz(L)` (`0` when `Dense`).
    pub sparse_nnz_l: usize,
    /// Unpermuted natural-order sparse factor nonzeros `nnz(L_nat)` (`0` when `Dense`).
    pub sparse_nat_nnz_l: usize,
    /// Whether fill-reducing AMD DOF permutation reduced `nnz(L)` and was adopted.
    pub sparse_reordered: bool,
    /// Whether requested inner (and outer, if opted in) convergence criteria were satisfied.
    pub converged: bool,
}

impl PrimalProximalReceipt {
    /// Construct the [`Color::Estimated`] evidence tag with unbounded dispersion (`inf`).
    #[must_use]
    pub fn evidence_color(&self) -> Color {
        Color::Estimated {
            estimator: PRIMAL_PROXIMAL_ESTIMATOR_ID.to_owned(),
            dispersion: f64::INFINITY,
        }
    }

    /// Construct [`Color::Estimated`] stamped with a measured relative model-form discrepancy.
    #[must_use]
    pub fn evidence_color_with_discrepancy(&self, relative_discrepancy: f64) -> Color {
        let dispersion = if relative_discrepancy.is_finite() && relative_discrepancy >= 0.0 {
            relative_discrepancy
        } else {
            f64::INFINITY
        };
        Color::Estimated {
            estimator: PRIMAL_PROXIMAL_ESTIMATOR_ID.to_owned(),
            dispersion,
        }
    }
}

impl Default for PrimalProximalReceipt {
    fn default() -> Self {
        Self {
            authority: NumericalKind::Estimate,
            color_rank: ColorRank::Estimated,
            model_form: PRIMAL_PROXIMAL_MODEL_FORM,
            solver_mode: PrimalSolverMode::Newton,
            backend: HessianBackend::Dense,
            inner_iterations: 0,
            outer_iterations: 0,
            linesearch_evaluations: 0,
            rank1_updates: 0,
            refactorizations: 0,
            predictor_steps_accepted: 0,
            final_gradient_norm: 0.0,
            final_scaled_gradient: 0.0,
            final_newton_decrement: 0.0,
            final_prox_improvement: 0.0,
            final_max_shift_delta: 0.0,
            max_cone_violation: 0.0,
            total_adhesion_pull: 0.0,
            inertia_scale: 0.0,
            fell_back_to_cg: false,
            cone_fold_used: false,
            warmstart_accepted: false,
            qacc_smooth_skipped: false,
            sparse_nnz_l: 0,
            sparse_nat_nnz_l: 0,
            sparse_reordered: false,
            converged: false,
        }
    }
}

/// Complete solution returned by [`solve_primal_proximal`] or populated in place
/// by [`solve_primal_proximal_into`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PrimalSolution {
    /// Optimal generalized acceleration (or velocity for 1-step impulse form), length `nv`.
    pub qacc: Vec<f64>,
    /// Net generalized constraint force `J^T * f`, length `nv`.
    pub qfrc_constraint: Vec<f64>,
    /// Solver-row forces `f`, length `nefc`.
    pub efc_force: Vec<f64>,
    /// Unshifted physical constraint residuals `J * qacc - aref`, length `nefc`.
    pub efc_jar_unshifted: Vec<f64>,
    /// Final proximal multiplier shifts `prox_shift` (all zeros when `primalnoslip` off), length `nefc`.
    pub efc_prox_shift: Vec<f64>,
    /// Solver-row active-set states, length `nefc`.
    pub efc_state: Vec<ConstraintState>,
    /// Physical contact-frame forces `[f_n, f_t1, f_t2, f_spin, f_roll1, f_roll2]` per contact.
    pub contact_forces: Vec<[f64; 6]>,
    /// Representative state per input contact.
    pub contact_states: Vec<ConstraintState>,
    /// Authority, model-form, and convergence receipt.
    pub receipt: PrimalProximalReceipt,
}

/// Per-contact model-form discrepancy between soft-normal associated-cone
/// `PrimalProximal` and exact non-associated Signorini–Coulomb.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactDilationDiscrepancy {
    /// Input contact index.
    pub contact_index: usize,
    /// Associated-cone post-solve normal velocity `J_n * qacc_assoc`.
    pub associated_normal_velocity: f64,
    /// Non-associated Signorini–Coulomb post-solve normal velocity `v_n_ref`.
    pub non_associated_normal_velocity: f64,
    /// Measured normal dilation `associated_normal_velocity - non_associated_normal_velocity`.
    pub normal_dilation: f64,
    /// Leading-order associated-cone prediction `mu * ||v_T_assoc||_2`.
    pub leading_mu_tangent_slip: f64,
    /// Exact closed-form cone-branch normal residual including compliance `R0`
    /// (`mu * ||jar_T_shifted||_2 - (1 + mu^2) * R0 * f_n` when in `Cone` state).
    pub exact_cone_branch_prediction: f64,
    /// Associated-cone contact force `[f_n, f_t1, f_t2]`.
    pub associated_force: [f64; 3],
    /// Non-associated referee impulse `[p_n, p_t1, p_t2]`.
    pub non_associated_impulse: [f64; 3],
    /// Signed difference `f_n_assoc - p_n_ref`.
    pub normal_force_delta: f64,
    /// Euclidean norm `||f_T_assoc - p_T_ref||_2`.
    pub tangent_force_delta_norm: f64,
    /// Associated-cone contact state at termination.
    pub associated_state: ConstraintState,
}

/// Aggregate model-form audit comparing [`solve_primal_proximal`] against
/// [`crate::frictional_multicontact::solve_frictional_contacts`].
#[derive(Clone, Debug, PartialEq)]
pub struct NormalDilationDiscrepancyReport {
    /// Per-contact discrepancy entries in input order.
    pub contacts: Vec<ContactDilationDiscrepancy>,
    /// Maximum absolute normal dilation `max |v_n_assoc - v_n_ref|`.
    pub max_normal_dilation: f64,
    /// Maximum absolute normal force difference `max |f_n_assoc - p_n_ref|`.
    pub max_normal_force_delta: f64,
    /// Relative normal dilation normalized by `max(1.0, max ||v_T||_2)`.
    pub max_relative_normal_dilation: f64,
    /// Receipt from the associated-cone solve (`Estimate` authority).
    pub primal_receipt: PrimalProximalReceipt,
}

impl NormalDilationDiscrepancyReport {
    /// Evidence tag carrying the measured relative normal-dilation discrepancy.
    #[must_use]
    pub fn evidence_color(&self) -> Color {
        self.primal_receipt
            .evidence_color_with_discrepancy(self.max_relative_normal_dilation)
    }
}

/// Typed validation and refusal error for the primal proximal solver.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrimalProximalError {
    /// Dimension mismatch or zero/invalid `nv`.
    InvalidDimension {
        /// Short machine-stable reason string.
        reason: &'static str,
    },
    /// Invalid solver configuration parameter.
    InvalidConfig {
        /// Short machine-stable reason string.
        reason: &'static str,
    },
    /// Non-finite scalar in matrix, vector, or constraint input.
    NonFiniteInput {
        /// Short machine-stable field name.
        field: &'static str,
    },
    /// Effective metric `M_tilde = M + S` is not strictly positive definite.
    MetricNotSpd {
        /// Failing diagonal index.
        index: usize,
    },
    /// Invalid equality or frictionloss constraint row.
    InvalidConstraintRow {
        /// Zero-based row index.
        index: usize,
        /// Short machine-stable reason string.
        reason: &'static str,
    },
    /// Invalid contact specification.
    InvalidContact {
        /// Zero-based contact index.
        index: usize,
        /// Short machine-stable reason string.
        reason: &'static str,
    },
    /// Non-associated referee solver refused the discrepancy audit problem.
    RefereeFailed {
        /// Formatted refusal message from `solve_frictional_contacts`.
        message: String,
    },
}

impl fmt::Display for PrimalProximalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimension { reason } => write!(f, "invalid primal dimension: {reason}"),
            Self::InvalidConfig { reason } => write!(f, "invalid primal solver config: {reason}"),
            Self::NonFiniteInput { field } => write!(f, "non-finite input in {field}"),
            Self::MetricNotSpd { index } => {
                write!(
                    f,
                    "effective inertia metric is not SPD at diagonal index {index}"
                )
            }
            Self::InvalidConstraintRow { index, reason } => {
                write!(f, "invalid constraint row {index}: {reason}")
            }
            Self::InvalidContact { index, reason } => {
                write!(f, "invalid contact {index}: {reason}")
            }
            Self::RefereeFailed { message } => {
                write!(
                    f,
                    "non-associated referee solver refused audit problem: {message}"
                )
            }
        }
    }
}

impl core::error::Error for PrimalProximalError {}

// ---------------------------------------------------------------------------
// Deterministic vector & norm primitives (zero .mul_add / FMA)
// ---------------------------------------------------------------------------

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += x * y;
    }
    s
}

/// Overflow/underflow-safe Euclidean norm using max-entry scaling.
#[must_use]
pub fn scaled_norm(v: &[f64]) -> f64 {
    let mut max_abs = 0.0_f64;
    for &x in v {
        let ax = x.abs();
        if ax > max_abs {
            max_abs = ax;
        }
    }
    if max_abs == 0.0 {
        return 0.0;
    }
    if !max_abs.is_finite() {
        return max_abs;
    }
    let inv = 1.0 / max_abs;
    let mut sum_sq = 0.0_f64;
    for &x in v {
        let t = x * inv;
        sum_sq += t * t;
    }
    max_abs * det_sqrt(sum_sq)
}

#[inline]
fn scaled_tangent_unit(u: &[f64]) -> (f64, [f64; 5]) {
    let mut u_hat = [0.0_f64; 5];
    let mut max_abs = 0.0_f64;
    for &v in u {
        let av = v.abs();
        if av > max_abs {
            max_abs = av;
        }
    }
    if max_abs == 0.0 {
        return (0.0, u_hat);
    }
    let inv_max = 1.0 / max_abs;
    let mut sum_sq = 0.0_f64;
    for (dst, &v) in u_hat.iter_mut().zip(u.iter()) {
        let s = v * inv_max;
        *dst = s;
        sum_sq += s * s;
    }
    let norm_s = det_sqrt(sum_sq);
    let inv_norm = 1.0 / norm_s;
    for slot in u_hat.iter_mut().take(u.len()) {
        *slot *= inv_norm;
    }
    (max_abs * norm_s, u_hat)
}

/// Compute `||f_T / friction||_2` in a scale-safe way (zero overflow/underflow
/// even when `mu_roll = 1e-4 * mu_slide` or smaller).
#[must_use]
pub fn cone_normalized_tangent_norm(
    friction_dim: usize,
    friction: FrictionTuple,
    ft: &[f64],
) -> f64 {
    let mut ratios = [0.0_f64; 5];
    for j in 0..friction_dim {
        ratios[j] = ft[j] / friction[j];
    }
    scaled_norm(&ratios[..friction_dim])
}

/// Measure hard friction-cone violation `max(0, ||f_T / friction||_2 - f_n)`
/// (or `max(0, -f_n)` for `Normal1`) on a physical contact-frame force slice.
#[must_use]
pub fn contact_cone_violation(dim: ContactDim, friction: FrictionTuple, phys_force: &[f64]) -> f64 {
    let fn_val = phys_force[0];
    if dim == ContactDim::Normal1 {
        return (-fn_val).max(0.0);
    }
    let m = dim.friction_dim();
    let tn = cone_normalized_tangent_norm(m, friction, &phys_force[1..=m]);
    if fn_val <= 0.0 {
        return tn + (-fn_val);
    }
    (tn - fn_val).max(0.0)
}

#[inline]
fn clamp_tangent_to_cone(m: usize, friction: FrictionTuple, fn_val: f64, force: &mut [f64]) {
    if fn_val <= 0.0 {
        force[0] = 0.0;
        for slot in force.iter_mut().skip(1).take(m) {
            *slot = 0.0;
        }
        return;
    }
    let tn = cone_normalized_tangent_norm(m, friction, &force[1..=m]);
    if tn > fn_val {
        let scl = fn_val / tn;
        for slot in force.iter_mut().skip(1).take(m) {
            *slot *= scl;
        }
        let tn_after = cone_normalized_tangent_norm(m, friction, &force[1..=m]);
        if tn_after > fn_val {
            let tighter = fn_val.next_down() / tn_after;
            for slot in force.iter_mut().skip(1).take(m) {
                *slot *= tighter;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Elliptic contact evaluation & closed-form rank-(dim-1) Hessian factor
// ---------------------------------------------------------------------------

/// Classify `(N, T)` with regularized `mu` into [`EllipticZone`].
#[inline]
#[must_use]
pub fn classify_elliptic_zone(mu: f64, n_coord: f64, t_coord: f64) -> EllipticZone {
    if t_coord <= 0.0 {
        if n_coord < 0.0 {
            EllipticZone::Bottom
        } else {
            EllipticZone::Top
        }
    } else if n_coord >= mu * t_coord {
        EllipticZone::Top
    } else if mu * n_coord + t_coord <= 0.0 {
        EllipticZone::Bottom
    } else {
        EllipticZone::Middle
    }
}

/// Evaluate one elliptic contact (`dim in {3, 4, 6}`) under the **non-associated**
/// soft-normal Signorini–Coulomb law (`jar[0] + R_0 f_n = 0` when active, `f_n = 0` when
/// `jar[0] >= 0`, tangential force radially clamped to `||f_T / friction||_2 <= f_n`).
///
/// Matches the converged fixed point of [`solve_primal_proximal`] with
/// `enable_non_associated_normal = true` across all `impratio > 0`, `condim in {3, 4, 6}`,
/// and anisotropic friction 5-tuples.
#[must_use]
pub fn evaluate_elliptic_contact_non_associated(
    dim: ContactDim,
    friction: FrictionTuple,
    d_weights: &[f64],
    jar: &[f64],
) -> (ConstraintState, [f64; 6], f64) {
    let d = dim.dim();
    let m = dim.friction_dim();
    let mut force = [0.0_f64; 6];
    if jar[0] >= 0.0 {
        return (ConstraintState::Satisfied, force, 0.0);
    }
    let fn_val = -d_weights[0] * jar[0];
    force[0] = fn_val;
    if m == 0 {
        return (
            ConstraintState::Quadratic,
            force,
            0.5 * d_weights[0] * jar[0] * jar[0],
        );
    }
    for j in 0..m {
        force[j + 1] = -d_weights[j + 1] * jar[j + 1];
    }
    let tn = cone_normalized_tangent_norm(m, friction, &force[1..=m]);
    let state = if tn > fn_val {
        clamp_tangent_to_cone(m, friction, fn_val, &mut force);
        ConstraintState::Cone
    } else {
        ConstraintState::Quadratic
    };
    let mut cost = 0.0_f64;
    for k in 0..d {
        cost += 0.5 * d_weights[k] * jar[k] * jar[k];
    }
    (state, force, cost)
}

/// Evaluate one elliptic contact (`dim in {3, 4, 6}`): returns `(state, force, cost)`
/// matching MuJoCo `updateEllipticLane` (`engine_core_constraint.c:4609-4661`),
/// with max-scaled norm and 1-ULP boundary cone projection.
#[must_use]
pub fn evaluate_elliptic_contact(
    dim: ContactDim,
    mu: f64,
    friction: FrictionTuple,
    d_weights: &[f64],
    jar: &[f64],
) -> (ConstraintState, [f64; 6], f64) {
    let d = dim.dim();
    let m = dim.friction_dim();
    let mut force = [0.0_f64; 6];
    if m == 0 {
        if jar[0] < 0.0 {
            force[0] = -d_weights[0] * jar[0];
            return (
                ConstraintState::Quadratic,
                force,
                0.5 * d_weights[0] * jar[0] * jar[0],
            );
        }
        return (ConstraintState::Satisfied, force, 0.0);
    }

    let n_coord = jar[0] * mu;
    let mut u_raw = [0.0_f64; 5];
    for j in 0..m {
        u_raw[j] = jar[j + 1] * friction[j];
    }
    let (t_coord, u_hat) = scaled_tangent_unit(&u_raw[..m]);

    match classify_elliptic_zone(mu, n_coord, t_coord) {
        EllipticZone::Top => (ConstraintState::Satisfied, force, 0.0),
        EllipticZone::Bottom => {
            let mut cost = 0.0_f64;
            for k in 0..d {
                let jk = jar[k];
                let dk = d_weights[k];
                force[k] = -dk * jk;
                cost += 0.5 * dk * jk * jk;
            }
            clamp_tangent_to_cone(m, friction, force[0], &mut force);
            (ConstraintState::Quadratic, force, cost)
        }
        EllipticZone::Middle => {
            let mu2 = mu * mu;
            let dm = d_weights[0] / (mu2 * (1.0 + mu2));
            let nmt = n_coord - mu * t_coord;
            let cost = 0.5 * dm * nmt * nmt;
            let fn_val = -dm * nmt * mu;
            force[0] = fn_val;
            for j in 0..m {
                force[j + 1] = -fn_val * u_hat[j] * friction[j];
            }
            clamp_tangent_to_cone(m, friction, fn_val, &mut force);
            (ConstraintState::Cone, force, cost)
        }
    }
}

/// Compute the closed-form rank-`(dim - 1)` elliptic cone Hessian factor `V`
/// such that `V^T * V = H_c = -d f / d jar` on the `CONE` branch
/// (MuJoCo 4.1.1 `primalConeFactor`, `engine_solver.c:4726-4782`).
///
/// Uses a closed-form 2D rotation for `Slide3` (`dim = 3`) and a Householder
/// reflector `I - 2 * u * u^T / (u^T * u)` for `Spin4` (`dim = 4`) and
/// `Roll6` (`dim = 6`), with scale-safe tangent normalization.
pub fn primal_cone_factor(
    dim: ContactDim,
    mu: f64,
    friction: FrictionTuple,
    d0: f64,
    jar: &[f64],
) -> Result<ConeHessianFactor, PrimalProximalError> {
    let d = dim.dim();
    let m = dim.friction_dim();
    if m == 0 {
        return Ok(ConeHessianFactor {
            values: [0.0_f64; 30],
            rows: 0,
            dim: 1,
        });
    }
    if jar.len() < d {
        return Err(PrimalProximalError::InvalidDimension {
            reason: "jar slice shorter than contact dim",
        });
    }
    if !(mu.is_finite() && mu > 0.0 && d0.is_finite() && d0 >= 0.0) {
        return Err(PrimalProximalError::InvalidContact {
            index: 0,
            reason: "mu must be positive and d0 nonnegative finite",
        });
    }
    if jar[..d].iter().any(|v| !v.is_finite())
        || friction[..m].iter().any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Err(PrimalProximalError::InvalidContact {
            index: 0,
            reason: "finite jar and strictly positive friction components required",
        });
    }

    let n_coord = jar[0] * mu;
    let mut u_raw = [0.0_f64; 5];
    for j in 0..m {
        u_raw[j] = jar[j + 1] * friction[j];
    }
    let (t_coord, mut u) = scaled_tangent_unit(&u_raw[..m]);
    let mu2 = mu * mu;
    let dm = d0 / (mu2 * (1.0 + mu2));
    let mut values = [0.0_f64; 30];
    if t_coord <= 0.0 || dm <= 0.0 || !dm.is_finite() {
        return Ok(ConeHessianFactor {
            values,
            rows: 0,
            dim: d,
        });
    }

    // Row 0: sqrt(Dm) * mu * (1, -u_hat .* friction)
    let sqrt_dm = det_sqrt(dm);
    let w0 = sqrt_dm * mu;
    values[0] = w0;
    for j in 0..m {
        values[j + 1] = -w0 * u[j] * friction[j];
    }

    // Rows 1..m-1: tangential curvature weighted by sqrt(Dm * mu * (mu - N / T))
    let s = mu * (mu - n_coord / t_coord);
    if !(s > 0.0 && s.is_finite()) {
        return Ok(ConeHessianFactor {
            values,
            rows: 1,
            dim: d,
        });
    }
    let wt = sqrt_dm * det_sqrt(s);
    fill_cone_curvature_rows(&mut values, &mut u, friction, m, d, wt);
    Ok(ConeHessianFactor {
        values,
        rows: m,
        dim: d,
    })
}

fn fill_cone_curvature_rows(
    values: &mut [f64; 30],
    u: &mut [f64; 5],
    friction: FrictionTuple,
    m: usize,
    d: usize,
    wt: f64,
) {
    if m == 2 {
        // dim = 3: closed-form 2D orthogonal rotation
        values[3] = 0.0;
        values[4] = -wt * u[1] * friction[0];
        values[5] = wt * u[0] * friction[1];
        return;
    }
    // dim = 4 or 6: Householder reflector I - 2 * (u * u^T) / (u^T * u)
    u[0] += if u[0] >= 0.0 { 1.0 } else { -1.0 };
    let mut uu = 0.0_f64;
    for &uj in &u[..m] {
        uu += uj * uj;
    }
    let inv_uu = 2.0 / uu;
    for k in 1..m {
        let scale = inv_uu * u[k];
        let row_off = k * d;
        values[row_off] = 0.0;
        for j in 0..m {
            let delta = if j == k { 1.0 } else { 0.0 };
            values[row_off + j + 1] = wt * (delta - scale * u[j]) * friction[j];
        }
    }
}

/// Scale-normalized Newton solver for the elliptic-ball QCQP (MuJoCo 4.1.1 bug fix
/// for badly scaled `condim = 6` contacts with tiny rolling friction):
/// `min 0.5 * x^T * A * x + b^T * x  s.t.  sum_{i=0}^{m-1} (x_i / d_i)^2 <= radius^2`.
///
/// Uses normalized coordinates `y_i = x_i / d_i`, relative convergence tolerance
/// [`QCQP_REL_TOL`], adaptive SPD pivot floor scaled to `max_i (A_s)_{ii}`, Newton
/// steps on the concave secular equation `1/r - 1/||y(lambda)||_2 = 0`, and a final
/// radial guard ensuring `||x / d||_2 <= radius` strictly even when
/// `mu_roll = 1e-4 * mu_slide` or smaller.
pub fn solve_elliptic_qcqp_scaled(
    a_in: &[f64],
    b_in: &[f64],
    d: &[f64],
    radius: f64,
) -> Result<([f64; 5], bool), PrimalProximalError> {
    let m = d.len();
    if m == 0 || m > 5 {
        return Err(PrimalProximalError::InvalidDimension {
            reason: "QCQP dimension must be in 1..=5",
        });
    }
    if a_in.len() != m * m || b_in.len() != m {
        return Err(PrimalProximalError::InvalidDimension {
            reason: "QCQP A or b buffer length mismatch",
        });
    }
    if !radius.is_finite()
        || a_in.iter().any(|v| !v.is_finite())
        || b_in.iter().any(|v| !v.is_finite())
        || d.iter().any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Err(PrimalProximalError::NonFiniteInput {
            field: "qcqp_inputs",
        });
    }
    let mut out = [0.0_f64; 5];
    if !(radius > 0.0) {
        return Ok((out, false));
    }

    let (a_scaled, b_scaled, a_max_diag) = scale_qcqp_system(a_in, b_in, d);
    let min_diag = (1.0e-30 * a_max_diag.max(MIN_VAL)).max(1.0e-300);

    let mut ala = [0.0_f64; 25];
    let mut l_buf = [0.0_f64; 25];
    let mut y = [0.0_f64; 5];
    let mut tmp = [0.0_f64; 5];
    let mut lambda = 0.0_f64;
    let mut active = false;
    let r2 = radius * radius;

    for _ in 0..48 {
        ala[..(m * m)].copy_from_slice(&a_scaled[..(m * m)]);
        for i in 0..m {
            ala[i * m + i] += lambda;
        }
        let rank = chol_factor_dense_f64(&ala[..(m * m)], m, min_diag, &mut l_buf[..(m * m)])
            .map_err(|_| PrimalProximalError::MetricNotSpd { index: 0 })?;
        if rank < m {
            lambda = (lambda * 2.0).max(1.0e-12 * a_max_diag.max(MIN_VAL));
            continue;
        }
        y[..m].copy_from_slice(&b_scaled[..m]);
        chol_solve_dense_f64(&l_buf[..(m * m)], m, &mut y[..m])
            .map_err(|_| PrimalProximalError::MetricNotSpd { index: 0 })?;
        for slot in &mut y[..m] {
            *slot = -*slot;
        }
        let nrm = scaled_norm(&y[..m]);
        if nrm <= radius {
            break;
        }
        active = true;
        if nrm * nrm <= r2 * (1.0 + QCQP_REL_TOL) {
            break;
        }
        tmp[..m].copy_from_slice(&y[..m]);
        chol_solve_dense_f64(&l_buf[..(m * m)], m, &mut tmp[..m])
            .map_err(|_| PrimalProximalError::MetricNotSpd { index: 0 })?;
        let v_pv = dot(&y[..m], &tmp[..m]);
        if !(v_pv > 0.0 && v_pv.is_finite()) {
            break;
        }
        let lambda_new = lambda + ((nrm * nrm) / v_pv) * ((nrm - radius) / radius);
        if !(lambda_new > lambda && lambda_new.is_finite()) {
            break;
        }
        lambda = lambda_new;
    }

    if active {
        project_ball_inplace(&mut y[..m], radius);
    }
    for i in 0..m {
        out[i] = y[i] * d[i];
    }
    Ok((out, active))
}

fn scale_qcqp_system(a_in: &[f64], b_in: &[f64], d: &[f64]) -> ([f64; 25], [f64; 5], f64) {
    let m = d.len();
    let mut a_scaled = [0.0_f64; 25];
    let mut b_scaled = [0.0_f64; 5];
    let mut a_max_diag = 0.0_f64;
    for i in 0..m {
        b_scaled[i] = b_in[i] * d[i];
        for j in 0..m {
            a_scaled[i * m + j] = a_in[i * m + j] * d[i] * d[j];
        }
        a_max_diag = a_max_diag.max(a_scaled[i * m + i].abs());
    }
    (a_scaled, b_scaled, a_max_diag)
}

fn project_ball_inplace(y: &mut [f64], radius: f64) {
    let nrm = scaled_norm(y);
    if nrm > radius {
        let scl = radius / nrm;
        for slot in y.iter_mut() {
            *slot *= scl;
        }
        let nrm2 = scaled_norm(y);
        if nrm2 > radius {
            let tighter = radius.next_down() / nrm2;
            for slot in y.iter_mut() {
                *slot *= tighter;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Cancellation-free 1D cost deltas, 3-tier linesearch, and Hager-Zhang beta
// ---------------------------------------------------------------------------

/// Precomputed quadratic and cone-origin coefficients for one elliptic contact
/// along a 1D search line `jar(alpha) = jar0 + alpha * jv`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EllipticLineQuad {
    /// Bottom-zone cost at `alpha = 0`: `0.5 * sum D_k * jar0_k^2`.
    pub q0: f64,
    /// Bottom-zone linear coefficient: `sum D_k * jar0_k * jv_k`.
    pub q1: f64,
    /// Bottom-zone quadratic coefficient: `0.5 * sum D_k * jv_k^2`.
    pub q2: f64,
    /// Normal cone coordinate at `alpha = 0`: `jar0[0] * mu`.
    pub u0: f64,
    /// Normal cone slope: `jv[0] * mu`.
    pub v0: f64,
    /// Tangential cone norm at `alpha = 0`: `||jar0[1..] .* friction||_2`.
    pub t0: f64,
    /// Middle-zone metric `D0 / (mu^2 * (1 + mu^2))`.
    pub dm: f64,
}

/// Cancellation-free elliptic cone cost difference `cost(alpha) - cost(0)`
/// across all 9 `(zone0, zone_alpha)` transitions (MuJoCo `ellipticCostDif`,
/// `engine_solver.c:2905-2990`).
#[must_use]
pub fn elliptic_cost_dif(
    quad: &EllipticLineQuad,
    alpha: f64,
    mu: f64,
    n_val: f64,
    t_val: f64,
    tsqr_delta: f64,
) -> f64 {
    let z0 = classify_elliptic_zone(mu, quad.u0, quad.t0);
    let za = classify_elliptic_zone(mu, n_val, t_val);
    match (z0, za) {
        (EllipticZone::Top, EllipticZone::Top) => 0.0,
        (EllipticZone::Bottom, EllipticZone::Bottom) => alpha * alpha * quad.q2 + alpha * quad.q1,
        (EllipticZone::Middle, EllipticZone::Middle) => {
            // Rationalized T - T0 = (T^2 - T0^2) / (T + T0) avoids sqrt cancellation.
            let denom = t_val + quad.t0;
            let t_delta = if denom > 0.0 { tsqr_delta / denom } else { 0.0 };
            let r_delta = alpha * quad.v0 - mu * t_delta;
            let r0 = quad.u0 - mu * quad.t0;
            0.5 * quad.dm * r_delta * (2.0 * r0 + r_delta)
        }
        (EllipticZone::Middle, EllipticZone::Bottom) => {
            let dq = alpha * (alpha * quad.q2 + quad.q1);
            let boundary0 = mu * quad.u0 + quad.t0;
            dq + 0.5 * quad.dm * boundary0 * boundary0
        }
        (EllipticZone::Bottom, EllipticZone::Middle) => {
            let dq = alpha * (alpha * quad.q2 + quad.q1);
            let boundary = mu * n_val + t_val;
            dq - 0.5 * quad.dm * boundary * boundary
        }
        (EllipticZone::Top, EllipticZone::Bottom) => {
            alpha * alpha * quad.q2 + alpha * quad.q1 + quad.q0
        }
        (EllipticZone::Top, EllipticZone::Middle) => {
            let r = n_val - mu * t_val;
            0.5 * quad.dm * r * r
        }
        (EllipticZone::Middle, EllipticZone::Top) => {
            let r0 = quad.u0 - mu * quad.t0;
            -0.5 * quad.dm * r0 * r0
        }
        (EllipticZone::Bottom, EllipticZone::Top) => -quad.q0,
    }
}

#[inline]
fn huber_cost(x: f64, limit: f64, rf: f64, d: f64) -> f64 {
    if -rf < x && x < rf {
        0.5 * d * x * x
    } else if x <= -rf {
        limit * (-0.5 * rf - x)
    } else {
        limit * (-0.5 * rf + x)
    }
}

#[inline]
fn huber_cost_dif(start: f64, x: f64, limit: f64, rf: f64, d: f64) -> f64 {
    let s0 = if -rf < start && start < rf {
        0_i8
    } else if start <= -rf {
        -1_i8
    } else {
        1_i8
    };
    let sx = if -rf < x && x < rf {
        0_i8
    } else if x <= -rf {
        -1_i8
    } else {
        1_i8
    };
    match (s0, sx) {
        (0, 0) => 0.5 * d * (x - start) * (x + start),
        (-1, -1) => limit * (start - x),
        (1, 1) => limit * (x - start),
        _ => huber_cost(x, limit, rf, d) - huber_cost(start, limit, rf, d),
    }
}

#[inline]
fn better_point(a: LineSearchPoint, b: LineSearchPoint) -> LineSearchPoint {
    if a.cost < b.cost || (a.cost.total_cmp(&b.cost).is_eq() && a.deriv1.abs() <= b.deriv1.abs()) {
        a
    } else {
        b
    }
}

#[inline]
fn secant_alpha(pl: LineSearchPoint, pr: LineSearchPoint, wl: f64, wr: f64) -> (f64, bool) {
    let lo = pl.alpha;
    let hi = pr.alpha;
    let gl = wl * pl.deriv1;
    let gr = wr * pr.deriv1;
    let denom = gr - gl;
    if denom > MIN_VAL && denom.is_finite() {
        let t = (-gl / denom).clamp(SECANT_CLIP_LO, SECANT_CLIP_HI);
        let cand = lo + t * (hi - lo);
        if cand > lo && cand < hi {
            return (cand, false);
        }
    }
    (0.5 * (lo + hi), true)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SearchTier {
    Newton,
    Secant,
    Midpoint,
}

fn finish_ls_point(
    pt: LineSearchPoint,
    slope_scale: f64,
    evals: usize,
    secant_steps: usize,
    midpoint_steps: usize,
    status: LineSearchStatus,
) -> LineSearchOutcome {
    if pt.cost < 0.0 {
        LineSearchOutcome {
            alpha: pt.alpha,
            improvement: -pt.cost,
            scaled_slope: pt.deriv1.abs() * slope_scale,
            evaluations: evals,
            secant_steps,
            midpoint_steps,
            status,
        }
    } else {
        LineSearchOutcome {
            alpha: 0.0,
            improvement: 0.0,
            scaled_slope: 1.0,
            evaluations: evals,
            secant_steps,
            midpoint_steps,
            status: if status == LineSearchStatus::Converged {
                LineSearchStatus::PrecisionFloorNoImprovement
            } else {
                LineSearchStatus::NoImprovement
            },
        }
    }
}

#[derive(Clone, Copy)]
struct BracketStep {
    alpha: f64,
    used_mid: bool,
    newton_origin: Option<(bool, f64)>,
}

struct BracketState {
    pl: LineSearchPoint,
    pr: LineSearchPoint,
    tried_l: bool,
    tried_r: bool,
    wl: f64,
    wr: f64,
    tier: SearchTier,
    newton_streak: usize,
    secant_steps: usize,
    midpoint_steps: usize,
}

impl BracketState {
    fn new(p1: LineSearchPoint, p2: LineSearchPoint) -> Self {
        let (pl, pr, tried_l, tried_r) = if p1.alpha < p2.alpha {
            (p1, p2, false, true)
        } else {
            (p2, p1, true, false)
        };
        Self {
            pl,
            pr,
            tried_l,
            tried_r,
            wl: 1.0,
            wr: 1.0,
            tier: SearchTier::Newton,
            newton_streak: 0,
            secant_steps: 0,
            midpoint_steps: 0,
        }
    }

    fn select_alpha(&mut self, mid: f64) -> BracketStep {
        let lo = self.pl.alpha;
        let hi = self.pr.alpha;
        if self.tier == SearchTier::Newton {
            let al = if self.tried_l {
                0.0
            } else {
                self.pl.alpha - self.pl.deriv1 / self.pl.deriv2
            };
            let vl = !self.tried_l && al > lo && al < hi;
            let ar = if self.tried_r {
                0.0
            } else {
                self.pr.alpha - self.pr.deriv1 / self.pr.deriv2
            };
            let vr = !self.tried_r && ar > lo && ar < hi;
            if vl && (!vr || -self.pl.deriv1 <= self.pr.deriv1) {
                self.tried_l = true;
                return BracketStep {
                    alpha: al,
                    used_mid: false,
                    newton_origin: Some((true, -self.pl.deriv1)),
                };
            }
            if vr {
                self.tried_r = true;
                return BracketStep {
                    alpha: ar,
                    used_mid: false,
                    newton_origin: Some((false, self.pr.deriv1)),
                };
            }
            self.tier = SearchTier::Secant;
        }
        if self.tier == SearchTier::Secant {
            let (cand, fell_to_mid) = secant_alpha(self.pl, self.pr, self.wl, self.wr);
            if fell_to_mid {
                self.midpoint_steps += 1;
            } else {
                self.secant_steps += 1;
            }
            return BracketStep {
                alpha: cand,
                used_mid: fell_to_mid,
                newton_origin: None,
            };
        }
        self.midpoint_steps += 1;
        BracketStep {
            alpha: mid,
            used_mid: true,
            newton_origin: None,
        }
    }

    fn shrink_and_update_tier(
        &mut self,
        pnew: LineSearchPoint,
        prev_width: f64,
        step: BracketStep,
    ) {
        if pnew.deriv1 < 0.0 {
            self.pl = pnew;
            self.tried_l = false;
            self.wl = 1.0;
            if self.wr > MIN_VAL {
                self.wr *= 0.5;
            }
        } else {
            self.pr = pnew;
            self.tried_r = false;
            self.wr = 1.0;
            if self.wl > MIN_VAL {
                self.wl *= 0.5;
            }
        }
        if step.used_mid || (self.pr.alpha - self.pl.alpha) <= 0.5 * prev_width {
            self.tier = SearchTier::Newton;
            self.newton_streak = 0;
        } else if let Some((from_left, prev_slope)) = step.newton_origin {
            self.newton_streak += 1;
            let flipped = if from_left {
                pnew.deriv1 > 0.0
            } else {
                pnew.deriv1 < 0.0
            };
            let fast_drop = flipped || pnew.deriv1.abs() <= 0.5 * prev_slope;
            if !fast_drop || self.newton_streak >= 3 {
                self.tier = SearchTier::Secant;
            }
        } else {
            self.tier = SearchTier::Midpoint;
        }
    }
}

fn search_bracket<F>(
    p1: LineSearchPoint,
    p2: LineSearchPoint,
    gtol: f64,
    slope_scale: f64,
    max_iterations: usize,
    evals: &mut usize,
    eval: &mut F,
) -> LineSearchOutcome
where
    F: FnMut(f64) -> (f64, f64, f64),
{
    let opposite = (p1.deriv1 < 0.0 && p2.deriv1 > 0.0) || (p1.deriv1 > 0.0 && p2.deriv1 < 0.0);
    if !opposite {
        return finish_ls_point(
            better_point(p1, p2),
            slope_scale,
            *evals,
            0,
            0,
            LineSearchStatus::BudgetExhaustedImproved,
        );
    }

    let mut br = BracketState::new(p1, p2);
    while *evals < max_iterations {
        let lo = br.pl.alpha;
        let hi = br.pr.alpha;
        let width = hi - lo;
        let mid = 0.5 * (lo + hi);
        if !(width > 0.0) || mid <= lo || mid >= hi {
            return finish_ls_point(
                better_point(br.pl, br.pr),
                slope_scale,
                *evals,
                br.secant_steps,
                br.midpoint_steps,
                LineSearchStatus::Converged,
            );
        }
        let step = br.select_alpha(mid);
        let pnew = eval_point(step.alpha, evals, eval);
        if pnew.deriv1.abs() < gtol || pnew.deriv1 == 0.0 {
            return finish_ls_point(
                pnew,
                slope_scale,
                *evals,
                br.secant_steps,
                br.midpoint_steps,
                LineSearchStatus::Converged,
            );
        }
        if pnew.deriv1 <= br.pl.deriv1 || pnew.deriv1 >= br.pr.deriv1 {
            if step.used_mid || step.alpha.total_cmp(&mid).is_eq() {
                return finish_ls_point(
                    pnew,
                    slope_scale,
                    *evals,
                    br.secant_steps,
                    br.midpoint_steps,
                    LineSearchStatus::Converged,
                );
            }
            br.tier = SearchTier::Midpoint;
            continue;
        }
        br.shrink_and_update_tier(pnew, width, step);
    }

    finish_ls_point(
        better_point(br.pl, br.pr),
        slope_scale,
        *evals,
        br.secant_steps,
        br.midpoint_steps,
        LineSearchStatus::BudgetExhaustedImproved,
    )
}

#[inline]
fn eval_point<F>(alpha: f64, evals: &mut usize, eval: &mut F) -> LineSearchPoint
where
    F: FnMut(f64) -> (f64, f64, f64),
{
    let (cost, deriv1, raw_d2) = eval(alpha);
    let deriv2 = if raw_d2 > 0.0 && raw_d2.is_finite() {
        raw_d2
    } else {
        MIN_VAL
    };
    *evals += 1;
    LineSearchPoint {
        alpha,
        cost,
        deriv1,
        deriv2,
    }
}

/// 3-tier 1D piecewise-smooth convex linesearch (MuJoCo `PrimalSearch` +
/// `primalSearchBracket`, `engine_solver.c:3652-4042`):
/// Newton -> Illinois-damped safeguarded secant clipped to `[0.1, 0.9]` -> midpoint bisection.
///
/// The callback `eval(alpha)` must return `(cost(alpha) - cost(0), d1, d2)`.
pub fn linesearch_1d<F>(
    gtol: f64,
    slope_scale: f64,
    max_iterations: usize,
    mut eval: F,
) -> LineSearchOutcome
where
    F: FnMut(f64) -> (f64, f64, f64),
{
    let mut evals = 0_usize;
    let p0 = eval_point(0.0, &mut evals, &mut eval);
    let alpha1 = -p0.deriv1 / p0.deriv2;
    let mut p1 = eval_point(
        if alpha1.is_finite() { alpha1 } else { 0.0 },
        &mut evals,
        &mut eval,
    );

    if p1.deriv1.abs() < gtol && (p1.alpha == 0.0 || p1.cost < 0.0) {
        let status = if p1.alpha == 0.0 {
            LineSearchStatus::InitialConvergence
        } else {
            LineSearchStatus::Converged
        };
        return LineSearchOutcome {
            alpha: p1.alpha,
            improvement: (-p1.cost).max(0.0),
            scaled_slope: p1.deriv1.abs() * slope_scale,
            evaluations: evals,
            secant_steps: 0,
            midpoint_steps: 0,
            status,
        };
    }

    let dir = if p1.deriv1 < 0.0 { 1.0 } else { -1.0 };
    let bracketed = (p0.deriv1 < 0.0 && p1.deriv1 > 0.0) || (p0.deriv1 > 0.0 && p1.deriv1 < 0.0);
    let mut p2 = p0;
    let mut nstep = 0_usize;

    while p1.deriv1 * dir <= -gtol && evals < max_iterations {
        let next = p1.alpha - p1.deriv1 / p1.deriv2;
        if !next.is_finite() {
            break;
        }
        if bracketed {
            let in_bracket = if p1.alpha > 0.0 {
                next > 0.0 && next < p1.alpha
            } else {
                next < 0.0 && next > p1.alpha
            };
            if !in_bracket || nstep >= 2 {
                break;
            }
        }
        p2 = p1;
        nstep += 1;
        p1 = eval_point(next, &mut evals, &mut eval);
        if p1.deriv1.abs() < gtol && p1.cost < 0.0 {
            return LineSearchOutcome {
                alpha: p1.alpha,
                improvement: -p1.cost,
                scaled_slope: p1.deriv1.abs() * slope_scale,
                evaluations: evals,
                secant_steps: 0,
                midpoint_steps: 0,
                status: LineSearchStatus::Converged,
            };
        }
    }

    if bracketed && p1.deriv1 * dir < 0.0 {
        p2 = p0;
    }
    if !bracketed && p1.deriv1 * dir < 0.0 && evals >= max_iterations {
        return LineSearchOutcome {
            alpha: if p1.cost < 0.0 { p1.alpha } else { 0.0 },
            improvement: if p1.cost < 0.0 { -p1.cost } else { 0.0 },
            scaled_slope: p1.deriv1.abs() * slope_scale,
            evaluations: evals,
            secant_steps: 0,
            midpoint_steps: 0,
            status: LineSearchStatus::CouldNotBracket,
        };
    }

    search_bracket(
        p1,
        p2,
        gtol,
        slope_scale,
        max_iterations,
        &mut evals,
        &mut eval,
    )
}

/// Preconditioned Hager–Zhang nonlinear conjugate gradient parameter `beta`
/// with dynamic truncation `eta = 0.01` (MuJoCo `primalHagerZhangBeta`,
/// `engine_solver.c:5498-5569`).
#[must_use]
pub fn hager_zhang_beta(
    grad: &[f64],
    grad_old: &[f64],
    mgrad: &[f64],
    mgrad_old: &[f64],
    search: &[f64],
    snorm: f64,
    grad_norm: f64,
) -> f64 {
    let mut d_dot_y = 0.0_f64;
    let mut y_dot_my = 0.0_f64;
    let mut y_dot_mgrad = 0.0_f64;
    let mut d_dot_grad = 0.0_f64;
    for i in 0..grad.len() {
        let y = grad[i] - grad_old[i];
        let my = mgrad[i] - mgrad_old[i];
        let sr = search[i];
        d_dot_y += sr * y;
        y_dot_my += y * my;
        y_dot_mgrad += y * mgrad[i];
        d_dot_grad += sr * grad[i];
    }
    if !(d_dot_y >= MIN_VAL && d_dot_y.is_finite()) {
        return 0.0;
    }
    let beta_hz = (y_dot_mgrad - 2.0 * (y_dot_my / d_dot_y) * d_dot_grad) / d_dot_y;
    let denom = (snorm * HAGER_ZHANG_ETA.min(grad_norm)).max(MIN_VAL);
    let eta_k = -1.0 / denom;
    if !beta_hz.is_finite() {
        return 0.0;
    }
    beta_hz.max(eta_k)
}

// ---------------------------------------------------------------------------
// Internal encoded constraint system & validation
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum ContactGroupKind {
    Unilateral,
    Elliptic,
    Pyramidal,
}

#[derive(Clone, Copy, Debug)]
struct ContactGroup {
    kind: ContactGroupKind,
    row_start: usize,
    row_count: usize,
    dim: ContactDim,
    mu: f64,
    friction: FrictionTuple,
    adhesion: f64,
    /// Offset and length into `EncodedSystem::group_clique_cols` (strictly ascending).
    clique_start: usize,
    clique_len: usize,
    /// First nonzero column in dense layout, if any.
    first_col: Option<usize>,
}

#[derive(Debug, Default)]
struct EncodedSystem {
    nv: usize,
    ne: usize,
    nf: usize,
    nefc: usize,
    m_tilde: Vec<f64>,
    m_chol: Vec<f64>,
    qfrc_smooth: Vec<f64>,
    qfrc_adhesion: Vec<f64>,
    has_adhesion: bool,
    j_dense: Vec<f64>,
    row_ptr: Vec<usize>,
    row_cols_flat: Vec<usize>,
    row_vals_flat: Vec<f64>,
    row_super: Vec<usize>,
    group_clique_cols: Vec<usize>,
    aref: Vec<f64>,
    r_vec: Vec<f64>,
    d_vec: Vec<f64>,
    floss: Vec<f64>,
    groups: Vec<ContactGroup>,
    has_friction: bool,
    has_metric_addition: bool,
    scale: f64,
}

fn validate_config(cfg: PrimalSolverConfig) -> Result<(), PrimalProximalError> {
    if !(cfg.tolerance.is_finite() && cfg.tolerance >= 0.0) {
        return Err(PrimalProximalError::InvalidConfig {
            reason: "tolerance must be finite and nonnegative",
        });
    }
    if !(cfg.ls_tolerance.is_finite() && cfg.ls_tolerance >= 0.0) {
        return Err(PrimalProximalError::InvalidConfig {
            reason: "ls_tolerance must be finite and nonnegative",
        });
    }
    if cfg.ls_iterations < 2 {
        return Err(PrimalProximalError::InvalidConfig {
            reason: "ls_iterations must be at least 2",
        });
    }
    if !(cfg.noslip_tolerance.is_finite() && cfg.noslip_tolerance >= 0.0) {
        return Err(PrimalProximalError::InvalidConfig {
            reason: "noslip_tolerance must be finite and nonnegative",
        });
    }
    if cfg.max_downdates == 0 {
        return Err(PrimalProximalError::InvalidConfig {
            reason: "max_downdates must be at least 1",
        });
    }
    if !(cfg.diagonal_equilibration_threshold.is_finite()
        && cfg.diagonal_equilibration_threshold >= 1.0)
    {
        return Err(PrimalProximalError::InvalidConfig {
            reason: "diagonal_equilibration_threshold must be finite and >= 1.0",
        });
    }
    Ok(())
}

fn validate_contact_scalars(c: &PrimalContact, index: usize) -> Result<(), PrimalProximalError> {
    if !(c.normal_compliance.is_finite() && c.normal_compliance > 0.0) {
        return Err(PrimalProximalError::InvalidContact {
            index,
            reason: "normal_compliance must be finite and strictly positive",
        });
    }
    if !(c.impratio.is_finite() && c.impratio > 0.0) {
        return Err(PrimalProximalError::InvalidContact {
            index,
            reason: "impratio must be finite and strictly positive",
        });
    }
    let m = c.dim.friction_dim();
    if c.friction[..m].iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err(PrimalProximalError::InvalidContact {
            index,
            reason: "active friction coefficients must be finite and strictly positive",
        });
    }
    if c.aref[..c.dim.dim()].iter().any(|v| !v.is_finite()) {
        return Err(PrimalProximalError::InvalidContact {
            index,
            reason: "active aref entries must be finite",
        });
    }
    if !(c.adhesion.is_finite() && c.adhesion >= 0.0) {
        return Err(PrimalProximalError::InvalidContact {
            index,
            reason: "adhesion must be finite and nonnegative",
        });
    }
    Ok(())
}

impl EncodedSystem {
    #[inline]
    fn row_cols(&self, r: usize) -> &[usize] {
        &self.row_cols_flat[self.row_ptr[r]..self.row_ptr[r + 1]]
    }

    #[inline]
    fn row_vals(&self, r: usize) -> &[f64] {
        &self.row_vals_flat[self.row_ptr[r]..self.row_ptr[r + 1]]
    }

    #[inline]
    fn group_clique(&self, g: &ContactGroup) -> &[usize] {
        &self.group_clique_cols[g.clique_start..(g.clique_start + g.clique_len)]
    }

    fn reset_rows(&mut self) {
        self.j_dense.clear();
        self.row_ptr.clear();
        self.row_ptr.push(0);
        self.row_cols_flat.clear();
        self.row_vals_flat.clear();
        self.group_clique_cols.clear();
        self.aref.clear();
        self.r_vec.clear();
        self.d_vec.clear();
        self.floss.clear();
        self.groups.clear();
    }

    fn push_row(&mut self, row: &[f64], aref_val: f64, r_val: f64, d_val: f64) {
        self.j_dense.extend_from_slice(row);
        for (c, &v) in row.iter().enumerate() {
            if v != 0.0 {
                self.row_cols_flat.push(c);
                self.row_vals_flat.push(v);
            }
        }
        self.row_ptr.push(self.row_cols_flat.len());
        self.aref.push(aref_val);
        self.r_vec.push(r_val);
        self.d_vec.push(d_val);
    }
}

fn assemble_effective_metric_into(
    problem: &PrimalProblem<'_>,
    m_tilde: &mut Vec<f64>,
    m_chol: &mut Vec<f64>,
    m_diag: &mut Vec<f64>,
) -> Result<f64, PrimalProximalError> {
    let nv = problem.nv;
    let nn = nv
        .checked_mul(nv)
        .ok_or(PrimalProximalError::InvalidDimension {
            reason: "nv * nv overflow",
        })?;
    if problem.mass_matrix.len() != nn {
        return Err(PrimalProximalError::InvalidDimension {
            reason: "mass_matrix length must equal nv * nv",
        });
    }
    if let Some(s_mat) = problem.metric_addition
        && s_mat.len() != nn
    {
        return Err(PrimalProximalError::InvalidDimension {
            reason: "metric_addition length must equal nv * nv",
        });
    }
    m_tilde.clear();
    m_tilde.resize(nn, 0.0_f64);
    m_diag.clear();
    m_diag.resize(nv, 0.0_f64);
    for r in 0..nv {
        for c in 0..=r {
            let mv = problem.mass_matrix[r * nv + c];
            if !mv.is_finite() {
                return Err(PrimalProximalError::NonFiniteInput {
                    field: "mass_matrix",
                });
            }
            let sv = match problem.metric_addition {
                Some(s_mat) => {
                    let v = s_mat[r * nv + c];
                    if !v.is_finite() {
                        return Err(PrimalProximalError::NonFiniteInput {
                            field: "metric_addition",
                        });
                    }
                    v
                }
                None => 0.0,
            };
            let total = mv + sv;
            m_tilde[r * nv + c] = total;
            m_tilde[c * nv + r] = total;
            if r == c {
                m_diag[r] = total;
            }
        }
    }
    m_chol.clear();
    m_chol.resize(nn, 0.0_f64);
    let rank = chol_factor_dense_f64(m_tilde, nv, DEFAULT_MIN_DIAG_F64, m_chol)
        .map_err(|_| PrimalProximalError::MetricNotSpd { index: 0 })?;
    if rank < nv {
        let bad = (0..nv)
            .find(|&i| m_tilde[i * nv + i] <= DEFAULT_MIN_DIAG_F64)
            .unwrap_or(0);
        return Err(PrimalProximalError::MetricNotSpd { index: bad });
    }
    compute_inertia_scale(m_diag).ok_or(PrimalProximalError::NonFiniteInput {
        field: "mass_matrix_diagonal",
    })
}

fn encode_scalar_rows_into(
    nv: usize,
    equalities: &[EqualityRow],
    friction_loss: &[FrictionLossRow],
    enc: &mut EncodedSystem,
) -> Result<(), PrimalProximalError> {
    for (idx, eq) in equalities.iter().enumerate() {
        if eq.jacobian.len() != nv
            || eq.jacobian.iter().any(|v| !v.is_finite())
            || !eq.aref.is_finite()
            || !(eq.compliance.is_finite() && eq.compliance > 0.0)
        {
            return Err(PrimalProximalError::InvalidConstraintRow {
                index: idx,
                reason: "invalid equality Jacobian, aref, or positive compliance",
            });
        }
        enc.push_row(&eq.jacobian, eq.aref, eq.compliance, 1.0 / eq.compliance);
    }
    let ne = equalities.len();
    for (idx, fl) in friction_loss.iter().enumerate() {
        if fl.jacobian.len() != nv
            || fl.jacobian.iter().any(|v| !v.is_finite())
            || !fl.aref.is_finite()
            || !(fl.compliance.is_finite() && fl.compliance > 0.0)
            || !(fl.limit.is_finite() && fl.limit >= 0.0)
        {
            return Err(PrimalProximalError::InvalidConstraintRow {
                index: ne + idx,
                reason: "invalid frictionloss Jacobian, aref, compliance, or limit",
            });
        }
        enc.push_row(&fl.jacobian, fl.aref, fl.compliance, 1.0 / fl.compliance);
        enc.floss.push(fl.limit);
    }
    Ok(())
}

fn encode_contact_group_into(
    nv: usize,
    c_idx: usize,
    con: &PrimalContact,
    facet_buf: &mut [f64],
    enc: &mut EncodedSystem,
) -> Result<ContactGroup, PrimalProximalError> {
    validate_contact_scalars(con, c_idx)?;
    let d = con.dim.dim();
    if con.jacobian.len() != d * nv || con.jacobian.iter().any(|v| !v.is_finite()) {
        return Err(PrimalProximalError::InvalidContact {
            index: c_idx,
            reason: "jacobian must be finite with length dim * nv",
        });
    }
    let row_start = enc.aref.len();
    let (kind, mu) = if con.dim == ContactDim::Normal1 {
        let r0 = con.normal_compliance;
        let aref0 = if con.adhesion > 0.0 {
            con.aref[0] + r0 * con.adhesion
        } else {
            con.aref[0]
        };
        enc.push_row(&con.jacobian[..nv], aref0, r0, 1.0 / r0);
        (ContactGroupKind::Unilateral, 0.0)
    } else {
        match con.encoding {
            ConeEncoding::Elliptic => {
                let (ra, da, mu_reg) =
                    con.elliptic_weights()
                        .map_err(|_| PrimalProximalError::InvalidContact {
                            index: c_idx,
                            reason: "elliptic compliance weights out of finite f64 range",
                        })?;
                for k in 0..d {
                    let aref_k = if k == 0 && con.adhesion > 0.0 {
                        con.aref[0] + ra[0] * con.adhesion
                    } else {
                        con.aref[k]
                    };
                    enc.push_row(
                        &con.jacobian[(k * nv)..((k + 1) * nv)],
                        aref_k,
                        ra[k],
                        da[k],
                    );
                }
                (ContactGroupKind::Elliptic, mu_reg)
            }
            ConeEncoding::Pyramidal => {
                let (r_py, d_py, mu_reg) =
                    con.pyramidal_weight()
                        .map_err(|_| PrimalProximalError::InvalidContact {
                            index: c_idx,
                            reason: "pyramidal compliance weight out of finite f64 range",
                        })?;
                let edge_shift = if con.adhesion > 0.0 {
                    r_py * (con.adhesion / (2.0 * con.dim.friction_dim() as f64))
                } else {
                    0.0
                };
                let j_n = &con.jacobian[..nv];
                for k in 0..con.dim.friction_dim() {
                    let fk = con.friction[k];
                    let j_t = &con.jacobian[((k + 1) * nv)..((k + 2) * nv)];
                    for col in 0..nv {
                        facet_buf[col] = j_n[col] + fk * j_t[col];
                    }
                    enc.push_row(
                        facet_buf,
                        con.aref[0] + fk * con.aref[k + 1] + edge_shift,
                        r_py,
                        d_py,
                    );
                    for col in 0..nv {
                        facet_buf[col] = j_n[col] - fk * j_t[col];
                    }
                    enc.push_row(
                        facet_buf,
                        con.aref[0] - fk * con.aref[k + 1] + edge_shift,
                        r_py,
                        d_py,
                    );
                }
                (ContactGroupKind::Pyramidal, mu_reg)
            }
        }
    };
    let row_count = enc.aref.len() - row_start;
    let clique_start = enc.group_clique_cols.len();
    for r in row_start..(row_start + row_count) {
        let p0 = enc.row_ptr[r];
        let p1 = enc.row_ptr[r + 1];
        for idx in p0..p1 {
            let col = enc.row_cols_flat[idx];
            let slice = &enc.group_clique_cols[clique_start..];
            if let Err(pos) = slice.binary_search(&col) {
                enc.group_clique_cols.insert(clique_start + pos, col);
            }
        }
    }
    let clique_len = enc.group_clique_cols.len() - clique_start;
    let first_col = (clique_len > 0).then(|| enc.group_clique_cols[clique_start]);
    Ok(ContactGroup {
        kind,
        row_start,
        row_count,
        dim: con.dim,
        mu,
        friction: con.friction,
        adhesion: con.adhesion,
        clique_start,
        clique_len,
        first_col,
    })
}

fn encode_system_into(
    problem: &PrimalProblem<'_>,
    enc: &mut EncodedSystem,
    m_diag: &mut Vec<f64>,
    facet_buf: &mut Vec<f64>,
) -> Result<(), PrimalProximalError> {
    let nv = problem.nv;
    if nv == 0 {
        return Err(PrimalProximalError::InvalidDimension {
            reason: "nv must be at least 1",
        });
    }
    if problem.qfrc_smooth.len() != nv {
        return Err(PrimalProximalError::InvalidDimension {
            reason: "qfrc_smooth length must equal nv",
        });
    }
    if problem.qfrc_smooth.iter().any(|v| !v.is_finite()) {
        return Err(PrimalProximalError::NonFiniteInput {
            field: "qfrc_smooth",
        });
    }
    if let Some(q0) = problem.initial_qacc {
        if q0.len() != nv {
            return Err(PrimalProximalError::InvalidDimension {
                reason: "initial_qacc length must equal nv",
            });
        }
        if q0.iter().any(|v| !v.is_finite()) {
            return Err(PrimalProximalError::NonFiniteInput {
                field: "initial_qacc",
            });
        }
    }
    let scale = assemble_effective_metric_into(problem, &mut enc.m_tilde, &mut enc.m_chol, m_diag)?;
    enc.reset_rows();
    encode_scalar_rows_into(nv, problem.equalities, problem.friction_loss, enc)?;
    facet_buf.clear();
    facet_buf.resize(nv, 0.0_f64);
    let mut has_friction = !problem.friction_loss.is_empty();
    enc.qfrc_smooth.clear();
    enc.qfrc_smooth.extend_from_slice(problem.qfrc_smooth);
    enc.qfrc_adhesion.clear();
    enc.qfrc_adhesion.resize(nv, 0.0_f64);
    let mut has_adhesion = false;
    for (c_idx, con) in problem.contacts.iter().enumerate() {
        let g = encode_contact_group_into(nv, c_idx, con, facet_buf, enc)?;
        if !matches!(g.kind, ContactGroupKind::Unilateral) {
            has_friction = true;
        }
        if con.adhesion > 0.0 {
            has_adhesion = true;
            let j_n = &con.jacobian[..nv];
            for col in 0..nv {
                let pull = -con.adhesion * j_n[col];
                enc.qfrc_adhesion[col] += pull;
                enc.qfrc_smooth[col] += pull;
            }
        }
        enc.groups.push(g);
    }
    enc.nv = nv;
    enc.ne = problem.equalities.len();
    enc.nf = problem.friction_loss.len();
    enc.nefc = enc.aref.len();
    enc.row_super.clear();
    enc.row_super.resize(enc.nefc, 0);
    if enc.nefc >= 2 {
        for r in (0..(enc.nefc - 1)).rev() {
            if enc.row_cols(r) == enc.row_cols(r + 1) {
                enc.row_super[r] = enc.row_super[r + 1] + 1;
            }
        }
    }
    enc.has_adhesion = has_adhesion;
    enc.has_friction = has_friction;
    enc.has_metric_addition = problem.metric_addition.is_some();
    enc.scale = scale;
    Ok(())
}

fn encode_system(problem: &PrimalProblem<'_>) -> Result<EncodedSystem, PrimalProximalError> {
    let mut enc = EncodedSystem::default();
    let mut m_diag = Vec::new();
    let mut facet_buf = Vec::new();
    encode_system_into(problem, &mut enc, &mut m_diag, &mut facet_buf)?;
    Ok(enc)
}

impl EncodedSystem {
    fn mul_m(&self, x: &[f64], out: &mut [f64]) {
        let nv = self.nv;
        mul_mat_vec_block_f64(&self.m_tilde, nv, nv, x, out);
    }

    fn mul_j(&self, x: &[f64], out: &mut [f64]) {
        let nefc = self.nefc;
        let nv = self.nv;
        if nefc == 0 {
            return;
        }
        if nv >= 4 && nefc >= 4 && self.row_cols_flat.len().saturating_mul(2) >= nefc * nv {
            mul_mat_vec_block_f64(&self.j_dense, nefc, nv, x, out);
            return;
        }
        let mut r = 0_usize;
        while r < nefc {
            let mut run = self.row_super[r];
            if run > 0 {
                run += 1;
                let cols = self.row_cols(r);
                while run >= 3 {
                    let [y0, y1, y2] =
                        dot_sparse_x3(self.row_vals(r), self.row_vals(r + 1), self.row_vals(r + 2), cols, x);
                    out[r] = y0;
                    out[r + 1] = y1;
                    out[r + 2] = y2;
                    r += 3;
                    run -= 3;
                }
                if run == 2 {
                    let [y0, y1] = dot_sparse_x2(self.row_vals(r), self.row_vals(r + 1), cols, x);
                    out[r] = y0;
                    out[r + 1] = y1;
                    r += 2;
                    continue;
                }
                if run == 0 {
                    continue;
                }
            }
            out[r] = dot_sparse_nofma(self.row_vals(r), self.row_cols(r), x);
            r += 1;
        }
    }

    fn mul_jt(&self, y: &[f64], out: &mut [f64]) {
        let nefc = self.nefc;
        let nv = self.nv;
        if nv >= 4 && nefc >= 4 && self.row_cols_flat.len().saturating_mul(2) >= nefc * nv {
            mul_mat_t_vec_strip_f64(&self.j_dense, nefc, nv, y, out);
            return;
        }
        out.fill(0.0);
        for (r, &yr) in y.iter().enumerate().take(nefc) {
            if yr != 0.0 {
                for (&c, &v) in self.row_cols(r).iter().zip(self.row_vals(r).iter()) {
                    out[c] += v * yr;
                }
            }
        }
    }

    fn constraint_cost(&self, jaref: &[f64]) -> f64 {
        let mut cost = 0.0_f64;
        for r in 0..self.ne {
            let x = jaref[r];
            cost += 0.5 * self.d_vec[r] * x * x;
        }
        for k in 0..self.nf {
            let r = self.ne + k;
            let lim = self.floss[k];
            cost += huber_cost(jaref[r], lim, self.r_vec[r] * lim, self.d_vec[r]);
        }
        for g in &self.groups {
            let st = g.row_start;
            match g.kind {
                ContactGroupKind::Unilateral | ContactGroupKind::Pyramidal => {
                    for k in 0..g.row_count {
                        let r = st + k;
                        let x = jaref[r];
                        if x < 0.0 {
                            cost += 0.5 * self.d_vec[r] * x * x;
                        }
                    }
                }
                ContactGroupKind::Elliptic => {
                    let d = g.dim.dim();
                    let (_, _, c_cost) = evaluate_elliptic_contact(
                        g.dim,
                        g.mu,
                        g.friction,
                        &self.d_vec[st..(st + d)],
                        &jaref[st..(st + d)],
                    );
                    cost += c_cost;
                }
            }
        }
        cost
    }

    fn update_constraints_with_mode(
        &self,
        jaref: &[f64],
        non_associated_normal: bool,
        state: &mut [ConstraintState],
        force: &mut [f64],
    ) -> usize {
        for r in 0..self.ne {
            state[r] = ConstraintState::Quadratic;
            force[r] = -self.d_vec[r] * jaref[r];
        }
        for k in 0..self.nf {
            let r = self.ne + k;
            let x = jaref[r];
            let lim = self.floss[k];
            let rf = self.r_vec[r] * lim;
            if -rf < x && x < rf {
                state[r] = ConstraintState::Quadratic;
                force[r] = -self.d_vec[r] * x;
            } else if x <= -rf {
                state[r] = ConstraintState::LinearNeg;
                force[r] = lim;
            } else {
                state[r] = ConstraintState::LinearPos;
                force[r] = -lim;
            }
        }
        let mut ncone = 0_usize;
        for g in &self.groups {
            let st = g.row_start;
            match g.kind {
                ContactGroupKind::Unilateral | ContactGroupKind::Pyramidal => {
                    for k in 0..g.row_count {
                        let r = st + k;
                        if jaref[r] < 0.0 {
                            state[r] = ConstraintState::Quadratic;
                            force[r] = -self.d_vec[r] * jaref[r];
                        } else {
                            state[r] = ConstraintState::Satisfied;
                            force[r] = 0.0;
                        }
                    }
                }
                ContactGroupKind::Elliptic => {
                    let d = g.dim.dim();
                    let (gs, gf, _) = if non_associated_normal {
                        evaluate_elliptic_contact_non_associated(
                            g.dim,
                            g.friction,
                            &self.d_vec[st..(st + d)],
                            &jaref[st..(st + d)],
                        )
                    } else {
                        evaluate_elliptic_contact(
                            g.dim,
                            g.mu,
                            g.friction,
                            &self.d_vec[st..(st + d)],
                            &jaref[st..(st + d)],
                        )
                    };
                    for k in 0..d {
                        state[st + k] = gs;
                        force[st + k] = gf[k];
                    }
                    if gs == ConstraintState::Cone {
                        ncone += 1;
                    }
                }
            }
        }
        ncone
    }

    fn update_constraints(
        &self,
        jaref: &[f64],
        state: &mut [ConstraintState],
        force: &mut [f64],
    ) -> usize {
        self.update_constraints_with_mode(jaref, false, state, force)
    }

    fn update_grad(&self, ma: &[f64], force: &[f64], grad: &mut [f64]) {
        for i in 0..self.nv {
            grad[i] = ma[i] - self.qfrc_smooth[i];
        }
        for (r, &fr) in force.iter().enumerate().take(self.nefc) {
            if fr != 0.0 {
                for (&c, &v) in self.row_cols(r).iter().zip(self.row_vals(r).iter()) {
                    grad[c] -= v * fr;
                }
            }
        }
    }

    fn solve_metric_precond(&self, rhs: &[f64], out: &mut [f64]) {
        out.copy_from_slice(rhs);
        let _ = chol_solve_dense_f64(&self.m_chol, self.nv, out);
    }

    fn assemble_quad_dense_with_buf(
        &self,
        state: &[ConstraintState],
        quad_d_buf: &mut Vec<f64>,
        h_out: &mut [f64],
    ) {
        let nv = self.nv;
        if nv >= 4 && nv <= 256 && self.nefc >= 4 {
            quad_d_buf.clear();
            quad_d_buf.reserve(self.nefc);
            for r in 0..self.nefc {
                quad_d_buf.push(if state[r] == ConstraintState::Quadratic {
                    self.d_vec[r]
                } else {
                    0.0
                });
            }
            sqr_mat_td_tile4_f64(&self.j_dense, Some(quad_d_buf), self.nefc, nv, false, h_out);
            for r in 0..nv {
                let off = r * nv;
                for c in 0..=r {
                    h_out[off + c] += self.m_tilde[off + c];
                }
            }
            return;
        }
        for r in 0..nv {
            let off = r * nv;
            for c in 0..=r {
                h_out[off + c] = self.m_tilde[off + c];
            }
            h_out[(off + r + 1)..(off + nv)].fill(0.0);
        }
        for (r, &st) in state.iter().enumerate().take(self.nefc) {
            if st == ConstraintState::Quadratic {
                let dr = self.d_vec[r];
                let cols = self.row_cols(r);
                let vals = self.row_vals(r);
                for (a_pos, (&ra, &va)) in cols.iter().zip(vals.iter()).enumerate() {
                    let s = dr * va;
                    let off = ra * nv;
                    for (&cb, &vb) in cols[..=a_pos].iter().zip(vals[..=a_pos].iter()) {
                        h_out[off + cb] += s * vb;
                    }
                }
            }
        }
    }

    fn assemble_quad_sparse_with_rows(
        &self,
        base_lower: &[f64],
        pattern: &ReverseCholeskyPattern,
        state: &[ConstraintState],
        row_cols_flat: &[usize],
        row_vals_flat: &[f64],
        h_out: &mut [f64],
    ) {
        h_out.copy_from_slice(base_lower);
        for (r, &st) in state.iter().enumerate().take(self.nefc) {
            let p0 = self.row_ptr[r];
            let p1 = self.row_ptr[r + 1];
            let cols = &row_cols_flat[p0..p1];
            if st == ConstraintState::Quadratic && !cols.is_empty() {
                let _ = pattern.add_outer_lower(h_out, cols, &row_vals_flat[p0..p1], self.d_vec[r]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Dense & sparse incremental Hessian manager (with cone fold + equilibration)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActiveFactor {
    Base,
    Cone,
    Scaled,
}

#[derive(Debug)]
struct DenseHessian {
    tracker: IncrementalCholesky,
    h_init: Vec<f64>,
    h_work: Vec<f64>,
    clean_h: Vec<f64>,
    quad_d_buf: Vec<f64>,
    upd_vecs: Vec<f64>,
    upd_kinds: Vec<UpdateKind>,
    l_cone: Vec<f64>,
    h_cone: Vec<f64>,
    scaled_diag: Vec<f64>,
    cone_row_buf: Vec<f64>,
    cone_fold_cache: Option<bool>,
    cone_fold_used: bool,
    active: ActiveFactor,
    extra_rank1_updates: usize,
    extra_refactors: usize,
}

#[derive(Debug)]
struct SparseHessian {
    base_lower: Vec<f64>,
    tracker: SparseIncrementalCholesky,
    l_cone: Vec<f64>,
    h_cone: Vec<f64>,
    h_work: Vec<f64>,
    clean_h: Vec<f64>,
    scratch: Vec<f64>,
    scaled_diag: Vec<f64>,
    cone_val_buf: Vec<f64>,
    /// Reusable incremental-update scratch (zero per-iteration heap allocations).
    upd_rows: Vec<usize>,
    upd_val_ptr: Vec<usize>,
    upd_vals_buf: Vec<f64>,
    upd_kinds: Vec<SparseUpdateKind>,
    /// Optional fill-reducing AMD permutation (`perm[old_dof] = new_idx`).
    reordered: bool,
    nat_nnz_l: usize,
    perm: Vec<usize>,
    inv_perm: Vec<usize>,
    perm_rhs: Vec<f64>,
    perm_row_cols: Vec<usize>,
    perm_row_vals: Vec<f64>,
    perm_group_ptr: Vec<usize>,
    perm_group_cols: Vec<usize>,
    cone_fold_cache: Option<bool>,
    cone_fold_used: bool,
    active: ActiveFactor,
    extra_rank1_updates: usize,
    extra_refactors: usize,
}

#[derive(Debug)]
enum HessianState {
    Dense(DenseHessian),
    Sparse(SparseHessian),
}

fn dense_diag_ratio(h: &[f64], n: usize) -> f64 {
    let mut dmin = f64::INFINITY;
    let mut dmax = 0.0_f64;
    for i in 0..n {
        let d = h[i * n + i];
        if !(d > 0.0 && d.is_finite()) {
            return f64::INFINITY;
        }
        dmin = dmin.min(d);
        dmax = dmax.max(d);
    }
    dmax / dmin
}

fn factor_dense_with_optional_equilibration(
    h_src: &[f64],
    n: usize,
    eq_thresh: f64,
    h_work: &mut [f64],
    l_out: &mut [f64],
    scaled_diag: &mut [f64],
) -> Option<ActiveFactor> {
    if dense_diag_ratio(h_src, n) > eq_thresh {
        for (i, slot) in scaled_diag.iter_mut().enumerate().take(n) {
            let d = h_src[i * n + i];
            if !(d > 0.0 && d.is_finite()) {
                return None;
            }
            *slot = 1.0 / det_sqrt(d);
        }
        for r in 0..n {
            let sr = scaled_diag[r];
            let off = r * n;
            for c in 0..=r {
                h_work[off + c] = h_src[off + c] * sr * scaled_diag[c];
            }
            h_work[(off + r + 1)..(off + n)].fill(0.0);
        }
        let rk = chol_factor_dense_f64(h_work, n, DEFAULT_MIN_DIAG_F64, l_out).ok()?;
        return (rk == n).then_some(ActiveFactor::Scaled);
    }
    let rk = chol_factor_dense_f64(h_src, n, DEFAULT_MIN_DIAG_F64, l_out).ok()?;
    (rk == n).then_some(ActiveFactor::Cone)
}

fn sparse_diag_ratio(pat: &ReverseCholeskyPattern, h_vals: &[f64]) -> f64 {
    let mut dmin = f64::INFINITY;
    let mut dmax = 0.0_f64;
    let rp = pat.row_ptr();
    for i in 0..pat.dim() {
        let d = h_vals[rp[i + 1] - 1];
        if !(d > 0.0 && d.is_finite()) {
            return f64::INFINITY;
        }
        dmin = dmin.min(d);
        dmax = dmax.max(d);
    }
    dmax / dmin
}

fn factor_sparse_with_optional_equilibration(
    pat: &ReverseCholeskyPattern,
    h_src: &[f64],
    eq_thresh: f64,
    h_work: &mut [f64],
    l_out: &mut [f64],
    scaled_diag: &mut [f64],
) -> Option<ActiveFactor> {
    let n = pat.dim();
    let rp = pat.row_ptr();
    let ci = pat.col_idx();
    if sparse_diag_ratio(pat, h_src) > eq_thresh {
        for (i, slot) in scaled_diag.iter_mut().enumerate().take(n) {
            let d = h_src[rp[i + 1] - 1];
            if !(d > 0.0 && d.is_finite()) {
                return None;
            }
            *slot = 1.0 / det_sqrt(d);
        }
        for r in 0..n {
            let sr = scaled_diag[r];
            for k in rp[r]..rp[r + 1] {
                h_work[k] = h_src[k] * sr * scaled_diag[ci[k]];
            }
        }
        let rk = chol_factor_sparse_reverse(pat, h_work, SPARSE_MIN_DIAG, l_out).ok()?;
        return (rk == n).then_some(ActiveFactor::Scaled);
    }
    let rk = chol_factor_sparse_reverse(pat, h_src, SPARSE_MIN_DIAG, l_out).ok()?;
    (rk == n).then_some(ActiveFactor::Cone)
}

impl DenseHessian {
    fn new(
        enc: &EncodedSystem,
        state: &[ConstraintState],
        jaref: &[f64],
        ncone: usize,
        cfg: PrimalSolverConfig,
    ) -> Option<Self> {
        let nv = enc.nv;
        let nn = nv * nv;
        let mut h_init = vec![0.0_f64; nn];
        let mut quad_d_buf = Vec::with_capacity(enc.nefc);
        enc.assemble_quad_dense_with_buf(state, &mut quad_d_buf, &mut h_init);
        let tracker = IncrementalCholesky::from_dense_with_options(
            &h_init,
            nv,
            cfg.max_downdates,
            DEFAULT_MIN_DIAG_F64,
        )
        .ok()?;
        let mut me = Self {
            tracker,
            h_init,
            h_work: vec![0.0_f64; nn],
            clean_h: vec![0.0_f64; nn],
            quad_d_buf,
            upd_vecs: Vec::new(),
            upd_kinds: Vec::new(),
            l_cone: vec![0.0_f64; nn],
            h_cone: vec![0.0_f64; nn],
            scaled_diag: vec![1.0_f64; nv],
            cone_row_buf: vec![0.0_f64; nv],
            cone_fold_cache: None,
            cone_fold_used: false,
            active: ActiveFactor::Base,
            extra_rank1_updates: 0,
            extra_refactors: 0,
        };
        me.refresh_cones(
            enc,
            state,
            jaref,
            ncone,
            cfg.diagonal_equilibration_threshold,
        )?;
        Some(me)
    }

    fn reinit(
        &mut self,
        enc: &EncodedSystem,
        state: &[ConstraintState],
        jaref: &[f64],
        ncone: usize,
        cfg: PrimalSolverConfig,
    ) -> Option<()> {
        let nv = enc.nv;
        let nn = nv * nv;
        self.h_init.clear();
        self.h_init.resize(nn, 0.0_f64);
        enc.assemble_quad_dense_with_buf(state, &mut self.quad_d_buf, &mut self.h_init);
        self.tracker
            .reinit_from_dense_with_options(
                &self.h_init,
                nv,
                cfg.max_downdates,
                DEFAULT_MIN_DIAG_F64,
            )
            .ok()?;
        self.h_work.clear();
        self.h_work.resize(nn, 0.0_f64);
        self.clean_h.clear();
        self.clean_h.resize(nn, 0.0_f64);
        self.upd_vecs.clear();
        self.upd_kinds.clear();
        self.l_cone.clear();
        self.l_cone.resize(nn, 0.0_f64);
        self.h_cone.clear();
        self.h_cone.resize(nn, 0.0_f64);
        self.scaled_diag.clear();
        self.scaled_diag.resize(nv, 1.0_f64);
        self.cone_row_buf.clear();
        self.cone_row_buf.resize(nv, 0.0_f64);
        self.cone_fold_cache = None;
        self.cone_fold_used = false;
        self.active = ActiveFactor::Base;
        self.extra_rank1_updates = 0;
        self.extra_refactors = 0;
        self.refresh_cones(
            enc,
            state,
            jaref,
            ncone,
            cfg.diagonal_equilibration_threshold,
        )
    }

    fn incremental_update(
        &mut self,
        enc: &EncodedSystem,
        old_state: &[ConstraintState],
        new_state: &[ConstraintState],
        jaref: &[f64],
        ncone: usize,
        eq_thresh: f64,
    ) -> Option<()> {
        let nv = enc.nv;
        self.upd_vecs.clear();
        self.upd_kinds.clear();
        for r in 0..enc.nefc {
            if old_state[r] != new_state[r] {
                self.cone_fold_cache = None;
                let was_q = old_state[r] == ConstraintState::Quadratic;
                let is_q = new_state[r] == ConstraintState::Quadratic;
                if was_q != is_q {
                    let s = det_sqrt(enc.d_vec[r]);
                    let row = &enc.j_dense[(r * nv)..((r + 1) * nv)];
                    for &v in row {
                        self.upd_vecs.push(s * v);
                    }
                    let kind = if is_q {
                        UpdateKind::Update
                    } else {
                        UpdateKind::Downdate
                    };
                    self.upd_kinds.push(kind);
                }
            }
        }
        let k = self.upd_kinds.len();
        if k > 0 {
            if k <= 32 {
                let mut stack_ops: [(&[f64], UpdateKind); 32] = [(&[], UpdateKind::Update); 32];
                for i in 0..k {
                    stack_ops[i] = (
                        &self.upd_vecs[(i * nv)..((i + 1) * nv)],
                        self.upd_kinds[i],
                    );
                }
                let quad_d_buf = &mut self.quad_d_buf;
                self.tracker
                    .apply_batch_with_rebuild(&stack_ops[..k], |h_buf| {
                        enc.assemble_quad_dense_with_buf(new_state, quad_d_buf, h_buf)
                    })
                    .ok()?;
            } else {
                let ops: Vec<(&[f64], UpdateKind)> = (0..k)
                    .map(|i| {
                        (
                            &self.upd_vecs[(i * nv)..((i + 1) * nv)],
                            self.upd_kinds[i],
                        )
                    })
                    .collect();
                let quad_d_buf = &mut self.quad_d_buf;
                self.tracker
                    .apply_batch_with_rebuild(&ops, |h_buf| {
                        enc.assemble_quad_dense_with_buf(new_state, quad_d_buf, h_buf)
                    })
                    .ok()?;
            }
        }
        self.refresh_cones(enc, new_state, jaref, ncone, eq_thresh)
    }

    fn decide_cone_fold(&mut self, enc: &EncodedSystem, state: &[ConstraintState]) -> bool {
        if let Some(cached) = self.cone_fold_cache {
            return cached;
        }
        let nv = enc.nv;
        let mut u_cone = 0_u64;
        for g in &enc.groups {
            if matches!(g.kind, ContactGroupKind::Elliptic)
                && state[g.row_start] == ConstraintState::Cone
            {
                let row_cost = dense_row_update_cost(nv, g.first_col);
                u_cone =
                    u_cone.saturating_add((g.dim.friction_dim() as u64).saturating_mul(row_cost));
            }
        }
        let decision = should_fold_cones_dense(u_cone, self.tracker.l_flops());
        self.cone_fold_cache = Some(decision);
        decision
    }

    fn refresh_cones(
        &mut self,
        enc: &EncodedSystem,
        state: &[ConstraintState],
        jaref: &[f64],
        ncone: usize,
        eq_thresh: f64,
    ) -> Option<()> {
        let nv = enc.nv;
        if ncone == 0 {
            if dense_diag_ratio(self.tracker.matrix_lower(), nv) > eq_thresh {
                self.h_work.fill(0.0_f64);
                self.active = factor_dense_with_optional_equilibration(
                    self.tracker.matrix_lower(),
                    nv,
                    eq_thresh,
                    &mut self.h_work,
                    &mut self.l_cone,
                    &mut self.scaled_diag,
                )?;
                self.extra_refactors += 1;
            } else {
                self.active = ActiveFactor::Base;
            }
            return Some(());
        }

        let use_fold = self.decide_cone_fold(enc, state);
        let needs_eq = dense_diag_ratio(self.tracker.matrix_lower(), nv) > eq_thresh;
        if use_fold || needs_eq {
            if use_fold {
                self.cone_fold_used = true;
            }
            return self.fold_cones(enc, state, jaref, eq_thresh);
        }

        // Incremental rank-1 update path: L_cone = L, add V * J_c row by row.
        self.l_cone.copy_from_slice(self.tracker.l_factor());
        for g in &enc.groups {
            if !matches!(g.kind, ContactGroupKind::Elliptic)
                || state[g.row_start] != ConstraintState::Cone
            {
                continue;
            }
            let st = g.row_start;
            let d = g.dim.dim();
            let clique = enc.group_clique(g);
            let fac =
                primal_cone_factor(g.dim, g.mu, g.friction, enc.d_vec[st], &jaref[st..(st + d)])
                    .ok()?;
            for r in 0..fac.rows {
                let vr = fac.row(r);
                self.cone_row_buf.fill(0.0);
                for &col in clique {
                    let mut acc = vr[0] * enc.j_dense[st * nv + col];
                    for k in 1..d {
                        acc += vr[k] * enc.j_dense[(st + k) * nv + col];
                    }
                    self.cone_row_buf[col] = acc;
                }
                if first_nonzero_col_f64(&self.cone_row_buf).is_some() {
                    let rk = chol_update_dense_f64(
                        &mut self.l_cone,
                        &mut self.cone_row_buf,
                        nv,
                        UpdateKind::Update,
                        DEFAULT_MIN_DIAG_F64,
                    )
                    .ok()?;
                    self.extra_rank1_updates += 1;
                    if rk < nv {
                        return self.fold_cones(enc, state, jaref, eq_thresh);
                    }
                }
            }
        }
        self.active = ActiveFactor::Cone;
        Some(())
    }

    fn fold_cones(
        &mut self,
        enc: &EncodedSystem,
        state: &[ConstraintState],
        jaref: &[f64],
        eq_thresh: f64,
    ) -> Option<()> {
        let nv = enc.nv;
        self.h_cone.copy_from_slice(self.tracker.matrix_lower());
        for g in &enc.groups {
            if !matches!(g.kind, ContactGroupKind::Elliptic)
                || state[g.row_start] != ConstraintState::Cone
            {
                continue;
            }
            let st = g.row_start;
            let d = g.dim.dim();
            let clique = enc.group_clique(g);
            let fac =
                primal_cone_factor(g.dim, g.mu, g.friction, enc.d_vec[st], &jaref[st..(st + d)])
                    .ok()?;
            for r in 0..fac.rows {
                let vr = fac.row(r);
                for &col in clique {
                    let mut acc = vr[0] * enc.j_dense[st * nv + col];
                    for k in 1..d {
                        acc += vr[k] * enc.j_dense[(st + k) * nv + col];
                    }
                    self.cone_row_buf[col] = acc;
                }
                for (a_pos, &ra) in clique.iter().enumerate() {
                    let va = self.cone_row_buf[ra];
                    let off = ra * nv;
                    for &cb in &clique[..=a_pos] {
                        self.h_cone[off + cb] += va * self.cone_row_buf[cb];
                    }
                }
                self.extra_rank1_updates += 1;
            }
        }
        self.h_work.fill(0.0_f64);
        if let Some(mode) = factor_dense_with_optional_equilibration(
            &self.h_cone,
            nv,
            eq_thresh,
            &mut self.h_work,
            &mut self.l_cone,
            &mut self.scaled_diag,
        ) {
            self.active = mode;
            self.extra_refactors += 1;
            return Some(());
        }
        if self.tracker.is_matrix_dirty() {
            self.clean_h.fill(0.0_f64);
            enc.assemble_quad_dense_with_buf(state, &mut self.quad_d_buf, &mut self.clean_h);
            self.tracker.reset_from_dense(&self.clean_h).ok()?;
            return self.fold_cones(enc, state, jaref, eq_thresh);
        }
        None
    }

    fn solve(&self, rhs: &[f64], out: &mut [f64]) {
        out.copy_from_slice(rhs);
        match self.active {
            ActiveFactor::Base => {
                let _ = self.tracker.solve(out);
            }
            ActiveFactor::Cone => {
                let _ = chol_solve_dense_f64(&self.l_cone, self.tracker.dim(), out);
            }
            ActiveFactor::Scaled => {
                for (o, &s) in out.iter_mut().zip(self.scaled_diag.iter()) {
                    *o *= s;
                }
                let _ = chol_solve_dense_f64(&self.l_cone, self.tracker.dim(), out);
                for (o, &s) in out.iter_mut().zip(self.scaled_diag.iter()) {
                    *o *= s;
                }
            }
        }
    }
}

impl SparseHessian {
    fn new(
        enc: &EncodedSystem,
        state: &[ConstraintState],
        jaref: &[f64],
        ncone: usize,
        cfg: PrimalSolverConfig,
    ) -> Option<Self> {
        Self::new_with_optional_sparse_m(enc, None, state, jaref, ncone, cfg)
    }

    fn new_with_optional_sparse_m(
        enc: &EncodedSystem,
        m_lower_override: Option<&Csr>,
        state: &[ConstraintState],
        jaref: &[f64],
        ncone: usize,
        cfg: PrimalSolverConfig,
    ) -> Option<Self> {
        let nv = enc.nv;
        let m_lower_owned;
        let m_lower: &Csr = if let Some(m_csr) = m_lower_override {
            m_csr
        } else {
            let mut m_rp = Vec::with_capacity(nv + 1);
            let mut m_ci = Vec::with_capacity(nv.saturating_mul(4));
            let mut m_vs = Vec::with_capacity(nv.saturating_mul(4));
            m_rp.push(0);
            for r in 0..nv {
                let off = r * nv;
                for c in 0..=r {
                    let v = enc.m_tilde[off + c];
                    if r == c || v != 0.0 {
                        m_ci.push(c);
                        m_vs.push(v);
                    }
                }
                m_rp.push(m_ci.len());
            }
            m_lower_owned = Csr::from_parts(nv, nv, m_rp, m_ci, m_vs);
            &m_lower_owned
        };

        let mut nat_cliques: Vec<&[usize]> = Vec::with_capacity(enc.ne + enc.nf + enc.groups.len());
        for r in 0..(enc.ne + enc.nf) {
            nat_cliques.push(enc.row_cols(r));
        }
        for g in &enc.groups {
            nat_cliques.push(enc.group_clique(g));
        }
        let pat_nat =
            ReverseCholeskyPattern::symbolic_from_cliques(nv, Some(m_lower), &nat_cliques).ok()?;
        let nat_nnz_l = pat_nat.nnz();

        // Fill-reducing AMD ordering via O(nv + nS) two-pass bucket permutation (MuJoCo 2f10154).
        // Adopt the reordered pattern strictly when it reduces factor nonzeros nnz(L).
        let mut chosen_pat = pat_nat;
        let mut chosen_m_perm: Option<Csr> = None;
        let mut reordered = false;
        let mut perm = Vec::new();
        let mut inv_perm = Vec::new();
        let mut perm_row_cols = Vec::new();
        let mut perm_row_vals = Vec::new();
        let mut perm_group_ptr = Vec::new();
        let mut perm_group_cols = Vec::new();

        if nv >= 8 {
            let mut graph_coo = Coo::with_capacity(nv, nv, m_lower.nnz().saturating_mul(2));
            for r in 0..nv {
                let (cols, _) = m_lower.row(r);
                for &c in cols {
                    graph_coo.push(r, c, 1.0);
                }
            }
            for cl in &nat_cliques {
                for (i, &a) in cl.iter().enumerate() {
                    for &b in &cl[..i] {
                        let (hi, lo) = if a > b { (a, b) } else { (b, a) };
                        graph_coo.push(hi, lo, 1.0);
                    }
                }
            }
            let graph_csr = graph_coo.assemble();
            let amd = amd_order(&graph_csr);
            // ReverseCholeskyPattern eliminates nv-1 first and 0 last, so reverse AMD order.
            let mut cand_perm = vec![0_usize; nv];
            let mut cand_inv = vec![0_usize; nv];
            for (step, &old_dof) in amd.iter().enumerate() {
                let new_idx = nv - 1 - step;
                cand_perm[old_dof] = new_idx;
                cand_inv[new_idx] = old_dof;
            }

            let mut pm_rp = Vec::with_capacity(nv + 1);
            let mut pm_ci = Vec::with_capacity(m_lower.nnz());
            let mut pm_vs = Vec::with_capacity(m_lower.nnz());
            permute_lower_csr_two_pass(
                nv,
                &cand_perm,
                m_lower.row_ptr(),
                m_lower.col_idx(),
                m_lower.values(),
                &mut pm_rp,
                &mut pm_ci,
                &mut pm_vs,
            );
            let m_perm_csr = Csr::from_parts(nv, nv, pm_rp, pm_ci, pm_vs);

            let mut p_row_ci = Vec::with_capacity(enc.row_cols_flat.len());
            let mut p_row_vs = Vec::with_capacity(enc.row_vals_flat.len());
            permute_csr_cols_two_pass(
                enc.nefc,
                nv,
                &cand_perm,
                &enc.row_ptr,
                &enc.row_cols_flat,
                &enc.row_vals_flat,
                &mut p_row_ci,
                &mut p_row_vs,
            );

            let mut p_g_ptr = Vec::with_capacity(enc.groups.len() + 1);
            let mut p_g_cols = Vec::with_capacity(enc.group_clique_cols.len());
            p_g_ptr.push(0);
            for g in &enc.groups {
                let start = p_g_cols.len();
                for &orig_c in enc.group_clique(g) {
                    p_g_cols.push(cand_perm[orig_c]);
                }
                p_g_cols[start..].sort_unstable();
                p_g_ptr.push(p_g_cols.len());
            }

            let mut perm_cliques: Vec<&[usize]> =
                Vec::with_capacity(enc.ne + enc.nf + enc.groups.len());
            for r in 0..(enc.ne + enc.nf) {
                perm_cliques.push(&p_row_ci[enc.row_ptr[r]..enc.row_ptr[r + 1]]);
            }
            for gi in 0..enc.groups.len() {
                perm_cliques.push(&p_g_cols[p_g_ptr[gi]..p_g_ptr[gi + 1]]);
            }

            if let Ok(pat_perm) = ReverseCholeskyPattern::symbolic_from_cliques(
                nv,
                Some(&m_perm_csr),
                &perm_cliques,
            ) && pat_perm.nnz() < chosen_pat.nnz()
            {
                chosen_pat = pat_perm;
                chosen_m_perm = Some(m_perm_csr);
                reordered = true;
                perm = cand_perm;
                inv_perm = cand_inv;
                perm_row_cols = p_row_ci;
                perm_row_vals = p_row_vs;
                perm_group_ptr = p_g_ptr;
                perm_group_cols = p_g_cols;
            }
        }

        let nnz = chosen_pat.nnz();
        let mut base_lower = vec![0.0_f64; nnz];
        let active_m = chosen_m_perm.as_ref().unwrap_or(m_lower);
        chosen_pat.scatter_lower_csr(active_m, &mut base_lower).ok()?;
        let mut h_init = vec![0.0_f64; nnz];
        if reordered {
            enc.assemble_quad_sparse_with_rows(
                &base_lower,
                &chosen_pat,
                state,
                &perm_row_cols,
                &perm_row_vals,
                &mut h_init,
            );
        } else {
            enc.assemble_quad_sparse_with_rows(
                &base_lower,
                &chosen_pat,
                state,
                &enc.row_cols_flat,
                &enc.row_vals_flat,
                &mut h_init,
            );
        }
        let tracker = SparseIncrementalCholesky::from_pattern_and_lower(
            chosen_pat,
            h_init,
            cfg.max_downdates,
            SPARSE_MIN_DIAG,
        )
        .ok()?;
        let mut me = Self {
            base_lower,
            tracker,
            l_cone: vec![0.0_f64; nnz],
            h_cone: vec![0.0_f64; nnz],
            h_work: vec![0.0_f64; nnz],
            clean_h: vec![0.0_f64; nnz],
            scratch: vec![0.0_f64; nv],
            scaled_diag: vec![1.0_f64; nv],
            cone_val_buf: Vec::with_capacity(nv),
            upd_rows: Vec::with_capacity(enc.nefc.min(64)),
            upd_val_ptr: Vec::with_capacity(enc.nefc.min(64) + 1),
            upd_vals_buf: Vec::with_capacity(enc.row_vals_flat.len()),
            upd_kinds: Vec::with_capacity(enc.nefc.min(64)),
            reordered,
            nat_nnz_l,
            perm,
            inv_perm,
            perm_rhs: if reordered { vec![0.0_f64; nv] } else { Vec::new() },
            perm_row_cols,
            perm_row_vals,
            perm_group_ptr,
            perm_group_cols,
            cone_fold_cache: None,
            cone_fold_used: false,
            active: ActiveFactor::Base,
            extra_rank1_updates: 0,
            extra_refactors: 0,
        };
        me.refresh_cones(
            enc,
            state,
            jaref,
            ncone,
            0,
            cfg.diagonal_equilibration_threshold,
        )?;
        Some(me)
    }

    #[inline]
    fn active_group_clique<'a>(&'a self, enc: &'a EncodedSystem, gi: usize) -> &'a [usize] {
        if self.reordered {
            &self.perm_group_cols[self.perm_group_ptr[gi]..self.perm_group_ptr[gi + 1]]
        } else {
            enc.group_clique(&enc.groups[gi])
        }
    }

    fn incremental_update(
        &mut self,
        enc: &EncodedSystem,
        old_state: &[ConstraintState],
        new_state: &[ConstraintState],
        jaref: &[f64],
        ncone: usize,
        eq_thresh: f64,
    ) -> Option<()> {
        self.upd_rows.clear();
        self.upd_val_ptr.clear();
        self.upd_val_ptr.push(0);
        self.upd_vals_buf.clear();
        self.upd_kinds.clear();
        let mut u_quad = 0_u64;
        let row_cols_src: &[usize] = if self.reordered {
            &self.perm_row_cols
        } else {
            &enc.row_cols_flat
        };
        let row_vals_src: &[f64] = if self.reordered {
            &self.perm_row_vals
        } else {
            &enc.row_vals_flat
        };
        for r in 0..enc.nefc {
            if old_state[r] != new_state[r] {
                self.cone_fold_cache = None;
                let was_q = old_state[r] == ConstraintState::Quadratic;
                let is_q = new_state[r] == ConstraintState::Quadratic;
                let p0 = enc.row_ptr[r];
                let p1 = enc.row_ptr[r + 1];
                let cols = &row_cols_src[p0..p1];
                if was_q != is_q && !cols.is_empty() {
                    let s = det_sqrt(enc.d_vec[r]);
                    for &v in &row_vals_src[p0..p1] {
                        self.upd_vals_buf.push(s * v);
                    }
                    let kind = if is_q {
                        SparseUpdateKind::Update
                    } else {
                        SparseUpdateKind::Downdate
                    };
                    u_quad = u_quad.saturating_add(self.tracker.pattern().row_update_cost(cols));
                    self.upd_rows.push(r);
                    self.upd_val_ptr.push(self.upd_vals_buf.len());
                    self.upd_kinds.push(kind);
                }
            }
        }
        let l_flops = self.tracker.l_flops();
        let cost_l = u_quad.saturating_mul(10).min(l_flops);
        let k = self.upd_rows.len();
        if k > 0 {
            let base_ref = &self.base_lower;
            let row_cols_ref: &[usize] = if self.reordered {
                &self.perm_row_cols
            } else {
                &enc.row_cols_flat
            };
            let row_vals_ref: &[f64] = if self.reordered {
                &self.perm_row_vals
            } else {
                &enc.row_vals_flat
            };
            if k <= 32 {
                let mut stack_ops: [SparseRank1Op<'_>; 32] =
                    [(&[], &[], SparseUpdateKind::Update); 32];
                for i in 0..k {
                    let r = self.upd_rows[i];
                    let p0 = enc.row_ptr[r];
                    let p1 = enc.row_ptr[r + 1];
                    let v0 = self.upd_val_ptr[i];
                    let v1 = self.upd_val_ptr[i + 1];
                    stack_ops[i] = (
                        &row_cols_ref[p0..p1],
                        &self.upd_vals_buf[v0..v1],
                        self.upd_kinds[i],
                    );
                }
                self.tracker
                    .apply_batch_with_rebuild(&stack_ops[..k], |pat, h_buf| {
                        enc.assemble_quad_sparse_with_rows(
                            base_ref,
                            pat,
                            new_state,
                            row_cols_ref,
                            row_vals_ref,
                            h_buf,
                        );
                    })
                    .ok()?;
            } else {
                let ops: Vec<SparseRank1Op<'_>> = (0..k)
                    .map(|i| {
                        let r = self.upd_rows[i];
                        let p0 = enc.row_ptr[r];
                        let p1 = enc.row_ptr[r + 1];
                        let v0 = self.upd_val_ptr[i];
                        let v1 = self.upd_val_ptr[i + 1];
                        (
                            &row_cols_ref[p0..p1],
                            &self.upd_vals_buf[v0..v1],
                            self.upd_kinds[i],
                        )
                    })
                    .collect();
                self.tracker
                    .apply_batch_with_rebuild(&ops, |pat, h_buf| {
                        enc.assemble_quad_sparse_with_rows(
                            base_ref,
                            pat,
                            new_state,
                            row_cols_ref,
                            row_vals_ref,
                            h_buf,
                        );
                    })
                    .ok()?;
            }
        }
        self.refresh_cones(enc, new_state, jaref, ncone, cost_l, eq_thresh)
    }

    fn decide_cone_fold(
        &mut self,
        enc: &EncodedSystem,
        state: &[ConstraintState],
        cost_l: u64,
    ) -> bool {
        if let Some(cached) = self.cone_fold_cache {
            return cached;
        }
        let mut u_cone = 0_u64;
        let mut s_outer = 0_u64;
        for (gi, g) in enc.groups.iter().enumerate() {
            if matches!(g.kind, ContactGroupKind::Elliptic)
                && state[g.row_start] == ConstraintState::Cone
            {
                let clique = self.active_group_clique(enc, gi);
                let m = g.dim.friction_dim() as u64;
                let nnz_c = clique.len() as u64;
                let row_cost = self.tracker.pattern().row_update_cost(clique);
                u_cone = u_cone.saturating_add(m.saturating_mul(row_cost));
                s_outer = s_outer.saturating_add(m.saturating_mul(nnz_c.saturating_mul(nnz_c)));
            }
        }
        let decision = should_fold_cones_sparse(cost_l, u_cone, self.tracker.l_flops(), s_outer);
        self.cone_fold_cache = Some(decision);
        decision
    }

    fn refresh_cones(
        &mut self,
        enc: &EncodedSystem,
        state: &[ConstraintState],
        jaref: &[f64],
        ncone: usize,
        cost_l: u64,
        eq_thresh: f64,
    ) -> Option<()> {
        if ncone == 0 {
            if sparse_diag_ratio(self.tracker.pattern(), self.tracker.h_values()) > eq_thresh {
                self.h_work.fill(0.0_f64);
                self.active = factor_sparse_with_optional_equilibration(
                    self.tracker.pattern(),
                    self.tracker.h_values(),
                    eq_thresh,
                    &mut self.h_work,
                    &mut self.l_cone,
                    &mut self.scaled_diag,
                )?;
                self.extra_refactors += 1;
            } else {
                self.active = ActiveFactor::Base;
            }
            return Some(());
        }

        let use_fold = self.decide_cone_fold(enc, state, cost_l);
        let needs_eq =
            sparse_diag_ratio(self.tracker.pattern(), self.tracker.h_values()) > eq_thresh;
        if use_fold || needs_eq {
            if use_fold {
                self.cone_fold_used = true;
            }
            return self.fold_cones(enc, state, jaref, eq_thresh);
        }

        let nv = enc.nv;
        self.l_cone.copy_from_slice(self.tracker.l_values());
        for (gi, g) in enc.groups.iter().enumerate() {
            let clique_len = if self.reordered {
                self.perm_group_ptr[gi + 1] - self.perm_group_ptr[gi]
            } else {
                g.clique_len
            };
            if !matches!(g.kind, ContactGroupKind::Elliptic)
                || state[g.row_start] != ConstraintState::Cone
                || clique_len == 0
            {
                continue;
            }
            let st = g.row_start;
            let d = g.dim.dim();
            let fac =
                primal_cone_factor(g.dim, g.mu, g.friction, enc.d_vec[st], &jaref[st..(st + d)])
                    .ok()?;
            for r in 0..fac.rows {
                let vr = fac.row(r);
                self.cone_val_buf.clear();
                if self.reordered {
                    let g0 = self.perm_group_ptr[gi];
                    let g1 = self.perm_group_ptr[gi + 1];
                    for &pcol in &self.perm_group_cols[g0..g1] {
                        let orig_col = self.inv_perm[pcol];
                        let mut acc = vr[0] * enc.j_dense[st * nv + orig_col];
                        for k in 1..d {
                            acc += vr[k] * enc.j_dense[(st + k) * nv + orig_col];
                        }
                        self.cone_val_buf.push(acc);
                    }
                    let clique = &self.perm_group_cols[g0..g1];
                    let rk = chol_update_sparse_reverse(
                        self.tracker.pattern(),
                        &mut self.l_cone,
                        clique,
                        &self.cone_val_buf,
                        SparseUpdateKind::Update,
                        SPARSE_MIN_DIAG,
                        &mut self.scratch,
                    )
                    .ok()?;
                    self.extra_rank1_updates += 1;
                    if rk < nv {
                        return self.fold_cones(enc, state, jaref, eq_thresh);
                    }
                } else {
                    let clique = enc.group_clique(g);
                    for &col in clique {
                        let mut acc = vr[0] * enc.j_dense[st * nv + col];
                        for k in 1..d {
                            acc += vr[k] * enc.j_dense[(st + k) * nv + col];
                        }
                        self.cone_val_buf.push(acc);
                    }
                    let rk = chol_update_sparse_reverse(
                        self.tracker.pattern(),
                        &mut self.l_cone,
                        clique,
                        &self.cone_val_buf,
                        SparseUpdateKind::Update,
                        SPARSE_MIN_DIAG,
                        &mut self.scratch,
                    )
                    .ok()?;
                    self.extra_rank1_updates += 1;
                    if rk < nv {
                        return self.fold_cones(enc, state, jaref, eq_thresh);
                    }
                }
            }
        }
        self.active = ActiveFactor::Cone;
        Some(())
    }

    fn fold_cones(
        &mut self,
        enc: &EncodedSystem,
        state: &[ConstraintState],
        jaref: &[f64],
        eq_thresh: f64,
    ) -> Option<()> {
        let nv = enc.nv;
        self.h_cone.copy_from_slice(self.tracker.h_values());
        for (gi, g) in enc.groups.iter().enumerate() {
            let clique_len = if self.reordered {
                self.perm_group_ptr[gi + 1] - self.perm_group_ptr[gi]
            } else {
                g.clique_len
            };
            if !matches!(g.kind, ContactGroupKind::Elliptic)
                || state[g.row_start] != ConstraintState::Cone
                || clique_len == 0
            {
                continue;
            }
            let st = g.row_start;
            let d = g.dim.dim();
            let fac =
                primal_cone_factor(g.dim, g.mu, g.friction, enc.d_vec[st], &jaref[st..(st + d)])
                    .ok()?;
            for r in 0..fac.rows {
                let vr = fac.row(r);
                self.cone_val_buf.clear();
                if self.reordered {
                    let g0 = self.perm_group_ptr[gi];
                    let g1 = self.perm_group_ptr[gi + 1];
                    for &pcol in &self.perm_group_cols[g0..g1] {
                        let orig_col = self.inv_perm[pcol];
                        let mut acc = vr[0] * enc.j_dense[st * nv + orig_col];
                        for k in 1..d {
                            acc += vr[k] * enc.j_dense[(st + k) * nv + orig_col];
                        }
                        self.cone_val_buf.push(acc);
                    }
                    let clique = &self.perm_group_cols[g0..g1];
                    self.tracker
                        .pattern()
                        .add_outer_lower(&mut self.h_cone, clique, &self.cone_val_buf, 1.0)
                        .ok()?;
                } else {
                    let clique = enc.group_clique(g);
                    for &col in clique {
                        let mut acc = vr[0] * enc.j_dense[st * nv + col];
                        for k in 1..d {
                            acc += vr[k] * enc.j_dense[(st + k) * nv + col];
                        }
                        self.cone_val_buf.push(acc);
                    }
                    self.tracker
                        .pattern()
                        .add_outer_lower(&mut self.h_cone, clique, &self.cone_val_buf, 1.0)
                        .ok()?;
                }
                self.extra_rank1_updates += 1;
            }
        }
        self.h_work.fill(0.0_f64);
        if let Some(mode) = factor_sparse_with_optional_equilibration(
            self.tracker.pattern(),
            &self.h_cone,
            eq_thresh,
            &mut self.h_work,
            &mut self.l_cone,
            &mut self.scaled_diag,
        ) {
            self.active = mode;
            self.extra_refactors += 1;
            return Some(());
        }
        if self.tracker.is_matrix_dirty() {
            self.clean_h.fill(0.0_f64);
            if self.reordered {
                enc.assemble_quad_sparse_with_rows(
                    &self.base_lower,
                    self.tracker.pattern(),
                    state,
                    &self.perm_row_cols,
                    &self.perm_row_vals,
                    &mut self.clean_h,
                );
            } else {
                enc.assemble_quad_sparse_with_rows(
                    &self.base_lower,
                    self.tracker.pattern(),
                    state,
                    &enc.row_cols_flat,
                    &enc.row_vals_flat,
                    &mut self.clean_h,
                );
            }
            self.tracker.reset_from_lower(&self.clean_h).ok()?;
            return self.fold_cones(enc, state, jaref, eq_thresh);
        }
        None
    }

    fn solve_in_place_permuted(&self, buf: &mut [f64]) {
        match self.active {
            ActiveFactor::Base => {
                let _ = self.tracker.solve(buf);
            }
            ActiveFactor::Cone => {
                let _ = chol_solve_sparse_reverse(self.tracker.pattern(), &self.l_cone, buf);
            }
            ActiveFactor::Scaled => {
                for (o, &s) in buf.iter_mut().zip(self.scaled_diag.iter()) {
                    *o *= s;
                }
                let _ = chol_solve_sparse_reverse(self.tracker.pattern(), &self.l_cone, buf);
                for (o, &s) in buf.iter_mut().zip(self.scaled_diag.iter()) {
                    *o *= s;
                }
            }
        }
    }

    fn solve(&mut self, rhs: &[f64], out: &mut [f64]) {
        if !self.reordered {
            out.copy_from_slice(rhs);
            self.solve_in_place_permuted(out);
            return;
        }
        for (old_i, &r) in rhs.iter().enumerate() {
            self.perm_rhs[self.perm[old_i]] = r;
        }
        match self.active {
            ActiveFactor::Base => {
                let _ = self.tracker.solve(&mut self.perm_rhs);
            }
            ActiveFactor::Cone => {
                let _ =
                    chol_solve_sparse_reverse(self.tracker.pattern(), &self.l_cone, &mut self.perm_rhs);
            }
            ActiveFactor::Scaled => {
                for (o, &s) in self.perm_rhs.iter_mut().zip(self.scaled_diag.iter()) {
                    *o *= s;
                }
                let _ =
                    chol_solve_sparse_reverse(self.tracker.pattern(), &self.l_cone, &mut self.perm_rhs);
                for (o, &s) in self.perm_rhs.iter_mut().zip(self.scaled_diag.iter()) {
                    *o *= s;
                }
            }
        }
        for (old_i, slot) in out.iter_mut().enumerate() {
            *slot = self.perm_rhs[self.perm[old_i]];
        }
    }
}

impl HessianState {
    fn new(
        enc: &EncodedSystem,
        state: &[ConstraintState],
        jaref: &[f64],
        ncone: usize,
        cfg: PrimalSolverConfig,
    ) -> Option<Self> {
        match cfg.backend {
            HessianBackend::Dense => {
                DenseHessian::new(enc, state, jaref, ncone, cfg).map(Self::Dense)
            }
            HessianBackend::Sparse => {
                SparseHessian::new(enc, state, jaref, ncone, cfg).map(Self::Sparse)
            }
        }
    }

    fn incremental_update(
        &mut self,
        enc: &EncodedSystem,
        old_state: &[ConstraintState],
        new_state: &[ConstraintState],
        jaref: &[f64],
        ncone: usize,
        eq_thresh: f64,
    ) -> Option<()> {
        match self {
            Self::Dense(d) => {
                d.incremental_update(enc, old_state, new_state, jaref, ncone, eq_thresh)
            }
            Self::Sparse(s) => {
                s.incremental_update(enc, old_state, new_state, jaref, ncone, eq_thresh)
            }
        }
    }

    fn solve(&mut self, rhs: &[f64], out: &mut [f64]) {
        match self {
            Self::Dense(d) => d.solve(rhs, out),
            Self::Sparse(s) => s.solve(rhs, out),
        }
    }

    fn stats(&self) -> (usize, usize, bool, usize, usize, bool) {
        match self {
            Self::Dense(d) => (
                d.tracker.update_count() + d.extra_rank1_updates,
                d.tracker.refactor_count() + d.extra_refactors,
                d.cone_fold_used,
                0,
                0,
                false,
            ),
            Self::Sparse(s) => (
                s.tracker.update_count() + s.extra_rank1_updates,
                s.tracker.refactor_count() + s.extra_refactors,
                s.cone_fold_used,
                s.tracker.pattern().nnz(),
                s.nat_nnz_l,
                s.reordered,
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// Internal solver state & primalnoslip helpers
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct SolverState {
    qacc: Vec<f64>,
    ma: Vec<f64>,
    mv: Vec<f64>,
    jaref: Vec<f64>,
    jv: Vec<f64>,
    force: Vec<f64>,
    state: Vec<ConstraintState>,
    old_state: Vec<ConstraintState>,
    grad: Vec<f64>,
    grad_old: Vec<f64>,
    mgrad: Vec<f64>,
    mgrad_old: Vec<f64>,
    search: Vec<f64>,
    quads: Vec<EllipticLineQuad>,
    ncone: usize,
    total_iter: usize,
    outer_iter: usize,
    ls_evals: usize,
    pred_accepted: usize,
    mode: PrimalSolverMode,
    fell_back_to_cg: bool,
    warmstart_accepted: bool,
    qacc_smooth_skipped: bool,
    hessian: Option<HessianState>,
    /// Retained dense Hessian buffer pool reused across solves with zero reallocation.
    dense_hessian_pool: Option<DenseHessian>,
}

impl Default for SolverState {
    fn default() -> Self {
        Self {
            qacc: Vec::new(),
            ma: Vec::new(),
            mv: Vec::new(),
            jaref: Vec::new(),
            jv: Vec::new(),
            force: Vec::new(),
            state: Vec::new(),
            old_state: Vec::new(),
            grad: Vec::new(),
            grad_old: Vec::new(),
            mgrad: Vec::new(),
            mgrad_old: Vec::new(),
            search: Vec::new(),
            quads: Vec::new(),
            ncone: 0,
            total_iter: 0,
            outer_iter: 0,
            ls_evals: 0,
            pred_accepted: 0,
            mode: PrimalSolverMode::Newton,
            fell_back_to_cg: false,
            warmstart_accepted: false,
            qacc_smooth_skipped: false,
            hessian: None,
            dense_hessian_pool: None,
        }
    }
}

impl SolverState {
    fn park_hessian(&mut self) {
        if let Some(HessianState::Dense(d)) = self.hessian.take() {
            self.dense_hessian_pool = Some(d);
        }
    }
}

fn eval_elliptic_line_group(
    g: &ContactGroup,
    q: &EllipticLineQuad,
    jaref: &[f64],
    jv: &[f64],
    alpha: f64,
) -> (f64, f64, f64) {
    let st = g.row_start;
    let m = g.dim.friction_dim();
    let n_val = q.u0 + alpha * q.v0;
    let mut vs = [0.0_f64; 5];
    let mut ws = [0.0_f64; 5];
    let mut tsqr_delta = 0.0_f64;
    for j in 0..m {
        let fj = g.friction[j];
        let uj = jaref[st + j + 1] * fj;
        let vj = jv[st + j + 1] * fj;
        let wj = uj + alpha * vj;
        vs[j] = vj;
        ws[j] = wj;
        tsqr_delta += alpha * vj * (uj + wj);
    }
    let (t_val, what) = scaled_tangent_unit(&ws[..m]);
    let c = elliptic_cost_dif(q, alpha, g.mu, n_val, t_val, tsqr_delta);
    match classify_elliptic_zone(g.mu, n_val, t_val) {
        EllipticZone::Top => (c, 0.0, 0.0),
        EllipticZone::Bottom => (c, 2.0 * alpha * q.q2 + q.q1, 2.0 * q.q2),
        EllipticZone::Middle => {
            let mut det = 0.0_f64;
            for j in 0..m {
                for k in (j + 1)..m {
                    let djk = what[j] * vs[k] - what[k] * vs[j];
                    det += djk * djk;
                }
            }
            let mut t1 = 0.0_f64;
            for j in 0..m {
                t1 += what[j] * vs[j];
            }
            let dnmt = q.v0 - g.mu * t1;
            let d0 = q.dm * (n_val - g.mu * t_val) * dnmt;
            let d1 = q.dm * (dnmt * dnmt + g.mu * (g.mu - n_val / t_val) * det);
            (c, d0, d1)
        }
    }
}

fn eval_primal_line(
    enc: &EncodedSystem,
    jaref: &[f64],
    jv: &[f64],
    qg1: f64,
    qg2: f64,
    quads: &[EllipticLineQuad],
    alpha: f64,
) -> (f64, f64, f64) {
    let mut cost = alpha * alpha * qg2 + alpha * qg1;
    let mut d0 = 2.0 * alpha * qg2 + qg1;
    let mut d1 = 2.0 * qg2;

    // Huber frictionloss rows [ne, ne + nf)
    for k in 0..enc.nf {
        let r = enc.ne + k;
        let start = jaref[r];
        let dir = jv[r];
        let x = start + alpha * dir;
        let lim = enc.floss[k];
        let dr = enc.d_vec[r];
        let rf = enc.r_vec[r] * lim;
        cost += huber_cost_dif(start, x, lim, rf, dr);
        if -rf < x && x < rf {
            d0 += dr * x * dir;
            d1 += dr * dir * dir;
        } else if x <= -rf {
            d0 -= lim * dir;
        } else {
            d0 += lim * dir;
        }
    }

    // Contact groups
    for (g_idx, g) in enc.groups.iter().enumerate() {
        let st = g.row_start;
        match g.kind {
            ContactGroupKind::Unilateral | ContactGroupKind::Pyramidal => {
                for k in 0..g.row_count {
                    let r = st + k;
                    let start = jaref[r];
                    let jvr = jv[r];
                    let dr = enc.d_vec[r];
                    let step = alpha * jvr;
                    let x = start + step;
                    if x < 0.0 {
                        let djv = dr * jvr;
                        d0 += x * djv;
                        d1 += jvr * djv;
                        cost += if start < 0.0 {
                            0.5 * dr * step * (start + x)
                        } else {
                            0.5 * dr * x * x
                        };
                    } else if start < 0.0 {
                        cost -= 0.5 * dr * start * start;
                    }
                }
            }
            ContactGroupKind::Elliptic => {
                let (ec, ed0, ed1) = eval_elliptic_line_group(g, &quads[g_idx], jaref, jv, alpha);
                cost += ec;
                d0 += ed0;
                d1 += ed1;
            }
        }
    }

    (cost, d0, d1)
}

fn prepare_quads_and_search(
    enc: &EncodedSystem,
    ss: &mut SolverState,
    ls_tol: f64,
    ls_max: usize,
) -> (f64, f64, f64) {
    let snorm = scaled_norm(&ss.search);
    if snorm < MIN_VAL {
        return (0.0, 0.0, snorm);
    }
    let gtol = ls_tol * snorm / enc.scale;
    let slope_scale = enc.scale / snorm;
    enc.mul_m(&ss.search, &mut ss.mv);
    enc.mul_j(&ss.search, &mut ss.jv);

    // Fold Gauss + equality rows into scalar quadGauss[1..=2].
    let mut qg1 = dot(&ss.search, &ss.ma) - dot(&enc.qfrc_smooth, &ss.search);
    let mut qg2 = 0.5 * dot(&ss.search, &ss.mv);
    for r in 0..enc.ne {
        let jvr = ss.jv[r];
        let dr = enc.d_vec[r];
        qg1 += jvr * (dr * ss.jaref[r]);
        qg2 += 0.5 * (jvr * dr * jvr);
    }

    // Prepare elliptic contact line quadratics.
    for (g_idx, g) in enc.groups.iter().enumerate() {
        if matches!(g.kind, ContactGroupKind::Elliptic) {
            let st = g.row_start;
            let d = g.dim.dim();
            let mut q0 = 0.0_f64;
            let mut q1 = 0.0_f64;
            let mut q2 = 0.0_f64;
            for k in 0..d {
                let jk = ss.jaref[st + k];
                let vk = ss.jv[st + k];
                let dk = enc.d_vec[st + k];
                let djk = dk * jk;
                q0 += jk * djk;
                q1 += vk * djk;
                q2 += vk * dk * vk;
            }
            let mut u0_vec = [0.0_f64; 5];
            let m = g.dim.friction_dim();
            for j in 0..m {
                u0_vec[j] = ss.jaref[st + j + 1] * g.friction[j];
            }
            let mu2 = g.mu * g.mu;
            ss.quads[g_idx] = EllipticLineQuad {
                q0: 0.5 * q0,
                q1,
                q2: 0.5 * q2,
                u0: ss.jaref[st] * g.mu,
                v0: ss.jv[st] * g.mu,
                t0: scaled_norm(&u0_vec[..m]),
                dm: enc.d_vec[st] / (mu2 * (1.0 + mu2)),
            };
        }
    }

    let jaref_ref = &ss.jaref;
    let jv_ref = &ss.jv;
    let quads_ref = &ss.quads;
    let out = linesearch_1d(gtol, slope_scale, ls_max, |alpha| {
        eval_primal_line(enc, jaref_ref, jv_ref, qg1, qg2, quads_ref, alpha)
    });
    ss.ls_evals += out.evaluations;
    (out.alpha, out.improvement, snorm)
}

/// Compute next `primalnoslip` proximal reference shifts (`new_shift`), returning
/// `(prox_improvement, max_dshift)` (MuJoCo `primalProxShift`, `engine_solver.c:5590-5656`).
fn primal_prox_shift(
    enc: &EncodedSystem,
    state: &[ConstraintState],
    force: &[f64],
    prox_shift: &[f64],
    new_shift: &mut [f64],
) -> (f64, f64) {
    new_shift.fill(0.0);
    let mut imp = 0.0_f64;
    let mut max_ds = 0.0_f64;

    // Frictionloss rows: shift by +R * f; measure progress on sticking (Quadratic) rows.
    for k in 0..enc.nf {
        let r = enc.ne + k;
        new_shift[r] = enc.r_vec[r] * force[r];
        if state[r] == ConstraintState::Quadratic {
            let ds = new_shift[r] - prox_shift[r];
            if ds != 0.0 {
                max_ds = max_ds.max(ds.abs());
                imp += enc.d_vec[r] * ds * ds;
            }
        }
    }

    // Contact rows: retain soft normal compliance R_N > 0, eliminate tangential R_F -> 0.
    for g in &enc.groups {
        let st = g.row_start;
        match g.kind {
            ContactGroupKind::Unilateral => {}
            ContactGroupKind::Elliptic => {
                let active = matches!(
                    state[st],
                    ConstraintState::Quadratic | ConstraintState::Cone
                );
                for j in 1..g.dim.dim() {
                    let r = st + j;
                    new_shift[r] = enc.r_vec[r] * force[r];
                    if active {
                        let ds = new_shift[r] - prox_shift[r];
                        if ds != 0.0 {
                            max_ds = max_ds.max(ds.abs());
                            imp += enc.d_vec[r] * ds * ds;
                        }
                    }
                }
            }
            ContactGroupKind::Pyramidal => {
                // Antisymmetric tangential projection preserves symmetric normal compliance.
                for k in 0..g.dim.friction_dim() {
                    let r = st + 2 * k;
                    let diff = 0.5 * enc.r_vec[r] * (force[r] - force[r + 1]);
                    new_shift[r] = diff;
                    new_shift[r + 1] = -diff;
                    if state[r] == ConstraintState::Quadratic
                        || state[r + 1] == ConstraintState::Quadratic
                    {
                        for j in 0..2 {
                            let ds = new_shift[r + j] - prox_shift[r + j];
                            if ds != 0.0 {
                                max_ds = max_ds.max(ds.abs());
                                imp += enc.d_vec[r + j] * ds * ds;
                            }
                        }
                    }
                }
            }
        }
    }

    (0.5 * enc.scale * imp, max_ds)
}

/// Compute the next non-associated De Saxcé normal shifts (`new_shift[st] = -s_t`)
/// for elliptic contact groups using per-contact safeguarded Aitken/secant
/// acceleration, returning `(na_improvement, max_na_err, max_ds)`.
///
/// On a sliding (`Cone`) elliptic contact, the associated elliptic cone satisfies
/// `jar_s[0] + R_0 f_n == ||f_j (jar_s[j+1] + R_{j+1} f_{j+1})||_2 = s_t` identically
/// for all `impratio > 0`, `condim in {3, 4, 6}`, anisotropic 5-tuples, and
/// `adhesion >= 0`. Setting `prox_shift[st] = -s_t` enforces exact soft-normal
/// Signorini complementarity (`jar_unshifted[0] + R_0 f_n == 0` when active,
/// `jar_unshifted[0] >= 0` when separated) with zero sliding normal dilation.
#[allow(clippy::too_many_arguments)]
fn non_associated_normal_shift(
    enc: &EncodedSystem,
    jaref: &[f64],
    force: &[f64],
    prox_shift: &[f64],
    prev_x: &mut [f64],
    prev_g: &mut [f64],
    has_prev: &mut [bool],
    new_shift: &mut [f64],
) -> (f64, f64, f64) {
    let mut imp = 0.0_f64;
    let mut max_df_n = 0.0_f64;
    let mut max_ds = 0.0_f64;

    for (gi, g) in enc.groups.iter().enumerate() {
        if !matches!(g.kind, ContactGroupKind::Elliptic) {
            continue;
        }
        let st = g.row_start;
        let m = g.dim.friction_dim();
        let fn_val = force[st];
        let jar_n_phys = jaref[st] + prox_shift[st];
        let cur_x = -prox_shift[st];

        // Already cleanly separated in Top zone with nonnegative unshifted normal residual.
        if fn_val <= 0.0 && jar_n_phys >= 0.0 {
            new_shift[st] = prox_shift[st];
            prev_x[gi] = cur_x;
            prev_g[gi] = cur_x;
            has_prev[gi] = false;
            continue;
        }

        let mut u_eff = [0.0_f64; 5];
        for j in 0..m {
            let r = st + 1 + j;
            u_eff[j] = g.friction[j] * (jaref[r] + enc.r_vec[r] * force[r]);
        }
        let g_val = scaled_norm(&u_eff[..m]);

        let na_err = if fn_val > 0.0 {
            (jar_n_phys + enc.r_vec[st] * fn_val).abs()
        } else {
            (-jar_n_phys).max(0.0)
        };
        let df_n = enc.d_vec[st] * na_err;
        if df_n > max_df_n {
            max_df_n = df_n;
        }
        imp += df_n * na_err;

        // Do not extrapolate across Top/Middle or Cone/Quadratic kinks.
        let next_x = if fn_val <= 0.0 || g_val == 0.0 {
            has_prev[gi] = false;
            prev_x[gi] = cur_x;
            prev_g[gi] = g_val;
            g_val
        } else if has_prev[gi] {
            let dx = cur_x - prev_x[gi];
            let dg = g_val - prev_g[gi];
            let accel = if dx.abs() > 1.0e-15 {
                let rho = dg / dx;
                if rho.is_finite() && rho > -2.0 && rho < 0.96 {
                    let raw = cur_x + (g_val - cur_x) / (1.0 - rho);
                    let bound = 12.0 * (g_val - cur_x).abs();
                    let step = (raw - cur_x).clamp(-bound, bound);
                    (cur_x + step).max(0.0)
                } else {
                    g_val
                }
            } else {
                g_val
            };
            prev_x[gi] = cur_x;
            prev_g[gi] = g_val;
            accel
        } else {
            prev_x[gi] = cur_x;
            prev_g[gi] = g_val;
            has_prev[gi] = true;
            g_val
        };

        new_shift[st] = -next_x;
        let ds = new_shift[st] - prox_shift[st];
        if ds.abs() > max_ds {
            max_ds = ds.abs();
        }
    }

    (0.5 * enc.scale * imp, enc.scale * max_df_n, max_ds)
}

/// Pre-shift linearized Newton predictor (`primalProxPredict`, `engine_solver.c:5685-5726`):
/// when rows flip out of `Quadratic` after a proximal shift, solves with the pre-shift
/// Cholesky factor against restored linearized quadratic forces and accepts iff strict descent.
fn primal_prox_predict(enc: &EncodedSystem, ss: &mut SolverState) -> bool {
    let Some(hess) = ss.hessian.as_mut() else {
        return false;
    };
    let mut n_flip_out = 0_usize;
    for r in 0..enc.nefc {
        if ss.old_state[r] == ConstraintState::Quadratic
            && ss.state[r] != ConstraintState::Quadratic
        {
            ss.jv[r] = -enc.d_vec[r] * ss.jaref[r] - ss.force[r];
            n_flip_out += 1;
        } else {
            ss.jv[r] = 0.0;
        }
    }
    if n_flip_out == 0 {
        return false;
    }
    enc.mul_jt(&ss.jv, &mut ss.mv);
    for i in 0..enc.nv {
        ss.grad[i] -= ss.mv[i];
    }
    hess.solve(&ss.grad, &mut ss.mgrad);
    for i in 0..enc.nv {
        ss.grad[i] += ss.mv[i];
        ss.search[i] = -ss.mgrad[i];
    }
    dot(&ss.search, &ss.grad) < 0.0
}

fn switch_to_cg(enc: &EncodedSystem, ss: &mut SolverState) {
    ss.mode = PrimalSolverMode::ConjugateGradient;
    ss.fell_back_to_cg = true;
    ss.park_hessian();
    enc.solve_metric_precond(&ss.grad, &mut ss.mgrad);
    for i in 0..enc.nv {
        ss.search[i] = -ss.mgrad[i];
    }
}

fn update_mgrad_and_check_done(enc: &EncodedSystem, ss: &mut SolverState, tol: f64) -> bool {
    let grad_scaled = enc.scale * scaled_norm(&ss.grad);
    let flg_grad = grad_scaled < tol;
    if ss.mode == PrimalSolverMode::Newton
        && let Some(hess) = ss.hessian.as_mut()
    {
        hess.solve(&ss.grad, &mut ss.mgrad);
        let dec = (0.5 * enc.scale * dot(&ss.grad, &ss.mgrad)).max(0.0);
        return flg_grad && dec < tol;
    }
    enc.solve_metric_precond(&ss.grad, &mut ss.mgrad);
    let gap = (0.5 * enc.scale * dot(&ss.grad, &ss.mgrad)).max(0.0);
    gap < tol && (!enc.has_metric_addition || flg_grad)
}

fn ensure_newton_ready(
    enc: &EncodedSystem,
    ss: &mut SolverState,
    cfg: PrimalSolverConfig,
    tol: f64,
) -> bool {
    if ss.mode == PrimalSolverMode::Newton && ss.hessian.is_none() {
        let built = match cfg.backend {
            HessianBackend::Dense => {
                if let Some(mut d) = ss.dense_hessian_pool.take() {
                    if d.reinit(enc, &ss.state, &ss.jaref, ss.ncone, cfg).is_some() {
                        Some(HessianState::Dense(d))
                    } else {
                        ss.dense_hessian_pool = Some(d);
                        None
                    }
                } else {
                    DenseHessian::new(enc, &ss.state, &ss.jaref, ss.ncone, cfg)
                        .map(HessianState::Dense)
                }
            }
            HessianBackend::Sparse => {
                HessianState::new(enc, &ss.state, &ss.jaref, ss.ncone, cfg)
            }
        };
        if let Some(h) = built {
            ss.hessian = Some(h);
        } else {
            switch_to_cg(enc, ss);
        }
    }
    update_mgrad_and_check_done(enc, ss, tol)
}

fn sync_hessian_and_mgrad(enc: &EncodedSystem, ss: &mut SolverState, eq_thresh: f64) {
    let ok = ss
        .hessian
        .as_mut()
        .and_then(|h| {
            h.incremental_update(
                enc,
                &ss.old_state,
                &ss.state,
                &ss.jaref,
                ss.ncone,
                eq_thresh,
            )
        })
        .is_some();
    if ok {
        if let Some(h) = ss.hessian.as_mut() {
            h.solve(&ss.grad, &mut ss.mgrad);
        }
        if dot(&ss.mgrad, &ss.grad) <= 0.0 && scaled_norm(&ss.grad) > MIN_VAL {
            switch_to_cg(enc, ss);
        }
    } else {
        switch_to_cg(enc, ss);
    }
}

fn solve_inner_pass(
    enc: &EncodedSystem,
    ss: &mut SolverState,
    cfg: PrimalSolverConfig,
    inner_tol: f64,
    flg_done: &mut bool,
    used_pred: &mut bool,
) -> usize {
    let mut inner_iter = 0_usize;
    let nv = enc.nv;
    let nefc = enc.nefc;

    while !*flg_done && ss.total_iter < cfg.max_iterations {
        let (alpha, ls_imp, snorm) =
            prepare_quads_and_search(enc, ss, inner_tol * cfg.ls_tolerance, cfg.ls_iterations);
        if alpha == 0.0 {
            if *used_pred {
                *used_pred = false;
                sync_hessian_and_mgrad(enc, ss, cfg.diagonal_equilibration_threshold);
                for i in 0..nv {
                    ss.search[i] = -ss.mgrad[i];
                }
                continue;
            }
            break;
        }

        for i in 0..nv {
            ss.qacc[i] += alpha * ss.search[i];
            ss.ma[i] += alpha * ss.mv[i];
        }
        for r in 0..nefc {
            ss.jaref[r] += alpha * ss.jv[r];
        }

        let was_cg = ss.mode == PrimalSolverMode::ConjugateGradient;
        if was_cg {
            core::mem::swap(&mut ss.grad_old, &mut ss.grad);
            core::mem::swap(&mut ss.mgrad_old, &mut ss.mgrad);
        }
        let was_pred = *used_pred;
        if !was_pred {
            ss.old_state.copy_from_slice(&ss.state);
        }
        *used_pred = false;

        ss.ncone = enc.update_constraints(&ss.jaref, &mut ss.state, &mut ss.force);
        enc.update_grad(&ss.ma, &ss.force, &mut ss.grad);

        if ss.mode == PrimalSolverMode::Newton {
            sync_hessian_and_mgrad(enc, ss, cfg.diagonal_equilibration_threshold);
        } else {
            enc.solve_metric_precond(&ss.grad, &mut ss.mgrad);
        }

        let improvement = enc.scale * ls_imp;
        let grad_norm = scaled_norm(&ss.grad);
        let gradient = enc.scale * grad_norm;
        let decrement = if ss.mode == PrimalSolverMode::Newton {
            (0.5 * enc.scale * dot(&ss.grad, &ss.mgrad)).max(0.0)
        } else {
            0.0
        };

        inner_iter += 1;
        ss.total_iter += 1;

        if (!was_pred && improvement > 0.0 && improvement < inner_tol)
            || gradient < inner_tol
            || (ss.mode == PrimalSolverMode::Newton && decrement < inner_tol)
        {
            break;
        }

        if was_cg && ss.mode == PrimalSolverMode::ConjugateGradient {
            let beta = hager_zhang_beta(
                &ss.grad,
                &ss.grad_old,
                &ss.mgrad,
                &ss.mgrad_old,
                &ss.search,
                snorm,
                grad_norm,
            );
            for i in 0..nv {
                ss.search[i] = -ss.mgrad[i] + beta * ss.search[i];
            }
        } else {
            for i in 0..nv {
                ss.search[i] = -ss.mgrad[i];
            }
        }
    }

    inner_iter
}

fn assemble_physical_contacts_into(
    enc: &EncodedSystem,
    force: &[f64],
    state: &[ConstraintState],
    contact_forces: &mut Vec<[f64; 6]>,
    contact_states: &mut Vec<ConstraintState>,
) -> (f64, f64) {
    contact_forces.clear();
    contact_states.clear();
    let mut max_viol = 0.0_f64;
    let mut total_adhesion_pull = 0.0_f64;

    for g in &enc.groups {
        let st = g.row_start;
        let mut pf = [0.0_f64; 6];
        let rep_state = match g.kind {
            ContactGroupKind::Unilateral => {
                pf[0] = force[st];
                state[st]
            }
            ContactGroupKind::Elliptic => {
                let d = g.dim.dim();
                pf[..d].copy_from_slice(&force[st..(st + d)]);
                state[st]
            }
            ContactGroupKind::Pyramidal => {
                let mut fn_sum = 0.0_f64;
                let mut any_active = false;
                let mut all_active = true;
                for k in 0..g.dim.friction_dim() {
                    let r = st + 2 * k;
                    let fp = force[r];
                    let fm = force[r + 1];
                    fn_sum += fp + fm;
                    pf[k + 1] = g.friction[k] * (fp - fm);
                    let act_p = state[r] == ConstraintState::Quadratic;
                    let act_m = state[r + 1] == ConstraintState::Quadratic;
                    any_active = any_active || act_p || act_m;
                    all_active = all_active && act_p && act_m;
                }
                pf[0] = fn_sum;
                if !any_active {
                    ConstraintState::Satisfied
                } else if all_active {
                    ConstraintState::Quadratic
                } else {
                    ConstraintState::Cone
                }
            }
        };
        // Check cone violation on shifted force f_hat = (f_n + adhesion, f_T) which
        // enforces both f_n >= -adhesion and ||f_T / mu||_2 <= f_n + adhesion.
        let viol = contact_cone_violation(g.dim, g.friction, &pf);
        if viol > max_viol {
            max_viol = viol;
        }
        if g.adhesion > 0.0 {
            pf[0] -= g.adhesion;
            if pf[0] < 0.0 {
                total_adhesion_pull += -pf[0];
            }
        }
        contact_forces.push(pf);
        contact_states.push(rep_state);
    }

    (max_viol, total_adhesion_pull)
}

fn assemble_physical_contacts(
    enc: &EncodedSystem,
    force: &[f64],
    state: &[ConstraintState],
) -> (Vec<[f64; 6]>, Vec<ConstraintState>, f64, f64) {
    let mut contact_forces = Vec::with_capacity(enc.groups.len());
    let mut contact_states = Vec::with_capacity(enc.groups.len());
    let (max_viol, total_adhesion_pull) =
        assemble_physical_contacts_into(enc, force, state, &mut contact_forces, &mut contact_states);
    (contact_forces, contact_states, max_viol, total_adhesion_pull)
}

// ---------------------------------------------------------------------------
// Reusable zero-alloc solver workspace & public entry points
// ---------------------------------------------------------------------------

/// Caller-owned reusable scratch workspace for [`solve_primal_proximal_into`].
///
/// Retains all flat CSR Jacobian storage, effective metric factors, solver iterate
/// buffers, proximal shift vectors, and dense incremental Cholesky scratch across
/// simulation steps so steady-state dense Newton / CG / `primalnoslip` solves
/// perform **zero** heap allocations.
#[derive(Debug, Default)]
pub struct PrimalProximalWorkspace {
    enc: EncodedSystem,
    m_diag: Vec<f64>,
    facet_buf: Vec<f64>,
    ss: SolverState,
    q_smooth_tmp: Vec<f64>,
    ma_warm_tmp: Vec<f64>,
    jaref_warm_tmp: Vec<f64>,
    prox_shift: Vec<f64>,
    prox_new: Vec<f64>,
    na_prev_x: Vec<f64>,
    na_prev_g: Vec<f64>,
    na_has_prev: Vec<bool>,
}

impl PrimalProximalWorkspace {
    /// Construct an empty reusable workspace (grows lazily on first solve and retains
    /// capacity across subsequent steps).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-size the primary flat buffers for `nv` DoFs and `nefc` constraint rows.
    #[must_use]
    pub fn with_capacity(nv: usize, nefc: usize) -> Self {
        let nn = nv.saturating_mul(nv);
        let mut ws = Self::default();
        ws.enc.m_tilde.reserve(nn);
        ws.enc.m_chol.reserve(nn);
        ws.enc.qfrc_smooth.reserve(nv);
        ws.enc.qfrc_adhesion.reserve(nv);
        ws.enc.j_dense.reserve(nefc.saturating_mul(nv));
        ws.enc.row_ptr.reserve(nefc.saturating_add(1));
        ws.enc.aref.reserve(nefc);
        ws.enc.r_vec.reserve(nefc);
        ws.enc.d_vec.reserve(nefc);
        ws.m_diag.reserve(nv);
        ws.facet_buf.reserve(nv);
        ws.ss.qacc.reserve(nv);
        ws.ss.ma.reserve(nv);
        ws.ss.mv.reserve(nv);
        ws.ss.jaref.reserve(nefc);
        ws.ss.jv.reserve(nefc);
        ws.ss.force.reserve(nefc);
        ws.ss.state.reserve(nefc);
        ws.ss.old_state.reserve(nefc);
        ws.ss.grad.reserve(nv);
        ws.ss.grad_old.reserve(nv);
        ws.ss.mgrad.reserve(nv);
        ws.ss.mgrad_old.reserve(nv);
        ws.ss.search.reserve(nv);
        ws.q_smooth_tmp.reserve(nv);
        ws.ma_warm_tmp.reserve(nv);
        ws.jaref_warm_tmp.reserve(nefc);
        ws.prox_shift.reserve(nefc);
        ws.prox_new.reserve(nefc);
        ws
    }

    /// Approximate total heap capacity currently retained across all workspace buffers
    /// (diagnostic / zero-allocation test probe).
    #[must_use]
    pub fn retained_capacity_bytes(&self) -> usize {
        use core::mem::size_of;
        let f64_elems = self.enc.m_tilde.capacity()
            + self.enc.m_chol.capacity()
            + self.enc.qfrc_smooth.capacity()
            + self.enc.qfrc_adhesion.capacity()
            + self.enc.j_dense.capacity()
            + self.enc.row_vals_flat.capacity()
            + self.enc.aref.capacity()
            + self.enc.r_vec.capacity()
            + self.enc.d_vec.capacity()
            + self.enc.floss.capacity()
            + self.m_diag.capacity()
            + self.facet_buf.capacity()
            + self.ss.qacc.capacity()
            + self.ss.ma.capacity()
            + self.ss.mv.capacity()
            + self.ss.jaref.capacity()
            + self.ss.jv.capacity()
            + self.ss.force.capacity()
            + self.ss.grad.capacity()
            + self.ss.grad_old.capacity()
            + self.ss.mgrad.capacity()
            + self.ss.mgrad_old.capacity()
            + self.ss.search.capacity()
            + self.q_smooth_tmp.capacity()
            + self.ma_warm_tmp.capacity()
            + self.jaref_warm_tmp.capacity()
            + self.prox_shift.capacity()
            + self.prox_new.capacity()
            + self.na_prev_x.capacity()
            + self.na_prev_g.capacity()
            + self.ss.dense_hessian_pool.as_ref().map_or(0, |d| {
                d.h_init.capacity()
                    + d.h_work.capacity()
                    + d.clean_h.capacity()
                    + d.upd_vecs.capacity()
                    + d.l_cone.capacity()
                    + d.h_cone.capacity()
                    + d.scaled_diag.capacity()
                    + d.cone_row_buf.capacity()
            });
        let usize_elems = self.enc.row_ptr.capacity()
            + self.enc.row_cols_flat.capacity()
            + self.enc.group_clique_cols.capacity();
        let state_elems = self.ss.state.capacity() + self.ss.old_state.capacity();
        f64_elems * size_of::<f64>()
            + usize_elems * size_of::<usize>()
            + state_elems * size_of::<ConstraintState>()
            + self.enc.groups.capacity() * size_of::<ContactGroup>()
            + self.ss.quads.capacity() * size_of::<EllipticLineQuad>()
    }
}

fn unconstrained_solution_into(
    enc: &EncodedSystem,
    cfg: PrimalSolverConfig,
    out: &mut PrimalSolution,
) {
    out.qacc.clear();
    out.qacc.resize(enc.nv, 0.0_f64);
    enc.solve_metric_precond(&enc.qfrc_smooth, &mut out.qacc);
    out.qfrc_constraint.clear();
    out.qfrc_constraint.resize(enc.nv, 0.0_f64);
    out.efc_force.clear();
    out.efc_jar_unshifted.clear();
    out.efc_prox_shift.clear();
    out.efc_state.clear();
    out.contact_forces.clear();
    out.contact_states.clear();
    out.receipt = PrimalProximalReceipt {
        authority: NumericalKind::Estimate,
        color_rank: ColorRank::Estimated,
        model_form: PRIMAL_PROXIMAL_MODEL_FORM,
        solver_mode: cfg.mode,
        backend: cfg.backend,
        inner_iterations: 0,
        outer_iterations: 0,
        linesearch_evaluations: 0,
        rank1_updates: 0,
        refactorizations: 0,
        predictor_steps_accepted: 0,
        final_gradient_norm: 0.0,
        final_scaled_gradient: 0.0,
        final_newton_decrement: 0.0,
        final_prox_improvement: 0.0,
        final_max_shift_delta: 0.0,
        max_cone_violation: 0.0,
        total_adhesion_pull: 0.0,
        inertia_scale: enc.scale,
        fell_back_to_cg: false,
        cone_fold_used: false,
        warmstart_accepted: false,
        qacc_smooth_skipped: false,
        sparse_nnz_l: 0,
        sparse_nat_nnz_l: 0,
        sparse_reordered: false,
        converged: true,
    };
}

fn unconstrained_solution(enc: &EncodedSystem, cfg: PrimalSolverConfig) -> PrimalSolution {
    let mut sol = PrimalSolution::default();
    unconstrained_solution_into(enc, cfg, &mut sol);
    sol
}

fn init_solver_state_into(
    enc: &EncodedSystem,
    initial_qacc: Option<&[f64]>,
    cfg: PrimalSolverConfig,
    ss: &mut SolverState,
    q_smooth_tmp: &mut Vec<f64>,
    ma_warm_tmp: &mut Vec<f64>,
    jaref_warm_tmp: &mut Vec<f64>,
) -> bool {
    let nv = enc.nv;
    let nefc = enc.nefc;

    ss.park_hessian();
    ss.qacc.clear();
    ss.qacc.resize(nv, 0.0_f64);
    ss.ma.clear();
    ss.ma.resize(nv, 0.0_f64);
    ss.mv.clear();
    ss.mv.resize(nv, 0.0_f64);
    ss.jaref.clear();
    ss.jaref.resize(nefc, 0.0_f64);
    ss.jv.clear();
    ss.jv.resize(nefc, 0.0_f64);
    ss.force.clear();
    ss.force.resize(nefc, 0.0_f64);
    ss.state.clear();
    ss.state.resize(nefc, ConstraintState::Satisfied);
    ss.old_state.clear();
    ss.old_state.resize(nefc, ConstraintState::Satisfied);
    ss.grad.clear();
    ss.grad.resize(nv, 0.0_f64);
    ss.grad_old.clear();
    ss.grad_old.resize(nv, 0.0_f64);
    ss.mgrad.clear();
    ss.mgrad.resize(nv, 0.0_f64);
    ss.mgrad_old.clear();
    ss.mgrad_old.resize(nv, 0.0_f64);
    ss.search.clear();
    ss.search.resize(nv, 0.0_f64);
    let zero_quad = EllipticLineQuad {
        q0: 0.0,
        q1: 0.0,
        q2: 0.0,
        u0: 0.0,
        v0: 0.0,
        t0: 0.0,
        dm: 0.0,
    };
    ss.quads.clear();
    ss.quads.resize(enc.groups.len(), zero_quad);

    // H3 (MuJoCo `mj_effSkipQaccSmooth`): when opted in on a constrained problem with a
    // caller-supplied warmstart and positive iteration budget, start directly from `q0`
    // without spending an unconstrained `Mtilde^{-1} qfrc_smooth` solve.
    let (warmstart_accepted, qacc_smooth_skipped) = if cfg.skip_qacc_smooth
        && nefc > 0
        && cfg.max_iterations > 0
        && let Some(q0) = initial_qacc
    {
        ss.qacc.copy_from_slice(q0);
        enc.mul_m(q0, &mut ss.ma);
        enc.mul_j(q0, &mut ss.jaref);
        for (j, &a) in ss.jaref.iter_mut().zip(enc.aref.iter()) {
            *j -= a;
        }
        (true, true)
    } else {
        q_smooth_tmp.clear();
        q_smooth_tmp.resize(nv, 0.0_f64);
        enc.solve_metric_precond(&enc.qfrc_smooth, q_smooth_tmp);
        enc.mul_j(q_smooth_tmp, &mut ss.jaref);
        for (j, &a) in ss.jaref.iter_mut().zip(enc.aref.iter()) {
            *j -= a;
        }

        // MuJoCo cost-comparison warmstart guard (`mj_fwdConstraint` / `mj_solPrimal`):
        // adopt `initial_qacc` iff its total primal objective strictly beats unconstrained
        // `q_smooth`; otherwise fall back bit-identically to `q_smooth`.
        if let Some(q0) = initial_qacc {
            let cost_smooth = enc.constraint_cost(&ss.jaref);
            ma_warm_tmp.clear();
            ma_warm_tmp.resize(nv, 0.0_f64);
            jaref_warm_tmp.clear();
            jaref_warm_tmp.resize(nefc, 0.0_f64);
            enc.mul_m(q0, ma_warm_tmp);
            enc.mul_j(q0, jaref_warm_tmp);
            for (j, &a) in jaref_warm_tmp.iter_mut().zip(enc.aref.iter()) {
                *j -= a;
            }
            let mut gauss_warm = 0.0_f64;
            for i in 0..nv {
                gauss_warm += (q0[i] - q_smooth_tmp[i]) * (ma_warm_tmp[i] - enc.qfrc_smooth[i]);
            }
            let cost_warm = 0.5 * gauss_warm.max(0.0) + enc.constraint_cost(jaref_warm_tmp);
            if cost_warm.is_finite() && cost_warm < cost_smooth {
                ss.qacc.copy_from_slice(q0);
                ss.ma.copy_from_slice(ma_warm_tmp);
                ss.jaref.copy_from_slice(jaref_warm_tmp);
                (true, false)
            } else {
                ss.qacc.copy_from_slice(q_smooth_tmp);
                enc.mul_m(&ss.qacc, &mut ss.ma);
                (false, false)
            }
        } else {
            ss.qacc.copy_from_slice(q_smooth_tmp);
            enc.mul_m(&ss.qacc, &mut ss.ma);
            (false, false)
        }
    };

    ss.ncone = enc.update_constraints(&ss.jaref, &mut ss.state, &mut ss.force);
    ss.old_state.copy_from_slice(&ss.state);
    enc.update_grad(&ss.ma, &ss.force, &mut ss.grad);
    enc.solve_metric_precond(&ss.grad, &mut ss.mgrad);

    ss.total_iter = 0;
    ss.outer_iter = 0;
    ss.ls_evals = 0;
    ss.pred_accepted = 0;
    ss.mode = cfg.mode;
    ss.fell_back_to_cg = false;
    ss.warmstart_accepted = warmstart_accepted;
    ss.qacc_smooth_skipped = qacc_smooth_skipped;

    let flg_gap = (0.5 * enc.scale * dot(&ss.grad, &ss.mgrad)).max(0.0) < cfg.tolerance;
    let flg_grad = enc.scale * scaled_norm(&ss.grad) < cfg.tolerance;
    let mut flg_done =
        flg_gap && (!(ss.mode == PrimalSolverMode::Newton || enc.has_metric_addition) || flg_grad);
    if !flg_done && ss.mode == PrimalSolverMode::Newton {
        flg_done = ensure_newton_ready(enc, ss, cfg, cfg.tolerance);
    }
    if !flg_done {
        for i in 0..nv {
            ss.search[i] = -ss.mgrad[i];
        }
    }
    flg_done
}

fn prepare_shifted_step(
    enc: &EncodedSystem,
    ss: &mut SolverState,
    cfg: PrimalSolverConfig,
    prox_shift: &[f64],
    prox_new: &[f64],
    inner_tol: &mut f64,
) -> (bool, bool) {
    ss.old_state.copy_from_slice(&ss.state);
    for r in 0..enc.nefc {
        let ds = prox_new[r] - prox_shift[r];
        if ds != 0.0 {
            ss.jaref[r] -= ds;
        }
    }
    ss.ncone = enc.update_constraints(&ss.jaref, &mut ss.state, &mut ss.force);
    enc.update_grad(&ss.ma, &ss.force, &mut ss.grad);
    let grad_ok = enc.scale * scaled_norm(&ss.grad) < *inner_tol;
    if ss.mode == PrimalSolverMode::Newton
        && ss.hessian.is_some()
        && !grad_ok
        && primal_prox_predict(enc, ss)
    {
        ss.pred_accepted += 1;
        return (false, true);
    }
    let mut flg_done = if ss.mode == PrimalSolverMode::Newton {
        if ss.hessian.is_none() {
            ensure_newton_ready(enc, ss, cfg, *inner_tol)
        } else {
            sync_hessian_and_mgrad(enc, ss, cfg.diagonal_equilibration_threshold);
            update_mgrad_and_check_done(enc, ss, *inner_tol)
        }
    } else {
        update_mgrad_and_check_done(enc, ss, *inner_tol)
    };
    if flg_done && *inner_tol > cfg.tolerance {
        *inner_tol = cfg.tolerance;
        flg_done = ensure_newton_ready(enc, ss, cfg, *inner_tol);
    }
    if !flg_done {
        for i in 0..enc.nv {
            ss.search[i] = -ss.mgrad[i];
        }
    }
    (flg_done, false)
}

fn finalize_solution_into(
    enc: &EncodedSystem,
    ss: &mut SolverState,
    cfg: PrimalSolverConfig,
    prox_shift: &[f64],
    last_prox_imp: f64,
    last_max_ds: f64,
    outer_converged: bool,
    out: &mut PrimalSolution,
) {
    out.qacc.clear();
    out.qacc.extend_from_slice(&ss.qacc);
    out.qfrc_constraint.clear();
    out.qfrc_constraint.resize(enc.nv, 0.0_f64);
    enc.mul_jt(&ss.force, &mut out.qfrc_constraint);
    if enc.has_adhesion {
        for (dst, &adh) in out.qfrc_constraint.iter_mut().zip(enc.qfrc_adhesion.iter()) {
            *dst += adh;
        }
    }
    out.efc_force.clear();
    out.efc_force.extend_from_slice(&ss.force);
    out.efc_jar_unshifted.clear();
    out.efc_jar_unshifted.resize(enc.nefc, 0.0_f64);
    enc.mul_j(&ss.qacc, &mut out.efc_jar_unshifted);
    for (j, &a) in out.efc_jar_unshifted.iter_mut().zip(enc.aref.iter()) {
        *j -= a;
    }
    out.efc_prox_shift.clear();
    out.efc_prox_shift.extend_from_slice(prox_shift);
    out.efc_state.clear();
    out.efc_state.extend_from_slice(&ss.state);

    let (max_cone_violation, total_adhesion_pull) = assemble_physical_contacts_into(
        enc,
        &ss.force,
        &ss.state,
        &mut out.contact_forces,
        &mut out.contact_states,
    );
    let (
        rank1_updates,
        refactorizations,
        cone_fold_used,
        sparse_nnz_l,
        sparse_nat_nnz_l,
        sparse_reordered,
    ) = ss
        .hessian
        .as_ref()
        .map_or((0, 0, false, 0, 0, false), HessianState::stats);
    let final_gradient_norm = scaled_norm(&ss.grad);
    let final_scaled_gradient = enc.scale * final_gradient_norm;
    let final_gap = (0.5 * enc.scale * dot(&ss.grad, &ss.mgrad)).max(0.0);
    let final_newton_decrement = if ss.mode == PrimalSolverMode::Newton {
        final_gap
    } else {
        0.0
    };
    let inner_ok = final_scaled_gradient <= cfg.tolerance * 10.0 || final_gap <= cfg.tolerance;
    out.receipt = PrimalProximalReceipt {
        authority: NumericalKind::Estimate,
        color_rank: ColorRank::Estimated,
        model_form: PRIMAL_PROXIMAL_MODEL_FORM,
        solver_mode: ss.mode,
        backend: cfg.backend,
        inner_iterations: ss.total_iter,
        outer_iterations: ss.outer_iter,
        linesearch_evaluations: ss.ls_evals,
        rank1_updates,
        refactorizations,
        predictor_steps_accepted: ss.pred_accepted,
        final_gradient_norm,
        final_scaled_gradient,
        final_newton_decrement,
        final_prox_improvement: last_prox_imp,
        final_max_shift_delta: last_max_ds,
        max_cone_violation,
        total_adhesion_pull,
        inertia_scale: enc.scale,
        fell_back_to_cg: ss.fell_back_to_cg,
        cone_fold_used,
        warmstart_accepted: ss.warmstart_accepted,
        qacc_smooth_skipped: ss.qacc_smooth_skipped,
        sparse_nnz_l,
        sparse_nat_nnz_l,
        sparse_reordered,
        converged: inner_ok && outer_converged,
    };
    // Park dense Hessian buffers back into the reusable workspace pool.
    ss.park_hessian();
}

/// Zero-warm-allocation entry point for the unified soft-normal associated-cone primal
/// solver with optional `primalnoslip` proximal outer loop (`Estimate` authority).
///
/// Reuses every internal buffer in `ws` and output buffer in `out`, producing bit-identical
/// (`0 ULP`) results to [`solve_primal_proximal`].
pub fn solve_primal_proximal_into(
    problem: &PrimalProblem<'_>,
    cfg: PrimalSolverConfig,
    ws: &mut PrimalProximalWorkspace,
    out: &mut PrimalSolution,
) -> Result<(), PrimalProximalError> {
    validate_config(cfg)?;
    encode_system_into(problem, &mut ws.enc, &mut ws.m_diag, &mut ws.facet_buf)?;
    let enc = &ws.enc;
    if enc.nefc == 0 {
        unconstrained_solution_into(enc, cfg, out);
        return Ok(());
    }

    let ss = &mut ws.ss;
    let mut flg_done = init_solver_state_into(
        enc,
        problem.initial_qacc,
        cfg,
        ss,
        &mut ws.q_smooth_tmp,
        &mut ws.ma_warm_tmp,
        &mut ws.jaref_warm_tmp,
    );
    let prox_max = if cfg.enable_primal_noslip && cfg.noslip_iterations > 0 && enc.has_friction {
        cfg.noslip_iterations
    } else {
        0
    };
    let has_elliptic = enc
        .groups
        .iter()
        .any(|g| matches!(g.kind, ContactGroupKind::Elliptic));
    let na_max = if cfg.enable_non_associated_normal
        && cfg.non_associated_iterations > 0
        && has_elliptic
    {
        cfg.non_associated_iterations
    } else {
        0
    };
    let outer_max = prox_max.max(na_max);
    let na_tol = cfg.tolerance.max(1.0e-12);
    let na_force_tol = (cfg.tolerance * 10.0).max(1.0e-9);
    ws.prox_shift.clear();
    ws.prox_shift.resize(enc.nefc, 0.0_f64);
    ws.prox_new.clear();
    ws.prox_new.resize(enc.nefc, 0.0_f64);
    if na_max > 0 {
        let ng = enc.groups.len();
        ws.na_prev_x.clear();
        ws.na_prev_x.resize(ng, 0.0_f64);
        ws.na_prev_g.clear();
        ws.na_prev_g.resize(ng, 0.0_f64);
        ws.na_has_prev.clear();
        ws.na_has_prev.resize(ng, false);
    }
    let mut inner_tol = if prox_max > 0 && na_max == 0 {
        cfg.tolerance.max(1.0e-3)
    } else {
        cfg.tolerance
    };
    let mut shift_pending = false;
    let mut used_pred = false;
    let mut last_prox_imp = 0.0_f64;
    let mut last_max_ds = 0.0_f64;
    let mut outer_converged = outer_max == 0;
    let mut outer = 0_usize;

    loop {
        let inner_iter =
            solve_inner_pass(enc, ss, cfg, inner_tol, &mut flg_done, &mut used_pred);
        if shift_pending {
            if inner_iter == 0 && !flg_done {
                for r in 0..enc.nefc {
                    ss.jaref[r] += ws.prox_new[r] - ws.prox_shift[r];
                }
                ss.ncone = enc.update_constraints(&ss.jaref, &mut ss.state, &mut ss.force);
                enc.update_grad(&ss.ma, &ss.force, &mut ss.grad);
                break;
            }
            ws.prox_shift.copy_from_slice(&ws.prox_new);
            shift_pending = false;
        }
        if outer >= outer_max || ss.total_iter >= cfg.max_iterations {
            break;
        }

        let (noslip_imp, noslip_max_ds) = if prox_max > 0 {
            primal_prox_shift(
                enc,
                &ss.state,
                &ss.force,
                &ws.prox_shift,
                &mut ws.prox_new,
            )
        } else {
            ws.prox_new.fill(0.0);
            (0.0, 0.0)
        };
        let (na_imp, na_scaled_df, na_max_ds) = if na_max > 0 {
            non_associated_normal_shift(
                enc,
                &ss.jaref,
                &ss.force,
                &ws.prox_shift,
                &mut ws.na_prev_x,
                &mut ws.na_prev_g,
                &mut ws.na_has_prev,
                &mut ws.prox_new,
            )
        } else {
            (0.0, 0.0, 0.0)
        };

        let prox_imp = noslip_imp + na_imp;
        let max_ds = noslip_max_ds.max(na_max_ds);
        last_prox_imp = prox_imp;
        last_max_ds = max_ds;
        ss.outer_iter += 1;

        let noslip_done =
            prox_max == 0 || noslip_max_ds == 0.0 || noslip_imp < cfg.noslip_tolerance;
        let na_done = na_max == 0 || (na_imp < na_tol && na_scaled_df < na_force_tol);
        if max_ds == 0.0 || (noslip_done && na_done) {
            if inner_tol > cfg.tolerance {
                inner_tol = cfg.tolerance;
                flg_done = ensure_newton_ready(enc, ss, cfg, inner_tol);
                if !flg_done {
                    for i in 0..enc.nv {
                        ss.search[i] = -ss.mgrad[i];
                    }
                    continue;
                }
            }
            outer_converged = true;
            break;
        }

        inner_tol = if na_max > 0 {
            cfg.tolerance
        } else if outer + 1 >= prox_max
            || (cfg.noslip_tolerance > 0.0 && noslip_imp < 10.0 * cfg.noslip_tolerance)
        {
            cfg.tolerance
        } else {
            cfg.tolerance.max((0.1 * noslip_imp).min(1.0e-3))
        };
        let (next_done, next_pred) = prepare_shifted_step(
            enc,
            ss,
            cfg,
            &ws.prox_shift,
            &ws.prox_new,
            &mut inner_tol,
        );
        flg_done = next_done;
        used_pred = next_pred;
        shift_pending = true;
        outer += 1;
    }

    finalize_solution_into(
        enc,
        ss,
        cfg,
        &ws.prox_shift,
        last_prox_imp,
        last_max_ds,
        outer_converged,
        out,
    );
    Ok(())
}

/// Solve the unified soft-normal associated-cone primal problem with optional
/// `primalnoslip` proximal outer loop (`Estimate` authority).
///
/// Exact non-associated Signorini–Coulomb remains untouched in
/// [`crate::frictional_multicontact::solve_frictional_contacts`].
pub fn solve_primal_proximal(
    problem: &PrimalProblem<'_>,
    cfg: PrimalSolverConfig,
) -> Result<PrimalSolution, PrimalProximalError> {
    let mut ws = PrimalProximalWorkspace::new();
    let mut sol = PrimalSolution::default();
    solve_primal_proximal_into(problem, cfg, &mut ws, &mut sol)?;
    Ok(sol)
}

fn map_pgs_error(err: PgsNesterovError) -> PrimalProximalError {
    match err {
        PgsNesterovError::DimensionMismatch { .. } => PrimalProximalError::InvalidDimension {
            reason: "dual PGS buffer dimension mismatch",
        },
        PgsNesterovError::InvalidConfig { reason }
        | PgsNesterovError::InvalidBlock { reason, .. } => {
            PrimalProximalError::InvalidConfig { reason }
        }
        PgsNesterovError::NonFinite { label, .. } => {
            PrimalProximalError::NonFiniteInput { field: label }
        }
        PgsNesterovError::NonPositiveDiagonal { row, .. } => {
            PrimalProximalError::MetricNotSpd { index: row }
        }
    }
}

/// Encode one physical contact force seed `[f_n, f_t1, f_t2]` (`[N]`) into the
/// dual force rows of contact group `g`, strictly inside the dual cone (using
/// `f_hat_n = (f_n + g.adhesion).max(0.0)` so translated adhesive cones preserve
/// tensile pull-off).
fn encode_contact_force_seed(g: &ContactGroup, seed: [f64; 3], g_buf: &mut [f64]) {
    let st = g.row_start;
    let end = st + g.row_count;
    g_buf[st..end].fill(0.0);
    let f_hat_n = (seed[0] + g.adhesion).max(0.0);
    if !(f_hat_n.is_finite() && f_hat_n > 0.0) {
        return;
    }
    match g.kind {
        ContactGroupKind::Unilateral => {
            g_buf[st] = f_hat_n;
        }
        ContactGroupKind::Elliptic => {
            let mu0 = g.friction[0];
            let mu1 = g.friction[1];
            let mut ft1 = seed[1];
            let mut ft2 = seed[2];
            let gauge = det_hypot(ft1 / mu0, ft2 / mu1);
            if gauge > f_hat_n {
                let s = (f_hat_n * (1.0 - 1.0e-12)) / gauge;
                ft1 *= s;
                ft2 *= s;
            }
            g_buf[st] = f_hat_n;
            g_buf[st + 1] = ft1;
            g_buf[st + 2] = ft2;
        }
        ContactGroupKind::Pyramidal => {
            let mut phys6 = [0.0_f64; 6];
            phys6[0] = f_hat_n;
            phys6[1] = seed[1];
            phys6[2] = seed[2];
            let _ = encode_pyramid_force(g.dim, g.friction, &phys6[..g.dim.dim()], &mut g_buf[st..end]);
        }
    }
}

/// Solve the unified soft-normal **non-associated** coupled-cone dual problem
/// using Nesterov-accelerated shuffled Projected Gauss-Seidel with
/// O'Donoghue–Candès adaptive gradient restart ([`fs_solver::pgs_nesterov::solve_pgs_nesterov`],
/// matching MuJoCo `mj_solPGS`).
///
/// Shares the exact `encode_system` representation (`M_tilde = M + S`, `impratio`,
/// anisotropic 5-tuple friction, `condim in {1, 3, 4, 6}`, `Elliptic`/`Pyramidal`,
/// equalities, dry `frictionloss`, and translated-cone `adhesion >= 0`) with
/// [`solve_primal_proximal`], while solving each `Elliptic` contact via a normal
/// complementarity update followed by an exact tangent unit-ball QCQP (holding
/// `f_n` fixed) — eliminating associated-cone normal dilation on sliding contacts.
///
/// Authority is strictly [`NumericalKind::Estimate`] with
/// `model_form = DUAL_PGS_MODEL_FORM`.
pub fn solve_dual_pgs_nesterov(
    problem: &PrimalProblem<'_>,
    cfg: PgsNesterovConfig,
) -> Result<(PrimalSolution, PgsNesterovReceipt), PrimalProximalError> {
    solve_dual_pgs_nesterov_seeded(problem, cfg, None)
}

/// Solve the unified soft-normal **non-associated** coupled-cone dual problem
/// via [`solve_dual_pgs_nesterov`] with optional per-contact physical force
/// warmstart seeds `[f_n, f_t1, f_t2]` (`[N]`, e.g., parallel-transported by
/// [`crate::manifold_cache::ContactManifoldCache`]).
///
/// `initial_contact_forces` may cover a prefix of `problem.contacts` (for example,
/// physical contacts preceding unilateral joint/tendon limits). Every candidate
/// (`g = 0`, `initial_qacc`, `initial_contact_forces`, and hybrid `qacc + contact`
/// merge) is strictly dual-feasible and evaluated under the exact dual objective
/// `0.5 * g^T A g + b^T g`; the lowest-cost candidate is adopted, guaranteeing
/// zero warmstart regression.
pub fn solve_dual_pgs_nesterov_seeded(
    problem: &PrimalProblem<'_>,
    cfg: PgsNesterovConfig,
    initial_contact_forces: Option<&[Option<[f64; 3]>]>,
) -> Result<(PrimalSolution, PgsNesterovReceipt), PrimalProximalError> {
    if cfg.max_iterations == 0 {
        return Err(PrimalProximalError::InvalidConfig {
            reason: "max_iterations must be > 0",
        });
    }
    if !(cfg.tolerance.is_finite() && cfg.tolerance >= 0.0) {
        return Err(PrimalProximalError::InvalidConfig {
            reason: "tolerance must be finite and nonnegative",
        });
    }
    if !(cfg.improvement_scale.is_finite() && cfg.improvement_scale > 0.0) {
        return Err(PrimalProximalError::InvalidConfig {
            reason: "improvement_scale must be finite and positive",
        });
    }
    if !(cfg.noslip_tolerance.is_finite() && cfg.noslip_tolerance >= 0.0) {
        return Err(PrimalProximalError::InvalidConfig {
            reason: "noslip_tolerance must be finite and nonnegative",
        });
    }
    if let Some(seeds) = initial_contact_forces {
        if seeds.len() > problem.contacts.len() {
            return Err(PrimalProximalError::InvalidDimension {
                reason: "initial_contact_forces length exceeds contacts.len()",
            });
        }
        for seed in seeds.iter().flatten() {
            if !seed.iter().all(|v| v.is_finite()) {
                return Err(PrimalProximalError::NonFiniteInput {
                    field: "initial_contact_forces",
                });
            }
        }
    }

    let enc = encode_system(problem)?;
    let nv = enc.nv;
    let nefc = enc.nefc;

    if nefc == 0 {
        let mut sol = unconstrained_solution(&enc, PrimalSolverConfig::default());
        sol.receipt.model_form = DUAL_PGS_MODEL_FORM;
        return Ok((
            sol,
            PgsNesterovReceipt {
                iterations: 0,
                nesterov_restarts: 0,
                converged: true,
                final_improvement: 0.0,
                final_dual_cost: 0.0,
                noslip_iterations: 0,
            },
        ));
    }

    let scaled_imp = cfg.improvement_scale * enc.scale;
    if !(scaled_imp.is_finite() && scaled_imp > 0.0) {
        return Err(PrimalProximalError::InvalidConfig {
            reason: "scaled improvement_scale out of finite positive range",
        });
    }
    let eff_cfg = PgsNesterovConfig {
        improvement_scale: scaled_imp,
        ..cfg
    };

    let nn_efc = nefc
        .checked_mul(nefc)
        .ok_or(PrimalProximalError::InvalidDimension {
            reason: "nefc * nefc overflow in dual PGS Delassus matrix",
        })?;
    let w_len = nefc
        .checked_mul(nv)
        .ok_or(PrimalProximalError::InvalidDimension {
            reason: "nefc * nv overflow in dual PGS mobility workspace",
        })?;
    let mut qacc_smooth = vec![0.0_f64; nv];
    enc.solve_metric_precond(&enc.qfrc_smooth, &mut qacc_smooth);

    let mut b = vec![0.0_f64; nefc];
    enc.mul_j(&qacc_smooth, &mut b);
    for (bi, &ai) in b.iter_mut().zip(enc.aref.iter()) {
        *bi -= ai;
    }

    // Build W = M_tilde^{-1} * J^T (nefc columns of length nv) and symmetric SPD
    // Delassus matrix A = J * W + diag(R).
    let mut w_cols = vec![0.0_f64; w_len];
    let mut rhs_row = vec![0.0_f64; nv];
    for r in 0..nefc {
        rhs_row.fill(0.0);
        for (&c, &v) in enc.row_cols(r).iter().zip(enc.row_vals(r).iter()) {
            rhs_row[c] = v;
        }
        enc.solve_metric_precond(&rhs_row, &mut w_cols[(r * nv)..((r + 1) * nv)]);
    }

    let mut a_dense = vec![0.0_f64; nn_efc];
    for r in 0..nefc {
        let cols_r = enc.row_cols(r);
        let vals_r = enc.row_vals(r);
        for c in 0..=r {
            let wc = &w_cols[(c * nv)..((c + 1) * nv)];
            let mut sum = 0.0_f64;
            for (&col, &val) in cols_r.iter().zip(vals_r.iter()) {
                sum += val * wc[col];
            }
            if r == c {
                sum += enc.r_vec[r];
            }
            a_dense[r * nefc + c] = sum;
            a_dense[c * nefc + r] = sum;
        }
    }

    let mut blocks = Vec::with_capacity(enc.ne + enc.nf + enc.groups.len());
    for row in 0..enc.ne {
        blocks.push(ConstraintBlock::Equality { row });
    }
    for k in 0..enc.nf {
        let row = enc.ne + k;
        let lim = enc.floss[k];
        blocks.push(ConstraintBlock::BoxBounded {
            row,
            lower: -lim,
            upper: lim,
        });
    }
    for g in &enc.groups {
        match g.kind {
            ContactGroupKind::Unilateral | ContactGroupKind::Pyramidal => {
                for k in 0..g.row_count {
                    blocks.push(ConstraintBlock::NonNegative {
                        row: g.row_start + k,
                    });
                }
            }
            ContactGroupKind::Elliptic => {
                blocks.push(ConstraintBlock::EllipticCone {
                    start: g.row_start,
                    dim: g.dim.dim(),
                    mu: g.friction,
                });
            }
        }
    }

    // Optional cost-guarded warmstart comparing g = 0 (cost 0.0), `initial_qacc`,
    // parallel-transported `initial_contact_forces`, and hybrid merge: strictly adopt
    // the lowest-dual-cost feasible candidate so warmstarting can never regress.
    let mut g_force = vec![0.0_f64; nefc];
    let mut best_cost = 0.0_f64;
    let mut warmstart_accepted = false;
    let mut g_qacc_opt: Option<Vec<f64>> = None;
    if let Some(q0) = problem.initial_qacc {
        let mut jaref0 = vec![0.0_f64; nefc];
        enc.mul_j(q0, &mut jaref0);
        for (j, &a) in jaref0.iter_mut().zip(enc.aref.iter()) {
            *j -= a;
        }
        let mut st0 = vec![ConstraintState::Satisfied; nefc];
        let mut g_cand = vec![0.0_f64; nefc];
        let _ = enc.update_constraints(&jaref0, &mut st0, &mut g_cand);
        let cost_cand = evaluate_dual_cost(&a_dense, &b, &g_cand);
        if cost_cand.is_finite() && cost_cand < best_cost {
            g_force.copy_from_slice(&g_cand);
            best_cost = cost_cand;
            warmstart_accepted = true;
        }
        g_qacc_opt = Some(g_cand);
    }
    if let Some(seeds) = initial_contact_forces
        && seeds.iter().any(Option::is_some)
    {
        let mut g_manifold = vec![0.0_f64; nefc];
        for (g, seed_opt) in enc.groups.iter().zip(seeds.iter()) {
            if let Some(seed) = *seed_opt {
                encode_contact_force_seed(g, seed, &mut g_manifold);
            }
        }
        let cost_man = evaluate_dual_cost(&a_dense, &b, &g_manifold);
        if cost_man.is_finite() && cost_man < best_cost {
            g_force.copy_from_slice(&g_manifold);
            best_cost = cost_man;
            warmstart_accepted = true;
        }
        if let Some(ref g_qacc) = g_qacc_opt {
            let mut g_hybrid = g_qacc.clone();
            for (g, seed_opt) in enc.groups.iter().zip(seeds.iter()) {
                if let Some(seed) = *seed_opt {
                    encode_contact_force_seed(g, seed, &mut g_hybrid);
                }
            }
            let cost_hyb = evaluate_dual_cost(&a_dense, &b, &g_hybrid);
            if cost_hyb.is_finite() && cost_hyb < best_cost {
                g_force.copy_from_slice(&g_hybrid);
                warmstart_accepted = true;
            }
        }
    }

    let mut pgs_ws = PgsNesterovWorkspace::with_capacity(nefc, blocks.len());
    let mut pgs_receipt = solve_pgs_nesterov(
        &a_dense,
        &b,
        &blocks,
        &eff_cfg,
        &mut g_force,
        &mut pgs_ws,
    )
    .map_err(map_pgs_error)?;

    // Optional MuJoCo `mj_solNoSlip` dual post-processing: freeze normal forces,
    // subtract diagonal compliance R_t = 0 in friction directions, and sweep
    // frictionloss rows, opposing pyramidal edge pairs (preserving f[j] + f[j+1]),
    // and elliptic contact tangent QCQPs.
    let (noslip_iters, noslip_imp) = if cfg.noslip_iterations > 0 && enc.has_friction {
        solve_dual_noslip_into(
            &enc,
            &a_dense,
            &b,
            cfg.noslip_iterations,
            cfg.noslip_tolerance,
            scaled_imp,
            &mut g_force,
        )?
    } else {
        (0, 0.0)
    };
    pgs_receipt.noslip_iterations = noslip_iters;

    // Recover primal qacc = M_tilde^{-1} (enc.qfrc_smooth + J^T g_force) and physical forces.
    let mut jt_g = vec![0.0_f64; nv];
    enc.mul_jt(&g_force, &mut jt_g);
    let mut total_rhs = vec![0.0_f64; nv];
    for i in 0..nv {
        total_rhs[i] = enc.qfrc_smooth[i] + jt_g[i];
    }
    let mut qacc = vec![0.0_f64; nv];
    enc.solve_metric_precond(&total_rhs, &mut qacc);

    let mut qfrc_constraint = jt_g;
    if enc.has_adhesion {
        for (dst, &adh) in qfrc_constraint.iter_mut().zip(enc.qfrc_adhesion.iter()) {
            *dst += adh;
        }
    }

    let mut ma = vec![0.0_f64; nv];
    enc.mul_m(&qacc, &mut ma);
    let mut grad = vec![0.0_f64; nv];
    enc.update_grad(&ma, &g_force, &mut grad);
    let final_gradient_norm = scaled_norm(&grad);
    let final_scaled_gradient = enc.scale * final_gradient_norm;

    let mut efc_jar_unshifted = vec![0.0_f64; nefc];
    enc.mul_j(&qacc, &mut efc_jar_unshifted);
    for (j, &a) in efc_jar_unshifted.iter_mut().zip(enc.aref.iter()) {
        *j -= a;
    }

    // Classify constraint active-set states directly from solved dual forces g_force.
    let mut efc_state = vec![ConstraintState::Satisfied; nefc];
    for st in efc_state.iter_mut().take(enc.ne) {
        *st = ConstraintState::Quadratic;
    }
    for k in 0..enc.nf {
        let r = enc.ne + k;
        let lim = enc.floss[k];
        let f = g_force[r];
        efc_state[r] = if lim == 0.0 {
            if efc_jar_unshifted[r] <= 0.0 {
                ConstraintState::LinearNeg
            } else {
                ConstraintState::LinearPos
            }
        } else if f >= lim * (1.0 - 1.0e-9) {
            ConstraintState::LinearNeg
        } else if f <= -lim * (1.0 - 1.0e-9) {
            ConstraintState::LinearPos
        } else {
            ConstraintState::Quadratic
        };
    }
    for g in &enc.groups {
        let st = g.row_start;
        match g.kind {
            ContactGroupKind::Unilateral | ContactGroupKind::Pyramidal => {
                for k in 0..g.row_count {
                    let r = st + k;
                    efc_state[r] = if g_force[r] > 0.0 {
                        ConstraintState::Quadratic
                    } else {
                        ConstraintState::Satisfied
                    };
                }
            }
            ContactGroupKind::Elliptic => {
                let d = g.dim.dim();
                let fn_val = g_force[st];
                let cs = if fn_val <= 0.0 {
                    ConstraintState::Satisfied
                } else {
                    let m = g.dim.friction_dim();
                    let tn = cone_normalized_tangent_norm(
                        m,
                        g.friction,
                        &g_force[(st + 1)..(st + d)],
                    );
                    if tn >= fn_val * (1.0 - 1.0e-6) {
                        ConstraintState::Cone
                    } else {
                        ConstraintState::Quadratic
                    }
                };
                for k in 0..d {
                    efc_state[st + k] = cs;
                }
            }
        }
    }

    let (contact_forces, contact_states, max_cone_violation, total_adhesion_pull) =
        assemble_physical_contacts(&enc, &g_force, &efc_state);

    let sol = PrimalSolution {
        qacc,
        qfrc_constraint,
        efc_force: g_force,
        efc_jar_unshifted,
        efc_prox_shift: vec![0.0_f64; nefc],
        efc_state,
        contact_forces,
        contact_states,
        receipt: PrimalProximalReceipt {
            authority: NumericalKind::Estimate,
            color_rank: ColorRank::Estimated,
            model_form: DUAL_PGS_MODEL_FORM,
            solver_mode: PrimalSolverMode::Newton,
            backend: HessianBackend::Dense,
            inner_iterations: pgs_receipt.iterations,
            outer_iterations: noslip_iters,
            linesearch_evaluations: 0,
            rank1_updates: 0,
            refactorizations: 0,
            predictor_steps_accepted: 0,
            final_gradient_norm,
            final_scaled_gradient,
            final_newton_decrement: 0.0,
            final_prox_improvement: noslip_imp,
            final_max_shift_delta: 0.0,
            max_cone_violation,
            total_adhesion_pull,
            inertia_scale: enc.scale,
            fell_back_to_cg: false,
            cone_fold_used: false,
            warmstart_accepted,
            qacc_smooth_skipped: false,
            sparse_nnz_l: 0,
            sparse_nat_nnz_l: 0,
            sparse_reordered: false,
            converged: pgs_receipt.converged,
        },
    };
    Ok((sol, pgs_receipt))
}

#[inline]
fn noslip_residual(
    a_ar: &[f64],
    r_vec: &[f64],
    b: &[f64],
    force: &[f64],
    nefc: usize,
    start: usize,
    dim: usize,
    out_res: &mut [f64; 5],
) {
    for k in 0..dim {
        let row = start + k;
        let off = row * nefc;
        let mut s = b[row] - r_vec[row] * force[row];
        let a_row = &a_ar[off..(off + nefc)];
        for c in 0..nefc {
            s += a_row[c] * force[c];
        }
        out_res[k] = s;
    }
}

#[inline]
fn noslip_extract_block(
    a_ar: &[f64],
    r_vec: &[f64],
    nefc: usize,
    start: usize,
    dim: usize,
    out_ac: &mut [f64; 25],
) {
    for r in 0..dim {
        let g_r = start + r;
        let src = &a_ar[(g_r * nefc + start)..(g_r * nefc + start + dim)];
        out_ac[(r * dim)..((r + 1) * dim)].copy_from_slice(src);
        let d_idx = r * (dim + 1);
        out_ac[d_idx] = (out_ac[d_idx] - r_vec[g_r]).max(1.0e-10);
    }
}

#[inline]
fn noslip_cost_change(
    ac: &[f64; 25],
    force_slice: &mut [f64],
    old_force: &[f64; 5],
    res: &[f64; 5],
    dim: usize,
) -> f64 {
    let mut delta = [0.0_f64; 5];
    for k in 0..dim {
        delta[k] = force_slice[k] - old_force[k];
    }
    let mut quad = 0.0_f64;
    let mut lin = 0.0_f64;
    for r in 0..dim {
        let mut ad = 0.0_f64;
        let row_off = r * dim;
        for c in 0..dim {
            ad += ac[row_off + c] * delta[c];
        }
        quad += delta[r] * ad;
        lin += delta[r] * res[r];
    }
    let change = 0.5 * quad + lin;
    if !change.is_finite() || change > 1.0e-10 {
        force_slice[..dim].copy_from_slice(&old_force[..dim]);
        0.0
    } else {
        change
    }
}

/// Dual `NoSlip` post-processor matching MuJoCo `solNoSlip` (`engine_solver.c:1427-1628`).
///
/// Subtracts diagonal compliance `R` from the Delassus matrix (`R_t = 0`), freezes
/// contact normal forces (zero normal dilation), and performs coordinate-descent sweeps
/// over dry frictionloss rows, opposing pyramidal facet pairs (preserving `f[j]+f[j+1]`),
/// and elliptic contact tangent blocks via [`solve_elliptic_qcqp_scaled`].
fn solve_dual_noslip_into(
    enc: &EncodedSystem,
    a_ar: &[f64],
    b: &[f64],
    max_iterations: usize,
    tolerance: f64,
    scale: f64,
    g_force: &mut [f64],
) -> Result<(usize, f64), PrimalProximalError> {
    let nefc = enc.nefc;
    if max_iterations == 0 || nefc == 0 || !enc.has_friction {
        return Ok((0, 0.0));
    }

    let mut ar_inv = vec![0.0_f64; nefc];
    for r in 0..nefc {
        let diag = (a_ar[r * nefc + r] - enc.r_vec[r]).max(MIN_VAL);
        ar_inv[r] = 1.0 / diag;
    }

    let mut ac = [0.0_f64; 25];
    let mut bc = [0.0_f64; 5];
    let mut res = [0.0_f64; 5];
    let mut old_f = [0.0_f64; 5];
    let mut iters = 0_usize;
    let mut last_imp = 0.0_f64;

    for iter in 0..max_iterations {
        let mut improvement = 0.0_f64;

        // Account for the immediate dual cost reduction from dropping R on iter 0.
        if iter == 0 {
            for r in 0..nefc {
                improvement += 0.5 * g_force[r] * g_force[r] * enc.r_vec[r];
            }
        }

        // Sweep 1: dry friction-loss rows (`enc.ne .. enc.ne + enc.nf`).
        for k in 0..enc.nf {
            let row = enc.ne + k;
            let lim = enc.floss[k];
            noslip_residual(a_ar, &enc.r_vec, b, g_force, nefc, row, 1, &mut res);
            let old = g_force[row];
            let f_new = (old - res[0] * ar_inv[row]).clamp(-lim, lim);
            let delta = f_new - old;
            g_force[row] = f_new;
            improvement -= 0.5 * delta * delta / ar_inv[row] + delta * res[0];
        }

        // Sweep 2: contact friction (normal force held strictly invariant).
        for g in &enc.groups {
            match g.kind {
                ContactGroupKind::Unilateral => {}
                ContactGroupKind::Pyramidal => {
                    let fdim = g.dim.friction_dim();
                    for pair in 0..fdim {
                        let j = g.row_start + 2 * pair;
                        noslip_residual(a_ar, &enc.r_vec, b, g_force, nefc, j, 2, &mut res);
                        old_f[0] = g_force[j];
                        old_f[1] = g_force[j + 1];
                        noslip_extract_block(a_ar, &enc.r_vec, nefc, j, 2, &mut ac);
                        bc[0] = res[0] - (ac[0] * old_f[0] + ac[1] * old_f[1]);
                        bc[1] = res[1] - (ac[2] * old_f[0] + ac[3] * old_f[1]);

                        let mid = 0.5 * (old_f[0] + old_f[1]);
                        let k1 = ac[0] + ac[3] - ac[1] - ac[2];
                        let k0 = mid * (ac[0] - ac[3]) + bc[0] - bc[1];
                        if k1 < MIN_VAL {
                            g_force[j] = mid;
                            g_force[j + 1] = mid;
                        } else {
                            let y = -k0 / k1;
                            if y < -mid {
                                g_force[j] = 0.0;
                                g_force[j + 1] = 2.0 * mid;
                            } else if y > mid {
                                g_force[j] = 2.0 * mid;
                                g_force[j + 1] = 0.0;
                            } else {
                                g_force[j] = mid + y;
                                g_force[j + 1] = mid - y;
                            }
                        }
                        improvement -= noslip_cost_change(&ac, &mut g_force[j..(j + 2)], &old_f, &res, 2);
                    }
                }
                ContactGroupKind::Elliptic => {
                    let i = g.row_start;
                    let m = g.dim.friction_dim();
                    let t_start = i + 1;
                    noslip_residual(a_ar, &enc.r_vec, b, g_force, nefc, t_start, m, &mut res);
                    old_f[..m].copy_from_slice(&g_force[t_start..(t_start + m)]);
                    noslip_extract_block(a_ar, &enc.r_vec, nefc, t_start, m, &mut ac);
                    for r in 0..m {
                        let mut acc = 0.0_f64;
                        let off = r * m;
                        for c in 0..m {
                            acc += ac[off + c] * old_f[c];
                        }
                        bc[r] = res[r] - acc;
                    }

                    let fn_val = g_force[i];
                    if fn_val < MIN_VAL {
                        g_force[t_start..(t_start + m)].fill(0.0);
                    } else {
                        let (sol_t, _) = solve_elliptic_qcqp_scaled(
                            &ac[..(m * m)],
                            &bc[..m],
                            &g.friction[..m],
                            fn_val,
                        )?;
                        g_force[t_start..(t_start + m)].copy_from_slice(&sol_t[..m]);
                    }
                    improvement -= noslip_cost_change(
                        &ac,
                        &mut g_force[t_start..(t_start + m)],
                        &old_f,
                        &res,
                        m,
                    );
                }
            }
        }

        let scaled_imp = improvement * scale;
        last_imp = scaled_imp;
        iters = iter + 1;
        if scaled_imp < tolerance {
            break;
        }
    }

    Ok((iters, last_imp))
}

/// Closed-form inverse constraint-force evaluation for [`PrimalProblem`] rows given a
/// known acceleration `qacc`, with zero Cholesky factorization and zero iterative solve
/// (matching MuJoCo `mj_invConstraint` on the associated-cone law, or the non-associated
/// soft-normal elliptic law when `non_associated_normal` is `true`).
///
/// Evaluates `jar = J qacc - aref` across `equalities`, `friction_loss`, and `contacts`
/// (`condim 1/3/4/6`, elliptic or pyramidal, with adhesion), writes the exact generalized
/// constraint force `qfrc_constraint_out = J^T f + qfrc_adhesion`, fills physical contact
/// forces/states, and returns the count of active constraint rows.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_primal_inverse_forces_into(
    nv: usize,
    equalities: &[EqualityRow],
    friction_loss: &[FrictionLossRow],
    contacts: &[PrimalContact],
    qacc: &[f64],
    non_associated_normal: bool,
    ws: &mut PrimalProximalWorkspace,
    qfrc_constraint_out: &mut [f64],
    contact_forces_out: &mut Vec<[f64; 6]>,
    contact_states_out: &mut Vec<ConstraintState>,
) -> Result<usize, PrimalProximalError> {
    if nv == 0 {
        return Err(PrimalProximalError::InvalidDimension {
            reason: "nv must be at least 1",
        });
    }
    if qacc.len() != nv || qfrc_constraint_out.len() != nv {
        return Err(PrimalProximalError::InvalidDimension {
            reason: "qacc and qfrc_constraint_out lengths must equal nv",
        });
    }
    if qacc.iter().any(|v| !v.is_finite()) {
        return Err(PrimalProximalError::NonFiniteInput { field: "qacc" });
    }
    let enc = &mut ws.enc;
    enc.nv = nv;
    enc.reset_rows();
    encode_scalar_rows_into(nv, equalities, friction_loss, enc)?;
    ws.facet_buf.clear();
    ws.facet_buf.resize(nv, 0.0_f64);
    enc.qfrc_adhesion.clear();
    enc.qfrc_adhesion.resize(nv, 0.0_f64);
    let mut has_adhesion = false;
    let mut has_friction = !friction_loss.is_empty();
    for (c_idx, con) in contacts.iter().enumerate() {
        let g = encode_contact_group_into(nv, c_idx, con, &mut ws.facet_buf, enc)?;
        if !matches!(g.kind, ContactGroupKind::Unilateral) {
            has_friction = true;
        }
        if con.adhesion > 0.0 {
            has_adhesion = true;
            let j_n = &con.jacobian[..nv];
            for col in 0..nv {
                enc.qfrc_adhesion[col] -= con.adhesion * j_n[col];
            }
        }
        enc.groups.push(g);
    }
    enc.ne = equalities.len();
    enc.nf = friction_loss.len();
    enc.nefc = enc.aref.len();
    enc.has_adhesion = has_adhesion;
    enc.has_friction = has_friction;
    enc.row_super.clear();
    enc.row_super.resize(enc.nefc, 0);
    if enc.nefc >= 2 {
        for r in (0..(enc.nefc - 1)).rev() {
            if enc.row_cols(r) == enc.row_cols(r + 1) {
                enc.row_super[r] = enc.row_super[r + 1] + 1;
            }
        }
    }

    qfrc_constraint_out.fill(0.0);
    if enc.nefc == 0 {
        contact_forces_out.clear();
        contact_states_out.clear();
        return Ok(0);
    }
    ws.ss.jaref.clear();
    ws.ss.jaref.resize(enc.nefc, 0.0_f64);
    enc.mul_j(qacc, &mut ws.ss.jaref);
    for (j, &a) in ws.ss.jaref.iter_mut().zip(enc.aref.iter()) {
        *j -= a;
    }
    ws.ss.state.clear();
    ws.ss.state.resize(enc.nefc, ConstraintState::Satisfied);
    ws.ss.force.clear();
    ws.ss.force.resize(enc.nefc, 0.0_f64);
    let _ = enc.update_constraints_with_mode(
        &ws.ss.jaref,
        non_associated_normal,
        &mut ws.ss.state,
        &mut ws.ss.force,
    );

    enc.mul_jt(&ws.ss.force, qfrc_constraint_out);
    if enc.has_adhesion {
        for (dst, &adh) in qfrc_constraint_out.iter_mut().zip(enc.qfrc_adhesion.iter()) {
            *dst += adh;
        }
    }
    let _ = assemble_physical_contacts_into(
        enc,
        &ws.ss.force,
        &ws.ss.state,
        contact_forces_out,
        contact_states_out,
    );
    let active = ws
        .ss
        .state
        .iter()
        .filter(|&&st| st != ConstraintState::Satisfied)
        .count();
    Ok(active)
}

// ---------------------------------------------------------------------------
// Model-form normal-dilation discrepancy audit vs non-associated referee
// ---------------------------------------------------------------------------

fn build_referee_system(
    enc: &EncodedSystem,
    contacts: &[PrimalContact],
) -> Result<(Vec<FrictionalContact>, Vec<f64>), PrimalProximalError> {
    let nv = enc.nv;
    let nc = contacts.len();
    let mut v_free = vec![0.0_f64; nv];
    enc.solve_metric_precond(&enc.qfrc_smooth, &mut v_free);

    let d_tot = 3 * nc;
    let mut j_phys = vec![0.0_f64; d_tot * nv];
    let mut ref_contacts = Vec::with_capacity(nc);
    for (i, con) in contacts.iter().enumerate() {
        if con.dim != ContactDim::Slide3 {
            return Err(PrimalProximalError::InvalidContact {
                index: i,
                reason: "discrepancy audit requires ContactDim::Slide3 contacts",
            });
        }
        if con.adhesion > 0.0 {
            return Err(PrimalProximalError::InvalidContact {
                index: i,
                reason: "Signorini-Coulomb discrepancy audit requires non-adhesive contacts (adhesion == 0)",
            });
        }
        let mu = con.friction[0];
        if (con.friction[1] - mu).abs() > 1.0e-12 * mu.max(1.0) {
            return Err(PrimalProximalError::InvalidContact {
                index: i,
                reason: "circular-cone referee requires isotropic slide1 == slide2",
            });
        }
        if con.aref[0] < 0.0 {
            return Err(PrimalProximalError::InvalidContact {
                index: i,
                reason: "NormalVelocityLaw::Target requires nonnegative aref[0]",
            });
        }
        let mut rel_v = [0.0_f64; 3];
        for k in 0..3 {
            let src = &con.jacobian[(k * nv)..((k + 1) * nv)];
            j_phys[((3 * i + k) * nv)..((3 * i + k + 1) * nv)].copy_from_slice(src);
            rel_v[k] = dot(src, &v_free);
        }
        ref_contacts.push(FrictionalContact {
            id: i as u64,
            gap: 0.0,
            activation_tolerance: 1.0e-6,
            relative_velocity: rel_v,
            friction_coefficient: mu,
            normal_law: NormalVelocityLaw::Target { speed: con.aref[0] },
        });
    }

    let mut minv_jt = vec![0.0_f64; d_tot * nv];
    for r in 0..d_tot {
        let j_row = &j_phys[(r * nv)..((r + 1) * nv)];
        enc.solve_metric_precond(j_row, &mut minv_jt[(r * nv)..((r + 1) * nv)]);
    }
    let mut delassus = vec![0.0_f64; d_tot * d_tot];
    for r in 0..d_tot {
        let jr = &j_phys[(r * nv)..((r + 1) * nv)];
        for c in 0..=r {
            let w_rc = dot(jr, &minv_jt[(c * nv)..((c + 1) * nv)]);
            delassus[r * d_tot + c] = w_rc;
            delassus[c * d_tot + r] = w_rc;
        }
    }
    Ok((ref_contacts, delassus))
}

fn make_discrepancy_entry(
    i: usize,
    nv: usize,
    con: &PrimalContact,
    g: &ContactGroup,
    primal_sol: &PrimalSolution,
    vn_ref: f64,
    p_ref: [f64; 3],
) -> (ContactDilationDiscrepancy, f64) {
    let vn_assoc = dot(&con.jacobian[..nv], &primal_sol.qacc);
    let vt1 = dot(&con.jacobian[nv..(2 * nv)], &primal_sol.qacc);
    let vt2 = dot(&con.jacobian[(2 * nv)..(3 * nv)], &primal_sol.qacc);
    let vt_norm = scaled_norm(&[vt1, vt2]);
    let dil = vn_assoc - vn_ref;
    let ff = primal_sol.contact_forces[i];
    let f_assoc = [ff[0], ff[1], ff[2]];
    let fn_delta = f_assoc[0] - p_ref[0];
    let ft_delta = scaled_norm(&[f_assoc[1] - p_ref[1], f_assoc[2] - p_ref[2]]);
    let st_i = primal_sol.contact_states[i];
    let leading = con.friction[0] * vt_norm;
    let exact_pred =
        if matches!(g.kind, ContactGroupKind::Elliptic) && st_i == ConstraintState::Cone {
            let rs = g.row_start;
            let jt1_s = primal_sol.efc_jar_unshifted[rs + 1] - primal_sol.efc_prox_shift[rs + 1];
            let jt2_s = primal_sol.efc_jar_unshifted[rs + 2] - primal_sol.efc_prox_shift[rs + 2];
            let t_s = scaled_norm(&[jt1_s * con.friction[0], jt2_s * con.friction[1]]);
            con.aref[0] + t_s - (1.0 + g.mu * g.mu) * con.normal_compliance * f_assoc[0] - vn_ref
        } else {
            leading
        };
    let entry = ContactDilationDiscrepancy {
        contact_index: i,
        associated_normal_velocity: vn_assoc,
        non_associated_normal_velocity: vn_ref,
        normal_dilation: dil,
        leading_mu_tangent_slip: leading,
        exact_cone_branch_prediction: exact_pred,
        associated_force: f_assoc,
        non_associated_impulse: p_ref,
        normal_force_delta: fn_delta,
        tangent_force_delta_norm: ft_delta,
        associated_state: st_i,
    };
    (entry, vt_norm)
}

/// Quantify the exact model-form normal-dilation discrepancy between the opt-in
/// associated-cone solver ([`solve_primal_proximal`]) and the exact default
/// **non-associated** Signorini–Coulomb referee
/// ([`crate::frictional_multicontact::solve_frictional_contacts`]).
///
/// Interprets `problem` in 1-step velocity/impulse coordinates (`M_tilde * v_free = qfrc_smooth`,
/// `aref[0] = v_n_target >= 0`, `aref[1..3] = 0`). Requires all contacts to have
/// `dim == ContactDim::Slide3` with isotropic sliding friction (`slide1 == slide2`),
/// and no equality or frictionloss rows.
pub fn audit_normal_dilation_discrepancy(
    problem: &PrimalProblem<'_>,
    primal_cfg: PrimalSolverConfig,
    referee_cfg: Option<FrictionalContactConfig>,
) -> Result<NormalDilationDiscrepancyReport, PrimalProximalError> {
    if !problem.equalities.is_empty() || !problem.friction_loss.is_empty() {
        return Err(PrimalProximalError::InvalidConfig {
            reason: "discrepancy audit requires pure Slide3 contact problems without equality/frictionloss rows",
        });
    }
    let primal_sol = solve_primal_proximal(problem, primal_cfg)?;
    let nc = problem.contacts.len();
    if nc == 0 {
        return Ok(NormalDilationDiscrepancyReport {
            contacts: Vec::new(),
            max_normal_dilation: 0.0,
            max_normal_force_delta: 0.0,
            max_relative_normal_dilation: 0.0,
            primal_receipt: primal_sol.receipt,
        });
    }
    let enc = encode_system(problem)?;
    let (ref_contacts, delassus) = build_referee_system(&enc, problem.contacts)?;
    let r_cfg = referee_cfg.unwrap_or_else(|| FrictionalContactConfig::for_contact_budget(nc));
    let ref_sol =
        solve_frictional_contacts(&ref_contacts, &delassus, r_cfg, || false).map_err(|err| {
            PrimalProximalError::RefereeFailed {
                message: format!("{err}"),
            }
        })?;

    let mut entries = Vec::with_capacity(nc);
    let mut max_dil = 0.0_f64;
    let mut max_fn_delta = 0.0_f64;
    let mut max_vt = 0.0_f64;
    for (i, con) in problem.contacts.iter().enumerate() {
        let (entry, vt_norm) = make_discrepancy_entry(
            i,
            enc.nv,
            con,
            &enc.groups[i],
            &primal_sol,
            ref_sol.relative_velocities_after[i][0],
            ref_sol.impulses[i],
        );
        max_dil = max_dil.max(entry.normal_dilation.abs());
        max_fn_delta = max_fn_delta.max(entry.normal_force_delta.abs());
        max_vt = max_vt.max(vt_norm);
        entries.push(entry);
    }
    Ok(NormalDilationDiscrepancyReport {
        contacts: entries,
        max_normal_dilation: max_dil,
        max_normal_force_delta: max_fn_delta,
        max_relative_normal_dilation: max_dil / max_vt.max(1.0),
        primal_receipt: primal_sol.receipt,
    })
}

/// Convert a physical contact force `[f_n, f_t1, ...]` (`dim` entries) into
/// nonnegative pyramidal cone edge multipliers (`dim.pyramidal_rows()` entries),
/// fixing MuJoCo's `mju_encodePyramid` negative-edge bug via exact slack allocation.
///
/// For any force inside the inscribed pyramid (`sum_k |f_{k+1} / mu_k| <= f_n`),
/// every encoded edge is guaranteed nonnegative and [`decode_pyramid_force`]
/// recovers `force` to machine precision. If `sum_k |f_{k+1} / mu_k| > f_n`
/// (e.g. a point outside the inscribed pyramid), the tangential components are
/// radially scaled onto the inscribed pyramid boundary while preserving `f_n >= 0`
/// and tangent direction. Zero heap allocations.
///
/// Returns the number of edge entries written into `out_edges`.
pub fn encode_pyramid_force(
    dim: ContactDim,
    friction: [f64; 5],
    force: &[f64],
    out_edges: &mut [f64],
) -> Result<usize, PrimalProximalError> {
    let d = dim.dim();
    let n_edges = dim.pyramidal_rows();
    if force.len() < d {
        return Err(PrimalProximalError::InvalidDimension {
            reason: "encode_pyramid_force: force slice shorter than contact dim",
        });
    }
    if out_edges.len() < n_edges {
        return Err(PrimalProximalError::InvalidDimension {
            reason: "encode_pyramid_force: out_edges slice shorter than pyramidal_rows",
        });
    }
    for &v in &force[..d] {
        if !v.is_finite() {
            return Err(PrimalProximalError::NonFiniteInput { field: "force" });
        }
    }
    if dim == ContactDim::Normal1 {
        out_edges[0] = force[0].max(0.0);
        return Ok(1);
    }

    let td = dim.friction_dim();
    for k in 0..td {
        if !(friction[k].is_finite() && friction[k] > 0.0) {
            return Err(PrimalProximalError::InvalidContact {
                index: 0,
                reason: "pyramidal friction coefficients must be finite and positive",
            });
        }
    }

    let fn_pos = force[0].max(0.0);
    let mut scaled_t = [0.0_f64; 5];
    let mut l1_sum = 0.0_f64;
    for k in 0..td {
        let tk = force[1 + k] / friction[k];
        scaled_t[k] = tk;
        l1_sum += tk.abs();
    }

    if l1_sum <= fn_pos {
        let slack_each = (fn_pos - l1_sum) / (td as f64);
        for k in 0..td {
            let tk = scaled_t[k];
            let ak = tk.abs() + slack_each;
            out_edges[2 * k] = (0.5 * (ak + tk)).max(0.0);
            out_edges[2 * k + 1] = (0.5 * (ak - tk)).max(0.0);
        }
    } else {
        // Radially project tangential scaled vector onto inscribed L1 pyramid boundary.
        let scale = if l1_sum > 0.0 { fn_pos / l1_sum } else { 0.0 };
        for k in 0..td {
            let tk = scaled_t[k] * scale;
            let ak = tk.abs();
            out_edges[2 * k] = (0.5 * (ak + tk)).max(0.0);
            out_edges[2 * k + 1] = (0.5 * (ak - tk)).max(0.0);
        }
    }

    Ok(n_edges)
}

/// Convert pyramidal cone edge multipliers (`dim.pyramidal_rows()` entries) back
/// into a physical contact force `[f_n, f_t1, ...]` (`dim` entries), matching
/// MuJoCo `mju_decodePyramid`:
/// - `f_n = sum_r edges[r]`
/// - `f_t[k] = friction[k] * (edges[2*k] - edges[2*k + 1])`
///
/// Zero heap allocations. Returns the number of force components written (`dim.dim()`).
pub fn decode_pyramid_force(
    dim: ContactDim,
    friction: [f64; 5],
    edges: &[f64],
    out_force: &mut [f64],
) -> Result<usize, PrimalProximalError> {
    let d = dim.dim();
    let n_edges = dim.pyramidal_rows();
    if edges.len() < n_edges {
        return Err(PrimalProximalError::InvalidDimension {
            reason: "decode_pyramid_force: edges slice shorter than pyramidal_rows",
        });
    }
    if out_force.len() < d {
        return Err(PrimalProximalError::InvalidDimension {
            reason: "decode_pyramid_force: out_force slice shorter than contact dim",
        });
    }
    for &e in &edges[..n_edges] {
        if !e.is_finite() {
            return Err(PrimalProximalError::NonFiniteInput { field: "edges" });
        }
    }
    if dim == ContactDim::Normal1 {
        out_force[0] = edges[0];
        return Ok(1);
    }

    let td = dim.friction_dim();
    for k in 0..td {
        if !(friction[k].is_finite() && friction[k] > 0.0) {
            return Err(PrimalProximalError::InvalidContact {
                index: 0,
                reason: "pyramidal friction coefficients must be finite and positive",
            });
        }
    }

    let mut fn_sum = 0.0_f64;
    for k in 0..td {
        let ep = edges[2 * k];
        let em = edges[2 * k + 1];
        fn_sum += ep + em;
        out_force[1 + k] = friction[k] * (ep - em);
    }
    out_force[0] = fn_sum;
    Ok(d)
}
