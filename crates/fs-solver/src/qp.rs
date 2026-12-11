//! Dense convex quadratic programming by a dual active-set method.
//!
//! Solves
//!
//! ```text
//! min_x  0.5*x'*H*x + g'*x + sum_{soft c} (w_c*s_c + s_c^2/(2*k_c))
//! s.t.   lower <= x <= upper,   row_lower <= A*x <= row_upper
//! ```
//!
//! where `s_c >= 0` is the violation of soft constraint `c` (threshold
//! `w_c >= 0`, compliance `k_c > 0`). Equal bounds make an equality. The
//! constraints are the `n` variable bounds followed by the `m` rows of `A`.
//!
//! # Method (port of MuJoCo 4.1 `mju_QP`)
//!
//! This is a safe-Rust port of the dual active-set solver `mju_QP` in MuJoCo's
//! `src/engine/engine_util_solve.c` (reference checkout `73bdd95`,
//! Apache-2.0), itself in the Goldfarb–Idnani family. With `H = L*L'` and rows
//! `m_i = inv(L)*a_i`, the dual problem is
//! `min 0.5*lam'*K*lam + lin'*lam`, `K = M*M'`, over multipliers that are
//! nonnegative at upper bounds and nonpositive at lower bounds. A working set
//! of constraints holds with multipliers that minimize the dual; `K` restricted
//! to the working set is kept in Cholesky form, updated by appending rows and
//! by Givens rotations on removal. Each iteration either adds the most violated
//! constraint or, when a multiplier would leave its range, steps to the end of
//! the range and changes that constraint's state.
//!
//! - **Soft constraints.** The penalty `w*s + s^2/(2*k)` adds `k/2*(|lam|-w)^2`
//!   to the dual where `|lam| > w`. A soft constraint is *rigid* (held exactly,
//!   zero slack) while `|lam| <= w`, and *yields* beyond, with violation
//!   `s = k*(|lam| - w)`. Conflicting constraints therefore stay solvable while
//!   hard satisfaction is recovered exactly whenever the thresholds suffice.
//! - **Dependent constraints.** A rigid constraint linearly dependent on the
//!   working set is not appended; multipliers move along the direction that
//!   keeps the primal fixed until one reaches the end of its range, and if none
//!   does the constraints are infeasible ([`QpStatus::PrimalInfeasible`]).
//! - **Singular and zero Hessians.** A rank-deficient PSD `H` is solved as a
//!   sequence of proximal problems `H + prox*I`, `g - prox*center`, the center
//!   moving to each solution (and on along a curvature-free descent ray to the
//!   nearest bound) until the proximal gradient is negligible. A descent ray
//!   that meets no bound is reported as [`QpStatus::DualInfeasible`]. `H = 0`
//!   is a linear program, with the proximal weight scaled from `g` and the size
//!   of the center, and cut tenfold (to at most `1e-6` of that) after every
//!   round that changes no working-set member, so the curvature of yielding
//!   soft constraints converges superlinearly. No spurious singular-matrix
//!   refusal arises.
//! - **Determinism.** Plain sequential arithmetic (Rust never contracts into
//!   FMA). Ties in every ratio test resolve to the *smallest constraint index*
//!   (Bland-style); the violated constraint chosen is the first maximum in
//!   index order.
//!
//! # Deviations from the reference
//!
//! - Input is validated and refused loudly ([`QpError`]): non-finite data,
//!   asymmetric or indefinite `H`, crossed bounds (hard or soft), and positive
//!   thresholds on hard constraints. MuJoCo reads only the lower triangle and
//!   reports crossed bounds as infeasible; here crossed bounds are a refusal.
//! - A warm start also restores *yielding* soft constraints at their threshold
//!   (MuJoCo restarts them rigid) and reuses the previous solution as the first
//!   proximal center, so restarting from an optimal active set takes one pass
//!   and no working-set change.
//! - Every active-set pass refines the working-set solution by three steps
//!   of iterative refinement: the residuals of the (proximal) stationarity
//!   and of the working-set constraints are recomputed at `x` itself and the
//!   correction is solved with the existing factors. The proximal weight of a
//!   singular `H` is `1e-4*max|H_ii|` (MuJoCo `1e-6`). With MuJoCo's single
//!   solve and weight, a singular `H` loses up to `|g|/prox` in cancellation
//!   against the unconstrained proximal minimizer and the squared condition
//!   number of the dual system, leaving working-set constraints violated by up
//!   to `1e-2`; one refinement step at weight `1e-6` still left `4e-2`, and
//!   two steps at `1e-4` left `1.6e-10` on 1 of 3000 fresh random problems.
//! - Feasibility tolerances are `1e-12`/`4e-12` relative (MuJoCo `1e-9`/`1e-6`)
//!   and the proximal stopping tolerance `1e-12` (MuJoCo `1e-11`), so the
//!   solver's own acceptance sits below the `1e-10` KKT receipt it certifies:
//!   a genuinely violated dependent constraint is exchanged into the working
//!   set rather than ignored as rounding error.
//! - [`Cx::checkpoint`] is polled at every active-set pass.
//!
//! # Allocation
//!
//! All storage lives in a caller-owned [`QpWorkspace`] sized once for
//! `(n, m)`; [`solve_qp`] performs no heap allocation.
#![deny(unsafe_code)]
// Exact float equality is semantic here: `lo == hi` marks an equality
// constraint, and Bland tie-breaking resolves exactly equal ratios.
#![allow(clippy::float_cmp)]

use fs_exec::Cx;

#[cfg(test)]
mod tests;

/// A bound whose magnitude reaches this value is absent (MuJoCo `mjMAXVAL`).
///
/// Lower bounds `<= -QP_ABSENT_BOUND` (including `-inf`) and upper bounds
/// `>= QP_ABSENT_BOUND` (including `+inf`) are ignored. A lower bound
/// `>= QP_ABSENT_BOUND` or an upper bound `<= -QP_ABSENT_BOUND` is refused.
pub const QP_ABSENT_BOUND: f64 = 1e10;

// Tolerances of the reference implementation (double precision).
const FEASTOL: f64 = 1e-12; // relative constraint violation (reference: 1e-9)
const DEPTOL: f64 = 4e-12; // relative violation of a dependent constraint (reference: 1e-6)
const PIVOTTOL: f64 = 1e-10; // relative squared pivot of a dependent constraint
const MINPIVOT: f64 = 1e-14; // smallest relative squared pivot
const DIRTOL: f64 = 1e-10; // relative component of a direction that is rounding error
const SINGTOL: f64 = 1e-6; // relative squared pivot of a singular Hessian
const PROX: f64 = 1e-4; // relative weight of the proximal term (keeps cond*eps <= FEASTOL=1e-12; MuJoCo ref is 1e-6 with FEASTOL=1e-9)
const REFINE_STEPS: usize = 3; // iterative-refinement steps per active-set pass
const LPSHRINK: f64 = 0.1; // LP weight factor after a round with no working-set change
const LPSHRINKMIN: f64 = 1e-6; // smallest cumulative LP weight factor
const PROXTOL: f64 = 1e-12; // relative proximal gradient at convergence (reference: 1e-11)
const PROXSLOW: f64 = 1e-6; // relative proximal gradient accepted at the round limit
const XSCALE: f64 = 2.2e-7; // fraction of the size of x in the scale of a constraint
const ROUND: f64 = 2e-15; // relative rounding error of the difference of two points
const REFINE: f64 = 0.01; // relative squared pivot below which it is recomputed
const ITERBASE: usize = 100; // pass limit per proximal round: ITERBASE + ITERSCALE*(n+m)
const ITERSCALE: usize = 20;
const PROXITER: usize = 60; // maximum number of proximal rounds (reference: 50)
const MINVAL: f64 = 1e-15; // smallest denominator (MuJoCo `mjMINVAL`)
const MAXVAL: f64 = QP_ABSENT_BOUND;
const SYMTOL: f64 = 1e-12; // relative asymmetry of H that is refused

// Internal constraint states; a negative sign selects the lower bound.
const INACTIVE: i8 = 0;
const RIGID: i8 = 1; // holds, multiplier within the threshold
const RIGID_LOWER: i8 = -1;
const YIELD: i8 = 2; // violated, multiplier is threshold + excess
const YIELD_LOWER: i8 = -2;
const EQUALITY: i8 = 3; // equality holds, multiplier of either sign
const HELD: i8 = 4; // holds outside the working set, multiplier fixed at the threshold
const HELD_LOWER: i8 = -4;

const fn is_yield(state: i8) -> bool {
    state == YIELD || state == YIELD_LOWER
}

const fn is_held(state: i8) -> bool {
    state == HELD || state == HELD_LOWER
}

/// Tunable singularity and proximal-regularization options for [`solve_qp_configured`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QpOptions {
    /// Relative squared pivot threshold below which `H` is treated as singular
    /// and solved via proximal iteration (default `1e-6`).
    pub singular_tol: f64,
    /// Relative proximal regularization weight `prox = proximal_weight * hmax`
    /// applied when `H` is rank-deficient or ill-conditioned (default `1e-4`,
    /// keeping `cond(H + prox I) * eps_mach` inside `FEASTOL = 1e-12` across the
    /// 500-instance singular QP KKT battery; use [`Self::mujoco_reference`] for
    /// MuJoCo's `1e-6`).
    pub proximal_weight: f64,
    /// Maximum number of outer proximal re-centering rounds (default `60`).
    pub proximal_rounds: usize,
}

impl Default for QpOptions {
    fn default() -> Self {
        Self::conservative()
    }
}

impl QpOptions {
    /// MuJoCo `mju_QP` reference proximal weight (`singular_tol = 1e-6`,
    /// `proximal_weight = 1e-6`, `proximal_rounds = 60`).
    ///
    /// Note: MuJoCo pairs `1e-6` with `FEASTOL = 1e-9`; on larger ill-conditioned
    /// singular QPs (`n >= 40`) under `fs-solver`'s `FEASTOL = 1e-12`, prefer
    /// [`Self::default`] / [`Self::conservative`] (`1e-4`).
    #[must_use]
    pub const fn mujoco_reference() -> Self {
        Self {
            singular_tol: SINGTOL,
            proximal_weight: 1e-6,
            proximal_rounds: PROXITER,
        }
    }

    /// Default certified proximal preset (`proximal_weight = 1e-4`), keeping
    /// `cond(H + prox I) * eps_mach` compatible with `FEASTOL = 1e-12` across
    /// severely rank-deficient problems.
    #[must_use]
    pub const fn conservative() -> Self {
        Self {
            singular_tol: SINGTOL,
            proximal_weight: PROX,
            proximal_rounds: PROXITER,
        }
    }

    fn validate(self) -> Result<(), QpError> {
        if !self.singular_tol.is_finite() || self.singular_tol <= 0.0 {
            return Err(QpError::InvalidOptions {
                field: "singular_tol",
                value: self.singular_tol,
            });
        }
        if !self.proximal_weight.is_finite() || self.proximal_weight <= 0.0 {
            return Err(QpError::InvalidOptions {
                field: "proximal_weight",
                value: self.proximal_weight,
            });
        }
        if self.proximal_rounds == 0 {
            return Err(QpError::InvalidOptions {
                field: "proximal_rounds",
                value: 0.0,
            });
        }
        Ok(())
    }
}

/// Borrowed dense QP data. Build with [`QpProblem::new`] and the chained
/// setters; every optional array may be omitted.
///
/// Matrices are row-major. `hessian` is `n x n` and must be symmetric within
/// a relative `1e-12` (its lower triangle is used); `rows` is `m x n`, where
/// `m` is fixed by the [`QpWorkspace`]. `threshold` and `compliance` have one
/// entry per constraint, bounds first (`n + m`). A constraint is soft exactly
/// when its compliance is positive.
#[derive(Clone, Copy, Debug)]
pub struct QpProblem<'a> {
    /// Symmetric positive semidefinite Hessian `H`, `n*n`, row-major.
    pub hessian: &'a [f64],
    /// Linear term `g`, length `n` (defines `n`).
    pub linear: &'a [f64],
    /// Lower variable bounds, length `n`; `None` means all absent.
    pub lower: Option<&'a [f64]>,
    /// Upper variable bounds, length `n`; `None` means all absent.
    pub upper: Option<&'a [f64]>,
    /// Constraint matrix `A`, `m*n`, row-major (empty when `m = 0`).
    pub rows: &'a [f64],
    /// Lower row bounds, length `m`; `None` means all absent.
    pub row_lower: Option<&'a [f64]>,
    /// Upper row bounds, length `m`; `None` means all absent.
    pub row_upper: Option<&'a [f64]>,
    /// Multiplier thresholds `w >= 0`, length `n + m`; `None` means all zero.
    pub threshold: Option<&'a [f64]>,
    /// Compliances `k >= 0`, length `n + m`; `None` means all hard.
    pub compliance: Option<&'a [f64]>,
}

impl<'a> QpProblem<'a> {
    /// An unconstrained problem `min 0.5*x'*H*x + g'*x`.
    #[must_use]
    pub const fn new(hessian: &'a [f64], linear: &'a [f64]) -> Self {
        Self {
            hessian,
            linear,
            lower: None,
            upper: None,
            rows: &[],
            row_lower: None,
            row_upper: None,
            threshold: None,
            compliance: None,
        }
    }

    /// Set the variable bounds.
    #[must_use]
    pub const fn bounds(mut self, lower: Option<&'a [f64]>, upper: Option<&'a [f64]>) -> Self {
        self.lower = lower;
        self.upper = upper;
        self
    }

    /// Set the two-sided linear rows `row_lower <= A*x <= row_upper`.
    #[must_use]
    pub const fn constraints(
        mut self,
        rows: &'a [f64],
        row_lower: Option<&'a [f64]>,
        row_upper: Option<&'a [f64]>,
    ) -> Self {
        self.rows = rows;
        self.row_lower = row_lower;
        self.row_upper = row_upper;
        self
    }

    /// Set the soft-constraint law: per-constraint thresholds (`None`: zero)
    /// and compliances (`k > 0` soft, `k = 0` hard).
    #[must_use]
    pub const fn soft(mut self, threshold: Option<&'a [f64]>, compliance: &'a [f64]) -> Self {
        self.threshold = threshold;
        self.compliance = Some(compliance);
        self
    }

    /// Number of variables `n` (the length of the linear term).
    #[must_use]
    pub const fn variables(&self) -> usize {
        self.linear.len()
    }
}

/// The state of one constraint in an active set (input mask or result).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ConstraintActivity {
    /// Not in the active set; multiplier zero.
    #[default]
    Inactive,
    /// Holds at its lower bound (equalities report the multiplier's sign).
    AtLower,
    /// Holds at its upper bound (equalities report the multiplier's sign).
    AtUpper,
    /// Soft constraint violated below its lower bound.
    YieldingLower,
    /// Soft constraint violated above its upper bound.
    YieldingUpper,
}

impl ConstraintActivity {
    /// Whether the constraint is in the active set.
    #[must_use]
    pub const fn is_active(self) -> bool {
        !matches!(self, Self::Inactive)
    }

    /// Whether the constraint is a yielding soft constraint.
    #[must_use]
    pub const fn is_yielding(self) -> bool {
        matches!(self, Self::YieldingLower | Self::YieldingUpper)
    }

    /// Whether the activity selects the upper bound.
    #[must_use]
    pub const fn is_upper(self) -> bool {
        matches!(self, Self::AtUpper | Self::YieldingUpper)
    }
}

/// Per-constraint active-set mask, bounds first then rows (`n + m`).
///
/// After a solve it holds the result; before a [`QpStart::Warm`] solve it is
/// the initial working set (edit it through [`Self::as_mut_slice`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveSetState {
    activity: Vec<ConstraintActivity>,
}

impl ActiveSetState {
    /// Number of constraints covered.
    #[must_use]
    pub fn len(&self) -> usize {
        self.activity.len()
    }

    /// Whether the mask covers no constraints.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.activity.is_empty()
    }

    /// The per-constraint activities.
    #[must_use]
    pub fn as_slice(&self) -> &[ConstraintActivity] {
        &self.activity
    }

    /// Mutable access to the activities (length is fixed).
    pub fn as_mut_slice(&mut self) -> &mut [ConstraintActivity] {
        &mut self.activity
    }

    /// Mark every constraint inactive.
    pub fn clear(&mut self) {
        self.activity.fill(ConstraintActivity::Inactive);
    }

    /// Number of active constraints.
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.activity.iter().filter(|a| a.is_active()).count()
    }

    /// Copy another mask of the same length without allocating.
    pub fn copy_from(&mut self, other: &Self) -> Result<(), QpError> {
        if other.len() != self.len() {
            return Err(QpError::Shape {
                field: "active set",
                expected: self.len(),
                found: other.len(),
            });
        }
        self.activity.copy_from_slice(&other.activity);
        Ok(())
    }
}

/// How [`solve_qp`] initializes its working set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QpStart {
    /// Empty working set; proximal center at the origin.
    Cold,
    /// Working set from the workspace's [`ActiveSetState`] (independent
    /// constraints are added, dependent ones skipped); proximal center at the
    /// workspace's stored solution (zero in a fresh workspace).
    Warm,
}

/// Outcome class of a solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QpStatus {
    /// The optimality conditions hold within the solver's tolerances.
    Optimal,
    /// The hard constraints admit no point (the dual is unbounded).
    PrimalInfeasible,
    /// The objective decreases without bound on the feasible set.
    DualInfeasible,
    /// The pass or proximal-round limit was reached first.
    MaxIterations,
    /// [`Cx`] cancellation was observed at an active-set pass.
    Cancelled,
}

/// Independently recomputed optimality residuals, from the problem data and
/// the reported solution and multipliers (the definitions of MuJoCo's own
/// `QPTest::Residual` oracle, split by condition).
///
/// With `lam` the multipliers and `a_c` the constraint rows (unit vectors for
/// bounds), `s_c = k_c*max(0, |lam_c| - w_c)` the slack permitted by the
/// multiplier:
///
/// - `dual`: `|H*x + g + sum_c lam_c*a_c|_2 / (1 + |g|_2)`.
/// - `primal`: largest violation of `lo_c <= a_c'x <= hi_c`, relaxed by `s_c`
///   on the multiplier's side, divided by `|a_c|_2 + |a_c'x|`.
/// - `complementarity`: for `lam_c > 0` the distance `|a_c'x - hi_c - s_c|`,
///   for `lam_c < 0` the distance `|a_c'x - lo_c + s_c|`, divided by
///   `|a_c|_2 + |bound| + s_c`; infinite for a multiplier on an absent bound or
///   a yielding hard constraint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QpResiduals {
    /// Relative primal feasibility residual.
    pub primal: f64,
    /// Relative dual stationarity residual.
    pub dual: f64,
    /// Relative complementarity residual.
    pub complementarity: f64,
}

impl QpResiduals {
    /// Largest of the three residuals.
    #[must_use]
    pub fn max(&self) -> f64 {
        self.primal.max(self.dual).max(self.complementarity)
    }
}

/// Typed receipt of a solve. The slices borrow the workspace.
///
/// For any status other than [`QpStatus::Optimal`] the slices hold the primal
/// point of the current multipliers, which is not a solution.
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct QpReport<'w> {
    /// Outcome class.
    pub status: QpStatus,
    /// Active-set passes over all proximal rounds (each polls [`Cx`]).
    pub iterations: usize,
    /// Passes that changed the working set (zero for a restart from an
    /// optimal active set).
    pub active_set_changes: usize,
    /// Proximal center moves (zero when `H` is positive definite).
    pub proximal_rounds: usize,
    /// Constraints in the active set, including held soft constraints.
    pub active_count: usize,
    /// `0.5*x'Hx + g'x` plus the soft penalty of the actual violations.
    pub objective: f64,
    /// Independently recomputed KKT residuals.
    pub residuals: QpResiduals,
    /// Primal point `x`, length `n`.
    pub solution: &'w [f64],
    /// Multipliers, bounds first (`n + m`); positive at upper bounds.
    pub multipliers: &'w [f64],
    /// Soft slack `k_c*(|lam_c| - w_c)` of yielding constraints, exactly zero
    /// for every other constraint (`n + m`).
    pub slack: &'w [f64],
    /// Resulting active set (restart from it with [`QpStart::Warm`]).
    pub active_set: &'w ActiveSetState,
}

impl QpReport<'_> {
    /// Whether the status is [`QpStatus::Optimal`].
    #[must_use]
    pub fn is_optimal(&self) -> bool {
        self.status == QpStatus::Optimal
    }
}

/// Refusals: no solve is attempted and the workspace outputs are untouched.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum QpError {
    /// `n = 0`: a problem needs at least one variable.
    NoVariables,
    /// An array has the wrong length.
    Shape {
        /// The offending field.
        field: &'static str,
        /// Required length.
        expected: usize,
        /// Supplied length.
        found: usize,
    },
    /// The workspace was sized for a different problem.
    WorkspaceShape {
        /// Problem variables.
        variables: usize,
        /// Workspace variables.
        workspace_variables: usize,
        /// Workspace rows (the row count of every problem it solves).
        workspace_rows: usize,
    },
    /// Workspace dimensions overflow `usize` arithmetic.
    TooLarge {
        /// Requested variables.
        variables: usize,
        /// Requested rows.
        rows: usize,
    },
    /// A NaN or infinite entry where a finite value is required.
    NonFinite {
        /// The offending field.
        field: &'static str,
        /// Flat index into that field.
        index: usize,
    },
    /// `H[row][column]` and `H[column][row]` differ beyond `1e-12` relative.
    AsymmetricHessian {
        /// Row of the lower-triangle entry.
        row: usize,
        /// Column of the lower-triangle entry.
        column: usize,
    },
    /// `H` has a negative eigenvalue beyond rounding error.
    IndefiniteHessian,
    /// A lower bound `>= QP_ABSENT_BOUND` or upper bound `<= -QP_ABSENT_BOUND`.
    InvalidBound {
        /// Constraint index (bounds first).
        constraint: usize,
        /// The bound value.
        value: f64,
    },
    /// `lower > upper` on a constraint (hard or soft).
    CrossedBounds {
        /// Constraint index (bounds first).
        constraint: usize,
        /// Effective lower bound.
        lower: f64,
        /// Effective upper bound.
        upper: f64,
    },
    /// Threshold or compliance negative/non-finite, or a positive threshold on
    /// a hard (zero-compliance) constraint.
    InvalidSoftness {
        /// Constraint index (bounds first).
        constraint: usize,
        /// Supplied threshold.
        threshold: f64,
        /// Supplied compliance.
        compliance: f64,
    },
    /// Solver tolerance or round limit in [`QpOptions`] is non-finite or non-positive.
    InvalidOptions {
        /// The offending option field.
        field: &'static str,
        /// Supplied value.
        value: f64,
    },
}

impl core::fmt::Display for QpError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "dense QP refused: {self:?}")
    }
}

impl std::error::Error for QpError {}

/// Caller-owned storage for [`solve_qp`], sized once for `n` variables and
/// `m` rows; it also holds the outputs and the warm-start active set.
#[derive(Clone, Debug)]
pub struct QpWorkspace {
    n: usize,
    m: usize,
    factor: Vec<f64>,       // L, Cholesky factor of H + prox*I            (n x n)
    basis: Vec<f64>,        // M, rows inv(L)*a of the working set         (kmax x n)
    gram: Vec<f64>,         // C, Cholesky factor of K = M*M' + compliance (kmax x kmax)
    y: Vec<f64>,            // scratch                                     (kmax)
    p: Vec<f64>,            // scratch                                     (kmax)
    d: Vec<f64>,            // scratch                                     (kmax)
    x0: Vec<f64>,           // unconstrained minimizer                     (n)
    row: Vec<f64>,          // scratch row                                 (n)
    r: Vec<f64>,            // scratch                                     (n)
    z: Vec<f64>,            // scratch row                                 (n)
    fixed: Vec<f64>,        // sum of threshold*inv(L)*a, held/yielding    (n)
    center: Vec<f64>,       // proximal center                             (n)
    values: Vec<f64>,       // constraint values at x0                     (n + m)
    norm: Vec<f64>,         // row norms, negative: ignored                (n + m)
    lam: Vec<f64>,          // multipliers, excess if yielding             (n + m)
    state: Vec<i8>,         // constraint states                           (n + m)
    members: Vec<usize>,    // working set                                (kmax)
    solution: Vec<f64>,     // output x                                    (n)
    multipliers: Vec<f64>,  // output multipliers                       (n + m)
    slack: Vec<f64>,        // output soft slack                           (n + m)
    active: ActiveSetState, // output / warm-start mask                (n + m)
}

impl QpWorkspace {
    /// Allocate every buffer for `variables` (`n >= 1`) and `rows` (`m`).
    pub fn new(variables: usize, rows: usize) -> Result<Self, QpError> {
        if variables == 0 {
            return Err(QpError::NoVariables);
        }
        let too_large = QpError::TooLarge { variables, rows };
        let nc = variables.checked_add(rows).ok_or(too_large)?;
        let nn = variables.checked_mul(variables).ok_or(too_large)?;
        let kn = nc.checked_mul(variables).ok_or(too_large)?;
        let kk = nc.checked_mul(nc).ok_or(too_large)?;
        nn.checked_add(kn)
            .and_then(|s| s.checked_add(kk))
            .and_then(|s| s.checked_mul(core::mem::size_of::<f64>()))
            .filter(|&bytes| bytes <= isize::MAX.unsigned_abs())
            .ok_or(too_large)?;
        Ok(Self {
            n: variables,
            m: rows,
            factor: vec![0.0; nn],
            basis: vec![0.0; kn],
            gram: vec![0.0; kk],
            y: vec![0.0; nc],
            p: vec![0.0; nc],
            d: vec![0.0; nc],
            x0: vec![0.0; variables],
            row: vec![0.0; variables],
            r: vec![0.0; variables],
            z: vec![0.0; variables],
            fixed: vec![0.0; variables],
            center: vec![0.0; variables],
            values: vec![0.0; nc],
            norm: vec![0.0; nc],
            lam: vec![0.0; nc],
            state: vec![INACTIVE; nc],
            members: vec![0; nc],
            solution: vec![0.0; variables],
            multipliers: vec![0.0; nc],
            slack: vec![0.0; nc],
            active: ActiveSetState {
                activity: vec![ConstraintActivity::Inactive; nc],
            },
        })
    }

    /// Number of variables `n`.
    #[must_use]
    pub const fn variables(&self) -> usize {
        self.n
    }

    /// Number of rows `m`.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.m
    }

    /// Number of constraints `n + m`.
    #[must_use]
    pub const fn constraints(&self) -> usize {
        self.n + self.m
    }

    /// Solution of the last solve (zero in a fresh workspace).
    #[must_use]
    pub fn solution(&self) -> &[f64] {
        &self.solution
    }

    /// Multipliers of the last solve.
    #[must_use]
    pub fn multipliers(&self) -> &[f64] {
        &self.multipliers
    }

    /// Soft slack of the last solve.
    #[must_use]
    pub fn slack(&self) -> &[f64] {
        &self.slack
    }

    /// Active set of the last solve, or the edited warm-start mask.
    #[must_use]
    pub const fn active_set(&self) -> &ActiveSetState {
        &self.active
    }

    /// Edit the warm-start mask read by [`QpStart::Warm`].
    pub fn active_set_mut(&mut self) -> &mut ActiveSetState {
        &mut self.active
    }
}

/// Solve the dense convex QP `problem` in `workspace`.
///
/// Returns a [`QpReport`] for every completed attempt (including infeasible,
/// unbounded, iteration-limited and cancelled ones, distinguished by
/// [`QpReport::status`]); returns a [`QpError`] refusal, with the workspace
/// outputs untouched, for malformed input or an indefinite Hessian. No heap
/// allocation is performed.
pub fn solve_qp<'w>(
    problem: &QpProblem<'_>,
    workspace: &'w mut QpWorkspace,
    start: QpStart,
    cx: &Cx<'_>,
) -> Result<QpReport<'w>, QpError> {
    solve_qp_configured(problem, workspace, start, QpOptions::default(), cx)
}

/// Solve the dense convex QP `problem` in `workspace` using explicit [`QpOptions`].
///
/// Behaves identically to [`solve_qp`] while allowing callers to tune
/// `singular_tol`, `proximal_weight`, and `proximal_rounds` without manually
/// inflating the Hessian diagonal.
pub fn solve_qp_configured<'w>(
    problem: &QpProblem<'_>,
    workspace: &'w mut QpWorkspace,
    start: QpStart,
    options: QpOptions,
    cx: &Cx<'_>,
) -> Result<QpReport<'w>, QpError> {
    options.validate()?;
    let view = validate(problem, workspace)?;
    let run = {
        let mut engine = Engine::new(view, &mut *workspace, options);
        let curvature = engine.factorize()?;
        engine.run(start, curvature, cx)
    };
    let (residuals, objective) = evaluate(&view, workspace);
    let out: &'w QpWorkspace = workspace;
    Ok(QpReport {
        status: run.status,
        iterations: run.iterations,
        active_set_changes: run.changes,
        proximal_rounds: run.proximal_rounds,
        active_count: run.active_count,
        objective,
        residuals,
        solution: &out.solution,
        multipliers: &out.multipliers,
        slack: &out.slack,
        active_set: &out.active,
    })
}

/// Validated read-only view of the problem.
#[derive(Clone, Copy)]
struct View<'p> {
    n: usize,
    m: usize,
    h: &'p [f64],
    g: &'p [f64],
    lower: Option<&'p [f64]>,
    upper: Option<&'p [f64]>,
    a: &'p [f64],
    row_lower: Option<&'p [f64]>,
    row_upper: Option<&'p [f64]>,
    threshold: Option<&'p [f64]>,
    compliance: Option<&'p [f64]>,
}

impl<'p> View<'p> {
    fn soft(&self, c: usize) -> bool {
        self.compliance.is_some_and(|k| k[c] > 0.0)
    }

    fn compliance(&self, c: usize) -> f64 {
        self.compliance.map_or(0.0, |k| k[c])
    }

    fn threshold(&self, c: usize) -> f64 {
        self.threshold.map_or(0.0, |w| w[c])
    }

    fn row(&self, j: usize) -> &'p [f64] {
        &self.a[j * self.n..(j + 1) * self.n]
    }

    /// Effective bounds of constraint `c`; absent bounds are `-/+MAXVAL`.
    fn bounds(&self, c: usize) -> (f64, f64) {
        let (lower, upper, i) = if c < self.n {
            (self.lower, self.upper, c)
        } else {
            (self.row_lower, self.row_upper, c - self.n)
        };
        let lo = lower.map_or(-MAXVAL, |v| v[i].max(-MAXVAL));
        let hi = upper.map_or(MAXVAL, |v| v[i].min(MAXVAL));
        (lo, hi)
    }

    /// Value of constraint `c` at `x` and the sum of the magnitudes of its terms.
    fn value(&self, c: usize, x: &[f64]) -> (f64, f64) {
        if c < self.n {
            return (x[c], x[c].abs());
        }
        let mut val = 0.0;
        let mut mag = 0.0;
        for (a, xi) in self.row(c - self.n).iter().zip(x) {
            let term = a * xi;
            val += term;
            mag += term.abs();
        }
        (val, mag)
    }

    /// Proximal weight of a linear program for which a step `g/prox` has `size`.
    fn weight(&self, size: f64) -> f64 {
        let gmax = self.g.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        if gmax > 0.0 && size > 0.0 {
            gmax / size
        } else {
            1.0
        }
    }

    /// Largest distance of a bound from the origin, zero without bounds.
    fn bound_size(&self) -> f64 {
        let mut size = 0.0_f64;
        for c in 0..self.n + self.m {
            let (lo, hi) = self.bounds(c);
            let norm = if c < self.n {
                1.0
            } else {
                let row = self.row(c - self.n);
                sqrt(crate::dot(row, row))
            };
            if norm == 0.0 {
                continue;
            }
            if hi < MAXVAL {
                size = size.max(hi.abs() / norm);
            }
            if lo > -MAXVAL {
                size = size.max(lo.abs() / norm);
            }
        }
        size
    }
}

fn shape(field: &'static str, expected: usize, found: usize) -> Result<(), QpError> {
    if expected == found {
        Ok(())
    } else {
        Err(QpError::Shape {
            field,
            expected,
            found,
        })
    }
}

fn finite(field: &'static str, values: &[f64]) -> Result<(), QpError> {
    // One pass without an early exit, which vectorizes; the first offending index is searched for
    // only on a refusal.
    if values.iter().fold(true, |all, v| all & v.is_finite()) {
        return Ok(());
    }
    match values.iter().position(|v| !v.is_finite()) {
        Some(index) => Err(QpError::NonFinite { field, index }),
        None => Ok(()),
    }
}

#[allow(clippy::too_many_lines)]
fn validate<'p>(problem: &QpProblem<'p>, workspace: &QpWorkspace) -> Result<View<'p>, QpError> {
    let n = problem.linear.len();
    if n == 0 {
        return Err(QpError::NoVariables);
    }
    if n != workspace.n {
        return Err(QpError::WorkspaceShape {
            variables: n,
            workspace_variables: workspace.n,
            workspace_rows: workspace.m,
        });
    }
    let m = workspace.m;
    let nc = n + m;
    shape("hessian", n * n, problem.hessian.len())?;
    shape("rows", m * n, problem.rows.len())?;
    for (field, values, len) in [
        ("lower", problem.lower, n),
        ("upper", problem.upper, n),
        ("row_lower", problem.row_lower, m),
        ("row_upper", problem.row_upper, m),
        ("threshold", problem.threshold, nc),
        ("compliance", problem.compliance, nc),
    ] {
        if let Some(values) = values {
            shape(field, len, values.len())?;
        }
    }
    finite("hessian", problem.hessian)?;
    finite("linear", problem.linear)?;
    finite("rows", problem.rows)?;
    for (field, values) in [
        ("threshold", problem.threshold),
        ("compliance", problem.compliance),
    ] {
        if let Some(values) = values {
            finite(field, values)?;
        }
    }
    let view = View {
        n,
        m,
        h: problem.hessian,
        g: problem.linear,
        lower: problem.lower,
        upper: problem.upper,
        a: problem.rows,
        row_lower: problem.row_lower,
        row_upper: problem.row_upper,
        threshold: problem.threshold,
        compliance: problem.compliance,
    };
    for c in 0..nc {
        let (lower, upper, i) = if c < n {
            (problem.lower, problem.upper, c)
        } else {
            (problem.row_lower, problem.row_upper, c - n)
        };
        let raw_lo = lower.map_or(f64::NEG_INFINITY, |v| v[i]);
        let raw_hi = upper.map_or(f64::INFINITY, |v| v[i]);
        if raw_lo.is_nan() {
            return Err(QpError::NonFinite {
                field: if c < n { "lower" } else { "row_lower" },
                index: i,
            });
        }
        if raw_hi.is_nan() {
            return Err(QpError::NonFinite {
                field: if c < n { "upper" } else { "row_upper" },
                index: i,
            });
        }
        if raw_lo >= MAXVAL {
            return Err(QpError::InvalidBound {
                constraint: c,
                value: raw_lo,
            });
        }
        if raw_hi <= -MAXVAL {
            return Err(QpError::InvalidBound {
                constraint: c,
                value: raw_hi,
            });
        }
        let (lo, hi) = view.bounds(c);
        if lo > hi {
            return Err(QpError::CrossedBounds {
                constraint: c,
                lower: lo,
                upper: hi,
            });
        }
        let w = view.threshold(c);
        let k = view.compliance(c);
        if w < 0.0 || k < 0.0 || (w > 0.0 && k == 0.0) {
            return Err(QpError::InvalidSoftness {
                constraint: c,
                threshold: w,
                compliance: k,
            });
        }
    }
    let h = problem.hessian;
    for i in 0..n {
        for j in 0..i {
            let lower = h[i * n + j];
            let upper = h[j * n + i];
            let scale = h[i * n + i]
                .abs()
                .max(h[j * n + j].abs())
                .max(lower.abs())
                .max(upper.abs());
            if (lower - upper).abs() > SYMTOL * scale {
                return Err(QpError::AsymmetricHessian { row: i, column: j });
            }
        }
    }
    Ok(view)
}

fn sqrt(v: f64) -> f64 {
    fs_math::det::sqrt(v)
}

/// `v` limited to `[lo, hi]` without panicking (MuJoCo `mju_clip`).
fn clip(v: f64, lo: f64, hi: f64) -> f64 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

/// `y += x*s`.
fn axpy(y: &mut [f64], x: &[f64], s: f64) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += xi * s;
    }
}

/// `out = H*x` reading only the lower triangle of `H`.
fn sym_mul(h: &[f64], n: usize, x: &[f64], out: &mut [f64]) {
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..=i {
            s += h[i * n + j] * x[j];
        }
        for j in i + 1..n {
            s += h[j * n + i] * x[j];
        }
        out[i] = s;
    }
}

/// In-place lower Cholesky of the lower triangle of `mat` (`n x n`). A pivot
/// below `mindiag` (or NaN) is replaced by `mindiag` with its column cleared;
/// returns the number of pivots that were not replaced.
fn chol_factor(mat: &mut [f64], n: usize, mindiag: f64) -> usize {
    let mut rank = n;
    for j in 0..n {
        let mut tmp = mat[j * n + j];
        if j > 0 {
            tmp -= crate::dot(&mat[j * n..j * n + j], &mat[j * n..j * n + j]);
        }
        let deficient = !(tmp >= mindiag);
        if deficient {
            tmp = mindiag;
        }
        let pivot = sqrt(tmp);
        mat[j * n + j] = pivot;
        if deficient {
            for i in j + 1..n {
                mat[i * n + j] = 0.0;
            }
            rank -= 1;
            continue;
        }
        let inv = 1.0 / pivot;
        for i in j + 1..n {
            let (head, tail) = mat.split_at_mut(i * n);
            let rj = &head[j * n..j * n + j];
            let ri = &mut tail[..n];
            let s = crate::dot(&ri[..j], rj);
            ri[j] = (ri[j] - s) * inv;
        }
    }
    rank
}

/// Solve `L*v = v` with the lower factor `l` (`n x n`).
fn lower_solve(l: &[f64], n: usize, v: &mut [f64]) {
    for i in 0..n {
        let s = crate::dot(&l[i * n..i * n + i], &v[..i]);
        v[i] = (v[i] - s) / l[i * n + i];
    }
}

/// Solve `L'*v = v` with the lower factor `l` (`n x n`).
fn lower_transpose_solve(l: &[f64], n: usize, v: &mut [f64]) {
    for i in (0..n).rev() {
        v[i] /= l[i * n + i];
        let vi = v[i];
        if i > 0 && vi != 0.0 {
            axpy(&mut v[..i], &l[i * n..i * n + i], -vi);
        }
    }
}

/// Solve `L*L'*v = v` with the lower factor `l` (`n x n`).
fn chol_solve(l: &[f64], n: usize, v: &mut [f64]) {
    lower_solve(l, n, v);
    lower_transpose_solve(l, n, v);
}

/// `v = inv(K)*v` with `K = C*C'` restricted to the first `k` working-set rows
/// (`C` has leading dimension `kmax`); only the backward half if
/// `transpose_only`.
fn gram_solve(c: &[f64], kmax: usize, k: usize, v: &mut [f64], transpose_only: bool) {
    if !transpose_only {
        for i in 0..k {
            if i > 0 {
                let s = crate::dot(&c[i * kmax..i * kmax + i], &v[..i]);
                v[i] -= s;
            }
            v[i] /= c[i * (kmax + 1)];
        }
    }
    for i in (0..k).rev() {
        v[i] /= c[i * (kmax + 1)];
        let vi = v[i];
        if i > 0 && vi != 0.0 {
            axpy(&mut v[..i], &c[i * kmax..i * kmax + i], -vi);
        }
    }
}

/// Which `n`-vector of the workspace holds a constraint row.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Buf {
    Row,
    Z,
}

/// What ends a step of [`Engine::add`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum Limit {
    /// No end: the dual is unbounded and the constraints are infeasible.
    Unbounded,
    /// The dual minimum along the direction: add with a small pivot.
    Minimum,
    /// The added multiplier reaches the end of its range.
    Added,
    /// A working-set multiplier at this position reaches the end of its range.
    Member(usize),
}

/// Result of a descent-ray probe from the current point.
#[derive(Clone, Copy, PartialEq)]
enum Ray {
    /// The step has curvature or does not decrease the objective.
    None,
    /// Distance to the nearest approached bound, its constraint and side.
    Blocked {
        step: f64,
        block: usize,
        upper: bool,
    },
    /// No bound is approached: the objective is unbounded.
    Unbounded,
}

/// Curvature summary from [`Engine::factorize`].
#[derive(Clone, Copy)]
struct Curvature {
    hmax: f64,
    linear: bool,
}

struct RunOutcome {
    status: QpStatus,
    iterations: usize,
    changes: usize,
    proximal_rounds: usize,
    active_count: usize,
}

struct Engine<'p, 'w> {
    p: View<'p>,
    w: &'w mut QpWorkspace,
    opts: QpOptions,
    n: usize,
    nc: usize,
    kmax: usize,
    prox: f64,
    cond: f64,
    nact: usize,
    nrigid: usize,
    nfixed: usize,
    pivot2: f64,
}

impl<'p, 'w> Engine<'p, 'w> {
    fn new(p: View<'p>, w: &'w mut QpWorkspace, opts: QpOptions) -> Self {
        let nc = p.n + p.m;
        Self {
            p,
            w,
            opts,
            n: p.n,
            nc,
            kmax: nc,
            prox: 0.0,
            cond: 1.0,
            nact: 0,
            nrigid: 0,
            nfixed: 0,
            pivot2: 0.0,
        }
    }

    /// Factor `H` (or `H + prox*I`, or `sqrt(prox)*I` for `H = 0`).
    fn factorize(&mut self) -> Result<Curvature, QpError> {
        let n = self.n;
        let h = self.p.h;
        let mut hmax = 0.0_f64;
        let mut linear = true;
        let l = &mut self.w.factor;
        for i in 0..n {
            // The lower triangle copied and the rest zeroed, row by row (a copy and a fill, not a
            // select per entry).
            l[i * n..=i * n + i].copy_from_slice(&h[i * n..=i * n + i]);
            l[i * n + i + 1..(i + 1) * n].fill(0.0);
            hmax = hmax.max(h[i * n + i]);
            linear = linear && h[i * n..=i * n + i].iter().all(|&v| v == 0.0);
        }
        let mut rank = if hmax > 0.0 {
            chol_factor(l, n, self.opts.singular_tol * hmax)
        } else {
            0
        };

        // Singular H, or a pivot below the proximal weight: add a proximal
        // term, iterated to convergence.
        if rank < n && hmax > 0.0 {
            self.prox = self.opts.proximal_weight * hmax;
            for i in 0..n {
                for j in 0..=i {
                    l[i * n + j] = h[i * n + j];
                }
                l[i * n + i] += self.prox;
            }
            // Pivots of a PSD H are now at least prox, up to rounding error.
            rank = chol_factor(l, n, self.prox / 2.0);
        }

        // Linear program: the first step is as long as the largest bound distance.
        if linear {
            self.prox = self.p.weight(self.p.bound_size());
            l.fill(0.0);
            let root = sqrt(self.prox);
            for i in 0..n {
                l[i * n + i] = root;
            }
            rank = n;
        }

        // Condition number of the factorized Hessian, from the squared pivots.
        let mut pivot_min = l[0] * l[0];
        let mut pivot_max = pivot_min;
        for i in 1..n {
            let pivot = l[i * n + i] * l[i * n + i];
            pivot_min = pivot_min.min(pivot);
            pivot_max = pivot_max.max(pivot);
        }
        self.cond = if pivot_min > 0.0 {
            pivot_max / pivot_min
        } else {
            1.0
        };
        if rank < n {
            return Err(QpError::IndefiniteHessian);
        }
        Ok(Curvature { hmax, linear })
    }

    /// Finite lower/upper multiplier bounds of constraint `c` in `state` (`None` = unbounded).
    fn range(&self, c: usize, state: i8) -> (Option<f64>, Option<f64>) {
        let w = self.p.threshold(c);
        let soft = self.p.soft(c);
        match state {
            EQUALITY => {
                if soft {
                    (Some(-w), Some(w))
                } else {
                    (None, None)
                }
            }
            RIGID => (Some(0.0), soft.then_some(w)),
            RIGID_LOWER => (soft.then_some(-w), Some(0.0)),
            YIELD => (Some(0.0), None),
            _ => (None, Some(0.0)),
        }
    }

    /// Linear term of the dual objective at working-set position `i`.
    fn linear_term(&self, i: usize) -> f64 {
        let c = self.w.members[i];
        let (lo, hi) = self.p.bounds(c);
        let mut lin = (if self.w.state[c] > 0 { hi } else { lo }) - self.w.values[c];
        if self.nfixed > 0 {
            let n = self.n;
            lin += crate::dot(&self.w.basis[i * n..(i + 1) * n], &self.w.fixed);
        }
        lin
    }

    /// `buf = inv(L)*a_c`.
    fn row_into(&mut self, c: usize, buf: Buf) {
        let n = self.n;
        let l = &self.w.factor;
        let row = match buf {
            Buf::Row => &mut self.w.row,
            Buf::Z => &mut self.w.z,
        };
        let start = if c < n {
            row.fill(0.0);
            row[c] = 1.0;
            c
        } else {
            row.copy_from_slice(self.p.row(c - n));
            0
        };
        for i in start..n {
            if i > start {
                let s = crate::dot(&l[i * n + start..i * n + i], &row[start..i]);
                row[i] -= s;
            }
            row[i] /= l[i * n + i];
        }
    }

    /// Append constraint `c` in `state` with row `src`; false if dependent
    /// and not forced (then `y = inv(C)*M*row` and `pivot2` are set).
    fn append(&mut self, c: usize, state: i8, src: Buf, force: bool) -> bool {
        let n = self.n;
        let k = self.nact;
        let kmax = self.kmax;
        debug_assert!(k < kmax, "working set capacity");
        let yielding = is_yield(state);
        let p = self.p;
        let w = &mut *self.w;
        let row: &[f64] = match src {
            Buf::Row => &w.row,
            Buf::Z => &w.z,
        };

        // Diagonal of K.
        let mut diag = crate::dot(row, row);
        if yielding {
            diag += p.compliance(c);
        }

        // y = inv(C)*M*row.
        for i in 0..k {
            let mut yi = crate::dot(&w.basis[i * n..(i + 1) * n], row);
            if i > 0 {
                yi -= crate::dot(&w.gram[i * kmax..i * kmax + i], &w.y[..i]);
            }
            w.y[i] = yi / w.gram[i * (kmax + 1)];
        }

        // Squared pivot.
        let mut pivot2 = diag - crate::dot(&w.y[..k], &w.y[..k]);

        // Small pivot: recompute without cancellation,
        // pivot2 = min_p |row - M'*p|^2 + p'*D*p (D: compliances of yielding
        // members), minimizer p = inv(K)*M*row with one refinement step.
        if k > 0 && pivot2 < REFINE * diag {
            w.p[..k].copy_from_slice(&w.y[..k]);
            gram_solve(&w.gram, kmax, k, &mut w.p[..k], true);
            for pass in 0..2 {
                w.r.copy_from_slice(row);
                pivot2 = if yielding { p.compliance(c) } else { 0.0 };
                for i in 0..k {
                    axpy(&mut w.r, &w.basis[i * n..(i + 1) * n], -w.p[i]);
                    let member = w.members[i];
                    if is_yield(w.state[member]) {
                        pivot2 += p.compliance(member) * w.p[i] * w.p[i];
                    }
                }
                pivot2 += crate::dot(&w.r, &w.r);

                // Refine: p += inv(K)*(M*r - D*p).
                if pass == 0 {
                    for i in 0..k {
                        let mut di = crate::dot(&w.basis[i * n..(i + 1) * n], &w.r);
                        let member = w.members[i];
                        if is_yield(w.state[member]) {
                            di -= p.compliance(member) * w.p[i];
                        }
                        w.d[i] = di;
                    }
                    gram_solve(&w.gram, kmax, k, &mut w.d[..k], false);
                    for i in 0..k {
                        w.p[i] += w.d[i];
                    }
                }
            }
        }
        self.pivot2 = pivot2;

        // Dependent if the pivot is relatively small or n constraints already
        // hold, unless yielding.
        if !yielding && !force && (pivot2 <= PIVOTTOL * diag || self.nrigid >= n) {
            return false;
        }
        pivot2 = pivot2.max(MINPIVOT * diag);
        if pivot2 <= 0.0 {
            pivot2 = MINVAL;
        }

        // Append the row to M and C, update the working set.
        let row: &[f64] = match src {
            Buf::Row => &w.row,
            Buf::Z => &w.z,
        };
        w.basis[k * n..(k + 1) * n].copy_from_slice(row);
        w.gram[k * kmax..k * kmax + k].copy_from_slice(&w.y[..k]);
        w.gram[k * (kmax + 1)] = sqrt(pivot2);
        w.members[k] = c;
        w.state[c] = state;
        self.nact += 1;
        if !yielding {
            self.nrigid += 1;
        }
        true
    }

    /// Remove working-set position `pos`, restoring the triangular factor with
    /// Givens rotations.
    fn remove(&mut self, pos: usize) {
        let n = self.n;
        let k = self.nact;
        let kmax = self.kmax;
        let w = &mut *self.w;
        let c = w.members[pos];
        if !is_yield(w.state[c]) {
            self.nrigid -= 1;
        }
        w.state[c] = INACTIVE;

        // Shift up rows below pos; row i gains a superdiagonal element.
        for i in pos..k - 1 {
            w.members[i] = w.members[i + 1];
            w.basis.copy_within((i + 1) * n..(i + 2) * n, i * n);
            w.gram
                .copy_within((i + 1) * kmax..(i + 1) * kmax + i + 2, i * kmax);
        }

        // Restore lower-triangular form with rotations of columns (i, i+1).
        let g = &mut w.gram;
        for i in pos..k - 1 {
            let a = g[i * kmax + i];
            let b = g[i * kmax + i + 1];
            let r = sqrt(a * a + b * b);
            if r < MINVAL {
                g[i * kmax + i] = MINVAL;
                continue;
            }
            let cs = a / r;
            let sn = b / r;
            g[i * kmax + i] = r;
            for j in i + 1..k - 1 {
                let u = g[j * kmax + i];
                let v = g[j * kmax + i + 1];
                g[j * kmax + i] = cs * u + sn * v;
                g[j * kmax + i + 1] = cs * v - sn * u;
            }
        }
        self.nact -= 1;
    }

    /// Add a fixed multiplier `lam` with row `src` to (`count = 1`) or remove
    /// it from (`count = -1`) the fixed sum.
    fn fix(&mut self, src: Buf, lam: f64, count: i32) {
        self.nfixed = self.nfixed.wrapping_add_signed(count as isize);
        let w = &mut *self.w;
        if self.nfixed > 0 {
            let row: &[f64] = match src {
                Buf::Row => &w.row,
                Buf::Z => &w.z,
            };
            axpy(&mut w.fixed, row, f64::from(count) * lam);
        } else {
            // Nothing fixed: clear accumulated rounding error.
            w.fixed.fill(0.0);
        }
    }

    /// The multiplier at position `pos` reached the lower or upper end of its
    /// range: change the state of its constraint.
    fn transition(&mut self, pos: usize, upper: bool) {
        let n = self.n;
        let c = self.w.members[pos];
        let state = self.w.state[c];
        let w = self.p.threshold(c);
        let (lo, hi) = self.p.bounds(c);
        let equality = lo == hi;

        // Remove from the working set, keeping its row in z.
        self.w
            .z
            .copy_from_slice(&self.w.basis[pos * n..(pos + 1) * n]);
        self.remove(pos);
        self.w.lam[c] = 0.0;

        if is_yield(state) {
            // Yielding, excess reached zero.
            let sign: i8 = if state > 0 { 1 } else { -1 };
            if w <= 0.0 {
                // No threshold: an equality yields the other way, an
                // inequality becomes inactive.
                if equality {
                    self.append(c, -state, Buf::Z, false);
                }
                return;
            }
            // Multiplier at the threshold: rigid again, or held if dependent.
            let lam = f64::from(sign) * w;
            self.w.lam[c] = lam;
            self.fix(Buf::Z, lam, -1);
            let rigid = if equality { EQUALITY } else { sign * RIGID };
            if !self.append(c, rigid, Buf::Z, false) {
                self.fix(Buf::Z, lam, 1);
                self.w.state[c] = sign * HELD;
            }
        } else if !equality && (state > 0) != upper {
            // Rigid, multiplier reached zero: inactive.
        } else {
            // Rigid, multiplier reached the threshold: yields.
            let sign: i8 = if upper { 1 } else { -1 };
            self.fix(Buf::Z, f64::from(sign) * w, 1);
            self.append(c, sign * YIELD, Buf::Z, false);
        }
    }

    /// `solution = x0 - inv(L')*(M'*mult + fixed)`, the working-set
    /// multipliers `mult` taken by position from `y` or from `lam`.
    fn primal(&mut self, from_y: bool) {
        let n = self.n;
        let w = &mut *self.w;
        w.z.copy_from_slice(&w.fixed);
        for i in 0..self.nact {
            let mult = if from_y { w.y[i] } else { w.lam[w.members[i]] };
            axpy(&mut w.z, &w.basis[i * n..(i + 1) * n], mult);
        }
        lower_transpose_solve(&w.factor, n, &mut w.z);
        for i in 0..n {
            w.solution[i] = w.x0[i] - w.z[i];
        }
    }

    /// One step of iterative refinement of the working-set pair (`y`,
    /// `solution`) of the current proximal subproblem. The residuals
    ///
    /// ```text
    /// s   = (H + prox*I)*x + g - prox*center + L*fixed + sum_i y_i*a_i
    /// d_i = a_i'*x - b_i - D_i*y_i          (D_i: compliance if yielding)
    /// ```
    ///
    /// are evaluated at `x` itself, never against the unconstrained minimizer,
    /// and the correction of the KKT system is solved with the existing
    /// factors: `u = inv(L)*s`, `K*dy = d - M*u`, `dx = -inv(L')*(u + M'*dy)`.
    fn refine(&mut self) {
        let n = self.n;
        let k = self.nact;
        let kmax = self.kmax;
        let p = self.p;
        let prox = self.prox;
        let nfixed = self.nfixed;
        let w = &mut *self.w;

        sym_mul(p.h, n, &w.solution, &mut w.r);
        for i in 0..n {
            w.r[i] += p.g[i];
            if prox != 0.0 {
                w.r[i] += prox * (w.solution[i] - w.center[i]);
            }
            if nfixed > 0 {
                w.r[i] += crate::dot(&w.factor[i * n..=i * n + i], &w.fixed[..=i]);
            }
        }
        for i in 0..k {
            let c = w.members[i];
            if c < n {
                w.r[c] += w.y[i];
            } else {
                axpy(&mut w.r, p.row(c - n), w.y[i]);
            }
        }
        for i in 0..k {
            let c = w.members[i];
            let state = w.state[c];
            let (lo, hi) = p.bounds(c);
            let (val, _) = p.value(c, &w.solution);
            let mut di = val - if state > 0 { hi } else { lo };
            if is_yield(state) {
                di -= p.compliance(c) * w.y[i];
            }
            w.d[i] = di;
        }
        lower_solve(&w.factor, n, &mut w.r);
        for i in 0..k {
            w.d[i] -= crate::dot(&w.basis[i * n..(i + 1) * n], &w.r);
        }
        gram_solve(&w.gram, kmax, k, &mut w.d[..k], false);
        for i in 0..k {
            w.y[i] += w.d[i];
            axpy(&mut w.r, &w.basis[i * n..(i + 1) * n], w.d[i]);
        }
        lower_transpose_solve(&w.factor, n, &mut w.r);
        for i in 0..n {
            w.solution[i] -= w.r[i];
        }
    }

    /// Unconstrained minimizer of the objective plus the proximal term, and
    /// the constraint values there.
    fn center_update(&mut self) {
        let n = self.n;
        let w = &mut *self.w;
        w.x0.copy_from_slice(self.p.g);
        if self.prox != 0.0 {
            axpy(&mut w.x0, &w.center, -self.prox);
        }
        chol_solve(&w.factor, n, &mut w.x0);
        for v in &mut w.x0 {
            *v = -*v;
        }
        w.values[..n].copy_from_slice(&w.x0);
        for c in n..self.nc {
            w.values[c] = crate::dot(self.p.row(c - n), &w.x0);
        }
    }

    /// Initial state of constraint `c` activated at its upper or lower bound.
    fn init_state(&self, c: usize, upper: bool) -> i8 {
        let (lo, hi) = self.p.bounds(c);
        if self.p.soft(c) && self.p.threshold(c) <= 0.0 {
            return if upper { YIELD } else { YIELD_LOWER };
        }
        if lo == hi {
            return EQUALITY;
        }
        if upper { RIGID } else { RIGID_LOWER }
    }

    /// Add constraint `c` in `state`, its multiplier moving in the direction
    /// of `sign` with dual decrease rate `viol`; false if infeasible. While the
    /// constraint depends on the working set, step along the direction that
    /// keeps the working set stationary until a multiplier ends its range.
    fn add(&mut self, c: usize, mut state: i8, sign: f64, mut viol: f64) -> bool {
        let n = self.n;
        let kmax = self.kmax;
        self.row_into(c, Buf::Row);
        while !self.append(c, state, Buf::Row, false) {
            let pivot2 = self.pivot2;
            let k = self.nact;
            let diag = crate::dot(&self.w.row, &self.w.row);

            // Direction of working-set multipliers: p = -sign*inv(K)*M*row.
            for i in 0..k {
                self.w.p[i] = self.w.y[i] * -sign;
            }
            gram_solve(&self.w.gram, kmax, k, &mut self.w.p[..k], true);
            let pmax = self.w.p[..k]
                .iter()
                .fold(1.0_f64, |acc, v| acc.max(v.abs()));

            // Step to the dual minimum, if curvature is not negligible.
            let mut step = 0.0_f64;
            let mut bound = 0.0_f64;
            let mut limit = Limit::Unbounded;
            if pivot2 > MINPIVOT * diag && self.nrigid < n {
                let t = viol / pivot2;
                if t.is_finite() {
                    step = t;
                    limit = Limit::Minimum;
                }
            }

            // Step to the end of the range of the added multiplier.
            let (lo, hi) = self.range(c, state);
            if let Some(end) = if sign > 0.0 { hi } else { lo } {
                let t = (end - self.w.lam[c]).abs();
                if t.is_finite() && (limit == Limit::Unbounded || t < step) {
                    step = t;
                    bound = end;
                    limit = Limit::Added;
                }
            }

            // Step to the end of the range of a working-set multiplier; equal
            // ratios resolve to the smallest constraint index.
            let mut limit_upper = false;
            for i in 0..k {
                let pi = self.w.p[i];
                if pi.abs() <= DIRTOL * pmax {
                    continue;
                }
                let member = self.w.members[i];
                let (lo, hi) = self.range(member, self.w.state[member]);
                let Some(end) = (if pi > 0.0 { hi } else { lo }) else {
                    continue;
                };
                let t = ((end - self.w.lam[member]) / pi).max(0.0);
                if !t.is_finite() {
                    continue;
                }
                let tie =
                    t == step && matches!(limit, Limit::Member(j) if member < self.w.members[j]);
                if limit == Limit::Unbounded || t < step || tie {
                    step = t;
                    bound = end;
                    limit = Limit::Member(i);
                    limit_upper = pi > 0.0;
                }
            }

            // Unbounded dual: infeasible.
            if limit == Limit::Unbounded {
                return false;
            }

            // Take the step, keeping multipliers within their finite ranges.
            for i in 0..k {
                let member = self.w.members[i];
                let (lo, hi) = self.range(member, self.w.state[member]);
                let mut lam = self.w.lam[member];
                if self.w.p[i] != 0.0 {
                    lam += step * self.w.p[i];
                }
                if let Some(l) = lo
                    && lam < l
                {
                    lam = l;
                }
                if let Some(h) = hi
                    && lam > h
                {
                    lam = h;
                }
                self.w.lam[member] = lam;
            }
            self.w.lam[c] += sign * step;
            viol -= pivot2 * step;

            match limit {
                Limit::Minimum => {
                    // Minimum along the direction: add with a small pivot.
                    self.append(c, state, Buf::Row, true);
                    break;
                }
                Limit::Added => {
                    // Added multiplier at the end of its range: inactive or yields.
                    self.w.lam[c] = 0.0;
                    if bound == 0.0 {
                        break;
                    }
                    self.fix(Buf::Row, bound, 1);
                    state = if bound > 0.0 { YIELD } else { YIELD_LOWER };
                }
                Limit::Member(j) => {
                    let member = self.w.members[j];
                    self.w.lam[member] = bound;
                    self.transition(j, limit_upper);
                }
                Limit::Unbounded => return false,
            }
        }
        true
    }

    /// Size of x for tolerance scales: the largest element of `x0` plus the
    /// largest element of `x` times the condition number of the factor.
    fn size_x(&self) -> f64 {
        let mut x0max = 0.0_f64;
        let mut xmax = 0.0_f64;
        for (a, b) in self.w.x0.iter().zip(&self.w.solution) {
            x0max = x0max.max(a.abs());
            xmax = xmax.max(b.abs());
        }
        x0max + self.cond * xmax
    }

    /// Step along `d = row` from the feasible point `solution`, if `d` has no
    /// curvature and decreases the objective.
    fn ray(&mut self, hmax: f64) -> Ray {
        let n = self.n;
        let p = self.p;
        let w = &mut *self.w;
        let dnorm = sqrt(crate::dot(&w.row, &w.row));
        if dnorm == 0.0 {
            return Ray::None;
        }

        // No curvature: H*d = 0.
        sym_mul(p.h, n, &w.row, &mut w.r);
        if w.r.iter().any(|v| v.abs() > DIRTOL * hmax * dnorm) {
            return Ray::None;
        }

        // Decrease: g'*d < 0.
        let gnorm = sqrt(crate::dot(p.g, p.g));
        if crate::dot(p.g, &w.row) >= -DIRTOL * gnorm * dnorm {
            return Ray::None;
        }

        // Size of the points that d is the difference of.
        let mut xmax = 0.0_f64;
        for (x, d) in w.solution.iter().zip(&w.row) {
            xmax = xmax.max(x.abs().max((x - d).abs()));
        }

        // Nearest bound that is approached; ties keep the smallest index.
        let mut found: Option<(f64, usize, bool)> = None;
        for c in 0..self.nc {
            if w.norm[c] < 0.0 {
                continue;
            }
            let (lo, hi) = p.bounds(c);
            let (rate, norm) = if c < n {
                (w.row[c], 1.0)
            } else {
                (crate::dot(p.row(c - n), &w.row), w.norm[c])
            };
            let tol = (DIRTOL * dnorm + ROUND * xmax) * norm;
            let upper = hi < MAXVAL && rate > tol;
            let lower = lo > -MAXVAL && rate < -tol;
            if !upper && !lower {
                continue;
            }
            let (val, _) = p.value(c, &w.solution);
            let dist = ((if upper { hi - val } else { val - lo }) / rate.abs()).max(0.0);
            if found.is_none_or(|(step, _, _)| dist < step) {
                found = Some((dist, c, upper));
            }
        }
        match found {
            Some((step, block, upper)) => Ray::Blocked { step, block, upper },
            None => Ray::Unbounded,
        }
    }

    /// Change the proximal weight of a linear program (`L = sqrt(prox)*I`):
    /// working-set rows and fixed multipliers scale, the factor is rebuilt.
    fn reweight(&mut self, prox: f64) {
        let n = self.n;
        let k = self.nact;
        let ratio = sqrt(self.prox / prox);
        self.prox = prox;
        let root = sqrt(prox);
        for i in 0..n {
            self.w.factor[i * n + i] = root;
        }
        for v in &mut self.w.fixed {
            *v *= ratio;
        }
        self.nact = 0;
        self.nrigid = 0;
        for i in 0..k {
            let c = self.w.members[i];
            for j in 0..n {
                self.w.row[j] = self.w.basis[i * n + j] * ratio;
            }
            let state = self.w.state[c];
            self.append(c, state, Buf::Row, true);
        }
    }

    #[allow(clippy::too_many_lines)]
    fn run(&mut self, start: QpStart, curvature: Curvature, cx: &Cx<'_>) -> RunOutcome {
        let n = self.n;
        let nc = self.nc;
        let Curvature { hmax, linear } = curvature;

        // Row norms, initial state; a hard zero row whose bounds exclude zero
        // is infeasible.
        let mut feasible = true;
        for c in 0..nc {
            let norm = if c < n {
                1.0
            } else {
                let row = self.p.row(c - n);
                sqrt(crate::dot(row, row))
            };
            self.w.norm[c] = norm;
            self.w.lam[c] = 0.0;
            self.w.state[c] = INACTIVE;
            let (lo, hi) = self.p.bounds(c);
            if norm == 0.0 && !self.p.soft(c) && (lo > 0.0 || hi < 0.0) {
                feasible = false;
            }
        }

        // Proximal center, unconstrained minimizer, constraint values.
        if start == QpStart::Warm {
            let w = &mut *self.w;
            w.center.copy_from_slice(&w.solution);
        } else {
            self.w.center.fill(0.0);
        }
        self.w.fixed.fill(0.0);
        self.center_update();

        // Warm start: add independent constraints with zero multipliers;
        // yielding soft constraints restart yielding at their threshold.
        if start == QpStart::Warm && feasible {
            for c in 0..nc {
                let activity = self.w.active.activity[c];
                if !activity.is_active() {
                    continue;
                }
                let upper = activity.is_upper();
                let (lo, hi) = self.p.bounds(c);
                if self.w.norm[c] == 0.0 || (if upper { hi >= MAXVAL } else { lo <= -MAXVAL }) {
                    continue;
                }
                self.row_into(c, Buf::Row);
                let mut state = self.init_state(c, upper);
                if activity.is_yielding() && self.p.soft(c) && !is_yield(state) {
                    let sign = if upper { 1.0 } else { -1.0 };
                    self.fix(Buf::Row, sign * self.p.threshold(c), 1);
                    state = if upper { YIELD } else { YIELD_LOWER };
                }
                self.append(c, state, Buf::Row, false);
            }
        }

        let mut status = QpStatus::MaxIterations;
        let max_iter = ITERBASE.saturating_add(ITERSCALE.saturating_mul(nc));
        let mut last: Option<usize> = None;
        let mut last_state = INACTIVE;
        let mut prox_iter = 0;
        let mut iterations = 0;
        let mut changes = 0;
        let mut proximal_rounds = 0;
        let mut round_changes = 0;
        let mut lp_scale = 1.0;
        let mut iter = 0;
        loop {
            if iter >= max_iter || !feasible {
                break;
            }
            iter += 1;
            if cx.checkpoint().is_err() {
                status = QpStatus::Cancelled;
                break;
            }
            iterations += 1;
            let k = self.nact;

            // Stationary multipliers of the working set: K*y = -linear, and
            // the primal point they imply, refined from residuals at x.
            for i in 0..k {
                self.w.y[i] = -self.linear_term(i);
            }
            gram_solve(&self.w.gram, self.kmax, k, &mut self.w.y[..k], false);
            self.primal(true);
            for _ in 0..REFINE_STEPS {
                self.refine();
            }

            // Largest step towards y that keeps multipliers within their
            // ranges; equal ratios resolve to the smallest constraint index.
            let mut alpha = 1.0;
            let mut bound = 0.0;
            let mut block: Option<usize> = None;
            let mut block_upper = false;
            for i in 0..k {
                let member = self.w.members[i];
                let (lo, hi) = self.range(member, self.w.state[member]);
                let yi = self.w.y[i];
                let below = lo.is_some_and(|l| yi < l);
                let above = hi.is_some_and(|h| yi > h);
                if !below && !above {
                    continue;
                }
                let lam = self.w.lam[member];
                let end = if below {
                    lo.unwrap_or(0.0)
                } else {
                    hi.unwrap_or(0.0)
                };
                let a = clip((end - lam) / (yi - lam), 0.0, 1.0);
                let better = match block {
                    None => true,
                    Some(b) => a < alpha || (a == alpha && member < self.w.members[b]),
                };
                if better {
                    alpha = a;
                    bound = end;
                    block = Some(i);
                    block_upper = above;
                }
            }

            // Blocked: partial step, change the state of the blocking constraint.
            if let Some(b) = block {
                if alpha > 0.0 {
                    for i in 0..k {
                        let member = self.w.members[i];
                        self.w.lam[member] += alpha * (self.w.y[i] - self.w.lam[member]);
                    }
                }
                let c = self.w.members[b];
                self.w.lam[c] = bound;
                self.transition(b, block_upper);
                changes += 1;

                // The last change was reverted without progress: rounding
                // error, ignore the constraint.
                if alpha == 0.0 && last == Some(c) && self.w.state[c] == last_state {
                    self.w.norm[c] = -self.w.norm[c].abs();
                }
                last = None;
                continue;
            }

            // Not blocked: full step; the refined primal point is current.
            for i in 0..k {
                let member = self.w.members[i];
                self.w.lam[member] = self.w.y[i];
            }

            // Largest violation of the optimality conditions: an inactive
            // constraint's violated bound, or a held constraint's violated bound
            // or multiplier holding a satisfied bound. First maximum wins.
            let mut add: Option<usize> = None;
            let mut add_upper = false;
            let mut add_small = false;
            let mut add_viol = 0.0;
            let mut max_viol = 0.0;
            let xsize = self.size_x();
            for c in 0..nc {
                let state = self.w.state[c];
                let held = is_held(state);
                if (state != INACTIVE && !held) || self.w.norm[c] == 0.0 {
                    continue;
                }
                let (lo, hi) = self.p.bounds(c);
                let (val, mag) = self.p.value(c, &self.w.solution);
                let tol = if held { DEPTOL } else { FEASTOL };
                let mut viol = 0.0;
                let mut edge = 0.0;
                let mut is_upper = false;
                if hi < MAXVAL && (state > 0 || (!held && val > hi)) {
                    viol = val - hi;
                    edge = hi;
                    is_upper = true;
                } else if lo > -MAXVAL && (state < 0 || (!held && val < lo)) {
                    viol = lo - val;
                    edge = lo;
                }
                let norm_abs = self.w.norm[c].abs();
                let scale = mag.max(edge.abs()) + XSCALE * norm_abs * xsize;

                // Ignored: restore when the violation is no longer small.
                if self.w.norm[c] < 0.0 {
                    if viol.abs() <= DEPTOL * scale {
                        continue;
                    }
                    self.w.norm[c] = norm_abs;
                }
                if viol.abs() <= tol * scale || (!held && viol < 0.0) {
                    continue;
                }
                if viol.abs() > max_viol * self.w.norm[c] {
                    max_viol = viol.abs() / self.w.norm[c];
                    add_viol = viol;
                    add_small = viol.abs() <= DEPTOL * scale;
                    add = Some(c);
                    add_upper = is_upper;
                }
            }

            // Optimal with a proximal term: done if stationary without it,
            // otherwise move the center (prox*(x - center) is its gradient).
            if add.is_none() && self.prox != 0.0 {
                let mut change = 0.0_f64;
                let mut scale = 0.0_f64;
                for i in 0..n {
                    let xi = self.w.solution[i];
                    change = change.max((xi - self.w.center[i]).abs());
                    scale = scale.max(self.p.g[i].abs() + self.prox * xi.abs());
                }
                if self.prox * change > PROXTOL * scale {
                    for i in 0..n {
                        self.w.row[i] = self.w.solution[i] - self.w.center[i];
                    }
                    let ray = self.ray(hmax);
                    if ray == Ray::Unbounded {
                        status = QpStatus::DualInfeasible;
                        break;
                    }
                    match ray {
                        Ray::Blocked { step, block, upper }
                            if step == 0.0 && self.w.state[block] == INACTIVE =>
                        {
                            // Blocked by an inactive constraint at its bound.
                            add = Some(block);
                            add_upper = upper;
                            add_small = true;
                            add_viol = 0.0;
                        }
                        _ => {
                            prox_iter += 1;
                            if prox_iter >= self.opts.proximal_rounds {
                                // Round limit: accept a slowly converging sequence.
                                if self.prox * change > PROXSLOW * scale {
                                    break;
                                }
                            } else {
                                // Center to the solution, and on to the nearest
                                // bound along the step.
                                {
                                    let w = &mut *self.w;
                                    w.center.copy_from_slice(&w.solution);
                                    if let Ray::Blocked { step, .. } = ray {
                                        axpy(&mut w.center, &w.row, step);
                                    }
                                }
                                // Linear program: a step as long as the center is
                                // large; once a round changes no working-set member
                                // only the curvature of yielding soft constraints is
                                // left to converge, at the rate prox/(prox + curvature),
                                // and the weight shrinks (its factor is sqrt(prox)*I, so
                                // the conditioning is unchanged).
                                if linear {
                                    let shrink = changes == round_changes && lp_scale > LPSHRINKMIN;
                                    if shrink {
                                        lp_scale = (lp_scale * LPSHRINK).max(LPSHRINKMIN);
                                    }
                                    let size =
                                        self.w.center.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
                                    let prox = self.p.weight(size) * lp_scale;
                                    if size > 0.0
                                        && (shrink
                                            || prox > 10.0 * self.prox
                                            || prox < self.prox / 10.0)
                                    {
                                        self.reweight(prox);
                                    }
                                }
                                round_changes = changes;
                                self.center_update();
                                proximal_rounds += 1;
                                last = None;
                                iter = 0;
                                continue;
                            }
                        }
                    }
                }
            }

            // Optimal: done.
            let Some(add) = add else {
                status = QpStatus::Optimal;
                break;
            };
            changes += 1;

            // Inactive: activate at the violated bound.
            let sign = if add_upper { 1.0 } else { -1.0 };
            last = Some(add);
            last_state = self.w.state[add];
            if self.w.state[add] == INACTIVE {
                // Small violation of a dependent constraint: rounding error,
                // ignore the constraint.
                self.row_into(add, Buf::Row);
                let state = self.init_state(add, add_upper);
                if add_small && !is_yield(state) {
                    if !self.append(add, state, Buf::Row, false) {
                        self.w.norm[add] = -self.w.norm[add];
                    }
                    continue;
                }
                feasible = self.add(add, state, sign, add_viol);
            } else if add_viol > 0.0 {
                // Held and violated: yield, the multiplier stays at the threshold.
                self.row_into(add, Buf::Row);
                self.w.lam[add] = 0.0;
                self.append(
                    add,
                    if add_upper { YIELD } else { YIELD_LOWER },
                    Buf::Row,
                    false,
                );
            } else {
                // Held and satisfied: reduce the multiplier.
                self.row_into(add, Buf::Row);
                let lam = self.w.lam[add];
                self.fix(Buf::Row, lam, -1);
                let (lo, hi) = self.p.bounds(add);
                let state = if lo == hi {
                    EQUALITY
                } else if add_upper {
                    RIGID
                } else {
                    RIGID_LOWER
                };
                self.w.state[add] = INACTIVE;
                feasible = self.add(add, state, -sign, -add_viol);
            }
        }

        if !feasible {
            status = QpStatus::PrimalInfeasible;
        }
        if status != QpStatus::Optimal {
            self.primal(false);
        }

        // Outputs: equality and held states report as rigid with the sign of
        // the multiplier; slack is exactly zero unless yielding.
        let mut active_count = 0;
        for c in 0..nc {
            let state = self.w.state[c];
            let lam = self.w.lam[c];
            let w = self.p.threshold(c);
            let yielding = is_yield(state);
            active_count += usize::from(state != INACTIVE);
            self.w.multipliers[c] = if yielding {
                lam + if state > 0 { w } else { -w }
            } else {
                lam
            };
            self.w.slack[c] = if yielding {
                self.p.compliance(c) * lam.abs()
            } else {
                0.0
            };
            self.w.active.activity[c] = match state {
                INACTIVE => ConstraintActivity::Inactive,
                YIELD => ConstraintActivity::YieldingUpper,
                YIELD_LOWER => ConstraintActivity::YieldingLower,
                _ if lam < 0.0 => ConstraintActivity::AtLower,
                RIGID_LOWER => ConstraintActivity::AtLower,
                _ => ConstraintActivity::AtUpper,
            };
        }
        RunOutcome {
            status,
            iterations,
            changes,
            proximal_rounds,
            active_count,
        }
    }
}

/// Recompute the KKT residuals and objective from the problem data and the
/// workspace outputs (independent of the solver's internal state).
fn evaluate(view: &View<'_>, w: &mut QpWorkspace) -> (QpResiduals, f64) {
    let n = view.n;
    let x = &w.solution;
    let lam = &w.multipliers;

    // Stationarity: H*x + g + sum lam_c*a_c.
    sym_mul(view.h, n, x, &mut w.r);
    let mut objective = 0.5 * crate::dot(x, &w.r) + crate::dot(view.g, x);
    for ((r, g), l) in w.r.iter_mut().zip(view.g).zip(&lam[..n]) {
        *r += g + l;
    }
    for (j, &l) in lam[n..].iter().enumerate() {
        axpy(&mut w.r, view.row(j), l);
    }
    let dual = sqrt(crate::dot(&w.r, &w.r)) / (1.0 + sqrt(crate::dot(view.g, view.g)));

    let mut primal = 0.0_f64;
    let mut complementarity = 0.0_f64;
    for (c, &l) in lam.iter().enumerate() {
        let (val, _) = view.value(c, x);
        let norm = if c < n {
            1.0
        } else {
            let row = view.row(c - n);
            sqrt(crate::dot(row, row))
        };
        let (lo, hi) = view.bounds(c);
        let k = view.compliance(c);
        let threshold = view.threshold(c);

        // Violation permitted by the multiplier, and its precision.
        let slack = k * (l.abs() - threshold).max(0.0);
        let precision = 4.0 * f64::EPSILON * k * l.abs();

        // Primal feasibility.
        let above = val - hi - if l > 0.0 { slack } else { 0.0 };
        let below = lo - val - if l < 0.0 { slack } else { 0.0 };
        let viol = (above.max(below) - precision).max(0.0);
        if viol > 0.0 {
            primal = primal.max(viol / (norm + val.abs()));
        }

        // Complementarity.
        if l > 0.0 {
            if hi >= MAXVAL {
                complementarity = f64::INFINITY;
            } else {
                let gap = ((val - hi - slack).abs() - precision).max(0.0);
                if gap > 0.0 {
                    complementarity = complementarity.max(gap / (norm + hi.abs() + slack));
                }
            }
        } else if l < 0.0 {
            if lo <= -MAXVAL {
                complementarity = f64::INFINITY;
            } else {
                let gap = ((val - lo + slack).abs() - precision).max(0.0);
                if gap > 0.0 {
                    complementarity = complementarity.max(gap / (norm + lo.abs() + slack));
                }
            }
        }

        // Only soft constraints yield.
        if w.active.activity[c].is_yielding() && k == 0.0 {
            complementarity = f64::INFINITY;
        }

        // Soft penalty of the actual violation.
        if k > 0.0 {
            let s = (val - hi).max(lo - val).max(0.0);
            objective += threshold * s + s * s / (2.0 * k);
        }
    }
    (
        QpResiduals {
            primal,
            dual,
            complementarity,
        },
        objective,
    )
}

#[cfg(test)]
mod unbounded_multiplier_tests {
    use super::*;
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};

    fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
        let pool = ArenaPool::new(ArenaConfig::default());
        let gate = CancelGate::new_clock_free();
        pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 42,
                    kernel_id: 42,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            f(&cx)
        })
    }

    #[test]
    fn huge_multipliers_above_1e30_converge_without_clipping() {
        // Minimize 0.5 * x^2 + 1e35 * x subject to x >= 0.
        // Optimal solution: x* = 0, multiplier |lam*| = 1e35 (> old INF = 1e30 sentinel!).
        let h = [1.0_f64];
        let g = [1.0e35_f64];
        let lo = [0.0_f64];
        let mut problem = QpProblem::new(&h, &g);
        problem.lower = Some(&lo);
        let mut ws = QpWorkspace::new(1, 0).expect("ws");
        with_cx(|cx| {
            let receipt = solve_qp_configured(
                &problem,
                &mut ws,
                QpStart::Cold,
                QpOptions::mujoco_reference(),
                cx,
            )
            .expect("solve with multiplier > 1e30 must succeed");
            assert_eq!(receipt.status, QpStatus::Optimal);
            assert!(receipt.solution[0].abs() <= 1e-12);
            assert!(
                (receipt.multipliers[0].abs() - 1.0e35).abs() / 1.0e35 < 1e-12,
                "multiplier magnitude should equal 1e35 without clipping at 1e30, got {}",
                receipt.multipliers[0]
            );
            assert!(receipt.residuals.dual < 1e-12);
            assert!(receipt.residuals.primal < 1e-12);
        });
    }

    #[test]
    fn huge_linear_equality_multiplier_above_1e30_converges_cleanly() {
        // Minimize 0.5 * (x0^2 + x1^2) + 1e34 * x0 subject to x0 + x1 = 0, x1 <= 0.
        // Optimal: x0 = 0, x1 = 0, active multipliers +/-1e34 (> old INF = 1e30).
        let h = [1.0, 0.0, 0.0, 1.0];
        let g = [1.0e34, 0.0];
        let hi = [QP_ABSENT_BOUND, 0.0];
        let a = [1.0, 1.0];
        let b_lo = [0.0];
        let b_hi = [0.0];
        let mut problem = QpProblem::new(&h, &g);
        problem.upper = Some(&hi);
        problem.rows = &a;
        problem.row_lower = Some(&b_lo);
        problem.row_upper = Some(&b_hi);
        let mut ws = QpWorkspace::new(2, 1).expect("ws");
        with_cx(|cx| {
            let receipt = solve_qp_configured(
                &problem,
                &mut ws,
                QpStart::Cold,
                QpOptions::mujoco_reference(),
                cx,
            )
            .expect("coupled huge-multiplier QP must succeed");
            assert_eq!(receipt.status, QpStatus::Optimal);
            assert!(receipt.solution[0].abs() <= 1e-12);
            assert!(receipt.solution[1].abs() <= 1e-12);
            assert!(receipt.multipliers.iter().all(|v| v.is_finite()));
            assert!(
                receipt.multipliers.iter().any(|v| v.abs() > 0.5e34),
                "expected active multiplier ~1e34, got {:?}",
                receipt.multipliers
            );
            assert!(receipt.residuals.dual < 1e-12);
            assert!(receipt.residuals.primal < 1e-12);
        });
    }
}
