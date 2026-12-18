//! Deterministic Davis--Yin 3-operator splitting for statically indeterminate
//! multi-bearing contact support redistribution (`frankensim-physika-uplift-root-0vyf4.6`).
//!
//! When a rigid body or clustered rigid assembly rests on multiple static
//! bearings ($m > 3$ bearings or redundant multi-point supports), rigid-body
//! equilibrium supplies only 6 scalar equations while the contacts provide
//! $3N$ force unknowns. Raw sequential-impulse or proximal solvers can satisfy
//! all complementarity conditions while dumping 100% of load onto a subset of
//! bearings, inducing severe fictitious bending moments in downstream
//! structural equilibrium solvers (`fs-mbd::assembly::bond_equilibrium`,
//! `fs-solid`, `fs-tribo`).
//!
//! This module solves the strictly convex quadratic program:
//!
//! $$\min_{\mathbf{f} \in \mathbb{R}^{3N}} \;\;
//!   \Phi(\mathbf{f}) = \frac{1}{2} \sum_b \|\mathbf{M}_b(\mathbf{f})\|^2
//!   \quad \text{subject to} \quad
//!   \mathbf{f}_j \in \mathcal{K}_{\mu_j}(\mathbf{n}_j) \; (\forall j),
//!   \;\; \sum_j \mathbf{f}_j = \mathbf{F}_0,
//!   \;\; \sum_j (\mathbf{p}_j - \mathbf{p}_0) \times \mathbf{f}_j = \mathbf{M}_0,$$
//!
//! where $\mathbf{M}_b(\mathbf{f}) = \sum_{j \in b} \mathbf{a}_j \times \mathbf{f}_j$
//! is the residual bending moment about bearing $b$'s joint-stiffness centroid
//! $\mathbf{c}_b$ with lever arm $\mathbf{a}_j = \mathbf{p}_j - \mathbf{r}_{\text{member},b} - \mathbf{c}_b$.
//!
//! # Guarantees & No-Claim Boundary
//!
//! - **Exact 6-DOF resultant conservation:** Every Davis--Yin iterate lies in the
//!   equilibrium affine subspace $C_2$ via twice-orthogonalized modified
//!   Gram--Schmidt projection onto $\ker(E)$.
//! - **Exact 3D Coulomb friction cone projection:** Every cone step uses the
//!   closed-form Euclidean projection onto $\mathcal{K}_{\mu_j}(\mathbf{n}_j)$
//!   (handling $\mu = 0$ and zero tangential norm without division by zero).
//! - **Bearing-scale determinacy short-circuit:** Linearly independent bearing
//!   normal wrench columns ($B \le 6$, e.g. a 3-leg tripod even with 4-point
//!   foot patches) return immediately with zero iterations and zero changes.
//! - **Zero warm-step allocations:** Passing a caller-owned
//!   [`SupportBalanceWorkspace`] reuses all scratch buffers across substeps.
//! - **Deterministic & permutation-invariant:** Contacts are canonically sorted
//!   before basis assembly and fixed sequential reduction, then scattered back
//!   to the caller's original order.
//! - **No-claim boundary:** Redistribution selects a minimum-bending feasible
//!   rigid-support distribution (`NumericalKind::Estimate`); it does not model
//!   true deformable foundation compliance.

use core::cmp::Ordering;
use core::fmt;
use fs_evidence::NumericalKind;
use fs_exec::Cx;
use fs_geom::{Point3, Vec3};
use fs_math::det;

/// Schema version tag for support-balance receipts.
pub const SUPPORT_BALANCE_RECEIPT_VERSION: &str = "fs-contact.support_balance.v1";

/// Hard upper bound on contacts admitted in a single support-balance solve.
pub const HARD_MAX_SUPPORT_CONTACTS: usize = 65_536;

/// Hard upper bound on distinct bearings admitted in a single support-balance solve.
pub const HARD_MAX_SUPPORT_BEARINGS: usize = 16_384;

/// Cancellation polling stride in Davis--Yin iterations.
const CANCEL_POLL_STRIDE: usize = 16;

/// Relative Gram--Schmidt rank-deficiency factor (`64 * EPSILON ~ 1.4e-14`),
/// cleanly rejecting SO(3)-rotated rank-deficient columns while preserving
/// genuinely independent bearings.
const RANK_REL_TOL: f64 = 64.0 * f64::EPSILON;

/// One static support contact acting on a rigid body or clustered assembly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SupportContact {
    /// Bearing / supporting member identifier (index into caller's bearing table).
    pub bearing: usize,
    /// Contact point in the shared reference frame `[m]`.
    pub point_m: Point3,
    /// Unit contact normal pointing from static support into the supported body.
    pub normal: Vec3,
    /// Non-negative Coulomb friction coefficient `mu >= 0`.
    pub friction_mu: f64,
    /// Initial contact impulse from the raw contact solver `[N s]`.
    pub impulse_ns: Vec3,
}

/// Bearing-level joint-centroid reference geometry for bending-moment minimization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BearingReference {
    /// Bearing identifier matching [`SupportContact::bearing`].
    pub bearing: usize,
    /// Joint-stiffness centroid `c_b` (weighted average of active bond anchors
    /// on member `b`, or member COM) `[m]`.
    pub joint_centroid_m: Point3,
    /// Optional member COM arm offset `member_arm_b` subtracted from `point_m`
    /// before taking the lever arm to `joint_centroid_m` (`Vec3::ZERO` when
    /// `point_m` and `joint_centroid_m` share the same origin) `[m]`.
    pub member_arm_m: Vec3,
}

impl BearingReference {
    /// Create a bearing reference with zero `member_arm_m` offset.
    #[must_use]
    pub const fn at_centroid(bearing: usize, joint_centroid_m: Point3) -> Self {
        Self {
            bearing,
            joint_centroid_m,
            member_arm_m: VEC3_ZERO,
        }
    }
}

/// Configuration and explicit resource budgets for [`balance_supports`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SupportBalanceConfig {
    /// Maximum Davis--Yin iterations before returning `MaxIterationsReached`.
    pub max_iterations: usize,
    /// Squared relative iterate-change convergence threshold (`change <= tol_sq * magnitude`).
    pub tol_sq: f64,
    /// Maximum contacts admitted before refusing with [`SupportBalanceError::BudgetExceeded`].
    pub max_contacts: usize,
    /// Maximum distinct bearings admitted before refusing with [`SupportBalanceError::BudgetExceeded`].
    pub max_bearings: usize,
}

impl Default for SupportBalanceConfig {
    fn default() -> Self {
        Self {
            max_iterations: 128,
            tol_sq: 1.0e-26,
            max_contacts: 16_384,
            max_bearings: 4_096,
        }
    }
}

/// Outcome classification of [`balance_supports`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SupportBalanceStatus {
    /// No contacts, zero total support impulse, or zero bending-gradient Lipschitz scale `L == 0`.
    Trivial,
    /// All support contacts belong to a single bearing; no multi-bearing redistribution applies.
    SingleBearing,
    /// Bearing-scale normal wrench columns are linearly independent (statically determinate);
    /// returned unmodified in 0 iterations.
    StaticallyDeterminate,
    /// Davis--Yin splitting converged within `tol_sq` before hitting `max_iterations`.
    Balanced,
    /// Iteration cap reached before `tol_sq` convergence; returned forces still lie in `C_2`
    /// (exact 6-DOF balance), and `max_cone_violation` reports residual `C_1` distance explicitly.
    MaxIterationsReached,
}

/// Per-bearing net support load (total impulse and moment about the bearing's
/// joint-stiffness centroid) after redistribution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BearingSupportLoad {
    /// Bearing identifier.
    pub bearing: usize,
    /// Net redistributed impulse on this bearing `[N s]`.
    pub force_impulse_ns: Vec3,
    /// Net redistributed moment about the bearing's joint-stiffness centroid `[N m s]`.
    pub centroid_moment_nms: Vec3,
}

/// Structured audit receipt emitted by [`balance_supports`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SupportBalanceReceipt {
    /// Receipt semantics version.
    pub version: &'static str,
    /// Honest evidence authority (`NumericalKind::Estimate`, never over-claimed).
    pub authority: NumericalKind,
    /// Solver termination classification.
    pub status: SupportBalanceStatus,
    /// Number of distinct bearings observed.
    pub bearing_count: usize,
    /// Number of support contacts processed.
    pub contact_count: usize,
    /// Number of linearly independent 6-DOF equilibrium constraint rows (`0..=6`).
    pub equilibrium_rank: usize,
    /// Number of Davis--Yin iterations executed (`0` on short-circuits).
    pub iterations: usize,
    /// Initial bending surrogate `0.5 * sum_b ||M_b(f_0)||^2` `[(N m s)^2]`.
    pub initial_bending_energy: f64,
    /// Final bending surrogate `0.5 * sum_b ||M_b(f_final)||^2` `[(N m s)^2]`.
    pub final_bending_energy: f64,
    /// Euclidean residual `||sum f_after - sum f_before||` `[N s]`.
    pub max_force_resultant_residual_ns: f64,
    /// Euclidean residual `||sum (p_j - p_0) x (f_after - f_before)||` `[N m s]`.
    pub max_torque_resultant_residual_nms: f64,
    /// Maximum Euclidean distance from any returned contact impulse to its
    /// 3D Coulomb friction cone `K_{mu_j}(n_j)` `[N s]`.
    pub max_cone_violation_ns: f64,
}

/// Typed refusal returned by [`balance_supports`] on invalid inputs, budget
/// breaches, or cancellation.
#[derive(Clone, Debug, PartialEq)]
pub enum SupportBalanceError {
    /// Non-finite number, invalid normal, negative friction, or missing bearing reference.
    InvalidInput {
        /// Field or stage name.
        what: &'static str,
        /// Actionable diagnostic detail.
        detail: String,
    },
    /// Contact or bearing count exceeds the configured or hard budget.
    BudgetExceeded {
        /// Resource name.
        what: &'static str,
        /// Observed count.
        requested: usize,
        /// Admitted limit.
        maximum: usize,
    },
    /// Cooperative cancellation observed via [`Cx::checkpoint`].
    Cancelled,
}

impl fmt::Display for SupportBalanceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { what, detail } => {
                write!(f, "support_balance invalid {what}: {detail}")
            }
            Self::BudgetExceeded {
                what,
                requested,
                maximum,
            } => write!(
                f,
                "support_balance budget exceeded for {what}: requested {requested} > maximum {maximum}"
            ),
            Self::Cancelled => write!(f, "support_balance cancelled"),
        }
    }
}

impl std::error::Error for SupportBalanceError {}

/// Canonicalized internal contact record stored in [`SupportBalanceWorkspace`].
#[derive(Clone, Copy, Debug)]
struct InternalContact {
    orig_index: usize,
    bearing_slot: usize,
    bearing_id: usize,
    point_m: Point3,
    /// Lever arm `arm_j = point_m - member_arm_b - joint_centroid_b`.
    arm_m: Vec3,
    /// Unit contact normal.
    normal: Vec3,
    friction_mu: f64,
    orig_impulse_ns: Vec3,
}

/// Internal per-bearing accumulator stored in [`SupportBalanceWorkspace`].
#[derive(Clone, Copy, Debug)]
struct InternalBearing {
    bearing_id: usize,
    joint_centroid_m: Point3,
    member_arm_m: Vec3,
    scale_m2: f64,
    /// Net force impulse `sum_{j in b} f_j`.
    load_force_ns: Vec3,
    /// Net moment about `joint_centroid_m`: `sum_{j in b} arm_j x f_j`.
    load_moment_nms: Vec3,
}

/// History depth for safeguarded Type-II Anderson acceleration on the
/// Davis--Yin fixed-point map (`m = 6`, solved on a stack `[f64; 6]` system).
const AA_DEPTH: usize = 6;

/// Caller-owned reusable scratch workspace for zero-allocation warm calls to
/// [`balance_supports`].
#[derive(Clone, Debug, Default)]
pub struct SupportBalanceWorkspace {
    /// Sorted unique bearing references `(bearing_id, joint_centroid, member_arm)`.
    bearing_lookup: Vec<BearingReference>,
    /// Active bearings present in the current contact set.
    bearings: Vec<InternalBearing>,
    /// Canonically sorted contacts.
    contacts: Vec<InternalContact>,
    /// Current contact impulses `f_j` (canonical order).
    forces: Vec<Vec3>,
    /// Davis--Yin dual / reflection residual `dual_j` (canonical order).
    dual: Vec<Vec3>,
    /// Projected equilibrium increment `delta_j` (canonical order).
    delta: Vec<Vec3>,
    /// Current Davis--Yin fixed-point residual `r_j = trial_j - f_j` (canonical order).
    residual: Vec<Vec3>,
    /// Saved Fejér-monotone Davis--Yin fallback primal state `x^+`.
    dy_fallback_forces: Vec<Vec3>,
    /// Saved Fejér-monotone Davis--Yin fallback dual state `d^+`.
    dy_fallback_dual: Vec<Vec3>,
    /// Previous accepted lifted state `z_{k-1} = f_{k-1} + dual_{k-1}`.
    aa_prev_z: Vec<Vec3>,
    /// Previous accepted fixed-point residual `r_{k-1}`.
    aa_prev_r: Vec<Vec3>,
    /// Ring buffer of `AA_DEPTH` lifted-state differences `dz_i` (slot-major).
    aa_dz: Vec<Vec3>,
    /// Ring buffer of `AA_DEPTH` residual differences `dr_i` (slot-major).
    aa_dr: Vec<Vec3>,
    /// Scratch buffer for candidate extrapolated lifted state `z_aa`.
    aa_z_cand: Vec<Vec3>,
    /// Orthonormal basis of the 6-DOF equilibrium constraint rows, stored row-major
    /// as `basis[row * n + j]` for `row in 0..rank`.
    basis: Vec<Vec3>,
    /// Scratch buffer for up to 6 bearing wrench columns during determinacy check.
    det_cols: [[f64; 6]; 6],
    /// Redistributed impulses in caller's original contact order.
    balanced_impulses_ns: Vec<Vec3>,
    /// Per-bearing redistributed load summary in ascending `bearing` ID order.
    bearing_loads: Vec<BearingSupportLoad>,
}

impl SupportBalanceWorkspace {
    /// Allocate an empty workspace.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-size internal buffers for up to `max_contacts` contacts and
    /// `max_bearings` bearings so subsequent warm calls perform zero heap
    /// allocations.
    pub fn reserve(&mut self, max_contacts: usize, max_bearings: usize) {
        self.bearing_lookup.reserve(max_bearings);
        self.bearings.reserve(max_bearings);
        self.contacts.reserve(max_contacts);
        self.forces.reserve(max_contacts);
        self.dual.reserve(max_contacts);
        self.delta.reserve(max_contacts);
        self.residual.reserve(max_contacts);
        self.dy_fallback_forces.reserve(max_contacts);
        self.dy_fallback_dual.reserve(max_contacts);
        self.aa_prev_z.reserve(max_contacts);
        self.aa_prev_r.reserve(max_contacts);
        self.aa_dz.reserve(AA_DEPTH.saturating_mul(max_contacts));
        self.aa_dr.reserve(AA_DEPTH.saturating_mul(max_contacts));
        self.aa_z_cand.reserve(max_contacts);
        self.basis.reserve(6 * max_contacts);
        self.balanced_impulses_ns.reserve(max_contacts);
        self.bearing_loads.reserve(max_bearings);
    }

    /// Redistributed impulses in the caller's exact input contact order.
    #[must_use]
    pub fn balanced_impulses_ns(&self) -> &[Vec3] {
        &self.balanced_impulses_ns
    }

    /// Net redistributed force impulse and joint-centroid moment per bearing
    /// (sorted in ascending `bearing` ID order).
    #[must_use]
    pub fn bearing_loads(&self) -> &[BearingSupportLoad] {
        &self.bearing_loads
    }
}

/// Exact Euclidean projection of a 3D impulse vector `trial` onto the 3D
/// Coulomb friction cone `K_mu(n) = { y : y.n >= 0, ||y - (y.n)n|| <= mu * (y.n) }`.
///
/// Assumes `unit_normal` has unit Euclidean length (`||n|| == 1`) and `mu >= 0`.
/// Guards purely vertical zero-shear vectors (`s == 0`) without division by zero.
#[must_use]
pub fn project_coulomb_cone(trial: Vec3, unit_normal: Vec3, mu: f64) -> Vec3 {
    let n_comp = trial.dot(unit_normal);
    let t_vec = vec_sub(trial, unit_normal.scale(n_comp));
    let s = vec_norm(t_vec);
    if n_comp >= 0.0 && s <= mu * n_comp {
        return trial;
    }
    let denom = 1.0 + mu * mu;
    let p = (n_comp + mu * s) / denom;
    if p <= 0.0 {
        return VEC3_ZERO;
    }
    if s > 0.0 && mu > 0.0 {
        vec_add(unit_normal.scale(p), t_vec.scale((p * mu) / s))
    } else {
        unit_normal.scale(p)
    }
}

/// Euclidean distance from `force` to the 3D Coulomb friction cone `K_mu(n)`.
/// Returns `0.0` when `force` is inside (or on the boundary of) the cone.
#[must_use]
pub fn coulomb_cone_violation(force: Vec3, unit_normal: Vec3, mu: f64) -> f64 {
    let proj = project_coulomb_cone(force, unit_normal, mu);
    vec_norm(vec_sub(force, proj))
}

/// Redistribute statically indeterminate static-bearing contact impulses using
/// Davis--Yin 3-operator splitting, writing the redistributed impulses into
/// `workspace.balanced_impulses_ns()` (in the caller's original contact order)
/// and per-bearing loads into `workspace.bearing_loads()`.
///
/// # Errors
/// Returns [`SupportBalanceError`] on non-finite inputs, zero normals,
/// negative friction coefficients, missing/duplicate bearing references,
/// exceeded budgets, or cooperative cancellation via `cx`.
#[allow(clippy::too_many_lines)] // Single coherent admission, determinacy, MGS-basis, Davis-Yin, and receipt transaction.
pub fn balance_supports(
    contacts: &[SupportContact],
    bearings: &[BearingReference],
    config: &SupportBalanceConfig,
    workspace: &mut SupportBalanceWorkspace,
    cx: &Cx<'_>,
) -> Result<SupportBalanceReceipt, SupportBalanceError> {
    check_cancel(cx)?;
    validate_config(config)?;

    if contacts.len() > config.max_contacts {
        return Err(SupportBalanceError::BudgetExceeded {
            what: "contacts",
            requested: contacts.len(),
            maximum: config.max_contacts,
        });
    }
    if bearings.len() > config.max_bearings {
        return Err(SupportBalanceError::BudgetExceeded {
            what: "bearings",
            requested: bearings.len(),
            maximum: config.max_bearings,
        });
    }

    // Validate bearing references and sort deterministically by `bearing` ID
    // without allocating on warm calls.
    workspace.bearing_lookup.clear();
    for b in bearings {
        if !point_is_finite(b.joint_centroid_m) || !vec_is_finite(b.member_arm_m) {
            return Err(SupportBalanceError::InvalidInput {
                what: "bearing_reference",
                detail: format!("bearing {} contains non-finite coordinates", b.bearing),
            });
        }
        workspace.bearing_lookup.push(*b);
    }
    workspace
        .bearing_lookup
        .sort_unstable_by_key(|b| b.bearing);
    for pair in workspace.bearing_lookup.windows(2) {
        if pair[0].bearing == pair[1].bearing {
            return Err(SupportBalanceError::InvalidInput {
                what: "bearing_reference",
                detail: format!("duplicate bearing reference for id {}", pair[0].bearing),
            });
        }
    }

    // Validate contacts before modifying outputs.
    for (idx, c) in contacts.iter().enumerate() {
        if !point_is_finite(c.point_m) || !vec_is_finite(c.normal) || !vec_is_finite(c.impulse_ns) {
            return Err(SupportBalanceError::InvalidInput {
                what: "contact",
                detail: format!("contact {idx} contains non-finite coordinates or impulse"),
            });
        }
        if !c.friction_mu.is_finite() || c.friction_mu < 0.0 {
            return Err(SupportBalanceError::InvalidInput {
                what: "friction_mu",
                detail: format!(
                    "contact {idx} friction_mu must be finite and >= 0, got {}",
                    c.friction_mu
                ),
            });
        }
        let n_norm = vec_norm(c.normal);
        if !n_norm.is_finite() || n_norm <= 1e-12 {
            return Err(SupportBalanceError::InvalidInput {
                what: "normal",
                detail: format!("contact {idx} normal is degenerate (norm {n_norm})"),
            });
        }
        if workspace
            .bearing_lookup
            .binary_search_by_key(&c.bearing, |b| b.bearing)
            .is_err()
        {
            return Err(SupportBalanceError::InvalidInput {
                what: "bearing",
                detail: format!(
                    "contact {idx} references bearing {} missing from bearing references",
                    c.bearing
                ),
            });
        }
    }

    workspace.contacts.clear();
    workspace.bearings.clear();
    workspace.forces.clear();
    workspace.dual.clear();
    workspace.delta.clear();
    workspace.basis.clear();
    workspace.balanced_impulses_ns.clear();
    workspace.bearing_loads.clear();

    if contacts.is_empty() {
        return Ok(SupportBalanceReceipt {
            version: SUPPORT_BALANCE_RECEIPT_VERSION,
            authority: NumericalKind::Estimate,
            status: SupportBalanceStatus::Trivial,
            bearing_count: 0,
            contact_count: 0,
            equilibrium_rank: 0,
            iterations: 0,
            initial_bending_energy: 0.0,
            final_bending_energy: 0.0,
            max_force_resultant_residual_ns: 0.0,
            max_torque_resultant_residual_nms: 0.0,
            max_cone_violation_ns: 0.0,
        });
    }

    // Populate canonical contact records, then sort lexicographically so the
    // algorithm is bitwise-invariant to arbitrary input permutations.
    for (orig_index, c) in contacts.iter().enumerate() {
        let lookup_idx = workspace
            .bearing_lookup
            .binary_search_by_key(&c.bearing, |b| b.bearing)
            .unwrap_or(0);
        let bref = workspace.bearing_lookup[lookup_idx];
        let n_unit = c.normal.scale(1.0 / vec_norm(c.normal));
        let arm_m = vec_sub(
            c.point_m.delta_from(bref.joint_centroid_m),
            bref.member_arm_m,
        );
        workspace.contacts.push(InternalContact {
            orig_index,
            bearing_slot: 0,
            bearing_id: c.bearing,
            point_m: c.point_m,
            arm_m,
            normal: n_unit,
            friction_mu: c.friction_mu,
            orig_impulse_ns: c.impulse_ns,
        });
    }
    workspace.contacts.sort_unstable_by(cmp_internal_contact);

    // Group active bearings in ascending `bearing_id` order and assign `bearing_slot`.
    let n_contacts = workspace.contacts.len();
    for idx in 0..n_contacts {
        let bid = workspace.contacts[idx].bearing_id;
        let slot = match workspace.bearings.last() {
            Some(last) if last.bearing_id == bid => workspace.bearings.len() - 1,
            _ => {
                let lookup_idx = workspace
                    .bearing_lookup
                    .binary_search_by_key(&bid, |b| b.bearing)
                    .unwrap_or(0);
                let bref = workspace.bearing_lookup[lookup_idx];
                workspace.bearings.push(InternalBearing {
                    bearing_id: bid,
                    joint_centroid_m: bref.joint_centroid_m,
                    member_arm_m: bref.member_arm_m,
                    scale_m2: 0.0,
                    load_force_ns: VEC3_ZERO,
                    load_moment_nms: VEC3_ZERO,
                });
                workspace.bearings.len() - 1
            }
        };
        workspace.contacts[idx].bearing_slot = slot;
        let arm = workspace.contacts[idx].arm_m;
        let f0 = workspace.contacts[idx].orig_impulse_ns;
        let b = &mut workspace.bearings[slot];
        b.scale_m2 += arm.dot(arm);
        b.load_force_ns = vec_add(b.load_force_ns, f0);
        b.load_moment_nms = vec_add(b.load_moment_nms, vec_cross(arm, f0));
    }

    let n_bearings = workspace.bearings.len();
    if n_bearings > config.max_bearings {
        return Err(SupportBalanceError::BudgetExceeded {
            what: "active_bearings",
            requested: n_bearings,
            maximum: config.max_bearings,
        });
    }

    // Initialize forces, initial energy, and scale invariants.
    let mut lip_l = 0.0_f64;
    let mut initial_bending_energy = 0.0_f64;
    for b in &workspace.bearings {
        if b.scale_m2 > lip_l {
            lip_l = b.scale_m2;
        }
        initial_bending_energy += 0.5 * b.load_moment_nms.dot(b.load_moment_nms);
    }

    let mut total_force_orig = VEC3_ZERO;
    let mut magnitude = 0.0_f64;
    let mut p0_sum = VEC3_ZERO;
    for c in &workspace.contacts {
        workspace.forces.push(c.orig_impulse_ns);
        workspace.dual.push(VEC3_ZERO);
        workspace.delta.push(VEC3_ZERO);
        total_force_orig = vec_add(total_force_orig, c.orig_impulse_ns);
        magnitude += c.orig_impulse_ns.dot(c.orig_impulse_ns);
        p0_sum = vec_add(
            p0_sum,
            Vec3::new(c.point_m.x, c.point_m.y, c.point_m.z),
        );
    }
    let inv_n = 1.0 / (n_contacts as f64);
    let p0 = Point3::new(p0_sum.x * inv_n, p0_sum.y * inv_n, p0_sum.z * inv_n);

    let mut total_torque_orig = VEC3_ZERO;
    let mut char_len = 0.0_f64;
    for c in &workspace.contacts {
        let r = c.point_m.delta_from(p0);
        let rn = vec_norm(r);
        if rn > char_len {
            char_len = rn;
        }
        total_torque_orig = vec_add(total_torque_orig, vec_cross(r, c.orig_impulse_ns));
    }

    // Short-circuit 1: zero Lipschitz scale or zero impulse magnitude.
    if lip_l <= 0.0 || magnitude <= 0.0 {
        return Ok(finalize_outputs(
            workspace,
            p0,
            total_force_orig,
            total_torque_orig,
            SupportBalanceStatus::Trivial,
            0,
            0,
            initial_bending_energy,
        ));
    }

    // Short-circuit 2: single bearing (no multi-bearing indeterminacy).
    if n_bearings <= 1 {
        return Ok(finalize_outputs(
            workspace,
            p0,
            total_force_orig,
            total_torque_orig,
            SupportBalanceStatus::SingleBearing,
            0,
            0,
            initial_bending_energy,
        ));
    }

    // Short-circuit 3: bearing-scale static determinacy pre-check (`B <= 6`).
    // Linearly independent bearing normal wrench columns imply unique bearing
    // reactions (even if each foot has a 4-point patch!).
    if n_bearings <= 6 && bearings_are_statically_determinate(workspace, p0, char_len) {
        return Ok(finalize_outputs(
            workspace,
            p0,
            total_force_orig,
            total_torque_orig,
            SupportBalanceStatus::StaticallyDeterminate,
            0,
            0,
            initial_bending_energy,
        ));
    }

    // Build orthonormal basis of the 6 rigid-body equilibrium constraints in R^(3N)
    // via twice-orthogonalized modified Gram--Schmidt (drops dependent rows cleanly
    // for collinear/coplanar geometries).
    let eq_rank = build_equilibrium_basis(workspace, p0, char_len);
    // Davis--Yin theorem 2.1 admits any step gamma in (0, 2 / L); gamma = 1.5 / L
    // preserves strict Fejér monotonicity (2 - gamma * L / 2 = 1.25 > 1) while
    // speeding up contraction by 1.5x before safeguarded AA(6) acceleration.
    let step_gamma = 1.5 / lip_l;

    workspace.residual.resize(n_contacts, VEC3_ZERO);
    workspace.dy_fallback_forces.resize(n_contacts, VEC3_ZERO);
    workspace.dy_fallback_dual.resize(n_contacts, VEC3_ZERO);
    workspace.aa_prev_z.resize(n_contacts, VEC3_ZERO);
    workspace.aa_prev_r.resize(n_contacts, VEC3_ZERO);
    workspace.aa_dz.resize(AA_DEPTH * n_contacts, VEC3_ZERO);
    workspace.aa_dr.resize(AA_DEPTH * n_contacts, VEC3_ZERO);
    workspace.aa_z_cand.resize(n_contacts, VEC3_ZERO);

    let mut iterations = 0usize;
    let mut converged = false;
    let mut using_aa_candidate = false;
    let mut last_dy_res_sq = f64::INFINITY;
    let mut aa_has_prev = false;
    let mut aa_len = 0usize;
    let mut aa_head = 0usize;

    for iter in 0..config.max_iterations {
        if iter % CANCEL_POLL_STRIDE == 0 {
            check_cancel(cx)?;
        }
        iterations = iter + 1;

        // 1. Evaluate Davis--Yin residual `r = P_{C1}(f - dual - gamma * grad(f)) - f`
        //    and projected equilibrium increment `delta = P_{ker E}(dual + r)`.
        let mut change = eval_davis_yin_step(workspace, eq_rank, step_gamma);

        // 2. Monotone residual safeguard for safeguarded Type-II Anderson acceleration:
        //    if the extrapolated candidate did not stay within a tight factor of the
        //    previous Fejér-monotone Davis--Yin residual, discard the AA history and
        //    fall back to the saved exact Davis--Yin iterate.
        if using_aa_candidate {
            if !change.is_finite() || change > 1.25 * last_dy_res_sq {
                workspace
                    .forces
                    .copy_from_slice(&workspace.dy_fallback_forces);
                workspace.dual.copy_from_slice(&workspace.dy_fallback_dual);
                recompute_bearing_loads(workspace);
                aa_has_prev = false;
                aa_len = 0;
                aa_head = 0;
                change = eval_davis_yin_step(workspace, eq_rank, step_gamma);
            }
            using_aa_candidate = false;
        }

        // Compute and store the exact Fejér-monotone Davis--Yin successor `(x^+, d^+)`.
        for j in 0..n_contacts {
            let d_j = workspace.delta[j];
            let r_j = workspace.residual[j];
            workspace.dy_fallback_forces[j] = vec_add(workspace.forces[j], d_j);
            workspace.dy_fallback_dual[j] = vec_sub(vec_add(workspace.dual[j], r_j), d_j);
        }

        if change <= config.tol_sq * magnitude {
            workspace
                .forces
                .copy_from_slice(&workspace.dy_fallback_forces);
            workspace.dual.copy_from_slice(&workspace.dy_fallback_dual);
            converged = true;
            break;
        }

        last_dy_res_sq = change;

        // 3. Record `(dz, dr)` into the circular AA history buffer (`AA_DEPTH = 6`).
        if aa_has_prev {
            let slot = if aa_len < AA_DEPTH {
                let s = aa_len;
                aa_len += 1;
                s
            } else {
                let s = aa_head;
                aa_head = (aa_head + 1) % AA_DEPTH;
                s
            };
            let base = slot * n_contacts;
            for j in 0..n_contacts {
                let z_k = vec_add(workspace.forces[j], workspace.dual[j]);
                let r_k = workspace.residual[j];
                workspace.aa_dz[base + j] = vec_sub(z_k, workspace.aa_prev_z[j]);
                workspace.aa_dr[base + j] = vec_sub(r_k, workspace.aa_prev_r[j]);
                workspace.aa_prev_z[j] = z_k;
                workspace.aa_prev_r[j] = r_k;
            }
        } else {
            for j in 0..n_contacts {
                workspace.aa_prev_z[j] = vec_add(workspace.forces[j], workspace.dual[j]);
                workspace.aa_prev_r[j] = workspace.residual[j];
            }
            aa_has_prev = true;
        }

        // 4. Attempt safeguarded Type-II Anderson extrapolation on `T_DY(z) = z + r`.
        //    All coefficients depend strictly on Euclidean inner products, preserving
        //    exact SO(3) equivariance and canonical contact-order determinism.
        if aa_len > 0 && try_anderson_extrapolate(workspace, eq_rank, aa_len, aa_head) {
            recompute_bearing_loads(workspace);
            using_aa_candidate = true;
        } else {
            workspace
                .forces
                .copy_from_slice(&workspace.dy_fallback_forces);
            workspace.dual.copy_from_slice(&workspace.dy_fallback_dual);
            recompute_bearing_loads(workspace);
            using_aa_candidate = false;
        }
    }

    // Never return an unverified AA trial if the iteration budget expired on an AA step.
    if !converged && using_aa_candidate {
        workspace
            .forces
            .copy_from_slice(&workspace.dy_fallback_forces);
        workspace.dual.copy_from_slice(&workspace.dy_fallback_dual);
    }

    // Recompute bearing loads directly from final `forces` to eliminate any
    // accumulated floating-point drift across iterations.
    recompute_bearing_loads(workspace);

    let status = if converged {
        SupportBalanceStatus::Balanced
    } else {
        SupportBalanceStatus::MaxIterationsReached
    };
    Ok(finalize_outputs(
        workspace,
        p0,
        total_force_orig,
        total_torque_orig,
        status,
        eq_rank,
        iterations,
        initial_bending_energy,
    ))
}

fn validate_config(config: &SupportBalanceConfig) -> Result<(), SupportBalanceError> {
    if config.max_contacts == 0 || config.max_contacts > HARD_MAX_SUPPORT_CONTACTS {
        return Err(SupportBalanceError::InvalidInput {
            what: "max_contacts",
            detail: format!(
                "max_contacts {} outside 1..={HARD_MAX_SUPPORT_CONTACTS}",
                config.max_contacts
            ),
        });
    }
    if config.max_bearings == 0 || config.max_bearings > HARD_MAX_SUPPORT_BEARINGS {
        return Err(SupportBalanceError::InvalidInput {
            what: "max_bearings",
            detail: format!(
                "max_bearings {} outside 1..={HARD_MAX_SUPPORT_BEARINGS}",
                config.max_bearings
            ),
        });
    }
    if !config.tol_sq.is_finite() || config.tol_sq < 0.0 {
        return Err(SupportBalanceError::InvalidInput {
            what: "tol_sq",
            detail: format!("tol_sq must be finite and >= 0, got {}", config.tol_sq),
        });
    }
    Ok(())
}

fn bearings_are_statically_determinate(
    workspace: &mut SupportBalanceWorkspace,
    p0: Point3,
    char_len: f64,
) -> bool {
    let n_bearings = workspace.bearings.len();
    debug_assert!(n_bearings <= 6);
    let inv_len = if char_len > 1e-12 {
        1.0 / char_len
    } else {
        1.0
    };
    for col in &mut workspace.det_cols[..n_bearings] {
        *col = [0.0; 6];
    }
    for c in &workspace.contacts {
        let col = &mut workspace.det_cols[c.bearing_slot];
        let r = c.point_m.delta_from(p0);
        let m = vec_cross(r, c.normal).scale(inv_len);
        col[0] += c.normal.x;
        col[1] += c.normal.y;
        col[2] += c.normal.z;
        col[3] += m.x;
        col[4] += m.y;
        col[5] += m.z;
    }

    // Modified Gram--Schmidt (2 passes) on the `n_bearings` 6-vectors.
    for i in 0..n_bearings {
        let init_norm = det::sqrt(dot6(&workspace.det_cols[i], &workspace.det_cols[i]));
        if init_norm <= 1e-12 {
            return false;
        }
        for _pass in 0..2 {
            for prev in 0..i {
                let proj = dot6(&workspace.det_cols[prev], &workspace.det_cols[i]);
                for k in 0..6 {
                    workspace.det_cols[i][k] -= proj * workspace.det_cols[prev][k];
                }
            }
        }
        let norm = det::sqrt(dot6(&workspace.det_cols[i], &workspace.det_cols[i]));
        if norm <= RANK_REL_TOL * init_norm {
            return false;
        }
        let inv = 1.0 / norm;
        for k in 0..6 {
            workspace.det_cols[i][k] *= inv;
        }
    }
    true
}

fn build_equilibrium_basis(
    workspace: &mut SupportBalanceWorkspace,
    p0: Point3,
    char_len: f64,
) -> usize {
    let n = workspace.contacts.len();
    let inv_len = if char_len > 1e-12 {
        1.0 / char_len
    } else {
        1.0
    };
    workspace.basis.clear();
    workspace.basis.resize(6 * n, VEC3_ZERO);

    let axes = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    ];

    let mut rank = 0usize;
    for d in 0..6usize {
        let row_start = rank * n;
        let mut init_len_sq = 0.0_f64;
        for j in 0..n {
            let v = if d < 3 {
                axes[d]
            } else {
                let r = workspace.contacts[j].point_m.delta_from(p0).scale(inv_len);
                vec_cross(axes[d - 3], r)
            };
            workspace.basis[row_start + j] = v;
            init_len_sq += v.dot(v);
        }
        if init_len_sq <= 1e-24 {
            continue;
        }

        // Twice-is-enough Modified Gram--Schmidt against previously accepted rows.
        for _pass in 0..2 {
            for prev in 0..rank {
                let prev_start = prev * n;
                let mut proj = 0.0_f64;
                for j in 0..n {
                    proj += workspace.basis[prev_start + j].dot(workspace.basis[row_start + j]);
                }
                for j in 0..n {
                    let pv = workspace.basis[prev_start + j];
                    workspace.basis[row_start + j] =
                        vec_sub(workspace.basis[row_start + j], pv.scale(proj));
                }
            }
        }

        let mut norm_sq = 0.0_f64;
        for j in 0..n {
            let v = workspace.basis[row_start + j];
            norm_sq += v.dot(v);
        }
        if norm_sq <= RANK_REL_TOL * RANK_REL_TOL * init_len_sq {
            continue;
        }
        let inv_norm = 1.0 / det::sqrt(norm_sq);
        for j in 0..n {
            workspace.basis[row_start + j] = workspace.basis[row_start + j].scale(inv_norm);
        }
        rank += 1;
    }

    workspace.basis.truncate(rank * n);
    rank
}

fn recompute_bearing_loads(workspace: &mut SupportBalanceWorkspace) {
    for b in &mut workspace.bearings {
        b.load_force_ns = VEC3_ZERO;
        b.load_moment_nms = VEC3_ZERO;
    }
    for j in 0..workspace.contacts.len() {
        let c = workspace.contacts[j];
        let f_j = workspace.forces[j];
        let b = &mut workspace.bearings[c.bearing_slot];
        b.load_force_ns = vec_add(b.load_force_ns, f_j);
        b.load_moment_nms = vec_add(b.load_moment_nms, vec_cross(c.arm_m, f_j));
    }
}

fn eval_davis_yin_step(
    workspace: &mut SupportBalanceWorkspace,
    eq_rank: usize,
    step_gamma: f64,
) -> f64 {
    let n_contacts = workspace.contacts.len();
    let mut change = 0.0_f64;
    for j in 0..n_contacts {
        let c = workspace.contacts[j];
        let m_b = workspace.bearings[c.bearing_slot].load_moment_nms;
        let grad = vec_cross(m_b, c.arm_m);
        let f_j = workspace.forces[j];
        let dual_j = workspace.dual[j];
        let pre_proj = vec_sub(vec_sub(f_j, dual_j), grad.scale(step_gamma));
        let trial = project_coulomb_cone(pre_proj, c.normal, c.friction_mu);

        let diff = vec_sub(trial, f_j);
        change += diff.dot(diff);
        workspace.residual[j] = diff;
        workspace.delta[j] = vec_add(dual_j, diff);
    }
    project_onto_equilibrium_nullspace(workspace, eq_rank);
    change
}

fn try_anderson_extrapolate(
    workspace: &mut SupportBalanceWorkspace,
    eq_rank: usize,
    aa_len: usize,
    aa_head: usize,
) -> bool {
    let n = workspace.contacts.len();
    let p = aa_len.min(AA_DEPTH);
    if p == 0 {
        return false;
    }

    // Chronological slot ordering makes the small Gram system independent of ring phase.
    let mut slots = [0usize; AA_DEPTH];
    for (idx, slot_out) in slots.iter_mut().take(p).enumerate() {
        *slot_out = if aa_len < AA_DEPTH {
            idx
        } else {
            (aa_head + idx) % AA_DEPTH
        };
    }

    let mut gram = [[0.0_f64; AA_DEPTH]; AA_DEPTH];
    let mut rhs = [0.0_f64; AA_DEPTH];
    let mut trace = 0.0_f64;

    for a in 0..p {
        let base_a = slots[a] * n;
        let mut ra = 0.0_f64;
        for j in 0..n {
            ra += workspace.aa_dr[base_a + j].dot(workspace.residual[j]);
        }
        rhs[a] = ra;
        for b in a..p {
            let base_b = slots[b] * n;
            let mut dot = 0.0_f64;
            for j in 0..n {
                dot += workspace.aa_dr[base_a + j].dot(workspace.aa_dr[base_b + j]);
            }
            gram[a][b] = dot;
            gram[b][a] = dot;
        }
        trace += gram[a][a];
    }

    if !trace.is_finite() || trace <= 1.0e-30 {
        return false;
    }
    let reg = 1.0e-12 * trace;
    for (i, row) in gram.iter_mut().take(p).enumerate() {
        row[i] += reg;
    }

    // Solve `gram * gamma = rhs` via Gaussian elimination with partial pivoting on stack.
    for col in 0..p {
        let mut pivot_row = col;
        let mut pivot_abs = gram[col][col].abs();
        for (row, g_row) in gram.iter().enumerate().take(p).skip(col + 1) {
            let cand = g_row[col].abs();
            if cand > pivot_abs {
                pivot_abs = cand;
                pivot_row = row;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs <= 1.0e-24 * trace {
            return false;
        }
        if pivot_row != col {
            gram.swap(col, pivot_row);
            rhs.swap(col, pivot_row);
        }
        let inv_piv = 1.0 / gram[col][col];
        for row in (col + 1)..p {
            let factor = gram[row][col] * inv_piv;
            gram[row][col] = 0.0;
            for k in (col + 1)..p {
                gram[row][k] -= factor * gram[col][k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }

    let mut gamma = [0.0_f64; AA_DEPTH];
    let mut gamma_l1 = 0.0_f64;
    for col in (0..p).rev() {
        let mut sum = rhs[col];
        for k in (col + 1)..p {
            sum -= gram[col][k] * gamma[k];
        }
        let val = sum / gram[col][col];
        if !val.is_finite() {
            return false;
        }
        gamma[col] = val;
        gamma_l1 += val.abs();
    }
    if gamma_l1 > 1.0e4 {
        return false;
    }

    // Form `z_aa = (z_k + r_k) - sum_a gamma_a * (dz_a + dr_a)` and split onto `C_2` + `(ker E)^perp`.
    for j in 0..n {
        let mut z_aa = vec_add(
            vec_add(workspace.forces[j], workspace.dual[j]),
            workspace.residual[j],
        );
        for a in 0..p {
            let base_a = slots[a] * n;
            let step_a = vec_add(workspace.aa_dz[base_a + j], workspace.aa_dr[base_a + j]);
            z_aa = vec_sub(z_aa, step_a.scale(gamma[a]));
        }
        if !vec_is_finite(z_aa) {
            return false;
        }
        let diff_from_f = vec_sub(z_aa, workspace.forces[j]);
        workspace.aa_z_cand[j] = diff_from_f;
        workspace.delta[j] = diff_from_f;
    }

    project_onto_equilibrium_nullspace(workspace, eq_rank);
    for j in 0..n {
        let d_j = workspace.delta[j];
        workspace.forces[j] = vec_add(workspace.forces[j], d_j);
        workspace.dual[j] = vec_sub(workspace.aa_z_cand[j], d_j);
    }
    true
}

fn project_onto_equilibrium_nullspace(workspace: &mut SupportBalanceWorkspace, rank: usize) {
    let n = workspace.contacts.len();
    // Two orthogonalization passes eliminate cancellation drift on eccentric bearings.
    for _pass in 0..2 {
        for r in 0..rank {
            let row_start = r * n;
            let mut proj = 0.0_f64;
            for j in 0..n {
                proj += workspace.basis[row_start + j].dot(workspace.delta[j]);
            }
            for j in 0..n {
                let bv = workspace.basis[row_start + j];
                workspace.delta[j] = vec_sub(workspace.delta[j], bv.scale(proj));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_outputs(
    workspace: &mut SupportBalanceWorkspace,
    p0: Point3,
    total_force_orig: Vec3,
    total_torque_orig: Vec3,
    status: SupportBalanceStatus,
    equilibrium_rank: usize,
    iterations: usize,
    initial_bending_energy: f64,
) -> SupportBalanceReceipt {
    let n = workspace.contacts.len();
    workspace.balanced_impulses_ns.resize(n, VEC3_ZERO);

    let mut total_force_after = VEC3_ZERO;
    let mut total_torque_after = VEC3_ZERO;
    let mut max_cone_violation_ns = 0.0_f64;

    for j in 0..n {
        let c = workspace.contacts[j];
        let f_j = workspace.forces[j];
        workspace.balanced_impulses_ns[c.orig_index] = f_j;

        total_force_after = vec_add(total_force_after, f_j);
        let r = c.point_m.delta_from(p0);
        total_torque_after = vec_add(total_torque_after, vec_cross(r, f_j));

        let viol = coulomb_cone_violation(f_j, c.normal, c.friction_mu);
        if viol > max_cone_violation_ns {
            max_cone_violation_ns = viol;
        }
    }

    let mut final_bending_energy = 0.0_f64;
    workspace.bearing_loads.clear();
    for b in &workspace.bearings {
        final_bending_energy += 0.5 * b.load_moment_nms.dot(b.load_moment_nms);
        workspace.bearing_loads.push(BearingSupportLoad {
            bearing: b.bearing_id,
            force_impulse_ns: b.load_force_ns,
            centroid_moment_nms: b.load_moment_nms,
        });
    }

    let max_force_resultant_residual_ns = vec_norm(vec_sub(total_force_after, total_force_orig));
    let max_torque_resultant_residual_nms =
        vec_norm(vec_sub(total_torque_after, total_torque_orig));

    SupportBalanceReceipt {
        version: SUPPORT_BALANCE_RECEIPT_VERSION,
        authority: NumericalKind::Estimate,
        status,
        bearing_count: workspace.bearings.len(),
        contact_count: n,
        equilibrium_rank,
        iterations,
        initial_bending_energy,
        final_bending_energy,
        max_force_resultant_residual_ns,
        max_torque_resultant_residual_nms,
        max_cone_violation_ns,
    }
}

fn check_cancel(cx: &Cx<'_>) -> Result<(), SupportBalanceError> {
    if cx.checkpoint().is_err() {
        Err(SupportBalanceError::Cancelled)
    } else {
        Ok(())
    }
}

fn cmp_f64_canonical(a: f64, b: f64) -> Ordering {
    let ca = if a == 0.0 { 0.0 } else { a };
    let cb = if b == 0.0 { 0.0 } else { b };
    ca.total_cmp(&cb)
}

fn cmp_internal_contact(a: &InternalContact, b: &InternalContact) -> Ordering {
    a.bearing_id
        .cmp(&b.bearing_id)
        .then_with(|| cmp_f64_canonical(a.point_m.x, b.point_m.x))
        .then_with(|| cmp_f64_canonical(a.point_m.y, b.point_m.y))
        .then_with(|| cmp_f64_canonical(a.point_m.z, b.point_m.z))
        .then_with(|| cmp_f64_canonical(a.normal.x, b.normal.x))
        .then_with(|| cmp_f64_canonical(a.normal.y, b.normal.y))
        .then_with(|| cmp_f64_canonical(a.normal.z, b.normal.z))
        .then_with(|| cmp_f64_canonical(a.friction_mu, b.friction_mu))
        .then_with(|| cmp_f64_canonical(a.orig_impulse_ns.x, b.orig_impulse_ns.x))
        .then_with(|| cmp_f64_canonical(a.orig_impulse_ns.y, b.orig_impulse_ns.y))
        .then_with(|| cmp_f64_canonical(a.orig_impulse_ns.z, b.orig_impulse_ns.z))
}

#[inline]
fn dot6(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
}

const VEC3_ZERO: Vec3 = Vec3 {
    x: 0.0,
    y: 0.0,
    z: 0.0,
};

#[inline]
fn vec_cross(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )
}

#[inline]
fn vec_add(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.x + b.x, a.y + b.y, a.z + b.z)
}

#[inline]
fn vec_sub(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.x - b.x, a.y - b.y, a.z - b.z)
}

#[inline]
fn vec_norm(v: Vec3) -> f64 {
    det::sqrt(v.dot(v))
}

#[inline]
fn vec_is_finite(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

#[inline]
fn point_is_finite(p: Point3) -> bool {
    p.x.is_finite() && p.y.is_finite() && p.z.is_finite()
}
