//! `[M]` Moonshot: barrier-free Augmented Lagrangian Incremental Potential Contact
//! (AL IPC) per Li et al. (arXiv:2512.12151) and MuJoCo 4.1.1 (`engine_ipc.c`,
//! `engine_collision_continuous.c`), gated strictly behind feature `ipc-al`
//! (`bead frankensim-mujoco-robotics-k6d9k.39`).
//!
//! # `[M]` Moonshot No-Claim Contract
//!
//! This module is an opt-in `[M]` experimental lane; enabling `ipc-al` does **not**
//! promote it into the default certified `fs-contact` workspace contract:
//!
//! - **Straight-segment motion assumption**: conservative advancement CCD sweeps
//!   linear vertex displacements `x_i(t) = x_i + t * dx_i`. Vertices attached to
//!   nonlinearly rotating parent joint chains (`Hinge`, `Ball`, `Free`, or
//!   `CustomNonlinear`) and free vertices parented under jointed articulated trees
//!   are **refused loudly** (`IpcAlError::UnsupportedParentJointChain` /
//!   `IpcAlError::FreeVertexUnderJointedTree`), matching MuJoCo 4.1.1's `mjERROR`
//!   scope guard.
//! - **Scale-sensitive defaults**: `DEFAULT_DELTA_CAP_M = 1 mm`,
//!   `DEFAULT_DETECTION_BAND_M = 3 mm`, `DEFAULT_OMEGA_SQ = 5e7 s^-2`, and
//!   `DEFAULT_FRICTION_V_EPS_MPS = 1e-3 m/s` are calibrated for metre-scale models
//!   with millimetre-thick flexes at 1--2 ms time steps; other scales must override
//!   [`IpcAlConfig`] explicitly.
//! - **No exact Coulomb complementarity claim**: friction is lagged and
//!   viscously regularized (`v_eps`), contributing an `Estimate`-authority PSD
//!   damping block for `DiscreteMetric` injection (no exact stick-slip or adjoint
//!   uniqueness claim).
//! - **No global initial-feasibility repair**: pairs entering with `g0 <= 0` fail
//!   closed with [`IpcAlError::InitialInterpenetration`] rather than inventing an
//!   uncertified untangling step.
//!
//! # Core Components
//!
//! 1. **Barrier-free AL normal contact**: per-pair multiplier `lambda >= 0`,
//!    penalty `mu = omega^2 * m_min`, decayed penalty `scale = 0.9^cexp * mu`
//!    (explicit FMA-free multiplication loop), active for `dd = g_raw - lambda / mu < 0`
//!    with unilateral energy `0.5 * scale * dd^2`, gradient `scale * dd * grad(g_raw)`,
//!    and PSD rank-1 Gauss--Newton Hessian `scale * grad * grad^T`.
//! 2. **Midsurface gap & 1D rod physical standoff**: flex radii are never subtracted
//!    from 2D/3D cloth/shell CCD gaps (standoff capped at `delta_cap <= 1 mm`);
//!    circular 1D rods use true physical radii (`r1 + r2` rod-rod, `r` rod-geom).
//! 3. **Deterministic seam deduplication** (`BTreeMap`, zero `HashMap`): coincident
//!    same-type pairs are merged onto an order-independent canonical representative,
//!    multipliers accumulate onto the representative, dual updates run once, and
//!    multipliers split equally back across duplicates while keeping **all**
//!    duplicates in the active set for CCD safety.
//! 4. **Order-independent mirror-symmetric warm start**: cross-step state lives on
//!    vertices (`flexvert_lambda`, `flexvert_conage`, `flexvert_engaged`), never
//!    keyed by pair array index, so reflecting coordinates across `x = 0` preserves
//!    symmetry to `<= 1e-12` even when candidate pair order is reversed.
//! 5. **Lagged Coulomb friction + 1D DER rod axial twist coupling**: smooth C1
//!    mollifier (or clamped viscous) damping rows injected as a PSD block, coupling
//!    sliding friction into circular 1D rod twist DOFs via lever arm
//!    `J_theta = -sgn * r * ((e_hat x n) . t)`, yielding axial torque
//!    `tau_twist = -sgn * r * ((e_hat x n) . f_t)`.
//! 6. **FMA-safe conservative advancement CCD (`mjc_advance`, `<= 32` iters)**:
//!    closes at most 80% of initial gap per outer step (`g_target = 0.2 * g0`),
//!    subtracts mean displacement **only** for same-body self-contact, and uses
//!    explicit `x + if dk != 0.0 { t * dk } else { 0.0 }` updates.

#![cfg(feature = "ipc-al")]
#![forbid(unsafe_code)]

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};

use fs_math::det;
use fs_solver::precond::eisenstat_sgs::{
    DEFAULT_OMEGA, EisenstatSgs, EisenstatWorkspace, pcg_eisenstat_sgs,
};
pub use fs_sparse::{Coo, Csr};

/// Machine-readable explicit `[M]` Moonshot no-claim disclosure string.
pub const IPC_AL_NO_CLAIM_CONTRACT: &str = "fs-contact::ipc_al is an opt-in [M] Moonshot feature \
(feature = \"ipc-al\"). No claim of certification for nonlinearly rotating parent joint chains \
(refused loudly), no claim of exact non-smooth Coulomb stick-slip complementarity (lagged \
regularized Estimate damping), no claim of initial-interpenetration repair (fails closed on \
g0 <= 0), and no claim of scale invariance without rescaling IpcAlConfig thresholds.";

/// Default squared natural contact frequency `omega^2` [s^-2] (`mjFLEXCONTACT_OMEGA2`).
pub const DEFAULT_OMEGA_SQ: f64 = 5.0e7_f64;

/// Fallback mass [kg] when every vertex in a contact pair is pinned with mass `0`.
pub const ALL_PINNED_FALLBACK_MASS_KG: f64 = 1.0e-9_f64;

/// Elastic stiffness mass-floor factor (`IPC_ELASTIC_MU_SCALE = 20.0`, MuJoCo `engine_ipc.c:774`).
///
/// Ensures contact AL penalty stiffness `omega^2 * m_node >= (20/3) * sum tr(K_aa)`
/// on stiff lightweight deformable nodes without h*damping inflation.
pub const IPC_ELASTIC_MU_SCALE: f64 = 20.0_f64;

/// Maximum effective vertex mass cap relative to the largest dynamic node mass (`1e4 * m_dyn_max`).
pub const IPC_EFFECTIVE_MASS_CAP_MULT: f64 = 1.0e4_f64;

/// Quiet-step stiffness decay base (`IPC_DECAY = 0.9`, `scale = 0.9^cexp * mu`).
pub const PENALTY_DECAY_FACTOR: f64 = 0.9_f64;

/// Maximum decay exponent evaluated in [`decayed_penalty_scale`] (`0.9^8192 == 0.0` in IEEE-754).
pub const MAX_DECAY_EXPONENT: u32 = 8192;

/// Quiet updates tolerated before a previously engaged pair begins decaying (`ipc_cntExp`).
pub const ENGAGED_QUIET_GRACE: u32 = 6;

/// Quiet updates before a never-engaged pair is evicted from the active set (`IPC_ASET_AGE`).
pub const DEFAULT_FRESH_EVICT_AGE: u32 = 25;

/// Quiet updates before a previously engaged pair is evicted from the active set (`IPC_EVICT`).
pub const DEFAULT_ENGAGED_EVICT_AGE: u32 = 44;

/// Default maximum 2D/3D cloth/shell rest standoff `delta_cap` [m] (`1 mm`, `IPC_DELTACAP`).
pub const DEFAULT_DELTA_CAP_M: f64 = 1.0e-3_f64;

/// Default detection band `g_hat` [m] (`3 * delta_cap = 3 mm`, `IPC_GHAT`).
pub const DEFAULT_DETECTION_BAND_M: f64 = 3.0_f64 * DEFAULT_DELTA_CAP_M;

/// Default regularized viscous friction slip threshold `v_eps` [m/s] (`mjFLEXCONTACT_VSLIP`).
pub const DEFAULT_FRICTION_V_EPS_MPS: f64 = 1.0e-3_f64;

/// Default resting gap margin fraction for lagged friction activation (`IPC_FRIC_REST`).
pub const DEFAULT_FRICTION_REST_FRAC: f64 = 0.1_f64;

/// Hard upper bound on `mjc_advance` conservative advancement iterations.
pub const MAX_CCD_ITERS: usize = 32;

/// Default remaining gap fraction (`0.2` => closes at most 80% of gap per outer step).
pub const DEFAULT_CCD_REMAINING_GAP_FRAC: f64 = 0.2_f64;

/// Relative room convergence tolerance in conservative advancement (`1e-9 * g0`).
pub const DEFAULT_CCD_ROOM_REL_TOL: f64 = 1.0e-9_f64;

/// Minimum distance norm [m] used to define a unit contact normal (`mjMINVAL`).
pub const MIN_GAP_NORMAL_NORM: f64 = 1.0e-15_f64;

/// Minimum accepted CCD fraction before declaring zero progress (`IPC_ALPHA_LB`).
pub const DEFAULT_ALPHA_LOWER_BOUND: f64 = 1.0e-6_f64;

/// Default maximum outer Augmented Lagrangian iterations per time step.
pub const DEFAULT_MAX_OUTER_ITERS: usize = 24;

/// Default Eisenstat SGS PCG relative residual tolerance for inner linear solves.
pub const DEFAULT_PCG_TOL: f64 = 1.0e-13_f64;

/// Default Eisenstat SGS PCG iteration cap for inner linear solves.
pub const DEFAULT_PCG_MAX_ITERS: usize = 2000;

/// Default step-convergence velocity tolerance [m/s] (`|dx|_inf <= tol * dt`).
pub const DEFAULT_VEL_CONV_TOL_MPS: f64 = 1.0e-5_f64;

/// Default cap on active contact pairs in [`IpcAlState`].
pub const DEFAULT_MAX_ACTIVE_PAIRS: usize = 65_536;

/// Minimum active barycentric weight magnitude kept in seam deduplication keys.
pub const SEAM_WEIGHT_ACTIVE_TOL: f64 = 1.0e-6_f64;

/// Maximum normalized weight difference for two pairs to be deemed coincident on a seam.
pub const SEAM_WEIGHT_MATCH_TOL: f64 = 1.0e-5_f64;

/// Relative gap tolerance for seam deduplication.
pub const SEAM_GAP_REL_TOL: f64 = 1.0e-6_f64;

/// Minimum sign-normalized normal cosine for seam deduplication.
pub const SEAM_NORMAL_DOT_MIN: f64 = 0.999_f64;

/// Cohesive adhesion peak-force separation fraction `d_p = 0.25 * d_a` (MuJoCo `20a2a58`, `IPC_ADH_PEAK`).
pub const IPC_ADH_PEAK: f64 = 0.25_f64;

/// Minimum normal alignment cosine for one-sided 2D shell adhesion gating (`IPC_ADH_SIDE_COS`).
pub const IPC_ADH_SIDE_COS: f64 = 0.2_f64;

/// Minimum `|normal · face_normal|` cosine for 2D face-to-face self-adhesion (`IPC_ADH_SELF_COS`).
pub const IPC_ADH_SELF_COS: f64 = 0.5_f64;

/// Outer iteration cap when active cohesive adhesion is debonding (`IPC_ADH_OUTER_CAP`).
pub const IPC_ADH_OUTER_CAP: usize = 64;

/// One-sided or double-sided adhesion gating for 2D deformable shells (MuJoCo `20a2a58`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IpcAdhesionSide {
    /// Both faces of a 2D shell are sticky (default).
    #[default]
    Both,
    /// Only the positive-normal face (`+vnrm`) is sticky.
    Pos,
    /// Only the negative-normal face (`-vnrm`) is sticky.
    Neg,
}

/// Per-body cohesive adhesion parameters for AL-IPC deformable flexes (`20a2a58`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IpcAdhesionBodySpec {
    /// Peak normal cohesive stress `sigma >= 0` [Pa] (`F_max = sigma * A_v`).
    pub stress_pa: f64,
    /// Detachment separation `d_a` [m] (`<= 0` falls back to `2 * detection_band_m`).
    pub detachment_gap_m: f64,
    /// One-sided or double-sided sticky face gating for 2D shells.
    pub side: IpcAdhesionSide,
    /// Contact priority used for priority-respecting mixing against geoms and other flexes.
    pub priority: i32,
}

impl Default for IpcAdhesionBodySpec {
    fn default() -> Self {
        Self {
            stress_pa: 0.0_f64,
            detachment_gap_m: 0.0_f64,
            side: IpcAdhesionSide::Both,
            priority: 0,
        }
    }
}

/// Per-geom cohesive adhesion parameters (MuJoCo `geom_adhesion`, `geom_gap`, `geom_priority`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct IpcAdhesionGeomSpec {
    /// Peak per-vertex adhesive pull force `>= 0` [N].
    pub force_n: f64,
    /// Detachment separation `d_a` [m] (`<= 0` falls back to `2 * detection_band_m`).
    pub detachment_gap_m: f64,
    /// Contact priority (higher priority overrides lower; e.g. `priority > flex.priority`
    /// with `force_n == 0` models a non-stick release liner).
    pub priority: i32,
}

/// Optional per-step cohesive flex adhesion configuration (`20a2a58`, zero overhead when `None`).
#[derive(Debug, Clone, Copy)]
pub struct IpcAdhesionConfig<'a> {
    /// Per-body cohesive parameters (aligned with `params.body_dims`).
    pub body_specs: &'a [IpcAdhesionBodySpec],
    /// Optional per-geom cohesive/priority parameters (aligned with `params.geoms`; empty = default 0).
    pub geom_specs: &'a [IpcAdhesionGeomSpec],
    /// Rest-configuration boundary dual area `A_v` [m^2] per vertex (from [`ipc_vertex_dual_areas`]).
    pub vertex_dual_areas: &'a [f64],
    /// 2D shell boundary triangles used to compute live area-weighted vertex normals `vnrm`
    /// for one-sided (`Pos`/`Neg`) and self-adhesion (`IPC_ADH_SELF_COS`) gating.
    pub shell_triangles: &'a [[usize; 3]],
}

/// Evaluated per-pair cohesive adhesion peak force `F_max` [N] and detachment range `d_a` [m].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PairAdhesionParams {
    /// Cohesive peak force `F_max` [N] (`0.0` when pair is non-adhesive, unbonded, or gated off).
    pub fmax_n: f64,
    /// Cohesive detachment separation `d_a` [m] (`G_c_pair = 0.5 * fmax_n * da_m`).
    pub da_m: f64,
}

/// Topological dimension of a deformable flex body.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FlexDim {
    /// 1D circular Discrete Elastic Rod / cable (uses true physical radii as standoffs).
    Rod1D,
    /// 2D cloth / membrane / shell (midsurface CCD gap, standoff capped at `delta_cap`).
    Shell2D,
    /// 3D volumetric boundary shell (midsurface CCD gap, standoff capped at `delta_cap`).
    Solid3D,
}

/// Gap offset convention used during conservative advancement CCD.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CcdGapMode {
    /// Never subtract flex radii from CCD gap (exact MuJoCo 4.1.1 convention).
    ///
    /// AL rest standoff still enforces `r1 + r2` / `r` for 1D rods and `min(band, delta_cap)`
    /// for 2D/3D shells/solids, keeping strictly positive CCD clearance at rest without lock.
    Midsurface,
    /// Subtract physical radii (`r1 + r2` rod-rod, `r` rod-geom, `r_1d` rod-shell) from CCD gap
    /// for pairs involving a [`FlexDim::Rod1D`], while keeping 2D/3D pairs strictly midsurface.
    ///
    /// Pair with a small positive `rod_al_cushion_m` when strict `d - (r1 + r2) > 0` equilibrium
    /// clearance is required without float64 ULP locking.
    PhysicalRodSurface,
}

/// Tangential speed regularization law for lagged Coulomb friction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrictionRegularization {
    /// Smooth `C^1` IPC mollifier `f_1(v) = -(v/v_eps)^2 + 2*(v/v_eps)` for `v < v_eps`, else `1`.
    SmoothC1Mollifier,
    /// MuJoCo 4.1.1 `mjd_flexContactFriction` clamped viscous law `mu * f_n / max(v, v_eps)`.
    ClampedViscous,
}

/// Kind of joint along a pinned vertex's kinematic parent chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParentJointKind {
    /// Fixed weld to static world frame (linear, supported).
    Static,
    /// Prismatic translation joint (moves vertices on straight lines, supported).
    Slide,
    /// Revolute hinge joint (moves vertices on circular arcs, **refused**).
    Hinge,
    /// Spherical ball joint (moves vertices on spheres, **refused**).
    Ball,
    /// 6-DOF rigid free joint (rotational arcs, **refused**).
    Free,
    /// Any other nonlinear joint kinematics (**refused**).
    CustomNonlinear,
}

impl ParentJointKind {
    /// Returns `true` iff this joint produces purely linear world vertex trajectories.
    #[must_use]
    pub const fn is_supported_linear(self) -> bool {
        matches!(self, Self::Static | Self::Slide)
    }
}

/// One joint entry along a vertex's parent kinematic chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParentJointSpec {
    /// Stable caller joint identifier reported in refusal diagnostics.
    pub joint_id: usize,
    /// Joint kinematic type.
    pub kind: ParentJointKind,
}

/// Kinematic attachment status of a deformable vertex.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VertexAttachment {
    /// Free 3-DOF vertex moving in the static world frame (supported).
    FreeWorld,
    /// Free vertex whose slide frame moves with a jointed articulated tree (**refused**).
    FreeUnderJointedTree {
        /// Parent body identifier.
        body_id: usize,
        /// Articulated tree identifier.
        tree_id: usize,
    },
    /// Pinned vertex attached to a body driven by `parent_chain` (supported only if all linear).
    Pinned {
        /// Parent body identifier.
        body_id: usize,
        /// Kinematic joints from root to `body_id`.
        parent_chain: Vec<ParentJointSpec>,
    },
}

/// Typed fail-closed refusal errors for barrier-free AL IPC.
#[derive(Debug, Clone, PartialEq)]
pub enum IpcAlError {
    /// Vertex is pinned to a body whose parent chain contains a nonlinear/rotating joint.
    UnsupportedParentJointChain {
        /// Offending vertex index.
        vertex: usize,
        /// Parent body identifier.
        body_id: usize,
        /// Offending joint identifier.
        joint_id: usize,
        /// Offending joint kinematic type.
        joint_kind: ParentJointKind,
    },
    /// Free deformable vertex resides beneath a jointed articulated body tree.
    FreeVertexUnderJointedTree {
        /// Offending vertex index.
        vertex: usize,
        /// Parent body identifier.
        body_id: usize,
        /// Articulated tree identifier.
        tree_id: usize,
    },
    /// Merging candidate pairs would exceed `config.max_active_pairs`.
    ActiveSetBudgetExceeded {
        /// Existing retained active pairs.
        current: usize,
        /// Total distinct active pairs required after merge.
        requested: usize,
        /// Configured hard ceiling.
        max_active_pairs: usize,
    },
    /// Pair entered CCD with non-positive gap (`g0 <= 0`).
    InitialInterpenetration {
        /// Zero-based index into the evaluated pair slice.
        pair_index: usize,
        /// Measured initial CCD gap [m] (`<= 0`).
        gap_m: f64,
        /// CCD standoff subtracted [m].
        standoff_m: f64,
    },
    /// Invalid configuration parameter.
    InvalidConfig(&'static str),
    /// Non-finite scalar or vector input.
    NonFiniteInput(&'static str),
    /// Slice index out of bounds or mismatched slice lengths.
    IndexOutOfBounds {
        /// Call-site description.
        context: &'static str,
        /// Offending index or actual length.
        index: usize,
        /// Valid upper bound or expected length.
        len: usize,
    },
    /// Invalid body geometry constraint (e.g. non-positive radius on a 1D circular rod).
    InvalidBodyDimension {
        /// Offending body index.
        body_id: usize,
        /// Human-readable reason.
        detail: &'static str,
    },
    /// Inner Eisenstat SGS PCG linear solve failed.
    LinearSolveFailed {
        /// Outer iteration index.
        outer_iter: usize,
        /// Diagnostic detail.
        detail: String,
    },
}

impl fmt::Display for IpcAlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedParentJointChain {
                vertex,
                body_id,
                joint_id,
                joint_kind,
            } => write!(
                f,
                "IPC-AL refuses vertex {vertex} pinned to body {body_id}: parent joint {joint_id} \
                 has unsupported nonlinear kind {joint_kind:?}; attach only to static or slide chains"
            ),
            Self::FreeVertexUnderJointedTree {
                vertex,
                body_id,
                tree_id,
            } => write!(
                f,
                "IPC-AL refuses free vertex {vertex} under jointed body {body_id} (tree {tree_id}); \
                 pin the vertex to a slide/static body or attach the flex to world"
            ),
            Self::ActiveSetBudgetExceeded {
                current,
                requested,
                max_active_pairs,
            } => write!(
                f,
                "IPC-AL active-set budget exceeded: retained {current}, requested {requested}, \
                 limit {max_active_pairs}"
            ),
            Self::InitialInterpenetration {
                pair_index,
                gap_m,
                standoff_m,
            } => write!(
                f,
                "IPC-AL CCD refused pair {pair_index}: initial gap {gap_m:.6e} m <= 0 \
                 (standoff {standoff_m:.6e} m)"
            ),
            Self::InvalidConfig(msg) => write!(f, "IPC-AL invalid config: {msg}"),
            Self::NonFiniteInput(msg) => write!(f, "IPC-AL non-finite input: {msg}"),
            Self::IndexOutOfBounds {
                context,
                index,
                len,
            } => write!(
                f,
                "IPC-AL index/length mismatch in {context}: got {index}, expected <={len}"
            ),
            Self::InvalidBodyDimension { body_id, detail } => {
                write!(f, "IPC-AL body {body_id} invalid dimension: {detail}")
            }
            Self::LinearSolveFailed { outer_iter, detail } => {
                write!(
                    f,
                    "IPC-AL inner solve failed at outer iter {outer_iter}: {detail}"
                )
            }
        }
    }
}

impl core::error::Error for IpcAlError {}

/// Configuration parameters for barrier-free Augmented Lagrangian IPC.
#[derive(Debug, Clone, PartialEq)]
pub struct IpcAlConfig {
    /// Squared natural contact frequency `omega^2` [s^-2] (`mu = omega^2 * m_min`).
    pub omega_sq: f64,
    /// Standoff cap `delta_cap` [m] for 2D/3D cloth/shell pairs (must be `> 0`, default `1 mm`).
    pub delta_cap_m: f64,
    /// Global pair detection band `g_hat` [m] (default `3 mm`).
    pub detection_band_m: f64,
    /// Optional extra cushion [m] added to 1D rod AL standoff above `r1 + r2` / `r` (`>= 0`).
    pub rod_al_cushion_m: f64,
    /// CCD gap offset convention (`Midsurface` vs `PhysicalRodSurface`).
    pub ccd_gap_mode: CcdGapMode,
    /// Maximum `mjc_advance` conservative advancement iterations (`1..=32`).
    pub ccd_max_iters: usize,
    /// Fraction of initial gap `g0` preserved per outer CCD step (default `0.2`, max 80% closure).
    pub ccd_remaining_gap_frac: f64,
    /// Quiet updates before evicting a never-engaged pair.
    pub fresh_evict_age: u32,
    /// Quiet updates before evicting a previously engaged pair.
    pub engaged_evict_age: u32,
    /// Hard budget on active contact pairs.
    pub max_active_pairs: usize,
    /// Contact dimension (`1` = frictionless normal only, `>= 3` = lagged Coulomb friction).
    pub condim: u8,
    /// Coulomb friction coefficient (`>= 0`).
    pub friction_coeff: f64,
    /// Regularized viscous slip speed threshold `v_eps` [m/s] (default `1e-3`).
    pub friction_v_eps_mps: f64,
    /// Resting gap margin as a fraction of pair standoff for lagged friction activation.
    pub friction_rest_frac: f64,
    /// Smooth C1 mollifier vs clamped viscous friction regularization.
    pub friction_regularization: FrictionRegularization,
    /// Maximum outer Augmented Lagrangian iterations per step.
    pub max_outer_iters: usize,
    /// Outer step-convergence velocity threshold [m/s].
    pub vel_conv_tol_mps: f64,
    /// Inner Eisenstat SGS PCG relative residual tolerance.
    pub pcg_tol: f64,
    /// Inner Eisenstat SGS PCG iteration cap.
    pub pcg_max_iters: usize,
    /// When `false` (default, matching MuJoCo `engine_ipc.c:292`), dual update uses `mu`;
    /// when `true`, dual update uses the decayed penalty `scale = 0.9^cexp * mu`.
    pub dual_uses_decayed_scale: bool,
    /// Explicit opt-in `Estimate`-mode `mjc_advance` `g0 <= 0` skip (MuJoCo `9febe7c`).
    ///
    /// Default `false` preserves strict fail-closed [`IpcAlError::InitialInterpenetration`]
    /// on any initially penetrating pair.
    pub skip_initial_penetration_estimate: bool,
}

impl Default for IpcAlConfig {
    fn default() -> Self {
        Self {
            omega_sq: DEFAULT_OMEGA_SQ,
            delta_cap_m: DEFAULT_DELTA_CAP_M,
            detection_band_m: DEFAULT_DETECTION_BAND_M,
            rod_al_cushion_m: 0.0_f64,
            ccd_gap_mode: CcdGapMode::Midsurface,
            ccd_max_iters: MAX_CCD_ITERS,
            ccd_remaining_gap_frac: DEFAULT_CCD_REMAINING_GAP_FRAC,
            fresh_evict_age: DEFAULT_FRESH_EVICT_AGE,
            engaged_evict_age: DEFAULT_ENGAGED_EVICT_AGE,
            max_active_pairs: DEFAULT_MAX_ACTIVE_PAIRS,
            condim: 3,
            friction_coeff: 0.0_f64,
            friction_v_eps_mps: DEFAULT_FRICTION_V_EPS_MPS,
            friction_rest_frac: DEFAULT_FRICTION_REST_FRAC,
            friction_regularization: FrictionRegularization::SmoothC1Mollifier,
            max_outer_iters: DEFAULT_MAX_OUTER_ITERS,
            vel_conv_tol_mps: DEFAULT_VEL_CONV_TOL_MPS,
            pcg_tol: DEFAULT_PCG_TOL,
            pcg_max_iters: DEFAULT_PCG_MAX_ITERS,
            dual_uses_decayed_scale: false,
            skip_initial_penetration_estimate: false,
        }
    }
}

impl IpcAlConfig {
    /// Validate all fields strictly, failing closed with [`IpcAlError::InvalidConfig`].
    pub fn validate(&self) -> Result<(), IpcAlError> {
        if !(self.omega_sq.is_finite() && self.omega_sq > 0.0_f64) {
            return Err(IpcAlError::InvalidConfig("omega_sq must be finite and > 0"));
        }
        if !(self.delta_cap_m.is_finite() && self.delta_cap_m > 0.0_f64) {
            return Err(IpcAlError::InvalidConfig(
                "delta_cap_m must be finite and > 0",
            ));
        }
        if !(self.detection_band_m.is_finite() && self.detection_band_m > 0.0_f64) {
            return Err(IpcAlError::InvalidConfig(
                "detection_band_m must be finite and > 0",
            ));
        }
        if !(self.rod_al_cushion_m.is_finite() && self.rod_al_cushion_m >= 0.0_f64) {
            return Err(IpcAlError::InvalidConfig(
                "rod_al_cushion_m must be finite and >= 0",
            ));
        }
        if self.ccd_max_iters == 0 || self.ccd_max_iters > MAX_CCD_ITERS {
            return Err(IpcAlError::InvalidConfig("ccd_max_iters must be in 1..=32"));
        }
        if !(self.ccd_remaining_gap_frac.is_finite()
            && self.ccd_remaining_gap_frac > 0.0_f64
            && self.ccd_remaining_gap_frac < 1.0_f64)
        {
            return Err(IpcAlError::InvalidConfig(
                "ccd_remaining_gap_frac must be finite in (0, 1)",
            ));
        }
        if !(self.friction_coeff.is_finite() && self.friction_coeff >= 0.0_f64) {
            return Err(IpcAlError::InvalidConfig(
                "friction_coeff must be finite and >= 0",
            ));
        }
        if !(self.friction_v_eps_mps.is_finite() && self.friction_v_eps_mps > 0.0_f64) {
            return Err(IpcAlError::InvalidConfig(
                "friction_v_eps_mps must be finite and > 0",
            ));
        }
        if !(self.friction_rest_frac.is_finite() && self.friction_rest_frac >= 0.0_f64) {
            return Err(IpcAlError::InvalidConfig(
                "friction_rest_frac must be finite and >= 0",
            ));
        }
        if self.max_outer_iters == 0 {
            return Err(IpcAlError::InvalidConfig("max_outer_iters must be >= 1"));
        }
        if !(self.vel_conv_tol_mps.is_finite() && self.vel_conv_tol_mps >= 0.0_f64) {
            return Err(IpcAlError::InvalidConfig(
                "vel_conv_tol_mps must be finite and >= 0",
            ));
        }
        if !(self.pcg_tol.is_finite() && self.pcg_tol > 0.0_f64) {
            return Err(IpcAlError::InvalidConfig("pcg_tol must be finite and > 0"));
        }
        if self.pcg_max_iters == 0 {
            return Err(IpcAlError::InvalidConfig("pcg_max_iters must be >= 1"));
        }
        Ok(())
    }
}

/// Static rigid primitive geometry for flex-vs-rigid contact and CCD queries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RigidGeom {
    /// Half-space plane `{x : (x - point) . normal >= 0}` with unit outward `normal`.
    Plane {
        /// Any point lying on the plane [m].
        point: [f64; 3],
        /// Outward unit normal vector.
        normal: [f64; 3],
    },
    /// Sphere of given `center` and `radius >= 0` [m].
    Sphere {
        /// Sphere center [m].
        center: [f64; 3],
        /// Sphere radius [m].
        radius: f64,
    },
    /// Capsule (swept line segment `[a, b]` with `radius >= 0`) [m].
    Capsule {
        /// Segment start endpoint [m].
        a: [f64; 3],
        /// Segment end endpoint [m].
        b: [f64; 3],
        /// Capsule radius [m].
        radius: f64,
    },
    /// Oriented rigid box centered at `center` with orthonormal column/row local `axes`
    /// (`axes[k]` is local axis `k` expressed in world coordinates) and positive `half_extents`.
    Box {
        /// World-space box center [m].
        center: [f64; 3],
        /// Three orthonormal unit axes `[ex, ey, ez]` in world frame.
        axes: [[f64; 3]; 3],
        /// Positive half-extents `[hx, hy, hz]` along each local axis [m].
        half_extents: [f64; 3],
    },
    /// Standalone rigid edge feature `[a, b]` with optional feature `radius >= 0` [m].
    Segment {
        /// Segment start endpoint [m].
        a: [f64; 3],
        /// Segment end endpoint [m].
        b: [f64; 3],
        /// Feature radius (e.g. capsule/bevel radius) [m].
        radius: f64,
    },
    /// Standalone rigid corner feature with optional feature `radius >= 0` [m].
    Corner {
        /// Corner world position [m].
        point: [f64; 3],
        /// Feature radius [m].
        radius: f64,
    },
}

/// Feature-pair topology for barrier-free AL IPC (mirrors `mjcFlexPair`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ContactPair {
    /// Flex vertex against flex triangle (self-contact or cross-flex).
    VertexTriangle {
        /// Vertex index.
        vertex: usize,
        /// Triangle vertex indices `[a, b, c]`.
        tri: [usize; 3],
    },
    /// Flex edge against flex edge (self-contact or cross-flex, incl. 1D rod-rod).
    EdgeEdge {
        /// First edge vertex indices `[a1, b1]`.
        edge_a: [usize; 2],
        /// Second edge vertex indices `[a2, b2]`.
        edge_b: [usize; 2],
    },
    /// Flex vertex against static rigid geometry primitive.
    VertexGeom {
        /// Vertex index.
        vertex: usize,
        /// Index into caller's `geoms` slice.
        geom: usize,
    },
    /// Flex edge (e.g. 1D DER rod segment or shell edge) against static rigid geometry.
    EdgeGeom {
        /// Edge vertex indices `[a, b]`.
        edge: [usize; 2],
        /// Index into caller's `geoms` slice.
        geom: usize,
    },
    /// Rigid corner (or sphere center) feature against flex triangle.
    GeomCornerTriangle {
        /// Index into caller's `geoms` slice (`Corner` or `Sphere`).
        geom: usize,
        /// Stable caller corner feature ID (used in seam dedup).
        corner_id: usize,
        /// Triangle vertex indices `[a, b, c]`.
        tri: [usize; 3],
    },
    /// Rigid edge feature against flex edge.
    GeomEdgeEdge {
        /// Index into caller's `geoms` slice (`Segment` or `Capsule`).
        geom: usize,
        /// Stable caller edge feature ID (used in seam dedup).
        geom_edge_id: usize,
        /// Flex edge vertex indices `[a, b]`.
        edge: [usize; 2],
    },
}

impl ContactPair {
    /// Role-preserving canonical representation (matching MuJoCo `ipc_canonIdx`).
    ///
    /// Permutations within a triangle or edge (and swapping unordered edges in
    /// [`Self::EdgeEdge`]) map to the same canonical key, while distinct role
    /// assignments sharing a vertex multiset remain distinct.
    #[must_use]
    pub fn canonical(self) -> Self {
        match self {
            Self::VertexTriangle { vertex, mut tri } => {
                tri.sort_unstable();
                Self::VertexTriangle { vertex, tri }
            }
            Self::EdgeEdge {
                mut edge_a,
                mut edge_b,
            } => {
                edge_a.sort_unstable();
                edge_b.sort_unstable();
                if edge_a > edge_b {
                    (edge_a, edge_b) = (edge_b, edge_a);
                }
                Self::EdgeEdge { edge_a, edge_b }
            }
            Self::VertexGeom { vertex, geom } => Self::VertexGeom { vertex, geom },
            Self::EdgeGeom { mut edge, geom } => {
                edge.sort_unstable();
                Self::EdgeGeom { edge, geom }
            }
            Self::GeomCornerTriangle {
                geom,
                corner_id,
                mut tri,
            } => {
                tri.sort_unstable();
                Self::GeomCornerTriangle {
                    geom,
                    corner_id,
                    tri,
                }
            }
            Self::GeomEdgeEdge {
                geom,
                geom_edge_id,
                mut edge,
            } => {
                edge.sort_unstable();
                Self::GeomEdgeEdge {
                    geom,
                    geom_edge_id,
                    edge,
                }
            }
        }
    }

    /// Return the fixed-capacity array of participating flex vertex indices and count.
    #[must_use]
    pub const fn flex_vertices(self) -> ([usize; 4], usize) {
        match self {
            Self::VertexTriangle { vertex, tri } => ([vertex, tri[0], tri[1], tri[2]], 4),
            Self::EdgeEdge { edge_a, edge_b } => ([edge_a[0], edge_a[1], edge_b[0], edge_b[1]], 4),
            Self::VertexGeom { vertex, .. } => ([vertex, 0, 0, 0], 1),
            Self::EdgeGeom { edge, .. } | Self::GeomEdgeEdge { edge, .. } => {
                ([edge[0], edge[1], 0, 0], 2)
            }
            Self::GeomCornerTriangle { tri, .. } => ([tri[0], tri[1], tri[2], 0], 3),
        }
    }

    /// Returns `true` for two-sided flex-vs-flex pairs (`VertexTriangle` and `EdgeEdge`).
    #[must_use]
    pub const fn is_two_sided_flex(self) -> bool {
        matches!(self, Self::VertexTriangle { .. } | Self::EdgeEdge { .. })
    }

    /// Returns `true` iff this pair is a two-sided **same-body** self-contact.
    #[must_use]
    pub fn same_body(self, body_ids: &[usize]) -> bool {
        match self {
            Self::VertexTriangle { vertex, tri } => body_ids[vertex] == body_ids[tri[0]],
            Self::EdgeEdge { edge_a, edge_b } => body_ids[edge_a[0]] == body_ids[edge_b[0]],
            Self::VertexGeom { .. }
            | Self::EdgeGeom { .. }
            | Self::GeomCornerTriangle { .. }
            | Self::GeomEdgeEdge { .. } => false,
        }
    }

    const fn kind_tag(self) -> u8 {
        match self {
            Self::VertexTriangle { .. } => 0,
            Self::EdgeEdge { .. } => 1,
            Self::VertexGeom { .. } => 2,
            Self::EdgeGeom { .. } => 3,
            Self::GeomCornerTriangle { .. } => 4,
            Self::GeomEdgeEdge { .. } => 5,
        }
    }

    const fn geom_seam_key(self) -> (Option<usize>, Option<usize>) {
        match self {
            Self::VertexTriangle { .. } | Self::EdgeEdge { .. } => (None, None),
            Self::VertexGeom { geom, .. } | Self::EdgeGeom { geom, .. } => (Some(geom), None),
            Self::GeomCornerTriangle {
                geom, corner_id, ..
            } => (Some(geom), Some(corner_id)),
            Self::GeomEdgeEdge {
                geom, geom_edge_id, ..
            } => (Some(geom), Some(geom_edge_id)),
        }
    }
}

/// Circular 1D DER rod edge descriptor for axial-twist friction coupling.
///
/// Mirrors the conventions of `fs-solid::der_rod` (`v0 -> v1` unit edge tangent,
/// per-edge axial twist DOF `theta_e`, physical radius `r > 0`) without introducing
/// a crate dependency cycle onto `fs-solid`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RodEdgeSpec {
    /// Start vertex index of the edge.
    pub v0: usize,
    /// End vertex index of the edge.
    pub v1: usize,
    /// Zero-based axial twist DOF index (`0..n_twist`).
    pub twist_dof: usize,
    /// Physical circular cross-section radius [m] (`> 0`).
    pub radius_m: f64,
    /// Orientation sign (`+1.0` if twist axis aligns with `v1 - v0`, `-1.0` if opposite).
    pub chain_sign: f64,
    /// Polar rotational inertia `I_ax = rho * J * L = 0.5 * m * r^2` [kg*m^2] (`> 0`).
    pub polar_inertia: f64,
}

/// Linearized gap geometry at a reference configuration `x_ref`.
///
/// Gradient with respect to vertex `verts[p]` is `weights[p] * normal`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairLinearization {
    /// Unsigned/signed geometric distance `d0` [m] (flex radii NOT subtracted).
    pub dist_m: f64,
    /// Unit normal vector (`[0, 0, 0]` if degenerate with `dist_m < MIN_GAP_NORMAL_NORM`).
    pub normal: [f64; 3],
    /// Participating flex vertex indices (`verts[0..n_verts]` valid).
    pub verts: [usize; 4],
    /// Signed barycentric gap-gradient weights (`weights[0..n_verts]` valid).
    pub weights: [f64; 4],
    /// Number of valid entries in `verts` and `weights` (`1..=4`).
    pub n_verts: usize,
}

impl PairLinearization {
    /// Returns `true` when the contact normal has valid non-degenerate magnitude.
    #[must_use]
    pub fn has_valid_normal(&self) -> bool {
        vdot(self.normal, self.normal) >= 0.25_f64
    }

    /// Evaluate the linearized raw gap `(dist_m - standoff) + sum_p w_p * n . (x_p - x_ref_p)`.
    #[must_use]
    pub fn linearized_raw_gap(&self, standoff_m: f64, x: &[[f64; 3]], x_ref: &[[f64; 3]]) -> f64 {
        let mut g = self.dist_m - standoff_m;
        for p in 0..self.n_verts {
            let v = self.verts[p];
            let dx = vsub(x[v], x_ref[v]);
            g += self.weights[p] * vdot(self.normal, dx);
        }
        g
    }
}

/// Persistent active-set contact pair entry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActiveContactPair {
    /// Canonical contact pair descriptor.
    pub pair: ContactPair,
    /// Current Augmented Lagrangian normal force multiplier `lambda >= 0` [N].
    pub lambda: f64,
    /// Quiet-update age counter (`0` when freshly active).
    pub age: u32,
    /// Whether the pair has been loaded previously (enables `ENGAGED_QUIET_GRACE = 6`).
    pub engaged: bool,
    /// Most recent gap linearization at the committed reference configuration.
    pub lin: PairLinearization,
    /// `None` if live canonical representative; `Some(rep_idx)` if seam-suppressed duplicate.
    ///
    /// Suppressed duplicates remain in the active set for CCD safety.
    pub dup_rep: Option<usize>,
    /// Cached per-pair AL stiffness `mu = omega^2 * m_min` [N/m] (`9febe7c`; `0.0` = uncached).
    pub cached_mu: f64,
    /// Cached per-pair AL standoff `delta` [m] (`9febe7c`; `< 0.0` = uncached).
    pub cached_delta: f64,
}

/// Evaluated unilateral barrier-free Augmented Lagrangian normal contact term.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlNormalTerm {
    /// Raw gap relative to standoff `g_raw = d - standoff` [m].
    pub g_raw: f64,
    /// Shifted AL residual `dd = g_raw - lambda / mu` [m].
    pub dd: f64,
    /// `true` iff `dd < 0.0` (active unilateral quadratic zone).
    pub active: bool,
    /// Base pair penalty stiffness `mu = omega^2 * m_min` [N/m].
    pub mu: f64,
    /// Quiet-decayed penalty stiffness `scale = 0.9^cexp * mu` [N/m].
    pub scale: f64,
    /// Integer decay exponent `cexp`.
    pub cexp: u32,
    /// Unilateral quadratic potential energy `0.5 * scale * dd^2` [J] (`0` when inactive).
    pub energy: f64,
    /// Delivered compressive normal force magnitude `-scale * dd >= 0` [N].
    pub normal_force_mag: f64,
    /// Participating flex vertex indices (`0..n_verts`).
    pub verts: [usize; 4],
    /// Signed barycentric gap-gradient weights (`0..n_verts`).
    pub weights: [f64; 4],
    /// Active vertex count (`1..=4`).
    pub n_verts: usize,
    /// Unit gap normal direction.
    pub normal: [f64; 3],
}

impl AlNormalTerm {
    /// Accumulate energy gradient `scale * dd * grad(g_raw)` and PSD rank-1 Gauss--Newton
    /// Hessian `scale * grad(g_raw) * grad(g_raw)^T` into free vertex DOFs mapped by `vert_to_dof`.
    pub fn accumulate_free_system(
        &self,
        vert_to_dof: &[Option<usize>],
        grad: &mut [f64],
        hess_coo: &mut Coo,
    ) {
        if !self.active || self.scale <= 0.0_f64 {
            return;
        }
        let mut dofs = [0_usize; 12];
        let mut gvals = [0.0_f64; 12];
        let mut len = 0_usize;
        for p in 0..self.n_verts {
            let Some(base) = vert_to_dof[self.verts[p]] else {
                continue;
            };
            let w = self.weights[p];
            if w == 0.0_f64 {
                continue;
            }
            for k in 0..3 {
                let gv = w * self.normal[k];
                if gv != 0.0_f64 {
                    dofs[len] = base + k;
                    gvals[len] = gv;
                    len += 1;
                }
            }
        }
        let coeff = self.scale * self.dd;
        for i in 0..len {
            grad[dofs[i]] += coeff * gvals[i];
            for j in 0..len {
                hess_coo.push(dofs[i], dofs[j], self.scale * (gvals[i] * gvals[j]));
            }
        }
    }
}

/// One sparse tangent row of lagged Coulomb friction for `DiscreteMetric` injection.
///
/// Represents velocity-level damping `c_f * (row . v)` with symmetric PSD rank-1
/// metric matrix `h * c_f * row^T * row` (or `(c_f / h) * row^T * row` in position
/// increment coordinates `u = h * v`).
#[derive(Debug, Clone, PartialEq)]
pub struct FrictionSparseRow {
    /// Sorted unique generalized DOF indices (free translation DOFs followed by rod twist DOFs).
    pub cols: Vec<usize>,
    /// Jacobian entries aligned with `cols` (`-sgn * r * ((e_hat x n) . t)` for 1D rod twist).
    pub vals: Vec<f64>,
    /// Lagged scalar damping coefficient `c_f >= 0` [N*s/m].
    pub damping_coeff: f64,
    /// Reference tangential slip speed `row . v_ref` [m/s].
    pub ref_slip_vel: f64,
}

/// Assembled lagged Coulomb friction block ready for `DiscreteMetric` injection.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DiscreteMetricFrictionBlock {
    /// Pair of orthogonal tangent damping rows per active resting frictional contact.
    pub rows: Vec<FrictionSparseRow>,
    /// Explicit start-of-step generalized friction force `-c_f * v_t` per vertex [N].
    pub vertex_forces: Vec<[f64; 3]>,
    /// Explicit start-of-step axial twist torque `-sgn * r * ((e_hat x n) . f_t)` per twist DOF [N*m].
    pub rod_twist_torques: Vec<f64>,
}

impl DiscreteMetricFrictionBlock {
    /// Accumulate the symmetric PSD velocity-metric damping block `h * c_f * J^T * J`
    /// into a sparse COO matrix (matching MuJoCo `DiscreteMetric` scaling `h * cf`).
    pub fn accumulate_velocity_metric_into_coo(&self, dt: f64, coo: &mut Coo) {
        for row in &self.rows {
            let weight = dt * row.damping_coeff;
            if weight <= 0.0_f64 {
                continue;
            }
            for (&ci, &vi) in row.cols.iter().zip(&row.vals) {
                for (&cj, &vj) in row.cols.iter().zip(&row.vals) {
                    coo.push(ci, cj, weight * (vi * vj));
                }
            }
        }
    }

    /// Accumulate the position-increment implicit friction gradient `(c_f / h) * J^T * (J * u)`
    /// and PSD Hessian `(c_f / h) * J^T * J` into `(grad, hess_coo)`.
    pub fn accumulate_position_step_system(
        &self,
        dt: f64,
        disp: &[f64],
        grad: &mut [f64],
        hess_coo: &mut Coo,
    ) {
        let inv_dt = 1.0_f64 / dt;
        for row in &self.rows {
            let weight = row.damping_coeff * inv_dt;
            if weight <= 0.0_f64 {
                continue;
            }
            let mut ju = 0.0_f64;
            for (&c, &v) in row.cols.iter().zip(&row.vals) {
                ju += v * disp[c];
            }
            let coeff = weight * ju;
            for (&ci, &vi) in row.cols.iter().zip(&row.vals) {
                grad[ci] += coeff * vi;
                for (&cj, &vj) in row.cols.iter().zip(&row.vals) {
                    hess_coo.push(ci, cj, weight * (vi * vj));
                }
            }
        }
    }

    /// Evaluate the convex implicit friction energy `0.5 * (c_f / h) * ||J * u||^2`.
    #[must_use]
    pub fn position_step_energy(&self, dt: f64, disp: &[f64]) -> f64 {
        let inv_dt = 1.0_f64 / dt;
        let mut energy = 0.0_f64;
        for row in &self.rows {
            let weight = row.damping_coeff * inv_dt;
            if weight <= 0.0_f64 {
                continue;
            }
            let mut ju = 0.0_f64;
            for (&c, &v) in row.cols.iter().zip(&row.vals) {
                ju += v * disp[c];
            }
            energy += 0.5_f64 * weight * (ju * ju);
        }
        energy
    }
}

/// Per-pair diagnostic output from FMA-safe conservative advancement CCD.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CcdPairOutcome {
    /// Safe step fraction `t_safe in [0, 1]`.
    pub t_safe: f64,
    /// Initial CCD gap `g0 > 0` [m].
    pub g0_m: f64,
    /// CCD gap evaluated at `t_safe` [m] (`> 0`).
    pub g_end_m: f64,
    /// Lipschitz gap-shrink speed bound `l_bound` [m per unit step].
    pub l_bound: f64,
    /// `true` iff `l_bound > (1 - remaining_gap_frac) * g0` (entered iteration loop).
    pub approaching: bool,
    /// Number of conservative advancement evaluations executed (`<= 32`).
    pub iters: usize,
    /// `true` iff mean displacement was subtracted (only for same-body self-contact).
    pub mean_removed: bool,
}

/// Aggregate result of [`ccd_advance`].
#[derive(Debug, Clone, PartialEq)]
pub struct CcdAdvanceReport {
    /// Minimum safe step fraction `alpha in [0, 1]` across all checked pairs.
    pub alpha: f64,
    /// Minimum initial CCD gap across all pairs [m].
    pub min_g0_m: f64,
    /// Minimum CCD gap evaluated at the global `alpha` across all pairs [m].
    pub min_g_end_m: f64,
    /// Per-pair CCD outcomes in caller slice order.
    pub pairs: Vec<CcdPairOutcome>,
}

/// Conservation summary returned by [`deduplicate_seam_pairs`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeamDedupReport {
    /// Number of live canonical representatives after deduplication.
    pub live_count: usize,
    /// Number of suppressed coincident seam duplicates (retained for CCD).
    pub duplicate_count: usize,
    /// Sum of pair `lambda` values immediately before deduplication [N].
    pub total_lambda_before: f64,
    /// Sum of representative `lambda` values immediately after deduplication [N].
    pub total_lambda_after: f64,
}

/// Order-independent, mirror-symmetric cross-step per-vertex warm-start store.
///
/// Keyed by vertex index (never pair array order), matching MuJoCo 4.1.1's
/// `d->flexvert_lambda` and `d->flexvert_conage`.
#[derive(Debug, Clone, PartialEq)]
pub struct IpcAlWarmStart {
    /// Per-vertex accumulated normal load `sum_c lambda_c * |w_c|` [N].
    pub flexvert_lambda: Vec<f64>,
    /// Per-vertex non-negative quiet-update contact age counter.
    pub flexvert_conage: Vec<u32>,
    /// Per-vertex flag marking prior active load (enables `ENGAGED_QUIET_GRACE = 6`).
    pub flexvert_engaged: Vec<bool>,
}

impl IpcAlWarmStart {
    /// Allocate zeroed per-vertex warm-start buffers for `n_verts` vertices.
    #[must_use]
    pub fn new(n_verts: usize) -> Self {
        Self {
            flexvert_lambda: vec![0.0_f64; n_verts],
            flexvert_conage: vec![0_u32; n_verts],
            flexvert_engaged: vec![false; n_verts],
        }
    }

    /// Resize buffers when vertex count changes.
    pub fn resize(&mut self, n_verts: usize) {
        self.flexvert_lambda.resize(n_verts, 0.0_f64);
        self.flexvert_conage.resize(n_verts, 0_u32);
        self.flexvert_engaged.resize(n_verts, false);
    }
}

/// Persistent solver state carried across AL IPC time steps.
#[derive(Debug, Clone)]
pub struct IpcAlState {
    /// Order-independent per-vertex warm-start memory.
    pub warm_start: IpcAlWarmStart,
    /// Persistent active contact set (sorted canonically for order independence).
    pub active_set: Vec<ActiveContactPair>,
    /// Reusable `O(n)` vector scratch workspace for inner Eisenstat SGS PCG solves.
    pub solver_ws: EisenstatWorkspace,
}

impl IpcAlState {
    /// Construct a fresh empty state sized for `n_verts` deformable vertices.
    #[must_use]
    pub fn new(n_verts: usize) -> Self {
        Self {
            warm_start: IpcAlWarmStart::new(n_verts),
            active_set: Vec::new(),
            solver_ws: EisenstatWorkspace::new(3 * n_verts),
        }
    }
}

/// Elastic potential energy, gradient, and symmetric PSD stiffness callback
/// evaluated inside [`step_al_ipc`].
pub trait SmoothElasticModel {
    /// Add internal elastic potential energy `E(x)` to `energy`, its gradient
    /// `dE/dx_v` (for every vertex `v`, including free vertices) to `grad`, and
    /// its symmetric PSD stiffness entries mapped through `vert_to_dof` into `hess_coo`.
    fn accumulate_elastic(
        &self,
        positions: &[[f64; 3]],
        vert_to_dof: &[Option<usize>],
        energy: &mut f64,
        grad: &mut [f64],
        hess_coo: &mut Coo,
    );
}

/// Trivial zero-elasticity model (pure free particles / inertia + external forces).
#[derive(Debug, Clone, Copy, Default)]
pub struct ZeroElasticModel;

impl SmoothElasticModel for ZeroElasticModel {
    fn accumulate_elastic(
        &self,
        _positions: &[[f64; 3]],
        _vert_to_dof: &[Option<usize>],
        _energy: &mut f64,
        _grad: &mut [f64],
        _hess_coo: &mut Coo,
    ) {
    }
}

/// Borrowed per-step inputs for [`step_al_ipc`].
#[derive(Debug, Clone, Copy)]
pub struct IpcAlStepParams<'a> {
    /// Body index for each vertex (`0..body_dims.len()`).
    pub body_ids: &'a [usize],
    /// Topological dimension ([`FlexDim`]) for each body.
    pub body_dims: &'a [FlexDim],
    /// Lumped vertex mass [kg] (`0.0` allowed for pinned vertices; `> 0` for free vertices).
    pub masses: &'a [f64],
    /// Physical or rendering vertex radius [m] (`> 0` required for [`FlexDim::Rod1D`]).
    pub radii: &'a [f64],
    /// Kinematic attachment for each vertex (validated loudly every step).
    pub attachments: &'a [VertexAttachment],
    /// Static rigid primitive obstacles referenced by flex-geom pairs.
    pub geoms: &'a [RigidGeom],
    /// Broad-phase candidate contact pairs (order-independent).
    pub candidates: &'a [ContactPair],
    /// Optional target positions at `t_{n+1}` for linear-slide pinned vertices.
    pub pinned_targets: Option<&'a [[f64; 3]]>,
    /// Optional constant external world force [N] per vertex over the step.
    pub external_forces: Option<&'a [[f64; 3]]>,
    /// Optional isotropic viscous velocity damping [N*s/m] applied to every free vertex.
    pub vertex_damping: f64,
    /// Optional circular 1D DER rod edge descriptors for axial-twist friction coupling.
    pub rod_edges: &'a [RodEdgeSpec],
    /// Optional per-twist-DOF linear viscous damping [N*m*s/rad].
    pub rod_twist_damping: f64,
    /// Time step duration `dt > 0` [s].
    pub dt: f64,
    /// Solver and contact law configuration.
    pub config: &'a IpcAlConfig,
}

/// Diagnostic summary returned by [`step_al_ipc`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IpcAlStepReport {
    /// Whether the outer AL loop satisfied both full CCD step `alpha == 1` and velocity tolerance.
    pub converged: bool,
    /// Number of outer AL iterations executed.
    pub outer_iters: usize,
    /// Active set size at the end of the step (including seam duplicates kept for CCD).
    pub active_pairs: usize,
    /// Number of seam duplicates detected on the final outer linearization.
    pub deduped_duplicates: usize,
    /// Minimum CCD gap over all candidate + active pairs at the committed configuration [m].
    pub min_ccd_gap_m: f64,
    /// Minimum raw midsurface/centerline distance over all candidate + active pairs [m].
    pub min_geom_dist_m: f64,
    /// Minimum raw AL gap `d - standoff` over all active pairs [m].
    pub min_raw_gap_m: f64,
    /// Smallest CCD step fraction `alpha` taken during the step.
    pub ccd_min_alpha: f64,
    /// Sum of all pair multipliers `lambda` at step end [N].
    pub total_lambda: f64,
    /// Cumulative inner Eisenstat SGS PCG iterations across outer loops.
    pub total_pcg_iters: usize,
    /// Maximum absolute axial twist torque injected on any 1D rod edge [N*m].
    pub max_rod_twist_torque: f64,
    /// Cohesive potential energy currently stored in stretched bonded adhesive pairs [J] (`20a2a58`).
    pub adhesive_stored_energy_j: f64,
    /// Cohesive fracture surface energy `sum 0.5 * F_max * d_a` booked for pairs that detached
    /// (`s >= d_a`) during this step [J] (First-Law energy accounting receipt, `20a2a58`).
    pub adhesive_fracture_energy_j: f64,
    /// Number of active bonded cohesive adhesive pairs at step end (`20a2a58`).
    pub bonded_adhesive_pairs: usize,
}

// ============================================================================
// Pure FMA-free 3D vector helpers
// ============================================================================

#[inline]
fn vadd(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn vsub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn vscl(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn vdot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn vcross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn vnorm(a: [f64; 3]) -> f64 {
    det::sqrt(vdot(a, a))
}

#[inline]
fn clamp01(v: f64) -> f64 {
    v.clamp(0.0_f64, 1.0_f64)
}

#[inline]
fn is_finite_vec3(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

/// Explicit FMA-free linear vertex advance: `x_k + if dx_k != 0.0 { t * dx_k } else { 0.0 }`.
///
/// Matches MuJoCo 4.1.1 `conGapAdv` (`engine_collision_continuous.c:540`).
#[inline]
#[must_use]
pub fn advance_point_no_fma(x: [f64; 3], dx: [f64; 3], t: f64) -> [f64; 3] {
    [
        x[0] + if dx[0] != 0.0_f64 { t * dx[0] } else { 0.0_f64 },
        x[1] + if dx[1] != 0.0_f64 { t * dx[1] } else { 0.0_f64 },
        x[2] + if dx[2] != 0.0_f64 { t * dx[2] } else { 0.0_f64 },
    ]
}

#[inline]
fn gap_normal(p1: [f64; 3], p2: [f64; 3], dist: f64) -> [f64; 3] {
    if dist < MIN_GAP_NORMAL_NORM {
        return [0.0_f64; 3];
    }
    let inv = 1.0_f64 / dist;
    [
        (p1[0] - p2[0]) * inv,
        (p1[1] - p2[1]) * inv,
        (p1[2] - p2[2]) * inv,
    ]
}

// ============================================================================
// Exact FMA-free, mirror-symmetric closest-point geometry kernels
// ============================================================================

/// Exact Euclidean distance, closest point, and barycentric weights `(u, v, w)`
/// from point `p` to triangle `(a, b, c)` (Ericson Voronoi regions, FMA-free).
#[must_use]
pub fn point_triangle_distance(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> (f64, [f64; 3], [f64; 3]) {
    let ab = vsub(b, a);
    let ac = vsub(c, a);
    let ap = vsub(p, a);
    let d1 = vdot(ab, ap);
    let d2 = vdot(ac, ap);
    if d1 <= 0.0_f64 && d2 <= 0.0_f64 {
        return (vnorm(vsub(p, a)), a, [1.0_f64, 0.0_f64, 0.0_f64]);
    }
    let bp = vsub(p, b);
    let d3 = vdot(ab, bp);
    let d4 = vdot(ac, bp);
    if d3 >= 0.0_f64 && d4 <= d3 {
        return (vnorm(vsub(p, b)), b, [0.0_f64, 1.0_f64, 0.0_f64]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0_f64 && d1 >= 0.0_f64 && d3 <= 0.0_f64 {
        let v = d1 / (d1 - d3);
        let cp = vadd(a, vscl(ab, v));
        return (vnorm(vsub(p, cp)), cp, [1.0_f64 - v, v, 0.0_f64]);
    }
    let cp_v = vsub(p, c);
    let d5 = vdot(ab, cp_v);
    let d6 = vdot(ac, cp_v);
    if d6 >= 0.0_f64 && d5 <= d6 {
        return (vnorm(vsub(p, c)), c, [0.0_f64, 0.0_f64, 1.0_f64]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0_f64 && d2 >= 0.0_f64 && d6 <= 0.0_f64 {
        let w = d2 / (d2 - d6);
        let cp = vadd(a, vscl(ac, w));
        return (vnorm(vsub(p, cp)), cp, [1.0_f64 - w, 0.0_f64, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0_f64 && (d4 - d3) >= 0.0_f64 && (d5 - d6) >= 0.0_f64 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let cp = vadd(b, vscl(vsub(c, b), w));
        return (vnorm(vsub(p, cp)), cp, [0.0_f64, 1.0_f64 - w, w]);
    }
    let sum = va + vb + vc;
    if sum <= 1.0e-30_f64 {
        // Degenerate collinear triangle: pick closest of the three edges symmetrically.
        let (da, _, cpa, _, ta) = segment_segment_distance(p, p, a, b);
        let (db, _, cpb, _, tb) = segment_segment_distance(p, p, b, c);
        let (dc, _, cpc, _, tc) = segment_segment_distance(p, p, c, a);
        if da <= db && da <= dc {
            return (da, cpa, [1.0_f64 - ta, ta, 0.0_f64]);
        }
        if db <= dc {
            return (db, cpb, [0.0_f64, 1.0_f64 - tb, tb]);
        }
        return (dc, cpc, [tc, 0.0_f64, 1.0_f64 - tc]);
    }
    let inv = 1.0_f64 / sum;
    let v = vb * inv;
    let w = vc * inv;
    let u = 1.0_f64 - v - w;
    let cp = vadd(vadd(vscl(a, u), vscl(b, v)), vscl(c, w));
    (vnorm(vsub(p, cp)), cp, [u, v, w])
}

/// Exact Euclidean distance, closest points `(cp1, cp2)`, and parameters `(s, t) in [0, 1]^2`
/// between segments `[p1, p2]` and `[q1, q2]` (symmetric overlap midpoint for parallel pairs).
#[must_use]
pub fn segment_segment_distance(
    p1: [f64; 3],
    p2: [f64; 3],
    q1: [f64; 3],
    q2: [f64; 3],
) -> (f64, [f64; 3], [f64; 3], f64, f64) {
    let d1 = vsub(p2, p1);
    let d2 = vsub(q2, q1);
    let r = vsub(p1, q1);
    let a = vdot(d1, d1);
    let e = vdot(d2, d2);
    let f = vdot(d2, r);
    let eps = 1.0e-30_f64;
    let (s, t) = if a <= eps && e <= eps {
        (0.0_f64, 0.0_f64)
    } else if a <= eps {
        (0.0_f64, clamp01(f / e))
    } else {
        let c = vdot(d1, r);
        if e <= eps {
            (clamp01(-c / a), 0.0_f64)
        } else {
            let b = vdot(d1, d2);
            let denom = a * e - b * b;
            if denom > 1.0e-24_f64 * (a * e) {
                let mut s_val = clamp01((b * f - c * e) / denom);
                let mut t_val = (b * s_val + f) / e;
                if t_val < 0.0_f64 {
                    t_val = 0.0_f64;
                    s_val = clamp01(-c / a);
                } else if t_val > 1.0_f64 {
                    t_val = 1.0_f64;
                    s_val = clamp01((b - c) / a);
                }
                (s_val, t_val)
            } else {
                // Parallel segments: symmetric midpoint of overlapping parameter range.
                let s_q1 = -c / a;
                let s_q2 = (b - c) / a;
                let lo = s_q1.min(s_q2).max(0.0_f64);
                let hi = s_q1.max(s_q2).min(1.0_f64);
                let s_val = if lo <= hi {
                    0.5_f64 * (lo + hi)
                } else if s_q1.max(s_q2) < 0.0_f64 {
                    0.0_f64
                } else {
                    1.0_f64
                };
                (s_val, clamp01((b * s_val + f) / e))
            }
        }
    };
    let cp1 = vadd(p1, vscl(d1, s));
    let cp2 = vadd(q1, vscl(d2, t));
    (vnorm(vsub(cp1, cp2)), cp1, cp2, s, t)
}

/// Signed distance and outward unit normal from a static [`RigidGeom`] surface to world point `x`.
#[must_use]
pub fn point_rigid_geom_distance(geom: &RigidGeom, x: [f64; 3]) -> (f64, [f64; 3]) {
    match *geom {
        RigidGeom::Plane { point, normal } => {
            let d = vdot(vsub(x, point), normal);
            (d, normal)
        }
        RigidGeom::Sphere { center, radius }
        | RigidGeom::Corner {
            point: center,
            radius,
        } => {
            let diff = vsub(x, center);
            let len = vnorm(diff);
            if len < MIN_GAP_NORMAL_NORM {
                (-radius, [0.0_f64, 0.0_f64, 1.0_f64])
            } else {
                (len - radius, vscl(diff, 1.0_f64 / len))
            }
        }
        RigidGeom::Capsule { a, b, radius } | RigidGeom::Segment { a, b, radius } => {
            let (len, _, cp, _, _) = segment_segment_distance(x, x, a, b);
            if len < MIN_GAP_NORMAL_NORM {
                (-radius, [0.0_f64, 0.0_f64, 1.0_f64])
            } else {
                (len - radius, vscl(vsub(x, cp), 1.0_f64 / len))
            }
        }
        RigidGeom::Box {
            center,
            axes,
            half_extents,
        } => {
            let rel = vsub(x, center);
            let p = [vdot(rel, axes[0]), vdot(rel, axes[1]), vdot(rel, axes[2])];
            let (dist, nl) = point_local_aabb_distance(p, half_extents);
            let world_n = vadd(
                vadd(vscl(axes[0], nl[0]), vscl(axes[1], nl[1])),
                vscl(axes[2], nl[2]),
            );
            (dist, world_n)
        }
    }
}

fn point_local_aabb_distance(p: [f64; 3], half: [f64; 3]) -> (f64, [f64; 3]) {
    let mut q = [0.0_f64; 3];
    let mut outside = false;
    for k in 0..3 {
        let clamped = p[k].clamp(-half[k], half[k]);
        q[k] = p[k] - clamped;
        if q[k] != 0.0_f64 {
            outside = true;
        }
    }
    if outside {
        let len = vnorm(q);
        (len, vscl(q, 1.0_f64 / len))
    } else {
        let mut best_axis = 0_usize;
        let mut best_pen = f64::INFINITY;
        for k in 0..3 {
            let pen = half[k] - p[k].abs();
            if pen < best_pen {
                best_pen = pen;
                best_axis = k;
            }
        }
        let mut nl = [0.0_f64; 3];
        nl[best_axis] = if p[best_axis] >= 0.0_f64 {
            1.0_f64
        } else {
            -1.0_f64
        };
        (-best_pen, nl)
    }
}

/// Signed distance, outward unit normal, and segment parameter `s in [0, 1]`
/// from a static [`RigidGeom`] to line segment `[p_a, p_b]`.
#[must_use]
pub fn segment_rigid_geom_distance(
    geom: &RigidGeom,
    p_a: [f64; 3],
    p_b: [f64; 3],
) -> (f64, [f64; 3], f64) {
    match *geom {
        RigidGeom::Plane { point, normal } => {
            let da = vdot(vsub(p_a, point), normal);
            let db = vdot(vsub(p_b, point), normal);
            let scale = 1.0_f64.max(da.abs()).max(db.abs());
            if (da - db).abs() <= 1.0e-14_f64 * scale {
                (0.5_f64 * (da + db), normal, 0.5_f64)
            } else if da < db {
                (da, normal, 0.0_f64)
            } else {
                (db, normal, 1.0_f64)
            }
        }
        RigidGeom::Sphere { center, radius }
        | RigidGeom::Corner {
            point: center,
            radius,
        } => {
            let (len, cp, _, s, _) = segment_segment_distance(p_a, p_b, center, center);
            (len - radius, gap_normal(cp, center, len), s)
        }
        RigidGeom::Capsule { a, b, radius } | RigidGeom::Segment { a, b, radius } => {
            let (len, cp1, cp2, s, _) = segment_segment_distance(p_a, p_b, a, b);
            (len - radius, gap_normal(cp1, cp2, len), s)
        }
        RigidGeom::Box {
            center,
            axes,
            half_extents,
        } => segment_box_distance(p_a, p_b, center, axes, half_extents),
    }
}

fn segment_box_distance(
    p_a: [f64; 3],
    p_b: [f64; 3],
    center: [f64; 3],
    axes: [[f64; 3]; 3],
    half: [f64; 3],
) -> (f64, [f64; 3], f64) {
    let ra = vsub(p_a, center);
    let rb = vsub(p_b, center);
    let la = [vdot(ra, axes[0]), vdot(ra, axes[1]), vdot(ra, axes[2])];
    let lb = [vdot(rb, axes[0]), vdot(rb, axes[1]), vdot(rb, axes[2])];
    let d = vsub(lb, la);

    // Collect exact breakpoints where any coordinate crosses +-half[k].
    let mut knots = [0.0_f64; 8];
    let mut n_knots = 2_usize;
    knots[0] = 0.0_f64;
    knots[1] = 1.0_f64;
    for k in 0..3 {
        if d[k].abs() > 1.0e-30_f64 {
            for sign in [-1.0_f64, 1.0_f64] {
                let s = (sign * half[k] - la[k]) / d[k];
                if s > 0.0_f64 && s < 1.0_f64 {
                    knots[n_knots] = s;
                    n_knots += 1;
                }
            }
        }
    }
    knots[..n_knots].sort_by(f64::total_cmp);

    let mut best_s = 0.0_f64;
    let mut best_dist = f64::INFINITY;
    let mut best_nl = [0.0_f64; 3];

    for w in knots[..n_knots].windows(2) {
        let s0 = w[0];
        let s1 = w[1];
        if s1 - s0 <= 1.0e-15_f64 {
            let p = vadd(la, vscl(d, s0));
            let (dist, nl) = point_local_aabb_distance(p, half);
            if dist < best_dist {
                best_dist = dist;
                best_s = s0;
                best_nl = nl;
            }
            continue;
        }
        let sm = 0.5_f64 * (s0 + s1);
        let pm = vadd(la, vscl(d, sm));
        let mut qa = 0.0_f64;
        let mut qb = 0.0_f64;
        for k in 0..3 {
            if pm[k] > half[k] {
                let off = la[k] - half[k];
                qa += d[k] * d[k];
                qb += off * d[k];
            } else if pm[k] < -half[k] {
                let off = la[k] + half[k];
                qa += d[k] * d[k];
                qb += off * d[k];
            }
        }
        let s_star = if qa > 1.0e-30_f64 {
            (-qb / qa).clamp(s0, s1)
        } else {
            sm
        };
        let p = vadd(la, vscl(d, s_star));
        let (dist, nl) = point_local_aabb_distance(p, half);
        if dist < best_dist {
            best_dist = dist;
            best_s = s_star;
            best_nl = nl;
        }
    }

    let world_n = vadd(
        vadd(vscl(axes[0], best_nl[0]), vscl(axes[1], best_nl[1])),
        vscl(axes[2], best_nl[2]),
    );
    (best_dist, world_n, best_s)
}

// ============================================================================
// Scope Guard, Standoff, Penalty, and Linearization
// ============================================================================

/// Enforce MuJoCo 4.1.1's scope restriction loudly: refuse vertices pinned to
/// nonlinearly rotating parent joint chains (`Hinge`, `Ball`, `Free`, `CustomNonlinear`)
/// and free vertices beneath a jointed articulated body tree.
pub fn validate_vertex_attachments(attachments: &[VertexAttachment]) -> Result<(), IpcAlError> {
    for (vertex, attachment) in attachments.iter().enumerate() {
        match attachment {
            VertexAttachment::FreeWorld => {}
            VertexAttachment::FreeUnderJointedTree { body_id, tree_id } => {
                return Err(IpcAlError::FreeVertexUnderJointedTree {
                    vertex,
                    body_id: *body_id,
                    tree_id: *tree_id,
                });
            }
            VertexAttachment::Pinned {
                body_id,
                parent_chain,
            } => {
                for joint in parent_chain {
                    if !joint.kind.is_supported_linear() {
                        return Err(IpcAlError::UnsupportedParentJointChain {
                            vertex,
                            body_id: *body_id,
                            joint_id: joint.joint_id,
                            joint_kind: joint.kind,
                        });
                    }
                }
            }
        }
    }
    Ok(())
}

/// Evaluate geometric midsurface/centerline gap, unit normal, and barycentric
/// gradient weights `cw` (`dg / dx_p = cw[p] * normal`).
///
/// Flex radii are **never** subtracted from `dist_m`.
pub fn evaluate_pair_gap(
    pair: ContactPair,
    positions: &[[f64; 3]],
    geoms: &[RigidGeom],
) -> Result<PairLinearization, IpcAlError> {
    match pair {
        ContactPair::VertexTriangle { vertex, tri } => {
            check_vert(vertex, positions.len())?;
            for v in tri {
                check_vert(v, positions.len())?;
            }
            let (dist, cp, w) = point_triangle_distance(
                positions[vertex],
                positions[tri[0]],
                positions[tri[1]],
                positions[tri[2]],
            );
            Ok(PairLinearization {
                dist_m: dist,
                normal: gap_normal(positions[vertex], cp, dist),
                verts: [vertex, tri[0], tri[1], tri[2]],
                weights: [1.0_f64, -w[0], -w[1], -w[2]],
                n_verts: 4,
            })
        }
        ContactPair::EdgeEdge { edge_a, edge_b } => {
            for v in [edge_a[0], edge_a[1], edge_b[0], edge_b[1]] {
                check_vert(v, positions.len())?;
            }
            let (dist, cp1, cp2, s, t) = segment_segment_distance(
                positions[edge_a[0]],
                positions[edge_a[1]],
                positions[edge_b[0]],
                positions[edge_b[1]],
            );
            Ok(PairLinearization {
                dist_m: dist,
                normal: gap_normal(cp1, cp2, dist),
                verts: [edge_a[0], edge_a[1], edge_b[0], edge_b[1]],
                weights: [1.0_f64 - s, s, -(1.0_f64 - t), -t],
                n_verts: 4,
            })
        }
        ContactPair::VertexGeom { vertex, geom } => {
            check_vert(vertex, positions.len())?;
            let g = geoms.get(geom).ok_or(IpcAlError::IndexOutOfBounds {
                context: "VertexGeom.geom",
                index: geom,
                len: geoms.len(),
            })?;
            let (dist, normal) = point_rigid_geom_distance(g, positions[vertex]);
            Ok(PairLinearization {
                dist_m: dist,
                normal,
                verts: [vertex, 0, 0, 0],
                weights: [1.0_f64, 0.0_f64, 0.0_f64, 0.0_f64],
                n_verts: 1,
            })
        }
        ContactPair::EdgeGeom { edge, geom } => {
            check_vert(edge[0], positions.len())?;
            check_vert(edge[1], positions.len())?;
            let g = geoms.get(geom).ok_or(IpcAlError::IndexOutOfBounds {
                context: "EdgeGeom.geom",
                index: geom,
                len: geoms.len(),
            })?;
            let (dist, normal, s) =
                segment_rigid_geom_distance(g, positions[edge[0]], positions[edge[1]]);
            Ok(PairLinearization {
                dist_m: dist,
                normal,
                verts: [edge[0], edge[1], 0, 0],
                weights: [1.0_f64 - s, s, 0.0_f64, 0.0_f64],
                n_verts: 2,
            })
        }
        ContactPair::GeomCornerTriangle { geom, tri, .. } => {
            eval_geom_corner_tri(geom, tri, positions, geoms)
        }
        ContactPair::GeomEdgeEdge { geom, edge, .. } => {
            eval_geom_edge_edge(geom, edge, positions, geoms)
        }
    }
}

fn eval_geom_corner_tri(
    geom: usize,
    tri: [usize; 3],
    positions: &[[f64; 3]],
    geoms: &[RigidGeom],
) -> Result<PairLinearization, IpcAlError> {
    for v in tri {
        check_vert(v, positions.len())?;
    }
    let g = geoms.get(geom).ok_or(IpcAlError::IndexOutOfBounds {
        context: "GeomCornerTriangle.geom",
        index: geom,
        len: geoms.len(),
    })?;
    let (corner, feat_r) = match *g {
        RigidGeom::Corner { point, radius }
        | RigidGeom::Sphere {
            center: point,
            radius,
        } => (point, radius),
        _ => {
            return Err(IpcAlError::InvalidConfig(
                "GeomCornerTriangle requires RigidGeom::Corner or RigidGeom::Sphere",
            ));
        }
    };
    let (raw_d, cp, w) = point_triangle_distance(
        corner,
        positions[tri[0]],
        positions[tri[1]],
        positions[tri[2]],
    );
    Ok(PairLinearization {
        dist_m: raw_d - feat_r,
        normal: gap_normal(corner, cp, raw_d),
        verts: [tri[0], tri[1], tri[2], 0],
        weights: [-w[0], -w[1], -w[2], 0.0_f64],
        n_verts: 3,
    })
}

fn eval_geom_edge_edge(
    geom: usize,
    edge: [usize; 2],
    positions: &[[f64; 3]],
    geoms: &[RigidGeom],
) -> Result<PairLinearization, IpcAlError> {
    check_vert(edge[0], positions.len())?;
    check_vert(edge[1], positions.len())?;
    let g = geoms.get(geom).ok_or(IpcAlError::IndexOutOfBounds {
        context: "GeomEdgeEdge.geom",
        index: geom,
        len: geoms.len(),
    })?;
    let (ga, gb, feat_r) = match *g {
        RigidGeom::Segment { a, b, radius } | RigidGeom::Capsule { a, b, radius } => (a, b, radius),
        _ => {
            return Err(IpcAlError::InvalidConfig(
                "GeomEdgeEdge requires RigidGeom::Segment or RigidGeom::Capsule",
            ));
        }
    };
    let (raw_d, cp1, cp2, _, t) =
        segment_segment_distance(ga, gb, positions[edge[0]], positions[edge[1]]);
    Ok(PairLinearization {
        dist_m: raw_d - feat_r,
        normal: gap_normal(cp1, cp2, raw_d),
        verts: [edge[0], edge[1], 0, 0],
        weights: [-(1.0_f64 - t), -t, 0.0_f64, 0.0_f64],
        n_verts: 2,
    })
}

#[inline]
fn pair_geom_distance_only(
    pair: ContactPair,
    pts: &[[f64; 3]; 4],
    geoms: &[RigidGeom],
) -> Result<f64, IpcAlError> {
    match pair {
        ContactPair::VertexTriangle { .. } => {
            Ok(point_triangle_distance(pts[0], pts[1], pts[2], pts[3]).0)
        }
        ContactPair::EdgeEdge { .. } => {
            Ok(segment_segment_distance(pts[0], pts[1], pts[2], pts[3]).0)
        }
        ContactPair::VertexGeom { geom, .. } => {
            let g = geoms.get(geom).ok_or(IpcAlError::IndexOutOfBounds {
                context: "ccd.VertexGeom",
                index: geom,
                len: geoms.len(),
            })?;
            Ok(point_rigid_geom_distance(g, pts[0]).0)
        }
        ContactPair::EdgeGeom { geom, .. } => {
            let g = geoms.get(geom).ok_or(IpcAlError::IndexOutOfBounds {
                context: "ccd.EdgeGeom",
                index: geom,
                len: geoms.len(),
            })?;
            Ok(segment_rigid_geom_distance(g, pts[0], pts[1]).0)
        }
        ContactPair::GeomCornerTriangle { geom, .. } => {
            let g = geoms.get(geom).ok_or(IpcAlError::IndexOutOfBounds {
                context: "ccd.GeomCornerTriangle",
                index: geom,
                len: geoms.len(),
            })?;
            let (corner, feat_r) = match *g {
                RigidGeom::Corner { point, radius }
                | RigidGeom::Sphere {
                    center: point,
                    radius,
                } => (point, radius),
                _ => {
                    return Err(IpcAlError::InvalidConfig(
                        "GeomCornerTriangle requires Corner or Sphere",
                    ));
                }
            };
            Ok(point_triangle_distance(corner, pts[0], pts[1], pts[2]).0 - feat_r)
        }
        ContactPair::GeomEdgeEdge { geom, .. } => {
            let g = geoms.get(geom).ok_or(IpcAlError::IndexOutOfBounds {
                context: "ccd.GeomEdgeEdge",
                index: geom,
                len: geoms.len(),
            })?;
            let (ga, gb, feat_r) = match *g {
                RigidGeom::Segment { a, b, radius } | RigidGeom::Capsule { a, b, radius } => {
                    (a, b, radius)
                }
                _ => {
                    return Err(IpcAlError::InvalidConfig(
                        "GeomEdgeEdge requires Segment or Capsule",
                    ));
                }
            };
            Ok(segment_segment_distance(ga, gb, pts[0], pts[1]).0 - feat_r)
        }
    }
}

/// Compute per-pair Augmented Lagrangian rest standoff [m] (mirrors `ipc_pairStandoff`).
///
/// - **2D/3D cloth/shell pairs**: thinnest positive participant radius (clamped to
///   `detection_band_m`), capped at `delta_cap_m` (default `1 mm`).
/// - **1D circular rod pairs**: physical radii (`r1 + r2` for rod-rod,
///   `r_rod + min(r_other, delta_cap_m)` for rod-shell, `r_rod` for rod-geom),
///   plus optional `config.rod_al_cushion_m`.
#[must_use]
pub fn pair_standoff(
    pair: ContactPair,
    radii: &[f64],
    body_ids: &[usize],
    body_dims: &[FlexDim],
    config: &IpcAlConfig,
) -> f64 {
    let (verts, nv) = pair.flex_vertices();
    let has_1d = verts[..nv]
        .iter()
        .any(|&v| body_dims[body_ids[v]] == FlexDim::Rod1D);
    if !has_1d {
        let mut band = config.detection_band_m;
        let has_pos = verts[..nv].iter().any(|&v| radii[v] > 0.0_f64);
        for &v in &verts[..nv] {
            if (!has_pos || radii[v] > 0.0_f64) && radii[v] < band {
                band = radii[v];
            }
        }
        return band.min(config.delta_cap_m);
    }
    let base = match pair {
        ContactPair::VertexTriangle { vertex, tri } => {
            let v2 = tri[0];
            let r1 = if body_dims[body_ids[vertex]] == FlexDim::Rod1D {
                radii[vertex]
            } else {
                radii[vertex].min(config.delta_cap_m)
            };
            let r2 = if body_dims[body_ids[v2]] == FlexDim::Rod1D {
                radii[v2]
            } else {
                radii[v2].min(config.delta_cap_m)
            };
            r1 + r2
        }
        ContactPair::EdgeEdge { edge_a, edge_b } => {
            let v1 = edge_a[0];
            let v2 = edge_b[0];
            let r1 = if body_dims[body_ids[v1]] == FlexDim::Rod1D {
                radii[v1]
            } else {
                radii[v1].min(config.delta_cap_m)
            };
            let r2 = if body_dims[body_ids[v2]] == FlexDim::Rod1D {
                radii[v2]
            } else {
                radii[v2].min(config.delta_cap_m)
            };
            r1 + r2
        }
        ContactPair::VertexGeom { .. }
        | ContactPair::EdgeGeom { .. }
        | ContactPair::GeomCornerTriangle { .. }
        | ContactPair::GeomEdgeEdge { .. } => radii[verts[0]],
    };
    base + config.rod_al_cushion_m
}

/// Compute the standoff subtracted inside conservative advancement CCD [m].
///
/// Always `0.0` for 2D/3D cloth/shell pairs (midsurface gap convention: flex radii
/// are NEVER subtracted from CCD gap). For pairs involving a [`FlexDim::Rod1D`],
/// returns `0.0` under [`CcdGapMode::Midsurface`] or the physical rod radius sum
/// (`r1 + r2` for rod-rod, `r_1d` for rod-shell/rod-geom) under
/// [`CcdGapMode::PhysicalRodSurface`].
#[must_use]
pub fn pair_ccd_standoff(
    pair: ContactPair,
    radii: &[f64],
    body_ids: &[usize],
    body_dims: &[FlexDim],
    mode: CcdGapMode,
) -> f64 {
    if mode == CcdGapMode::Midsurface {
        return 0.0_f64;
    }
    let (verts, nv) = pair.flex_vertices();
    let has_1d = verts[..nv]
        .iter()
        .any(|&v| body_dims[body_ids[v]] == FlexDim::Rod1D);
    if !has_1d {
        return 0.0_f64;
    }
    match pair {
        ContactPair::VertexTriangle { vertex, tri } => {
            let r1 = if body_dims[body_ids[vertex]] == FlexDim::Rod1D {
                radii[vertex]
            } else {
                0.0_f64
            };
            let r2 = if body_dims[body_ids[tri[0]]] == FlexDim::Rod1D {
                radii[tri[0]]
            } else {
                0.0_f64
            };
            r1 + r2
        }
        ContactPair::EdgeEdge { edge_a, edge_b } => {
            let r1 = if body_dims[body_ids[edge_a[0]]] == FlexDim::Rod1D {
                radii[edge_a[0]]
            } else {
                0.0_f64
            };
            let r2 = if body_dims[body_ids[edge_b[0]]] == FlexDim::Rod1D {
                radii[edge_b[0]]
            } else {
                0.0_f64
            };
            r1 + r2
        }
        ContactPair::VertexGeom { .. }
        | ContactPair::EdgeGeom { .. }
        | ContactPair::GeomCornerTriangle { .. }
        | ContactPair::GeomEdgeEdge { .. } => radii[verts[0]],
    }
}

/// Compute per-pair AL penalty stiffness `mu = omega^2 * m_min` [N/m] (`ipc_muPair`).
///
/// Uses the smallest strictly positive vertex mass among participating vertices;
/// falls back to [`ALL_PINNED_FALLBACK_MASS_KG`] if all participating vertices are pinned (`m == 0`).
#[must_use]
pub fn pair_penalty_mu(pair: ContactPair, masses: &[f64], omega_sq: f64) -> f64 {
    let (verts, nv) = pair.flex_vertices();
    let mut m_min = f64::INFINITY;
    for &v in &verts[..nv] {
        let mv = masses[v];
        if mv > 0.0_f64 && mv < m_min {
            m_min = mv;
        }
    }
    if !m_min.is_finite() {
        m_min = ALL_PINNED_FALLBACK_MASS_KG;
    }
    omega_sq * m_min
}

/// Compute corotation-invariant per-node elastic stiffness mass floors
/// `m_elastic[j] = (IPC_ELASTIC_MU_SCALE / (3 * omega_sq)) * sum_{e ni j} max(0, tr(K_e[a, a]))`
/// (MuJoCo `ipc_flexNodeElasticMass`, H4).
///
/// Each element entry `(node_ids, k_elem)` supplies the element's `npe` global node
/// indices and its unscaled rest-configuration positive-semidefinite element stiffness
/// matrix `K_e = +d^2 U / dx^2` in row-major `(3 * npe) x (3 * npe)` layout.
///
/// Reading the unscaled rest stiffness avoids `h * damping` inflation and solver-CSR
/// differences, and because `tr(R K_aa R^T) == tr(K_aa)` identically for all `R in SO(3)`,
/// the resulting floor is **exact under arbitrary rigid-body corotation**.
///
/// # Errors
/// Fails closed on non-positive/non-finite `omega_sq`, out-of-range node indices,
/// mismatched `k_elem.len()`, or non-finite diagonal entries.
pub fn ipc_node_elastic_mass_floor(
    n_nodes: usize,
    elements: &[(&[usize], &[f64])],
    omega_sq: f64,
) -> Result<Vec<f64>, IpcAlError> {
    if !(omega_sq.is_finite() && omega_sq > 0.0_f64) {
        return Err(IpcAlError::InvalidConfig("omega_sq must be finite and > 0"));
    }
    let scale = IPC_ELASTIC_MU_SCALE / (3.0_f64 * omega_sq);
    let mut emass = vec![0.0_f64; n_nodes];

    for &(node_ids, k_elem) in elements {
        let npe = node_ids.len();
        let dim_e = npe.saturating_mul(3);
        let expected_len = dim_e.saturating_mul(dim_e);
        if k_elem.len() != expected_len {
            return Err(IpcAlError::IndexOutOfBounds {
                context: "ipc_node_elastic_mass_floor.k_elem",
                index: k_elem.len(),
                len: expected_len,
            });
        }
        for (a, &node) in node_ids.iter().enumerate() {
            if node >= n_nodes {
                return Err(IpcAlError::IndexOutOfBounds {
                    context: "ipc_node_elastic_mass_floor.node_id",
                    index: node,
                    len: n_nodes,
                });
            }
            let i0 = 3 * a;
            let k00 = k_elem[i0 * dim_e + i0];
            let k11 = k_elem[(i0 + 1) * dim_e + (i0 + 1)];
            let k22 = k_elem[(i0 + 2) * dim_e + (i0 + 2)];
            if !(k00.is_finite() && k11.is_finite() && k22.is_finite()) {
                return Err(IpcAlError::NonFiniteInput(
                    "ipc_node_elastic_mass_floor.k_elem_diag",
                ));
            }
            let tr = k00 + k11 + k22;
            if tr > 0.0_f64 {
                emass[node] += scale * tr;
            }
        }
    }
    Ok(emass)
}

/// Apply the per-node elastic mass floor to dynamic nodes:
/// `m_eff[j] = if is_dynamic[j] { max(inertial[j], elastic_floor[j]) } else { 0.0 }`.
///
/// # Errors
/// Fails closed on mismatched lengths or negative/non-finite masses.
pub fn ipc_effective_node_masses(
    inertial_masses: &[f64],
    elastic_floor: &[f64],
    is_dynamic: &[bool],
) -> Result<Vec<f64>, IpcAlError> {
    let n = inertial_masses.len();
    check_exact_len("ipc_effective_node_masses.elastic_floor", elastic_floor.len(), n)?;
    check_exact_len("ipc_effective_node_masses.is_dynamic", is_dynamic.len(), n)?;
    let mut out = vec![0.0_f64; n];
    for j in 0..n {
        let mi = inertial_masses[j];
        let me = elastic_floor[j];
        if !(mi.is_finite() && mi >= 0.0_f64) {
            return Err(IpcAlError::NonFiniteInput("inertial_masses"));
        }
        if !(me.is_finite() && me >= 0.0_f64) {
            return Err(IpcAlError::NonFiniteInput("elastic_floor"));
        }
        if is_dynamic[j] {
            out[j] = mi.max(me);
        }
    }
    Ok(out)
}

/// Compute rest-configuration boundary dual area per vertex (`area(tri) / 3` summed over
/// incident triangles, MuJoCo `ipc_flexVertArea`, H4).
///
/// # Errors
/// Fails closed on out-of-range triangle vertex indices or non-finite rest coordinates.
pub fn ipc_vertex_dual_areas(
    rest_positions: &[[f64; 3]],
    boundary_triangles: &[[usize; 3]],
) -> Result<Vec<f64>, IpcAlError> {
    let nv = rest_positions.len();
    for &p in rest_positions {
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
            return Err(IpcAlError::NonFiniteInput("ipc_vertex_dual_areas.rest_positions"));
        }
    }
    let mut varea = vec![0.0_f64; nv];
    for &[a, b, c] in boundary_triangles {
        check_vert(a, nv)?;
        check_vert(b, nv)?;
        check_vert(c, nv)?;
        let ab = vsub(rest_positions[b], rest_positions[a]);
        let ac = vsub(rest_positions[c], rest_positions[a]);
        let cr = vcross(ab, ac);
        let norm_cr = det::sqrt(vdot(cr, cr));
        let a3 = (1.0_f64 / 6.0_f64) * norm_cr;
        varea[a] += a3;
        varea[b] += a3;
        varea[c] += a3;
    }
    Ok(varea)
}

/// Identify boundary vertices actively participating in near/engaged AL IPC contacts
/// (`lambda > 0` or `dist - delta <= 3 * delta` with `|w_p| > SEAM_WEIGHT_ACTIVE_TOL`),
/// matching MuJoCo `ipc_updateActiveAreaMass` (`engine_ipc.c:927-938`).
#[must_use]
pub fn ipc_mark_active_contact_vertices(
    active_set: &[ActiveContactPair],
    radii: &[f64],
    body_ids: &[usize],
    body_dims: &[FlexDim],
    config: &IpcAlConfig,
    n_verts: usize,
) -> Vec<bool> {
    let mut vact = vec![false; n_verts];
    for con in active_set {
        if con.dup_rep.is_some() {
            continue;
        }
        let delta = pair_standoff(con.pair, radii, body_ids, body_dims, config);
        if con.lambda > 0.0_f64 || (con.lin.dist_m - delta) <= 3.0_f64 * delta {
            for p in 0..con.lin.n_verts {
                if con.lin.weights[p].abs() <= SEAM_WEIGHT_ACTIVE_TOL {
                    continue;
                }
                let v = con.lin.verts[p];
                if v < n_verts {
                    vact[v] = true;
                }
            }
        }
    }
    vact
}

/// Active-area effective vertex mass for interpolated deformable IPC flexes
/// (MuJoCo `ipc_updateActiveAreaMass`, H4):
///
/// ```text
/// S_j^act = sum_{u active} |w_{u,j}| A_u
/// m_v     = min(A_v / sum_{j dyn} (|w_{v,j}| S_j^act / m_j),  1e4 * max_{j dyn} m_j)
/// ```
///
/// Reduces **identically** to the point-contact effective mass `1 / sum_j (w_{v,j}^2 / m_j)`
/// for an isolated point contact (preserving stiffness on sharp bumps and ridges), while
/// giving uniform surface-density stiffness `m_v / A_v = m / S^act` across flat, refined,
/// or non-uniformly triangulated contact patches. Inactive vertices fall back to
/// `min(1 / sum_j (w_{v,j}^2 / m_j), 1e4 * max_{j dyn} m_j)`.
///
/// # Errors
/// Fails closed on mismatched slice lengths, out-of-range node indices, or negative/non-finite inputs.
pub fn ipc_active_area_effective_mass(
    vertex_dual_areas: &[f64],
    vertex_active: &[bool],
    interp_weights: &[&[(usize, f64)]],
    node_masses: &[f64],
    node_is_dynamic: &[bool],
) -> Result<Vec<f64>, IpcAlError> {
    let nv = vertex_dual_areas.len();
    let nn = node_masses.len();
    check_exact_len("ipc_active_area.vertex_active", vertex_active.len(), nv)?;
    check_exact_len("ipc_active_area.interp_weights", interp_weights.len(), nv)?;
    check_exact_len("ipc_active_area.node_is_dynamic", node_is_dynamic.len(), nn)?;

    for &m in node_masses {
        if !(m.is_finite() && m >= 0.0_f64) {
            return Err(IpcAlError::NonFiniteInput("ipc_active_area.node_masses"));
        }
    }

    // Pass 1: accumulate active dual area S_j^act = sum_{u active} |w_{u,j}| A_u per node.
    let mut node_area = vec![0.0_f64; nn];
    for v in 0..nv {
        let av = vertex_dual_areas[v];
        if !(av.is_finite() && av >= 0.0_f64) {
            return Err(IpcAlError::NonFiniteInput("ipc_active_area.vertex_dual_areas"));
        }
        for &(ni, wq) in interp_weights[v] {
            if ni >= nn {
                return Err(IpcAlError::IndexOutOfBounds {
                    context: "ipc_active_area.node_index",
                    index: ni,
                    len: nn,
                });
            }
            if !wq.is_finite() {
                return Err(IpcAlError::NonFiniteInput("ipc_active_area.interp_weights"));
            }
            if vertex_active[v] && av > 0.0_f64 && wq != 0.0_f64 {
                node_area[ni] += wq.abs() * av;
            }
        }
    }

    // Pass 2: compute capped active-area (or isolated-point fallback) effective mass per vertex.
    let mut out_mass = vec![0.0_f64; nv];
    for v in 0..nv {
        let av = vertex_dual_areas[v];
        let mut inv_m = 0.0_f64;
        let mut inv_m_act = 0.0_f64;
        let mut m_dyn_max = 0.0_f64;
        for &(ni, wq) in interp_weights[v] {
            if wq == 0.0_f64 || !node_is_dynamic[ni] {
                continue;
            }
            let mj = node_masses[ni];
            if mj > 0.0_f64 {
                inv_m += (wq * wq) / mj;
                if mj > m_dyn_max {
                    m_dyn_max = mj;
                }
                if vertex_active[v] && node_area[ni] > 0.0_f64 {
                    inv_m_act += (wq.abs() * node_area[ni]) / mj;
                }
            }
        }
        let mcap = IPC_EFFECTIVE_MASS_CAP_MULT * m_dyn_max;
        if vertex_active[v] && inv_m_act > 0.0_f64 && av > 0.0_f64 {
            let mv = av / inv_m_act;
            out_mass[v] = if mv < mcap { mv } else { mcap };
        } else if inv_m > 0.0_f64 {
            let mv = 1.0_f64 / inv_m;
            out_mass[v] = if mv < mcap { mv } else { mcap };
        } else {
            out_mass[v] = 0.0_f64;
        }
    }
    Ok(out_mass)
}

/// Decay exponent `cexp` from quiet age and prior engagement (`ipc_cntExp`).
#[inline]
#[must_use]
pub const fn decay_exponent(age: u32, engaged: bool) -> u32 {
    if engaged {
        age.saturating_sub(ENGAGED_QUIET_GRACE)
    } else {
        age
    }
}

/// Compute quiet-decayed penalty stiffness `scale = 0.9^cexp * mu` via explicit
/// FMA-free multiplication loop (zero platform `libm`).
#[must_use]
pub fn decayed_penalty_scale(mu: f64, age: u32, engaged: bool) -> (f64, u32) {
    let cexp = decay_exponent(age, engaged);
    if cexp >= MAX_DECAY_EXPONENT {
        return (0.0_f64, cexp);
    }
    let mut scale = mu;
    for _ in 0..cexp {
        scale *= PENALTY_DECAY_FACTOR;
    }
    (scale, cexp)
}

/// Evaluate the unilateral barrier-free Augmented Lagrangian normal energy,
/// residual `dd = g_raw - lambda / mu`, force magnitude, and Gauss--Newton data.
#[must_use]
pub fn evaluate_al_normal_term(
    con: &ActiveContactPair,
    g_raw: f64,
    masses: &[f64],
    omega_sq: f64,
) -> AlNormalTerm {
    let mu = if con.cached_mu > 0.0_f64 {
        con.cached_mu
    } else {
        pair_penalty_mu(con.pair, masses, omega_sq)
    };
    let (scale, cexp) = decayed_penalty_scale(mu, con.age, con.engaged);
    let shift = if con.lambda != 0.0_f64 {
        con.lambda / mu
    } else {
        0.0_f64
    };
    let dd = g_raw - shift;
    let active = con.dup_rep.is_none() && con.lin.has_valid_normal() && dd < 0.0_f64;
    let energy = if active {
        0.5_f64 * scale * (dd * dd)
    } else {
        0.0_f64
    };
    let normal_force_mag = if active { -scale * dd } else { 0.0_f64 };
    AlNormalTerm {
        g_raw,
        dd,
        active,
        mu,
        scale,
        cexp,
        energy,
        normal_force_mag,
        verts: con.lin.verts,
        weights: con.lin.weights,
        n_verts: con.lin.n_verts,
        normal: con.lin.normal,
    }
}

// ============================================================================
// Deterministic Seam Deduplication (`BTreeMap`, zero `HashMap`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct SeamBucketKey {
    kind_tag: u8,
    geom: Option<usize>,
    feature: Option<usize>,
    n_active: usize,
    verts: [usize; 4],
}

#[derive(Debug, Clone, Copy)]
struct SeamEntry {
    idx: usize,
    weights: [f64; 4],
    n_active: usize,
    sign: f64,
}

/// Deduplicate coincident same-type seam contact pairs using a deterministic `BTreeMap`.
///
/// - `VertexGeom` pairs are already unique per `(vertex, geom)` and kept live.
/// - Coincident duplicates transfer their `lambda` onto an **order-independent**
///   canonical representative (ordered by `cexp` ascending, quantized `mu` descending,
///   then canonical pair descriptor ascending), conserving `sum(lambda)` exactly.
/// - **All** duplicate entries remain in `active_set` (`dup_rep = Some(rep_idx)`)
///   so conservative advancement CCD still checks every geometric pair.
pub fn deduplicate_seam_pairs(
    active_set: &mut [ActiveContactPair],
    masses: &[f64],
    omega_sq: f64,
) -> SeamDedupReport {
    let mut total_before = 0.0_f64;
    for con in active_set.iter_mut() {
        con.dup_rep = None;
        total_before += con.lambda;
    }

    let buckets = collect_seam_buckets(active_set);
    for mut entries in buckets.into_values() {
        if entries.len() <= 1 {
            continue;
        }
        entries.sort_by_key(|e| active_set[e.idx].pair.canonical());
        merge_seam_bucket(active_set, &entries, masses, omega_sq);
    }

    let mut live_count = 0_usize;
    let mut duplicate_count = 0_usize;
    let mut total_after = 0.0_f64;
    for con in active_set.iter() {
        if con.dup_rep.is_none() {
            live_count += 1;
            total_after += con.lambda;
        } else {
            duplicate_count += 1;
        }
    }
    SeamDedupReport {
        live_count,
        duplicate_count,
        total_lambda_before: total_before,
        total_lambda_after: total_after,
    }
}

fn collect_seam_buckets(
    active_set: &[ActiveContactPair],
) -> BTreeMap<SeamBucketKey, Vec<SeamEntry>> {
    let mut buckets: BTreeMap<SeamBucketKey, Vec<SeamEntry>> = BTreeMap::new();
    for (idx, con) in active_set.iter().enumerate() {
        if matches!(con.pair, ContactPair::VertexGeom { .. }) {
            continue;
        }
        let mut active_vw = [(0_usize, 0.0_f64); 4];
        let mut n_active = 0_usize;
        for p in 0..con.lin.n_verts {
            let w = con.lin.weights[p];
            if w.abs() > SEAM_WEIGHT_ACTIVE_TOL {
                active_vw[n_active] = (con.lin.verts[p], w);
                n_active += 1;
            }
        }
        if n_active == 0 {
            continue;
        }
        active_vw[..n_active].sort_by_key(|&(v, _)| v);
        let sign = if active_vw[0].1 >= 0.0_f64 {
            1.0_f64
        } else {
            -1.0_f64
        };
        let mut verts = [0_usize; 4];
        let mut weights = [0.0_f64; 4];
        for i in 0..n_active {
            verts[i] = active_vw[i].0;
            weights[i] = sign * active_vw[i].1;
        }
        let (geom, feature) = con.pair.geom_seam_key();
        let key = SeamBucketKey {
            kind_tag: con.pair.kind_tag(),
            geom,
            feature,
            n_active,
            verts,
        };
        buckets.entry(key).or_default().push(SeamEntry {
            idx,
            weights,
            n_active,
            sign,
        });
    }
    buckets
}

fn merge_seam_bucket(
    active_set: &mut [ActiveContactPair],
    entries: &[SeamEntry],
    masses: &[f64],
    omega_sq: f64,
) {
    let mut assigned = vec![false; entries.len()];
    for i in 0..entries.len() {
        if assigned[i] {
            continue;
        }
        assigned[i] = true;
        let mut group = vec![entries[i].idx];
        let anchor = entries[i];
        let a_con = active_set[anchor.idx];
        for j in (i + 1)..entries.len() {
            if assigned[j] {
                continue;
            }
            let cand = entries[j];
            if seam_entries_match(anchor, &a_con, cand, &active_set[cand.idx]) {
                assigned[j] = true;
                group.push(cand.idx);
            }
        }
        if group.len() <= 1 {
            continue;
        }
        let mut rep = group[0];
        for &member in &group[1..] {
            if seam_rep_preferred(&active_set[member], &active_set[rep], masses, omega_sq) {
                rep = member;
            }
        }
        let mut lam_sum = 0.0_f64;
        for &member in &group {
            lam_sum += active_set[member].lambda;
            if member != rep {
                active_set[member].lambda = 0.0_f64;
                active_set[member].dup_rep = Some(rep);
            }
        }
        active_set[rep].lambda = lam_sum;
        active_set[rep].dup_rep = None;
    }
}

fn seam_entries_match(
    a: SeamEntry,
    a_con: &ActiveContactPair,
    b: SeamEntry,
    b_con: &ActiveContactPair,
) -> bool {
    for k in 0..a.n_active {
        if (a.weights[k] - b.weights[k]).abs() > SEAM_WEIGHT_MATCH_TOL {
            return false;
        }
    }
    let g_tol = SEAM_GAP_REL_TOL * 1.0_f64.max(a_con.lin.dist_m.abs());
    if (a_con.lin.dist_m - b_con.lin.dist_m).abs() > g_tol {
        return false;
    }
    let ndot = vdot(a_con.lin.normal, b_con.lin.normal) * (a.sign * b.sign);
    ndot >= SEAM_NORMAL_DOT_MIN
}

fn seam_rep_preferred(
    cand: &ActiveContactPair,
    cur: &ActiveContactPair,
    masses: &[f64],
    omega_sq: f64,
) -> bool {
    let ec = decay_exponent(cand.age, cand.engaged);
    let ef = decay_exponent(cur.age, cur.engaged);
    if ec != ef {
        return ec < ef;
    }
    let muc = pair_penalty_mu(cand.pair, masses, omega_sq);
    let muf = pair_penalty_mu(cur.pair, masses, omega_sq);
    if muc > muf * (1.0_f64 + 1.0e-6_f64) {
        return true;
    }
    if muf > muc * (1.0_f64 + 1.0e-6_f64) {
        return false;
    }
    cand.pair.canonical() < cur.pair.canonical()
}

// ============================================================================
// Dual Update, Duplicate Split-Back, and Per-Vertex Warm Start
// ============================================================================

/// Update Augmented Lagrangian multipliers on live canonical representatives,
/// sink normal loads into order-independent per-vertex `warm_start`, and split
/// each representative's multiplier equally back across its seam duplicates.
#[allow(clippy::too_many_arguments)]
pub fn update_dual_multipliers(
    active_set: &mut [ActiveContactPair],
    positions: &[[f64; 3]],
    ref_positions: &[[f64; 3]],
    masses: &[f64],
    radii: &[f64],
    body_ids: &[usize],
    body_dims: &[FlexDim],
    config: &IpcAlConfig,
    warm_start: &mut IpcAlWarmStart,
) {
    let mut has_dup = false;
    for con in active_set.iter_mut() {
        if con.dup_rep.is_some() {
            con.lambda = 0.0_f64;
            has_dup = true;
            continue;
        }
        let standoff = if con.cached_delta >= 0.0_f64 {
            con.cached_delta
        } else {
            pair_standoff(con.pair, radii, body_ids, body_dims, config)
        };
        let g_raw = con
            .lin
            .linearized_raw_gap(standoff, positions, ref_positions);
        let lam0 = con.lambda;
        if lam0 == 0.0_f64 && g_raw > 0.0_f64 {
            con.age = con.age.saturating_add(1);
            continue;
        }
        let mu = if con.cached_mu > 0.0_f64 {
            con.cached_mu
        } else {
            pair_penalty_mu(con.pair, masses, config.omega_sq)
        };
        let shift = if lam0 != 0.0_f64 { lam0 / mu } else { 0.0_f64 };
        if g_raw - shift > 0.0_f64 {
            con.lambda = 0.0_f64;
            con.age = con.age.saturating_add(1);
        } else {
            let step_mu = if config.dual_uses_decayed_scale {
                decayed_penalty_scale(mu, con.age, con.engaged).0
            } else {
                mu
            };
            con.lambda = (lam0 - step_mu * g_raw).max(0.0_f64);
            let keep_engaged =
                (con.engaged && con.age > 0) || (!con.engaged && con.age <= 5 && con.age > 0);
            con.engaged = keep_engaged || lam0 > 0.0_f64;
            con.age = 0;
        }
    }

    sink_vertex_warmstart(active_set, warm_start);

    if has_dup {
        let n = active_set.len();
        let mut group_counts = vec![1_usize; n];
        for con in active_set.iter() {
            if let Some(rep) = con.dup_rep {
                group_counts[rep] += 1;
            }
        }
        for (idx, con) in active_set.iter_mut().enumerate() {
            if con.dup_rep.is_none() && group_counts[idx] > 1 && con.lambda > 0.0_f64 {
                con.lambda /= group_counts[idx] as f64;
            }
        }
        for idx in 0..n {
            if let Some(rep) = active_set[idx].dup_rep {
                let rep_lam = active_set[rep].lambda.max(0.0_f64);
                let rep_age = active_set[rep].age;
                let rep_eng = active_set[rep].engaged;
                active_set[idx].lambda = rep_lam;
                active_set[idx].age = rep_age;
                active_set[idx].engaged = rep_eng;
                active_set[idx].dup_rep = None;
            }
        }
    }
}

/// Sink live representative multipliers into per-vertex `flexvert_lambda` in a
/// canonical order-independent accumulation sequence, and step `flexvert_conage`.
pub fn sink_vertex_warmstart(active_set: &[ActiveContactPair], warm_start: &mut IpcAlWarmStart) {
    let n_verts = warm_start.flexvert_lambda.len();
    warm_start.flexvert_lambda.fill(0.0_f64);
    let mut loaded = vec![false; n_verts];

    let mut order: Vec<usize> = (0..active_set.len())
        .filter(|&i| active_set[i].dup_rep.is_none() && active_set[i].lambda > 0.0_f64)
        .collect();
    order.sort_by_key(|&i| active_set[i].pair.canonical());

    for idx in order {
        let con = &active_set[idx];
        for p in 0..con.lin.n_verts {
            let v = con.lin.verts[p];
            warm_start.flexvert_lambda[v] += con.lambda * con.lin.weights[p].abs();
            loaded[v] = true;
        }
    }

    for (v, &is_loaded) in loaded.iter().enumerate() {
        if is_loaded {
            let prior_fresh_old = !warm_start.flexvert_engaged[v]
                && (warm_start.flexvert_conage[v] == 0 || warm_start.flexvert_conage[v] > 5);
            warm_start.flexvert_engaged[v] = !prior_fresh_old;
            warm_start.flexvert_conage[v] = 0;
        } else {
            warm_start.flexvert_conage[v] = warm_start.flexvert_conage[v].saturating_add(1);
        }
    }
}

/// Seed pair multipliers from per-vertex `warm_start.flexvert_lambda` in an
/// order-independent two-pass partition (two-sided flex-flex pairs first, then
/// one-sided flex-geom pairs), matching MuJoCo 4.1.1 `ipc_seedLambda`.
pub fn seed_lambda_from_vertices(
    active_set: &mut [ActiveContactPair],
    warm_start: &IpcAlWarmStart,
    masses: &[f64],
    radii: &[f64],
    body_ids: &[usize],
    body_dims: &[FlexDim],
    config: &IpcAlConfig,
) {
    let n_verts = warm_start.flexvert_lambda.len();
    if active_set.is_empty() || n_verts == 0 {
        return;
    }
    // Clamp negative adhesive latches to 0 so tensile cohesion never seeds repulsive compression.
    let mut rem: Vec<f64> = warm_start
        .flexvert_lambda
        .iter()
        .map(|&lv| if lv > 0.0_f64 { lv } else { 0.0_f64 })
        .collect();
    let mut wsum = vec![0.0_f64; n_verts];
    let mut engaged = vec![false; active_set.len()];

    // Canonical index order ensures identical summation even when caller reverses pair slice.
    let mut order: Vec<usize> = (0..active_set.len()).collect();
    order.sort_by_key(|&i| active_set[i].pair.canonical());

    for &idx in &order {
        let con = &mut active_set[idx];
        con.lambda = 0.0_f64;
        if con.dup_rep.is_some() || !con.lin.has_valid_normal() {
            continue;
        }
        let mut smax = 0.0_f64;
        for p in 0..con.lin.n_verts {
            smax = smax.max(rem[con.lin.verts[p]]);
        }
        if smax <= 0.0_f64 {
            continue;
        }
        let delta = pair_standoff(con.pair, radii, body_ids, body_dims, config);
        let mu = pair_penalty_mu(con.pair, masses, config.omega_sq);
        let gate = (1.0e-3_f64 * delta).max(smax / mu);
        if con.lin.dist_m - delta > gate {
            continue;
        }
        engaged[idx] = true;
        if con.pair.is_two_sided_flex() {
            for p in 0..con.lin.n_verts {
                wsum[con.lin.verts[p]] += con.lin.weights[p].abs();
            }
        }
    }

    partition_two_sided_lambda(active_set, &order, &engaged, &mut rem, &wsum);
    partition_one_sided_lambda(active_set, &order, &engaged, &rem, &mut wsum);
}

fn partition_two_sided_lambda(
    active_set: &mut [ActiveContactPair],
    order: &[usize],
    engaged: &[bool],
    rem: &mut [f64],
    wsum: &[f64],
) {
    for &idx in order {
        if !engaged[idx] || !active_set[idx].pair.is_two_sided_flex() {
            continue;
        }
        let con = &mut active_set[idx];
        let mut f_pos = 0.0_f64;
        let mut f_neg = 0.0_f64;
        let mut all_pos = true;
        let mut all_neg = true;
        for p in 0..con.lin.n_verts {
            let v = con.lin.verts[p];
            let w = con.lin.weights[p];
            if w > SEAM_WEIGHT_ACTIVE_TOL {
                if rem[v] <= 0.0_f64 {
                    all_pos = false;
                }
                if wsum[v] > 0.0_f64 {
                    f_pos += rem[v] * (w / wsum[v]);
                }
            } else if w < -SEAM_WEIGHT_ACTIVE_TOL {
                if rem[v] <= 0.0_f64 {
                    all_neg = false;
                }
                if wsum[v] > 0.0_f64 {
                    f_neg += rem[v] * (-w / wsum[v]);
                }
            }
        }
        con.lambda = match (all_pos, all_neg) {
            (true, true) => f_pos.min(f_neg),
            (true, false) => f_pos,
            (false, true) => f_neg,
            (false, false) => f_pos.max(f_neg),
        };
    }
    for &idx in order {
        let con = &active_set[idx];
        if !engaged[idx] || con.lambda <= 0.0_f64 || !con.pair.is_two_sided_flex() {
            continue;
        }
        for p in 0..con.lin.n_verts {
            let v = con.lin.verts[p];
            rem[v] = (rem[v] - con.lambda * con.lin.weights[p].abs()).max(0.0_f64);
        }
    }
}

fn partition_one_sided_lambda(
    active_set: &mut [ActiveContactPair],
    order: &[usize],
    engaged: &[bool],
    rem: &[f64],
    wsum: &mut [f64],
) {
    wsum.fill(0.0_f64);
    for &idx in order {
        let con = &active_set[idx];
        if !engaged[idx] || con.pair.is_two_sided_flex() {
            continue;
        }
        for p in 0..con.lin.n_verts {
            wsum[con.lin.verts[p]] += con.lin.weights[p].abs();
        }
    }
    for &idx in order {
        if !engaged[idx] || active_set[idx].pair.is_two_sided_flex() {
            continue;
        }
        let con = &mut active_set[idx];
        let mut fn_load = 0.0_f64;
        for p in 0..con.lin.n_verts {
            let v = con.lin.verts[p];
            let w = con.lin.weights[p].abs();
            if w > 0.0_f64 && wsum[v] > 0.0_f64 {
                fn_load += rem[v] * (w / wsum[v]);
            }
        }
        con.lambda = fn_load;
    }
}

/// Merge candidate pairs into the persistent active set, evicting aged-out unloaded pairs
/// and enforcing `config.max_active_pairs` strictly via [`IpcAlError::ActiveSetBudgetExceeded`].
pub fn merge_active_set(
    active_set: &mut Vec<ActiveContactPair>,
    candidates: &[ContactPair],
    warm_start: &IpcAlWarmStart,
    config: &IpcAlConfig,
) -> Result<(), IpcAlError> {
    let mut map: BTreeMap<ContactPair, ActiveContactPair> = BTreeMap::new();
    for &con in active_set.iter() {
        let evict_limit = if con.engaged {
            config.engaged_evict_age
        } else {
            config.fresh_evict_age
        };
        if con.lambda > 0.0_f64 || con.age < evict_limit {
            map.insert(con.pair.canonical(), con);
        }
    }
    let retained = map.len();
    for &raw_pair in candidates {
        let canon = raw_pair.canonical();
        if map.contains_key(&canon) {
            continue;
        }
        let (verts, nv) = canon.flex_vertices();
        let mut min_age = u32::MAX;
        let mut any_engaged = false;
        for &v in &verts[..nv] {
            if v < warm_start.flexvert_conage.len() {
                min_age = min_age.min(warm_start.flexvert_conage[v]);
                any_engaged |= warm_start.flexvert_engaged[v];
            }
        }
        if min_age == u32::MAX {
            min_age = 0;
        }
        let dummy_lin = PairLinearization {
            dist_m: 0.0_f64,
            normal: [0.0_f64; 3],
            verts: [0; 4],
            weights: [0.0_f64; 4],
            n_verts: 0,
        };
        map.insert(
            canon,
            ActiveContactPair {
                pair: canon,
                lambda: 0.0_f64,
                age: min_age,
                engaged: any_engaged,
                lin: dummy_lin,
                dup_rep: None,
                cached_mu: 0.0_f64,
                cached_delta: -1.0_f64,
            },
        );
    }
    if map.len() > config.max_active_pairs {
        return Err(IpcAlError::ActiveSetBudgetExceeded {
            current: retained,
            requested: map.len(),
            max_active_pairs: config.max_active_pairs,
        });
    }
    active_set.clear();
    active_set.extend(map.into_values());
    Ok(())
}

// ============================================================================
// Lagged Coulomb Friction & 1D DER Rod Axial Twist Coupling
// ============================================================================

/// Smooth `C^1` IPC friction mollifier `f_1(v_norm) in [0, 1]`.
#[must_use]
pub fn friction_mollifier_f1(v_norm: f64, v_eps: f64) -> f64 {
    if v_norm <= 0.0_f64 {
        return 0.0_f64;
    }
    if v_norm >= v_eps {
        return 1.0_f64;
    }
    let ratio = v_norm / v_eps;
    -(ratio * ratio) + 2.0_f64 * ratio
}

/// Evaluate lagged regularized Coulomb damping coefficient `c_f >= 0` [N*s/m]
/// such that `||f_t|| = c_f * v_t <= mu_f * f_n`, clamped by `c_max`.
#[must_use]
pub fn lagged_friction_damping_coeff(
    mu_fric: f64,
    normal_force: f64,
    slip_speed: f64,
    v_eps: f64,
    c_max: f64,
    reg: FrictionRegularization,
) -> f64 {
    if mu_fric <= 0.0_f64 || normal_force <= 0.0_f64 || c_max <= 0.0_f64 {
        return 0.0_f64;
    }
    let ratio = match reg {
        FrictionRegularization::SmoothC1Mollifier => {
            if slip_speed < v_eps {
                2.0_f64 / v_eps - slip_speed / (v_eps * v_eps)
            } else {
                1.0_f64 / slip_speed
            }
        }
        FrictionRegularization::ClampedViscous => 1.0_f64 / slip_speed.max(v_eps),
    };
    (mu_fric * normal_force * ratio).min(c_max)
}

/// Axial-twist Jacobian lever-arm entry for a circular 1D DER rod edge along unit
/// tangent `t` with gap normal `normal`:
/// `J_theta = -sgn * r * ((e_hat x n) . t)`.
///
/// Matches MuJoCo 4.1.1 `ipc_addRodTwist` (`engine_ipc.c:1156`). Identical sign
/// holds on both `+1` and `-1` sides of an edge-edge rod contact.
#[must_use]
pub fn rod_twist_lever_arm(
    edge_vec: [f64; 3],
    normal: [f64; 3],
    tangent: [f64; 3],
    radius_m: f64,
    chain_sign: f64,
) -> f64 {
    let len = vnorm(edge_vec);
    if len < MIN_GAP_NORMAL_NORM {
        return 0.0_f64;
    }
    let e_hat = vscl(edge_vec, 1.0_f64 / len);
    let e_cross_n = vcross(e_hat, normal);
    -chain_sign * radius_m * vdot(e_cross_n, tangent)
}

/// Axial twist torque induced on a circular 1D DER rod edge by tangential contact
/// friction force `f_t` acting on the positive side of the pair:
/// `tau_twist = -sgn * r * ((e_hat x n) . f_t)`.
///
/// Sign check: rod along `+y` (`sgn = +1`), floor normal `+z`, dragged in `+x`:
/// floor exerts `f_t = (-f, 0, 0)`, `e_hat x n = (+1, 0, 0)`, so
/// `tau_twist = +r * f > 0`, accelerating `+y`-axis rolling in `+x`.
#[must_use]
pub fn rod_twist_torque(
    edge_vec: [f64; 3],
    normal: [f64; 3],
    friction_force: [f64; 3],
    radius_m: f64,
    chain_sign: f64,
) -> f64 {
    rod_twist_lever_arm(edge_vec, normal, friction_force, radius_m, chain_sign)
}

/// Construct a deterministic orthonormal tangent pair `(t1, t2)` orthogonal to unit `normal`.
#[must_use]
pub fn make_tangent_basis(normal: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ax = normal[0].abs();
    let ay = normal[1].abs();
    let az = normal[2].abs();
    let helper = if az <= ay && az <= ax {
        [0.0_f64, 0.0_f64, 1.0_f64]
    } else if ay <= ax {
        [0.0_f64, 1.0_f64, 0.0_f64]
    } else {
        [1.0_f64, 0.0_f64, 0.0_f64]
    };
    let raw_t1 = vcross(normal, helper);
    let n1 = vnorm(raw_t1);
    let t1 = if n1 > MIN_GAP_NORMAL_NORM {
        vscl(raw_t1, 1.0_f64 / n1)
    } else {
        [1.0_f64, 0.0_f64, 0.0_f64]
    };
    let t2 = vcross(normal, t1);
    (t1, t2)
}

fn find_rod_edge(rod_edges: &[RodEdgeSpec], a: usize, b: usize) -> Option<&RodEdgeSpec> {
    rod_edges
        .iter()
        .find(|e| (e.v0 == a && e.v1 == b) || (e.v0 == b && e.v1 == a))
}

fn find_rod_vert_edge(rod_edges: &[RodEdgeSpec], v: usize) -> Option<&RodEdgeSpec> {
    rod_edges.iter().find(|e| e.v0 == v || e.v1 == v)
}

fn pair_rod_edges(pair: ContactPair, rod_edges: &[RodEdgeSpec]) -> [Option<RodEdgeSpec>; 2] {
    if rod_edges.is_empty() {
        return [None, None];
    }
    match pair {
        ContactPair::VertexTriangle { vertex, .. } | ContactPair::VertexGeom { vertex, .. } => {
            [find_rod_vert_edge(rod_edges, vertex).copied(), None]
        }
        ContactPair::EdgeEdge { edge_a, edge_b } => [
            find_rod_edge(rod_edges, edge_a[0], edge_a[1]).copied(),
            find_rod_edge(rod_edges, edge_b[0], edge_b[1]).copied(),
        ],
        ContactPair::EdgeGeom { edge, .. } | ContactPair::GeomEdgeEdge { edge, .. } => {
            [find_rod_edge(rod_edges, edge[0], edge[1]).copied(), None]
        }
        ContactPair::GeomCornerTriangle { .. } => [None, None],
    }
}

/// Assemble lagged Coulomb friction forces, 1D DER rod axial twist torques, and
/// PSD implicit damping rows (`DiscreteMetricFrictionBlock`) for all live resting
/// pairs when `config.condim >= 3` and `config.friction_coeff > 0`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn evaluate_lagged_friction(
    active_set: &[ActiveContactPair],
    positions: &[[f64; 3]],
    velocities: &[[f64; 3]],
    masses: &[f64],
    radii: &[f64],
    body_ids: &[usize],
    body_dims: &[FlexDim],
    vert_to_dof: &[Option<usize>],
    twist_dof_offset: usize,
    rod_edges: &[RodEdgeSpec],
    rod_twist_vel: &[f64],
    dt: f64,
    config: &IpcAlConfig,
) -> DiscreteMetricFrictionBlock {
    evaluate_lagged_friction_with_adhesion(
        active_set,
        positions,
        velocities,
        masses,
        radii,
        body_ids,
        body_dims,
        vert_to_dof,
        twist_dof_offset,
        rod_edges,
        rod_twist_vel,
        dt,
        config,
        None,
    )
}

/// Assemble lagged Coulomb friction + coupled cohesive tangential shear resistance
/// at zero compressive normal load (MuJoCo `20a2a58`, `ipc_friction`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[must_use]
pub fn evaluate_lagged_friction_with_adhesion(
    active_set: &[ActiveContactPair],
    positions: &[[f64; 3]],
    velocities: &[[f64; 3]],
    masses: &[f64],
    radii: &[f64],
    body_ids: &[usize],
    body_dims: &[FlexDim],
    vert_to_dof: &[Option<usize>],
    twist_dof_offset: usize,
    rod_edges: &[RodEdgeSpec],
    rod_twist_vel: &[f64],
    dt: f64,
    config: &IpcAlConfig,
    pair_adhesion: Option<&[PairAdhesionParams]>,
) -> DiscreteMetricFrictionBlock {
    let mut block = DiscreteMetricFrictionBlock {
        rows: Vec::new(),
        vertex_forces: vec![[0.0_f64; 3]; positions.len()],
        rod_twist_torques: vec![0.0_f64; rod_twist_vel.len()],
    };
    if config.condim < 3 || config.friction_coeff <= 0.0_f64 || active_set.is_empty() {
        return block;
    }

    for (idx, con) in active_set.iter().enumerate() {
        if con.dup_rep.is_some() || !con.lin.has_valid_normal() {
            continue;
        }
        let delta = if con.cached_delta >= 0.0_f64 {
            con.cached_delta
        } else {
            pair_standoff(con.pair, radii, body_ids, body_dims, config)
        };
        let s0 = con.lin.dist_m - delta;
        let mut fn_eff = if con.lambda > 0.0_f64 && s0 <= config.friction_rest_frac * delta {
            con.lambda
        } else {
            0.0_f64
        };
        if let Some(adh_slice) = pair_adhesion
            && let Some(ap) = adh_slice.get(idx)
            && ap.fmax_n > 0.0_f64
            && ap.da_m > MIN_GAP_NORMAL_NORM
            && s0 < ap.da_m
        {
            let dp = IPC_ADH_PEAK * ap.da_m;
            if dp > MIN_GAP_NORMAL_NORM && ap.da_m - dp > MIN_GAP_NORMAL_NORM {
                let w_adh = if s0 <= dp {
                    1.0_f64
                } else {
                    (ap.da_m - s0) / (ap.da_m - dp)
                };
                fn_eff += ap.fmax_n * w_adh;
            }
        }
        if fn_eff <= 0.0_f64 {
            continue;
        }
        let nrm = con.lin.normal;
        let attached_rods = pair_rod_edges(con.pair, rod_edges);

        // Compute frame-independent 3D relative surface slip velocity (exact mirror symmetry).
        let mut v_rel = [0.0_f64; 3];
        for p in 0..con.lin.n_verts {
            v_rel = vadd(
                v_rel,
                vscl(velocities[con.lin.verts[p]], con.lin.weights[p]),
            );
        }
        for rod_opt in attached_rods {
            if let Some(rod) = rod_opt
                && rod.twist_dof < rod_twist_vel.len()
            {
                let e_vec = vsub(positions[rod.v1], positions[rod.v0]);
                let e_len = vnorm(e_vec);
                if e_len >= MIN_GAP_NORMAL_NORM {
                    let e_hat = vscl(e_vec, 1.0_f64 / e_len);
                    let e_x_n = vcross(e_hat, nrm);
                    let scl = -rod.chain_sign * rod.radius_m * rod_twist_vel[rod.twist_dof];
                    v_rel = vadd(v_rel, vscl(e_x_n, scl));
                }
            }
        }
        let v_tan = vsub(v_rel, vscl(nrm, vdot(v_rel, nrm)));
        let speed = vnorm(v_tan);
        let mu_pair = if con.cached_mu > 0.0_f64 {
            con.cached_mu
        } else {
            pair_penalty_mu(con.pair, masses, config.omega_sq)
        };
        let c_max = dt * mu_pair;
        let cf = lagged_friction_damping_coeff(
            config.friction_coeff,
            fn_eff,
            speed,
            config.friction_v_eps_mps,
            c_max,
            config.friction_regularization,
        );
        if cf <= 0.0_f64 {
            continue;
        }

        // Frame-independent explicit start-of-step force & rod twist torque.
        let f_tan = vscl(v_tan, -cf);
        for p in 0..con.lin.n_verts {
            let v = con.lin.verts[p];
            block.vertex_forces[v] = vadd(block.vertex_forces[v], vscl(f_tan, con.lin.weights[p]));
        }
        for rod_opt in attached_rods {
            if let Some(rod) = rod_opt
                && rod.twist_dof < block.rod_twist_torques.len()
            {
                let e_vec = vsub(positions[rod.v1], positions[rod.v0]);
                block.rod_twist_torques[rod.twist_dof] +=
                    rod_twist_torque(e_vec, nrm, f_tan, rod.radius_m, rod.chain_sign);
            }
        }

        // Two orthogonal sparse tangent rows whose sum J_t1^T J_t1 + J_t2^T J_t2 is basis-invariant.
        let (t1, t2) = make_tangent_basis(nrm);
        for t_dir in [t1, t2] {
            if let Some(row) = build_tangent_row(
                &con.lin,
                attached_rods,
                positions,
                vert_to_dof,
                twist_dof_offset,
                rod_twist_vel.len(),
                t_dir,
                cf,
                vdot(v_tan, t_dir),
            ) {
                block.rows.push(row);
            }
        }
    }

    block
}

#[allow(clippy::too_many_arguments)]
fn build_tangent_row(
    lin: &PairLinearization,
    attached_rods: [Option<RodEdgeSpec>; 2],
    positions: &[[f64; 3]],
    vert_to_dof: &[Option<usize>],
    twist_dof_offset: usize,
    n_twist: usize,
    t_dir: [f64; 3],
    damping_coeff: f64,
    ref_slip_vel: f64,
) -> Option<FrictionSparseRow> {
    let mut row_map: BTreeMap<usize, f64> = BTreeMap::new();
    for p in 0..lin.n_verts {
        if let Some(base) = vert_to_dof[lin.verts[p]] {
            let w = lin.weights[p];
            for (k, &tk) in t_dir.iter().enumerate() {
                let entry = w * tk;
                if entry != 0.0_f64 {
                    *row_map.entry(base + k).or_insert(0.0_f64) += entry;
                }
            }
        }
    }
    for rod in attached_rods.into_iter().flatten() {
        if rod.twist_dof < n_twist {
            let e_vec = vsub(positions[rod.v1], positions[rod.v0]);
            let w_tw = rod_twist_lever_arm(e_vec, lin.normal, t_dir, rod.radius_m, rod.chain_sign);
            if w_tw != 0.0_f64 {
                *row_map
                    .entry(twist_dof_offset + rod.twist_dof)
                    .or_insert(0.0_f64) += w_tw;
            }
        }
    }
    let mut cols = Vec::with_capacity(row_map.len());
    let mut vals = Vec::with_capacity(row_map.len());
    for (c, v) in row_map {
        if v != 0.0_f64 {
            cols.push(c);
            vals.push(v);
        }
    }
    (!cols.is_empty()).then(|| FrictionSparseRow {
        cols,
        vals,
        damping_coeff,
        ref_slip_vel,
    })
}

// ============================================================================
// FMA-Safe Conservative Advancement CCD (`mjc_advance`, <= 32 iters)
// ============================================================================

/// Compute the Lipschitz gap-shrink speed bound `l_bound` for one contact pair.
///
/// Subtracts mean displacement **only** when `same_body == true` on a two-sided
/// flex-flex pair (`VertexTriangle` or `EdgeEdge`), preventing coherent same-body
/// translation from throttling CCD while never underestimating inter-body closing speed.
#[must_use]
pub fn ccd_lipschitz_bound(
    pair: ContactPair,
    displacements: &[[f64; 3]],
    same_body: bool,
) -> (f64, bool) {
    let (verts, nv) = pair.flex_vertices();
    let mut dp = [[0.0_f64; 3]; 4];
    for q in 0..nv {
        dp[q] = displacements[verts[q]];
    }
    let remove_mean = same_body && pair.is_two_sided_flex();
    if remove_mean {
        let mut mean = [0.0_f64; 3];
        for q in 0..nv {
            mean = vadd(mean, dp[q]);
        }
        let inv_nv = 1.0_f64 / (nv as f64);
        mean = vscl(mean, inv_nv);
        for q in 0..nv {
            dp[q] = vsub(dp[q], mean);
        }
    }
    let l_bound = match pair {
        ContactPair::VertexTriangle { .. } => {
            let a0 = vnorm(dp[0]);
            let b0 = vnorm(dp[1]).max(vnorm(dp[2])).max(vnorm(dp[3]));
            a0 + b0
        }
        ContactPair::EdgeEdge { .. } => {
            let a0 = vnorm(dp[0]).max(vnorm(dp[1]));
            let b0 = vnorm(dp[2]).max(vnorm(dp[3]));
            a0 + b0
        }
        ContactPair::VertexGeom { .. }
        | ContactPair::EdgeGeom { .. }
        | ContactPair::GeomCornerTriangle { .. }
        | ContactPair::GeomEdgeEdge { .. } => {
            let mut l = 0.0_f64;
            for q in 0..nv {
                l = l.max(vnorm(dp[q]));
            }
            l
        }
    };
    (l_bound, remove_mean)
}

/// FMA-safe conservative advancement CCD (`mjc_advance`) for a single contact pair.
///
/// Guarantees:
/// - `max_iters <= 32` (enforced via [`IpcAlError::InvalidConfig`]).
/// - Closes at most `(1 - remaining_gap_frac)` (default `80%`) of initial gap `g0`.
/// - Returns [`IpcAlError::InitialInterpenetration`] if `g0 <= 0.0`.
/// - Returns `t_safe = 1.0` immediately when `l_bound <= 1e-12` or `l_bound <= (1 - frac) * g0`.
/// - Guards IEEE-754 rounding so `g(t_safe) > 0.0` strictly on every accepted step.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn ccd_advance_pair(
    pair_index: usize,
    pair: ContactPair,
    positions: &[[f64; 3]],
    displacements: &[[f64; 3]],
    geoms: &[RigidGeom],
    ccd_standoff_m: f64,
    same_body: bool,
    remaining_gap_frac: f64,
    max_iters: usize,
) -> Result<CcdPairOutcome, IpcAlError> {
    if max_iters == 0 || max_iters > MAX_CCD_ITERS {
        return Err(IpcAlError::InvalidConfig("ccd max_iters must be in 1..=32"));
    }
    if !(remaining_gap_frac.is_finite()
        && remaining_gap_frac > 0.0_f64
        && remaining_gap_frac < 1.0_f64)
    {
        return Err(IpcAlError::InvalidConfig(
            "ccd remaining_gap_frac must be in (0, 1)",
        ));
    }
    if !(ccd_standoff_m.is_finite() && ccd_standoff_m >= 0.0_f64) {
        return Err(IpcAlError::NonFiniteInput("ccd_standoff_m"));
    }
    let (verts, nv) = pair.flex_vertices();
    let mut x0 = [[0.0_f64; 3]; 4];
    let mut dx = [[0.0_f64; 3]; 4];
    for q in 0..nv {
        let v = verts[q];
        check_vert(v, positions.len())?;
        check_vert(v, displacements.len())?;
        if !is_finite_vec3(positions[v]) || !is_finite_vec3(displacements[v]) {
            return Err(IpcAlError::NonFiniteInput(
                "ccd vertex position/displacement",
            ));
        }
        x0[q] = positions[v];
        dx[q] = displacements[v];
    }

    let g0 = pair_geom_distance_only(pair, &x0, geoms)? - ccd_standoff_m;
    if !g0.is_finite() {
        return Err(IpcAlError::NonFiniteInput("initial ccd gap"));
    }
    if g0 <= 0.0_f64 {
        return Err(IpcAlError::InitialInterpenetration {
            pair_index,
            gap_m: g0,
            standoff_m: ccd_standoff_m,
        });
    }

    let (l_bound, mean_removed) = ccd_lipschitz_bound(pair, displacements, same_body);
    let max_close = (1.0_f64 - remaining_gap_frac) * g0;
    if l_bound <= 1.0e-12_f64 || l_bound <= max_close {
        let mut x1 = [[0.0_f64; 3]; 4];
        for q in 0..nv {
            x1[q] = advance_point_no_fma(x0[q], dx[q], 1.0_f64);
        }
        let g1 = pair_geom_distance_only(pair, &x1, geoms)? - ccd_standoff_m;
        if g1 > 0.0_f64 {
            return Ok(CcdPairOutcome {
                t_safe: 1.0_f64,
                g0_m: g0,
                g_end_m: g1,
                l_bound,
                approaching: false,
                iters: 0,
                mean_removed,
            });
        }
    }

    let g_target = remaining_gap_frac * g0;
    let room_tol = DEFAULT_CCD_ROOM_REL_TOL * g0;
    let mut t = 0.0_f64;
    let mut g_cur = g0;
    let mut iters = 0_usize;
    let mut pt = [[0.0_f64; 3]; 4];

    for it in 0..max_iters {
        iters = it + 1;
        let room = g_cur - g_target;
        if room <= room_tol {
            break;
        }
        let t_next = (t + room / l_bound).min(1.0_f64);
        if t_next <= t {
            break;
        }
        for q in 0..nv {
            pt[q] = advance_point_no_fma(x0[q], dx[q], t_next);
        }
        let g_next = pair_geom_distance_only(pair, &pt, geoms)? - ccd_standoff_m;
        if g_next <= 0.0_f64 {
            // IEEE-754 rounding guard when g0 approaches ulp(d0): preserve strict g > 0.
            break;
        }
        t = t_next;
        g_cur = g_next;
        if t >= 1.0_f64 {
            break;
        }
    }

    Ok(CcdPairOutcome {
        t_safe: t,
        g0_m: g0,
        g_end_m: g_cur,
        l_bound,
        approaching: true,
        iters,
        mean_removed,
    })
}

/// Run FMA-safe conservative advancement CCD (`mjc_advance`) across a slice of contact pairs.
#[allow(clippy::too_many_arguments)]
pub fn ccd_advance(
    pairs: &[ContactPair],
    positions: &[[f64; 3]],
    displacements: &[[f64; 3]],
    radii: &[f64],
    body_ids: &[usize],
    body_dims: &[FlexDim],
    geoms: &[RigidGeom],
    config: &IpcAlConfig,
) -> Result<CcdAdvanceReport, IpcAlError> {
    config.validate()?;
    let mut alpha = 1.0_f64;
    let mut min_g0 = f64::INFINITY;
    let mut outcomes = Vec::with_capacity(pairs.len());

    for (idx, &pair) in pairs.iter().enumerate() {
        let standoff = pair_ccd_standoff(pair, radii, body_ids, body_dims, config.ccd_gap_mode);
        let same_body = pair.same_body(body_ids);
        let outcome = ccd_advance_pair(
            idx,
            pair,
            positions,
            displacements,
            geoms,
            standoff,
            same_body,
            config.ccd_remaining_gap_frac,
            config.ccd_max_iters,
        )?;
        min_g0 = min_g0.min(outcome.g0_m);
        alpha = alpha.min(outcome.t_safe);
        outcomes.push(outcome);
    }

    let mut min_g_end = f64::INFINITY;
    for &pair in pairs {
        let (verts, nv) = pair.flex_vertices();
        let mut pt = [[0.0_f64; 3]; 4];
        for q in 0..nv {
            let v = verts[q];
            pt[q] = advance_point_no_fma(positions[v], displacements[v], alpha);
        }
        let standoff = pair_ccd_standoff(pair, radii, body_ids, body_dims, config.ccd_gap_mode);
        let g_end = pair_geom_distance_only(pair, &pt, geoms)? - standoff;
        min_g_end = min_g_end.min(g_end);
    }

    Ok(CcdAdvanceReport {
        alpha,
        min_g0_m: min_g0,
        min_g_end_m: min_g_end,
        pairs: outcomes,
    })
}

// ============================================================================
// Outer Implicit Barrier-Free Augmented Lagrangian IPC Time Step
// ============================================================================

/// Advance one implicit time step of barrier-free Augmented Lagrangian IPC using
/// zero-extra-memory [`pcg_eisenstat_sgs`] for the inner SPD metric solves and
/// FMA-safe conservative advancement CCD (`mjc_advance`) to keep every committed
/// configuration strictly intersection-free (`g_min > 0`).
pub fn step_al_ipc<M: SmoothElasticModel>(
    model: &M,
    params: &IpcAlStepParams<'_>,
    positions: &mut [[f64; 3]],
    velocities: &mut [[f64; 3]],
    rod_twist: &mut [f64],
    rod_twist_vel: &mut [f64],
    state: &mut IpcAlState,
) -> Result<IpcAlStepReport, IpcAlError> {
    step_al_ipc_with_adhesion(
        model,
        params,
        None,
        positions,
        velocities,
        rod_twist,
        rod_twist_vel,
        state,
    )
}

/// Validate a cohesive detachment range `d_a` (falling back to `2 * g_hat` when `gap <= 0`).
#[inline]
#[must_use]
pub fn ipc_valid_adhesion_range(gap_m: f64, g_hat_m: f64) -> f64 {
    let da = if gap_m.is_finite() && gap_m > 0.0_f64 {
        gap_m
    } else {
        2.0_f64 * g_hat_m
    };
    if !da.is_finite()
        || da <= MIN_GAP_NORMAL_NORM
        || IPC_ADH_PEAK * da <= MIN_GAP_NORMAL_NORM
        || (1.0_f64 - IPC_ADH_PEAK) * da <= MIN_GAP_NORMAL_NORM
    {
        0.0_f64
    } else {
        da
    }
}

/// Evaluate the `C^1` piecewise-quadratic cohesive potential energy (Fang et al. / MuJoCo `20a2a58`):
///
/// - `s <= 0`: `0`
/// - `0 < s <= d_p`: `0.5 * (F_max / d_p) * s^2`
/// - `d_p < s < d_a`: `0.5 * F_max * d_a - 0.5 * (F_max / (d_a - d_p)) * (d_a - s)^2`
/// - `s >= d_a`: `G_c = 0.5 * F_max * d_a` (complete detachment fracture work)
#[inline]
#[must_use]
pub fn ipc_adhesion_energy(s: f64, fmax: f64, da: f64) -> f64 {
    if s <= 0.0_f64 || fmax <= 0.0_f64 || da <= MIN_GAP_NORMAL_NORM {
        return 0.0_f64;
    }
    if s >= da {
        return 0.5_f64 * fmax * da;
    }
    let dp = IPC_ADH_PEAK * da;
    if dp <= MIN_GAP_NORMAL_NORM || da - dp <= MIN_GAP_NORMAL_NORM {
        return 0.0_f64;
    }
    if s <= dp {
        0.5_f64 * (fmax / dp) * (s * s)
    } else {
        let rem = da - s;
        0.5_f64 * fmax * da - 0.5_f64 * (fmax / (da - dp)) * (rem * rem)
    }
}

/// Evaluate the `C^1` cohesive traction force `f_adh = dE/ds >= 0` [N] and PSD Gauss--Newton
/// stiffness `k_psd = max(d^2 E / ds^2, 0)` [N/m] (`0` on the softening branch `s > d_p`).
#[inline]
#[must_use]
pub fn ipc_adhesion_force_and_stiffness(s: f64, fmax: f64, da: f64) -> (f64, f64) {
    if s <= 0.0_f64 || s >= da || fmax <= 0.0_f64 || da <= MIN_GAP_NORMAL_NORM {
        return (0.0_f64, 0.0_f64);
    }
    let dp = IPC_ADH_PEAK * da;
    if dp <= MIN_GAP_NORMAL_NORM || da - dp <= MIN_GAP_NORMAL_NORM {
        return (0.0_f64, 0.0_f64);
    }
    if s <= dp {
        let k = fmax / dp;
        (k * s, k)
    } else {
        (fmax * (da - s) / (da - dp), 0.0_f64)
    }
}

/// Compute area-weighted unit vertex normals for 2D shells (MuJoCo `ipc_vertNormals`).
#[must_use]
pub fn compute_shell_vertex_normals(
    positions: &[[f64; 3]],
    shell_triangles: &[[usize; 3]],
) -> Vec<[f64; 3]> {
    let mut vnrm = vec![[0.0_f64; 3]; positions.len()];
    for &[a, b, c] in shell_triangles {
        if a < positions.len() && b < positions.len() && c < positions.len() {
            let ab = vsub(positions[b], positions[a]);
            let ac = vsub(positions[c], positions[a]);
            let cr = vcross(ab, ac);
            vnrm[a] = vadd(vnrm[a], cr);
            vnrm[b] = vadd(vnrm[b], cr);
            vnrm[c] = vadd(vnrm[c], cr);
        }
    }
    for n in &mut vnrm {
        let len = vnorm(*n);
        if len > MIN_GAP_NORMAL_NORM {
            *n = vscl(*n, 1.0_f64 / len);
        } else {
            *n = [0.0_f64; 3];
        }
    }
    vnrm
}

/// Prune flex-flex candidate pairs early using swept AABB overlap and closing-bound
/// rejection before exact distance queries (MuJoCo `9febe7c` `addCandFF`).
///
/// Flex-geom pairs and pairs involving vertices with travel exceeding their separation
/// are always retained so the pruned set yields bit-for-bit identical active contacts.
#[must_use]
pub fn prune_flex_flex_candidates(
    candidates: &[ContactPair],
    positions: &[[f64; 3]],
    displacements: &[[f64; 3]],
    radii: &[f64],
    body_ids: &[usize],
    body_dims: &[FlexDim],
    extra_reach_m: f64,
    config: &IpcAlConfig,
) -> Vec<ContactPair> {
    let reach_pad = config.detection_band_m + extra_reach_m.max(0.0_f64);
    let mut kept = Vec::with_capacity(candidates.len());
    for &pair in candidates {
        match pair {
            ContactPair::VertexTriangle { vertex, tri } => {
                let standoff = pair_standoff(pair, radii, body_ids, body_dims, config);
                let pad = standoff + reach_pad;
                let pv = positions[vertex];
                let dv = displacements[vertex];
                let a = positions[tri[0]];
                let b = positions[tri[1]];
                let c = positions[tri[2]];
                let da = displacements[tri[0]];
                let db = displacements[tri[1]];
                let dc = displacements[tri[2]];
                let mut separated = false;
                for k in 0..3 {
                    let v_lo = pv[k].min(pv[k] + dv[k]) - pad;
                    let v_hi = pv[k].max(pv[k] + dv[k]) + pad;
                    let t_lo = a[k]
                        .min(a[k] + da[k])
                        .min(b[k].min(b[k] + db[k]))
                        .min(c[k].min(c[k] + dc[k]));
                    let t_hi = a[k]
                        .max(a[k] + da[k])
                        .max(b[k].max(b[k] + db[k]))
                        .max(c[k].max(c[k] + dc[k]));
                    if v_hi < t_lo || t_hi < v_lo {
                        separated = true;
                        break;
                    }
                }
                if !separated {
                    kept.push(pair);
                }
            }
            ContactPair::EdgeEdge { edge_a, edge_b } => {
                let standoff = pair_standoff(pair, radii, body_ids, body_dims, config);
                let pad = standoff + reach_pad;
                let a0 = positions[edge_a[0]];
                let a1 = positions[edge_a[1]];
                let b0 = positions[edge_b[0]];
                let b1 = positions[edge_b[1]];
                let da0 = displacements[edge_a[0]];
                let da1 = displacements[edge_a[1]];
                let db0 = displacements[edge_b[0]];
                let db1 = displacements[edge_b[1]];
                let mut separated = false;
                for k in 0..3 {
                    let a_lo = a0[k].min(a0[k] + da0[k]).min(a1[k].min(a1[k] + da1[k])) - pad;
                    let a_hi = a0[k].max(a0[k] + da0[k]).max(a1[k].max(a1[k] + da1[k])) + pad;
                    let b_lo = b0[k].min(b0[k] + db0[k]).min(b1[k].min(b1[k] + db1[k]));
                    let b_hi = b0[k].max(b0[k] + db0[k]).max(b1[k].max(b1[k] + db1[k]));
                    if a_hi < b_lo || b_hi < a_lo {
                        separated = true;
                        break;
                    }
                }
                if !separated {
                    kept.push(pair);
                }
            }
            _ => kept.push(pair),
        }
    }
    kept
}

/// Populate cached `mu` and `delta` on every active pair (`9febe7c` active-set caching).
pub fn refresh_cached_pair_params(
    active_set: &mut [ActiveContactPair],
    masses: &[f64],
    radii: &[f64],
    body_ids: &[usize],
    body_dims: &[FlexDim],
    config: &IpcAlConfig,
) {
    for con in active_set.iter_mut() {
        con.cached_mu = pair_penalty_mu(con.pair, masses, config.omega_sq);
        con.cached_delta = pair_standoff(con.pair, radii, body_ids, body_dims, config);
    }
}

fn ipc_adh_pair_bonded(
    pair: ContactPair,
    lam: f64,
    s0: f64,
    delta: f64,
    warm_lambda: &[f64],
) -> bool {
    if lam > 0.0_f64 || s0 <= 1.0e-6_f64 * delta.max(MIN_GAP_NORMAL_NORM) {
        return true;
    }
    match pair {
        ContactPair::VertexGeom { vertex, .. } => {
            warm_lambda.get(vertex).copied().unwrap_or(0.0_f64) != 0.0_f64
        }
        ContactPair::VertexTriangle { vertex, tri } => {
            if warm_lambda.get(vertex).copied().unwrap_or(0.0_f64) == 0.0_f64 {
                return false;
            }
            tri.iter()
                .any(|&tv| warm_lambda.get(tv).copied().unwrap_or(0.0_f64) != 0.0_f64)
        }
        _ => false,
    }
}

/// Compute per-pair cohesive adhesion `(F_max, d_a)` matching MuJoCo `20a2a58`
/// (`ipc_buildAdhParams`): multiplier-gated bonding (zero pull before touch),
/// priority mixing, one-sided normal-dot gating (`IPC_ADH_SIDE_COS = 0.2`),
/// self-adhesion face-alignment filter (`IPC_ADH_SELF_COS = 0.5`), and closest-triangle
/// winner selection per `(vertex, target_body)`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[must_use]
pub fn build_pair_adhesion_params(
    active_set: &[ActiveContactPair],
    positions: &[[f64; 3]],
    body_ids: &[usize],
    body_dims: &[FlexDim],
    radii: &[f64],
    warm_start: &IpcAlWarmStart,
    adhesion: &IpcAdhesionConfig<'_>,
    config: &IpcAlConfig,
) -> Vec<PairAdhesionParams> {
    let mut out = vec![PairAdhesionParams::default(); active_set.len()];
    if active_set.is_empty() || adhesion.body_specs.is_empty() {
        return out;
    }
    let vnrm = compute_shell_vertex_normals(positions, adhesion.shell_triangles);
    let mut best_vt: BTreeMap<(usize, usize), usize> = BTreeMap::new();

    for (c, con) in active_set.iter().enumerate() {
        if con.dup_rep.is_some() || !con.lin.has_valid_normal() {
            continue;
        }
        let delta = if con.cached_delta >= 0.0_f64 {
            con.cached_delta
        } else {
            pair_standoff(con.pair, radii, body_ids, body_dims, config)
        };
        let s0 = con.lin.dist_m - delta;
        match con.pair {
            ContactPair::VertexGeom { vertex, geom } => {
                let bid = body_ids[vertex];
                let bspec = adhesion.body_specs.get(bid).copied().unwrap_or_default();
                let gspec = adhesion.geom_specs.get(geom).copied().unwrap_or_default();
                let p_f = bspec.priority;
                let p_g = gspec.priority;

                let mut f_flex = 0.0_f64;
                let da_f = if bspec.stress_pa.is_finite() && bspec.stress_pa > 0.0_f64 {
                    ipc_valid_adhesion_range(bspec.detachment_gap_m, config.detection_band_m)
                } else {
                    0.0_f64
                };
                if p_f >= p_g && bspec.stress_pa > 0.0_f64 && da_f > MIN_GAP_NORMAL_NORM {
                    let area = adhesion
                        .vertex_dual_areas
                        .get(vertex)
                        .copied()
                        .unwrap_or(0.0_f64);
                    if area > 0.0_f64 {
                        let side_ok = if bspec.side != IpcAdhesionSide::Both
                            && body_dims[bid] == FlexDim::Shell2D
                        {
                            let sgn = if bspec.side == IpcAdhesionSide::Pos {
                                1.0_f64
                            } else {
                                -1.0_f64
                            };
                            let dot = -vdot(con.lin.normal, vnrm[vertex]);
                            sgn * dot > IPC_ADH_SIDE_COS
                        } else {
                            true
                        };
                        if side_ok {
                            f_flex = bspec.stress_pa * area;
                        }
                    }
                }

                let mut f_geom = 0.0_f64;
                let mut da_g = 0.0_f64;
                if p_g >= p_f && gspec.force_n.is_finite() && gspec.force_n > 0.0_f64 {
                    da_g = ipc_valid_adhesion_range(gspec.detachment_gap_m, config.detection_band_m);
                    if da_g > MIN_GAP_NORMAL_NORM {
                        f_geom = gspec.force_n;
                    }
                }

                let (fmax, da) = if p_g > p_f {
                    (f_geom, da_g)
                } else if p_f > p_g {
                    (f_flex, da_f)
                } else {
                    let mut d_mix = 0.0_f64;
                    if f_flex > 0.0_f64 && da_f > d_mix {
                        d_mix = da_f;
                    }
                    if f_geom > 0.0_f64 && da_g > d_mix {
                        d_mix = da_g;
                    }
                    (f_flex + f_geom, d_mix)
                };
                if !(fmax.is_finite() && fmax > 0.0_f64 && da > MIN_GAP_NORMAL_NORM && s0 < da) {
                    continue;
                }
                if !ipc_adh_pair_bonded(
                    con.pair,
                    con.lambda,
                    s0,
                    delta,
                    &warm_start.flexvert_lambda,
                ) {
                    continue;
                }
                let dp = IPC_ADH_PEAK * da;
                if dp <= MIN_GAP_NORMAL_NORM
                    || da - dp <= MIN_GAP_NORMAL_NORM
                    || !(fmax / dp).is_finite()
                    || !(fmax / (da - dp)).is_finite()
                {
                    continue;
                }
                out[c] = PairAdhesionParams {
                    fmax_n: fmax,
                    da_m: da,
                };
            }
            ContactPair::VertexTriangle { vertex, tri } => {
                let b1 = body_ids[vertex];
                let b2 = body_ids[tri[0]];
                let sp1 = adhesion.body_specs.get(b1).copied().unwrap_or_default();
                let sp2 = adhesion.body_specs.get(b2).copied().unwrap_or_default();
                let da1 = if sp1.stress_pa.is_finite() && sp1.stress_pa > 0.0_f64 {
                    ipc_valid_adhesion_range(sp1.detachment_gap_m, config.detection_band_m)
                } else {
                    0.0_f64
                };
                let da2 = if sp2.stress_pa.is_finite() && sp2.stress_pa > 0.0_f64 {
                    ipc_valid_adhesion_range(sp2.detachment_gap_m, config.detection_band_m)
                } else {
                    0.0_f64
                };
                let mut s1 = if sp1.priority >= sp2.priority && da1 > MIN_GAP_NORMAL_NORM {
                    sp1.stress_pa.max(0.0_f64)
                } else {
                    0.0_f64
                };
                let mut s2 = if sp2.priority >= sp1.priority && da2 > MIN_GAP_NORMAL_NORM {
                    sp2.stress_pa.max(0.0_f64)
                } else {
                    0.0_f64
                };
                if s1 <= 0.0_f64 && s2 <= 0.0_f64 {
                    continue;
                }
                let da_max = (if s1 > 0.0_f64 { da1 } else { 0.0_f64 })
                    .max(if s2 > 0.0_f64 { da2 } else { 0.0_f64 });
                if da_max <= MIN_GAP_NORMAL_NORM
                    || s0 >= da_max
                    || !ipc_adh_pair_bonded(
                        con.pair,
                        con.lambda,
                        s0,
                        delta,
                        &warm_start.flexvert_lambda,
                    )
                {
                    continue;
                }
                let ab = vsub(positions[tri[1]], positions[tri[0]]);
                let ac = vsub(positions[tri[2]], positions[tri[0]]);
                let cr = vcross(ab, ac);
                let nnorm = vnorm(cr);
                if nnorm < MIN_GAP_NORMAL_NORM {
                    continue;
                }
                let nt = vscl(cr, 1.0_f64 / nnorm);
                let varea = adhesion
                    .vertex_dual_areas
                    .get(vertex)
                    .copied()
                    .unwrap_or(0.0_f64);
                let area = (0.5_f64 * varea).min(0.5_f64 * nnorm);
                if area <= 0.0_f64 {
                    continue;
                }
                if b1 == b2 && body_dims[b1] == FlexDim::Shell2D {
                    if vdot(con.lin.normal, nt).abs() <= IPC_ADH_SELF_COS
                        || vdot(con.lin.normal, vnrm[vertex]).abs() <= IPC_ADH_SELF_COS
                    {
                        continue;
                    }
                }
                if s1 > 0.0_f64
                    && sp1.side != IpcAdhesionSide::Both
                    && body_dims[b1] == FlexDim::Shell2D
                {
                    let sgn1 = if sp1.side == IpcAdhesionSide::Pos {
                        1.0_f64
                    } else {
                        -1.0_f64
                    };
                    if sgn1 * (-vdot(con.lin.normal, vnrm[vertex])) <= IPC_ADH_SIDE_COS {
                        s1 = 0.0_f64;
                    }
                }
                if s2 > 0.0_f64
                    && sp2.side != IpcAdhesionSide::Both
                    && body_dims[b2] == FlexDim::Shell2D
                {
                    let sgn2 = if sp2.side == IpcAdhesionSide::Pos {
                        1.0_f64
                    } else {
                        -1.0_f64
                    };
                    if sgn2 * vdot(con.lin.normal, nt) <= IPC_ADH_SIDE_COS {
                        s2 = 0.0_f64;
                    }
                }
                let (sigma, da) = if s1 > s2 || (s1 == s2 && da1 >= da2) {
                    (s1, da1)
                } else {
                    (s2, da2)
                };
                if !(sigma.is_finite() && sigma > 0.0_f64 && da > MIN_GAP_NORMAL_NORM && s0 < da) {
                    continue;
                }
                let fmax = sigma * area;
                let dp = IPC_ADH_PEAK * da;
                if !(fmax.is_finite()
                    && fmax > 0.0_f64
                    && dp > MIN_GAP_NORMAL_NORM
                    && da - dp > MIN_GAP_NORMAL_NORM
                    && (fmax / dp).is_finite()
                    && (fmax / (da - dp)).is_finite())
                {
                    continue;
                }
                let key = (vertex, b2);
                if let Some(&prev) = best_vt.get(&key) {
                    if con.lin.dist_m < active_set[prev].lin.dist_m {
                        out[prev] = PairAdhesionParams::default();
                        best_vt.insert(key, c);
                        out[c] = PairAdhesionParams {
                            fmax_n: fmax,
                            da_m: da,
                        };
                    }
                } else {
                    best_vt.insert(key, c);
                    out[c] = PairAdhesionParams {
                        fmax_n: fmax,
                        da_m: da,
                    };
                }
            }
            _ => {}
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn update_dual_multipliers_with_adhesion(
    active_set: &mut [ActiveContactPair],
    positions: &[[f64; 3]],
    ref_positions: &[[f64; 3]],
    masses: &[f64],
    radii: &[f64],
    body_ids: &[usize],
    body_dims: &[FlexDim],
    config: &IpcAlConfig,
    pair_adhesion: Option<&[PairAdhesionParams]>,
    warm_start: &mut IpcAlWarmStart,
) -> (f64, f64, usize) {
    let mut has_dup = false;
    for (idx, con) in active_set.iter_mut().enumerate() {
        if con.dup_rep.is_some() {
            con.lambda = 0.0_f64;
            has_dup = true;
            continue;
        }
        let standoff = if con.cached_delta >= 0.0_f64 {
            con.cached_delta
        } else {
            pair_standoff(con.pair, radii, body_ids, body_dims, config)
        };
        let g_raw = con
            .lin
            .linearized_raw_gap(standoff, positions, ref_positions);
        let lam0 = con.lambda;
        if lam0 == 0.0_f64 && g_raw > 0.0_f64 {
            let keep_adh = pair_adhesion
                .and_then(|s| s.get(idx))
                .is_some_and(|ap| ap.fmax_n > 0.0_f64 && g_raw < ap.da_m);
            if keep_adh {
                con.age = 0;
            } else {
                con.age = con.age.saturating_add(1);
            }
            continue;
        }
        let mu = if con.cached_mu > 0.0_f64 {
            con.cached_mu
        } else {
            pair_penalty_mu(con.pair, masses, config.omega_sq)
        };
        let shift = if lam0 != 0.0_f64 { lam0 / mu } else { 0.0_f64 };
        if g_raw - shift > 0.0_f64 {
            con.lambda = 0.0_f64;
            let keep_adh = pair_adhesion
                .and_then(|s| s.get(idx))
                .is_some_and(|ap| ap.fmax_n > 0.0_f64 && g_raw < ap.da_m);
            if keep_adh {
                con.age = 0;
            } else {
                con.age = con.age.saturating_add(1);
            }
        } else {
            let step_mu = if config.dual_uses_decayed_scale {
                decayed_penalty_scale(mu, con.age, con.engaged).0
            } else {
                mu
            };
            con.lambda = (lam0 - step_mu * g_raw).max(0.0_f64);
            let keep_engaged =
                (con.engaged && con.age > 0) || (!con.engaged && con.age <= 5 && con.age > 0);
            con.engaged = keep_engaged || lam0 > 0.0_f64;
            con.age = 0;
        }
    }

    sink_vertex_warmstart(active_set, warm_start);

    // Record active tensile adhesive traction as a negative per-vertex multiplier when not under
    // compression; detached pairs (s >= d_a) leave pal == 0 so approaching pairs never snap over air.
    let mut stored_energy_j = 0.0_f64;
    let mut fracture_energy_j = 0.0_f64;
    let mut bonded_pairs = 0_usize;
    if let Some(adh_slice) = pair_adhesion {
        for (idx, con) in active_set.iter().enumerate() {
            let Some(ap) = adh_slice.get(idx) else {
                continue;
            };
            if con.dup_rep.is_some() || ap.fmax_n <= 0.0_f64 || ap.da_m <= MIN_GAP_NORMAL_NORM {
                continue;
            }
            let standoff = if con.cached_delta >= 0.0_f64 {
                con.cached_delta
            } else {
                pair_standoff(con.pair, radii, body_ids, body_dims, config)
            };
            let s = con
                .lin
                .linearized_raw_gap(standoff, positions, ref_positions);
            if s >= ap.da_m {
                fracture_energy_j += 0.5_f64 * ap.fmax_n * ap.da_m;
                continue;
            }
            bonded_pairs += 1;
            stored_energy_j += ipc_adhesion_energy(s, ap.fmax_n, ap.da_m);
            if con.lambda > 0.0_f64 {
                continue;
            }
            let fadh = if s <= 0.0_f64 {
                MIN_GAP_NORMAL_NORM
            } else {
                ipc_adhesion_force_and_stiffness(s, ap.fmax_n, ap.da_m).0
            };
            if fadh <= 0.0_f64 {
                continue;
            }
            for p in 0..con.lin.n_verts {
                let v = con.lin.verts[p];
                if warm_start.flexvert_lambda[v] <= 0.0_f64 {
                    warm_start.flexvert_lambda[v] -= fadh * con.lin.weights[p].abs();
                }
            }
        }
    }

    if has_dup {
        let n = active_set.len();
        let mut group_counts = vec![1_usize; n];
        for con in active_set.iter() {
            if let Some(rep) = con.dup_rep {
                group_counts[rep] += 1;
            }
        }
        for (idx, con) in active_set.iter_mut().enumerate() {
            if con.dup_rep.is_none() && group_counts[idx] > 1 && con.lambda > 0.0_f64 {
                con.lambda /= group_counts[idx] as f64;
            }
        }
        for idx in 0..n {
            if let Some(rep) = active_set[idx].dup_rep {
                let rep_lam = active_set[rep].lambda.max(0.0_f64);
                let rep_age = active_set[rep].age;
                let rep_eng = active_set[rep].engaged;
                active_set[idx].lambda = rep_lam;
                active_set[idx].age = rep_age;
                active_set[idx].engaged = rep_eng;
                active_set[idx].dup_rep = None;
            }
        }
    }
    (stored_energy_j, fracture_energy_j, bonded_pairs)
}

/// Advance one implicit time step of barrier-free Augmented Lagrangian IPC with
/// optional multiplier-gated `C^1` cohesive flex adhesion (MuJoCo `20a2a58`, `Q1`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn step_al_ipc_with_adhesion<M: SmoothElasticModel>(
    model: &M,
    params: &IpcAlStepParams<'_>,
    adhesion: Option<&IpcAdhesionConfig<'_>>,
    positions: &mut [[f64; 3]],
    velocities: &mut [[f64; 3]],
    rod_twist: &mut [f64],
    rod_twist_vel: &mut [f64],
    state: &mut IpcAlState,
) -> Result<IpcAlStepReport, IpcAlError> {
    validate_step_inputs(params, positions, velocities, rod_twist, rod_twist_vel)?;
    let n_verts = positions.len();
    let cfg = params.config;
    if state.warm_start.flexvert_lambda.len() != n_verts {
        state.warm_start.resize(n_verts);
    }

    let (vert_to_dof, n_free_verts) = build_free_dof_map(params.attachments);
    let twist_offset = 3 * n_free_verts;
    let n_twist = rod_twist.len();
    let total_dofs = twist_offset + n_twist;

    merge_active_set(
        &mut state.active_set,
        params.candidates,
        &state.warm_start,
        cfg,
    )?;
    refresh_cached_pair_params(
        &mut state.active_set,
        params.masses,
        params.radii,
        params.body_ids,
        params.body_dims,
        cfg,
    );

    // Build canonical deduplicated CCD guard list covering both active set and candidates.
    let mut ccd_pairs = collect_ccd_pairs(&state.active_set, params.candidates);

    // Check initial gap strictly > 0 before taking any step (or skip g0 <= 0 only under
    // explicit `Estimate`-mode opt-in `skip_initial_penetration_estimate`).
    if cfg.skip_initial_penetration_estimate {
        let mut safe_pairs = Vec::with_capacity(ccd_pairs.len());
        for &pair in &ccd_pairs {
            let lin = evaluate_pair_gap(pair, positions, params.geoms)?;
            let standoff = pair_ccd_standoff(
                pair,
                params.radii,
                params.body_ids,
                params.body_dims,
                cfg.ccd_gap_mode,
            );
            if lin.dist_m - standoff > 0.0_f64 {
                safe_pairs.push(pair);
            }
        }
        ccd_pairs = safe_pairs;
    } else {
        verify_initial_gaps(&ccd_pairs, positions, params)?;
    }

    // Linearize active set at x_n, deduplicate seams, warm-start from per-vertex lambda.
    linearize_active_set(&mut state.active_set, positions, params.geoms)?;
    let _ = deduplicate_seam_pairs(&mut state.active_set, params.masses, cfg.omega_sq);
    seed_lambda_from_vertices(
        &mut state.active_set,
        &state.warm_start,
        params.masses,
        params.radii,
        params.body_ids,
        params.body_dims,
        cfg,
    );

    let init_pair_adh = adhesion.map(|adh| {
        build_pair_adhesion_params(
            &state.active_set,
            positions,
            params.body_ids,
            params.body_dims,
            params.radii,
            &state.warm_start,
            adh,
            cfg,
        )
    });

    // Assemble lagged Coulomb friction + coupled shear cohesion once at step start.
    let friction = evaluate_lagged_friction_with_adhesion(
        &state.active_set,
        positions,
        velocities,
        params.masses,
        params.radii,
        params.body_ids,
        params.body_dims,
        &vert_to_dof,
        twist_offset,
        params.rod_edges,
        rod_twist_vel,
        params.dt,
        cfg,
        init_pair_adh.as_deref(),
    );
    let max_rod_twist_torque = friction
        .rod_twist_torques
        .iter()
        .map(|t| t.abs())
        .fold(0.0_f64, f64::max);

    let x_n = positions.to_vec();
    let theta_n = rod_twist.to_vec();
    let mut x_free = x_n.clone();
    let mut theta_free = theta_n.clone();
    let mut x_eval = x_n.clone();
    let mut dx_world = vec![[0.0_f64; 3]; n_verts];
    let mut disp_free = vec![0.0_f64; total_dofs];
    let mut grad = vec![0.0_f64; total_dofs];
    let mut step_dofs = vec![0.0_f64; total_dofs];

    let mut outer_iters = 0_usize;
    let mut total_pcg_iters = 0_usize;
    let mut ccd_min_alpha = 1.0_f64;
    let mut deduped_duplicates = 0_usize;
    let mut converged = false;
    let mut adhesive_stored_energy_j = 0.0_f64;
    let mut adhesive_fracture_energy_j = 0.0_f64;
    let mut bonded_adhesive_pairs = 0_usize;

    let max_outer = if adhesion.is_some() {
        cfg.max_outer_iters.max(IPC_ADH_OUTER_CAP)
    } else {
        cfg.max_outer_iters
    };

    for outer in 0..max_outer {
        outer_iters = outer + 1;
        linearize_active_set(&mut state.active_set, &x_free, params.geoms)?;
        let dedup = deduplicate_seam_pairs(&mut state.active_set, params.masses, cfg.omega_sq);
        deduped_duplicates = dedup.duplicate_count;

        let pair_adh = adhesion.map(|adh| {
            build_pair_adhesion_params(
                &state.active_set,
                &x_free,
                params.body_ids,
                params.body_dims,
                params.radii,
                &state.warm_start,
                adh,
                cfg,
            )
        });
        let min_adh_da = pair_adh
            .as_deref()
            .into_iter()
            .flatten()
            .filter(|ap| ap.fmax_n > 0.0_f64 && ap.da_m > 0.0_f64)
            .map(|ap| ap.da_m)
            .fold(f64::INFINITY, f64::min);

        let pcg_iters = if total_dofs > 0 {
            assemble_and_solve_inner(
                model,
                params,
                &x_n,
                velocities,
                &theta_n,
                rod_twist_vel,
                &x_free,
                &theta_free,
                &mut x_eval,
                &vert_to_dof,
                twist_offset,
                &state.active_set,
                pair_adh.as_deref(),
                &friction,
                &mut disp_free,
                &mut grad,
                &mut step_dofs,
                &mut state.solver_ws,
                outer,
            )?
        } else {
            0
        };
        total_pcg_iters += pcg_iters;

        fill_world_displacements(params, &x_free, &vert_to_dof, &step_dofs, &mut dx_world);

        let ccd_rep = ccd_advance(
            &ccd_pairs,
            &x_free,
            &dx_world,
            params.radii,
            params.body_ids,
            params.body_dims,
            params.geoms,
            cfg,
        )?;
        let alpha = ccd_rep.alpha;
        ccd_min_alpha = ccd_min_alpha.min(alpha);

        let x_prev = x_free.clone();
        if alpha > DEFAULT_ALPHA_LOWER_BOUND {
            for (xf, &dxv) in x_free.iter_mut().zip(&dx_world) {
                *xf = advance_point_no_fma(*xf, dxv, alpha);
            }
            for (th, &dth) in theta_free.iter_mut().zip(&step_dofs[twist_offset..]) {
                *th += if dth != 0.0_f64 { alpha * dth } else { 0.0_f64 };
            }
        }

        let (stored_e, frac_e, bonded_cnt) = update_dual_multipliers_with_adhesion(
            &mut state.active_set,
            &x_free,
            &x_prev,
            params.masses,
            params.radii,
            params.body_ids,
            params.body_dims,
            cfg,
            pair_adh.as_deref(),
            &mut state.warm_start,
        );
        adhesive_stored_energy_j = stored_e;
        adhesive_fracture_energy_j += frac_e;
        bonded_adhesive_pairs = bonded_cnt;

        let max_step = step_dofs
            .iter()
            .take(twist_offset)
            .map(|s| s.abs())
            .fold(0.0_f64, f64::max);
        let max_pin_rem = max_pinned_residual(params, &x_free);
        let eff_vel_tol = if min_adh_da.is_finite() {
            cfg.vel_conv_tol_mps
                .min((0.02_f64 * min_adh_da / params.dt).max(1.0e-4_f64))
        } else {
            cfg.vel_conv_tol_mps
        };
        if alpha >= 1.0_f64
            && max_step <= eff_vel_tol * params.dt
            && max_pin_rem <= eff_vel_tol * params.dt
        {
            converged = true;
            break;
        }
    }

    let inv_dt = 1.0_f64 / params.dt;
    for v in 0..n_verts {
        velocities[v] = vscl(vsub(x_free[v], x_n[v]), inv_dt);
        positions[v] = x_free[v];
    }
    for e in 0..n_twist {
        rod_twist_vel[e] = (theta_free[e] - theta_n[e]) * inv_dt;
        rod_twist[e] = theta_free[e];
    }

    let (min_ccd_gap_m, min_geom_dist_m, min_raw_gap_m) =
        measure_final_gaps(&ccd_pairs, positions, params)?;
    let total_lambda = state.active_set.iter().map(|c| c.lambda).sum();

    Ok(IpcAlStepReport {
        converged,
        outer_iters,
        active_pairs: state.active_set.len(),
        deduped_duplicates,
        min_ccd_gap_m,
        min_geom_dist_m,
        min_raw_gap_m,
        ccd_min_alpha,
        total_lambda,
        total_pcg_iters,
        max_rod_twist_torque,
        adhesive_stored_energy_j,
        adhesive_fracture_energy_j,
        bonded_adhesive_pairs,
    })
}

fn validate_step_inputs(
    params: &IpcAlStepParams<'_>,
    positions: &[[f64; 3]],
    velocities: &[[f64; 3]],
    rod_twist: &[f64],
    rod_twist_vel: &[f64],
) -> Result<(), IpcAlError> {
    params.config.validate()?;
    if !(params.dt.is_finite() && params.dt > 0.0_f64) {
        return Err(IpcAlError::InvalidConfig("dt must be finite and > 0"));
    }
    if !(params.vertex_damping.is_finite() && params.vertex_damping >= 0.0_f64) {
        return Err(IpcAlError::InvalidConfig(
            "vertex_damping must be finite and >= 0",
        ));
    }
    if !(params.rod_twist_damping.is_finite() && params.rod_twist_damping >= 0.0_f64) {
        return Err(IpcAlError::InvalidConfig(
            "rod_twist_damping must be finite and >= 0",
        ));
    }
    let n = positions.len();
    check_exact_len("velocities", velocities.len(), n)?;
    check_exact_len("body_ids", params.body_ids.len(), n)?;
    check_exact_len("masses", params.masses.len(), n)?;
    check_exact_len("radii", params.radii.len(), n)?;
    check_exact_len("attachments", params.attachments.len(), n)?;
    check_exact_len("rod_twist_vel", rod_twist_vel.len(), rod_twist.len())?;
    if let Some(targets) = params.pinned_targets {
        check_exact_len("pinned_targets", targets.len(), n)?;
        for &p in targets {
            if !is_finite_vec3(p) {
                return Err(IpcAlError::NonFiniteInput("pinned_targets"));
            }
        }
    }
    if let Some(fext) = params.external_forces {
        check_exact_len("external_forces", fext.len(), n)?;
        for &f in fext {
            if !is_finite_vec3(f) {
                return Err(IpcAlError::NonFiniteInput("external_forces"));
            }
        }
    }
    validate_vertex_attachments(params.attachments)?;
    for v in 0..n {
        if !is_finite_vec3(positions[v]) || !is_finite_vec3(velocities[v]) {
            return Err(IpcAlError::NonFiniteInput("positions/velocities"));
        }
        let bid = params.body_ids[v];
        if bid >= params.body_dims.len() {
            return Err(IpcAlError::IndexOutOfBounds {
                context: "body_ids",
                index: bid,
                len: params.body_dims.len(),
            });
        }
        let m = params.masses[v];
        let r = params.radii[v];
        if !(m.is_finite() && m >= 0.0_f64) {
            return Err(IpcAlError::NonFiniteInput("masses"));
        }
        if matches!(params.attachments[v], VertexAttachment::FreeWorld) && m <= 0.0_f64 {
            return Err(IpcAlError::InvalidConfig(
                "free vertex mass must be strictly positive",
            ));
        }
        if !(r.is_finite() && r >= 0.0_f64) {
            return Err(IpcAlError::NonFiniteInput("radii"));
        }
        if params.body_dims[bid] == FlexDim::Rod1D && r <= 0.0_f64 {
            return Err(IpcAlError::InvalidBodyDimension {
                body_id: bid,
                detail: "1D circular rod vertex must have strictly positive radius",
            });
        }
    }
    validate_rod_edges(n, params.rod_edges, rod_twist, rod_twist_vel)
}

fn validate_rod_edges(
    n_verts: usize,
    rod_edges: &[RodEdgeSpec],
    rod_twist: &[f64],
    rod_twist_vel: &[f64],
) -> Result<(), IpcAlError> {
    for (&th, &thv) in rod_twist.iter().zip(rod_twist_vel) {
        if !th.is_finite() || !thv.is_finite() {
            return Err(IpcAlError::NonFiniteInput("rod_twist/rod_twist_vel"));
        }
    }
    for rod in rod_edges {
        check_vert(rod.v0, n_verts)?;
        check_vert(rod.v1, n_verts)?;
        if rod.twist_dof >= rod_twist.len() {
            return Err(IpcAlError::IndexOutOfBounds {
                context: "rod.twist_dof",
                index: rod.twist_dof,
                len: rod_twist.len(),
            });
        }
        if !(rod.radius_m.is_finite()
            && rod.radius_m > 0.0_f64
            && rod.polar_inertia.is_finite()
            && rod.polar_inertia > 0.0_f64
            && rod.chain_sign.is_finite())
        {
            return Err(IpcAlError::InvalidConfig(
                "rod edge radius_m and polar_inertia must be finite and > 0",
            ));
        }
    }
    Ok(())
}

fn build_free_dof_map(attachments: &[VertexAttachment]) -> (Vec<Option<usize>>, usize) {
    let mut map = vec![None; attachments.len()];
    let mut count = 0_usize;
    for (v, att) in attachments.iter().enumerate() {
        if matches!(att, VertexAttachment::FreeWorld) {
            map[v] = Some(3 * count);
            count += 1;
        }
    }
    (map, count)
}

fn collect_ccd_pairs(
    active_set: &[ActiveContactPair],
    candidates: &[ContactPair],
) -> Vec<ContactPair> {
    let mut set = BTreeSet::new();
    for con in active_set {
        set.insert(con.pair.canonical());
    }
    for &c in candidates {
        set.insert(c.canonical());
    }
    set.into_iter().collect()
}

fn verify_initial_gaps(
    ccd_pairs: &[ContactPair],
    positions: &[[f64; 3]],
    params: &IpcAlStepParams<'_>,
) -> Result<(), IpcAlError> {
    for (idx, &pair) in ccd_pairs.iter().enumerate() {
        let lin = evaluate_pair_gap(pair, positions, params.geoms)?;
        let standoff = pair_ccd_standoff(
            pair,
            params.radii,
            params.body_ids,
            params.body_dims,
            params.config.ccd_gap_mode,
        );
        let g0 = lin.dist_m - standoff;
        if !g0.is_finite() {
            return Err(IpcAlError::NonFiniteInput("initial pair gap"));
        }
        if g0 <= 0.0_f64 {
            return Err(IpcAlError::InitialInterpenetration {
                pair_index: idx,
                gap_m: g0,
                standoff_m: standoff,
            });
        }
    }
    Ok(())
}

fn linearize_active_set(
    active_set: &mut [ActiveContactPair],
    positions: &[[f64; 3]],
    geoms: &[RigidGeom],
) -> Result<(), IpcAlError> {
    for con in active_set.iter_mut() {
        con.lin = evaluate_pair_gap(con.pair, positions, geoms)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn assemble_and_solve_inner<M: SmoothElasticModel>(
    model: &M,
    params: &IpcAlStepParams<'_>,
    x_n: &[[f64; 3]],
    v_n: &[[f64; 3]],
    theta_n: &[f64],
    theta_vel_n: &[f64],
    x_free: &[[f64; 3]],
    theta_free: &[f64],
    x_eval: &mut [[f64; 3]],
    vert_to_dof: &[Option<usize>],
    twist_offset: usize,
    active_set: &[ActiveContactPair],
    pair_adhesion: Option<&[PairAdhesionParams]>,
    friction: &DiscreteMetricFrictionBlock,
    disp_free: &mut [f64],
    grad: &mut [f64],
    step_dofs: &mut [f64],
    solver_ws: &mut EisenstatWorkspace,
    outer_iter: usize,
) -> Result<usize, IpcAlError> {
    let total_dofs = grad.len();
    let dt = params.dt;
    let inv_dt = 1.0_f64 / dt;
    let inv_dt2 = inv_dt * inv_dt;

    grad.fill(0.0_f64);
    let mut coo = Coo::with_capacity(total_dofs, total_dofs, total_dofs * 12);

    // Build evaluation configuration with pinned targets already placed at end-of-step.
    for (v, slot) in x_eval.iter_mut().enumerate() {
        *slot = if vert_to_dof[v].is_some() {
            x_free[v]
        } else if let Some(targets) = params.pinned_targets {
            targets[v]
        } else {
            x_free[v]
        };
    }

    // Inertia, isotropic vertex damping, and external forces on free vertices.
    for (v, dof_opt) in vert_to_dof.iter().enumerate() {
        let Some(base) = *dof_opt else {
            continue;
        };
        let m_h2 = params.masses[v] * inv_dt2;
        let c_h = params.vertex_damping * inv_dt;
        let x_hat = advance_point_no_fma(x_n[v], v_n[v], dt);
        let f_ext = params.external_forces.map_or([0.0_f64; 3], |fs| fs[v]);
        for k in 0..3 {
            let d = base + k;
            let u = x_free[v][k] - x_n[v][k];
            disp_free[d] = u;
            coo.push(d, d, m_h2 + c_h);
            grad[d] += m_h2 * (x_free[v][k] - x_hat[k]) + c_h * u - f_ext[k];
        }
    }

    // Axial twist inertia and damping on 1D circular DER rod edges.
    let mut twist_inertia = vec![0.0_f64; theta_n.len()];
    for rod in params.rod_edges {
        twist_inertia[rod.twist_dof] = rod.polar_inertia;
    }
    for (e, &inertia) in twist_inertia.iter().enumerate() {
        let d = twist_offset + e;
        let u = theta_free[e] - theta_n[e];
        disp_free[d] = u;
        let i_eff = if inertia > 0.0_f64 {
            inertia
        } else {
            ALL_PINNED_FALLBACK_MASS_KG
        };
        let i_h2 = i_eff * inv_dt2;
        let c_h = params.rod_twist_damping * inv_dt;
        let th_hat = theta_n[e] + dt * theta_vel_n[e];
        coo.push(d, d, i_h2 + c_h);
        grad[d] += i_h2 * (theta_free[e] - th_hat) + c_h * u;
    }

    // Smooth elastic energy gradient & PSD Hessian.
    let mut elastic_energy = 0.0_f64;
    model.accumulate_elastic(x_eval, vert_to_dof, &mut elastic_energy, grad, &mut coo);

    // Lagged Coulomb friction (including 1D DER rod axial twist lever-arm coupling).
    friction.accumulate_position_step_system(dt, disp_free, grad, &mut coo);

    // Active unilateral barrier-free Augmented Lagrangian normal contact + cohesive adhesion terms.
    // Snapshot the smooth gradient before injecting contact terms so loaded pairs that slightly
    // overshot `g = lambda / mu` stay active when the smooth predictor pushes back into the wall
    // (MuJoCo `engine_ipc.c:3209`, `rbase + dtil < 0`), preventing 2-cycle dual chatter.
    let smooth_grad = grad.to_vec();
    for (idx, con) in active_set.iter().enumerate() {
        if con.dup_rep.is_some() {
            continue;
        }
        let standoff = if con.cached_delta >= 0.0_f64 {
            con.cached_delta
        } else {
            pair_standoff(
                con.pair,
                params.radii,
                params.body_ids,
                params.body_dims,
                params.config,
            )
        };
        let g_raw = con.lin.dist_m - standoff;
        let mut term = evaluate_al_normal_term(con, g_raw, params.masses, params.config.omega_sq);
        if !term.active && con.lambda > 0.0_f64 && con.lin.has_valid_normal() {
            let mut d_smooth = 0.0_f64;
            for p in 0..con.lin.n_verts {
                let v = con.lin.verts[p];
                let Some(base) = vert_to_dof[v] else {
                    continue;
                };
                let h_diag = params.masses[v] * inv_dt2 + params.vertex_damping * inv_dt;
                if h_diag > 0.0_f64 {
                    let dx_p = [
                        -smooth_grad[base] / h_diag,
                        -smooth_grad[base + 1] / h_diag,
                        -smooth_grad[base + 2] / h_diag,
                    ];
                    d_smooth += con.lin.weights[p] * vdot(con.lin.normal, dx_p);
                }
            }
            if term.dd + d_smooth < 0.0_f64 {
                term.active = true;
            }
        }
        term.accumulate_free_system(vert_to_dof, grad, &mut coo);

        // Cohesive C^1 piecewise-quadratic adhesion gradient (+f_adh * grad(s)) and
        // PSD Gauss-Newton Hessian (k_psd * grad(s) * grad(s)^T, clamped to 0 on softening branch).
        // Evaluate linearized separation at `x_eval` so moving pinned targets immediately pull
        // bonded free vertices on outer == 0 (MuJoCo `engine_ipc.c:3216`, `s0 + dtil > 0`).
        let s_adh = con.lin.linearized_raw_gap(standoff, x_eval, x_free);
        if let Some(adh_slice) = pair_adhesion
            && let Some(ap) = adh_slice.get(idx)
            && ap.fmax_n > 0.0_f64
            && con.lin.has_valid_normal()
            && s_adh > 0.0_f64
            && s_adh < ap.da_m
        {
            let (f_adh, k_psd) = ipc_adhesion_force_and_stiffness(s_adh, ap.fmax_n, ap.da_m);
            if f_adh > 0.0_f64 {
                let mut dofs = [0_usize; 12];
                let mut gvals = [0.0_f64; 12];
                let mut len = 0_usize;
                for p in 0..con.lin.n_verts {
                    let Some(base) = vert_to_dof[con.lin.verts[p]] else {
                        continue;
                    };
                    let w = con.lin.weights[p];
                    if w == 0.0_f64 {
                        continue;
                    }
                    for k in 0..3 {
                        let gv = w * con.lin.normal[k];
                        if gv != 0.0_f64 {
                            dofs[len] = base + k;
                            gvals[len] = gv;
                            len += 1;
                        }
                    }
                }
                for i in 0..len {
                    grad[dofs[i]] += f_adh * gvals[i];
                    if k_psd > 0.0_f64 {
                        for j in 0..len {
                            coo.push(dofs[i], dofs[j], k_psd * (gvals[i] * gvals[j]));
                        }
                    }
                }
            }
        }
    }

    solve_inner_csr(
        &coo,
        grad,
        step_dofs,
        params.config.pcg_tol,
        params.config.pcg_max_iters,
        solver_ws,
        outer_iter,
    )
}

fn solve_inner_csr(
    coo: &Coo,
    grad: &[f64],
    step_dofs: &mut [f64],
    pcg_tol: f64,
    pcg_max_iters: usize,
    solver_ws: &mut EisenstatWorkspace,
    outer_iter: usize,
) -> Result<usize, IpcAlError> {
    let csr = coo.assemble();
    let rhs: Vec<f64> = grad.iter().map(|&g| -g).collect();
    step_dofs.fill(0.0_f64);
    let sgs = EisenstatSgs::from_csr(&csr, DEFAULT_OMEGA).map_err(|err| {
        IpcAlError::LinearSolveFailed {
            outer_iter,
            detail: format!("preconditioner admission failed: {err}"),
        }
    })?;
    let rep = pcg_eisenstat_sgs(&sgs, &rhs, step_dofs, pcg_tol, pcg_max_iters, solver_ws).map_err(
        |err| IpcAlError::LinearSolveFailed {
            outer_iter,
            detail: format!("Eisenstat PCG error: {err}"),
        },
    )?;
    if !rep.converged && rep.true_rel_residual > 1.0e-6_f64 {
        return Err(IpcAlError::LinearSolveFailed {
            outer_iter,
            detail: format!(
                "Eisenstat PCG did not converge after {} iters (rel_res={:.3e})",
                rep.iters, rep.true_rel_residual
            ),
        });
    }
    Ok(rep.iters)
}

fn fill_world_displacements(
    params: &IpcAlStepParams<'_>,
    x_free: &[[f64; 3]],
    vert_to_dof: &[Option<usize>],
    step_dofs: &[f64],
    dx_world: &mut [[f64; 3]],
) {
    for (v, slot) in dx_world.iter_mut().enumerate() {
        if let Some(base) = vert_to_dof[v] {
            *slot = [step_dofs[base], step_dofs[base + 1], step_dofs[base + 2]];
        } else if let Some(targets) = params.pinned_targets {
            *slot = vsub(targets[v], x_free[v]);
        } else {
            *slot = [0.0_f64; 3];
        }
    }
}

fn max_pinned_residual(params: &IpcAlStepParams<'_>, x_free: &[[f64; 3]]) -> f64 {
    let Some(targets) = params.pinned_targets else {
        return 0.0_f64;
    };
    let mut worst = 0.0_f64;
    for (v, att) in params.attachments.iter().enumerate() {
        if matches!(att, VertexAttachment::Pinned { .. }) {
            let d = vsub(targets[v], x_free[v]);
            worst = worst.max(d[0].abs()).max(d[1].abs()).max(d[2].abs());
        }
    }
    worst
}

fn measure_final_gaps(
    ccd_pairs: &[ContactPair],
    positions: &[[f64; 3]],
    params: &IpcAlStepParams<'_>,
) -> Result<(f64, f64, f64), IpcAlError> {
    let mut min_ccd = f64::INFINITY;
    let mut min_geom = f64::INFINITY;
    let mut min_raw = f64::INFINITY;
    for &pair in ccd_pairs {
        let lin = evaluate_pair_gap(pair, positions, params.geoms)?;
        let ccd_so = pair_ccd_standoff(
            pair,
            params.radii,
            params.body_ids,
            params.body_dims,
            params.config.ccd_gap_mode,
        );
        let al_so = pair_standoff(
            pair,
            params.radii,
            params.body_ids,
            params.body_dims,
            params.config,
        );
        min_geom = min_geom.min(lin.dist_m);
        min_ccd = min_ccd.min(lin.dist_m - ccd_so);
        min_raw = min_raw.min(lin.dist_m - al_so);
    }
    Ok((min_ccd, min_geom, min_raw))
}

#[inline]
fn check_vert(index: usize, len: usize) -> Result<(), IpcAlError> {
    if index >= len {
        return Err(IpcAlError::IndexOutOfBounds {
            context: "vertex",
            index,
            len,
        });
    }
    Ok(())
}

#[inline]
fn check_exact_len(
    context: &'static str,
    actual: usize,
    expected: usize,
) -> Result<(), IpcAlError> {
    if actual != expected {
        return Err(IpcAlError::IndexOutOfBounds {
            context,
            index: actual,
            len: expected,
        });
    }
    Ok(())
}
