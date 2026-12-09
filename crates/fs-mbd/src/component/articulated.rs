//! Articulated multi-body tree behind the frozen Component v1 contract.
//!
//! [`ArticulatedTreeComponent`] wraps an immutable [`Arc<ArticulatedModel>`]
//! and exposes its generalized joint degrees of freedom, optional external body
//! wrenches, passive dissipation heat flow, and configuration/velocity signals
//! as a pure, deterministic, `Send + Sync` [`Component`] with exact linearized
//! [`PortTangent`] sensitivities backed by [`TreeSparseFactor::solve_into`].
//!
//! ## Step integration
//!
//! Each proposed step of length `dt_s` advances `(qpos, qvel)` across
//! `substeps >= 1` uniform substeps using 4th-order Runge-Kutta-Munthe-Kaas
//! (RKMK4) on `R^n x SO(3)^k x SE(3)^m`, with exact right-trivialized
//! `dexpinv` updates for [`JointKind::Ball`] and [`JointKind::Free`] rotations.
//! Stage accelerations solve `M(q) a = tau_port + tau_passive + tau_limit -
//! bias(q, v, w_ext)` via composite rigid-body inertia ([`crba_into`]),
//! tree-sparse reverse `L^T D L` factorization ([`TreeSparseFactor`]), and
//! zero-acceleration RNEA bias ([`inverse_dynamics_into`]) using transient
//! buffers owned by [`ArticulatedTreeState`] so warm `propose` calls perform
//! zero heap allocations.
//!
//! ## Port layout
//!
//! 1. Generalized joint power ports (`PortRole::EffortIn`, in link topological
//!    order for every non-fixed link):
//!    - `Revolute` / `Helical`: scalar `joint_<link>`
//!      (`RotationalTorqueAngularVelocity`).
//!    - `Prismatic`: scalar `joint_<link>` (`MechanicalForceVelocity`).
//!    - `Ball`: width-3 `joint_<link>` (`RotationalTorqueAngularVelocity`).
//!    - `Free`: width-3 `joint_<link>_force` (`MechanicalForceVelocity`)
//!      followed by width-3 `joint_<link>_torque`
//!      (`RotationalTorqueAngularVelocity`).
//!    Each port returns the exact RK4 Simpson quadrature mean velocity over the
//!    step so held effort work matches `tau . (q1 - q0)` for scalar joints.
//! 2. Optional body-wrench power ports (when `include_body_wrench_ports` is
//!    `true`, per link in topological order):
//!    - `body_torque_<link>` (`RotationalTorqueAngularVelocity`, width 3,
//!      body-frame torque about link origin, paired with mean body angular
//!      velocity).
//!    - `body_force_<link>` (`MechanicalForceVelocity`, width 3, body-frame
//!      force at link origin, paired with mean body linear velocity).
//! 3. `heat`: scalar [`Carrier::Heat`] port (`PortRole::EffortIn`), accepting
//!    sink temperature `T_K > 0` [K] and returning `-dissipated_j / dt_s` [W].
//! 4. Signal observation ports (when `nq > 0` / `nv > 0`):
//!    - `qpos` (`SignalOut`, width `nq`): end-of-step generalized coordinates.
//!    - `qvel` (`SignalOut`, width `nv`): end-of-step generalized velocities.

#![forbid(unsafe_code)]

use core::fmt;
use core::num::NonZeroUsize;
use std::sync::Arc;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_ga::{Mat3, Quat, Se3, So3, So3Tangent, Twist, Vec3, Wrench};
use fs_math::dd::Dd;
use fs_math::det;
use fs_ports::component::{
    Class, Component, ContractViolation, EndOfStep, PortRole, PortSpec, PortTangent, Proposal,
    Receipt,
};
use fs_ports::{CoupleError, PortKind, StableId};

use crate::articulated::discrete_metric::{
    ArticulatedIntegrator, CompliantConstraintRow, DEFAULT_MAX_DUAL_MATRIX_BYTES,
    DiscreteMetricError, DiscreteMetricInputs, DiscreteMetricWorkspace, MAX_IMPEDANCE,
    step_discrete_metric_into,
};
use crate::articulated::joint_dynamics::{JointLimitPolicy, odd_poly_damping_coeff};
use crate::articulated::tree_sparse::{
    TreeBoundary, TreeSparseFactor, TreeSparseMatrix, TreeSparsityPattern, crba_into,
};
use crate::articulated::{
    ArticulatedError, ArticulatedModel, ArticulatedWorkspace, BaseState, JointKind, JointLimits,
    JointModel, Link, SpatialInertia, forward_kinematics_into, integrate_pos_into,
    inverse_dynamics_into,
};

const IDENTITY_TAG: u64 = 0x4653_4D42_4441_5431;
const DEFAULT_FRICTION_SMOOTHING_V: f64 = 1.0e-4;
const SMALL_ANGLE_RAD: f64 = 1.0e-3;
const QUAT_UNIT_TOL: f64 = 1.0e-9;
const ENERGY_TOL_ULPS: f64 = 128.0;
const RK4_WEIGHTS: [f64; 4] = [1.0 / 6.0, 2.0 / 6.0, 2.0 / 6.0, 1.0 / 6.0];
const HEADER_WORDS: usize = 4;

/// Failure returned when constructing or stepping [`ArticulatedTreeComponent`].
#[derive(Debug, Clone, PartialEq)]
pub enum ArticulatedTreeError {
    /// Underlying articulated dynamics or model validation failed.
    Articulated(ArticulatedError),
    /// Geometric algebra conversion or exponential/logarithm failed.
    Geometry(String),
    /// Port identifier construction failed.
    Identifier(CoupleError),
    /// Port specification violated the Component contract.
    Port(ContractViolation),
    /// Invalid configuration value supplied to [`ArticulatedTreeComponent::new`].
    InvalidConfig {
        /// Name of the offending configuration field.
        field: &'static str,
        /// Human-readable reason.
        detail: &'static str,
    },
    /// Invalid step duration (`dt_s` must be finite and strictly positive).
    InvalidStepDuration {
        /// Rejected step duration [s].
        dt_s: f64,
    },
    /// Input or output slice length did not match the declared port layout.
    SliceLength {
        /// Which vector had the wrong length.
        vector: &'static str,
        /// Required length.
        expected: usize,
        /// Observed length.
        actual: usize,
    },
    /// State vector length did not match the model or auxiliary dimensions.
    StateLength {
        /// State field name.
        field: &'static str,
        /// Required length.
        expected: usize,
        /// Observed length.
        actual: usize,
    },
    /// A non-finite scalar was provided or produced.
    NonFinite {
        /// Location identifier.
        field: &'static str,
    },
    /// Thermal sink temperature on the `heat` port must be finite and positive.
    InvalidHeatTemperature {
        /// Rejected temperature [K].
        temperature_k: f64,
    },
    /// A joint declared a unilateral hard stop (`compliance == 0.0`), which
    /// requires a strictly positive elastic stop compliance in smooth RKMK4.
    RigidStopRequiresCompliance {
        /// Link index carrying the joint.
        link: usize,
    },
    /// A link declared nonzero internal gravity compensation without a power
    /// port to account for its injected work.
    UnsupportedGravityCompensation {
        /// Link index carrying nonzero `body_gravcomp`.
        link: usize,
        /// Declared fraction.
        fraction: f64,
    },
    /// Underlying discrete effective-metric integrator refusal.
    DiscreteMetric(DiscreteMetricError),
    /// Cancellation was requested via [`Cx::checkpoint`].
    Cancelled,
}

impl fmt::Display for ArticulatedTreeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Articulated(err) => write!(f, "articulated dynamics error: {err:?}"),
            Self::Geometry(msg) => write!(f, "articulated geometry error: {msg}"),
            Self::Identifier(err) => write!(f, "port identifier refused: {err:?}"),
            Self::Port(err) => write!(f, "port specification refused: {err}"),
            Self::InvalidConfig { field, detail } => {
                write!(f, "invalid articulated tree config `{field}`: {detail}")
            }
            Self::InvalidStepDuration { dt_s } => {
                write!(
                    f,
                    "invalid step duration dt_s = {dt_s} (must be finite > 0)"
                )
            }
            Self::SliceLength {
                vector,
                expected,
                actual,
            } => write!(
                f,
                "{vector} length {actual} does not match expected {expected}"
            ),
            Self::StateLength {
                field,
                expected,
                actual,
            } => write!(
                f,
                "state.{field} length {actual} does not match expected {expected}"
            ),
            Self::NonFinite { field } => write!(f, "non-finite value in {field}"),
            Self::InvalidHeatTemperature { temperature_k } => {
                write!(
                    f,
                    "invalid heat port temperature {temperature_k} K (must be finite > 0)"
                )
            }
            Self::RigidStopRequiresCompliance { link } => write!(
                f,
                "link {link} unilateral limit policy requires compliance > 0 for RKMK4 stepping"
            ),
            Self::UnsupportedGravityCompensation { link, fraction } => write!(
                f,
                "link {link} body_gravcomp = {fraction} with act_gravcomp is unsupported without an actuator headroom port"
            ),
            Self::DiscreteMetric(err) => write!(f, "discrete metric step error: {err}"),
            Self::Cancelled => write!(f, "articulated tree evaluation cancelled"),
        }
    }
}

impl std::error::Error for ArticulatedTreeError {}

impl From<ArticulatedError> for ArticulatedTreeError {
    fn from(err: ArticulatedError) -> Self {
        Self::Articulated(err)
    }
}

impl From<DiscreteMetricError> for ArticulatedTreeError {
    fn from(err: DiscreteMetricError) -> Self {
        Self::DiscreteMetric(err)
    }
}

/// Default box-QP KKT force tolerance for [`ArticulatedTreeIntegrator::DiscreteMetric`].
pub const DEFAULT_DISCRETE_METRIC_TOLERANCE: f64 = 1.0e-7;
/// Default maximum dual constraint rows for [`ArticulatedTreeIntegrator::DiscreteMetric`].
pub const DEFAULT_DISCRETE_METRIC_MAX_ROWS: usize = 1024;
const RIGID_CONSTRAINT_RESISTANCE: f64 = 1.0e-6;

/// Integration lane used by [`ArticulatedTreeComponent`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ArticulatedTreeIntegrator {
    /// Smooth 4-stage Runge-Kutta-Munthe-Kaas on `R^n x SO(3)^k x SE(3)^m`
    /// with exact linearized [`PortTangent`] sensitivities (default).
    #[default]
    Rkmk4,
    /// Implicit velocity-level discrete effective metric (`step_discrete_metric_into`),
    /// supporting rigid zero-compliance unilateral stops (`compliance == 0.0`),
    /// exact Coulomb box-QP `frictionloss`, passive `body_gravcomp`, and
    /// retry-pure active-set `warmstart` persistence.
    DiscreteMetric {
        /// Forwarded to `DiscreteMetricInputs::refsafe_enabled` (MuJoCo `refsafe`
        /// unilateral anti-rebound clamping; note that `ArticulatedTreeComponent`
        /// unilateral stops use implicit force-level compliance with `stiffness = 0`,
        /// `timeconst = 0`, which is already unconditionally L-stable).
        refsafe: bool,
        /// Box-QP KKT force residual tolerance (`> 0`).
        tolerance: f64,
        /// Maximum simultaneous dual constraint rows (subject to `256 MiB` dual budget).
        max_constraint_rows: usize,
    },
}

/// Immutable configuration for [`ArticulatedTreeComponent`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArticulatedTreeConfig {
    /// Prescribed base pose, twist, and non-gravity acceleration.
    pub base: BaseState,
    /// Uniform world-frame gravitational acceleration [m/s^2].
    pub gravity_world: Vec3,
    /// Number of equal integration substeps per [`Component::propose`] call (`>= 1`).
    pub substeps: usize,
    /// Whether to expose per-link body-frame external wrench power ports.
    pub include_body_wrench_ports: bool,
    /// Number of tracked equality-constraint active toggles in state.
    pub eq_count: usize,
    /// Number of tracked warm-start scalars in state.
    pub warmstart_len: usize,
    /// Smooth regularization speed scale `v_eps > 0` for bearing `frictionloss` under `Rkmk4`.
    pub friction_smoothing_v: f64,
    /// Optional explicit upper bound on sparse lower-triangle mass entries.
    pub max_tree_entries: Option<usize>,
    /// Integration lane (`Rkmk4` default, or `DiscreteMetric`).
    pub integrator: ArticulatedTreeIntegrator,
}

impl Default for ArticulatedTreeConfig {
    fn default() -> Self {
        Self {
            base: BaseState::stationary(Se3::identity()),
            gravity_world: Vec3::new(0.0, 0.0, 0.0),
            substeps: 1,
            include_body_wrench_ports: false,
            eq_count: 0,
            warmstart_len: 0,
            friction_smoothing_v: DEFAULT_FRICTION_SMOOTHING_V,
            max_tree_entries: None,
            integrator: ArticulatedTreeIntegrator::Rkmk4,
        }
    }
}

impl ArticulatedTreeConfig {
    /// Set prescribed base kinematics.
    #[must_use]
    pub const fn with_base(mut self, base: BaseState) -> Self {
        self.base = base;
        self
    }

    /// Set uniform world gravitational acceleration [m/s^2].
    #[must_use]
    pub const fn with_gravity(mut self, gravity_world: Vec3) -> Self {
        self.gravity_world = gravity_world;
        self
    }

    /// Set uniform RKMK4 substep count (`>= 1`).
    #[must_use]
    pub const fn with_substeps(mut self, substeps: usize) -> Self {
        self.substeps = substeps;
        self
    }

    /// Enable or disable per-link external body-wrench power ports.
    #[must_use]
    pub const fn with_body_wrench_ports(mut self, enabled: bool) -> Self {
        self.include_body_wrench_ports = enabled;
        self
    }

    /// Set auxiliary equality-active and warm-start state vector lengths.
    #[must_use]
    pub const fn with_aux_counts(mut self, eq_count: usize, warmstart_len: usize) -> Self {
        self.eq_count = eq_count;
        self.warmstart_len = warmstart_len;
        self
    }

    /// Set smooth regularization velocity scale `v_eps > 0` for bearing friction.
    #[must_use]
    pub const fn with_friction_smoothing_v(mut self, v_eps: f64) -> Self {
        self.friction_smoothing_v = v_eps;
        self
    }

    /// Override the maximum entry count admitted for `TreeSparsityPattern`.
    #[must_use]
    pub const fn with_max_tree_entries(mut self, max_entries: usize) -> Self {
        self.max_tree_entries = Some(max_entries);
        self
    }

    /// Select the integration lane (`Rkmk4` or `DiscreteMetric`).
    #[must_use]
    pub const fn with_integrator(mut self, integrator: ArticulatedTreeIntegrator) -> Self {
        self.integrator = integrator;
        self
    }

    /// Opt into [`ArticulatedTreeIntegrator::DiscreteMetric`] with default
    /// `refsafe = true`, `tolerance = 1e-7`, and `max_constraint_rows = 1024`.
    #[must_use]
    pub const fn with_discrete_metric(self) -> Self {
        self.with_integrator(ArticulatedTreeIntegrator::DiscreteMetric {
            refsafe: true,
            tolerance: DEFAULT_DISCRETE_METRIC_TOLERANCE,
            max_constraint_rows: DEFAULT_DISCRETE_METRIC_MAX_ROWS,
        })
    }
}

#[derive(Clone, Copy)]
struct DmRowMeta {
    reference_accel: f64,
    resistance: f64,
    is_unilateral: bool,
    force_lower: f64,
    force_upper: f64,
    friction_dof: Option<usize>,
}

struct TreeScratch {
    workspace: ArticulatedWorkspace,
    mass: Option<TreeSparseMatrix>,
    factor: Option<TreeSparseFactor>,
    metric_ws: Option<DiscreteMetricWorkspace>,
    dm_max_rows: usize,
    zero_acc: Vec<f64>,
    q_sub: Vec<f64>,
    v_sub: Vec<f64>,
    u_stage: Vec<f64>,
    u_end: Vec<f64>,
    k_u1: Vec<f64>,
    k_u2: Vec<f64>,
    k_u3: Vec<f64>,
    k_u4: Vec<f64>,
    q_stage: Vec<f64>,
    v_stage: Vec<f64>,
    k_v1: Vec<f64>,
    k_v2: Vec<f64>,
    k_v3: Vec<f64>,
    k_v4: Vec<f64>,
    tau_port: Vec<f64>,
    rhs: Vec<f64>,
    ext_wrenches: Vec<Wrench>,
    ext_wrenches_eff: Vec<Wrench>,
    v_avg_accum: Vec<f64>,
    twist_ang_accum: Vec<Vec3>,
    twist_lin_accum: Vec<Vec3>,
    dm_p_stiff: Vec<f64>,
    dm_p_damp: Vec<f64>,
    dm_p_disp: Vec<f64>,
    dm_zeros: Vec<f64>,
    dm_bias: Vec<f64>,
    dm_row_dofs: Vec<[usize; 3]>,
    dm_row_jacs: Vec<[f64; 3]>,
    dm_row_lens: Vec<usize>,
    dm_row_meta: Vec<DmRowMeta>,
}

impl TreeScratch {
    fn try_new(
        model: &ArticulatedModel,
        sparsity: Option<&Arc<TreeSparsityPattern>>,
        integrator: ArticulatedTreeIntegrator,
    ) -> Result<Self, ArticulatedTreeError> {
        let nq = model.qpos_count();
        let nv = model.dof_count();
        let nlink = model.link_count();
        let zero_v = Vec3::new(0.0, 0.0, 0.0);
        let (metric_ws, dm_max_rows, dm_nv, dm_cap) = match integrator {
            ArticulatedTreeIntegrator::Rkmk4 => (None, 0, 0, 0),
            ArticulatedTreeIntegrator::DiscreteMetric {
                max_constraint_rows,
                ..
            } => {
                // `ArticulatedTreeComponent` emits at most `nv` frictionloss rows
                // plus `2 * nlink` joint-limit rows, so starting at `dm_cap` keeps
                // warm steps strictly zero-allocation without pre-allocating a
                // 16 MiB 1024x1024 dual matrix for small models.
                let cap = max_constraint_rows.min(nv.saturating_add(2 * nlink).max(16));
                let ws = DiscreteMetricWorkspace::new(model, cap)?;
                (Some(ws), max_constraint_rows, nv, cap)
            }
        };
        Ok(Self {
            workspace: ArticulatedWorkspace::new(model),
            mass: sparsity.map(TreeSparseMatrix::new),
            factor: sparsity.map(TreeSparseFactor::new),
            metric_ws,
            dm_max_rows,
            zero_acc: vec![0.0; nv],
            q_sub: vec![0.0; nq],
            v_sub: vec![0.0; nv],
            u_stage: vec![0.0; nv],
            u_end: vec![0.0; nv],
            k_u1: vec![0.0; nv],
            k_u2: vec![0.0; nv],
            k_u3: vec![0.0; nv],
            k_u4: vec![0.0; nv],
            q_stage: vec![0.0; nq],
            v_stage: vec![0.0; nv],
            k_v1: vec![0.0; nv],
            k_v2: vec![0.0; nv],
            k_v3: vec![0.0; nv],
            k_v4: vec![0.0; nv],
            tau_port: vec![0.0; nv],
            rhs: vec![0.0; nv],
            ext_wrenches: vec![Wrench::default(); nlink],
            ext_wrenches_eff: vec![Wrench::default(); nlink],
            v_avg_accum: vec![0.0; nv],
            twist_ang_accum: vec![zero_v; nlink],
            twist_lin_accum: vec![zero_v; nlink],
            dm_p_stiff: vec![0.0; dm_nv],
            dm_p_damp: vec![0.0; dm_nv],
            dm_p_disp: vec![0.0; dm_nv],
            dm_zeros: vec![0.0; dm_nv],
            dm_bias: vec![0.0; dm_nv],
            dm_row_dofs: Vec::with_capacity(dm_cap),
            dm_row_jacs: Vec::with_capacity(dm_cap),
            dm_row_lens: Vec::with_capacity(dm_cap),
            dm_row_meta: Vec::with_capacity(dm_cap),
        })
    }

    fn matches(
        &self,
        model: &ArticulatedModel,
        sparsity: Option<&Arc<TreeSparsityPattern>>,
        integrator: ArticulatedTreeIntegrator,
    ) -> bool {
        let (want_dm, want_rows) = match integrator {
            ArticulatedTreeIntegrator::Rkmk4 => (false, 0),
            ArticulatedTreeIntegrator::DiscreteMetric {
                max_constraint_rows,
                ..
            } => (true, max_constraint_rows),
        };
        self.q_sub.len() == model.qpos_count()
            && self.v_sub.len() == model.dof_count()
            && self.ext_wrenches.len() == model.link_count()
            && self.mass.is_some() == sparsity.is_some()
            && self.factor.is_some() == sparsity.is_some()
            && self.metric_ws.is_some() == want_dm
            && self.dm_max_rows == want_rows
    }
}

/// Accepted or candidate state of [`ArticulatedTreeComponent`].
///
/// Transient solver scratch (including [`ArticulatedWorkspace`], sparse inertia
/// buffers, and RKMK4 stage arrays) lives inside `state` so `&self` on
/// [`ArticulatedTreeComponent`] stays immutable and `Send + Sync`, while warm
/// [`Component::propose`] calls reuse existing heap capacities with zero
/// allocations.
///
/// The transient scratch is explicitly excluded from [`PartialEq`] and from
/// `STATE_CHARTER` binary serialization.
pub struct ArticulatedTreeState {
    /// Generalized position coordinates (`nq`).
    pub qpos: Vec<f64>,
    /// Generalized velocity coordinates (`nv`).
    pub qvel: Vec<f64>,
    /// Active toggles for equality constraints (`eq_count`).
    pub eq_active: Vec<bool>,
    /// Warm-start multiplier values (`warmstart_len`).
    pub warmstart: Vec<f64>,
    /// Transient solver scratch excluded from equality and snapshots.
    scratch: Option<TreeScratch>,
}

impl ArticulatedTreeState {
    /// Build a state with empty auxiliary vectors and unprepared scratch.
    #[must_use]
    pub fn new(qpos: Vec<f64>, qvel: Vec<f64>) -> Self {
        Self {
            qpos,
            qvel,
            eq_active: Vec::new(),
            warmstart: Vec::new(),
            scratch: None,
        }
    }

    /// Build a state with explicit `eq_active` and `warmstart` vectors.
    #[must_use]
    pub fn with_aux(
        qpos: Vec<f64>,
        qvel: Vec<f64>,
        eq_active: Vec<bool>,
        warmstart: Vec<f64>,
    ) -> Self {
        Self {
            qpos,
            qvel,
            eq_active,
            warmstart,
            scratch: None,
        }
    }

    /// Neutral zero-velocity state for `model` with empty auxiliary vectors.
    #[must_use]
    pub fn neutral(model: &ArticulatedModel) -> Self {
        Self::new(model.neutral_qpos(), vec![0.0; model.dof_count()])
    }

    /// Pre-allocate transient workspace scratch for `component` so even the
    /// first `propose` call avoids heap allocation.
    pub fn prepare_for(&mut self, component: &ArticulatedTreeComponent) {
        if let Ok(scratch) = TreeScratch::try_new(
            &component.model,
            component.sparsity.as_ref(),
            component.config.integrator,
        ) {
            self.scratch = Some(scratch);
        }
    }

    /// Whether transient solver scratch is currently allocated.
    #[must_use]
    pub fn has_prepared_scratch(&self) -> bool {
        self.scratch.is_some()
    }

    fn ensure_scratch(
        &mut self,
        model: &ArticulatedModel,
        sparsity: Option<&Arc<TreeSparsityPattern>>,
        integrator: ArticulatedTreeIntegrator,
    ) -> Result<&mut TreeScratch, ArticulatedTreeError> {
        let needs_rebuild = self
            .scratch
            .as_ref()
            .is_none_or(|s| !s.matches(model, sparsity, integrator));
        if needs_rebuild {
            self.scratch = Some(TreeScratch::try_new(model, sparsity, integrator)?);
        }
        Ok(self.scratch.as_mut().expect("scratch initialized above"))
    }
}

impl PartialEq for ArticulatedTreeState {
    fn eq(&self, other: &Self) -> bool {
        self.qpos == other.qpos
            && self.qvel == other.qvel
            && self.eq_active == other.eq_active
            && self.warmstart == other.warmstart
    }
}

impl Clone for ArticulatedTreeState {
    fn clone(&self) -> Self {
        Self {
            qpos: self.qpos.clone(),
            qvel: self.qvel.clone(),
            eq_active: self.eq_active.clone(),
            warmstart: self.warmstart.clone(),
            scratch: None,
        }
    }

    fn clone_from(&mut self, source: &Self) {
        copy_slice_in_place(&mut self.qpos, &source.qpos);
        copy_slice_in_place(&mut self.qvel, &source.qvel);
        copy_slice_in_place(&mut self.eq_active, &source.eq_active);
        copy_slice_in_place(&mut self.warmstart, &source.warmstart);
        // Preserve `self.scratch` capacity across accepted-state commits.
    }
}

impl fmt::Debug for ArticulatedTreeState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArticulatedTreeState")
            .field("qpos", &self.qpos)
            .field("qvel", &self.qvel)
            .field("eq_active", &self.eq_active)
            .field("warmstart", &self.warmstart)
            .field("scratch_prepared", &self.scratch.is_some())
            .finish()
    }
}

#[derive(Debug, Clone, Copy)]
struct JointPortDesc {
    link: usize,
    port_index: usize,
    dof_start: usize,
    width: usize,
    in_start: usize,
    out_start: usize,
}

#[derive(Debug, Clone, Copy)]
struct BodyWrenchPortDesc {
    link: usize,
    torque_port_index: usize,
    torque_in: usize,
    torque_out: usize,
    force_port_index: usize,
    force_in: usize,
    force_out: usize,
}

/// Pre-allocated per-component FK workspace behind a `Mutex` so
/// [`Component::stored_energy_j`] performs zero heap allocations on warm steps
/// while keeping [`ArticulatedTreeComponent`] `Send + Sync + Clone`.
struct EnergyWorkspace {
    model: Arc<ArticulatedModel>,
    slot: std::sync::Mutex<ArticulatedWorkspace>,
}

impl EnergyWorkspace {
    fn new(model: &Arc<ArticulatedModel>) -> Self {
        Self {
            model: Arc::clone(model),
            slot: std::sync::Mutex::new(ArticulatedWorkspace::new(model)),
        }
    }
}

impl Clone for EnergyWorkspace {
    fn clone(&self) -> Self {
        Self::new(&self.model)
    }
}

impl fmt::Debug for EnergyWorkspace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EnergyWorkspace").finish_non_exhaustive()
    }
}

/// Pure, immutable, `Send + Sync` Component v1 owner for an articulated tree.
#[derive(Debug, Clone)]
pub struct ArticulatedTreeComponent {
    model: Arc<ArticulatedModel>,
    energy_ws: EnergyWorkspace,
    sparsity: Option<Arc<TreeSparsityPattern>>,
    config: ArticulatedTreeConfig,
    ports: Vec<PortSpec>,
    joint_ports: Vec<JointPortDesc>,
    body_wrench_ports: Vec<BodyWrenchPortDesc>,
    heat_port_index: usize,
    heat_in: usize,
    heat_out: usize,
    qpos_port_index: Option<usize>,
    qpos_out: usize,
    qvel_port_index: Option<usize>,
    qvel_out: usize,
    total_in: usize,
    total_out: usize,
    total_mass_kg: f64,
    mech_input_mask: u64,
    has_passive_gravcomp: bool,
}

impl ArticulatedTreeComponent {
    /// Construct a validated [`ArticulatedTreeComponent`] from an immutable
    /// articulated tree model and configuration.
    ///
    /// # Errors
    /// Returns [`ArticulatedTreeError`] if configuration fields are invalid,
    /// a link declares unsupported `body_gravcomp`, a unilateral joint limit
    /// has zero compliance, sparsity construction exceeds `max_tree_entries`,
    /// or port specifications fail validation.
    pub fn new(
        model: Arc<ArticulatedModel>,
        config: ArticulatedTreeConfig,
    ) -> Result<Self, ArticulatedTreeError> {
        if config.substeps == 0 {
            return Err(ArticulatedTreeError::InvalidConfig {
                field: "substeps",
                detail: "must be >= 1",
            });
        }
        if !config.friction_smoothing_v.is_finite() || config.friction_smoothing_v <= 0.0 {
            return Err(ArticulatedTreeError::InvalidConfig {
                field: "friction_smoothing_v",
                detail: "must be finite and > 0",
            });
        }
        check_vec3_finite(config.gravity_world, "config.gravity_world")?;
        check_twist_finite(config.base.twist_body, "config.base.twist_body")?;
        check_twist_finite(
            config.base.acceleration_body,
            "config.base.acceleration_body",
        )?;
        check_vec3_finite(
            config.base.world_from_base.translation(),
            "config.base.world_from_base.translation",
        )?;

        if let ArticulatedTreeIntegrator::DiscreteMetric {
            tolerance,
            max_constraint_rows,
            ..
        } = config.integrator
        {
            if !tolerance.is_finite() || tolerance <= 0.0 {
                return Err(ArticulatedTreeError::InvalidConfig {
                    field: "integrator.tolerance",
                    detail: "must be finite and > 0",
                });
            }
            let dual_bytes = max_constraint_rows
                .checked_mul(max_constraint_rows)
                .and_then(|n| n.checked_mul(16));
            if dual_bytes.is_none_or(|b| b > DEFAULT_MAX_DUAL_MATRIX_BYTES) {
                return Err(ArticulatedTreeError::InvalidConfig {
                    field: "integrator.max_constraint_rows",
                    detail: "dual scratch exceeds 256 MiB budget",
                });
            }
        }

        let any_act_gravcomp = model.links().iter().any(|l| l.joint().act_gravcomp());
        let mut has_passive_gravcomp = false;
        let mut mass_dd = Dd::ZERO;
        for (idx, link) in model.links().iter().enumerate() {
            let gc = link.body_gravcomp();
            if gc != 0.0 {
                if !gc.is_finite() || any_act_gravcomp {
                    return Err(ArticulatedTreeError::UnsupportedGravityCompensation {
                        link: idx,
                        fraction: gc,
                    });
                }
                has_passive_gravcomp = true;
            }
            if matches!(config.integrator, ArticulatedTreeIntegrator::Rkmk4)
                && let JointLimitPolicy::UnilateralConstraint { compliance, .. } =
                    link.joint().dynamics().limit_policy()
                && compliance <= 0.0
            {
                return Err(ArticulatedTreeError::RigidStopRequiresCompliance { link: idx });
            }
            mass_dd = mass_dd + Dd::from_f64(link.inertia().mass());
        }
        let total_mass_kg = mass_dd.to_f64();
        if !total_mass_kg.is_finite() || total_mass_kg < 0.0 {
            return Err(ArticulatedTreeError::NonFinite {
                field: "total_mass_kg",
            });
        }

        let nv = model.dof_count();
        let nq = model.qpos_count();
        let sparsity = if nv > 0 {
            let default_max = nv.saturating_mul(nv.saturating_add(1)) / 2;
            let max_entries = config.max_tree_entries.unwrap_or(default_max);
            Some(model.tree_sparsity(TreeBoundary::Prescribed, max_entries)?)
        } else {
            None
        };

        let mut ports = Vec::new();
        let mut joint_ports = Vec::new();
        let mut body_wrench_ports = Vec::new();
        let mut in_cursor = 0usize;
        let mut out_cursor = 0usize;
        let mut mech_mask = 0u64;

        let one = NonZeroUsize::MIN;
        let three = NonZeroUsize::MIN.saturating_add(2);

        for (link_idx, link) in model.links().iter().enumerate() {
            let Some(dof_start) = model.dof_index(link_idx) else {
                continue;
            };
            match link.joint().kind() {
                JointKind::Fixed => {}
                JointKind::Revolute | JointKind::Helical => {
                    let port_index = ports.len();
                    let id = StableId::new(format!("joint_{link_idx}"))
                        .map_err(ArticulatedTreeError::Identifier)?;
                    let spec = PortSpec::power(
                        id,
                        PortKind::RotationalTorqueAngularVelocity,
                        PortRole::EffortIn,
                        one,
                    )
                    .map_err(ArticulatedTreeError::Port)?;
                    ports.push(spec);
                    if port_index < 64 {
                        mech_mask |= 1u64 << port_index;
                    }
                    joint_ports.push(JointPortDesc {
                        link: link_idx,
                        port_index,
                        dof_start,
                        width: 1,
                        in_start: in_cursor,
                        out_start: out_cursor,
                    });
                    in_cursor += 1;
                    out_cursor += 1;
                }
                JointKind::Prismatic => {
                    let port_index = ports.len();
                    let id = StableId::new(format!("joint_{link_idx}"))
                        .map_err(ArticulatedTreeError::Identifier)?;
                    let spec = PortSpec::power(
                        id,
                        PortKind::MechanicalForceVelocity,
                        PortRole::EffortIn,
                        one,
                    )
                    .map_err(ArticulatedTreeError::Port)?;
                    ports.push(spec);
                    if port_index < 64 {
                        mech_mask |= 1u64 << port_index;
                    }
                    joint_ports.push(JointPortDesc {
                        link: link_idx,
                        port_index,
                        dof_start,
                        width: 1,
                        in_start: in_cursor,
                        out_start: out_cursor,
                    });
                    in_cursor += 1;
                    out_cursor += 1;
                }
                JointKind::Ball => {
                    let port_index = ports.len();
                    let id = StableId::new(format!("joint_{link_idx}"))
                        .map_err(ArticulatedTreeError::Identifier)?;
                    let spec = PortSpec::power(
                        id,
                        PortKind::RotationalTorqueAngularVelocity,
                        PortRole::EffortIn,
                        three,
                    )
                    .map_err(ArticulatedTreeError::Port)?;
                    ports.push(spec);
                    if port_index < 64 {
                        mech_mask |= 1u64 << port_index;
                    }
                    joint_ports.push(JointPortDesc {
                        link: link_idx,
                        port_index,
                        dof_start,
                        width: 3,
                        in_start: in_cursor,
                        out_start: out_cursor,
                    });
                    in_cursor += 3;
                    out_cursor += 3;
                }
                JointKind::Free => {
                    let fp_index = ports.len();
                    let fid = StableId::new(format!("joint_{link_idx}_force"))
                        .map_err(ArticulatedTreeError::Identifier)?;
                    let fspec = PortSpec::power(
                        fid,
                        PortKind::MechanicalForceVelocity,
                        PortRole::EffortIn,
                        three,
                    )
                    .map_err(ArticulatedTreeError::Port)?;
                    ports.push(fspec);
                    if fp_index < 64 {
                        mech_mask |= 1u64 << fp_index;
                    }
                    joint_ports.push(JointPortDesc {
                        link: link_idx,
                        port_index: fp_index,
                        dof_start,
                        width: 3,
                        in_start: in_cursor,
                        out_start: out_cursor,
                    });
                    in_cursor += 3;
                    out_cursor += 3;

                    let tp_index = ports.len();
                    let tid = StableId::new(format!("joint_{link_idx}_torque"))
                        .map_err(ArticulatedTreeError::Identifier)?;
                    let tspec = PortSpec::power(
                        tid,
                        PortKind::RotationalTorqueAngularVelocity,
                        PortRole::EffortIn,
                        three,
                    )
                    .map_err(ArticulatedTreeError::Port)?;
                    ports.push(tspec);
                    if tp_index < 64 {
                        mech_mask |= 1u64 << tp_index;
                    }
                    joint_ports.push(JointPortDesc {
                        link: link_idx,
                        port_index: tp_index,
                        dof_start: dof_start + 3,
                        width: 3,
                        in_start: in_cursor,
                        out_start: out_cursor,
                    });
                    in_cursor += 3;
                    out_cursor += 3;
                }
            }
        }

        if config.include_body_wrench_ports {
            for link_idx in 0..model.link_count() {
                let torque_port_index = ports.len();
                let tid = StableId::new(format!("body_torque_{link_idx}"))
                    .map_err(ArticulatedTreeError::Identifier)?;
                ports.push(
                    PortSpec::power(
                        tid,
                        PortKind::RotationalTorqueAngularVelocity,
                        PortRole::EffortIn,
                        three,
                    )
                    .map_err(ArticulatedTreeError::Port)?,
                );
                if torque_port_index < 64 {
                    mech_mask |= 1u64 << torque_port_index;
                }
                let torque_in = in_cursor;
                let torque_out = out_cursor;
                in_cursor += 3;
                out_cursor += 3;

                let force_port_index = ports.len();
                let fid = StableId::new(format!("body_force_{link_idx}"))
                    .map_err(ArticulatedTreeError::Identifier)?;
                ports.push(
                    PortSpec::power(
                        fid,
                        PortKind::MechanicalForceVelocity,
                        PortRole::EffortIn,
                        three,
                    )
                    .map_err(ArticulatedTreeError::Port)?,
                );
                if force_port_index < 64 {
                    mech_mask |= 1u64 << force_port_index;
                }
                let force_in = in_cursor;
                let force_out = out_cursor;
                in_cursor += 3;
                out_cursor += 3;

                body_wrench_ports.push(BodyWrenchPortDesc {
                    link: link_idx,
                    torque_port_index,
                    torque_in,
                    torque_out,
                    force_port_index,
                    force_in,
                    force_out,
                });
            }
        }

        let heat_port_index = ports.len();
        let heat_id = StableId::new("heat").map_err(ArticulatedTreeError::Identifier)?;
        ports
            .push(PortSpec::heat(heat_id, PortRole::EffortIn).map_err(ArticulatedTreeError::Port)?);
        let heat_in = in_cursor;
        let heat_out = out_cursor;
        in_cursor += 1;
        out_cursor += 1;

        let (qpos_port_index, qpos_out) = if let Some(w) = NonZeroUsize::new(nq) {
            let idx = ports.len();
            let id = StableId::new("qpos").map_err(ArticulatedTreeError::Identifier)?;
            ports.push(PortSpec::signal_out(id, w));
            let start = out_cursor;
            out_cursor += nq;
            (Some(idx), start)
        } else {
            (None, out_cursor)
        };

        let (qvel_port_index, qvel_out) = if let Some(w) = NonZeroUsize::new(nv) {
            let idx = ports.len();
            let id = StableId::new("qvel").map_err(ArticulatedTreeError::Identifier)?;
            ports.push(PortSpec::signal_out(id, w));
            let start = out_cursor;
            out_cursor += nv;
            (Some(idx), start)
        } else {
            (None, out_cursor)
        };

        let mech_input_mask = if ports.len() <= 64 {
            mech_mask
        } else {
            u64::MAX
        };

        let energy_ws = EnergyWorkspace::new(&model);
        Ok(Self {
            model,
            energy_ws,
            sparsity,
            config,
            ports,
            joint_ports,
            body_wrench_ports,
            heat_port_index,
            heat_in,
            heat_out,
            qpos_port_index,
            qpos_out,
            qvel_port_index,
            qvel_out,
            total_in: in_cursor,
            total_out: out_cursor,
            total_mass_kg,
            mech_input_mask,
            has_passive_gravcomp,
        })
    }

    /// Borrow the immutable articulated model.
    #[must_use]
    pub fn model(&self) -> &Arc<ArticulatedModel> {
        &self.model
    }

    /// Return the component's configuration.
    #[must_use]
    pub const fn config(&self) -> ArticulatedTreeConfig {
        self.config
    }

    /// Port index of the scalar `heat` dissipation port.
    #[must_use]
    pub const fn heat_port_index(&self) -> usize {
        self.heat_port_index
    }

    /// Port index of the `qpos` signal output port, if `nq > 0`.
    #[must_use]
    pub const fn qpos_port_index(&self) -> Option<usize> {
        self.qpos_port_index
    }

    /// Port index of the `qvel` signal output port, if `nv > 0`.
    #[must_use]
    pub const fn qvel_port_index(&self) -> Option<usize> {
        self.qvel_port_index
    }

    /// First joint power port index for `link`, if the link is non-fixed.
    #[must_use]
    pub fn joint_port_index(&self, link: usize) -> Option<usize> {
        self.joint_ports
            .iter()
            .find(|desc| desc.link == link)
            .map(|desc| desc.port_index)
    }

    /// Body wrench `(torque_port_index, force_port_index)` for `link`, if enabled.
    #[must_use]
    pub fn body_wrench_port_indices(&self, link: usize) -> Option<(usize, usize)> {
        self.body_wrench_ports
            .iter()
            .find(|desc| desc.link == link)
            .map(|desc| (desc.torque_port_index, desc.force_port_index))
    }

    /// Total scalar input width across all declared ports.
    #[must_use]
    pub const fn input_len(&self) -> usize {
        self.total_in
    }

    /// Total scalar output width across all declared ports.
    #[must_use]
    pub const fn output_len(&self) -> usize {
        self.total_out
    }

    /// Build a neutral, zero-velocity state with pre-allocated scratch buffers
    /// and properly sized `eq_active`/`warmstart` vectors.
    #[must_use]
    pub fn initial_state(&self) -> ArticulatedTreeState {
        let mut state = ArticulatedTreeState::with_aux(
            self.model.neutral_qpos(),
            vec![0.0; self.model.dof_count()],
            vec![false; self.config.eq_count],
            vec![0.0; self.config.warmstart_len],
        );
        state.prepare_for(self);
        state
    }

    /// Build a validated state from explicit `(qpos, qvel)` with pre-allocated
    /// scratch buffers and zeroed auxiliary arrays.
    ///
    /// # Errors
    /// Refuses mismatched dimensions, non-finite coordinates, or invalid unit
    /// quaternions / refused joint limits.
    pub fn state_from(
        &self,
        qpos: Vec<f64>,
        qvel: Vec<f64>,
    ) -> Result<ArticulatedTreeState, ArticulatedTreeError> {
        let mut state = ArticulatedTreeState::with_aux(
            qpos,
            qvel,
            vec![false; self.config.eq_count],
            vec![0.0; self.config.warmstart_len],
        );
        self.validate_state(&state)?;
        state.prepare_for(self);
        Ok(state)
    }

    fn validate_state(&self, state: &ArticulatedTreeState) -> Result<(), ArticulatedTreeError> {
        check_state_len("qpos", state.qpos.len(), self.model.qpos_count())?;
        check_state_len("qvel", state.qvel.len(), self.model.dof_count())?;
        check_state_len("eq_active", state.eq_active.len(), self.config.eq_count)?;
        check_state_len(
            "warmstart",
            state.warmstart.len(),
            self.config.warmstart_len,
        )?;
        check_slice_finite(&state.qpos, "state.qpos")?;
        check_slice_finite(&state.qvel, "state.qvel")?;
        check_slice_finite(&state.warmstart, "state.warmstart")?;
        for (link_idx, link) in self.model.links().iter().enumerate() {
            if let Some(qa) = self.model.qpos_adr(link_idx) {
                match link.joint().kind() {
                    JointKind::Ball => {
                        validate_unit_quat(&state.qpos[qa..qa + 4])?;
                    }
                    JointKind::Free => {
                        validate_unit_quat(&state.qpos[qa + 3..qa + 7])?;
                    }
                    JointKind::Fixed
                    | JointKind::Revolute
                    | JointKind::Prismatic
                    | JointKind::Helical => {}
                }
            }
        }
        Ok(())
    }

    fn unpack_inputs(
        &self,
        inputs: &[f64],
        tau_port: &mut [f64],
        ext_wrenches: &mut [Wrench],
    ) -> Result<f64, ArticulatedTreeError> {
        if inputs.len() != self.total_in {
            return Err(ArticulatedTreeError::SliceLength {
                vector: "inputs",
                expected: self.total_in,
                actual: inputs.len(),
            });
        }
        check_slice_finite(inputs, "inputs")?;
        let t_heat_k = inputs[self.heat_in];
        if !t_heat_k.is_finite() || t_heat_k <= 0.0 {
            return Err(ArticulatedTreeError::InvalidHeatTemperature {
                temperature_k: t_heat_k,
            });
        }
        tau_port.fill(0.0);
        for desc in &self.joint_ports {
            tau_port[desc.dof_start..desc.dof_start + desc.width]
                .copy_from_slice(&inputs[desc.in_start..desc.in_start + desc.width]);
        }
        self.model.validate_applied_effort(tau_port)?;
        ext_wrenches.fill(Wrench::default());
        for desc in &self.body_wrench_ports {
            let torque = Vec3::new(
                inputs[desc.torque_in],
                inputs[desc.torque_in + 1],
                inputs[desc.torque_in + 2],
            );
            let force = Vec3::new(
                inputs[desc.force_in],
                inputs[desc.force_in + 1],
                inputs[desc.force_in + 2],
            );
            ext_wrenches[desc.link] = Wrench::new(torque, force);
        }
        Ok(t_heat_k)
    }

    fn add_passive_and_limit_torques(
        &self,
        qpos: &[f64],
        qvel: &[f64],
        rhs: &mut [f64],
    ) -> Result<f64, ArticulatedTreeError> {
        let mut diss_power = Dd::ZERO;
        let v_eps = self.config.friction_smoothing_v;
        let v_eps_sq = v_eps * v_eps;
        for (link_idx, link) in self.model.links().iter().enumerate() {
            let (Some(qa), Some(va)) = (
                self.model.qpos_adr(link_idx),
                self.model.dof_index(link_idx),
            ) else {
                continue;
            };
            let joint = link.joint();
            let dyn_p = joint.dynamics();
            let k = dyn_p.stiffness();
            if k > 0.0 {
                match joint.kind() {
                    JointKind::Fixed => {}
                    JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                        rhs[va] -= k * (qpos[qa] - dyn_p.spring_ref());
                    }
                    JointKind::Ball => {
                        let d = quat_spring_diff(&qpos[qa..qa + 4], dyn_p.spring_ref_quat())?;
                        rhs[va] -= k * d.x;
                        rhs[va + 1] -= k * d.y;
                        rhs[va + 2] -= k * d.z;
                    }
                    JointKind::Free => {
                        let t_ref = dyn_p.spring_ref_translation();
                        rhs[va] -= k * (qpos[qa] - t_ref.x);
                        rhs[va + 1] -= k * (qpos[qa + 1] - t_ref.y);
                        rhs[va + 2] -= k * (qpos[qa + 2] - t_ref.z);
                        let d = quat_spring_diff(&qpos[qa + 3..qa + 7], dyn_p.spring_ref_quat())?;
                        rhs[va + 3] -= k * d.x;
                        rhs[va + 4] -= k * d.y;
                        rhs[va + 5] -= k * d.z;
                    }
                }
            }
            if let JointLimitPolicy::UnilateralConstraint {
                margin, compliance, ..
            } = dyn_p.limit_policy()
                && compliance > 0.0
            {
                let k_lim = 1.0 / compliance;
                if joint.is_scalar()
                    && let Some(lim) = joint.limits()
                {
                    let pen_lo = margin - (qpos[qa] - lim.lower());
                    if pen_lo > 0.0 {
                        rhs[va] += k_lim * pen_lo;
                    }
                    let pen_hi = margin - (lim.upper() - qpos[qa]);
                    if pen_hi > 0.0 {
                        rhs[va] -= k_lim * pen_hi;
                    }
                } else if joint.kind() == JointKind::Ball
                    && let Some(max_angle) = joint.effective_ball_cone_limit()
                {
                    let log_v = parse_so3(&qpos[qa..qa + 4])?.log().angular;
                    let angle = log_v.norm();
                    let pen = margin - (max_angle - angle);
                    if pen > 0.0 && angle > 0.0 {
                        let scale = k_lim * pen / angle;
                        rhs[va] -= scale * log_v.x;
                        rhs[va + 1] -= scale * log_v.y;
                        rhs[va + 2] -= scale * log_v.z;
                    }
                }
            }
            let d0 = dyn_p.damping();
            let d_poly = dyn_p.damping_poly();
            let fl = dyn_p.frictionloss();
            if d0 > 0.0 || d_poly[0] > 0.0 || d_poly[1] > 0.0 || fl > 0.0 {
                let dof_len = joint.dof_count();
                for offset in 0..dof_len {
                    let v = qvel[va + offset];
                    let v2 = v * v;
                    if d0 > 0.0 || d_poly[0] > 0.0 || d_poly[1] > 0.0 {
                        let c = odd_poly_damping_coeff(d0, d_poly, v);
                        rhs[va + offset] -= c * v;
                        diss_power = diss_power + Dd::from_f64(c) * Dd::from_f64(v2);
                    }
                    if fl > 0.0 && v != 0.0 {
                        let inv_r = 1.0 / det::sqrt(v2 + v_eps_sq);
                        rhs[va + offset] -= fl * v * inv_r;
                        diss_power = diss_power + Dd::from_f64(fl * v2 * inv_r);
                    }
                }
            }
        }
        let p = diss_power.to_f64();
        if !p.is_finite() || p < 0.0 {
            return Err(ArticulatedTreeError::NonFinite {
                field: "dissipation_power",
            });
        }
        Ok(p)
    }

    fn dissipation_power_grad_v(&self, qvel: &[f64], grad: &mut [f64]) {
        grad.fill(0.0);
        let v_eps = self.config.friction_smoothing_v;
        let v_eps_sq = v_eps * v_eps;
        for (link_idx, link) in self.model.links().iter().enumerate() {
            let Some(va) = self.model.dof_index(link_idx) else {
                continue;
            };
            let joint = link.joint();
            let dyn_p = joint.dynamics();
            let d0 = dyn_p.damping();
            let d_poly = dyn_p.damping_poly();
            let fl = dyn_p.frictionloss();
            if d0 == 0.0 && d_poly[0] == 0.0 && d_poly[1] == 0.0 && fl == 0.0 {
                continue;
            }
            for offset in 0..joint.dof_count() {
                let v = qvel[va + offset];
                let mut g = 0.0;
                if d0 > 0.0 || d_poly[0] > 0.0 || d_poly[1] > 0.0 {
                    // P(v) = v^2 * (d0 + d1*|v| + d2*v^2)
                    // dP/dv = v * (2*d0 + 3*d1*|v| + 4*d2*v^2)
                    let av = v.abs();
                    g += v * (2.0 * d0 + 3.0 * d_poly[0] * av + 4.0 * d_poly[1] * (av * av));
                }
                if fl > 0.0 {
                    // P_f(v) = fl * v^2 / sqrt(v^2 + e^2)
                    // dP_f/dv = fl * v * (v^2 + 2*e^2) / (v^2 + e^2)^(3/2)
                    let v2 = v * v;
                    let r2 = v2 + v_eps_sq;
                    let r = det::sqrt(r2);
                    g += fl * v * (v2 + 2.0 * v_eps_sq) / (r2 * r);
                }
                grad[va + offset] = g;
            }
        }
    }

    /// Evaluate total mechanical energy in double-double precision together
    /// with an upper sum of absolute energy terms for roundoff tolerance.
    fn stored_energy_dd(
        &self,
        qpos: &[f64],
        qvel: &[f64],
        workspace: &mut ArticulatedWorkspace,
    ) -> Result<(Dd, f64), ArticulatedTreeError> {
        let kin = forward_kinematics_into(&self.model, self.config.base, qpos, qvel, workspace)?;
        let g = self.config.gravity_world;
        let mut total = Dd::ZERO;
        let mut abs_terms = 0.0_f64;

        for (i, link) in self.model.links().iter().enumerate() {
            let inertia = link.inertia();
            let ke = inertia.kinetic_energy(kin.body_twist[i])?;
            total = total + Dd::from_f64(ke);
            abs_terms += ke.abs();

            let com_w = kin.world_from_link[i]
                .transform_point(inertia.center_of_mass())
                .map_err(|err| ArticulatedTreeError::Geometry(format!("{err:?}")))?;
            let m_eff = inertia.mass() * (1.0 - link.body_gravcomp());
            let gx = Dd::from_f64(g.x) * Dd::from_f64(com_w.x);
            let gy = Dd::from_f64(g.y) * Dd::from_f64(com_w.y);
            let gz = Dd::from_f64(g.z) * Dd::from_f64(com_w.z);
            total = total - Dd::from_f64(m_eff) * (gx + gy + gz);
            abs_terms +=
                m_eff.abs() * ((g.x * com_w.x).abs() + (g.y * com_w.y).abs() + (g.z * com_w.z).abs());

            if let Some(va) = self.model.dof_index(i) {
                let arm = link.joint().effective_armature();
                if arm > 0.0 {
                    for offset in 0..link.joint().dof_count() {
                        let v = qvel[va + offset];
                        let a_ke = Dd::from_f64(0.5 * arm) * (Dd::from_f64(v) * Dd::from_f64(v));
                        total = total + a_ke;
                        abs_terms += a_ke.to_f64().abs();
                    }
                }
            }

            let Some(qa) = self.model.qpos_adr(i) else {
                continue;
            };
            let joint = link.joint();
            let dyn_p = joint.dynamics();
            let k = dyn_p.stiffness();
            if k > 0.0 {
                let sq = match joint.kind() {
                    JointKind::Fixed => 0.0,
                    JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                        let dx = qpos[qa] - dyn_p.spring_ref();
                        dx * dx
                    }
                    JointKind::Ball => {
                        let d = quat_spring_diff(&qpos[qa..qa + 4], dyn_p.spring_ref_quat())?;
                        d.dot(d)
                    }
                    JointKind::Free => {
                        let t_ref = dyn_p.spring_ref_translation();
                        let dv = Vec3::new(
                            qpos[qa] - t_ref.x,
                            qpos[qa + 1] - t_ref.y,
                            qpos[qa + 2] - t_ref.z,
                        );
                        let d = quat_spring_diff(&qpos[qa + 3..qa + 7], dyn_p.spring_ref_quat())?;
                        dv.dot(dv) + d.dot(d)
                    }
                };
                let s_pe = Dd::from_f64(0.5 * k) * Dd::from_f64(sq);
                total = total + s_pe;
                abs_terms += s_pe.to_f64().abs();
            }

            if let JointLimitPolicy::UnilateralConstraint {
                margin, compliance, ..
            } = dyn_p.limit_policy()
                && compliance > 0.0
            {
                let inv_c = 1.0 / compliance;
                if joint.is_scalar()
                    && let Some(lim) = joint.limits()
                {
                    let pen_lo = (margin - (qpos[qa] - lim.lower())).max(0.0);
                    if pen_lo > 0.0 {
                        let p = Dd::from_f64(pen_lo);
                        let l_pe = Dd::from_f64(0.5 * inv_c) * (p * p);
                        total = total + l_pe;
                        abs_terms += l_pe.to_f64().abs();
                    }
                    let pen_hi = (margin - (lim.upper() - qpos[qa])).max(0.0);
                    if pen_hi > 0.0 {
                        let p = Dd::from_f64(pen_hi);
                        let l_pe = Dd::from_f64(0.5 * inv_c) * (p * p);
                        total = total + l_pe;
                        abs_terms += l_pe.to_f64().abs();
                    }
                } else if joint.kind() == JointKind::Ball
                    && let Some(max_angle) = joint.effective_ball_cone_limit()
                {
                    let angle = parse_so3(&qpos[qa..qa + 4])?.log().angular.norm();
                    let pen = (margin - (max_angle - angle)).max(0.0);
                    if pen > 0.0 {
                        let p = Dd::from_f64(pen);
                        let l_pe = Dd::from_f64(0.5 * inv_c) * (p * p);
                        total = total + l_pe;
                        abs_terms += l_pe.to_f64().abs();
                    }
                }
            }
        }
        if !total.to_f64().is_finite() || !abs_terms.is_finite() {
            return Err(ArticulatedTreeError::NonFinite {
                field: "stored_energy_j",
            });
        }
        Ok((total, abs_terms))
    }

    fn populate_gravcomp_wrenches(
        &self,
        qpos: &[f64],
        zero_vel: &[f64],
        ext_wrenches: &[Wrench],
        workspace: &mut ArticulatedWorkspace,
        out: &mut [Wrench],
    ) -> Result<(), ArticulatedTreeError> {
        out.copy_from_slice(ext_wrenches);
        let g = self.config.gravity_world;
        if !self.has_passive_gravcomp || g.dot(g) == 0.0 {
            return Ok(());
        }
        let kin = forward_kinematics_into(&self.model, self.config.base, qpos, zero_vel, workspace)?;
        for (i, link) in self.model.links().iter().enumerate() {
            let gc = link.body_gravcomp();
            if gc == 0.0 {
                continue;
            }
            let force_world = g.scale(-(link.inertia().mass() * gc));
            let force_body = kin.world_from_link[i]
                .rotation()
                .inverse()
                .rotate(force_world)
                .map_err(|err| ArticulatedTreeError::Geometry(format!("{err:?}")))?;
            let torque_body = link.inertia().center_of_mass().cross(force_body);
            let cur = out[i];
            out[i] = Wrench::new(cur.torque + torque_body, cur.force + force_body);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_stage_accel(
        &self,
        qpos: &[f64],
        qvel: &[f64],
        tau_port: &[f64],
        ext_wrenches: &[Wrench],
        ext_wrenches_eff: &mut [Wrench],
        zero_acc: &[f64],
        rhs: &mut [f64],
        workspace: &mut ArticulatedWorkspace,
        mass: Option<&mut TreeSparseMatrix>,
        factor: Option<&mut TreeSparseFactor>,
        qacc_out: &mut [f64],
    ) -> Result<f64, ArticulatedTreeError> {
        let nv = self.model.dof_count();
        if nv == 0 {
            let _ = forward_kinematics_into(&self.model, self.config.base, qpos, qvel, workspace)?;
            return Ok(0.0);
        }
        let ext_slice: &[Wrench] = if self.has_passive_gravcomp {
            self.populate_gravcomp_wrenches(qpos, zero_acc, ext_wrenches, workspace, ext_wrenches_eff)?;
            ext_wrenches_eff
        } else {
            ext_wrenches
        };
        let bias = inverse_dynamics_into(
            &self.model,
            self.config.base,
            qpos,
            qvel,
            zero_acc,
            self.config.gravity_world,
            ext_slice,
            workspace,
        )?;
        for d in 0..nv {
            rhs[d] = tau_port[d] - bias.generalized_force[d];
        }
        let diss_power = self.add_passive_and_limit_torques(qpos, qvel, rhs)?;
        let mass = mass.expect("mass buffer present when nv > 0");
        let factor = factor.expect("factor buffer present when nv > 0");
        crba_into(&self.model, qpos, workspace, mass)?;
        factor.factor_into(mass)?;
        factor.solve_into(rhs, qacc_out)?;
        check_slice_finite(qacc_out, "qacc")?;
        Ok(diss_power)
    }

    fn map_dexpinv_into(&self, u: &[f64], v: &[f64], k_u: &mut [f64]) {
        k_u.copy_from_slice(v);
        if !self.model.has_multi_dof_joints() {
            return;
        }
        for (link_idx, link) in self.model.links().iter().enumerate() {
            let Some(va) = self.model.dof_index(link_idx) else {
                continue;
            };
            let rot_start = match link.joint().kind() {
                JointKind::Ball => va,
                JointKind::Free => va + 3,
                JointKind::Fixed
                | JointKind::Revolute
                | JointKind::Prismatic
                | JointKind::Helical => continue,
            };
            let u_vec = Vec3::new(u[rot_start], u[rot_start + 1], u[rot_start + 2]);
            let v_vec = Vec3::new(v[rot_start], v[rot_start + 1], v[rot_start + 2]);
            let mapped = dexpinv_so3_right(u_vec, v_vec);
            k_u[rot_start] = mapped.x;
            k_u[rot_start + 1] = mapped.y;
            k_u[rot_start + 2] = mapped.z;
        }
    }

    fn rnea_minus_passive(
        &self,
        qpos: &[f64],
        qvel: &[f64],
        qacc: &[f64],
        ext_wrenches: &[Wrench],
        workspace: &mut ArticulatedWorkspace,
        out: &mut [f64],
    ) -> Result<(), ArticulatedTreeError> {
        let mut ext_eff_buf = Vec::new();
        let ext_slice: &[Wrench] = if self.has_passive_gravcomp {
            ext_eff_buf.resize(ext_wrenches.len(), Wrench::default());
            let zero_vel = vec![0.0; qvel.len()];
            self.populate_gravcomp_wrenches(qpos, &zero_vel, ext_wrenches, workspace, &mut ext_eff_buf)?;
            &ext_eff_buf
        } else {
            ext_wrenches
        };
        let id = inverse_dynamics_into(
            &self.model,
            self.config.base,
            qpos,
            qvel,
            qacc,
            self.config.gravity_world,
            ext_slice,
            workspace,
        )?;
        out.copy_from_slice(id.generalized_force);
        // `add_passive_and_limit_torques` adds `tau_passive + tau_limit` to `rhs`,
        // so we accumulate into a sign-negated buffer and subtract it from `id`.
        let mut passive = vec![0.0; out.len()];
        let _ = self.add_passive_and_limit_torques(qpos, qvel, &mut passive)?;
        for (o, p) in out.iter_mut().zip(&passive) {
            *o -= *p;
        }
        Ok(())
    }

    fn build_linearized_step(
        &self,
        old: &ArticulatedTreeState,
        dt_s: f64,
        inputs: &[f64],
        cx: &Cx<'_>,
    ) -> Result<LinearizedStep, ArticulatedTreeError> {
        cx.checkpoint()
            .map_err(|_| ArticulatedTreeError::Cancelled)?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(ArticulatedTreeError::InvalidStepDuration { dt_s });
        }
        self.validate_state(old)?;
        let nv = self.model.dof_count();
        let nq = self.model.qpos_count();
        let nlink = self.model.link_count();
        let mut tau_port = vec![0.0; nv];
        let mut ext_wrenches = vec![Wrench::default(); nlink];
        let mut ext_wrenches_eff = vec![Wrench::default(); nlink];
        let _ = self.unpack_inputs(inputs, &mut tau_port, &mut ext_wrenches)?;

        let mut ws = ArticulatedWorkspace::new(&self.model);
        let mut mass = self.sparsity.as_ref().map(TreeSparseMatrix::new);
        let zero_acc = vec![0.0; nv];
        let mut rhs = vec![0.0; nv];
        let h = dt_s / (self.config.substeps as f64);
        let cbrt_eps = f64::EPSILON.cbrt();
        let has_wrenches = !self.body_wrench_ports.is_empty();
        let zero_base = BaseState::stationary(self.config.base.world_from_base);

        let mut q_cur = old.qpos.clone();
        let mut v_cur = old.qvel.clone();
        let mut substeps_data = Vec::with_capacity(self.config.substeps);

        for sub_idx in 0..self.config.substeps {
            cx.checkpoint()
                .map_err(|_| ArticulatedTreeError::Cancelled)?;
            let mut stages = Vec::with_capacity(4);
            let mut u_s = [vec![0.0; nv], vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]];
            let mut k_u = [vec![0.0; nv], vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]];
            let mut q_s = [vec![0.0; nq], vec![0.0; nq], vec![0.0; nq], vec![0.0; nq]];
            let mut v_s = [vec![0.0; nv], vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]];
            let mut a_s = [vec![0.0; nv], vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]];

            for s in 0..4 {
                match s {
                    0 => {
                        q_s[0].copy_from_slice(&q_cur);
                        v_s[0].copy_from_slice(&v_cur);
                    }
                    1 => {
                        for d in 0..nv {
                            u_s[1][d] = 0.5 * h * k_u[0][d];
                            v_s[1][d] = v_cur[d] + 0.5 * h * a_s[0][d];
                        }
                        integrate_pos_into(&self.model, &q_cur, &u_s[1], 1.0, &mut q_s[1])?;
                    }
                    2 => {
                        for d in 0..nv {
                            u_s[2][d] = 0.5 * h * k_u[1][d];
                            v_s[2][d] = v_cur[d] + 0.5 * h * a_s[1][d];
                        }
                        integrate_pos_into(&self.model, &q_cur, &u_s[2], 1.0, &mut q_s[2])?;
                    }
                    _ => {
                        for d in 0..nv {
                            u_s[3][d] = h * k_u[2][d];
                            v_s[3][d] = v_cur[d] + h * a_s[2][d];
                        }
                        integrate_pos_into(&self.model, &q_cur, &u_s[3], 1.0, &mut q_s[3])?;
                    }
                }
                self.map_dexpinv_into(&u_s[s], &v_s[s], &mut k_u[s]);

                let mut factor = self.sparsity.as_ref().map(TreeSparseFactor::new);
                let _ = self.eval_stage_accel(
                    &q_s[s],
                    &v_s[s],
                    &tau_port,
                    &ext_wrenches,
                    &mut ext_wrenches_eff,
                    &zero_acc,
                    &mut rhs,
                    &mut ws,
                    mass.as_mut(),
                    factor.as_mut(),
                    &mut a_s[s],
                )?;

                // Stage 0 of substep 0 has dq = 0, dv = 0 identically.
                let need_q_jac = sub_idx > 0 || s >= 2;
                let need_v_jac = sub_idx > 0 || s >= 1;

                let mut a_mat = vec![0.0; nv * nv];
                let mut b_mat = vec![0.0; nv * nv];
                let mut f_plus = vec![0.0; nv];
                let mut f_minus = vec![0.0; nv];
                let mut delta = vec![0.0; nv];
                let mut q_p = vec![0.0; nq];
                let mut q_m = vec![0.0; nq];
                let mut v_p = vec![0.0; nv];
                let mut v_m = vec![0.0; nv];

                if need_q_jac {
                    for j in 0..nv {
                        let scale = 1.0_f64.max(u_s[s][j].abs());
                        let eps = cbrt_eps * scale;
                        delta.fill(0.0);
                        delta[j] = eps;
                        integrate_pos_into(&self.model, &q_s[s], &delta, 1.0, &mut q_p)?;
                        delta[j] = -eps;
                        integrate_pos_into(&self.model, &q_s[s], &delta, 1.0, &mut q_m)?;
                        self.rnea_minus_passive(
                            &q_p,
                            &v_s[s],
                            &a_s[s],
                            &ext_wrenches,
                            &mut ws,
                            &mut f_plus,
                        )?;
                        self.rnea_minus_passive(
                            &q_m,
                            &v_s[s],
                            &a_s[s],
                            &ext_wrenches,
                            &mut ws,
                            &mut f_minus,
                        )?;
                        let inv_2e = 0.5 / eps;
                        for i in 0..nv {
                            a_mat[i * nv + j] = (f_plus[i] - f_minus[i]) * inv_2e;
                        }
                    }
                }
                if need_v_jac {
                    for j in 0..nv {
                        let eps = cbrt_eps * 1.0_f64.max(v_s[s][j].abs());
                        v_p.copy_from_slice(&v_s[s]);
                        v_m.copy_from_slice(&v_s[s]);
                        v_p[j] += eps;
                        v_m[j] -= eps;
                        self.rnea_minus_passive(
                            &q_s[s],
                            &v_p,
                            &a_s[s],
                            &ext_wrenches,
                            &mut ws,
                            &mut f_plus,
                        )?;
                        self.rnea_minus_passive(
                            &q_s[s],
                            &v_m,
                            &a_s[s],
                            &ext_wrenches,
                            &mut ws,
                            &mut f_minus,
                        )?;
                        let inv_2e = 0.5 / eps;
                        for i in 0..nv {
                            b_mat[i * nv + j] = (f_plus[i] - f_minus[i]) * inv_2e;
                        }
                    }
                }

                let mut dp_dv = vec![0.0; nv];
                self.dissipation_power_grad_v(&v_s[s], &mut dp_dv);

                let (j_body, dtwist_dq) = if has_wrenches {
                    let mut jb = vec![0.0; 6 * nlink * nv];
                    let mut e_col = vec![0.0; nv];
                    for j in 0..nv {
                        e_col.fill(0.0);
                        e_col[j] = 1.0;
                        let kin = forward_kinematics_into(
                            &self.model,
                            zero_base,
                            &q_s[s],
                            &e_col,
                            &mut ws,
                        )?;
                        for l in 0..nlink {
                            let tw = kin.body_twist[l];
                            let base_row = 6 * l;
                            jb[(base_row) * nv + j] = tw.angular.x;
                            jb[(base_row + 1) * nv + j] = tw.angular.y;
                            jb[(base_row + 2) * nv + j] = tw.angular.z;
                            jb[(base_row + 3) * nv + j] = tw.linear.x;
                            jb[(base_row + 4) * nv + j] = tw.linear.y;
                            jb[(base_row + 5) * nv + j] = tw.linear.z;
                        }
                    }
                    let mut dtq = vec![0.0; 6 * nlink * nv];
                    if need_q_jac {
                        let mut tw_p = vec![[0.0; 6]; nlink];
                        for j in 0..nv {
                            let eps = cbrt_eps * 1.0_f64.max(u_s[s][j].abs());
                            delta.fill(0.0);
                            delta[j] = eps;
                            integrate_pos_into(&self.model, &q_s[s], &delta, 1.0, &mut q_p)?;
                            let kp = forward_kinematics_into(
                                &self.model,
                                self.config.base,
                                &q_p,
                                &v_s[s],
                                &mut ws,
                            )?;
                            for l in 0..nlink {
                                let tw = kp.body_twist[l];
                                tw_p[l] = [
                                    tw.angular.x,
                                    tw.angular.y,
                                    tw.angular.z,
                                    tw.linear.x,
                                    tw.linear.y,
                                    tw.linear.z,
                                ];
                            }
                            delta[j] = -eps;
                            integrate_pos_into(&self.model, &q_s[s], &delta, 1.0, &mut q_m)?;
                            let km = forward_kinematics_into(
                                &self.model,
                                self.config.base,
                                &q_m,
                                &v_s[s],
                                &mut ws,
                            )?;
                            let inv_2e = 0.5 / eps;
                            for l in 0..nlink {
                                let tw = km.body_twist[l];
                                let m = [
                                    tw.angular.x,
                                    tw.angular.y,
                                    tw.angular.z,
                                    tw.linear.x,
                                    tw.linear.y,
                                    tw.linear.z,
                                ];
                                for r in 0..6 {
                                    dtq[(6 * l + r) * nv + j] = (tw_p[l][r] - m[r]) * inv_2e;
                                }
                            }
                        }
                    }
                    (jb, dtq)
                } else {
                    (Vec::new(), Vec::new())
                };

                let (rot_blocks, dq_from_q0, dq_from_u) =
                    self.build_rot_stage_blocks(&u_s[s], &v_s[s], cbrt_eps);

                stages.push(LinearizedStage {
                    factor,
                    a_mat,
                    b_mat,
                    dp_dv,
                    j_body,
                    dtwist_dq,
                    rot_blocks,
                    dq_from_q0,
                    dq_from_u,
                });
            }

            let mut u_end = vec![0.0; nv];
            for d in 0..nv {
                u_end[d] = h
                    * (RK4_WEIGHTS[0] * k_u[0][d]
                        + RK4_WEIGHTS[1] * k_u[1][d]
                        + RK4_WEIGHTS[2] * k_u[2][d]
                        + RK4_WEIGHTS[3] * k_u[3][d]);
                v_cur[d] += h
                    * (RK4_WEIGHTS[0] * a_s[0][d]
                        + RK4_WEIGHTS[1] * a_s[1][d]
                        + RK4_WEIGHTS[2] * a_s[2][d]
                        + RK4_WEIGHTS[3] * a_s[3][d]);
            }
            let (_, end_from_q0, end_from_u) =
                self.build_rot_stage_blocks(&u_end, &zero_acc, cbrt_eps);
            let mut q_next = vec![0.0; nq];
            integrate_pos_into(&self.model, &q_cur, &u_end, 1.0, &mut q_next)?;
            q_cur = q_next;

            substeps_data.push(LinearizedSubstep {
                stages,
                end_from_q0,
                end_from_u,
            });
        }

        // Map final tangent increment `dq_end` (nv) to `qpos` coordinate increment (nq).
        let mut qpos_jac_blocks = Vec::new();
        if self.model.has_multi_dof_joints() {
            for (link_idx, link) in self.model.links().iter().enumerate() {
                let (Some(qa), Some(va)) = (
                    self.model.qpos_adr(link_idx),
                    self.model.dof_index(link_idx),
                ) else {
                    continue;
                };
                let (q_rot, v_rot) = match link.joint().kind() {
                    JointKind::Ball => (qa, va),
                    JointKind::Free => (qa + 3, va + 3),
                    JointKind::Fixed
                    | JointKind::Revolute
                    | JointKind::Prismatic
                    | JointKind::Helical => continue,
                };
                let q0 = parse_so3(&q_cur[q_rot..q_rot + 4])?;
                let mut cols = [[0.0_f64; 4]; 3];
                for axis in 0..3 {
                    let mut w = [0.0; 3];
                    w[axis] = cbrt_eps;
                    let dp = So3::exp(So3Tangent::new(Vec3::new(w[0], w[1], w[2])))
                        .map_err(|err| ArticulatedTreeError::Geometry(format!("{err:?}")))?;
                    let dm = So3::exp(So3Tangent::new(Vec3::new(-w[0], -w[1], -w[2])))
                        .map_err(|err| ArticulatedTreeError::Geometry(format!("{err:?}")))?;
                    let qp = canonical_quat_array(*q0.as_quat() * *dp.as_quat())?;
                    let qm = canonical_quat_array(*q0.as_quat() * *dm.as_quat())?;
                    let inv_2e = 0.5 / cbrt_eps;
                    for r in 0..4 {
                        cols[axis][r] = (qp[r] - qm[r]) * inv_2e;
                    }
                }
                qpos_jac_blocks.push(QuatOutputJac { q_rot, v_rot, cols });
            }
        }

        Ok(LinearizedStep {
            h,
            inv_substeps: 1.0 / (self.config.substeps as f64),
            substeps: substeps_data,
            qpos_jac_blocks,
        })
    }

    fn build_rot_stage_blocks(
        &self,
        u: &[f64],
        v: &[f64],
        cbrt_eps: f64,
    ) -> (Vec<RotDexpinvBlock>, Vec<RotMat3Block>, Vec<RotMat3Block>) {
        if !self.model.has_multi_dof_joints() {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        let mut dexpinv_blocks = Vec::new();
        let mut from_q0 = Vec::new();
        let mut from_u = Vec::new();
        for (link_idx, link) in self.model.links().iter().enumerate() {
            let Some(va) = self.model.dof_index(link_idx) else {
                continue;
            };
            let v_rot = match link.joint().kind() {
                JointKind::Ball => va,
                JointKind::Free => va + 3,
                JointKind::Fixed
                | JointKind::Revolute
                | JointKind::Prismatic
                | JointKind::Helical => continue,
            };
            let u_vec = Vec3::new(u[v_rot], u[v_rot + 1], u[v_rot + 2]);
            let v_vec = Vec3::new(v[v_rot], v[v_rot + 1], v[v_rot + 2]);

            // d(dexpinv_u(v))/dv (linear in v)
            let mut dv_m = [0.0_f64; 9];
            let basis = [
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
            ];
            for (j, ej) in basis.iter().enumerate() {
                let col = dexpinv_so3_right(u_vec, *ej);
                dv_m[j] = col.x;
                dv_m[3 + j] = col.y;
                dv_m[6 + j] = col.z;
            }
            // d(dexpinv_u(v))/du via central FD
            let mut du_m = [0.0_f64; 9];
            for (j, ej) in basis.iter().enumerate() {
                let eps = cbrt_eps * 1.0_f64.max(u_vec.norm());
                let fp = dexpinv_so3_right(u_vec + ej.scale(eps), v_vec);
                let fm = dexpinv_so3_right(u_vec + ej.scale(-eps), v_vec);
                let inv_2e = 0.5 / eps;
                du_m[j] = (fp.x - fm.x) * inv_2e;
                du_m[3 + j] = (fp.y - fm.y) * inv_2e;
                du_m[6 + j] = (fp.z - fm.z) * inv_2e;
            }
            dexpinv_blocks.push(RotDexpinvBlock { v_rot, du_m, dv_m });

            // Right-trivialized tangent of q(u) = q0 * exp(u):
            // dq_stage = exp(-u) * dq0 + dexp_{-u}(du)
            let mut m_q0 = [0.0_f64; 9];
            let mut m_u = [0.0_f64; 9];
            if let Ok(exp_neg) = So3::exp(So3Tangent::new(u_vec.scale(-1.0))) {
                for (j, ej) in basis.iter().enumerate() {
                    let rj = exp_neg.rotate(*ej).unwrap_or(*ej);
                    m_q0[j] = rj.x;
                    m_q0[3 + j] = rj.y;
                    m_q0[6 + j] = rj.z;
                    let dj = dexp_so3_right(u_vec, *ej);
                    m_u[j] = dj.x;
                    m_u[3 + j] = dj.y;
                    m_u[6 + j] = dj.z;
                }
            }
            from_q0.push(RotMat3Block { v_rot, m: m_q0 });
            from_u.push(RotMat3Block { v_rot, m: m_u });
        }
        (dexpinv_blocks, from_q0, from_u)
    }
}

struct RotDexpinvBlock {
    v_rot: usize,
    du_m: [f64; 9],
    dv_m: [f64; 9],
}

struct RotMat3Block {
    v_rot: usize,
    m: [f64; 9],
}

struct QuatOutputJac {
    q_rot: usize,
    v_rot: usize,
    cols: [[f64; 4]; 3],
}

struct LinearizedStage {
    factor: Option<TreeSparseFactor>,
    a_mat: Vec<f64>,
    b_mat: Vec<f64>,
    dp_dv: Vec<f64>,
    j_body: Vec<f64>,
    dtwist_dq: Vec<f64>,
    rot_blocks: Vec<RotDexpinvBlock>,
    dq_from_q0: Vec<RotMat3Block>,
    dq_from_u: Vec<RotMat3Block>,
}

struct LinearizedSubstep {
    stages: Vec<LinearizedStage>,
    end_from_q0: Vec<RotMat3Block>,
    end_from_u: Vec<RotMat3Block>,
}

struct LinearizedStep {
    h: f64,
    inv_substeps: f64,
    substeps: Vec<LinearizedSubstep>,
    qpos_jac_blocks: Vec<QuatOutputJac>,
}

impl Component for ArticulatedTreeComponent {
    type State = ArticulatedTreeState;
    type Error = ArticulatedTreeError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-mbd::component::articulated::ArticulatedTreeComponent",
        state_family: "articulated-tree",
        schema_grammar: "lengths (nq, nv, eq_count, warmstart_len); qpos f64 (canonical unit quaternions wxyz for Ball/Free); qvel f64; eq_active bool (0/1); warmstart f64; finite mechanical energy; transient workspace scratch excluded",
        codec_grammar: "4 u64 length words followed by nq + nv u64 IEEE-754 bit words, eq_count u64 words strictly in {0, 1}, and warmstart_len u64 IEEE-754 bit words; no quaternion renormalization",
        codec_version: 1,
    });

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        match self.config.integrator {
            ArticulatedTreeIntegrator::Rkmk4 => Class::Smooth,
            ArticulatedTreeIntegrator::DiscreteMetric { .. } => Class::NonSmooth,
        }
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Untold
    }

    fn output_input_mask(&self, _output_port: usize) -> u64 {
        self.mech_input_mask
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        self.validate_state(state)?;
        let mut ws = self
            .energy_ws
            .slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (total_dd, _) = self.stored_energy_dd(&state.qpos, &state.qvel, &mut ws)?;
        Ok(total_dd.to_f64())
    }

    fn stored_mass_kg(&self, _state: &Self::State) -> Result<Option<f64>, Self::Error> {
        Ok(Some(self.total_mass_kg))
    }

    fn encode_state(&self, state: &Self::State, words: &mut Vec<u64>) -> bool {
        if self.validate_state(state).is_err() {
            return false;
        }
        if !self.stored_energy_j(state).is_ok_and(f64::is_finite) {
            return false;
        }
        let nq = state.qpos.len();
        let nv = state.qvel.len();
        let neq = state.eq_active.len();
        let nwarm = state.warmstart.len();
        words.reserve(HEADER_WORDS + nq + nv + neq + nwarm);
        words.push(nq as u64);
        words.push(nv as u64);
        words.push(neq as u64);
        words.push(nwarm as u64);
        words.extend(state.qpos.iter().copied().map(f64::to_bits));
        words.extend(state.qvel.iter().copied().map(f64::to_bits));
        words.extend(state.eq_active.iter().map(|&flag| u64::from(flag)));
        words.extend(state.warmstart.iter().copied().map(f64::to_bits));
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<Self::State> {
        if words.len() < HEADER_WORDS {
            return None;
        }
        let nq = self.model.qpos_count();
        let nv = self.model.dof_count();
        let neq = self.config.eq_count;
        let nwarm = self.config.warmstart_len;
        if words[0] != nq as u64
            || words[1] != nv as u64
            || words[2] != neq as u64
            || words[3] != nwarm as u64
        {
            return None;
        }
        let expected = HEADER_WORDS
            .checked_add(nq)?
            .checked_add(nv)?
            .checked_add(neq)?
            .checked_add(nwarm)?;
        if words.len() != expected {
            return None;
        }
        let mut cursor = HEADER_WORDS;
        let qpos: Vec<f64> = words[cursor..cursor + nq]
            .iter()
            .copied()
            .map(f64::from_bits)
            .collect();
        cursor += nq;
        let qvel: Vec<f64> = words[cursor..cursor + nv]
            .iter()
            .copied()
            .map(f64::from_bits)
            .collect();
        cursor += nv;
        let mut eq_active = Vec::with_capacity(neq);
        for &w in &words[cursor..cursor + neq] {
            match w {
                0 => eq_active.push(false),
                1 => eq_active.push(true),
                _ => return None,
            }
        }
        cursor += neq;
        let warmstart: Vec<f64> = words[cursor..cursor + nwarm]
            .iter()
            .copied()
            .map(f64::from_bits)
            .collect();
        let state = ArticulatedTreeState::with_aux(qpos, qvel, eq_active, warmstart);
        self.validate_state(&state).ok()?;
        let energy = self.stored_energy_j(&state).ok()?;
        energy.is_finite().then(|| state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(IDENTITY_TAG);
        words.push(self.model.link_count() as u64);
        words.push(self.model.qpos_count() as u64);
        words.push(self.model.dof_count() as u64);
        words.push(self.config.eq_count as u64);
        words.push(self.config.warmstart_len as u64);
        words.push(self.config.substeps as u64);
        words.push(u64::from(self.config.include_body_wrench_ports));
        words.push(canon_bits(self.config.friction_smoothing_v));
        match self.config.integrator {
            ArticulatedTreeIntegrator::Rkmk4 => words.push(0),
            ArticulatedTreeIntegrator::DiscreteMetric {
                refsafe,
                tolerance,
                max_constraint_rows,
            } => {
                words.push(1);
                words.push(u64::from(refsafe));
                words.push(canon_bits(tolerance));
                words.push(max_constraint_rows as u64);
            }
        }
        push_vec3_canon(self.config.gravity_world, words);
        push_se3_canon(self.config.base.world_from_base, words);
        push_twist_canon(self.config.base.twist_body, words);
        push_twist_canon(self.config.base.acceleration_body, words);

        for link in self.model.links() {
            let name_bytes = link.name().as_bytes();
            words.push(name_bytes.len() as u64);
            for chunk in name_bytes.chunks(8) {
                let mut buf = [0u8; 8];
                buf[..chunk.len()].copy_from_slice(chunk);
                words.push(u64::from_le_bytes(buf));
            }
            words.push(link.parent().map_or(0, |p| (p as u64) + 1));
            push_se3_canon(link.parent_from_child_zero(), words);
            let inertia = link.inertia();
            words.push(canon_bits(inertia.mass()));
            push_vec3_canon(inertia.center_of_mass(), words);
            for entry in inertia.inertia_com().m {
                words.push(canon_bits(entry));
            }
            words.push(canon_bits(link.body_gravcomp()));

            let joint = link.joint();
            let kind_tag = match joint.kind() {
                JointKind::Fixed => 0u64,
                JointKind::Revolute => 1,
                JointKind::Prismatic => 2,
                JointKind::Helical => 3,
                JointKind::Ball => 4,
                JointKind::Free => 5,
            };
            words.push(kind_tag);
            push_twist_canon(joint.motion_subspace(), words);
            words.push(u64::from(joint.act_gravcomp()));
            match joint.limits() {
                None => words.push(0),
                Some(lim) => {
                    words.push(1);
                    words.push(canon_bits(lim.lower()));
                    words.push(canon_bits(lim.upper()));
                    words.push(canon_bits(lim.velocity()));
                    words.push(canon_bits(lim.effort()));
                }
            }
            let dyn_p = joint.dynamics();
            words.push(canon_bits(dyn_p.armature()));
            words.push(canon_bits(dyn_p.inherited_armature()));
            words.push(canon_bits(dyn_p.damping()));
            let dp = dyn_p.damping_poly();
            words.push(canon_bits(dp[0]));
            words.push(canon_bits(dp[1]));
            words.push(canon_bits(dyn_p.stiffness()));
            words.push(canon_bits(dyn_p.spring_ref()));
            push_quat_canon(dyn_p.spring_ref_quat(), words);
            push_vec3_canon(dyn_p.spring_ref_translation(), words);
            words.push(canon_bits(dyn_p.frictionloss()));
            match dyn_p.limit_policy() {
                JointLimitPolicy::Refuse => words.push(0),
                JointLimitPolicy::UnilateralConstraint {
                    margin,
                    restitution,
                    compliance,
                } => {
                    words.push(1);
                    words.push(canon_bits(margin));
                    words.push(canon_bits(restitution));
                    words.push(canon_bits(compliance));
                }
            }
            match dyn_p.ball_cone_limit() {
                None => words.push(0),
                Some(theta) => {
                    words.push(1);
                    words.push(canon_bits(theta));
                }
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn propose(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        cx.checkpoint()
            .map_err(|_| ArticulatedTreeError::Cancelled)?;
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(ArticulatedTreeError::InvalidStepDuration { dt_s });
        }
        if outputs.len() != self.total_out {
            return Err(ArticulatedTreeError::SliceLength {
                vector: "outputs",
                expected: self.total_out,
                actual: outputs.len(),
            });
        }
        self.validate_state(old)?;

        let nq = self.model.qpos_count();
        let nv = self.model.dof_count();
        let nlink = self.model.link_count();
        let has_wrenches = !self.body_wrench_ports.is_empty();

        // Reuse `new`'s existing semantic Vec capacities in place (0 warm allocs).
        copy_slice_in_place(&mut new.qpos, &old.qpos);
        copy_slice_in_place(&mut new.qvel, &old.qvel);
        copy_slice_in_place(&mut new.eq_active, &old.eq_active);
        copy_slice_in_place(&mut new.warmstart, &old.warmstart);

        let _ = new.ensure_scratch(
            &self.model,
            self.sparsity.as_ref(),
            self.config.integrator,
        )?;
        let Some(scratch) = new.scratch.as_mut() else {
            unreachable!("ensure_scratch initializes `new.scratch`");
        };
        let t_heat_k =
            self.unpack_inputs(inputs, &mut scratch.tau_port, &mut scratch.ext_wrenches)?;

        // Measure initial stored energy; if `scratch.workspace` belongs to a
        // different model with identical dimensions, rebuild once and retry.
        let (e_old_dd, terms_old) =
            match self.stored_energy_dd(&old.qpos, &old.qvel, &mut scratch.workspace) {
                Ok(pair) => pair,
                Err(ArticulatedTreeError::Articulated(
                    ArticulatedError::WorkspaceModelMismatch,
                )) => {
                    *scratch = TreeScratch::try_new(
                        &self.model,
                        self.sparsity.as_ref(),
                        self.config.integrator,
                    )?;
                    let _ = self.unpack_inputs(
                        inputs,
                        &mut scratch.tau_port,
                        &mut scratch.ext_wrenches,
                    )?;
                    self.stored_energy_dd(&old.qpos, &old.qvel, &mut scratch.workspace)?
                }
                Err(err) => return Err(err),
            };

        scratch.q_sub.copy_from_slice(&old.qpos);
        scratch.v_sub.copy_from_slice(&old.qvel);
        scratch.v_avg_accum.fill(0.0);
        let zero_v = Vec3::new(0.0, 0.0, 0.0);
        if has_wrenches {
            scratch.twist_ang_accum.fill(zero_v);
            scratch.twist_lin_accum.fill(zero_v);
        }

        let substeps = self.config.substeps;
        let h = dt_s / (substeps as f64);
        let mut dissipated_dd = Dd::ZERO;
        let mut max_residual = 0.0_f64;
        let mut receipt_tolerance = 0.0_f64;

        match self.config.integrator {
            ArticulatedTreeIntegrator::Rkmk4 => {
                for _ in 0..substeps {
                    cx.checkpoint()
                        .map_err(|_| ArticulatedTreeError::Cancelled)?;

                    // Stage 1: (q_sub, v_sub), u1 = 0 so k_u1 = v_sub.
                    scratch.k_u1.copy_from_slice(&scratch.v_sub);
                    let p1 = self.eval_stage_accel(
                        &scratch.q_sub,
                        &scratch.v_sub,
                        &scratch.tau_port,
                        &scratch.ext_wrenches,
                        &mut scratch.ext_wrenches_eff,
                        &scratch.zero_acc,
                        &mut scratch.rhs,
                        &mut scratch.workspace,
                        scratch.mass.as_mut(),
                        scratch.factor.as_mut(),
                        &mut scratch.k_v1,
                    )?;
                    if has_wrenches {
                        let kin = forward_kinematics_into(
                            &self.model,
                            self.config.base,
                            &scratch.q_sub,
                            &scratch.v_sub,
                            &mut scratch.workspace,
                        )?;
                        for l in 0..nlink {
                            let tw = kin.body_twist[l];
                            scratch.twist_ang_accum[l] =
                                scratch.twist_ang_accum[l] + tw.angular.scale(RK4_WEIGHTS[0]);
                            scratch.twist_lin_accum[l] =
                                scratch.twist_lin_accum[l] + tw.linear.scale(RK4_WEIGHTS[0]);
                        }
                    }
                    for d in 0..nv {
                        scratch.v_avg_accum[d] += RK4_WEIGHTS[0] * scratch.v_sub[d];
                    }

                    // Stage 2: u2 = 0.5 * h * k_u1, v2 = v_sub + 0.5 * h * k_v1.
                    for d in 0..nv {
                        scratch.u_stage[d] = 0.5 * h * scratch.k_u1[d];
                        scratch.v_stage[d] = scratch.v_sub[d] + 0.5 * h * scratch.k_v1[d];
                    }
                    integrate_pos_into(
                        &self.model,
                        &scratch.q_sub,
                        &scratch.u_stage,
                        1.0,
                        &mut scratch.q_stage,
                    )?;
                    self.map_dexpinv_into(&scratch.u_stage, &scratch.v_stage, &mut scratch.k_u2);
                    let p2 = self.eval_stage_accel(
                        &scratch.q_stage,
                        &scratch.v_stage,
                        &scratch.tau_port,
                        &scratch.ext_wrenches,
                        &mut scratch.ext_wrenches_eff,
                        &scratch.zero_acc,
                        &mut scratch.rhs,
                        &mut scratch.workspace,
                        scratch.mass.as_mut(),
                        scratch.factor.as_mut(),
                        &mut scratch.k_v2,
                    )?;
                    if has_wrenches {
                        let kin = forward_kinematics_into(
                            &self.model,
                            self.config.base,
                            &scratch.q_stage,
                            &scratch.v_stage,
                            &mut scratch.workspace,
                        )?;
                        for l in 0..nlink {
                            let tw = kin.body_twist[l];
                            scratch.twist_ang_accum[l] =
                                scratch.twist_ang_accum[l] + tw.angular.scale(RK4_WEIGHTS[1]);
                            scratch.twist_lin_accum[l] =
                                scratch.twist_lin_accum[l] + tw.linear.scale(RK4_WEIGHTS[1]);
                        }
                    }
                    for d in 0..nv {
                        scratch.v_avg_accum[d] += RK4_WEIGHTS[1] * scratch.v_stage[d];
                    }

                    // Stage 3: u3 = 0.5 * h * k_u2, v3 = v_sub + 0.5 * h * k_v2.
                    for d in 0..nv {
                        scratch.u_stage[d] = 0.5 * h * scratch.k_u2[d];
                        scratch.v_stage[d] = scratch.v_sub[d] + 0.5 * h * scratch.k_v2[d];
                    }
                    integrate_pos_into(
                        &self.model,
                        &scratch.q_sub,
                        &scratch.u_stage,
                        1.0,
                        &mut scratch.q_stage,
                    )?;
                    self.map_dexpinv_into(&scratch.u_stage, &scratch.v_stage, &mut scratch.k_u3);
                    let p3 = self.eval_stage_accel(
                        &scratch.q_stage,
                        &scratch.v_stage,
                        &scratch.tau_port,
                        &scratch.ext_wrenches,
                        &mut scratch.ext_wrenches_eff,
                        &scratch.zero_acc,
                        &mut scratch.rhs,
                        &mut scratch.workspace,
                        scratch.mass.as_mut(),
                        scratch.factor.as_mut(),
                        &mut scratch.k_v3,
                    )?;
                    if has_wrenches {
                        let kin = forward_kinematics_into(
                            &self.model,
                            self.config.base,
                            &scratch.q_stage,
                            &scratch.v_stage,
                            &mut scratch.workspace,
                        )?;
                        for l in 0..nlink {
                            let tw = kin.body_twist[l];
                            scratch.twist_ang_accum[l] =
                                scratch.twist_ang_accum[l] + tw.angular.scale(RK4_WEIGHTS[2]);
                            scratch.twist_lin_accum[l] =
                                scratch.twist_lin_accum[l] + tw.linear.scale(RK4_WEIGHTS[2]);
                        }
                    }
                    for d in 0..nv {
                        scratch.v_avg_accum[d] += RK4_WEIGHTS[2] * scratch.v_stage[d];
                    }

                    // Stage 4: u4 = h * k_u3, v4 = v_sub + h * k_v3.
                    for d in 0..nv {
                        scratch.u_stage[d] = h * scratch.k_u3[d];
                        scratch.v_stage[d] = scratch.v_sub[d] + h * scratch.k_v3[d];
                    }
                    integrate_pos_into(
                        &self.model,
                        &scratch.q_sub,
                        &scratch.u_stage,
                        1.0,
                        &mut scratch.q_stage,
                    )?;
                    self.map_dexpinv_into(&scratch.u_stage, &scratch.v_stage, &mut scratch.k_u4);
                    let p4 = self.eval_stage_accel(
                        &scratch.q_stage,
                        &scratch.v_stage,
                        &scratch.tau_port,
                        &scratch.ext_wrenches,
                        &mut scratch.ext_wrenches_eff,
                        &scratch.zero_acc,
                        &mut scratch.rhs,
                        &mut scratch.workspace,
                        scratch.mass.as_mut(),
                        scratch.factor.as_mut(),
                        &mut scratch.k_v4,
                    )?;
                    if has_wrenches {
                        let kin = forward_kinematics_into(
                            &self.model,
                            self.config.base,
                            &scratch.q_stage,
                            &scratch.v_stage,
                            &mut scratch.workspace,
                        )?;
                        for l in 0..nlink {
                            let tw = kin.body_twist[l];
                            scratch.twist_ang_accum[l] =
                                scratch.twist_ang_accum[l] + tw.angular.scale(RK4_WEIGHTS[3]);
                            scratch.twist_lin_accum[l] =
                                scratch.twist_lin_accum[l] + tw.linear.scale(RK4_WEIGHTS[3]);
                        }
                    }
                    for d in 0..nv {
                        scratch.v_avg_accum[d] += RK4_WEIGHTS[3] * scratch.v_stage[d];
                        scratch.u_end[d] = h
                            * (RK4_WEIGHTS[0] * scratch.k_u1[d]
                                + RK4_WEIGHTS[1] * scratch.k_u2[d]
                                + RK4_WEIGHTS[2] * scratch.k_u3[d]
                                + RK4_WEIGHTS[3] * scratch.k_u4[d]);
                        scratch.v_sub[d] += h
                            * (RK4_WEIGHTS[0] * scratch.k_v1[d]
                                + RK4_WEIGHTS[1] * scratch.k_v2[d]
                                + RK4_WEIGHTS[2] * scratch.k_v3[d]
                                + RK4_WEIGHTS[3] * scratch.k_v4[d]);
                    }
                    integrate_pos_into(
                        &self.model,
                        &scratch.q_sub,
                        &scratch.u_end,
                        1.0,
                        &mut scratch.q_stage,
                    )?;
                    scratch.q_sub.copy_from_slice(&scratch.q_stage);

                    let p_avg = Dd::from_f64(RK4_WEIGHTS[0]) * Dd::from_f64(p1)
                        + Dd::from_f64(RK4_WEIGHTS[1]) * Dd::from_f64(p2)
                        + Dd::from_f64(RK4_WEIGHTS[2]) * Dd::from_f64(p3)
                        + Dd::from_f64(RK4_WEIGHTS[3]) * Dd::from_f64(p4);
                    dissipated_dd = dissipated_dd + Dd::from_f64(h) * p_avg;
                }
            }
            ArticulatedTreeIntegrator::DiscreteMetric {
                refsafe,
                tolerance,
                max_constraint_rows,
            } => {
                receipt_tolerance = tolerance;
                if nv == 0 {
                    for _ in 0..substeps {
                        cx.checkpoint()
                            .map_err(|_| ArticulatedTreeError::Cancelled)?;
                        let kin = forward_kinematics_into(
                            &self.model,
                            self.config.base,
                            &scratch.q_sub,
                            &scratch.v_sub,
                            &mut scratch.workspace,
                        )?;
                        if has_wrenches {
                            for l in 0..nlink {
                                let tw = kin.body_twist[l];
                                scratch.twist_ang_accum[l] =
                                    scratch.twist_ang_accum[l] + tw.angular;
                                scratch.twist_lin_accum[l] =
                                    scratch.twist_lin_accum[l] + tw.linear;
                            }
                        }
                    }
                } else {
                    for sub_idx in 0..substeps {
                        cx.checkpoint()
                            .map_err(|_| ArticulatedTreeError::Cancelled)?;

                        // 1) RNEA bias including passive body_gravcomp counterweight wrenches.
                        let ext_slice: &[Wrench] = if self.has_passive_gravcomp {
                            self.populate_gravcomp_wrenches(
                                &scratch.q_sub,
                                &scratch.zero_acc,
                                &scratch.ext_wrenches,
                                &mut scratch.workspace,
                                &mut scratch.ext_wrenches_eff,
                            )?;
                            &scratch.ext_wrenches_eff
                        } else {
                            &scratch.ext_wrenches
                        };
                        let bias = inverse_dynamics_into(
                            &self.model,
                            self.config.base,
                            &scratch.q_sub,
                            &scratch.v_sub,
                            &scratch.zero_acc,
                            self.config.gravity_world,
                            ext_slice,
                            &mut scratch.workspace,
                        )?;
                        scratch.dm_bias.copy_from_slice(bias.generalized_force);

                        // 2) Passive spring/damper arrays + unilateral stop & Coulomb frictionloss rows.
                        scratch.dm_p_stiff.fill(0.0);
                        scratch.dm_p_damp.fill(0.0);
                        scratch.dm_p_disp.fill(0.0);
                        scratch.dm_row_dofs.clear();
                        scratch.dm_row_jacs.clear();
                        scratch.dm_row_lens.clear();
                        scratch.dm_row_meta.clear();

                        for (link_idx, link) in self.model.links().iter().enumerate() {
                            let (Some(qa), Some(va)) = (
                                self.model.qpos_adr(link_idx),
                                self.model.dof_index(link_idx),
                            ) else {
                                continue;
                            };
                            let joint = link.joint();
                            let dyn_p = joint.dynamics();
                            let dof_len = joint.dof_count();

                            let k = dyn_p.stiffness();
                            if k > 0.0 {
                                match joint.kind() {
                                    JointKind::Fixed => {}
                                    JointKind::Revolute
                                    | JointKind::Prismatic
                                    | JointKind::Helical => {
                                        scratch.dm_p_stiff[va] = k;
                                        scratch.dm_p_disp[va] = scratch.q_sub[qa] - dyn_p.spring_ref();
                                    }
                                    JointKind::Ball => {
                                        let d = quat_spring_diff(
                                            &scratch.q_sub[qa..qa + 4],
                                            dyn_p.spring_ref_quat(),
                                        )?;
                                        scratch.dm_p_stiff[va] = k;
                                        scratch.dm_p_stiff[va + 1] = k;
                                        scratch.dm_p_stiff[va + 2] = k;
                                        scratch.dm_p_disp[va] = d.x;
                                        scratch.dm_p_disp[va + 1] = d.y;
                                        scratch.dm_p_disp[va + 2] = d.z;
                                    }
                                    JointKind::Free => {
                                        let t_ref = dyn_p.spring_ref_translation();
                                        let d = quat_spring_diff(
                                            &scratch.q_sub[qa + 3..qa + 7],
                                            dyn_p.spring_ref_quat(),
                                        )?;
                                        for c in 0..6 {
                                            scratch.dm_p_stiff[va + c] = k;
                                        }
                                        scratch.dm_p_disp[va] = scratch.q_sub[qa] - t_ref.x;
                                        scratch.dm_p_disp[va + 1] = scratch.q_sub[qa + 1] - t_ref.y;
                                        scratch.dm_p_disp[va + 2] = scratch.q_sub[qa + 2] - t_ref.z;
                                        scratch.dm_p_disp[va + 3] = d.x;
                                        scratch.dm_p_disp[va + 4] = d.y;
                                        scratch.dm_p_disp[va + 5] = d.z;
                                    }
                                }
                            }

                            let d0 = dyn_p.damping();
                            let d_poly = dyn_p.damping_poly();
                            for offset in 0..dof_len {
                                let idx = va + offset;
                                // Fold nonnegative odd-polynomial damping directly into the
                                // implicit effective-metric diagonal (`Mtilde = M + h D`) so
                                // high speeds remain unconditionally stable and exact
                                // `h * c_eff * v_after^2` dissipation is accounted by
                                // `dm_receipt.energy.physical_dissipation_j`.
                                let c_eff = if d_poly[0] > 0.0 || d_poly[1] > 0.0 {
                                    odd_poly_damping_coeff(d0, d_poly, scratch.v_sub[idx])
                                } else {
                                    d0
                                };
                                scratch.dm_p_damp[idx] = c_eff;
                            }

                            if let JointLimitPolicy::UnilateralConstraint {
                                margin,
                                restitution,
                                compliance,
                            } = dyn_p.limit_policy()
                            {
                                if joint.is_scalar()
                                    && let Some(lim) = joint.limits()
                                {
                                    let q = scratch.q_sub[qa];
                                    let v = scratch.v_sub[va];
                                    // Lower stop: dist = q - lower, J = +1, v_n = +v.
                                    let dist_lo = q - lim.lower();
                                    let active_lo = if compliance > 0.0 {
                                        dist_lo < margin
                                    } else {
                                        dist_lo <= margin || dist_lo + h * v <= 0.0
                                    };
                                    if active_lo {
                                        let (aref, res) = unilateral_stop_aref_r(
                                            dist_lo, v, margin, restitution, compliance, 0.0, h,
                                        );
                                        scratch.dm_row_dofs.push([va, 0, 0]);
                                        scratch.dm_row_jacs.push([1.0, 0.0, 0.0]);
                                        scratch.dm_row_lens.push(1);
                                        scratch.dm_row_meta.push(DmRowMeta {
                                            reference_accel: aref,
                                            resistance: res,
                                            is_unilateral: true,
                                            force_lower: 0.0,
                                            force_upper: f64::INFINITY,
                                            friction_dof: None,
                                        });
                                    }
                                    // Upper stop: dist = upper - q, J = -1, v_n = -v.
                                    let dist_hi = lim.upper() - q;
                                    let vn_hi = -v;
                                    let active_hi = if compliance > 0.0 {
                                        dist_hi < margin
                                    } else {
                                        dist_hi <= margin || dist_hi + h * vn_hi <= 0.0
                                    };
                                    if active_hi {
                                        let (aref, res) = unilateral_stop_aref_r(
                                            dist_hi, vn_hi, margin, restitution, compliance, 0.0, h,
                                        );
                                        scratch.dm_row_dofs.push([va, 0, 0]);
                                        scratch.dm_row_jacs.push([-1.0, 0.0, 0.0]);
                                        scratch.dm_row_lens.push(1);
                                        scratch.dm_row_meta.push(DmRowMeta {
                                            reference_accel: aref,
                                            resistance: res,
                                            is_unilateral: true,
                                            force_lower: 0.0,
                                            force_upper: f64::INFINITY,
                                            friction_dof: None,
                                        });
                                    }
                                } else if joint.kind() == JointKind::Ball
                                    && let Some(max_angle) = joint.effective_ball_cone_limit()
                                {
                                    let theta = parse_so3(&scratch.q_sub[qa..qa + 4])?.log().angular;
                                    let angle = theta.norm();
                                    let dist = max_angle - angle;
                                    let omega = Vec3::new(
                                        scratch.v_sub[va],
                                        scratch.v_sub[va + 1],
                                        scratch.v_sub[va + 2],
                                    );
                                    let cone_dir = if angle > 1.0e-12 {
                                        let hat = theta.scale(1.0 / angle);
                                        let w_par = hat.dot(omega);
                                        let w_perp_sq =
                                            (omega.dot(omega) - w_par * w_par).max(0.0);
                                        let jdot = if angle > 1.0e-6 {
                                            let half = 0.5 * angle;
                                            -0.5 * (det::cos(half) / det::sin(half)) * w_perp_sq
                                        } else {
                                            0.0
                                        };
                                        Some((hat, jdot))
                                    } else if max_angle <= 1.0e-12 {
                                        let w_norm = omega.norm();
                                        if w_norm > 1.0e-12 {
                                            Some((omega.scale(1.0 / w_norm), 0.0))
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    };
                                    if let Some((hat, jdot)) = cone_dir {
                                        let vn = -hat.dot(omega);
                                        let active = if compliance > 0.0 {
                                            dist < margin
                                        } else {
                                            dist <= margin || dist + h * vn <= 0.0
                                        };
                                        if active {
                                            let (aref, res) = unilateral_stop_aref_r(
                                                dist, vn, margin, restitution, compliance, jdot, h,
                                            );
                                            scratch.dm_row_dofs.push([va, va + 1, va + 2]);
                                            scratch.dm_row_jacs.push([-hat.x, -hat.y, -hat.z]);
                                            scratch.dm_row_lens.push(3);
                                            scratch.dm_row_meta.push(DmRowMeta {
                                                reference_accel: aref,
                                                resistance: res,
                                                is_unilateral: true,
                                                force_lower: 0.0,
                                                force_upper: f64::INFINITY,
                                                friction_dof: None,
                                            });
                                        }
                                    }
                                }
                            }

                            let fl = dyn_p.frictionloss();
                            if fl > 0.0 {
                                for offset in 0..dof_len {
                                    let d = va + offset;
                                    scratch.dm_row_dofs.push([d, 0, 0]);
                                    scratch.dm_row_jacs.push([1.0, 0.0, 0.0]);
                                    scratch.dm_row_lens.push(1);
                                    scratch.dm_row_meta.push(DmRowMeta {
                                        reference_accel: -scratch.v_sub[d] / h,
                                        resistance: RIGID_CONSTRAINT_RESISTANCE,
                                        is_unilateral: false,
                                        force_lower: -fl,
                                        force_upper: fl,
                                        friction_dof: Some(d),
                                    });
                                }
                            }
                        }

                        let nc = scratch.dm_row_meta.len();
                        let metric_ws = scratch
                            .metric_ws
                            .as_mut()
                            .expect("DiscreteMetricWorkspace present under DiscreteMetric");
                        if nc > max_constraint_rows {
                            return Err(DiscreteMetricError::CapacityExceeded {
                                field: "constraints",
                                required: nc,
                                capacity: max_constraint_rows,
                            }
                            .into());
                        }
                        let _ = metric_ws.ensure_constraint_capacity(nc, max_constraint_rows)?;
                        // Build CompliantConstraintRow slice without heap allocation when nc <= 64.
                        const STACK_ROWS: usize = 64;
                        let dm_receipt = if nc <= STACK_ROWS {
                            let dummy = CompliantConstraintRow {
                                dof_indices: &[],
                                jacobian: &[],
                                reference_accel: 0.0,
                                resistance: 1.0,
                                stiffness: 0.0,
                                damping: 0.0,
                                impedance: MAX_IMPEDANCE,
                                timeconst: 0.0,
                                min_resistance: RIGID_CONSTRAINT_RESISTANCE,
                                is_unilateral: false,
                                force_lower: 0.0,
                                force_upper: 0.0,
                            };
                            let mut rows = [dummy; STACK_ROWS];
                            for i in 0..nc {
                                let len = scratch.dm_row_lens[i];
                                let m = scratch.dm_row_meta[i];
                                rows[i] = CompliantConstraintRow {
                                    dof_indices: &scratch.dm_row_dofs[i][..len],
                                    jacobian: &scratch.dm_row_jacs[i][..len],
                                    reference_accel: m.reference_accel,
                                    resistance: m.resistance,
                                    stiffness: 0.0,
                                    damping: 0.0,
                                    impedance: MAX_IMPEDANCE,
                                    timeconst: 0.0,
                                    min_resistance: RIGID_CONSTRAINT_RESISTANCE,
                                    is_unilateral: m.is_unilateral,
                                    force_lower: m.force_lower,
                                    force_upper: m.force_upper,
                                };
                            }
                            if sub_idx == 0 {
                                if self.config.warmstart_len > 0 {
                                    metric_ws.seed_constraint_warmstart_from_slice(
                                        &old.warmstart,
                                        &rows[..nc],
                                    );
                                } else {
                                    metric_ws.reset_constraint_warmstart();
                                }
                            }
                            let dm_inputs = DiscreteMetricInputs {
                                timestep: h,
                                integrator: ArticulatedIntegrator::DiscreteMetric,
                                qfrc_applied: &scratch.tau_port,
                                qfrc_bias: &scratch.dm_bias,
                                qfrc_passive_other: &scratch.dm_zeros,
                                qfrc_act_other: &scratch.dm_zeros,
                                passive_stiffness: &scratch.dm_p_stiff,
                                passive_displacement: &scratch.dm_p_disp,
                                passive_damping: &scratch.dm_p_damp,
                                act_stiffness: &scratch.dm_zeros,
                                act_displacement: &scratch.dm_zeros,
                                act_damping: &scratch.dm_zeros,
                                cross_couplings: &[],
                                constraints: &rows[..nc],
                                tree_awake: None,
                                refsafe_enabled: refsafe,
                                constraint_tolerance: tolerance,
                            };
                            step_discrete_metric_into(
                                &self.model,
                                &scratch.q_sub,
                                &scratch.v_sub,
                                &dm_inputs,
                                &mut scratch.workspace,
                                metric_ws,
                                &mut scratch.q_stage,
                                &mut scratch.v_stage,
                            )?
                        } else {
                            let mut rows = Vec::with_capacity(nc);
                            for i in 0..nc {
                                let len = scratch.dm_row_lens[i];
                                let m = scratch.dm_row_meta[i];
                                rows.push(CompliantConstraintRow {
                                    dof_indices: &scratch.dm_row_dofs[i][..len],
                                    jacobian: &scratch.dm_row_jacs[i][..len],
                                    reference_accel: m.reference_accel,
                                    resistance: m.resistance,
                                    stiffness: 0.0,
                                    damping: 0.0,
                                    impedance: MAX_IMPEDANCE,
                                    timeconst: 0.0,
                                    min_resistance: RIGID_CONSTRAINT_RESISTANCE,
                                    is_unilateral: m.is_unilateral,
                                    force_lower: m.force_lower,
                                    force_upper: m.force_upper,
                                });
                            }
                            if sub_idx == 0 {
                                if self.config.warmstart_len > 0 {
                                    metric_ws
                                        .seed_constraint_warmstart_from_slice(&old.warmstart, &rows);
                                } else {
                                    metric_ws.reset_constraint_warmstart();
                                }
                            }
                            let dm_inputs = DiscreteMetricInputs {
                                timestep: h,
                                integrator: ArticulatedIntegrator::DiscreteMetric,
                                qfrc_applied: &scratch.tau_port,
                                qfrc_bias: &scratch.dm_bias,
                                qfrc_passive_other: &scratch.dm_zeros,
                                qfrc_act_other: &scratch.dm_zeros,
                                passive_stiffness: &scratch.dm_p_stiff,
                                passive_displacement: &scratch.dm_p_disp,
                                passive_damping: &scratch.dm_p_damp,
                                act_stiffness: &scratch.dm_zeros,
                                act_displacement: &scratch.dm_zeros,
                                act_damping: &scratch.dm_zeros,
                                cross_couplings: &[],
                                constraints: &rows,
                                tree_awake: None,
                                refsafe_enabled: refsafe,
                                constraint_tolerance: tolerance,
                            };
                            step_discrete_metric_into(
                                &self.model,
                                &scratch.q_sub,
                                &scratch.v_sub,
                                &dm_inputs,
                                &mut scratch.workspace,
                                metric_ws,
                                &mut scratch.q_stage,
                                &mut scratch.v_stage,
                            )?
                        };

                        max_residual = max_residual.max(dm_receipt.constraint_residual);
                        let mut fl_diss_j = 0.0_f64;
                        if nc > 0 {
                            let forces = metric_ws.constraint_forces(nc);
                            for (i, meta) in scratch.dm_row_meta.iter().enumerate() {
                                if let Some(d) = meta.friction_dof {
                                    fl_diss_j += (-forces[i] * scratch.v_stage[d] * h).max(0.0);
                                }
                            }
                        }
                        dissipated_dd = dissipated_dd
                            + Dd::from_f64(dm_receipt.energy.physical_dissipation_j.max(0.0))
                            + Dd::from_f64(fl_diss_j);

                        scratch.q_sub.copy_from_slice(&scratch.q_stage);
                        scratch.v_sub.copy_from_slice(&scratch.v_stage);
                        for d in 0..nv {
                            scratch.v_avg_accum[d] += scratch.v_sub[d];
                        }
                        if has_wrenches {
                            let kin = forward_kinematics_into(
                                &self.model,
                                self.config.base,
                                &scratch.q_sub,
                                &scratch.v_sub,
                                &mut scratch.workspace,
                            )?;
                            for l in 0..nlink {
                                let tw = kin.body_twist[l];
                                scratch.twist_ang_accum[l] =
                                    scratch.twist_ang_accum[l] + tw.angular;
                                scratch.twist_lin_accum[l] =
                                    scratch.twist_lin_accum[l] + tw.linear;
                            }
                        }
                    }
                    if self.config.warmstart_len > 0 {
                        let metric_ws = scratch
                            .metric_ws
                            .as_ref()
                            .expect("DiscreteMetricWorkspace present under DiscreteMetric");
                        metric_ws.export_constraint_warmstart_to_slice(&mut new.warmstart);
                    }
                }
            }
        }

        // Write final configuration/velocity and enforce end-of-step invariants.
        new.qpos.copy_from_slice(&scratch.q_sub);
        new.qvel.copy_from_slice(&scratch.v_sub);
        check_slice_finite(&new.qpos, "new.qpos")?;
        check_slice_finite(&new.qvel, "new.qvel")?;
        let (e_new_dd, terms_new) =
            self.stored_energy_dd(&new.qpos, &new.qvel, &mut scratch.workspace)?;

        let inv_sub = 1.0 / (substeps as f64);
        let mut mech_work_dd = Dd::ZERO;
        let mut paired_abs_j = 0.0_f64;

        for desc in &self.joint_ports {
            for k in 0..desc.width {
                let v_mean = canon_zero(scratch.v_avg_accum[desc.dof_start + k] * inv_sub);
                outputs[desc.out_start + k] = v_mean;
                let eff = inputs[desc.in_start + k];
                let w_j = Dd::from_f64(dt_s) * (Dd::from_f64(eff) * Dd::from_f64(v_mean));
                mech_work_dd = mech_work_dd + w_j;
                paired_abs_j += (dt_s * eff * v_mean).abs();
            }
        }
        for desc in &self.body_wrench_ports {
            let ang = scratch.twist_ang_accum[desc.link].scale(inv_sub);
            let lin = scratch.twist_lin_accum[desc.link].scale(inv_sub);
            let ang_arr = [canon_zero(ang.x), canon_zero(ang.y), canon_zero(ang.z)];
            let lin_arr = [canon_zero(lin.x), canon_zero(lin.y), canon_zero(lin.z)];
            for k in 0..3 {
                outputs[desc.torque_out + k] = ang_arr[k];
                let t_in = inputs[desc.torque_in + k];
                mech_work_dd = mech_work_dd
                    + Dd::from_f64(dt_s) * (Dd::from_f64(t_in) * Dd::from_f64(ang_arr[k]));
                paired_abs_j += (dt_s * t_in * ang_arr[k]).abs();

                outputs[desc.force_out + k] = lin_arr[k];
                let f_in = inputs[desc.force_in + k];
                mech_work_dd = mech_work_dd
                    + Dd::from_f64(dt_s) * (Dd::from_f64(f_in) * Dd::from_f64(lin_arr[k]));
                paired_abs_j += (dt_s * f_in * lin_arr[k]).abs();
            }
        }

        let dissipated_j = dissipated_dd.to_f64().max(0.0);
        let q_dot_in = if dissipated_j == 0.0 {
            0.0
        } else {
            canon_zero(-dissipated_j / dt_s)
        };
        outputs[self.heat_out] = q_dot_in;
        let heat_in_dd = Dd::from_f64(dt_s) * Dd::from_f64(q_dot_in);
        paired_abs_j += (dt_s * q_dot_in).abs();

        if self.qpos_port_index.is_some() {
            outputs[self.qpos_out..self.qpos_out + nq].copy_from_slice(&new.qpos);
        }
        if self.qvel_port_index.is_some() {
            outputs[self.qvel_out..self.qvel_out + nv].copy_from_slice(&new.qvel);
        }
        check_slice_finite(outputs, "outputs")?;

        let stored_change_dd = e_new_dd - e_old_dd;
        let stored_change_j = canon_zero(stored_change_dd.to_f64());
        let port_energy_dd = mech_work_dd + heat_in_dd;
        let numerical_loss_j = canon_zero((port_energy_dd - stored_change_dd).to_f64());
        let entropy_generated_j_per_k = if dissipated_j == 0.0 {
            0.0
        } else {
            dissipated_j / t_heat_k
        };
        if !stored_change_j.is_finite()
            || !numerical_loss_j.is_finite()
            || !dissipated_j.is_finite()
            || !entropy_generated_j_per_k.is_finite()
        {
            return Err(ArticulatedTreeError::NonFinite { field: "receipt" });
        }

        let scale_j = paired_abs_j
            + terms_old
            + terms_new
            + stored_change_j.abs()
            + dissipated_j
            + numerical_loss_j.abs();
        let energy_tolerance_j = ENERGY_TOL_ULPS * f64::EPSILON * scale_j + f64::MIN_POSITIVE;

        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j,
            numerical_loss_j,
            entropy_generated_j_per_k,
            energy_tolerance_j,
            residual: max_residual,
            tolerance: receipt_tolerance,
        }))
    }
}

impl PortTangent for ArticulatedTreeComponent {
    #[allow(clippy::too_many_lines)]
    fn jvp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        if !matches!(self.config.integrator, ArticulatedTreeIntegrator::Rkmk4) {
            return Err(ArticulatedTreeError::InvalidConfig {
                field: "integrator",
                detail: "PortTangent requires Rkmk4 integrator",
            });
        }
        if d_inputs.len() != self.total_in {
            return Err(ArticulatedTreeError::SliceLength {
                vector: "d_inputs",
                expected: self.total_in,
                actual: d_inputs.len(),
            });
        }
        if d_outputs.len() != self.total_out {
            return Err(ArticulatedTreeError::SliceLength {
                vector: "d_outputs",
                expected: self.total_out,
                actual: d_outputs.len(),
            });
        }
        check_slice_finite(d_inputs, "d_inputs")?;
        d_outputs.fill(0.0);

        let nv = self.model.dof_count();
        let nlink = self.model.link_count();
        let lin = self.build_linearized_step(old, dt_s, inputs, cx)?;
        if nv == 0 {
            return Ok(());
        }

        let mut d_tau = vec![0.0; nv];
        for desc in &self.joint_ports {
            d_tau[desc.dof_start..desc.dof_start + desc.width]
                .copy_from_slice(&d_inputs[desc.in_start..desc.in_start + desc.width]);
        }
        let has_wrenches = !self.body_wrench_ports.is_empty();
        let mut d_w = vec![0.0; if has_wrenches { 6 * nlink } else { 0 }];
        for desc in &self.body_wrench_ports {
            let base = 6 * desc.link;
            d_w[base..base + 3].copy_from_slice(&d_inputs[desc.torque_in..desc.torque_in + 3]);
            d_w[base + 3..base + 6].copy_from_slice(&d_inputs[desc.force_in..desc.force_in + 3]);
        }

        let h = lin.h;
        let mut dq_cur = vec![0.0; nv];
        let mut dv_cur = vec![0.0; nv];
        let mut dv_avg_accum = vec![0.0; nv];
        let mut dtw_accum = vec![0.0; if has_wrenches { 6 * nlink } else { 0 }];
        let mut dp_accum = 0.0_f64;

        let mut rhs = vec![0.0; nv];
        for sub in &lin.substeps {
            let mut du_s = [vec![0.0; nv], vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]];
            let mut dk_u = [vec![0.0; nv], vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]];
            let mut dv_s = [vec![0.0; nv], vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]];
            let mut da_s = [vec![0.0; nv], vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]];
            let mut dq_stage = vec![0.0; nv];

            for s in 0..4 {
                match s {
                    0 => {
                        dv_s[0].copy_from_slice(&dv_cur);
                    }
                    1 => {
                        for d in 0..nv {
                            du_s[1][d] = 0.5 * h * dk_u[0][d];
                            dv_s[1][d] = dv_cur[d] + 0.5 * h * da_s[0][d];
                        }
                    }
                    2 => {
                        for d in 0..nv {
                            du_s[2][d] = 0.5 * h * dk_u[1][d];
                            dv_s[2][d] = dv_cur[d] + 0.5 * h * da_s[1][d];
                        }
                    }
                    _ => {
                        for d in 0..nv {
                            du_s[3][d] = h * dk_u[2][d];
                            dv_s[3][d] = dv_cur[d] + h * da_s[2][d];
                        }
                    }
                }
                let st = &sub.stages[s];
                compose_tangent_fwd(
                    &dq_cur,
                    &du_s[s],
                    &st.dq_from_q0,
                    &st.dq_from_u,
                    &mut dq_stage,
                );
                dexpinv_tangent_fwd(&du_s[s], &dv_s[s], &st.rot_blocks, &mut dk_u[s]);

                rhs.copy_from_slice(&d_tau);
                if has_wrenches {
                    for r in 0..6 * nlink {
                        let wv = d_w[r];
                        let row_off = r * nv;
                        for j in 0..nv {
                            rhs[j] += st.j_body[row_off + j] * wv;
                        }
                    }
                }
                for i in 0..nv {
                    let row = i * nv;
                    let mut acc = 0.0;
                    for j in 0..nv {
                        acc += st.a_mat[row + j] * dq_stage[j] + st.b_mat[row + j] * dv_s[s][j];
                    }
                    rhs[i] -= acc;
                }
                st.factor
                    .as_ref()
                    .expect("factor present when nv > 0")
                    .solve_into(&rhs, &mut da_s[s])?;

                let w_s = RK4_WEIGHTS[s];
                for d in 0..nv {
                    dv_avg_accum[d] += w_s * dv_s[s][d];
                    dp_accum += w_s * st.dp_dv[d] * dv_s[s][d];
                }
                if has_wrenches {
                    for r in 0..6 * nlink {
                        let row = r * nv;
                        let mut dtw = 0.0;
                        for j in 0..nv {
                            dtw += st.j_body[row + j] * dv_s[s][j]
                                + st.dtwist_dq[row + j] * dq_stage[j];
                        }
                        dtw_accum[r] += w_s * dtw;
                    }
                }
            }

            let mut du_end = vec![0.0; nv];
            for d in 0..nv {
                du_end[d] = h
                    * (RK4_WEIGHTS[0] * dk_u[0][d]
                        + RK4_WEIGHTS[1] * dk_u[1][d]
                        + RK4_WEIGHTS[2] * dk_u[2][d]
                        + RK4_WEIGHTS[3] * dk_u[3][d]);
                dv_cur[d] += h
                    * (RK4_WEIGHTS[0] * da_s[0][d]
                        + RK4_WEIGHTS[1] * da_s[1][d]
                        + RK4_WEIGHTS[2] * da_s[2][d]
                        + RK4_WEIGHTS[3] * da_s[3][d]);
            }
            let mut dq_next = vec![0.0; nv];
            compose_tangent_fwd(
                &dq_cur,
                &du_end,
                &sub.end_from_q0,
                &sub.end_from_u,
                &mut dq_next,
            );
            dq_cur = dq_next;
        }

        let inv_sub = lin.inv_substeps;
        for desc in &self.joint_ports {
            for k in 0..desc.width {
                d_outputs[desc.out_start + k] = dv_avg_accum[desc.dof_start + k] * inv_sub;
            }
        }
        for desc in &self.body_wrench_ports {
            let base = 6 * desc.link;
            for k in 0..3 {
                d_outputs[desc.torque_out + k] = dtw_accum[base + k] * inv_sub;
                d_outputs[desc.force_out + k] = dtw_accum[base + 3 + k] * inv_sub;
            }
        }
        // q_dot_in = -dissipated_j / dt_s = -(sum_sub h * p_avg) / (substeps * h) = -dp_accum * inv_sub
        d_outputs[self.heat_out] = -dp_accum * inv_sub;

        if self.qpos_port_index.is_some() {
            let q_out = &mut d_outputs[self.qpos_out..self.qpos_out + self.model.qpos_count()];
            for (link_idx, link) in self.model.links().iter().enumerate() {
                let (Some(qa), Some(va)) = (
                    self.model.qpos_adr(link_idx),
                    self.model.dof_index(link_idx),
                ) else {
                    continue;
                };
                match link.joint().kind() {
                    JointKind::Fixed | JointKind::Ball => {}
                    JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                        q_out[qa] = dq_cur[va];
                    }
                    JointKind::Free => {
                        q_out[qa] = dq_cur[va];
                        q_out[qa + 1] = dq_cur[va + 1];
                        q_out[qa + 2] = dq_cur[va + 2];
                    }
                }
            }
            for blk in &lin.qpos_jac_blocks {
                for r in 0..4 {
                    q_out[blk.q_rot + r] = blk.cols[0][r] * dq_cur[blk.v_rot]
                        + blk.cols[1][r] * dq_cur[blk.v_rot + 1]
                        + blk.cols[2][r] * dq_cur[blk.v_rot + 2];
                }
            }
        }
        if self.qvel_port_index.is_some() {
            d_outputs[self.qvel_out..self.qvel_out + nv].copy_from_slice(&dv_cur);
        }
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn vjp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        if !matches!(self.config.integrator, ArticulatedTreeIntegrator::Rkmk4) {
            return Err(ArticulatedTreeError::InvalidConfig {
                field: "integrator",
                detail: "PortTangent requires Rkmk4 integrator",
            });
        }
        if bar_outputs.len() != self.total_out {
            return Err(ArticulatedTreeError::SliceLength {
                vector: "bar_outputs",
                expected: self.total_out,
                actual: bar_outputs.len(),
            });
        }
        if bar_inputs.len() != self.total_in {
            return Err(ArticulatedTreeError::SliceLength {
                vector: "bar_inputs",
                expected: self.total_in,
                actual: bar_inputs.len(),
            });
        }
        check_slice_finite(bar_outputs, "bar_outputs")?;
        bar_inputs.fill(0.0);

        let nv = self.model.dof_count();
        let nlink = self.model.link_count();
        let lin = self.build_linearized_step(old, dt_s, inputs, cx)?;
        if nv == 0 {
            return Ok(());
        }

        let inv_sub = lin.inv_substeps;
        let has_wrenches = !self.body_wrench_ports.is_empty();
        let mut bar_dv_avg = vec![0.0; nv];
        for desc in &self.joint_ports {
            for k in 0..desc.width {
                bar_dv_avg[desc.dof_start + k] += bar_outputs[desc.out_start + k] * inv_sub;
            }
        }
        let mut bar_dtw = vec![0.0; if has_wrenches { 6 * nlink } else { 0 }];
        for desc in &self.body_wrench_ports {
            let base = 6 * desc.link;
            for k in 0..3 {
                bar_dtw[base + k] += bar_outputs[desc.torque_out + k] * inv_sub;
                bar_dtw[base + 3 + k] += bar_outputs[desc.force_out + k] * inv_sub;
            }
        }
        let bar_dp = -bar_outputs[self.heat_out] * inv_sub;

        let mut bar_q_cur = vec![0.0; nv];
        if self.qpos_port_index.is_some() {
            let bq = &bar_outputs[self.qpos_out..self.qpos_out + self.model.qpos_count()];
            for (link_idx, link) in self.model.links().iter().enumerate() {
                let (Some(qa), Some(va)) = (
                    self.model.qpos_adr(link_idx),
                    self.model.dof_index(link_idx),
                ) else {
                    continue;
                };
                match link.joint().kind() {
                    JointKind::Fixed | JointKind::Ball => {}
                    JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                        bar_q_cur[va] += bq[qa];
                    }
                    JointKind::Free => {
                        bar_q_cur[va] += bq[qa];
                        bar_q_cur[va + 1] += bq[qa + 1];
                        bar_q_cur[va + 2] += bq[qa + 2];
                    }
                }
            }
            for blk in &lin.qpos_jac_blocks {
                for axis in 0..3 {
                    let mut sum = 0.0;
                    for r in 0..4 {
                        sum += blk.cols[axis][r] * bq[blk.q_rot + r];
                    }
                    bar_q_cur[blk.v_rot + axis] += sum;
                }
            }
        }

        let mut bar_v_cur = vec![0.0; nv];
        if self.qvel_port_index.is_some() {
            bar_v_cur.copy_from_slice(&bar_outputs[self.qvel_out..self.qvel_out + nv]);
        }

        let h = lin.h;
        let mut bar_tau = vec![0.0; nv];
        let mut bar_w = vec![0.0; if has_wrenches { 6 * nlink } else { 0 }];
        let mut bar_rhs = vec![0.0; nv];

        for sub in lin.substeps.iter().rev() {
            let mut bar_q_prev = vec![0.0; nv];
            let mut bar_u_end = vec![0.0; nv];
            compose_tangent_adj(
                &bar_q_cur,
                &sub.end_from_q0,
                &sub.end_from_u,
                &mut bar_q_prev,
                &mut bar_u_end,
            );
            let mut bar_v_prev = bar_v_cur.clone();

            let mut bar_ku = [vec![0.0; nv], vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]];
            let mut bar_a = [vec![0.0; nv], vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]];
            let mut bar_u = [vec![0.0; nv], vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]];
            let mut bar_v = [vec![0.0; nv], vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]];

            for s in 0..4 {
                let w_s = RK4_WEIGHTS[s];
                for d in 0..nv {
                    bar_ku[s][d] = h * w_s * bar_u_end[d];
                    bar_a[s][d] = h * w_s * bar_v_cur[d];
                }
            }

            let mut bar_q_stage = vec![0.0; nv];
            for s in (0..4).rev() {
                let st = &sub.stages[s];
                let w_s = RK4_WEIGHTS[s];
                bar_q_stage.fill(0.0);

                if has_wrenches {
                    for r in 0..6 * nlink {
                        let bw = w_s * bar_dtw[r];
                        let row = r * nv;
                        for j in 0..nv {
                            bar_v[s][j] += st.j_body[row + j] * bw;
                            bar_q_stage[j] += st.dtwist_dq[row + j] * bw;
                        }
                    }
                }
                for d in 0..nv {
                    bar_v[s][d] += w_s * (bar_dv_avg[d] + bar_dp * st.dp_dv[d]);
                }

                // Adjoint of M_s * da_s = rhs_s (M_s is symmetric SPD).
                st.factor
                    .as_ref()
                    .expect("factor present when nv > 0")
                    .solve_into(&bar_a[s], &mut bar_rhs)?;
                for d in 0..nv {
                    bar_tau[d] += bar_rhs[d];
                }
                if has_wrenches {
                    for r in 0..6 * nlink {
                        let row = r * nv;
                        let mut acc = 0.0;
                        for j in 0..nv {
                            acc += st.j_body[row + j] * bar_rhs[j];
                        }
                        bar_w[r] += acc;
                    }
                }
                for i in 0..nv {
                    let bi = bar_rhs[i];
                    let row = i * nv;
                    for j in 0..nv {
                        bar_q_stage[j] -= st.a_mat[row + j] * bi;
                        bar_v[s][j] -= st.b_mat[row + j] * bi;
                    }
                }

                dexpinv_tangent_adj(&bar_ku[s], &st.rot_blocks, &mut bar_u[s], &mut bar_v[s]);
                compose_tangent_adj(
                    &bar_q_stage,
                    &st.dq_from_q0,
                    &st.dq_from_u,
                    &mut bar_q_prev,
                    &mut bar_u[s],
                );

                match s {
                    3 => {
                        for d in 0..nv {
                            bar_ku[2][d] += h * bar_u[3][d];
                            bar_v_prev[d] += bar_v[3][d];
                            bar_a[2][d] += h * bar_v[3][d];
                        }
                    }
                    2 => {
                        for d in 0..nv {
                            bar_ku[1][d] += 0.5 * h * bar_u[2][d];
                            bar_v_prev[d] += bar_v[2][d];
                            bar_a[1][d] += 0.5 * h * bar_v[2][d];
                        }
                    }
                    1 => {
                        for d in 0..nv {
                            bar_ku[0][d] += 0.5 * h * bar_u[1][d];
                            bar_v_prev[d] += bar_v[1][d];
                            bar_a[0][d] += 0.5 * h * bar_v[1][d];
                        }
                    }
                    _ => {
                        for d in 0..nv {
                            bar_v_prev[d] += bar_v[0][d];
                        }
                    }
                }
            }

            bar_q_cur = bar_q_prev;
            bar_v_cur = bar_v_prev;
        }

        for desc in &self.joint_ports {
            bar_inputs[desc.in_start..desc.in_start + desc.width]
                .copy_from_slice(&bar_tau[desc.dof_start..desc.dof_start + desc.width]);
        }
        for desc in &self.body_wrench_ports {
            let base = 6 * desc.link;
            bar_inputs[desc.torque_in..desc.torque_in + 3].copy_from_slice(&bar_w[base..base + 3]);
            bar_inputs[desc.force_in..desc.force_in + 3]
                .copy_from_slice(&bar_w[base + 3..base + 6]);
        }
        // Output ports are independent of heat sink temperature T_K.
        bar_inputs[self.heat_in] = 0.0;
        Ok(())
    }
}

fn copy_slice_in_place<T: Copy>(dst: &mut Vec<T>, src: &[T]) {
    dst.clear();
    dst.extend_from_slice(src);
}

fn canon_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

fn canon_bits(x: f64) -> u64 {
    canon_zero(x).to_bits()
}

fn push_vec3_canon(v: Vec3, words: &mut Vec<u64>) {
    words.push(canon_bits(v.x));
    words.push(canon_bits(v.y));
    words.push(canon_bits(v.z));
}

fn push_quat_canon(q: Quat, words: &mut Vec<u64>) {
    words.push(canon_bits(q.w));
    words.push(canon_bits(q.x));
    words.push(canon_bits(q.y));
    words.push(canon_bits(q.z));
}

fn push_se3_canon(pose: Se3, words: &mut Vec<u64>) {
    push_quat_canon(*pose.rotation().as_quat(), words);
    push_vec3_canon(pose.translation(), words);
}

fn push_twist_canon(tw: Twist, words: &mut Vec<u64>) {
    push_vec3_canon(tw.angular, words);
    push_vec3_canon(tw.linear, words);
}

fn check_state_len(
    field: &'static str,
    actual: usize,
    expected: usize,
) -> Result<(), ArticulatedTreeError> {
    if actual != expected {
        return Err(ArticulatedTreeError::StateLength {
            field,
            expected,
            actual,
        });
    }
    Ok(())
}

fn check_slice_finite(slice: &[f64], field: &'static str) -> Result<(), ArticulatedTreeError> {
    if slice.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(ArticulatedTreeError::NonFinite { field })
    }
}

fn check_vec3_finite(v: Vec3, field: &'static str) -> Result<(), ArticulatedTreeError> {
    if v.x.is_finite() && v.y.is_finite() && v.z.is_finite() {
        Ok(())
    } else {
        Err(ArticulatedTreeError::NonFinite { field })
    }
}

fn check_twist_finite(tw: Twist, field: &'static str) -> Result<(), ArticulatedTreeError> {
    check_vec3_finite(tw.angular, field)?;
    check_vec3_finite(tw.linear, field)
}

fn validate_unit_quat(slice: &[f64]) -> Result<(), ArticulatedTreeError> {
    let q = Quat {
        w: slice[0],
        x: slice[1],
        y: slice[2],
        z: slice[3],
    };
    let norm_sq = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z;
    if !norm_sq.is_finite() || (norm_sq - 1.0).abs() > QUAT_UNIT_TOL {
        return Err(ArticulatedTreeError::Geometry(format!(
            "non-unit quaternion norm_sq = {norm_sq}"
        )));
    }
    let _ =
        So3::try_from_quat(q).map_err(|err| ArticulatedTreeError::Geometry(format!("{err:?}")))?;
    Ok(())
}

fn parse_so3(slice: &[f64]) -> Result<So3, ArticulatedTreeError> {
    let q = Quat {
        w: slice[0],
        x: slice[1],
        y: slice[2],
        z: slice[3],
    };
    So3::try_from_quat(q).map_err(|err| ArticulatedTreeError::Geometry(format!("{err:?}")))
}

fn canonical_quat_array(q: Quat) -> Result<[f64; 4], ArticulatedTreeError> {
    let n = det::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    if !n.is_finite() || n == 0.0 {
        return Err(ArticulatedTreeError::NonFinite { field: "quat" });
    }
    let inv = 1.0 / n;
    let mut arr = [q.w * inv, q.x * inv, q.y * inv, q.z * inv];
    let mut flip = false;
    for &c in &arr {
        if c > 0.0 {
            break;
        }
        if c < 0.0 {
            flip = true;
            break;
        }
    }
    for c in &mut arr {
        if flip {
            *c = -*c;
        }
        *c = canon_zero(*c);
    }
    Ok(arr)
}

fn quat_spring_diff(q_slice: &[f64], q_ref: Quat) -> Result<Vec3, ArticulatedTreeError> {
    let q_cur = parse_so3(q_slice)?;
    let rel = q_ref.conjugate() * *q_cur.as_quat();
    let arr = canonical_quat_array(rel)?;
    let so3 = parse_so3(&arr)?;
    Ok(so3.log().angular)
}

/// Right-trivialized inverse differential of `exp` on `SO(3)`:
/// for `q(t) = q0 * exp(u(t))` with body angular velocity `omega` (`q_dot = q * omega^`),
/// `u_dot = dexpinv_so3_right(u, omega) = omega + 0.5 (u x omega) + c(||u||) (u x (u x omega))`.
fn dexpinv_so3_right(u: Vec3, omega: Vec3) -> Vec3 {
    let theta2 = u.dot(u);
    let c = if theta2 < SMALL_ANGLE_RAD * SMALL_ANGLE_RAD {
        let theta4 = theta2 * theta2;
        (1.0 / 12.0) + theta2 / 720.0 + theta4 / 30_240.0
    } else {
        let theta = det::sqrt(theta2);
        let half = 0.5 * theta;
        let sin_h = det::sin(half);
        let cos_h = det::cos(half);
        (1.0 - half * cos_h / sin_h) / theta2
    };
    let uxw = u.cross(omega);
    let uxuxw = u.cross(uxw);
    omega + uxw.scale(0.5) + uxuxw.scale(c)
}

/// Right-trivialized differential of `exp` on `SO(3)`:
/// inverse of [`dexpinv_so3_right`], mapping `du` to `exp(-u) d(exp(u))`.
fn dexp_so3_right(u: Vec3, du: Vec3) -> Vec3 {
    let theta2 = u.dot(u);
    let (a, b) = if theta2 < SMALL_ANGLE_RAD * SMALL_ANGLE_RAD {
        let theta4 = theta2 * theta2;
        (
            0.5 - theta2 / 24.0 + theta4 / 720.0,
            (1.0 / 6.0) - theta2 / 120.0 + theta4 / 5040.0,
        )
    } else {
        let theta = det::sqrt(theta2);
        (
            (1.0 - det::cos(theta)) / theta2,
            (theta - det::sin(theta)) / (theta2 * theta),
        )
    };
    let uxd = u.cross(du);
    let uxuxd = u.cross(uxd);
    du + uxd.scale(-a) + uxuxd.scale(b)
}

fn mat3_accum(m: &[f64; 9], x: &[f64], out: &mut [f64]) {
    for r in 0..3 {
        let row = 3 * r;
        out[r] += m[row] * x[0] + m[row + 1] * x[1] + m[row + 2] * x[2];
    }
}

fn mat3_t_accum(m: &[f64; 9], y: &[f64], out: &mut [f64]) {
    for c in 0..3 {
        out[c] += m[c] * y[0] + m[3 + c] * y[1] + m[6 + c] * y[2];
    }
}

fn in_rot_blocks(index: usize, blocks: &[RotMat3Block]) -> bool {
    blocks
        .iter()
        .any(|blk| index >= blk.v_rot && index < blk.v_rot + 3)
}

fn in_dexpinv_blocks(index: usize, blocks: &[RotDexpinvBlock]) -> bool {
    blocks
        .iter()
        .any(|blk| index >= blk.v_rot && index < blk.v_rot + 3)
}

fn compose_tangent_fwd(
    dq0: &[f64],
    du: &[f64],
    from_q0: &[RotMat3Block],
    from_u: &[RotMat3Block],
    out: &mut [f64],
) {
    for i in 0..out.len() {
        out[i] = dq0[i] + du[i];
    }
    for (bq, bu) in from_q0.iter().zip(from_u) {
        let s = bq.v_rot;
        out[s] = 0.0;
        out[s + 1] = 0.0;
        out[s + 2] = 0.0;
        mat3_accum(&bq.m, &dq0[s..s + 3], &mut out[s..s + 3]);
        mat3_accum(&bu.m, &du[s..s + 3], &mut out[s..s + 3]);
    }
}

fn compose_tangent_adj(
    bar_out: &[f64],
    from_q0: &[RotMat3Block],
    from_u: &[RotMat3Block],
    bar_dq0: &mut [f64],
    bar_du: &mut [f64],
) {
    if from_q0.is_empty() {
        for i in 0..bar_out.len() {
            bar_dq0[i] += bar_out[i];
            bar_du[i] += bar_out[i];
        }
        return;
    }
    for i in 0..bar_out.len() {
        if !in_rot_blocks(i, from_q0) {
            bar_dq0[i] += bar_out[i];
            bar_du[i] += bar_out[i];
        }
    }
    for (bq, bu) in from_q0.iter().zip(from_u) {
        let s = bq.v_rot;
        mat3_t_accum(&bq.m, &bar_out[s..s + 3], &mut bar_dq0[s..s + 3]);
        mat3_t_accum(&bu.m, &bar_out[s..s + 3], &mut bar_du[s..s + 3]);
    }
}

fn dexpinv_tangent_fwd(du: &[f64], dv: &[f64], blocks: &[RotDexpinvBlock], out: &mut [f64]) {
    out.copy_from_slice(dv);
    for blk in blocks {
        let s = blk.v_rot;
        out[s] = 0.0;
        out[s + 1] = 0.0;
        out[s + 2] = 0.0;
        mat3_accum(&blk.du_m, &du[s..s + 3], &mut out[s..s + 3]);
        mat3_accum(&blk.dv_m, &dv[s..s + 3], &mut out[s..s + 3]);
    }
}

fn dexpinv_tangent_adj(
    bar_out: &[f64],
    blocks: &[RotDexpinvBlock],
    bar_du: &mut [f64],
    bar_dv: &mut [f64],
) {
    if blocks.is_empty() {
        for i in 0..bar_out.len() {
            bar_dv[i] += bar_out[i];
        }
        return;
    }
    for i in 0..bar_out.len() {
        if !in_dexpinv_blocks(i, blocks) {
            bar_dv[i] += bar_out[i];
        }
    }
    for blk in blocks {
        let s = blk.v_rot;
        mat3_t_accum(&blk.du_m, &bar_out[s..s + 3], &mut bar_du[s..s + 3]);
        mat3_t_accum(&blk.dv_m, &bar_out[s..s + 3], &mut bar_dv[s..s + 3]);
    }
}

/// Joint descriptor in plain IEEE-754 arrays for downstream
/// lowering crates that do not depend directly on `fs-ga`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ArticulatedJointSpec {
    /// Zero-DoF welded joint.
    Fixed,
    /// Root-only free joint with seven position coordinates (world centroid
    /// translation and unit quaternion) and six velocities (world linear,
    /// then body angular). Scalar joint limits and passive parameters must
    /// be absent/zero; loads enter through the component's power ports.
    Free,
    /// Single-DoF rotational joint about `axis` (normalized internally).
    Revolute {
        /// Joint axis in child body frame.
        axis: [f64; 3],
    },
    /// Single-DoF translational joint along `axis` (normalized internally).
    Prismatic {
        /// Joint axis in child body frame.
        axis: [f64; 3],
    },
    /// Three-DoF spherical joint with unit quaternion `qpos` `[w, x, y, z]` and
    /// body-frame angular velocity `qvel` `[wx, wy, wz]`.
    Ball,
    /// Single-DoF screw joint about/along `axis` with lead `pitch` [m/rad].
    Helical {
        /// Joint axis in child body frame.
        axis: [f64; 3],
        /// Axial translation per radian [m/rad].
        pitch: f64,
    },
}

/// Plain-array specification of one rigid link in topological order.
///
/// Used by assembly lowering (`owners.mbd.articulated-tree`) so `fs-system`
/// constructs validated [`ArticulatedModel`] instances without introducing a
/// direct `fs-ga` dependency.
#[derive(Debug, Clone, PartialEq)]
pub struct ArticulatedLinkSpec {
    /// Stable human-readable link name.
    pub name: String,
    /// Parent link index in topological order (`None` for root-attached link).
    pub parent: Option<usize>,
    /// Joint kind and, for scalar joints, axis.
    pub joint: ArticulatedJointSpec,
    /// Link mass [kg].
    pub mass_kg: f64,
    /// Principal rotational inertia about centroid `[ix, iy, iz]` [kg m^2].
    pub principal_inertia_com: [f64; 3],
    /// Initial world-frame centroid position `[x, y, z]` [m].
    pub initial_position_world: [f64; 3],
    /// Initial world-frame orientation quaternion `[w, x, y, z]`.
    pub initial_orientation_wxyz: [f64; 4],
    /// Initial world-frame centroid linear velocity `[vx, vy, vz]` [m/s].
    pub initial_linear_velocity_world: [f64; 3],
    /// Initial world-frame angular velocity `[wx, wy, wz]` [rad/s].
    pub initial_angular_velocity_world: [f64; 3],
    /// Optional scalar position travel bounds `(lower, upper)` (`[rad]` or `[m]`).
    pub position_limits: Option<(f64, f64)>,
    /// Optional unilateral stop elastic compliance (`> 0`); when `position_limits`
    /// is `Some` and `limit_compliance` is `Some(c)`, activates
    /// [`JointLimitPolicy::UnilateralConstraint`] with margin 0 and compliance `c`.
    pub limit_compliance: Option<f64>,
    /// Linear viscous joint damping (`>= 0`).
    pub damping: f64,
    /// Linear passive joint spring stiffness (`>= 0`).
    pub stiffness: f64,
    /// Passive joint spring rest coordinate.
    pub spring_ref: f64,
    /// Reflected diagonal armature inertia (`>= 0`).
    pub armature: f64,
    /// Dry bearing Coulomb friction bound `tau_loss` (`>= 0`, finite; `[N m]`
    /// for rotational/spherical/helical joints, `[N]` for prismatic joints).
    pub frictionloss: f64,
    /// Conservative passive per-body gravity compensation fraction (`0.0`
    /// default, `1.0` full compensation, finite).
    pub body_gravcomp: f64,
}

/// Build an [`ArticulatedTreeConfig`] with a stationary identity base and
/// uniform world-frame gravity `[gx, gy, gz]` [m/s^2].
#[must_use]
pub fn config_from_gravity_xyz(gravity_world: [f64; 3]) -> ArticulatedTreeConfig {
    ArticulatedTreeConfig::default().with_gravity(Vec3::new(
        gravity_world[0],
        gravity_world[1],
        gravity_world[2],
    ))
}

/// Lower topological [`ArticulatedLinkSpec`] entries into a validated
/// [`ArticulatedModel`] together with exact initial `(qpos, qvel)` coordinates
/// whose forward kinematics reproduce every link's declared initial centroid
/// pose.
///
/// A [`ArticulatedJointSpec::Free`] root uses its centroid as the body origin
/// and an identity zero transform. Its coordinates are
/// `[x_world, y_world, z_world, qw, qx, qy, qz]`; its velocity is the declared
/// world linear velocity followed by the declared world angular velocity
/// rotated into the initial body frame. These coordinates assume the
/// stationary identity base provided by [`config_from_gravity_xyz`].
///
/// # Errors
/// Returns [`ArticulatedTreeError`] if any pose quaternion, axis, mass,
/// inertia, joint parameter, or tree ordering is invalid.
pub fn build_tree_from_link_specs(
    specs: &[ArticulatedLinkSpec],
) -> Result<(Arc<ArticulatedModel>, Vec<f64>, Vec<f64>), ArticulatedTreeError> {
    const DEFAULT_MAX_VEL: f64 = 1.0e6;
    const DEFAULT_MAX_EFFORT: f64 = 1.0e9;

    let mut links = Vec::with_capacity(specs.len());
    let mut world_rot: Vec<So3> = Vec::with_capacity(specs.len());
    let mut world_com: Vec<Vec3> = Vec::with_capacity(specs.len());
    let mut world_lin_vel: Vec<Vec3> = Vec::with_capacity(specs.len());
    let mut world_ang_vel: Vec<Vec3> = Vec::with_capacity(specs.len());
    let mut com_in_link: Vec<Vec3> = Vec::with_capacity(specs.len());
    let mut qpos = Vec::new();
    let mut qvel = Vec::new();

    for spec in specs {
        let q_arr = canonical_quat_array(Quat {
            w: spec.initial_orientation_wxyz[0],
            x: spec.initial_orientation_wxyz[1],
            y: spec.initial_orientation_wxyz[2],
            z: spec.initial_orientation_wxyz[3],
        })?;
        let r_child = parse_so3(&q_arr)?;
        let p_child = Vec3::new(
            spec.initial_position_world[0],
            spec.initial_position_world[1],
            spec.initial_position_world[2],
        );
        let v_child = Vec3::new(
            spec.initial_linear_velocity_world[0],
            spec.initial_linear_velocity_world[1],
            spec.initial_linear_velocity_world[2],
        );
        let w_child = Vec3::new(
            spec.initial_angular_velocity_world[0],
            spec.initial_angular_velocity_world[1],
            spec.initial_angular_velocity_world[2],
        );
        check_vec3_finite(p_child, "link.initial_position_world")?;
        check_vec3_finite(v_child, "link.initial_linear_velocity_world")?;
        check_vec3_finite(w_child, "link.initial_angular_velocity_world")?;

        let (r_parent, p_joint_world, t_zero, v_parent, w_parent) = match spec.parent {
            None => (
                So3::identity(),
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 0.0),
            ),
            Some(p) => {
                if p >= world_rot.len() {
                    return Err(ArticulatedTreeError::InvalidConfig {
                        field: "link.parent",
                        detail: "links must be ordered parent-before-child",
                    });
                }
                let rp = world_rot[p];
                let cp = com_in_link[p];
                let offset_world = rp
                    .rotate(cp)
                    .map_err(|err| ArticulatedTreeError::Geometry(format!("{err:?}")))?;
                let pj = world_com[p] + offset_world;
                (rp, pj, cp.scale(2.0), world_lin_vel[p], world_ang_vel[p])
            }
        };

        let r_rel = r_parent
            .inverse()
            .compose(r_child)
            .map_err(|err| ArticulatedTreeError::Geometry(format!("{err:?}")))?;
        let r_child_inv = r_child.inverse();
        let disp_child = r_child_inv
            .rotate(p_child + p_joint_world.scale(-1.0))
            .map_err(|err| ArticulatedTreeError::Geometry(format!("{err:?}")))?;
        let w_rel_child = r_child_inv
            .rotate(w_child + w_parent.scale(-1.0))
            .map_err(|err| ArticulatedTreeError::Geometry(format!("{err:?}")))?;
        let v_rel_child = r_child_inv
            .rotate(v_child + v_parent.scale(-1.0))
            .map_err(|err| ArticulatedTreeError::Geometry(format!("{err:?}")))?;

        let lim = spec
            .position_limits
            .map(|(lo, hi)| JointLimits::new(lo, hi, DEFAULT_MAX_VEL, DEFAULT_MAX_EFFORT))
            .transpose()?;

        let (mut joint_model, r_zero, c_link) = match spec.joint {
            ArticulatedJointSpec::Fixed => (JointModel::FIXED, r_rel, disp_child),
            ArticulatedJointSpec::Free => {
                if spec.parent.is_some() {
                    return Err(ArticulatedError::NonRootFreeJoint { link: links.len() }.into());
                }
                if spec.position_limits.is_some()
                    || spec.limit_compliance.is_some()
                    || spec.damping != 0.0
                    || spec.stiffness != 0.0
                    || spec.spring_ref != 0.0
                    || spec.armature != 0.0
                    || spec.frictionloss != 0.0
                {
                    return Err(ArticulatedTreeError::InvalidConfig {
                        field: "link.free_joint",
                        detail: "free roots cannot declare scalar limits, compliance, damping, stiffness, rest, armature, or frictionloss",
                    });
                }
                qpos.extend_from_slice(&spec.initial_position_world.map(canon_zero));
                qpos.extend_from_slice(&q_arr);
                qvel.extend_from_slice(&[
                    canon_zero(v_child.x),
                    canon_zero(v_child.y),
                    canon_zero(v_child.z),
                    canon_zero(w_rel_child.x),
                    canon_zero(w_rel_child.y),
                    canon_zero(w_rel_child.z),
                ]);
                (
                    JointModel::free(),
                    So3::identity(),
                    Vec3::new(0.0, 0.0, 0.0),
                )
            }
            ArticulatedJointSpec::Revolute { axis } => {
                let jm = JointModel::revolute(Vec3::new(axis[0], axis[1], axis[2]), lim)?;
                let unit_axis = jm.motion_subspace().angular;
                let q0 = r_rel.log().angular.dot(unit_axis);
                let exp_neg = So3::exp(So3Tangent::new(unit_axis.scale(-q0)))
                    .map_err(|err| ArticulatedTreeError::Geometry(format!("{err:?}")))?;
                let rz = r_rel
                    .compose(exp_neg)
                    .map_err(|err| ArticulatedTreeError::Geometry(format!("{err:?}")))?;
                qpos.push(canon_zero(q0));
                qvel.push(canon_zero(w_rel_child.dot(unit_axis)));
                (jm, rz, disp_child)
            }
            ArticulatedJointSpec::Prismatic { axis } => {
                let jm = JointModel::prismatic(Vec3::new(axis[0], axis[1], axis[2]), lim)?;
                let unit_axis = jm.motion_subspace().linear;
                qpos.push(0.0);
                qvel.push(canon_zero(v_rel_child.dot(unit_axis)));
                (jm, r_rel, disp_child)
            }
            ArticulatedJointSpec::Ball => {
                if spec.spring_ref != 0.0 {
                    return Err(ArticulatedTreeError::InvalidConfig {
                        field: "link.ball_joint",
                        detail: "ball joints do not use scalar spring_ref",
                    });
                }
                let mut jm = JointModel::ball();
                if let Some((lo, hi)) = spec.position_limits {
                    if lo != 0.0 || !hi.is_finite() || hi <= 0.0 {
                        return Err(ArticulatedTreeError::InvalidConfig {
                            field: "link.ball_joint.position_limits",
                            detail: "ball cone limit expects (0.0, max_angle_rad > 0)",
                        });
                    }
                    jm = jm.with_ball_cone_limit(hi)?;
                }
                let q_rel = canonical_quat_array(*r_rel.as_quat())?;
                qpos.extend_from_slice(&q_rel);
                qvel.extend_from_slice(&[
                    canon_zero(w_rel_child.x),
                    canon_zero(w_rel_child.y),
                    canon_zero(w_rel_child.z),
                ]);
                (jm, So3::identity(), disp_child)
            }
            ArticulatedJointSpec::Helical { axis, pitch } => {
                let jm = JointModel::helical(Vec3::new(axis[0], axis[1], axis[2]), pitch, lim)?;
                let unit_axis = jm.motion_subspace().angular;
                let q0 = r_rel.log().angular.dot(unit_axis);
                let exp_neg = So3::exp(So3Tangent::new(unit_axis.scale(-q0)))
                    .map_err(|err| ArticulatedTreeError::Geometry(format!("{err:?}")))?;
                let rz = r_rel
                    .compose(exp_neg)
                    .map_err(|err| ArticulatedTreeError::Geometry(format!("{err:?}")))?;
                let c_adj = disp_child + unit_axis.scale(-pitch * q0);
                qpos.push(canon_zero(q0));
                qvel.push(canon_zero(w_rel_child.dot(unit_axis)));
                (jm, rz, c_adj)
            }
        };

        if joint_model.kind() != JointKind::Fixed {
            if spec.armature != 0.0 {
                joint_model = joint_model.with_armature(spec.armature)?;
            }
            if spec.frictionloss != 0.0 {
                joint_model = joint_model.with_frictionloss(spec.frictionloss)?;
            }
            if spec.damping != 0.0 {
                joint_model = joint_model.with_damping(spec.damping)?;
            }
            if spec.stiffness != 0.0 {
                joint_model = joint_model
                    .with_stiffness(spec.stiffness)?
                    .with_spring_ref(spec.spring_ref)?;
            }
            if spec.position_limits.is_some()
                && let Some(compliance) = spec.limit_compliance
            {
                let policy = JointLimitPolicy::unilateral(0.0, 0.0, compliance)?;
                joint_model = joint_model.with_limit_policy(policy)?;
            }
        }

        let [ix, iy, iz] = spec.principal_inertia_com;
        let inertia = SpatialInertia::new(
            spec.mass_kg,
            c_link,
            Mat3 {
                m: [ix, 0.0, 0.0, 0.0, iy, 0.0, 0.0, 0.0, iz],
            },
        )?;
        let parent_from_child_zero = Se3::from_parts(r_zero, t_zero)
            .map_err(|err| ArticulatedTreeError::Geometry(format!("{err:?}")))?;
        let link = Link::new(
            spec.name.clone(),
            spec.parent,
            parent_from_child_zero,
            joint_model,
            inertia,
        )
        .with_gravcomp(spec.body_gravcomp)?;
        links.push(link);
        world_rot.push(r_child);
        world_com.push(p_child);
        world_lin_vel.push(v_child);
        world_ang_vel.push(w_child);
        com_in_link.push(c_link);
    }

    let model = Arc::new(ArticulatedModel::new(links)?);
    Ok((model, qpos, qvel))
}

fn unilateral_stop_aref_r(
    dist: f64,
    v_n: f64,
    margin: f64,
    restitution: f64,
    compliance: f64,
    jdot_qvel: f64,
    h: f64,
) -> (f64, f64) {
    let inv_h = 1.0 / h;
    let inv_h2 = inv_h * inv_h;
    if compliance > 0.0 {
        let pen = margin - dist;
        let aref = pen * inv_h2 - v_n * inv_h - jdot_qvel;
        let res = (compliance * inv_h2).max(RIGID_CONSTRAINT_RESISTANCE);
        (aref, res)
    } else {
        // Apply Newtonian restitution only when actually at/past the stop
        // (`dist <= margin`); speculative approach (`dist > margin`) arrests
        // cleanly at the stop boundary without bouncing early in mid-air.
        let v_term = if dist <= margin && v_n < 0.0 {
            (1.0 + restitution) * v_n
        } else {
            v_n
        };
        let aref = (-dist) * inv_h2 - v_term * inv_h - jdot_qvel;
        (aref, RIGID_CONSTRAINT_RESISTANCE)
    }
}

/// Evaluate one link's world-frame centroid linear velocity `[m/s]` and angular
/// velocity `[rad/s]` into a caller-owned [`ArticulatedWorkspace`] with zero
/// heap allocations.
#[must_use]
pub fn link_world_velocities_into(
    model: &ArticulatedModel,
    base: BaseState,
    state: &ArticulatedTreeState,
    link: usize,
    workspace: &mut ArticulatedWorkspace,
) -> Option<([f64; 3], [f64; 3])> {
    let link_def = model.links().get(link)?;
    let kin = forward_kinematics_into(model, base, &state.qpos, &state.qvel, workspace).ok()?;
    let tw = kin.body_twist[link];
    let com_vel_body = tw.linear + tw.angular.cross(link_def.inertia().center_of_mass());
    let rot = kin.world_from_link[link].rotation();
    let vel_w = rot.rotate(com_vel_body).ok()?;
    let omega_w = rot.rotate(tw.angular).ok()?;
    Some((
        [vel_w.x, vel_w.y, vel_w.z],
        [omega_w.x, omega_w.y, omega_w.z],
    ))
}

/// Evaluate one link's world-frame centroid linear velocity `[m/s]` and angular
/// velocity `[rad/s]` from an accepted [`ArticulatedTreeState`].
#[must_use]
pub fn link_world_velocities(
    model: &ArticulatedModel,
    base: BaseState,
    state: &ArticulatedTreeState,
    link: usize,
) -> Option<([f64; 3], [f64; 3])> {
    let mut ws = ArticulatedWorkspace::new(model);
    link_world_velocities_into(model, base, state, link, &mut ws)
}
