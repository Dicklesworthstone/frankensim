#![forbid(unsafe_code)]
//! Passive bilateral equality and nonholonomic Pfaffian velocity constraints.
//!
//! Covers MuJoCo-compatible holonomic equality families
//! ([`EqualityConstraint::Connect`], [`EqualityConstraint::Weld`],
//! [`EqualityConstraint::Distance`], [`EqualityConstraint::JointPoly`],
//! [`EqualityConstraint::TendonPoly`]) plus
//! nonholonomic velocity-only Pfaffian rows
//! ([`EqualityConstraint::BodyPointNoSlip`], [`EqualityConstraint::PfaffianRow`])
//! whose position residual `cpos` is identically zero.
//!
//! All storage is dynamically sized behind a caller-supplied row budget
//! (default [`DEFAULT_MAX_EQUALITY_ROWS`] = 256) with zero large stack arrays,
//! runtime [`EqualitySet::eq_active`] toggling, analytical Jacobians `J(q)`,
//! exact acceleration-level bias `Jdot(q, qvel) * qvel`, and sparse CRBA/LDLT
//! Schur-complement acceleration solves.

use super::tendon::{
    CompiledTendon, TendonKind, TendonSpec, TendonWorkspace, evaluate_tendon_with_jdot_into,
};
use super::tree_sparse::{TreeBoundary, TreeSparseFactor, TreeSparseMatrix, crba_into};
use super::workspace::{ArticulatedWorkspace, KinematicsRef};
use super::{
    ArticulatedError, ArticulatedModel, BaseState, forward_dynamics, forward_kinematics,
    integrate_pos, inverse_dynamics, validate_slice, validate_vec3,
};
use fs_ga::{Mat6, Quat, Se3, So3, Twist, Vec3, Wrench};
use fs_math::det;

/// Default caller-budgeted cap on active scalar equality constraint rows.
pub const DEFAULT_MAX_EQUALITY_ROWS: usize = 256;

const DEGENERATE_DISTANCE_TOLERANCE: f64 = 1.0e-12;
const DEGENERATE_DIRECTION_NORM_SQ: f64 = 1.0e-24;
const SCHUR_PIVOT_TOLERANCE: f64 = 1.0e-14;

/// One passive equality or nonholonomic Pfaffian velocity constraint.
#[derive(Debug, Clone, PartialEq)]
pub enum EqualityConstraint {
    /// Three-row spherical point coincidence `pos_a - pos_b = 0` in world frame.
    ///
    /// When `link_b` is `None`, `anchor_b` is interpreted directly in world
    /// coordinates.
    Connect {
        /// First link index.
        link_a: usize,
        /// Material anchor point in `link_a`'s body frame.
        anchor_a: Vec3,
        /// Optional second link index (`None` anchors to the stationary world).
        link_b: Option<usize>,
        /// Anchor point in `link_b`'s body frame, or world coordinates if `None`.
        anchor_b: Vec3,
    },
    /// Six-row rigid frame weld matching MuJoCo `mjEQ_WELD`.
    ///
    /// Positional rows enforce `pos_a - pos_b = 0`. Rotational rows enforce
    /// `s * torquescale * vec(q_b^{-1} * q_a * relpose) = 0`, where `s ∈ {-1, +1}`
    /// selects the canonical positive-scalar double-cover representative so
    /// residuals and Jacobians are invariant under antipodal flips `q -> -q`.
    Weld {
        /// First link index (`q0` in MuJoCo convention).
        link_a: usize,
        /// Material anchor point in `link_a`'s body frame.
        anchor_a: Vec3,
        /// Optional second link index (`q1`; `None` welds to the stationary world).
        link_b: Option<usize>,
        /// Anchor point in `link_b`'s body frame, or world coordinates if `None`.
        anchor_b: Vec3,
        /// Target relative rotation satisfying `q_a * relpose == q_b` at rest.
        relpose: So3,
        /// Positive rotational scaling factor matching MuJoCo `torquescale`.
        torquescale: f64,
    },
    /// One-row Euclidean separation `||pos_a - pos_b|| - length = 0`.
    Distance {
        /// First link index.
        link_a: usize,
        /// Material anchor point in `link_a`'s body frame.
        anchor_a: Vec3,
        /// Optional second link index (`None` measures to a world point).
        link_b: Option<usize>,
        /// Anchor point in `link_b`'s body frame, or world coordinates if `None`.
        anchor_b: Vec3,
        /// Nonnegative target Euclidean distance `[m]`.
        length: f64,
    },
    /// One-row quartic scalar-joint polynomial coupling matching MuJoCo `mjEQ_JOINT`.
    ///
    /// With `link_b = Some(b)` and `dif = q_b - ref1`:
    /// `cpos = (q_a - ref0) - (c0 + c1*dif + c2*dif^2 + c3*dif^3 + c4*dif^4)`.
    /// With `link_b = None`, locks `link_a` at `ref0 + c0`:
    /// `cpos = (q_a - ref0) - c0`.
    JointPoly {
        /// Dependent scalar-joint link index (`obj1`).
        link_a: usize,
        /// Optional independent scalar-joint link index (`obj2`).
        link_b: Option<usize>,
        /// Polynomial coefficients `[c0, c1, c2, c3, c4]`.
        coeffs: [f64; 5],
        /// Reference position `qpos0` for `link_a`.
        ref0: f64,
        /// Reference position `qpos0` for `link_b` (ignored when `link_b` is `None`).
        ref1: f64,
    },
    /// One-row quartic tendon-length polynomial coupling matching MuJoCo `mjEQ_TENDON`.
    ///
    /// With `tendon_b = Some(tb)` and `dif = L_b - ref1`:
    /// `cpos = (L_a - ref0) - (c0 + c1*dif + c2*dif^2 + c3*dif^3 + c4*dif^4)`.
    /// With `tendon_b = None`, locks `tendon_a` at `ref0 + c0`:
    /// `cpos = (L_a - ref0) - c0`.
    ///
    /// Evaluates both `TendonKind::Fixed` and `TendonKind::Spatial` tendons with
    /// analytical Jacobian `J = J_a - dpoly * J_b` and convective acceleration
    /// `Jdot * qvel = Jdot_a * qvel - dpoly * (Jdot_b * qvel) - d2poly * Ldot_b^2`.
    TendonPoly {
        /// Dependent tendon specification (`obj1`).
        tendon_a: Box<TendonSpec>,
        /// Optional independent tendon specification (`obj2`).
        tendon_b: Option<Box<TendonSpec>>,
        /// Polynomial coefficients `[c0, c1, c2, c3, c4]`.
        coeffs: [f64; 5],
        /// Reference length `length0` for `tendon_a` `[m]`.
        ref0: f64,
        /// Reference length `length0` for `tendon_b` `[m]` (ignored when `tendon_b` is `None`).
        ref1: f64,
    },
    /// One-row nonholonomic Pfaffian body-point velocity constraint (`cpos = 0`).
    ///
    /// Enforces `unit(direction_local) · (v_body + omega_body × point_local) = target_velocity`,
    /// modeling wheel lateral no-slip or knife-edge/skate constraints with exact
    /// analytical `J(q)` and `Jdot(q, qvel) * qvel`.
    BodyPointNoSlip {
        /// Link carrying the constrained material point.
        link: usize,
        /// Material point in `link`'s body frame.
        point_local: Vec3,
        /// Nonzero constrained direction in `link`'s body frame (normalized internally).
        direction_local: Vec3,
        /// Desired velocity component along `unit(direction_local)` `[m/s]`.
        target_velocity: f64,
    },
    /// One-row generalized nonholonomic Pfaffian constraint `coefficients · qvel = rhs`
    /// with identically zero position residual (`cpos = 0`, `jdot_qvel = 0`).
    PfaffianRow {
        /// Constant row coefficients in generalized velocity order (length `nv`).
        coefficients: Vec<f64>,
        /// Target velocity right-hand side `b_nh`.
        rhs: f64,
    },
}

impl EqualityConstraint {
    /// Number of scalar rows emitted when this constraint is active.
    #[must_use]
    pub const fn row_count(&self) -> usize {
        match self {
            Self::Connect { .. } => 3,
            Self::Weld { .. } => 6,
            Self::Distance { .. }
            | Self::JointPoly { .. }
            | Self::TendonPoly { .. }
            | Self::BodyPointNoSlip { .. }
            | Self::PfaffianRow { .. } => 1,
        }
    }

    /// Whether this constraint is holonomic (`false` for velocity-only Pfaffian rows).
    #[must_use]
    pub const fn is_holonomic(&self) -> bool {
        !matches!(
            self,
            Self::BodyPointNoSlip { .. } | Self::PfaffianRow { .. }
        )
    }
}

/// Collection of equality constraints with runtime activation flags and an
/// explicit caller-supplied active-row budget.
#[derive(Debug, Clone, PartialEq)]
pub struct EqualitySet {
    constraints: Vec<EqualityConstraint>,
    /// Per-constraint runtime activation flag matching `constraints` length.
    ///
    /// Setting an entry to `false` instantaneously disables its rows without
    /// rebuilding the articulated model.
    pub eq_active: Vec<bool>,
    max_rows: usize,
}

impl EqualitySet {
    /// Create a constraint set with all entries active and the default
    /// [`DEFAULT_MAX_EQUALITY_ROWS`] budget.
    #[must_use]
    pub fn new(constraints: Vec<EqualityConstraint>) -> Self {
        let active = vec![true; constraints.len()];
        Self {
            constraints,
            eq_active: active,
            max_rows: DEFAULT_MAX_EQUALITY_ROWS,
        }
    }

    /// Create a constraint set with all entries active and an explicit row budget.
    #[must_use]
    pub fn with_max_rows(constraints: Vec<EqualityConstraint>, max_rows: usize) -> Self {
        let active = vec![true; constraints.len()];
        Self {
            constraints,
            eq_active: active,
            max_rows,
        }
    }

    /// Create a constraint set with explicit activation mask and row budget.
    ///
    /// # Errors
    /// Refuses when `eq_active.len() != constraints.len()`.
    pub fn with_active(
        constraints: Vec<EqualityConstraint>,
        eq_active: Vec<bool>,
        max_rows: usize,
    ) -> Result<Self, ArticulatedError> {
        if eq_active.len() != constraints.len() {
            return Err(ArticulatedError::InvalidEquality {
                index: eq_active.len(),
                reason: "eq_active length must equal constraints length",
            });
        }
        Ok(Self {
            constraints,
            eq_active,
            max_rows,
        })
    }

    /// Borrow all declared constraints (active and inactive).
    #[must_use]
    pub fn constraints(&self) -> &[EqualityConstraint] {
        &self.constraints
    }

    /// Borrow the runtime activation slice.
    #[must_use]
    pub fn eq_active(&self) -> &[bool] {
        &self.eq_active
    }

    /// Toggle one constraint at runtime without rebuilding the model.
    ///
    /// # Errors
    /// Refuses out-of-range `index` or a corrupted `eq_active` length.
    pub fn set_active(&mut self, index: usize, active: bool) -> Result<(), ArticulatedError> {
        if self.eq_active.len() != self.constraints.len() {
            return Err(ArticulatedError::InvalidEquality {
                index: self.eq_active.len(),
                reason: "eq_active length must equal constraints length",
            });
        }
        let slot = self
            .eq_active
            .get_mut(index)
            .ok_or(ArticulatedError::InvalidEquality {
                index,
                reason: "constraint index out of bounds",
            })?;
        *slot = active;
        Ok(())
    }

    /// Update the world-frame target anchor (and optional relative orientation for
    /// [`EqualityConstraint::Weld`]) of a world-anchored (`link_b == None`) spatial
    /// equality constraint at runtime, enabling MuJoCo-style mocap body tracking
    /// (`d->mocap_pos` / `d->mocap_quat`) without rebuilding the equality set.
    ///
    /// # Errors
    /// Refuses out-of-range `index`, non-finite anchor/orientation, constraints
    /// anchored to a dynamic `link_b`, or non-spatial constraint variants.
    pub fn update_world_target(
        &mut self,
        index: usize,
        new_anchor_b: Vec3,
        new_relpose: Option<So3>,
    ) -> Result<(), ArticulatedError> {
        validate_anchor(index, new_anchor_b)?;
        let c = self
            .constraints
            .get_mut(index)
            .ok_or(ArticulatedError::InvalidEquality {
                index,
                reason: "constraint index out of bounds",
            })?;
        match c {
            EqualityConstraint::Connect {
                link_b, anchor_b, ..
            }
            | EqualityConstraint::Distance {
                link_b, anchor_b, ..
            } => {
                if link_b.is_some() {
                    return Err(ArticulatedError::InvalidEquality {
                        index,
                        reason: "update_world_target requires a world-anchored (link_b == None) constraint",
                    });
                }
                *anchor_b = new_anchor_b;
                Ok(())
            }
            EqualityConstraint::Weld {
                link_b,
                anchor_b,
                relpose,
                ..
            } => {
                if link_b.is_some() {
                    return Err(ArticulatedError::InvalidEquality {
                        index,
                        reason: "update_world_target requires a world-anchored (link_b == None) Weld constraint",
                    });
                }
                *anchor_b = new_anchor_b;
                if let Some(rr) = new_relpose {
                    *relpose = rr;
                }
                Ok(())
            }
            _ => Err(ArticulatedError::InvalidEquality {
                index,
                reason: "update_world_target only supports Connect, Weld, or Distance constraints",
            }),
        }
    }

    /// Caller-supplied active scalar row budget.
    #[must_use]
    pub const fn max_rows(&self) -> usize {
        self.max_rows
    }

    /// Update the caller-supplied active scalar row budget.
    pub fn set_max_rows(&mut self, max_rows: usize) {
        self.max_rows = max_rows;
    }

    /// Count active scalar rows (saturating on overflow).
    #[must_use]
    pub fn active_row_count(&self) -> usize {
        self.constraints
            .iter()
            .zip(&self.eq_active)
            .filter(|(_, active)| **active)
            .fold(0usize, |acc, (c, _)| acc.saturating_add(c.row_count()))
    }

    /// Validate all declared constraints against `model` and verify the active
    /// row count fits within `max_rows`.
    ///
    /// # Errors
    /// Returns [`ArticulatedError::InvalidEquality`] or
    /// [`ArticulatedError::EqualityRowBudget`].
    pub fn validate(&self, model: &ArticulatedModel) -> Result<usize, ArticulatedError> {
        if self.eq_active.len() != self.constraints.len() {
            return Err(ArticulatedError::InvalidEquality {
                index: self.eq_active.len(),
                reason: "eq_active length must equal constraints length",
            });
        }
        let link_count = model.link_count();
        let nv = model.dof_count();
        let mut active_rows = 0usize;
        for (index, (constraint, &active)) in
            self.constraints.iter().zip(&self.eq_active).enumerate()
        {
            match constraint {
                EqualityConstraint::Connect {
                    link_a,
                    anchor_a,
                    link_b,
                    anchor_b,
                } => {
                    validate_link_pair(index, *link_a, *link_b, link_count)?;
                    validate_anchor(index, *anchor_a)?;
                    validate_anchor(index, *anchor_b)?;
                }
                EqualityConstraint::Weld {
                    link_a,
                    anchor_a,
                    link_b,
                    anchor_b,
                    relpose: _,
                    torquescale,
                } => {
                    validate_link_pair(index, *link_a, *link_b, link_count)?;
                    validate_anchor(index, *anchor_a)?;
                    validate_anchor(index, *anchor_b)?;
                    if !torquescale.is_finite() || *torquescale <= 0.0 {
                        return Err(ArticulatedError::InvalidEquality {
                            index,
                            reason: "weld torquescale must be finite and positive",
                        });
                    }
                }
                EqualityConstraint::Distance {
                    link_a,
                    anchor_a,
                    link_b,
                    anchor_b,
                    length,
                } => {
                    validate_link_pair(index, *link_a, *link_b, link_count)?;
                    validate_anchor(index, *anchor_a)?;
                    validate_anchor(index, *anchor_b)?;
                    if !length.is_finite() || *length < 0.0 {
                        return Err(ArticulatedError::InvalidEquality {
                            index,
                            reason: "distance length must be finite and nonnegative",
                        });
                    }
                }
                EqualityConstraint::JointPoly {
                    link_a,
                    link_b,
                    coeffs,
                    ref0,
                    ref1,
                } => {
                    validate_link_pair(index, *link_a, *link_b, link_count)?;
                    if !model.links()[*link_a].joint().is_scalar() {
                        return Err(ArticulatedError::InvalidEquality {
                            index,
                            reason: "JointPoly link_a must have a scalar 1-DoF joint",
                        });
                    }
                    if let Some(lb) = *link_b
                        && !model.links()[lb].joint().is_scalar()
                    {
                        return Err(ArticulatedError::InvalidEquality {
                            index,
                            reason: "JointPoly link_b must have a scalar 1-DoF joint",
                        });
                    }
                    if !ref0.is_finite()
                        || !ref1.is_finite()
                        || coeffs.iter().any(|c| !c.is_finite())
                    {
                        return Err(ArticulatedError::InvalidEquality {
                            index,
                            reason: "JointPoly coefficients and references must be finite",
                        });
                    }
                }
                EqualityConstraint::TendonPoly {
                    tendon_a,
                    tendon_b,
                    coeffs,
                    ref0,
                    ref1,
                } => {
                    if !ref0.is_finite()
                        || !ref1.is_finite()
                        || coeffs.iter().any(|c| !c.is_finite())
                    {
                        return Err(ArticulatedError::InvalidEquality {
                            index,
                            reason: "TendonPoly coefficients and references must be finite",
                        });
                    }
                    CompiledTendon::compile(model, tendon_a.kinematic_only()).map_err(|_| {
                        ArticulatedError::InvalidEquality {
                            index,
                            reason: "TendonPoly tendon_a failed kinematic validation",
                        }
                    })?;
                    if let Some(tb) = tendon_b {
                        CompiledTendon::compile(model, tb.kinematic_only()).map_err(|_| {
                            ArticulatedError::InvalidEquality {
                                index,
                                reason: "TendonPoly tendon_b failed kinematic validation",
                            }
                        })?;
                    }
                }
                EqualityConstraint::BodyPointNoSlip {
                    link,
                    point_local,
                    direction_local,
                    target_velocity,
                } => {
                    if *link >= link_count {
                        return Err(ArticulatedError::InvalidEquality {
                            index,
                            reason: "BodyPointNoSlip link index out of bounds",
                        });
                    }
                    validate_anchor(index, *point_local)?;
                    validate_anchor(index, *direction_local)?;
                    let dir_sq = direction_local.dot(*direction_local);
                    if !dir_sq.is_finite() || dir_sq <= DEGENERATE_DIRECTION_NORM_SQ {
                        return Err(ArticulatedError::InvalidEquality {
                            index,
                            reason: "BodyPointNoSlip direction_local must be nonzero",
                        });
                    }
                    if !target_velocity.is_finite() {
                        return Err(ArticulatedError::InvalidEquality {
                            index,
                            reason: "BodyPointNoSlip target_velocity must be finite",
                        });
                    }
                }
                EqualityConstraint::PfaffianRow { coefficients, rhs } => {
                    if coefficients.len() != nv {
                        return Err(ArticulatedError::InvalidEquality {
                            index,
                            reason: "PfaffianRow coefficients length must equal dof_count",
                        });
                    }
                    if !rhs.is_finite() || coefficients.iter().any(|c| !c.is_finite()) {
                        return Err(ArticulatedError::InvalidEquality {
                            index,
                            reason: "PfaffianRow entries and rhs must be finite",
                        });
                    }
                    if !coefficients.iter().any(|&c| c != 0.0) {
                        return Err(ArticulatedError::InvalidEquality {
                            index,
                            reason: "PfaffianRow must have at least one nonzero coefficient",
                        });
                    }
                }
            }
            if active {
                active_rows = active_rows.checked_add(constraint.row_count()).ok_or(
                    ArticulatedError::EqualityRowBudget {
                        required: usize::MAX,
                        limit: self.max_rows,
                    },
                )?;
            }
        }
        if active_rows > self.max_rows {
            return Err(ArticulatedError::EqualityRowBudget {
                required: active_rows,
                limit: self.max_rows,
            });
        }
        Ok(active_rows)
    }
}

/// Assembled residuals, analytical Jacobian, and `Jdot * qvel` acceleration
/// bias for all active constraints in an [`EqualitySet`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EqualityEvaluation {
    /// Number of active scalar rows (`m`).
    pub active_rows: usize,
    /// Generalized velocity column count (`nv`).
    pub dof_count: usize,
    /// Position residual vector (length `m`); strictly `0.0` on nonholonomic rows.
    pub cpos: Vec<f64>,
    /// Velocity residual vector `J * qvel - rhs` (length `m`).
    pub cvel: Vec<f64>,
    /// Row-major Jacobian matrix `J(q)` (`m * nv`).
    pub jacobian: Vec<f64>,
    /// Analytical convective acceleration term `Jdot(q, qvel) * qvel` (length `m`).
    pub jdot_qvel: Vec<f64>,
    /// Per-row holonomic indicator (`false` for Pfaffian velocity-only rows).
    pub row_is_holonomic: Vec<bool>,
    /// Source constraint index in [`EqualitySet`] for each active row.
    pub row_constraint_index: Vec<usize>,
}

impl EqualityEvaluation {
    /// Borrow row `row` of the analytical Jacobian (`length == dof_count`).
    #[must_use]
    pub fn jacobian_row(&self, row: usize) -> &[f64] {
        let start = row * self.dof_count;
        &self.jacobian[start..start + self.dof_count]
    }

    /// Maximum absolute position residual across all active rows.
    #[must_use]
    pub fn max_abs_cpos(&self) -> f64 {
        self.cpos
            .iter()
            .copied()
            .fold(0.0_f64, |acc, v| acc.max(v.abs()))
    }

    /// Euclidean norm `||cpos||_2` across all active rows.
    #[must_use]
    pub fn cpos_norm(&self) -> f64 {
        let sum = self.cpos.iter().map(|v| v * v).sum::<f64>();
        det::sqrt(sum)
    }

    fn clear_and_reserve(&mut self, rows: usize, nv: usize) {
        self.active_rows = rows;
        self.dof_count = nv;
        self.cpos.clear();
        self.cvel.clear();
        self.jacobian.clear();
        self.jdot_qvel.clear();
        self.row_is_holonomic.clear();
        self.row_constraint_index.clear();
        self.cpos.reserve(rows);
        self.cvel.reserve(rows);
        self.jacobian.reserve(rows * nv);
        self.jdot_qvel.reserve(rows);
        self.row_is_holonomic.reserve(rows);
        self.row_constraint_index.reserve(rows);
    }
}

/// Baumgarte stabilization and optional Delassus compliance for
/// [`constrained_forward_dynamics`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EqualityStabilization {
    /// Position feedback gain `[1/s^2]` applied to holonomic rows (`>= 0`).
    pub kp: f64,
    /// Velocity feedback gain `[1/s]` applied to all active rows (`>= 0`).
    pub kd: f64,
    /// Nonnegative diagonal compliance added to `J M^{-1} J^T`.
    ///
    /// Use `0.0` for exact full-rank equality solves; a small positive value
    /// regularizes kinematically redundant loops.
    pub compliance: f64,
}

impl EqualityStabilization {
    /// Unstabilized, exact (zero-compliance) constraint enforcement.
    pub const ZERO: Self = Self {
        kp: 0.0,
        kd: 0.0,
        compliance: 0.0,
    };

    fn validate(self) -> Result<(), ArticulatedError> {
        if !self.kp.is_finite() || self.kp < 0.0 {
            return Err(ArticulatedError::InvalidEquality {
                index: 0,
                reason: "stabilization kp must be finite and nonnegative",
            });
        }
        if !self.kd.is_finite() || self.kd < 0.0 {
            return Err(ArticulatedError::InvalidEquality {
                index: 0,
                reason: "stabilization kd must be finite and nonnegative",
            });
        }
        if !self.compliance.is_finite() || self.compliance < 0.0 {
            return Err(ArticulatedError::InvalidEquality {
                index: 0,
                reason: "stabilization compliance must be finite and nonnegative",
            });
        }
        Ok(())
    }
}

/// Result of [`constrained_forward_dynamics`].
#[derive(Debug, Clone, PartialEq)]
pub struct ConstrainedForwardDynamics {
    /// Constrained generalized accelerations `qacc = qacc_free + M^{-1} J^T lambda`.
    pub generalized_acceleration: Vec<f64>,
    /// Active Lagrange multipliers `lambda` (length `evaluation.active_rows`).
    pub multipliers: Vec<f64>,
    /// Equality evaluation used to construct the Schur system.
    pub evaluation: EqualityEvaluation,
}

/// Caller-owned reusable workspace for zero-allocation repeated equality evaluation.
///
/// Caches pre-compiled [`CompiledTendon`] plans for `TendonPoly` constraints,
/// reusable [`TendonWorkspace`] scratch, temporary row buffers, and a staging
/// [`EqualityEvaluation`] swapped atomically into `out` on success so failed
/// evaluations never corrupt the caller's previous output.
#[derive(Debug, Default)]
pub struct EqualityWorkspace {
    row_buf: Vec<f64>,
    staging: EqualityEvaluation,
    tendon_ws_a: Option<TendonWorkspace>,
    tendon_ws_b: Option<TendonWorkspace>,
    cached_model_shape: Option<(usize, usize)>,
    compiled_tendons: Vec<Option<CachedTendonPoly>>,
}

#[derive(Debug, Clone)]
struct CachedTendonPoly {
    spec_a: TendonSpec,
    comp_a: CompiledTendon,
    spec_b: Option<(TendonSpec, CompiledTendon)>,
}

impl EqualityWorkspace {
    /// Allocate an empty reusable workspace (populated lazily on first use).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear cached compiled tendon plans (e.g., if the caller swapped models
    /// with identical link/DoF counts but different joint layouts).
    pub fn invalidate_cache(&mut self) {
        self.cached_model_shape = None;
        self.compiled_tendons.clear();
        self.tendon_ws_a = None;
        self.tendon_ws_b = None;
    }

    fn prepare_for_model(&mut self, model: &ArticulatedModel, n_constraints: usize) {
        let shape = (model.link_count(), model.dof_count());
        if self.cached_model_shape != Some(shape) {
            self.cached_model_shape = Some(shape);
            self.compiled_tendons.clear();
            self.tendon_ws_a = None;
            self.tendon_ws_b = None;
        }
        if self.compiled_tendons.len() != n_constraints {
            self.compiled_tendons.resize(n_constraints, None);
        }
        self.row_buf.resize(model.dof_count(), 0.0);
    }
}

/// Evaluate all active constraints in `set`, returning residuals `cpos`, `cvel`,
/// analytical Jacobian `J(q)`, and convective acceleration `Jdot(q, qvel) * qvel`.
///
/// # Errors
/// Refuses invalid model state, malformed constraints, degenerate zero distance
/// separation, row-budget overflow, or non-finite derived quantities.
pub fn evaluate_equalities(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    set: &EqualitySet,
) -> Result<EqualityEvaluation, ArticulatedError> {
    let mut ws = EqualityWorkspace::default();
    let mut out = EqualityEvaluation::default();
    evaluate_equalities_with_workspace_into(model, base, qpos, qvel, set, &mut ws, &mut out)?;
    Ok(out)
}

/// Buffer-reusing variant of [`evaluate_equalities`].
///
/// # Errors
/// Refuses invalid model state, malformed constraints, degenerate zero distance
/// separation, row-budget overflow, or non-finite derived quantities.
pub fn evaluate_equalities_into(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    set: &EqualitySet,
    out: &mut EqualityEvaluation,
) -> Result<(), ArticulatedError> {
    let mut ws = EqualityWorkspace::default();
    evaluate_equalities_with_workspace_into(model, base, qpos, qvel, set, &mut ws, out)
}

/// Workspace-reusing variant of [`evaluate_equalities_into`] that caches compiled
/// `TendonPoly` tendons, [`TendonWorkspace`] scratch, and staging buffers across
/// steps for zero-allocation steady-state evaluation.
///
/// # Errors
/// Refuses invalid model state, malformed constraints, degenerate zero distance
/// separation, row-budget overflow, or non-finite derived quantities.
#[allow(clippy::too_many_lines)]
pub fn evaluate_equalities_with_workspace_into(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    set: &EqualitySet,
    ws: &mut EqualityWorkspace,
    out: &mut EqualityEvaluation,
) -> Result<(), ArticulatedError> {
    let active_rows = set.validate(model)?;
    model.validate_configuration(qpos)?;
    model.validate_velocity(qvel)?;
    let nv = model.dof_count();
    if active_rows == 0 {
        out.clear_and_reserve(0, nv);
        return Ok(());
    }

    let links = model.link_count();
    let needs_spatial = set
        .constraints
        .iter()
        .zip(&set.eq_active)
        .any(|(c, &active)| {
            active
                && matches!(
                    c,
                    EqualityConstraint::Connect { .. }
                        | EqualityConstraint::Weld { .. }
                        | EqualityConstraint::Distance { .. }
                        | EqualityConstraint::BodyPointNoSlip { .. }
                )
        });

    let needs_tendon_fk = !needs_spatial
        && set
            .constraints
            .iter()
            .zip(&set.eq_active)
            .any(|(c, &active)| {
                active
                    && matches!(
                        c,
                        EqualityConstraint::TendonPoly {
                            tendon_a,
                            tendon_b,
                            ..
                        } if matches!(tendon_a.kind, TendonKind::Spatial { .. })
                            || tendon_b
                                .as_ref()
                                .is_some_and(|tb| matches!(tb.kind, TendonKind::Spatial { .. }))
                    )
            });

    let spatial = if needs_spatial {
        let kinematics = forward_kinematics(model, base, qpos, qvel)?;
        let zero_acc = vec![0.0; nv];
        let zero_wrench = vec![Wrench::default(); links];
        let rnea_bias =
            inverse_dynamics(model, base, qpos, qvel, &zero_acc, Vec3::new(0.0, 0.0, 0.0), &zero_wrench)?;
        let body_jacobians = compute_body_jacobians(model, qpos)?;
        Some((kinematics, rnea_bias.body_acceleration, body_jacobians))
    } else {
        None
    };
    let tendon_only_kin = if needs_tendon_fk {
        Some(forward_kinematics(model, base, qpos, qvel)?)
    } else {
        None
    };
    let empty_poses: [Se3; 0] = [];
    let empty_twists: [Twist; 0] = [];

    ws.prepare_for_model(model, set.constraints.len());
    ws.staging.clear_and_reserve(active_rows, nv);
    let EqualityWorkspace {
        row_buf,
        staging: result,
        tendon_ws_a,
        tendon_ws_b,
        compiled_tendons,
        ..
    } = ws;

    for (index, (constraint, &active)) in set.constraints.iter().zip(&set.eq_active).enumerate() {
        if !active {
            continue;
        }
        match constraint {
            EqualityConstraint::Connect {
                link_a,
                anchor_a,
                link_b,
                anchor_b,
            } => {
                let (kin, bias_acc, j_body) = spatial.as_ref().expect("spatial prepared");
                let pa = point_state(
                    kin.world_from_link[*link_a],
                    kin.body_twist[*link_a],
                    bias_acc[*link_a],
                    *anchor_a,
                )?;
                let pb = optional_point_state(kin, bias_acc, *link_b, *anchor_b)?;
                let dp = pa.pos - pb.pos;
                let dv = pa.vel - pb.vel;
                let da = pa.acc_bias - pb.acc_bias;
                let cp = [dp.x, dp.y, dp.z];
                let cv = [dv.x, dv.y, dv.z];
                let jdv = [da.x, da.y, da.z];
                let qa = kin.world_from_link[*link_a].rotation();
                let qb = link_b.map(|lb| kin.world_from_link[lb].rotation());
                for axis in 0..3 {
                    row_buf.fill(0.0);
                    for (j, entry) in row_buf.iter_mut().enumerate() {
                        let jpa = point_jac_col(qa, j_body[*link_a][j], *anchor_a)?;
                        let jpb = match (*link_b, qb) {
                            (Some(lb), Some(rot_b)) => {
                                point_jac_col(rot_b, j_body[lb][j], *anchor_b)?
                            }
                            _ => Vec3::new(0.0, 0.0, 0.0),
                        };
                        *entry = vec3_component(jpa - jpb, axis);
                    }
                    push_row(
                        result,
                        cp[axis],
                        cv[axis],
                        row_buf,
                        jdv[axis],
                        true,
                        index,
                    );
                }
            }
            EqualityConstraint::Weld {
                link_a,
                anchor_a,
                link_b,
                anchor_b,
                relpose,
                torquescale,
            } => {
                let (kin, bias_acc, j_body) = spatial.as_ref().expect("spatial prepared");
                let pose_a = kin.world_from_link[*link_a];
                let pa = point_state(
                    pose_a,
                    kin.body_twist[*link_a],
                    bias_acc[*link_a],
                    *anchor_a,
                )?;
                let pb = optional_point_state(kin, bias_acc, *link_b, *anchor_b)?;
                let dp = pa.pos - pb.pos;
                let dv = pa.vel - pb.vel;
                let da = pa.acc_bias - pb.acc_bias;
                let cp_p = [dp.x, dp.y, dp.z];
                let cv_p = [dv.x, dv.y, dv.z];
                let jdv_p = [da.x, da.y, da.z];
                let rot_a = pose_a.rotation();
                let rot_b = link_b.map(|lb| kin.world_from_link[lb].rotation());

                for axis in 0..3 {
                    row_buf.fill(0.0);
                    for (j, entry) in row_buf.iter_mut().enumerate() {
                        let jpa = point_jac_col(rot_a, j_body[*link_a][j], *anchor_a)?;
                        let jpb = match (*link_b, rot_b) {
                            (Some(lb), Some(rb)) => point_jac_col(rb, j_body[lb][j], *anchor_b)?,
                            _ => Vec3::new(0.0, 0.0, 0.0),
                        };
                        *entry = vec3_component(jpa - jpb, axis);
                    }
                    push_row(
                        result,
                        cp_p[axis],
                        cv_p[axis],
                        row_buf,
                        jdv_p[axis],
                        true,
                        index,
                    );
                }

                // Rotational Weld (MuJoCo engine_core_constraint.c:696-734):
                // q_err = q_b^{-1} * q_a * relpose, with canonical sign s for
                // double-cover invariance under q -> -q.
                let qa = *rot_a.as_quat();
                let qb = rot_b.map_or(
                    Quat {
                        w: 1.0,
                        x: 0.0,
                        y: 0.0,
                        z: 0.0,
                    },
                    |r| *r.as_quat(),
                );
                let q_rhs = qa * *relpose.as_quat();
                let qb_inv = qb.conjugate();
                let q_err = qb_inv * q_rhs;
                let scale = quat_canonical_sign(q_err) * *torquescale;
                let cp_r = [scale * q_err.x, scale * q_err.y, scale * q_err.z];

                let dw = pa.omega_world - pb.omega_world;
                let q_dw = pure_quat(dw);
                let qd = (qb_inv * q_dw) * q_rhs;
                let cv_r = [0.5 * scale * qd.x, 0.5 * scale * qd.y, 0.5 * scale * qd.z];

                let d_alpha = pa.alpha_world_bias - pb.alpha_world_bias;
                let t1 = (qb_inv * pure_quat(d_alpha)) * q_rhs;
                let q_wa = pure_quat(pa.omega_world);
                let q_wb = pure_quat(pb.omega_world);
                let mid = quat_sub(q_dw * q_wa, q_wb * q_dw);
                let t2 = (qb_inv * mid) * q_rhs;
                let jdv_r = [
                    scale * (0.5 * t1.x + 0.25 * t2.x),
                    scale * (0.5 * t1.y + 0.25 * t2.y),
                    scale * (0.5 * t1.z + 0.25 * t2.z),
                ];

                let mut rot_rows = [vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]];
                for j in 0..nv {
                    let jwa_w = rot_a.rotate(j_body[*link_a][j].angular)?;
                    let jwb_w = match (*link_b, rot_b) {
                        (Some(lb), Some(rb)) => rb.rotate(j_body[lb][j].angular)?,
                        _ => Vec3::new(0.0, 0.0, 0.0),
                    };
                    let djw = jwa_w - jwb_w;
                    let qj = (qb_inv * pure_quat(djw)) * q_rhs;
                    rot_rows[0][j] = 0.5 * scale * qj.x;
                    rot_rows[1][j] = 0.5 * scale * qj.y;
                    rot_rows[2][j] = 0.5 * scale * qj.z;
                }
                for axis in 0..3 {
                    push_row(
                        result,
                        cp_r[axis],
                        cv_r[axis],
                        &rot_rows[axis],
                        jdv_r[axis],
                        true,
                        index,
                    );
                }
            }
            EqualityConstraint::Distance {
                link_a,
                anchor_a,
                link_b,
                anchor_b,
                length,
            } => {
                let (kin, bias_acc, j_body) = spatial.as_ref().expect("spatial prepared");
                let pose_a = kin.world_from_link[*link_a];
                let pa = point_state(
                    pose_a,
                    kin.body_twist[*link_a],
                    bias_acc[*link_a],
                    *anchor_a,
                )?;
                let pb = optional_point_state(kin, bias_acc, *link_b, *anchor_b)?;
                let d = pa.pos - pb.pos;
                let dist_sq = d.dot(d);
                let dist = det::sqrt(dist_sq);
                if !dist.is_finite() || dist <= DEGENERATE_DISTANCE_TOLERANCE {
                    return Err(ArticulatedError::InvalidEquality {
                        index,
                        reason: "degenerate zero distance separation",
                    });
                }
                let inv_dist = 1.0 / dist;
                let normal = d.scale(inv_dist);
                let dd = pa.vel - pb.vel;
                let ddd_bias = pa.acc_bias - pb.acc_bias;
                let cpos = dist - *length;
                let cvel = normal.dot(dd);
                let dd_perp = dd - normal.scale(cvel);
                let jdot_qvel = normal.dot(ddd_bias) + dd_perp.dot(dd_perp) * inv_dist;
                let rot_a = pose_a.rotation();
                let rot_b = link_b.map(|lb| kin.world_from_link[lb].rotation());
                row_buf.fill(0.0);
                for (j, entry) in row_buf.iter_mut().enumerate() {
                    let jpa = point_jac_col(rot_a, j_body[*link_a][j], *anchor_a)?;
                    let jpb = match (*link_b, rot_b) {
                        (Some(lb), Some(rb)) => point_jac_col(rb, j_body[lb][j], *anchor_b)?,
                        _ => Vec3::new(0.0, 0.0, 0.0),
                    };
                    *entry = normal.dot(jpa - jpb);
                }
                push_row(result, cpos, cvel, row_buf, jdot_qvel, true, index);
            }
            EqualityConstraint::JointPoly {
                link_a,
                link_b,
                coeffs,
                ref0,
                ref1,
            } => {
                let qa_adr = model.qpos_adr(*link_a).expect("validated scalar joint");
                let va_adr = model.dof_index(*link_a).expect("validated scalar joint");
                let qa_val = qpos[qa_adr];
                let va_val = qvel[va_adr];
                row_buf.fill(0.0);
                row_buf[va_adr] = 1.0;
                if let Some(lb) = *link_b {
                    let qb_adr = model.qpos_adr(lb).expect("validated scalar joint");
                    let vb_adr = model.dof_index(lb).expect("validated scalar joint");
                    let dif = qpos[qb_adr] - *ref1;
                    let vb_val = qvel[vb_adr];
                    let [c0, c1, c2, c3, c4] = *coeffs;
                    let poly = c0 + dif * (c1 + dif * (c2 + dif * (c3 + dif * c4)));
                    let dpoly = c1 + dif * (2.0 * c2 + dif * (3.0 * c3 + 4.0 * dif * c4));
                    let d2poly = 2.0 * c2 + dif * (6.0 * c3 + 12.0 * dif * c4);
                    let cpos = (qa_val - *ref0) - poly;
                    let cvel = va_val - dpoly * vb_val;
                    row_buf[vb_adr] = -dpoly;
                    let jdot_qvel = -d2poly * vb_val * vb_val;
                    push_row(result, cpos, cvel, row_buf, jdot_qvel, true, index);
                } else {
                    let cpos = (qa_val - *ref0) - coeffs[0];
                    push_row(result, cpos, va_val, row_buf, 0.0, true, index);
                }
            }
            EqualityConstraint::TendonPoly {
                tendon_a,
                tendon_b,
                coeffs,
                ref0,
                ref1,
            } => {
                let kin_ref = if let Some((kin, _, _)) = spatial.as_ref() {
                    KinematicsRef {
                        world_from_link: &kin.world_from_link,
                        body_twist: &kin.body_twist,
                    }
                } else if let Some(kin) = tendon_only_kin.as_ref() {
                    KinematicsRef {
                        world_from_link: &kin.world_from_link,
                        body_twist: &kin.body_twist,
                    }
                } else {
                    KinematicsRef {
                        world_from_link: &empty_poses,
                        body_twist: &empty_twists,
                    }
                };
                let needs_recompile = match &compiled_tendons[index] {
                    Some(cached) => {
                        let a_match = cached.spec_a == **tendon_a;
                        let b_match = match (&cached.spec_b, tendon_b) {
                            (Some((sb, _)), Some(tb)) => *sb == **tb,
                            (None, None) => true,
                            _ => false,
                        };
                        !(a_match && b_match)
                    }
                    None => true,
                };
                if needs_recompile {
                    let comp_a = CompiledTendon::compile(model, tendon_a.kinematic_only())
                        .map_err(|_| ArticulatedError::InvalidEquality {
                            index,
                            reason: "TendonPoly tendon_a failed compilation",
                        })?;
                    let spec_b = if let Some(tb) = tendon_b {
                        let comp_b = CompiledTendon::compile(model, tb.kinematic_only()).map_err(
                            |_| ArticulatedError::InvalidEquality {
                                index,
                                reason: "TendonPoly tendon_b failed compilation",
                            },
                        )?;
                        Some(((**tb).clone(), comp_b))
                    } else {
                        None
                    };
                    compiled_tendons[index] = Some(CachedTendonPoly {
                        spec_a: (**tendon_a).clone(),
                        comp_a,
                        spec_b,
                    });
                }
                let cached = compiled_tendons[index]
                    .as_ref()
                    .expect("tendon poly cache populated");
                let ws_a = tendon_ws_a
                    .get_or_insert_with(|| TendonWorkspace::for_model(model, 8));
                let ev_a = evaluate_tendon_with_jdot_into(
                    model,
                    base,
                    &kin_ref,
                    qpos,
                    qvel,
                    &cached.comp_a,
                    0.0,
                    ws_a,
                    None,
                    true,
                )
                .map_err(|_| ArticulatedError::InvalidEquality {
                    index,
                    reason: "TendonPoly tendon_a evaluation failed",
                })?;
                row_buf.fill(0.0);
                for (&col, &val) in ws_a
                    .sparse_colind()
                    .iter()
                    .zip(ws_a.sparse_values().iter())
                {
                    row_buf[col] = val;
                }
                if let Some((_, ref comp_b)) = cached.spec_b {
                    let ws_b = tendon_ws_b
                        .get_or_insert_with(|| TendonWorkspace::for_model(model, 8));
                    let ev_b = evaluate_tendon_with_jdot_into(
                        model,
                        base,
                        &kin_ref,
                        qpos,
                        qvel,
                        comp_b,
                        0.0,
                        ws_b,
                        None,
                        true,
                    )
                    .map_err(|_| ArticulatedError::InvalidEquality {
                        index,
                        reason: "TendonPoly tendon_b evaluation failed",
                    })?;
                    let dif = ev_b.length - *ref1;
                    let [c0, c1, c2, c3, c4] = *coeffs;
                    let poly = c0 + dif * (c1 + dif * (c2 + dif * (c3 + dif * c4)));
                    let dpoly = c1 + dif * (2.0 * c2 + dif * (3.0 * c3 + 4.0 * dif * c4));
                    let d2poly = 2.0 * c2 + dif * (6.0 * c3 + 12.0 * dif * c4);
                    let cpos = (ev_a.length - *ref0) - poly;
                    let cvel = ev_a.velocity - dpoly * ev_b.velocity;
                    for (&col, &val) in ws_b
                        .sparse_colind()
                        .iter()
                        .zip(ws_b.sparse_values().iter())
                    {
                        row_buf[col] -= dpoly * val;
                    }
                    let jdot_qvel = ev_a.jdot_qvel
                        - dpoly * ev_b.jdot_qvel
                        - d2poly * ev_b.velocity * ev_b.velocity;
                    push_row(result, cpos, cvel, row_buf, jdot_qvel, true, index);
                } else {
                    let cpos = (ev_a.length - *ref0) - coeffs[0];
                    push_row(
                        result,
                        cpos,
                        ev_a.velocity,
                        row_buf,
                        ev_a.jdot_qvel,
                        true,
                        index,
                    );
                }
            }
            EqualityConstraint::BodyPointNoSlip {
                link,
                point_local,
                direction_local,
                target_velocity,
            } => {
                let (kin, bias_acc, j_body) = spatial.as_ref().expect("spatial prepared");
                let dir_norm = det::sqrt(direction_local.dot(*direction_local));
                let unit_dir = direction_local.scale(1.0 / dir_norm);
                let twist = kin.body_twist[*link];
                let bias = bias_acc[*link];
                let vel_pt_body = twist.linear + twist.angular.cross(*point_local);
                let acc_bias_pt_body = bias.linear + bias.angular.cross(*point_local);
                let cvel = unit_dir.dot(vel_pt_body) - *target_velocity;
                let jdot_qvel = unit_dir.dot(acc_bias_pt_body);
                row_buf.fill(0.0);
                for (j, entry) in row_buf.iter_mut().enumerate() {
                    let col = j_body[*link][j];
                    let v_col = col.linear + col.angular.cross(*point_local);
                    *entry = unit_dir.dot(v_col);
                }
                push_row(result, 0.0, cvel, row_buf, jdot_qvel, false, index);
            }
            EqualityConstraint::PfaffianRow { coefficients, rhs } => {
                let mut dot = 0.0;
                for (c, v) in coefficients.iter().zip(qvel) {
                    dot += *c * *v;
                }
                push_row(
                    result,
                    0.0,
                    dot - *rhs,
                    coefficients,
                    0.0,
                    false,
                    index,
                );
            }
        }
    }

    validate_slice(&result.cpos, "equality.cpos")?;
    validate_slice(&result.cvel, "equality.cvel")?;
    validate_slice(&result.jacobian, "equality.jacobian")?;
    validate_slice(&result.jdot_qvel, "equality.jdot_qvel")?;
    std::mem::swap(out, result);
    Ok(())
}

/// Solve bilateral/Pfaffian constrained forward dynamics via ABA + sparse CRBA/LDLT
/// Schur complement:
///
/// `(J M^{-1} J^T + compliance * I) lambda = -(J qacc_free + Jdot*qvel + kd*cvel + kp*cpos_h)`
/// `qacc = qacc_free + M^{-1} J^T lambda`.
///
/// When no constraint in `set` is active (`active_rows == 0`), returns the
/// unconstrained ABA acceleration verbatim with empty multipliers (zero spurious
/// impulse upon runtime `eq_active` deactivation).
///
/// # Errors
/// Refuses invalid state, malformed constraints, row-budget overflow, non-SPD
/// mass matrix, or a singular Schur complement.
#[allow(clippy::too_many_arguments)]
pub fn constrained_forward_dynamics(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    generalized_force: &[f64],
    gravity_world: Vec3,
    external_body_wrench: &[Wrench],
    set: &EqualitySet,
    stabilization: EqualityStabilization,
) -> Result<ConstrainedForwardDynamics, ArticulatedError> {
    stabilization.validate()?;
    let evaluation = evaluate_equalities(model, base, qpos, qvel, set)?;
    let free = forward_dynamics(
        model,
        base,
        qpos,
        qvel,
        generalized_force,
        gravity_world,
        external_body_wrench,
    )?;
    let m = evaluation.active_rows;
    if m == 0 {
        return Ok(ConstrainedForwardDynamics {
            generalized_acceleration: free.generalized_acceleration,
            multipliers: Vec::new(),
            evaluation,
        });
    }

    let nv = model.dof_count();
    let minv_jt = factor_and_project_rows(model, qpos, &evaluation.jacobian, m)?;

    let mut rhs = vec![0.0; m];
    for r in 0..m {
        let j_row = evaluation.jacobian_row(r);
        let mut j_qacc = 0.0;
        for col in 0..nv {
            j_qacc += j_row[col] * free.generalized_acceleration[col];
        }
        let pos_term = if evaluation.row_is_holonomic[r] {
            stabilization.kp * evaluation.cpos[r]
        } else {
            0.0
        };
        rhs[r] =
            -(j_qacc + evaluation.jdot_qvel[r] + stabilization.kd * evaluation.cvel[r] + pos_term);
    }

    let schur = assemble_schur(
        &evaluation.jacobian,
        &minv_jt,
        m,
        nv,
        stabilization.compliance,
    );
    let multipliers = solve_dense_spd(&schur, m, &rhs)?;
    let mut qacc = free.generalized_acceleration;
    for r in 0..m {
        let lam = multipliers[r];
        let y_row = &minv_jt[r * nv..(r + 1) * nv];
        for col in 0..nv {
            qacc[col] += y_row[col] * lam;
        }
    }
    validate_slice(
        &qacc,
        "constrained_forward_dynamics.generalized_acceleration",
    )?;
    validate_slice(&multipliers, "constrained_forward_dynamics.multipliers")?;
    Ok(ConstrainedForwardDynamics {
        generalized_acceleration: qacc,
        multipliers,
        evaluation,
    })
}

/// Mass-weighted manifold projection onto active holonomic (`cpos = 0`) and
/// velocity (`cvel = 0`, including nonholonomic Pfaffian) constraints.
///
/// Updates configuration via [`integrate_pos`] using Gauss-Newton steps
/// `dq = -M^{-1} J_h^T (J_h M^{-1} J_h^T + compliance * I)^{-1} cpos_h` until
/// `||cpos_h||_inf <= pos_tol` or `max_iters` completes, then projects `qvel`
/// onto all active velocity rows (holonomic + nonholonomic).
///
/// # Errors
/// Refuses invalid tolerances/compliance, invalid state, malformed constraints,
/// or a singular Schur complement.
#[allow(clippy::too_many_arguments)]
pub fn project_equalities(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    set: &EqualitySet,
    max_iters: usize,
    pos_tol: f64,
    compliance: f64,
) -> Result<(Vec<f64>, Vec<f64>), ArticulatedError> {
    if !pos_tol.is_finite() || pos_tol <= 0.0 {
        return Err(ArticulatedError::InvalidEquality {
            index: 0,
            reason: "project_equalities pos_tol must be finite and positive",
        });
    }
    if !compliance.is_finite() || compliance < 0.0 {
        return Err(ArticulatedError::InvalidEquality {
            index: 0,
            reason: "project_equalities compliance must be finite and nonnegative",
        });
    }
    let active_rows = set.validate(model)?;
    model.validate_configuration(qpos)?;
    model.validate_velocity(qvel)?;
    let mut q = qpos.to_vec();
    let mut v = qvel.to_vec();
    if active_rows == 0 {
        return Ok((q, v));
    }
    let nv = model.dof_count();

    for _ in 0..max_iters {
        let eval = evaluate_equalities(model, base, &q, &v, set)?;
        if eval.max_abs_cpos() <= pos_tol {
            break;
        }
        let mut h_jac = Vec::new();
        let mut h_rhs = Vec::new();
        for r in 0..eval.active_rows {
            if eval.row_is_holonomic[r] {
                h_jac.extend_from_slice(eval.jacobian_row(r));
                h_rhs.push(-eval.cpos[r]);
            }
        }
        let mh = h_rhs.len();
        if mh == 0 {
            break;
        }
        let minv_jt = factor_and_project_rows(model, &q, &h_jac, mh)?;
        let schur = assemble_schur(&h_jac, &minv_jt, mh, nv, compliance);
        let lam = solve_dense_spd(&schur, mh, &h_rhs)?;
        let mut dq = vec![0.0; nv];
        for r in 0..mh {
            let y_row = &minv_jt[r * nv..(r + 1) * nv];
            for col in 0..nv {
                dq[col] += y_row[col] * lam[r];
            }
        }
        q = integrate_pos(model, &q, &dq, 1.0)?;
    }

    let eval_v = evaluate_equalities(model, base, &q, &v, set)?;
    let m = eval_v.active_rows;
    let minv_jt = factor_and_project_rows(model, &q, &eval_v.jacobian, m)?;
    let schur = assemble_schur(&eval_v.jacobian, &minv_jt, m, nv, compliance);
    let neg_cvel: Vec<f64> = eval_v.cvel.iter().map(|c| -*c).collect();
    let lam_v = solve_dense_spd(&schur, m, &neg_cvel)?;
    for r in 0..m {
        let y_row = &minv_jt[r * nv..(r + 1) * nv];
        for col in 0..nv {
            v[col] += y_row[col] * lam_v[r];
        }
    }
    validate_slice(&v, "project_equalities.qvel")?;
    Ok((q, v))
}

struct PointKinState {
    pos: Vec3,
    vel: Vec3,
    acc_bias: Vec3,
    omega_world: Vec3,
    alpha_world_bias: Vec3,
}

fn point_state(
    pose: Se3,
    body_twist: Twist,
    body_bias_acc: Twist,
    anchor_local: Vec3,
) -> Result<PointKinState, ArticulatedError> {
    let rot = pose.rotation();
    let r_world = rot.rotate(anchor_local)?;
    let pos = pose.translation() + r_world;
    let omega_world = rot.rotate(body_twist.angular)?;
    let vel = rot.rotate(body_twist.linear)? + omega_world.cross(r_world);
    let alpha_world_bias = rot.rotate(body_bias_acc.angular)?;
    let origin_acc_world =
        rot.rotate(body_bias_acc.linear + body_twist.angular.cross(body_twist.linear))?;
    let acc_bias = origin_acc_world
        + alpha_world_bias.cross(r_world)
        + omega_world.cross(omega_world.cross(r_world));
    Ok(PointKinState {
        pos,
        vel,
        acc_bias,
        omega_world,
        alpha_world_bias,
    })
}

fn optional_point_state(
    kin: &super::Kinematics,
    bias_acc: &[Twist],
    link: Option<usize>,
    anchor: Vec3,
) -> Result<PointKinState, ArticulatedError> {
    match link {
        Some(idx) => point_state(
            kin.world_from_link[idx],
            kin.body_twist[idx],
            bias_acc[idx],
            anchor,
        ),
        None => Ok(PointKinState {
            pos: anchor,
            vel: Vec3::new(0.0, 0.0, 0.0),
            acc_bias: Vec3::new(0.0, 0.0, 0.0),
            omega_world: Vec3::new(0.0, 0.0, 0.0),
            alpha_world_bias: Vec3::new(0.0, 0.0, 0.0),
        }),
    }
}

fn point_jac_col(rot: So3, col: Twist, anchor_local: Vec3) -> Result<Vec3, ArticulatedError> {
    rot.rotate(col.linear + col.angular.cross(anchor_local))
        .map_err(Into::into)
}

fn compute_body_jacobians(
    model: &ArticulatedModel,
    qpos: &[f64],
) -> Result<Vec<Vec<Twist>>, ArticulatedError> {
    let links = model.link_count();
    let nv = model.dof_count();
    let mut jacobians: Vec<Vec<Twist>> = Vec::with_capacity(links);
    for (i, link) in model.links().iter().enumerate() {
        let (joint_motion, subspace) = link
            .joint()
            .eval_pose_and_subspace(i, model.link_qpos(i, qpos))?;
        let x_up: Mat6 = link
            .parent_from_child_zero()
            .compose(joint_motion)?
            .inverse()?
            .adjoint();
        let mut j_link = vec![Twist::zero(); nv];
        if let Some(parent) = link.parent() {
            for (dst, &src) in j_link.iter_mut().zip(&jacobians[parent]) {
                *dst = x_up.apply_twist(src);
            }
        }
        if let Some(dof) = model.dof_index(i) {
            for k in 0..subspace.nv {
                j_link[dof + k] = subspace.cols[k];
            }
        }
        jacobians.push(j_link);
    }
    Ok(jacobians)
}

fn factor_and_project_rows(
    model: &ArticulatedModel,
    qpos: &[f64],
    jacobian: &[f64],
    rows: usize,
) -> Result<Vec<f64>, ArticulatedError> {
    let nv = model.dof_count();
    let max_entries = nv.saturating_mul(nv.saturating_add(1)) / 2;
    let pattern = model.tree_sparsity(TreeBoundary::Prescribed, max_entries)?;
    let mut workspace = ArticulatedWorkspace::new(model);
    let mut mass = TreeSparseMatrix::new(&pattern);
    crba_into(model, qpos, &mut workspace, &mut mass)?;
    let mut factor = TreeSparseFactor::new(&pattern);
    factor.factor_into(&mass)?;
    let mut minv_jt = vec![0.0; rows * nv];
    for r in 0..rows {
        let src = &jacobian[r * nv..(r + 1) * nv];
        let dst = &mut minv_jt[r * nv..(r + 1) * nv];
        factor.solve_into(src, dst)?;
    }
    Ok(minv_jt)
}

fn assemble_schur(
    jacobian: &[f64],
    minv_jt: &[f64],
    rows: usize,
    nv: usize,
    compliance: f64,
) -> Vec<f64> {
    let mut schur = vec![0.0; rows * rows];
    for r in 0..rows {
        let jr = &jacobian[r * nv..(r + 1) * nv];
        for c in 0..=r {
            let yc = &minv_jt[c * nv..(c + 1) * nv];
            let mut sum = 0.0;
            for k in 0..nv {
                sum += jr[k] * yc[k];
            }
            if r == c {
                sum += compliance;
            }
            schur[r * rows + c] = sum;
            schur[c * rows + r] = sum;
        }
    }
    schur
}

fn solve_dense_spd(matrix: &[f64], n: usize, rhs: &[f64]) -> Result<Vec<f64>, ArticulatedError> {
    let mut scale = 0.0_f64;
    for (idx, &v) in matrix.iter().enumerate() {
        if !v.is_finite() {
            return Err(ArticulatedError::SingularEqualitySystem {
                row: idx / n.max(1),
                pivot: v,
            });
        }
        scale = scale.max(v.abs());
    }
    if scale == 0.0 || !scale.is_finite() {
        return Err(ArticulatedError::SingularEqualitySystem { row: 0, pivot: 0.0 });
    }
    let mut lower = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..=r {
            let sym = (0.5 * matrix[r * n + c] + 0.5 * matrix[c * n + r]) / scale;
            let mut sum = sym;
            for k in 0..c {
                sum -= lower[r * n + k] * lower[c * n + k];
            }
            if r == c {
                if !sum.is_finite() || sum <= SCHUR_PIVOT_TOLERANCE {
                    return Err(ArticulatedError::SingularEqualitySystem {
                        row: r,
                        pivot: sum * scale,
                    });
                }
                lower[r * n + c] = det::sqrt(sum);
            } else {
                lower[r * n + c] = sum / lower[c * n + c];
            }
        }
    }
    let mut x = vec![0.0; n];
    for r in 0..n {
        let mut sum = rhs[r] / scale;
        for k in 0..r {
            sum -= lower[r * n + k] * x[k];
        }
        x[r] = sum / lower[r * n + r];
    }
    for r in (0..n).rev() {
        let mut sum = x[r];
        for k in r + 1..n {
            sum -= lower[k * n + r] * x[k];
        }
        x[r] = sum / lower[r * n + r];
    }
    validate_slice(&x, "equality.multipliers")?;
    Ok(x)
}

fn push_row(
    out: &mut EqualityEvaluation,
    cpos: f64,
    cvel: f64,
    jac_row: &[f64],
    jdot_qvel: f64,
    holonomic: bool,
    constraint_index: usize,
) {
    out.cpos.push(cpos);
    out.cvel.push(cvel);
    out.jacobian.extend_from_slice(jac_row);
    out.jdot_qvel.push(jdot_qvel);
    out.row_is_holonomic.push(holonomic);
    out.row_constraint_index.push(constraint_index);
}

fn validate_link_pair(
    index: usize,
    link_a: usize,
    link_b: Option<usize>,
    link_count: usize,
) -> Result<(), ArticulatedError> {
    if link_a >= link_count {
        return Err(ArticulatedError::InvalidEquality {
            index,
            reason: "link_a index out of bounds",
        });
    }
    if let Some(lb) = link_b {
        if lb >= link_count {
            return Err(ArticulatedError::InvalidEquality {
                index,
                reason: "link_b index out of bounds",
            });
        }
        if lb == link_a {
            return Err(ArticulatedError::InvalidEquality {
                index,
                reason: "link_a and link_b must be distinct",
            });
        }
    }
    Ok(())
}

fn validate_anchor(index: usize, value: Vec3) -> Result<(), ArticulatedError> {
    validate_vec3(value, "equality.anchor").map_err(|_| ArticulatedError::InvalidEquality {
        index,
        reason: "anchor or direction coordinate must be finite",
    })
}

fn pure_quat(v: Vec3) -> Quat {
    Quat {
        w: 0.0,
        x: v.x,
        y: v.y,
        z: v.z,
    }
}

fn quat_sub(a: Quat, b: Quat) -> Quat {
    Quat {
        w: a.w - b.w,
        x: a.x - b.x,
        y: a.y - b.y,
        z: a.z - b.z,
    }
}

fn quat_canonical_sign(q: Quat) -> f64 {
    for c in [q.w, q.x, q.y, q.z] {
        if c > 0.0 {
            return 1.0;
        }
        if c < 0.0 {
            return -1.0;
        }
    }
    1.0
}

fn vec3_component(v: Vec3, axis: usize) -> f64 {
    match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::articulated::tendon::TendonSpec;
    use crate::articulated::{JointModel, Link, SpatialInertia};
    use fs_ga::{Mat3, Se3, Vec3};

    #[test]
    fn equality_workspace_caches_tendon_poly_and_matches_fresh_eval_0_ulp() {
        let inertia = SpatialInertia::new(
            1.0,
            Vec3::new(0.0, 0.0, 0.0),
            Mat3 {
                m: [0.1, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1],
            },
        )
        .expect("inertia");
        let model = ArticulatedModel::new(vec![
            Link::new(
                "j0",
                None,
                Se3::identity(),
                JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).expect("j0"),
                inertia,
            ),
            Link::new(
                "j1",
                Some(0),
                Se3::identity(),
                JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).expect("j1"),
                inertia,
            ),
        ])
        .expect("model");
        let t_a = TendonSpec::fixed("ta", vec![(0, 1.0)]);
        let t_b = TendonSpec::fixed("tb", vec![(1, 0.5)]);
        let set = EqualitySet::new(vec![EqualityConstraint::TendonPoly {
            tendon_a: Box::new(t_a),
            tendon_b: Some(Box::new(t_b)),
            coeffs: [0.0, 2.0, 0.0, 0.0, 0.0],
            ref0: 0.0,
            ref1: 0.0,
        }]);

        let base = BaseState::stationary(Se3::identity());
        let mut ws = EqualityWorkspace::default();
        let mut out_ws = EqualityEvaluation::default();
        let mut out_ref = EqualityEvaluation::default();

        for step in 0..4 {
            let qpos = [0.2 * f64::from(step) + 0.1, -0.15 * f64::from(step) + 0.3];
            let qvel = [0.4 - 0.1 * f64::from(step), -0.25 + 0.05 * f64::from(step)];
            evaluate_equalities_with_workspace_into(
                &model,
                base,
                &qpos,
                &qvel,
                &set,
                &mut ws,
                &mut out_ws,
            )
            .expect("ws eval");
            evaluate_equalities_into(&model, base, &qpos, &qvel, &set, &mut out_ref)
                .expect("ref eval");
            assert_eq!(out_ws.active_rows, out_ref.active_rows);
            assert_eq!(out_ws.cpos[0].to_bits(), out_ref.cpos[0].to_bits());
            assert_eq!(out_ws.cvel[0].to_bits(), out_ref.cvel[0].to_bits());
            assert_eq!(out_ws.jdot_qvel[0].to_bits(), out_ref.jdot_qvel[0].to_bits());
            assert_eq!(out_ws.jacobian_row(0), out_ref.jacobian_row(0));
            assert!(
                ws.compiled_tendons.len() == 1 && ws.compiled_tendons[0].is_some(),
                "TendonPoly compiled tendons must stay cached across steps"
            );
        }
    }
}
