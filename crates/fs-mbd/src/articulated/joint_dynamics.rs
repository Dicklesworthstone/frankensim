#![forbid(unsafe_code)]
//! First-class joint dynamics: reflected rotor inertia (`armature`), unilateral
//! limit stops (scalar and `Ball` cone), dry bearing `frictionloss`, passive
//! joint springs/dampers (including quaternion `spring_ref` and odd-polynomial
//! damping), and per-body gravity compensation (`gravcomp` / pre-clamp
//! `act_gravcomp`) with double-double first-law energy-ledger receipts.
//!
//! Conventions follow MuJoCo 4.1.1:
//! - Reflected inertia `M(i,i) += armature + sum(actuator_armature * gear^2)`
//!   enters both ABA and tree-sparse CRBA (`engine_core_smooth.c:2137`,
//!   `engine_core_util.c:2360-2405`).
//! - Unilateral limits activate when `dist < margin` (or `dist <= 0` for exact
//!   touch at `margin == 0`): `dist = side * (range - q)` with `J = -side` for
//!   scalar joints (`side = -1` lower, `+1` upper), and
//!   `dist = max_angle - ||log(q)||` with `J = -axis_hat` for `Ball` joints
//!   (`engine_core_constraint.c:1446-1566`).
//! - Dry `frictionloss` enforces `|f_i| <= tau_loss_i` per velocity DOF
//!   (`engine_core_constraint.c:1351-1441`) with exact zero-creep sticking.
//! - Passive springs apply `-k * (q - spring_ref)` for scalar joints and
//!   `-k * log(spring_ref_quat^{-1} * q)` for `Ball` (and `Free` rotational)
//!   joints (`engine_passive.c:854-916`); passive dampers apply odd-polynomial
//!   `-v * (d0 + d1 * |v| + d2 * v^2)` (`engine_util_misc.c:2763-2774`).
//! - Body gravity compensation applies `F = -(m * body_gravcomp) * g` at each
//!   body's COM (`engine_passive.c:1026-1047`). When `act_gravcomp` is set on a
//!   joint, its projected compensation torque is added to `qfrc_actuator`
//!   **before** clamping against the joint's declared `effort` limit
//!   (`engine_forward.c:988-1007`).

use super::tree_sparse::{TreeBoundary, TreeSparseFactor, TreeSparseMatrix, crba_into};
use super::workspace::ArticulatedWorkspace;
use super::{
    ArticulatedBodyPass, ArticulatedError, ArticulatedModel, BaseState, ForwardDynamics, JointKind,
    Kinematics, canonical_normalized_quat, ensure_finite_scalar, forward_dynamics_unclamped_into,
    forward_kinematics_scratch, integrate_pos_into, inverse_dynamics_scratch,
    momentum_increment_from_kinematics, parse_unit_quaternion, require_len,
    validate_external_wrenches, validate_slice, validate_twist, validate_vec3, wrench_plus,
};
use crate::kinetic_energy::MomentumWork;
use fs_ga::{Mat6, Quat, Se3, So3, So3Tangent, Twist, Vec3, Wrench};
use fs_math::{dd::Dd, det};
use fs_ports::component::Receipt;

const DEFAULT_MAX_PGS_ITERS: usize = 500;
const DEFAULT_KKT_TOLERANCE: f64 = 1.0e-14;
const DEFAULT_MAX_LIMIT_SUBSTEPS: usize = 16;
const STOP_CONTACT_TOL: f64 = 1.0e-12;
const IMPACT_VEL_TOL: f64 = 1.0e-15;
const BALL_AXIS_TOL: f64 = 1.0e-12;
const BALL_COT_TOL: f64 = 1.0e-8;
const TOI_BISECTION_ITERS: usize = 54;
const CHOLESKY_POLISH_MAX_ROWS: usize = 64;
const CHOLESKY_PIVOT_TOL: f64 = 1.0e-14;
const STICK_INTERIOR_REL_MARGIN: f64 = 1.0e-12;
const STICK_ZERO_SNAP_TOL: f64 = 1.0e-12;
const MIN_DIAG_PIVOT: f64 = 1.0e-18;
const RESTITUTION_ANOMALY_ULP: f64 = 64.0 * f64::EPSILON;

const IDENTITY_QUAT: Quat = Quat {
    w: 1.0,
    x: 0.0,
    y: 0.0,
    z: 0.0,
};

const ZERO_VEC3: Vec3 = Vec3 {
    x: 0.0,
    y: 0.0,
    z: 0.0,
};

/// Handling policy for declared joint position (or `Ball` cone) limits.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum JointLimitPolicy {
    /// Legacy refusal contract: return [`ArticulatedError::JointLimitViolation`]
    /// when a coordinate lies outside its declared position bounds.
    #[default]
    Refuse,
    /// Physical unilateral stop constraint activated when `dist < margin`
    /// (or `dist <= 0` when `margin == 0`).
    UnilateralConstraint {
        /// Activation distance margin (`>= 0`; `[rad]` for revolute/helical/ball,
        /// `[m]` for prismatic).
        margin: f64,
        /// Newton normal velocity restitution coefficient in `[0.0, 1.0]`.
        restitution: f64,
        /// Nonnegative compliance regularization (`0.0` = rigid hard stop;
        /// `> 0.0` = compliant cushion with stiffness `1 / compliance`).
        compliance: f64,
    },
}

impl JointLimitPolicy {
    /// Construct and validate a [`Self::UnilateralConstraint`] policy.
    pub fn unilateral(
        margin: f64,
        restitution: f64,
        compliance: f64,
    ) -> Result<Self, ArticulatedError> {
        let policy = Self::UnilateralConstraint {
            margin,
            restitution,
            compliance,
        };
        policy.validate()?;
        Ok(policy)
    }

    /// Validate that all numeric parameters are finite and in physical bounds.
    pub fn validate(self) -> Result<(), ArticulatedError> {
        match self {
            Self::Refuse => Ok(()),
            Self::UnilateralConstraint {
                margin,
                restitution,
                compliance,
            } => {
                if !margin.is_finite() || margin < 0.0 {
                    return Err(ArticulatedError::InvalidJointDynamics {
                        field: "limit_policy.margin",
                        value: margin,
                    });
                }
                if !restitution.is_finite() || !(0.0..=1.0).contains(&restitution) {
                    return Err(ArticulatedError::InvalidJointDynamics {
                        field: "limit_policy.restitution",
                        value: restitution,
                    });
                }
                if !compliance.is_finite() || compliance < 0.0 {
                    return Err(ArticulatedError::InvalidJointDynamics {
                        field: "limit_policy.compliance",
                        value: compliance,
                    });
                }
                Ok(())
            }
        }
    }

    /// Whether this policy enforces limits as unilateral physical constraints
    /// rather than aborting with [`ArticulatedError::JointLimitViolation`].
    #[must_use]
    pub const fn is_unilateral(self) -> bool {
        matches!(self, Self::UnilateralConstraint { .. })
    }
}

/// Validated joint-level physical dynamics parameters (all defaulted to zero so
/// legacy models remain bit-for-bit unchanged).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JointDynamicsParams {
    armature: f64,
    inherited_armature: f64,
    damping: f64,
    damping_poly: [f64; 2],
    stiffness: f64,
    stiffness_poly: [f64; 2],
    spring_ref: f64,
    spring_ref_quat: Quat,
    spring_ref_translation: Vec3,
    spring_yield: Option<f64>,
    frictionloss: f64,
    limit_policy: JointLimitPolicy,
    ball_cone_limit: Option<f64>,
}

impl Default for JointDynamicsParams {
    fn default() -> Self {
        Self::ZERO
    }
}

impl JointDynamicsParams {
    /// Zeroed legacy-compatible parameter set (`JointLimitPolicy::Refuse`,
    /// identity quaternion rest orientation, all inertias/losses zero).
    pub const ZERO: Self = Self {
        armature: 0.0,
        inherited_armature: 0.0,
        damping: 0.0,
        damping_poly: [0.0, 0.0],
        stiffness: 0.0,
        stiffness_poly: [0.0, 0.0],
        spring_ref: 0.0,
        spring_ref_quat: IDENTITY_QUAT,
        spring_ref_translation: ZERO_VEC3,
        spring_yield: None,
        frictionloss: 0.0,
        limit_policy: JointLimitPolicy::Refuse,
        ball_cone_limit: None,
    };

    /// Set joint-level `dof_armature` (`>= 0`, finite; `kg*m^2` for rotational
    /// DOFs, `kg` for translational DOFs).
    pub fn with_armature(mut self, armature: f64) -> Result<Self, ArticulatedError> {
        require_nonneg_finite("joint.armature", armature)?;
        let total = armature + self.inherited_armature;
        if !total.is_finite() {
            return Err(ArticulatedError::InvalidJointDynamics {
                field: "joint.effective_armature",
                value: total,
            });
        }
        self.armature = armature;
        Ok(self)
    }

    /// Accumulate reflected rotor inertia `actuator_armature * gear^2` from an
    /// attached geared actuator (`engine_core_util.c:2360-2405`).
    pub fn add_actuator_armature(
        mut self,
        actuator_armature: f64,
        gear: f64,
    ) -> Result<Self, ArticulatedError> {
        let reflected = reflected_actuator_armature(actuator_armature, gear)?;
        let updated = self.inherited_armature + reflected;
        let total = self.armature + updated;
        if !updated.is_finite() || !total.is_finite() {
            return Err(ArticulatedError::InvalidJointDynamics {
                field: "joint.inherited_armature",
                value: total,
            });
        }
        self.inherited_armature = updated;
        Ok(self)
    }

    /// Replace inherited actuator armature with a single `actuator_armature * gear^2`
    /// contribution.
    pub fn with_actuator_armature(
        mut self,
        actuator_armature: f64,
        gear: f64,
    ) -> Result<Self, ArticulatedError> {
        let reflected = reflected_actuator_armature(actuator_armature, gear)?;
        let total = self.armature + reflected;
        if !total.is_finite() {
            return Err(ArticulatedError::InvalidJointDynamics {
                field: "joint.inherited_armature",
                value: total,
            });
        }
        self.inherited_armature = reflected;
        Ok(self)
    }

    /// Set linear viscous joint damping (`>= 0`, finite).
    pub fn with_damping(mut self, damping: f64) -> Result<Self, ArticulatedError> {
        require_nonneg_finite("joint.damping", damping)?;
        self.damping = damping;
        Ok(self)
    }

    /// Set nonnegative odd-polynomial damping coefficients `[d1, d2]` so that
    /// `tau_damper = -v * (damping + d1 * |v| + d2 * v^2)`.
    pub fn with_damping_poly(mut self, damping_poly: [f64; 2]) -> Result<Self, ArticulatedError> {
        require_nonneg_finite("joint.damping_poly[0]", damping_poly[0])?;
        require_nonneg_finite("joint.damping_poly[1]", damping_poly[1])?;
        self.damping_poly = damping_poly;
        Ok(self)
    }

    /// Set passive linear joint spring stiffness (`>= 0`, finite).
    pub fn with_stiffness(mut self, stiffness: f64) -> Result<Self, ArticulatedError> {
        require_nonneg_finite("joint.stiffness", stiffness)?;
        self.stiffness = stiffness;
        Ok(self)
    }

    /// Set higher-order polynomial joint spring stiffness coefficients `[k1, k2]`
    /// (MuJoCo `jnt_stiffnesspoly`, `mju_polyForce(..., flg_odd = 0)`):
    /// - Scalar joints: `tau = -x * (stiffness + k1 * x + k2 * x^2)` with
    ///   `U(x) = 0.5*stiffness*x^2 + (1/3)*k1*x^3 + 0.25*k2*x^4`.
    /// - `Ball` / `Free` joints: `tau = -(stiffness + k1 * r + k2 * r^2) * dif`
    ///   where `r = ||dif||`, with `U(r) = 0.5*stiffness*r^2 + (1/3)*k1*r^3 + 0.25*k2*r^4`.
    pub fn with_stiffness_poly(
        mut self,
        stiffness_poly: [f64; 2],
    ) -> Result<Self, ArticulatedError> {
        if !stiffness_poly[0].is_finite() {
            return Err(ArticulatedError::InvalidJointDynamics {
                field: "joint.stiffness_poly[0]",
                value: stiffness_poly[0],
            });
        }
        if !stiffness_poly[1].is_finite() {
            return Err(ArticulatedError::InvalidJointDynamics {
                field: "joint.stiffness_poly[1]",
                value: stiffness_poly[1],
            });
        }
        self.stiffness_poly = stiffness_poly;
        Ok(self)
    }

    /// Enable elastic-plastic spring yield threshold (`>= 0`, finite; MuJoCo
    /// `jnt_springyield`). Supported on `Revolute`, `Prismatic`, `Helical`, and
    /// `Ball` joints; refused on `Fixed` and `Free` joints.
    ///
    /// When `|q - q_spring| > yield` (or `||log(q_spring^-1 * q)|| > yield` for
    /// `Ball`), [`apply_joint_plastic_return_map`] advances the mutable rest
    /// reference stored in [`JointPlasticState`] (`StateMask::PLASTIC`) onto the
    /// yield surface and books the exact double-double potential-energy drop as
    /// irreversible plastic dissipation.
    pub fn with_spring_yield(mut self, spring_yield: f64) -> Result<Self, ArticulatedError> {
        require_nonneg_finite("joint.spring_yield", spring_yield)?;
        self.spring_yield = Some(spring_yield);
        Ok(self)
    }

    /// Disable joint spring plasticity (`spring_yield = None`).
    #[must_use]
    pub const fn without_spring_yield(mut self) -> Self {
        self.spring_yield = None;
        self
    }

    /// Set scalar spring rest coordinate (`qpos_spring`, finite).
    pub fn with_spring_ref(mut self, spring_ref: f64) -> Result<Self, ArticulatedError> {
        if !spring_ref.is_finite() {
            return Err(ArticulatedError::InvalidJointDynamics {
                field: "joint.spring_ref",
                value: spring_ref,
            });
        }
        self.spring_ref = spring_ref;
        Ok(self)
    }

    /// Set validated unit-quaternion spring rest orientation for `Ball` (and
    /// `Free` rotational) joints. Stored in canonical positive-scalar sign.
    pub fn with_spring_ref_quat(mut self, quat: Quat) -> Result<Self, ArticulatedError> {
        let so3 = validate_unit_quat_param(quat)?;
        self.spring_ref_quat = *so3.as_quat();
        Ok(self)
    }

    /// Set translational spring rest position `[m]` for `Free` joints.
    pub fn with_spring_ref_translation(
        mut self,
        translation: Vec3,
    ) -> Result<Self, ArticulatedError> {
        validate_vec3(translation, "joint.spring_ref_translation")?;
        self.spring_ref_translation = translation;
        Ok(self)
    }

    /// Set dry bearing Coulomb friction bound `tau_loss` (`>= 0`, finite;
    /// `|f_i| <= tau_loss`).
    pub fn with_frictionloss(mut self, frictionloss: f64) -> Result<Self, ArticulatedError> {
        require_nonneg_finite("joint.frictionloss", frictionloss)?;
        self.frictionloss = frictionloss;
        Ok(self)
    }

    /// Set unilateral vs refusal handling policy for joint position limits.
    pub fn with_limit_policy(mut self, policy: JointLimitPolicy) -> Result<Self, ArticulatedError> {
        policy.validate()?;
        self.limit_policy = policy;
        Ok(self)
    }

    /// Set spherical cone half-angle limit `theta_max` in `[0, pi]` `[rad]`
    /// for a [`JointKind::Ball`] joint.
    pub fn with_ball_cone_limit(mut self, max_angle_rad: f64) -> Result<Self, ArticulatedError> {
        if !max_angle_rad.is_finite() || !(0.0..=core::f64::consts::PI).contains(&max_angle_rad) {
            return Err(ArticulatedError::InvalidJointDynamics {
                field: "joint.ball_cone_limit",
                value: max_angle_rad,
            });
        }
        self.ball_cone_limit = Some(max_angle_rad);
        Ok(self)
    }

    /// Direct joint `dof_armature` (`>= 0`).
    #[must_use]
    pub const fn armature(&self) -> f64 {
        self.armature
    }

    /// Inherited `sum(actuator_armature * gear^2)` (`>= 0`).
    #[must_use]
    pub const fn inherited_armature(&self) -> f64 {
        self.inherited_armature
    }

    /// Total effective diagonal armature `armature + inherited_armature` (`>= 0`).
    #[must_use]
    pub const fn effective_armature(&self) -> f64 {
        self.armature + self.inherited_armature
    }

    /// Linear viscous damping (`>= 0`).
    #[must_use]
    pub const fn damping(&self) -> f64 {
        self.damping
    }

    /// Odd-polynomial damping coefficients `[d1, d2]` (each `>= 0`).
    #[must_use]
    pub const fn damping_poly(&self) -> [f64; 2] {
        self.damping_poly
    }

    /// Linear spring stiffness (`>= 0`).
    #[must_use]
    pub const fn stiffness(&self) -> f64 {
        self.stiffness
    }

    /// Higher-order polynomial spring stiffness coefficients `[k1, k2]`.
    #[must_use]
    pub const fn stiffness_poly(&self) -> [f64; 2] {
        self.stiffness_poly
    }

    /// Whether this joint has any nonzero linear or polynomial spring stiffness.
    #[must_use]
    pub const fn has_spring(&self) -> bool {
        self.stiffness != 0.0 || self.stiffness_poly[0] != 0.0 || self.stiffness_poly[1] != 0.0
    }

    /// Optional elastic-plastic spring yield threshold (`>= 0` when enabled).
    #[must_use]
    pub const fn spring_yield(&self) -> Option<f64> {
        self.spring_yield
    }

    /// Scalar spring rest coordinate.
    #[must_use]
    pub const fn spring_ref(&self) -> f64 {
        self.spring_ref
    }

    /// Canonical unit-quaternion spring rest orientation for `Ball`/`Free` joints.
    #[must_use]
    pub const fn spring_ref_quat(&self) -> Quat {
        self.spring_ref_quat
    }

    /// Translational spring rest position for `Free` joints.
    #[must_use]
    pub const fn spring_ref_translation(&self) -> Vec3 {
        self.spring_ref_translation
    }

    /// Dry bearing friction bound `tau_loss` (`>= 0`).
    #[must_use]
    pub const fn frictionloss(&self) -> f64 {
        self.frictionloss
    }

    /// Active joint position limit policy.
    #[must_use]
    pub const fn limit_policy(&self) -> JointLimitPolicy {
        self.limit_policy
    }

    /// Optional `Ball` cone half-angle limit `[rad]` in `[0, pi]`.
    #[must_use]
    pub const fn ball_cone_limit(&self) -> Option<f64> {
        self.ball_cone_limit
    }

    /// Validate all fields independent of joint kind.
    pub fn validate(&self) -> Result<(), ArticulatedError> {
        require_nonneg_finite("joint.armature", self.armature)?;
        require_nonneg_finite("joint.inherited_armature", self.inherited_armature)?;
        let total = self.armature + self.inherited_armature;
        if !total.is_finite() {
            return Err(ArticulatedError::InvalidJointDynamics {
                field: "joint.effective_armature",
                value: total,
            });
        }
        require_nonneg_finite("joint.damping", self.damping)?;
        require_nonneg_finite("joint.damping_poly[0]", self.damping_poly[0])?;
        require_nonneg_finite("joint.damping_poly[1]", self.damping_poly[1])?;
        require_nonneg_finite("joint.stiffness", self.stiffness)?;
        if !self.stiffness_poly[0].is_finite() {
            return Err(ArticulatedError::InvalidJointDynamics {
                field: "joint.stiffness_poly[0]",
                value: self.stiffness_poly[0],
            });
        }
        if !self.stiffness_poly[1].is_finite() {
            return Err(ArticulatedError::InvalidJointDynamics {
                field: "joint.stiffness_poly[1]",
                value: self.stiffness_poly[1],
            });
        }
        if let Some(y) = self.spring_yield {
            require_nonneg_finite("joint.spring_yield", y)?;
        }
        if !self.spring_ref.is_finite() {
            return Err(ArticulatedError::InvalidJointDynamics {
                field: "joint.spring_ref",
                value: self.spring_ref,
            });
        }
        let _ = validate_unit_quat_param(self.spring_ref_quat)?;
        validate_vec3(self.spring_ref_translation, "joint.spring_ref_translation")?;
        require_nonneg_finite("joint.frictionloss", self.frictionloss)?;
        self.limit_policy.validate()?;
        if let Some(theta) = self.ball_cone_limit
            && (!theta.is_finite() || !(0.0..=core::f64::consts::PI).contains(&theta))
        {
            return Err(ArticulatedError::InvalidJointDynamics {
                field: "joint.ball_cone_limit",
                value: theta,
            });
        }
        Ok(())
    }

    /// Validate fields and joint-kind compatibility.
    pub fn validate_for_kind(&self, kind: JointKind) -> Result<(), ArticulatedError> {
        self.validate()?;
        if let Some(theta) = self.ball_cone_limit
            && kind != JointKind::Ball
        {
            return Err(ArticulatedError::InvalidJointDynamics {
                field: "joint.ball_cone_limit",
                value: theta,
            });
        }
        if kind == JointKind::Fixed {
            for (field, value) in [
                ("fixed_joint.armature", self.armature),
                ("fixed_joint.inherited_armature", self.inherited_armature),
                ("fixed_joint.damping", self.damping),
                ("fixed_joint.damping_poly[0]", self.damping_poly[0]),
                ("fixed_joint.damping_poly[1]", self.damping_poly[1]),
                ("fixed_joint.stiffness", self.stiffness),
                ("fixed_joint.stiffness_poly[0]", self.stiffness_poly[0].abs()),
                ("fixed_joint.stiffness_poly[1]", self.stiffness_poly[1].abs()),
                ("fixed_joint.frictionloss", self.frictionloss),
            ] {
                if value > 0.0 {
                    return Err(ArticulatedError::InvalidJointDynamics { field, value });
                }
            }
            if let Some(y) = self.spring_yield {
                return Err(ArticulatedError::InvalidJointDynamics {
                    field: "fixed_joint.spring_yield",
                    value: y,
                });
            }
        }
        if kind == JointKind::Free
            && let Some(y) = self.spring_yield
        {
            return Err(ArticulatedError::InvalidJointDynamics {
                field: "free_joint.spring_yield",
                value: y,
            });
        }
        Ok(())
    }
}

/// Compute reflected rotor inertia `actuator_armature * gear^2` with strict
/// finiteness and nonnegativity checks (`engine_core_util.c:2360-2405`).
pub fn reflected_actuator_armature(
    actuator_armature: f64,
    gear: f64,
) -> Result<f64, ArticulatedError> {
    require_nonneg_finite("actuator.armature", actuator_armature)?;
    if !gear.is_finite() {
        return Err(ArticulatedError::InvalidJointDynamics {
            field: "actuator.gear",
            value: gear,
        });
    }
    let gear2 = gear * gear;
    let reflected = actuator_armature * gear2;
    if !gear2.is_finite() || !reflected.is_finite() {
        return Err(ArticulatedError::InvalidJointDynamics {
            field: "actuator.reflected_armature",
            value: reflected,
        });
    }
    Ok(reflected)
}

/// Effective even damping coefficient `d0 + d1 * |v| + d2 * v^2` so the
/// resulting torque `-v * coeff` is odd and strictly dissipative for
/// nonnegative coefficients (`mju_polyForce` with `flg_odd = 1`).
#[must_use]
pub fn odd_poly_damping_coeff(linear: f64, poly: [f64; 2], velocity: f64) -> f64 {
    let av = velocity.abs();
    linear + poly[0] * av + poly[1] * (av * av)
}

/// Exact derivative `d/dv (v * (d0 + d1 * |v| + d2 * v^2)) = d0 + 2*d1*|v| + 3*d2*v^2`
/// (`mjd_xPolyForce` with `flg_odd = 1`).
#[must_use]
pub fn odd_poly_damping_derivative(linear: f64, poly: [f64; 2], velocity: f64) -> f64 {
    let av = velocity.abs();
    linear + 2.0 * poly[0] * av + 3.0 * poly[1] * (av * av)
}

/// Polynomial spring stiffness coefficient `k0 + k1 * x + k2 * x^2` such that
/// `force = -x * poly_spring_force_coeff(k0, [k1, k2], x)`
/// (MuJoCo `mju_polyForce` with `flg_odd = 0`).
#[must_use]
pub fn poly_spring_force_coeff(linear: f64, poly: [f64; 2], displacement: f64) -> f64 {
    linear + poly[0] * displacement + poly[1] * (displacement * displacement)
}

/// Exact tangent stiffness `d/dx (x * (k0 + k1 * x + k2 * x^2)) = k0 + 2*k1*x + 3*k2*x^2`
/// (MuJoCo `mjd_xPolyForce` with `flg_odd = 0`).
#[must_use]
pub fn poly_spring_tangent_stiffness(linear: f64, poly: [f64; 2], displacement: f64) -> f64 {
    linear + 2.0 * poly[0] * displacement + 3.0 * poly[1] * (displacement * displacement)
}

/// Exact elastic potential energy `integral_0^x t * (k0 + k1*t + k2*t^2) dt`
/// `= 0.5*k0*x^2 + (1/3)*k1*x^3 + 0.25*k2*x^4`
/// (MuJoCo `mju_polyPotential` with `flg_odd = 0`).
#[must_use]
pub fn poly_spring_potential(linear: f64, poly: [f64; 2], displacement: f64) -> f64 {
    poly_spring_potential_dd(linear, poly, displacement).to_f64()
}

pub(crate) fn poly_spring_potential_dd(linear: f64, poly: [f64; 2], displacement: f64) -> Dd {
    if poly[0] == 0.0 && poly[1] == 0.0 {
        return Dd::from_f64(0.5 * linear) * Dd::from_f64(displacement * displacement);
    }
    let x = Dd::from_f64(displacement);
    let x2 = x * x;
    let x3 = x2 * x;
    let x4 = x2 * x2;
    let mut u = Dd::from_f64(0.5) * Dd::from_f64(linear) * x2;
    if poly[0] != 0.0 {
        u = u + (Dd::from_f64(poly[0]) * x3) / Dd::from_f64(3.0);
    }
    if poly[1] != 0.0 {
        u = u + Dd::from_f64(0.25) * Dd::from_f64(poly[1]) * x4;
    }
    u
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlasticSlot {
    Scalar(usize),
    Ball(usize),
}

/// Per-joint mutable plastic spring reference state backing [`crate::state_mask::StateMask::PLASTIC`]
/// (MuJoCo `d->plastic` for joints declaring `spring_yield`).
///
/// Stores `1` scalar (`q_spring`) for every plastic scalar joint (`Revolute`,
/// `Prismatic`, `Helical`) and `4` canonical unit-quaternion scalars (`[w, x, y, z]`)
/// for every plastic `Ball` joint, in ascending link order.
#[derive(Debug, Clone, PartialEq)]
pub struct JointPlasticState {
    slots: Vec<Option<PlasticSlot>>,
    values: Vec<f64>,
}

impl JointPlasticState {
    /// Allocate and initialize plastic spring references from each joint's undeformed
    /// `spring_ref` / `spring_ref_quat` for all joints in `model` declaring `spring_yield`.
    #[must_use]
    pub fn from_model(model: &ArticulatedModel) -> Self {
        let mut slots = Vec::with_capacity(model.link_count());
        let mut values = Vec::new();
        for link in model.links() {
            let joint = link.joint();
            let dyn_p = joint.dynamics();
            if dyn_p.spring_yield().is_some() {
                match joint.kind() {
                    JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                        let adr = values.len();
                        values.push(dyn_p.spring_ref());
                        slots.push(Some(PlasticSlot::Scalar(adr)));
                    }
                    JointKind::Ball => {
                        let adr = values.len();
                        let q = dyn_p.spring_ref_quat();
                        values.extend_from_slice(&[q.w, q.x, q.y, q.z]);
                        slots.push(Some(PlasticSlot::Ball(adr)));
                    }
                    JointKind::Fixed | JointKind::Free => {
                        slots.push(None);
                    }
                }
            } else {
                slots.push(None);
            }
        }
        Self { slots, values }
    }

    /// Total number of flat `f64` scalars in this plastic state (`nplastic` for `StateLayout`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns `true` when no joint in the model declares `spring_yield`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Flat offset of link `link`'s plastic slot inside [`Self::as_slice`], if plastic.
    #[must_use]
    pub fn link_adr(&self, link: usize) -> Option<usize> {
        match self.slots.get(link).copied().flatten()? {
            PlasticSlot::Scalar(adr) | PlasticSlot::Ball(adr) => Some(adr),
        }
    }

    /// Borrow the packed canonical `StateMask::PLASTIC` slice.
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.values
    }

    /// Read the current plastic scalar spring reference for `link`, if `link` is a
    /// plastic scalar joint.
    #[must_use]
    pub fn scalar_spring_ref(&self, link: usize) -> Option<f64> {
        match self.slots.get(link).copied().flatten()? {
            PlasticSlot::Scalar(adr) => self.values.get(adr).copied(),
            PlasticSlot::Ball(_) => None,
        }
    }

    /// Read the current plastic quaternion spring reference for `link`, if `link` is a
    /// plastic `Ball` joint.
    #[must_use]
    pub fn ball_spring_ref_quat(&self, link: usize) -> Option<Quat> {
        match self.slots.get(link).copied().flatten()? {
            PlasticSlot::Ball(adr) => {
                let s = self.values.get(adr..adr + 4)?;
                Some(Quat {
                    w: s[0],
                    x: s[1],
                    y: s[2],
                    z: s[3],
                })
            }
            PlasticSlot::Scalar(_) => None,
        }
    }

    /// Encode plastic references into a flat `StateMask::PLASTIC` slice without allocating.
    pub fn encode_into(&self, out: &mut [f64]) -> Result<usize, ArticulatedError> {
        require_len("joint_plastic.encode_out", out.len(), self.values.len())?;
        out.copy_from_slice(&self.values);
        Ok(self.values.len())
    }

    /// Atomically validate and unpack a flat `StateMask::PLASTIC` slice into `self`.
    ///
    /// Refuses wrong lengths, non-finite values, model/layout mismatches, or non-unit
    /// quaternions on any plastic `Ball` slot without partially mutating `self`.
    pub fn decode_from(
        &mut self,
        model: &ArticulatedModel,
        src: &[f64],
    ) -> Result<(), ArticulatedError> {
        self.check_layout_matches(model)?;
        require_len("joint_plastic.decode_src", src.len(), self.values.len())?;
        validate_slice(src, "joint_plastic.decode_src")?;
        let mut staged = src.to_vec();
        for (link_idx, slot) in self.slots.iter().enumerate() {
            if let Some(PlasticSlot::Ball(adr)) = *slot {
                let rot = parse_unit_quaternion(link_idx, &src[adr..adr + 4])?;
                let canon = canonical_normalized_quat(*rot.as_quat(), "joint_plastic.ball_quat")?;
                staged[adr..adr + 4].copy_from_slice(&canon);
            }
        }
        self.values.copy_from_slice(&staged);
        Ok(())
    }

    /// Reset all plastic references back to the model's undeformed `spring_ref` /
    /// `spring_ref_quat` without heap allocation.
    pub fn reset_to_model(&mut self, model: &ArticulatedModel) -> Result<(), ArticulatedError> {
        self.check_layout_matches(model)?;
        for (link, slot) in model.links().iter().zip(self.slots.iter()) {
            let dyn_p = link.joint().dynamics();
            match *slot {
                Some(PlasticSlot::Scalar(adr)) => {
                    self.values[adr] = dyn_p.spring_ref();
                }
                Some(PlasticSlot::Ball(adr)) => {
                    let q = dyn_p.spring_ref_quat();
                    self.values[adr..adr + 4].copy_from_slice(&[q.w, q.x, q.y, q.z]);
                }
                None => {}
            }
        }
        Ok(())
    }

    /// Validate that `self`'s slot layout, finiteness, and unit-quaternion invariants
    /// match `model`.
    pub fn validate_for_model(&self, model: &ArticulatedModel) -> Result<(), ArticulatedError> {
        self.check_layout_matches(model)?;
        validate_slice(&self.values, "joint_plastic.values")?;
        for (link_idx, slot) in self.slots.iter().enumerate() {
            if let Some(PlasticSlot::Ball(adr)) = *slot {
                let _ = parse_unit_quaternion(link_idx, &self.values[adr..adr + 4])?;
            }
        }
        Ok(())
    }

    fn check_layout_matches(&self, model: &ArticulatedModel) -> Result<(), ArticulatedError> {
        if self.slots.len() != model.link_count() {
            return Err(ArticulatedError::WorkspaceModelMismatch);
        }
        let mut expected_len = 0usize;
        for (link, slot) in model.links().iter().zip(self.slots.iter()) {
            let joint = link.joint();
            let has_yield = joint.dynamics().spring_yield().is_some();
            let expected_slot = if has_yield {
                match joint.kind() {
                    JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                        let s = PlasticSlot::Scalar(expected_len);
                        expected_len += 1;
                        Some(s)
                    }
                    JointKind::Ball => {
                        let s = PlasticSlot::Ball(expected_len);
                        expected_len += 4;
                        Some(s)
                    }
                    JointKind::Fixed | JointKind::Free => None,
                }
            } else {
                None
            };
            if *slot != expected_slot {
                return Err(ArticulatedError::WorkspaceModelMismatch);
            }
        }
        if self.values.len() != expected_len {
            return Err(ArticulatedError::WorkspaceModelMismatch);
        }
        Ok(())
    }
}

/// Receipt emitted by [`apply_joint_plastic_return_map`] recording exact double-double
/// elastic-potential dissipation across yielded joints.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlasticReturnReceipt {
    /// Number of joints whose trial deformation exceeded `spring_yield` and yielded.
    pub yielded_joints: usize,
    /// Stored passive joint spring potential energy immediately before the return map `[J]`.
    pub spring_energy_before_j: f64,
    /// Stored passive joint spring potential energy immediately after the return map `[J]`.
    pub spring_energy_after_j: f64,
    /// Elastic potential energy dropped by plastic yielding
    /// (`spring_energy_before_j - spring_energy_after_j`, `[J]`).
    pub plastic_dissipated_j: f64,
    /// Maximum plastic slip `max_j (|x_trial| - yield)` across yielded joints (`[rad]` or `[m]`).
    pub max_plastic_slip: f64,
}

/// Which bound generated an [`ActiveLimitRow`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimitSide {
    /// Lower scalar limit (`dist = q - lower`, `J = +1`).
    Lower,
    /// Upper scalar limit (`dist = upper - q`, `J = -1`).
    Upper,
    /// Spherical `Ball` cone limit (`dist = max_angle - ||log(q)||`, `J = -axis_hat`).
    BallCone,
}

/// One active unilateral joint-limit constraint row (`dist < margin` or `dist <= 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActiveLimitRow {
    /// Link index carrying the limited joint.
    pub link: usize,
    /// Starting velocity DOF index in compact generalized ordering.
    pub dof_start: usize,
    /// Number of contiguous velocity DOFs touched (`1` scalar, `3` `Ball`).
    pub dof_count: usize,
    /// Bound side (`Lower`, `Upper`, or `BallCone`).
    pub side: LimitSide,
    /// Signed distance to the limit boundary (`>= 0` inside, `< 0` penetrated).
    pub dist: f64,
    /// Declared activation margin (`>= 0`).
    pub margin: f64,
    /// Declared Newton restitution coefficient in `[0, 1]`.
    pub restitution: f64,
    /// Declared diagonal compliance (`0` = rigid hard stop).
    pub compliance: f64,
    /// Local Jacobian entries `J[dof_start..dof_start + dof_count]`.
    pub jacobian_local: [f64; 3],
    /// Exact acceleration-level bias `Jdot(q, qvel) * qvel` (`0` for scalar
    /// joints, `-0.5 * cot(angle / 2) * ||omega_perp||^2` for `Ball` cone).
    pub jdot_qvel: f64,
}

impl ActiveLimitRow {
    /// Evaluate `J * qvel` (`< 0` means approaching the limit barrier).
    #[must_use]
    pub fn velocity(&self, qvel: &[f64]) -> f64 {
        let mut sum = 0.0;
        for k in 0..self.dof_count {
            sum += self.jacobian_local[k] * qvel[self.dof_start + k];
        }
        sum
    }

    /// Scatter `J^T * scale` into a generalized vector of length `nv`.
    fn add_transpose_scaled(&self, scale: f64, out: &mut [f64]) {
        for k in 0..self.dof_count {
            out[self.dof_start + k] += self.jacobian_local[k] * scale;
        }
    }
}

/// One dry bearing `frictionloss` constraint row (`|f| <= tau_loss`, `J = e_dof`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrictionLossRow {
    /// Link index carrying the joint.
    pub link: usize,
    /// Velocity DOF index in compact generalized ordering.
    pub dof: usize,
    /// Positive dry friction bound `[N*m]` (rotational) or `[N]` (translational).
    pub tau_loss: f64,
}

/// Passive generalized force components before `act_gravcomp` routing.
#[derive(Debug, Clone, PartialEq)]
pub struct PassiveForces {
    /// Passive joint spring torque/force `qfrc_spring` (length `nv`).
    pub qfrc_spring: Vec<f64>,
    /// Passive viscous/odd-polynomial damper torque/force `qfrc_damper` (length `nv`).
    pub qfrc_damper: Vec<f64>,
    /// Projected per-body gravity compensation `qfrc_gravcomp` (length `nv`).
    pub qfrc_gravcomp: Vec<f64>,
    /// Stored passive joint spring potential energy `[J]`.
    pub spring_potential_j: f64,
}

/// Passive and actuator forces after MuJoCo-compatible pre-clamp `act_gravcomp`
/// routing (`engine_passive.c:1244-1254`, `engine_forward.c:988-1007`).
#[derive(Debug, Clone, PartialEq)]
pub struct RoutedForces {
    /// Underlying unrouted passive components (`qfrc_spring`, `qfrc_damper`, `qfrc_gravcomp`).
    pub passive: PassiveForces,
    /// Passive generalized forces (`qfrc_spring + qfrc_damper + qfrc_passive_gravcomp`).
    pub qfrc_passive: Vec<f64>,
    /// Unclamped actuator effort (`commanded + (if act_gravcomp { qfrc_gravcomp } else { 0 })`).
    pub qfrc_actuator_unclamped: Vec<f64>,
    /// Clamped actuator effort respecting each joint's declared `effort` limit.
    pub qfrc_actuator: Vec<f64>,
    /// Portion of clamped `qfrc_actuator` attributed to `act_gravcomp` (for ledger split).
    pub qfrc_gravcomp_in_actuator: Vec<f64>,
    /// Portion of clamped `qfrc_actuator` attributed to commanded effort (`qfrc_actuator - qfrc_gravcomp_in_actuator`).
    pub qfrc_command_in_actuator: Vec<f64>,
    /// Portion of `qfrc_gravcomp` routed directly to `qfrc_passive` (`act_gravcomp == false`).
    pub qfrc_passive_gravcomp: Vec<f64>,
    /// Total smooth generalized force `qfrc_passive + qfrc_actuator + applied_qfrc`.
    pub qfrc_total: Vec<f64>,
    /// Per-DOF flag indicating whether `qfrc_actuator_unclamped` exceeded the joint's effort bound.
    pub actuator_saturated: Vec<bool>,
}

/// Instantaneous mechanical energy breakdown at `(qpos, qvel)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergySnapshot {
    /// Rigid-link kinetic energy `sum 0.5 v_i^T I_i v_i` `[J]`.
    pub link_kinetic_j: f64,
    /// Reflected rotor armature kinetic energy `0.5 * sum(armature_d * qvel_d^2)` `[J]`.
    pub armature_kinetic_j: f64,
    /// Total kinetic energy `link_kinetic_j + armature_kinetic_j` `[J]`.
    pub total_kinetic_j: f64,
    /// Gravitational potential energy `-sum(m_i * g · p_com_world_i)` `[J]`.
    pub gravity_potential_j: f64,
    /// Passive joint spring potential energy `[J]`.
    pub spring_potential_j: f64,
    /// Compliant unilateral stop cushion potential energy (`0.0` when all active stops have `compliance == 0.0`) `[J]`.
    pub limit_elastic_potential_j: f64,
    /// Total stored mechanical energy `[J]`.
    pub total_stored_j: f64,
}

/// Deterministic solver configuration for unilateral limit-stop and dry
/// `frictionloss` complementarity solves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JointDynamicsSolverConfig {
    /// Maximum projected Gauss--Seidel sweeps per MLCP solve.
    pub max_pgs_iters: usize,
    /// Normalized KKT complementarity stopping tolerance (`> 0`).
    pub kkt_tolerance: f64,
    /// Maximum TOI hard-stop substeps inside a single call to [`step_joint_dynamics`].
    pub max_limit_substeps: usize,
}

impl Default for JointDynamicsSolverConfig {
    fn default() -> Self {
        Self {
            max_pgs_iters: DEFAULT_MAX_PGS_ITERS,
            kkt_tolerance: DEFAULT_KKT_TOLERANCE,
            max_limit_substeps: DEFAULT_MAX_LIMIT_SUBSTEPS,
        }
    }
}

impl JointDynamicsSolverConfig {
    /// Validate positive finite tolerances and nonzero iteration limits.
    pub fn validate(self) -> Result<(), ArticulatedError> {
        if self.max_pgs_iters == 0 {
            return Err(ArticulatedError::InvalidJointDynamics {
                field: "solver_config.max_pgs_iters",
                value: 0.0,
            });
        }
        if !self.kkt_tolerance.is_finite() || self.kkt_tolerance <= 0.0 {
            return Err(ArticulatedError::InvalidJointDynamics {
                field: "solver_config.kkt_tolerance",
                value: self.kkt_tolerance,
            });
        }
        if self.max_limit_substeps == 0 {
            return Err(ArticulatedError::InvalidJointDynamics {
                field: "solver_config.max_limit_substeps",
                value: 0.0,
            });
        }
        Ok(())
    }
}

/// Result of instantaneous acceleration-level [`forward_dynamics_with_joint_dynamics`].
#[derive(Debug, Clone, PartialEq)]
pub struct JointDynamicsForwardResult {
    /// Constrained generalized accelerations `qacc` (length `nv`).
    pub generalized_acceleration: Vec<f64>,
    /// Routed passive, gravcomp, and clamped actuator forces.
    pub routed_forces: RoutedForces,
    /// Active resting unilateral limit constraint rows included in the solve.
    pub active_limits: Vec<ActiveLimitRow>,
    /// Nonnegative unilateral limit multipliers (`lambda >= 0`, matching `active_limits`).
    pub limit_multipliers: Vec<f64>,
    /// Net generalized constraint force `J_lim^T lambda` (length `nv`).
    pub limit_forces: Vec<f64>,
    /// Dry bearing frictionloss force per DOF (`|f_i| <= tau_loss_i`, length `nv`).
    pub frictionloss_forces: Vec<f64>,
    /// Per-DOF static sticking indicator (`true` when `qvel[d] == 0`, `tau_loss > 0`, and `qacc[d] == 0`).
    pub friction_sticking: Vec<bool>,
    /// Maximum KKT complementarity residual of the acceleration-level MLCP solve.
    pub max_kkt_residual: f64,
}

/// Receipt for instantaneous fixed-configuration [`resolve_limit_impacts`].
#[derive(Debug, Clone, PartialEq)]
pub struct LimitImpactResult {
    /// Post-impact generalized velocities (length `nv`).
    pub joint_velocity_after: Vec<f64>,
    /// Active unilateral limit rows evaluated at `qpos`.
    pub active_limits: Vec<ActiveLimitRow>,
    /// Nonnegative normal limit impulses (matching `active_limits`).
    pub limit_impulses: Vec<f64>,
    /// Total kinetic energy (links + armature) before the impact `[J]`.
    pub kinetic_before_j: f64,
    /// Total kinetic energy (links + armature) after the impact `[J]`.
    pub kinetic_after_j: f64,
    /// Polarized kinetic-energy change `T_after - T_before` `[J]`.
    pub kinetic_change_j: f64,
    /// Nonnegative irreversible limit-stop dissipation `[J]`.
    pub dissipated_j: f64,
    /// Numerical / restitution-anomaly residual `[J]` (`-kinetic_change_j - dissipated_j`).
    pub numerical_loss_j: f64,
    /// Double-double closure residual `-kinetic_change_j - dissipated_j - numerical_loss_j` `[J]`.
    pub energy_residual_j: f64,
    /// Maximum KKT complementarity residual of the impulse MLCP solve.
    pub max_kkt_residual: f64,
    /// `true` if coupled multi-joint Newton restitution exceeded kinetic-energy passivity.
    pub restitution_energy_anomaly: bool,
}

/// First-law energy and constraint receipt for [`step_joint_dynamics`].
///
/// Closes in double-double precision:
/// `source_j - stored_change_j - dissipated_j - numerical_loss_j == energy_residual_j`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JointDynamicsReceipt {
    /// Total stored mechanical energy before the step `[J]`.
    pub stored_before_j: f64,
    /// Total stored mechanical energy after the step `[J]`.
    pub stored_after_j: f64,
    /// Change in stored mechanical energy `stored_after_j - stored_before_j` `[J]`.
    pub stored_change_j: f64,
    /// Link rigid-body kinetic energy after the step `[J]`.
    pub link_kinetic_after_j: f64,
    /// Reflected rotor armature kinetic energy after the step `[J]`.
    pub armature_kinetic_after_j: f64,
    /// Gravitational potential energy after the step `[J]`.
    pub gravity_potential_after_j: f64,
    /// Passive joint spring potential energy after the step `[J]`.
    pub spring_potential_after_j: f64,
    /// Compliant unilateral stop cushion potential energy after the step `[J]`.
    pub limit_elastic_potential_after_j: f64,
    /// Total irreversible physical dissipation `[J]` (`>= 0`):
    /// `frictionloss_dissipated_j + limit_dissipated_j + damper_dissipated_j + plastic_dissipated_j`.
    pub dissipated_j: f64,
    /// Irreversible dry bearing `frictionloss` dissipation `[J]` (`>= 0`).
    pub frictionloss_dissipated_j: f64,
    /// Irreversible inelastic unilateral limit-stop dissipation `[J]` (`>= 0`).
    pub limit_dissipated_j: f64,
    /// Irreversible passive viscous/odd-polynomial damper dissipation `[J]` (`>= 0`).
    pub damper_dissipated_j: f64,
    /// Irreversible elastic-plastic joint spring return-mapping dissipation `[J]` (`>= 0`).
    pub plastic_dissipated_j: f64,
    /// Total non-conservative source work supplied to the system `[J]`:
    /// `gravcomp_source_j + actuator_source_j + external_source_j`.
    pub source_j: f64,
    /// Work performed by body gravity compensation (passive + pre-clamp actuator portion) `[J]`.
    pub gravcomp_source_j: f64,
    /// Work performed by commanded actuator effort (post pre-clamp routing) `[J]`.
    pub actuator_source_j: f64,
    /// Work performed by `applied_qfrc` and `external_body_wrench` `[J]`.
    pub external_source_j: f64,
    /// Smooth truncation / quadrature loss `[J]` (`source_j - stored_change_j - dissipated_j`).
    pub numerical_loss_j: f64,
    /// Double-double closure residual `source_j - stored_change_j - dissipated_j - numerical_loss_j` `[J]`.
    pub energy_residual_j: f64,
    /// Number of instantaneous hard-stop impact events resolved during the step.
    pub limit_impact_count: usize,
    /// Number of velocity-Verlet substeps executed during the step.
    pub substeps: usize,
    /// Maximum KKT complementarity residual across all MLCP solves in the step.
    pub max_kkt_residual: f64,
    /// `true` if a coupled multi-joint Newton restitution event gained kinetic energy.
    pub restitution_energy_anomaly: bool,
    /// `true` if any joint's actuator effort was clamped during the step.
    pub any_actuator_saturated: bool,
}

impl JointDynamicsReceipt {
    /// Convert into the frozen `fs_ports::component::Receipt` ledger view.
    #[must_use]
    pub fn to_ports_receipt(&self, energy_tolerance_j: f64, solver_tolerance: f64) -> Receipt {
        Receipt {
            stored_change_j: self.stored_change_j,
            dissipated_j: self.dissipated_j,
            numerical_loss_j: self.numerical_loss_j,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j,
            residual: self.max_kkt_residual,
            tolerance: solver_tolerance,
        }
    }
}

/// Output of [`step_joint_dynamics`].
#[derive(Debug, Clone, PartialEq)]
pub struct JointDynamicsStepResult {
    /// Updated generalized configuration on `R^n × SO(3)^k × SE(3)^m` (length `nq`).
    pub qpos_after: Vec<f64>,
    /// Updated generalized velocity (length `nv`).
    pub qvel_after: Vec<f64>,
    /// Routed passive and clamped actuator forces evaluated at the step endpoint.
    pub routed_forces_end: RoutedForces,
    /// Complete first-law energy and constraint receipt.
    pub receipt: JointDynamicsReceipt,
}

/// Project per-body gravity compensation forces `F_i = -(m_i * body_gravcomp_i) * g`
/// applied at each body's COM into generalized coordinates in `O(n)` work
/// (`engine_passive.c:1026-1047`).
pub fn evaluate_gravcomp(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    gravity_world: Vec3,
) -> Result<Vec<f64>, ArticulatedError> {
    model.validate_configuration(qpos)?;
    validate_vec3(gravity_world, "gravity_world")?;
    let mut out = vec![0.0; model.dof_count()];
    evaluate_gravcomp_into(model, base, qpos, gravity_world, &mut out)?;
    Ok(out)
}

fn evaluate_gravcomp_into(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    gravity_world: Vec3,
    out: &mut [f64],
) -> Result<(), ArticulatedError> {
    out.fill(0.0);
    let has_any = model.links().iter().any(|link| link.body_gravcomp() != 0.0);
    if !has_any || gravity_world.dot(gravity_world) == 0.0 {
        return Ok(());
    }
    let n = model.link_count();
    let mut poses = vec![Se3::identity(); n];
    let mut x_up = vec![Mat6::zero(); n];
    let mut wrenches = vec![Wrench::default(); n];
    for (i, link) in model.links().iter().enumerate() {
        let joint = link.joint();
        let parent_from_child = if joint.dof_count() <= 1 {
            let coord = model.qpos_adr(i).map_or(0.0, |adr| qpos[adr]);
            link.parent_from_child_zero()
                .compose(Se3::exp(joint.motion_subspace().scale(coord))?)?
        } else {
            let (jm, _) = joint.eval_pose_and_subspace(i, model.link_qpos(i, qpos))?;
            link.parent_from_child_zero().compose(jm)?
        };
        x_up[i] = parent_from_child.inverse()?.adjoint();
        let world_from_parent = link
            .parent()
            .map_or(base.world_from_base, |parent| poses[parent]);
        poses[i] = world_from_parent.compose(parent_from_child)?;
        let gc = link.body_gravcomp();
        if gc != 0.0 {
            let force_world = gravity_world.scale(-(link.inertia().mass() * gc));
            let force_body = poses[i].rotation().inverse().rotate(force_world)?;
            let torque_body = link.inertia().center_of_mass().cross(force_body);
            wrenches[i] = Wrench::new(torque_body, force_body);
        }
    }
    for i in (0..n).rev() {
        if let Some(dof) = model.dof_index(i) {
            let joint = model.links()[i].joint();
            if joint.is_scalar() {
                out[dof] = wrenches[i].pairing(joint.motion_subspace());
            } else {
                let sub = joint.subspace_at(i, model.link_qpos(i, qpos))?;
                for col in 0..sub.nv {
                    out[dof + col] = wrenches[i].pairing(sub.cols[col]);
                }
            }
        }
        if let Some(parent) = model.links()[i].parent() {
            let propagated = x_up[i].transpose().apply_wrench(wrenches[i]);
            wrenches[parent] = wrench_plus(wrenches[parent], propagated);
        }
    }
    validate_slice(out, "joint_dynamics.qfrc_gravcomp")
}

/// Evaluate passive joint springs (linear + polynomial `stiffness_poly`, using
/// mutable plastic rest references when `plastic` is `Some`), viscous/odd-polynomial
/// dampers, and raw per-body gravity compensation (`qfrc_gravcomp`).
pub fn evaluate_passive_forces_with_plastic(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    gravity_world: Vec3,
    plastic: Option<&JointPlasticState>,
) -> Result<PassiveForces, ArticulatedError> {
    model.validate_configuration(qpos)?;
    model.validate_velocity(qvel)?;
    validate_vec3(gravity_world, "gravity_world")?;
    if let Some(p) = plastic {
        p.validate_for_model(model)?;
    }
    let nv = model.dof_count();
    let mut qfrc_spring = vec![0.0; nv];
    let mut qfrc_damper = vec![0.0; nv];
    let mut qfrc_gravcomp = vec![0.0; nv];
    let mut spring_energy = Dd::ZERO;

    for (i, link) in model.links().iter().enumerate() {
        let (Some(qa), Some(va)) = (model.qpos_adr(i), model.dof_index(i)) else {
            continue;
        };
        let joint = link.joint();
        let dyn_p = joint.dynamics();
        if dyn_p.has_spring() {
            let k0 = dyn_p.stiffness();
            let spoly = dyn_p.stiffness_poly();
            let linear_only = spoly[0] == 0.0 && spoly[1] == 0.0;
            match joint.kind() {
                JointKind::Fixed => {}
                JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                    let q_ref = plastic
                        .and_then(|p| p.scalar_spring_ref(i))
                        .unwrap_or_else(|| dyn_p.spring_ref());
                    let x = qpos[qa] - q_ref;
                    let k_eff = if linear_only {
                        k0
                    } else {
                        poly_spring_force_coeff(k0, spoly, x)
                    };
                    qfrc_spring[va] = -k_eff * x;
                    spring_energy = spring_energy + poly_spring_potential_dd(k0, spoly, x);
                }
                JointKind::Ball => {
                    let q_ref = plastic
                        .and_then(|p| p.ball_spring_ref_quat(i))
                        .unwrap_or_else(|| dyn_p.spring_ref_quat());
                    let dif = quat_spring_diff(i, &qpos[qa..qa + 4], q_ref)?;
                    if linear_only {
                        qfrc_spring[va] = -k0 * dif.x;
                        qfrc_spring[va + 1] = -k0 * dif.y;
                        qfrc_spring[va + 2] = -k0 * dif.z;
                        spring_energy =
                            spring_energy + Dd::from_f64(0.5 * k0) * Dd::from_f64(dif.dot(dif));
                    } else {
                        let r = dif.norm();
                        let k_eff = poly_spring_force_coeff(k0, spoly, r);
                        qfrc_spring[va] = -k_eff * dif.x;
                        qfrc_spring[va + 1] = -k_eff * dif.y;
                        qfrc_spring[va + 2] = -k_eff * dif.z;
                        spring_energy = spring_energy + poly_spring_potential_dd(k0, spoly, r);
                    }
                }
                JointKind::Free => {
                    let t_ref = dyn_p.spring_ref_translation();
                    let dt_vec = Vec3::new(
                        qpos[qa] - t_ref.x,
                        qpos[qa + 1] - t_ref.y,
                        qpos[qa + 2] - t_ref.z,
                    );
                    let dif = quat_spring_diff(i, &qpos[qa + 3..qa + 7], dyn_p.spring_ref_quat())?;
                    if linear_only {
                        qfrc_spring[va] = -k0 * dt_vec.x;
                        qfrc_spring[va + 1] = -k0 * dt_vec.y;
                        qfrc_spring[va + 2] = -k0 * dt_vec.z;
                        qfrc_spring[va + 3] = -k0 * dif.x;
                        qfrc_spring[va + 4] = -k0 * dif.y;
                        qfrc_spring[va + 5] = -k0 * dif.z;
                        spring_energy = spring_energy
                            + Dd::from_f64(0.5 * k0)
                                * Dd::from_f64(dt_vec.dot(dt_vec) + dif.dot(dif));
                    } else {
                        let r_t = dt_vec.norm();
                        let k_t = poly_spring_force_coeff(k0, spoly, r_t);
                        qfrc_spring[va] = -k_t * dt_vec.x;
                        qfrc_spring[va + 1] = -k_t * dt_vec.y;
                        qfrc_spring[va + 2] = -k_t * dt_vec.z;
                        let r_r = dif.norm();
                        let k_r = poly_spring_force_coeff(k0, spoly, r_r);
                        qfrc_spring[va + 3] = -k_r * dif.x;
                        qfrc_spring[va + 4] = -k_r * dif.y;
                        qfrc_spring[va + 5] = -k_r * dif.z;
                        spring_energy = spring_energy
                            + poly_spring_potential_dd(k0, spoly, r_t)
                            + poly_spring_potential_dd(k0, spoly, r_r);
                    }
                }
            }
        }
        let d0 = dyn_p.damping();
        let dpoly = dyn_p.damping_poly();
        if d0 > 0.0 || dpoly[0] > 0.0 || dpoly[1] > 0.0 {
            for col in 0..joint.dof_count() {
                let v = qvel[va + col];
                qfrc_damper[va + col] = -v * odd_poly_damping_coeff(d0, dpoly, v);
            }
        }
    }

    evaluate_gravcomp_into(model, base, qpos, gravity_world, &mut qfrc_gravcomp)?;
    validate_slice(&qfrc_spring, "joint_dynamics.qfrc_spring")?;
    validate_slice(&qfrc_damper, "joint_dynamics.qfrc_damper")?;
    let spring_potential_j = spring_energy.to_f64();
    ensure_finite_scalar(spring_potential_j, "joint_dynamics.spring_potential_j", 0)?;
    Ok(PassiveForces {
        qfrc_spring,
        qfrc_damper,
        qfrc_gravcomp,
        spring_potential_j,
    })
}

/// Evaluate passive joint springs, viscous/odd-polynomial dampers, and raw
/// per-body gravity compensation (`qfrc_gravcomp`).
pub fn evaluate_passive_forces(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    gravity_world: Vec3,
) -> Result<PassiveForces, ArticulatedError> {
    evaluate_passive_forces_with_plastic(model, base, qpos, qvel, gravity_world, None)
}

/// Evaluate passive forces (optionally with mutable [`JointPlasticState`]) and route
/// `qfrc_gravcomp` into either `qfrc_actuator` (pre-clamp) or `qfrc_passive`.
#[allow(clippy::too_many_arguments)]
pub fn route_actuation_and_passive_with_plastic(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    commanded_actuator_effort: &[f64],
    applied_qfrc: &[f64],
    gravity_world: Vec3,
    plastic: Option<&JointPlasticState>,
) -> Result<RoutedForces, ArticulatedError> {
    model.validate_generalized("commanded_actuator_effort", commanded_actuator_effort)?;
    model.validate_generalized("applied_qfrc", applied_qfrc)?;
    let passive =
        evaluate_passive_forces_with_plastic(model, base, qpos, qvel, gravity_world, plastic)?;
    let nv = model.dof_count();
    let mut qfrc_passive = vec![0.0; nv];
    let mut qfrc_actuator_unclamped = vec![0.0; nv];
    let mut qfrc_actuator = vec![0.0; nv];
    let mut qfrc_gravcomp_in_actuator = vec![0.0; nv];
    let mut qfrc_command_in_actuator = vec![0.0; nv];
    let mut qfrc_passive_gravcomp = vec![0.0; nv];
    let mut qfrc_total = vec![0.0; nv];
    let mut actuator_saturated = vec![false; nv];

    for (i, link) in model.links().iter().enumerate() {
        let Some(va) = model.dof_index(i) else {
            continue;
        };
        let joint = link.joint();
        let effort_limit = joint.limits().map(|lim| lim.effort());
        let route_to_act = joint.act_gravcomp();
        for col in 0..joint.dof_count() {
            let d = va + col;
            let cmd = commanded_actuator_effort[d];
            let gc = passive.qfrc_gravcomp[d];
            let (unclamped, gc_act_raw, gc_pas) = if route_to_act {
                (cmd + gc, gc, 0.0)
            } else {
                (cmd, 0.0, gc)
            };
            let (clamped, saturated) = match effort_limit {
                Some(limit) if unclamped.abs() > limit => (unclamped.clamp(-limit, limit), true),
                _ => (unclamped, false),
            };
            let gc_act_eff = if saturated && unclamped != 0.0 {
                if cmd == 0.0 {
                    clamped
                } else {
                    gc_act_raw * (clamped / unclamped)
                }
            } else {
                gc_act_raw
            };
            let cmd_act_eff = clamped - gc_act_eff;
            qfrc_actuator_unclamped[d] = unclamped;
            qfrc_actuator[d] = clamped;
            qfrc_gravcomp_in_actuator[d] = gc_act_eff;
            qfrc_command_in_actuator[d] = cmd_act_eff;
            qfrc_passive_gravcomp[d] = gc_pas;
            qfrc_passive[d] = passive.qfrc_spring[d] + passive.qfrc_damper[d] + gc_pas;
            qfrc_total[d] = qfrc_passive[d] + clamped + applied_qfrc[d];
            actuator_saturated[d] = saturated;
        }
    }

    validate_slice(&qfrc_total, "joint_dynamics.qfrc_total")?;
    Ok(RoutedForces {
        passive,
        qfrc_passive,
        qfrc_actuator_unclamped,
        qfrc_actuator,
        qfrc_gravcomp_in_actuator,
        qfrc_command_in_actuator,
        qfrc_passive_gravcomp,
        qfrc_total,
        actuator_saturated,
    })
}

/// Evaluate passive forces and route `qfrc_gravcomp` into either `qfrc_actuator`
/// (when `joint.act_gravcomp() == true`, **before** clamping against declared
/// `effort` limit) or `qfrc_passive` (when `act_gravcomp == false`).
pub fn route_actuation_and_passive(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    commanded_actuator_effort: &[f64],
    applied_qfrc: &[f64],
    gravity_world: Vec3,
) -> Result<RoutedForces, ArticulatedError> {
    route_actuation_and_passive_with_plastic(
        model,
        base,
        qpos,
        qvel,
        commanded_actuator_effort,
        applied_qfrc,
        gravity_world,
        None,
    )
}

/// Collect all active unilateral joint-limit rows (`dist < margin` or
/// `dist <= 0` for exact touch at `margin == 0`).
pub fn collect_active_joint_limits(
    model: &ArticulatedModel,
    qpos: &[f64],
    qvel: &[f64],
) -> Result<Vec<ActiveLimitRow>, ArticulatedError> {
    model.validate_configuration(qpos)?;
    model.validate_velocity(qvel)?;
    let mut rows = Vec::new();
    collect_limit_rows_internal(model, qpos, qvel, 0.0, &mut rows)?;
    Ok(rows)
}

fn collect_limit_rows_internal(
    model: &ArticulatedModel,
    qpos: &[f64],
    qvel: &[f64],
    touch_tol: f64,
    rows: &mut Vec<ActiveLimitRow>,
) -> Result<(), ArticulatedError> {
    rows.clear();
    for (i, link) in model.links().iter().enumerate() {
        let (Some(qa), Some(va)) = (model.qpos_adr(i), model.dof_index(i)) else {
            continue;
        };
        let joint = link.joint();
        let JointLimitPolicy::UnilateralConstraint {
            margin,
            restitution,
            compliance,
        } = joint.dynamics().limit_policy()
        else {
            continue;
        };
        if joint.is_scalar() {
            let Some(limits) = joint.limits() else {
                continue;
            };
            let q = qpos[qa];
            let dist_lower = q - limits.lower();
            if dist_lower < margin || dist_lower <= touch_tol {
                rows.push(ActiveLimitRow {
                    link: i,
                    dof_start: va,
                    dof_count: 1,
                    side: LimitSide::Lower,
                    dist: dist_lower,
                    margin,
                    restitution,
                    compliance,
                    jacobian_local: [1.0, 0.0, 0.0],
                    jdot_qvel: 0.0,
                });
            }
            let dist_upper = limits.upper() - q;
            if dist_upper < margin || dist_upper <= touch_tol {
                rows.push(ActiveLimitRow {
                    link: i,
                    dof_start: va,
                    dof_count: 1,
                    side: LimitSide::Upper,
                    dist: dist_upper,
                    margin,
                    restitution,
                    compliance,
                    jacobian_local: [-1.0, 0.0, 0.0],
                    jdot_qvel: 0.0,
                });
            }
        } else if joint.kind() == JointKind::Ball {
            let Some(max_angle) = joint.effective_ball_cone_limit() else {
                continue;
            };
            let rot = parse_unit_quaternion(i, &qpos[qa..qa + 4])?;
            let theta = rot.log().angular;
            let angle = theta.norm();
            let dist = max_angle - angle;
            if dist < margin || dist <= touch_tol {
                let omega = Vec3::new(qvel[va], qvel[va + 1], qvel[va + 2]);
                let (axis_hat, jdot_qvel) = if angle > BALL_AXIS_TOL {
                    let hat = theta.scale(1.0 / angle);
                    let w_par = hat.dot(omega);
                    let w_perp_sq = (omega.dot(omega) - w_par * w_par).max(0.0);
                    let jdot = if angle > BALL_COT_TOL {
                        let half = 0.5 * angle;
                        -0.5 * (det::cos(half) / det::sin(half)) * w_perp_sq
                    } else {
                        0.0
                    };
                    (hat, jdot)
                } else {
                    let w_norm = omega.norm();
                    if max_angle <= BALL_AXIS_TOL && w_norm > BALL_AXIS_TOL {
                        (omega.scale(1.0 / w_norm), 0.0)
                    } else {
                        continue;
                    }
                };
                rows.push(ActiveLimitRow {
                    link: i,
                    dof_start: va,
                    dof_count: 3,
                    side: LimitSide::BallCone,
                    dist,
                    margin,
                    restitution,
                    compliance,
                    jacobian_local: [-axis_hat.x, -axis_hat.y, -axis_hat.z],
                    jdot_qvel,
                });
            }
        }
    }
    Ok(())
}

/// Collect all velocity DOFs declaring positive dry bearing `frictionloss`.
#[must_use]
pub fn collect_frictionloss_rows(model: &ArticulatedModel) -> Vec<FrictionLossRow> {
    let mut rows = Vec::new();
    for (i, link) in model.links().iter().enumerate() {
        let Some(va) = model.dof_index(i) else {
            continue;
        };
        let tau_loss = link.joint().dynamics().frictionloss();
        if tau_loss > 0.0 {
            for col in 0..link.joint().dof_count() {
                rows.push(FrictionLossRow {
                    link: i,
                    dof: va + col,
                    tau_loss,
                });
            }
        }
    }
    rows
}

/// Reflected rotor kinetic energy `0.5 * sum(armature_d * qvel_d^2)` in
/// double-double precision.
pub(crate) fn armature_kinetic_energy_dd(model: &ArticulatedModel, qvel: &[f64]) -> Dd {
    let mut sum = Dd::ZERO;
    for (i, link) in model.links().iter().enumerate() {
        let arm = link.joint().effective_armature();
        if arm > 0.0
            && let Some(va) = model.dof_index(i)
        {
            let half_arm = Dd::from_f64(0.5 * arm);
            for col in 0..link.joint().dof_count() {
                let v = Dd::from_f64(qvel[va + col]);
                sum = sum + half_arm * (v * v);
            }
        }
    }
    sum
}

/// Elastic potential energy stored in compliant unilateral stop cushions
/// (`compliance > 0`, `dist < margin`). Identically zero for hard stops.
pub(crate) fn compliant_limit_potential_dd(
    model: &ArticulatedModel,
    qpos: &[f64],
) -> Result<Dd, ArticulatedError> {
    let mut sum = Dd::ZERO;
    for (i, link) in model.links().iter().enumerate() {
        let Some(qa) = model.qpos_adr(i) else {
            continue;
        };
        let joint = link.joint();
        let JointLimitPolicy::UnilateralConstraint {
            margin, compliance, ..
        } = joint.dynamics().limit_policy()
        else {
            continue;
        };
        if compliance == 0.0 {
            continue;
        }
        let inv_c = 1.0 / compliance;
        if joint.is_scalar()
            && let Some(limits) = joint.limits()
        {
            let q = qpos[qa];
            let pen_lo = (margin - (q - limits.lower())).max(0.0);
            let pen_hi = (margin - (limits.upper() - q)).max(0.0);
            if pen_lo > 0.0 {
                let p = Dd::from_f64(pen_lo);
                sum = sum + Dd::from_f64(0.5 * inv_c) * (p * p);
            }
            if pen_hi > 0.0 {
                let p = Dd::from_f64(pen_hi);
                sum = sum + Dd::from_f64(0.5 * inv_c) * (p * p);
            }
        } else if joint.kind() == JointKind::Ball
            && let Some(max_angle) = joint.effective_ball_cone_limit()
        {
            let angle = parse_unit_quaternion(i, &qpos[qa..qa + 4])?
                .log()
                .angular
                .norm();
            let pen = (margin - (max_angle - angle)).max(0.0);
            if pen > 0.0 {
                let p = Dd::from_f64(pen);
                sum = sum + Dd::from_f64(0.5 * inv_c) * (p * p);
            }
        }
    }
    Ok(sum)
}

/// Elastic potential energy stored in passive joint springs (linear + polynomial
/// `stiffness_poly`, optionally with mutable [`JointPlasticState`]) across scalar,
/// `Ball`, and `Free` joints in double-double precision.
pub(crate) fn joint_spring_potential_with_plastic_dd(
    model: &ArticulatedModel,
    qpos: &[f64],
    plastic: Option<&JointPlasticState>,
) -> Result<Dd, ArticulatedError> {
    if let Some(p) = plastic {
        p.validate_for_model(model)?;
    }
    let mut spring_pe = Dd::ZERO;
    for (i, link) in model.links().iter().enumerate() {
        let Some(qa) = model.qpos_adr(i) else {
            continue;
        };
        let joint = link.joint();
        let dyn_p = joint.dynamics();
        if !dyn_p.has_spring() {
            continue;
        }
        let k0 = dyn_p.stiffness();
        let spoly = dyn_p.stiffness_poly();
        let linear_only = spoly[0] == 0.0 && spoly[1] == 0.0;
        match joint.kind() {
            JointKind::Fixed => {}
            JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                let q_ref = plastic
                    .and_then(|p| p.scalar_spring_ref(i))
                    .unwrap_or_else(|| dyn_p.spring_ref());
                let x = qpos[qa] - q_ref;
                spring_pe = spring_pe + poly_spring_potential_dd(k0, spoly, x);
            }
            JointKind::Ball => {
                let q_ref = plastic
                    .and_then(|p| p.ball_spring_ref_quat(i))
                    .unwrap_or_else(|| dyn_p.spring_ref_quat());
                let d = quat_spring_diff(i, &qpos[qa..qa + 4], q_ref)?;
                if linear_only {
                    spring_pe = spring_pe + Dd::from_f64(0.5 * k0) * Dd::from_f64(d.dot(d));
                } else {
                    spring_pe = spring_pe + poly_spring_potential_dd(k0, spoly, d.norm());
                }
            }
            JointKind::Free => {
                let t_ref = dyn_p.spring_ref_translation();
                let dt_vec = Vec3::new(
                    qpos[qa] - t_ref.x,
                    qpos[qa + 1] - t_ref.y,
                    qpos[qa + 2] - t_ref.z,
                );
                let d = quat_spring_diff(i, &qpos[qa + 3..qa + 7], dyn_p.spring_ref_quat())?;
                if linear_only {
                    spring_pe = spring_pe
                        + Dd::from_f64(0.5 * k0) * Dd::from_f64(dt_vec.dot(dt_vec) + d.dot(d));
                } else {
                    spring_pe = spring_pe
                        + poly_spring_potential_dd(k0, spoly, dt_vec.norm())
                        + poly_spring_potential_dd(k0, spoly, d.norm());
                }
            }
        }
    }
    Ok(spring_pe)
}

/// Elastic potential energy stored in passive joint springs (`0.5 * k * dq^2` plus
/// polynomial terms) across scalar, `Ball`, and `Free` joints in double-double precision.
pub(crate) fn joint_spring_potential_dd(
    model: &ArticulatedModel,
    qpos: &[f64],
) -> Result<Dd, ArticulatedError> {
    joint_spring_potential_with_plastic_dd(model, qpos, None)
}

/// Public elastic potential energy of all passive joint springs (optionally evaluated
/// against mutable [`JointPlasticState`]) `[J]`.
pub fn joint_spring_potential_with_plastic(
    model: &ArticulatedModel,
    qpos: &[f64],
    plastic: Option<&JointPlasticState>,
) -> Result<f64, ArticulatedError> {
    model.validate_configuration(qpos)?;
    let pe = joint_spring_potential_with_plastic_dd(model, qpos, plastic)?.to_f64();
    ensure_finite_scalar(pe, "joint_dynamics.spring_potential_j", 0)?;
    Ok(pe)
}

fn apply_joint_plastic_return_map_dd(
    model: &ArticulatedModel,
    qpos: &[f64],
    plastic: &mut JointPlasticState,
    tree_awake: Option<&[bool]>,
) -> Result<(PlasticReturnReceipt, Dd), ArticulatedError> {
    model.validate_configuration(qpos)?;
    plastic.validate_for_model(model)?;
    if let Some(awake) = tree_awake {
        require_len("joint_plastic.tree_awake", awake.len(), model.tree_count())?;
    }

    let u_before_dd = joint_spring_potential_with_plastic_dd(model, qpos, Some(plastic))?;
    let mut yielded_joints = 0usize;
    let mut max_plastic_slip = 0.0_f64;

    for (i, link) in model.links().iter().enumerate() {
        let Some(slot) = plastic.slots[i] else {
            continue;
        };
        if let Some(awake) = tree_awake
            && model.tree_id(i).is_some_and(|tid| !awake[tid])
        {
            continue;
        }
        let Some(qa) = model.qpos_adr(i) else {
            continue;
        };
        let yield_limit = link.joint().dynamics().spring_yield().unwrap_or(0.0).max(0.0);
        match slot {
            PlasticSlot::Scalar(adr) => {
                let q_val = qpos[qa];
                let x = q_val - plastic.values[adr];
                if x > yield_limit {
                    plastic.values[adr] = q_val - yield_limit;
                    yielded_joints += 1;
                    max_plastic_slip = max_plastic_slip.max(x - yield_limit);
                } else if x < -yield_limit {
                    plastic.values[adr] = q_val + yield_limit;
                    yielded_joints += 1;
                    max_plastic_slip = max_plastic_slip.max(-x - yield_limit);
                }
            }
            PlasticSlot::Ball(adr) => {
                let q_s = Quat {
                    w: plastic.values[adr],
                    x: plastic.values[adr + 1],
                    y: plastic.values[adr + 2],
                    z: plastic.values[adr + 3],
                };
                let dif = quat_spring_diff(i, &qpos[qa..qa + 4], q_s)?;
                let r = dif.norm();
                if r > yield_limit {
                    let slip = r - yield_limit;
                    let alpha = slip / r;
                    let delta = So3::exp(So3Tangent::new(dif.scale(alpha)))?;
                    let next_raw = q_s * *delta.as_quat();
                    let next_arr =
                        canonical_normalized_quat(next_raw, "joint_dynamics.plastic_ball_quat")?;
                    plastic.values[adr..adr + 4].copy_from_slice(&next_arr);
                    yielded_joints += 1;
                    max_plastic_slip = max_plastic_slip.max(slip);
                }
            }
        }
    }

    let u_after_dd = joint_spring_potential_with_plastic_dd(model, qpos, Some(plastic))?;
    let diss_dd = u_before_dd - u_after_dd;
    let receipt = PlasticReturnReceipt {
        yielded_joints,
        spring_energy_before_j: u_before_dd.to_f64(),
        spring_energy_after_j: u_after_dd.to_f64(),
        plastic_dissipated_j: diss_dd.to_f64(),
        max_plastic_slip,
    };
    ensure_finite_scalar(
        receipt.plastic_dissipated_j,
        "joint_dynamics.plastic_dissipated_j",
        0,
    )?;
    Ok((receipt, diss_dd))
}

/// Apply the exact elastic-plastic spring return mapping to every awake joint in
/// `model` declaring `spring_yield` (MuJoCo `mj_advance`, `engine_forward.c:1536-1566`):
/// - Scalar (`Revolute`, `Prismatic`, `Helical`): clamps `|q - q_spring| <= yield`
///   by advancing `q_spring = q - sign(q - q_spring) * yield`.
/// - Spherical (`Ball`): advances `q_spring_quat` along the exact `SO(3)` geodesic
///   `q_spring * exp(((r - yield) / r) * log(q_spring^-1 * q))` whenever `r > yield`.
///
/// Books the exact double-double elastic potential drop `U_before - U_after` into
/// [`PlasticReturnReceipt::plastic_dissipated_j`].
pub fn apply_joint_plastic_return_map(
    model: &ArticulatedModel,
    qpos: &[f64],
    plastic: &mut JointPlasticState,
    tree_awake: Option<&[bool]>,
) -> Result<PlasticReturnReceipt, ArticulatedError> {
    apply_joint_plastic_return_map_dd(model, qpos, plastic, tree_awake).map(|(r, _)| r)
}

/// Compute total mechanical energy breakdown (links, reflected armature,
/// gravity, passive joint springs with optional [`JointPlasticState`], and
/// compliant stop cushions) in double-double precision.
pub fn mechanical_energy_with_plastic(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    gravity_world: Vec3,
    plastic: Option<&JointPlasticState>,
) -> Result<EnergySnapshot, ArticulatedError> {
    let mut kin = Kinematics {
        world_from_link: vec![Se3::identity(); model.link_count()],
        body_twist: vec![Twist::zero(); model.link_count()],
    };
    mechanical_energy_with_kin_and_plastic(model, base, qpos, qvel, gravity_world, plastic, &mut kin)
        .map(|(snap, _)| snap)
}

/// Compute total mechanical energy breakdown (links, reflected armature,
/// gravity, passive joint springs, and compliant stop cushions) in
/// double-double precision.
pub fn mechanical_energy(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    gravity_world: Vec3,
) -> Result<EnergySnapshot, ArticulatedError> {
    mechanical_energy_with_plastic(model, base, qpos, qvel, gravity_world, None)
}

fn mechanical_energy_with_kin_and_plastic(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    gravity_world: Vec3,
    plastic: Option<&JointPlasticState>,
    kin: &mut Kinematics,
) -> Result<(EnergySnapshot, Dd), ArticulatedError> {
    validate_vec3(gravity_world, "gravity_world")?;
    forward_kinematics_scratch(model, base, qpos, qvel, kin)?;
    let mut link_ke = Dd::ZERO;
    let mut grav_pe = Dd::ZERO;
    for (i, link) in model.links().iter().enumerate() {
        let inertia = link.inertia();
        link_ke = link_ke + Dd::from_f64(inertia.kinetic_energy(kin.body_twist[i])?);
        let com_world = kin.world_from_link[i].transform_point(inertia.center_of_mass())?;
        let dot = Dd::from_f64(gravity_world.x) * Dd::from_f64(com_world.x)
            + Dd::from_f64(gravity_world.y) * Dd::from_f64(com_world.y)
            + Dd::from_f64(gravity_world.z) * Dd::from_f64(com_world.z);
        grav_pe = grav_pe - Dd::from_f64(inertia.mass()) * dot;
    }
    let arm_ke = armature_kinetic_energy_dd(model, qvel);
    let spring_pe = joint_spring_potential_with_plastic_dd(model, qpos, plastic)?;
    let lim_pe = compliant_limit_potential_dd(model, qpos)?;
    let total_ke = link_ke + arm_ke;
    let total_stored = total_ke + grav_pe + spring_pe + lim_pe;
    let snap = EnergySnapshot {
        link_kinetic_j: link_ke.to_f64(),
        armature_kinetic_j: arm_ke.to_f64(),
        total_kinetic_j: total_ke.to_f64(),
        gravity_potential_j: grav_pe.to_f64(),
        spring_potential_j: spring_pe.to_f64(),
        limit_elastic_potential_j: lim_pe.to_f64(),
        total_stored_j: total_stored.to_f64(),
    };
    ensure_finite_scalar(snap.total_stored_j, "joint_dynamics.total_stored_j", 0)?;
    Ok((snap, total_stored))
}

/// Prescribed-base smooth forward dynamics computed via composite rigid-body
/// inertia `M(q)` (including reflected `armature` on the diagonal), tree-sparse
/// reverse `Lᵀ D L` factorization, and RNEA bias (`qacc = 0`).
pub fn forward_dynamics_crba_ldlt(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    generalized_force: &[f64],
    gravity_world: Vec3,
    external_body_wrench: &[Wrench],
) -> Result<Vec<f64>, ArticulatedError> {
    model.validate_applied_effort(generalized_force)?;
    let nv = model.dof_count();
    let nlink = model.link_count();
    let zero_acc = vec![0.0; nv];
    let mut bias_out = super::InverseDynamics {
        generalized_force: vec![0.0; nv],
        body_acceleration: vec![Twist::zero(); nlink],
        body_wrench: vec![Wrench::default(); nlink],
    };
    inverse_dynamics_scratch(
        model,
        base,
        qpos,
        qvel,
        &zero_acc,
        gravity_world,
        external_body_wrench,
        &mut vec![Mat6::zero(); nlink],
        &mut vec![Twist::zero(); nlink],
        &mut bias_out,
    )?;
    if nv == 0 {
        return Ok(Vec::new());
    }
    let max_entries = nv.saturating_mul(nv.saturating_add(1)) / 2;
    let pattern = model.tree_sparsity(TreeBoundary::Prescribed, max_entries)?;
    let mut ws = ArticulatedWorkspace::new(model);
    let mut mass = TreeSparseMatrix::new(&pattern);
    let mut factor = TreeSparseFactor::new(&pattern);
    crba_into(model, qpos, &mut ws, &mut mass)?;
    factor.factor_into(&mass)?;
    let mut rhs = vec![0.0; nv];
    for d in 0..nv {
        rhs[d] = generalized_force[d] - bias_out.generalized_force[d];
    }
    factor.solve_in_place(&mut rhs)?;
    validate_slice(&rhs, "forward_dynamics_crba_ldlt.qacc")?;
    Ok(rhs)
}

/// Instantaneous acceleration-level forward dynamics including:
/// - reflected rotor `armature` (joint + inherited `actuator_armature * gear^2`),
/// - passive joint springs (incl. quaternion `spring_ref`) & odd-polynomial dampers,
/// - body gravity compensation with pre-clamp `act_gravcomp` actuator routing,
/// - resting unilateral joint limits (`dist <= 0`, `J qvel == 0`, `compliance == 0`), and
/// - dry bearing `frictionloss` (kinetic `-sign(qvel) * tau_loss` for `qvel != 0`,
///   exact zero-creep static box-LCP `|f| <= tau_loss` for `qvel == 0`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn forward_dynamics_with_joint_dynamics(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    commanded_actuator_effort: &[f64],
    applied_qfrc: &[f64],
    gravity_world: Vec3,
    external_body_wrench: &[Wrench],
    config: JointDynamicsSolverConfig,
) -> Result<JointDynamicsForwardResult, ArticulatedError> {
    config.validate()?;
    require_len(
        "external_body_wrench",
        external_body_wrench.len(),
        model.link_count(),
    )?;
    validate_external_wrenches(external_body_wrench)?;
    validate_twist(base.twist_body, "base.twist_body")?;
    validate_twist(base.acceleration_body, "base.acceleration_body")?;

    let routed = route_actuation_and_passive(
        model,
        base,
        qpos,
        qvel,
        commanded_actuator_effort,
        applied_qfrc,
        gravity_world,
    )?;
    let nv = model.dof_count();
    if nv == 0 {
        return Ok(JointDynamicsForwardResult {
            generalized_acceleration: Vec::new(),
            routed_forces: routed,
            active_limits: Vec::new(),
            limit_multipliers: Vec::new(),
            limit_forces: Vec::new(),
            frictionloss_forces: Vec::new(),
            friction_sticking: Vec::new(),
            max_kkt_residual: 0.0,
        });
    }

    let fric_rows = collect_frictionloss_rows(model);
    let mut frictionloss_forces = vec![0.0; nv];
    let mut friction_sticking = vec![false; nv];
    let mut static_fric: Vec<FrictionLossRow> = Vec::new();
    let mut force_with_kinetic = routed.qfrc_total.clone();
    for row in &fric_rows {
        let v = qvel[row.dof];
        if v != 0.0 {
            let f_kin = -v.signum() * row.tau_loss;
            frictionloss_forces[row.dof] = f_kin;
            force_with_kinetic[row.dof] += f_kin;
        } else {
            static_fric.push(*row);
        }
    }

    let mut raw_limits = Vec::new();
    collect_limit_rows_internal(model, qpos, qvel, STOP_CONTACT_TOL, &mut raw_limits)?;
    let mut active_limits: Vec<ActiveLimitRow> = Vec::new();
    for row in raw_limits {
        if row.compliance > 0.0 {
            let pen = (row.margin - row.dist).max(0.0);
            if pen > 0.0 {
                row.add_transpose_scaled(pen / row.compliance, &mut force_with_kinetic);
                active_limits.push(row);
            }
        } else if row.dist <= STOP_CONTACT_TOL && row.velocity(qvel) <= IMPACT_VEL_TOL {
            active_limits.push(row);
        }
    }

    let mut pass = ArticulatedBodyPass::new(model, false);
    let mut fwd = ForwardDynamics::new(model);
    forward_dynamics_unclamped_into(
        model,
        base,
        qpos,
        qvel,
        &force_with_kinetic,
        gravity_world,
        external_body_wrench,
        &mut pass,
        &mut fwd,
    )?;

    let hard_indices: Vec<usize> = active_limits
        .iter()
        .enumerate()
        .filter_map(|(idx, r)| (r.compliance == 0.0).then_some(idx))
        .collect();
    let n_hard = hard_indices.len();
    let n_static = static_fric.len();
    let m = n_hard + n_static;

    let mut limit_multipliers = vec![0.0; active_limits.len()];
    let mut limit_forces = vec![0.0; nv];
    for (idx, row) in active_limits.iter().enumerate() {
        if row.compliance > 0.0 {
            let f = (row.margin - row.dist).max(0.0) / row.compliance;
            limit_multipliers[idx] = f;
            row.add_transpose_scaled(f, &mut limit_forces);
        }
    }

    if m == 0 {
        return Ok(JointDynamicsForwardResult {
            generalized_acceleration: fwd.generalized_acceleration,
            routed_forces: routed,
            active_limits,
            limit_multipliers,
            limit_forces,
            frictionloss_forces,
            friction_sticking,
            max_kkt_residual: 0.0,
        });
    }

    let max_entries = nv.saturating_mul(nv.saturating_add(1)) / 2;
    let pattern = model.tree_sparsity(TreeBoundary::Prescribed, max_entries)?;
    let mut ws = ArticulatedWorkspace::new(model);
    let mut mass = TreeSparseMatrix::new(&pattern);
    let mut factor = TreeSparseFactor::new(&pattern);
    crba_into(model, qpos, &mut ws, &mut mass)?;
    factor.factor_into(&mass)?;

    let hard_rows: Vec<ActiveLimitRow> =
        hard_indices.iter().map(|&idx| active_limits[idx]).collect();
    let (w_mat, minv_jt) = build_delassus(&factor, nv, &hard_rows, &static_fric)?;

    let mut b = vec![0.0; m];
    let mut lo = vec![0.0; m];
    let mut hi = vec![0.0; m];
    for (r, row) in hard_rows.iter().enumerate() {
        b[r] = row.velocity(&fwd.generalized_acceleration) + row.jdot_qvel;
        lo[r] = 0.0;
        hi[r] = f64::INFINITY;
    }
    for (k, row) in static_fric.iter().enumerate() {
        let r = n_hard + k;
        b[r] = fwd.generalized_acceleration[row.dof];
        lo[r] = -row.tau_loss;
        hi[r] = row.tau_loss;
    }

    let (lam, max_kkt_residual) = solve_box_mlcp(
        &w_mat,
        &b,
        &lo,
        &hi,
        m,
        config.max_pgs_iters,
        config.kkt_tolerance,
    )?;

    let mut qacc = fwd.generalized_acceleration;
    for r in 0..m {
        let l = lam[r];
        if l != 0.0 {
            let y_row = &minv_jt[r * nv..(r + 1) * nv];
            for d in 0..nv {
                qacc[d] += y_row[d] * l;
            }
        }
    }

    let a_scale = max_abs(&b).max(max_abs(&qacc)).max(1.0);
    for (k, &orig_idx) in hard_indices.iter().enumerate() {
        let l = lam[k];
        limit_multipliers[orig_idx] = l;
        active_limits[orig_idx].add_transpose_scaled(l, &mut limit_forces);
        let row = active_limits[orig_idx];
        if row.dof_count == 1
            && l > 0.0
            && qacc[row.dof_start].abs() <= STICK_ZERO_SNAP_TOL * a_scale
        {
            qacc[row.dof_start] = 0.0;
        }
    }
    for (k, row) in static_fric.iter().enumerate() {
        let l = lam[n_hard + k];
        frictionloss_forces[row.dof] = l;
        let interior = l.abs() < row.tau_loss * (1.0 - STICK_INTERIOR_REL_MARGIN);
        if (interior && qacc[row.dof].abs() <= STICK_ZERO_SNAP_TOL * a_scale)
            || qacc[row.dof] == 0.0
        {
            qacc[row.dof] = 0.0;
            friction_sticking[row.dof] = true;
        }
    }

    validate_slice(&qacc, "forward_dynamics_with_joint_dynamics.qacc")?;
    Ok(JointDynamicsForwardResult {
        generalized_acceleration: qacc,
        routed_forces: routed,
        active_limits,
        limit_multipliers,
        limit_forces,
        frictionloss_forces,
        friction_sticking,
        max_kkt_residual,
    })
}

/// Resolve instantaneous velocity-level unilateral limit-stop impacts at fixed
/// configuration `qpos` (with `compliance == 0.0` hard stops and declared Newton
/// restitution `e in [0, 1]`).
///
/// Books exact polarized kinetic-energy loss (including reflected `armature`)
/// into [`LimitImpactResult::dissipated_j`].
pub fn resolve_limit_impacts(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    config: JointDynamicsSolverConfig,
) -> Result<LimitImpactResult, ArticulatedError> {
    config.validate()?;
    model.validate_configuration(qpos)?;
    model.validate_velocity(qvel)?;
    validate_twist(base.twist_body, "base.twist_body")?;
    validate_twist(base.acceleration_body, "base.acceleration_body")?;

    let mut raw_rows = Vec::new();
    collect_limit_rows_internal(model, qpos, qvel, STOP_CONTACT_TOL, &mut raw_rows)?;
    let hard_rows: Vec<ActiveLimitRow> = raw_rows
        .into_iter()
        .filter(|r| r.compliance == 0.0 && r.dist <= STOP_CONTACT_TOL)
        .collect();

    let mut kin_before = Kinematics {
        world_from_link: vec![Se3::identity(); model.link_count()],
        body_twist: vec![Twist::zero(); model.link_count()],
    };
    forward_kinematics_scratch(model, base, qpos, qvel, &mut kin_before)?;
    let ke_before_dd = total_kinetic_dd(model, &kin_before, qvel)?;
    let ke_before = ke_before_dd.to_f64();

    let any_approaching = hard_rows.iter().any(|r| r.velocity(qvel) < -IMPACT_VEL_TOL);
    if hard_rows.is_empty() || !any_approaching || model.dof_count() == 0 {
        return Ok(LimitImpactResult {
            joint_velocity_after: qvel.to_vec(),
            active_limits: hard_rows.clone(),
            limit_impulses: vec![0.0; hard_rows.len()],
            kinetic_before_j: ke_before,
            kinetic_after_j: ke_before,
            kinetic_change_j: 0.0,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            energy_residual_j: 0.0,
            max_kkt_residual: 0.0,
            restitution_energy_anomaly: false,
        });
    }

    let nv = model.dof_count();
    let max_entries = nv.saturating_mul(nv.saturating_add(1)) / 2;
    let pattern = model.tree_sparsity(TreeBoundary::Prescribed, max_entries)?;
    let mut ws = ArticulatedWorkspace::new(model);
    let mut mass = TreeSparseMatrix::new(&pattern);
    let mut factor = TreeSparseFactor::new(&pattern);
    crba_into(model, qpos, &mut ws, &mut mass)?;
    factor.factor_into(&mass)?;

    let (v_after, impulses, max_kkt) =
        solve_hard_limit_impact_with_factor(&factor, nv, &hard_rows, qvel, config)?;
    model.validate_velocity(&v_after)?;

    let mut kin_after = Kinematics {
        world_from_link: vec![Se3::identity(); model.link_count()],
        body_twist: vec![Twist::zero(); model.link_count()],
    };
    forward_kinematics_scratch(model, base, qpos, &v_after, &mut kin_after)?;
    let ke_after = total_kinetic_dd(model, &kin_after, &v_after)?.to_f64();
    let d_ke_dd = polarized_kinetic_increment_dd(model, &kin_before, &kin_after, qvel, &v_after)?;
    let d_ke = d_ke_dd.to_f64();
    let ke_scale = ke_before.abs().max(ke_after.abs()).max(1.0);
    let neg_d_ke = Dd::ZERO - d_ke_dd;
    let (dissipated_dd, anomaly) = if d_ke_dd.to_f64() <= 0.0 {
        (neg_d_ke, false)
    } else {
        (Dd::ZERO, d_ke > RESTITUTION_ANOMALY_ULP * ke_scale)
    };
    let num_loss_dd = neg_d_ke - dissipated_dd;
    let dissipated_j = dissipated_dd.to_f64().max(0.0);
    let numerical_loss_j = num_loss_dd.to_f64();
    let energy_residual_j = (Dd::ZERO
        - Dd::from_f64(d_ke)
        - Dd::from_f64(dissipated_j)
        - Dd::from_f64(numerical_loss_j))
    .to_f64();

    Ok(LimitImpactResult {
        joint_velocity_after: v_after,
        active_limits: hard_rows,
        limit_impulses: impulses,
        kinetic_before_j: ke_before,
        kinetic_after_j: ke_after,
        kinetic_change_j: d_ke,
        dissipated_j,
        numerical_loss_j,
        energy_residual_j,
        max_kkt_residual: max_kkt,
        restitution_energy_anomaly: anomaly,
    })
}

/// Advance `(qpos, qvel)` over step `dt > 0` with second-order kick-drift-kick
/// Moreau--Verlet integration, exact TOI event location for rigid unilateral
/// limit stops (`compliance == 0.0`), XPBD implicit cushions for compliant stops
/// (`compliance > 0.0`), exact zero-creep dry bearing `frictionloss`, passive
/// springs/odd-polynomial dampers, per-body `gravcomp` + pre-clamp `act_gravcomp`
/// routing, and double-double first-law energy booking.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn step_joint_dynamics(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    commanded_actuator_effort: &[f64],
    applied_qfrc: &[f64],
    gravity_world: Vec3,
    external_body_wrench: &[Wrench],
    dt: f64,
    config: JointDynamicsSolverConfig,
) -> Result<JointDynamicsStepResult, ArticulatedError> {
    step_joint_dynamics_impl(
        model,
        base,
        qpos,
        qvel,
        commanded_actuator_effort,
        applied_qfrc,
        gravity_world,
        external_body_wrench,
        dt,
        config,
        None,
    )
}

/// Step articulated dynamics with mutable elastic-plastic joint spring references
/// (`plastic`, backing `StateMask::PLASTIC`), applying [`apply_joint_plastic_return_map`]
/// at the end of the step and booking exact double-double plastic dissipation into
/// [`JointDynamicsReceipt::plastic_dissipated_j`].
#[allow(clippy::too_many_arguments)]
pub fn step_joint_dynamics_with_plastic(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    commanded_actuator_effort: &[f64],
    applied_qfrc: &[f64],
    gravity_world: Vec3,
    external_body_wrench: &[Wrench],
    dt: f64,
    config: JointDynamicsSolverConfig,
    plastic: &mut JointPlasticState,
) -> Result<JointDynamicsStepResult, ArticulatedError> {
    step_joint_dynamics_impl(
        model,
        base,
        qpos,
        qvel,
        commanded_actuator_effort,
        applied_qfrc,
        gravity_world,
        external_body_wrench,
        dt,
        config,
        Some(plastic),
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn step_joint_dynamics_impl(
    model: &ArticulatedModel,
    base: BaseState,
    qpos: &[f64],
    qvel: &[f64],
    commanded_actuator_effort: &[f64],
    applied_qfrc: &[f64],
    gravity_world: Vec3,
    external_body_wrench: &[Wrench],
    dt: f64,
    config: JointDynamicsSolverConfig,
    mut plastic: Option<&mut JointPlasticState>,
) -> Result<JointDynamicsStepResult, ArticulatedError> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err(ArticulatedError::InvalidTimeStep { dt });
    }
    config.validate()?;
    model.validate_configuration(qpos)?;
    model.validate_velocity(qvel)?;
    model.validate_generalized("commanded_actuator_effort", commanded_actuator_effort)?;
    model.validate_generalized("applied_qfrc", applied_qfrc)?;
    require_len(
        "external_body_wrench",
        external_body_wrench.len(),
        model.link_count(),
    )?;
    validate_external_wrenches(external_body_wrench)?;
    validate_vec3(gravity_world, "gravity_world")?;
    validate_twist(base.twist_body, "base.twist_body")?;
    validate_twist(base.acceleration_body, "base.acceleration_body")?;
    if let Some(p) = plastic.as_deref() {
        p.validate_for_model(model)?;
    }

    let nv = model.dof_count();
    let nlink = model.link_count();
    let mut kin_a = Kinematics {
        world_from_link: vec![Se3::identity(); nlink],
        body_twist: vec![Twist::zero(); nlink],
    };
    let mut kin_b = Kinematics {
        world_from_link: vec![Se3::identity(); nlink],
        body_twist: vec![Twist::zero(); nlink],
    };
    let (snap_before, stored_before_dd) = mechanical_energy_with_kin_and_plastic(
        model,
        base,
        qpos,
        qvel,
        gravity_world,
        plastic.as_deref(),
        &mut kin_a,
    )?;

    if nv == 0 {
        let routed = route_actuation_and_passive_with_plastic(
            model,
            base,
            qpos,
            qvel,
            commanded_actuator_effort,
            applied_qfrc,
            gravity_world,
            plastic.as_deref(),
        )?;
        return Ok(JointDynamicsStepResult {
            qpos_after: qpos.to_vec(),
            qvel_after: Vec::new(),
            routed_forces_end: routed,
            receipt: JointDynamicsReceipt {
                stored_before_j: snap_before.total_stored_j,
                stored_after_j: snap_before.total_stored_j,
                stored_change_j: 0.0,
                link_kinetic_after_j: snap_before.link_kinetic_j,
                armature_kinetic_after_j: 0.0,
                gravity_potential_after_j: snap_before.gravity_potential_j,
                spring_potential_after_j: 0.0,
                limit_elastic_potential_after_j: 0.0,
                dissipated_j: 0.0,
                frictionloss_dissipated_j: 0.0,
                limit_dissipated_j: 0.0,
                damper_dissipated_j: 0.0,
                plastic_dissipated_j: 0.0,
                source_j: 0.0,
                gravcomp_source_j: 0.0,
                actuator_source_j: 0.0,
                external_source_j: 0.0,
                numerical_loss_j: 0.0,
                energy_residual_j: 0.0,
                limit_impact_count: 0,
                substeps: 1,
                max_kkt_residual: 0.0,
                restitution_energy_anomaly: false,
                any_actuator_saturated: false,
            },
        });
    }

    let fric_rows = collect_frictionloss_rows(model);
    let has_ext_wrench = external_body_wrench
        .iter()
        .any(|w| w.to_array().iter().any(|&c| c != 0.0));
    let has_any_unilateral = model
        .links()
        .iter()
        .any(|l| l.joint().dynamics().limit_policy().is_unilateral());
    let has_constraints = !fric_rows.is_empty() || has_any_unilateral;

    let mut sparse_ctx = if has_constraints {
        let max_entries = nv.saturating_mul(nv.saturating_add(1)) / 2;
        let pattern = model.tree_sparsity(TreeBoundary::Prescribed, max_entries)?;
        Some((
            ArticulatedWorkspace::new(model),
            TreeSparseMatrix::new(&pattern),
            TreeSparseFactor::new(&pattern),
        ))
    } else {
        None
    };

    let mut pass = ArticulatedBodyPass::new(model, false);
    let mut fwd = ForwardDynamics::new(model);
    let mut q = qpos.to_vec();
    let mut v = qvel.to_vec();
    let mut q_trial = vec![0.0; q.len()];
    let mut v_mid = vec![0.0; nv];
    let mut limit_buf = Vec::new();

    let mut acc = StepEnergyAccum::default();
    let mut rem = dt;
    let mut substeps = 0usize;
    let mut impact_count = 0usize;
    let mut max_kkt = 0.0_f64;
    let mut restitution_anomaly = false;
    let mut any_saturated = false;

    while rem > 0.0 && substeps < config.max_limit_substeps {
        let is_final_allowed = substeps + 1 == config.max_limit_substeps;

        // 1. Resolve any instantaneous incoming hard-stop impact right at `q`.
        if let Some((ws, mass, factor)) = sparse_ctx.as_mut() {
            collect_limit_rows_internal(model, &q, &v, STOP_CONTACT_TOL, &mut limit_buf)?;
            let hard_rows: Vec<ActiveLimitRow> = limit_buf
                .iter()
                .copied()
                .filter(|r| r.compliance == 0.0 && r.dist <= STOP_CONTACT_TOL)
                .collect();
            if hard_rows.iter().any(|r| r.velocity(&v) < -IMPACT_VEL_TOL) {
                crba_into(model, &q, ws, mass)?;
                factor.factor_into(mass)?;
                forward_kinematics_scratch(model, base, &q, &v, &mut kin_a)?;
                let ke_b = total_kinetic_dd(model, &kin_a, &v)?.to_f64();
                let (v_post, _, kkt) =
                    solve_hard_limit_impact_with_factor(factor, nv, &hard_rows, &v, config)?;
                max_kkt = max_kkt.max(kkt);
                forward_kinematics_scratch(model, base, &q, &v_post, &mut kin_b)?;
                let ke_a = total_kinetic_dd(model, &kin_b, &v_post)?.to_f64();
                let d_ke_dd = polarized_kinetic_increment_dd(model, &kin_a, &kin_b, &v, &v_post)?;
                let scale = ke_b.abs().max(ke_a.abs()).max(1.0);
                if d_ke_dd.to_f64() <= 0.0 {
                    acc.limit_diss = acc.limit_diss + (Dd::ZERO - d_ke_dd);
                } else if d_ke_dd.to_f64() > RESTITUTION_ANOMALY_ULP * scale {
                    restitution_anomaly = true;
                }
                v = v_post;
                impact_count += 1;
            }
        }

        // 2. Smooth evaluation at `(q, v)`.
        let routed_0 = route_actuation_and_passive_with_plastic(
            model,
            base,
            &q,
            &v,
            commanded_actuator_effort,
            applied_qfrc,
            gravity_world,
            plastic.as_deref(),
        )?;
        any_saturated |= routed_0.actuator_saturated.iter().any(|&s| s);
        forward_dynamics_unclamped_into(
            model,
            base,
            &q,
            &v,
            &routed_0.qfrc_total,
            gravity_world,
            external_body_wrench,
            &mut pass,
            &mut fwd,
        )?;
        let qacc_0 = fwd.generalized_acceleration.clone();

        // Determine active resting/compliant limits at `q` before drift.
        let mut resting_keys: Vec<(usize, LimitSide)> = Vec::new();
        let mut h = rem;
        let (mut v_half, mut p_fric_1, mut p_hard_1) = solve_half_kick(
            model,
            &q,
            &v,
            &qacc_0,
            0.5 * h,
            &fric_rows,
            sparse_ctx.as_mut(),
            &mut limit_buf,
            None,
            config,
            &mut max_kkt,
            &mut resting_keys,
        )?;

        // 3. Drift over `h` and check for first TOI crossing of any newly hit rigid stop.
        integrate_pos_into(model, &q, &v_half, h, &mut q_trial)?;
        let mut hit_toi = false;
        if has_any_unilateral && !is_final_allowed {
            let mut a_eff = vec![0.0; nv];
            let inv_half = 2.0 / h;
            for d in 0..nv {
                a_eff[d] = (v_half[d] - v[d]) * inv_half;
            }
            if let Some(tau_hit) = find_earliest_hard_stop_toi(model, &q, &v, &a_eff, &q_trial, h)?
            {
                if tau_hit <= 1.0e-15 * h {
                    // Already numerically adjacent to boundary: snap directly and let next
                    // iteration execute the exact velocity-level impact impulse.
                    let snap_tol = STOP_CONTACT_TOL.max(4.0e-15 * h * max_abs(&v_half));
                    snap_near_hard_stops(model, &mut q, snap_tol)?;
                    substeps += 1;
                    continue;
                }
                h = tau_hit;
                hit_toi = true;
                resting_keys.clear();
                let recomputed = solve_half_kick(
                    model,
                    &q,
                    &v,
                    &qacc_0,
                    0.5 * h,
                    &fric_rows,
                    sparse_ctx.as_mut(),
                    &mut limit_buf,
                    None,
                    config,
                    &mut max_kkt,
                    &mut resting_keys,
                )?;
                v_half = recomputed.0;
                p_fric_1 = recomputed.1;
                p_hard_1 = recomputed.2;
                integrate_pos_into(model, &q, &v_half, h, &mut q_trial)?;
                snap_near_hard_stops(model, &mut q_trial, STOP_CONTACT_TOL)?;
            }
        }

        // Handle tangential curvature drift for Ball joints already resting on cone rim,
        // or Zeno fallback clamping on the very last allowed substep.
        if has_any_unilateral {
            project_resting_ball_cones(model, &q, &mut q_trial, is_final_allowed)?;
            if is_final_allowed {
                clamp_scalar_hard_stops(model, &mut q_trial);
            }
        }

        // Accumulate half-kick 1 work & dissipation at `q`.
        acc.record_half_kick(
            model,
            base,
            &q,
            &v,
            &v_half,
            0.5 * h,
            &routed_0,
            applied_qfrc,
            external_body_wrench,
            has_ext_wrench,
            &p_fric_1,
            &p_hard_1,
            &mut v_mid,
            &mut kin_a,
        )?;

        // 4. Second half-kick at `(q_trial, v_half)`.
        // Enforce resting `compliance == 0` stops ONLY for keys that were already
        // resting before drift (unless Zeno fallback on final allowed substep),
        // preserving full Newton restitution on newly reached hard stops.
        let routed_1 = route_actuation_and_passive_with_plastic(
            model,
            base,
            &q_trial,
            &v_half,
            commanded_actuator_effort,
            applied_qfrc,
            gravity_world,
            plastic.as_deref(),
        )?;
        any_saturated |= routed_1.actuator_saturated.iter().any(|&s| s);
        forward_dynamics_unclamped_into(
            model,
            base,
            &q_trial,
            &v_half,
            &routed_1.qfrc_total,
            gravity_world,
            external_body_wrench,
            &mut pass,
            &mut fwd,
        )?;
        let qacc_1 = fwd.generalized_acceleration.clone();
        let filter_ref = if is_final_allowed {
            None
        } else {
            Some(resting_keys.as_slice())
        };
        let mut unused_keys = Vec::new();
        let (v_next, p_fric_2, p_hard_2) = solve_half_kick(
            model,
            &q_trial,
            &v_half,
            &qacc_1,
            0.5 * h,
            &fric_rows,
            sparse_ctx.as_mut(),
            &mut limit_buf,
            filter_ref,
            config,
            &mut max_kkt,
            &mut unused_keys,
        )?;

        // Accumulate half-kick 2 work & dissipation at `q_trial`.
        acc.record_half_kick(
            model,
            base,
            &q_trial,
            &v_half,
            &v_next,
            0.5 * h,
            &routed_1,
            applied_qfrc,
            external_body_wrench,
            has_ext_wrench,
            &p_fric_2,
            &p_hard_2,
            &mut v_mid,
            &mut kin_a,
        )?;

        q.copy_from_slice(&q_trial);
        v = v_next;
        rem = if hit_toi {
            let next_rem = (rem - h).max(0.0);
            if next_rem <= 1.0e-15 * dt {
                0.0
            } else {
                next_rem
            }
        } else {
            0.0
        };
        substeps += 1;

        // 5. If this substep arrived right at a hard stop with incoming velocity
        // (either via exact end-of-step landing `rem == 0` or Zeno exhaustion),
        // resolve the impact impulse immediately with its true restitution.
        if rem == 0.0
            && let Some((ws, mass, factor)) = sparse_ctx.as_mut()
        {
            collect_limit_rows_internal(model, &q, &v, STOP_CONTACT_TOL, &mut limit_buf)?;
            let hard_rows: Vec<ActiveLimitRow> = limit_buf
                .iter()
                .copied()
                .filter(|r| r.compliance == 0.0 && r.dist <= STOP_CONTACT_TOL)
                .collect();
            if hard_rows.iter().any(|r| r.velocity(&v) < -IMPACT_VEL_TOL) {
                crba_into(model, &q, ws, mass)?;
                factor.factor_into(mass)?;
                forward_kinematics_scratch(model, base, &q, &v, &mut kin_a)?;
                let ke_b = total_kinetic_dd(model, &kin_a, &v)?.to_f64();
                let (v_post, _, kkt) =
                    solve_hard_limit_impact_with_factor(factor, nv, &hard_rows, &v, config)?;
                max_kkt = max_kkt.max(kkt);
                forward_kinematics_scratch(model, base, &q, &v_post, &mut kin_b)?;
                let ke_a = total_kinetic_dd(model, &kin_b, &v_post)?.to_f64();
                let d_ke_dd = polarized_kinetic_increment_dd(model, &kin_a, &kin_b, &v, &v_post)?;
                let scale = ke_b.abs().max(ke_a.abs()).max(1.0);
                if d_ke_dd.to_f64() <= 0.0 {
                    acc.limit_diss = acc.limit_diss + (Dd::ZERO - d_ke_dd);
                } else if d_ke_dd.to_f64() > RESTITUTION_ANOMALY_ULP * scale {
                    restitution_anomaly = true;
                }
                v = v_post;
                impact_count += 1;
            }
        }
    }

    // Enforce declared `JointLimitPolicy::Refuse` bounds and velocity limits on output.
    model.validate_configuration(&q)?;
    model.validate_velocity(&v)?;

    // Apply elastic-plastic spring return mapping after position integration
    // (MuJoCo `mj_advance` order) and book nonnegative potential-energy drop.
    if let Some(p) = plastic.as_deref_mut() {
        let (_, plastic_diss_dd) = apply_joint_plastic_return_map_dd(model, &q, p, None)?;
        if plastic_diss_dd.to_f64() > 0.0 {
            acc.plastic_diss = acc.plastic_diss + plastic_diss_dd;
        }
    }

    let routed_end = route_actuation_and_passive_with_plastic(
        model,
        base,
        &q,
        &v,
        commanded_actuator_effort,
        applied_qfrc,
        gravity_world,
        plastic.as_deref(),
    )?;
    let (snap_after, stored_after_dd) = mechanical_energy_with_kin_and_plastic(
        model,
        base,
        &q,
        &v,
        gravity_world,
        plastic.as_deref(),
        &mut kin_a,
    )?;

    let stored_change_dd = stored_after_dd - stored_before_dd;
    let total_diss_dd = acc.fric_diss + acc.limit_diss + acc.damper_diss + acc.plastic_diss;
    let total_source_dd = acc.gravcomp_src + acc.actuator_src + acc.external_src;

    let stored_change_j = stored_change_dd.to_f64();
    let frictionloss_dissipated_j = acc.fric_diss.to_f64().max(0.0);
    let limit_dissipated_j = acc.limit_diss.to_f64().max(0.0);
    let damper_dissipated_j = acc.damper_diss.to_f64().max(0.0);
    let plastic_dissipated_j = acc.plastic_diss.to_f64().max(0.0);
    let dissipated_j = total_diss_dd.to_f64().max(0.0);
    let gravcomp_source_j = acc.gravcomp_src.to_f64();
    let actuator_source_j = acc.actuator_src.to_f64();
    let external_source_j = acc.external_src.to_f64();
    let source_j = total_source_dd.to_f64();
    let numerical_loss_dd = total_source_dd - stored_change_dd - total_diss_dd;
    let numerical_loss_j = numerical_loss_dd.to_f64();
    let energy_residual_j = (Dd::from_f64(source_j)
        - Dd::from_f64(stored_change_j)
        - Dd::from_f64(dissipated_j)
        - Dd::from_f64(numerical_loss_j))
    .to_f64();

    Ok(JointDynamicsStepResult {
        qpos_after: q,
        qvel_after: v,
        routed_forces_end: routed_end,
        receipt: JointDynamicsReceipt {
            stored_before_j: snap_before.total_stored_j,
            stored_after_j: snap_after.total_stored_j,
            stored_change_j,
            link_kinetic_after_j: snap_after.link_kinetic_j,
            armature_kinetic_after_j: snap_after.armature_kinetic_j,
            gravity_potential_after_j: snap_after.gravity_potential_j,
            spring_potential_after_j: snap_after.spring_potential_j,
            limit_elastic_potential_after_j: snap_after.limit_elastic_potential_j,
            dissipated_j,
            frictionloss_dissipated_j,
            limit_dissipated_j,
            damper_dissipated_j,
            plastic_dissipated_j,
            source_j,
            gravcomp_source_j,
            actuator_source_j,
            external_source_j,
            numerical_loss_j,
            energy_residual_j,
            limit_impact_count: impact_count,
            substeps,
            max_kkt_residual: max_kkt,
            restitution_energy_anomaly: restitution_anomaly,
            any_actuator_saturated: any_saturated,
        },
    })
}

#[derive(Default)]
struct StepEnergyAccum {
    gravcomp_src: Dd,
    actuator_src: Dd,
    external_src: Dd,
    fric_diss: Dd,
    limit_diss: Dd,
    damper_diss: Dd,
    plastic_diss: Dd,
}

impl StepEnergyAccum {
    #[allow(clippy::too_many_arguments)]
    fn record_half_kick(
        &mut self,
        model: &ArticulatedModel,
        base: BaseState,
        q: &[f64],
        v_start: &[f64],
        v_end: &[f64],
        h_half: f64,
        routed: &RoutedForces,
        applied_qfrc: &[f64],
        external_body_wrench: &[Wrench],
        has_ext_wrench: bool,
        p_fric: &[f64],
        p_hard_lim: &[f64],
        v_mid: &mut [f64],
        kin_scratch: &mut Kinematics,
    ) -> Result<(), ArticulatedError> {
        let h_dd = Dd::from_f64(h_half);
        let mut damp_w = Dd::ZERO;
        let mut fric_w = Dd::ZERO;
        let mut lim_w = Dd::ZERO;
        for d in 0..v_start.len() {
            let vm_dd = Dd::from_f64(0.5 * v_start[d]) + Dd::from_f64(0.5 * v_end[d]);
            v_mid[d] = vm_dd.to_f64();
            let vm_h = vm_dd * h_dd;
            let gc_tot = Dd::from_f64(routed.qfrc_passive_gravcomp[d])
                + Dd::from_f64(routed.qfrc_gravcomp_in_actuator[d]);
            self.gravcomp_src = self.gravcomp_src + vm_h * gc_tot;
            self.actuator_src =
                self.actuator_src + vm_h * Dd::from_f64(routed.qfrc_command_in_actuator[d]);
            self.external_src = self.external_src + vm_h * Dd::from_f64(applied_qfrc[d]);
            damp_w = damp_w + vm_h * Dd::from_f64(routed.passive.qfrc_damper[d]);
            fric_w = fric_w + vm_dd * Dd::from_f64(p_fric[d]);
            lim_w = lim_w + vm_dd * Dd::from_f64(p_hard_lim[d]);
        }
        if has_ext_wrench {
            forward_kinematics_scratch(model, base, q, v_mid, kin_scratch)?;
            for (wrench, twist) in external_body_wrench.iter().zip(&kin_scratch.body_twist) {
                self.external_src = self.external_src + h_dd * Dd::from_f64(wrench.pairing(*twist));
            }
        }
        if damp_w.to_f64() < 0.0 {
            self.damper_diss = self.damper_diss + (Dd::ZERO - damp_w);
        }
        if fric_w.to_f64() < 0.0 {
            self.fric_diss = self.fric_diss + (Dd::ZERO - fric_w);
        }
        if lim_w.to_f64() < 0.0 {
            self.limit_diss = self.limit_diss + (Dd::ZERO - lim_w);
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn solve_half_kick(
    model: &ArticulatedModel,
    q: &[f64],
    v_start: &[f64],
    qacc: &[f64],
    h_half: f64,
    fric_rows: &[FrictionLossRow],
    sparse_ctx: Option<&mut (ArticulatedWorkspace, TreeSparseMatrix, TreeSparseFactor)>,
    limit_buf: &mut Vec<ActiveLimitRow>,
    allowed_hard_keys: Option<&[(usize, LimitSide)]>,
    config: JointDynamicsSolverConfig,
    max_kkt: &mut f64,
    recorded_hard_keys: &mut Vec<(usize, LimitSide)>,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), ArticulatedError> {
    let nv = v_start.len();
    let mut v_free = vec![0.0; nv];
    for d in 0..nv {
        v_free[d] = v_start[d] + h_half * qacc[d];
    }
    let mut p_fric = vec![0.0; nv];
    let mut p_hard_lim = vec![0.0; nv];

    let Some((ws, mass, factor)) = sparse_ctx else {
        return Ok((v_free, p_fric, p_hard_lim));
    };

    collect_limit_rows_internal(model, q, v_start, STOP_CONTACT_TOL, limit_buf)?;
    let mut active_lim: Vec<ActiveLimitRow> = Vec::new();
    for &row in limit_buf.iter() {
        if row.compliance > 0.0 {
            if row.dist < row.margin {
                active_lim.push(row);
            }
        } else if row.dist <= STOP_CONTACT_TOL {
            let key = (row.link, row.side);
            let allowed = allowed_hard_keys.is_none_or(|keys| keys.contains(&key));
            if allowed {
                active_lim.push(row);
                recorded_hard_keys.push(key);
            }
        }
    }

    let n_lim = active_lim.len();
    let n_fric = fric_rows.len();
    let m = n_lim + n_fric;
    if m == 0 {
        return Ok((v_free, p_fric, p_hard_lim));
    }

    crba_into(model, q, ws, mass)?;
    factor.factor_into(mass)?;
    let (mut w_mat, minv_jt) = build_delassus(factor, nv, &active_lim, fric_rows)?;

    let mut b = vec![0.0; m];
    let mut lo = vec![0.0; m];
    let mut hi = vec![0.0; m];
    let inv_h = 1.0 / h_half;
    let inv_h2 = inv_h * inv_h;
    for (r, row) in active_lim.iter().enumerate() {
        if row.compliance > 0.0 {
            w_mat[r * m + r] += row.compliance * inv_h2;
            let pen = (row.margin - row.dist).max(0.0);
            b[r] = row.velocity(&v_free) - pen * inv_h;
        } else {
            b[r] = row.velocity(&v_free);
        }
        lo[r] = 0.0;
        hi[r] = f64::INFINITY;
    }
    for (k, row) in fric_rows.iter().enumerate() {
        let r = n_lim + k;
        let bound = h_half * row.tau_loss;
        b[r] = v_free[row.dof];
        lo[r] = -bound;
        hi[r] = bound;
    }

    let (lam, kkt) = solve_box_mlcp(
        &w_mat,
        &b,
        &lo,
        &hi,
        m,
        config.max_pgs_iters,
        config.kkt_tolerance,
    )?;
    *max_kkt = (*max_kkt).max(kkt);

    let mut v_out = v_free;
    for r in 0..m {
        let l = lam[r];
        if l != 0.0 {
            let y_row = &minv_jt[r * nv..(r + 1) * nv];
            for d in 0..nv {
                v_out[d] += y_row[d] * l;
            }
        }
    }

    let v_scale = max_abs(&b).max(max_abs(&v_out)).max(1.0);
    for (r, row) in active_lim.iter().enumerate() {
        let l = lam[r];
        if row.compliance == 0.0 && l != 0.0 {
            row.add_transpose_scaled(l, &mut p_hard_lim);
            if row.dof_count == 1 && v_out[row.dof_start].abs() <= STICK_ZERO_SNAP_TOL * v_scale {
                v_out[row.dof_start] = 0.0;
            }
        }
    }
    for (k, row) in fric_rows.iter().enumerate() {
        let l = lam[n_lim + k];
        let bound = h_half * row.tau_loss;
        p_fric[row.dof] = l;
        let interior = l.abs() < bound * (1.0 - STICK_INTERIOR_REL_MARGIN);
        if interior && v_out[row.dof].abs() <= STICK_ZERO_SNAP_TOL * v_scale {
            v_out[row.dof] = 0.0;
        }
    }

    Ok((v_out, p_fric, p_hard_lim))
}

fn solve_hard_limit_impact_with_factor(
    factor: &TreeSparseFactor,
    nv: usize,
    hard_rows: &[ActiveLimitRow],
    v_before: &[f64],
    config: JointDynamicsSolverConfig,
) -> Result<(Vec<f64>, Vec<f64>, f64), ArticulatedError> {
    let m = hard_rows.len();
    let (w_mat, minv_jt) = build_delassus(factor, nv, hard_rows, &[])?;
    let mut b = vec![0.0; m];
    let lo = vec![0.0; m];
    let hi = vec![f64::INFINITY; m];
    for (r, row) in hard_rows.iter().enumerate() {
        let vn = row.velocity(v_before);
        // Newton impact law: v_n^+ >= -e * min(v_n^-, 0)
        b[r] = if vn < 0.0 {
            (1.0 + row.restitution) * vn
        } else {
            vn
        };
    }
    let (lam, kkt) = solve_box_mlcp(
        &w_mat,
        &b,
        &lo,
        &hi,
        m,
        config.max_pgs_iters,
        config.kkt_tolerance,
    )?;
    let mut v_after = v_before.to_vec();
    for r in 0..m {
        let l = lam[r];
        if l != 0.0 {
            let y_row = &minv_jt[r * nv..(r + 1) * nv];
            for d in 0..nv {
                v_after[d] += y_row[d] * l;
            }
        }
    }
    let v_scale = max_abs(v_before).max(max_abs(&v_after)).max(1.0);
    for (r, row) in hard_rows.iter().enumerate() {
        if row.dof_count == 1
            && row.restitution == 0.0
            && lam[r] > 0.0
            && v_after[row.dof_start].abs() <= STICK_ZERO_SNAP_TOL * v_scale
        {
            v_after[row.dof_start] = 0.0;
        }
    }
    Ok((v_after, lam, kkt))
}

fn find_earliest_hard_stop_toi(
    model: &ArticulatedModel,
    q0: &[f64],
    v0: &[f64],
    a_eff: &[f64],
    q_trial: &[f64],
    h: f64,
) -> Result<Option<f64>, ArticulatedError> {
    let mut earliest: Option<f64> = None;
    for (i, link) in model.links().iter().enumerate() {
        let (Some(qa), Some(va)) = (model.qpos_adr(i), model.dof_index(i)) else {
            continue;
        };
        let joint = link.joint();
        let JointLimitPolicy::UnilateralConstraint { compliance, .. } =
            joint.dynamics().limit_policy()
        else {
            continue;
        };
        if compliance > 0.0 {
            continue;
        }
        if joint.is_scalar()
            && let Some(limits) = joint.limits()
        {
            let q_start = q0[qa];
            let q_end = q_trial[qa];
            let v_s = v0[va];
            let a_s = a_eff[va];
            if q_start - limits.lower() > STOP_CONTACT_TOL && q_end - limits.lower() < 0.0 {
                let tau = bisect_scalar_toi(q_start, v_s, a_s, limits.lower(), 1.0, h);
                earliest = Some(earliest.map_or(tau, |cur| cur.min(tau)));
            }
            if limits.upper() - q_start > STOP_CONTACT_TOL && limits.upper() - q_end < 0.0 {
                let tau = bisect_scalar_toi(q_start, v_s, a_s, limits.upper(), -1.0, h);
                earliest = Some(earliest.map_or(tau, |cur| cur.min(tau)));
            }
        } else if joint.kind() == JointKind::Ball
            && let Some(max_angle) = joint.effective_ball_cone_limit()
        {
            let rot0 = parse_unit_quaternion(i, &q0[qa..qa + 4])?;
            let angle0 = rot0.log().angular.norm();
            let angle1 = parse_unit_quaternion(i, &q_trial[qa..qa + 4])?
                .log()
                .angular
                .norm();
            if max_angle - angle0 > STOP_CONTACT_TOL && max_angle - angle1 < 0.0 {
                let w0 = Vec3::new(v0[va], v0[va + 1], v0[va + 2]);
                let alpha = Vec3::new(a_eff[va], a_eff[va + 1], a_eff[va + 2]);
                let mut lo = 0.0_f64;
                let mut hi = h;
                for _ in 0..TOI_BISECTION_ITERS {
                    let mid = 0.5 * (lo + hi);
                    let w_mid = w0 + alpha.scale(0.5 * mid);
                    let delta = So3::exp(So3Tangent::new(w_mid.scale(mid)))?;
                    let prod = *rot0.as_quat() * *delta.as_quat();
                    let arr = canonical_normalized_quat(prod, "joint_dynamics.toi_quat")?;
                    let ang = So3::try_from_quat(Quat {
                        w: arr[0],
                        x: arr[1],
                        y: arr[2],
                        z: arr[3],
                    })?
                    .log()
                    .angular
                    .norm();
                    if max_angle - ang >= 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                earliest = Some(earliest.map_or(lo, |cur| cur.min(lo)));
            }
        }
    }
    Ok(earliest)
}

fn bisect_scalar_toi(q0: f64, v0: f64, a: f64, bound: f64, sign: f64, h: f64) -> f64 {
    let mut lo = 0.0_f64;
    let mut hi = h;
    for _ in 0..TOI_BISECTION_ITERS {
        let mid = 0.5 * (lo + hi);
        let qm = q0 + mid * (v0 + 0.5 * mid * a);
        let dist = sign * (qm - bound);
        if dist >= 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

fn snap_near_hard_stops(
    model: &ArticulatedModel,
    qpos: &mut [f64],
    tol: f64,
) -> Result<(), ArticulatedError> {
    for (i, link) in model.links().iter().enumerate() {
        let Some(qa) = model.qpos_adr(i) else {
            continue;
        };
        let joint = link.joint();
        let JointLimitPolicy::UnilateralConstraint { compliance, .. } =
            joint.dynamics().limit_policy()
        else {
            continue;
        };
        if compliance > 0.0 {
            continue;
        }
        if joint.is_scalar()
            && let Some(limits) = joint.limits()
        {
            if (qpos[qa] - limits.lower()).abs() <= tol {
                qpos[qa] = limits.lower();
            } else if (limits.upper() - qpos[qa]).abs() <= tol {
                qpos[qa] = limits.upper();
            }
        } else if joint.kind() == JointKind::Ball
            && let Some(max_angle) = joint.effective_ball_cone_limit()
        {
            let theta = parse_unit_quaternion(i, &qpos[qa..qa + 4])?.log().angular;
            let angle = theta.norm();
            if (angle - max_angle).abs() <= tol && angle > BALL_AXIS_TOL {
                project_ball_quat_to_cone(theta, angle, max_angle, &mut qpos[qa..qa + 4])?;
            }
        }
    }
    Ok(())
}

fn project_resting_ball_cones(
    model: &ArticulatedModel,
    q_before: &[f64],
    q_after: &mut [f64],
    force_all: bool,
) -> Result<(), ArticulatedError> {
    for (i, link) in model.links().iter().enumerate() {
        let Some(qa) = model.qpos_adr(i) else {
            continue;
        };
        let joint = link.joint();
        if joint.kind() != JointKind::Ball {
            continue;
        }
        let JointLimitPolicy::UnilateralConstraint { compliance, .. } =
            joint.dynamics().limit_policy()
        else {
            continue;
        };
        if compliance > 0.0 {
            continue;
        }
        let Some(max_angle) = joint.effective_ball_cone_limit() else {
            continue;
        };
        let angle_before = parse_unit_quaternion(i, &q_before[qa..qa + 4])?
            .log()
            .angular
            .norm();
        if !force_all && max_angle - angle_before > STOP_CONTACT_TOL {
            continue;
        }
        let theta_after = parse_unit_quaternion(i, &q_after[qa..qa + 4])?
            .log()
            .angular;
        let angle_after = theta_after.norm();
        if angle_after > max_angle {
            project_ball_quat_to_cone(
                theta_after,
                angle_after,
                max_angle,
                &mut q_after[qa..qa + 4],
            )?;
        }
    }
    Ok(())
}

fn project_ball_quat_to_cone(
    theta: Vec3,
    angle: f64,
    max_angle: f64,
    dst: &mut [f64],
) -> Result<(), ArticulatedError> {
    if max_angle <= 0.0 || angle <= BALL_AXIS_TOL {
        dst.copy_from_slice(&[1.0, 0.0, 0.0, 0.0]);
        return Ok(());
    }
    let hat = theta.scale(1.0 / angle);
    let mut target = max_angle;
    for _ in 0..4 {
        let rot = So3::exp(So3Tangent::new(hat.scale(target)))?;
        let arr = canonical_normalized_quat(*rot.as_quat(), "joint_dynamics.ball_cone_proj")?;
        let check = So3::try_from_quat(Quat {
            w: arr[0],
            x: arr[1],
            y: arr[2],
            z: arr[3],
        })?
        .log()
        .angular
        .norm();
        dst.copy_from_slice(&arr);
        if check <= max_angle {
            return Ok(());
        }
        target = (target - 4.0 * f64::EPSILON * max_angle.max(1.0)).max(0.0);
    }
    Ok(())
}

fn clamp_scalar_hard_stops(model: &ArticulatedModel, qpos: &mut [f64]) {
    for (i, link) in model.links().iter().enumerate() {
        let Some(qa) = model.qpos_adr(i) else {
            continue;
        };
        let joint = link.joint();
        if joint.is_scalar()
            && matches!(
                joint.dynamics().limit_policy(),
                JointLimitPolicy::UnilateralConstraint { compliance, .. } if compliance == 0.0
            )
            && let Some(limits) = joint.limits()
        {
            qpos[qa] = qpos[qa].clamp(limits.lower(), limits.upper());
        }
    }
}

fn build_delassus(
    factor: &TreeSparseFactor,
    nv: usize,
    limits: &[ActiveLimitRow],
    frics: &[FrictionLossRow],
) -> Result<(Vec<f64>, Vec<f64>), ArticulatedError> {
    let n_lim = limits.len();
    let m = n_lim + frics.len();
    let mut minv_jt = vec![0.0; m * nv];
    let mut rhs = vec![0.0; nv];

    for (r, row) in limits.iter().enumerate() {
        rhs.fill(0.0);
        row.add_transpose_scaled(1.0, &mut rhs);
        factor.solve_into(&rhs, &mut minv_jt[r * nv..(r + 1) * nv])?;
    }
    for (k, row) in frics.iter().enumerate() {
        let r = n_lim + k;
        rhs.fill(0.0);
        rhs[row.dof] = 1.0;
        factor.solve_into(&rhs, &mut minv_jt[r * nv..(r + 1) * nv])?;
    }

    let mut w = vec![0.0; m * m];
    for r in 0..m {
        for c in r..m {
            let y_c = &minv_jt[c * nv..(c + 1) * nv];
            let val_rc = if r < n_lim {
                limits[r].velocity(y_c)
            } else {
                y_c[frics[r - n_lim].dof]
            };
            let sym = if r == c {
                val_rc
            } else {
                let y_r = &minv_jt[r * nv..(r + 1) * nv];
                let val_cr = if c < n_lim {
                    limits[c].velocity(y_r)
                } else {
                    y_r[frics[c - n_lim].dof]
                };
                0.5 * (val_rc + val_cr)
            };
            w[r * m + c] = sym;
            w[c * m + r] = sym;
        }
    }
    validate_slice(&w, "joint_dynamics.delassus")?;
    Ok((w, minv_jt))
}

/// Deterministic Projected Gauss--Seidel with optional exact active-set
/// Cholesky polish for small symmetric box-constrained MLCPs:
/// `lo <= lam <= hi`, `w = W lam + b` complementary to `[lo, hi]`.
fn solve_box_mlcp(
    w_mat: &[f64],
    b: &[f64],
    lo: &[f64],
    hi: &[f64],
    m: usize,
    max_iters: usize,
    kkt_tol: f64,
) -> Result<(Vec<f64>, f64), ArticulatedError> {
    let mut lam = vec![0.0; m];
    if m == 0 {
        return Ok((lam, 0.0));
    }
    if m == 1 {
        let diag = w_mat[0];
        if !diag.is_finite() || diag < MIN_DIAG_PIVOT {
            return Err(ArticulatedError::SingularInertia {
                dof: 0,
                pivot: diag,
            });
        }
        lam[0] = (-b[0] / diag).clamp(lo[0], hi[0]);
        let res = box_kkt_row(lam[0], lo[0], hi[0], diag * lam[0] + b[0]);
        return Ok((lam, res));
    }

    let b_scale = max_abs(b).max(1.0);
    let mut best_res = f64::INFINITY;
    for _ in 0..max_iters {
        let mut max_delta = 0.0_f64;
        for r in 0..m {
            let diag = w_mat[r * m + r];
            if !diag.is_finite() || diag < MIN_DIAG_PIVOT {
                return Err(ArticulatedError::SingularInertia {
                    dof: r,
                    pivot: diag,
                });
            }
            let row = &w_mat[r * m..(r + 1) * m];
            let mut sum = b[r];
            for c in 0..m {
                if c != r {
                    sum += row[c] * lam[c];
                }
            }
            let next = (-sum / diag).clamp(lo[r], hi[r]);
            max_delta = max_delta.max((next - lam[r]).abs());
            lam[r] = next;
        }
        best_res = compute_box_kkt(w_mat, b, lo, hi, &lam, m);
        let lam_scale = max_abs(&lam).max(1.0);
        if best_res <= kkt_tol * b_scale && max_delta <= kkt_tol * lam_scale {
            break;
        }
    }

    if m <= CHOLESKY_POLISH_MAX_ROWS && best_res > 1.0e-15 * b_scale {
        let mut free = Vec::new();
        for r in 0..m {
            let bound_scale = finite_bound_scale(lo[r], hi[r], lam[r]);
            let eps = 1.0e-12 * bound_scale;
            let above_lo = lo[r].is_infinite() || lam[r] > lo[r] + eps;
            let below_hi = hi[r].is_infinite() || lam[r] < hi[r] - eps;
            if above_lo && below_hi {
                free.push(r);
            }
        }
        let nf = free.len();
        if nf > 0 {
            let mut w_ff = vec![0.0; nf * nf];
            let mut rhs_f = vec![0.0; nf];
            let mut is_free = vec![false; m];
            for &r in &free {
                is_free[r] = true;
            }
            for (ii, &ri) in free.iter().enumerate() {
                let mut rhs_val = -b[ri];
                for c in 0..m {
                    if !is_free[c] {
                        rhs_val -= w_mat[ri * m + c] * lam[c];
                    }
                }
                rhs_f[ii] = rhs_val;
                for (jj, &rj) in free.iter().enumerate() {
                    w_ff[ii * nf + jj] = w_mat[ri * m + rj];
                }
            }
            if let Some(sol_f) = try_solve_spd_dense(&w_ff, nf, &rhs_f) {
                let feasible = sol_f
                    .iter()
                    .enumerate()
                    .all(|(k, &val)| val.is_finite() && val >= lo[free[k]] && val <= hi[free[k]]);
                if feasible {
                    let mut cand = lam.clone();
                    for (k, &r) in free.iter().enumerate() {
                        cand[r] = sol_f[k];
                    }
                    let cand_res = compute_box_kkt(w_mat, b, lo, hi, &cand, m);
                    if cand_res < best_res {
                        lam = cand;
                        best_res = cand_res;
                    }
                }
            }
        }
    }

    validate_slice(&lam, "joint_dynamics.mlcp_solution")?;
    Ok((lam, best_res))
}

fn finite_bound_scale(lo: f64, hi: f64, lam: f64) -> f64 {
    let mut s = lam.abs().max(1.0e-12);
    if lo.is_finite() {
        s = s.max(lo.abs());
    }
    if hi.is_finite() {
        s = s.max(hi.abs());
    }
    s
}

fn compute_box_kkt(w_mat: &[f64], b: &[f64], lo: &[f64], hi: &[f64], lam: &[f64], m: usize) -> f64 {
    let mut worst = 0.0_f64;
    for r in 0..m {
        let row = &w_mat[r * m..(r + 1) * m];
        let mut wr = b[r];
        for c in 0..m {
            wr += row[c] * lam[c];
        }
        worst = worst.max(box_kkt_row(lam[r], lo[r], hi[r], wr));
    }
    worst
}

fn box_kkt_row(lam: f64, lo: f64, hi: f64, w: f64) -> f64 {
    let at_lo = lo.is_finite() && lam <= lo;
    let at_hi = hi.is_finite() && lam >= hi;
    if at_lo && at_hi {
        0.0
    } else if at_lo {
        (-w).max(0.0)
    } else if at_hi {
        w.max(0.0)
    } else {
        w.abs()
    }
}

fn try_solve_spd_dense(matrix: &[f64], n: usize, rhs: &[f64]) -> Option<Vec<f64>> {
    let mut scale = 0.0_f64;
    for &v in matrix {
        if !v.is_finite() {
            return None;
        }
        scale = scale.max(v.abs());
    }
    if scale == 0.0 || !scale.is_finite() {
        return None;
    }
    let mut lower = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..=r {
            let mut sum = (0.5 * matrix[r * n + c] + 0.5 * matrix[c * n + r]) / scale;
            for k in 0..c {
                sum -= lower[r * n + k] * lower[c * n + k];
            }
            if r == c {
                if !sum.is_finite() || sum <= CHOLESKY_PIVOT_TOL {
                    return None;
                }
                lower[r * n + c] = det::sqrt(sum);
            } else {
                lower[r * n + c] = sum / lower[c * n + c];
            }
        }
    }
    let mut x = vec![0.0; n];
    for r in 0..n {
        let mut val = rhs[r] / scale;
        for c in 0..r {
            val -= lower[r * n + c] * x[c];
        }
        x[r] = val / lower[r * n + r];
    }
    for r in (0..n).rev() {
        let mut val = x[r];
        for c in r + 1..n {
            val -= lower[c * n + r] * x[c];
        }
        x[r] = val / lower[r * n + r];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

fn total_kinetic_dd(
    model: &ArticulatedModel,
    kin: &Kinematics,
    qvel: &[f64],
) -> Result<Dd, ArticulatedError> {
    let mut link_ke = Dd::ZERO;
    for (i, link) in model.links().iter().enumerate() {
        link_ke = link_ke + Dd::from_f64(link.inertia().kinetic_energy(kin.body_twist[i])?);
    }
    Ok(link_ke + armature_kinetic_energy_dd(model, qvel))
}

fn polarized_kinetic_increment_dd(
    model: &ArticulatedModel,
    kin_before: &Kinematics,
    kin_after: &Kinematics,
    v_before: &[f64],
    v_after: &[f64],
) -> Result<Dd, ArticulatedError> {
    let (_, mut work) = momentum_increment_from_kinematics(model, kin_before, kin_after)?;
    add_armature_kinetic_increment(model, v_before, v_after, &mut work);
    Ok(work.total())
}

pub(super) fn add_armature_kinetic_increment(
    model: &ArticulatedModel,
    v_before: &[f64],
    v_after: &[f64],
    work: &mut MomentumWork,
) {
    for (i, link) in model.links().iter().enumerate() {
        let arm = link.joint().effective_armature();
        if arm > 0.0
            && let Some(va) = model.dof_index(i)
        {
            for col in 0..link.joint().dof_count() {
                let d = va + col;
                let mean = Dd::from_f64(0.5 * v_before[d]) + Dd::from_f64(0.5 * v_after[d]);
                let delta = Dd::from_f64(v_after[d]) - Dd::from_f64(v_before[d]);
                work.add_scaled_product(mean, delta, arm);
            }
        }
    }
}

fn quat_spring_diff(link: usize, q_slice: &[f64], q_ref: Quat) -> Result<Vec3, ArticulatedError> {
    let q = parse_unit_quaternion(link, q_slice)?;
    let r = So3::try_from_quat(q_ref)?;
    let rel_raw = r.as_quat().conjugate() * *q.as_quat();
    let rel_arr = canonical_normalized_quat(rel_raw, "joint_dynamics.spring_quat_rel")?;
    let rel = So3::try_from_quat(Quat {
        w: rel_arr[0],
        x: rel_arr[1],
        y: rel_arr[2],
        z: rel_arr[3],
    })?;
    Ok(rel.log().angular)
}

fn validate_unit_quat_param(quat: Quat) -> Result<So3, ArticulatedError> {
    for v in [quat.w, quat.x, quat.y, quat.z] {
        if !v.is_finite() {
            return Err(ArticulatedError::InvalidJointDynamics {
                field: "joint.spring_ref_quat",
                value: v,
            });
        }
    }
    let norm_sq = quat.w * quat.w + quat.x * quat.x + quat.y * quat.y + quat.z * quat.z;
    So3::try_from_quat(quat).map_err(|_| ArticulatedError::InvalidJointDynamics {
        field: "joint.spring_ref_quat",
        value: norm_sq,
    })
}

fn require_nonneg_finite(field: &'static str, value: f64) -> Result<(), ArticulatedError> {
    if !value.is_finite() || value < 0.0 {
        return Err(ArticulatedError::InvalidJointDynamics { field, value });
    }
    Ok(())
}

fn max_abs(values: &[f64]) -> f64 {
    values.iter().map(|v| v.abs()).fold(0.0_f64, f64::max)
}
