//! Spatial and articulated rigid-body dynamics over the `fs-ga` Lie owner.
//!
//! Poses, twists, wrenches, adjoints, and coadjoints remain owned by `fs-ga`.
//! This module adds their physical meaning: inertias, joint subspaces, a
//! topologically ordered body tree, forward kinematics, recursive Newton-Euler
//! inverse dynamics, and Featherstone's articulated-body forward dynamics for
//! prescribed-base and unconstrained free-flight boundaries.
//! Spatial coordinates use `[angular, linear]`; dual force coordinates use
//! `[torque, force]`.

/// Continuous free-floating and prescribed-base articulated motion.
pub mod motion;

/// Full free-base mass, inertial bias and shared link motion maps for coupling.
#[path = "articulated/generalized.rs"]
pub mod generalized;

/// Caller-owned scratch for allocation-free articulated dynamics.
#[path = "articulated/workspace.rs"]
pub mod workspace;
pub use workspace::{
    ArticulatedWorkspace, ForwardDynamicsRef, FreeFloatingForwardDynamicsRef, InverseDynamicsRef,
    KinematicsRef, forward_dynamics_into, forward_kinematics_into,
    free_floating_forward_dynamics_into, inverse_dynamics_into,
};

/// Composite rigid-body mass and backward tree-sparse LDLᵀ solves.
#[path = "articulated/tree_sparse.rs"]
pub mod tree_sparse;

/// Inertia-independent material-point rows for simultaneous articulated contact.
#[path = "articulated/contact_geometry.rs"]
pub mod contact_geometry;

/// Passive bilateral equality and nonholonomic Pfaffian velocity constraints.
#[path = "articulated/equality.rs"]
pub mod equality;

/// Canonical-root path-compressing DSU island discovery and zero-copy single-island aliasing.
#[path = "articulated/islands.rs"]
pub mod islands;

/// Zero-allocation circular-linked-list sleeping islands and `StateMask::SLEEP` persistence.
#[path = "articulated/sleep.rs"]
pub mod sleep;

/// First-class joint dynamics: reflected armature, unilateral limit stops,
/// dry `frictionloss`, passive springs/dampers, and pre-clamp `gravcomp`.
#[path = "articulated/joint_dynamics.rs"]
pub mod joint_dynamics;
pub use joint_dynamics::{
    JointDynamicsParams, JointDynamicsReceipt, JointLimitPolicy, JointPlasticState,
    PlasticReturnReceipt,
};

/// MuJoCo-style discrete effective-metric integrator (`M + h D + h² K`),
/// standalone 6×6 unsymmetric free-body gyro patch, `refsafe` anti-rebound,
/// `ImplicitFast`, `ExplicitLieMidpoint`, and `Rkmk4` delegation to `fs-time`.
#[path = "articulated/discrete_metric.rs"]
pub mod discrete_metric;

/// Contact-consistent discrete inverse dynamics and `fwdinv` algebraic oracle.
#[path = "articulated/inverse_discrete.rs"]
pub mod inverse_discrete;

/// Composable, MIMO-capable actuator transmissions, reflected inertia, and canonical clamping.
#[path = "articulated/transmission.rs"]
pub mod transmission;

/// `subtree_com`-rooted shared-frame spatial algebra (`cdof`/`cinert`) and
/// `body_simple`/`dof_simplenum` `O(1)` leaf fast paths.
#[path = "articulated/com_frame.rs"]
pub mod com_frame;

/// Strictly safe prefix-ordered parallel per-island constraint dispatch.
#[path = "articulated/parallel_islands.rs"]
pub mod parallel_islands;

/// Stage-skipping FD derivatives (`step_skip`, `transition_fd`) and analytical
/// sparse velocity Jacobians (`smooth_vel_jacobian` / `mjd_rne_vel`).
#[path = "articulated/derivatives.rs"]
pub mod derivatives;

/// Analytical homotopic sphere/cylinder wrapping, parallel-axis idler chains, and multi-turn spools.
#[path = "articulated/wrap.rs"]
pub mod wrap;

/// Fixed and spatial tendons, LCA-truncated sparse Jacobians, pull-only damped cables, and armature/bias.
#[path = "articulated/tendon.rs"]
pub mod tendon;

/// Aerodynamic and hydrodynamic ellipsoid and inertia-box fluid models with
/// exact 6×6 analytical velocity Jacobians (I8).
#[path = "articulated/fluid.rs"]
pub mod fluid;

#[path = "articulated/mass_moments.rs"]
mod mass_moments;

#[path = "articulated/point_motion.rs"]
mod point_motion;
pub use point_motion::{ArticulatedPointMotion, PreparedLinkPointMotion};

#[path = "articulated/prescribed_impulse.rs"]
mod prescribed_impulse;
pub use prescribed_impulse::{
    PrescribedBaseImpulseResponse, PrescribedImpulseDelta, apply_prescribed_base_impulses,
    prescribed_base_impulse_delta,
};

use crate::kinetic_energy::{MomentumWork, accumulate_spatial_change};
use core::fmt;
use fs_ga::{GaError, Mat3, Mat6, Quat, Se3, So3, So3Tangent, Twist, Vec3, Wrench};
use fs_math::{dd::Dd, det};
use std::sync::Arc;
use tree_sparse::TreeTopology;

const SYMMETRY_TOLERANCE: f64 = 64.0 * f64::EPSILON;
const PHYSICAL_TOLERANCE: f64 = 256.0 * f64::EPSILON;
const ARTICULATED_PIVOT_TOLERANCE: f64 = 1.0e-14;
const FLOATING_BASE_SYMMETRY_TOLERANCE: f64 = 1024.0 * f64::EPSILON;
const FLOATING_BASE_PIVOT_TOLERANCE: f64 = 1024.0 * f64::EPSILON;
const FLOATING_BASE_CONDITION_LIMIT: f64 = 1.0e12;
const AXIS_ORTHOGONALITY_TOLERANCE: f64 = 1.0e-12;

/// Refusal channel for articulated model construction and evaluation.
#[derive(Debug, Clone, PartialEq)]
pub enum ArticulatedError {
    /// A named scalar or coordinate is NaN or infinite.
    NonFinite {
        /// Input or derived quantity that refused.
        field: &'static str,
        /// Scalar index in the documented coordinate ordering.
        index: usize,
    },
    /// A mass must be strictly positive.
    InvalidMass,
    /// The rotational inertia is not symmetric within the declared tolerance.
    NonSymmetricInertia {
        /// Largest mirrored-entry disagreement.
        defect: f64,
        /// Accepted absolute tolerance after scale normalization.
        tolerance: f64,
    },
    /// The inertia does not describe a physically consistent three-dimensional
    /// mass distribution.
    NonPhysicalInertia {
        /// Deterministic failing principal-minor or pseudo-inertia indicator.
        measure: f64,
    },
    /// A joint axis must be finite and nonzero.
    InvalidJointAxis,
    /// Joint lower/upper, speed, or effort bounds are invalid.
    InvalidJointLimits,
    /// Joint dynamics parameters (armature, damping, stiffness, frictionloss,
    /// cone limit, gravcomp, or limit policy) are negative, out of range, or non-finite.
    InvalidJointDynamics {
        /// Machine-stable parameter identifier.
        field: &'static str,
        /// Offending scalar value.
        value: f64,
    },
    /// A supplied joint coordinate violates its declared position limits.
    JointLimitViolation {
        /// Link carrying the joint.
        link: usize,
        /// Supplied generalized coordinate.
        value: f64,
        /// Inclusive lower limit.
        lower: f64,
        /// Inclusive upper limit.
        upper: f64,
    },
    /// A supplied joint speed exceeds its declared symmetric limit.
    JointVelocityLimitViolation {
        /// Link carrying the joint.
        link: usize,
        /// Supplied generalized speed.
        value: f64,
        /// Maximum admitted absolute speed.
        maximum: f64,
    },
    /// A supplied actuator effort exceeds its declared symmetric limit.
    JointEffortLimitViolation {
        /// Link carrying the joint.
        link: usize,
        /// Supplied generalized effort.
        value: f64,
        /// Maximum admitted absolute effort.
        maximum: f64,
    },
    /// An articulated model must contain at least one link.
    EmptyModel,
    /// A material-point query names a link outside its kinematics receipt.
    InvalidLinkIndex {
        /// Requested zero-based link index.
        link: usize,
        /// Number of retained links.
        link_count: usize,
    },
    /// A link name must be nonempty and unique.
    InvalidLinkName {
        /// Link with the invalid or repeated name.
        link: usize,
    },
    /// Every parent must strictly precede its child in topological order.
    ///
    /// A link with `parent == None` starts a root of a tree in a multi-tree
    /// kinematic forest.
    InvalidParent {
        /// Link whose parent relation refused.
        link: usize,
        /// Supplied parent index that did not precede `link`.
        parent: Option<usize>,
    },
    /// A six-DoF `Free` joint may only be attached to a root link (`parent == None`).
    NonRootFreeJoint {
        /// Non-root link that attempted to use a `Free` joint.
        link: usize,
    },
    /// A `Ball` or `Free` quaternion does not satisfy the unit-norm invariant.
    InvalidQuaternion {
        /// Link carrying the invalid quaternion.
        link: usize,
        /// Observed squared Euclidean norm of `[w, x, y, z]`.
        norm_squared: f64,
    },
    /// A tree query named a tree outside the forest.
    InvalidTreeIndex {
        /// Requested zero-based tree index.
        tree: usize,
        /// Number of trees in the forest.
        tree_count: usize,
    },
    /// The single-tree unconstrained base solver cannot act on a multi-tree forest.
    MultipleTreesUnsupported {
        /// Number of disjoint trees in the model.
        tree_count: usize,
    },
    /// A scalar-only operation received a multi-DoF (`Ball` or `Free`) joint.
    MultiDofJointUnsupported {
        /// Link carrying the multi-DoF joint.
        link: usize,
        /// Name of the refusing scalar-only operation.
        operation: &'static str,
    },
    /// A Lie-kinematics time step was non-finite (or zero for differentiation).
    InvalidTimeStep {
        /// Supplied time step.
        dt: f64,
    },
    /// An equality or Pfaffian constraint specification is malformed.
    InvalidEquality {
        /// Zero-based constraint index (or collection length index).
        index: usize,
        /// Short machine-stable reason string.
        reason: &'static str,
    },
    /// Active equality constraint rows exceeded the caller-supplied row budget.
    EqualityRowBudget {
        /// Required active scalar constraint rows.
        required: usize,
        /// Caller-supplied maximum row budget.
        limit: usize,
    },
    /// Constrained forward dynamics encountered a singular or non-finite Schur pivot.
    SingularEqualitySystem {
        /// Zero-based active constraint row index.
        row: usize,
        /// Observed normalized pivot value.
        pivot: f64,
    },
    /// A generalized or per-link payload has the wrong length.
    LengthMismatch {
        /// Payload being checked.
        field: &'static str,
        /// Required length.
        expected: usize,
        /// Supplied length.
        got: usize,
    },
    /// Scratch or sparse buffers were prepared for a different model or ordering.
    WorkspaceModelMismatch,
    /// Sparse symbolic storage would exceed the caller's entry budget.
    SparseEntryBudget {
        /// Required number of lower-triangle entries (saturated on overflow).
        required: usize,
        /// Maximum permitted number of entries.
        limit: usize,
    },
    /// A sparse factor has not completed successfully.
    UnfactoredInertia,
    /// A backward sparse inertia pivot is non-finite or below the pivot floor.
    SingularInertia {
        /// Pivot index in the mass matrix's coordinate ordering.
        dof: usize,
        /// Unmodified pivot value at refusal.
        pivot: f64,
    },
    /// A one-degree-of-freedom articulated inertia became singular or
    /// non-positive.
    SingularArticulatedInertia {
        /// Link whose scalar pivot refused.
        link: usize,
        /// Observed motion-subspace pivot.
        pivot: f64,
    },
    /// A floating-base solve requires the model root to be rigidly attached to
    /// the six-DoF base frame; a scalar root joint would create a redundant
    /// generalized-coordinate gauge.
    FloatingBaseRootJointNotFixed,
    /// The fixed-size floating-base articulated inertia has no safely positive
    /// pivot after scale normalization.
    SingularFloatingBaseInertia {
        /// Zero-based pivot in `[angular, linear]` ordering.
        index: usize,
        /// Scale-normalized pivot value.
        pivot: f64,
    },
    /// The accumulated floating-base articulated inertia lost the symmetry
    /// required by its physical energy form beyond the rounding allowance.
    NonSymmetricFloatingBaseInertia {
        /// Largest mirrored-entry disagreement.
        defect: f64,
        /// Accepted absolute tolerance at the observed matrix scale.
        tolerance: f64,
    },
    /// The fixed-size floating-base articulated inertia is too poorly
    /// conditioned for a trustworthy acceleration solve.
    IllConditionedFloatingBaseInertia {
        /// Deterministic infinity-norm condition estimate.
        condition_estimate: f64,
        /// Maximum admitted estimate.
        limit: f64,
    },
    /// An `fs-ga` group operation refused.
    Geometry(GaError),
}

impl fmt::Display for ArticulatedError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite { field, index } => {
                write!(formatter, "{field} coordinate {index} must be finite")
            }
            Self::InvalidMass => {
                formatter.write_str("spatial inertia mass must be finite and positive")
            }
            Self::NonSymmetricInertia { defect, tolerance } => write!(
                formatter,
                "rotational inertia symmetry defect {defect} exceeds tolerance {tolerance}"
            ),
            Self::NonPhysicalInertia { measure } => write!(
                formatter,
                "rotational inertia is not physically consistent (indicator {measure})"
            ),
            Self::InvalidJointAxis => formatter.write_str("joint axis must be finite and nonzero"),
            Self::InvalidJointLimits => formatter.write_str(
                "joint limits require finite lower <= upper and positive finite speed/effort",
            ),
            Self::InvalidJointDynamics { field, value } => {
                write!(formatter, "invalid joint dynamics parameter {field}: {value}")
            }
            Self::JointLimitViolation {
                link,
                value,
                lower,
                upper,
            } => write!(
                formatter,
                "joint coordinate {value} for link {link} is outside [{lower}, {upper}]"
            ),
            Self::JointVelocityLimitViolation {
                link,
                value,
                maximum,
            } => write!(
                formatter,
                "joint speed {value} for link {link} exceeds absolute limit {maximum}"
            ),
            Self::JointEffortLimitViolation {
                link,
                value,
                maximum,
            } => write!(
                formatter,
                "joint effort {value} for link {link} exceeds absolute limit {maximum}"
            ),
            Self::EmptyModel => formatter.write_str("an articulated model needs at least one link"),
            Self::InvalidLinkIndex { link, link_count } => {
                write!(
                    formatter,
                    "link {link} is outside the {link_count}-link kinematics receipt"
                )
            }
            Self::InvalidLinkName { link } => {
                write!(formatter, "link {link} has an empty or duplicate name")
            }
            Self::InvalidParent { link, parent } => {
                write!(formatter, "link {link} has invalid parent {parent:?}")
            }
            Self::NonRootFreeJoint { link } => write!(
                formatter,
                "link {link} uses a Free joint but has a parent; Free joints are root-only"
            ),
            Self::InvalidQuaternion { link, norm_squared } => write!(
                formatter,
                "link {link} has non-unit quaternion (norm_squared = {norm_squared})"
            ),
            Self::InvalidTreeIndex { tree, tree_count } => write!(
                formatter,
                "tree {tree} is outside the {tree_count}-tree articulated forest"
            ),
            Self::MultipleTreesUnsupported { tree_count } => write!(
                formatter,
                "single-tree free-floating base dynamics do not support a {tree_count}-tree forest"
            ),
            Self::MultiDofJointUnsupported { link, operation } => write!(
                formatter,
                "{operation} does not support the multi-DoF joint on link {link}"
            ),
            Self::InvalidTimeStep { dt } => {
                write!(formatter, "invalid Lie kinematics time step {dt}")
            }
            Self::InvalidEquality { index, reason } => {
                write!(
                    formatter,
                    "equality constraint {index} is invalid: {reason}"
                )
            }
            Self::EqualityRowBudget { required, limit } => write!(
                formatter,
                "active equality constraints require {required} rows, exceeding budget {limit}"
            ),
            Self::SingularEqualitySystem { row, pivot } => write!(
                formatter,
                "equality Schur complement pivot at row {row} is singular or non-finite ({pivot})"
            ),
            Self::LengthMismatch {
                field,
                expected,
                got,
            } => write!(formatter, "{field} has length {got}, expected {expected}"),
            Self::WorkspaceModelMismatch => formatter.write_str(
                "articulated buffers belong to a different model or coordinate ordering",
            ),
            Self::SparseEntryBudget { required, limit } => write!(
                formatter,
                "articulated sparse inertia requires {required} entries, exceeding budget {limit}"
            ),
            Self::UnfactoredInertia => formatter.write_str("sparse inertia has no valid factor"),
            Self::SingularInertia { dof, pivot } => write!(
                formatter,
                "sparse inertia pivot for DoF {dof} is singular, too small or non-finite ({pivot})"
            ),
            Self::SingularArticulatedInertia { link, pivot } => write!(
                formatter,
                "articulated inertia pivot for link {link} is singular or non-positive ({pivot})"
            ),
            Self::FloatingBaseRootJointNotFixed => formatter.write_str(
                "a floating-base model root must use a fixed joint to avoid a redundant gauge",
            ),
            Self::SingularFloatingBaseInertia { index, pivot } => write!(
                formatter,
                "floating-base articulated inertia pivot {index} is singular or non-positive ({pivot})"
            ),
            Self::NonSymmetricFloatingBaseInertia { defect, tolerance } => write!(
                formatter,
                "floating-base articulated inertia symmetry defect {defect} exceeds {tolerance}"
            ),
            Self::IllConditionedFloatingBaseInertia {
                condition_estimate,
                limit,
            } => write!(
                formatter,
                "floating-base articulated inertia condition estimate {condition_estimate} exceeds {limit}"
            ),
            Self::Geometry(source) => write!(formatter, "Lie-group operation refused: {source}"),
        }
    }
}

impl std::error::Error for ArticulatedError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Geometry(source) => Some(source),
            _ => None,
        }
    }
}

impl From<GaError> for ArticulatedError {
    fn from(value: GaError) -> Self {
        Self::Geometry(value)
    }
}

/// General rigid-body inertia expressed at an arbitrary body-frame origin.
///
/// `inertia_com` is the symmetric 3×3 rotational inertia about the centre of
/// mass, expressed in the same body frame. Physical consistency is checked via
/// positive rotational inertia and the positive-semidefinite covariance
/// `0.5 tr(I) I - I`, which is equivalent to the principal-moment triangle
/// inequalities.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpatialInertia {
    mass: f64,
    center_of_mass: Vec3,
    inertia_com: Mat3,
}

impl SpatialInertia {
    /// Validate a mass, centre of mass, and full rotational inertia.
    pub fn new(
        mass: f64,
        center_of_mass: Vec3,
        inertia_com: Mat3,
    ) -> Result<Self, ArticulatedError> {
        if !mass.is_finite() || mass <= 0.0 {
            return Err(ArticulatedError::InvalidMass);
        }
        validate_vec3(center_of_mass, "center_of_mass")?;
        validate_slice(&inertia_com.m, "inertia_com")?;

        let scale = inertia_com.max_abs();
        if scale == 0.0 {
            return Err(ArticulatedError::NonPhysicalInertia { measure: 0.0 });
        }
        let tolerance = SYMMETRY_TOLERANCE * scale;
        let symmetry_defect = (inertia_com.m[1] - inertia_com.m[3])
            .abs()
            .max((inertia_com.m[2] - inertia_com.m[6]).abs())
            .max((inertia_com.m[5] - inertia_com.m[7]).abs());
        if symmetry_defect > tolerance {
            return Err(ArticulatedError::NonSymmetricInertia {
                defect: symmetry_defect,
                tolerance,
            });
        }

        let symmetric = symmetrize(inertia_com);
        let normalized = divide_mat3(symmetric, scale);
        if !is_positive_definite(normalized, PHYSICAL_TOLERANCE) {
            return Err(ArticulatedError::NonPhysicalInertia {
                measure: minimum_leading_principal_minor(normalized),
            });
        }
        let trace = normalized.m[0] + normalized.m[4] + normalized.m[8];
        let pseudo = Mat3 {
            m: [
                0.5 * trace - normalized.m[0],
                -normalized.m[1],
                -normalized.m[2],
                -normalized.m[3],
                0.5 * trace - normalized.m[4],
                -normalized.m[5],
                -normalized.m[6],
                -normalized.m[7],
                0.5 * trace - normalized.m[8],
            ],
        };
        if !is_positive_semidefinite(pseudo, PHYSICAL_TOLERANCE) {
            return Err(ArticulatedError::NonPhysicalInertia {
                measure: minimum_principal_minor(pseudo),
            });
        }

        Ok(Self {
            mass,
            center_of_mass,
            inertia_com: symmetric,
        })
    }

    /// Mass in kilograms.
    #[must_use]
    pub const fn mass(self) -> f64 {
        self.mass
    }

    /// Centre-of-mass offset from the body-frame origin.
    #[must_use]
    pub const fn center_of_mass(self) -> Vec3 {
        self.center_of_mass
    }

    /// Rotational inertia about the centre of mass.
    #[must_use]
    pub const fn inertia_com(self) -> Mat3 {
        self.inertia_com
    }

    /// Full 6×6 spatial inertia in `[angular, linear]` ordering.
    ///
    /// # Errors
    /// Refuses if finite admitted properties overflow while assembling the
    /// offset-reference matrix.
    pub fn matrix(self) -> Result<Mat6, ArticulatedError> {
        let cross = hat(self.center_of_mass);
        let cross_squared = cross.compose(cross);
        let mut matrix = Mat6::zero();
        let mut row = 0;
        while row < 3 {
            let mut column = 0;
            while column < 3 {
                let index = row * 3 + column;
                matrix.m[row * 6 + column] =
                    self.inertia_com.m[index] - self.mass * cross_squared.m[index];
                matrix.m[row * 6 + column + 3] = self.mass * cross.m[index];
                matrix.m[(row + 3) * 6 + column] = -self.mass * cross.m[index];
                matrix.m[(row + 3) * 6 + column + 3] = if row == column { self.mass } else { 0.0 };
                column += 1;
            }
            row += 1;
        }
        validate_mat6(&matrix, "spatial_inertia.matrix")?;
        Ok(matrix)
    }

    /// Spatial momentum `I * velocity` as a dual wrench.
    ///
    /// # Errors
    /// Refuses non-finite velocity or an unrepresentable derived momentum.
    pub fn momentum(self, velocity: Twist) -> Result<Wrench, ArticulatedError> {
        validate_twist(velocity, "spatial_inertia.velocity")?;
        let center_velocity = velocity.linear + velocity.angular.cross(self.center_of_mass);
        let linear_momentum = center_velocity.scale(self.mass);
        let angular_momentum =
            self.inertia_com.apply(velocity.angular) + self.center_of_mass.cross(linear_momentum);
        let momentum = Wrench::new(angular_momentum, linear_momentum);
        validate_wrench(momentum, "spatial_inertia.momentum")?;
        Ok(momentum)
    }

    /// Velocity-product bias `v ×* (I v)`: the wrench that keeps this body
    /// moving with twist `v` and no spatial acceleration.
    ///
    /// It equals `v ×* momentum(v)`, evaluated at the COM as the gyroscopic
    /// couple of the spin plus the force `ω × p` acting at the COM:
    /// `(ω × I_c ω + c × (ω × p), ω × p)` with `p = m (v + ω × c)`. This form
    /// never builds the COM velocity's self-product `u × m u`, which is
    /// identically zero. Built directly, it is the exact cross product of `u`
    /// with the rounded `m u`. That is rounding noise of order `eps m |u|^2`,
    /// which a joint on the body reads as torque and which grows with a
    /// common translation that should not change the couple at all.
    ///
    /// # Errors
    /// Refuses non-finite velocity or an unrepresentable derived wrench.
    fn velocity_bias(self, velocity: Twist) -> Result<Wrench, ArticulatedError> {
        validate_twist(velocity, "spatial_inertia.velocity")?;
        let center_velocity = velocity.linear + velocity.angular.cross(self.center_of_mass);
        let linear_momentum = center_velocity.scale(self.mass);
        let force = velocity.angular.cross(linear_momentum);
        let torque = velocity
            .angular
            .cross(self.inertia_com.apply(velocity.angular))
            + self.center_of_mass.cross(force);
        let bias = Wrench::new(torque, force);
        validate_wrench(bias, "spatial_inertia.velocity_bias")?;
        Ok(bias)
    }

    /// Kinetic energy `0.5 * velocityᵀ I velocity`, evaluated at the COM.
    ///
    /// Splitting translation and spin at the centre of mass avoids subtracting
    /// large origin-dependent orbital terms when the body reference point is
    /// far from its centre. The supplied twist remains about that reference.
    ///
    /// # Errors
    /// Refuses non-finite velocity or an unrepresentable derived energy.
    pub fn kinetic_energy(self, velocity: Twist) -> Result<f64, ArticulatedError> {
        validate_twist(velocity, "spatial_inertia.velocity")?;
        let center_velocity = velocity.linear + velocity.angular.cross(self.center_of_mass);
        let linear_momentum = center_velocity.scale(self.mass);
        let spin_momentum = self.inertia_com.apply(velocity.angular);
        let energy =
            0.5 * linear_momentum.dot(center_velocity) + 0.5 * spin_momentum.dot(velocity.angular);
        ensure_finite_scalar(energy, "spatial_inertia.kinetic_energy", 0)?;
        Ok(energy)
    }
}

/// Inclusive position, symmetric speed, and symmetric actuator-effort limits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JointLimits {
    /// Minimum generalized position.
    lower: f64,
    /// Maximum generalized position.
    upper: f64,
    /// Maximum absolute generalized speed.
    velocity: f64,
    /// Maximum absolute generalized effort.
    effort: f64,
}

impl JointLimits {
    /// Validate scalar joint limits.
    pub fn new(
        lower: f64,
        upper: f64,
        velocity: f64,
        effort: f64,
    ) -> Result<Self, ArticulatedError> {
        if !lower.is_finite()
            || !upper.is_finite()
            || lower > upper
            || !velocity.is_finite()
            || velocity <= 0.0
            || !effort.is_finite()
            || effort <= 0.0
        {
            return Err(ArticulatedError::InvalidJointLimits);
        }
        Ok(Self {
            lower,
            upper,
            velocity,
            effort,
        })
    }

    /// Inclusive minimum generalized position.
    #[must_use]
    pub const fn lower(self) -> f64 {
        self.lower
    }

    /// Inclusive maximum generalized position.
    #[must_use]
    pub const fn upper(self) -> f64 {
        self.upper
    }

    /// Maximum absolute generalized speed.
    #[must_use]
    pub const fn velocity(self) -> f64 {
        self.velocity
    }

    /// Maximum absolute generalized effort.
    #[must_use]
    pub const fn effort(self) -> f64 {
        self.effort
    }
}

/// Joint category exposed without making validated axes forgeable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JointKind {
    /// No relative motion (`nq = 0, nv = 0`).
    Fixed,
    /// One rotational coordinate (`nq = 1, nv = 1`).
    Revolute,
    /// One translational coordinate (`nq = 1, nv = 1`).
    Prismatic,
    /// Coupled rotation and axial translation (`nq = 1, nv = 1`).
    Helical,
    /// Spherical three-DoF joint parameterized by a unit quaternion
    /// `[w, x, y, z]` (`nq = 4`) and child-body angular velocity `[wx, wy, wz]`
    /// (`nv = 3`).
    Ball,
    /// Root-only floating six-DoF joint parameterized by `[tx, ty, tz, qw, qx, qy, qz]`
    /// (`nq = 7`) with joint-parent/world linear velocity followed by child-body
    /// angular velocity `[vx, vy, vz, wx, wy, wz]` (`nv = 6`).
    Free,
}

/// Validated joint motion subspace.
///
/// Zero- and one-DoF joints retain their dedicated scalar hot path. [`JointKind::Ball`]
/// (`nq = 4, nv = 3`) and root-only [`JointKind::Free`] (`nq = 7, nv = 6`) solve
/// fixed-size 3×3 / 6×6 local Cholesky blocks without dynamic matrix allocations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JointModel {
    kind: JointKind,
    motion_subspace: Twist,
    limits: Option<JointLimits>,
    dynamics: JointDynamicsParams,
    act_gravcomp: bool,
}

/// Stack-local motion subspace columns (`6 × nv`, `nv <= 6`) in child body coordinates.
#[derive(Debug, Clone, Copy)]
pub(super) struct JointSubspace {
    pub(super) cols: [Twist; 6],
    pub(super) nv: usize,
}

impl JointSubspace {
    pub(super) const ZERO: Self = Self {
        cols: [Twist::zero(); 6],
        nv: 0,
    };

    const BALL: Self = Self {
        cols: [
            Twist::new(
                Vec3 { x: 1.0, y: 0.0, z: 0.0 },
                Vec3 { x: 0.0, y: 0.0, z: 0.0 },
            ),
            Twist::new(
                Vec3 { x: 0.0, y: 1.0, z: 0.0 },
                Vec3 { x: 0.0, y: 0.0, z: 0.0 },
            ),
            Twist::new(
                Vec3 { x: 0.0, y: 0.0, z: 1.0 },
                Vec3 { x: 0.0, y: 0.0, z: 0.0 },
            ),
            Twist::zero(),
            Twist::zero(),
            Twist::zero(),
        ],
        nv: 3,
    };
}

impl JointModel {
    /// Fixed joint with no generalized coordinate.
    pub const FIXED: Self = Self {
        kind: JointKind::Fixed,
        motion_subspace: Twist::zero(),
        limits: None,
        dynamics: JointDynamicsParams::ZERO,
        act_gravcomp: false,
    };

    /// Spherical three-DoF ball joint (`nq = 4` quaternion `[w, x, y, z]`,
    /// `nv = 3` child-body angular velocity).
    pub const BALL: Self = Self {
        kind: JointKind::Ball,
        motion_subspace: Twist::zero(),
        limits: None,
        dynamics: JointDynamicsParams::ZERO,
        act_gravcomp: false,
    };

    /// Root-only floating six-DoF joint (`nq = 7` `[tx, ty, tz, qw, qx, qy, qz]`,
    /// `nv = 6` `[vx_world, vy_world, vz_world, wx_body, wy_body, wz_body]`).
    pub const FREE: Self = Self {
        kind: JointKind::Free,
        motion_subspace: Twist::zero(),
        limits: None,
        dynamics: JointDynamicsParams::ZERO,
        act_gravcomp: false,
    };

    /// Construct a spherical three-DoF ball joint.
    #[must_use]
    pub const fn ball() -> Self {
        Self::BALL
    }

    /// Construct a root-only floating six-DoF free joint.
    #[must_use]
    pub const fn free() -> Self {
        Self::FREE
    }

    /// Construct a validated revolute joint.
    pub fn revolute(axis: Vec3, limits: Option<JointLimits>) -> Result<Self, ArticulatedError> {
        let axis = normalized_axis(axis)?;
        Ok(Self {
            kind: JointKind::Revolute,
            motion_subspace: Twist::new(axis, Vec3::new(0.0, 0.0, 0.0)),
            limits,
            dynamics: JointDynamicsParams::ZERO,
            act_gravcomp: false,
        })
    }

    /// Construct a validated prismatic joint.
    pub fn prismatic(axis: Vec3, limits: Option<JointLimits>) -> Result<Self, ArticulatedError> {
        let axis = normalized_axis(axis)?;
        Ok(Self {
            kind: JointKind::Prismatic,
            motion_subspace: Twist::new(Vec3::new(0.0, 0.0, 0.0), axis),
            limits,
            dynamics: JointDynamicsParams::ZERO,
            act_gravcomp: false,
        })
    }

    /// Construct a validated helical joint.
    pub fn helical(
        axis: Vec3,
        pitch: f64,
        limits: Option<JointLimits>,
    ) -> Result<Self, ArticulatedError> {
        if !pitch.is_finite() {
            return Err(ArticulatedError::NonFinite {
                field: "joint.pitch",
                index: 0,
            });
        }
        let axis = normalized_axis(axis)?;
        Ok(Self {
            kind: JointKind::Helical,
            motion_subspace: Twist::new(axis, axis.scale(pitch)),
            limits,
            dynamics: JointDynamicsParams::ZERO,
            act_gravcomp: false,
        })
    }

    /// Joint category.
    #[must_use]
    pub const fn kind(self) -> JointKind {
        self.kind
    }

    /// Number of velocity degrees of freedom (`nv`) owned by this joint.
    #[must_use]
    pub const fn dof_count(self) -> usize {
        match self.kind {
            JointKind::Fixed => 0,
            JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => 1,
            JointKind::Ball => 3,
            JointKind::Free => 6,
        }
    }

    /// Number of position coordinates (`nq`) owned by this joint.
    ///
    /// Equals [`Self::dof_count`] for scalar and fixed joints; `4` for
    /// [`JointKind::Ball`] and `7` for [`JointKind::Free`].
    #[must_use]
    pub const fn qpos_count(self) -> usize {
        match self.kind {
            JointKind::Fixed => 0,
            JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => 1,
            JointKind::Ball => 4,
            JointKind::Free => 7,
        }
    }

    /// Whether this joint is a one-DoF scalar joint (`Revolute`, `Prismatic`, or `Helical`).
    #[must_use]
    pub const fn is_scalar(self) -> bool {
        matches!(
            self.kind,
            JointKind::Revolute | JointKind::Prismatic | JointKind::Helical
        )
    }

    /// Constant body-coordinate motion subspace for zero- and one-DoF joints.
    ///
    /// Returns [`Twist::zero`] for multi-DoF joints ([`JointKind::Ball`] and
    /// [`JointKind::Free`]).
    #[must_use]
    pub const fn motion_subspace(self) -> Twist {
        self.motion_subspace
    }

    /// Declared position, velocity, and effort limits, if any.
    #[must_use]
    pub const fn limits(self) -> Option<JointLimits> {
        self.limits
    }

    /// Validated physical joint dynamics parameters.
    #[must_use]
    pub const fn dynamics(self) -> JointDynamicsParams {
        self.dynamics
    }

    /// Whether projected gravity compensation on this joint routes through
    /// `qfrc_actuator` before effort clamping (`true`) rather than `qfrc_passive` (`false`).
    #[must_use]
    pub const fn act_gravcomp(self) -> bool {
        self.act_gravcomp
    }

    /// Total diagonal reflected rotor inertia `armature + sum(actuator_armature * gear^2)`.
    #[must_use]
    pub const fn effective_armature(self) -> f64 {
        self.dynamics.effective_armature()
    }

    /// Effective spherical cone half-angle limit `[rad]` for a [`JointKind::Ball`] joint.
    ///
    /// Checks `dynamics.ball_cone_limit()` and `limits` (`max(lower, upper)`);
    /// when both are declared, returns the tighter angle.
    #[must_use]
    pub fn effective_ball_cone_limit(self) -> Option<f64> {
        if self.kind != JointKind::Ball {
            return None;
        }
        let from_limits = self.limits.map(|lim| lim.lower().max(lim.upper()));
        match (self.dynamics.ball_cone_limit(), from_limits) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    /// Attach a validated [`JointDynamicsParams`] record.
    pub fn with_dynamics(
        mut self,
        dynamics: JointDynamicsParams,
    ) -> Result<Self, ArticulatedError> {
        dynamics.validate_for_kind(self.kind)?;
        self.dynamics = dynamics;
        Ok(self)
    }

    /// Attach or replace [`JointLimits`] on a non-fixed joint.
    ///
    /// For [`JointKind::Ball`], `max(lower, upper)` serves as the cone limit
    /// angle and must lie in `[0, pi]` with `lower >= 0`.
    pub fn with_limits(mut self, limits: Option<JointLimits>) -> Result<Self, ArticulatedError> {
        if let Some(lim) = limits {
            if self.kind == JointKind::Fixed {
                return Err(ArticulatedError::InvalidJointLimits);
            }
            if self.kind == JointKind::Ball
                && (lim.lower() < 0.0 || lim.upper() > core::f64::consts::PI)
            {
                return Err(ArticulatedError::InvalidJointLimits);
            }
        }
        self.limits = limits;
        Ok(self)
    }

    /// Set joint-level `dof_armature` (`>= 0`, finite).
    pub fn with_armature(self, armature: f64) -> Result<Self, ArticulatedError> {
        let updated = self.dynamics.with_armature(armature)?;
        self.with_dynamics(updated)
    }

    /// Set inherited actuator reflected inertia `actuator_armature * gear^2`.
    pub fn with_actuator_armature(
        self,
        actuator_armature: f64,
        gear: f64,
    ) -> Result<Self, ArticulatedError> {
        let updated = self.dynamics.with_actuator_armature(actuator_armature, gear)?;
        self.with_dynamics(updated)
    }

    /// Accumulate an additional actuator's reflected inertia `actuator_armature * gear^2`.
    pub fn add_actuator_armature(
        self,
        actuator_armature: f64,
        gear: f64,
    ) -> Result<Self, ArticulatedError> {
        let updated = self.dynamics.add_actuator_armature(actuator_armature, gear)?;
        self.with_dynamics(updated)
    }

    /// Set linear viscous damping (`>= 0`, finite).
    pub fn with_damping(self, damping: f64) -> Result<Self, ArticulatedError> {
        let updated = self.dynamics.with_damping(damping)?;
        self.with_dynamics(updated)
    }

    /// Set odd-polynomial damping coefficients `[d1, d2]` (each `>= 0`, finite).
    pub fn with_damping_poly(self, damping_poly: [f64; 2]) -> Result<Self, ArticulatedError> {
        let updated = self.dynamics.with_damping_poly(damping_poly)?;
        self.with_dynamics(updated)
    }

    /// Set passive linear spring stiffness (`>= 0`, finite).
    pub fn with_stiffness(self, stiffness: f64) -> Result<Self, ArticulatedError> {
        let updated = self.dynamics.with_stiffness(stiffness)?;
        self.with_dynamics(updated)
    }

    /// Set higher-order polynomial spring stiffness coefficients `[k1, k2]`
    /// (MuJoCo `jnt_stiffnesspoly`).
    pub fn with_stiffness_poly(self, stiffness_poly: [f64; 2]) -> Result<Self, ArticulatedError> {
        let updated = self.dynamics.with_stiffness_poly(stiffness_poly)?;
        self.with_dynamics(updated)
    }

    /// Enable elastic-plastic spring yield threshold (`>= 0`, finite; MuJoCo
    /// `jnt_springyield`). Supported on scalar (`Revolute`/`Prismatic`/`Helical`)
    /// and `Ball` joints; refused on `Fixed` and `Free`.
    pub fn with_spring_yield(self, spring_yield: f64) -> Result<Self, ArticulatedError> {
        let updated = self.dynamics.with_spring_yield(spring_yield)?;
        self.with_dynamics(updated)
    }

    /// Set scalar spring rest position (`qpos_spring`, finite).
    pub fn with_spring_ref(self, spring_ref: f64) -> Result<Self, ArticulatedError> {
        let updated = self.dynamics.with_spring_ref(spring_ref)?;
        self.with_dynamics(updated)
    }

    /// Set unit-quaternion spring rest orientation for `Ball`/`Free` joints.
    pub fn with_spring_ref_quat(self, quat: Quat) -> Result<Self, ArticulatedError> {
        let updated = self.dynamics.with_spring_ref_quat(quat)?;
        self.with_dynamics(updated)
    }

    /// Set translational spring rest position `[m]` for `Free` joints.
    pub fn with_spring_ref_translation(self, translation: Vec3) -> Result<Self, ArticulatedError> {
        let updated = self.dynamics.with_spring_ref_translation(translation)?;
        self.with_dynamics(updated)
    }

    /// Set dry bearing Coulomb friction bound `tau_loss` (`>= 0`, finite).
    pub fn with_frictionloss(self, frictionloss: f64) -> Result<Self, ArticulatedError> {
        let updated = self.dynamics.with_frictionloss(frictionloss)?;
        self.with_dynamics(updated)
    }

    /// Set joint position limit policy ([`JointLimitPolicy::Refuse`] or
    /// [`JointLimitPolicy::UnilateralConstraint`]).
    pub fn with_limit_policy(self, policy: JointLimitPolicy) -> Result<Self, ArticulatedError> {
        let updated = self.dynamics.with_limit_policy(policy)?;
        self.with_dynamics(updated)
    }

    /// Set spherical cone half-angle limit `max_angle_rad` in `[0, pi]` for a
    /// [`JointKind::Ball`] joint.
    pub fn with_ball_cone_limit(self, max_angle_rad: f64) -> Result<Self, ArticulatedError> {
        let updated = self.dynamics.with_ball_cone_limit(max_angle_rad)?;
        self.with_dynamics(updated)
    }

    /// Route gravity compensation for this joint into `qfrc_actuator` before
    /// clamping against the joint's `effort` limit (`engine_forward.c:988-1007`).
    #[must_use]
    pub const fn with_act_gravcomp(mut self, act_gravcomp: bool) -> Self {
        self.act_gravcomp = act_gravcomp;
        self
    }

    fn motion(self, coordinate: f64) -> Result<Se3, ArticulatedError> {
        if self.dof_count() > 1 {
            return Err(ArticulatedError::MultiDofJointUnsupported {
                link: 0,
                operation: "JointModel::motion",
            });
        }
        if !coordinate.is_finite() {
            return Err(ArticulatedError::NonFinite {
                field: "joint.coordinate",
                index: 0,
            });
        }
        Se3::exp(self.motion_subspace.scale(coordinate)).map_err(Into::into)
    }

    pub(super) fn eval_pose_and_subspace(
        self,
        link_index: usize,
        q_slice: &[f64],
    ) -> Result<(Se3, JointSubspace), ArticulatedError> {
        match self.kind {
            JointKind::Fixed => Ok((Se3::identity(), JointSubspace::ZERO)),
            JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                let mut subspace = JointSubspace::ZERO;
                subspace.cols[0] = self.motion_subspace;
                subspace.nv = 1;
                Ok((self.motion(q_slice[0])?, subspace))
            }
            JointKind::Ball => {
                let rotation = parse_unit_quaternion(link_index, q_slice)?;
                Ok((Se3::from_parts(rotation, Vec3::new(0.0, 0.0, 0.0))?, JointSubspace::BALL))
            }
            JointKind::Free => {
                let translation = Vec3::new(q_slice[0], q_slice[1], q_slice[2]);
                let rotation = parse_unit_quaternion(link_index, &q_slice[3..7])?;
                let subspace = free_subspace(rotation)?;
                Ok((Se3::from_parts(rotation, translation)?, subspace))
            }
        }
    }

    pub(super) fn subspace_at(
        self,
        link_index: usize,
        q_slice: &[f64],
    ) -> Result<JointSubspace, ArticulatedError> {
        match self.kind {
            JointKind::Fixed => Ok(JointSubspace::ZERO),
            JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                let mut subspace = JointSubspace::ZERO;
                subspace.cols[0] = self.motion_subspace;
                subspace.nv = 1;
                Ok(subspace)
            }
            JointKind::Ball => Ok(JointSubspace::BALL),
            JointKind::Free => {
                let rotation = parse_unit_quaternion(link_index, &q_slice[3..7])?;
                free_subspace(rotation)
            }
        }
    }

    /// Relative child-frame twist `v_J = S(q) qvel` and time-derivative bias
    /// `Sdot(q, qvel) qvel`.
    ///
    /// For [`JointKind::Free`], linear coordinates live in the joint-parent
    /// (world when `base == I` and `parent_from_child_zero == I`) frame while
    /// angular velocity is in the child body frame, so `v_body = R_j^T v_parent`
    /// gives `d/dt(v_body) = R_j^T a_parent - omega_body × v_body`.
    pub(super) fn velocity_and_bias(
        self,
        subspace: &JointSubspace,
        v_slice: &[f64],
    ) -> (Twist, Twist) {
        match self.kind {
            JointKind::Fixed => (Twist::zero(), Twist::zero()),
            JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                (subspace.cols[0].scale(v_slice[0]), Twist::zero())
            }
            JointKind::Ball => (
                Twist::new(Vec3::new(v_slice[0], v_slice[1], v_slice[2]), Vec3::new(0.0, 0.0, 0.0)),
                Twist::zero(),
            ),
            JointKind::Free => {
                let omega_body = Vec3::new(v_slice[3], v_slice[4], v_slice[5]);
                let linear_body = subspace.cols[0].linear.scale(v_slice[0])
                    + subspace.cols[1].linear.scale(v_slice[1])
                    + subspace.cols[2].linear.scale(v_slice[2]);
                let sdot_v = Twist::new(Vec3::new(0.0, 0.0, 0.0), omega_body.cross(linear_body).scale(-1.0));
                (Twist::new(omega_body, linear_body), sdot_v)
            }
        }
    }
}

fn free_subspace(rotation: So3) -> Result<JointSubspace, ArticulatedError> {
    let inverse = rotation.inverse();
    let ex = inverse.rotate(Vec3::new(1.0, 0.0, 0.0))?;
    let ey = inverse.rotate(Vec3::new(0.0, 1.0, 0.0))?;
    let ez = inverse.rotate(Vec3::new(0.0, 0.0, 1.0))?;
    Ok(JointSubspace {
        cols: [
            Twist::new(Vec3::new(0.0, 0.0, 0.0), ex),
            Twist::new(Vec3::new(0.0, 0.0, 0.0), ey),
            Twist::new(Vec3::new(0.0, 0.0, 0.0), ez),
            Twist::new(Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0)),
            Twist::new(Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, 0.0)),
            Twist::new(Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 0.0, 0.0)),
        ],
        nv: 6,
    })
}

fn parse_unit_quaternion(link: usize, slice: &[f64]) -> Result<So3, ArticulatedError> {
    let w = slice[0];
    let x = slice[1];
    let y = slice[2];
    let z = slice[3];
    let norm_squared = w * w + x * x + y * y + z * z;
    So3::try_from_quat(Quat { w, x, y, z }).map_err(|error| match error {
        GaError::NonFinite { index, .. } => ArticulatedError::NonFinite {
            field: "joint_position",
            index,
        },
        _ => ArticulatedError::InvalidQuaternion { link, norm_squared },
    })
}

fn canonical_normalized_quat(raw: Quat, field: &'static str) -> Result<[f64; 4], ArticulatedError> {
    let coords = [raw.w, raw.x, raw.y, raw.z];
    validate_slice(&coords, field)?;
    let norm_sq = raw.w * raw.w + raw.x * raw.x + raw.y * raw.y + raw.z * raw.z;
    if !norm_sq.is_finite() || norm_sq <= 0.0 {
        return Err(ArticulatedError::NonFinite { field, index: 0 });
    }
    let inv_norm = 1.0 / det::sqrt(norm_sq);
    let mut out = [
        raw.w * inv_norm,
        raw.x * inv_norm,
        raw.y * inv_norm,
        raw.z * inv_norm,
    ];
    let mut flip = false;
    for value in out {
        if value > 0.0 {
            break;
        }
        if value < 0.0 {
            flip = true;
            break;
        }
    }
    for value in &mut out {
        if flip {
            *value = -*value;
        }
        if *value == 0.0 {
            *value = 0.0;
        }
    }
    Ok(out)
}

/// Append a composite Universal joint (two orthogonal revolute axes) onto `links`.
///
/// Mirrors MuJoCo's URDF composite expansion by emitting an intermediate link
/// `<name>_u1` with explicit validated `carrier_inertia` and the final body
/// link `<name>` with `body_inertia`, returning the final link index.
///
/// # Errors
/// Refuses empty `name`, non-finite/zero axes, or non-orthogonal axes
/// (`|axis1_hat · axis2_hat| > 1e-12`).
#[allow(clippy::too_many_arguments)]
pub fn append_universal_joint(
    links: &mut Vec<Link>,
    name: &str,
    parent: Option<usize>,
    parent_from_child_zero: Se3,
    axis1: Vec3,
    axis2: Vec3,
    limits: [Option<JointLimits>; 2],
    carrier_inertia: SpatialInertia,
    body_inertia: SpatialInertia,
) -> Result<usize, ArticulatedError> {
    if name.trim().is_empty() {
        return Err(ArticulatedError::InvalidLinkName { link: links.len() });
    }
    let unit1 = normalized_axis(axis1)?;
    let unit2 = normalized_axis(axis2)?;
    if unit1.dot(unit2).abs() > AXIS_ORTHOGONALITY_TOLERANCE {
        return Err(ArticulatedError::InvalidJointAxis);
    }
    let j1 = JointModel::revolute(unit1, limits[0])?;
    let j2 = JointModel::revolute(unit2, limits[1])?;
    let carrier_index = links.len();
    links.push(Link::new(
        format!("{name}_u1"),
        parent,
        parent_from_child_zero,
        j1,
        carrier_inertia,
    ));
    let body_index = links.len();
    links.push(Link::new(
        name,
        Some(carrier_index),
        Se3::identity(),
        j2,
        body_inertia,
    ));
    Ok(body_index)
}

/// Append a composite Planar joint (`Prismatic(X) + Prismatic(Y) + Revolute(Z)`).
///
/// Emits `<name>_px` and `<name>_py` with explicit `carrier_inertia` followed
/// by `<name>` with `body_inertia`, returning the final link index.
///
/// # Errors
/// Refuses empty `name`.
pub fn append_planar_joint(
    links: &mut Vec<Link>,
    name: &str,
    parent: Option<usize>,
    parent_from_child_zero: Se3,
    limits: [Option<JointLimits>; 3],
    carrier_inertia: SpatialInertia,
    body_inertia: SpatialInertia,
) -> Result<usize, ArticulatedError> {
    if name.trim().is_empty() {
        return Err(ArticulatedError::InvalidLinkName { link: links.len() });
    }
    let jx = JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), limits[0])?;
    let jy = JointModel::prismatic(Vec3::new(0.0, 1.0, 0.0), limits[1])?;
    let jz = JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), limits[2])?;
    let ix = links.len();
    links.push(Link::new(
        format!("{name}_px"),
        parent,
        parent_from_child_zero,
        jx,
        carrier_inertia,
    ));
    let iy = links.len();
    links.push(Link::new(
        format!("{name}_py"),
        Some(ix),
        Se3::identity(),
        jy,
        carrier_inertia,
    ));
    let body_index = links.len();
    links.push(Link::new(name, Some(iy), Se3::identity(), jz, body_inertia));
    Ok(body_index)
}

/// Append a composite Cylindrical joint (`Prismatic(axis) + Revolute(axis)`).
///
/// Emits `<name>_slide` with explicit `carrier_inertia` followed by `<name>`
/// with `body_inertia`, returning the final link index.
///
/// # Errors
/// Refuses empty `name` or a non-finite/zero `axis`.
pub fn append_cylindrical_joint(
    links: &mut Vec<Link>,
    name: &str,
    parent: Option<usize>,
    parent_from_child_zero: Se3,
    axis: Vec3,
    limits: [Option<JointLimits>; 2],
    carrier_inertia: SpatialInertia,
    body_inertia: SpatialInertia,
) -> Result<usize, ArticulatedError> {
    if name.trim().is_empty() {
        return Err(ArticulatedError::InvalidLinkName { link: links.len() });
    }
    let unit = normalized_axis(axis)?;
    let j_slide = JointModel::prismatic(unit, limits[0])?;
    let j_spin = JointModel::revolute(unit, limits[1])?;
    let slide_index = links.len();
    links.push(Link::new(
        format!("{name}_slide"),
        parent,
        parent_from_child_zero,
        j_slide,
        carrier_inertia,
    ));
    let body_index = links.len();
    links.push(Link::new(
        name,
        Some(slide_index),
        Se3::identity(),
        j_spin,
        body_inertia,
    ));
    Ok(body_index)
}

/// One rigid link and the joint connecting it to its parent.
#[derive(Debug, Clone, PartialEq)]
pub struct Link {
    name: String,
    parent: Option<usize>,
    parent_from_child_zero: Se3,
    joint: JointModel,
    inertia: SpatialInertia,
    body_gravcomp: f64,
}

impl Link {
    /// Construct a link. Tree ordering and name uniqueness are checked by
    /// [`ArticulatedModel::new`].
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        parent: Option<usize>,
        parent_from_child_zero: Se3,
        joint: JointModel,
        inertia: SpatialInertia,
    ) -> Self {
        Self {
            name: name.into(),
            parent,
            parent_from_child_zero,
            joint,
            inertia,
            body_gravcomp: 0.0,
        }
    }

    /// Set per-body gravity compensation fraction (`F = -(m * body_gravcomp) * g`
    /// applied at this link's COM; finite, `0.0` default, `1.0` full compensation).
    pub fn with_gravcomp(mut self, body_gravcomp: f64) -> Result<Self, ArticulatedError> {
        if !body_gravcomp.is_finite() {
            return Err(ArticulatedError::InvalidJointDynamics {
                field: "link.body_gravcomp",
                value: body_gravcomp,
            });
        }
        self.body_gravcomp = body_gravcomp;
        Ok(self)
    }

    /// Per-body gravity compensation fraction (`0.0` default).
    #[must_use]
    pub const fn body_gravcomp(&self) -> f64 {
        self.body_gravcomp
    }

    /// Stable human-readable link name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Parent link, or `None` for link zero.
    #[must_use]
    pub const fn parent(&self) -> Option<usize> {
        self.parent
    }

    /// Zero-coordinate transform mapping child coordinates to parent.
    #[must_use]
    pub const fn parent_from_child_zero(&self) -> Se3 {
        self.parent_from_child_zero
    }

    /// Joint motion model.
    #[must_use]
    pub const fn joint(&self) -> JointModel {
        self.joint
    }

    /// Link spatial inertia in child coordinates.
    #[must_use]
    pub const fn inertia(&self) -> SpatialInertia {
        self.inertia
    }

    /// Replace this link's validated [`SpatialInertia`] in place.
    pub fn set_inertia(&mut self, inertia: SpatialInertia) {
        self.inertia = inertia;
    }

    /// Replace this link's [`JointDynamicsParams`] in place after validating
    /// compatibility with the link's [`JointKind`].
    pub fn set_joint_dynamics(
        &mut self,
        dynamics: JointDynamicsParams,
    ) -> Result<(), ArticulatedError> {
        dynamics.validate_for_kind(self.joint.kind())?;
        self.joint = self.joint.with_dynamics(dynamics)?;
        Ok(())
    }

    /// Update this link's per-body gravity compensation fraction in place.
    pub fn set_body_gravcomp(&mut self, body_gravcomp: f64) -> Result<(), ArticulatedError> {
        if !body_gravcomp.is_finite() {
            return Err(ArticulatedError::InvalidJointDynamics {
                field: "link.body_gravcomp",
                value: body_gravcomp,
            });
        }
        self.body_gravcomp = body_gravcomp;
        Ok(())
    }
}

/// Precomputed static frame specialization for a link's `parent_from_child_zero`
/// offset (MuJoCo `SameFrame` equivalent for articulated forward kinematics).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinkFrameKind {
    /// Exact identity transform (`rotation == I` with `q.w == +1` and `translation == 0`).
    Identity,
    /// Pure translation (`rotation == I` with `q.w == +1`, nonzero `translation`).
    TranslationOnly,
    /// Pure rotation (`translation == 0`, non-identity `rotation`).
    RotationOnly,
    /// General rigid transform with both rotation and translation.
    General,
}

#[inline]
fn classify_se3_exact(pose: Se3) -> LinkFrameKind {
    let rot = pose.rotation();
    let q = rot.as_quat();
    let t = pose.translation();
    let rot_id = q.w == 1.0 && q.x == 0.0 && q.y == 0.0 && q.z == 0.0;
    let trans_zero = t.x == 0.0 && t.y == 0.0 && t.z == 0.0;
    match (rot_id, trans_zero) {
        (true, true) => LinkFrameKind::Identity,
        (true, false) => LinkFrameKind::TranslationOnly,
        (false, true) => LinkFrameKind::RotationOnly,
        (false, false) => LinkFrameKind::General,
    }
}

#[inline]
fn twist_is_exact_zero(t: Twist) -> bool {
    t.angular.x == 0.0
        && t.angular.y == 0.0
        && t.angular.z == 0.0
        && t.linear.x == 0.0
        && t.linear.y == 0.0
        && t.linear.z == 0.0
}

#[inline]
fn compose_static_frame(
    kind: LinkFrameKind,
    static_frame: Se3,
    joint_motion: Se3,
) -> Result<Se3, ArticulatedError> {
    match kind {
        LinkFrameKind::Identity => Ok(joint_motion),
        LinkFrameKind::TranslationOnly => Ok(Se3::from_parts(
            joint_motion.rotation(),
            static_frame.translation() + joint_motion.translation(),
        )?),
        LinkFrameKind::RotationOnly => {
            let jt = joint_motion.translation();
            if jt.x == 0.0 && jt.y == 0.0 && jt.z == 0.0 {
                let rot = static_frame.rotation().compose(joint_motion.rotation())?;
                Ok(Se3::from_parts(rot, Vec3::new(0.0, 0.0, 0.0))?)
            } else {
                Ok(static_frame.compose(joint_motion)?)
            }
        }
        LinkFrameKind::General => Ok(static_frame.compose(joint_motion)?),
    }
}

#[inline]
fn apply_inv_adjoint_twist_fast(pose: Se3, twist: Twist) -> Result<Twist, ArticulatedError> {
    if twist_is_exact_zero(twist) {
        return Ok(Twist::zero());
    }
    match classify_se3_exact(pose) {
        LinkFrameKind::Identity => Ok(twist),
        LinkFrameKind::TranslationOnly => Ok(Twist::new(
            twist.angular,
            twist.linear + twist.angular.cross(pose.translation()),
        )),
        LinkFrameKind::RotationOnly => {
            let inv = pose.rotation().inverse();
            Ok(Twist::new(
                inv.rotate(twist.angular)?,
                inv.rotate(twist.linear)?,
            ))
        }
        LinkFrameKind::General => {
            let inv = pose.rotation().inverse();
            let shifted_linear = twist.linear + twist.angular.cross(pose.translation());
            Ok(Twist::new(
                inv.rotate(twist.angular)?,
                inv.rotate(shifted_linear)?,
            ))
        }
    }
}

/// Validated topologically ordered articulated body tree or multi-tree forest.
#[derive(Debug, Clone, PartialEq)]
pub struct ArticulatedModel {
    links: Vec<Link>,
    link_frame_kind: Vec<LinkFrameKind>,
    qpos_adr: Vec<Option<usize>>,
    dof_index: Vec<Option<usize>>,
    qpos_count: usize,
    dof_count: usize,
    has_multi_dof: bool,
    tree_id: Vec<usize>,
    root_id: Vec<usize>,
    tree_count: usize,
    topology: Arc<TreeTopology>,
    strict_state_velocity_limits: bool,
}

impl ArticulatedModel {
    /// Validate a root-first body tree (or multi-tree kinematic forest) and
    /// assign compact generalized position (`qpos`) and velocity (`qvel`)
    /// addresses.
    ///
    /// Multiple links may declare `parent == None`; each begins an independent
    /// kinematic tree with its own `tree_id` and `root_id`. [`JointKind::Free`]
    /// joints are restricted strictly to root links (`parent == None`).
    pub fn new(links: Vec<Link>) -> Result<Self, ArticulatedError> {
        if links.is_empty() {
            return Err(ArticulatedError::EmptyModel);
        }
        let mut link_frame_kind = Vec::with_capacity(links.len());
        let mut qpos_adr = Vec::with_capacity(links.len());
        let mut dof_index = Vec::with_capacity(links.len());
        let mut tree_id = Vec::with_capacity(links.len());
        let mut root_id = Vec::with_capacity(links.len());
        let mut qpos_count = 0usize;
        let mut dof_count = 0usize;
        let mut has_multi_dof = false;
        let mut tree_count = 0usize;
        for (index, link) in links.iter().enumerate() {
            link_frame_kind.push(classify_se3_exact(link.parent_from_child_zero));
            if link.name.trim().is_empty()
                || links[..index]
                    .iter()
                    .any(|preceding| preceding.name == link.name)
            {
                return Err(ArticulatedError::InvalidLinkName { link: index });
            }
            match link.parent {
                None => {
                    tree_id.push(tree_count);
                    root_id.push(index);
                    tree_count += 1;
                }
                Some(parent) if parent < index => {
                    if link.joint.kind() == JointKind::Free {
                        return Err(ArticulatedError::NonRootFreeJoint { link: index });
                    }
                    tree_id.push(tree_id[parent]);
                    root_id.push(root_id[parent]);
                }
                Some(_) => {
                    return Err(ArticulatedError::InvalidParent {
                        link: index,
                        parent: link.parent,
                    });
                }
            }
            if !link.body_gravcomp.is_finite() {
                return Err(ArticulatedError::InvalidJointDynamics {
                    field: "link.body_gravcomp",
                    value: link.body_gravcomp,
                });
            }
            link.joint.dynamics.validate_for_kind(link.joint.kind())?;
            let nq = link.joint.qpos_count();
            let nv = link.joint.dof_count();
            if nv > 0 {
                qpos_adr.push(Some(qpos_count));
                dof_index.push(Some(dof_count));
                qpos_count += nq;
                dof_count += nv;
                has_multi_dof |= nv > 1;
            } else {
                qpos_adr.push(None);
                dof_index.push(None);
            }
        }
        let topology = Arc::new(TreeTopology::new(&links, &dof_index, dof_count));
        Ok(Self {
            links,
            link_frame_kind,
            qpos_adr,
            dof_index,
            qpos_count,
            dof_count,
            has_multi_dof,
            tree_id,
            root_id,
            tree_count,
            topology,
            strict_state_velocity_limits: false,
        })
    }

    /// Control whether [`Self::validate_velocity`] refuses scalar joint speeds above
    /// `limits.velocity()` even on joints whose [`JointLimitPolicy`] is
    /// [`JointLimitPolicy::UnilateralConstraint`] (`false` by default).
    ///
    /// A rated joint speed is an actuator/drive rating, not a kinematic wall:
    /// external gravity or contact impacts can legitimately back-drive a unilateral-limit
    /// joint faster than its actuator rating. Joints with [`JointLimitPolicy::Refuse`]
    /// always refuse velocity violations regardless of this flag.
    #[must_use]
    pub const fn with_strict_state_velocity_limits(mut self, strict: bool) -> Self {
        self.strict_state_velocity_limits = strict;
        self
    }

    /// Whether [`Self::validate_velocity`] refuses velocity violations on
    /// unilateral-limit joints as well as [`JointLimitPolicy::Refuse`] joints.
    #[must_use]
    pub const fn strict_state_velocity_limits(&self) -> bool {
        self.strict_state_velocity_limits
    }

    /// Mutate [`Self::strict_state_velocity_limits`] in place.
    pub fn set_strict_state_velocity_limits(&mut self, strict: bool) {
        self.strict_state_velocity_limits = strict;
    }

    /// Precomputed static `parent_from_child_zero` frame specialization for `link`.
    #[must_use]
    pub fn link_frame_kind(&self, link: usize) -> Option<LinkFrameKind> {
        self.link_frame_kind.get(link).copied()
    }

    /// Links in root-first topological order.
    #[must_use]
    pub fn links(&self) -> &[Link] {
        &self.links
    }

    /// Update the validated [`SpatialInertia`] of `link` in place without altering
    /// kinematic topology, DoF addresses, or sparsity patterns.
    pub fn set_link_inertia(
        &mut self,
        link: usize,
        inertia: SpatialInertia,
    ) -> Result<(), ArticulatedError> {
        let link_count = self.links.len();
        let slot = self
            .links
            .get_mut(link)
            .ok_or(ArticulatedError::InvalidLinkIndex { link, link_count })?;
        slot.set_inertia(inertia);
        Ok(())
    }

    /// Update the [`JointDynamicsParams`] of `link` in place (validating all
    /// fields against the joint's [`JointKind`] before mutating).
    pub fn set_link_joint_dynamics(
        &mut self,
        link: usize,
        dynamics: JointDynamicsParams,
    ) -> Result<(), ArticulatedError> {
        let link_count = self.links.len();
        let slot = self
            .links
            .get_mut(link)
            .ok_or(ArticulatedError::InvalidLinkIndex { link, link_count })?;
        slot.set_joint_dynamics(dynamics)
    }

    /// Update the per-body gravity compensation fraction of `link` in place.
    pub fn set_link_gravcomp(
        &mut self,
        link: usize,
        body_gravcomp: f64,
    ) -> Result<(), ArticulatedError> {
        let link_count = self.links.len();
        let slot = self
            .links
            .get_mut(link)
            .ok_or(ArticulatedError::InvalidLinkIndex { link, link_count })?;
        slot.set_body_gravcomp(body_gravcomp)
    }

    /// Number of links, including fixed links.
    #[must_use]
    pub fn link_count(&self) -> usize {
        self.links.len()
    }

    /// Number of generalized position coordinates (`nq`).
    ///
    /// Matches [`Self::dof_count`] when the model contains only zero- and
    /// one-DoF joints; exceeds `dof_count` whenever [`JointKind::Ball`]
    /// (`+1` per joint) or [`JointKind::Free`] (`+1` per joint) is present.
    #[must_use]
    pub const fn qpos_count(&self) -> usize {
        self.qpos_count
    }

    /// Number of generalized velocity degrees of freedom (`nv`).
    #[must_use]
    pub const fn dof_count(&self) -> usize {
        self.dof_count
    }

    /// Starting generalized-position index (`qpos_adr`) for `link`, or `None`
    /// for a fixed joint or out-of-range link index.
    #[must_use]
    pub fn qpos_adr(&self, link: usize) -> Option<usize> {
        self.qpos_adr.get(link).copied().flatten()
    }

    /// Starting generalized-velocity index for `link`, or `None` for a fixed
    /// joint or out-of-range link index.
    #[must_use]
    pub fn dof_index(&self, link: usize) -> Option<usize> {
        self.dof_index.get(link).copied().flatten()
    }

    /// Starting generalized-velocity address (`dof_adr`) for `link` (alias of
    /// [`Self::dof_index`]).
    #[must_use]
    pub fn dof_adr(&self, link: usize) -> Option<usize> {
        self.dof_index(link)
    }

    /// Number of disjoint kinematic trees (root links with `parent == None`).
    #[must_use]
    pub const fn tree_count(&self) -> usize {
        self.tree_count
    }

    /// Zero-based kinematic tree index owning `link`, or `None` if out of range.
    #[must_use]
    pub fn tree_id(&self, link: usize) -> Option<usize> {
        self.tree_id.get(link).copied()
    }

    /// Root link index of the kinematic tree containing `link`, or `None` if
    /// out of range.
    #[must_use]
    pub fn root_id(&self, link: usize) -> Option<usize> {
        self.root_id.get(link).copied()
    }

    /// Whether the model contains any [`JointKind::Ball`] or [`JointKind::Free`] joint.
    #[must_use]
    pub const fn has_multi_dof_joints(&self) -> bool {
        self.has_multi_dof
    }

    /// Identity/zero reference configuration (`[1, 0, 0, 0]` for every `Ball`
    /// and `Free` quaternion, `0.0` for all other coordinates).
    #[must_use]
    pub fn neutral_qpos(&self) -> Vec<f64> {
        let mut qpos = vec![0.0; self.qpos_count];
        for (index, link) in self.links.iter().enumerate() {
            if let Some(adr) = self.qpos_adr[index] {
                match link.joint.kind() {
                    JointKind::Ball => qpos[adr] = 1.0,
                    JointKind::Free => qpos[adr + 3] = 1.0,
                    JointKind::Fixed
                    | JointKind::Revolute
                    | JointKind::Prismatic
                    | JointKind::Helical => {}
                }
            }
        }
        qpos
    }

    /// Reference spring configuration `qpos_spring` in compact generalized
    /// position order (`spring_ref` for scalar joints, canonical unit quaternion
    /// `spring_ref_quat` for `Ball`, `[translation, quat]` for `Free`).
    #[must_use]
    pub fn qpos_spring(&self) -> Vec<f64> {
        let mut qpos = vec![0.0; self.qpos_count];
        for (index, link) in self.links.iter().enumerate() {
            if let Some(adr) = self.qpos_adr[index] {
                let dyn_p = link.joint.dynamics;
                match link.joint.kind() {
                    JointKind::Fixed => {}
                    JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                        qpos[adr] = dyn_p.spring_ref();
                    }
                    JointKind::Ball => {
                        let q = dyn_p.spring_ref_quat();
                        qpos[adr..adr + 4].copy_from_slice(&[q.w, q.x, q.y, q.z]);
                    }
                    JointKind::Free => {
                        let t = dyn_p.spring_ref_translation();
                        let q = dyn_p.spring_ref_quat();
                        qpos[adr..adr + 3].copy_from_slice(&[t.x, t.y, t.z]);
                        qpos[adr + 3..adr + 7].copy_from_slice(&[q.w, q.x, q.y, q.z]);
                    }
                }
            }
        }
        qpos
    }

    /// Effective reflected rotor inertia (`armature + inherited_armature`) per
    /// velocity degree of freedom (length `dof_count`).
    #[must_use]
    pub fn dof_armature(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.dof_count];
        for (index, link) in self.links.iter().enumerate() {
            if let Some(va) = self.dof_index[index] {
                let arm = link.joint.effective_armature();
                for col in 0..link.joint.dof_count() {
                    out[va + col] = arm;
                }
            }
        }
        out
    }

    pub(super) fn link_qpos<'a>(&self, link: usize, position: &'a [f64]) -> &'a [f64] {
        match self.qpos_adr[link] {
            Some(start) => &position[start..start + self.links[link].joint.qpos_count()],
            None => &[],
        }
    }

    pub(super) fn link_qvel<'a>(&self, link: usize, velocity: &'a [f64]) -> &'a [f64] {
        match self.dof_index[link] {
            Some(start) => &velocity[start..start + self.links[link].joint.dof_count()],
            None => &[],
        }
    }

    /// Linear working-set claim for the articulated-body implementation.
    #[must_use]
    pub fn complexity(&self) -> DynamicsComplexity {
        DynamicsComplexity {
            links: self.links.len(),
            degrees_of_freedom: self.dof_count,
            dense_generalized_matrix_entries: 0,
            spatial_matrix_entries_per_link: 36,
        }
    }

    /// Linear working-set claim for the unconstrained free-floating solver.
    pub fn free_floating_complexity(
        &self,
    ) -> Result<FreeFloatingDynamicsComplexity, ArticulatedError> {
        if self.tree_count != 1 {
            return Err(ArticulatedError::MultipleTreesUnsupported {
                tree_count: self.tree_count,
            });
        }
        if self.links[0].joint.kind() != JointKind::Fixed {
            return Err(ArticulatedError::FloatingBaseRootJointNotFixed);
        }
        Ok(FreeFloatingDynamicsComplexity {
            tree: self.complexity(),
            base_degrees_of_freedom: 6,
            fixed_root_solve_matrix_entries: 36,
        })
    }

    fn validate_generalized(
        &self,
        field: &'static str,
        values: &[f64],
    ) -> Result<(), ArticulatedError> {
        require_len(field, values.len(), self.dof_count)?;
        validate_slice(values, field)
    }

    fn validate_qpos_manifold(
        &self,
        field: &'static str,
        position: &[f64],
    ) -> Result<(), ArticulatedError> {
        require_len(field, position.len(), self.qpos_count)?;
        validate_slice(position, field)?;
        if self.has_multi_dof {
            for (link_index, link) in self.links.iter().enumerate() {
                if let Some(adr) = self.qpos_adr[link_index] {
                    match link.joint.kind() {
                        JointKind::Ball => {
                            parse_unit_quaternion(link_index, &position[adr..adr + 4])?;
                        }
                        JointKind::Free => {
                            parse_unit_quaternion(link_index, &position[adr + 3..adr + 7])?;
                        }
                        JointKind::Fixed
                        | JointKind::Revolute
                        | JointKind::Prismatic
                        | JointKind::Helical => {}
                    }
                }
            }
        }
        Ok(())
    }

    fn validate_configuration(&self, position: &[f64]) -> Result<(), ArticulatedError> {
        self.validate_qpos_manifold("joint_position", position)?;
        for (link_index, link) in self.links.iter().enumerate() {
            if link.joint.dynamics.limit_policy().is_unilateral() {
                continue;
            }
            if link.joint.is_scalar()
                && let Some(adr) = self.qpos_adr[link_index]
                && let Some(limits) = link.joint.limits()
            {
                let value = position[adr];
                if value < limits.lower() || value > limits.upper() {
                    return Err(ArticulatedError::JointLimitViolation {
                        link: link_index,
                        value,
                        lower: limits.lower(),
                        upper: limits.upper(),
                    });
                }
            } else if link.joint.kind() == JointKind::Ball
                && let Some(adr) = self.qpos_adr[link_index]
                && let Some(max_angle) = link.joint.effective_ball_cone_limit()
            {
                let angle = parse_unit_quaternion(link_index, &position[adr..adr + 4])?
                    .log()
                    .angular
                    .norm();
                if angle > max_angle {
                    return Err(ArticulatedError::JointLimitViolation {
                        link: link_index,
                        value: angle,
                        lower: 0.0,
                        upper: max_angle,
                    });
                }
            }
        }
        Ok(())
    }

    fn validate_velocity(&self, velocity: &[f64]) -> Result<(), ArticulatedError> {
        self.validate_generalized("joint_velocity", velocity)?;
        for (link_index, link) in self.links.iter().enumerate() {
            if !self.strict_state_velocity_limits
                && link.joint.dynamics.limit_policy().is_unilateral()
            {
                continue;
            }
            if link.joint.is_scalar()
                && let Some(dof) = self.dof_index[link_index]
                && let Some(limits) = link.joint.limits()
            {
                let value = velocity[dof];
                if value.abs() > limits.velocity() {
                    return Err(ArticulatedError::JointVelocityLimitViolation {
                        link: link_index,
                        value,
                        maximum: limits.velocity(),
                    });
                }
            }
        }
        Ok(())
    }

    /// Admit actual internal actuator efforts in compact generalized-velocity order.
    ///
    /// Coupled consumers include their spring/damper/controller contributions
    /// here, preserving the same finite and declared-effort limits as ABA.
    /// External wrenches, gravity, inertia columns and momentum are different
    /// quantities and must not be compared with actuator effort limits.
    pub fn validate_applied_effort(&self, effort: &[f64]) -> Result<(), ArticulatedError> {
        self.validate_generalized("generalized_force", effort)?;
        for (link_index, link) in self.links.iter().enumerate() {
            if link.joint.is_scalar()
                && let Some(dof) = self.dof_index[link_index]
                && let Some(limits) = link.joint.limits()
            {
                let value = effort[dof];
                if value.abs() > limits.effort() {
                    return Err(ArticulatedError::JointEffortLimitViolation {
                        link: link_index,
                        value,
                        maximum: limits.effort(),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Complexity metadata surfaced to browser and optimizer policy layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DynamicsComplexity {
    /// Number of links traversed by each recursion.
    pub links: usize,
    /// Number of scalar joints.
    pub degrees_of_freedom: usize,
    /// Dense generalized mass-matrix entries allocated by this lane (zero).
    pub dense_generalized_matrix_entries: usize,
    /// Fixed-size spatial inertia entries retained per link.
    pub spatial_matrix_entries_per_link: usize,
}

/// Complexity metadata for unconstrained free-floating articulated dynamics.
///
/// The only dense solve is one fixed-size 6×6 root system. No matrix whose
/// extent grows with the generalized-coordinate count is formed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FreeFloatingDynamicsComplexity {
    /// Shared linear tree-pass metadata.
    pub tree: DynamicsComplexity,
    /// Unactuated base coordinates solved at the root.
    pub base_degrees_of_freedom: usize,
    /// Entries in the single fixed-size root articulated-inertia solve.
    pub fixed_root_solve_matrix_entries: usize,
}

/// Prescribed motion of the frame above the model root.
///
/// This is a fixed or externally driven base boundary. The articulated solver
/// using this input does not infer the base acceleration or solve free-floating
/// equilibrium; use [`free_floating_forward_dynamics`] for that distinct
/// boundary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaseState {
    /// Pose mapping base coordinates into world coordinates.
    pub world_from_base: Se3,
    /// Base twist expressed in base coordinates.
    pub twist_body: Twist,
    /// Prescribed non-gravity base acceleration in base coordinates.
    ///
    /// Dynamics subtract world gravity, expressed in the base frame, from
    /// this value to form Featherstone's root acceleration boundary.
    pub acceleration_body: Twist,
}

impl BaseState {
    /// A stationary base at a declared world pose.
    #[must_use]
    pub fn stationary(world_from_base: Se3) -> Self {
        Self {
            world_from_base,
            twist_body: Twist::zero(),
            acceleration_body: Twist::zero(),
        }
    }

    /// Construct an externally prescribed base motion boundary.
    #[must_use]
    pub const fn prescribed(
        world_from_base: Se3,
        twist_body: Twist,
        acceleration_body: Twist,
    ) -> Self {
        Self {
            world_from_base,
            twist_body,
            acceleration_body,
        }
    }
}

/// Pose and body twist of an unconstrained six-DoF frame above the model root.
///
/// This record reuses the canonical `fs-ga` pose and twist owners. It contains
/// no acceleration because [`free_floating_forward_dynamics`] solves that
/// quantity from force balance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreeFloatingBaseState {
    /// Pose mapping floating-base coordinates into world coordinates.
    pub world_from_base: Se3,
    /// Floating-base twist expressed in base coordinates.
    pub twist_body: Twist,
}

impl FreeFloatingBaseState {
    /// Construct a free-floating base state from canonical `fs-ga` values.
    #[must_use]
    pub const fn new(world_from_base: Se3, twist_body: Twist) -> Self {
        Self {
            world_from_base,
            twist_body,
        }
    }

    /// A stationary free-floating base at a declared world pose.
    #[must_use]
    pub fn stationary(world_from_base: Se3) -> Self {
        Self::new(world_from_base, Twist::zero())
    }
}

/// Complete forward-kinematics receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct Kinematics {
    /// World-from-link poses in model order.
    pub world_from_link: Vec<Se3>,
    /// Body-coordinate link twists in model order.
    pub body_twist: Vec<Twist>,
}

/// Recursive inverse-dynamics receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct InverseDynamics {
    /// Generalized forces in compact joint order.
    pub generalized_force: Vec<f64>,
    /// Gravity-shifted Featherstone spatial accelerations in link coordinates.
    /// These are not Cartesian point accelerations. [`Self::prepare_point_motion`]
    /// restores the original gravity and applies the moving-frame conversion.
    pub body_acceleration: Vec<Twist>,
    /// Net body-coordinate wrenches propagated through each link.
    pub body_wrench: Vec<Wrench>,
}

/// Articulated-body forward-dynamics receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct ForwardDynamics {
    /// Generalized accelerations in compact joint order.
    pub generalized_acceleration: Vec<f64>,
    /// Gravity-shifted Featherstone spatial accelerations in link coordinates.
    /// Use [`Self::prepare_point_motion`] with the original gravity and matching
    /// kinematics for physical Cartesian material-point acceleration.
    pub body_acceleration: Vec<Twist>,
}

impl ForwardDynamics {
    fn new(model: &ArticulatedModel) -> Self {
        Self {
            generalized_acceleration: vec![0.0; model.dof_count()],
            body_acceleration: vec![Twist::zero(); model.link_count()],
        }
    }
}

/// Unconstrained free-flight articulated-body forward-dynamics receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct FreeFloatingForwardDynamics {
    /// Featherstone spatial acceleration of the floating base, in base
    /// coordinates. Uniform gravity is included rather than hidden in an
    /// apparent-acceleration convention.
    ///
    /// Its linear component is not the ordinary Cartesian acceleration of the
    /// base origin when the base twist is nonzero. Use
    /// [`origin_linear_acceleration_body`] for that conversion.
    pub base_spatial_acceleration_body: Twist,
    /// Actuated generalized accelerations in compact scalar-joint order.
    pub generalized_acceleration: Vec<f64>,
    /// Featherstone spatial acceleration of every retained link, expressed in
    /// that link's body coordinates. Convert each linear component with
    /// [`origin_linear_acceleration_body`] and the corresponding body twist
    /// before integrating a Cartesian origin velocity. Alternatively,
    /// [`Self::prepare_point_motion`] handles physical link-point observations
    /// without adding gravity a second time.
    pub body_spatial_acceleration: Vec<Twist>,
}

/// Momentum and kinetic energy of all links, including the freely moving base.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArticulatedMomentum {
    /// Sum of link linear momenta in world coordinates, in kg m/s.
    pub linear_momentum_world: Vec3,
    /// Sum of spin and orbital momenta about the world origin, in kg m²/s.
    pub angular_momentum_world: Vec3,
    /// Total link kinetic energy, in joules.
    pub kinetic_energy: f64,
}

/// Atomic velocity change under specified external and internal impulses.
///
/// Positions and poses are unchanged. This is the inertial response to an
/// admitted impulse, not a contact, restitution, or friction law.
#[derive(Debug, Clone, PartialEq)]
pub struct FreeFloatingImpulseResponse {
    /// Unchanged base pose with its updated body-coordinate twist.
    pub base_after: FreeFloatingBaseState,
    /// Updated joint velocities in compact scalar-joint order.
    pub joint_velocity_after: Vec<f64>,
    /// Physical momentum and kinetic energy before the event.
    pub momentum_before: ArticulatedMomentum,
    /// Physical momentum and kinetic energy after the event.
    pub momentum_after: ArticulatedMomentum,
    /// Actual linear-momentum increment, evaluated from returned link velocities
    /// at the fixed configuration rather than subtracting whole-tree totals.
    pub linear_momentum_change_world: Vec3,
    /// Actual angular-momentum increment about the unchanged world origin.
    pub angular_momentum_change_world: Vec3,
    /// Actual polarized kinetic-energy increment, retaining small impulse work
    /// alongside a large unchanged common translation.
    pub kinetic_energy_change: f64,
    /// Sum of external linear impulses, in world coordinates, in N s.
    pub external_linear_impulse_world: Vec3,
    /// Sum of external angular impulses about the world origin, in N m s.
    pub external_angular_impulse_world: Vec3,
    /// External spatial and internal joint impulses paired with midpoint
    /// velocities, in joules. Internal actuation can supply positive work.
    pub impulse_work: f64,
    /// Actual kinetic-energy change minus impulse work, in joules.
    pub kinetic_work_residual: f64,
    pub(crate) kinetic_change: MomentumWork,
    pub(crate) work: MomentumWork,
}

impl FreeFloatingImpulseResponse {
    /// Original full-inertia endpoint change before diagnostic rounding, in J.
    /// Use this when combining an event with other storage or source accounts.
    #[must_use]
    pub fn retained_kinetic_energy_change_j(&self) -> Dd {
        self.kinetic_change.total()
    }

    /// Original applied impulses paired with actual mean endpoint rates, in J.
    /// This is independently evaluated, not inferred from kinetic storage.
    #[must_use]
    pub fn retained_impulse_work_j(&self) -> Dd {
        self.work.total()
    }
}

/// Convert a body-coordinate Featherstone spatial acceleration into the
/// ordinary Cartesian acceleration of that frame's origin, expressed in the
/// same body coordinates.
///
/// For body twist `[omega, v]` and spatial acceleration `[alpha, a]`, the
/// origin acceleration is `a + omega x v`. This explicit boundary prevents a
/// time integrator from treating the spatial acceleration's linear coordinate
/// as an ordinary vector derivative.
pub fn origin_linear_acceleration_body(
    spatial_acceleration_body: Twist,
    body_twist: Twist,
) -> Result<Vec3, ArticulatedError> {
    validate_twist(
        spatial_acceleration_body,
        "origin_linear_acceleration.spatial_acceleration_body",
    )?;
    validate_twist(body_twist, "origin_linear_acceleration.body_twist")?;
    let acceleration =
        spatial_acceleration_body.linear + body_twist.angular.cross(body_twist.linear);
    validate_vec3(acceleration, "origin_linear_acceleration.result")?;
    Ok(acceleration)
}

/// Compute root-first poses and body-coordinate twists.
pub fn forward_kinematics(
    model: &ArticulatedModel,
    base: BaseState,
    joint_position: &[f64],
    joint_velocity: &[f64],
) -> Result<Kinematics, ArticulatedError> {
    let mut output = Kinematics {
        world_from_link: vec![Se3::identity(); model.link_count()],
        body_twist: vec![Twist::zero(); model.link_count()],
    };
    forward_kinematics_scratch(model, base, joint_position, joint_velocity, &mut output)?;
    Ok(output)
}

fn forward_kinematics_scratch(
    model: &ArticulatedModel,
    base: BaseState,
    joint_position: &[f64],
    joint_velocity: &[f64],
    output: &mut Kinematics,
) -> Result<(), ArticulatedError> {
    model.validate_configuration(joint_position)?;
    model.validate_velocity(joint_velocity)?;
    validate_twist(base.twist_body, "base.twist_body")?;
    validate_twist(base.acceleration_body, "base.acceleration_body")?;

    let base_is_identity = classify_se3_exact(base.world_from_base) == LinkFrameKind::Identity;
    let base_twist_zero = twist_is_exact_zero(base.twist_body);

    let poses = &mut output.world_from_link;
    let velocities = &mut output.body_twist;
    for (link_index, link) in model.links.iter().enumerate() {
        let frame_kind = model.link_frame_kind[link_index];
        let nv = link.joint.dof_count();
        let (parent_from_child, joint_velocity_body) = if nv == 0 {
            (link.parent_from_child_zero, Twist::zero())
        } else if nv == 1 {
            let coordinate = model.qpos_adr[link_index].map_or(0.0, |adr| joint_position[adr]);
            let rate = model.dof_index[link_index].map_or(0.0, |dof| joint_velocity[dof]);
            let pfc = if coordinate == 0.0 {
                link.parent_from_child_zero
            } else {
                compose_static_frame(
                    frame_kind,
                    link.parent_from_child_zero,
                    link.joint.motion(coordinate)?,
                )?
            };
            (pfc, link.joint.motion_subspace().scale(rate))
        } else {
            let q_slice = model.link_qpos(link_index, joint_position);
            let v_slice = model.link_qvel(link_index, joint_velocity);
            let (joint_motion, subspace) =
                link.joint.eval_pose_and_subspace(link_index, q_slice)?;
            let (v_j, _) = link.joint.velocity_and_bias(&subspace, v_slice);
            let pfc = compose_static_frame(frame_kind, link.parent_from_child_zero, joint_motion)?;
            (pfc, v_j)
        };

        let (pose, velocity) = match link.parent {
            Some(parent) => {
                let pose = if classify_se3_exact(parent_from_child) == LinkFrameKind::Identity {
                    poses[parent]
                } else {
                    poses[parent].compose(parent_from_child)?
                };
                let parent_v = velocities[parent];
                let vel = if twist_is_exact_zero(parent_v) {
                    joint_velocity_body
                } else {
                    apply_inv_adjoint_twist_fast(parent_from_child, parent_v)?
                        .plus(joint_velocity_body)
                };
                (pose, vel)
            }
            None => {
                let pose = if base_is_identity {
                    parent_from_child
                } else if classify_se3_exact(parent_from_child) == LinkFrameKind::Identity {
                    base.world_from_base
                } else {
                    base.world_from_base.compose(parent_from_child)?
                };
                let vel = if base_twist_zero {
                    joint_velocity_body
                } else {
                    apply_inv_adjoint_twist_fast(parent_from_child, base.twist_body)?
                        .plus(joint_velocity_body)
                };
                (pose, vel)
            }
        };
        validate_twist(velocity, "forward_kinematics.body_twist")?;
        poses[link_index] = pose;
        velocities[link_index] = velocity;
    }
    Ok(())
}

/// Recursive Newton-Euler inverse dynamics for zero- and one-DoF trees.
///
/// `external_body_wrench` is expressed in each link's body coordinates and is
/// subtracted from the wrench the actuators must supply. Gravity is supplied in
/// world coordinates. The base pose and twist are known; floating-base
/// equilibrium and non-gravity base acceleration are intentionally separate
/// solve inputs.
pub fn inverse_dynamics(
    model: &ArticulatedModel,
    base: BaseState,
    joint_position: &[f64],
    joint_velocity: &[f64],
    joint_acceleration: &[f64],
    gravity_world: Vec3,
    external_body_wrench: &[Wrench],
) -> Result<InverseDynamics, ArticulatedError> {
    let links = model.link_count();
    let mut output = InverseDynamics {
        generalized_force: vec![0.0; model.dof_count()],
        body_acceleration: vec![Twist::zero(); links],
        body_wrench: vec![Wrench::default(); links],
    };
    inverse_dynamics_scratch(
        model,
        base,
        joint_position,
        joint_velocity,
        joint_acceleration,
        gravity_world,
        external_body_wrench,
        &mut vec![Mat6::zero(); links],
        &mut vec![Twist::zero(); links],
        &mut output,
    )?;
    Ok(output)
}

#[allow(clippy::too_many_arguments)]
fn inverse_dynamics_scratch(
    model: &ArticulatedModel,
    base: BaseState,
    joint_position: &[f64],
    joint_velocity: &[f64],
    joint_acceleration: &[f64],
    gravity_world: Vec3,
    external_body_wrench: &[Wrench],
    transforms: &mut [Mat6],
    velocity: &mut [Twist],
    output: &mut InverseDynamics,
) -> Result<(), ArticulatedError> {
    model.validate_configuration(joint_position)?;
    model.validate_velocity(joint_velocity)?;
    model.validate_generalized("joint_acceleration", joint_acceleration)?;
    require_len(
        "external_body_wrench",
        external_body_wrench.len(),
        model.link_count(),
    )?;
    validate_vec3(gravity_world, "gravity_world")?;
    validate_twist(base.twist_body, "base.twist_body")?;
    validate_twist(base.acceleration_body, "base.acceleration_body")?;
    for wrench in external_body_wrench {
        validate_wrench(*wrench, "external_body_wrench")?;
    }

    let link_count = model.link_count();
    let acceleration = &mut output.body_acceleration;
    let wrench = &mut output.body_wrench;

    let gravity_base = base
        .world_from_base
        .rotation()
        .inverse()
        .rotate(gravity_world)?;
    let base_acceleration = base.acceleration_body.plus(Twist::new(
        Vec3::new(0.0, 0.0, 0.0),
        gravity_base.scale(-1.0),
    ));
    validate_twist(base_acceleration, "inverse_dynamics.base_acceleration")?;

    for (link_index, link) in model.links.iter().enumerate() {
        let nv = link.joint.dof_count();
        let (parent_velocity, parent_acceleration) = match link.parent {
            Some(parent) => (velocity[parent], acceleration[parent]),
            None => (base.twist_body, base_acceleration),
        };
        if nv <= 1 {
            let coordinate = model.qpos_adr[link_index].map_or(0.0, |index| joint_position[index]);
            let dof = model.dof_index[link_index];
            let rate = dof.map_or(0.0, |index| joint_velocity[index]);
            let rate_dot = dof.map_or(0.0, |index| joint_acceleration[index]);
            let parent_from_child = link
                .parent_from_child_zero
                .compose(link.joint.motion(coordinate)?)?;
            let x_up = parent_from_child.inverse()?.adjoint();
            transforms[link_index] = x_up;
            let subspace = link.joint.motion_subspace();
            let joint_velocity_body = subspace.scale(rate);
            velocity[link_index] = x_up.apply_twist(parent_velocity).plus(joint_velocity_body);
            acceleration[link_index] = x_up
                .apply_twist(parent_acceleration)
                .plus(subspace.scale(rate_dot))
                .plus(velocity[link_index].bracket(joint_velocity_body));
        } else {
            let q_slice = model.link_qpos(link_index, joint_position);
            let v_slice = model.link_qvel(link_index, joint_velocity);
            let a_slice = model.link_qvel(link_index, joint_acceleration);
            let (joint_motion, subspace) =
                link.joint.eval_pose_and_subspace(link_index, q_slice)?;
            let parent_from_child = link.parent_from_child_zero.compose(joint_motion)?;
            let x_up = parent_from_child.inverse()?.adjoint();
            transforms[link_index] = x_up;
            let (joint_velocity_body, sdot_v) = link.joint.velocity_and_bias(&subspace, v_slice);
            let mut s_qacc = Twist::zero();
            for col in 0..subspace.nv {
                s_qacc = s_qacc.plus(subspace.cols[col].scale(a_slice[col]));
            }
            velocity[link_index] = x_up.apply_twist(parent_velocity).plus(joint_velocity_body);
            acceleration[link_index] = x_up
                .apply_twist(parent_acceleration)
                .plus(s_qacc)
                .plus(velocity[link_index].bracket(joint_velocity_body))
                .plus(sdot_v);
        }
        validate_twist(velocity[link_index], "inverse_dynamics.body_velocity")?;
        validate_twist(
            acceleration[link_index],
            "inverse_dynamics.body_acceleration",
        )?;
        wrench[link_index] = wrench_minus(
            wrench_plus(
                link.inertia.momentum(acceleration[link_index])?,
                link.inertia.velocity_bias(velocity[link_index])?,
            ),
            external_body_wrench[link_index],
        );
        validate_wrench(wrench[link_index], "inverse_dynamics.body_wrench")?;
    }

    let generalized_force = &mut output.generalized_force;
    for link_index in (0..link_count).rev() {
        if let Some(dof) = model.dof_index[link_index] {
            let joint = model.links[link_index].joint;
            let armature = joint.effective_armature();
            if joint.is_scalar() {
                let mut tau = wrench[link_index].pairing(joint.motion_subspace());
                if armature > 0.0 {
                    tau += armature * joint_acceleration[dof];
                }
                generalized_force[dof] = tau;
            } else {
                let q_slice = model.link_qpos(link_index, joint_position);
                let subspace = joint.subspace_at(link_index, q_slice)?;
                for col in 0..subspace.nv {
                    let mut tau = wrench[link_index].pairing(subspace.cols[col]);
                    if armature > 0.0 {
                        tau += armature * joint_acceleration[dof + col];
                    }
                    generalized_force[dof + col] = tau;
                }
            }
        }
        if let Some(parent) = model.links[link_index].parent {
            let parent_wrench = transforms[link_index]
                .transpose()
                .apply_wrench(wrench[link_index]);
            wrench[parent] = wrench_plus(wrench[parent], parent_wrench);
            validate_wrench(wrench[parent], "inverse_dynamics.propagated_wrench")?;
        }
    }
    validate_slice(generalized_force, "inverse_dynamics.generalized_force")?;
    Ok(())
}

/// Featherstone articulated-body forward dynamics in linear time and storage.
///
/// This implementation never forms or factors a dense generalized mass
/// matrix. Every link contributes one fixed 6×6 articulated inertia and a
/// bounded set of six-vectors.
pub fn forward_dynamics(
    model: &ArticulatedModel,
    base: BaseState,
    joint_position: &[f64],
    joint_velocity: &[f64],
    generalized_force: &[f64],
    gravity_world: Vec3,
    external_body_wrench: &[Wrench],
) -> Result<ForwardDynamics, ArticulatedError> {
    let mut pass = ArticulatedBodyPass::new(model, false);
    let mut output = ForwardDynamics::new(model);
    forward_dynamics_scratch(
        model,
        base,
        joint_position,
        joint_velocity,
        generalized_force,
        gravity_world,
        external_body_wrench,
        &mut pass,
        &mut output,
    )?;
    Ok(output)
}

#[allow(clippy::too_many_arguments)]
fn forward_dynamics_scratch(
    model: &ArticulatedModel,
    base: BaseState,
    joint_position: &[f64],
    joint_velocity: &[f64],
    generalized_force: &[f64],
    gravity_world: Vec3,
    external_body_wrench: &[Wrench],
    pass: &mut ArticulatedBodyPass,
    output: &mut ForwardDynamics,
) -> Result<(), ArticulatedError> {
    validate_forward_dynamics_header(
        model,
        base.twist_body,
        joint_position,
        joint_velocity,
        generalized_force,
        gravity_world,
        external_body_wrench,
    )?;
    validate_twist(base.acceleration_body, "base.acceleration_body")?;
    validate_external_wrenches(external_body_wrench)?;
    articulated_body_pass_into(
        model,
        base.twist_body,
        joint_position,
        joint_velocity,
        generalized_force,
        external_body_wrench,
        None,
        false,
        PRESCRIBED_ABA_FIELDS,
        pass,
    )?;

    let gravity_base = base
        .world_from_base
        .rotation()
        .inverse()
        .rotate(gravity_world)?;
    let base_acceleration = base.acceleration_body.plus(Twist::new(
        Vec3::new(0.0, 0.0, 0.0),
        gravity_base.scale(-1.0),
    ));
    validate_twist(base_acceleration, "forward_dynamics.base_acceleration")?;
    propagate_aba_accelerations_into(
        model,
        pass,
        base_acceleration,
        "forward_dynamics.generalized_acceleration",
        "forward_dynamics.body_acceleration",
        output,
    )
}

#[allow(clippy::too_many_arguments)]
fn forward_dynamics_unclamped_into(
    model: &ArticulatedModel,
    base: BaseState,
    joint_position: &[f64],
    joint_velocity: &[f64],
    total_generalized_force: &[f64],
    gravity_world: Vec3,
    external_body_wrench: &[Wrench],
    pass: &mut ArticulatedBodyPass,
    output: &mut ForwardDynamics,
) -> Result<(), ArticulatedError> {
    model.validate_configuration(joint_position)?;
    model.validate_velocity(joint_velocity)?;
    model.validate_generalized("generalized_force", total_generalized_force)?;
    require_len(
        "external_body_wrench",
        external_body_wrench.len(),
        model.link_count(),
    )?;
    validate_vec3(gravity_world, "gravity_world")?;
    validate_twist(base.twist_body, "base.twist_body")?;
    validate_twist(base.acceleration_body, "base.acceleration_body")?;
    validate_external_wrenches(external_body_wrench)?;
    articulated_body_pass_into(
        model,
        base.twist_body,
        joint_position,
        joint_velocity,
        total_generalized_force,
        external_body_wrench,
        None,
        false,
        PRESCRIBED_ABA_FIELDS,
        pass,
    )?;

    let gravity_base = base
        .world_from_base
        .rotation()
        .inverse()
        .rotate(gravity_world)?;
    let base_acceleration = base.acceleration_body.plus(Twist::new(
        Vec3::new(0.0, 0.0, 0.0),
        gravity_base.scale(-1.0),
    ));
    validate_twist(base_acceleration, "forward_dynamics.base_acceleration")?;
    propagate_aba_accelerations_into(
        model,
        pass,
        base_acceleration,
        "forward_dynamics.generalized_acceleration",
        "forward_dynamics.body_acceleration",
        output,
    )
}

/// Conjugate joint momentum `p = M(q) qdot` for a stationary prescribed base.
///
/// The existing RNEA recursion applies the generalized mass operator with zero
/// bias velocity, gravity and external load. No dense matrix is formed. Actual
/// position/rate limits are admitted before evaluation; momentum is not an
/// actuator force and is never compared with an effort limit. A moving base
/// requires its additional affine momentum contribution and is outside this API.
pub fn stationary_base_joint_momentum(
    model: &ArticulatedModel,
    joint_position: &[f64],
    joint_velocity: &[f64],
) -> Result<Vec<f64>, ArticulatedError> {
    model.validate_configuration(joint_position)?;
    model.validate_velocity(joint_velocity)?;
    let zero = vec![0.0; model.dof_count()];
    let external = vec![Wrench::default(); model.link_count()];
    Ok(inverse_dynamics(
        model,
        BaseState::stationary(Se3::identity()),
        joint_position,
        &zero,
        joint_velocity,
        Vec3::default(),
        &external,
    )?
    .generalized_force)
}

/// Recover `qdot = M(q)^-1 p` through the existing linear-storage ABA recursion.
///
/// This is the stationary-base inverse mass action, not an applied-force solve.
/// Momentum has units N s for a prismatic coordinate and N m s for a revolute
/// coordinate. Joint position and resulting velocity limits still apply. The
/// recursion's physical-inertia/singularity and finite-output checks remain in
/// force; no joint limit is edited and no fictitious impulse is applied.
pub fn stationary_base_joint_velocity(
    model: &ArticulatedModel,
    joint_position: &[f64],
    joint_momentum: &[f64],
) -> Result<Vec<f64>, ArticulatedError> {
    model.validate_configuration(joint_position)?;
    model.validate_generalized("joint_momentum", joint_momentum)?;
    let zero = vec![0.0; model.dof_count()];
    let external = vec![Wrench::default(); model.link_count()];
    let pass = articulated_body_pass(
        model,
        Twist::zero(),
        joint_position,
        &zero,
        joint_momentum,
        &external,
        None,
        false,
        PRESCRIBED_ABA_FIELDS,
    )?;
    let (velocity, _) = propagate_aba_accelerations(
        model,
        &pass,
        Twist::zero(),
        "joint_velocity_from_momentum",
        "body_velocity_from_momentum",
    )?;
    model.validate_velocity(&velocity)?;
    Ok(velocity)
}

/// Featherstone articulated-body forward dynamics with a physical free base.
///
/// The six base coordinates are unactuated and solved together with the scalar
/// joint accelerations. Gravity is a physical uniform body force in this API,
/// so the returned base and link accelerations are inertial-frame physical
/// accelerations expressed in their respective body coordinates.
///
/// This is unconstrained free flight. It does not impose support, contact,
/// impact, friction, or ground reaction forces, and it does not synthesize
/// controller effort or advance the state in time.
///
/// # Errors
/// Refuses invalid dimensions, limits, non-finite input or derived state, a
/// non-fixed root joint, scalar articulated-inertia singularity, or a singular
/// or ill-conditioned fixed-size root system.
pub fn free_floating_forward_dynamics(
    model: &ArticulatedModel,
    base: FreeFloatingBaseState,
    joint_position: &[f64],
    joint_velocity: &[f64],
    generalized_force: &[f64],
    gravity_world: Vec3,
    external_body_wrench: &[Wrench],
) -> Result<FreeFloatingForwardDynamics, ArticulatedError> {
    let mut pass = ArticulatedBodyPass::new(model, true);
    let mut output = ForwardDynamics::new(model);
    let base_spatial_acceleration_body = free_floating_forward_dynamics_scratch(
        model,
        base,
        joint_position,
        joint_velocity,
        generalized_force,
        gravity_world,
        external_body_wrench,
        &mut pass,
        &mut output,
    )?;
    Ok(FreeFloatingForwardDynamics {
        base_spatial_acceleration_body,
        generalized_acceleration: output.generalized_acceleration,
        body_spatial_acceleration: output.body_acceleration,
    })
}

#[allow(clippy::too_many_arguments)]
fn free_floating_forward_dynamics_scratch(
    model: &ArticulatedModel,
    base: FreeFloatingBaseState,
    joint_position: &[f64],
    joint_velocity: &[f64],
    generalized_force: &[f64],
    gravity_world: Vec3,
    external_body_wrench: &[Wrench],
    pass: &mut ArticulatedBodyPass,
    output: &mut ForwardDynamics,
) -> Result<Twist, ArticulatedError> {
    validate_forward_dynamics_header(
        model,
        base.twist_body,
        joint_position,
        joint_velocity,
        generalized_force,
        gravity_world,
        external_body_wrench,
    )?;
    validate_external_wrenches(external_body_wrench)?;
    model.free_floating_complexity()?;

    let gravity_base = base
        .world_from_base
        .rotation()
        .inverse()
        .rotate(gravity_world)?;
    let gravity_acceleration_base = Twist::new(Vec3::new(0.0, 0.0, 0.0), gravity_base);
    articulated_body_pass_into(
        model,
        base.twist_body,
        joint_position,
        joint_velocity,
        generalized_force,
        external_body_wrench,
        Some(gravity_acceleration_base),
        true,
        FREE_FLOATING_ABA_FIELDS,
        pass,
    )?;
    let base_spatial_acceleration_body = solve_floating_base_system(
        &pass.base_articulated_inertia,
        wrench_from_array(scale6(pass.base_articulated_bias.to_array(), -1.0)),
    )?;
    validate_twist(
        base_spatial_acceleration_body,
        "free_floating_forward_dynamics.base_acceleration",
    )?;
    propagate_aba_accelerations_into(
        model,
        pass,
        base_spatial_acceleration_body,
        "free_floating_forward_dynamics.generalized_acceleration",
        "free_floating_forward_dynamics.body_acceleration",
        output,
    )?;
    Ok(base_spatial_acceleration_body)
}

/// Total physical momentum and energy of a free-floating articulated tree.
///
/// Angular momentum includes each link's spin, centre-of-mass offset, and
/// orbital momentum about the world origin. Internal joint motion is included;
/// summing only base inertia and twist would omit the links' reaction momentum.
pub fn free_floating_momentum(
    model: &ArticulatedModel,
    base: FreeFloatingBaseState,
    joint_position: &[f64],
    joint_velocity: &[f64],
) -> Result<ArticulatedMomentum, ArticulatedError> {
    model.free_floating_complexity()?;
    let kinematics = forward_kinematics(
        model,
        BaseState::prescribed(base.world_from_base, base.twist_body, Twist::zero()),
        joint_position,
        joint_velocity,
    )?;
    momentum_from_kinematics(model, &kinematics)
}

/// Physical momentum and kinetic energy of one disjoint kinematic tree in a
/// forest, accumulated in double-double precision.
///
/// # Errors
/// Refuses out-of-range `tree_id` or invalid configuration/velocity/kinematics.
pub fn tree_momentum(
    model: &ArticulatedModel,
    base: BaseState,
    joint_position: &[f64],
    joint_velocity: &[f64],
    tree_id: usize,
) -> Result<ArticulatedMomentum, ArticulatedError> {
    if tree_id >= model.tree_count {
        return Err(ArticulatedError::InvalidTreeIndex {
            tree: tree_id,
            tree_count: model.tree_count,
        });
    }
    let kinematics = forward_kinematics(model, base, joint_position, joint_velocity)?;
    tree_momentum_from_kinematics(model, &kinematics, tree_id)
}

/// Physical momentum and kinetic energy of one kinematic tree extracted from a
/// precomputed [`Kinematics`] receipt.
///
/// # Errors
/// Refuses out-of-range `tree_id`, mismatched receipt lengths, or non-finite values.
pub fn tree_momentum_from_kinematics(
    model: &ArticulatedModel,
    kinematics: &Kinematics,
    tree_id: usize,
) -> Result<ArticulatedMomentum, ArticulatedError> {
    if tree_id >= model.tree_count {
        return Err(ArticulatedError::InvalidTreeIndex {
            tree: tree_id,
            tree_count: model.tree_count,
        });
    }
    require_len(
        "kinematics.world_from_link",
        kinematics.world_from_link.len(),
        model.link_count(),
    )?;
    require_len(
        "kinematics.body_twist",
        kinematics.body_twist.len(),
        model.link_count(),
    )?;
    accumulate_momentum(model, kinematics, Some(tree_id))
}

pub(crate) fn momentum_from_kinematics(
    model: &ArticulatedModel,
    kinematics: &Kinematics,
) -> Result<ArticulatedMomentum, ArticulatedError> {
    accumulate_momentum(model, kinematics, None)
}

fn accumulate_momentum(
    model: &ArticulatedModel,
    kinematics: &Kinematics,
    tree_filter: Option<usize>,
) -> Result<ArticulatedMomentum, ArticulatedError> {
    let mut linear = [Dd::ZERO; 3];
    let mut angular = [Dd::ZERO; 3];
    let mut kinetic_energy = Dd::ZERO;
    for (index, link) in model.links.iter().enumerate() {
        if let Some(target_tree) = tree_filter
            && model.tree_id[index] != target_tree
        {
            continue;
        }
        let velocity = kinematics.body_twist[index];
        let center = link.inertia.center_of_mass;
        let linear_body =
            (velocity.linear + velocity.angular.cross(center)).scale(link.inertia.mass);
        let spin_body = link.inertia.inertia_com.apply(velocity.angular);
        let pose = kinematics.world_from_link[index];
        let linear_world = pose.rotation().rotate(linear_body)?;
        for (sum, value) in linear
            .iter_mut()
            .zip([linear_world.x, linear_world.y, linear_world.z])
        {
            *sum = *sum + Dd::from_f64(value);
        }
        // A large counter-moving link or orbital term must not erase the
        // momentum of another link or its independent central spin.
        for moment in [
            pose.rotation().rotate(spin_body)?,
            pose.rotation().rotate(center.cross(linear_body))?,
            pose.translation().cross(linear_world),
        ] {
            for (sum, value) in angular.iter_mut().zip([moment.x, moment.y, moment.z]) {
                *sum = *sum + Dd::from_f64(value);
            }
        }
        kinetic_energy = kinetic_energy + Dd::from_f64(link.inertia.kinetic_energy(velocity)?);
        ensure_finite_scalar(
            kinetic_energy.to_f64(),
            "free_floating_momentum.kinetic_energy",
            index,
        )?;
    }
    let linear_momentum_world =
        Vec3::new(linear[0].to_f64(), linear[1].to_f64(), linear[2].to_f64());
    let angular_momentum_world = Vec3::new(
        angular[0].to_f64(),
        angular[1].to_f64(),
        angular[2].to_f64(),
    );
    validate_vec3(linear_momentum_world, "free_floating_momentum.linear")?;
    validate_vec3(angular_momentum_world, "free_floating_momentum.angular")?;
    Ok(ArticulatedMomentum {
        linear_momentum_world,
        angular_momentum_world,
        kinetic_energy: kinetic_energy.to_f64(),
    })
}

/// Fixed-configuration increment from actual endpoint kinematics. Evaluating
/// the quadratic energy difference at link COMs avoids both unchanged kinetic
/// energy and cancellation between reference-origin rotational/orbital terms.
fn momentum_increment_from_kinematics(
    model: &ArticulatedModel,
    before: &Kinematics,
    after: &Kinematics,
) -> Result<(ArticulatedMomentum, MomentumWork), ArticulatedError> {
    let mut linear = [Dd::ZERO; 3];
    let mut angular = [Dd::ZERO; 3];
    let mut energy = MomentumWork::default();
    for (index, link) in model.links.iter().enumerate() {
        let old = before.body_twist[index];
        let new = after.body_twist[index];
        let delta = Twist::new(new.angular - old.angular, new.linear - old.linear);
        let center = link.inertia.center_of_mass;
        let delta_center = delta.linear + delta.angular.cross(center);
        let delta_linear_body = delta_center.scale(link.inertia.mass);
        let delta_spin_body = link.inertia.inertia_com.apply(delta.angular);
        let pose = before.world_from_link[index];
        let delta_linear_world = pose.rotation().rotate(delta_linear_body)?;
        for (sum, value) in linear.iter_mut().zip([
            delta_linear_world.x,
            delta_linear_world.y,
            delta_linear_world.z,
        ]) {
            *sum = *sum + Dd::from_f64(value);
        }
        // Accumulate spin, COM moment and world-origin orbital moment
        // separately: combining them first can discard a small spin change.
        for moment in [
            pose.rotation().rotate(delta_spin_body)?,
            pose.rotation().rotate(center.cross(delta_linear_body))?,
            pose.translation().cross(delta_linear_world),
        ] {
            for (sum, value) in angular.iter_mut().zip([moment.x, moment.y, moment.z]) {
                *sum = *sum + Dd::from_f64(value);
            }
        }
        // Evaluate the original spatial metric on the actual returned twists.
        // Retain differences and COM cross products before multiplication by
        // a large common rate; the native f64 momentum action above remains an
        // independent momentum observation, not a substitute for storage.
        accumulate_spatial_change(
            &mut energy,
            link.inertia.mass,
            [center.x, center.y, center.z],
            link.inertia.inertia_com.m,
            old.to_array(),
            link.inertia.inertia_com.m,
            new.to_array(),
        );
    }
    let change = ArticulatedMomentum {
        linear_momentum_world: Vec3::new(
            linear[0].to_f64(),
            linear[1].to_f64(),
            linear[2].to_f64(),
        ),
        angular_momentum_world: Vec3::new(
            angular[0].to_f64(),
            angular[1].to_f64(),
            angular[2].to_f64(),
        ),
        kinetic_energy: energy.total().to_f64(),
    };
    validate_vec3(
        change.linear_momentum_world,
        "impulse.linear_momentum_change",
    )?;
    validate_vec3(
        change.angular_momentum_world,
        "impulse.angular_momentum_change",
    )?;
    ensure_finite_scalar(change.kinetic_energy, "impulse.kinetic_energy_change", 0)?;
    Ok((change, energy))
}

/// Apply specified impulses to a freely moving articulated tree in O(n) work.
///
/// `body_impulses` contains spatial impulses about each link's origin, in that
/// link's coordinates: torque entries have units N m s and force entries N s.
/// An impulse J at a local point r is therefore `Wrench::new(r.cross(J), J)`.
/// `joint_impulses` are internal actuator impulses, in N m s for revolute and
/// N s for prismatic coordinates. Their opposite reactions reach the base;
/// they do not create net world momentum. Impulses are never tested against
/// force/torque limits, which have different physical dimensions.
///
/// The existing ABA factor/back-substitution solves M(q) delta-v = impulse
/// with exactly zero velocity/gravity bias. It forms no dense generalized mass
/// matrix. The six base velocities and all joint velocities respond together.
/// Kinetic work uses average pre/post event velocities, so it includes the
/// quadratic impulse energy rather than only J dot v_before.
///
/// All state is borrowed or copied; invalid configuration, speed limits,
/// nonfinite arithmetic, or a failed inertia solve returns no partial update.
/// This does not choose an impulse, advance time, or enforce a contact law.
pub fn apply_free_floating_impulses(
    model: &ArticulatedModel,
    base: FreeFloatingBaseState,
    joint_position: &[f64],
    joint_velocity: &[f64],
    joint_impulses: &[f64],
    body_impulses: &[Wrench],
) -> Result<FreeFloatingImpulseResponse, ArticulatedError> {
    model.free_floating_complexity()?;
    model.validate_generalized("joint_impulses", joint_impulses)?;
    require_len("body_impulses", body_impulses.len(), model.link_count())?;
    for impulse in body_impulses {
        validate_wrench(*impulse, "body_impulses")?;
    }
    let before = forward_kinematics(
        model,
        BaseState::prescribed(base.world_from_base, base.twist_body, Twist::zero()),
        joint_position,
        joint_velocity,
    )?;
    let delta = free_floating_impulse_delta(model, joint_position, joint_impulses, body_impulses)?;
    let base_after =
        FreeFloatingBaseState::new(base.world_from_base, base.twist_body.plus(delta.base));
    let joint_velocity_after: Vec<_> = joint_velocity
        .iter()
        .zip(&delta.joint)
        .map(|(velocity, delta)| velocity + delta)
        .collect();
    // Evaluate actual returned endpoint velocities, retaining the same joint
    // speed limits as the dynamics owner. No saturated/clipped momentum.
    let after = forward_kinematics(
        model,
        BaseState::prescribed(
            base_after.world_from_base,
            base_after.twist_body,
            Twist::zero(),
        ),
        joint_position,
        &joint_velocity_after,
    )?;
    let momentum_before = momentum_from_kinematics(model, &before)?;
    let momentum_after = momentum_from_kinematics(model, &after)?;
    let (mut momentum_change, mut kinetic_change) =
        momentum_increment_from_kinematics(model, &before, &after)?;
    joint_dynamics::add_armature_kinetic_increment(
        model,
        joint_velocity,
        &joint_velocity_after,
        &mut kinetic_change,
    );
    momentum_change.kinetic_energy = kinetic_change.total().to_f64();
    let mut external = [Dd::ZERO; 6];
    let mut work = MomentumWork::default();
    for (index, impulse) in body_impulses.iter().enumerate() {
        let pose = before.world_from_link[index];
        let force = pose.rotation().rotate(impulse.force)?;
        let torque = pose.rotation().rotate(impulse.torque)?;
        let orbital = pose.translation().cross(force);
        for (sum, value) in external
            .iter_mut()
            .zip(Wrench::new(torque, force).to_array())
        {
            *sum = *sum + Dd::from_f64(value);
        }
        for (sum, value) in external[..3]
            .iter_mut()
            .zip([orbital.x, orbital.y, orbital.z])
        {
            *sum = *sum + Dd::from_f64(value);
        }
        for ((old, new), applied) in before.body_twist[index]
            .to_array()
            .into_iter()
            .zip(after.body_twist[index].to_array())
            .zip(impulse.to_array())
        {
            work.add_product(
                Dd::from_f64(0.5 * old) + Dd::from_f64(0.5 * new),
                Dd::from_f64(applied),
            );
        }
        ensure_finite_scalar(work.total().to_f64(), "impulse.work", index)?;
    }
    for (index, impulse) in joint_impulses.iter().enumerate() {
        work.add_product(
            Dd::from_f64(0.5 * joint_velocity[index])
                + Dd::from_f64(0.5 * joint_velocity_after[index]),
            Dd::from_f64(*impulse),
        );
        ensure_finite_scalar(work.total().to_f64(), "impulse.work", index)?;
    }
    let impulse_world = wrench_from_array(external.map(Dd::to_f64));
    validate_wrench(impulse_world, "impulse.external_world")?;
    let impulse_work = work.total().to_f64();
    let kinetic_work_residual = kinetic_change.difference(work).to_f64();
    ensure_finite_scalar(kinetic_work_residual, "impulse.kinetic_work_residual", 0)?;
    Ok(FreeFloatingImpulseResponse {
        base_after,
        joint_velocity_after,
        momentum_before,
        momentum_after,
        linear_momentum_change_world: momentum_change.linear_momentum_world,
        angular_momentum_change_world: momentum_change.angular_momentum_world,
        kinetic_energy_change: momentum_change.kinetic_energy,
        external_linear_impulse_world: impulse_world.force,
        external_angular_impulse_world: impulse_world.torque,
        impulse_work,
        kinetic_work_residual,
        kinetic_change,
        work,
    })
}

/// Native fixed-configuration inverse-mass action for mechanical composition.
///
/// This is a linear velocity CHANGE, independent of incoming velocities. It
/// does not apply an event or admit any physical endpoint. In particular,
/// effective-mass columns may exceed joint speed limits; only the final
/// combined impulse is passed to the original physical impulse owner.
#[derive(Debug, Clone, PartialEq)]
pub struct ImpulseVelocityChange {
    /// Base velocity change in base axes, ordered [angular, linear].
    /// This is exactly zero for the prescribed-base inverse-mass action.
    pub base: Twist,
    /// Relative joint velocity changes in the model's compact DOF order.
    pub joint: Vec<f64>,
    /// Complete link velocity changes in each original link's axes.
    pub body: Vec<Twist>,
}

/// Apply the original free-base inverse inertia at one admitted configuration.
///
/// Joint impulses are N m s for revolute joints and N s for prismatic joints.
/// Body impulses are expressed about each original link origin in link axes,
/// with [torque impulse, force impulse] ordering. The fixed root, complete
/// configuration, input sizes, finite values and native inertia conditioning
/// are checked by the same O(links) ABA used by physical impulse application.
///
/// No incoming velocity, smooth load or force duration enters this linear
/// action. It neither enforces endpoint speed limits nor updates any state.
/// Coupled solvers must pass their combined physical impulse to
/// [`apply_free_floating_impulses`] for actual endpoint and momentum/work
/// admission; a successful mobility probe is not an accepted physical event.
pub fn free_floating_impulse_delta(
    model: &ArticulatedModel,
    joint_position: &[f64],
    joint_impulses: &[f64],
    body_impulses: &[Wrench],
) -> Result<ImpulseVelocityChange, ArticulatedError> {
    model.free_floating_complexity()?;
    model.validate_configuration(joint_position)?;
    model.validate_generalized("joint_impulses", joint_impulses)?;
    require_len("body_impulses", body_impulses.len(), model.link_count())?;
    for impulse in body_impulses {
        validate_wrench(*impulse, "body_impulses")?;
    }
    let zero = vec![0.0; model.dof_count()];
    let pass = articulated_body_pass(
        model,
        Twist::zero(),
        joint_position,
        &zero,
        joint_impulses,
        body_impulses,
        None,
        true,
        FREE_FLOATING_ABA_FIELDS,
    )?;
    let base = solve_floating_base_system(
        &pass.base_articulated_inertia,
        wrench_from_array(scale6(pass.base_articulated_bias.to_array(), -1.0)),
    )?;
    let (joint, body) = propagate_aba_accelerations(
        model,
        &pass,
        base,
        "impulse.joint_velocity_change",
        "impulse.body_velocity_change",
    )?;
    Ok(ImpulseVelocityChange { base, joint, body })
}

struct ArticulatedBodyPass {
    x_up: Vec<Mat6>,
    velocity: Vec<Twist>,
    bias_acceleration: Vec<Twist>,
    articulated_inertia: Vec<Mat6>,
    articulated_bias: Vec<Wrench>,
    gravity_acceleration: Vec<Twist>,
    u: Vec<[f64; 6]>,
    d: Vec<f64>,
    scalar_u: Vec<f64>,
    base_articulated_inertia: Mat6,
    base_articulated_bias: Wrench,
    multi_subspace: Vec<JointSubspace>,
    multi_u: Vec<[f64; 36]>,
    multi_d_chol: Vec<[f64; 36]>,
    multi_d_scale: Vec<f64>,
    multi_rhs: Vec<[f64; 6]>,
}

impl ArticulatedBodyPass {
    fn new(model: &ArticulatedModel, include_gravity: bool) -> Self {
        let links = model.link_count();
        let multi = if model.has_multi_dof { links } else { 0 };
        Self {
            x_up: vec![Mat6::zero(); links],
            velocity: vec![Twist::zero(); links],
            bias_acceleration: vec![Twist::zero(); links],
            articulated_inertia: vec![Mat6::zero(); links],
            articulated_bias: vec![Wrench::default(); links],
            gravity_acceleration: vec![Twist::zero(); if include_gravity { links } else { 0 }],
            u: vec![[0.0; 6]; links],
            d: vec![0.0; links],
            scalar_u: vec![0.0; links],
            base_articulated_inertia: Mat6::zero(),
            base_articulated_bias: Wrench::default(),
            multi_subspace: vec![JointSubspace::ZERO; multi],
            multi_u: vec![[0.0; 36]; multi],
            multi_d_chol: vec![[0.0; 36]; multi],
            multi_d_scale: vec![0.0; multi],
            multi_rhs: vec![[0.0; 6]; multi],
        }
    }
}

#[derive(Clone, Copy)]
struct AbaFieldNames {
    body_velocity: &'static str,
    bias_acceleration: &'static str,
    articulated_bias: &'static str,
    reduced_inertia: &'static str,
    reduced_bias: &'static str,
    propagated_inertia: &'static str,
    propagated_bias: &'static str,
}

const PRESCRIBED_ABA_FIELDS: AbaFieldNames = AbaFieldNames {
    body_velocity: "forward_dynamics.body_velocity",
    bias_acceleration: "forward_dynamics.bias_acceleration",
    articulated_bias: "forward_dynamics.articulated_bias",
    reduced_inertia: "forward_dynamics.reduced_inertia",
    reduced_bias: "forward_dynamics.reduced_bias",
    propagated_inertia: "forward_dynamics.propagated_inertia",
    propagated_bias: "forward_dynamics.propagated_bias",
};

const FREE_FLOATING_ABA_FIELDS: AbaFieldNames = AbaFieldNames {
    body_velocity: "free_floating_forward_dynamics.body_velocity",
    bias_acceleration: "free_floating_forward_dynamics.bias_acceleration",
    articulated_bias: "free_floating_forward_dynamics.articulated_bias",
    reduced_inertia: "free_floating_forward_dynamics.reduced_inertia",
    reduced_bias: "free_floating_forward_dynamics.reduced_bias",
    propagated_inertia: "free_floating_forward_dynamics.propagated_inertia",
    propagated_bias: "free_floating_forward_dynamics.propagated_bias",
};

#[allow(clippy::too_many_arguments)]
fn articulated_body_pass(
    model: &ArticulatedModel,
    base_twist_body: Twist,
    joint_position: &[f64],
    joint_velocity: &[f64],
    generalized_force: &[f64],
    external_body_wrench: &[Wrench],
    gravity_acceleration_base: Option<Twist>,
    collect_base_system: bool,
    fields: AbaFieldNames,
) -> Result<ArticulatedBodyPass, ArticulatedError> {
    let mut pass = ArticulatedBodyPass::new(model, gravity_acceleration_base.is_some());
    articulated_body_pass_into(
        model,
        base_twist_body,
        joint_position,
        joint_velocity,
        generalized_force,
        external_body_wrench,
        gravity_acceleration_base,
        collect_base_system,
        fields,
        &mut pass,
    )?;
    Ok(pass)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn articulated_body_pass_into(
    model: &ArticulatedModel,
    base_twist_body: Twist,
    joint_position: &[f64],
    joint_velocity: &[f64],
    generalized_force: &[f64],
    external_body_wrench: &[Wrench],
    gravity_acceleration_base: Option<Twist>,
    collect_base_system: bool,
    fields: AbaFieldNames,
    pass: &mut ArticulatedBodyPass,
) -> Result<(), ArticulatedError> {
    let link_count = model.link_count();
    let ArticulatedBodyPass {
        x_up,
        velocity,
        bias_acceleration,
        articulated_inertia,
        articulated_bias,
        gravity_acceleration,
        u,
        d,
        scalar_u,
        base_articulated_inertia,
        base_articulated_bias,
        multi_subspace,
        multi_u,
        multi_d_chol,
        multi_d_scale,
        multi_rhs,
    } = pass;

    for (link_index, link) in model.links.iter().enumerate() {
        let nv = link.joint.dof_count();
        let parent_velocity = link
            .parent
            .map_or(base_twist_body, |parent| velocity[parent]);
        if nv <= 1 {
            let coordinate = model.qpos_adr[link_index].map_or(0.0, |index| joint_position[index]);
            let rate = model.dof_index[link_index].map_or(0.0, |index| joint_velocity[index]);
            let parent_from_child = link
                .parent_from_child_zero
                .compose(link.joint.motion(coordinate)?)?;
            x_up[link_index] = parent_from_child.inverse()?.adjoint();
            let joint_velocity_body = link.joint.motion_subspace().scale(rate);
            velocity[link_index] = x_up[link_index]
                .apply_twist(parent_velocity)
                .plus(joint_velocity_body);
            bias_acceleration[link_index] = velocity[link_index].bracket(joint_velocity_body);
        } else {
            let q_slice = model.link_qpos(link_index, joint_position);
            let v_slice = model.link_qvel(link_index, joint_velocity);
            let (joint_motion, subspace) =
                link.joint.eval_pose_and_subspace(link_index, q_slice)?;
            multi_subspace[link_index] = subspace;
            let parent_from_child = link.parent_from_child_zero.compose(joint_motion)?;
            x_up[link_index] = parent_from_child.inverse()?.adjoint();
            let (joint_velocity_body, sdot_v) = link.joint.velocity_and_bias(&subspace, v_slice);
            velocity[link_index] = x_up[link_index]
                .apply_twist(parent_velocity)
                .plus(joint_velocity_body);
            bias_acceleration[link_index] = velocity[link_index]
                .bracket(joint_velocity_body)
                .plus(sdot_v);
        }
        validate_twist(velocity[link_index], fields.body_velocity)?;
        validate_twist(bias_acceleration[link_index], fields.bias_acceleration)?;
        articulated_inertia[link_index] = link.inertia.matrix()?;
        let velocity_bias = link.inertia.velocity_bias(velocity[link_index])?;
        let bias_without_gravity = wrench_minus(velocity_bias, external_body_wrench[link_index]);
        articulated_bias[link_index] = match gravity_acceleration_base {
            Some(base_gravity) => {
                let parent_gravity = link
                    .parent
                    .map_or(base_gravity, |parent| gravity_acceleration[parent]);
                gravity_acceleration[link_index] = x_up[link_index].apply_twist(parent_gravity);
                validate_twist(
                    gravity_acceleration[link_index],
                    "free_floating_forward_dynamics.gravity_acceleration",
                )?;
                wrench_minus(
                    bias_without_gravity,
                    link.inertia.momentum(gravity_acceleration[link_index])?,
                )
            }
            None => bias_without_gravity,
        };
        validate_wrench(articulated_bias[link_index], fields.articulated_bias)?;
    }

    for link_index in (0..link_count).rev() {
        let mut reduced_inertia = articulated_inertia[link_index];
        let mut reduced_bias = wrench_plus(
            articulated_bias[link_index],
            mat6_apply_twist(&reduced_inertia, bias_acceleration[link_index]),
        );
        if let Some(dof_index) = model.dof_index[link_index] {
            let joint = model.links[link_index].joint;
            let armature = joint.effective_armature();
            if joint.is_scalar() {
                let subspace = joint.motion_subspace();
                u[link_index] = mat6_apply_array(&reduced_inertia, subspace.to_array());
                let mut pivot = dot6(subspace.to_array(), u[link_index]);
                let mut pivot_scale = dot_abs6(subspace.to_array(), u[link_index]);
                if armature > 0.0 {
                    pivot += armature;
                    pivot_scale += armature;
                }
                d[link_index] = pivot;
                if !d[link_index].is_finite()
                    || !pivot_scale.is_finite()
                    || d[link_index] <= ARTICULATED_PIVOT_TOLERANCE * pivot_scale
                {
                    return Err(ArticulatedError::SingularArticulatedInertia {
                        link: link_index,
                        pivot: d[link_index],
                    });
                }
                scalar_u[link_index] =
                    generalized_force[dof_index] - articulated_bias[link_index].pairing(subspace);
                reduced_inertia = mat6_sub_outer_scaled(
                    &reduced_inertia,
                    u[link_index],
                    u[link_index],
                    d[link_index].recip(),
                );
                validate_mat6(&reduced_inertia, fields.reduced_inertia)?;
                reduced_bias = wrench_plus(
                    wrench_plus(
                        articulated_bias[link_index],
                        mat6_apply_twist(&reduced_inertia, bias_acceleration[link_index]),
                    ),
                    wrench_from_array(scale6(u[link_index], scalar_u[link_index] / d[link_index])),
                );
                validate_wrench(reduced_bias, fields.reduced_bias)?;
            } else {
                let subspace = multi_subspace[link_index];
                let nv = subspace.nv;
                let mut u_cols = [0.0; 36];
                for col in 0..nv {
                    let applied = mat6_apply_array(&reduced_inertia, subspace.cols[col].to_array());
                    u_cols[col * 6..col * 6 + 6].copy_from_slice(&applied);
                }
                let mut d_mat = [0.0; 36];
                for row in 0..nv {
                    let s_row = subspace.cols[row].to_array();
                    for col in 0..nv {
                        let mut u_col = [0.0; 6];
                        u_col.copy_from_slice(&u_cols[col * 6..col * 6 + 6]);
                        d_mat[row * nv + col] = dot6(s_row, u_col);
                    }
                    if armature > 0.0 {
                        d_mat[row * nv + row] += armature;
                    }
                }
                let (lower, d_scale) = cholesky_spd_small(&d_mat, nv, link_index)?;
                let mut rhs = [0.0; 6];
                for col in 0..nv {
                    rhs[col] = generalized_force[dof_index + col]
                        - articulated_bias[link_index].pairing(subspace.cols[col]);
                }
                multi_u[link_index] = u_cols;
                multi_d_chol[link_index] = lower;
                multi_d_scale[link_index] = d_scale;
                multi_rhs[link_index] = rhs;

                if model.links[link_index].parent.is_some() || collect_base_system {
                    for col in 0..6 {
                        let mut u_row = [0.0; 6];
                        for k in 0..nv {
                            u_row[k] = u_cols[k * 6 + col];
                        }
                        let w_col = solve_cholesky_small(&lower, nv, d_scale, u_row);
                        for row in 0..6 {
                            let mut sub = 0.0;
                            for k in 0..nv {
                                sub += u_cols[k * 6 + row] * w_col[k];
                            }
                            reduced_inertia.m[row * 6 + col] -= sub;
                        }
                    }
                    validate_mat6(&reduced_inertia, fields.reduced_inertia)?;
                    let z = solve_cholesky_small(&lower, nv, d_scale, rhs);
                    let mut u_z = [0.0; 6];
                    for row in 0..6 {
                        let mut sum = 0.0;
                        for k in 0..nv {
                            sum += u_cols[k * 6 + row] * z[k];
                        }
                        u_z[row] = sum;
                    }
                    reduced_bias = wrench_plus(
                        wrench_plus(
                            articulated_bias[link_index],
                            mat6_apply_twist(&reduced_inertia, bias_acceleration[link_index]),
                        ),
                        wrench_from_array(u_z),
                    );
                    validate_wrench(reduced_bias, fields.reduced_bias)?;
                }
            }
        }

        if let Some(parent) = model.links[link_index].parent {
            let child_to_parent = x_up[link_index].transpose();
            let inertia_in_child = mat6_compose(&reduced_inertia, &x_up[link_index]);
            let transformed_inertia = mat6_compose(&child_to_parent, &inertia_in_child);
            articulated_inertia[parent] =
                mat6_add(&articulated_inertia[parent], &transformed_inertia);
            validate_mat6(&articulated_inertia[parent], fields.propagated_inertia)?;
            let transformed_bias = child_to_parent.apply_wrench(reduced_bias);
            articulated_bias[parent] = wrench_plus(articulated_bias[parent], transformed_bias);
            validate_wrench(articulated_bias[parent], fields.propagated_bias)?;
        } else if collect_base_system {
            let root_to_base = x_up[link_index].transpose();
            *base_articulated_inertia = mat6_compose(
                &root_to_base,
                &mat6_compose(&reduced_inertia, &x_up[link_index]),
            );
            *base_articulated_bias = root_to_base.apply_wrench(reduced_bias);
            validate_mat6(
                base_articulated_inertia,
                "free_floating_forward_dynamics.base_articulated_inertia",
            )?;
            validate_wrench(
                *base_articulated_bias,
                "free_floating_forward_dynamics.base_articulated_bias",
            )?;
        }
    }

    Ok(())
}

fn propagate_aba_accelerations(
    model: &ArticulatedModel,
    pass: &ArticulatedBodyPass,
    base_acceleration: Twist,
    generalized_field: &'static str,
    body_field: &'static str,
) -> Result<(Vec<f64>, Vec<Twist>), ArticulatedError> {
    let mut output = ForwardDynamics::new(model);
    propagate_aba_accelerations_into(
        model,
        pass,
        base_acceleration,
        generalized_field,
        body_field,
        &mut output,
    )?;
    Ok((output.generalized_acceleration, output.body_acceleration))
}

fn propagate_aba_accelerations_into(
    model: &ArticulatedModel,
    pass: &ArticulatedBodyPass,
    base_acceleration: Twist,
    generalized_field: &'static str,
    body_field: &'static str,
    output: &mut ForwardDynamics,
) -> Result<(), ArticulatedError> {
    let acceleration = &mut output.body_acceleration;
    let generalized_acceleration = &mut output.generalized_acceleration;
    for link_index in 0..model.link_count() {
        let parent_acceleration = model.links[link_index]
            .parent
            .map_or(base_acceleration, |parent| acceleration[parent]);
        let mut link_acceleration = pass.x_up[link_index]
            .apply_twist(parent_acceleration)
            .plus(pass.bias_acceleration[link_index]);
        if let Some(dof_index) = model.dof_index[link_index] {
            let joint = model.links[link_index].joint;
            if joint.is_scalar() {
                let qdd = (pass.scalar_u[link_index]
                    - dot6(pass.u[link_index], link_acceleration.to_array()))
                    / pass.d[link_index];
                if !qdd.is_finite() {
                    return Err(ArticulatedError::NonFinite {
                        field: generalized_field,
                        index: dof_index,
                    });
                }
                generalized_acceleration[dof_index] = qdd;
                link_acceleration = link_acceleration.plus(joint.motion_subspace().scale(qdd));
            } else {
                let subspace = pass.multi_subspace[link_index];
                let nv = subspace.nv;
                let a_arr = link_acceleration.to_array();
                let u_cols = &pass.multi_u[link_index];
                let mut rhs = pass.multi_rhs[link_index];
                for col in 0..nv {
                    let mut u_col = [0.0; 6];
                    u_col.copy_from_slice(&u_cols[col * 6..col * 6 + 6]);
                    rhs[col] -= dot6(u_col, a_arr);
                }
                let qdd = solve_cholesky_small(
                    &pass.multi_d_chol[link_index],
                    nv,
                    pass.multi_d_scale[link_index],
                    rhs,
                );
                for col in 0..nv {
                    if !qdd[col].is_finite() {
                        return Err(ArticulatedError::NonFinite {
                            field: generalized_field,
                            index: dof_index + col,
                        });
                    }
                    generalized_acceleration[dof_index + col] = qdd[col];
                    link_acceleration = link_acceleration.plus(subspace.cols[col].scale(qdd[col]));
                }
            }
        }
        validate_twist(link_acceleration, body_field)?;
        acceleration[link_index] = link_acceleration;
    }
    Ok(())
}

pub(super) fn validate_forward_dynamics_header(
    model: &ArticulatedModel,
    base_twist_body: Twist,
    joint_position: &[f64],
    joint_velocity: &[f64],
    generalized_force: &[f64],
    gravity_world: Vec3,
    external_body_wrench: &[Wrench],
) -> Result<(), ArticulatedError> {
    model.validate_configuration(joint_position)?;
    model.validate_velocity(joint_velocity)?;
    model.validate_applied_effort(generalized_force)?;
    require_len(
        "external_body_wrench",
        external_body_wrench.len(),
        model.link_count(),
    )?;
    validate_vec3(gravity_world, "gravity_world")?;
    validate_twist(base_twist_body, "base.twist_body")?;
    Ok(())
}

pub(super) fn validate_external_wrenches(
    external_body_wrench: &[Wrench],
) -> Result<(), ArticulatedError> {
    for wrench in external_body_wrench {
        validate_wrench(*wrench, "external_body_wrench")?;
    }
    Ok(())
}

pub(crate) fn solve_floating_base_system(
    matrix: &Mat6,
    right_hand_side: Wrench,
) -> Result<Twist, ArticulatedError> {
    validate_mat6(
        matrix,
        "free_floating_forward_dynamics.base_articulated_inertia",
    )?;
    validate_wrench(
        right_hand_side,
        "free_floating_forward_dynamics.base_right_hand_side",
    )?;
    let scale = matrix.max_abs();
    if scale == 0.0 {
        return Err(ArticulatedError::SingularFloatingBaseInertia {
            index: 0,
            pivot: 0.0,
        });
    }

    let normalized = normalize_symmetric6(matrix, scale)?;
    let lower = cholesky6(&normalized)?;
    let condition_estimate = cholesky_condition_estimate6(&normalized, &lower);
    if !condition_estimate.is_finite() || condition_estimate > FLOATING_BASE_CONDITION_LIMIT {
        return Err(ArticulatedError::IllConditionedFloatingBaseInertia {
            condition_estimate,
            limit: FLOATING_BASE_CONDITION_LIMIT,
        });
    }

    let mut normalized_right_hand_side = right_hand_side.to_array();
    for value in &mut normalized_right_hand_side {
        *value /= scale;
    }
    validate_slice(
        &normalized_right_hand_side,
        "free_floating_forward_dynamics.normalized_base_right_hand_side",
    )?;
    let solution = solve_cholesky6(&lower, normalized_right_hand_side);
    validate_slice(
        &solution,
        "free_floating_forward_dynamics.base_acceleration",
    )?;
    Ok(twist_from_array(solution))
}

fn normalize_symmetric6(matrix: &Mat6, scale: f64) -> Result<[f64; 36], ArticulatedError> {
    let symmetry_tolerance = FLOATING_BASE_SYMMETRY_TOLERANCE * scale;
    let mut symmetry_defect = 0.0_f64;
    let mut row = 0;
    while row < 6 {
        let mut column = row + 1;
        while column < 6 {
            symmetry_defect = symmetry_defect
                .max((matrix.m[row * 6 + column] - matrix.m[column * 6 + row]).abs());
            column += 1;
        }
        row += 1;
    }
    if symmetry_defect > symmetry_tolerance {
        return Err(ArticulatedError::NonSymmetricFloatingBaseInertia {
            defect: symmetry_defect,
            tolerance: symmetry_tolerance,
        });
    }

    let mut normalized = [0.0; 36];
    row = 0;
    while row < 6 {
        let mut column = 0;
        while column < 6 {
            normalized[row * 6 + column] =
                (0.5 * matrix.m[row * 6 + column] + 0.5 * matrix.m[column * 6 + row]) / scale;
            column += 1;
        }
        row += 1;
    }
    validate_slice(
        &normalized,
        "free_floating_forward_dynamics.normalized_base_inertia",
    )?;
    Ok(normalized)
}

fn cholesky6(normalized: &[f64; 36]) -> Result<[f64; 36], ArticulatedError> {
    let mut lower = [0.0_f64; 36];
    let mut row = 0;
    while row < 6 {
        let mut column = 0;
        while column <= row {
            let mut pivot = normalized[row * 6 + column];
            let mut inner = 0;
            while inner < column {
                pivot = (-lower[row * 6 + inner]).mul_add(lower[column * 6 + inner], pivot);
                inner += 1;
            }
            if row == column {
                if !pivot.is_finite() || pivot <= FLOATING_BASE_PIVOT_TOLERANCE {
                    return Err(ArticulatedError::SingularFloatingBaseInertia {
                        index: row,
                        pivot,
                    });
                }
                lower[row * 6 + column] = pivot.sqrt();
            } else {
                lower[row * 6 + column] = pivot / lower[column * 6 + column];
            }
            column += 1;
        }
        row += 1;
    }
    validate_slice(
        &lower,
        "free_floating_forward_dynamics.base_cholesky_factor",
    )?;
    Ok(lower)
}

fn cholesky_condition_estimate6(normalized: &[f64; 36], lower: &[f64; 36]) -> f64 {
    let mut inverse_row_sums = [0.0; 6];
    let mut unit_column = 0;
    while unit_column < 6 {
        let mut unit = [0.0; 6];
        unit[unit_column] = 1.0;
        let inverse_column = solve_cholesky6(lower, unit);
        let mut inverse_row = 0;
        while inverse_row < 6 {
            inverse_row_sums[inverse_row] += inverse_column[inverse_row].abs();
            inverse_row += 1;
        }
        unit_column += 1;
    }
    let mut matrix_norm = 0.0_f64;
    let mut row = 0;
    while row < 6 {
        let mut row_sum = 0.0;
        let mut column = 0;
        while column < 6 {
            row_sum += normalized[row * 6 + column].abs();
            column += 1;
        }
        matrix_norm = matrix_norm.max(row_sum);
        row += 1;
    }
    let inverse_norm = inverse_row_sums.into_iter().fold(0.0_f64, f64::max);
    matrix_norm * inverse_norm
}

fn solve_cholesky6(lower: &[f64; 36], mut right_hand_side: [f64; 6]) -> [f64; 6] {
    let mut row = 0;
    while row < 6 {
        let mut value = right_hand_side[row];
        let mut column = 0;
        while column < row {
            value = (-lower[row * 6 + column]).mul_add(right_hand_side[column], value);
            column += 1;
        }
        right_hand_side[row] = value / lower[row * 6 + row];
        row += 1;
    }
    row = 6;
    while row > 0 {
        row -= 1;
        let mut value = right_hand_side[row];
        let mut column = row + 1;
        while column < 6 {
            value = (-lower[column * 6 + row]).mul_add(right_hand_side[column], value);
            column += 1;
        }
        right_hand_side[row] = value / lower[row * 6 + row];
    }
    right_hand_side
}

fn validate_slice(values: &[f64], field: &'static str) -> Result<(), ArticulatedError> {
    for (index, value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(ArticulatedError::NonFinite { field, index });
        }
    }
    Ok(())
}

fn validate_vec3(value: Vec3, field: &'static str) -> Result<(), ArticulatedError> {
    validate_slice(&[value.x, value.y, value.z], field)
}

fn validate_twist(value: Twist, field: &'static str) -> Result<(), ArticulatedError> {
    validate_slice(&value.to_array(), field)
}

fn validate_wrench(value: Wrench, field: &'static str) -> Result<(), ArticulatedError> {
    validate_slice(&value.to_array(), field)
}

fn validate_mat6(value: &Mat6, field: &'static str) -> Result<(), ArticulatedError> {
    validate_slice(&value.m, field)
}

fn ensure_finite_scalar(
    value: f64,
    field: &'static str,
    index: usize,
) -> Result<(), ArticulatedError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(ArticulatedError::NonFinite { field, index })
    }
}

fn require_len(field: &'static str, got: usize, expected: usize) -> Result<(), ArticulatedError> {
    if got == expected {
        Ok(())
    } else {
        Err(ArticulatedError::LengthMismatch {
            field,
            expected,
            got,
        })
    }
}

fn normalized_axis(axis: Vec3) -> Result<Vec3, ArticulatedError> {
    validate_vec3(axis, "joint.axis")?;
    let scale = axis.x.abs().max(axis.y.abs()).max(axis.z.abs());
    if scale == 0.0 {
        return Err(ArticulatedError::InvalidJointAxis);
    }
    let scaled = Vec3::new(axis.x / scale, axis.y / scale, axis.z / scale);
    let norm = scaled.dot(scaled).sqrt();
    if !norm.is_finite() || norm == 0.0 {
        return Err(ArticulatedError::InvalidJointAxis);
    }
    Ok(scaled.scale(norm.recip()))
}

fn symmetrize(matrix: Mat3) -> Mat3 {
    let xy = 0.5 * (matrix.m[1] + matrix.m[3]);
    let xz = 0.5 * (matrix.m[2] + matrix.m[6]);
    let yz = 0.5 * (matrix.m[5] + matrix.m[7]);
    Mat3 {
        m: [
            matrix.m[0],
            xy,
            xz,
            xy,
            matrix.m[4],
            yz,
            xz,
            yz,
            matrix.m[8],
        ],
    }
}

fn divide_mat3(mut matrix: Mat3, divisor: f64) -> Mat3 {
    for entry in &mut matrix.m {
        *entry /= divisor;
    }
    matrix
}

fn determinant3(matrix: Mat3) -> f64 {
    matrix.m[0] * (matrix.m[4] * matrix.m[8] - matrix.m[5] * matrix.m[7])
        - matrix.m[1] * (matrix.m[3] * matrix.m[8] - matrix.m[5] * matrix.m[6])
        + matrix.m[2] * (matrix.m[3] * matrix.m[7] - matrix.m[4] * matrix.m[6])
}

fn principal_minors(matrix: Mat3) -> [f64; 7] {
    [
        matrix.m[0],
        matrix.m[4],
        matrix.m[8],
        matrix.m[0] * matrix.m[4] - matrix.m[1] * matrix.m[3],
        matrix.m[0] * matrix.m[8] - matrix.m[2] * matrix.m[6],
        matrix.m[4] * matrix.m[8] - matrix.m[5] * matrix.m[7],
        determinant3(matrix),
    ]
}

fn minimum_principal_minor(matrix: Mat3) -> f64 {
    principal_minors(matrix)
        .into_iter()
        .fold(f64::INFINITY, f64::min)
}

fn minimum_leading_principal_minor(matrix: Mat3) -> f64 {
    matrix.m[0]
        .min(matrix.m[0] * matrix.m[4] - matrix.m[1] * matrix.m[3])
        .min(determinant3(matrix))
}

fn is_positive_semidefinite(matrix: Mat3, tolerance: f64) -> bool {
    principal_minors(matrix)
        .into_iter()
        .all(|minor| minor >= -tolerance)
}

fn is_positive_definite(matrix: Mat3, tolerance: f64) -> bool {
    matrix.m[0] > tolerance
        && matrix.m[0] * matrix.m[4] - matrix.m[1] * matrix.m[3] > tolerance
        && determinant3(matrix) > tolerance
}

fn hat(vector: Vec3) -> Mat3 {
    Mat3 {
        m: [
            0.0, -vector.z, vector.y, vector.z, 0.0, -vector.x, -vector.y, vector.x, 0.0,
        ],
    }
}

#[cfg(test)]
fn cross_force(motion: Twist, force: Wrench) -> Wrench {
    Wrench::new(
        motion.angular.cross(force.torque) + motion.linear.cross(force.force),
        motion.angular.cross(force.force),
    )
}

fn wrench_plus(lhs: Wrench, rhs: Wrench) -> Wrench {
    Wrench::new(lhs.torque + rhs.torque, lhs.force + rhs.force)
}

fn wrench_minus(lhs: Wrench, rhs: Wrench) -> Wrench {
    Wrench::new(lhs.torque - rhs.torque, lhs.force - rhs.force)
}

fn wrench_from_array(value: [f64; 6]) -> Wrench {
    Wrench::new(
        Vec3::new(value[0], value[1], value[2]),
        Vec3::new(value[3], value[4], value[5]),
    )
}

fn twist_from_array(value: [f64; 6]) -> Twist {
    Twist::new(
        Vec3::new(value[0], value[1], value[2]),
        Vec3::new(value[3], value[4], value[5]),
    )
}

fn mat6_apply_twist(matrix: &Mat6, value: Twist) -> Wrench {
    wrench_from_array(mat6_apply_array(matrix, value.to_array()))
}

fn mat6_apply_array(matrix: &Mat6, value: [f64; 6]) -> [f64; 6] {
    let mut output = [0.0; 6];
    let mut row = 0;
    while row < 6 {
        let mut column = 0;
        while column < 6 {
            output[row] += matrix.m[row * 6 + column] * value[column];
            column += 1;
        }
        row += 1;
    }
    output
}

fn mat6_compose(lhs: &Mat6, rhs: &Mat6) -> Mat6 {
    (*lhs).compose(*rhs)
}

fn mat6_add(lhs: &Mat6, rhs: &Mat6) -> Mat6 {
    let mut output = *lhs;
    let mut index = 0;
    while index < 36 {
        output.m[index] += rhs.m[index];
        index += 1;
    }
    output
}

fn mat6_sub_outer_scaled(matrix: &Mat6, lhs: [f64; 6], rhs: [f64; 6], scale: f64) -> Mat6 {
    let mut output = *matrix;
    let mut row = 0;
    while row < 6 {
        let mut column = 0;
        while column < 6 {
            output.m[row * 6 + column] -= scale * lhs[row] * rhs[column];
            column += 1;
        }
        row += 1;
    }
    output
}

fn dot6(lhs: [f64; 6], rhs: [f64; 6]) -> f64 {
    let mut result = 0.0;
    let mut index = 0;
    while index < 6 {
        result += lhs[index] * rhs[index];
        index += 1;
    }
    result
}

fn dot_abs6(lhs: [f64; 6], rhs: [f64; 6]) -> f64 {
    let mut result = 0.0;
    let mut index = 0;
    while index < 6 {
        result += (lhs[index] * rhs[index]).abs();
        index += 1;
    }
    result
}

fn scale6(mut value: [f64; 6], scale: f64) -> [f64; 6] {
    for coordinate in &mut value {
        *coordinate *= scale;
    }
    value
}

fn cholesky_spd_small(
    matrix: &[f64; 36],
    n: usize,
    link: usize,
) -> Result<([f64; 36], f64), ArticulatedError> {
    let mut scale = 0.0_f64;
    for row in 0..n {
        for col in 0..n {
            let v = matrix[row * n + col];
            if !v.is_finite() {
                return Err(ArticulatedError::SingularArticulatedInertia { link, pivot: v });
            }
            scale = scale.max(v.abs());
        }
    }
    if scale == 0.0 || !scale.is_finite() {
        return Err(ArticulatedError::SingularArticulatedInertia { link, pivot: 0.0 });
    }
    let mut lower = [0.0_f64; 36];
    for row in 0..n {
        for col in 0..=row {
            let sym = (0.5 * matrix[row * n + col] + 0.5 * matrix[col * n + row]) / scale;
            let mut sum = sym;
            for inner in 0..col {
                sum -= lower[row * n + inner] * lower[col * n + inner];
            }
            if row == col {
                if !sum.is_finite() || sum <= ARTICULATED_PIVOT_TOLERANCE {
                    return Err(ArticulatedError::SingularArticulatedInertia {
                        link,
                        pivot: sum * scale,
                    });
                }
                lower[row * n + col] = det::sqrt(sum);
            } else {
                lower[row * n + col] = sum / lower[col * n + col];
            }
        }
    }
    Ok((lower, scale))
}

fn solve_cholesky_small(lower: &[f64; 36], n: usize, scale: f64, rhs: [f64; 6]) -> [f64; 6] {
    let mut work = [0.0_f64; 6];
    for row in 0..n {
        let mut value = rhs[row] / scale;
        for col in 0..row {
            value -= lower[row * n + col] * work[col];
        }
        work[row] = value / lower[row * n + row];
    }
    for row in (0..n).rev() {
        let mut value = work[row];
        for col in row + 1..n {
            value -= lower[col * n + row] * work[col];
        }
        work[row] = value / lower[row * n + row];
    }
    work
}

/// Integrate generalized configuration `qpos` by velocity `qvel` over step `dt`
/// on the manifold `R^n × SO(3)^k × SE(3)^m`.
///
/// Matches MuJoCo's `mj_integratePos` semantics: scalar coordinates and `Free`
/// joint translations advance additively (`q + dt * v`), while `Ball` and `Free`
/// unit quaternions advance by right (child-body) exponential multiplication
/// `q * exp(omega * dt)` using `fs-ga`'s [`So3::exp`], returning canonical
/// re-normalized unit quaternions after strictly validating the inputs.
///
/// # Errors
/// Refuses non-finite `dt`, mismatched lengths, non-finite coordinates, or
/// non-unit input quaternions.
pub fn integrate_pos(
    model: &ArticulatedModel,
    qpos: &[f64],
    qvel: &[f64],
    dt: f64,
) -> Result<Vec<f64>, ArticulatedError> {
    let mut out = vec![0.0; model.qpos_count()];
    integrate_pos_into(model, qpos, qvel, dt, &mut out)?;
    Ok(out)
}

/// Allocation-free variant of [`integrate_pos`].
///
/// # Errors
/// Refuses non-finite `dt`, mismatched lengths, non-finite coordinates, or
/// non-unit input quaternions.
pub fn integrate_pos_into(
    model: &ArticulatedModel,
    qpos: &[f64],
    qvel: &[f64],
    dt: f64,
    out: &mut [f64],
) -> Result<(), ArticulatedError> {
    if !dt.is_finite() {
        return Err(ArticulatedError::InvalidTimeStep { dt });
    }
    model.validate_qpos_manifold("integrate_pos.qpos", qpos)?;
    model.validate_generalized("integrate_pos.qvel", qvel)?;
    require_len("integrate_pos.out", out.len(), model.qpos_count())?;

    for (link_index, link) in model.links.iter().enumerate() {
        let (Some(qa), Some(va)) = (model.qpos_adr[link_index], model.dof_index[link_index]) else {
            continue;
        };
        match link.joint.kind() {
            JointKind::Fixed => {}
            JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                out[qa] = qpos[qa] + dt * qvel[va];
            }
            JointKind::Ball => {
                let q1 = parse_unit_quaternion(link_index, &qpos[qa..qa + 4])?;
                let delta = So3::exp(So3Tangent::new(
                    Vec3::new(qvel[va], qvel[va + 1], qvel[va + 2]).scale(dt),
                ))?;
                let prod = *q1.as_quat() * *delta.as_quat();
                let next = canonical_normalized_quat(prod, "integrate_pos.quat")?;
                out[qa..qa + 4].copy_from_slice(&next);
            }
            JointKind::Free => {
                out[qa] = qpos[qa] + dt * qvel[va];
                out[qa + 1] = qpos[qa + 1] + dt * qvel[va + 1];
                out[qa + 2] = qpos[qa + 2] + dt * qvel[va + 2];
                let q1 = parse_unit_quaternion(link_index, &qpos[qa + 3..qa + 7])?;
                let delta = So3::exp(So3Tangent::new(
                    Vec3::new(qvel[va + 3], qvel[va + 4], qvel[va + 5]).scale(dt),
                ))?;
                let prod = *q1.as_quat() * *delta.as_quat();
                let next = canonical_normalized_quat(prod, "integrate_pos.quat")?;
                out[qa + 3..qa + 7].copy_from_slice(&next);
            }
        }
    }
    validate_slice(out, "integrate_pos.out")
}

/// Integrate generalized position coordinates by `dt` only for links belonging
/// to awake trees (`tree_awake[tid] == true`), copying sleeping-tree coordinates
/// verbatim without evaluating Lie exponentials.
///
/// Awake trees are updated bit-for-bit identically to [`integrate_pos_into`].
pub fn integrate_pos_masked_into(
    model: &ArticulatedModel,
    qpos: &[f64],
    qvel: &[f64],
    dt: f64,
    tree_awake: &[bool],
    out: &mut [f64],
) -> Result<(), ArticulatedError> {
    if !dt.is_finite() {
        return Err(ArticulatedError::InvalidTimeStep { dt });
    }
    require_len("integrate_pos.tree_awake", tree_awake.len(), model.tree_count())?;
    if tree_awake.iter().all(|&a| a) {
        return integrate_pos_into(model, qpos, qvel, dt, out);
    }
    require_len("integrate_pos.qpos", qpos.len(), model.qpos_count())?;
    require_len("integrate_pos.qvel", qvel.len(), model.dof_count())?;
    require_len("integrate_pos.out", out.len(), model.qpos_count())?;

    for (link_index, link) in model.links.iter().enumerate() {
        let Some(qa) = model.qpos_adr[link_index] else {
            continue;
        };
        let nq_j = link.joint.qpos_count();
        let awake = model.tree_id(link_index).is_some_and(|tid| tree_awake[tid]);
        if !awake {
            out[qa..qa + nq_j].copy_from_slice(&qpos[qa..qa + nq_j]);
            continue;
        }
        let Some(va) = model.dof_index[link_index] else {
            continue;
        };
        match link.joint.kind() {
            JointKind::Fixed => {}
            JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                validate_slice(&[qpos[qa]], "integrate_pos.qpos")?;
                validate_slice(&[qvel[va]], "integrate_pos.qvel")?;
                out[qa] = qpos[qa] + dt * qvel[va];
            }
            JointKind::Ball => {
                validate_slice(&qvel[va..va + 3], "integrate_pos.qvel")?;
                let q1 = parse_unit_quaternion(link_index, &qpos[qa..qa + 4])?;
                let delta = So3::exp(So3Tangent::new(
                    Vec3::new(qvel[va], qvel[va + 1], qvel[va + 2]).scale(dt),
                ))?;
                let prod = *q1.as_quat() * *delta.as_quat();
                let next = canonical_normalized_quat(prod, "integrate_pos.quat")?;
                out[qa..qa + 4].copy_from_slice(&next);
            }
            JointKind::Free => {
                validate_slice(&qpos[qa..qa + 3], "integrate_pos.qpos")?;
                validate_slice(&qvel[va..va + 6], "integrate_pos.qvel")?;
                out[qa] = qpos[qa] + dt * qvel[va];
                out[qa + 1] = qpos[qa + 1] + dt * qvel[va + 1];
                out[qa + 2] = qpos[qa + 2] + dt * qvel[va + 2];
                let q1 = parse_unit_quaternion(link_index, &qpos[qa + 3..qa + 7])?;
                let delta = So3::exp(So3Tangent::new(
                    Vec3::new(qvel[va + 3], qvel[va + 4], qvel[va + 5]).scale(dt),
                ))?;
                let prod = *q1.as_quat() * *delta.as_quat();
                let next = canonical_normalized_quat(prod, "integrate_pos.quat")?;
                out[qa + 3..qa + 7].copy_from_slice(&next);
            }
        }
        validate_slice(&out[qa..qa + nq_j], "integrate_pos.out")?;
    }
    Ok(())
}

/// Finite-difference velocity `v = (qpos2 ⊖ qpos1) / dt` on
/// `R^n × SO(3)^k × SE(3)^m`.
///
/// Matches MuJoCo's `mj_differentiatePos`: scalar coordinates and `Free`
/// translations subtract linearly, while `Ball` and `Free` quaternions compute
/// the principal right (child-body) logarithm `log(q1^{-1} * q2) / dt` via
/// `fs-ga`'s [`So3::log`], invariant under antipodal flips `q -> -q` and
/// accurate up to `π`.
///
/// # Errors
/// Refuses non-finite or zero `dt`, mismatched lengths, non-finite inputs, or
/// non-unit quaternions.
pub fn differentiate_pos(
    model: &ArticulatedModel,
    qpos1: &[f64],
    qpos2: &[f64],
    dt: f64,
) -> Result<Vec<f64>, ArticulatedError> {
    let mut out = vec![0.0; model.dof_count()];
    differentiate_pos_into(model, qpos1, qpos2, dt, &mut out)?;
    Ok(out)
}

/// Allocation-free variant of [`differentiate_pos`].
///
/// # Errors
/// Refuses non-finite or zero `dt`, mismatched lengths, non-finite inputs, or
/// non-unit quaternions.
pub fn differentiate_pos_into(
    model: &ArticulatedModel,
    qpos1: &[f64],
    qpos2: &[f64],
    dt: f64,
    out: &mut [f64],
) -> Result<(), ArticulatedError> {
    if !dt.is_finite() || dt == 0.0 {
        return Err(ArticulatedError::InvalidTimeStep { dt });
    }
    model.validate_qpos_manifold("differentiate_pos.qpos1", qpos1)?;
    model.validate_qpos_manifold("differentiate_pos.qpos2", qpos2)?;
    require_len("differentiate_pos.out", out.len(), model.dof_count())?;

    let inv_dt = 1.0 / dt;
    for (link_index, link) in model.links.iter().enumerate() {
        let (Some(qa), Some(va)) = (model.qpos_adr[link_index], model.dof_index[link_index]) else {
            continue;
        };
        match link.joint.kind() {
            JointKind::Fixed => {}
            JointKind::Revolute | JointKind::Prismatic | JointKind::Helical => {
                out[va] = (qpos2[qa] - qpos1[qa]) * inv_dt;
            }
            JointKind::Ball => {
                let r1 = parse_unit_quaternion(link_index, &qpos1[qa..qa + 4])?;
                let r2 = parse_unit_quaternion(link_index, &qpos2[qa..qa + 4])?;
                let rel_raw = r1.as_quat().conjugate() * *r2.as_quat();
                let rel_arr = canonical_normalized_quat(rel_raw, "differentiate_pos.rel")?;
                let rel = So3::try_from_quat(Quat {
                    w: rel_arr[0],
                    x: rel_arr[1],
                    y: rel_arr[2],
                    z: rel_arr[3],
                })?;
                let omega = rel.log().angular.scale(inv_dt);
                out[va] = omega.x;
                out[va + 1] = omega.y;
                out[va + 2] = omega.z;
            }
            JointKind::Free => {
                out[va] = (qpos2[qa] - qpos1[qa]) * inv_dt;
                out[va + 1] = (qpos2[qa + 1] - qpos1[qa + 1]) * inv_dt;
                out[va + 2] = (qpos2[qa + 2] - qpos1[qa + 2]) * inv_dt;
                let r1 = parse_unit_quaternion(link_index, &qpos1[qa + 3..qa + 7])?;
                let r2 = parse_unit_quaternion(link_index, &qpos2[qa + 3..qa + 7])?;
                let rel_raw = r1.as_quat().conjugate() * *r2.as_quat();
                let rel_arr = canonical_normalized_quat(rel_raw, "differentiate_pos.rel")?;
                let rel = So3::try_from_quat(Quat {
                    w: rel_arr[0],
                    x: rel_arr[1],
                    y: rel_arr[2],
                    z: rel_arr[3],
                })?;
                let omega = rel.log().angular.scale(inv_dt);
                out[va + 3] = omega.x;
                out[va + 4] = omega.y;
                out[va + 5] = omega.z;
            }
        }
    }
    validate_slice(out, "differentiate_pos.out")
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPSILON: f64 = 2.0e-10;

    fn diagonal(xx: f64, yy: f64, zz: f64) -> Mat3 {
        Mat3 {
            m: [xx, 0.0, 0.0, 0.0, yy, 0.0, 0.0, 0.0, zz],
        }
    }

    fn test_inertia(center: Vec3) -> SpatialInertia {
        SpatialInertia::new(1.0, center, diagonal(0.02, 0.26, 0.26)).unwrap()
    }

    fn centered_inertia(mass: f64, xx: f64, yy: f64, zz: f64) -> SpatialInertia {
        SpatialInertia::new(mass, Vec3::new(0.0, 0.0, 0.0), diagonal(xx, yy, zz)).unwrap()
    }

    fn zero_wrenches(count: usize) -> Vec<Wrench> {
        vec![Wrench::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0)); count]
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected:.16e}, got {actual:.16e}"
        );
    }

    fn assert_twist_close(actual: Twist, expected: Twist, tolerance: f64) {
        for (actual, expected) in actual.to_array().into_iter().zip(expected.to_array()) {
            assert_close(actual, expected, tolerance);
        }
    }

    fn floating_pendulum_model() -> ArticulatedModel {
        let root = Link::new(
            "floating_root",
            None,
            Se3::identity(),
            JointModel::FIXED,
            centered_inertia(2.0, 0.7, 0.8, 0.9),
        );
        let offset = Se3::from_parts(fs_ga::So3::identity(), Vec3::new(0.8, 0.0, 0.0)).unwrap();
        let pendulum = Link::new(
            "pendulum",
            Some(0),
            offset,
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            SpatialInertia::new(1.5, Vec3::new(0.4, 0.0, 0.0), diagonal(0.2, 0.3, 0.4)).unwrap(),
        );
        ArticulatedModel::new(vec![root, pendulum]).unwrap()
    }

    fn two_link_model() -> ArticulatedModel {
        let revolute = JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap();
        let root = Link::new(
            "shoulder",
            None,
            Se3::identity(),
            revolute,
            test_inertia(Vec3::new(0.5, 0.0, 0.0)),
        );
        let offset = Se3::from_parts(fs_ga::So3::identity(), Vec3::new(1.0, 0.0, 0.0)).unwrap();
        let child = Link::new(
            "elbow",
            Some(0),
            offset,
            revolute,
            test_inertia(Vec3::new(0.4, 0.0, 0.0)),
        );
        ArticulatedModel::new(vec![root, child]).unwrap()
    }

    #[test]
    fn spatial_inertia_matrix_matches_direct_momentum_and_energy() {
        let inertia = SpatialInertia::new(
            3.0,
            Vec3::new(0.2, -0.1, 0.3),
            Mat3 {
                m: [0.9, 0.04, -0.02, 0.04, 1.1, 0.03, -0.02, 0.03, 1.2],
            },
        )
        .unwrap();
        let velocity = Twist::new(Vec3::new(0.7, -0.4, 0.2), Vec3::new(1.0, -0.5, 0.3));
        let direct = inertia.momentum(velocity).unwrap();
        let matrix = mat6_apply_twist(&inertia.matrix().unwrap(), velocity);
        for (actual, expected) in direct.to_array().into_iter().zip(matrix.to_array()) {
            assert_close(actual, expected, EPSILON);
        }
        assert_close(
            inertia.kinetic_energy(velocity).unwrap(),
            0.5 * matrix.pairing(velocity),
            EPSILON,
        );
    }

    #[test]
    fn physical_inertia_validation_enforces_symmetry_and_triangle_inequalities() {
        let nonsymmetric = Mat3 {
            m: [1.0, 0.2, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        };
        assert!(matches!(
            SpatialInertia::new(1.0, Vec3::new(0.0, 0.0, 0.0), nonsymmetric),
            Err(ArticulatedError::NonSymmetricInertia { .. })
        ));
        assert!(matches!(
            SpatialInertia::new(1.0, Vec3::new(0.0, 0.0, 0.0), diagonal(3.0, 1.0, 1.0)),
            Err(ArticulatedError::NonPhysicalInertia { .. })
        ));
        assert_eq!(
            SpatialInertia::new(1.0, Vec3::new(0.0, 0.0, 0.0), diagonal(-1.0, -1.0, 1.0),),
            Err(ArticulatedError::NonPhysicalInertia { measure: -1.0 })
        );
        let subnormal = f64::from_bits(1);
        assert!(JointModel::revolute(Vec3::new(subnormal, 0.0, 0.0), None).is_ok());
    }

    #[test]
    fn spatial_boundaries_refuse_nonfinite_or_overflowing_derived_values() {
        let inertia = SpatialInertia::new(
            f64::MAX,
            Vec3::new(f64::MAX, 0.0, 0.0),
            diagonal(1.0, 1.0, 1.0),
        )
        .unwrap();
        assert!(matches!(
            inertia.matrix(),
            Err(ArticulatedError::NonFinite {
                field: "spatial_inertia.matrix",
                ..
            })
        ));
        assert!(matches!(
            inertia.momentum(Twist::new(
                Vec3::new(f64::NAN, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 0.0),
            )),
            Err(ArticulatedError::NonFinite {
                field: "spatial_inertia.velocity",
                ..
            })
        ));

        let prismatic = ArticulatedModel::new(vec![Link::new(
            "overflowing",
            None,
            Se3::identity(),
            JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), None).unwrap(),
            test_inertia(Vec3::new(0.0, 0.0, 0.0)),
        )])
        .unwrap();
        let base = BaseState::prescribed(
            Se3::identity(),
            Twist::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(f64::MAX, 0.0, 0.0)),
            Twist::zero(),
        );
        assert!(matches!(
            forward_kinematics(&prismatic, base, &[0.0], &[f64::MAX]),
            Err(ArticulatedError::NonFinite {
                field: "forward_kinematics.body_twist",
                ..
            })
        ));
    }

    #[test]
    fn forward_kinematics_composes_two_revolute_links_in_the_declared_order() {
        let model = two_link_model();
        let kinematics = forward_kinematics(
            &model,
            BaseState::stationary(Se3::identity()),
            &[core::f64::consts::FRAC_PI_2, 0.0],
            &[0.0, 0.0],
        )
        .unwrap();
        let elbow_origin = kinematics.world_from_link[1]
            .transform_point(Vec3::new(0.0, 0.0, 0.0))
            .unwrap();
        assert_close(elbow_origin.x, 0.0, EPSILON);
        assert_close(elbow_origin.y, 1.0, EPSILON);
        assert_close(elbow_origin.z, 0.0, EPSILON);
    }

    #[test]
    fn joint_motion_rotates_about_its_declared_nonzero_parent_origin() {
        let offset = Se3::from_parts(fs_ga::So3::identity(), Vec3::new(1.0, 0.0, 0.0)).unwrap();
        let model = ArticulatedModel::new(vec![Link::new(
            "offset_joint",
            None,
            offset,
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            test_inertia(Vec3::new(0.0, 0.0, 0.0)),
        )])
        .unwrap();
        let kinematics = forward_kinematics(
            &model,
            BaseState::stationary(Se3::identity()),
            &[core::f64::consts::FRAC_PI_2],
            &[0.0],
        )
        .unwrap();
        let origin = kinematics.world_from_link[0]
            .transform_point(Vec3::new(0.0, 0.0, 0.0))
            .unwrap();
        let local_x = kinematics.world_from_link[0]
            .transform_point(Vec3::new(1.0, 0.0, 0.0))
            .unwrap();
        assert_close(origin.x, 1.0, EPSILON);
        assert_close(origin.y, 0.0, EPSILON);
        assert_close(local_x.x, 1.0, EPSILON);
        assert_close(local_x.y, 1.0, EPSILON);
    }

    #[test]
    fn single_pendulum_inverse_dynamics_matches_closed_form_gravity_torque() {
        let model = ArticulatedModel::new(vec![Link::new(
            "pendulum",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            test_inertia(Vec3::new(0.5, 0.0, 0.0)),
        )])
        .unwrap();
        let result = inverse_dynamics(
            &model,
            BaseState::stationary(Se3::identity()),
            &[0.0],
            &[0.0],
            &[0.0],
            Vec3::new(0.0, -9.81, 0.0),
            &zero_wrenches(1),
        )
        .unwrap();
        assert_close(result.generalized_force[0], 4.905, EPSILON);
    }

    #[test]
    fn inverse_dynamics_includes_prescribed_non_gravity_base_acceleration() {
        let model = ArticulatedModel::new(vec![Link::new(
            "pendulum",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            test_inertia(Vec3::new(0.5, 0.0, 0.0)),
        )])
        .unwrap();
        let base = BaseState::prescribed(
            Se3::identity(),
            Twist::zero(),
            Twist::new(Vec3::new(0.0, 0.0, 2.0), Vec3::new(0.0, 0.0, 0.0)),
        );
        let result = inverse_dynamics(
            &model,
            base,
            &[0.0],
            &[0.0],
            &[0.0],
            Vec3::new(0.0, 0.0, 0.0),
            &zero_wrenches(1),
        )
        .unwrap();
        assert_close(result.generalized_force[0], 1.02, EPSILON);
    }

    #[test]
    fn inverse_dynamics_mixed_branch_matches_force_and_external_torque_oracles() {
        let root = Link::new(
            "base_link",
            None,
            Se3::identity(),
            JointModel::FIXED,
            test_inertia(Vec3::new(0.0, 0.0, 0.0)),
        );
        let slider = Link::new(
            "vertical_slider",
            Some(0),
            Se3::identity(),
            JointModel::prismatic(Vec3::new(0.0, 1.0, 0.0), None).unwrap(),
            SpatialInertia::new(2.0, Vec3::new(0.0, 0.0, 0.0), diagonal(0.1, 0.1, 0.1)).unwrap(),
        );
        let rotor = Link::new(
            "torque_rotor",
            Some(0),
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            test_inertia(Vec3::new(0.0, 0.0, 0.0)),
        );
        let model = ArticulatedModel::new(vec![root, slider, rotor]).unwrap();
        let mut external = zero_wrenches(3);
        external[2] = Wrench::new(Vec3::new(0.0, 0.0, 3.0), Vec3::new(0.0, 0.0, 0.0));
        let result = inverse_dynamics(
            &model,
            BaseState::stationary(Se3::identity()),
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[0.0, 0.0],
            Vec3::new(0.0, -9.81, 0.0),
            &external,
        )
        .unwrap();
        assert_close(result.generalized_force[0], 19.62, EPSILON);
        assert_close(result.generalized_force[1], -3.0, EPSILON);
    }

    #[test]
    fn rotated_base_changes_world_gravity_in_the_declared_frame() {
        let model = ArticulatedModel::new(vec![Link::new(
            "pendulum",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            test_inertia(Vec3::new(0.5, 0.0, 0.0)),
        )])
        .unwrap();
        let world_from_base = Se3::exp(Twist::new(
            Vec3::new(0.0, 0.0, core::f64::consts::FRAC_PI_2),
            Vec3::new(0.0, 0.0, 0.0),
        ))
        .unwrap();
        let result = inverse_dynamics(
            &model,
            BaseState::stationary(world_from_base),
            &[0.0],
            &[0.0],
            &[0.0],
            Vec3::new(0.0, -9.81, 0.0),
            &zero_wrenches(1),
        )
        .unwrap();
        assert_close(result.generalized_force[0], 0.0, EPSILON);
    }

    #[test]
    fn articulated_forward_dynamics_matches_single_pendulum_oracle() {
        let model = ArticulatedModel::new(vec![Link::new(
            "pendulum",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            test_inertia(Vec3::new(0.5, 0.0, 0.0)),
        )])
        .unwrap();
        let result = forward_dynamics(
            &model,
            BaseState::stationary(Se3::identity()),
            &[0.0],
            &[0.0],
            &[0.0],
            Vec3::new(0.0, -9.81, 0.0),
            &zero_wrenches(1),
        )
        .unwrap();
        assert_close(result.generalized_acceleration[0], -4.905 / 0.51, 2.0e-9);
    }

    #[test]
    fn tiny_but_valid_spatial_inertia_does_not_trip_a_unit_dependent_pivot_floor() {
        let inertia = SpatialInertia::new(
            1.0e-15,
            Vec3::new(0.0, 0.0, 0.0),
            diagonal(1.0e-15, 1.0e-15, 1.0e-15),
        )
        .unwrap();
        let model = ArticulatedModel::new(vec![Link::new(
            "tiny_slider",
            None,
            Se3::identity(),
            JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), None).unwrap(),
            inertia,
        )])
        .unwrap();
        let result = forward_dynamics(
            &model,
            BaseState::stationary(Se3::identity()),
            &[0.0],
            &[0.0],
            &[0.0],
            Vec3::new(0.0, 0.0, 0.0),
            &zero_wrenches(1),
        )
        .unwrap();
        assert_eq!(result.generalized_acceleration, vec![0.0]);
    }

    #[test]
    fn inverse_and_forward_dynamics_round_trip_on_a_coupled_tree() {
        let model = two_link_model();
        let q = [0.3, -0.7];
        let qd = [0.4, -0.2];
        let qdd = [1.1, -0.6];
        let gravity = Vec3::new(0.0, -9.81, 0.0);
        let external = zero_wrenches(model.link_count());
        let inverse = inverse_dynamics(
            &model,
            BaseState::stationary(Se3::identity()),
            &q,
            &qd,
            &qdd,
            gravity,
            &external,
        )
        .unwrap();
        let forward = forward_dynamics(
            &model,
            BaseState::stationary(Se3::identity()),
            &q,
            &qd,
            &inverse.generalized_force,
            gravity,
            &external,
        )
        .unwrap();
        for (actual, expected) in forward.generalized_acceleration.iter().zip(qdd.iter()) {
            assert_close(*actual, *expected, 2.0e-9);
        }
    }

    #[test]
    fn free_rigid_body_accelerates_with_uniform_gravity() {
        let inertia = centered_inertia(2.0, 0.4, 0.5, 0.6);
        let model = ArticulatedModel::new(vec![Link::new(
            "free_body",
            None,
            Se3::identity(),
            JointModel::FIXED,
            inertia,
        )])
        .unwrap();
        let gravity = Vec3::new(0.4, -9.7, 1.2);
        let result = free_floating_forward_dynamics(
            &model,
            FreeFloatingBaseState::stationary(Se3::identity()),
            &[],
            &[],
            &[],
            gravity,
            &zero_wrenches(1),
        )
        .unwrap();
        let expected = Twist::new(Vec3::new(0.0, 0.0, 0.0), gravity);
        assert_twist_close(result.base_spatial_acceleration_body, expected, EPSILON);
        assert_twist_close(result.body_spatial_acceleration[0], expected, EPSILON);
        assert!(result.generalized_acceleration.is_empty());
    }

    #[test]
    fn velocity_bias_is_the_momentum_cross_product_without_its_self_product_noise() {
        // About an offset COM with a full inertia, the COM form equals the
        // directly built v x* (I v) to rounding; the force is the same product.
        let general = SpatialInertia::new(
            2.5,
            Vec3::new(0.3, -0.2, 0.1),
            Mat3 {
                m: [1.2, 0.1, -0.05, 0.1, 0.9, 0.02, -0.05, 0.02, 1.4],
            },
        )
        .unwrap();
        let velocity = Twist::new(Vec3::new(0.7, -0.4, 0.2), Vec3::new(1.0, -0.5, 0.3));
        let direct = cross_force(velocity, general.momentum(velocity).unwrap());
        let bias = general.velocity_bias(velocity).unwrap();
        assert_eq!(bias.force, direct.force);
        for (value, expected) in bias.to_array().into_iter().zip(direct.to_array()) {
            assert_close(value, expected, 1.0e-14);
        }

        // A centred isotropic body spinning about z while it translates in its
        // x-y plane needs no couple. Built directly, u x (m u) is the exact
        // cross product of u with the rounded m u, here 1.67e-16 N m about z.
        let centred = centered_inertia(5.0, 2.0, 2.0, 2.0);
        let velocity = Twist::new(Vec3::new(0.0, 0.0, 0.85), Vec3::new(0.7, -0.4, 0.0));
        let direct = cross_force(velocity, centred.momentum(velocity).unwrap());
        assert!(direct.torque.z.abs() > 1.0e-16, "{direct:?}");
        let bias = centred.velocity_bias(velocity).unwrap();
        assert_eq!(bias.torque, Vec3::new(0.0, 0.0, 0.0));
        assert_eq!(bias.force, direct.force);
    }

    #[test]
    fn free_rigid_body_no_force_obeys_instantaneous_conservation_identity() {
        let inertia = centered_inertia(2.0, 0.4, 0.5, 0.6);
        let model = ArticulatedModel::new(vec![Link::new(
            "free_body",
            None,
            Se3::identity(),
            JointModel::FIXED,
            inertia,
        )])
        .unwrap();
        let velocity = Twist::new(Vec3::new(0.7, -0.4, 0.2), Vec3::new(1.0, -0.5, 0.3));
        let result = free_floating_forward_dynamics(
            &model,
            FreeFloatingBaseState::new(Se3::identity(), velocity),
            &[],
            &[],
            &[],
            Vec3::new(0.0, 0.0, 0.0),
            &zero_wrenches(1),
        )
        .unwrap();
        let momentum = inertia.momentum(velocity).unwrap();
        let balance = wrench_plus(
            inertia
                .momentum(result.base_spatial_acceleration_body)
                .unwrap(),
            cross_force(velocity, momentum),
        );
        for residual in balance.to_array() {
            assert_close(residual, 0.0, EPSILON);
        }
        assert_close(
            momentum.pairing(result.base_spatial_acceleration_body),
            0.0,
            EPSILON,
        );
    }

    #[test]
    fn free_rigid_body_external_wrench_matches_closed_form_acceleration() {
        let model = ArticulatedModel::new(vec![Link::new(
            "free_body",
            None,
            Se3::identity(),
            JointModel::FIXED,
            centered_inertia(2.0, 0.4, 0.5, 0.6),
        )])
        .unwrap();
        let external = [Wrench::new(
            Vec3::new(0.8, -1.0, 1.8),
            Vec3::new(4.0, -3.0, 2.0),
        )];
        let result = free_floating_forward_dynamics(
            &model,
            FreeFloatingBaseState::stationary(Se3::identity()),
            &[],
            &[],
            &[],
            Vec3::new(0.0, 0.0, 0.0),
            &external,
        )
        .unwrap();
        assert_twist_close(
            result.base_spatial_acceleration_body,
            Twist::new(Vec3::new(2.0, -2.0, 3.0), Vec3::new(2.0, -1.5, 1.0)),
            EPSILON,
        );
    }

    #[test]
    fn free_base_and_one_link_pendulum_have_the_expected_reaction_coupling() {
        let base_mass = 2.0;
        let base_inertia_z = 0.8;
        let pendulum_mass = 1.0;
        let pendulum_inertia_z = 0.4;
        let center_distance = 0.5;
        let root = Link::new(
            "base_rotor",
            None,
            Se3::identity(),
            JointModel::FIXED,
            centered_inertia(base_mass, 0.6, 0.7, base_inertia_z),
        );
        let child = Link::new(
            "pendulum",
            Some(0),
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            SpatialInertia::new(
                pendulum_mass,
                Vec3::new(center_distance, 0.0, 0.0),
                diagonal(0.2, 0.3, pendulum_inertia_z),
            )
            .unwrap(),
        );
        let model = ArticulatedModel::new(vec![root, child]).unwrap();
        let torque = 1.2;
        let result = free_floating_forward_dynamics(
            &model,
            FreeFloatingBaseState::stationary(Se3::identity()),
            &[0.0],
            &[0.0],
            &[torque],
            Vec3::new(0.0, 0.0, 0.0),
            &zero_wrenches(2),
        )
        .unwrap();
        let absolute_pendulum_inertia = pendulum_inertia_z
            + pendulum_mass * center_distance * center_distance * base_mass
                / (base_mass + pendulum_mass);
        let absolute_pendulum_acceleration = torque / absolute_pendulum_inertia;
        assert_close(
            result.base_spatial_acceleration_body.angular.z,
            -torque / base_inertia_z,
            EPSILON,
        );
        assert_close(
            result.base_spatial_acceleration_body.linear.y,
            -pendulum_mass * center_distance * absolute_pendulum_acceleration
                / (base_mass + pendulum_mass),
            EPSILON,
        );
        assert_close(
            result.generalized_acceleration[0],
            absolute_pendulum_acceleration + torque / base_inertia_z,
            EPSILON,
        );
    }

    #[test]
    fn free_flight_is_equivariant_under_a_common_world_rotation() {
        let inertia =
            SpatialInertia::new(2.0, Vec3::new(0.2, -0.1, 0.3), diagonal(0.4, 0.5, 0.6)).unwrap();
        let model = ArticulatedModel::new(vec![Link::new(
            "offset_free_body",
            None,
            Se3::identity(),
            JointModel::FIXED,
            inertia,
        )])
        .unwrap();
        let velocity = Twist::new(Vec3::new(0.3, -0.2, 0.4), Vec3::new(0.5, 0.1, -0.3));
        let gravity = Vec3::new(0.2, -9.8, 0.7);
        let external = [Wrench::new(
            Vec3::new(0.4, -0.3, 0.2),
            Vec3::new(1.0, -0.5, 0.7),
        )];
        let reference = free_floating_forward_dynamics(
            &model,
            FreeFloatingBaseState::new(Se3::identity(), velocity),
            &[],
            &[],
            &[],
            gravity,
            &external,
        )
        .unwrap();
        let rotated_pose = Se3::exp(Twist::new(
            Vec3::new(0.3, -0.4, 0.7),
            Vec3::new(1.2, -0.6, 0.8),
        ))
        .unwrap();
        let rotated_gravity = rotated_pose.transform_vector(gravity).unwrap();
        let rotated = free_floating_forward_dynamics(
            &model,
            FreeFloatingBaseState::new(rotated_pose, velocity),
            &[],
            &[],
            &[],
            rotated_gravity,
            &external,
        )
        .unwrap();
        assert_twist_close(
            rotated.base_spatial_acceleration_body,
            reference.base_spatial_acceleration_body,
            2.0e-9,
        );
        assert_twist_close(
            rotated.body_spatial_acceleration[0],
            reference.body_spatial_acceleration[0],
            2.0e-9,
        );
    }

    #[test]
    fn free_floating_aba_round_trips_through_prescribed_base_rnea() {
        let model = floating_pendulum_model();
        let base = FreeFloatingBaseState::new(
            Se3::identity(),
            Twist::new(Vec3::new(0.1, -0.2, 0.3), Vec3::new(0.4, 0.2, -0.1)),
        );
        let q = [0.3];
        let qd = [0.2];
        let applied = [0.7];
        let gravity = Vec3::new(0.0, -9.81, 0.0);
        let mut external = zero_wrenches(model.link_count());
        external[1] = Wrench::new(Vec3::new(0.1, -0.2, 0.3), Vec3::new(0.4, 0.2, -0.1));
        let forward =
            free_floating_forward_dynamics(&model, base, &q, &qd, &applied, gravity, &external)
                .unwrap();
        let inverse = inverse_dynamics(
            &model,
            BaseState::prescribed(
                base.world_from_base,
                base.twist_body,
                forward.base_spatial_acceleration_body,
            ),
            &q,
            &qd,
            &forward.generalized_acceleration,
            gravity,
            &external,
        )
        .unwrap();
        assert_close(inverse.generalized_force[0], applied[0], 3.0e-9);
        for residual in inverse.body_wrench[0].to_array() {
            assert_close(residual, 0.0, 3.0e-9);
        }
    }

    #[test]
    fn free_floating_boundary_refuses_nonfinite_and_redundant_inputs() {
        let model = ArticulatedModel::new(vec![Link::new(
            "finite_root",
            None,
            Se3::identity(),
            JointModel::FIXED,
            centered_inertia(1.0, 0.4, 0.5, 0.6),
        )])
        .unwrap();
        let invalid_base = FreeFloatingBaseState::new(
            Se3::identity(),
            Twist::new(Vec3::new(f64::NAN, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0)),
        );
        assert!(matches!(
            free_floating_forward_dynamics(
                &model,
                invalid_base,
                &[],
                &[],
                &[],
                Vec3::new(0.0, 0.0, 0.0),
                &zero_wrenches(1),
            ),
            Err(ArticulatedError::NonFinite {
                field: "base.twist_body",
                index: 0,
            })
        ));

        let redundant = ArticulatedModel::new(vec![Link::new(
            "redundant_root",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
            centered_inertia(1.0, 0.4, 0.5, 0.6),
        )])
        .unwrap();
        assert_eq!(
            redundant.free_floating_complexity(),
            Err(ArticulatedError::FloatingBaseRootJointNotFixed)
        );
        assert_eq!(
            free_floating_forward_dynamics(
                &redundant,
                FreeFloatingBaseState::stationary(Se3::identity()),
                &[0.0],
                &[0.0],
                &[0.0],
                Vec3::new(0.0, 0.0, 0.0),
                &zero_wrenches(1),
            ),
            Err(ArticulatedError::FloatingBaseRootJointNotFixed)
        );
    }

    #[test]
    fn floating_base_root_solver_refuses_singular_and_ill_conditioned_systems() {
        let mut nonfinite = Mat6::identity();
        nonfinite.m[10] = f64::INFINITY;
        assert!(matches!(
            solve_floating_base_system(
                &nonfinite,
                Wrench::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0)),
            ),
            Err(ArticulatedError::NonFinite {
                field: "free_floating_forward_dynamics.base_articulated_inertia",
                index: 10,
            })
        ));

        let mut nonsymmetric = Mat6::identity();
        nonsymmetric.m[1] = 1.0e-6;
        assert!(matches!(
            solve_floating_base_system(
                &nonsymmetric,
                Wrench::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0)),
            ),
            Err(ArticulatedError::NonSymmetricFloatingBaseInertia { .. })
        ));

        let ill_scaled = ArticulatedModel::new(vec![Link::new(
            "ill_scaled_root",
            None,
            Se3::identity(),
            JointModel::FIXED,
            SpatialInertia::new(1.0, Vec3::new(1.0e8, 0.0, 0.0), diagonal(1.0, 1.0, 1.0)).unwrap(),
        )])
        .unwrap();
        assert!(matches!(
            free_floating_forward_dynamics(
                &ill_scaled,
                FreeFloatingBaseState::stationary(Se3::identity()),
                &[],
                &[],
                &[],
                Vec3::new(0.0, 0.0, 0.0),
                &zero_wrenches(1),
            ),
            Err(ArticulatedError::SingularFloatingBaseInertia { .. })
        ));

        let mut ill_conditioned = Mat6::identity();
        ill_conditioned.m[35] = 5.0e-13;
        assert!(matches!(
            solve_floating_base_system(
                &ill_conditioned,
                Wrench::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0)),
            ),
            Err(ArticulatedError::IllConditionedFloatingBaseInertia { .. })
        ));
    }

    #[test]
    fn floating_base_root_solver_handles_coupling_and_origin_acceleration_is_explicit() {
        let mut coupled = Mat6::identity();
        coupled.m[1] = 0.2;
        coupled.m[6] = 0.2;
        coupled.m[22] = -0.3;
        coupled.m[27] = -0.3;
        let expected = Twist::new(Vec3::new(1.0, -2.0, 0.5), Vec3::new(0.25, -0.75, 1.5));
        let right_hand_side = mat6_apply_twist(&coupled, expected);
        let actual = solve_floating_base_system(&coupled, right_hand_side).unwrap();
        assert_twist_close(actual, expected, EPSILON);

        let body_twist = Twist::new(Vec3::new(0.0, 0.0, 2.0), Vec3::new(3.0, 4.0, 0.0));
        let spatial_acceleration = Twist::new(Vec3::new(0.1, 0.2, 0.3), Vec3::new(1.0, 2.0, 3.0));
        let origin = origin_linear_acceleration_body(spatial_acceleration, body_twist).unwrap();
        assert_close(origin.x, -7.0, EPSILON);
        assert_close(origin.y, 8.0, EPSILON);
        assert_close(origin.z, 3.0, EPSILON);
    }

    #[test]
    fn g1_catalog_runs_a_linear_storage_free_fall_solve_without_internal_actuation() {
        let catalog = crate::robot_models::unitree_g1_29dof().unwrap();
        let model = catalog.model();
        let complexity = model.free_floating_complexity().unwrap();
        assert_eq!(complexity.tree.links, 30);
        assert_eq!(complexity.tree.degrees_of_freedom, 29);
        assert_eq!(complexity.tree.dense_generalized_matrix_entries, 0);
        assert_eq!(complexity.tree.spatial_matrix_entries_per_link, 36);
        assert_eq!(complexity.base_degrees_of_freedom, 6);
        assert_eq!(complexity.fixed_root_solve_matrix_entries, 36);

        let zero = vec![0.0; model.dof_count()];
        let gravity = Vec3::new(0.0, 0.0, -9.81);
        let result = free_floating_forward_dynamics(
            model,
            FreeFloatingBaseState::stationary(Se3::identity()),
            &zero,
            &zero,
            &zero,
            gravity,
            &zero_wrenches(model.link_count()),
        )
        .unwrap();
        assert_twist_close(
            result.base_spatial_acceleration_body,
            Twist::new(Vec3::new(0.0, 0.0, 0.0), gravity),
            3.0e-9,
        );
        for acceleration in &result.generalized_acceleration {
            assert_close(*acceleration, 0.0, 3.0e-9);
        }

        // Uniform gravity cannot excite internal coordinates in unconstrained
        // free fall. Each link sees the same world acceleration expressed in
        // its own body frame; this catches a gravity sign or transform error
        // that a mere finite-value smoke assertion would miss.
        let kinematics =
            forward_kinematics(model, BaseState::stationary(Se3::identity()), &zero, &zero)
                .unwrap();
        for (link_index, acceleration) in result.body_spatial_acceleration.iter().enumerate() {
            let gravity_body = kinematics.world_from_link[link_index]
                .rotation()
                .inverse()
                .rotate(gravity)
                .unwrap();
            assert_twist_close(
                *acceleration,
                Twist::new(Vec3::new(0.0, 0.0, 0.0), gravity_body),
                3.0e-9,
            );
        }
    }

    #[test]
    fn model_reports_linear_articulated_working_set_and_checks_limits() {
        let limits = JointLimits::new(-1.0, 1.0, 2.0, 20.0).unwrap();
        let model = ArticulatedModel::new(vec![Link::new(
            "limited",
            None,
            Se3::identity(),
            JointModel::revolute(Vec3::new(0.0, 0.0, 2.0), Some(limits)).unwrap(),
            test_inertia(Vec3::new(0.5, 0.0, 0.0)),
        )])
        .unwrap();
        let complexity = model.complexity();
        assert_eq!(complexity.links, 1);
        assert_eq!(complexity.degrees_of_freedom, 1);
        assert_eq!(complexity.dense_generalized_matrix_entries, 0);
        assert_eq!(complexity.spatial_matrix_entries_per_link, 36);
        assert!(matches!(
            forward_kinematics(
                &model,
                BaseState::stationary(Se3::identity()),
                &[1.1],
                &[0.0]
            ),
            Err(ArticulatedError::JointLimitViolation { link: 0, .. })
        ));
        assert!(matches!(
            forward_kinematics(
                &model,
                BaseState::stationary(Se3::identity()),
                &[0.0],
                &[2.1]
            ),
            Err(ArticulatedError::JointVelocityLimitViolation { link: 0, .. })
        ));
        assert!(matches!(
            forward_dynamics(
                &model,
                BaseState::stationary(Se3::identity()),
                &[0.0],
                &[0.0],
                &[20.1],
                Vec3::new(0.0, -9.81, 0.0),
                &zero_wrenches(1),
            ),
            Err(ArticulatedError::JointEffortLimitViolation { link: 0, .. })
        ));
    }

    #[test]
    fn sameframe_fk_fast_path_matches_explicit_se3_adjoint_reference() {
        let r1 = So3::exp(So3Tangent::new(Vec3::new(0.3, -0.5, 0.2))).unwrap();
        let r2 = So3::exp(So3Tangent::new(Vec3::new(-0.4, 0.25, 0.6))).unwrap();
        let inertia = test_inertia(Vec3::new(0.1, 0.0, 0.0));
        let model = ArticulatedModel::new(vec![
            // 0: Identity Free root prop
            Link::new("root_free", None, Se3::identity(), JointModel::free(), inertia),
            // 1: TranslationOnly Revolute child
            Link::new(
                "arm_trans",
                Some(0),
                Se3::from_parts(So3::identity(), Vec3::new(0.4, -0.1, 0.2)).unwrap(),
                JointModel::revolute(Vec3::new(0.0, 1.0, 0.0), None).unwrap(),
                inertia,
            ),
            // 2: RotationOnly Ball child
            Link::new(
                "wrist_rot",
                Some(1),
                Se3::from_parts(r1, Vec3::new(0.0, 0.0, 0.0)).unwrap(),
                JointModel::ball(),
                inertia,
            ),
            // 3: General Fixed sensor child
            Link::new(
                "sensor_gen",
                Some(2),
                Se3::from_parts(r2, Vec3::new(0.15, 0.05, -0.08)).unwrap(),
                JointModel::FIXED,
                inertia,
            ),
            // 4: Second root tree with General offset and Prismatic joint
            Link::new(
                "slider_root",
                None,
                Se3::from_parts(r1, Vec3::new(-0.3, 0.7, 0.1)).unwrap(),
                JointModel::prismatic(Vec3::new(0.0, 0.0, 1.0), None).unwrap(),
                inertia,
            ),
        ])
        .unwrap();

        assert_eq!(model.link_frame_kind(0), Some(LinkFrameKind::Identity));
        assert_eq!(model.link_frame_kind(1), Some(LinkFrameKind::TranslationOnly));
        assert_eq!(model.link_frame_kind(2), Some(LinkFrameKind::RotationOnly));
        assert_eq!(model.link_frame_kind(3), Some(LinkFrameKind::General));
        assert_eq!(model.link_frame_kind(4), Some(LinkFrameKind::General));

        let r_free = So3::exp(So3Tangent::new(Vec3::new(0.2, 0.35, -0.4))).unwrap();
        let q_free = *r_free.as_quat();
        let r_ball = So3::exp(So3Tangent::new(Vec3::new(-0.25, 0.4, 0.15))).unwrap();
        let q_ball = *r_ball.as_quat();
        let qpos = vec![
            0.5, -0.3, 1.1, q_free.w, q_free.x, q_free.y, q_free.z, // Free
            0.65, // Revolute
            q_ball.w, q_ball.x, q_ball.y, q_ball.z, // Ball
            -0.22, // Prismatic
        ];
        let qvel = vec![
            1.2, -0.6, 0.4, 0.3, -0.8, 0.5, // Free
            -1.4, // Revolute
            0.7, -0.3, 0.9, // Ball
            0.85, // Prismatic
        ];

        let bases = [
            BaseState::stationary(Se3::identity()),
            BaseState::prescribed(
                Se3::from_parts(r2, Vec3::new(1.0, -2.0, 0.5)).unwrap(),
                Twist::new(Vec3::new(0.2, -0.4, 0.3), Vec3::new(-1.1, 0.7, 0.25)),
                Twist::zero(),
            ),
        ];

        for base in bases {
            let fast = forward_kinematics(&model, base, &qpos, &qvel).unwrap();
            // Compute unoptimized explicit Se3::compose + inverse().adjoint() reference.
            let mut ref_poses = vec![Se3::identity(); model.link_count()];
            let mut ref_twists = vec![Twist::zero(); model.link_count()];
            for (li, link) in model.links().iter().enumerate() {
                let (pfc, vj) = if link.joint().dof_count() <= 1 {
                    let coord = model.qpos_adr(li).map_or(0.0, |a| qpos[a]);
                    let rate = model.dof_index(li).map_or(0.0, |d| qvel[d]);
                    (
                        link.parent_from_child_zero()
                            .compose(link.joint().motion(coord).unwrap())
                            .unwrap(),
                        link.joint().motion_subspace().scale(rate),
                    )
                } else {
                    let (jm, sub) = link
                        .joint()
                        .eval_pose_and_subspace(li, model.link_qpos(li, &qpos))
                        .unwrap();
                    let (v_j, _) = link.joint().velocity_and_bias(&sub, model.link_qvel(li, &qvel));
                    (link.parent_from_child_zero().compose(jm).unwrap(), v_j)
                };
                let (wp, vp) = match link.parent() {
                    Some(p) => (ref_poses[p], ref_twists[p]),
                    None => (base.world_from_base, base.twist_body),
                };
                ref_poses[li] = wp.compose(pfc).unwrap();
                ref_twists[li] = pfc.inverse().unwrap().adjoint().apply_twist(vp).plus(vj);

                let dp = fast.world_from_link[li].translation() - ref_poses[li].translation();
                assert!(dp.dot(dp) < 1.0e-28, "link {li} translation drift");
                let r_diff = fast.world_from_link[li]
                    .rotation()
                    .inverse()
                    .compose(ref_poses[li].rotation())
                    .unwrap()
                    .log();
                assert!(r_diff.angular.dot(r_diff.angular) < 1.0e-28, "link {li} rotation drift");
                assert_twist_close(fast.body_twist[li], ref_twists[li], 1.0e-13);
            }
        }
    }
}
