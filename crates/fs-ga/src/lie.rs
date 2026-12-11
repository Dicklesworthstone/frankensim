//! Lie-group façades for the existing PGA kinematics owner.
//!
//! This module does not introduce another pose representation. [`So3`] is a
//! validated, canonical façade over [`Quat`], and [`Se3`] is a validated,
//! canonical façade over [`Motor`]. The fixed-size matrices below are boundary
//! views for differentials and frame changes only.
//!
//! Conventions are explicit throughout:
//! - twists use `[angular, linear]` ordering;
//! - wrenches use the dual `[torque, force]` ordering;
//! - `space_*` means a left perturbation, `Exp(delta) * group`;
//! - `body_*` means a right perturbation, `group * Exp(delta)`;
//! - a pose maps coordinates from its local/body frame into its parent/space
//!   frame, so its adjoint maps body-coordinate twists to space coordinates.

use crate::GaError;
use crate::facade::{Quat, Vec3};
use crate::mv::Pga;
use crate::pga::{
    EVEN_BLADES, Motor, Point, axis_bivector, exp_bivector, ideal_bivector, motor_log,
};
use fs_math::det;

/// Accepted defect for a quaternion or PGA motor supplied at the validated
/// boundary. Accepted values are never rescaled; this is a check, not hidden
/// normalization.
pub const UNIT_TOLERANCE: f64 = 4.0e-12;

// The blade bit of the ideal basis vector `e0`: a motor coordinate whose blade
// holds it carries a length.
const IDEAL_BLADE_BIT: usize = 1;
// Up to this translation, in the caller's length unit, the ideal components of
// an SE(3) unit defect are compared as they are, like the Euclidean ones.
const ABSOLUTE_TRANSLATION_SCALE: f64 = 1.0;

const FORBIDDEN_COMPONENT_TOLERANCE: f64 = 0.0;
const PURE_ROTATION_TRANSLATION_TOLERANCE: f64 = 0.0;
const DEGENERATE_NORM_SQUARED: f64 = f64::MIN_POSITIVE;
const SMALL_ANGLE_SQUARED: f64 = 1.0e-12;
// The SO(3) Jacobian's coefficients take their Taylor series below this
// theta^2, as the directional differentials in `lie_differential` do.
const JACOBIAN_SERIES_ANGLE_SQUARED: f64 = 0.01;
const JACOBIAN_SINGULAR_SINE: f64 = 1.0e-12;
// At theta <= 1/32 the first omitted term of A is theta^6/9!, and
// A multiplies at least one angular cross product. The absolute error of
// the coupling block from all three Taylor tails is below roundoff here.
const SE3_TAYLOR_ANGLE_SQUARED: f64 = 1.0 / 1024.0;

/// Row-major 3×3 boundary matrix.
///
/// This is intentionally not a rotation/pose authority. Use [`So3`] for group
/// operations and this type only for linear maps and interoperability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mat3 {
    /// Row-major entries.
    pub m: [f64; 9],
}

impl Mat3 {
    /// Identity matrix.
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            m: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        }
    }

    /// Zero matrix.
    #[must_use]
    pub const fn zero() -> Self {
        Self { m: [0.0; 9] }
    }

    /// Apply the linear map to a vector.
    #[must_use]
    pub fn apply(self, value: Vec3) -> Vec3 {
        Vec3::new(
            self.m[0] * value.x + self.m[1] * value.y + self.m[2] * value.z,
            self.m[3] * value.x + self.m[4] * value.y + self.m[5] * value.z,
            self.m[6] * value.x + self.m[7] * value.y + self.m[8] * value.z,
        )
    }

    /// Matrix product, with `rhs` applied first.
    #[must_use]
    pub fn compose(self, rhs: Self) -> Self {
        let mut out = [0.0; 9];
        let mut row = 0;
        while row < 3 {
            let mut col = 0;
            while col < 3 {
                let mut inner = 0;
                while inner < 3 {
                    out[row * 3 + col] += self.m[row * 3 + inner] * rhs.m[inner * 3 + col];
                    inner += 1;
                }
                col += 1;
            }
            row += 1;
        }
        Self { m: out }
    }

    /// Matrix transpose.
    #[must_use]
    pub fn transpose(self) -> Self {
        Self {
            m: [
                self.m[0], self.m[3], self.m[6], self.m[1], self.m[4], self.m[7], self.m[2],
                self.m[5], self.m[8],
            ],
        }
    }

    /// Largest absolute entry.
    #[must_use]
    pub fn max_abs(self) -> f64 {
        max_abs_slice(&self.m)
    }

    fn add_scaled(self, rhs: Self, scale: f64) -> Self {
        let mut out = self.m;
        let mut i = 0;
        while i < 9 {
            out[i] += scale * rhs.m[i];
            i += 1;
        }
        Self { m: out }
    }
}

/// Row-major 6×6 boundary matrix for twists and wrenches.
///
/// Coordinates are ordered `[angular, linear]` (or dually
/// `[torque, force]`). It is not a pose authority.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mat6 {
    /// Row-major entries.
    pub m: [f64; 36],
}

impl Mat6 {
    /// Identity matrix.
    #[must_use]
    pub const fn identity() -> Self {
        let mut m = [0.0; 36];
        m[0] = 1.0;
        m[7] = 1.0;
        m[14] = 1.0;
        m[21] = 1.0;
        m[28] = 1.0;
        m[35] = 1.0;
        Self { m }
    }

    /// Zero matrix.
    #[must_use]
    pub const fn zero() -> Self {
        Self { m: [0.0; 36] }
    }

    /// Matrix product, with `rhs` applied first.
    #[must_use]
    pub fn compose(self, rhs: Self) -> Self {
        let mut out = [0.0; 36];
        let mut row = 0;
        while row < 6 {
            let mut col = 0;
            while col < 6 {
                let mut inner = 0;
                while inner < 6 {
                    out[row * 6 + col] += self.m[row * 6 + inner] * rhs.m[inner * 6 + col];
                    inner += 1;
                }
                col += 1;
            }
            row += 1;
        }
        Self { m: out }
    }

    /// Matrix transpose.
    #[must_use]
    pub fn transpose(self) -> Self {
        let mut out = [0.0; 36];
        let mut row = 0;
        while row < 6 {
            let mut col = 0;
            while col < 6 {
                out[row * 6 + col] = self.m[col * 6 + row];
                col += 1;
            }
            row += 1;
        }
        Self { m: out }
    }

    /// Apply to a twist, retaining product and reduction roundoffs per row.
    #[must_use]
    pub fn apply_twist(self, value: Twist) -> Twist {
        let out = self.apply_array(value.to_array());
        Twist::new(
            Vec3::new(out[0], out[1], out[2]),
            Vec3::new(out[3], out[4], out[5]),
        )
    }

    /// Apply to a wrench in `[torque, force]` ordering, retaining product and
    /// reduction roundoffs per row. This does not recover precision already
    /// lost when the supplied matrix coefficients were formed.
    #[must_use]
    pub fn apply_wrench(self, value: Wrench) -> Wrench {
        let out = self.apply_array(value.to_array());
        Wrench::new(
            Vec3::new(out[0], out[1], out[2]),
            Vec3::new(out[3], out[4], out[5]),
        )
    }

    /// Largest absolute entry.
    #[must_use]
    pub fn max_abs(self) -> f64 {
        max_abs_slice(&self.m)
    }

    fn apply_array(self, value: [f64; 6]) -> [f64; 6] {
        core::array::from_fn(|row| {
            compensated_dot6(core::array::from_fn(|col| self.m[row * 6 + col]), value)
        })
    }

    fn norm_infinity(self) -> f64 {
        let mut maximum = 0.0_f64;
        let mut row = 0;
        while row < 6 {
            let mut sum = 0.0;
            let mut col = 0;
            while col < 6 {
                sum += self.m[row * 6 + col].abs();
                col += 1;
            }
            maximum = maximum.max(sum);
            row += 1;
        }
        maximum
    }
}

/// Tangent vector in `so(3)`, represented by an angular rotation vector in
/// radians.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct So3Tangent {
    /// Angular coordinates in radians.
    pub angular: Vec3,
}

impl So3Tangent {
    /// Construct an `so(3)` tangent.
    #[must_use]
    pub const fn new(angular: Vec3) -> Self {
        Self { angular }
    }

    /// Uniform scaling in the Lie algebra.
    #[must_use]
    pub fn scale(self, scale: f64) -> Self {
        Self::new(self.angular.scale(scale))
    }
}

/// A spatial/body twist in `[angular, linear]` ordering.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Twist {
    /// Angular velocity/rotation-vector part.
    pub angular: Vec3,
    /// Linear velocity/translation-generator part.
    pub linear: Vec3,
}

impl Twist {
    /// Construct a twist using the crate-wide `[angular, linear]` convention.
    #[must_use]
    pub const fn new(angular: Vec3, linear: Vec3) -> Self {
        Self { angular, linear }
    }

    /// Zero twist.
    #[must_use]
    pub const fn zero() -> Self {
        Self::new(
            Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
        )
    }

    /// Uniform scaling in `se(3)`.
    #[must_use]
    pub fn scale(self, scale: f64) -> Self {
        Self::new(self.angular.scale(scale), self.linear.scale(scale))
    }

    /// Vector-space sum.
    #[must_use]
    pub fn plus(self, rhs: Self) -> Self {
        Self::new(self.angular + rhs.angular, self.linear + rhs.linear)
    }

    /// Vector-space difference.
    #[must_use]
    pub fn minus(self, rhs: Self) -> Self {
        Self::new(self.angular - rhs.angular, self.linear - rhs.linear)
    }

    /// Lie bracket `[self, rhs]` in `[angular, linear]` coordinates.
    #[must_use]
    pub fn bracket(self, rhs: Self) -> Self {
        Self::new(
            self.angular.cross(rhs.angular),
            self.angular.cross(rhs.linear) + self.linear.cross(rhs.angular),
        )
    }

    /// The adjoint-representation matrix `ad_self`, satisfying
    /// `ad_self * rhs = [self, rhs]`.
    #[must_use]
    pub fn ad(self) -> Mat6 {
        let angular_hat = hat(self.angular);
        let linear_hat = hat(self.linear);
        let mut out = Mat6::zero();
        set_mat3_block(&mut out, 0, 0, angular_hat);
        set_mat3_block(&mut out, 1, 0, linear_hat);
        set_mat3_block(&mut out, 1, 1, angular_hat);
        out
    }

    /// Transform body coordinates into space coordinates with a pose adjoint.
    ///
    /// Apply `omega_s = R omega_b`, `v_s = R v_b + p cross omega_s`
    /// directly. This retains the compensated moment-arm action instead of
    /// first rounding it into the entries of a dense 6-by-6 matrix.
    #[must_use]
    pub fn transform_by(self, pose: &Se3) -> Self {
        let rotation = pose.rotation().matrix();
        let angular = rotation.apply(self.angular);
        Self::new(
            angular,
            rotation.apply(self.linear) + pose.translation().cross(angular),
        )
    }

    /// Coordinates as `[wx, wy, wz, vx, vy, vz]`.
    #[must_use]
    pub const fn to_array(self) -> [f64; 6] {
        [
            self.angular.x,
            self.angular.y,
            self.angular.z,
            self.linear.x,
            self.linear.y,
            self.linear.z,
        ]
    }
}

/// A wrench dual to [`Twist`], in `[torque, force]` ordering.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Wrench {
    /// Torque/moment part.
    pub torque: Vec3,
    /// Force part.
    pub force: Vec3,
}

impl Wrench {
    /// Construct a wrench using `[torque, force]` ordering.
    #[must_use]
    pub const fn new(torque: Vec3, force: Vec3) -> Self {
        Self { torque, force }
    }

    /// Dual pairing `torque·angular + force·linear` (instantaneous power
    /// when the coordinates carry physical rates and forces).
    ///
    /// Compensate all six products in one reduction. Separately rounding
    /// torque power and translational power can erase their finite signed
    /// difference, including reaction work after changing the torque origin.
    #[must_use]
    pub fn pairing(self, twist: Twist) -> f64 {
        compensated_dot6(self.to_array(), twist.to_array())
    }

    /// Transform body coordinates into space coordinates with the coadjoint
    /// `Ad_pose^{-T}`, preserving [`Wrench::pairing`].
    ///
    /// Apply `f_s = R f_b`, `tau_s = R tau_b + p cross f_s` directly.
    /// The compensated cross product preserves small moments of nearly radial
    /// forces, which a preassembled dense coadjoint can round away. The
    /// existing matrix API remains available as an interchange view.
    #[must_use]
    pub fn transform_by(self, pose: &Se3) -> Self {
        let rotation = pose.rotation().matrix();
        let force = rotation.apply(self.force);
        Self::new(
            rotation.apply(self.torque) + pose.translation().cross(force),
            force,
        )
    }

    /// Coordinates as `[tx, ty, tz, fx, fy, fz]`.
    #[must_use]
    pub const fn to_array(self) -> [f64; 6] {
        [
            self.torque.x,
            self.torque.y,
            self.torque.z,
            self.force.x,
            self.force.y,
            self.force.z,
        ]
    }
}

// Fixed-size Dot2: TwoProd recovers each product tail and TwoSum recovers
// each reduction tail. No allocation, arbitrary-precision type or data-sized
// loop enters the canonical spatial-vector path. Finite-product arithmetic
// has compensated accuracy, not an interval enclosure or exact rounding.
fn compensated_dot6(lhs: [f64; 6], rhs: [f64; 6]) -> f64 {
    let mut sum = 0.0;
    let mut correction = 0.0;
    for i in 0..6 {
        let product = lhs[i] * rhs[i];
        let (next, tail) = fs_math::eft::two_sum(sum, product);
        correction += fs_math::eft::two_prod_tail(lhs[i], rhs[i], product) + tail;
        sum = next;
    }
    if sum.is_finite() {
        sum + correction
    } else {
        // EFT residuals of infinities are NaN; preserve the ordinary ordered
        // reduction's infinity/NaN rather than treating those tails as data.
        sum
    }
}

/// Validated, canonical `SO(3)` façade backed by the existing [`Quat`].
///
/// Construction checks unit norm but never silently normalizes. The quaternion
/// double cover is canonicalized to the nonnegative-scalar hemisphere, with a
/// deterministic lexicographic tie-break at exactly π.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct So3 {
    quat: Quat,
}

impl So3 {
    /// Identity rotation.
    #[must_use]
    pub fn identity() -> Self {
        Self {
            quat: Quat::identity(),
        }
    }

    /// Validate and canonicalize an existing quaternion without rescaling it.
    ///
    /// # Errors
    /// Refuses non-finite, degenerate, or non-unit input.
    pub fn try_from_quat(quat: Quat) -> Result<Self, GaError> {
        validate_finite(&[quat.w, quat.x, quat.y, quat.z], "SO(3) quaternion")?;
        let norm_squared = quat.w * quat.w + quat.x * quat.x + quat.y * quat.y + quat.z * quat.z;
        if norm_squared <= DEGENERATE_NORM_SQUARED {
            return Err(GaError::DegenerateNorm {
                context: "SO(3) quaternion",
                norm_squared,
            });
        }
        let defect = (norm_squared - 1.0).abs();
        if defect > UNIT_TOLERANCE {
            return Err(GaError::NotUnit {
                context: "SO(3) quaternion",
                defect,
                tolerance: UNIT_TOLERANCE,
            });
        }
        Ok(Self {
            quat: canonical_quat(quat),
        })
    }

    /// Validate a PGA motor as a pure rotation.
    ///
    /// # Errors
    /// Refuses invalid motors and motors with non-negligible translation.
    pub fn try_from_motor(motor: Motor) -> Result<Self, GaError> {
        let pose = Se3::try_from_motor(motor)?;
        let translation = pose.translation();
        let defect = translation.norm();
        if defect > PURE_ROTATION_TRANSLATION_TOLERANCE {
            return Err(GaError::InvalidRepresentation {
                context: "SO(3) motor translation",
                defect,
                tolerance: PURE_ROTATION_TRANSLATION_TOLERANCE,
            });
        }
        Ok(pose.rotation())
    }

    /// Borrow the authoritative quaternion façade.
    #[must_use]
    pub const fn as_quat(&self) -> &Quat {
        &self.quat
    }

    /// Convert to the existing PGA rotor by bitwise component relabeling.
    #[must_use]
    pub fn to_motor(self) -> Motor {
        self.quat.to_rotor()
    }

    /// Lie exponential from an angular rotation vector.
    ///
    /// # Errors
    /// Refuses non-finite coordinates.
    pub fn exp(tangent: So3Tangent) -> Result<Self, GaError> {
        validate_vec3(tangent.angular, "SO(3) exponential")?;
        let theta_squared = tangent.angular.dot(tangent.angular);
        let (scalar, vector_scale) = if theta_squared < SMALL_ANGLE_SQUARED {
            let theta_fourth = theta_squared * theta_squared;
            (
                1.0 - theta_squared / 8.0 + theta_fourth / 384.0,
                0.5 - theta_squared / 48.0 + theta_fourth / 3840.0,
            )
        } else {
            let theta = det::sqrt(theta_squared);
            let half = 0.5 * theta;
            let (s, c) = det::no_fma::sin_cos(half);
            (c, s / theta)
        };
        Self::try_from_quat(Quat {
            w: scalar,
            x: vector_scale * tangent.angular.x,
            y: vector_scale * tangent.angular.y,
            z: vector_scale * tangent.angular.z,
        })
    }

    /// Principal logarithm, with rotation-vector magnitude in `[0, π]`.
    #[must_use]
    pub fn log(self) -> So3Tangent {
        let vector = Vec3::new(self.quat.x, self.quat.y, self.quat.z);
        let vector_norm = vector.norm();
        let scale = if vector_norm < f64::EPSILON {
            // atan2(n, w) / n = 1/w - n²/(3w³) + O(n⁴).
            let inverse_w = 1.0 / self.quat.w;
            2.0 * (inverse_w - vector_norm * vector_norm * inverse_w.powi(3) / 3.0)
        } else {
            2.0 * det::no_fma::atan2(vector_norm, self.quat.w) / vector_norm
        };
        So3Tangent::new(vector.scale(scale))
    }

    /// Compose rotations, applying `rhs` first.
    ///
    /// # Errors
    /// Refuses a result whose accumulated roundoff crosses the unit tolerance.
    pub fn compose(self, rhs: Self) -> Result<Self, GaError> {
        Self::try_from_quat(self.quat * rhs.quat)
    }

    /// Group inverse.
    #[must_use]
    pub fn inverse(self) -> Self {
        Self {
            quat: canonical_quat(self.quat.conjugate()),
        }
    }

    /// Rotate a finite vector.
    ///
    /// # Errors
    /// Refuses non-finite vector coordinates.
    pub fn rotate(self, value: Vec3) -> Result<Vec3, GaError> {
        validate_vec3(value, "SO(3) vector transform")?;
        Ok(self.quat.rotate(value))
    }

    /// Lower to a 3×3 matrix boundary view.
    #[must_use]
    pub fn matrix(self) -> Mat3 {
        rotation_matrix(self.quat)
    }

    /// Right/body perturbation: `self * Exp(delta_body)`.
    ///
    /// # Errors
    /// Propagates exponential or composition validation failures.
    pub fn body_plus(self, delta_body: So3Tangent) -> Result<Self, GaError> {
        self.compose(Self::exp(delta_body)?)
    }

    /// Left/space perturbation: `Exp(delta_space) * self`.
    ///
    /// # Errors
    /// Propagates exponential or composition validation failures.
    pub fn space_plus(self, delta_space: So3Tangent) -> Result<Self, GaError> {
        Self::exp(delta_space)?.compose(self)
    }

    /// Right/body difference `Log(reference^{-1} * self)`.
    ///
    /// # Errors
    /// Refuses accumulated group-invariant drift.
    pub fn body_minus(self, reference: Self) -> Result<So3Tangent, GaError> {
        Ok(reference.inverse().compose(self)?.log())
    }

    /// Left/space difference `Log(self * reference^{-1})`.
    ///
    /// # Errors
    /// Refuses accumulated group-invariant drift.
    pub fn space_minus(self, reference: Self) -> Result<So3Tangent, GaError> {
        Ok(self.compose(reference.inverse())?.log())
    }
}

impl TryFrom<Quat> for So3 {
    type Error = GaError;

    fn try_from(value: Quat) -> Result<Self, Self::Error> {
        Self::try_from_quat(value)
    }
}

/// Validated, canonical `SE(3)` façade backed by the existing PGA [`Motor`].
///
/// Construction checks even-grade and unit-motor invariants without silently
/// renormalizing. The motor double cover uses the same deterministic branch as
/// [`So3`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Se3 {
    motor: Motor,
}

impl Se3 {
    /// Identity rigid motion.
    #[must_use]
    pub fn identity() -> Self {
        Self {
            motor: Motor::identity(),
        }
    }

    /// Validate and canonicalize an existing PGA motor without rescaling it.
    ///
    /// The unit check takes `M M̃ − 1` component by component. Its rotor part
    /// is held to [`UNIT_TOLERANCE`] absolutely. Its ideal part, a length, is
    /// held to it absolutely up to one length unit of translation and relative
    /// to the translation beyond, where an exactly built motor's rounding
    /// grows with it.
    ///
    /// # Errors
    /// Refuses non-finite, non-even, degenerate, or non-unit input.
    pub fn try_from_motor(motor: Motor) -> Result<Self, GaError> {
        validate_finite(&motor.0.0, "SE(3) motor")?;
        let mut forbidden_defect = 0.0_f64;
        let mut index = 0;
        while index < Pga::BLADES {
            if !EVEN_BLADES.contains(&index) {
                forbidden_defect = forbidden_defect.max(motor.0.0[index].abs());
            }
            index += 1;
        }
        if forbidden_defect > FORBIDDEN_COMPONENT_TOLERANCE {
            return Err(GaError::InvalidRepresentation {
                context: "SE(3) motor grade",
                defect: forbidden_defect,
                tolerance: FORBIDDEN_COMPONENT_TOLERANCE,
            });
        }
        // With the odd part exactly zero (as a composed or exponentiated motor's is), the even ⊗ even
        // kernel gives the same product `M·M̃` bit for bit: every term the dense product keeps has two
        // even factors and comes in the kernel's blade order too, and the kernel's other terms have a
        // zero factor or a zero sign, so with finite factors they are ±0, which leave unchanged a sum
        // that starts at +0 (such a sum is never −0).
        let product = if forbidden_defect == 0.0 {
            motor.compose(&motor.reverse()).0
        } else {
            motor.0.gp(&motor.0.reverse())
        };
        let norm_squared = product.scalar_part();
        if norm_squared <= DEGENERATE_NORM_SQUARED {
            return Err(GaError::DegenerateNorm {
                context: "SE(3) motor",
                norm_squared,
            });
        }
        let defect = se3_unit_defect_from_product(&motor, &product);
        if !defect.is_finite() {
            return Err(GaError::NonFinite {
                context: "SE(3) motor unit defect",
                index: 0,
            });
        }
        if defect > UNIT_TOLERANCE {
            return Err(GaError::NotUnit {
                context: "SE(3) motor",
                defect,
                tolerance: UNIT_TOLERANCE,
            });
        }
        let quat = Quat::from_rotor(&motor);
        let mut motor = if canonical_quat_needs_flip(quat) {
            Motor(motor.0.scale(-1.0))
        } else {
            motor
        };
        for coordinate in &mut motor.0.0 {
            *coordinate = positive_zero(*coordinate);
        }
        Ok(Self { motor })
    }

    /// Construct from validated rotation and finite translation.
    ///
    /// # Errors
    /// Refuses non-finite translation or an invalid generated motor.
    pub fn from_parts(rotation: So3, translation: Vec3) -> Result<Self, GaError> {
        validate_vec3(translation, "SE(3) translation")?;
        Self::try_from_motor(Motor::from_parts(*rotation.as_quat(), translation))
    }

    /// Borrow the authoritative PGA motor.
    #[must_use]
    pub const fn as_motor(&self) -> &Motor {
        &self.motor
    }

    /// Validated rotation component.
    #[must_use]
    pub fn rotation(self) -> So3 {
        So3 {
            quat: canonical_quat(Quat::from_rotor(&self.motor)),
        }
    }

    /// Translation component in the parent/space frame.
    #[must_use]
    pub fn translation(self) -> Vec3 {
        self.motor.to_parts().1
    }

    /// Lie exponential from a twist in `[angular, linear]` coordinates.
    ///
    /// This is the existing PGA bivector exponential under the explicit
    /// identification `B = -½(axis(angular) + ideal(linear))`.
    ///
    /// # Errors
    /// Refuses non-finite coordinates or a generated motor outside the
    /// validated unit tolerance.
    pub fn exp(twist: Twist) -> Result<Self, GaError> {
        validate_twist(twist, "SE(3) exponential")?;
        let bivector = axis_bivector(twist.angular.x, twist.angular.y, twist.angular.z)
            .add(&ideal_bivector(
                twist.linear.x,
                twist.linear.y,
                twist.linear.z,
            ))
            .scale(-0.5);
        Self::try_from_motor(exp_bivector(&bivector))
    }

    /// Principal logarithm in `[angular, linear]` coordinates.
    ///
    /// The existing PGA `motor_log` chooses the canonical motor branch, so the
    /// angular magnitude is in `[0, π]`.
    #[must_use]
    pub fn log(self) -> Twist {
        let bivector = motor_log(&self.motor);
        Twist::new(
            Vec3::new(
                -2.0 * bivector.0[0b1100],
                2.0 * bivector.0[0b1010],
                -2.0 * bivector.0[0b0110],
            ),
            Vec3::new(
                -2.0 * bivector.0[0b0011],
                -2.0 * bivector.0[0b0101],
                -2.0 * bivector.0[0b1001],
            ),
        )
    }

    /// Compose poses, applying `rhs` first.
    ///
    /// # Errors
    /// Refuses a result whose accumulated roundoff crosses the unit tolerance.
    pub fn compose(self, rhs: Self) -> Result<Self, GaError> {
        Self::try_from_motor(self.motor.compose(&rhs.motor))
    }

    /// Group inverse.
    ///
    /// # Errors
    /// Refuses a result outside the validated group invariants.
    pub fn inverse(self) -> Result<Self, GaError> {
        Self::try_from_motor(self.motor.reverse())
    }

    /// Transform a point from body/local coordinates to parent/space
    /// coordinates.
    ///
    /// # Errors
    /// Propagates an impossible ideal-point result.
    pub fn transform_point(self, point: Vec3) -> Result<Vec3, GaError> {
        validate_vec3(point, "SE(3) point transform")?;
        let out = self
            .motor
            .transform_point(Point::new(point.x, point.y, point.z))?;
        Ok(Vec3::new(out.x, out.y, out.z))
    }

    /// Transform a free finite vector (rotation only).
    ///
    /// # Errors
    /// Refuses non-finite vector coordinates.
    pub fn transform_vector(self, vector: Vec3) -> Result<Vec3, GaError> {
        self.rotation().rotate(vector)
    }

    /// Group adjoint mapping body-coordinate twists to space coordinates.
    #[must_use]
    pub fn adjoint(self) -> Mat6 {
        let rotation = self.rotation().matrix();
        let translation_cross_rotation = hat(self.translation()).compose(rotation);
        let mut out = Mat6::zero();
        set_mat3_block(&mut out, 0, 0, rotation);
        set_mat3_block(&mut out, 1, 0, translation_cross_rotation);
        set_mat3_block(&mut out, 1, 1, rotation);
        out
    }

    /// Coadjoint `Ad_self^{-T}` mapping body-coordinate wrenches to space
    /// coordinates while preserving the twist/wrench dual pairing.
    #[must_use]
    pub fn coadjoint(self) -> Mat6 {
        let rotation = self.rotation().matrix();
        let translation_cross_rotation = hat(self.translation()).compose(rotation);
        let mut out = Mat6::zero();
        set_mat3_block(&mut out, 0, 0, rotation);
        set_mat3_block(&mut out, 0, 1, translation_cross_rotation);
        set_mat3_block(&mut out, 1, 1, rotation);
        out
    }

    /// Right/body perturbation: `self * Exp(delta_body)`.
    ///
    /// # Errors
    /// Propagates exponential or composition validation failures.
    pub fn body_plus(self, delta_body: Twist) -> Result<Self, GaError> {
        self.compose(Self::exp(delta_body)?)
    }

    /// Left/space perturbation: `Exp(delta_space) * self`.
    ///
    /// # Errors
    /// Propagates exponential or composition validation failures.
    pub fn space_plus(self, delta_space: Twist) -> Result<Self, GaError> {
        Self::exp(delta_space)?.compose(self)
    }

    /// Right/body difference `Log(reference^{-1} * self)`.
    ///
    /// # Errors
    /// Refuses accumulated group-invariant drift.
    pub fn body_minus(self, reference: Self) -> Result<Twist, GaError> {
        Ok(reference.inverse()?.compose(self)?.log())
    }

    /// Left/space difference `Log(self * reference^{-1})`.
    ///
    /// # Errors
    /// Refuses accumulated group-invariant drift.
    pub fn space_minus(self, reference: Self) -> Result<Twist, GaError> {
        Ok(self.compose(reference.inverse()?)?.log())
    }

    /// Left-trivialized differential of `Exp` at `twist` in closed block form.
    /// The lower-left block is linear in the translation generator.
    ///
    /// # Errors
    /// Refuses non-finite coordinates, angular magnitude, or matrix entries.
    pub fn left_jacobian(twist: Twist) -> Result<Se3Jacobian, GaError> {
        se3_jacobian(twist, false, "SE(3) left Jacobian")
    }

    /// Right-trivialized differential of `Exp` at `twist`.
    ///
    /// # Errors
    /// Has the same structured refusal policy as [`Se3::left_jacobian`].
    pub fn right_jacobian(twist: Twist) -> Result<Se3Jacobian, GaError> {
        se3_jacobian(twist.scale(-1.0), false, "SE(3) right Jacobian")
    }

    /// Inverse left-trivialized differential of `Exp` at `twist`.
    ///
    /// # Errors
    /// Has the same finite-domain checks as [`Se3::left_jacobian`] and
    /// refuses the rotational singularities near nonzero multiples of `2π`,
    /// where `|sin(θ/2)| < 1e-12`.
    pub fn left_jacobian_inverse(twist: Twist) -> Result<Se3Jacobian, GaError> {
        se3_jacobian(twist, true, "SE(3) left inverse Jacobian")
    }

    /// Inverse right-trivialized differential of `Exp` at `twist`.
    ///
    /// # Errors
    /// Has the same structured refusal policy as [`Se3::left_jacobian_inverse`].
    pub fn right_jacobian_inverse(twist: Twist) -> Result<Se3Jacobian, GaError> {
        se3_jacobian(twist.scale(-1.0), true, "SE(3) right inverse Jacobian")
    }
}

impl TryFrom<Motor> for Se3 {
    type Error = GaError;

    fn try_from(value: Motor) -> Result<Self, Self::Error> {
        Self::try_from_motor(value)
    }
}

/// Deterministic `SE(3)` exponential differential or inverse, with its
/// numerical evaluation receipt.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Se3Jacobian {
    /// The 6×6 differential or inverse in `[angular, linear]` ordering.
    pub matrix: Mat6,
    /// Terms per small-angle coupling polynomial. Zero for the closed form
    /// and pure translations.
    pub terms_used: usize,
    /// Conservative infinity-norm error estimate for Taylor truncation and
    /// floating-point evaluation, including amplification in the inverse.
    /// This is a working-precision estimate, without interval certification.
    pub tail_bound: f64,
    /// Infinity norm of `ad(twist)`, for diagnostics. May be infinite when a
    /// row sum overflows even though the matrix entries are representable.
    pub ad_norm: f64,
}

impl Se3Jacobian {
    /// Apply the differential to a twist.
    #[must_use]
    pub fn apply(self, twist: Twist) -> Twist {
        self.matrix.apply_twist(twist)
    }
}

/// `SO(3)` left Jacobian `J_l(phi)` with analytic small-angle limits.
///
/// # Errors
/// Refuses non-finite angular coordinates.
pub fn so3_left_jacobian(phi: So3Tangent) -> Result<Mat3, GaError> {
    so3_jacobian(phi.angular, 1.0)
}

/// `SO(3)` right Jacobian `J_r(phi) = J_l(-phi)`.
///
/// # Errors
/// Refuses non-finite angular coordinates.
pub fn so3_right_jacobian(phi: So3Tangent) -> Result<Mat3, GaError> {
    so3_jacobian(phi.angular, -1.0)
}

/// Inverse `SO(3)` left Jacobian with analytic zero-angle limit and an
/// explicit refusal at nonzero `2π` singularities.
///
/// # Errors
/// Refuses non-finite coordinates or a singular/ill-conditioned branch.
pub fn so3_left_jacobian_inverse(phi: So3Tangent) -> Result<Mat3, GaError> {
    so3_jacobian_inverse(phi.angular, 1.0)
}

/// Inverse `SO(3)` right Jacobian.
///
/// # Errors
/// Refuses non-finite coordinates or a singular/ill-conditioned branch.
pub fn so3_right_jacobian_inverse(phi: So3Tangent) -> Result<Mat3, GaError> {
    so3_jacobian_inverse(phi.angular, -1.0)
}

fn so3_jacobian(phi: Vec3, handedness: f64) -> Result<Mat3, GaError> {
    validate_vec3(phi, "SO(3) Jacobian")?;
    let theta_squared = phi.dot(phi);
    // a = (1 - cos theta)/theta^2 and b = (theta - sin theta)/theta^3. Their
    // closed forms cancel at small angles: 1 - cos theta keeps only about
    // log10(theta^2/eps) digits, so a carried a relative error near 1e-4 just
    // above theta = 1e-6, where a series that stopped at theta^2 = 1e-12 handed
    // over. Below theta^2 = 0.01 the series are exact to rounding (the first
    // omitted terms are below 5e-19 of a and b).
    let (a, b) = if theta_squared < JACOBIAN_SERIES_ANGLE_SQUARED {
        let z = theta_squared;
        (
            0.5 + z * (-1.0 / 24.0 + z * (1.0 / 720.0 + z * (-1.0 / 40_320.0 + z / 3_628_800.0))),
            1.0 / 6.0
                + z * (-1.0 / 120.0
                    + z * (1.0 / 5040.0 + z * (-1.0 / 362_880.0 + z / 39_916_800.0))),
        )
    } else {
        let theta = det::sqrt(theta_squared);
        let (sin_t, cos_t) = det::no_fma::sin_cos(theta);
        (
            (1.0 - cos_t) / theta_squared,
            (theta - sin_t) / (theta_squared * theta),
        )
    };
    let cross = hat(phi);
    Ok(Mat3::identity()
        .add_scaled(cross, handedness * a)
        .add_scaled(cross.compose(cross), b))
}

fn so3_jacobian_inverse(phi: Vec3, handedness: f64) -> Result<Mat3, GaError> {
    const CONTEXT: &str = "SO(3) inverse Jacobian";
    validate_vec3(phi, CONTEXT)?;
    let theta_squared = phi.dot(phi);
    validate_finite(&[theta_squared], CONTEXT)?;
    let coefficient = if theta_squared < 1.75 * 1.75 {
        // Evaluate the degree-eight Bernoulli series at theta/4, then double
        // twice. This keeps the omitted tail below f64 roundoff at the switch.
        let z = 0.0625 * theta_squared;
        let mut c = (43_867.0 / 798.0) / 6_402_373_705_728_000.0;
        for term in [
            (3617.0 / 510.0) / 20_922_789_888_000.0,
            (7.0 / 6.0) / 87_178_291_200.0,
            (691.0 / 2730.0) / 479_001_600.0,
            (5.0 / 66.0) / 3_628_800.0,
            1.0 / 1_209_600.0,
            1.0 / 30_240.0,
            1.0 / 720.0,
        ] {
            c = term + z * c;
        }
        // Cotangent doubling maps c to c/4 + 1/[16(1-z*c)]. The constant
        // 1/12 is unchanged, so carry only the small remainder through it.
        let mut remainder = z * c;
        for square in [z, 4.0 * z] {
            let correction = square * (1.0 / 12.0 + remainder);
            remainder = 0.25 * remainder + 0.0625 * correction / (1.0 - correction);
        }
        // Include the low part of 1/12 before the final rounding.
        (1.0 / 12.0) + (remainder + 1.0 / 216_172_782_113_783_808.0)
    } else {
        let theta = det::sqrt(theta_squared);
        let half = 0.5 * theta;
        let (sine_half, cos_half) = det::no_fma::sin_cos(half);
        if sine_half.abs() < JACOBIAN_SINGULAR_SINE {
            return Err(GaError::IllConditioned {
                context: CONTEXT,
                measure: sine_half.abs(),
                limit: JACOBIAN_SINGULAR_SINE,
            });
        }
        (1.0 - half * cos_half / sine_half) / theta_squared
    };
    let cross = hat(phi);
    let inverse = Mat3::identity()
        .add_scaled(cross, -0.5 * handedness)
        .add_scaled(cross.compose(cross), coefficient);
    validate_finite(&inverse.m, CONTEXT)?;
    Ok(inverse)
}

fn se3_jacobian(
    twist: Twist,
    inverse: bool,
    context: &'static str,
) -> Result<Se3Jacobian, GaError> {
    validate_twist(twist, context)?;
    let ad_norm = twist.ad().norm_infinity();
    let linear = hat(twist.linear);
    let phi = twist.angular;
    if phi == Vec3::default() {
        let half = if inverse { -0.5 } else { 0.5 };
        let coupling = Mat3 {
            m: linear.m.map(|x| half * x),
        };
        // At most two entries per row can round when halved into subnormals.
        let rounded = linear
            .m
            .into_iter()
            .zip(coupling.m)
            .any(|(v, q)| v != q / half);
        let mut matrix = Mat6::identity();
        set_mat3_block(&mut matrix, 1, 0, coupling);
        return Ok(Se3Jacobian {
            matrix,
            terms_used: 0,
            tail_bound: if rounded { f64::from_bits(1) } else { 0.0 },
            ad_norm,
        });
    }

    let z = phi.dot(phi);
    let small = z < SE3_TAYLOR_ANGLE_SQUARED;
    let linear_max = linear.max_abs();
    // Leave room for products and sums before restoring the length units.
    let linear_scale = if !small && linear_max > f64::MAX / 128.0 {
        128.0
    } else {
        1.0
    };
    let scaled_linear = Mat3 {
        m: linear.m.map(|x| x / linear_scale),
    };
    let (diagonal, cross, coefficients, angle_amplification) = if small {
        let a = 1.0 / 6.0 + z * (-1.0 / 120.0 + z / 5040.0);
        let b = 1.0 / 24.0 + z * (-1.0 / 720.0 + z / 40_320.0);
        let d = 1.0 / 120.0 + z * (-1.0 / 2520.0 + z / 120_960.0);
        let diagonal = if inverse {
            so3_jacobian_inverse(phi, 1.0)?
        } else {
            so3_jacobian(phi, 1.0)?
        };
        (diagonal, hat(phi), [a, b, a - 3.0 * b, d], 1.0)
    } else {
        let theta = if z.is_finite() {
            det::sqrt(z)
        } else {
            let largest = hat(phi).max_abs();
            largest * Vec3::new(phi.x / largest, phi.y / largest, phi.z / largest).norm()
        };
        validate_finite(&[theta], "SE(3) Jacobian angular magnitude")?;
        let half = 0.5 * theta;
        let (sin_half, cos_half) = det::no_fma::sin_cos(half);
        let sinc_half = sin_half / half;
        let sinc = sinc_half * cos_half;
        let axis = [phi.x / theta, phi.y / theta, phi.z / theta];
        let cross = hat(Vec3::new(axis[0], axis[1], axis[2]));
        let parallel = Mat3 {
            m: core::array::from_fn(|i| axis[i / 3] * axis[i % 3]),
        };
        let perpendicular = Mat3::identity().add_scaled(parallel, -1.0);
        let (diagonal, amplification) = if inverse {
            if sin_half.abs() < JACOBIAN_SINGULAR_SINE {
                return Err(GaError::IllConditioned {
                    context,
                    measure: sin_half.abs(),
                    limit: JACOBIAN_SINGULAR_SINE,
                });
            }
            let inverse = parallel
                .add_scaled(perpendicular, (half * cos_half) / sin_half)
                .add_scaled(cross, -half);
            (inverse, 1.0 + half / sin_half.abs())
        } else {
            (
                parallel
                    .add_scaled(perpendicular, sinc)
                    .add_scaled(cross, sin_half * sinc_half),
                1.0,
            )
        };

        // Barfoot's A, B and D, scaled for the unit-axis cross matrix.
        // Use 1-cos(theta) = 2 sin(theta/2)^2 to keep B well resolved.
        let b = 0.5 * (1.0 - sinc_half * sinc_half);
        let a = 1.0 - sinc;
        let d = (1.5 * a - sin_half * sin_half) / theta;
        (
            diagonal,
            cross,
            [a / theta, b, a - 3.0 * b, d],
            amplification,
        )
    };

    // In [angular, linear] order only the lower-left block couples them.
    // With W = [omega]x and V = [v]x, Barfoot's Q is
    // V/2 + A(WV+VW) + B(W²V+VW²) + (A-3B)WVW + D(W²VW+WVW²).
    let [a, b, c, d] = coefficients;
    let wv = cross.compose(scaled_linear);
    let vw = scaled_linear.compose(cross);
    let wvw = wv.compose(cross);
    let mut coupling = Mat3::zero()
        .add_scaled(scaled_linear, 0.5)
        .add_scaled(wv.add_scaled(vw, 1.0), a)
        .add_scaled(cross.compose(wv).add_scaled(vw.compose(cross), 1.0), b)
        .add_scaled(wvw, c)
        .add_scaled(cross.compose(wvw).add_scaled(wvw.compose(cross), 1.0), d);

    let mut inverse_scale = 1.0;
    if inverse {
        // The off-diagonal of a block-triangular inverse is -J^-1 Q J^-1.
        inverse_scale = diagonal.max_abs().max(1.0);
        let unit = Mat3 {
            m: diagonal.m.map(|x| x / inverse_scale),
        };
        coupling = unit.compose(coupling).compose(unit);
        coupling.m = coupling.m.map(|x| (-x * inverse_scale) * inverse_scale);
    }
    coupling.m = coupling.m.map(|x| x * linear_scale);
    let mut matrix = Mat6::zero();
    set_mat3_block(&mut matrix, 0, 0, diagonal);
    set_mat3_block(&mut matrix, 1, 0, coupling);
    set_mat3_block(&mut matrix, 1, 1, diagonal);
    validate_finite(&matrix.m, context)?;

    // Allow for the trig ULP budget, cancellation at the series handoff,
    // and the fixed-size products and row sums. The inverse compounds the
    // two diagonal factors and the angle sensitivity of cot(theta/2).
    let tail_bound = ((512.0 * f64::EPSILON * linear_max.max(1.0)) * inverse_scale)
        * inverse_scale
        * angle_amplification;
    Ok(Se3Jacobian {
        matrix,
        terms_used: if small { 3 } else { 0 },
        tail_bound,
        ad_norm,
    })
}

fn canonical_quat(quat: Quat) -> Quat {
    let canonical = if canonical_quat_needs_flip(quat) {
        Quat {
            w: -quat.w,
            x: -quat.x,
            y: -quat.y,
            z: -quat.z,
        }
    } else {
        quat
    };
    Quat {
        w: positive_zero(canonical.w),
        x: positive_zero(canonical.x),
        y: positive_zero(canonical.y),
        z: positive_zero(canonical.z),
    }
}

fn positive_zero(value: f64) -> f64 {
    if value == 0.0 { 0.0 } else { value }
}

// The unit defect of an SE(3) motor: `M M̃ − 1`, each component in its own
// units. The Euclidean components are dimensionless and count as they are. The
// ideal ones (their blade holds `e0`) carry a length, and an exactly built
// `T(t) R` rounds them in proportion to its translation: near 1e-9 at
// |t| = 1e8, from the products alone, against a tolerance of 4e-12. Past one
// length unit they count relative to the motor's translation scale (twice its
// largest ideal coordinate), so a rigid motion far from the origin is not
// refused for its rounding. Up to one unit, the defect is `unit_defect`'s, bit
// for bit.
fn se3_unit_defect_from_product(motor: &Motor, product: &Pga) -> f64 {
    let mut translation = 0.0_f64;
    for (blade, coordinate) in motor.0.0.iter().enumerate() {
        if blade & IDEAL_BLADE_BIT != 0 {
            translation = translation.max(2.0 * coordinate.abs());
        }
    }
    let scale = translation.max(ABSOLUTE_TRANSLATION_SCALE);
    let residual = product.sub(&Pga::scalar(1.0));
    let mut defect = 0.0_f64;
    for (blade, value) in residual.0.iter().enumerate() {
        let measured = if blade & IDEAL_BLADE_BIT == 0 {
            value.abs()
        } else {
            value.abs() / scale
        };
        if measured.is_nan() {
            return f64::NAN;
        }
        defect = defect.max(measured);
    }
    defect
}

#[allow(dead_code)]
fn se3_unit_defect(motor: &Motor) -> f64 {
    let product = motor.0.gp(&motor.0.reverse());
    se3_unit_defect_from_product(motor, &product)
}

fn canonical_quat_needs_flip(quat: Quat) -> bool {
    quat.w < 0.0
        || (quat.w == 0.0
            && (quat.x < 0.0
                || (quat.x == 0.0 && (quat.y < 0.0 || (quat.y == 0.0 && quat.z < 0.0)))))
}

fn rotation_matrix(quat: Quat) -> Mat3 {
    let xx = quat.x * quat.x;
    let yy = quat.y * quat.y;
    let zz = quat.z * quat.z;
    let xy = quat.x * quat.y;
    let xz = quat.x * quat.z;
    let yz = quat.y * quat.z;
    let wx = quat.w * quat.x;
    let wy = quat.w * quat.y;
    let wz = quat.w * quat.z;
    // Match the projective vector action even when the validated quaternion
    // has a small unit-norm defect. Do not alter its stored representative.
    let scale = 2.0 / (quat.w * quat.w + xx + yy + zz);
    Mat3 {
        m: [
            1.0 - scale * (yy + zz),
            scale * (xy - wz),
            scale * (xz + wy),
            scale * (xy + wz),
            1.0 - scale * (xx + zz),
            scale * (yz - wx),
            scale * (xz - wy),
            scale * (yz + wx),
            1.0 - scale * (xx + yy),
        ],
    }
}

fn hat(vector: Vec3) -> Mat3 {
    Mat3 {
        m: [
            0.0, -vector.z, vector.y, vector.z, 0.0, -vector.x, -vector.y, vector.x, 0.0,
        ],
    }
}

fn set_mat3_block(matrix: &mut Mat6, block_row: usize, block_col: usize, block: Mat3) {
    let mut row = 0;
    while row < 3 {
        let mut col = 0;
        while col < 3 {
            matrix.m[(block_row * 3 + row) * 6 + block_col * 3 + col] = block.m[row * 3 + col];
            col += 1;
        }
        row += 1;
    }
}

fn validate_vec3(value: Vec3, context: &'static str) -> Result<(), GaError> {
    validate_finite(&[value.x, value.y, value.z], context)
}

fn validate_twist(value: Twist, context: &'static str) -> Result<(), GaError> {
    validate_finite(&value.to_array(), context)
}

fn validate_finite(values: &[f64], context: &'static str) -> Result<(), GaError> {
    let mut index = 0;
    while index < values.len() {
        if !values[index].is_finite() {
            return Err(GaError::NonFinite { context, index });
        }
        index += 1;
    }
    Ok(())
}

fn max_abs_slice(values: &[f64]) -> f64 {
    let mut maximum = 0.0_f64;
    let mut index = 0;
    while index < values.len() {
        maximum = maximum.max(values[index].abs());
        index += 1;
    }
    maximum
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::PI;

    /// `Se3::try_from_motor` takes `M·M̃` from the even ⊗ even kernel when the odd part is exactly
    /// zero: the dense product's bits, signed zeros, subnormals and extreme components included.
    #[test]
    fn even_kernel_norm_product_matches_dense_product_bit_for_bit() {
        let special = [
            0.0,
            -0.0,
            f64::from_bits(1),
            -f64::MIN_POSITIVE,
            1.0e-200,
            -3.0e150,
            1.0e300,
            -0.5,
        ];
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..200_000 {
            let mut m = Pga::zero();
            for blade in 0..Pga::BLADES {
                let r = next();
                m.0[blade] = if !EVEN_BLADES.contains(&blade) {
                    if r % 2 == 0 { 0.0 } else { -0.0 }
                } else if r % 3 == 0 {
                    special[(r >> 8) as usize % special.len()]
                } else {
                    ((r >> 11) as f64) * (4.0 / (1_u64 << 53) as f64) - 2.0
                };
            }
            let motor = Motor(m);
            let dense = motor.0.gp(&motor.0.reverse());
            let kernel = motor.compose(&motor.reverse()).0;
            for (blade, (a, b)) in dense.0.iter().zip(&kernel.0).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "blade {blade}: {a:e} vs {b:e} for {m:?}"
                );
            }
        }
    }

    fn vec_error(lhs: Vec3, rhs: Vec3) -> f64 {
        (lhs - rhs).norm()
    }

    fn twist_error(lhs: Twist, rhs: Twist) -> f64 {
        vec_error(lhs.angular, rhs.angular).max(vec_error(lhs.linear, rhs.linear))
    }

    fn matrix3_identity_error(matrix: Mat3) -> f64 {
        let mut residual = matrix.m;
        residual[0] -= 1.0;
        residual[4] -= 1.0;
        residual[8] -= 1.0;
        max_abs_slice(&residual)
    }

    fn matrix6_error(lhs: &Mat6, rhs: &Mat6) -> f64 {
        let mut residual = [0.0; 36];
        let mut i = 0;
        while i < 36 {
            residual[i] = lhs.m[i] - rhs.m[i];
            i += 1;
        }
        max_abs_slice(&residual)
    }

    #[test]
    fn g0_admitted_norm_defect_does_not_scale_physical_vectors_or_translation() {
        let unit = So3::exp(So3Tangent::new(Vec3::new(0.4, -0.7, 0.3))).unwrap();
        let q = *unit.as_quat();
        let scale = 1.0 + 1.0e-12;
        let input = Quat {
            w: q.w * scale,
            x: q.x * scale,
            y: q.y * scale,
            z: q.z * scale,
        };
        let rotation = So3::try_from_quat(input).unwrap();
        assert_eq!(*rotation.as_quat(), input, "stored quaternion was rescaled");
        let vector = Vec3::new(0.7, -1.2, 2.3);
        let rotated = rotation.rotate(vector).unwrap();
        assert!(vec_error(rotated, unit.rotate(vector).unwrap()) < 2e-15);
        assert!((rotated.norm() - vector.norm()).abs() < 2e-15);
        assert!(vec_error(rotation.inverse().rotate(rotated).unwrap(), vector) < 2e-15);
        assert!(vec_error(rotation.matrix().apply(vector), rotated) < 2e-15);
        let translation = Vec3::new(2.0, -3.0, 0.7);
        let pose = Se3::from_parts(rotation, translation).unwrap();
        assert_eq!(*pose.rotation().as_quat(), input);
        assert!(vec_error(pose.translation(), translation) < 2e-15);
        assert!(
            vec_error(
                pose.translation(),
                pose.transform_point(Vec3::new(0.0, 0.0, 0.0)).unwrap()
            ) < 2e-15
        );
        let twist = Twist::new(Vec3::new(0.2, 0.3, -0.5), vector);
        let wrench = Wrench::new(Vec3::new(-0.1, 0.8, 0.6), Vec3::new(1.4, -0.7, 0.2));
        assert!(
            (wrench
                .transform_by(&pose)
                .pairing(twist.transform_by(&pose))
                - wrench.pairing(twist))
            .abs()
                < 5e-15
        );
    }

    #[test]
    fn g0_so3_exp_log_zero_tiny_general_and_near_pi() {
        let cases = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0e-13, -2.0e-13, 3.0e-13),
            Vec3::new(0.3, -0.7, 1.1),
            Vec3::new(PI - 1.0e-10, 0.0, 0.0),
        ];
        for angular in cases {
            let tangent = So3Tangent::new(angular);
            let recovered = So3::exp(tangent).unwrap().log();
            assert!(
                vec_error(recovered.angular, angular) < 2.0e-10,
                "SO(3) round trip failed for {angular:?}: {recovered:?}"
            );
        }
    }

    #[test]
    fn g0_se3_exp_log_zero_tiny_general_and_near_pi() {
        let cases = [
            Twist::zero(),
            Twist::new(
                Vec3::new(1.0e-12, -2.0e-12, 3.0e-12),
                Vec3::new(0.2, -0.1, 0.4),
            ),
            Twist::new(Vec3::new(0.3, -0.4, 0.7), Vec3::new(1.2, -0.8, 0.5)),
            Twist::new(Vec3::new(0.0, PI - 1.0e-9, 0.0), Vec3::new(-0.2, 0.4, 0.7)),
        ];
        for tangent in cases {
            let recovered = Se3::exp(tangent).unwrap().log();
            assert!(
                twist_error(recovered, tangent) < 3.0e-9,
                "SE(3) round trip failed for {tangent:?}: {recovered:?}"
            );
        }
    }

    #[test]
    fn g0_slow_screws_retain_axial_translation_and_the_study_constraint() {
        // Rotation and translation along the same axis commute, giving an
        // independent exact reference even when their scales differ greatly.
        for (angle, distance) in [
            (1.0e-300, 1.0e6),
            (1.0e-13, 1.0e6),
            (1.0e-10, 1.0e6),
            (1.0e-10, 1.0),
            (1.0e-8, 1.0),
            (1.0e-5, 1.0),
            (1.0e-4, 1.0),
        ] {
            let twist = Twist::new(Vec3::new(0.0, 0.0, angle), Vec3::new(0.0, 0.0, distance));
            let pose = Se3::exp(twist).unwrap_or_else(|error| {
                panic!("slow screw angle={angle:e}, distance={distance:e}: {error}")
            });
            let expected = Se3::from_parts(
                So3::exp(So3Tangent::new(twist.angular)).unwrap(),
                twist.linear,
            )
            .unwrap();
            for (actual, reference) in pose.as_motor().0.0.iter().zip(expected.as_motor().0.0) {
                assert!(
                    (actual - reference).abs()
                        <= 8.0 * f64::EPSILON * reference.abs().max(f64::MIN_POSITIVE),
                    "angle={angle:e}, distance={distance:e}: {actual:e} vs {reference:e}"
                );
            }
            let recovered = expected.log();
            assert!((recovered.angular.z - angle).abs() <= 8.0 * f64::EPSILON * angle);
            assert!((recovered.linear.z - distance).abs() <= 8.0 * f64::EPSILON * distance);
        }
    }

    #[test]
    fn g1_slow_screw_translation_matches_integrated_rotating_velocity() {
        // Integrating R_z(angle*t) v over t in [0,1] yields this independent
        // translation. The half-angle identity avoids subtracting cos from 1.
        let linear = Vec3::new(0.7, -1.3, 2.1);
        for angle in [-2.1e-4, -1.0e-8, 1.0e-13, 1.0e-10, 1.0e-7, 1.9e-4, 2.1e-4] {
            let sinc = det::sin(angle) / angle;
            let half_sine = det::sin(0.5 * angle);
            let cosc = 2.0 * half_sine * half_sine / angle;
            let translation = Vec3::new(
                sinc * linear.x - cosc * linear.y,
                cosc * linear.x + sinc * linear.y,
                linear.z,
            );
            let angular = Vec3::new(0.0, 0.0, angle);
            let expected =
                Se3::from_parts(So3::exp(So3Tangent::new(angular)).unwrap(), translation).unwrap();
            let pose = Se3::exp(Twist::new(angular, linear)).unwrap();
            assert!(
                vec_error(pose.translation(), translation) < 4.0e-15,
                "wrong integrated linear velocity at angle {angle:e}"
            );
            assert!(
                vec_error(expected.log().linear, linear) < 4.0e-15,
                "logarithm lost linear velocity at angle {angle:e}"
            );
        }
    }

    #[test]
    fn g3_slow_velocity_steps_compose_and_are_frame_covariant() {
        let twist = Twist::new(Vec3::new(0.0, 0.0, 1.0e-7), Vec3::new(0.7, -1.3, 2.1));
        let frame = Se3::from_parts(
            So3::exp(So3Tangent::new(Vec3::new(0.3, -0.7, 0.2))).unwrap(),
            Vec3::new(2.0, -3.0, 0.7),
        )
        .unwrap();
        let mut walked = Se3::identity();
        for _ in 0..128 {
            walked = walked.body_plus(twist.scale(1.0 / 128.0)).unwrap();
        }
        let jumped = Se3::exp(twist).unwrap();
        let probe = Vec3::new(0.8, -1.2, 0.4);
        assert!(
            vec_error(
                walked.transform_point(probe).unwrap(),
                jumped.transform_point(probe).unwrap()
            ) < 1.0e-13
        );
        let transformed = Se3::exp(twist.scale(1.0 / 128.0).transform_by(&frame)).unwrap();
        let conjugated = frame
            .compose(Se3::exp(twist.scale(1.0 / 128.0)).unwrap())
            .unwrap()
            .compose(frame.inverse().unwrap())
            .unwrap();
        assert!(
            vec_error(
                transformed.transform_point(probe).unwrap(),
                conjugated.transform_point(probe).unwrap()
            ) < 3.0e-15
        );
    }

    #[test]
    fn g0_so3_jacobians_have_analytic_inverse() {
        for angular in [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0e-9, -2.0e-9, 3.0e-9),
            Vec3::new(0.4, -0.7, 1.2),
            Vec3::new(PI - 1.0e-8, 0.0, 0.0),
        ] {
            let tangent = So3Tangent::new(angular);
            let left = so3_left_jacobian(tangent).unwrap();
            let left_inverse = so3_left_jacobian_inverse(tangent).unwrap();
            let right = so3_right_jacobian(tangent).unwrap();
            let right_inverse = so3_right_jacobian_inverse(tangent).unwrap();
            assert!(matrix3_identity_error(left.compose(left_inverse)) < 2.0e-11);
            assert!(matrix3_identity_error(right.compose(right_inverse)) < 2.0e-11);
        }
    }

    #[test]
    fn g1_so3_jacobian_first_order_coefficient_is_exact_at_small_angles() {
        // J_r = I - a [phi] + b [phi]^2 and [phi]^2 is symmetric, so the
        // antisymmetric part of J_r is a [phi]. The reference is the
        // cancellation-free a = 2 sin^2(theta/2) / theta^2.
        for theta in [
            0.99e-6, 1.01e-6, 2.0e-6, 1.0e-5, 1.0e-4, 1.0e-3, 0.05, 0.0999, 0.1001, 0.5, 3.0,
        ] {
            let right = so3_right_jacobian(So3Tangent::new(Vec3::new(0.0, 0.0, theta))).unwrap();
            let measured = (right.m[1] - right.m[3]) / (2.0 * theta);
            let half = det::sin(0.5 * theta) / theta;
            let reference = 2.0 * half * half;
            assert!(
                (measured - reference).abs() < 1.0e-13 * reference,
                "theta {theta}: a = {measured}, reference {reference}"
            );
        }
    }

    #[test]
    fn g3_so3_and_se3_differentials_match_finite_difference() {
        let epsilon = 2.0e-7;
        let phi = So3Tangent::new(Vec3::new(0.4, -0.2, 0.7));
        let direction = So3Tangent::new(Vec3::new(-0.3, 0.5, 0.2));
        let base = So3::exp(phi).unwrap();
        let displaced = So3::exp(So3Tangent::new(
            phi.angular + direction.angular.scale(epsilon),
        ))
        .unwrap();
        let measured = displaced
            .space_minus(base)
            .unwrap()
            .angular
            .scale(1.0 / epsilon);
        let predicted = so3_left_jacobian(phi).unwrap().apply(direction.angular);
        assert!(vec_error(measured, predicted) < 2.0e-7);
        let measured_body = displaced
            .body_minus(base)
            .unwrap()
            .angular
            .scale(1.0 / epsilon);
        let predicted_body = so3_right_jacobian(phi).unwrap().apply(direction.angular);
        assert!(vec_error(measured_body, predicted_body) < 2.0e-7);

        let xi = Twist::new(Vec3::new(0.3, -0.4, 0.2), Vec3::new(0.8, -0.1, 0.5));
        let eta = Twist::new(Vec3::new(-0.2, 0.1, 0.4), Vec3::new(0.3, 0.7, -0.6));
        let base = Se3::exp(xi).unwrap();
        let displaced = Se3::exp(xi.plus(eta.scale(epsilon))).unwrap();
        let measured = displaced.space_minus(base).unwrap().scale(1.0 / epsilon);
        let differential = Se3::left_jacobian(xi).unwrap();
        assert!(differential.tail_bound < 1.0e-12);
        assert!(twist_error(measured, differential.apply(eta)) < 5.0e-7);
        let measured_body = displaced.body_minus(base).unwrap().scale(1.0 / epsilon);
        let differential_body = Se3::right_jacobian(xi).unwrap();
        assert!(differential_body.tail_bound < 1.0e-12);
        assert!(twist_error(measured_body, differential_body.apply(eta)) < 5.0e-7);
    }

    #[test]
    fn g0_se3_jacobians_have_exact_pure_translation_blocks() {
        for distance in [0.0, 1.0, 32.0, 100.0, 10_000.0, f64::MAX] {
            let twist = Twist::new(Vec3::default(), Vec3::new(0.0, 0.0, distance));
            let mut left = Mat6::identity();
            left.m[3 * 6 + 1] = -0.5 * distance;
            left.m[4 * 6] = 0.5 * distance;
            let mut right = Mat6::identity();
            right.m[3 * 6 + 1] = 0.5 * distance;
            right.m[4 * 6] = -0.5 * distance;
            let forward = Se3::left_jacobian(twist).unwrap();
            let inverse = Se3::left_jacobian_inverse(twist).unwrap();
            assert_eq!(forward.matrix, left);
            assert_eq!(inverse.matrix, right);
            assert_eq!(Se3::right_jacobian(twist).unwrap().matrix, right);
            assert_eq!(Se3::right_jacobian_inverse(twist).unwrap().matrix, left);
            assert_eq!(forward.matrix.compose(inverse.matrix), Mat6::identity());
            assert_eq!(inverse.matrix.compose(forward.matrix), Mat6::identity());
            assert_eq!(forward.terms_used, 0);
            assert_eq!(forward.tail_bound, 0.0);
            assert_eq!(forward.ad_norm, distance);
        }

        let max = f64::MAX;
        let twist = Twist::new(Vec3::default(), Vec3::new(max, max, max));
        let forward = Se3::left_jacobian(twist).unwrap();
        assert_eq!(forward.ad_norm, f64::INFINITY);
        assert_eq!(forward.matrix.m[3 * 6 + 1], -0.5 * max);
        assert_eq!(
            Se3::left_jacobian_inverse(twist).unwrap().matrix.m[3 * 6 + 1],
            0.5 * max
        );
    }

    #[test]
    fn g1_se3_screw_jacobians_match_exp_log_differences_and_adjoint() {
        let axis = Vec3::new(2.0, -3.0, 6.0).scale(1.0 / 7.0);
        let translation = Vec3::new(600.0, 0.0, 800.0);
        let h = 1.0e-5;
        for theta in [
            1.0e-12,
            1.0e-6,
            1.0e-3,
            0.03124,
            0.03126,
            0.5,
            2.5,
            PI - 0.01,
        ] {
            let twist = Twist::new(axis.scale(theta), translation);
            let base = Se3::exp(twist).unwrap();
            let left = Se3::left_jacobian(twist).unwrap();
            let right = Se3::right_jacobian(twist).unwrap();
            let left_inverse = Se3::left_jacobian_inverse(twist).unwrap();
            let right_inverse = Se3::right_jacobian_inverse(twist).unwrap();
            assert_eq!(right, Se3::left_jacobian(twist.scale(-1.0)).unwrap());
            assert_eq!(
                right_inverse,
                Se3::left_jacobian_inverse(twist.scale(-1.0)).unwrap()
            );
            let adjoint = left.matrix.compose(right_inverse.matrix);
            assert!(
                matrix6_error(&adjoint, &base.adjoint()) < 5.0e-11,
                "theta={theta}"
            );

            for i in 0..6 {
                let mut basis = [0.0; 6];
                basis[i] = 1.0;
                let direction = Twist::new(
                    Vec3::new(basis[0], basis[1], basis[2]),
                    Vec3::new(basis[3], basis[4], basis[5]),
                );
                let delta = direction.scale(h);
                let plus = Se3::exp(twist.plus(delta)).unwrap();
                let minus = Se3::exp(twist.minus(delta)).unwrap();
                let space = plus
                    .space_minus(base)
                    .unwrap()
                    .minus(minus.space_minus(base).unwrap());
                let body = plus
                    .body_minus(base)
                    .unwrap()
                    .minus(minus.body_minus(base).unwrap());
                let space_log = base
                    .space_plus(delta)
                    .unwrap()
                    .log()
                    .minus(base.space_plus(delta.scale(-1.0)).unwrap().log());
                let body_log = base
                    .body_plus(delta)
                    .unwrap()
                    .log()
                    .minus(base.body_plus(delta.scale(-1.0)).unwrap().log());
                for (measured, jacobian) in [
                    (space, left),
                    (body, right),
                    (space_log, left_inverse),
                    (body_log, right_inverse),
                ] {
                    let measured = measured.scale(0.5 / h);
                    let predicted = jacobian.apply(direction);
                    assert!(
                        vec_error(measured.angular, predicted.angular) < 5.0e-9,
                        "theta={theta}, column={i}"
                    );
                    assert!(
                        vec_error(measured.linear, predicted.linear) < 5.0e-7,
                        "theta={theta}, column={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn g0_se3_jacobians_refuse_only_the_inverse_near_rotation_singularities() {
        for angle in [2.0 * PI, -2.0 * PI, 4.0 * PI, 2.0 * PI + 1.0e-12] {
            let twist = Twist::new(Vec3::new(angle, 0.0, 0.0), Vec3::new(10_000.0, 0.0, 0.0));
            assert!(Se3::left_jacobian(twist).is_ok());
            assert!(Se3::right_jacobian(twist).is_ok());
            assert!(matches!(
                Se3::left_jacobian_inverse(twist),
                Err(GaError::IllConditioned { .. })
            ));
            assert!(matches!(
                Se3::right_jacobian_inverse(twist),
                Err(GaError::IllConditioned { .. })
            ));
        }
        let twist = Twist::new(Vec3::new(2.0 * PI + 1.0e-8, 0.0, 0.0), Vec3::default());
        assert!(Se3::left_jacobian_inverse(twist).is_ok());
        assert!(Se3::right_jacobian_inverse(twist).is_ok());
    }

    #[test]
    fn g0_se3_jacobians_check_nonfinite_coordinates_and_overflow() {
        let max = f64::MAX;
        for operation in [
            Se3::left_jacobian,
            Se3::right_jacobian,
            Se3::left_jacobian_inverse,
            Se3::right_jacobian_inverse,
        ] {
            for twist in [
                Twist::new(Vec3::new(f64::NAN, 0.0, 0.0), Vec3::default()),
                Twist::new(Vec3::default(), Vec3::new(0.0, f64::INFINITY, 0.0)),
                Twist::new(Vec3::new(max, max, max), Vec3::default()),
            ] {
                assert!(matches!(operation(twist), Err(GaError::NonFinite { .. })));
            }
        }
        let twist = Twist::new(
            Vec3::new(2.0 * PI + 1.0e-6, 0.0, 0.0),
            Vec3::new(max, 0.0, 0.0),
        );
        assert!(Se3::left_jacobian(twist).is_ok());
        assert!(Se3::right_jacobian(twist).is_ok());
        assert!(matches!(
            Se3::left_jacobian_inverse(twist),
            Err(GaError::NonFinite { .. })
        ));
        assert!(matches!(
            Se3::right_jacobian_inverse(twist),
            Err(GaError::NonFinite { .. })
        ));
    }

    #[test]
    fn g0_adjoint_homomorphism_and_bracket_covariance() {
        let first = Se3::exp(Twist::new(
            Vec3::new(0.2, -0.5, 0.1),
            Vec3::new(0.7, 0.2, -0.4),
        ))
        .unwrap();
        let second = Se3::exp(Twist::new(
            Vec3::new(-0.3, 0.1, 0.6),
            Vec3::new(-0.2, 0.8, 0.3),
        ))
        .unwrap();
        let composed = first.compose(second).unwrap();
        assert!(
            matrix6_error(
                &composed.adjoint(),
                &first.adjoint().compose(second.adjoint())
            ) < 2.0e-12
        );

        let x = Twist::new(Vec3::new(0.4, 0.2, -0.1), Vec3::new(-0.7, 0.3, 0.5));
        let y = Twist::new(Vec3::new(-0.2, 0.6, 0.3), Vec3::new(0.1, -0.8, 0.4));
        let lhs = x.bracket(y).transform_by(&first);
        let rhs = x.transform_by(&first).bracket(y.transform_by(&first));
        assert!(twist_error(lhs, rhs) < 2.0e-12);
    }

    #[test]
    fn g0_coadjoint_preserves_dual_pairing() {
        let pose = Se3::exp(Twist::new(
            Vec3::new(0.3, -0.4, 0.2),
            Vec3::new(1.1, -0.7, 0.6),
        ))
        .unwrap();
        let twist = Twist::new(Vec3::new(-0.2, 0.5, 0.7), Vec3::new(0.4, -0.1, 0.8));
        let wrench = Wrench::new(Vec3::new(0.6, -0.3, 0.2), Vec3::new(-0.4, 0.9, 0.1));
        let before = wrench.pairing(twist);
        let after = wrench
            .transform_by(&pose)
            .pairing(twist.transform_by(&pose));
        assert!(
            (before - after).abs() < 2.0e-12,
            "pairing {before} != {after}"
        );
    }

    #[test]
    fn g0_nearly_radial_force_retains_moment_through_frame_transport() {
        let n = 134_217_728.0;
        let arm = Vec3::new(n + 1.0, n, 0.0);
        let force = Vec3::new(n, n - 1.0, 0.0);
        let pose = Se3::from_parts(So3::identity(), arm).unwrap();
        let local = Wrench::new(Vec3::default(), force);
        let expected = Wrench::new(Vec3::new(0.0, 0.0, -1.0), force);
        assert_eq!(local.transform_by(&pose), expected);
        assert_eq!(pose.coadjoint().apply_wrench(local), expected);

        let twist = Twist::new(force, Vec3::default());
        let shifted = Twist::new(force, Vec3::new(0.0, 0.0, -1.0));
        assert_eq!(twist.transform_by(&pose), shifted);
        assert_eq!(pose.adjoint().apply_twist(twist), shifted);

        // A unit spin about the spatial origin does -1 W in both frames.
        // Local translational powers nearly cancel: their exact difference
        // equals the transmitted moment, not zero.
        let local_motion = Twist::new(Vec3::new(0.0, 0.0, 1.0), Vec3::new(-n, n + 1.0, 0.0));
        let space_motion = local_motion.transform_by(&pose);
        assert_eq!(space_motion.linear, Vec3::default());
        assert_eq!(local.pairing(local_motion), -1.0);
        assert_eq!(expected.pairing(space_motion), -1.0);
    }

    #[test]
    fn g0_signed_power_keeps_torque_and_force_cancellation_in_one_reduction() {
        let n = 134_217_728.0;
        let wrench = Wrench::new(Vec3::new(n + 1.0, 0.0, 0.0), Vec3::new(-n * n, 0.0, 0.0));
        let motion = Twist::new(Vec3::new(n - 1.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
        assert_eq!(wrench.pairing(motion), -1.0);
        assert_eq!(wrench.pairing(motion.scale(-1.0)), 1.0);
        assert_eq!(wrench.pairing(Twist::zero()), 0.0);

        // A separate additive tail must also survive the large terms.
        let cancellation = Wrench::new(Vec3::new(n * n, 1.0, -n * n), Vec3::default());
        let unit = Twist::new(Vec3::new(1.0, 1.0, 1.0), Vec3::default());
        assert_eq!(cancellation.pairing(unit), 1.0);
    }

    #[test]
    fn g0_left_and_right_perturbations_obey_adjoint_relation() {
        let pose = Se3::exp(Twist::new(
            Vec3::new(0.2, -0.1, 0.4),
            Vec3::new(0.6, 0.3, -0.5),
        ))
        .unwrap();
        let body_delta = Twist::new(Vec3::new(0.03, -0.02, 0.01), Vec3::new(-0.04, 0.05, 0.02));
        let space_delta = body_delta.transform_by(&pose);
        let from_body = pose.body_plus(body_delta).unwrap();
        let from_space = pose.space_plus(space_delta).unwrap();
        assert!(twist_error(from_body.body_minus(from_space).unwrap(), Twist::zero()) < 2.0e-12);
    }

    #[test]
    fn g5_replay_is_bit_identical_and_invalid_inputs_refuse() {
        let tangent = Twist::new(Vec3::new(0.31, -0.27, 0.83), Vec3::new(1.2, -0.4, 0.7));
        let first = Se3::exp(tangent).unwrap();
        let second = Se3::exp(tangent).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.log(), second.log());
        assert_eq!(
            first,
            Se3::try_from_motor(Motor(first.as_motor().0.scale(-1.0))).unwrap()
        );
        assert_eq!(
            Se3::left_jacobian(tangent).unwrap(),
            Se3::left_jacobian(tangent).unwrap()
        );

        let positive_pi = So3::try_from_quat(Quat {
            w: 0.0,
            x: 1.0,
            y: 0.0,
            z: 0.0,
        })
        .unwrap();
        let negative_pi = So3::try_from_quat(Quat {
            w: 0.0,
            x: -1.0,
            y: 0.0,
            z: 0.0,
        })
        .unwrap();
        assert_eq!(positive_pi, negative_pi);

        let signed_zero = So3::try_from_quat(Quat {
            w: 1.0,
            x: -0.0,
            y: 0.0,
            z: -0.0,
        })
        .unwrap();
        for coordinate in [
            signed_zero.as_quat().w,
            signed_zero.as_quat().x,
            signed_zero.as_quat().y,
            signed_zero.as_quat().z,
        ] {
            assert_ne!(coordinate.to_bits(), (-0.0f64).to_bits());
        }

        let mut signed_zero_motor = Motor::identity();
        for coordinate in &mut signed_zero_motor.0.0 {
            if *coordinate == 0.0 {
                *coordinate = -0.0;
            }
        }
        let canonical_motor = Se3::try_from_motor(signed_zero_motor).unwrap();
        assert_eq!(canonical_motor, Se3::identity());
        assert!(
            canonical_motor
                .as_motor()
                .0
                .0
                .iter()
                .all(|coordinate| coordinate.to_bits() != (-0.0f64).to_bits())
        );

        assert!(matches!(
            So3::try_from_quat(Quat {
                w: 2.0,
                x: 0.0,
                y: 0.0,
                z: 0.0,
            }),
            Err(GaError::NotUnit { .. })
        ));
        assert!(matches!(
            So3::try_from_quat(Quat {
                w: 0.0,
                x: 0.0,
                y: 0.0,
                z: 0.0,
            }),
            Err(GaError::DegenerateNorm { .. })
        ));
        assert!(matches!(
            Se3::exp(Twist::new(
                Vec3::new(f64::NAN, 0.0, 0.0),
                Vec3::new(0.0, 0.0, 0.0),
            )),
            Err(GaError::NonFinite { .. })
        ));
        let mut wrong_grade = Motor::identity();
        wrong_grade.0.0[1] = f64::EPSILON;
        assert!(matches!(
            Se3::try_from_motor(wrong_grade),
            Err(GaError::InvalidRepresentation { .. })
        ));
        assert!(matches!(
            So3::try_from_motor(Motor::translator(f64::EPSILON, 0.0, 0.0)),
            Err(GaError::InvalidRepresentation { .. })
        ));
        assert!(matches!(
            So3::identity().rotate(Vec3::new(0.0, f64::INFINITY, 0.0)),
            Err(GaError::NonFinite { .. })
        ));
    }
}
