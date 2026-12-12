//! Frontier `[F]` tactile sensing over analytic/`OctreeSdf` contact geometry
//! and spherical foveal wrench grids (bead `frankensim-mujoco-robotics-k6d9k.37`).
//!
//! Inspired by MuJoCo 4.1.1's `mjSENS_TACTILE` (`engine_sensor.c:85-201,
//! 1189-1280`) and `touch_grid` (`plugin/sensor/README.md:14-66`):
//!
//! - [`TactileTaxelSensor`]: evaluates per-vertex penetration depth
//!   `max(0.0, -sdf(x_taxel))` and optional signed/unsigned tangential slip
//!   velocities `[v_rel . t1, v_rel . t2]` against analytic primitive SDFs
//!   (`Plane`, `Sphere`, `Box`, `Capsule`, `Cylinder`, `Ellipsoid`) and
//!   `fs-rep-sdf`'s crack-free `C^0` angle-weighted-pseudonormal
//!   [`OctreeSdf`](fs_rep_sdf::OctreeSdf). Unsupported `HeightField` and
//!   non-SDF triangle meshes are gracefully skipped without panicking and
//!   recorded in [`TactileEvalReceipt`]. Arrays with `>= 1_000` taxels execute
//!   deterministically in parallel over disjoint output slices via `fs-exec`'s
//!   `weighted_ranges` + `std::thread::scope` (`<= 8` threads per RULE 1.1,
//!   polling `Cx::checkpoint` / `CancelGate`), yielding bit-identical outputs
//!   across `1, 2, 4, 8` threads.
//! - [`TouchGridSensor`]: aggregates active contact wrenches into a spherical
//!   angular taxel grid (`n_az x n_el`, `-z` sensor boresight, total FOV
//!   `(fov_az_rad, fov_el_rad)` in `(0, 2*pi] x (0, pi]`, signed power-law
//!   foveal distortion exponent `gamma > 0`, `1..=6` channels `[normal, t1,
//!   t2, spin, r1, r2]`) using either nearest-bin or exact partition-of-unity
//!   bilinear deposition. Contacts outside the FOV or at the degenerate sensor
//!   origin are explicitly tallied in [`TouchGridReceipt`] so no force is ever
//!   silently lost.
//!
//! ## Determinism & Safety
//! - Strictly safe Rust (`#![forbid(unsafe_code)]`).
//! - Zero FMA / `.mul_add`; cross-ISA deterministic transcendentals via
//!   `fs_math::det::{sqrt, hypot, atan2, pow}`.
//! - Zero `HashMap` / `HashSet` / `RefCell`.
//! - Zero warm heap allocations on sequential [`TactileTaxelSensor::eval_into`]
//!   (with pre-sized [`TactileScratch`]) and on every
//!   [`TouchGridSensor::eval_into`].

#![forbid(unsafe_code)]

use core::f64::consts::{PI, TAU};
use core::fmt;
use core::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

use fs_exec::{Cx, weighted_ranges};
use fs_math::det;
use fs_qty::Dims;
#[cfg(feature = "robotics-world")]
use fs_geom::heightfield::HeightFieldChart;
#[cfg(feature = "robotics-world")]
use fs_query::hull::ConvexHull;
#[cfg(feature = "robotics-world")]
use fs_query::sdf::ParametricSdf;
use fs_rep_sdf::OctreeSdf;

use crate::descriptor::ProbeDescriptor;

/// Default taxel count threshold at or above which [`TactileTaxelSensor`]
/// activates deterministic chunked multi-threading (matching MuJoCo 4.1.1
/// `kTactileParallelThreshold = 1000`).
pub const TACTILE_PARALLEL_THRESHOLD: usize = 1_000;

/// Hard worker-thread ceiling honoring repository resource policy (RULE 1.1).
pub const MAX_TACTILE_THREADS: usize = 8;

/// Maximum channel count supported by [`TouchGridSensor`] (`[n, t1, t2, spin, r1, r2]`).
pub const TOUCH_GRID_MAX_CHANNELS: usize = 6;

/// Orthonormality tolerance for `SO(3)` rotation matrices, unit normals, and
/// local tangent bases `(t1, t2)`.
pub const ORTHONORMAL_TOL: f64 = 1.0e-6;

/// Taxel interval at which evaluation polls cancellation (`Cx::checkpoint` /
/// `CancelGate::is_requested`).
const CANCEL_POLL_STRIDE: usize = 256;

/// Maximum bisection iterations for the exact Eberly ellipsoid closest-point
/// solver (converges below `f64` ULP in <= 60 steps).
const ELLIPSOID_MAX_BISECT_ITERS: usize = 80;

/// SI dimension vector for indentation depth (`m`, `[L, M, T, Theta, I, N]`).
pub const DIMS_LENGTH: Dims = Dims([1, 0, 0, 0, 0, 0]);

/// SI dimension vector for tangential slip velocity (`m/s`).
pub const DIMS_VELOCITY: Dims = Dims([1, 0, -1, 0, 0, 0]);

/// SI dimension vector for contact force (`N = m * kg / s^2`).
pub const DIMS_FORCE: Dims = Dims([1, 1, -2, 0, 0, 0]);

/// SI dimension vector for contact torque (`N*m = m^2 * kg / s^2`).
pub const DIMS_TORQUE: Dims = Dims([2, 1, -2, 0, 0, 0]);

const TACTILE_DIMS_1CH: [Dims; 1] = [DIMS_LENGTH];
const TACTILE_DIMS_3CH: [Dims; 3] = [DIMS_LENGTH, DIMS_VELOCITY, DIMS_VELOCITY];
const TOUCH_GRID_DIMS_6CH: [Dims; 6] = [
    DIMS_FORCE,
    DIMS_FORCE,
    DIMS_FORCE,
    DIMS_TORQUE,
    DIMS_TORQUE,
    DIMS_TORQUE,
];
const TOUCH_GRID_CHANNEL_NAMES: [&str; 6] = [
    "force_normal",
    "force_tangent1",
    "force_tangent2",
    "torque_spin",
    "torque_roll1",
    "torque_roll2",
];
const TOUCH_GRID_CHANNEL_UNITS: [&str; 6] = ["N", "N", "N", "N*m", "N*m", "N*m"];

/// Typed refusal returned by tactile sensor admission and evaluation APIs.
#[derive(Debug, Clone, PartialEq)]
pub enum TactileError {
    /// Required sensor name was empty or whitespace-only.
    EmptyName,
    /// A numeric input was `NaN` or infinite.
    NonFinite {
        /// Descriptive parameter or field label.
        field: &'static str,
    },
    /// A domain invariant failed (e.g. non-positive radius, FOV, resolution, `gamma`, or channels).
    InvalidParameter {
        /// Concise failure explanation.
        what: &'static str,
    },
    /// A rotation matrix, normal, or tangent basis failed unit/orthogonality checks.
    NotOrthonormal {
        /// Descriptive parameter or field label.
        field: &'static str,
        /// Worst observed deviation from unit norm, zero dot product, or `det = +1`.
        max_error: f64,
    },
    /// Two parallel per-taxel slices differed in length.
    LengthMismatch {
        /// Mismatched field label.
        field: &'static str,
        /// Expected element count.
        expected: usize,
        /// Actual element count.
        actual: usize,
    },
    /// Caller-provided output slice was smaller than the sensor's channel layout requires.
    OutputTooSmall {
        /// Minimum required scalar `f64` count.
        required: usize,
        /// Supplied slice length.
        actual: usize,
    },
    /// Output length computation overflowed `usize`.
    BufferOverflow {
        /// Context label.
        what: &'static str,
    },
    /// Evaluation stopped cleanly due to `Cx::checkpoint` / `CancelGate` cancellation.
    Cancelled,
}

impl fmt::Display for TactileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyName => f.write_str("tactile sensor name must be non-empty"),
            Self::NonFinite { field } => write!(f, "non-finite value in `{field}`"),
            Self::InvalidParameter { what } => f.write_str(what),
            Self::NotOrthonormal { field, max_error } => {
                write!(
                    f,
                    "`{field}` is not orthonormal (max error {max_error:.3e} > {ORTHONORMAL_TOL:.1e})"
                )
            }
            Self::LengthMismatch {
                field,
                expected,
                actual,
            } => write!(
                f,
                "`{field}` length {actual} does not match expected {expected}"
            ),
            Self::OutputTooSmall { required, actual } => {
                write!(f, "output slice length {actual} < required {required}")
            }
            Self::BufferOverflow { what } => write!(f, "size overflow computing `{what}`"),
            Self::Cancelled => f.write_str("tactile sensor evaluation cancelled"),
        }
    }
}

impl std::error::Error for TactileError {}

// ---------------------------------------------------------------------------
// Rigid-body pose & spatial twist primitives (strictly FMA-off)
// ---------------------------------------------------------------------------

/// Rigid `SE(3)` pose mapping local frame coordinates into world coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RigidPose {
    /// Origin of the local frame expressed in world coordinates `[m]`.
    pub position: [f64; 3],
    /// Row-major `SO(3)` rotation matrix mapping local vectors to world vectors.
    pub rotation: [[f64; 3]; 3],
}

impl RigidPose {
    /// Identity world pose.
    pub const IDENTITY: Self = Self {
        position: [0.0_f64, 0.0_f64, 0.0_f64],
        rotation: [
            [1.0_f64, 0.0_f64, 0.0_f64],
            [0.0_f64, 1.0_f64, 0.0_f64],
            [0.0_f64, 0.0_f64, 1.0_f64],
        ],
    };

    /// Pure translation pose with identity orientation.
    #[inline]
    #[must_use]
    pub const fn from_translation(position: [f64; 3]) -> Self {
        Self {
            position,
            rotation: Self::IDENTITY.rotation,
        }
    }

    /// Validate that `position` and `rotation` are finite and `rotation` is in `SO(3)`.
    pub fn validate(&self, field: &'static str) -> Result<(), TactileError> {
        check_vec3_finite(self.position, field)?;
        for row in self.rotation {
            check_vec3_finite(row, field)?;
        }
        let r = self.rotation;
        let mut max_err = 0.0_f64;
        for i in 0..3 {
            for j in 0..3 {
                let d = r[0][i] * r[0][j] + r[1][i] * r[1][j] + r[2][i] * r[2][j];
                let target = if i == j { 1.0_f64 } else { 0.0_f64 };
                let err = (d - target).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        let det_r = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
        let det_err = (det_r - 1.0_f64).abs();
        if det_err > max_err {
            max_err = det_err;
        }
        if max_err > ORTHONORMAL_TOL {
            return Err(TactileError::NotOrthonormal {
                field,
                max_error: max_err,
            });
        }
        Ok(())
    }

    /// Rotate a local vector into world coordinates (`R * v`).
    #[inline]
    #[must_use]
    pub fn rotate_vec(&self, v: [f64; 3]) -> [f64; 3] {
        let r = self.rotation;
        [
            (r[0][0] * v[0] + r[0][1] * v[1]) + r[0][2] * v[2],
            (r[1][0] * v[0] + r[1][1] * v[1]) + r[1][2] * v[2],
            (r[2][0] * v[0] + r[2][1] * v[1]) + r[2][2] * v[2],
        ]
    }

    /// Rotate a world vector into local coordinates (`R^T * v`).
    #[inline]
    #[must_use]
    pub fn inv_rotate_vec(&self, v: [f64; 3]) -> [f64; 3] {
        let r = self.rotation;
        [
            (r[0][0] * v[0] + r[1][0] * v[1]) + r[2][0] * v[2],
            (r[0][1] * v[0] + r[1][1] * v[1]) + r[2][1] * v[2],
            (r[0][2] * v[0] + r[1][2] * v[1]) + r[2][2] * v[2],
        ]
    }

    /// Transform a local point into world coordinates (`pos + R * p`).
    #[inline]
    #[must_use]
    pub fn transform_point(&self, p: [f64; 3]) -> [f64; 3] {
        let w = self.rotate_vec(p);
        [
            self.position[0] + w[0],
            self.position[1] + w[1],
            self.position[2] + w[2],
        ]
    }

    /// Transform a world point into local coordinates (`R^T * (p - pos)`).
    #[inline]
    #[must_use]
    pub fn inv_transform_point(&self, p: [f64; 3]) -> [f64; 3] {
        self.inv_rotate_vec(sub3(p, self.position))
    }
}

impl Default for RigidPose {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// World-frame rigid-body spatial velocity about a reference point `origin`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RigidTwist {
    /// Reference point `p` in world coordinates `[m]` (e.g. body CoM or frame origin).
    pub origin: [f64; 3],
    /// Linear velocity `v` of `origin` expressed in world coordinates `[m/s]`.
    pub linear: [f64; 3],
    /// Angular velocity `omega` expressed in world coordinates `[rad/s]`.
    pub angular: [f64; 3],
}

impl RigidTwist {
    /// Stationary body twist at the world origin.
    pub const ZERO: Self = Self {
        origin: [0.0_f64; 3],
        linear: [0.0_f64; 3],
        angular: [0.0_f64; 3],
    };

    /// Pure translational velocity `linear` with zero angular velocity.
    #[inline]
    #[must_use]
    pub const fn pure_linear(linear: [f64; 3]) -> Self {
        Self {
            origin: [0.0_f64; 3],
            linear,
            angular: [0.0_f64; 3],
        }
    }

    /// Exact rigid-body point velocity `v + omega x (world_point - origin)` `[m/s]`.
    #[inline]
    #[must_use]
    pub fn velocity_at(&self, world_point: [f64; 3]) -> [f64; 3] {
        let arm = sub3(world_point, self.origin);
        let rot = cross3(self.angular, arm);
        [
            self.linear[0] + rot[0],
            self.linear[1] + rot[1],
            self.linear[2] + rot[2],
        ]
    }

    /// Validate all vector entries are finite.
    pub fn validate(&self, field: &'static str) -> Result<(), TactileError> {
        check_vec3_finite(self.origin, field)?;
        check_vec3_finite(self.linear, field)?;
        check_vec3_finite(self.angular, field)?;
        Ok(())
    }
}

impl Default for RigidTwist {
    fn default() -> Self {
        Self::ZERO
    }
}

#[inline]
fn check_vec3_finite(v: [f64; 3], field: &'static str) -> Result<(), TactileError> {
    if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() {
        Ok(())
    } else {
        Err(TactileError::NonFinite { field })
    }
}

#[inline]
fn check_positive_finite(
    value: f64,
    what: &'static str,
    field: &'static str,
) -> Result<(), TactileError> {
    if !value.is_finite() {
        return Err(TactileError::NonFinite { field });
    }
    if value <= 0.0_f64 {
        return Err(TactileError::InvalidParameter { what });
    }
    Ok(())
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(v: [f64; 3]) -> f64 {
    let ax = v[0].abs();
    let ay = v[1].abs();
    let az = v[2].abs();
    let m = ax.max(ay).max(az);
    if m == 0.0_f64 {
        return 0.0_f64;
    }
    let sx = ax / m;
    let sy = ay / m;
    let sz = az / m;
    m * det::sqrt((sx * sx + sy * sy) + sz * sz)
}

#[inline]
fn validate_unit_vec(v: [f64; 3], field: &'static str) -> Result<(), TactileError> {
    check_vec3_finite(v, field)?;
    let err = (norm3(v) - 1.0_f64).abs();
    if err > ORTHONORMAL_TOL {
        return Err(TactileError::NotOrthonormal {
            field,
            max_error: err,
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Analytic primitive + OctreeSdf evaluation (FMA-off, deterministic)
// ---------------------------------------------------------------------------

/// Colliding geometry shape inspected by [`TactileTaxelSensor`].
#[derive(Debug, Clone, Copy)]
pub enum TactileTargetShape<'a> {
    /// Infinite half-space `z <= 0` in local coordinates (outward normal `+z`).
    Plane,
    /// Sphere centered at the local origin with strictly positive `radius` `[m]`.
    Sphere {
        /// Sphere radius `[m]`.
        radius: f64,
    },
    /// Axis-aligned box centered at the local origin with positive `half_extents` `[m]`.
    Box {
        /// Half-extents along local `(x, y, z)` `[m]`.
        half_extents: [f64; 3],
    },
    /// Capsule along local `z`: segment `|z| <= half_length` swept by `radius` `[m]`.
    Capsule {
        /// Hemispherical cap / cylinder radius `[m]`.
        radius: f64,
        /// Half-length of the interior line segment `[m]` (`>= 0`).
        half_length: f64,
    },
    /// Right circular cylinder along local `z` (`|z| <= half_length`, radius `radius`) `[m]`.
    Cylinder {
        /// Barrel radius `[m]`.
        radius: f64,
        /// Half-height along local `z` `[m]`.
        half_length: f64,
    },
    /// Axis-aligned ellipsoid centered at the local origin with positive semi-axes `radii` `[m]`.
    Ellipsoid {
        /// Semi-axis radii `(rx, ry, rz)` `[m]`.
        radii: [f64; 3],
    },
    /// Crack-free `C^0` angle-weighted-pseudonormal octree SDF from `fs-rep-sdf`.
    OctreeSdf(&'a OctreeSdf),
    /// Parametric engineering / assembly SDF (`Torus`, `Bowl`, `Bolt`, `Nut`,
    /// `InvoluteGear`) from `fs-query` (available under `feature = "robotics-world"`).
    #[cfg(feature = "robotics-world")]
    ParametricSdf(ParametricSdf),
    /// Validated 3D convex hull polytope evaluated via exact 1-Lipschitz Euclidean
    /// polyhedron signed distance (`fs_contact::sdf::hull_signed_distance_and_gradient`).
    #[cfg(feature = "robotics-world")]
    ConvexHull(&'a ConvexHull),
    /// Validated terrain heightfield chart evaluated via exact per-triangle surface
    /// elevation and solid-prism column signed distance.
    #[cfg(feature = "robotics-world")]
    HeightFieldChart(&'a HeightFieldChart),
    /// Placeholder heightfield without a chart reference (gracefully skipped).
    HeightField,
    /// Triangle mesh lacking an attached octree SDF (gracefully skipped).
    MeshWithoutSdf,
}

impl TactileTargetShape<'_> {
    /// Validate finite, positive primitive shape parameters.
    pub fn validate(&self) -> Result<(), TactileError> {
        match *self {
            Self::Plane | Self::OctreeSdf(_) | Self::HeightField | Self::MeshWithoutSdf => Ok(()),
            Self::Sphere { radius } => {
                check_positive_finite(radius, "sphere radius must be > 0", "sphere.radius")
            }
            Self::Box { half_extents } => {
                for h in half_extents {
                    check_positive_finite(h, "box half_extents must be > 0", "box.half_extents")?;
                }
                Ok(())
            }
            Self::Capsule {
                radius,
                half_length,
            } => {
                check_positive_finite(radius, "capsule radius must be > 0", "capsule.radius")?;
                if !half_length.is_finite() {
                    return Err(TactileError::NonFinite {
                        field: "capsule.half_length",
                    });
                }
                if half_length < 0.0_f64 {
                    return Err(TactileError::InvalidParameter {
                        what: "capsule half_length must be >= 0",
                    });
                }
                Ok(())
            }
            Self::Cylinder {
                radius,
                half_length,
            } => {
                check_positive_finite(radius, "cylinder radius must be > 0", "cylinder.radius")?;
                check_positive_finite(
                    half_length,
                    "cylinder half_length must be > 0",
                    "cylinder.half_length",
                )
            }
            Self::Ellipsoid { radii } => {
                for r in radii {
                    check_positive_finite(r, "ellipsoid radii must be > 0", "ellipsoid.radii")?;
                }
                Ok(())
            }
            #[cfg(feature = "robotics-world")]
            Self::ParametricSdf(sdf) => sdf.validate().map_err(|_| TactileError::InvalidParameter {
                what: "invalid parametric SDF parameters",
            }),
            #[cfg(feature = "robotics-world")]
            Self::ConvexHull(_) | Self::HeightFieldChart(_) => Ok(()),
        }
    }

    /// Returns `true` when this shape has a supported point-signed-distance kernel.
    #[inline]
    #[must_use]
    pub const fn is_supported(&self) -> bool {
        !matches!(self, Self::HeightField | Self::MeshWithoutSdf)
    }
}

/// One candidate colliding geom evaluated by [`TactileTaxelSensor`].
#[derive(Debug, Clone, Copy)]
pub struct TactileTargetGeom<'a> {
    /// Unique stable geometry identifier (used for self-skip, dedup, and tie-breaking).
    pub geom_id: u32,
    /// Owning rigid body / weld-group identifier.
    pub body_id: u32,
    /// World pose mapping target local coordinates into world coordinates.
    pub pose: RigidPose,
    /// World spatial velocity of the owning rigid body.
    pub twist: RigidTwist,
    /// Underlying analytic, octree-SDF, or unsupported geom representation.
    pub shape: TactileTargetShape<'a>,
}

impl TactileTargetGeom<'_> {
    /// Validate pose, twist, and shape invariants.
    pub fn validate(&self) -> Result<(), TactileError> {
        self.pose.validate("target.pose")?;
        self.twist.validate("target.twist")?;
        self.shape.validate()
    }
}

/// Evaluate the signed Euclidean distance (`< 0` inside, `> 0` outside) `[m]`
/// at `local_point` in the shape's local coordinate frame.
///
/// Returns `None` for unsupported shapes ([`TactileTargetShape::HeightField`]
/// and [`TactileTargetShape::MeshWithoutSdf`]).
#[must_use]
pub fn eval_shape_sdf_local(shape: &TactileTargetShape<'_>, local_point: [f64; 3]) -> Option<f64> {
    match *shape {
        TactileTargetShape::Plane => Some(local_point[2]),
        TactileTargetShape::Sphere { radius } => Some(norm3(local_point) - radius),
        TactileTargetShape::Box { half_extents } => Some(box_sdf_local(half_extents, local_point)),
        TactileTargetShape::Capsule {
            radius,
            half_length,
        } => {
            let cz = local_point[2].clamp(-half_length, half_length);
            Some(norm3([local_point[0], local_point[1], local_point[2] - cz]) - radius)
        }
        TactileTargetShape::Cylinder {
            radius,
            half_length,
        } => {
            let radial = det::hypot(local_point[0], local_point[1]);
            let dr = radial - radius;
            let dz = local_point[2].abs() - half_length;
            if dr <= 0.0_f64 && dz <= 0.0_f64 {
                Some(dr.max(dz))
            } else {
                Some(det::hypot(dr.max(0.0_f64), dz.max(0.0_f64)))
            }
        }
        TactileTargetShape::Ellipsoid { radii } => Some(ellipsoid_sdf_local(radii, local_point)),
        TactileTargetShape::OctreeSdf(octree) => Some(octree.distance(local_point)),
        #[cfg(feature = "robotics-world")]
        TactileTargetShape::ParametricSdf(sdf) => Some(sdf.distance_local(local_point)),
        #[cfg(feature = "robotics-world")]
        TactileTargetShape::ConvexHull(hull) => Some(
            fs_contact::sdf::hull_signed_distance_and_gradient(hull, local_point).0,
        ),
        #[cfg(feature = "robotics-world")]
        TactileTargetShape::HeightFieldChart(chart) => {
            Some(heightfield_sdf_local(chart, local_point))
        }
        TactileTargetShape::HeightField | TactileTargetShape::MeshWithoutSdf => None,
    }
}

#[cfg(feature = "robotics-world")]
#[inline]
fn heightfield_sdf_local(chart: &HeightFieldChart, p: [f64; 3]) -> f64 {
    if let Some((z_surf, normal, _)) = chart.sample_triangle(p[0], p[1]) {
        let base_z = chart.base_z_m();
        if p[2] > z_surf {
            (p[2] - z_surf) * normal.z
        } else if p[2] < base_z {
            base_z - p[2]
        } else {
            let ext = chart.extent();
            let d_top = (p[2] - z_surf) * normal.z;
            let d_bot = base_z - p[2];
            let d_x = p[0].abs() - ext.size_x_m;
            let d_y = p[1].abs() - ext.size_y_m;
            d_top.max(d_bot).max(d_x).max(d_y)
        }
    } else {
        let aabb = chart.local_aabb();
        let dx = (p[0] - aabb.max.x).max(aabb.min.x - p[0]).max(0.0_f64);
        let dy = (p[1] - aabb.max.y).max(aabb.min.y - p[1]).max(0.0_f64);
        let dz = (p[2] - aabb.max.z).max(aabb.min.z - p[2]).max(0.0_f64);
        norm3([dx, dy, dz])
    }
}

#[inline]
fn box_sdf_local(half_extents: [f64; 3], p: [f64; 3]) -> f64 {
    let qx = p[0].abs() - half_extents[0];
    let qy = p[1].abs() - half_extents[1];
    let qz = p[2].abs() - half_extents[2];
    let ox = qx.max(0.0_f64);
    let oy = qy.max(0.0_f64);
    let oz = qz.max(0.0_f64);
    let outside = norm3([ox, oy, oz]);
    let inside = qx.max(qy).max(qz).min(0.0_f64);
    outside + inside
}

/// Exact scale-normalized Eberly signed Euclidean distance to an ellipsoid
/// (`radii` strictly positive; valid both inside and outside, including on
/// principal planes whose closest point leaves the plane).
fn ellipsoid_sdf_local(radii: [f64; 3], point: [f64; 3]) -> f64 {
    // Sort semi-axes in non-increasing order: e0 >= e1 >= e2 > 0.
    let mut order = [0_usize, 1, 2];
    for i in 1..3 {
        let mut j = i;
        while j > 0 && radii[order[j]] > radii[order[j - 1]] {
            order.swap(j, j - 1);
            j -= 1;
        }
    }
    let scale = radii[order[0]];
    let e = [1.0_f64, radii[order[1]] / scale, radii[order[2]] / scale];
    let y = [
        point[order[0]].abs() / scale,
        point[order[1]].abs() / scale,
        point[order[2]].abs() / scale,
    ];

    // Degenerate sphere shortcut.
    if (e[0] - e[2]).abs() <= 1.0e-15_f64 {
        return (norm3(y) - 1.0_f64) * scale;
    }

    let x = ellipsoid_closest_sorted_unit(e, y);
    let dist = norm3([x[0] - y[0], x[1] - y[1], x[2] - y[2]]);
    let zx = y[0] / e[0];
    let zy = y[1] / e[1];
    let zz = y[2] / e[2];
    let level = (zx * zx + zy * zy) + zz * zz;
    let signed = if level < 1.0_f64 { -dist } else { dist };
    signed * scale
}

fn ellipse_closest_sorted(e0: f64, e1: f64, y0: f64, y1: f64) -> [f64; 2] {
    if y1 > 0.0_f64 {
        if y0 > 0.0_f64 {
            let z0 = y0 / e0;
            let z1 = y1 / e1;
            let g0 = z0 * z0 + z1 * z1 - 1.0_f64;
            if g0 == 0.0_f64 {
                return [y0, y1];
            }
            let ratio = e0 / e1;
            let r0 = ratio * ratio;
            let mut s0 = z1 - 1.0_f64;
            let mut s1 = if g0 < 0.0_f64 {
                0.0_f64
            } else {
                det::hypot(r0 * z0, z1) - 1.0_f64
            };
            let eval_g = |s: f64| -> f64 {
                let t0 = (r0 * z0) / (s + r0);
                let t1 = z1 / (s + 1.0_f64);
                (t0 * t0 + t1 * t1) - 1.0_f64
            };
            while eval_g(s1) > 0.0_f64 {
                s1 = if s1 <= 0.0_f64 { 1.0_f64 } else { s1 * 2.0_f64 };
            }
            let mut s = 0.5_f64 * (s0 + s1);
            for _ in 0..ELLIPSOID_MAX_BISECT_ITERS {
                s = 0.5_f64 * (s0 + s1);
                if s.to_bits() == s0.to_bits() || s.to_bits() == s1.to_bits() {
                    break;
                }
                let g = eval_g(s);
                if g > 0.0_f64 {
                    s0 = s;
                } else if g < 0.0_f64 {
                    s1 = s;
                } else {
                    break;
                }
            }
            [(r0 * y0) / (s + r0), y1 / (s + 1.0_f64)]
        } else {
            [0.0_f64, e1]
        }
    } else {
        let denom0 = e0 * e0 - e1 * e1;
        let numer0 = e0 * y0;
        if denom0 > 0.0_f64 && numer0 < denom0 {
            let xde0 = numer0 / denom0;
            let disc = (1.0_f64 - xde0 * xde0).max(0.0_f64);
            [e0 * xde0, e1 * det::sqrt(disc)]
        } else {
            [e0, 0.0_f64]
        }
    }
}

fn ellipsoid_closest_sorted_unit(e: [f64; 3], y: [f64; 3]) -> [f64; 3] {
    if y[2] > 0.0_f64 {
        if y[1] > 0.0_f64 {
            if y[0] > 0.0_f64 {
                let z0 = y[0] / e[0];
                let z1 = y[1] / e[1];
                let z2 = y[2] / e[2];
                let g0 = ((z0 * z0 + z1 * z1) + z2 * z2) - 1.0_f64;
                if g0 == 0.0_f64 {
                    return y;
                }
                let q0 = e[0] / e[2];
                let q1 = e[1] / e[2];
                let r0 = q0 * q0;
                let r1 = q1 * q1;
                let mut s0 = z2 - 1.0_f64;
                let mut s1 = if g0 < 0.0_f64 {
                    0.0_f64
                } else {
                    norm3([r0 * z0, r1 * z1, z2]) - 1.0_f64
                };
                let eval_g = |s: f64| -> f64 {
                    let t0 = (r0 * z0) / (s + r0);
                    let t1 = (r1 * z1) / (s + r1);
                    let t2 = z2 / (s + 1.0_f64);
                    ((t0 * t0 + t1 * t1) + t2 * t2) - 1.0_f64
                };
                while eval_g(s1) > 0.0_f64 {
                    s1 = if s1 <= 0.0_f64 { 1.0_f64 } else { s1 * 2.0_f64 };
                }
                let mut s = 0.5_f64 * (s0 + s1);
                for _ in 0..ELLIPSOID_MAX_BISECT_ITERS {
                    s = 0.5_f64 * (s0 + s1);
                    if s == s0 || s == s1 {
                        break;
                    }
                    let g = eval_g(s);
                    if g > 0.0_f64 {
                        s0 = s;
                    } else if g < 0.0_f64 {
                        s1 = s;
                    } else {
                        break;
                    }
                }
                [
                    (r0 * y[0]) / (s + r0),
                    (r1 * y[1]) / (s + r1),
                    y[2] / (s + 1.0_f64),
                ]
            } else {
                let c = ellipse_closest_sorted(e[1], e[2], y[1], y[2]);
                [0.0_f64, c[0], c[1]]
            }
        } else if y[0] > 0.0_f64 {
            let c = ellipse_closest_sorted(e[0], e[2], y[0], y[2]);
            [c[0], 0.0_f64, c[1]]
        } else {
            [0.0_f64, 0.0_f64, e[2]]
        }
    } else {
        // Point lies on z = 0 principal plane; check interior evolute exit condition.
        let denom0 = e[0] * e[0] - e[2] * e[2];
        let denom1 = e[1] * e[1] - e[2] * e[2];
        if denom1 > 0.0_f64 {
            let xde0 = (e[0] * y[0]) / denom0;
            let xde1 = (e[1] * y[1]) / denom1;
            let sum_sq = xde0 * xde0 + xde1 * xde1;
            if sum_sq < 1.0_f64 {
                let disc = (1.0_f64 - sum_sq).max(0.0_f64);
                return [e[0] * xde0, e[1] * xde1, e[2] * det::sqrt(disc)];
            }
        }
        let c = ellipse_closest_sorted(e[0], e[1], y[0], y[1]);
        [c[0], c[1], 0.0_f64]
    }
}

// ---------------------------------------------------------------------------
// TactileTaxelSensor (mjSENS_TACTILE)
// ---------------------------------------------------------------------------

/// Output channel cardinality for [`TactileTaxelSensor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TactileChannelMode {
    /// Single channel: penetration depth `max(0, -sdf(x))` `[m]`.
    DepthOnly,
    /// Three channels in planar layout: `[depth, v_rel . t1, v_rel . t2]` (`[m, m/s, m/s]`).
    DepthAndSlip,
}

impl TactileChannelMode {
    /// Number of scalar channels emitted per taxel (`1` or `3`).
    #[inline]
    #[must_use]
    pub const fn channel_count(self) -> usize {
        match self {
            Self::DepthOnly => 1,
            Self::DepthAndSlip => 3,
        }
    }
}

/// Multi-geom tangential slip velocity reduction rule for 3-channel [`TactileTaxelSensor`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum SlipReduction {
    /// Signed tangential slip `[v_rel . t1, v_rel . t2]` (`v_rel = v_target - v_sensor`)
    /// from the deepest penetrating target geom at each taxel (ties broken by lowest `geom_id`).
    #[default]
    SignedDeepest,
    /// Sum of absolute tangential slip magnitudes `+= |v_rel . t_k|` across all
    /// penetrating target geoms (matching MuJoCo `engine_sensor.c:189-190`).
    UnsignedSum,
}

/// Pure-data descriptor for a vertex-based [`TactileTaxelSensor`].
#[derive(Debug, Clone, PartialEq)]
pub struct TactileTaxelDescriptor {
    /// Unique human-readable sensor identifier.
    pub name: String,
    /// Geometry ID of the sensorized surface (excluded as self during evaluation).
    pub sensor_geom_id: u32,
    /// Owning body / weld-group ID of the sensorized surface.
    pub sensor_body_id: u32,
    /// Taxel vertex positions in the sensor geom's local frame `[m]`.
    pub taxel_positions: Vec<[f64; 3]>,
    /// Outward unit surface normals in the sensor geom's local frame.
    pub taxel_normals: Vec<[f64; 3]>,
    /// Optional per-taxel orthonormal local tangent frames `(t1, t2)` perpendicular
    /// to `taxel_normals`. Presence activates 3-channel `[depth, slip_t1, slip_t2]` mode.
    pub tangent_bases: Option<Vec<([f64; 3], [f64; 3])>>,
    /// Reduction rule used when multiple colliding geoms indent the same taxel.
    pub slip_reduction: SlipReduction,
}

impl TactileTaxelDescriptor {
    /// Construct a flat rectangular taxel grid lying on the local `z = plane_z`
    /// plane (`x in [-half_x, +half_x]`, `y in [-half_y, +half_y]`) with
    /// outward normal `+z` and optional orthonormal tangent frame `(+x, +y)`.
    #[allow(clippy::too_many_arguments)]
    pub fn flat_grid_patch(
        name: impl Into<String>,
        sensor_geom_id: u32,
        sensor_body_id: u32,
        nx: usize,
        ny: usize,
        half_x: f64,
        half_y: f64,
        plane_z: f64,
        with_slip: bool,
    ) -> Result<Self, TactileError> {
        if nx == 0 || ny == 0 {
            return Err(TactileError::InvalidParameter {
                what: "flat grid resolution nx and ny must be >= 1",
            });
        }
        if !(half_x.is_finite() && half_y.is_finite() && plane_z.is_finite()) {
            return Err(TactileError::NonFinite {
                field: "flat_grid_patch",
            });
        }
        if half_x < 0.0_f64 || half_y < 0.0_f64 {
            return Err(TactileError::InvalidParameter {
                what: "flat grid half extents must be >= 0",
            });
        }
        let n = nx.checked_mul(ny).ok_or(TactileError::BufferOverflow {
            what: "flat_grid_patch taxel_count",
        })?;
        let mut positions = Vec::with_capacity(n);
        for iy in 0..ny {
            let y = if ny == 1 {
                0.0_f64
            } else {
                -half_y + (2.0_f64 * half_y) * (iy as f64) / ((ny - 1) as f64)
            };
            for ix in 0..nx {
                let x = if nx == 1 {
                    0.0_f64
                } else {
                    -half_x + (2.0_f64 * half_x) * (ix as f64) / ((nx - 1) as f64)
                };
                positions.push([x, y, plane_z]);
            }
        }
        let normals = vec![[0.0_f64, 0.0_f64, 1.0_f64]; n];
        let tangent_bases =
            with_slip.then(|| vec![([1.0_f64, 0.0_f64, 0.0_f64], [0.0_f64, 1.0_f64, 0.0_f64]); n]);
        let desc = Self {
            name: name.into(),
            sensor_geom_id,
            sensor_body_id,
            taxel_positions: positions,
            taxel_normals: normals,
            tangent_bases,
            slip_reduction: SlipReduction::SignedDeepest,
        };
        desc.validate()?;
        Ok(desc)
    }

    /// Build a 3-channel `[depth, slip_t1, slip_t2]` (or 1-channel depth-only)
    /// [`TactileTaxelDescriptor`] directly from mesh vertices and optional triangle
    /// faces (MuJoCo `<sensor><tactile geom="..." mesh="..."/>`).
    ///
    /// Computes exact area-weighted outward vertex normals from `triangles` (falling
    /// back to unit radial outward vectors from the vertex centroid, or `+Z` if
    /// coincident) and constructs deterministic branchless Duff/Frisvad right-handed
    /// orthonormal tangent frames `(t1, t2)` at every vertex.
    pub fn from_triangle_mesh(
        name: impl Into<String>,
        sensor_geom_id: u32,
        sensor_body_id: u32,
        vertices: Vec<[f64; 3]>,
        triangles: &[[u32; 3]],
        with_slip: bool,
        slip_reduction: SlipReduction,
    ) -> Result<Self, TactileError> {
        let n = vertices.len();
        if n == 0 {
            return Err(TactileError::InvalidParameter {
                what: "tactile mesh vertices must be non-empty",
            });
        }
        let mut accum = vec![[0.0_f64; 3]; n];
        for &[i0, i1, i2] in triangles {
            let (a, b, c) = (i0 as usize, i1 as usize, i2 as usize);
            if a >= n || b >= n || c >= n {
                return Err(TactileError::InvalidParameter {
                    what: "tactile mesh triangle vertex index out of range",
                });
            }
            let p0 = vertices[a];
            let p1 = vertices[b];
            let p2 = vertices[c];
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let cr = cross3(e1, e2);
            for idx in [a, b, c] {
                accum[idx][0] += cr[0];
                accum[idx][1] += cr[1];
                accum[idx][2] += cr[2];
            }
        }
        let mut centroid = [0.0_f64; 3];
        for v in &vertices {
            centroid[0] += v[0];
            centroid[1] += v[1];
            centroid[2] += v[2];
        }
        let inv_n = 1.0_f64 / (n as f64);
        centroid[0] *= inv_n;
        centroid[1] *= inv_n;
        centroid[2] *= inv_n;

        let mut normals = Vec::with_capacity(n);
        let mut bases = with_slip.then(|| Vec::with_capacity(n));
        for i in 0..n {
            let mut nx = accum[i];
            let len = norm3(nx);
            let unit_n = if len > 1.0e-12_f64 {
                [nx[0] / len, nx[1] / len, nx[2] / len]
            } else {
                nx = [
                    vertices[i][0] - centroid[0],
                    vertices[i][1] - centroid[1],
                    vertices[i][2] - centroid[2],
                ];
                let rlen = norm3(nx);
                if rlen > 1.0e-12_f64 {
                    [nx[0] / rlen, nx[1] / rlen, nx[2] / rlen]
                } else {
                    [0.0_f64, 0.0_f64, 1.0_f64]
                }
            };
            normals.push(unit_n);
            if let Some(ref mut b) = bases {
                // Branchless Duff et al. (2017) right-handed orthonormal basis around `unit_n`.
                let sign = if unit_n[2] >= 0.0_f64 { 1.0_f64 } else { -1.0_f64 };
                let a = -1.0_f64 / (sign + unit_n[2]);
                let b_xy = unit_n[0] * unit_n[1] * a;
                let t1 = [
                    1.0_f64 + sign * unit_n[0] * unit_n[0] * a,
                    sign * b_xy,
                    -sign * unit_n[0],
                ];
                let t2 = [
                    b_xy,
                    sign + unit_n[1] * unit_n[1] * a,
                    -unit_n[1],
                ];
                b.push((t1, t2));
            }
        }
        let desc = Self {
            name: name.into(),
            sensor_geom_id,
            sensor_body_id,
            taxel_positions: vertices,
            taxel_normals: normals,
            tangent_bases: bases,
            slip_reduction,
        };
        desc.validate()?;
        Ok(desc)
    }

    /// Validate all descriptor geometry, naming, and orthonormality invariants.
    pub fn validate(&self) -> Result<(), TactileError> {
        if self.name.trim().is_empty() {
            return Err(TactileError::EmptyName);
        }
        let n = self.taxel_positions.len();
        if n == 0 {
            return Err(TactileError::InvalidParameter {
                what: "taxel_positions must be non-empty",
            });
        }
        if self.taxel_normals.len() != n {
            return Err(TactileError::LengthMismatch {
                field: "taxel_normals",
                expected: n,
                actual: self.taxel_normals.len(),
            });
        }
        let channels = self.channel_count();
        let _ = channels
            .checked_mul(n)
            .ok_or(TactileError::BufferOverflow {
                what: "tactile output_len",
            })?;
        for (&pos, &nrm) in self.taxel_positions.iter().zip(self.taxel_normals.iter()) {
            check_vec3_finite(pos, "taxel_positions")?;
            validate_unit_vec(nrm, "taxel_normals")?;
        }
        if let Some(ref bases) = self.tangent_bases {
            if bases.len() != n {
                return Err(TactileError::LengthMismatch {
                    field: "tangent_bases",
                    expected: n,
                    actual: bases.len(),
                });
            }
            for (&nrm, &(t1, t2)) in self.taxel_normals.iter().zip(bases.iter()) {
                validate_unit_vec(t1, "tangent_bases.t1")?;
                validate_unit_vec(t2, "tangent_bases.t2")?;
                let e12 = dot3(t1, t2).abs();
                let en1 = dot3(nrm, t1).abs();
                let en2 = dot3(nrm, t2).abs();
                let max_err = e12.max(en1).max(en2);
                if max_err > ORTHONORMAL_TOL {
                    return Err(TactileError::NotOrthonormal {
                        field: "tangent_bases",
                        max_error: max_err,
                    });
                }
            }
        }
        Ok(())
    }

    /// Channel mode determined by the presence of `tangent_bases`.
    #[inline]
    #[must_use]
    pub const fn channel_mode(&self) -> TactileChannelMode {
        if self.tangent_bases.is_some() {
            TactileChannelMode::DepthAndSlip
        } else {
            TactileChannelMode::DepthOnly
        }
    }

    /// Number of scalar channels per taxel (`1` or `3`).
    #[inline]
    #[must_use]
    pub const fn channel_count(&self) -> usize {
        self.channel_mode().channel_count()
    }

    /// Number of taxel vertices on the sensor surface.
    #[inline]
    #[must_use]
    pub fn taxel_count(&self) -> usize {
        self.taxel_positions.len()
    }

    /// Total flat `f64` output buffer length (`channel_count * taxel_count`).
    #[inline]
    #[must_use]
    pub fn output_len(&self) -> usize {
        self.channel_count().saturating_mul(self.taxel_count())
    }

    /// Explicit `fs-qty` SI dimension vector for each planar output channel.
    #[inline]
    #[must_use]
    pub const fn channel_dims(&self) -> &'static [Dims] {
        match self.channel_mode() {
            TactileChannelMode::DepthOnly => &TACTILE_DIMS_1CH,
            TactileChannelMode::DepthAndSlip => &TACTILE_DIMS_3CH,
        }
    }

    /// Generate runtime [`ProbeDescriptor`] metadata entries (one per planar channel)
    /// carrying explicit SI dimensions and unit labels.
    #[must_use]
    pub fn channel_probe_descriptors(
        &self,
        target: &str,
        base_index: usize,
        base_offset: usize,
    ) -> Vec<ProbeDescriptor> {
        let n = self.taxel_count();
        let meta: &[(&str, &str, Dims)] = match self.channel_mode() {
            TactileChannelMode::DepthOnly => &[("depth", "m", DIMS_LENGTH)],
            TactileChannelMode::DepthAndSlip => &[
                ("depth", "m", DIMS_LENGTH),
                ("slip_t1", "m/s", DIMS_VELOCITY),
                ("slip_t2", "m/s", DIMS_VELOCITY),
            ],
        };
        meta.iter()
            .enumerate()
            .map(|(ch, &(qty, unit, dims))| ProbeDescriptor {
                index: base_index + ch,
                name: format!("{}.{qty}", self.name),
                kind: "tactile-taxel".to_owned(),
                target: target.to_owned(),
                quantity: qty.to_owned(),
                unit: unit.to_owned(),
                dims: dims.0,
                offset: base_offset + ch * n,
                len: n,
                shape: vec![n],
            })
            .collect()
    }
}

/// Execution configuration for [`TactileTaxelSensor::eval_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TactileEvalConfig {
    /// Requested worker threads (clamped to `1..=MAX_TACTILE_THREADS`).
    pub num_threads: usize,
    /// Minimum taxel count required to enable multi-threaded chunking.
    pub parallel_threshold: usize,
}

impl Default for TactileEvalConfig {
    fn default() -> Self {
        Self {
            num_threads: 1,
            parallel_threshold: TACTILE_PARALLEL_THRESHOLD,
        }
    }
}

impl TactileEvalConfig {
    /// Construct a configuration requesting `num_threads` workers with the
    /// default [`TACTILE_PARALLEL_THRESHOLD`].
    #[must_use]
    pub const fn with_threads(num_threads: usize) -> Self {
        Self {
            num_threads,
            parallel_threshold: TACTILE_PARALLEL_THRESHOLD,
        }
    }

    /// Effective thread count clamped to `1..=MAX_TACTILE_THREADS`.
    #[inline]
    #[must_use]
    pub fn effective_threads(self) -> usize {
        self.num_threads.clamp(1, MAX_TACTILE_THREADS)
    }
}

/// Caller-owned reusable workspace eliminating heap allocations on warm
/// [`TactileTaxelSensor::eval_into`] calls.
#[derive(Debug, Default)]
pub struct TactileScratch {
    active_target_indices: Vec<usize>,
    seen_geom_ids: Vec<u32>,
    weights: Vec<u32>,
}

impl TactileScratch {
    /// Construct empty scratch storage (grows on first call, reused thereafter).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-allocate scratch capacity for up to `max_targets` candidate geoms.
    #[must_use]
    pub fn with_capacity(max_targets: usize) -> Self {
        Self {
            active_target_indices: Vec::with_capacity(max_targets),
            seen_geom_ids: Vec::with_capacity(max_targets),
            weights: Vec::with_capacity(MAX_TACTILE_THREADS),
        }
    }

    fn reset(&mut self) {
        self.active_target_indices.clear();
        self.seen_geom_ids.clear();
    }
}

/// Diagnostic receipt emitted by [`TactileTaxelSensor::eval_into`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TactileEvalReceipt {
    /// Total taxel vertices evaluated.
    pub taxel_count: usize,
    /// Scalar channels written per taxel (`1` or `3`, planar layout).
    pub channel_count: usize,
    /// Unique supported colliding target geoms evaluated.
    pub evaluated_target_count: usize,
    /// Number of taxels with strictly positive indentation (`depth > 0.0`).
    pub active_taxel_count: usize,
    /// Maximum penetration depth across all taxels `[m]`.
    pub max_depth: f64,
    /// Target entries skipped because `geom_id == sensor_geom_id`.
    pub skipped_self_count: usize,
    /// Duplicate `geom_id` target entries deduplicated.
    pub skipped_duplicate_count: usize,
    /// Total unsupported target geoms gracefully skipped (`HeightField` + `MeshWithoutSdf`).
    pub skipped_unsupported_count: usize,
    /// Skipped [`TactileTargetShape::HeightField`] geoms.
    pub skipped_heightfield_count: usize,
    /// Skipped [`TactileTargetShape::MeshWithoutSdf`] geoms.
    pub skipped_mesh_without_sdf_count: usize,
    /// Worker threads used (`1` on sequential path).
    pub threads_used: usize,
}

impl TactileEvalReceipt {
    /// Returns `true` if one or more unsupported colliding geoms were skipped.
    #[inline]
    #[must_use]
    pub const fn has_skipped_unsupported(&self) -> bool {
        self.skipped_unsupported_count > 0
    }
}

/// Validated vertex-based tactile sensor (`mjSENS_TACTILE`).
#[derive(Debug, Clone, PartialEq)]
pub struct TactileTaxelSensor {
    desc: TactileTaxelDescriptor,
}

impl TactileTaxelSensor {
    /// Validate `descriptor` and construct a [`TactileTaxelSensor`].
    pub fn new(descriptor: TactileTaxelDescriptor) -> Result<Self, TactileError> {
        descriptor.validate()?;
        Ok(Self { desc: descriptor })
    }

    /// Borrow the validated [`TactileTaxelDescriptor`].
    #[inline]
    #[must_use]
    pub const fn descriptor(&self) -> &TactileTaxelDescriptor {
        &self.desc
    }

    /// Required flat output length (`channel_count * taxel_count`).
    #[inline]
    #[must_use]
    pub fn output_len(&self) -> usize {
        self.desc.output_len()
    }

    /// Slice the planar depth channel `[0..n_taxels]` from an evaluation buffer.
    #[inline]
    #[must_use]
    pub fn depth_channel<'a>(&self, out: &'a [f64]) -> &'a [f64] {
        &out[..self.desc.taxel_count()]
    }

    /// Slice the planar `t1` slip channel (`None` in `DepthOnly` mode).
    #[inline]
    #[must_use]
    pub fn slip_t1_channel<'a>(&self, out: &'a [f64]) -> Option<&'a [f64]> {
        let n = self.desc.taxel_count();
        (self.desc.channel_mode() == TactileChannelMode::DepthAndSlip).then(|| &out[n..2 * n])
    }

    /// Slice the planar `t2` slip channel (`None` in `DepthOnly` mode).
    #[inline]
    #[must_use]
    pub fn slip_t2_channel<'a>(&self, out: &'a [f64]) -> Option<&'a [f64]> {
        let n = self.desc.taxel_count();
        (self.desc.channel_mode() == TactileChannelMode::DepthAndSlip).then(|| &out[2 * n..3 * n])
    }

    /// Evaluate indentation depth (and optional tangential slip velocities) across
    /// all taxels into planar slice `out` (`out.len() >= self.output_len()`).
    ///
    /// Planar channel layout:
    /// - `out[0..n]` = penetration depth `max(0.0, -sdf(x))` `[m]`
    /// - `out[n..2*n]` = tangential slip along `t1` `[m/s]` (3-channel mode)
    /// - `out[2*n..3*n]` = tangential slip along `t2` `[m/s]` (3-channel mode)
    ///
    /// Unsupported [`TactileTargetShape::HeightField`] and
    /// [`TactileTargetShape::MeshWithoutSdf`] entries are skipped without error
    /// and counted in the returned [`TactileEvalReceipt`].
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn eval_into(
        &self,
        sensor_pose: &RigidPose,
        sensor_twist: &RigidTwist,
        targets: &[TactileTargetGeom<'_>],
        config: TactileEvalConfig,
        scratch: &mut TactileScratch,
        cx: &Cx<'_>,
        out: &mut [f64],
    ) -> Result<TactileEvalReceipt, TactileError> {
        let n = self.desc.taxel_count();
        let channels = self.desc.channel_count();
        let required = channels * n;
        if out.len() < required {
            return Err(TactileError::OutputTooSmall {
                required,
                actual: out.len(),
            });
        }
        sensor_pose.validate("sensor_pose")?;
        sensor_twist.validate("sensor_twist")?;
        cx.checkpoint().map_err(|_| TactileError::Cancelled)?;

        scratch.reset();
        let mut skipped_self = 0usize;
        let mut skipped_dup = 0usize;
        let mut skipped_hfield = 0usize;
        let mut skipped_mesh = 0usize;

        for (idx, target) in targets.iter().enumerate() {
            if target.geom_id == self.desc.sensor_geom_id {
                skipped_self += 1;
                continue;
            }
            if scratch.seen_geom_ids.contains(&target.geom_id) {
                skipped_dup += 1;
                continue;
            }
            scratch.seen_geom_ids.push(target.geom_id);
            target.validate()?;
            match target.shape {
                TactileTargetShape::HeightField => {
                    skipped_hfield += 1;
                }
                TactileTargetShape::MeshWithoutSdf => {
                    skipped_mesh += 1;
                }
                _ => {
                    scratch.active_target_indices.push(idx);
                }
            }
        }
        // Sort active indices by ascending `geom_id` so multi-geom reductions
        // are invariant to input target ordering.
        scratch
            .active_target_indices
            .sort_unstable_by_key(|&i| targets[i].geom_id);

        let skipped_unsupported = skipped_hfield + skipped_mesh;
        let active_indices = &scratch.active_target_indices;

        // Zero output prefix deterministically.
        out[..required].fill(0.0_f64);

        if active_indices.is_empty() {
            return Ok(TactileEvalReceipt {
                taxel_count: n,
                channel_count: channels,
                evaluated_target_count: 0,
                active_taxel_count: 0,
                max_depth: 0.0_f64,
                skipped_self_count: skipped_self,
                skipped_duplicate_count: skipped_dup,
                skipped_unsupported_count: skipped_unsupported,
                skipped_heightfield_count: skipped_hfield,
                skipped_mesh_without_sdf_count: skipped_mesh,
                threads_used: 1,
            });
        }

        let requested = config.effective_threads();
        let use_parallel = requested > 1 && n >= config.parallel_threshold && n > 1;
        let threads_used = if use_parallel { requested.min(n) } else { 1 };
        let positions = self.desc.taxel_positions.as_slice();
        let bases = self.desc.tangent_bases.as_deref();
        let reduction = self.desc.slip_reduction;

        if threads_used == 1 {
            let (ch0, rest) = out[..required].split_at_mut(n);
            let gate = cx.cancel_gate();
            if channels == 3 {
                let (ch1, ch2) = rest.split_at_mut(n);
                let ok = eval_taxel_range(
                    0..n,
                    positions,
                    bases,
                    reduction,
                    sensor_pose,
                    sensor_twist,
                    targets,
                    active_indices,
                    gate,
                    ch0,
                    Some((ch1, ch2)),
                );
                if !ok {
                    return Err(TactileError::Cancelled);
                }
            } else {
                let ok = eval_taxel_range(
                    0..n,
                    positions,
                    None,
                    reduction,
                    sensor_pose,
                    sensor_twist,
                    targets,
                    active_indices,
                    gate,
                    ch0,
                    None,
                );
                if !ok {
                    return Err(TactileError::Cancelled);
                }
            }
        } else {
            scratch.weights.clear();
            scratch.weights.resize(threads_used, 1_u32);
            let ranges: Vec<Range<u64>> = weighted_ranges(n as u64, &scratch.weights);
            let gate = cx.cancel_gate();
            let cancelled = AtomicBool::new(false);

            let (mut ch0_rem, rest) = out[..required].split_at_mut(n);
            let (mut ch1_rem, mut ch2_rem) = if channels == 3 {
                let (a, b) = rest.split_at_mut(n);
                (Some(a), Some(b))
            } else {
                (None, None)
            };

            let mut tasks: Vec<std::sync::Mutex<Option<(Range<usize>, &mut [f64], Option<(&mut [f64], &mut [f64])>)>>> =
                Vec::with_capacity(ranges.len());
            for r in ranges {
                let start = r.start as usize;
                let end = r.end as usize;
                let len = end - start;
                if len == 0 {
                    continue;
                }
                let (d_slice, d_tail) = ch0_rem.split_at_mut(len);
                ch0_rem = d_tail;
                let slip_slices = match (ch1_rem.take(), ch2_rem.take()) {
                    (Some(s1), Some(s2)) => {
                        let (a, a_tail) = s1.split_at_mut(len);
                        let (b, b_tail) = s2.split_at_mut(len);
                        ch1_rem = Some(a_tail);
                        ch2_rem = Some(b_tail);
                        Some((a, b))
                    }
                    _ => None,
                };
                tasks.push(std::sync::Mutex::new(Some((start..end, d_slice, slip_slices))));
            }
            fs_exec::parallel_for_steal(threads_used, tasks.len(), |_worker_id, task_idx| {
                if cancelled.load(Ordering::Acquire) {
                    return;
                }
                let Some((range, d_slice, slip_slices)) = tasks[task_idx]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
                else {
                    return;
                };
                let ok = eval_taxel_range(
                    range,
                    positions,
                    bases,
                    reduction,
                    sensor_pose,
                    sensor_twist,
                    targets,
                    active_indices,
                    gate,
                    d_slice,
                    slip_slices,
                );
                if !ok {
                    cancelled.store(true, Ordering::Release);
                }
            });

            if cancelled.load(Ordering::Acquire) || gate.is_requested() {
                return Err(TactileError::Cancelled);
            }
        }

        // Canonical sequential reduction over finalized depth channel -> receipt is
        // bit-identical across all thread counts.
        let mut active_taxels = 0usize;
        let mut max_depth = 0.0_f64;
        for &d in &out[..n] {
            if d > 0.0_f64 {
                active_taxels += 1;
                if d > max_depth {
                    max_depth = d;
                }
            }
        }

        Ok(TactileEvalReceipt {
            taxel_count: n,
            channel_count: channels,
            evaluated_target_count: active_indices.len(),
            active_taxel_count: active_taxels,
            max_depth,
            skipped_self_count: skipped_self,
            skipped_duplicate_count: skipped_dup,
            skipped_unsupported_count: skipped_unsupported,
            skipped_heightfield_count: skipped_hfield,
            skipped_mesh_without_sdf_count: skipped_mesh,
            threads_used,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_taxel_range(
    range: Range<usize>,
    positions: &[[f64; 3]],
    bases: Option<&[([f64; 3], [f64; 3])]>,
    reduction: SlipReduction,
    sensor_pose: &RigidPose,
    sensor_twist: &RigidTwist,
    targets: &[TactileTargetGeom<'_>],
    active_indices: &[usize],
    gate: &fs_exec::CancelGate,
    depth_out: &mut [f64],
    mut slip_out: Option<(&mut [f64], &mut [f64])>,
) -> bool {
    for (local, taxel_idx) in range.enumerate() {
        if local % CANCEL_POLL_STRIDE == 0 && gate.is_requested() {
            return false;
        }
        let world_pos = sensor_pose.transform_point(positions[taxel_idx]);
        let mut best_depth = 0.0_f64;
        let mut slip_t1 = 0.0_f64;
        let mut slip_t2 = 0.0_f64;

        for &ti in active_indices {
            let target = &targets[ti];
            let local_in_target = target.pose.inv_transform_point(world_pos);
            let Some(sd) = eval_shape_sdf_local(&target.shape, local_in_target) else {
                continue;
            };
            if !(sd < 0.0_f64) {
                continue;
            }
            let depth = -sd;
            let is_deeper = depth > best_depth;
            if is_deeper {
                best_depth = depth;
            }
            if let Some(tb) = bases {
                let need_slip = match reduction {
                    SlipReduction::SignedDeepest => is_deeper,
                    SlipReduction::UnsignedSum => true,
                };
                if need_slip {
                    let v_sensor = sensor_twist.velocity_at(world_pos);
                    let v_target = target.twist.velocity_at(world_pos);
                    let v_rel = sub3(v_target, v_sensor);
                    let (t1_loc, t2_loc) = tb[taxel_idx];
                    let t1_w = sensor_pose.rotate_vec(t1_loc);
                    let t2_w = sensor_pose.rotate_vec(t2_loc);
                    let s1 = dot3(v_rel, t1_w);
                    let s2 = dot3(v_rel, t2_w);
                    match reduction {
                        SlipReduction::SignedDeepest => {
                            slip_t1 = s1;
                            slip_t2 = s2;
                        }
                        SlipReduction::UnsignedSum => {
                            slip_t1 += s1.abs();
                            slip_t2 += s2.abs();
                        }
                    }
                }
            }
        }

        depth_out[local] = best_depth;
        if let Some((ref mut c1, ref mut c2)) = slip_out {
            c1[local] = slip_t1;
            c2[local] = slip_t2;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// TouchGridSensor (spherical foveal contact-wrench grid)
// ---------------------------------------------------------------------------

/// Which entity identifier [`TouchGridSensor`] matches across incoming contacts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TouchGridTarget {
    /// Match any non-self contact involving `body_id` (weld-group ID).
    Body(u32),
    /// Match any non-self contact involving `geom_id`.
    Geom(u32),
}

/// Angular deposition kernel for [`TouchGridSensor`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum TouchGridDeposition {
    /// Assign 100% of each in-FOV contact wrench to its enclosing foveal angular cell
    /// (matching MuJoCo `Histogram2D`, with inclusive upper and lower FOV endpoints).
    #[default]
    NearestBin,
    /// Exact partition-of-unity bilinear deposition across up to 4 neighboring cells
    /// in inverse-foveal angular coordinates (weights strictly `>= 0` and sum to `1`).
    Bilinear,
}

/// Frame convention for the 6 wrench channels stored by [`TouchGridSensor`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum TouchGridWrenchFrame {
    /// Rotate each contact force/torque into the sensor site frame, flip sign when
    /// the sensorized entity is `body1`/`geom1` (so the wrench acts *on* the sensor),
    /// and permute `[x, y, z]` -> `[z, x, y]` (exact MuJoCo `touch_grid` convention).
    #[default]
    SiteFrame,
    /// Accumulate each contact's `[f_n, f_t1, f_t2, tau_spin, tau_r1, tau_r2]`
    /// directly in its own contact frame so channel 0 sums scalar normal contact forces
    /// even over strongly curved fingertips.
    ContactFrame,
}

/// One active rigid-body contact wrench supplied to [`TouchGridSensor::eval_into`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TouchGridContact {
    /// First body / weld-group identifier.
    pub body1_id: u32,
    /// Second body / weld-group identifier.
    pub body2_id: u32,
    /// First geom identifier.
    pub geom1_id: u32,
    /// Second geom identifier.
    pub geom2_id: u32,
    /// World-frame contact point position `[m]`.
    pub position_world: [f64; 3],
    /// Unit contact normal in world coordinates (pointing from entity 1 toward entity 2).
    pub normal_world: [f64; 3],
    /// First unit contact tangent in world coordinates.
    pub tangent1_world: [f64; 3],
    /// Second unit contact tangent in world coordinates (`normal x tangent1`).
    pub tangent2_world: [f64; 3],
    /// Contact wrench `[f_n, f_t1, f_t2, tau_spin, tau_r1, tau_r2]` in the contact frame
    /// acting from entity 1 onto entity 2 (`[N, N, N, N*m, N*m, N*m]`).
    pub wrench_contact: [f64; 6],
}

impl TouchGridContact {
    /// Validate finiteness and orthonormal contact frame when rotated into site frame.
    pub fn validate(&self, require_frame: bool) -> Result<(), TactileError> {
        check_vec3_finite(self.position_world, "contact.position_world")?;
        for w in self.wrench_contact {
            if !w.is_finite() {
                return Err(TactileError::NonFinite {
                    field: "contact.wrench_contact",
                });
            }
        }
        if require_frame {
            validate_unit_vec(self.normal_world, "contact.normal_world")?;
            validate_unit_vec(self.tangent1_world, "contact.tangent1_world")?;
            validate_unit_vec(self.tangent2_world, "contact.tangent2_world")?;
            let max_err = dot3(self.normal_world, self.tangent1_world)
                .abs()
                .max(dot3(self.normal_world, self.tangent2_world).abs())
                .max(dot3(self.tangent1_world, self.tangent2_world).abs());
            if max_err > ORTHONORMAL_TOL {
                return Err(TactileError::NotOrthonormal {
                    field: "contact.frame",
                    max_error: max_err,
                });
            }
        }
        Ok(())
    }
}

/// Pure-data descriptor for a spherical-coordinate [`TouchGridSensor`].
#[derive(Debug, Clone, PartialEq)]
pub struct TouchGridDescriptor {
    /// Unique human-readable sensor identifier.
    pub name: String,
    /// Sensorized body or geom matched against incoming contacts.
    pub target: TouchGridTarget,
    /// Horizontal (azimuth) angular grid resolution (`>= 1`).
    pub n_az: usize,
    /// Vertical (elevation) angular grid resolution (`>= 1`).
    pub n_el: usize,
    /// Total horizontal azimuth field-of-view `[rad]` in `(0, 2*pi]`
    /// (covers `[-fov_az_rad/2, +fov_az_rad/2]` around `-z` boresight).
    pub fov_az_rad: f64,
    /// Total vertical elevation field-of-view `[rad]` in `(0, pi]`
    /// (covers `[-fov_el_rad/2, +fov_el_rad/2]` around `-z` boresight).
    pub fov_el_rad: f64,
    /// Strictly positive foveal power-law distortion exponent (`gamma > 0`):
    /// `edge(t) = half_fov * sign(t) * |t|^gamma`.
    /// `gamma = 1.0` yields uniform angular bins; `gamma > 1.0` concentrates
    /// resolution near the boresight center (`fovea`).
    pub gamma: f64,
    /// Number of emitted channels in `1..=6` (`[normal, t1, t2, spin, r1, r2]`).
    pub channels: usize,
    /// Angular bin deposition rule (`NearestBin` or `Bilinear`).
    pub deposition: TouchGridDeposition,
    /// Frame convention for accumulated wrench channels.
    pub wrench_frame: TouchGridWrenchFrame,
}

impl TouchGridDescriptor {
    /// Validate resolution, FOV bounds, `gamma > 0`, channel count, and size overflow.
    pub fn validate(&self) -> Result<(), TactileError> {
        if self.name.trim().is_empty() {
            return Err(TactileError::EmptyName);
        }
        if self.n_az == 0 || self.n_el == 0 {
            return Err(TactileError::InvalidParameter {
                what: "touch_grid n_az and n_el must be >= 1",
            });
        }
        if !(1..=TOUCH_GRID_MAX_CHANNELS).contains(&self.channels) {
            return Err(TactileError::InvalidParameter {
                what: "touch_grid channels must be in 1..=6",
            });
        }
        check_positive_finite(
            self.fov_az_rad,
            "touch_grid fov_az_rad must be in (0, 2*pi]",
            "touch_grid.fov_az_rad",
        )?;
        if self.fov_az_rad > TAU + 1.0e-12_f64 {
            return Err(TactileError::InvalidParameter {
                what: "touch_grid fov_az_rad must be <= 2*pi",
            });
        }
        check_positive_finite(
            self.fov_el_rad,
            "touch_grid fov_el_rad must be in (0, pi]",
            "touch_grid.fov_el_rad",
        )?;
        if self.fov_el_rad > PI + 1.0e-12_f64 {
            return Err(TactileError::InvalidParameter {
                what: "touch_grid fov_el_rad must be <= pi",
            });
        }
        check_positive_finite(
            self.gamma,
            "touch_grid gamma must be > 0",
            "touch_grid.gamma",
        )?;
        let cells = self
            .n_az
            .checked_mul(self.n_el)
            .ok_or(TactileError::BufferOverflow {
                what: "touch_grid cell_count",
            })?;
        let _ = cells
            .checked_mul(self.channels)
            .ok_or(TactileError::BufferOverflow {
                what: "touch_grid output_len",
            })?;
        Ok(())
    }

    /// Number of angular taxel cells (`n_az * n_el`).
    #[inline]
    #[must_use]
    pub const fn cell_count(&self) -> usize {
        self.n_az.saturating_mul(self.n_el)
    }

    /// Total flat `f64` output length (`channels * n_az * n_el`).
    #[inline]
    #[must_use]
    pub const fn output_len(&self) -> usize {
        self.channels.saturating_mul(self.cell_count())
    }

    /// Explicit `fs-qty` SI dimension vector for each active planar channel.
    #[inline]
    #[must_use]
    pub fn channel_dims(&self) -> &'static [Dims] {
        let count = self.channels.min(TOUCH_GRID_MAX_CHANNELS);
        &TOUCH_GRID_DIMS_6CH[..count]
    }

    /// Generate runtime [`ProbeDescriptor`] entries (one per planar channel)
    /// carrying `[n_el, n_az]` shapes and explicit SI dimensions.
    #[must_use]
    pub fn channel_probe_descriptors(
        &self,
        target_label: &str,
        base_index: usize,
        base_offset: usize,
    ) -> Vec<ProbeDescriptor> {
        let frame = self.cell_count();
        let count = self.channels.min(TOUCH_GRID_MAX_CHANNELS);
        (0..count)
            .map(|ch| ProbeDescriptor {
                index: base_index + ch,
                name: format!("{}.{}", self.name, TOUCH_GRID_CHANNEL_NAMES[ch]),
                kind: "touch-grid".to_owned(),
                target: target_label.to_owned(),
                quantity: TOUCH_GRID_CHANNEL_NAMES[ch].to_owned(),
                unit: TOUCH_GRID_CHANNEL_UNITS[ch].to_owned(),
                dims: TOUCH_GRID_DIMS_6CH[ch].0,
                offset: base_offset + ch * frame,
                len: frame,
                shape: vec![self.n_el, self.n_az],
            })
            .collect()
    }
}

/// Conservation and FOV accounting receipt emitted by [`TouchGridSensor::eval_into`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TouchGridReceipt {
    /// Total contacts matching the sensorized body/geom (excluding self-contacts).
    pub matched_contact_count: usize,
    /// Matched contacts that landed inside `[-fov_az/2, +fov_az/2] x [-fov_el/2, +fov_el/2]`
    /// and were deposited into the grid.
    pub deposited_contact_count: usize,
    /// Matched contacts excluded because their spherical angle fell outside FOV
    /// or because the contact lay at the degenerate sensor origin.
    pub out_of_fov_count: usize,
    /// Subset of `out_of_fov_count` whose local position had zero radius (`[0, 0, 0]`).
    pub degenerate_origin_count: usize,
    /// Contacts skipped because both endpoints matched the same body/geom.
    pub skipped_self_contact_count: usize,
    /// Exact sum of all 6 wrench channels across all matched contacts.
    pub total_matched_wrench: [f64; 6],
    /// Exact sum of all 6 wrench channels deposited into the angular grid.
    pub deposited_wrench: [f64; 6],
    /// Exact sum of all 6 wrench channels excluded as out-of-FOV / origin-degenerate.
    pub out_of_fov_wrench: [f64; 6],
}

/// Foveal angular bin warp family for [`TouchGridSensor`] (`N6`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FovealWarp {
    /// Legacy signed power-law warp `edge(t) = half_fov * sign(t) * |t|^gamma` (`gamma > 0`).
    PowerLaw {
        /// Strictly positive exponent (`1.0` = uniform).
        gamma: f64,
    },
    /// Exact MuJoCo `plugin/sensor/touch_grid.cc` quintic warp (`N6`):
    /// `Fovea(x, gamma) = gamma * x^5 + (1 - gamma) * x` for `gamma in [0, 1]`
    /// (`gamma = 0.0` = uniform; `gamma = 1.0` = maximal foveal concentration).
    MuJoCoQuintic {
        /// Foveal blend weight in `[0.0, 1.0]`.
        gamma: f64,
    },
}

impl FovealWarp {
    /// Validate warp parameters.
    pub fn validate(self) -> Result<(), TactileError> {
        match self {
            Self::PowerLaw { gamma } => check_positive_finite(
                gamma,
                "touch_grid PowerLaw gamma must be > 0",
                "touch_grid.gamma",
            ),
            Self::MuJoCoQuintic { gamma } => {
                if !gamma.is_finite() {
                    return Err(TactileError::NonFinite {
                        field: "touch_grid.gamma",
                    });
                }
                if !(0.0_f64..=1.0_f64).contains(&gamma) {
                    return Err(TactileError::InvalidParameter {
                        what: "touch_grid MuJoCoQuintic gamma must lie in [0, 1]",
                    });
                }
                Ok(())
            }
        }
    }

    /// Forward warp `t in [-1, 1] -> u in [-1, 1]`.
    #[inline]
    #[must_use]
    pub fn forward(self, t: f64) -> f64 {
        match self {
            Self::PowerLaw { gamma } => {
                signed_power(t, gamma, gamma.to_bits() == 1.0_f64.to_bits())
            }
            Self::MuJoCoQuintic { gamma } => {
                if gamma == 0.0_f64 || t == 0.0_f64 {
                    return t;
                }
                let t2 = t * t;
                let t5 = t2 * t2 * t;
                gamma * t5 + (1.0_f64 - gamma) * t
            }
        }
    }

    /// Exact inverse warp `u in [-1, 1] -> t in [-1, 1]` (`<= 1e-15` via safeguarded Newton).
    #[inline]
    #[must_use]
    pub fn inverse(self, u: f64) -> f64 {
        let u = u.clamp(-1.0_f64, 1.0_f64);
        match self {
            Self::PowerLaw { gamma } => {
                let is_u = gamma.to_bits() == 1.0_f64.to_bits();
                signed_power(u, 1.0_f64 / gamma, is_u).clamp(-1.0_f64, 1.0_f64)
            }
            Self::MuJoCoQuintic { gamma } => {
                if gamma == 0.0_f64 || u == 0.0_f64 {
                    return u;
                }
                if gamma == 1.0_f64 {
                    return signed_power(u, 0.2_f64, false).clamp(-1.0_f64, 1.0_f64);
                }
                // Solve f(t) = g * t^5 + (1 - g) * t - |u| = 0 on [0, 1] (strictly convex & increasing).
                let target = u.abs();
                let mut lo = 0.0_f64;
                let mut hi = 1.0_f64;
                let mut t = target.max(signed_power(target, 0.2_f64, false) * gamma + target * (1.0_f64 - gamma));
                for _ in 0..8 {
                    let t2 = t * t;
                    let t4 = t2 * t2;
                    let f = gamma * t4 * t + (1.0_f64 - gamma) * t - target;
                    if f.abs() <= 1.0e-15_f64 {
                        break;
                    }
                    if f < 0.0_f64 {
                        lo = t;
                    } else {
                        hi = t;
                    }
                    let df = 5.0_f64 * gamma * t4 + (1.0_f64 - gamma);
                    let cand = t - f / df;
                    t = if cand > lo && cand < hi {
                        cand
                    } else {
                        0.5_f64 * (lo + hi)
                    };
                }
                if u < 0.0_f64 { -t } else { t }
            }
        }
    }
}

/// Validated spherical-coordinate foveal contact-wrench grid (`touch_grid`).
#[derive(Debug, Clone, PartialEq)]
pub struct TouchGridSensor {
    desc: TouchGridDescriptor,
    warp: FovealWarp,
    half_az: f64,
    half_el: f64,
    az_edges: Vec<f64>,
    el_edges: Vec<f64>,
}

impl TouchGridSensor {
    /// Validate `descriptor` and precompute foveal angular bin edges using [`FovealWarp::PowerLaw`].
    pub fn new(descriptor: TouchGridDescriptor) -> Result<Self, TactileError> {
        descriptor.validate()?;
        let warp = FovealWarp::PowerLaw {
            gamma: descriptor.gamma,
        };
        Self::build_with_warp(descriptor, warp)
    }

    /// Validate `descriptor` and precompute foveal angular bin edges using an explicit [`FovealWarp`]
    /// (supports [`FovealWarp::MuJoCoQuintic`] with `gamma in [0.0, 1.0]`, `N6`).
    pub fn with_foveal_warp(
        mut descriptor: TouchGridDescriptor,
        warp: FovealWarp,
    ) -> Result<Self, TactileError> {
        warp.validate()?;
        // Validate descriptor geometry & resolution while allowing `gamma == 0.0` for MuJoCoQuintic.
        let saved_gamma = descriptor.gamma;
        descriptor.gamma = 1.0_f64;
        descriptor.validate()?;
        descriptor.gamma = match warp {
            FovealWarp::PowerLaw { gamma } | FovealWarp::MuJoCoQuintic { gamma } => gamma,
        };
        let _ = saved_gamma;
        Self::build_with_warp(descriptor, warp)
    }

    /// Construct a MuJoCo-exact `mujoco.sensor.touch_grid` sensor directly from MuJoCo plugin
    /// config parameters (`size = [n_az, n_el]`, half-angle `fov_half_deg = [az_deg, el_deg]`
    /// with `az_deg in (0, 180]`, `el_deg in (0, 90]`, `gamma in [0, 1]`, `nchannel in 1..=6`;
    /// matches `/tmp/mujoco-r3/plugin/sensor/touch_grid.cc:171-243`, `N6`).
    pub fn from_mujoco_plugin_params(
        name: impl Into<String>,
        target: TouchGridTarget,
        n_az: usize,
        n_el: usize,
        fov_half_deg: [f64; 2],
        gamma: f64,
        nchannel: usize,
    ) -> Result<Self, TactileError> {
        if !(fov_half_deg[0].is_finite() && fov_half_deg[0] > 0.0 && fov_half_deg[0] <= 180.0) {
            return Err(TactileError::InvalidParameter {
                what: "mujoco touch_grid fov[0] half-angle must lie in (0, 180] deg",
            });
        }
        if !(fov_half_deg[1].is_finite() && fov_half_deg[1] > 0.0 && fov_half_deg[1] <= 90.0) {
            return Err(TactileError::InvalidParameter {
                what: "mujoco touch_grid fov[1] half-angle must lie in (0, 90] deg",
            });
        }
        let deg_to_rad = PI / 180.0_f64;
        let desc = TouchGridDescriptor {
            name: name.into(),
            target,
            n_az,
            n_el,
            fov_az_rad: (2.0_f64 * fov_half_deg[0] * deg_to_rad).min(TAU),
            fov_el_rad: (2.0_f64 * fov_half_deg[1] * deg_to_rad).min(PI),
            gamma,
            channels: nchannel,
            deposition: TouchGridDeposition::NearestBin,
            wrench_frame: TouchGridWrenchFrame::SiteFrame,
        };
        Self::with_foveal_warp(desc, FovealWarp::MuJoCoQuintic { gamma })
    }

    fn build_with_warp(
        descriptor: TouchGridDescriptor,
        warp: FovealWarp,
    ) -> Result<Self, TactileError> {
        let half_az = (0.5_f64 * descriptor.fov_az_rad).min(PI);
        let half_el = (0.5_f64 * descriptor.fov_el_rad).min(0.5_f64 * PI);
        let az_edges = build_foveal_edges(descriptor.n_az, half_az, warp);
        let el_edges = build_foveal_edges(descriptor.n_el, half_el, warp);
        Ok(Self {
            desc: descriptor,
            warp,
            half_az,
            half_el,
            az_edges,
            el_edges,
        })
    }

    /// Active foveal warp mode (`PowerLaw` or `MuJoCoQuintic`).
    #[inline]
    #[must_use]
    pub const fn foveal_warp(&self) -> FovealWarp {
        self.warp
    }

    /// Borrow the validated [`TouchGridDescriptor`].
    #[inline]
    #[must_use]
    pub const fn descriptor(&self) -> &TouchGridDescriptor {
        &self.desc
    }

    /// Precomputed monotonic azimuth bin edges (`n_az + 1` entries in `[-fov_az/2, +fov_az/2]`).
    #[inline]
    #[must_use]
    pub fn az_edges(&self) -> &[f64] {
        &self.az_edges
    }

    /// Precomputed monotonic elevation bin edges (`n_el + 1` entries in `[-fov_el/2, +fov_el/2]`).
    #[inline]
    #[must_use]
    pub fn el_edges(&self) -> &[f64] {
        &self.el_edges
    }

    /// Total flat `f64` output length (`channels * n_az * n_el`).
    #[inline]
    #[must_use]
    pub const fn output_len(&self) -> usize {
        self.desc.output_len()
    }

    /// Borrow planar channel `channel_idx` (`0..channels`, length `n_az * n_el`).
    #[inline]
    #[must_use]
    pub fn channel_slice<'a>(&self, out: &'a [f64], channel_idx: usize) -> Option<&'a [f64]> {
        if channel_idx >= self.desc.channels {
            return None;
        }
        let frame = self.desc.cell_count();
        Some(&out[channel_idx * frame..(channel_idx + 1) * frame])
    }

    /// Aggregate active contact wrenches into planar slice `out` with **zero
    /// heap allocations**.
    ///
    /// Cell layout: `out[ch * (n_az * n_el) + el_idx * n_az + az_idx]`.
    pub fn eval_into(
        &self,
        site_pose: &RigidPose,
        contacts: &[TouchGridContact],
        out: &mut [f64],
    ) -> Result<TouchGridReceipt, TactileError> {
        self.eval_into_with_distances_scratch(site_pose, contacts, out, None)
    }

    /// Aggregate active contact wrenches AND per-cell mean radial contact distance `[m]`
    /// (matching MuJoCo `touch_grid.cc:378-387` `distance_` matrix, `N6`) into
    /// `mean_distances_out[..n_az * n_el]`.
    pub fn eval_into_with_distances(
        &self,
        site_pose: &RigidPose,
        contacts: &[TouchGridContact],
        out: &mut [f64],
        mean_distances_out: &mut [f64],
    ) -> Result<TouchGridReceipt, TactileError> {
        let mut counts = vec![0u32; self.desc.cell_count()];
        self.eval_into_with_distances_scratch(
            site_pose,
            contacts,
            out,
            Some((mean_distances_out, &mut counts)),
        )
    }

    /// Zero-allocation variant of [`Self::eval_into_with_distances`] reusing caller-supplied
    /// `(mean_distances_out, cell_counts_scratch)` slices (`len >= n_az * n_el`).
    #[allow(clippy::too_many_lines)]
    pub fn eval_into_with_distances_scratch(
        &self,
        site_pose: &RigidPose,
        contacts: &[TouchGridContact],
        out: &mut [f64],
        mut distance_buffers: Option<(&mut [f64], &mut [u32])>,
    ) -> Result<TouchGridReceipt, TactileError> {
        let required = self.output_len();
        if out.len() < required {
            return Err(TactileError::OutputTooSmall {
                required,
                actual: out.len(),
            });
        }
        let frame_size = self.desc.cell_count();
        if let Some((ref dists, ref counts)) = distance_buffers {
            if dists.len() < frame_size {
                return Err(TactileError::OutputTooSmall {
                    required: frame_size,
                    actual: dists.len(),
                });
            }
            if counts.len() < frame_size {
                return Err(TactileError::OutputTooSmall {
                    required: frame_size,
                    actual: counts.len(),
                });
            }
        }
        site_pose.validate("site_pose")?;

        let require_frame = self.desc.wrench_frame == TouchGridWrenchFrame::SiteFrame;
        let n_az = self.desc.n_az;
        let n_el = self.desc.n_el;
        let channels = self.desc.channels;

        // Validate matched contacts before mutating `out` so refusals are atomic.
        for c in contacts {
            let (m1, m2) = match self.desc.target {
                TouchGridTarget::Body(id) => (c.body1_id == id, c.body2_id == id),
                TouchGridTarget::Geom(id) => (c.geom1_id == id, c.geom2_id == id),
            };
            if m1 ^ m2 {
                c.validate(require_frame)?;
            }
        }

        out[..required].fill(0.0_f64);
        if let Some((ref mut dists, ref mut counts)) = distance_buffers {
            dists[..frame_size].fill(0.0_f64);
            counts[..frame_size].fill(0u32);
        }

        let mut matched = 0usize;
        let mut deposited = 0usize;
        let mut out_of_fov = 0usize;
        let mut degenerate_origin = 0usize;
        let mut skipped_self = 0usize;
        let mut total_w = [0.0_f64; 6];
        let mut dep_w = [0.0_f64; 6];
        let mut oof_w = [0.0_f64; 6];

        for c in contacts {
            let (m1, m2) = match self.desc.target {
                TouchGridTarget::Body(id) => (c.body1_id == id, c.body2_id == id),
                TouchGridTarget::Geom(id) => (c.geom1_id == id, c.geom2_id == id),
            };
            if m1 && m2 {
                skipped_self += 1;
                continue;
            }
            if !m1 && !m2 {
                continue;
            }
            matched += 1;

            let w = match self.desc.wrench_frame {
                TouchGridWrenchFrame::SiteFrame => {
                    let sign = if m1 { -1.0_f64 } else { 1.0_f64 };
                    let fc = c.wrench_contact;
                    let f_world = [
                        (c.normal_world[0] * fc[0] + c.tangent1_world[0] * fc[1])
                            + c.tangent2_world[0] * fc[2],
                        (c.normal_world[1] * fc[0] + c.tangent1_world[1] * fc[1])
                            + c.tangent2_world[1] * fc[2],
                        (c.normal_world[2] * fc[0] + c.tangent1_world[2] * fc[1])
                            + c.tangent2_world[2] * fc[2],
                    ];
                    let t_world = [
                        (c.normal_world[0] * fc[3] + c.tangent1_world[0] * fc[4])
                            + c.tangent2_world[0] * fc[5],
                        (c.normal_world[1] * fc[3] + c.tangent1_world[1] * fc[4])
                            + c.tangent2_world[1] * fc[5],
                        (c.normal_world[2] * fc[3] + c.tangent1_world[2] * fc[4])
                            + c.tangent2_world[2] * fc[5],
                    ];
                    let f_site = site_pose.inv_rotate_vec(f_world);
                    let t_site = site_pose.inv_rotate_vec(t_world);
                    // Permute [x, y, z] -> [z, x, y] matching MuJoCo `touch_grid.cc`.
                    [
                        sign * f_site[2],
                        sign * f_site[0],
                        sign * f_site[1],
                        sign * t_site[2],
                        sign * t_site[0],
                        sign * t_site[1],
                    ]
                }
                TouchGridWrenchFrame::ContactFrame => c.wrench_contact,
            };
            for ch in 0..6 {
                total_w[ch] += w[ch];
            }

            let p_loc = site_pose.inv_transform_point(c.position_world);
            let Some((az, el)) = cartesian_to_spherical_neg_z(p_loc) else {
                out_of_fov += 1;
                degenerate_origin += 1;
                for ch in 0..6 {
                    oof_w[ch] += w[ch];
                }
                continue;
            };
            if az < -self.half_az || az > self.half_az || el < -self.half_el || el > self.half_el {
                out_of_fov += 1;
                for ch in 0..6 {
                    oof_w[ch] += w[ch];
                }
                continue;
            }

            deposited += 1;
            for ch in 0..6 {
                dep_w[ch] += w[ch];
            }

            let radius_m = det::sqrt(p_loc[0] * p_loc[0] + p_loc[1] * p_loc[1] + p_loc[2] * p_loc[2]);
            let ix_nearest = locate_bin(&self.az_edges, az);
            let iy_nearest = locate_bin(&self.el_edges, el);
            let cell_nearest = iy_nearest * n_az + ix_nearest;
            if let Some((ref mut dists, ref mut counts)) = distance_buffers {
                dists[cell_nearest] += radius_m;
                counts[cell_nearest] = counts[cell_nearest].saturating_add(1);
            }

            match self.desc.deposition {
                TouchGridDeposition::NearestBin => {
                    for ch in 0..channels {
                        out[ch * frame_size + cell_nearest] += w[ch];
                    }
                }
                TouchGridDeposition::Bilinear => {
                    let (ix0, ix1, wx0, wx1) =
                        bilinear_axis(az, self.half_az, n_az, self.warp);
                    let (iy0, iy1, wy0, wy1) =
                        bilinear_axis(el, self.half_el, n_el, self.warp);
                    let w00 = wy0 * wx0;
                    let w01 = wy0 * wx1;
                    let w10 = wy1 * wx0;
                    let w11 = wy1 * wx1;
                    let c00 = iy0 * n_az + ix0;
                    let c01 = iy0 * n_az + ix1;
                    let c10 = iy1 * n_az + ix0;
                    let c11 = iy1 * n_az + ix1;
                    for ch in 0..channels {
                        let base = ch * frame_size;
                        let val = w[ch];
                        out[base + c00] += w00 * val;
                        if w01 > 0.0_f64 {
                            out[base + c01] += w01 * val;
                        }
                        if w10 > 0.0_f64 {
                            out[base + c10] += w10 * val;
                        }
                        if w11 > 0.0_f64 {
                            out[base + c11] += w11 * val;
                        }
                    }
                }
            }
        }

        if let Some((ref mut dists, ref counts)) = distance_buffers {
            for cell in 0..frame_size {
                if counts[cell] > 0 {
                    dists[cell] /= f64::from(counts[cell]);
                }
            }
        }

        Ok(TouchGridReceipt {
            matched_contact_count: matched,
            deposited_contact_count: deposited,
            out_of_fov_count: out_of_fov,
            degenerate_origin_count: degenerate_origin,
            skipped_self_contact_count: skipped_self,
            total_matched_wrench: total_w,
            deposited_wrench: dep_w,
            out_of_fov_wrench: oof_w,
        })
    }
}

/// Convert site-local Cartesian coordinates `(x, y, z)` to `(azimuth, elevation)`
/// `[rad]` around the `-z` sensor boresight (exact MuJoCo `touch_grid.cc` convention).
///
/// Returns `None` at the degenerate origin `[0, 0, 0]`.
#[must_use]
pub fn cartesian_to_spherical_neg_z(local_xyz: [f64; 3]) -> Option<(f64, f64)> {
    let x = local_xyz[0];
    let y = local_xyz[1];
    let z = local_xyz[2];
    let r_xz = det::hypot(x, z);
    if r_xz == 0.0_f64 && y == 0.0_f64 {
        return None;
    }
    let az = det::atan2(x, -z);
    let el = det::atan2(y, r_xz);
    Some((az, el))
}

fn signed_power(t: f64, exponent: f64, is_unit_exp: bool) -> f64 {
    if is_unit_exp || t == 0.0_f64 {
        return t;
    }
    let mag = det::pow(t.abs(), exponent);
    if t < 0.0_f64 { -mag } else { mag }
}

fn build_foveal_edges(n_bins: usize, half_fov: f64, warp: FovealWarp) -> Vec<f64> {
    let mut edges = Vec::with_capacity(n_bins + 1);
    for k in 0..=n_bins {
        let edge = if k == 0 {
            -half_fov
        } else if k == n_bins {
            half_fov
        } else {
            let t = -1.0_f64 + (2.0_f64 * (k as f64)) / (n_bins as f64);
            half_fov * warp.forward(t)
        };
        edges.push(edge);
    }
    edges
}

/// Inclusive binary search returning bin index in `0..edges.len() - 1` for
/// `edges[0] <= value <= edges[last]`.
fn locate_bin(edges: &[f64], value: f64) -> usize {
    let n_bins = edges.len() - 1;
    let mut lo = 0usize;
    let mut hi = n_bins;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if value < edges[mid] {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    lo.min(n_bins - 1)
}

/// Partition-of-unity 1D linear weights in inverse-foveal cell-center coordinates.
fn bilinear_axis(
    angle: f64,
    half_fov: f64,
    n_bins: usize,
    warp: FovealWarp,
) -> (usize, usize, f64, f64) {
    if n_bins == 1 {
        return (0, 0, 1.0_f64, 0.0_f64);
    }
    let u = (angle / half_fov).clamp(-1.0_f64, 1.0_f64);
    let t = warp.inverse(u).clamp(-1.0_f64, 1.0_f64);
    let max_idx = (n_bins - 1) as f64;
    let coord = (0.5_f64 * (t + 1.0_f64) * (n_bins as f64) - 0.5_f64).clamp(0.0_f64, max_idx);
    let i0 = (coord.floor() as usize).min(n_bins - 1);
    let i1 = (i0 + 1).min(n_bins - 1);
    if i0 == i1 {
        (i0, i0, 1.0_f64, 0.0_f64)
    } else {
        let frac = (coord - (i0 as f64)).clamp(0.0_f64, 1.0_f64);
        (i0, i1, 1.0_f64 - frac, frac)
    }
}
