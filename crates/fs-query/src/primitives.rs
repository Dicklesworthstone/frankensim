//! Analytic primitive colliders (bead `frankensim-mujoco-robotics-k6d9k.15`).
//!
//! Pure geometry shared by every robot-facing contact consumer: the six
//! analytic shapes ([`ColliderShape`]), full `SO(3)` rigid poses
//! ([`ColliderPose`]), the contact record ([`ContactPoint`]), the orthonormal
//! contact frame ([`make_contact_frame`]), support maps, signed distances and
//! the pairwise narrowphase kernels. The symmetric dispatch table that routes a
//! shape pair to one of these kernels lives one layer up, in
//! `fs-contact::primitives`; `fs-scene` uses the shapes and poses directly.
//!
//! # Conventions (MuJoCo 4.1.1, `engine_collision_primitive.c`)
//!
//! - A pose maps local to world: `world = R local + p`. Column `k` of `R` is
//!   local axis `k` in world coordinates.
//! - Capsules and cylinders are aligned with local `z`; `half_length` is half
//!   the segment / barrel length (MuJoCo `size[1]`).
//! - A plane is the local `z = 0` plane, solid below (`z < 0`), normal `+z`,
//!   and infinite.
//! - A kernel that takes shape 1 and shape 2 writes contacts whose normal
//!   points from shape 1 toward shape 2. `distance` is signed: negative is
//!   penetration. `position` is midway between the two surfaces along the
//!   normal, so [`ContactPoint::witness_1`] and [`ContactPoint::witness_2`]
//!   recover the surface points.
//! - Kernels never allocate: they write into the caller's slice and return
//!   the count. A slice shorter than the kernel's documented maximum is
//!   refused before any work ([`PrimitiveError::ContactBufferTooSmall`]).
//! - Arithmetic is ordinary `f64` with no fused multiply-add. The kernels are
//!   nominal (not outward rounded); [`PrimitiveSupportMap`] carries a
//!   certified support slack for the certified `fs-query` routes.

use crate::ConvexSupportMap;
use fs_geom::{Point3, Vec3};

mod boxes;
mod plane;
mod round;

pub use boxes::{BOX_BOX_MAX_CONTACTS, box_box, capsule_box, sphere_box};
pub use plane::{plane_box, plane_capsule, plane_cylinder, plane_ellipsoid, plane_sphere};
pub use round::{
    SegmentClosest, capsule_capsule, ellipsoid_closest_point, segment_closest_weights,
    sphere_capsule, sphere_cylinder, sphere_ellipsoid, sphere_sphere,
};

/// Largest number of contacts any primitive kernel emits (box-box face
/// manifold: a quad clipped by four half-planes keeps at most 8 vertices).
pub const MAX_PRIMITIVE_CONTACTS: usize = 8;

/// MuJoCo `mjMINVAL`: the smallest admissible denominator.
pub(crate) const MIN_VAL: f64 = 1.0e-15;

/// Tolerance on `R^T R - I` (entrywise) for an admitted rotation matrix.
pub const ROTATION_ORTHONORMAL_TOLERANCE: f64 = 1.0e-9;

// ---------------------------------------------------------------------------
// Small fixed-size vector helpers (no allocation, no FMA).
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(crate) fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// `a + s b`.
#[inline]
pub(crate) fn add_scaled(a: [f64; 3], b: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]
}

#[inline]
pub(crate) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn neg(a: [f64; 3]) -> [f64; 3] {
    [-a[0], -a[1], -a[2]]
}

/// MuJoCo `mju_normalize3`: returns the unit vector and the original length;
/// a vector shorter than [`MIN_VAL`] becomes `(1, 0, 0)`.
#[inline]
pub(crate) fn normalize3(a: [f64; 3]) -> ([f64; 3], f64) {
    let len = dot(a, a).sqrt();
    if len < MIN_VAL {
        ([1.0, 0.0, 0.0], len)
    } else {
        let inv = 1.0 / len;
        (scale(a, inv), len)
    }
}

/// Scale-safe Euclidean length (no overflow or underflow for finite input).
#[inline]
fn robust_norm(a: [f64; 3]) -> f64 {
    let m = a[0].abs().max(a[1].abs()).max(a[2].abs());
    if m == 0.0 || !m.is_finite() {
        return m;
    }
    let b = scale(a, 1.0 / m);
    m * dot(b, b).sqrt()
}

/// Scale-safe normalization; `None` for zero or non-finite input.
#[inline]
fn robust_unit(a: [f64; 3]) -> Option<[f64; 3]> {
    if !(a[0].is_finite() && a[1].is_finite() && a[2].is_finite()) {
        return None;
    }
    let m = a[0].abs().max(a[1].abs()).max(a[2].abs());
    if m == 0.0 {
        return None;
    }
    let b = scale(a, 1.0 / m);
    let len = dot(b, b).sqrt();
    Some(scale(b, 1.0 / len))
}

#[inline]
fn is_finite3(a: [f64; 3]) -> bool {
    a[0].is_finite() && a[1].is_finite() && a[2].is_finite()
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Typed refusal of a primitive shape, pose, query or output buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrimitiveError {
    /// A shape parameter is non-finite or not strictly positive.
    InvalidShape {
        /// The refused shape kind.
        kind: ShapeKind,
        /// Which parameter failed.
        reason: &'static str,
    },
    /// A pose is non-finite, not orthonormal, or a reflection.
    InvalidPose {
        /// What failed.
        reason: &'static str,
    },
    /// A contact normal (or plane normal) has no direction.
    DegenerateNormal,
    /// The contact query margin is negative or non-finite, or the tangent
    /// hint is non-finite.
    InvalidQuery {
        /// What failed.
        reason: &'static str,
    },
    /// The caller's contact slice cannot hold the kernel's maximum output.
    ContactBufferTooSmall {
        /// Slots the kernel may need.
        needed: usize,
        /// Slots supplied.
        available: usize,
    },
}

impl core::fmt::Display for PrimitiveError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidShape { kind, reason } => {
                write!(f, "{} collider refused: {reason}", kind.name())
            }
            Self::InvalidPose { reason } => write!(f, "collider pose refused: {reason}"),
            Self::DegenerateNormal => write!(f, "contact normal has no direction"),
            Self::InvalidQuery { reason } => write!(f, "contact query refused: {reason}"),
            Self::ContactBufferTooSmall { needed, available } => write!(
                f,
                "contact buffer holds {available} points but the kernel may emit {needed}"
            ),
        }
    }
}

impl core::error::Error for PrimitiveError {}

// ---------------------------------------------------------------------------
// Shapes
// ---------------------------------------------------------------------------

/// Shape kind, numbered in MuJoCo's dispatch order (`mjtGeom` without the
/// height field, mesh and SDF kinds). The narrowphase table is upper
/// triangular in this order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ShapeKind {
    /// Infinite plane (local `z = 0`, solid below).
    Plane = 0,
    /// Sphere.
    Sphere = 1,
    /// Capsule along local `z`.
    Capsule = 2,
    /// Axis-aligned ellipsoid in the local frame.
    Ellipsoid = 3,
    /// Cylinder along local `z`.
    Cylinder = 4,
    /// Box with local half extents.
    Box = 5,
}

impl ShapeKind {
    /// Every kind, in dispatch order.
    pub const ALL: [ShapeKind; 6] = [
        ShapeKind::Plane,
        ShapeKind::Sphere,
        ShapeKind::Capsule,
        ShapeKind::Ellipsoid,
        ShapeKind::Cylinder,
        ShapeKind::Box,
    ];

    /// Dispatch rank (row/column of the pair table).
    #[must_use]
    pub const fn rank(self) -> usize {
        self as usize
    }

    /// Stable lowercase name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Plane => "plane",
            Self::Sphere => "sphere",
            Self::Capsule => "capsule",
            Self::Ellipsoid => "ellipsoid",
            Self::Cylinder => "cylinder",
            Self::Box => "box",
        }
    }
}

/// An analytic collider shape in its local frame (sizes in metres).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ColliderShape {
    /// The infinite plane `z = 0` of the local frame, solid below.
    Plane,
    /// A sphere centred at the local origin.
    Sphere {
        /// Radius.
        radius: f64,
    },
    /// A capsule: the segment `|z| <= half_length` swept by `radius`.
    Capsule {
        /// Radius.
        radius: f64,
        /// Half the segment length.
        half_length: f64,
    },
    /// An ellipsoid with semi-axes along local x, y and z.
    Ellipsoid {
        /// Semi-axis lengths.
        radii: [f64; 3],
    },
    /// A solid cylinder `x^2 + y^2 <= radius^2`, `|z| <= half_length`.
    Cylinder {
        /// Radius.
        radius: f64,
        /// Half the barrel length.
        half_length: f64,
    },
    /// A box with half extents along local x, y and z.
    Box {
        /// Half extents.
        half_extents: [f64; 3],
    },
}

fn positive_finite(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

impl ColliderShape {
    /// The shape's kind.
    #[must_use]
    pub const fn kind(&self) -> ShapeKind {
        match self {
            Self::Plane => ShapeKind::Plane,
            Self::Sphere { .. } => ShapeKind::Sphere,
            Self::Capsule { .. } => ShapeKind::Capsule,
            Self::Ellipsoid { .. } => ShapeKind::Ellipsoid,
            Self::Cylinder { .. } => ShapeKind::Cylinder,
            Self::Box { .. } => ShapeKind::Box,
        }
    }

    /// Admission: every size finite and strictly positive.
    ///
    /// # Errors
    /// [`PrimitiveError::InvalidShape`] naming the refused parameter.
    pub fn validate(&self) -> Result<(), PrimitiveError> {
        let kind = self.kind();
        let refuse = |reason| Err(PrimitiveError::InvalidShape { kind, reason });
        match *self {
            Self::Plane => Ok(()),
            Self::Sphere { radius } => {
                if positive_finite(radius) {
                    Ok(())
                } else {
                    refuse("radius must be finite and positive")
                }
            }
            Self::Capsule {
                radius,
                half_length,
            }
            | Self::Cylinder {
                radius,
                half_length,
            } => {
                if !positive_finite(radius) {
                    refuse("radius must be finite and positive")
                } else if !positive_finite(half_length) {
                    refuse("half_length must be finite and positive")
                } else {
                    Ok(())
                }
            }
            Self::Ellipsoid { radii } => {
                if radii.iter().all(|r| positive_finite(*r)) {
                    Ok(())
                } else {
                    refuse("every semi-axis must be finite and positive")
                }
            }
            Self::Box { half_extents } => {
                if half_extents.iter().all(|h| positive_finite(*h)) {
                    Ok(())
                } else {
                    refuse("every half extent must be finite and positive")
                }
            }
        }
    }

    /// Radius of a ball about the local origin containing the shape; `None`
    /// for the unbounded plane.
    #[must_use]
    pub fn bounding_radius(&self) -> Option<f64> {
        match *self {
            Self::Plane => None,
            Self::Sphere { radius } => Some(radius),
            Self::Capsule {
                radius,
                half_length,
            } => Some(radius + half_length),
            Self::Ellipsoid { radii } => Some(radii[0].max(radii[1]).max(radii[2])),
            Self::Cylinder {
                radius,
                half_length,
            } => Some(robust_norm([radius, half_length, 0.0])),
            Self::Box { half_extents } => Some(robust_norm(half_extents)),
        }
    }

    /// Size parameters in a fixed order (zero padded): the deterministic
    /// tie-break key used by the symmetric dispatcher.
    #[must_use]
    pub const fn size_key(&self) -> [f64; 3] {
        match *self {
            Self::Plane => [0.0; 3],
            Self::Sphere { radius } => [radius, 0.0, 0.0],
            Self::Capsule {
                radius,
                half_length,
            }
            | Self::Cylinder {
                radius,
                half_length,
            } => [radius, half_length, 0.0],
            Self::Ellipsoid { radii } => radii,
            Self::Box { half_extents } => half_extents,
        }
    }

    /// Local support point: a point of the shape maximizing `dir . x`.
    /// `None` for the unbounded plane. A zero direction returns a fixed
    /// boundary point (deterministic).
    #[must_use]
    pub fn support_local(&self, dir: [f64; 3]) -> Option<[f64; 3]> {
        match *self {
            Self::Plane => None,
            Self::Sphere { radius } => Some(match robust_unit(dir) {
                Some(u) => scale(u, radius),
                None => [radius, 0.0, 0.0],
            }),
            Self::Capsule {
                radius,
                half_length,
            } => {
                let end = if dir[2] >= 0.0 {
                    half_length
                } else {
                    -half_length
                };
                Some(match robust_unit(dir) {
                    Some(u) => add(scale(u, radius), [0.0, 0.0, end]),
                    None => [radius, 0.0, end],
                })
            }
            Self::Ellipsoid { radii } => {
                // MuJoCo mjc_ellipsoidSupport: scale -> normalize -> scale.
                let s = [dir[0] * radii[0], dir[1] * radii[1], dir[2] * radii[2]];
                Some(match robust_unit(s) {
                    Some(u) => [u[0] * radii[0], u[1] * radii[1], u[2] * radii[2]],
                    None => [radii[0], 0.0, 0.0],
                })
            }
            Self::Cylinder {
                radius,
                half_length,
            } => {
                let end = if dir[2] >= 0.0 {
                    half_length
                } else {
                    -half_length
                };
                Some(match robust_unit([dir[0], dir[1], 0.0]) {
                    Some(u) => [u[0] * radius, u[1] * radius, end],
                    None => [radius, 0.0, end],
                })
            }
            Self::Box { half_extents } => {
                let pick = |d: f64, h: f64| if d >= 0.0 { h } else { -h };
                Some([
                    pick(dir[0], half_extents[0]),
                    pick(dir[1], half_extents[1]),
                    pick(dir[2], half_extents[2]),
                ])
            }
        }
    }

    /// Closest boundary point to a local point and the signed distance to it
    /// (positive outside the solid, negative inside, zero on the boundary).
    ///
    /// Closed form for every shape except the ellipsoid, which uses Eberly's
    /// robust bisection (see [`ellipsoid_closest_point`]).
    #[must_use]
    pub fn closest_boundary_local(&self, p: [f64; 3]) -> ([f64; 3], f64) {
        match *self {
            Self::Plane => ([p[0], p[1], 0.0], p[2]),
            Self::Sphere { radius } => {
                let len = robust_norm(p);
                let dir = robust_unit(p).unwrap_or([1.0, 0.0, 0.0]);
                (scale(dir, radius), len - radius)
            }
            Self::Capsule {
                radius,
                half_length,
            } => {
                let axis_point = [0.0, 0.0, p[2].clamp(-half_length, half_length)];
                let off = sub(p, axis_point);
                let len = robust_norm(off);
                let dir = robust_unit(off).unwrap_or([1.0, 0.0, 0.0]);
                (add_scaled(axis_point, dir, radius), len - radius)
            }
            Self::Ellipsoid { radii } => ellipsoid_closest_point(radii, p),
            Self::Cylinder {
                radius,
                half_length,
            } => cylinder_closest_local(radius, half_length, p),
            Self::Box { half_extents } => box_closest_local(half_extents, p),
        }
    }

    /// Signed distance from a local point to the boundary.
    #[must_use]
    pub fn signed_distance_local(&self, p: [f64; 3]) -> f64 {
        self.closest_boundary_local(p).1
    }
}

fn cylinder_closest_local(radius: f64, half_length: f64, p: [f64; 3]) -> ([f64; 3], f64) {
    let radial = robust_norm([p[0], p[1], 0.0]);
    let dir = robust_unit([p[0], p[1], 0.0]).unwrap_or([1.0, 0.0, 0.0]);
    let dr = radial - radius;
    let dz = p[2].abs() - half_length;
    let zsign = if p[2] >= 0.0 { 1.0 } else { -1.0 };
    if dr <= 0.0 && dz <= 0.0 {
        // Inside: exit through the nearer of the barrel and the cap.
        if dz >= dr {
            ([p[0], p[1], zsign * half_length], dz)
        } else {
            ([dir[0] * radius, dir[1] * radius, p[2]], dr)
        }
    } else if dr <= 0.0 {
        // Above or below a cap, inside the barrel radius.
        ([p[0], p[1], zsign * half_length], dz)
    } else if dz <= 0.0 {
        // Beside the barrel, between the caps.
        ([dir[0] * radius, dir[1] * radius, p[2]], dr)
    } else {
        // Nearest the rim circle.
        (
            [dir[0] * radius, dir[1] * radius, zsign * half_length],
            robust_norm([dr, dz, 0.0]),
        )
    }
}

fn box_closest_local(h: [f64; 3], p: [f64; 3]) -> ([f64; 3], f64) {
    let q = [
        p[0].clamp(-h[0], h[0]),
        p[1].clamp(-h[1], h[1]),
        p[2].clamp(-h[2], h[2]),
    ];
    let outside = sub(p, q);
    if outside != [0.0; 3] {
        return (q, robust_norm(outside));
    }
    // Inside (or on the boundary): nearest face, first axis on ties.
    let mut best_axis = 0;
    let mut best_gap = h[0] - p[0].abs();
    for k in 1..3 {
        let gap = h[k] - p[k].abs();
        if gap < best_gap {
            best_gap = gap;
            best_axis = k;
        }
    }
    let mut on_face = p;
    on_face[best_axis] = if p[best_axis] >= 0.0 {
        h[best_axis]
    } else {
        -h[best_axis]
    };
    (on_face, -best_gap)
}

// ---------------------------------------------------------------------------
// Poses
// ---------------------------------------------------------------------------

/// A rigid pose with a full `SO(3)` rotation: `world = rotation * local +
/// position`. `rotation` is row major; column `k` is local axis `k` in world
/// coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColliderPose {
    /// Origin of the local frame in world coordinates \[m\].
    pub position: [f64; 3],
    /// Rotation matrix (row major), orthonormal with determinant +1.
    pub rotation: [[f64; 3]; 3],
}

impl ColliderPose {
    /// The identity pose.
    pub const IDENTITY: ColliderPose = ColliderPose {
        position: [0.0; 3],
        rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };

    /// A pure translation.
    #[must_use]
    pub const fn from_translation(position: [f64; 3]) -> Self {
        Self {
            position,
            rotation: Self::IDENTITY.rotation,
        }
    }

    /// Pose from a position and a quaternion `[w, x, y, z]` (any nonzero
    /// finite norm; it is normalized here, never trusted to be unit).
    ///
    /// # Errors
    /// [`PrimitiveError::InvalidPose`] for non-finite input or a zero
    /// quaternion.
    pub fn from_quaternion(
        position: [f64; 3],
        quaternion: [f64; 4],
    ) -> Result<Self, PrimitiveError> {
        if !is_finite3(position) {
            return Err(PrimitiveError::InvalidPose {
                reason: "position must be finite",
            });
        }
        if !quaternion.iter().all(|c| c.is_finite()) {
            return Err(PrimitiveError::InvalidPose {
                reason: "quaternion must be finite",
            });
        }
        let m = quaternion.iter().fold(0.0_f64, |acc, c| acc.max(c.abs()));
        if m == 0.0 {
            return Err(PrimitiveError::InvalidPose {
                reason: "quaternion has zero norm",
            });
        }
        let s = quaternion.map(|c| c / m);
        let len = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + s[3] * s[3]).sqrt();
        let [w, x, y, z] = s.map(|c| c / len);
        let rotation = [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - w * z),
                2.0 * (x * z + w * y),
            ],
            [
                2.0 * (x * y + w * z),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - w * x),
            ],
            [
                2.0 * (x * z - w * y),
                2.0 * (y * z + w * x),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ];
        Ok(Self { position, rotation })
    }

    /// Pose from a rotation about a (nonzero, finite) axis by `angle_rad`.
    ///
    /// # Errors
    /// [`PrimitiveError::InvalidPose`] for a zero or non-finite axis, a
    /// non-finite angle or position.
    pub fn from_axis_angle(
        position: [f64; 3],
        axis: [f64; 3],
        angle_rad: f64,
    ) -> Result<Self, PrimitiveError> {
        let Some(u) = robust_unit(axis) else {
            return Err(PrimitiveError::InvalidPose {
                reason: "rotation axis must be finite and nonzero",
            });
        };
        if !angle_rad.is_finite() {
            return Err(PrimitiveError::InvalidPose {
                reason: "rotation angle must be finite",
            });
        }
        let (s, c) = (0.5 * angle_rad).sin_cos();
        Self::from_quaternion(position, [c, s * u[0], s * u[1], s * u[2]])
    }

    /// Pose from a position and a row-major rotation matrix, admitted only
    /// when orthonormal to [`ROTATION_ORTHONORMAL_TOLERANCE`] with positive
    /// determinant. The matrix is stored as given (not re-orthonormalized).
    ///
    /// # Errors
    /// [`PrimitiveError::InvalidPose`] naming the failed check.
    pub fn from_rotation_matrix(
        position: [f64; 3],
        rotation: [[f64; 3]; 3],
    ) -> Result<Self, PrimitiveError> {
        let pose = Self { position, rotation };
        pose.validate()?;
        Ok(pose)
    }

    /// Admission check: finite, orthonormal (entrywise `|R^T R - I| <=`
    /// [`ROTATION_ORTHONORMAL_TOLERANCE`]) and proper (`det R > 0`).
    ///
    /// # Errors
    /// [`PrimitiveError::InvalidPose`] naming the failed check.
    pub fn validate(&self) -> Result<(), PrimitiveError> {
        if !is_finite3(self.position) {
            return Err(PrimitiveError::InvalidPose {
                reason: "position must be finite",
            });
        }
        if !self.rotation.iter().all(|row| is_finite3(*row)) {
            return Err(PrimitiveError::InvalidPose {
                reason: "rotation must be finite",
            });
        }
        for a in 0..3 {
            for b in 0..3 {
                let g = dot(self.axis(a), self.axis(b));
                let target = if a == b { 1.0 } else { 0.0 };
                if !((g - target).abs() <= ROTATION_ORTHONORMAL_TOLERANCE) {
                    return Err(PrimitiveError::InvalidPose {
                        reason: "rotation must be orthonormal",
                    });
                }
            }
        }
        let det = dot(cross(self.axis(0), self.axis(1)), self.axis(2));
        if !(det > 0.0) {
            return Err(PrimitiveError::InvalidPose {
                reason: "rotation must be proper (det +1), not a reflection",
            });
        }
        Ok(())
    }

    /// Local axis `k` (column `k` of the rotation) in world coordinates.
    #[inline]
    #[must_use]
    pub fn axis(&self, k: usize) -> [f64; 3] {
        [
            self.rotation[0][k],
            self.rotation[1][k],
            self.rotation[2][k],
        ]
    }

    /// `R v` (local vector to world).
    #[inline]
    #[must_use]
    pub fn transform_vector(&self, v: [f64; 3]) -> [f64; 3] {
        [
            dot(self.rotation[0], v),
            dot(self.rotation[1], v),
            dot(self.rotation[2], v),
        ]
    }

    /// `R^T v` (world vector to local).
    #[inline]
    #[must_use]
    pub fn inverse_transform_vector(&self, v: [f64; 3]) -> [f64; 3] {
        let r = &self.rotation;
        [
            r[0][0] * v[0] + r[1][0] * v[1] + r[2][0] * v[2],
            r[0][1] * v[0] + r[1][1] * v[1] + r[2][1] * v[2],
            r[0][2] * v[0] + r[1][2] * v[1] + r[2][2] * v[2],
        ]
    }

    /// `R p + t` (local point to world).
    #[inline]
    #[must_use]
    pub fn transform_point(&self, p: [f64; 3]) -> [f64; 3] {
        add(self.transform_vector(p), self.position)
    }

    /// `R^T (p - t)` (world point to local).
    #[inline]
    #[must_use]
    pub fn inverse_transform_point(&self, p: [f64; 3]) -> [f64; 3] {
        self.inverse_transform_vector(sub(p, self.position))
    }

    /// `self ∘ inner`: the pose of a frame given relative to `self`.
    #[must_use]
    pub fn compose(&self, inner: &ColliderPose) -> ColliderPose {
        let mut rotation = [[0.0; 3]; 3];
        for (r, row) in rotation.iter_mut().enumerate() {
            for (c, entry) in row.iter_mut().enumerate() {
                *entry = self.rotation[r][0] * inner.rotation[0][c]
                    + self.rotation[r][1] * inner.rotation[1][c]
                    + self.rotation[r][2] * inner.rotation[2][c];
            }
        }
        ColliderPose {
            position: self.transform_point(inner.position),
            rotation,
        }
    }

    /// The inverse rigid motion.
    #[must_use]
    pub fn inverse(&self) -> ColliderPose {
        let r = &self.rotation;
        let rotation = [
            [r[0][0], r[1][0], r[2][0]],
            [r[0][1], r[1][1], r[2][1]],
            [r[0][2], r[1][2], r[2][2]],
        ];
        let t = ColliderPose {
            position: [0.0; 3],
            rotation,
        };
        ColliderPose {
            position: neg(t.transform_vector(self.position)),
            rotation,
        }
    }

    /// The 12 pose numbers in a fixed order (tie-break key).
    #[must_use]
    pub fn key(&self) -> [f64; 12] {
        let r = &self.rotation;
        [
            self.position[0],
            self.position[1],
            self.position[2],
            r[0][0],
            r[0][1],
            r[0][2],
            r[1][0],
            r[1][1],
            r[1][2],
            r[2][0],
            r[2][1],
            r[2][2],
        ]
    }
}

// ---------------------------------------------------------------------------
// Contact points and frames
// ---------------------------------------------------------------------------

/// One contact between shape 1 and shape 2.
///
/// `[normal, tangent1, tangent2]` is a right-handed orthonormal frame (rows
/// of [`ContactPoint::frame`]); `normal` points from shape 1 toward shape 2.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactPoint {
    /// Midpoint between the two surfaces along the normal, world \[m\].
    pub position: [f64; 3],
    /// Unit normal from shape 1 toward shape 2.
    pub normal: [f64; 3],
    /// First unit tangent (the hinted direction when one was usable).
    pub tangent1: [f64; 3],
    /// Second unit tangent, `normal x tangent1`.
    pub tangent2: [f64; 3],
    /// Signed surface distance along the normal \[m\]; negative is
    /// penetration.
    pub distance: f64,
}

impl ContactPoint {
    /// An all-zero record for initializing caller buffers.
    pub const ZERO: ContactPoint = ContactPoint {
        position: [0.0; 3],
        normal: [0.0; 3],
        tangent1: [0.0; 3],
        tangent2: [0.0; 3],
        distance: 0.0,
    };

    /// Penetration depth, `-distance` (positive when overlapping).
    #[must_use]
    pub fn depth(&self) -> f64 {
        -self.distance
    }

    /// Surface point of shape 1: `position - distance/2 * normal`.
    #[must_use]
    pub fn witness_1(&self) -> [f64; 3] {
        add_scaled(self.position, self.normal, -0.5 * self.distance)
    }

    /// Surface point of shape 2: `position + distance/2 * normal`.
    #[must_use]
    pub fn witness_2(&self) -> [f64; 3] {
        add_scaled(self.position, self.normal, 0.5 * self.distance)
    }

    /// Frame rows `[normal, tangent1, tangent2]`.
    #[must_use]
    pub fn frame(&self) -> [[f64; 3]; 3] {
        [self.normal, self.tangent1, self.tangent2]
    }

    /// The same contact seen with the shapes exchanged: normal and second
    /// tangent negated (the frame stays right handed), position and
    /// distance unchanged, so the witnesses swap.
    #[must_use]
    pub fn flipped(&self) -> ContactPoint {
        ContactPoint {
            position: self.position,
            normal: neg(self.normal),
            tangent1: self.tangent1,
            tangent2: neg(self.tangent2),
            distance: self.distance,
        }
    }
}

/// Per-call contact options.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactQuery {
    /// Contacts are reported while `distance <= margin` \[m\] (finite, >= 0).
    pub margin: f64,
    /// Optional world direction for `tangent1` (for example the free-rolling
    /// roller axis of a mecanum or omni wheel, so an anisotropic friction
    /// cone can be expressed in this frame). Its component along the normal
    /// is removed; a hint parallel to the normal falls back to the default
    /// tangent. When `None`, a kernel's intrinsic tangent (the capsule axis
    /// for plane-capsule) or the default is used.
    pub tangent_hint_world: Option<[f64; 3]>,
}

impl ContactQuery {
    /// Touching-or-penetrating contacts only, no tangent hint.
    pub const EXACT: ContactQuery = ContactQuery {
        margin: 0.0,
        tangent_hint_world: None,
    };

    /// A query with a margin and no tangent hint.
    #[must_use]
    pub const fn new(margin: f64) -> Self {
        Self {
            margin,
            tangent_hint_world: None,
        }
    }

    /// A query with a margin and a world tangent hint.
    #[must_use]
    pub const fn hinted(margin: f64, tangent_hint_world: [f64; 3]) -> Self {
        Self {
            margin,
            tangent_hint_world: Some(tangent_hint_world),
        }
    }

    /// Admission: finite nonnegative margin, finite hint.
    ///
    /// # Errors
    /// [`PrimitiveError::InvalidQuery`].
    pub fn validate(&self) -> Result<(), PrimitiveError> {
        if !(self.margin.is_finite() && self.margin >= 0.0) {
            return Err(PrimitiveError::InvalidQuery {
                reason: "margin must be finite and nonnegative",
            });
        }
        if let Some(hint) = self.tangent_hint_world
            && !is_finite3(hint)
        {
            return Err(PrimitiveError::InvalidQuery {
                reason: "tangent hint must be finite",
            });
        }
        Ok(())
    }
}

/// Orthonormal right-handed contact frame `[n, t1, t2]` from a normal and an
/// optional tangent hint (MuJoCo `mju_makeFrame`, including the 4.1.0
/// double-cross fix `ce23b6e70` / `#1949`).
///
/// 1. `n` is the normalized normal (scale safe).
/// 2. The hint, if finite and nonzero, is normalized; otherwise the default
///    is `(0, 1, 0)` when `|n_y| < 0.5`, else `(0, 0, 1)`.
/// 3. `tmp = n x t`; when `|tmp|^2 >= 1e-30` (hint not parallel to `n`),
///    `t1 = normalize(tmp x n)` — the second cross product annihilates the
///    rounding error that a single Gram-Schmidt step would leave along `n` —
///    and `t2 = n x t1`.
/// 4. Otherwise `t2 = normalize(n x (1,0,0))` (or `n x (0,1,0)` when `n` is
///    parallel to x) and `t1 = t2 x n`.
///
/// The result satisfies `| |n| - 1 |`, `|n.t1|`, `|n.t2|`, `|t1.t2|` at
/// rounding level and `det [n, t1, t2] = +1`. `t1` depends only on the line
/// of `n`, so `make_contact_frame(-n, h) = [-n, t1, -t2]`.
///
/// # Errors
/// [`PrimitiveError::DegenerateNormal`] for a zero or non-finite normal.
pub fn make_contact_frame(
    normal: [f64; 3],
    tangent_hint: Option<[f64; 3]>,
) -> Result<[[f64; 3]; 3], PrimitiveError> {
    let n = robust_unit(normal).ok_or(PrimitiveError::DegenerateNormal)?;
    Ok(frame_from_unit_normal(n, tangent_hint))
}

pub(crate) fn frame_from_unit_normal(n: [f64; 3], tangent_hint: Option<[f64; 3]>) -> [[f64; 3]; 3] {
    const EPS_SQR: f64 = MIN_VAL * MIN_VAL;
    let t = tangent_hint.and_then(robust_unit).unwrap_or_else(|| {
        if n[1] < 0.5 && n[1] > -0.5 {
            [0.0, 1.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        }
    });
    let tmp = cross(n, t);
    if dot(tmp, tmp) < EPS_SQR {
        // Hint parallel to the normal: z = n x e_x (or n x e_y).
        let mut z;
        let mut norm2 = n[1] * n[1] + n[2] * n[2];
        if norm2 >= EPS_SQR {
            z = [0.0, n[2], -n[1]];
        } else {
            z = [-n[2], 0.0, n[0]];
            norm2 = n[0] * n[0] + n[2] * n[2];
        }
        z = scale(z, 1.0 / norm2.sqrt());
        let t1 = cross(z, n);
        [n, t1, z]
    } else {
        let y = cross(tmp, n);
        let t1 = scale(y, 1.0 / dot(y, y).sqrt());
        let t2 = cross(n, t1);
        [n, t1, t2]
    }
}

/// Write one contact with its frame. `normal` must already be unit length.
#[inline]
pub(crate) fn emit(
    out: &mut [ContactPoint],
    k: usize,
    position: [f64; 3],
    normal: [f64; 3],
    distance: f64,
    intrinsic_tangent: Option<[f64; 3]>,
    query: &ContactQuery,
) {
    let hint = query.tangent_hint_world.or(intrinsic_tangent);
    let frame = frame_from_unit_normal(normal, hint);
    out[k] = ContactPoint {
        position,
        normal: frame[0],
        tangent1: frame[1],
        tangent2: frame[2],
        distance,
    };
}

/// Common kernel preamble: query admission and output capacity.
#[inline]
pub(crate) fn prepare(
    out: &[ContactPoint],
    query: &ContactQuery,
    needed: usize,
) -> Result<(), PrimitiveError> {
    query.validate()?;
    if out.len() < needed {
        return Err(PrimitiveError::ContactBufferTooSmall {
            needed,
            available: out.len(),
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Posed primitives and the support-map bridge
// ---------------------------------------------------------------------------

/// A validated shape at a validated pose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PosedPrimitive {
    shape: ColliderShape,
    pose: ColliderPose,
}

impl PosedPrimitive {
    /// Admit a shape at a pose.
    ///
    /// # Errors
    /// [`PrimitiveError::InvalidShape`] or [`PrimitiveError::InvalidPose`].
    pub fn new(shape: ColliderShape, pose: ColliderPose) -> Result<Self, PrimitiveError> {
        shape.validate()?;
        pose.validate()?;
        Ok(Self { shape, pose })
    }

    /// The shape.
    #[must_use]
    pub const fn shape(&self) -> &ColliderShape {
        &self.shape
    }

    /// The pose.
    #[must_use]
    pub const fn pose(&self) -> &ColliderPose {
        &self.pose
    }

    /// The shape kind.
    #[must_use]
    pub const fn kind(&self) -> ShapeKind {
        self.shape.kind()
    }

    /// World support point in direction `dir`; `None` for a plane.
    #[must_use]
    pub fn support_world(&self, dir: [f64; 3]) -> Option<[f64; 3]> {
        let local = self
            .shape
            .support_local(self.pose.inverse_transform_vector(dir))?;
        Some(self.pose.transform_point(local))
    }

    /// Closest boundary point (world) and signed distance of a world point.
    #[must_use]
    pub fn closest_boundary(&self, point: [f64; 3]) -> ([f64; 3], f64) {
        let (local, sd) = self
            .shape
            .closest_boundary_local(self.pose.inverse_transform_point(point));
        (self.pose.transform_point(local), sd)
    }

    /// Signed distance of a world point (positive outside).
    #[must_use]
    pub fn signed_distance(&self, point: [f64; 3]) -> f64 {
        self.shape
            .signed_distance_local(self.pose.inverse_transform_point(point))
    }

    /// The certified support map of a bounded primitive; `None` for a plane.
    #[must_use]
    pub fn support_map(&self) -> Option<PrimitiveSupportMap> {
        let radius = self.shape.bounding_radius()?;
        let p = self.pose.position;
        let scale_m = p[0].abs().max(p[1].abs()).max(p[2].abs()) + radius;
        // Local support evaluation, rotation, normalization and translation
        // cost a few dozen ulps at the |p| + radius scale; 2^-40 of that
        // scale (~4e3 ulps) is a generous certified ceiling.
        const TWO_POW_MINUS_40: f64 = 1.0 / 1_099_511_627_776.0;
        let slack = (scale_m * TWO_POW_MINUS_40).next_up();
        Some(PrimitiveSupportMap { body: *self, slack })
    }
}

/// A bounded posed primitive presented as an `fs-query`
/// [`ConvexSupportMap`], so certified separation / penetration routes (and
/// the GJK/EPA route of bead `.19`) can consume any analytic collider.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrimitiveSupportMap {
    body: PosedPrimitive,
    slack: f64,
}

impl PrimitiveSupportMap {
    /// The wrapped primitive.
    #[must_use]
    pub const fn primitive(&self) -> &PosedPrimitive {
        &self.body
    }
}

impl ConvexSupportMap for PrimitiveSupportMap {
    fn support_point(&self, direction: Vec3) -> Point3 {
        let s = self
            .body
            .support_world([direction.x, direction.y, direction.z])
            .unwrap_or(self.body.pose.position);
        Point3::new(s[0], s[1], s[2])
    }

    fn interior_point(&self) -> Point3 {
        let p = self.body.pose.position;
        Point3::new(p[0], p[1], p[2])
    }

    fn support_slack(&self) -> f64 {
        self.slack
    }

    fn contained_ball_radius(&self, center: Point3) -> Option<f64> {
        // For a convex body the ball of radius |signed distance| about an
        // interior point is contained; deflate by a rounding allowance.
        let sd = self.body.signed_distance([center.x, center.y, center.z]);
        let radius = -sd - 4.0 * self.slack;
        (radius > 0.0).then_some(radius)
    }

    fn name(&self) -> &'static str {
        match self.body.kind() {
            ShapeKind::Plane => "primitive-plane",
            ShapeKind::Sphere => "primitive-sphere",
            ShapeKind::Capsule => "primitive-capsule",
            ShapeKind::Ellipsoid => "primitive-ellipsoid",
            ShapeKind::Cylinder => "primitive-cylinder",
            ShapeKind::Box => "primitive-box",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame_law(f: &[[f64; 3]; 3]) {
        for row in f {
            assert!((dot(*row, *row).sqrt() - 1.0).abs() <= 1e-14, "{f:?}");
        }
        assert!(dot(f[0], f[1]).abs() <= 1e-14, "{f:?}");
        assert!(dot(f[0], f[2]).abs() <= 1e-14, "{f:?}");
        assert!(dot(f[1], f[2]).abs() <= 1e-14, "{f:?}");
        let det = dot(cross(f[0], f[1]), f[2]);
        assert!((det - 1.0).abs() <= 1e-14, "{f:?}");
    }

    #[test]
    fn frame_follows_the_hint_and_falls_back_when_parallel() {
        let f = make_contact_frame([0.0, 0.0, 2.0], Some([3.0, 0.0, 0.5])).expect("frame");
        frame_law(&f);
        assert_eq!(f[0], [0.0, 0.0, 1.0]);
        assert!((f[1][0] - 1.0).abs() < 1e-15);
        let parallel = make_contact_frame([0.0, 0.0, 1.0], Some([0.0, 0.0, -4.0])).expect("frame");
        frame_law(&parallel);
        let x_normal = make_contact_frame([1.0, 0.0, 0.0], Some([1.0, 0.0, 0.0])).expect("frame");
        frame_law(&x_normal);
        assert_eq!(
            make_contact_frame([0.0; 3], None),
            Err(PrimitiveError::DegenerateNormal)
        );
    }

    #[test]
    fn quaternion_pose_is_orthonormal_and_round_trips() {
        let pose =
            ColliderPose::from_quaternion([1.0, -2.0, 3.0], [0.3, -0.5, 0.7, 0.2]).expect("pose");
        pose.validate().expect("admits");
        let p = [0.25, -1.5, 2.0];
        let back = pose.inverse_transform_point(pose.transform_point(p));
        for k in 0..3 {
            assert!((back[k] - p[k]).abs() < 1e-14);
        }
        let ident = pose.compose(&pose.inverse());
        for (r, row) in ident.rotation.iter().enumerate() {
            for (c, v) in row.iter().enumerate() {
                let target = if r == c { 1.0 } else { 0.0 };
                assert!((v - target).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn reflections_and_skew_matrices_are_refused() {
        let mirror = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]];
        assert!(ColliderPose::from_rotation_matrix([0.0; 3], mirror).is_err());
        let skew = [[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(ColliderPose::from_rotation_matrix([0.0; 3], skew).is_err());
    }
}
