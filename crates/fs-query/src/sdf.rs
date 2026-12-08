//! Analytic smooth primitive SDFs, posed SDF wrappers, and composite SDF operators
//! (bead `frankensim-mujoco-robotics-k6d9k.41`).
//!
//! Matches MuJoCo 4.1.1 (`engine_collision_sdf.c` `geomDistance`, `geomGradient`,
//! `radialField3d`, `mjc_distance`, `mjc_gradient`) with:
//!
//! - Exact signed distances & gradients for `Plane`, `Sphere`, `Capsule`, and `Cylinder`;
//! - Inigo Quilez approximate signed distance `k0 * (k0 - 1) / k1` and exact analytic
//!   derivative for `Ellipsoid`;
//! - Exact IQ exterior distance/gradient for `Box` combined with MuJoCo's smooth
//!   `radialField3d` interior field (eliminating abrupt `90°` normal jumps across
//!   diagonal medial planes), plus exact interior helpers [`box_distance_exact`] and
//!   [`box_gradient_exact`];
//! - Composite operators [`CompositeSdfOp::Single`], [`CompositeSdfOp::Intersection`],
//!   [`CompositeSdfOp::Midsurface`], and [`CompositeSdfOp::Collision`];
//! - Deterministic low-discrepancy [`halton`] sequence generator;
//! - Re-export of [`fs_rep_sdf::octree_sdf`] so downstream `fs-contact` consumes
//!   [`octree_sdf::OctreeSdf`] and [`octree_sdf::TriangleBvh`] with zero `Cargo.toml`
//!   changes.
//!
//! All arithmetic is ordinary IEEE-754 `f64` with zero `.mul_add` / FMA and
//! `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

pub use fs_rep_sdf::octree_sdf;

use crate::primitives::{ColliderPose, ColliderShape, PosedPrimitive, PrimitiveError};
use octree_sdf::OctreeSdf;

/// Minimum admissible denominator matching MuJoCo `mjMINVAL`.
pub const SDF_MIN_VAL: f64 = 1.0e-15;

// ---------------------------------------------------------------------------
// Deterministic 3D vector helpers (zero `.mul_add`, zero `unsafe`).
// ---------------------------------------------------------------------------

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Scale-safe normalization; returns `[1.0, 0.0, 0.0]` when `||a|| < SDF_MIN_VAL`
/// (matching MuJoCo `mju_normalize3`).
#[inline]
#[must_use]
pub fn normalize_or_unit_x(a: [f64; 3]) -> ([f64; 3], f64) {
    let m = a[0].abs().max(a[1].abs()).max(a[2].abs());
    if !(m.is_finite() && m > 0.0) {
        return ([1.0, 0.0, 0.0], 0.0);
    }
    let s = scale3(a, 1.0 / m);
    let len_s = norm3(s);
    let len = m * len_s;
    if len < SDF_MIN_VAL {
        ([1.0, 0.0, 0.0], len)
    } else {
        (scale3(s, 1.0 / len_s), len)
    }
}

/// Deterministic base-`base` radical-inverse Halton sample in `[0, 1)`.
///
/// Uses `index >= 1` for nonzero interior quasi-random points (`halton(0, base) == 0.0`).
#[must_use]
pub fn halton(mut index: usize, base: usize) -> f64 {
    if base < 2 || index == 0 {
        return 0.0;
    }
    let mut f = 1.0;
    let mut r = 0.0;
    let inv_base = 1.0 / (base as f64);
    while index > 0 {
        f *= inv_base;
        r += f * ((index % base) as f64);
        index /= base;
    }
    r
}

// ---------------------------------------------------------------------------
// Analytic smooth primitive SDFs & gradients
// ---------------------------------------------------------------------------

/// MuJoCo `radialField3d` smooth unit outward vector field inside a box where
/// all three components of `a = |x| - half_extents` are strictly negative.
///
/// Computed algebraically via `[sx * d1 * d2, sy * d0 * d2, sz * d0 * d1]`
/// (`d_k = -a_k > 0`) with scale-safe normalization to avoid division-by-zero
/// overflow arbitrarily close to a box face. Rotates smoothly across diagonal
/// medial planes `|x_i| - s_i == |x_j| - s_j`.
#[must_use]
pub fn box_radial_field_3d(a: [f64; 3], x: [f64; 3], half_extents: [f64; 3]) -> [f64; 3] {
    let d0 = -a[0];
    let d1 = -a[1];
    let d2 = -a[2];
    let raw = [
        half_extents[0] * d1 * d2,
        half_extents[1] * d0 * d2,
        half_extents[2] * d0 * d1,
    ];
    let (mut field, _) = normalize_or_unit_x(raw);
    if x[0] < 0.0 {
        field[0] = -field[0];
    }
    if x[1] < 0.0 {
        field[1] = -field[1];
    }
    if x[2] < 0.0 {
        field[2] = -field[2];
    }
    field
}

/// Exact Euclidean signed distance to a local axis-aligned box (`< 0` inside).
#[must_use]
pub fn box_distance_exact(x: [f64; 3], half_extents: [f64; 3]) -> f64 {
    let a = [
        x[0].abs() - half_extents[0],
        x[1].abs() - half_extents[1],
        x[2].abs() - half_extents[2],
    ];
    let q = [a[0].max(0.0), a[1].max(0.0), a[2].max(0.0)];
    let outside = norm3(q);
    let inside = a[0].max(a[1]).max(a[2]).min(0.0);
    inside + outside
}

/// Exact Euclidean outward gradient of a local axis-aligned box (discontinuous
/// across interior diagonal medial planes; prefer [`primitive_gradient`] for
/// smooth optimization).
#[must_use]
pub fn box_gradient_exact(x: [f64; 3], half_extents: [f64; 3]) -> [f64; 3] {
    let a = [
        x[0].abs() - half_extents[0],
        x[1].abs() - half_extents[1],
        x[2].abs() - half_extents[2],
    ];
    if a[0] >= 0.0 || a[1] >= 0.0 || a[2] >= 0.0 {
        box_exterior_gradient(a, x)
    } else {
        let mut best = 0usize;
        if a[1] > a[best] {
            best = 1;
        }
        if a[2] > a[best] {
            best = 2;
        }
        let mut g = [0.0; 3];
        g[best] = if x[best] < 0.0 { -1.0 } else { 1.0 };
        g
    }
}

#[inline]
fn box_exterior_gradient(a: [f64; 3], x: [f64; 3]) -> [f64; 3] {
    let q = [a[0].max(0.0), a[1].max(0.0), a[2].max(0.0)];
    let len = norm3(q);
    if len == 0.0 {
        let mut g = [0.0; 3];
        for k in 0..3 {
            if a[k] == 0.0 {
                g[k] = if x[k] < 0.0 { -1.0 } else { 1.0 };
            }
        }
        normalize_or_unit_x(g).0
    } else {
        let inv = 1.0 / len;
        [
            if a[0] > 0.0 {
                let s = if x[0] < 0.0 { -1.0 } else { 1.0 };
                s * q[0] * inv
            } else {
                0.0
            },
            if a[1] > 0.0 {
                let s = if x[1] < 0.0 { -1.0 } else { 1.0 };
                s * q[1] * inv
            } else {
                0.0
            },
            if a[2] > 0.0 {
                let s = if x[2] < 0.0 { -1.0 } else { 1.0 };
                s * q[2] * inv
            } else {
                0.0
            },
        ]
    }
}

/// Evaluates the MuJoCo-compatible smooth signed distance of an analytic
/// [`ColliderShape`] at local point `x` (`< 0` inside, `> 0` outside) \[m\].
///
/// - `Plane`, `Sphere`, `Capsule`, `Cylinder`: exact signed Euclidean distance.
/// - `Ellipsoid`: Inigo Quilez `k0 * (k0 - 1) / k1` approximation (`-min(radii)`
///   when `k1 < SDF_MIN_VAL`).
/// - `Box`: exact IQ exterior distance; MuJoCo [`box_radial_field_3d`] ray-exit
///   negative distance in the strict interior.
#[must_use]
pub fn primitive_distance(shape: &ColliderShape, x: [f64; 3]) -> f64 {
    match *shape {
        ColliderShape::Plane => x[2],
        ColliderShape::Sphere { radius } => norm3(x) - radius,
        ColliderShape::Capsule {
            radius,
            half_length,
        } => {
            let cz = x[2].clamp(-half_length, half_length);
            let a = [x[0], x[1], x[2] - cz];
            norm3(a) - radius
        }
        ColliderShape::Cylinder {
            radius,
            half_length,
        } => {
            let rho = (x[0] * x[0] + x[1] * x[1]).sqrt();
            let dr = rho - radius;
            let dz = x[2].abs() - half_length;
            let or = dr.max(0.0);
            let oz = dz.max(0.0);
            dr.max(dz).min(0.0) + (or * or + oz * oz).sqrt()
        }
        ColliderShape::Ellipsoid { radii } => {
            let a = [x[0] / radii[0], x[1] / radii[1], x[2] / radii[2]];
            let b = [a[0] / radii[0], a[1] / radii[1], a[2] / radii[2]];
            let k0 = norm3(a);
            let k1 = norm3(b);
            if k1 < SDF_MIN_VAL {
                -radii[0].min(radii[1]).min(radii[2])
            } else {
                k0 * (k0 - 1.0) / k1
            }
        }
        ColliderShape::Box { half_extents } => {
            let a = [
                x[0].abs() - half_extents[0],
                x[1].abs() - half_extents[1],
                x[2].abs() - half_extents[2],
            ];
            if a[0] >= 0.0 || a[1] >= 0.0 || a[2] >= 0.0 {
                let q = [a[0].max(0.0), a[1].max(0.0), a[2].max(0.0)];
                norm3(q)
            } else {
                let field = box_radial_field_3d(a, x, half_extents);
                let t0 = if field[0].abs() > 0.0 {
                    -a[0] / field[0].abs()
                } else {
                    f64::INFINITY
                };
                let t1 = if field[1].abs() > 0.0 {
                    -a[1] / field[1].abs()
                } else {
                    f64::INFINITY
                };
                let t2 = if field[2].abs() > 0.0 {
                    -a[2] / field[2].abs()
                } else {
                    f64::INFINITY
                };
                -t0.min(t1).min(t2)
            }
        }
    }
}

/// Evaluates the analytic smooth gradient of [`primitive_distance`] at local point `x`.
///
/// Matches the exact analytical derivative for `Plane`, `Sphere`, `Capsule`,
/// `Cylinder`, `Ellipsoid` (IQ `k0 * (k0 - 1) / k1`), and exterior `Box`, and
/// returns MuJoCo's smooth [`box_radial_field_3d`] unit field inside a `Box`.
#[must_use]
pub fn primitive_gradient(shape: &ColliderShape, x: [f64; 3]) -> [f64; 3] {
    match *shape {
        ColliderShape::Plane => [0.0, 0.0, 1.0],
        ColliderShape::Sphere { .. } => normalize_or_unit_x(x).0,
        ColliderShape::Capsule { half_length, .. } => {
            let cz = x[2].clamp(-half_length, half_length);
            let a = [x[0], x[1], x[2] - cz];
            normalize_or_unit_x(a).0
        }
        ColliderShape::Cylinder {
            radius,
            half_length,
        } => {
            let rho = (x[0] * x[0] + x[1] * x[1]).sqrt();
            let dr = rho - radius;
            let dz = x[2].abs() - half_length;
            let or = dr.max(0.0);
            let oz = dz.max(0.0);
            let outside = (or * or + oz * oz).sqrt();
            if outside > 0.0 {
                let inv_out = 1.0 / outside;
                let (gx, gy) = if or > 0.0 && rho > SDF_MIN_VAL {
                    let s = (or * inv_out) / rho;
                    (x[0] * s, x[1] * s)
                } else {
                    (0.0, 0.0)
                };
                let gz = if oz > 0.0 {
                    let sz = if x[2] < 0.0 { -1.0 } else { 1.0 };
                    sz * oz * inv_out
                } else {
                    0.0
                };
                [gx, gy, gz]
            } else if dr > dz {
                if rho > SDF_MIN_VAL {
                    let inv_rho = 1.0 / rho;
                    [x[0] * inv_rho, x[1] * inv_rho, 0.0]
                } else {
                    [1.0, 0.0, 0.0]
                }
            } else {
                [0.0, 0.0, if x[2] < 0.0 { -1.0 } else { 1.0 }]
            }
        }
        ColliderShape::Ellipsoid { radii } => {
            let a = [x[0] / radii[0], x[1] / radii[1], x[2] / radii[2]];
            let b = [a[0] / radii[0], a[1] / radii[1], a[2] / radii[2]];
            let k0 = norm3(a);
            let k1 = norm3(b);
            if k0 < SDF_MIN_VAL || k1 < SDF_MIN_VAL {
                return [0.0, 0.0, 0.0];
            }
            let inv_k0 = 1.0 / k0;
            let inv_k1 = 1.0 / k1;
            let df_dk0 = (2.0 * k0 - 1.0) * inv_k1;
            let df_dk1 = k0 * (k0 - 1.0) * inv_k1 * inv_k1;
            let r2 = [
                radii[0] * radii[0],
                radii[1] * radii[1],
                radii[2] * radii[2],
            ];
            let gk0 = [b[0] * inv_k0, b[1] * inv_k0, b[2] * inv_k0];
            let gk1 = [
                b[0] * inv_k1 / r2[0],
                b[1] * inv_k1 / r2[1],
                b[2] * inv_k1 / r2[2],
            ];
            [
                df_dk0 * gk0[0] - df_dk1 * gk1[0],
                df_dk0 * gk0[1] - df_dk1 * gk1[1],
                df_dk0 * gk0[2] - df_dk1 * gk1[2],
            ]
        }
        ColliderShape::Box { half_extents } => {
            let a = [
                x[0].abs() - half_extents[0],
                x[1].abs() - half_extents[1],
                x[2].abs() - half_extents[2],
            ];
            if a[0] < 0.0 && a[1] < 0.0 && a[2] < 0.0 {
                box_radial_field_3d(a, x, half_extents)
            } else {
                box_exterior_gradient(a, x)
            }
        }
    }
}

/// Evaluates the exact Euclidean signed distance for analytic primitives that
/// admit a closed form (`Plane`, `Sphere`, `Capsule`, `Cylinder`, and `Box`
/// including its interior); falls back to IQ distance for `Ellipsoid`.
#[must_use]
pub fn primitive_distance_exact_or_iq(shape: &ColliderShape, x: [f64; 3]) -> f64 {
    match *shape {
        ColliderShape::Box { half_extents } => box_distance_exact(x, half_extents),
        _ => primitive_distance(shape, x),
    }
}

/// Local tight AABB `(min, max)` of a bounded [`ColliderShape`], or `None` for
/// an unbounded `Plane`.
#[must_use]
pub fn primitive_local_aabb(shape: &ColliderShape) -> Option<([f64; 3], [f64; 3])> {
    let h = match *shape {
        ColliderShape::Plane => return None,
        ColliderShape::Sphere { radius } => [radius, radius, radius],
        ColliderShape::Capsule {
            radius,
            half_length,
        }
        | ColliderShape::Cylinder {
            radius,
            half_length,
        } => [radius, radius, radius_plus_hl(shape, radius, half_length)],
        ColliderShape::Ellipsoid { radii } => radii,
        ColliderShape::Box { half_extents } => half_extents,
    };
    Some(([-h[0], -h[1], -h[2]], h))
}

#[inline]
fn radius_plus_hl(shape: &ColliderShape, radius: f64, half_length: f64) -> f64 {
    match *shape {
        ColliderShape::Capsule { .. } => half_length + radius,
        _ => half_length,
    }
}

// ---------------------------------------------------------------------------
// Unified SDF geometry & posed wrapper
// ---------------------------------------------------------------------------

/// A borrowed SDF geometry chart: either an analytic [`ColliderShape`] or a
/// `C^0` [`OctreeSdf`].
#[derive(Clone, Copy, Debug)]
pub enum SdfGeometry<'a> {
    /// Analytic smooth primitive SDF.
    Primitive(ColliderShape),
    /// Discretized `C^0` angle-weighted-pseudonormal octree SDF.
    Octree(&'a OctreeSdf),
}

impl SdfGeometry<'_> {
    /// Returns `true` when this chart evaluates exact 1-Lipschitz Euclidean
    /// distance strictly outside the surface (`distance >= 0`).
    ///
    /// Exact for `Plane`, `Sphere`, `Capsule`, `Cylinder`, and exterior `Box`;
    /// `false` for approximate IQ `Ellipsoid` and trilinear `Octree`.
    #[must_use]
    pub const fn is_exact_exterior_distance(&self) -> bool {
        match self {
            Self::Primitive(
                ColliderShape::Plane
                | ColliderShape::Sphere { .. }
                | ColliderShape::Capsule { .. }
                | ColliderShape::Cylinder { .. }
                | ColliderShape::Box { .. },
            ) => true,
            Self::Primitive(ColliderShape::Ellipsoid { .. }) | Self::Octree(_) => false,
        }
    }

    /// Returns `true` when [`Self::distance_local`] is exact Euclidean signed
    /// distance everywhere (both interior and exterior).
    #[must_use]
    pub const fn is_exact_signed_distance(&self) -> bool {
        match self {
            Self::Primitive(
                ColliderShape::Plane
                | ColliderShape::Sphere { .. }
                | ColliderShape::Capsule { .. }
                | ColliderShape::Cylinder { .. },
            ) => true,
            Self::Primitive(ColliderShape::Box { .. } | ColliderShape::Ellipsoid { .. })
            | Self::Octree(_) => false,
        }
    }

    /// Smooth local-frame signed distance \[m\].
    #[inline]
    #[must_use]
    pub fn distance_local(&self, local_p: [f64; 3]) -> f64 {
        match self {
            Self::Primitive(shape) => primitive_distance(shape, local_p),
            Self::Octree(oct) => oct.distance(local_p),
        }
    }

    /// Local-frame signed distance using exact interior distance for `Box`,
    /// otherwise identical to [`Self::distance_local`].
    #[inline]
    #[must_use]
    pub fn distance_local_exact_box(&self, local_p: [f64; 3]) -> f64 {
        match self {
            Self::Primitive(shape) => primitive_distance_exact_or_iq(shape, local_p),
            Self::Octree(oct) => oct.distance(local_p),
        }
    }

    /// Smooth local-frame gradient.
    #[inline]
    #[must_use]
    pub fn gradient_local(&self, local_p: [f64; 3]) -> [f64; 3] {
        match self {
            Self::Primitive(shape) => primitive_gradient(shape, local_p),
            Self::Octree(oct) => oct.gradient(local_p),
        }
    }

    /// Local-frame gradient using exact face normal inside `Box`, otherwise
    /// identical to [`Self::gradient_local`].
    #[inline]
    #[must_use]
    pub fn gradient_local_exact_box(&self, local_p: [f64; 3]) -> [f64; 3] {
        match self {
            Self::Primitive(ColliderShape::Box { half_extents }) => {
                box_gradient_exact(local_p, *half_extents)
            }
            _ => self.gradient_local(local_p),
        }
    }

    /// Tight local-frame bounding box `(min, max)` \[m\], or `None` for an
    /// unbounded `Plane`.
    #[must_use]
    pub fn local_aabb(&self) -> Option<([f64; 3], [f64; 3])> {
        match self {
            Self::Primitive(shape) => primitive_local_aabb(shape),
            Self::Octree(oct) => Some(oct.mesh_aabb()),
        }
    }

    /// Center and bounding radius `(local_center, radius)` enclosing the shape,
    /// or `None` for an unbounded `Plane`.
    #[must_use]
    pub fn local_bounding_sphere(&self) -> Option<([f64; 3], f64)> {
        match self {
            Self::Primitive(ColliderShape::Plane) => None,
            Self::Primitive(ColliderShape::Sphere { radius }) => Some(([0.0; 3], *radius)),
            Self::Primitive(ColliderShape::Capsule {
                radius,
                half_length,
            }) => Some(([0.0; 3], *half_length + *radius)),
            Self::Primitive(ColliderShape::Cylinder {
                radius,
                half_length,
            }) => Some((
                [0.0; 3],
                (*radius * *radius + *half_length * *half_length).sqrt(),
            )),
            Self::Primitive(ColliderShape::Ellipsoid { radii }) => {
                Some(([0.0; 3], radii[0].max(radii[1]).max(radii[2])))
            }
            Self::Primitive(ColliderShape::Box { half_extents }) => {
                Some(([0.0; 3], norm3(*half_extents)))
            }
            Self::Octree(oct) => {
                let (lo, hi) = oct.mesh_aabb();
                let c = scale3(add3(lo, hi), 0.5);
                let h = scale3(sub3(hi, lo), 0.5);
                Some((c, norm3(h)))
            }
        }
    }

    /// Validate underlying primitive parameters (octrees are validated at build time).
    pub fn validate(&self) -> Result<(), PrimitiveError> {
        match self {
            Self::Primitive(shape) => shape.validate(),
            Self::Octree(_) => Ok(()),
        }
    }
}

/// A validated [`SdfGeometry`] placed at a validated rigid [`ColliderPose`].
#[derive(Clone, Copy, Debug)]
pub struct PosedSdf<'a> {
    geometry: SdfGeometry<'a>,
    pose: ColliderPose,
}

impl<'a> PosedSdf<'a> {
    /// Admit an SDF geometry at a rigid world pose.
    pub fn new(geometry: SdfGeometry<'a>, pose: ColliderPose) -> Result<Self, PrimitiveError> {
        geometry.validate()?;
        pose.validate()?;
        Ok(Self { geometry, pose })
    }

    /// Construct from an already-validated [`PosedPrimitive`].
    #[must_use]
    pub const fn from_primitive(prim: &PosedPrimitive) -> Self {
        Self {
            geometry: SdfGeometry::Primitive(*prim.shape()),
            pose: *prim.pose(),
        }
    }

    /// Construct from a prebuilt [`OctreeSdf`] and validated pose.
    pub fn from_octree(octree: &'a OctreeSdf, pose: ColliderPose) -> Result<Self, PrimitiveError> {
        pose.validate()?;
        Ok(Self {
            geometry: SdfGeometry::Octree(octree),
            pose,
        })
    }

    /// Underlying SDF geometry.
    #[must_use]
    pub const fn geometry(&self) -> &SdfGeometry<'a> {
        &self.geometry
    }

    /// Rigid world pose (`world = R * local + p`).
    #[must_use]
    pub const fn pose(&self) -> &ColliderPose {
        &self.pose
    }

    /// Smooth signed distance of a world point \[m\].
    #[inline]
    #[must_use]
    pub fn distance_world(&self, world_p: [f64; 3]) -> f64 {
        self.geometry
            .distance_local(self.pose.inverse_transform_point(world_p))
    }

    /// Smooth gradient at a world point, expressed in world coordinates.
    #[inline]
    #[must_use]
    pub fn gradient_world(&self, world_p: [f64; 3]) -> [f64; 3] {
        let local_g = self
            .geometry
            .gradient_local(self.pose.inverse_transform_point(world_p));
        self.pose.transform_vector(local_g)
    }

    /// Exact exterior world-frame AABB `(min, max)` \[m\], or `None` for an
    /// unbounded `Plane`.
    #[must_use]
    pub fn world_aabb(&self) -> Option<([f64; 3], [f64; 3])> {
        let (lo, hi) = self.geometry.local_aabb()?;
        let c_local = scale3(add3(lo, hi), 0.5);
        let h_local = scale3(sub3(hi, lo), 0.5);
        let c_world = self.pose.transform_point(c_local);
        let r = &self.pose.rotation;
        let h_world = [
            r[0][0].abs() * h_local[0] + r[0][1].abs() * h_local[1] + r[0][2].abs() * h_local[2],
            r[1][0].abs() * h_local[0] + r[1][1].abs() * h_local[1] + r[1][2].abs() * h_local[2],
            r[2][0].abs() * h_local[0] + r[2][1].abs() * h_local[1] + r[2][2].abs() * h_local[2],
        ];
        Some((sub3(c_world, h_world), add3(c_world, h_world)))
    }

    /// Tight AABB `(min, max)` of `self` expressed in `target_frame`'s local
    /// coordinates, or `None` if `self` is an unbounded `Plane`.
    #[must_use]
    pub fn aabb_in_frame(&self, target_frame: &ColliderPose) -> Option<([f64; 3], [f64; 3])> {
        let (lo, hi) = self.geometry.local_aabb()?;
        let rel = target_frame.inverse().compose(&self.pose);
        let c_local = scale3(add3(lo, hi), 0.5);
        let h_local = scale3(sub3(hi, lo), 0.5);
        let c_t = rel.transform_point(c_local);
        let r = &rel.rotation;
        let h_t = [
            r[0][0].abs() * h_local[0] + r[0][1].abs() * h_local[1] + r[0][2].abs() * h_local[2],
            r[1][0].abs() * h_local[0] + r[1][1].abs() * h_local[1] + r[1][2].abs() * h_local[2],
            r[2][0].abs() * h_local[0] + r[2][1].abs() * h_local[1] + r[2][2].abs() * h_local[2],
        ];
        Some((sub3(c_t, h_t), add3(c_t, h_t)))
    }
}

// ---------------------------------------------------------------------------
// Composite SDF operators (MuJoCo `mjtSdfType`)
// ---------------------------------------------------------------------------

/// Composite binary SDF operator matching MuJoCo 4.1.1 `mjtSdfType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompositeSdfOp {
    /// First SDF alone: `A(x)`.
    Single,
    /// CSG intersection: `max(A(x), B(y))`.
    Intersection,
    /// Signed difference / midsurface: `A(x) - B(y)`, gradient normalized
    /// `normalize(normalize(grad_A) - normalize(grad_B))` (unit normal from A toward B).
    Midsurface,
    /// MuJoCo collision objective: `A(x) + B(y) + |max(A(x), B(y))|`.
    Collision,
}

/// Pair of posed SDFs evaluated in the local frame of `first` using a
/// precomputed relative rigid transform `second_from_first = T_2^{-1} ∘ T_1`.
#[derive(Clone, Copy, Debug)]
pub struct CompositeSdf<'a> {
    first: PosedSdf<'a>,
    second: PosedSdf<'a>,
    second_from_first: ColliderPose,
}

impl<'a> CompositeSdf<'a> {
    /// Construct a composite pair evaluated in `first`'s local frame.
    #[must_use]
    pub fn new(first: PosedSdf<'a>, second: PosedSdf<'a>) -> Self {
        let second_from_first = second.pose.inverse().compose(&first.pose);
        Self {
            first,
            second,
            second_from_first,
        }
    }

    /// First posed SDF (defines the evaluation frame).
    #[must_use]
    pub const fn first(&self) -> &PosedSdf<'a> {
        &self.first
    }

    /// Second posed SDF.
    #[must_use]
    pub const fn second(&self) -> &PosedSdf<'a> {
        &self.second
    }

    /// Precomputed relative transform mapping points from `first`'s local frame
    /// into `second`'s local frame.
    #[must_use]
    pub const fn second_from_first(&self) -> &ColliderPose {
        &self.second_from_first
    }

    /// Evaluates `(A(x), B(y))` using smooth signed distances where `x` is in
    /// `first`'s local frame and `y = second_from_first(x)`.
    #[inline]
    #[must_use]
    pub fn pair_distances(&self, x_in_first: [f64; 3]) -> (f64, f64) {
        let y = self.second_from_first.transform_point(x_in_first);
        let a = self.first.geometry.distance_local(x_in_first);
        let b = self.second.geometry.distance_local(y);
        (a, b)
    }

    /// Evaluates `(A(x), B(y))` using exact interior distance for `Box` charts.
    #[inline]
    #[must_use]
    pub fn pair_distances_exact_box(&self, x_in_first: [f64; 3]) -> (f64, f64) {
        let y = self.second_from_first.transform_point(x_in_first);
        let a = self.first.geometry.distance_local_exact_box(x_in_first);
        let b = self.second.geometry.distance_local_exact_box(y);
        (a, b)
    }

    /// Evaluates the composite scalar field `op` at `x_in_first` \[m\].
    #[inline]
    #[must_use]
    pub fn distance(&self, op: CompositeSdfOp, x_in_first: [f64; 3]) -> f64 {
        match op {
            CompositeSdfOp::Single => self.first.geometry.distance_local(x_in_first),
            CompositeSdfOp::Intersection => {
                let (a, b) = self.pair_distances(x_in_first);
                a.max(b)
            }
            CompositeSdfOp::Midsurface => {
                let (a, b) = self.pair_distances(x_in_first);
                a - b
            }
            CompositeSdfOp::Collision => {
                let (a, b) = self.pair_distances(x_in_first);
                a + b + a.max(b).abs()
            }
        }
    }

    /// Evaluates the composite gradient of `op` at `x_in_first`, expressed in
    /// `first`'s local frame (matching MuJoCo `mjc_gradient`).
    ///
    /// Note: for [`CompositeSdfOp::Midsurface`], this returns the unit normal
    /// `normalize(normalize(grad_A) - normalize(R^T grad_B))` pointing from
    /// `first` toward `second`. Call [`Self::midsurface_raw_gradient`] for the
    /// unnormalized derivative `grad_A - R^T grad_B`.
    #[inline]
    #[must_use]
    pub fn gradient(&self, op: CompositeSdfOp, x_in_first: [f64; 3]) -> [f64; 3] {
        match op {
            CompositeSdfOp::Single => self.first.geometry.gradient_local(x_in_first),
            CompositeSdfOp::Intersection => {
                let y = self.second_from_first.transform_point(x_in_first);
                let a = self.first.geometry.distance_local(x_in_first);
                let b = self.second.geometry.distance_local(y);
                if a > b {
                    self.first.geometry.gradient_local(x_in_first)
                } else {
                    let g2 = self.second.geometry.gradient_local(y);
                    self.second_from_first.inverse_transform_vector(g2)
                }
            }
            CompositeSdfOp::Midsurface => {
                let y = self.second_from_first.transform_point(x_in_first);
                let (n1, _) = normalize_or_unit_x(self.first.geometry.gradient_local(x_in_first));
                let g2 = self
                    .second_from_first
                    .inverse_transform_vector(self.second.geometry.gradient_local(y));
                let (n2, _) = normalize_or_unit_x(g2);
                normalize_or_unit_x(sub3(n1, n2)).0
            }
            CompositeSdfOp::Collision => {
                let y = self.second_from_first.transform_point(x_in_first);
                let a = self.first.geometry.distance_local(x_in_first);
                let b = self.second.geometry.distance_local(y);
                let g1 = self.first.geometry.gradient_local(x_in_first);
                let g2 = self
                    .second_from_first
                    .inverse_transform_vector(self.second.geometry.gradient_local(y));
                let active = if a > b { g1 } else { g2 };
                let sign = if a.max(b) > 0.0 { 1.0 } else { -1.0 };
                [
                    g1[0] + g2[0] + sign * active[0],
                    g1[1] + g2[1] + sign * active[1],
                    g1[2] + g2[2] + sign * active[2],
                ]
            }
        }
    }

    /// Unnormalized analytical derivative `grad_A - R^T grad_B` of
    /// [`CompositeSdfOp::Midsurface`] (`A - B`) in `first`'s local frame.
    #[inline]
    #[must_use]
    pub fn midsurface_raw_gradient(&self, x_in_first: [f64; 3]) -> [f64; 3] {
        let y = self.second_from_first.transform_point(x_in_first);
        let g1 = self.first.geometry.gradient_local(x_in_first);
        let g2 = self
            .second_from_first
            .inverse_transform_vector(self.second.geometry.gradient_local(y));
        sub3(g1, g2)
    }

    /// Unit midsurface normal in world coordinates pointing from `first` toward
    /// `second`, computed with exact box face normals when inside a `Box`
    /// (for crisp contact normals on off-center box penetrations).
    #[inline]
    #[must_use]
    pub fn midsurface_normal_world_exact_box(&self, x_in_first: [f64; 3]) -> [f64; 3] {
        let y = self.second_from_first.transform_point(x_in_first);
        let (n1, _) = normalize_or_unit_x(self.first.geometry.gradient_local_exact_box(x_in_first));
        let g2 = self
            .second_from_first
            .inverse_transform_vector(self.second.geometry.gradient_local_exact_box(y));
        let (n2, _) = normalize_or_unit_x(g2);
        let diff = sub3(n1, n2);
        let (n_local, len) = normalize_or_unit_x(diff);
        let chosen = if len < SDF_MIN_VAL { n1 } else { n_local };
        self.first.pose.transform_vector(chosen)
    }
}
