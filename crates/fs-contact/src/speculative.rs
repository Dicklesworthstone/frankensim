//! Opt-in `Estimate`-authority rotating-link speculative rigid-body CCD
//! (bead `frankensim-mujoco-robotics-k6d9k.21`; MuJoCo 4.0/4.1
//! `engine_collision_continuous.c:2095-2615`).
//!
//! Coexists alongside — and **never** replaces — the interval Taylor-tube
//! `Verified` `certified_ccd` path. Every contact emitted here carries:
//! - [`ContactKind::Speculative`],
//! - [`ColorRank::Estimated`] (and [`SpeculativeContact::evidence_color`] →
//!   [`Color::Estimated`]),
//! - [`NumericalKind::Estimate`].
//!
//! # Pipeline
//! 1. **Swept bounding-sphere pre-filter ([`filter_swept_sphere`]):** triggers
//!    only for fast pairs where `sweep >= ratio * pair_min_size`, checking
//!    closest approach at `tau = clamp(-dot(diff, v_rel) / dot(v_rel, v_rel), 0, 1)`.
//! 2. **Directed conservative advancement ([`speculative_advance_pair_into`]):**
//!    up to 16 iterations (`step = (dist - target) / (dot(n, dx1 - dx2) + rot_sweep)`,
//!    `target = 0.02 * (dist0 - margin) + margin`) using warm-started shrunk-core
//!    [`fs_query::gjk_epa::gjk_distance`] with witness transport (plus exact
//!    support projection for `Plane`), and linear extrapolation fallback if the
//!    iteration cap expires.
//! 3. **MultiCCD patch & `t = 0` pullback:** emits up to 4 contacts padded by
//!    `2 * max(0, dist) + (1 - t) * closing_dist + ccd_tol`, pulled back to
//!    `t = 0` and blended by `s_i / sweep`, preserving the caller's full `condim`.
//! 4. **3-segment behind-wall ray-occlusion filter ([`is_ray_occluded`]):**
//!    checks `[x1_0, x1_t]`, `[x2_0, x2_t]`, and `[x1_t, x2_t]` shrunk by `1e-5`
//!    against candidate occluders via self-contained closed-form ray-convex
//!    intersections (zero cross-module overlap with concurrent `ray_batch`).
//!
//! `#![forbid(unsafe_code)]`, zero `.mul_add` / FMA, zero `HashMap`/`HashSet`/`RefCell`.

#![forbid(unsafe_code)]

use core::fmt;

use crate::broad_phase::filter::{BodyPairExclude, CanonicalPair, bitmask_allows};
use crate::broad_phase::spatial_step_sweep;
use fs_evidence::{Color, ColorRank, NumericalKind};
use fs_query::gjk_epa::{
    CcdConfig, CcdResult, CcdWarmStart, ConvexGeom, DEFAULT_CCD_ITERATIONS, GjkEpaError,
    GjkEpaScratch, PosedConvex, gjk_distance,
};
use fs_query::multiccd::{PatchWitness, multi_contact_patch, plane_convex_contacts};
use fs_query::primitives::{ColliderPose, ContactPoint, PrimitiveError, make_contact_frame};

/// Stable machine-readable estimator identifier stamped onto [`Color::Estimated`].
pub const SPECULATIVE_ESTIMATOR_ID: &str = "fs-contact::speculative_ccd";

/// Maximum number of speculative MultiCCD contacts emitted per pair.
pub const MAX_SPECULATIVE_CONTACTS: usize = 4;

/// Default cap on directed conservative advancement iterations (MuJoCo `16`).
pub const DEFAULT_ADVANCE_ITERATIONS: usize = 16;

/// Default target separation fraction (`0.02 * (dist0 - margin) + margin`).
pub const DEFAULT_TARGET_FRACTION: f64 = 0.02;

/// Default segment shrink ratio for behind-wall ray occlusion (MuJoCo `1e-5`).
pub const DEFAULT_RAY_SHRINK_EPS: f64 = 1.0e-5;

/// Default GJK/CCD tolerance \[m\] used inside speculative advancement.
pub const DEFAULT_SPECULATIVE_CCD_TOLERANCE: f64 = 1.0e-6;

/// Maximum penetration slop cap \[m\] returned by [`GeometryTolerances::from_min_half_extent`].
pub const MAX_GEOMETRY_SLOP_M: f64 = 1.0e-4;

/// Positive lower floor \[m\] on geometry-scaled slop for valid nonzero shapes.
pub const MIN_GEOMETRY_SLOP_M: f64 = 1.0e-12;

/// Maximum speculative contact capture distance cap \[m\].
pub const MAX_SPECULATIVE_DISTANCE_M: f64 = 5.0e-3;

/// Aspect ratio (`max_half_extent / inner_radius`) above which thin sheets /
/// dominoes trigger per-island velocity iteration elevation.
pub const SLENDER_ASPECT_THRESHOLD: f64 = 50.0;

/// Minimum velocity-solver sweep budget applied to slender-aspect islands.
pub const SLENDER_MIN_VELOCITY_ITERATIONS: usize = 20;

/// Geometry-scaled penetration slop and speculative contact distance derived
/// from a shape's thinnest half-extent so millimeter/watch parts never inherit
/// metre-scale tolerances.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeometryTolerances {
    /// Allowed position-correction slop `clamp(0.02 * h_min, 1e-12, 1e-4)` \[m\].
    pub slop_m: f64,
    /// Speculative contact activation distance `min(h_min, 5e-3)` \[m\].
    pub speculative_distance_m: f64,
}

impl GeometryTolerances {
    /// Derive geometry-scaled slop and speculative capture distance from the
    /// thinnest half-extent `thinnest_half_extent_m > 0` of a body or pair.
    ///
    /// # Errors
    /// [`SpeculativeError::InvalidConfig`] if `thinnest_half_extent_m` is
    /// non-finite or non-positive.
    pub fn from_min_half_extent(thinnest_half_extent_m: f64) -> Result<Self, SpeculativeError> {
        if !thinnest_half_extent_m.is_finite() || thinnest_half_extent_m <= 0.0 {
            return Err(SpeculativeError::InvalidConfig {
                reason: "thinnest_half_extent_m must be finite and strictly positive",
            });
        }
        let slop_m = (0.02 * thinnest_half_extent_m)
            .min(MAX_GEOMETRY_SLOP_M)
            .max(MIN_GEOMETRY_SLOP_M);
        let speculative_distance_m = thinnest_half_extent_m.min(MAX_SPECULATIVE_DISTANCE_M);
        Ok(Self {
            slop_m,
            speculative_distance_m,
        })
    }
}

/// Elevate per-island velocity solver sweeps to [`SLENDER_MIN_VELOCITY_ITERATIONS`]
/// (`20`) when a slender body has `inner_radius_m > 0` and
/// `max_half_extent_m > 50 * inner_radius_m` (and `base_iters < 20`), allowing
/// impulse chains across thin plates and domino stacks to converge without
/// penalizing bulky islands.
#[must_use]
pub fn slender_velocity_iterations_override(
    max_half_extent_m: f64,
    inner_radius_m: f64,
    base_iters: usize,
) -> usize {
    if max_half_extent_m.is_finite()
        && inner_radius_m.is_finite()
        && inner_radius_m > 0.0
        && max_half_extent_m > SLENDER_ASPECT_THRESHOLD * inner_radius_m
        && base_iters < SLENDER_MIN_VELOCITY_ITERATIONS
    {
        SLENDER_MIN_VELOCITY_ITERATIONS
    } else {
        base_iters
    }
}

/// Minimum admissible denominator matching MuJoCo `mjMINVAL`.
const MIN_VAL: f64 = 1.0e-15;

// ---------------------------------------------------------------------------
// Deterministic 3D vector & SO(3) helpers (zero `.mul_add`, zero `unsafe`).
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
fn add_scaled3(a: [f64; 3], b: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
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
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn is_finite3(a: [f64; 3]) -> bool {
    a[0].is_finite() && a[1].is_finite() && a[2].is_finite()
}

#[inline]
fn normalize3(a: [f64; 3]) -> Option<[f64; 3]> {
    let m = a[0].abs().max(a[1].abs()).max(a[2].abs());
    if !(m.is_finite() && m > 0.0) {
        return None;
    }
    let s = scale3(a, 1.0 / m);
    let ls = norm3(s);
    if m * ls < MIN_VAL {
        None
    } else {
        Some(scale3(s, 1.0 / ls))
    }
}

#[inline]
fn mul_mat3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

/// Advance a rigid `ColliderPose` by `step * (dx, dw)` in world coordinates
/// (MuJoCo `advanceGeomPose`, `engine_collision_continuous.c:2139-2155`).
#[must_use]
pub fn advance_pose(pose: &ColliderPose, dx: [f64; 3], dw: [f64; 3], step: f64) -> ColliderPose {
    let position = add_scaled3(pose.position, dx, step);
    let wnorm = norm3(dw);
    let angle = wnorm * step;
    if angle < MIN_VAL {
        return ColliderPose {
            position,
            rotation: pose.rotation,
        };
    }
    let inv = 1.0 / wnorm;
    let ux = dw[0] * inv;
    let uy = dw[1] * inv;
    let uz = dw[2] * inv;
    let (s, c) = (0.5 * angle).sin_cos();
    let (w, x, y, z) = (c, s * ux, s * uy, s * uz);
    let dmat = [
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
    ColliderPose {
        position,
        rotation: mul_mat3(&dmat, &pose.rotation),
    }
}

/// Map world witness point `x_t` from `pose_t` back to `pose_0`
/// (MuJoCo `pullbackGeomPoint`, `engine_collision_continuous.c:2279-2287`).
#[inline]
#[must_use]
pub fn pullback_point(x_t: [f64; 3], pose_t: &ColliderPose, pose_0: &ColliderPose) -> [f64; 3] {
    let local = pose_t.inverse_transform_point(x_t);
    pose_0.transform_point(local)
}

// ---------------------------------------------------------------------------
// Public data types & errors
// ---------------------------------------------------------------------------

/// Distinguishes ordinary endpoint contacts from speculative CCD predictions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContactKind {
    /// Standard discrete endpoint contact evaluated at `t = 0`.
    Discrete,
    /// Opt-in speculative continuous contact predicted over `t in (0, 1)`.
    Speculative,
}

/// How [`SpeculativeContact::distance`] is computed from the predicted impact.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum SpeculativeDistanceMode {
    /// Velocity-level speculative gap at `t = 0`: `dot(witness_2_t0 - witness_1_t0, normal)`
    /// (`>= 0`, directly consumable by PGS / Moreau-Jean `v_n + distance / dt >= 0`).
    #[default]
    GapAtStart,
    /// MuJoCo `contactDist` (`engine_collision_continuous.c:2213-2275`) virtual
    /// penetration `margin - delta` computed from spring-damper `solref`
    /// `(timeconst, dampratio)` so a soft constraint arrests `(1 - t) * closing_dist`.
    MuJoCoSolref {
        /// Integration step size `dt` \[s\] (`> 0`).
        timestep: f64,
        /// Constraint reference time constant \[s\] (`> 0`).
        timeconst: f64,
        /// Constraint reference damping ratio (`> 0`).
        dampratio: f64,
    },
}

/// Typed refusal returned by speculative CCD queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeculativeError {
    /// Underlying primitive or GJK/EPA validation error.
    Geometry(GjkEpaError),
    /// Invalid pose or primitive parameter.
    Primitive(PrimitiveError),
    /// Non-finite motion vector or invalid geom margin.
    InvalidGeom {
        /// Short machine-stable reason.
        reason: &'static str,
    },
    /// Invalid [`SpeculativeConfig`] field.
    InvalidConfig {
        /// Short machine-stable reason.
        reason: &'static str,
    },
    /// Both input geometries are unbounded planes.
    TwoUnboundedPlanes,
}

impl From<GjkEpaError> for SpeculativeError {
    fn from(value: GjkEpaError) -> Self {
        Self::Geometry(value)
    }
}

impl From<PrimitiveError> for SpeculativeError {
    fn from(value: PrimitiveError) -> Self {
        Self::Primitive(value)
    }
}

impl fmt::Display for SpeculativeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Geometry(e) => write!(f, "speculative CCD geometry error: {e}"),
            Self::Primitive(e) => write!(f, "speculative CCD primitive error: {e}"),
            Self::InvalidGeom { reason } => write!(f, "invalid speculative geom: {reason}"),
            Self::InvalidConfig { reason } => write!(f, "invalid speculative CCD config: {reason}"),
            Self::TwoUnboundedPlanes => {
                f.write_str("speculative CCD refused: two unbounded planes have no contact model")
            }
        }
    }
}

impl core::error::Error for SpeculativeError {}

/// A single posed convex geometry together with its full-step rigid motion
/// `(linear_step = v * dt, angular_step = omega * dt)` and collision filter tags.
#[derive(Clone, Copy, Debug)]
pub struct SpeculativeGeom<'a> {
    /// Stable geom identifier (used to skip self-hits in occlusion checks).
    pub geom_id: u32,
    /// Owning body identifier (for `<exclude>` checks).
    pub body_id: u32,
    /// Weld-group representative (`0` denotes static world).
    pub weld_id: u32,
    /// Parent weld-group representative (`0` if attached to world).
    pub parent_weld_id: u32,
    /// Collision type bitmask.
    pub contype: u32,
    /// Collision affinity bitmask.
    pub conaffinity: u32,
    /// Convex shape in local frame.
    pub geom: ConvexGeom<'a>,
    /// Rigid world pose at `t = 0`.
    pub pose: ColliderPose,
    /// Full-step world linear displacement of `pose.position` (`dx = v_geom * dt`) \[m\].
    pub linear_step: [f64; 3],
    /// Full-step world angular rotation vector (`dw = omega * dt`) \[rad\].
    pub angular_step: [f64; 3],
    /// Per-geom inclusion margin \[m\] (`>= 0`).
    pub margin: f64,
}

impl<'a> SpeculativeGeom<'a> {
    /// Construct a static world-welded geometry (`weld_id = 0`, zero step motion).
    #[must_use]
    pub const fn static_world(
        geom_id: u32,
        geom: ConvexGeom<'a>,
        pose: ColliderPose,
        contype: u32,
        conaffinity: u32,
    ) -> Self {
        Self {
            geom_id,
            body_id: 0,
            weld_id: 0,
            parent_weld_id: 0,
            contype,
            conaffinity,
            geom,
            pose,
            linear_step: [0.0; 3],
            angular_step: [0.0; 3],
            margin: 0.0,
        }
    }

    /// Construct a dynamic geometry directly from its per-step `(linear_step, angular_step)`.
    #[must_use]
    pub const fn dynamic(
        geom_id: u32,
        body_id: u32,
        geom: ConvexGeom<'a>,
        pose: ColliderPose,
        linear_step: [f64; 3],
        angular_step: [f64; 3],
    ) -> Self {
        Self {
            geom_id,
            body_id,
            weld_id: body_id,
            parent_weld_id: 0,
            contype: 1,
            conaffinity: 1,
            geom,
            pose,
            linear_step,
            angular_step,
            margin: 0.0,
        }
    }

    /// Construct a dynamic geometry by transporting rigid-body spatial velocity
    /// `(omega_world, linear_vel_at_pivot)` from `pivot_world` (e.g. joint/COM)
    /// to `pose.position` over timestep `dt` (MuJoCo `mjc_geomStepMotion`, `L2121-2128`).
    #[must_use]
    pub fn from_spatial_velocity(
        geom_id: u32,
        body_id: u32,
        geom: ConvexGeom<'a>,
        pose: ColliderPose,
        pivot_world: [f64; 3],
        linear_vel_at_pivot: [f64; 3],
        omega_world: [f64; 3],
        dt: f64,
    ) -> Self {
        let arm = sub3(pose.position, pivot_world);
        let v_geom = add3(linear_vel_at_pivot, cross3(omega_world, arm));
        Self::dynamic(
            geom_id,
            body_id,
            geom,
            pose,
            scale3(v_geom, dt),
            scale3(omega_world, dt),
        )
    }

    /// Validate geometry parameters, pose orthonormality, step vectors, and margin.
    pub fn validate(&self) -> Result<(), SpeculativeError> {
        self.geom.validate()?;
        self.pose.validate()?;
        if !is_finite3(self.linear_step) {
            return Err(SpeculativeError::InvalidGeom {
                reason: "linear_step must be finite",
            });
        }
        if !is_finite3(self.angular_step) {
            return Err(SpeculativeError::InvalidGeom {
                reason: "angular_step must be finite",
            });
        }
        if !(self.margin.is_finite() && self.margin >= 0.0) {
            return Err(SpeculativeError::InvalidGeom {
                reason: "margin must be finite and nonnegative",
            });
        }
        Ok(())
    }

    /// Tight bounding sphere radius about `self.pose.position` \[m\], or `None` for `Plane`.
    #[must_use]
    pub fn bounding_radius(&self) -> Option<f64> {
        match self.geom {
            ConvexGeom::Plane => None,
            ConvexGeom::Sphere { radius } => Some(radius),
            ConvexGeom::Capsule {
                radius,
                half_length,
            } => Some(radius + half_length),
            ConvexGeom::Ellipsoid { radii } => Some(radii[0].max(radii[1]).max(radii[2])),
            ConvexGeom::Cylinder {
                radius,
                half_length,
            } => Some((radius * radius + half_length * half_length).sqrt()),
            ConvexGeom::Box { half_extents } => Some(norm3(half_extents)),
            ConvexGeom::Hull(h) => {
                let mut max_r2 = 0.0_f64;
                for &v in h.vertices() {
                    let r2 = dot3(v, v);
                    if r2 > max_r2 {
                        max_r2 = r2;
                    }
                }
                Some(max_r2.sqrt())
            }
            ConvexGeom::HFieldPrism { vertices } => {
                let mut max_r2 = 0.0_f64;
                for &v in &vertices {
                    let r2 = dot3(v, v);
                    if r2 > max_r2 {
                        max_r2 = r2;
                    }
                }
                Some(max_r2.sqrt())
            }
        }
    }

    /// Characteristic minimum half-thickness \[m\] used by `filter_swept_sphere`,
    /// or `None` for an unbounded `Plane`.
    #[must_use]
    pub fn min_size(&self) -> Option<f64> {
        match self.geom {
            ConvexGeom::Plane => None,
            ConvexGeom::Sphere { radius } => Some(radius),
            ConvexGeom::Capsule { radius, .. } => Some(radius),
            ConvexGeom::Ellipsoid { radii } => Some(radii[0].min(radii[1]).min(radii[2])),
            ConvexGeom::Cylinder {
                radius,
                half_length,
            } => Some(radius.min(half_length)),
            ConvexGeom::Box { half_extents } => {
                Some(half_extents[0].min(half_extents[1]).min(half_extents[2]))
            }
            ConvexGeom::Hull(h) => local_aabb_min_half(h.vertices()),
            ConvexGeom::HFieldPrism { vertices } => local_aabb_min_half(&vertices),
        }
    }

    /// Compute `(dx, dw_effective, sweep)` matching MuJoCo `mjc_geomStepMotion` (`L2095-2135`).
    ///
    /// Static world geometries (`weld_id == 0`) and unbounded planes return zero sweep;
    /// centered spheres suppress `dw_effective` (`[0, 0, 0]`).
    #[must_use]
    pub fn step_motion(&self) -> ([f64; 3], [f64; 3], f64) {
        if self.weld_id == 0 || matches!(self.geom, ConvexGeom::Plane) {
            return ([0.0; 3], [0.0; 3], 0.0);
        }
        let is_sphere = matches!(self.geom, ConvexGeom::Sphere { .. });
        let dw_eff = if is_sphere {
            [0.0; 3]
        } else {
            self.angular_step
        };
        let r_bound = self.bounding_radius().unwrap_or(0.0);
        let sweep = spatial_step_sweep(self.linear_step, dw_eff, r_bound, is_sphere);
        (self.linear_step, dw_eff, sweep)
    }

    /// World-frame conservative AABB enclosing this geom at `self.pose` (or `None` for `Plane`).
    #[must_use]
    pub fn world_aabb(&self) -> Option<fs_geom::Aabb> {
        let (lo_l, hi_l) = local_aabb_of_convex(&self.geom)?;
        let c_l = scale3(add3(lo_l, hi_l), 0.5);
        let h_l = scale3(sub3(hi_l, lo_l), 0.5);
        let c_w = self.pose.transform_point(c_l);
        let r = &self.pose.rotation;
        let h_w = [
            r[0][0].abs() * h_l[0] + r[0][1].abs() * h_l[1] + r[0][2].abs() * h_l[2],
            r[1][0].abs() * h_l[0] + r[1][1].abs() * h_l[1] + r[1][2].abs() * h_l[2],
            r[2][0].abs() * h_l[0] + r[2][1].abs() * h_l[1] + r[2][2].abs() * h_l[2],
        ];
        Some(fs_geom::Aabb {
            min: fs_geom::Point3::new(c_w[0] - h_w[0], c_w[1] - h_w[1], c_w[2] - h_w[2]),
            max: fs_geom::Point3::new(c_w[0] + h_w[0], c_w[1] + h_w[1], c_w[2] + h_w[2]),
        })
    }
}

fn local_aabb_min_half(verts: &[[f64; 3]]) -> Option<f64> {
    if verts.is_empty() {
        return None;
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &v in verts {
        for k in 0..3 {
            lo[k] = lo[k].min(v[k]);
            hi[k] = hi[k].max(v[k]);
        }
    }
    let hx = 0.5 * (hi[0] - lo[0]);
    let hy = 0.5 * (hi[1] - lo[1]);
    let hz = 0.5 * (hi[2] - lo[2]);
    Some(hx.min(hy).min(hz))
}

fn local_aabb_of_convex(geom: &ConvexGeom<'_>) -> Option<([f64; 3], [f64; 3])> {
    match *geom {
        ConvexGeom::Plane => None,
        ConvexGeom::Sphere { radius } => Some(([-radius; 3], [radius; 3])),
        ConvexGeom::Capsule {
            radius,
            half_length,
        } => {
            let hz = radius + half_length;
            Some(([-radius, -radius, -hz], [radius, radius, hz]))
        }
        ConvexGeom::Ellipsoid { radii } => Some(([-radii[0], -radii[1], -radii[2]], radii)),
        ConvexGeom::Cylinder {
            radius,
            half_length,
        } => Some((
            [-radius, -radius, -half_length],
            [radius, radius, half_length],
        )),
        ConvexGeom::Box { half_extents } => Some((
            [-half_extents[0], -half_extents[1], -half_extents[2]],
            half_extents,
        )),
        ConvexGeom::Hull(h) => {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for &v in h.vertices() {
                for k in 0..3 {
                    lo[k] = lo[k].min(v[k]);
                    hi[k] = hi[k].max(v[k]);
                }
            }
            Some((lo, hi))
        }
        ConvexGeom::HFieldPrism { vertices } => {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for &v in &vertices {
                for k in 0..3 {
                    lo[k] = lo[k].min(v[k]);
                    hi[k] = hi[k].max(v[k]);
                }
            }
            Some((lo, hi))
        }
    }
}

/// Configuration for opt-in speculative rigid-body CCD.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeculativeConfig {
    /// Pair detection margin \[m\] (`>= 0`, added on top of exact surface contact).
    pub margin: f64,
    /// Maximum directed conservative advancement iterations (default `16`).
    pub max_advance_iterations: usize,
    /// Target separation fraction in `(0, 1)` (default `0.02`).
    pub target_fraction: f64,
    /// GJK convergence tolerance \[m\] (`> 0`, default `1e-6`).
    pub ccd_tolerance: f64,
    /// Maximum inner GJK iterations per evaluation (default `128`).
    pub gjk_max_iterations: usize,
    /// Enable the swept bounding-sphere fast-pair pre-filter (`sweep >= ratio * pair_min_size`).
    pub use_sphere_prefilter: bool,
    /// Multiplier on `pair_min_size` for the fast-pair trigger (default `1.0`).
    pub speed_threshold_ratio: f64,
    /// Enable MultiCCD up-to-4-contact patch clipping at the predicted impact pose.
    pub enable_multiccd: bool,
    /// Contact friction dimension preserved on emitted speculative contacts (`1`, `3`, `4`, or `6`;
    /// default `3` — never silently downgraded to `1`).
    pub condim: u8,
    /// Segment shrink factor for behind-wall ray occlusion (default `1e-5`, in `[0, 0.25)`).
    pub ray_shrink_eps: f64,
    /// Respect parent-child weld skip during behind-wall occlusion ray checks.
    pub filter_parent: bool,
    /// Formula used for [`SpeculativeContact::distance`].
    pub distance_mode: SpeculativeDistanceMode,
    /// Optional world-space preferred `tangent1` direction.
    pub tangent_hint_world: Option<[f64; 3]>,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            margin: 0.0,
            max_advance_iterations: DEFAULT_ADVANCE_ITERATIONS,
            target_fraction: DEFAULT_TARGET_FRACTION,
            ccd_tolerance: DEFAULT_SPECULATIVE_CCD_TOLERANCE,
            gjk_max_iterations: DEFAULT_CCD_ITERATIONS,
            use_sphere_prefilter: true,
            speed_threshold_ratio: 1.0,
            enable_multiccd: true,
            condim: 3,
            ray_shrink_eps: DEFAULT_RAY_SHRINK_EPS,
            filter_parent: true,
            distance_mode: SpeculativeDistanceMode::GapAtStart,
            tangent_hint_world: None,
        }
    }
}

impl SpeculativeConfig {
    /// Validate all configuration parameters.
    pub fn validate(&self) -> Result<(), SpeculativeError> {
        if !(self.margin.is_finite() && self.margin >= 0.0) {
            return Err(SpeculativeError::InvalidConfig {
                reason: "margin must be finite and nonnegative",
            });
        }
        if self.max_advance_iterations == 0 {
            return Err(SpeculativeError::InvalidConfig {
                reason: "max_advance_iterations must be >= 1",
            });
        }
        if !(self.target_fraction.is_finite()
            && self.target_fraction > 0.0
            && self.target_fraction < 1.0)
        {
            return Err(SpeculativeError::InvalidConfig {
                reason: "target_fraction must lie strictly in (0, 1)",
            });
        }
        if !(self.ccd_tolerance.is_finite() && self.ccd_tolerance > 0.0) {
            return Err(SpeculativeError::InvalidConfig {
                reason: "ccd_tolerance must be finite and > 0",
            });
        }
        if self.gjk_max_iterations == 0
            || self.gjk_max_iterations > fs_query::gjk_epa::MAX_EPA_ITERATIONS
        {
            return Err(SpeculativeError::InvalidConfig {
                reason: "gjk_max_iterations must be in 1..=MAX_EPA_ITERATIONS",
            });
        }
        if !(self.speed_threshold_ratio.is_finite() && self.speed_threshold_ratio >= 0.0) {
            return Err(SpeculativeError::InvalidConfig {
                reason: "speed_threshold_ratio must be finite and >= 0",
            });
        }
        if !matches!(self.condim, 1 | 3 | 4 | 6) {
            return Err(SpeculativeError::InvalidConfig {
                reason: "condim must be one of {1, 3, 4, 6}",
            });
        }
        if !(self.ray_shrink_eps.is_finite()
            && self.ray_shrink_eps >= 0.0
            && self.ray_shrink_eps < 0.25)
        {
            return Err(SpeculativeError::InvalidConfig {
                reason: "ray_shrink_eps must be in [0, 0.25)",
            });
        }
        if let SpeculativeDistanceMode::MuJoCoSolref {
            timestep,
            timeconst,
            dampratio,
        } = self.distance_mode
            && (!(timestep.is_finite() && timestep > 0.0)
                || !(timeconst.is_finite() && timeconst > 0.0)
                || !(dampratio.is_finite() && dampratio > 0.0))
        {
            return Err(SpeculativeError::InvalidConfig {
                reason: "MuJoCoSolref timestep, timeconst, and dampratio must be finite and > 0",
            });
        }
        if let Some(hint) = self.tangent_hint_world
            && !is_finite3(hint)
        {
            return Err(SpeculativeError::InvalidConfig {
                reason: "tangent_hint_world must be finite",
            });
        }
        Ok(())
    }
}

/// One speculative CCD contact pulled back to `t = 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeculativeContact {
    /// World contact position at `t = 0`, blended `w1 * x1_0 + w2 * x2_0` (`w_i = s_i / sweep`) \[m\].
    pub position: [f64; 3],
    /// Witness point on geom 1 pulled back to `t = 0` \[m\].
    pub witness_1_t0: [f64; 3],
    /// Witness point on geom 2 pulled back to `t = 0` \[m\].
    pub witness_2_t0: [f64; 3],
    /// Unit contact normal pointing from geom 1 toward geom 2 at predicted impact time.
    pub normal: [f64; 3],
    /// First unit tangent.
    pub tangent1: [f64; 3],
    /// Second unit tangent (`normal x tangent1`).
    pub tangent2: [f64; 3],
    /// Active contact distance per [`SpeculativeDistanceMode`] \[m\].
    pub distance: f64,
    /// True normal separation between pulled-back witnesses at `t = 0` \[m\].
    pub gap_at_t0: f64,
    /// Remaining surface separation at the advanced pose `t = toi_fraction` \[m\].
    pub dist_at_toi: f64,
    /// Predicted normalized time of impact `t in [0, 1)`.
    pub toi_fraction: f64,
    /// Normal closing displacement over the full step \[m\].
    pub closing_distance: f64,
    /// Preserved full contact friction dimension (`1`, `3`, `4`, or `6`).
    pub condim: u8,
    /// Inclusion margin \[m\].
    pub includemargin: f64,
    /// Contact kind tag (always [`ContactKind::Speculative`]).
    pub kind: ContactKind,
    /// Three-color epistemic rank (always [`ColorRank::Estimated`]).
    pub color_rank: ColorRank,
    /// Numerical certificate kind (always [`NumericalKind::Estimate`]).
    pub authority: NumericalKind,
}

impl SpeculativeContact {
    /// Construct the full `fs_evidence::Color::Estimated` tag for ledger reporting.
    #[must_use]
    pub fn evidence_color(&self) -> Color {
        Color::Estimated {
            estimator: SPECULATIVE_ESTIMATOR_ID.to_owned(),
            dispersion: f64::INFINITY,
        }
    }

    /// Convert to the shared [`ContactPoint`] record.
    #[must_use]
    pub const fn to_contact_point(&self) -> ContactPoint {
        ContactPoint {
            position: self.position,
            normal: self.normal,
            tangent1: self.tangent1,
            tangent2: self.tangent2,
            distance: self.distance,
        }
    }
}

/// Outcome of the swept bounding-sphere pre-filter (`mj_filterSphere`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilterOutcome {
    /// Pair is fast enough and swept spheres come within margin over `t in [0, 1]`.
    Triggered,
    /// Total sweep was below `speed_threshold_ratio * pair_min_size` (slow pair).
    BelowSpeedThreshold,
    /// Swept bounding spheres stay strictly separated or are receding over `t in [0, 1]`.
    SeparatedOrReceding,
}

/// Diagnostic details returned by [`filter_swept_sphere`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SweptSphereFilterResult {
    /// Filter outcome classification.
    pub outcome: FilterOutcome,
    /// Closest-approach parameter `tau in [0, 1]`.
    pub tau: f64,
    /// Minimum swept bounding-sphere gap at `tau` (accounting for rotational sweep) \[m\].
    pub closest_sphere_gap: f64,
    /// Combined linear + rotational step sweep `s1 + s2` \[m\].
    pub sweep: f64,
    /// Characteristic minimum dimension `min(min_size_1, min_size_2)` \[m\].
    pub pair_min_size: f64,
}

impl SweptSphereFilterResult {
    /// Returns `true` when speculative conservative advancement should run.
    #[inline]
    #[must_use]
    pub const fn should_advance(&self) -> bool {
        matches!(self.outcome, FilterOutcome::Triggered)
    }
}

/// Reason a [`speculative_advance_pair_into`] call emitted contacts or exited early.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdvanceOutcome {
    /// At least one unoccluded speculative contact was emitted.
    Emitted,
    /// Skipped because total sweep was zero or below the pre-filter threshold.
    SkippedSlowOrStatic,
    /// Skipped by swept bounding-sphere pre-filter (separated or receding).
    SkippedSpherePrefilter,
    /// Already within `margin` at `t = 0` (handled by discrete narrowphase).
    AlreadyInContact,
    /// Too far apart at `t = 0` or during advancement to reach `margin` in `t in [0, 1)`.
    TooFarApart,
    /// Receding or non-closing relative motion (`dir_sweep <= 0` or `closing_dist <= 0`).
    Receding,
    /// Predicted time of impact reached/exceeded `t = 1.0`.
    AfterStepEnd,
    /// Exhausted `max_advance_iterations` and linear extrapolation did not reach `margin`.
    ExtrapolationMissed,
    /// All candidate contacts were discarded by the 3-segment behind-wall ray-occlusion filter.
    AllOccluded,
}

/// Provenance and diagnostic receipt for one speculative pair query.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeculativeReceipt {
    /// Terminal outcome classification.
    pub outcome: AdvanceOutcome,
    /// Number of unoccluded contacts written to `out`.
    pub emitted_contacts: usize,
    /// Number of candidate contacts dropped by [`is_ray_occluded`].
    pub occluded_contacts: usize,
    /// Number of directed conservative advancement iterations performed.
    pub advance_iterations: usize,
    /// Whether the linear extrapolation fallback ran after exhausting `max_advance_iterations`.
    pub used_linear_extrapolation: bool,
    /// Initial surface distance `dist0` at `t = 0` (`f64::INFINITY` if skipped before GJK) \[m\].
    pub initial_distance: f64,
    /// Predicted normalized time of impact `t` (when reached).
    pub toi_fraction: f64,
    /// Combined pair sweep `s1 + s2` \[m\].
    pub sweep: f64,
    /// Epistemic color rank (always [`ColorRank::Estimated`]).
    pub color_rank: ColorRank,
    /// Numerical authority (always [`NumericalKind::Estimate`]).
    pub authority: NumericalKind,
}

/// Reusable caller-owned scratch workspace for zero heap allocation on warm
/// [`speculative_advance_pair_into`] calls.
#[derive(Clone, Debug)]
pub struct SpeculativeScratch {
    gjk: GjkEpaScratch,
    patch: [PatchWitness; MAX_SPECULATIVE_CONTACTS],
}

impl Default for SpeculativeScratch {
    fn default() -> Self {
        Self::new(DEFAULT_CCD_ITERATIONS)
    }
}

impl SpeculativeScratch {
    /// Allocate scratch sized for `gjk_max_iterations` and MultiCCD clipping.
    #[must_use]
    pub fn new(gjk_max_iterations: usize) -> Self {
        Self {
            gjk: GjkEpaScratch::new(gjk_max_iterations),
            patch: [PatchWitness::default(); MAX_SPECULATIVE_CONTACTS],
        }
    }

    /// Allocation fingerprint `(ptr_addr, capacity)` of every underlying `Vec`
    /// for safe zero-`unsafe` warm reallocation checks.
    #[must_use]
    pub fn allocation_fingerprint(&self) -> [(usize, usize); 11] {
        self.gjk.allocation_fingerprint()
    }
}

// ---------------------------------------------------------------------------
// 1. Swept bounding-sphere pre-filter (`mj_filterSphere`)
// ---------------------------------------------------------------------------

/// Fast swept bounding-sphere pre-filter (`mj_filterSphere`).
///
/// Triggers only when:
/// 1. Combined sweep `s1 + s2 >= speed_threshold_ratio * pair_min_size`, and
/// 2. At closest approach `tau = clamp(-dot(diff, v_rel) / dot(v_rel, v_rel), 0, 1)`,
///    the bounding spheres inflated by rotational sweep come within `pair_margin`.
pub fn filter_swept_sphere(
    g1: &SpeculativeGeom<'_>,
    g2: &SpeculativeGeom<'_>,
    pair_margin: f64,
    speed_threshold_ratio: f64,
) -> Result<SweptSphereFilterResult, SpeculativeError> {
    g1.validate()?;
    g2.validate()?;
    if !(pair_margin.is_finite() && pair_margin >= 0.0) {
        return Err(SpeculativeError::InvalidConfig {
            reason: "pair_margin must be finite and nonnegative",
        });
    }
    if !(speed_threshold_ratio.is_finite() && speed_threshold_ratio >= 0.0) {
        return Err(SpeculativeError::InvalidConfig {
            reason: "speed_threshold_ratio must be finite and nonnegative",
        });
    }
    let is_p1 = matches!(g1.geom, ConvexGeom::Plane);
    let is_p2 = matches!(g2.geom, ConvexGeom::Plane);
    if is_p1 && is_p2 {
        return Err(SpeculativeError::TwoUnboundedPlanes);
    }

    let (dx1, _, s1) = g1.step_motion();
    let (dx2, _, s2) = g2.step_motion();
    let sweep = s1 + s2;
    let rot_sweep = (s1 - norm3(dx1)).max(0.0) + (s2 - norm3(dx2)).max(0.0);

    let pair_min_size = match (g1.min_size(), g2.min_size()) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => return Err(SpeculativeError::TwoUnboundedPlanes),
    };

    if sweep < MIN_VAL || sweep < speed_threshold_ratio * pair_min_size {
        return Ok(SweptSphereFilterResult {
            outcome: FilterOutcome::BelowSpeedThreshold,
            tau: 0.0,
            closest_sphere_gap: f64::INFINITY,
            sweep,
            pair_min_size,
        });
    }

    // Plane vs bounded geom: linear normal approach over t in [0, 1].
    if is_p1 || is_p2 {
        let (plane, other, dx_other) = if is_p1 { (g1, g2, dx2) } else { (g2, g1, dx1) };
        let n = plane.pose.axis(2);
        let r = other.bounding_radius().unwrap_or(0.0);
        let d0 = dot3(sub3(other.pose.position, plane.pose.position), n);
        let vn = dot3(dx_other, n);
        let d1 = d0 + vn;
        // Receding strictly outside the plane with no rotational reach.
        if vn >= 0.0 && d0 - (r + rot_sweep) > pair_margin {
            return Ok(SweptSphereFilterResult {
                outcome: FilterOutcome::SeparatedOrReceding,
                tau: 0.0,
                closest_sphere_gap: d0 - (r + rot_sweep),
                sweep,
                pair_min_size,
            });
        }
        let (tau, min_d) = if d1 < d0 { (1.0, d1) } else { (0.0, d0) };
        let gap = min_d - (r + rot_sweep);
        let outcome = if gap <= pair_margin {
            FilterOutcome::Triggered
        } else {
            FilterOutcome::SeparatedOrReceding
        };
        return Ok(SweptSphereFilterResult {
            outcome,
            tau,
            closest_sphere_gap: gap,
            sweep,
            pair_min_size,
        });
    }

    // Bounded vs bounded: closest approach along relative translation segment.
    let r1 = g1.bounding_radius().unwrap_or(0.0);
    let r2 = g2.bounding_radius().unwrap_or(0.0);
    let diff = sub3(g2.pose.position, g1.pose.position);
    let v_rel = sub3(dx2, dx1);
    let v_rel2 = dot3(v_rel, v_rel);
    let tau = if v_rel2 > MIN_VAL * MIN_VAL {
        (-dot3(diff, v_rel) / v_rel2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let closest_vec = add_scaled3(diff, v_rel, tau);
    let closest_gap = norm3(closest_vec) - (r1 + r2 + rot_sweep);

    // Pure-translation receding pair separated at t = 0: never activates.
    let pure_receding =
        rot_sweep <= MIN_VAL && dot3(diff, v_rel) >= 0.0 && (norm3(diff) - (r1 + r2)) > pair_margin;
    let outcome = if !pure_receding && closest_gap <= pair_margin {
        FilterOutcome::Triggered
    } else {
        FilterOutcome::SeparatedOrReceding
    };

    Ok(SweptSphereFilterResult {
        outcome,
        tau,
        closest_sphere_gap: closest_gap,
        sweep,
        pair_min_size,
    })
}

// ---------------------------------------------------------------------------
// 2. Self-contained 3-segment behind-wall ray occlusion (`isRayOccluded`)
// ---------------------------------------------------------------------------

/// Self-contained closed-form segment `[origin, origin + dir]` (`t in [0, 1]`)
/// intersection against any [`ConvexGeom`] variant (zero `.mul_add`, zero alloc).
#[must_use]
pub fn ray_segment_hits_convex(
    geom: &ConvexGeom<'_>,
    pose: &ColliderPose,
    origin_world: [f64; 3],
    dir_world: [f64; 3],
    raw_a_world: [f64; 3],
    raw_ab_world: [f64; 3],
    plane_eps: f64,
) -> bool {
    if matches!(geom, ConvexGeom::Plane) {
        let n = pose.axis(2);
        let da = dot3(sub3(raw_a_world, pose.position), n);
        let db = da + dot3(raw_ab_world, n);
        return da * db <= 0.0 && (da.abs() > plane_eps || db.abs() > plane_eps);
    }

    let o = pose.inverse_transform_point(origin_world);
    let d = pose.inverse_transform_vector(dir_world);

    match *geom {
        ConvexGeom::Plane => unreachable!(),
        ConvexGeom::Sphere { radius } => segment_hits_sphere(o, d, radius),
        ConvexGeom::Ellipsoid { radii } => {
            let so = [o[0] / radii[0], o[1] / radii[1], o[2] / radii[2]];
            let sd = [d[0] / radii[0], d[1] / radii[1], d[2] / radii[2]];
            segment_hits_sphere(so, sd, 1.0)
        }
        ConvexGeom::Box { half_extents } => segment_hits_aabb(o, d, half_extents),
        ConvexGeom::Cylinder {
            radius,
            half_length,
        } => segment_hits_cylinder(o, d, radius, half_length),
        ConvexGeom::Capsule {
            radius,
            half_length,
        } => {
            segment_hits_cylinder(o, d, radius, half_length)
                || segment_hits_sphere([o[0], o[1], o[2] - half_length], d, radius)
                || segment_hits_sphere([o[0], o[1], o[2] + half_length], d, radius)
        }
        ConvexGeom::Hull(hull) => {
            let mut t_lo = 0.0_f64;
            let mut t_hi = 1.0_f64;
            for poly in hull.polygons() {
                if !clip_halfspace(o, d, poly.normal, poly.offset, &mut t_lo, &mut t_hi) {
                    return false;
                }
            }
            t_lo <= t_hi
        }
        ConvexGeom::HFieldPrism { vertices } => segment_hits_prism(o, d, &vertices),
    }
}

#[inline]
fn segment_hits_sphere(o: [f64; 3], d: [f64; 3], radius: f64) -> bool {
    let r2 = radius * radius;
    let c = dot3(o, o) - r2;
    if c <= 0.0 {
        return true; // origin already inside sphere
    }
    let a = dot3(d, d);
    if a <= MIN_VAL * MIN_VAL {
        return false;
    }
    let b = dot3(o, d);
    if b > 0.0 {
        return false;
    }
    let disc = b * b - a * c;
    if disc < 0.0 {
        return false;
    }
    let t = (-b - disc.sqrt()) / a;
    (0.0..=1.0).contains(&t)
}

#[inline]
fn segment_hits_aabb(o: [f64; 3], d: [f64; 3], h: [f64; 3]) -> bool {
    let mut t_lo = 0.0_f64;
    let mut t_hi = 1.0_f64;
    for k in 0..3 {
        if d[k].abs() < MIN_VAL {
            if o[k] < -h[k] || o[k] > h[k] {
                return false;
            }
        } else {
            let inv = 1.0 / d[k];
            let mut t0 = (-h[k] - o[k]) * inv;
            let mut t1 = (h[k] - o[k]) * inv;
            if t0 > t1 {
                core::mem::swap(&mut t0, &mut t1);
            }
            t_lo = t_lo.max(t0);
            t_hi = t_hi.min(t1);
            if t_lo > t_hi {
                return false;
            }
        }
    }
    true
}

#[inline]
fn segment_hits_cylinder(o: [f64; 3], d: [f64; 3], radius: f64, half_length: f64) -> bool {
    let mut t_lo = 0.0_f64;
    let mut t_hi = 1.0_f64;

    // Clip against z in [-half_length, +half_length].
    if d[2].abs() < MIN_VAL {
        if o[2] < -half_length || o[2] > half_length {
            return false;
        }
    } else {
        let inv = 1.0 / d[2];
        let mut tz0 = (-half_length - o[2]) * inv;
        let mut tz1 = (half_length - o[2]) * inv;
        if tz0 > tz1 {
            core::mem::swap(&mut tz0, &mut tz1);
        }
        t_lo = t_lo.max(tz0);
        t_hi = t_hi.min(tz1);
        if t_lo > t_hi {
            return false;
        }
    }

    // Clip against infinite cylinder x^2 + y^2 <= radius^2.
    let a = d[0] * d[0] + d[1] * d[1];
    let c = o[0] * o[0] + o[1] * o[1] - radius * radius;
    if a <= MIN_VAL * MIN_VAL {
        return c <= 0.0;
    }
    let b = o[0] * d[0] + o[1] * d[1];
    let disc = b * b - a * c;
    if disc < 0.0 {
        return false;
    }
    let sq = disc.sqrt();
    let tr0 = (-b - sq) / a;
    let tr1 = (-b + sq) / a;
    t_lo = t_lo.max(tr0);
    t_hi = t_hi.min(tr1);
    t_lo <= t_hi
}

#[inline]
fn clip_halfspace(
    o: [f64; 3],
    d: [f64; 3],
    normal: [f64; 3],
    offset: f64,
    t_lo: &mut f64,
    t_hi: &mut f64,
) -> bool {
    let num = offset - dot3(normal, o);
    let den = dot3(normal, d);
    if den.abs() < MIN_VAL {
        num >= 0.0
    } else {
        let t = num / den;
        if den > 0.0 {
            *t_hi = (*t_hi).min(t);
        } else {
            *t_lo = (*t_lo).max(t);
        }
        *t_lo <= *t_hi
    }
}

fn segment_hits_prism(o: [f64; 3], d: [f64; 3], v: &[[f64; 3]; 6]) -> bool {
    let mut t_lo = 0.0_f64;
    let mut t_hi = 1.0_f64;

    // Top face (v0, v1, v2 CCW from +z).
    if let Some(nt) = normalize3(cross3(sub3(v[1], v[0]), sub3(v[2], v[0])))
        && !clip_halfspace(o, d, nt, dot3(nt, v[0]), &mut t_lo, &mut t_hi)
    {
        return false;
    }
    // Bottom face (v3, v5, v4 outward downward).
    if let Some(nb) = normalize3(cross3(sub3(v[5], v[3]), sub3(v[4], v[3])))
        && !clip_halfspace(o, d, nb, dot3(nb, v[3]), &mut t_lo, &mut t_hi)
    {
        return false;
    }
    // Three side faces (top_i -> bot_i -> bot_j -> top_j).
    for i in 0..3 {
        let j = (i + 1) % 3;
        let e1 = sub3(v[3 + i], v[i]);
        let e2 = sub3(v[j], v[i]);
        if let Some(ns) = normalize3(cross3(e1, e2))
            && !clip_halfspace(o, d, ns, dot3(ns, v[i]), &mut t_lo, &mut t_hi)
        {
            return false;
        }
    }
    t_lo <= t_hi
}

/// Behind-wall ray occlusion check (MuJoCo `isRayOccluded`, `L2340-2429`).
///
/// Returns `true` if segment `[a, b]` (shrunk by `ray_shrink_eps` at each end to
/// avoid self-hits on touching endpoints) intersects an intervening `occluder`
/// (`g3 != g1`, `g3 != g2`) that collides with `g1`, does not share a weld with
/// `g1` (or a moving weld with `g2`), is not in `excludes`, and is not already
/// within margin of `g1` at `t = 0`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn is_ray_occluded(
    g1: &SpeculativeGeom<'_>,
    g2: &SpeculativeGeom<'_>,
    a: [f64; 3],
    b: [f64; 3],
    occluders: &[SpeculativeGeom<'_>],
    excludes: &[BodyPairExclude],
    filter_parent: bool,
    ray_shrink_eps: f64,
    ccd_tolerance: f64,
    gjk_max_iterations: usize,
) -> bool {
    let ab = sub3(b, a);
    let len2 = dot3(ab, ab);
    if len2 < MIN_VAL * MIN_VAL {
        return false;
    }

    let pnt = add_scaled3(a, ab, ray_shrink_eps);
    let vec = scale3(ab, 1.0 - 2.0 * ray_shrink_eps);
    let mid = add_scaled3(a, ab, 0.5);
    let half_len = 0.5 * len2.sqrt();

    for g3 in occluders {
        if g3.geom_id == g1.geom_id || g3.geom_id == g2.geom_id {
            continue;
        }

        // Fast bounding-sphere check against segment midpoint sphere.
        if let Some(r3) = g3.bounding_radius()
            && r3 > 0.0
        {
            let diff = sub3(g3.pose.position, mid);
            let max_r = r3 + half_len;
            if dot3(diff, diff) > max_r * max_r {
                continue;
            }
        }

        // Skip same weld as g1 or same moving weld as g2 (static world weld_id == 0 is kept!).
        if g3.weld_id == g1.weld_id || (g3.weld_id == g2.weld_id && g2.weld_id != 0) {
            continue;
        }

        if !bitmask_allows(g1.contype, g1.conaffinity, g3.contype, g3.conaffinity) {
            continue;
        }
        if !excludes.is_empty() {
            let key = CanonicalPair::new(g1.body_id, g3.body_id);
            if excludes.iter().any(|ex| ex.pair() == key) {
                continue;
            }
        }
        if filter_parent
            && g1.weld_id != 0
            && g3.weld_id != 0
            && (g1.weld_id == g3.parent_weld_id || g3.weld_id == g1.parent_weld_id)
        {
            continue;
        }

        if ray_segment_hits_convex(&g3.geom, &g3.pose, pnt, vec, a, ab, ray_shrink_eps) {
            let margin3 = g1.margin + g3.margin + ccd_tolerance;
            if !is_pair_within_margin(g1, g3, margin3, ccd_tolerance, gjk_max_iterations) {
                return true;
            }
        }
    }
    false
}

fn is_pair_within_margin(
    g1: &SpeculativeGeom<'_>,
    g3: &SpeculativeGeom<'_>,
    tol: f64,
    ccd_tolerance: f64,
    gjk_max_iterations: usize,
) -> bool {
    let p1 = PosedConvex::new(g1.geom, g1.pose);
    let p3 = PosedConvex::new(g3.geom, g3.pose);
    let mut ws = CcdWarmStart::default();
    match eval_pair_distance(&p1, &p3, tol, ccd_tolerance, gjk_max_iterations, &mut ws) {
        Ok(eval) => !eval.cutoff_exceeded && eval.distance <= tol,
        Err(_) => false,
    }
}

// ---------------------------------------------------------------------------
// 3. Directed conservative advancement (`speculative_advance_pair_into`)
// ---------------------------------------------------------------------------

/// Internal pair distance result unifying `Plane`-vs-convex and GJK distance.
struct PairEval {
    distance: f64,
    cutoff_exceeded: bool,
    x1: [f64; 3],
    x2: [f64; 3],
    normal: [f64; 3],
    ccd: Option<CcdResult>,
}

fn eval_pair_distance(
    obj1: &PosedConvex<'_>,
    obj2: &PosedConvex<'_>,
    distmax: f64,
    ccd_tolerance: f64,
    gjk_max_iterations: usize,
    warm: &mut CcdWarmStart,
) -> Result<PairEval, SpeculativeError> {
    let is_p1 = matches!(obj1.geom, ConvexGeom::Plane);
    let is_p2 = matches!(obj2.geom, ConvexGeom::Plane);
    if is_p1 && is_p2 {
        return Err(SpeculativeError::TwoUnboundedPlanes);
    }

    if is_p1 || is_p2 {
        let (plane, other, sign) = if is_p1 {
            (obj1, obj2, 1.0_f64)
        } else {
            (obj2, obj1, -1.0_f64)
        };
        let n = plane.pose.axis(2);
        let neg_n = [-n[0], -n[1], -n[2]];
        let (s, _) = other.support_world(neg_n, true, None);
        let r = other.geom.core_radius();
        let x_other = add_scaled3(s, n, -r);
        let dist = dot3(n, sub3(x_other, plane.pose.position));
        let x_plane = add_scaled3(x_other, n, -dist);
        let (x1, x2) = if is_p1 {
            (x_plane, x_other)
        } else {
            (x_other, x_plane)
        };
        return Ok(PairEval {
            distance: dist,
            cutoff_exceeded: dist > distmax,
            x1,
            x2,
            normal: scale3(n, sign),
            ccd: None,
        });
    }

    let cfg = CcdConfig {
        max_iterations: gjk_max_iterations,
        tolerance: ccd_tolerance,
        dist_cutoff: distmax.max(0.0),
        run_epa: false,
    };
    let res = gjk_distance(obj1, obj2, &cfg, Some(warm))?;
    Ok(PairEval {
        distance: res.distance,
        cutoff_exceeded: res.cutoff_exceeded,
        x1: res.x1,
        x2: res.x2,
        normal: res.normal,
        ccd: Some(res),
    })
}

fn compute_contact_distance(
    mode: SpeculativeDistanceMode,
    margin: f64,
    t: f64,
    closing_dist: f64,
    gap_at_t0: f64,
) -> f64 {
    match mode {
        SpeculativeDistanceMode::GapAtStart => gap_at_t0,
        SpeculativeDistanceMode::MuJoCoSolref {
            timestep,
            timeconst,
            dampratio,
        } => {
            let tau_ref = (2.0 * timestep).max(timeconst);
            let k0 =
                (timestep * timestep) / (tau_ref * tau_ref * dampratio * dampratio).max(MIN_VAL);
            let b0 = (2.0 * timestep) / tau_ref;
            let delta = if k0 > MIN_VAL {
                ((1.0 - t - b0) / k0) * closing_dist
            } else {
                0.0
            };
            margin - delta
        }
    }
}

/// Convenience allocating wrapper around [`speculative_advance_pair_into`].
pub fn speculative_advance_pair(
    g1: &SpeculativeGeom<'_>,
    g2: &SpeculativeGeom<'_>,
    occluders: &[SpeculativeGeom<'_>],
    excludes: &[BodyPairExclude],
    config: &SpeculativeConfig,
) -> Result<(Vec<SpeculativeContact>, SpeculativeReceipt), SpeculativeError> {
    config.validate()?;
    let mut scratch = SpeculativeScratch::new(config.gjk_max_iterations);
    let mut out = Vec::with_capacity(MAX_SPECULATIVE_CONTACTS);
    let receipt =
        speculative_advance_pair_into(g1, g2, occluders, excludes, config, &mut scratch, &mut out)?;
    Ok((out, receipt))
}

/// Zero-allocation (when warmed) directed conservative advancement + MultiCCD
/// pullback + 3-segment behind-wall ray-occlusion filter (MuJoCo `mjc_advanceGeomPair`,
/// `engine_collision_continuous.c:2434-2615`).
///
/// Always tags emitted contacts with [`ContactKind::Speculative`],
/// [`ColorRank::Estimated`], and [`NumericalKind::Estimate`], and preserves full
/// `config.condim`.
#[allow(clippy::too_many_lines)]
pub fn speculative_advance_pair_into(
    g1: &SpeculativeGeom<'_>,
    g2: &SpeculativeGeom<'_>,
    occluders: &[SpeculativeGeom<'_>],
    excludes: &[BodyPairExclude],
    config: &SpeculativeConfig,
    scratch: &mut SpeculativeScratch,
    out: &mut Vec<SpeculativeContact>,
) -> Result<SpeculativeReceipt, SpeculativeError> {
    config.validate()?;
    g1.validate()?;
    g2.validate()?;
    out.clear();
    if out.capacity() < MAX_SPECULATIVE_CONTACTS {
        out.reserve(MAX_SPECULATIVE_CONTACTS);
    }

    let is_p1 = matches!(g1.geom, ConvexGeom::Plane);
    let is_p2 = matches!(g2.geom, ConvexGeom::Plane);
    if is_p1 && is_p2 {
        return Err(SpeculativeError::TwoUnboundedPlanes);
    }

    let pair_margin = config.margin;
    let (dx1, dw1, s1) = g1.step_motion();
    let (dx2, dw2, s2) = g2.step_motion();
    let sweep = s1 + s2;

    let make_empty = |outcome, iters, extrap, dist0, toi, occluded| SpeculativeReceipt {
        outcome,
        emitted_contacts: 0,
        occluded_contacts: occluded,
        advance_iterations: iters,
        used_linear_extrapolation: extrap,
        initial_distance: dist0,
        toi_fraction: toi,
        sweep,
        color_rank: ColorRank::Estimated,
        authority: NumericalKind::Estimate,
    };

    if sweep < MIN_VAL {
        return Ok(make_empty(
            AdvanceOutcome::SkippedSlowOrStatic,
            0,
            false,
            f64::INFINITY,
            0.0,
            0,
        ));
    }

    if config.use_sphere_prefilter {
        let filt = filter_swept_sphere(g1, g2, pair_margin, config.speed_threshold_ratio)?;
        match filt.outcome {
            FilterOutcome::Triggered => {}
            FilterOutcome::BelowSpeedThreshold => {
                return Ok(make_empty(
                    AdvanceOutcome::SkippedSlowOrStatic,
                    0,
                    false,
                    f64::INFINITY,
                    filt.tau,
                    0,
                ));
            }
            FilterOutcome::SeparatedOrReceding => {
                return Ok(make_empty(
                    AdvanceOutcome::SkippedSpherePrefilter,
                    0,
                    false,
                    f64::INFINITY,
                    filt.tau,
                    0,
                ));
            }
        }
    }

    let dx = sub3(dx1, dx2);
    let rot_sweep = (s1 - norm3(dx1)).max(0.0) + (s2 - norm3(dx2)).max(0.0);
    let r1 = g1.geom.core_radius();
    let r2 = g2.geom.core_radius();
    let distmax = sweep + pair_margin;

    let mut obj1 = PosedConvex::new(g1.geom, g1.pose);
    let mut obj2 = PosedConvex::new(g2.geom, g2.pose);
    let mut warm = CcdWarmStart::default();

    let mut eval = eval_pair_distance(
        &obj1,
        &obj2,
        distmax,
        config.ccd_tolerance,
        config.gjk_max_iterations,
        &mut warm,
    )?;
    let dist0 = eval.distance;
    if eval.cutoff_exceeded || dist0 - pair_margin > sweep {
        return Ok(make_empty(
            AdvanceOutcome::TooFarApart,
            0,
            false,
            dist0,
            0.0,
            0,
        ));
    }
    if dist0 <= pair_margin {
        return Ok(make_empty(
            AdvanceOutcome::AlreadyInContact,
            0,
            false,
            dist0,
            0.0,
            0,
        ));
    }

    let target = config.target_fraction * (dist0 - pair_margin) + pair_margin;
    let rel_tol = config.ccd_tolerance.max(0.5 * (target - pair_margin));
    let mut t = 0.0_f64;
    let mut advance_iters = 0usize;

    for _ in 0..config.max_advance_iterations {
        let clearance = eval.distance - target;
        if clearance <= rel_tol {
            break;
        }
        let dir_sweep = dot3(eval.normal, dx) + rot_sweep;
        if dir_sweep <= MIN_VAL {
            return Ok(make_empty(
                AdvanceOutcome::Receding,
                advance_iters,
                false,
                dist0,
                t,
                0,
            ));
        }
        let step = clearance / dir_sweep;
        t += step;
        advance_iters += 1;
        if t >= 1.0 {
            return Ok(make_empty(
                AdvanceOutcome::AfterStepEnd,
                advance_iters,
                false,
                dist0,
                t,
                0,
            ));
        }

        // Transport un-inflated core witness points into the advanced frames.
        let core1 = add_scaled3(eval.x1, eval.normal, -r1);
        let core2 = add_scaled3(eval.x2, eval.normal, r2);
        let local1 = obj1.pose.inverse_transform_point(core1);
        let local2 = obj2.pose.inverse_transform_point(core2);

        obj1.pose = advance_pose(&obj1.pose, dx1, dw1, step);
        obj2.pose = advance_pose(&obj2.pose, dx2, dw2, step);

        warm.x1 = obj1.pose.transform_point(local1);
        warm.x2 = obj2.pose.transform_point(local2);
        warm.valid = true;

        eval = eval_pair_distance(
            &obj1,
            &obj2,
            distmax,
            config.ccd_tolerance,
            config.gjk_max_iterations,
            &mut warm,
        )?;
        if eval.cutoff_exceeded || eval.distance - pair_margin > (1.0 - t) * sweep {
            return Ok(make_empty(
                AdvanceOutcome::TooFarApart,
                advance_iters,
                false,
                dist0,
                t,
                0,
            ));
        }
    }

    // Witness full-step displacements dp_i = dx_i + dw_i x (x_i - pos_i).
    let dp1 = add3(dx1, cross3(dw1, sub3(eval.x1, obj1.pose.position)));
    let dp2 = add3(dx2, cross3(dw2, sub3(eval.x2, obj2.pose.position)));
    let vn = dot3(eval.normal, sub3(dp1, dp2));
    let avg_rate = (dist0 - eval.distance) / t.max(MIN_VAL);
    let closing_dist = vn.max(avg_rate);

    let mut used_linear_extrap = false;
    if eval.distance - target > rel_tol {
        if vn <= MIN_VAL || eval.distance - pair_margin > (1.0 - t) * vn {
            return Ok(make_empty(
                AdvanceOutcome::ExtrapolationMissed,
                advance_iters,
                true,
                dist0,
                t,
                0,
            ));
        }
        t += (eval.distance - target) / vn;
        used_linear_extrap = true;
        if t >= 1.0 {
            return Ok(make_empty(
                AdvanceOutcome::AfterStepEnd,
                advance_iters,
                true,
                dist0,
                t,
                0,
            ));
        }
    }
    if closing_dist <= 0.0 {
        return Ok(make_empty(
            AdvanceOutcome::Receding,
            advance_iters,
            used_linear_extrap,
            dist0,
            t,
            0,
        ));
    }

    // MultiCCD patch extraction (up to 4 contacts, exact MuJoCo padding formula L2564).
    let pad = 2.0 * eval.distance.max(0.0) + (1.0 - t) * closing_dist + config.ccd_tolerance;
    let mut patch_count = 0usize;
    let mut normal = eval.normal;

    if is_p1 || is_p2 {
        let (plane_pose, other) = if is_p1 {
            (&obj1.pose, &obj2)
        } else {
            (&obj2.pose, &obj1)
        };
        let pr = plane_convex_contacts(
            plane_pose,
            other,
            pad,
            MAX_SPECULATIVE_CONTACTS,
            &mut scratch.gjk,
            &mut scratch.patch,
        )?;
        patch_count = pr.count.min(MAX_SPECULATIVE_CONTACTS);
        if is_p2 {
            for w in &mut scratch.patch[..patch_count] {
                core::mem::swap(&mut w.x1, &mut w.x2);
            }
            normal = [-pr.normal[0], -pr.normal[1], -pr.normal[2]];
        } else if patch_count > 0 {
            normal = pr.normal;
        }
    } else if config.enable_multiccd
        && let Some(ref ccd) = eval.ccd
    {
        let pr = multi_contact_patch(
            &obj1,
            &obj2,
            ccd,
            pad,
            MAX_SPECULATIVE_CONTACTS,
            &mut scratch.gjk,
            &mut scratch.patch,
        );
        patch_count = pr.count.min(MAX_SPECULATIVE_CONTACTS);
        if patch_count > 0 {
            normal = pr.normal;
        }
    }

    if patch_count == 0 {
        scratch.patch[0] = PatchWitness {
            x1: eval.x1,
            x2: eval.x2,
            distance: eval.distance,
        };
        patch_count = 1;
        normal = eval.normal;
    }

    let frame = make_contact_frame(normal, config.tangent_hint_world)
        .or_else(|_| make_contact_frame([1.0, 0.0, 0.0], config.tangent_hint_world))
        .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    let [unit_n, tangent1, tangent2] = frame;

    let w1 = s1 / sweep;
    let w2 = s2 / sweep;
    let (g_fast, g_slow) = if s1 >= s2 { (g1, g2) } else { (g2, g1) };
    let mut occluded_contacts = 0usize;

    for i in 0..patch_count {
        let pw = scratch.patch[i];
        let x1_0 = pullback_point(pw.x1, &obj1.pose, &g1.pose);
        let x2_0 = pullback_point(pw.x2, &obj2.pose, &g2.pose);

        // Exact 3-segment behind-wall ray-occlusion filter (MuJoCo L2589-2593).
        if !occluders.is_empty()
            && (is_ray_occluded(
                g1,
                g2,
                x1_0,
                pw.x1,
                occluders,
                excludes,
                config.filter_parent,
                config.ray_shrink_eps,
                config.ccd_tolerance,
                config.gjk_max_iterations,
            ) || is_ray_occluded(
                g2,
                g1,
                x2_0,
                pw.x2,
                occluders,
                excludes,
                config.filter_parent,
                config.ray_shrink_eps,
                config.ccd_tolerance,
                config.gjk_max_iterations,
            ) || is_ray_occluded(
                g_fast,
                g_slow,
                pw.x1,
                pw.x2,
                occluders,
                excludes,
                config.filter_parent,
                config.ray_shrink_eps,
                config.ccd_tolerance,
                config.gjk_max_iterations,
            ))
        {
            occluded_contacts += 1;
            continue;
        }

        let position = [
            w1 * x1_0[0] + w2 * x2_0[0],
            w1 * x1_0[1] + w2 * x2_0[1],
            w1 * x1_0[2] + w2 * x2_0[2],
        ];
        let gap_at_t0 = dot3(sub3(x2_0, x1_0), unit_n);
        let distance = compute_contact_distance(
            config.distance_mode,
            pair_margin,
            t,
            closing_dist,
            gap_at_t0,
        );

        out.push(SpeculativeContact {
            position,
            witness_1_t0: x1_0,
            witness_2_t0: x2_0,
            normal: unit_n,
            tangent1,
            tangent2,
            distance,
            gap_at_t0,
            dist_at_toi: pw.distance,
            toi_fraction: t,
            closing_distance: closing_dist,
            condim: config.condim,
            includemargin: pair_margin,
            kind: ContactKind::Speculative,
            color_rank: ColorRank::Estimated,
            authority: NumericalKind::Estimate,
        });
    }

    let outcome = if out.is_empty() {
        AdvanceOutcome::AllOccluded
    } else {
        AdvanceOutcome::Emitted
    };
    Ok(SpeculativeReceipt {
        outcome,
        emitted_contacts: out.len(),
        occluded_contacts,
        advance_iterations: advance_iters,
        used_linear_extrapolation: used_linear_extrap,
        initial_distance: dist0,
        toi_fraction: t,
        sweep,
        color_rank: ColorRank::Estimated,
        authority: NumericalKind::Estimate,
    })
}
