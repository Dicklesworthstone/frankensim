//! Continuous-time swept moving-solid BVH and unconditionally stable
//! analytic exponential-drag Lagrangian particle-solid transport
//! (`frankensim-physika-uplift-root-0vyf4.12`).
//!
//! # Physics & Numerical Guarantees
//! - **Adaptive $\le 15^\circ$ SLERP Rotation-Chord Subdivision:** Non-sphere
//!   bodies rotating more than $15^\circ$ ($\cos(\Delta\theta / 2) <
//!   \cos(7.5^\circ) \approx 0.99144486$) across any pose knot interval are
//!   uniformly subdivided into $\lceil 24 \arccos(c_{\min}) / \pi \rceil$
//!   SLERP + linear-translation chords (strictly via `fs_math::det::{acos,
//!   sin, cos, sqrt}`). Swept world AABBs are inflated by the exact chord
//!   arc-sag $1 - \cos(\arccos(c_{\min}) / \text{steps})$ times the body's
//!   maximum local radius so fast-spinning blade tips can never protrude
//!   outside their BVH node.
//! - **Sphere-Spin Elision:** Spherical leaves strip rotational components
//!   from every pose knot because rigid rotation leaves a sphere's surface
//!   invariant whereas rotating a segment into a spinning sphere frame bends
//!   a straight pass-by ray into a false intersecting chord.
//! - **Preorder Escape-Index BVH + Oriented Thin-Axis Secondary Slabs:**
//!   Flat preorder skip-BVH over swept body AABBs and per-mesh triangles with
//!   watertight exact-volume Plücker ray-triangle intersection and propagated
//!   thin-axis slabs that prune rotated thin slats in one dot product.
//! - **Multi-Contact Sliding & ULP-Safe Separation:** Up to `max_contacts = 4`
//!   local-frame contact departures `(body_idx, local_point)` per substep,
//!   static-wall pinch guard, embedded-start outward reverse-cast recovery,
//!   typed `TracerOutcome::Trapped` on pinch overflow, and [`separated`] using
//!   `fs_math::{next_up, next_down}` so separation stays strictly positive
//!   even at world coordinates $|p| \sim 10^8$–$10^9\,\text{m}$.
//! - **Analytic Exponential Stokes Drag:** [`integrate_stokes_drag_exact`]
//!   composes directly with `fs_math::decay::decayed_fraction(dt / tau)`,
//!   matching the analytical ODE $v(t) = v_{\text{target}} + (v_0 -
//!   v_{\text{target}}) e^{-t/\tau}$ to $< 10^{-13}$ across $\Delta t / \tau
//!   \in [10^{-9}, 10^6]$.
//! - **Explicit Coupling Honesty (Operating Rule 2):** Transport is explicitly
//!   tagged `Color::Estimated` one-way coupled (solids move tracers; tracers
//!   exert zero back-reaction force on solids unless coupled externally).

#![deny(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use fs_blake3::{ContentHash, hash_domain};
use fs_evidence::Color;
use fs_exec::{Cx, parallel_for_steal};

/// Cosine of $7.5^\circ$ ($\cos(\Delta\theta/2)$ for the $15^\circ$ chord threshold).
pub const COS_HALF_MAX_CHORD_ANGLE: f64 = 0.991_444_861_373_810_4;

/// Maximum per-substep local departure contacts before classifying a tracer
/// as pinched / [`TracerOutcome::Trapped`].
pub const MAX_TRACER_CONTACTS: usize = 4;

/// Sentinel tick indicating a settled/asleep tracer eligible for zero-alloc compaction.
pub const ASLEEP_TICK: i64 = i64::MAX;

/// Domain-separation tag for canonical BLAKE3 swept-transport state digests.
const TRANSPORT_DIGEST_DOMAIN: &str = "fs-contact::swept_solids::SweptTransportReport::v1";

/// Structured error returned by swept-solid scene construction or transport.
#[derive(Clone, Debug, PartialEq)]
pub enum SweptSolidError {
    /// Non-finite or out-of-domain physical/geometric input.
    InvalidInput(&'static str),
    /// Configured body, triangle, tracer, or tile budget exceeded.
    BudgetExceeded {
        /// Budgeted resource name.
        resource: &'static str,
        /// Requested count.
        requested: usize,
        /// Declared hard ceiling.
        limit: usize,
    },
    /// Cooperative cancellation (`Cx::checkpoint`) triggered before completion.
    Cancelled,
}

impl core::fmt::Display for SweptSolidError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "FS-CONTACT-SWEPT: {self:?}")
    }
}

impl std::error::Error for SweptSolidError {}

/// Axis-aligned bounding box in 3-D world or local coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb3 {
    /// Component-wise lower corner.
    pub min: [f64; 3],
    /// Component-wise upper corner.
    pub max: [f64; 3],
}

impl Aabb3 {
    /// Empty bounding box ready for incremental union.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
        }
    }

    /// Bounding box containing one point.
    #[must_use]
    pub const fn from_point(p: [f64; 3]) -> Self {
        Self { min: p, max: p }
    }

    /// Component-wise union of two bounding boxes.
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self {
            min: [
                self.min[0].min(other.min[0]),
                self.min[1].min(other.min[1]),
                self.min[2].min(other.min[2]),
            ],
            max: [
                self.max[0].max(other.max[0]),
                self.max[1].max(other.max[1]),
                self.max[2].max(other.max[2]),
            ],
        }
    }

    /// Inflate every face outward by `margin >= 0`.
    #[must_use]
    pub fn expand(self, margin: f64) -> Self {
        Self {
            min: [
                self.min[0] - margin,
                self.min[1] - margin,
                self.min[2] - margin,
            ],
            max: [
                self.max[0] + margin,
                self.max[1] + margin,
                self.max[2] + margin,
            ],
        }
    }

    /// Box center point.
    #[must_use]
    pub fn center(self) -> [f64; 3] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }

    /// Box Euclidean diagonal length.
    #[must_use]
    pub fn diagonal(self) -> f64 {
        let dx = (self.max[0] - self.min[0]).max(0.0);
        let dy = (self.max[1] - self.min[1]).max(0.0);
        let dz = (self.max[2] - self.min[2]).max(0.0);
        fs_math::det::sqrt(dx * dx + dy * dy + dz * dz)
    }

    /// True if segment `a -> b` intersects this AABB on `t in [0, max_t]`.
    #[must_use]
    pub fn intersects_segment(self, a: [f64; 3], b: [f64; 3], max_t: f64) -> bool {
        let d = sub3(b, a);
        let mut tmin = 0.0_f64;
        let mut tmax = max_t;
        for axis in 0..3 {
            if d[axis].abs() <= 1.0e-30 {
                if a[axis] < self.min[axis] || a[axis] > self.max[axis] {
                    return false;
                }
            } else {
                let inv = 1.0 / d[axis];
                let mut t0 = (self.min[axis] - a[axis]) * inv;
                let mut t1 = (self.max[axis] - a[axis]) * inv;
                if t0 > t1 {
                    core::mem::swap(&mut t0, &mut t1);
                }
                tmin = tmin.max(t0);
                tmax = tmax.min(t1);
                if tmin > tmax {
                    return false;
                }
            }
        }
        true
    }
}

/// Oriented thin-axis secondary slab `min_proj <= normal · x <= max_proj`
/// propagated up the BVH to prune rotated thin slats in one dot product.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrientedSlab3 {
    /// Unit normal vector defining the thin axis.
    pub normal: [f64; 3],
    /// Minimum projection along `normal`.
    pub min_proj: f64,
    /// Maximum projection along `normal`.
    pub max_proj: f64,
}

impl OrientedSlab3 {
    /// True if segment `a -> b` (restricted to `[0, max_t]`) intersects the slab.
    #[must_use]
    pub fn intersects_segment(self, a: [f64; 3], b: [f64; 3], max_t: f64) -> bool {
        let pa = dot3(self.normal, a);
        let pb = dot3(self.normal, lerp3(a, b, max_t));
        let lo = pa.min(pb);
        let hi = pa.max(pb);
        hi >= self.min_proj && lo <= self.max_proj
    }

    /// Merge two collinear slabs (`|n_a · n_b| >= 0.9999`), returning `None`
    /// if their normals diverge.
    #[must_use]
    pub fn merge_collinear(a: Option<Self>, b: Option<Self>) -> Option<Self> {
        let (sa, sb) = (a?, b?);
        let d = dot3(sa.normal, sb.normal);
        if d.abs() < 0.9999 {
            return None;
        }
        let (b_min, b_max) = if d >= 0.0 {
            (sb.min_proj, sb.max_proj)
        } else {
            (-sb.max_proj, -sb.min_proj)
        };
        Some(Self {
            normal: sa.normal,
            min_proj: sa.min_proj.min(b_min),
            max_proj: sa.max_proj.max(b_max),
        })
    }
}

/// Rigid SE(3) pose with world translation and unit quaternion `[w, x, y, z]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidPose3 {
    /// World-space translation `[x, y, z]` [m].
    pub position: [f64; 3],
    /// Unit quaternion `[w, x, y, z]` rotating local vectors into world space.
    pub orientation: [f64; 4],
}

impl RigidPose3 {
    /// Identity pose at origin.
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            position: [0.0; 3],
            orientation: [1.0, 0.0, 0.0, 0.0],
        }
    }

    /// Pure translation with identity orientation.
    #[must_use]
    pub const fn translation(position: [f64; 3]) -> Self {
        Self {
            position,
            orientation: [1.0, 0.0, 0.0, 0.0],
        }
    }

    /// Construct pose from translation and axis-angle rotation (deterministic `fs_math::det`).
    pub fn from_axis_angle(
        position: [f64; 3],
        axis: [f64; 3],
        angle_rad: f64,
    ) -> Result<Self, SweptSolidError> {
        if position.iter().any(|v| !v.is_finite())
            || axis.iter().any(|v| !v.is_finite())
            || !angle_rad.is_finite()
        {
            return Err(SweptSolidError::InvalidInput("non-finite pose input"));
        }
        let n = norm3(axis);
        if n <= 1.0e-15 {
            return Err(SweptSolidError::InvalidInput("zero rotation axis"));
        }
        let half = 0.5 * angle_rad;
        let (s, c) = fs_math::det::sin_cos(half);
        let inv = s / n;
        Ok(Self {
            position,
            orientation: [c, axis[0] * inv, axis[1] * inv, axis[2] * inv],
        })
    }

    /// Validate finiteness and normalize quaternion.
    pub fn normalized(self) -> Result<Self, SweptSolidError> {
        if self.position.iter().any(|v| !v.is_finite())
            || self.orientation.iter().any(|v| !v.is_finite())
        {
            return Err(SweptSolidError::InvalidInput("non-finite RigidPose3"));
        }
        let q = normalize_quat(self.orientation)?;
        Ok(Self {
            position: self.position,
            orientation: q,
        })
    }

    /// Rotate local direction vector into world space.
    #[must_use]
    pub fn rotate_vec(self, v: [f64; 3]) -> [f64; 3] {
        quat_rotate(self.orientation, v)
    }

    /// Rotate world direction vector into local space.
    #[must_use]
    pub fn unrotate_vec(self, v: [f64; 3]) -> [f64; 3] {
        quat_rotate(quat_conj(self.orientation), v)
    }

    /// Transform a local point into world space.
    #[must_use]
    pub fn to_world(self, local: [f64; 3]) -> [f64; 3] {
        add3(self.position, self.rotate_vec(local))
    }

    /// Transform a world point into local space.
    #[must_use]
    pub fn to_local(self, world: [f64; 3]) -> [f64; 3] {
        self.unrotate_vec(sub3(world, self.position))
    }

    /// Shortest-arc SLERP + linear translation interpolation between two poses.
    #[must_use]
    pub fn slerp(self, other: Self, t: f64) -> Self {
        Self {
            position: lerp3(self.position, other.position, t),
            orientation: quat_slerp(self.orientation, other.orientation, t),
        }
    }
}

/// Watertight triangle mesh shell in body-local coordinates with internal
/// preorder escape-index BVH and optional oriented thin-axis secondary slab.
#[derive(Clone, Debug, PartialEq)]
pub struct SweptTriMesh {
    vertices: Vec<[f64; 3]>,
    triangles: Vec<[usize; 3]>,
    tri_order: Vec<usize>,
    nodes: Vec<TriBvhNode>,
    local_aabb: Aabb3,
    local_slab: Option<OrientedSlab3>,
    max_radius: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct TriBvhNode {
    aabb: Aabb3,
    slab: Option<OrientedSlab3>,
    /// Preorder escape index (next sibling/ancestor to visit if pruned).
    escape: usize,
    /// For leaves: triangle start in `tri_order`; for internal nodes: `usize::MAX`.
    tri_start: usize,
    /// Number of triangles in leaf (`0` for internal node).
    tri_count: usize,
}

impl SweptTriMesh {
    /// Build a validated local triangle mesh shell with preorder skip-BVH and
    /// propagated oriented thin-axis secondary slabs.
    pub fn new(vertices: Vec<[f64; 3]>, triangles: Vec<[usize; 3]>) -> Result<Self, SweptSolidError> {
        if vertices.is_empty() || triangles.is_empty() {
            return Err(SweptSolidError::InvalidInput("mesh vertices and triangles must be non-empty"));
        }
        let mut local_aabb = Aabb3::empty();
        let mut max_r2 = 0.0_f64;
        for &v in &vertices {
            if v.iter().any(|c| !c.is_finite()) {
                return Err(SweptSolidError::InvalidInput("non-finite mesh vertex"));
            }
            local_aabb = local_aabb.union(Aabb3::from_point(v));
            max_r2 = max_r2.max(dot3(v, v));
        }
        let n_v = vertices.len();
        for &[i0, i1, i2] in &triangles {
            if i0 >= n_v || i1 >= n_v || i2 >= n_v || i0 == i1 || i1 == i2 || i2 == i0 {
                return Err(SweptSolidError::InvalidInput("invalid triangle vertex indices"));
            }
        }

        let mut tri_order: Vec<usize> = (0..triangles.len()).collect();
        let mut nodes = Vec::new();
        build_tri_bvh(&vertices, &triangles, &mut tri_order, 0, triangles.len(), &mut nodes);
        let local_slab = nodes.first().and_then(|n| n.slab);

        Ok(Self {
            vertices,
            triangles,
            tri_order,
            nodes,
            local_aabb,
            local_slab,
            max_radius: fs_math::det::sqrt(max_r2),
        })
    }

    /// Build a closed unit-centered box triangle mesh with half-extents `[hx, hy, hz]`.
    pub fn box_mesh(half_extents: [f64; 3]) -> Result<Self, SweptSolidError> {
        if half_extents.iter().any(|&h| !h.is_finite() || h <= 0.0) {
            return Err(SweptSolidError::InvalidInput("box half_extents must be positive and finite"));
        }
        let [hx, hy, hz] = half_extents;
        let vertices = vec![
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ];
        // Outward CCW winding on all 6 faces (12 triangles).
        let triangles = vec![
            [0, 2, 1], [0, 3, 2], // -z
            [4, 5, 6], [4, 6, 7], // +z
            [0, 1, 5], [0, 5, 4], // -y
            [3, 7, 6], [3, 6, 2], // +y
            [0, 4, 7], [0, 7, 3], // -x
            [1, 2, 6], [1, 6, 5], // +x
        ];
        Self::new(vertices, triangles)
    }

    /// Local AABB of all vertices.
    #[must_use]
    pub const fn local_aabb(&self) -> Aabb3 {
        self.local_aabb
    }

    /// Propagated oriented thin-axis slab, if the mesh is planar / thin-collinear.
    #[must_use]
    pub const fn local_slab(&self) -> Option<OrientedSlab3> {
        self.local_slab
    }

    /// Cast segment `a -> b` against this local mesh using the watertight
    /// exact-volume Plücker intersector (`t in [0, max_t]`).
    #[must_use]
    pub fn raycast_segment(&self, a: [f64; 3], b: [f64; 3], max_t: f64) -> Option<LocalRayHit> {
        let mut best: Option<LocalRayHit> = None;
        let mut best_t = max_t;
        let mut idx = 0usize;
        while idx < self.nodes.len() {
            let node = &self.nodes[idx];
            if !node.aabb.intersects_segment(a, b, best_t) {
                idx = node.escape;
                continue;
            }
            if let Some(slab) = node.slab {
                if !slab.intersects_segment(a, b, best_t) {
                    idx = node.escape;
                    continue;
                }
            }
            if node.tri_count > 0 {
                for &ti in &self.tri_order[node.tri_start..node.tri_start + node.tri_count] {
                    let [i0, i1, i2] = self.triangles[ti];
                    let v0 = self.vertices[i0];
                    let v1 = self.vertices[i1];
                    let v2 = self.vertices[i2];
                    if let Some(hit) = ray_triangle_exact_volume(a, b, v0, v1, v2, best_t) {
                        if hit.fraction < best_t {
                            best_t = hit.fraction;
                            best = Some(hit);
                        }
                    }
                }
            }
            idx += 1;
        }
        best
    }
}

/// Geometry primitive or mesh leaf carried by a swept rigid solid.
#[derive(Clone, Debug, PartialEq)]
pub enum SweptGeom {
    /// Sphere centered at `center` in local coordinates (eligible for sphere-spin elision!).
    Sphere {
        /// Sphere center in body-local coordinates [m].
        center: [f64; 3],
        /// Positive sphere radius [m].
        radius: f64,
    },
    /// Oriented box centered at local origin with half-extents `[hx, hy, hz]` [m].
    OrientedBox {
        /// Positive half-extents `[hx, hy, hz]` [m].
        half_extents: [f64; 3],
    },
    /// Capsule along local segment `p0 -> p1` with positive `radius` [m].
    Capsule {
        /// First segment endpoint in local coordinates [m].
        p0: [f64; 3],
        /// Second segment endpoint in local coordinates [m].
        p1: [f64; 3],
        /// Positive capsule radius [m].
        radius: f64,
    },
    /// Watertight triangulated mesh shell with preorder skip-BVH and thin slabs.
    TriMesh(SweptTriMesh),
}

impl SweptGeom {
    fn validate(&self) -> Result<(), SweptSolidError> {
        match self {
            Self::Sphere { center, radius } => {
                if center.iter().any(|v| !v.is_finite()) || !radius.is_finite() || *radius <= 0.0 {
                    return Err(SweptSolidError::InvalidInput("invalid Sphere geometry"));
                }
            }
            Self::OrientedBox { half_extents } => {
                if half_extents.iter().any(|&h| !h.is_finite() || h <= 0.0) {
                    return Err(SweptSolidError::InvalidInput("invalid OrientedBox half_extents"));
                }
            }
            Self::Capsule { p0, p1, radius } => {
                if p0.iter().any(|v| !v.is_finite())
                    || p1.iter().any(|v| !v.is_finite())
                    || !radius.is_finite()
                    || *radius <= 0.0
                {
                    return Err(SweptSolidError::InvalidInput("invalid Capsule geometry"));
                }
            }
            Self::TriMesh(_) => {}
        }
        Ok(())
    }

    #[must_use]
    fn is_sphere(&self) -> bool {
        matches!(self, Self::Sphere { .. })
    }

    #[must_use]
    fn local_aabb(&self) -> Aabb3 {
        match self {
            Self::Sphere { center, radius } => Aabb3 {
                min: [center[0] - radius, center[1] - radius, center[2] - radius],
                max: [center[0] + radius, center[1] + radius, center[2] + radius],
            },
            Self::OrientedBox { half_extents: h } => Aabb3 {
                min: [-h[0], -h[1], -h[2]],
                max: *h,
            },
            Self::Capsule { p0, p1, radius } => Aabb3 {
                min: [
                    p0[0].min(p1[0]) - radius,
                    p0[1].min(p1[1]) - radius,
                    p0[2].min(p1[2]) - radius,
                ],
                max: [
                    p0[0].max(p1[0]) + radius,
                    p0[1].max(p1[1]) + radius,
                    p0[2].max(p1[2]) + radius,
                ],
            },
            Self::TriMesh(mesh) => mesh.local_aabb(),
        }
    }

    #[must_use]
    fn local_max_radius(&self) -> f64 {
        match self {
            Self::Sphere { center, radius } => norm3(*center) + *radius,
            Self::OrientedBox { half_extents: h } => {
                fs_math::det::sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2])
            }
            Self::Capsule { p0, p1, radius } => norm3(*p0).max(norm3(*p1)) + *radius,
            Self::TriMesh(mesh) => mesh.max_radius,
        }
    }

    #[must_use]
    fn local_thin_slab(&self) -> Option<OrientedSlab3> {
        match self {
            Self::OrientedBox { half_extents: h } => {
                // Pick thinnest axis if aspect ratio >= 4.
                let mut min_axis = 0usize;
                let mut max_val = h[0];
                for a in 1..3 {
                    if h[a] < h[min_axis] {
                        min_axis = a;
                    }
                    if h[a] > max_val {
                        max_val = h[a];
                    }
                }
                if max_val >= 4.0 * h[min_axis] {
                    let mut n = [0.0; 3];
                    n[min_axis] = 1.0;
                    Some(OrientedSlab3 {
                        normal: n,
                        min_proj: -h[min_axis],
                        max_proj: h[min_axis],
                    })
                } else {
                    None
                }
            }
            Self::TriMesh(mesh) => mesh.local_slab(),
            _ => None,
        }
    }

    #[must_use]
    fn raycast_local(&self, a: [f64; 3], b: [f64; 3], max_t: f64) -> Option<LocalRayHit> {
        match self {
            Self::Sphere { center, radius } => raycast_sphere(a, b, *center, *radius, max_t),
            Self::OrientedBox { half_extents } => raycast_box(a, b, *half_extents, max_t),
            Self::Capsule { p0, p1, radius } => raycast_capsule(a, b, *p0, *p1, *radius, max_t),
            Self::TriMesh(mesh) => mesh.raycast_segment(a, b, max_t),
        }
    }

    /// Outward surface normal estimate for embedded-start recovery.
    #[must_use]
    fn outward_normal_hint(&self, p: [f64; 3]) -> [f64; 3] {
        match self {
            Self::Sphere { center, .. } => {
                let d = sub3(p, *center);
                safe_normalize3(d, [0.0, 1.0, 0.0])
            }
            Self::OrientedBox { half_extents: h } => {
                let mut best_axis = 0usize;
                let mut best_gap = f64::INFINITY;
                for a in 0..3 {
                    let gap = (h[a] - p[a].abs()).abs();
                    if gap < best_gap {
                        best_gap = gap;
                        best_axis = a;
                    }
                }
                let mut n = [0.0; 3];
                n[best_axis] = if p[best_axis] >= 0.0 { 1.0 } else { -1.0 };
                n
            }
            Self::Capsule { p0, p1, .. } => {
                let seg = sub3(*p1, *p0);
                let l2 = dot3(seg, seg);
                let t = if l2 > 1.0e-24 {
                    (dot3(sub3(p, *p0), seg) / l2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let closest = lerp3(*p0, *p1, t);
                safe_normalize3(sub3(p, closest), [0.0, 1.0, 0.0])
            }
            Self::TriMesh(mesh) => {
                let c = mesh.local_aabb.center();
                safe_normalize3(sub3(p, c), [0.0, 1.0, 0.0])
            }
        }
    }
}

/// Local-space ray hit result on a swept solid leaf.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalRayHit {
    /// Segment parameter `t in [0, 1]`.
    pub fraction: f64,
    /// Hit point in body-local coordinates.
    pub point: [f64; 3],
    /// Unit outward surface normal in body-local coordinates.
    pub normal: [f64; 3],
}

/// Input solid body specification for one substep sweep.
#[derive(Clone, Debug, PartialEq)]
pub struct SweptBodyInput {
    /// Stable caller-assigned body ID (used for deterministic tie-breaking).
    pub id: u64,
    /// Leaf geometry in body-local coordinates.
    pub geom: SweptGeom,
    /// Pose knots spanning the substep `[t=0, ..., t=1]` (length `>= 1`; length 1 = stationary).
    pub knots: Vec<RigidPose3>,
    /// True for immovable static environment bodies (participates in static-wall pinch guard).
    pub is_static: bool,
    /// Inclusive first substep index at which this body exists.
    pub birth_substep: u64,
    /// Exclusive retirement substep index (`u64::MAX` for permanent bodies).
    pub retire_substep: u64,
    /// Normal coefficient of restitution in `[0, 1]`.
    pub restitution: f64,
    /// Tangential sliding velocity damping / Coulomb friction factor in `[0, 1]`.
    pub friction: f64,
}

/// Subdivided chord trajectory and arc-sag envelope returned by
/// [`subdivide_rotation_chords`].
#[derive(Clone, Debug, PartialEq)]
pub struct SubdividedTrajectory {
    /// Uniformly subdivided pose knots with adjacent rotation `<= 15°`.
    pub poses: Vec<RigidPose3>,
    /// Number of chords (`poses.len() - 1`, always `>= 1`).
    pub chord_count: usize,
    /// Exact chord arc-sag `1 - cos(theta_max / (2 * subdiv))` (`0.0` for spheres / pure translation).
    pub arc_sag: f64,
    /// True if sphere-spin elision stripped rotational components from the knots.
    pub sphere_spin_elided: bool,
}

/// Adaptive `<= 15°` SLERP rotation-chord subdivision with sphere-spin elision
/// and exact arc-sag calculation.
///
/// - For spherical leaves (`is_sphere == true`), strips orientation from every
///   knot (translating the world sphere center directly) so fast spin never
///   creates false curved-chord intersections.
/// - For non-sphere leaves, finds `cos_min = min_i |q_i · q_{i+1}|`; whenever
///   `cos_min < COS_HALF_MAX_CHORD_ANGLE` ($\Delta\theta > 15^\circ$), subdivides
///   every knot interval uniformly by `steps = ceil(24 * acos(cos_min) / pi)`.
pub fn subdivide_rotation_chords(
    raw_knots: &[RigidPose3],
    is_sphere: bool,
    sphere_local_center: [f64; 3],
) -> Result<SubdividedTrajectory, SweptSolidError> {
    if raw_knots.is_empty() {
        return Err(SweptSolidError::InvalidInput("body must supply at least one pose knot"));
    }
    let mut knots = Vec::with_capacity(raw_knots.len().max(2));
    for &k in raw_knots {
        knots.push(k.normalized()?);
    }
    if knots.len() == 1 {
        knots.push(knots[0]);
    }

    if is_sphere {
        // Sphere-spin elision: track only the world center of the sphere with
        // identity orientation, removing all rotational curvature from the chord.
        let poses: Vec<RigidPose3> = knots
            .iter()
            .map(|p| {
                let world_center = p.to_world(sphere_local_center);
                RigidPose3::translation(sub3(world_center, sphere_local_center))
            })
            .collect();
        let chord_count = poses.len() - 1;
        return Ok(SubdividedTrajectory {
            poses,
            chord_count,
            arc_sag: 0.0,
            sphere_spin_elided: true,
        });
    }

    // Align consecutive quaternion signs for shortest-arc interpolation and
    // measure minimum |q_i · q_{i+1}|.
    let mut cos_min = 1.0_f64;
    for i in 0..knots.len() - 1 {
        let mut d = quat_dot(knots[i].orientation, knots[i + 1].orientation);
        if d < 0.0 {
            knots[i + 1].orientation = quat_neg(knots[i + 1].orientation);
            d = -d;
        }
        cos_min = cos_min.min(d.clamp(0.0, 1.0));
    }

    let subdiv = if cos_min < COS_HALF_MAX_CHORD_ANGLE {
        let half_theta = fs_math::det::acos(cos_min);
        let s = (24.0 * half_theta / core::f64::consts::PI).ceil() as usize;
        s.max(2)
    } else {
        1usize
    };

    let mut poses = Vec::with_capacity((knots.len() - 1) * subdiv + 1);
    for seg in 0..knots.len() - 1 {
        let p0 = knots[seg];
        let p1 = knots[seg + 1];
        for k in 0..subdiv {
            let t = k as f64 / subdiv as f64;
            poses.push(p0.slerp(p1, t));
        }
    }
    poses.push(*knots.last().unwrap());

    let arc_sag = if cos_min < 1.0 {
        let half_theta_per_chord = fs_math::det::acos(cos_min) / subdiv as f64;
        (1.0 - fs_math::det::cos(half_theta_per_chord)).max(0.0)
    } else {
        0.0
    };

    let chord_count = poses.len() - 1;
    Ok(SubdividedTrajectory {
        poses,
        chord_count,
        arc_sag,
        sphere_spin_elided: false,
    })
}

/// ULP-safe surface separation along outward unit `normal`.
///
/// Advances `point` by `skin * normal`. If floating-point absorption at large
/// world coordinates (`|point| ~ 1e8..1e9 m`) causes `dot(out - point, normal)
/// <= 0`, steps the dominant normal coordinate using `fs_math::{next_up,
/// next_down}` until strict outward progress `dot(out - point, normal) > 0`
/// is achieved.
#[must_use]
pub fn separated(point: [f64; 3], normal: [f64; 3], skin: f64) -> [f64; 3] {
    let n = safe_normalize3(normal, [0.0, 1.0, 0.0]);
    let d = if skin.is_finite() && skin > 0.0 { skin } else { 0.0 };
    let mut out = [
        point[0] + d * n[0],
        point[1] + d * n[1],
        point[2] + d * n[2],
    ];
    if dot3(sub3(out, point), n) > 0.0 {
        return out;
    }
    // Dominant normal axis ULP nudge using FrankenSim's audited next_up / next_down.
    let mut dom = 0usize;
    if n[1].abs() > n[dom].abs() {
        dom = 1;
    }
    if n[2].abs() > n[dom].abs() {
        dom = 2;
    }
    for _ in 0..8 {
        if n[dom] >= 0.0 {
            out[dom] = fs_math::next_up(out[dom]);
        } else {
            out[dom] = fs_math::next_down(out[dom]);
        }
        if dot3(sub3(out, point), n) > 0.0 {
            break;
        }
    }
    out
}

/// Unconditionally stable analytic exponential Stokes drag integrator
/// composing `fs_math::decay::decayed_fraction(dt / tau)`.
///
/// Solves the exact linear aerodynamic relaxation ODE
/// $$\frac{dv}{dt} = \frac{u_{\text{fluid}} - v}{\tau} + g_{\text{eff}}, \quad
///   \frac{dp}{dt} = v$$
/// over interval `dt > 0` for any relaxation time `tau > 0`, returning
/// `(position_next, velocity_next)`. Matches the analytical solution to
/// `< 1e-13` across `dt / tau in [1e-9, 1e6]` with zero digit cancellation.
pub fn integrate_stokes_drag_exact(
    position: [f64; 3],
    velocity: [f64; 3],
    u_fluid: [f64; 3],
    gravity_eff: [f64; 3],
    tau: f64,
    dt: f64,
) -> Result<([f64; 3], [f64; 3]), SweptSolidError> {
    if position.iter().any(|v| !v.is_finite())
        || velocity.iter().any(|v| !v.is_finite())
        || u_fluid.iter().any(|v| !v.is_finite())
        || gravity_eff.iter().any(|v| !v.is_finite())
        || !tau.is_finite()
        || tau <= 0.0
        || !dt.is_finite()
        || dt < 0.0
    {
        return Err(SweptSolidError::InvalidInput("invalid Stokes drag parameters"));
    }
    if dt == 0.0 {
        return Ok((position, velocity));
    }
    let exposure = dt / tau;
    let lost_frac = fs_math::decay::decayed_fraction(exposure);
    let travel = tau * lost_frac;
    let v_target = [
        u_fluid[0] + tau * gravity_eff[0],
        u_fluid[1] + tau * gravity_eff[1],
        u_fluid[2] + tau * gravity_eff[2],
    ];
    let p_next = [
        position[0] + v_target[0] * dt + (velocity[0] - v_target[0]) * travel,
        position[1] + v_target[1] * dt + (velocity[1] - v_target[1]) * travel,
        position[2] + v_target[2] * dt + (velocity[2] - v_target[2]) * travel,
    ];
    let v_next = [
        velocity[0] + (v_target[0] - velocity[0]) * lost_frac,
        velocity[1] + (v_target[1] - velocity[1]) * lost_frac,
        velocity[2] + (v_target[2] - velocity[2]) * lost_frac,
    ];
    Ok((p_next, v_next))
}

/// Continuous XYZ extrinsic Euler-angle unwrapping (`R = R_z(z) R_y(y) R_x(x)`)
/// using deterministic `fs_math::det::{atan2, asin}`.
///
/// Evaluates both equivalent XYZ Euler branches `(x, y, z)` and
/// `(x + pi, pi - y, z + pi)` shifted by integer multiples of `2*pi` nearest
/// `prev_euler`, returning the minimum-jump continuous triple whose
/// reconstructed quaternion matches `q` to `< 1e-12`.
pub fn unwrap_euler_xyz(
    q: [f64; 4],
    prev_euler: [f64; 3],
) -> Result<[f64; 3], SweptSolidError> {
    if prev_euler.iter().any(|v| !v.is_finite()) {
        return Err(SweptSolidError::InvalidInput("non-finite prev_euler"));
    }
    let [w, x, y, z] = normalize_quat(q)?;
    // Rotation matrix entries for R = R_z(ez) R_y(ey) R_x(ex).
    let r00 = 1.0 - 2.0 * (y * y + z * z);
    let r10 = 2.0 * (x * y + w * z);
    let r20 = 2.0 * (x * z - w * y);
    let r21 = 2.0 * (y * z + w * x);
    let r22 = 1.0 - 2.0 * (x * x + y * y);
    let r01 = 2.0 * (x * y - w * z);
    let r11 = 1.0 - 2.0 * (x * x + z * z);

    let sy = (-r20).clamp(-1.0, 1.0);
    let ey1 = fs_math::det::asin(sy);
    let cos_ey1 = fs_math::det::cos(ey1);

    let (b1, b2) = if cos_ey1.abs() > 1.0e-7 {
        let ex1 = fs_math::det::atan2(r21, r22);
        let ez1 = fs_math::det::atan2(r10, r00);
        let pi = core::f64::consts::PI;
        ([ex1, ey1, ez1], [ex1 + pi, pi - ey1, ez1 + pi])
    } else {
        // Gimbal lock (`cos(ey) ~ 0`): preserve `prev_euler[0]` continuously
        // and solve `ez` directly from the remaining rotation matrix terms.
        let ex_hold = prev_euler[0];
        let ez_lock = if sy > 0.0 {
            ex_hold + fs_math::det::atan2(-r01, r11)
        } else {
            -ex_hold + fs_math::det::atan2(-r01, r11)
        };
        let triple = [ex_hold, ey1, ez_lock];
        (triple, triple)
    };

    let c1 = wrap_near_triple(b1, prev_euler);
    let c2 = wrap_near_triple(b2, prev_euler);
    let d1 = dist_sq3(c1, prev_euler);
    let d2 = dist_sq3(c2, prev_euler);
    Ok(if d1 <= d2 { c1 } else { c2 })
}

/// Reconstruct a unit quaternion `[w, x, y, z]` from extrinsic XYZ Euler
/// angles (`R = R_z(z) R_y(y) R_x(x)`) using deterministic `fs_math::det::sin_cos`.
#[must_use]
pub fn quat_from_euler_xyz(euler: [f64; 3]) -> [f64; 4] {
    let (sx, cx) = fs_math::det::sin_cos(0.5 * euler[0]);
    let (sy, cy) = fs_math::det::sin_cos(0.5 * euler[1]);
    let (sz, cz) = fs_math::det::sin_cos(0.5 * euler[2]);
    [
        cx * cy * cz + sx * sy * sz,
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
    ]
}

/// Caller-supplied ambient fluid velocity field (`fs-lbm`, `fs-vpm`, or analytic).
pub trait VelocityField: Sync {
    /// Sample ambient fluid velocity `[vx, vy, vz]` [m/s] at world position `p` [m].
    fn sample(&self, position: [f64; 3]) -> [f64; 3];
}

/// Uniform constant ambient fluid velocity field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UniformVelocityField {
    /// Constant velocity `[vx, vy, vz]` [m/s].
    pub velocity: [f64; 3],
}

impl VelocityField for UniformVelocityField {
    fn sample(&self, _position: [f64; 3]) -> [f64; 3] {
        self.velocity
    }
}

/// Per-tracer state carried through [`SweptSolidScene::advance_tracers`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TracerParticle {
    /// Stable canonical particle identifier.
    pub id: u64,
    /// Current world position [m].
    pub position: [f64; 3],
    /// Current world velocity [m/s].
    pub velocity: [f64; 3],
    /// Particle mass [kg] (used for mass-conserving volumetric splatting).
    pub mass: f64,
    /// Stokes aerodynamic relaxation time $\tau > 0$ [s].
    pub stokes_tau: f64,
    /// Last active tick (`ASLEEP_TICK` marks settled/asleep tracers for compaction).
    pub last_tick: i64,
}

/// Classification of one tracer's outcome during a substep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TracerOutcome {
    /// Advanced freely without contacting any solid.
    Free,
    /// Resolved `1..=MAX_TRACER_CONTACTS` moving/static contacts cleanly.
    Collided {
        /// Number of resolved contacts in this substep.
        contacts: u8,
    },
    /// Started slightly embedded inside a solid and recovered along outward normal.
    RecoveredFromEmbed,
    /// Pinched between closing opposing solids (`> MAX_TRACER_CONTACTS` departures);
    /// frozen deterministically at last valid point without NaN or teleportation.
    Trapped,
}

/// Explicit resource and numerical budgets for [`SweptSolidScene`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SweptTransportConfig {
    /// Substep duration $\Delta t > 0$ [s].
    pub dt: f64,
    /// Current discrete substep index (checked against `birth_substep..retire_substep`).
    pub substep: u64,
    /// Effective buoyancy-adjusted gravity `[gx, gy, gz]` [m/s²].
    pub gravity_eff: [f64; 3],
    /// Minimum outward surface standoff skin [m] (backed by ULP separation).
    pub skin: f64,
    /// Hard budget on maximum tracers per call.
    pub max_tracers: usize,
    /// Chunk size for parallel deterministic dispatch.
    pub chunk_size: usize,
    /// Requested worker thread count (clamped to `1..=8`, bit-identical across counts).
    pub num_threads: usize,
}

impl Default for SweptTransportConfig {
    fn default() -> Self {
        Self {
            dt: 1.0 / 60.0,
            substep: 0,
            gravity_eff: [0.0, -9.81, 0.0],
            skin: 1.0e-5,
            max_tracers: 1_000_000,
            chunk_size: 256,
            num_threads: 1,
        }
    }
}

/// Auditable report returned by [`SweptSolidScene::advance_tracers`].
#[derive(Clone, Debug, PartialEq)]
pub struct SweptTransportReport {
    /// Per-tracer outcomes in canonical tracer order.
    pub outcomes: Vec<TracerOutcome>,
    /// Total resolved contact events summed across all tracers.
    pub total_contacts: usize,
    /// Number of tracers classified as [`TracerOutcome::Trapped`].
    pub trapped_count: usize,
    /// Number of tracers recovered from an initial embedded start.
    pub recovered_count: usize,
    /// Explicit authority disclosure: one-way coupled Lagrangian transport is
    /// always `Color::Estimated` (zero back-reaction onto rigid solids).
    pub authority: Color,
    /// Domain-separated BLAKE3 digest of all post-step tracer states and outcomes.
    pub state_digest: ContentHash,
}

/// Compiled swept body stored inside [`SweptSolidScene`].
#[derive(Clone, Debug)]
struct CompiledBody {
    id: u64,
    geom: SweptGeom,
    traj: SubdividedTrajectory,
    swept_aabb: Aabb3,
    swept_slab: Option<OrientedSlab3>,
    is_static: bool,
    birth_substep: u64,
    retire_substep: u64,
    restitution: f64,
    friction: f64,
}

#[derive(Clone, Copy, Debug)]
struct SceneBvhNode {
    aabb: Aabb3,
    slab: Option<OrientedSlab3>,
    escape: usize,
    body_start: usize,
    body_count: usize,
}

/// Preorder skip-BVH over continuous-time swept moving & static rigid solids.
#[derive(Clone, Debug)]
pub struct SweptSolidScene {
    bodies: Vec<CompiledBody>,
    body_order: Vec<usize>,
    nodes: Vec<SceneBvhNode>,
}

impl SweptSolidScene {
    /// Compile a validated continuous-time swept moving-solid scene with
    /// adaptive `<= 15°` SLERP chords, sphere-spin elision, arc-sag AABB
    /// expansion, and preorder skip-BVH with propagated thin-axis slabs.
    pub fn build(
        inputs: &[SweptBodyInput],
        max_bodies: usize,
    ) -> Result<Self, SweptSolidError> {
        if inputs.len() > max_bodies {
            return Err(SweptSolidError::BudgetExceeded {
                resource: "swept_bodies",
                requested: inputs.len(),
                limit: max_bodies,
            });
        }
        let mut bodies = Vec::with_capacity(inputs.len());
        for inp in inputs {
            inp.geom.validate()?;
            if !inp.restitution.is_finite()
                || !(0.0..=1.0).contains(&inp.restitution)
                || !inp.friction.is_finite()
                || !(0.0..=1.0).contains(&inp.friction)
            {
                return Err(SweptSolidError::InvalidInput(
                    "restitution and friction must lie in [0, 1]",
                ));
            }
            let sphere_center = match inp.geom {
                SweptGeom::Sphere { center, .. } => center,
                _ => [0.0; 3],
            };
            let traj = subdivide_rotation_chords(&inp.knots, inp.geom.is_sphere(), sphere_center)?;
            let local_aabb = inp.geom.local_aabb();
            let mut swept_aabb = Aabb3::empty();
            for &pose in &traj.poses {
                swept_aabb = swept_aabb.union(transform_aabb(local_aabb, pose));
            }
            // Arc-sag inflation guarantees spinning blade tips never protrude
            // outside the swept BVH node between SLERP chord endpoints.
            let sag_margin = traj.arc_sag * inp.geom.local_max_radius() + 1.0e-12;
            swept_aabb = swept_aabb.expand(sag_margin);

            // Propagate oriented thin-axis slab for static or pure-translation bodies.
            let swept_slab = if inp.is_static || traj.arc_sag == 0.0 {
                inp.geom.local_thin_slab().map(|ls| {
                    let wn = safe_normalize3(traj.poses[0].rotate_vec(ls.normal), ls.normal);
                    let mut min_p = f64::INFINITY;
                    let mut max_p = f64::NEG_INFINITY;
                    for &pose in &traj.poses {
                        let shift = dot3(wn, pose.position);
                        min_p = min_p.min(ls.min_proj + shift);
                        max_p = max_p.max(ls.max_proj + shift);
                    }
                    OrientedSlab3 {
                        normal: wn,
                        min_proj: min_p - 1.0e-12,
                        max_proj: max_p + 1.0e-12,
                    }
                })
            } else {
                None
            };

            bodies.push(CompiledBody {
                id: inp.id,
                geom: inp.geom.clone(),
                traj,
                swept_aabb,
                swept_slab,
                is_static: inp.is_static,
                birth_substep: inp.birth_substep,
                retire_substep: inp.retire_substep,
                restitution: inp.restitution,
                friction: inp.friction,
            });
        }
        // Canonical deterministic body ordering by ID.
        bodies.sort_by_key(|b| b.id);

        let mut body_order: Vec<usize> = (0..bodies.len()).collect();
        let mut nodes = Vec::new();
        if !bodies.is_empty() {
            build_scene_bvh(&bodies, &mut body_order, 0, bodies.len(), &mut nodes);
        }

        Ok(Self {
            bodies,
            body_order,
            nodes,
        })
    }

    /// Number of compiled bodies in the scene.
    #[must_use]
    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    /// Number of subdivided chords for body with `id`, if present.
    #[must_use]
    pub fn chord_count_for_body(&self, id: u64) -> Option<usize> {
        self.bodies
            .iter()
            .find(|b| b.id == id)
            .map(|b| b.traj.chord_count)
    }

    /// Advance tracers over one substep using analytic exponential Stokes drag
    /// and continuous-time multi-contact swept solid collision resolution.
    ///
    /// Executes deterministically across chunks via `fs_exec::parallel_for_steal`
    /// (clamped to `1..=8` threads per RULE 1.1) with `Cx::checkpoint()` polling,
    /// committing post-step states in strict canonical particle order so results
    /// and BLAKE3 digests are bit-identical across thread counts.
    pub fn advance_tracers<F: VelocityField>(
        &self,
        tracers: &mut [TracerParticle],
        field: &F,
        cfg: &SweptTransportConfig,
        cx: &Cx<'_>,
    ) -> Result<SweptTransportReport, SweptSolidError> {
        cx.checkpoint().map_err(|_| SweptSolidError::Cancelled)?;
        if !cfg.dt.is_finite()
            || cfg.dt <= 0.0
            || !cfg.skin.is_finite()
            || cfg.skin < 0.0
            || cfg.gravity_eff.iter().any(|v| !v.is_finite())
            || cfg.chunk_size == 0
        {
            return Err(SweptSolidError::InvalidInput("invalid SweptTransportConfig"));
        }
        if tracers.len() > cfg.max_tracers {
            return Err(SweptSolidError::BudgetExceeded {
                resource: "tracers",
                requested: tracers.len(),
                limit: cfg.max_tracers,
            });
        }
        for t in tracers.iter() {
            if t.position.iter().any(|v| !v.is_finite())
                || t.velocity.iter().any(|v| !v.is_finite())
                || !t.mass.is_finite()
                || t.mass < 0.0
                || !t.stokes_tau.is_finite()
                || t.stokes_tau <= 0.0
            {
                return Err(SweptSolidError::InvalidInput("invalid TracerParticle state"));
            }
        }

        let n = tracers.len();
        let n_chunks = n.div_ceil(cfg.chunk_size);
        let chunk_slots: Vec<Mutex<Vec<(TracerParticle, TracerOutcome)>>> =
            (0..n_chunks).map(|_| Mutex::new(Vec::new())).collect();
        let cancelled = AtomicBool::new(false);
        let gate = cx.cancel_gate();
        let threads = cfg.num_threads.clamp(1, 8);
        let snapshot: &[TracerParticle] = tracers;

        parallel_for_steal(threads, n_chunks, |_worker, chunk_idx| {
            if cancelled.load(Ordering::Relaxed) || gate.is_requested() {
                cancelled.store(true, Ordering::Relaxed);
                return;
            }
            let start = chunk_idx * cfg.chunk_size;
            let end = (start + cfg.chunk_size).min(n);
            let mut local = Vec::with_capacity(end.saturating_sub(start));
            for (i, &tracer) in snapshot[start..end].iter().enumerate() {
                if i % 64 == 0 && gate.is_requested() {
                    cancelled.store(true, Ordering::Relaxed);
                    return;
                }
                local.push(self.advance_one_tracer(tracer, field, cfg));
            }
            if let Ok(mut guard) = chunk_slots[chunk_idx].lock() {
                *guard = local;
            }
        });

        if cancelled.load(Ordering::Relaxed) || cx.checkpoint().is_err() {
            return Err(SweptSolidError::Cancelled);
        }

        // Commit chunk results in strict canonical particle order (bit-identical across thread counts).
        let mut outcomes = Vec::with_capacity(n);
        let mut total_contacts = 0usize;
        let mut trapped_count = 0usize;
        let mut recovered_count = 0usize;
        for (chunk_idx, slot) in chunk_slots.into_iter().enumerate() {
            let res = slot
                .into_inner()
                .map_err(|_| SweptSolidError::Cancelled)?;
            let start = chunk_idx * cfg.chunk_size;
            for (offset, (updated, outcome)) in res.into_iter().enumerate() {
                tracers[start + offset] = updated;
                match outcome {
                    TracerOutcome::Collided { contacts } => total_contacts += contacts as usize,
                    TracerOutcome::Trapped => trapped_count += 1,
                    TracerOutcome::RecoveredFromEmbed => recovered_count += 1,
                    TracerOutcome::Free => {}
                }
                outcomes.push(outcome);
            }
        }

        let state_digest = compute_transport_digest(tracers, &outcomes);
        Ok(SweptTransportReport {
            outcomes,
            total_contacts,
            trapped_count,
            recovered_count,
            authority: Color::Estimated {
                estimator: "fs-contact::swept_solids::one-way-stokes-transport-v1".to_owned(),
                dispersion: f64::INFINITY,
            },
            state_digest,
        })
    }

    /// Resolve one tracer over `[0, dt]` with local-frame departure tracking,
    /// static-wall pinch guard, and embedded-start recovery.
    fn advance_one_tracer<F: VelocityField>(
        &self,
        mut tracer: TracerParticle,
        field: &F,
        cfg: &SweptTransportConfig,
    ) -> (TracerParticle, TracerOutcome) {
        if tracer.last_tick == ASLEEP_TICK {
            return (tracer, TracerOutcome::Free);
        }
        let u_fluid = field.sample(tracer.position);
        let (mut b, mut vel) = match integrate_stokes_drag_exact(
            tracer.position,
            tracer.velocity,
            u_fluid,
            cfg.gravity_eff,
            tracer.stokes_tau,
            cfg.dt,
        ) {
            Ok(pair) => pair,
            Err(_) => return (tracer, TracerOutcome::Trapped),
        };

        let mut a = tracer.position;
        let mut time = 0.0_f64;
        let mut departures: [(usize, [f64; 3]); MAX_TRACER_CONTACTS] =
            [(usize::MAX, [0.0; 3]); MAX_TRACER_CONTACTS];
        let mut dep_len = 0usize;
        let mut contacts: u8 = 0;
        let mut recovered = false;

        for _step in 0..=MAX_TRACER_CONTACTS {
            let hit_opt = self.sweep_segment(
                a,
                b,
                time,
                cfg.substep,
                &departures[..dep_len],
                false,
            );
            let Some(hit) = hit_opt else {
                // Free flight from `a` to `b`.
                tracer.position = b;
                tracer.velocity = vel;
                let outcome = if recovered {
                    TracerOutcome::RecoveredFromEmbed
                } else if contacts > 0 {
                    TracerOutcome::Collided { contacts }
                } else {
                    TracerOutcome::Free
                };
                return (tracer, outcome);
            };

            if dep_len >= MAX_TRACER_CONTACTS {
                // Pinched between closing opposing solids: freeze deterministically.
                tracer.position = a;
                tracer.velocity = [0.0; 3];
                return (tracer, TracerOutcome::Trapped);
            }

            let body = &self.bodies[hit.body_idx];

            // Embedded start recovery (`hit.fraction == 0.0`): reverse-cast
            // from outside the local AABB back toward the embedded point.
            if hit.global_fraction <= 1.0e-12 && contacts == 0 && !hit.from_departure {
                let diag = body.geom.local_aabb().diagonal();
                let hint_n = body.geom.outward_normal_hint(hit.local_point);
                let outside = add3(hit.local_point, scale3(hint_n, diag + 1.0e-3));
                let recover_pose = sample_body_pose(body, time);
                let (rec_local, rec_n_local) =
                    if let Some(rev) = body.geom.raycast_local(outside, hit.local_point, 1.0) {
                        (rev.point, rev.normal)
                    } else {
                        (hit.local_point, hint_n)
                    };
                let rec_world = recover_pose.to_world(rec_local);
                let rec_n_world = safe_normalize3(recover_pose.rotate_vec(rec_n_local), [0.0, 1.0, 0.0]);
                let pushed = separated(rec_world, rec_n_world, cfg.skin);
                a = pushed;
                b = add3(pushed, sub3(b, rec_world));
                let vn = dot3(vel, rec_n_world);
                if vn < 0.0 {
                    vel = sub3(vel, scale3(rec_n_world, vn));
                }
                recovered = true;
                departures[dep_len] = (
                    hit.body_idx,
                    separated(rec_local, rec_n_local, cfg.skin),
                );
                dep_len += 1;
                continue;
            }

            let hit_time = (time + (1.0 - time) * hit.global_fraction).clamp(0.0, 1.0);
            let pose_hit = sample_body_pose(body, hit_time);
            let pose_end = *body.traj.poses.last().unwrap();

            // Wall velocity at contact point from finite pose chord over dt.
            let v_wall = body_point_velocity(body, hit.local_point, hit_time, cfg.dt);
            let n_world = safe_normalize3(pose_hit.rotate_vec(hit.local_normal), [0.0, 1.0, 0.0]);
            let p_world = pose_hit.to_world(hit.local_point);

            // Project velocity relative to moving solid wall independently of displacement.
            let v_rel = sub3(vel, v_wall);
            let vn_rel = dot3(v_rel, n_world);
            if vn_rel < 0.0 {
                let v_n_part = scale3(n_world, vn_rel);
                let v_t_part = sub3(v_rel, v_n_part);
                let v_rel_after = add3(
                    scale3(v_t_part, 1.0 - body.friction),
                    scale3(v_n_part, -body.restitution),
                );
                vel = add3(v_wall, v_rel_after);
            }

            // Remaining displacement from hit point toward end-of-step position:
            // push off surface via ULP-safe separation and project out inward component.
            let rem_disp = sub3(b, p_world);
            let n_end = safe_normalize3(pose_end.rotate_vec(hit.local_normal), n_world);
            let mut next_a = separated(p_world, n_world, cfg.skin);
            let rem_n = dot3(rem_disp, n_world);
            let proj_rem = if rem_n < 0.0 {
                sub3(rem_disp, scale3(n_world, (1.0 + body.restitution) * rem_n))
            } else {
                rem_disp
            };
            // Account for moving solid surface carry to end-of-substep pose.
            let carry = sub3(pose_end.to_world(hit.local_point), p_world);
            let mut next_b = separated(add3(next_a, add3(scale3(proj_rem, 1.0 - 0.5 * body.friction), carry)), n_end, cfg.skin);

            // Static-wall pinch guard: when a dynamic moving solid pushes the
            // tracer from `a` toward `next_b`, cast against static bodies and
            // clamp strictly before any blocking static wall.
            if !body.is_static {
                if let Some(static_hit) = self.sweep_segment(
                    a,
                    next_b,
                    hit_time,
                    cfg.substep,
                    &[],
                    true,
                ) {
                    let s_body = &self.bodies[static_hit.body_idx];
                    let s_pose = sample_body_pose(s_body, hit_time);
                    let s_n = safe_normalize3(
                        s_pose.rotate_vec(static_hit.local_normal),
                        [0.0, 1.0, 0.0],
                    );
                    let s_p = s_pose.to_world(static_hit.local_point);
                    let retreated = separated(s_p, s_n, cfg.skin);
                    if dot3(sub3(retreated, s_p), s_n) > 0.0 {
                        next_a = retreated;
                        let s_rem = sub3(next_b, retreated);
                        let s_rn = dot3(s_rem, s_n);
                        let slide = if s_rn < 0.0 {
                            sub3(s_rem, scale3(s_n, s_rn))
                        } else {
                            s_rem
                        };
                        next_b = separated(add3(retreated, slide), s_n, cfg.skin);
                    } else {
                        // Retreat rounded onto the static plane: stay safely at `a`.
                        next_a = a;
                        next_b = a;
                    }
                    let vn_s = dot3(vel, s_n);
                    if vn_s < 0.0 {
                        vel = sub3(vel, scale3(s_n, vn_s));
                    }
                }
            }

            let dep_local = separated(hit.local_point, hit.local_normal, cfg.skin);
            departures[dep_len] = (hit.body_idx, dep_local);
            dep_len += 1;
            contacts = contacts.saturating_add(1);
            a = next_a;
            b = next_b;
            time = hit_time;
        }

        tracer.position = a;
        tracer.velocity = [0.0; 3];
        (tracer, TracerOutcome::Trapped)
    }

    /// Sweep segment `a -> b` over normalized substep time `[time, 1]` against
    /// all active bodies (or static-only bodies when `static_only == true`).
    fn sweep_segment(
        &self,
        a: [f64; 3],
        b: [f64; 3],
        time: f64,
        substep: u64,
        departures: &[(usize, [f64; 3])],
        static_only: bool,
    ) -> Option<SweepHit> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut best: Option<SweepHit> = None;
        let mut best_frac = 1.0_f64;
        let mut idx = 0usize;

        while idx < self.nodes.len() {
            let node = &self.nodes[idx];
            if !node.aabb.intersects_segment(a, b, best_frac) {
                idx = node.escape;
                continue;
            }
            if let Some(slab) = node.slab {
                if !slab.intersects_segment(a, b, best_frac) {
                    idx = node.escape;
                    continue;
                }
            }
            if node.body_count > 0 {
                for &body_idx in &self.body_order[node.body_start..node.body_start + node.body_count]
                {
                    let body = &self.bodies[body_idx];
                    if substep < body.birth_substep || substep >= body.retire_substep {
                        continue;
                    }
                    if static_only && !body.is_static {
                        continue;
                    }
                    if !body.swept_aabb.intersects_segment(a, b, best_frac) {
                        continue;
                    }
                    if let Some(slab) = body.swept_slab {
                        if !slab.intersects_segment(a, b, best_frac) {
                            continue;
                        }
                    }

                    // Check if body already appears in local departure stack (most recent match).
                    let dep_local = departures
                        .iter()
                        .rev()
                        .find(|&&(bi, _)| bi == body_idx)
                        .map(|&(_, lp)| lp);

                    if let Some(hit) =
                        sweep_against_body(body, body_idx, a, b, time, dep_local, best_frac)
                    {
                        if hit.global_fraction < best_frac
                            || (hit.global_fraction == best_frac
                                && best.is_some_and(|prev| body.id < self.bodies[prev.body_idx].id))
                        {
                            best_frac = hit.global_fraction;
                            best = Some(hit);
                        }
                    }
                }
            }
            idx += 1;
        }
        best
    }
}

#[derive(Clone, Copy, Debug)]
struct SweepHit {
    body_idx: usize,
    /// Fraction along remaining segment `a -> b` (`[0, 1]`).
    global_fraction: f64,
    local_point: [f64; 3],
    local_normal: [f64; 3],
    from_departure: bool,
}

fn sweep_against_body(
    body: &CompiledBody,
    body_idx: usize,
    a: [f64; 3],
    b: [f64; 3],
    time: f64,
    dep_local: Option<[f64; 3]>,
    best_frac: f64,
) -> Option<SweepHit> {
    let steps = body.traj.chord_count;
    let steps_f = steps as f64;
    let rem_time = (1.0 - time).max(1.0e-15);

    if let Some(start_local) = dep_local {
        // Already departed from this body: sweep remaining displacement in its
        // final local contact frame (`first = steps - 1`) without re-embedding.
        let end_pose = body.traj.poses[steps];
        let end_local = end_pose.to_local(b);
        let hit = body.geom.raycast_local(start_local, end_local, best_frac)?;
        return Some(SweepHit {
            body_idx,
            global_fraction: hit.fraction,
            local_point: hit.point,
            local_normal: hit.normal,
            from_departure: true,
        });
    }

    let scaled = (time * steps_f).clamp(0.0, steps_f);
    let first = (scaled.floor() as usize).min(steps - 1);
    let local_t0 = (scaled - first as f64).clamp(0.0, 1.0);
    let mut prev_local = lerp3(
        body.traj.poses[first].to_local(a),
        body.traj.poses[first + 1].to_local(a),
        local_t0,
    );
    let mut seg_u0 = 0.0_f64;

    for k in first..steps {
        let chord_t_end = (k + 1) as f64 / steps_f;
        let seg_u1 = ((chord_t_end - time) / rem_time).clamp(seg_u0, 1.0);
        let world_p1 = lerp3(a, b, seg_u1);
        let next_local = body.traj.poses[k + 1].to_local(world_p1);

        if seg_u0 >= best_frac {
            break;
        }
        let du = seg_u1 - seg_u0;
        let max_local_t = if du > 1.0e-15 {
            ((best_frac - seg_u0) / du).clamp(0.0, 1.0)
        } else {
            1.0
        };
        if let Some(hit) = body.geom.raycast_local(prev_local, next_local, max_local_t) {
            let global_fraction = (seg_u0 + du * hit.fraction).clamp(0.0, 1.0);
            if global_fraction <= best_frac {
                return Some(SweepHit {
                    body_idx,
                    global_fraction,
                    local_point: hit.point,
                    local_normal: hit.normal,
                    from_departure: false,
                });
            }
        }
        prev_local = next_local;
        seg_u0 = seg_u1;
    }

    None
}

/// Zero-allocation in-place compaction removing settled/asleep tracers
/// (`last_tick == ASLEEP_TICK`) while preserving canonical particle order.
pub fn compact_active_tracers(tracers: &mut Vec<TracerParticle>) -> usize {
    let before = tracers.len();
    tracers.retain(|t| t.last_tick != ASLEEP_TICK);
    before - tracers.len()
}

/// Mass-conserving sparse 8³-tile compact quartic density splat grid
/// matching `FlatVdbGrid` canonical `(z, y, x)` tile coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct QuarticDensityGrid3 {
    voxel_size: f64,
    voxels: BTreeMap<[i32; 3], f64>,
    max_voxels: usize,
}

impl QuarticDensityGrid3 {
    /// Construct an empty sparse density grid with voxel spacing `voxel_size > 0`
    /// and explicit hard voxel budget `max_voxels`.
    pub fn new(voxel_size: f64, max_voxels: usize) -> Result<Self, SweptSolidError> {
        if !voxel_size.is_finite() || voxel_size <= 0.0 {
            return Err(SweptSolidError::InvalidInput("voxel_size must be positive and finite"));
        }
        Ok(Self {
            voxel_size,
            voxels: BTreeMap::new(),
            max_voxels,
        })
    }

    /// Splat active tracer masses conservatively using a compact normalized
    /// 3-D quartic kernel $(1 - r^2)^2$ over a $3 \times 3 \times 3$ stencil.
    ///
    /// Sum of deposited voxel masses equals the sum of active tracer masses to
    /// machine precision (`< 1e-12`).
    pub fn splat_tracers(
        &mut self,
        tracers: &[TracerParticle],
        cx: &Cx<'_>,
    ) -> Result<f64, SweptSolidError> {
        let inv_h = 1.0 / self.voxel_size;
        let mut total_deposited = 0.0_f64;
        for (idx, t) in tracers.iter().enumerate() {
            if idx % 256 == 0 {
                cx.checkpoint().map_err(|_| SweptSolidError::Cancelled)?;
            }
            if t.last_tick == ASLEEP_TICK || t.mass == 0.0 {
                continue;
            }
            let gx = t.position[0] * inv_h;
            let gy = t.position[1] * inv_h;
            let gz = t.position[2] * inv_h;
            if !gx.is_finite()
                || !gy.is_finite()
                || !gz.is_finite()
                || gx.abs() >= 1.0e9
                || gy.abs() >= 1.0e9
                || gz.abs() >= 1.0e9
            {
                return Err(SweptSolidError::InvalidInput("tracer coordinate exceeds splat domain"));
            }
            let cx_i = gx.floor() as i32;
            let cy_i = gy.floor() as i32;
            let cz_i = gz.floor() as i32;
            let fx = gx - cx_i as f64;
            let fy = gy - cy_i as f64;
            let fz = gz - cz_i as f64;

            let wx = quartic_weights_1d(fx);
            let wy = quartic_weights_1d(fy);
            let wz = quartic_weights_1d(fz);

            for dz in -1..=1_i32 {
                let wz_v = wz[(dz + 1) as usize];
                for dy in -1..=1_i32 {
                    let wyz = wz_v * wy[(dy + 1) as usize];
                    for dx in -1..=1_i32 {
                        let w = wyz * wx[(dx + 1) as usize];
                        if w <= 0.0 {
                            continue;
                        }
                        let key = [cz_i + dz, cy_i + dy, cx_i + dx];
                        if !self.voxels.contains_key(&key) && self.voxels.len() >= self.max_voxels {
                            return Err(SweptSolidError::BudgetExceeded {
                                resource: "splat_voxels",
                                requested: self.voxels.len() + 1,
                                limit: self.max_voxels,
                            });
                        }
                        *self.voxels.entry(key).or_insert(0.0) += t.mass * w;
                    }
                }
            }
            total_deposited += t.mass;
        }
        Ok(total_deposited)
    }

    /// Total mass stored across all active voxels.
    #[must_use]
    pub fn total_mass(&self) -> f64 {
        self.voxels.values().copied().sum()
    }

    /// Number of occupied voxels.
    #[must_use]
    pub fn active_voxel_count(&self) -> usize {
        self.voxels.len()
    }

    /// Deterministic BLAKE3 digest of the sparse density grid.
    #[must_use]
    pub fn digest(&self) -> ContentHash {
        let mut buf = Vec::with_capacity(16 + self.voxels.len() * 20);
        buf.extend_from_slice(&self.voxel_size.to_bits().to_le_bytes());
        buf.extend_from_slice(&(self.voxels.len() as u64).to_le_bytes());
        for (&[z, y, x], &val) in &self.voxels {
            buf.extend_from_slice(&z.to_le_bytes());
            buf.extend_from_slice(&y.to_le_bytes());
            buf.extend_from_slice(&x.to_le_bytes());
            buf.extend_from_slice(&val.to_bits().to_le_bytes());
        }
        hash_domain("fs-contact::swept_solids::QuarticDensityGrid3::v1", &buf)
    }
}

fn quartic_weights_1d(f: f64) -> [f64; 3] {
    // Support radius R = 1.5 voxels around fractional offset f in [0, 1).
    let d0 = (f + 1.0) / 1.5;
    let d1 = f / 1.5;
    let d2 = (1.0 - f) / 1.5;
    let k = |r: f64| {
        if r >= 1.0 {
            0.0
        } else {
            let t = 1.0 - r * r;
            t * t
        }
    };
    let raw = [k(d0), k(d1), k(d2)];
    let sum = raw[0] + raw[1] + raw[2];
    let inv = if sum > 0.0 { 1.0 / sum } else { 1.0 };
    [raw[0] * inv, raw[1] * inv, raw[2] * inv]
}

// ============================================================================
// Exact-volume watertight Plücker ray-triangle & primitive intersectors
// ============================================================================

/// Watertight exact-volume Plücker segment-triangle intersector.
///
/// Computes the three edge-plane signed volumes directly in shifted coordinates
/// `p0 = v0 - a`, `p1 = v1 - a`, `p2 = v2 - a` with `d = b - a`:
/// `u = (p1 × p2) · d`, `v = (p2 × p0) · d`, `w = (p0 × p1) · d`.
/// Any shared edge between adjacent triangles evaluates the identical oriented
/// determinant up to sign, preventing ray leaks along grazing interior edges.
fn ray_triangle_exact_volume(
    a: [f64; 3],
    b: [f64; 3],
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
    max_t: f64,
) -> Option<LocalRayHit> {
    let d = sub3(b, a);
    let p0 = sub3(v0, a);
    let p1 = sub3(v1, a);
    let p2 = sub3(v2, a);

    // Signed tetrahedral volumes (Plücker edge tests).
    let u = dot3(cross3(p1, p2), d);
    let v = dot3(cross3(p2, p0), d);
    let w = dot3(cross3(p0, p1), d);

    let all_pos = u >= 0.0 && v >= 0.0 && w >= 0.0;
    let all_neg = u <= 0.0 && v <= 0.0 && w <= 0.0;
    if !all_pos && !all_neg {
        return None;
    }
    let det = u + v + w;
    if det.abs() <= 1.0e-30 {
        return None;
    }

    let n_raw = cross3(sub3(v1, v0), sub3(v2, v0));
    let n_len = norm3(n_raw);
    if n_len <= 1.0e-30 {
        return None;
    }
    // Plane equation: n_raw · (a + t*d - v0) = 0 => t = (n_raw · p0) / (n_raw · d).
    let denom = dot3(n_raw, d);
    if denom.abs() <= 1.0e-30 {
        return None;
    }
    let t = dot3(n_raw, p0) / denom;
    if !(0.0..=max_t).contains(&t) {
        return None;
    }
    let inv_n = 1.0 / n_len;
    let mut normal = scale3(n_raw, inv_n);
    // Orient normal against incoming ray direction so tracer pushes outward.
    if dot3(normal, d) > 0.0 {
        normal = scale3(normal, -1.0);
    }
    Some(LocalRayHit {
        fraction: t,
        point: lerp3(a, b, t),
        normal,
    })
}

fn raycast_sphere(
    a: [f64; 3],
    b: [f64; 3],
    center: [f64; 3],
    radius: f64,
    max_t: f64,
) -> Option<LocalRayHit> {
    let m = sub3(a, center);
    let d = sub3(b, a);
    let r2 = radius * radius;
    let c = dot3(m, m) - r2;
    if c <= 0.0 {
        let n = safe_normalize3(m, [0.0, 1.0, 0.0]);
        return Some(LocalRayHit {
            fraction: 0.0,
            point: a,
            normal: n,
        });
    }
    let aa = dot3(d, d);
    if aa <= 1.0e-30 {
        return None;
    }
    let bb = dot3(m, d);
    if bb > 0.0 {
        return None;
    }
    let disc = bb * bb - aa * c;
    if disc < 0.0 {
        return None;
    }
    let t = (-bb - fs_math::det::sqrt(disc)) / aa;
    if !(0.0..=max_t).contains(&t) {
        return None;
    }
    let p = lerp3(a, b, t);
    let n = safe_normalize3(sub3(p, center), [0.0, 1.0, 0.0]);
    Some(LocalRayHit {
        fraction: t,
        point: p,
        normal: n,
    })
}

fn raycast_box(
    a: [f64; 3],
    b: [f64; 3],
    h: [f64; 3],
    max_t: f64,
) -> Option<LocalRayHit> {
    // Embedded start check.
    if a[0].abs() <= h[0] && a[1].abs() <= h[1] && a[2].abs() <= h[2] {
        let geom = SweptGeom::OrientedBox { half_extents: h };
        return Some(LocalRayHit {
            fraction: 0.0,
            point: a,
            normal: geom.outward_normal_hint(a),
        });
    }
    let d = sub3(b, a);
    let mut tmin = 0.0_f64;
    let mut tmax = max_t;
    let mut hit_axis = 0usize;
    let mut hit_sign = 1.0_f64;

    for axis in 0..3 {
        if d[axis].abs() <= 1.0e-30 {
            if a[axis] < -h[axis] || a[axis] > h[axis] {
                return None;
            }
        } else {
            let inv = 1.0 / d[axis];
            let mut t0 = (-h[axis] - a[axis]) * inv;
            let mut t1 = (h[axis] - a[axis]) * inv;
            let mut s = -1.0_f64;
            if t0 > t1 {
                core::mem::swap(&mut t0, &mut t1);
                s = 1.0;
            }
            if t0 > tmin {
                tmin = t0;
                hit_axis = axis;
                hit_sign = s;
            }
            tmax = tmax.min(t1);
            if tmin > tmax {
                return None;
            }
        }
    }
    if !(0.0..=max_t).contains(&tmin) {
        return None;
    }
    let mut n = [0.0; 3];
    n[hit_axis] = hit_sign;
    Some(LocalRayHit {
        fraction: tmin,
        point: lerp3(a, b, tmin),
        normal: n,
    })
}

fn raycast_capsule(
    a: [f64; 3],
    b: [f64; 3],
    p0: [f64; 3],
    p1: [f64; 3],
    radius: f64,
    max_t: f64,
) -> Option<LocalRayHit> {
    let seg = sub3(p1, p0);
    let seg_len2 = dot3(seg, seg);
    if seg_len2 <= 1.0e-24 {
        return raycast_sphere(a, b, p0, radius, max_t);
    }
    let d = sub3(b, a);
    let m = sub3(a, p0);

    // Check embedded start.
    let s0 = (dot3(m, seg) / seg_len2).clamp(0.0, 1.0);
    let c0 = lerp3(p0, p1, s0);
    if dist_sq3(a, c0) <= radius * radius {
        return Some(LocalRayHit {
            fraction: 0.0,
            point: a,
            normal: safe_normalize3(sub3(a, c0), [0.0, 1.0, 0.0]),
        });
    }

    let mut best: Option<LocalRayHit> = None;
    let mut best_t = max_t;

    // 1. Infinite cylinder lateral intersection, clamped to s in [0, 1].
    let md = dot3(m, seg);
    let dd = dot3(d, seg);
    let nn = seg_len2;
    let k_a = nn * dot3(d, d) - dd * dd;
    let k_b = nn * dot3(m, d) - md * dd;
    let k_c = nn * (dot3(m, m) - radius * radius) - md * md;
    if k_a > 1.0e-30 {
        let disc = k_b * k_b - k_a * k_c;
        if disc >= 0.0 {
            let t = (-k_b - fs_math::det::sqrt(disc)) / k_a;
            if (0.0..=best_t).contains(&t) {
                let s = (md + t * dd) / nn;
                if (0.0..=1.0).contains(&s) {
                    let pt = lerp3(a, b, t);
                    let axis_pt = lerp3(p0, p1, s);
                    best_t = t;
                    best = Some(LocalRayHit {
                        fraction: t,
                        point: pt,
                        normal: safe_normalize3(sub3(pt, axis_pt), [0.0, 1.0, 0.0]),
                    });
                }
            }
        }
    }

    // 2. Two hemispherical end-caps.
    for &cap in &[p0, p1] {
        if let Some(h) = raycast_sphere(a, b, cap, radius, best_t) {
            if h.fraction < best_t {
                best_t = h.fraction;
                best = Some(h);
            }
        }
    }
    best
}

// ============================================================================
// Preorder Escape-Index BVH Builders (Triangles & Swept Bodies)
// ============================================================================

fn build_tri_bvh(
    vertices: &[[f64; 3]],
    triangles: &[[usize; 3]],
    order: &mut [usize],
    start: usize,
    end: usize,
    nodes: &mut Vec<TriBvhNode>,
) -> usize {
    let node_idx = nodes.len();
    let mut aabb = Aabb3::empty();
    let mut slab: Option<OrientedSlab3> = None;
    let mut slab_valid = true;

    for &ti in &order[start..end] {
        let [i0, i1, i2] = triangles[ti];
        let (v0, v1, v2) = (vertices[i0], vertices[i1], vertices[i2]);
        aabb = aabb.union(Aabb3::from_point(v0));
        aabb = aabb.union(Aabb3::from_point(v1));
        aabb = aabb.union(Aabb3::from_point(v2));
        if slab_valid {
            let n_raw = cross3(sub3(v1, v0), sub3(v2, v0));
            let n_len = norm3(n_raw);
            if n_len > 1.0e-18 {
                let n = scale3(n_raw, 1.0 / n_len);
                let p = dot3(n, v0);
                let tri_slab = OrientedSlab3 {
                    normal: n,
                    min_proj: p - 1.0e-12,
                    max_proj: p + 1.0e-12,
                };
                match slab {
                    None => slab = Some(tri_slab),
                    Some(prev) => {
                        slab = OrientedSlab3::merge_collinear(Some(prev), Some(tri_slab));
                        if slab.is_none() {
                            slab_valid = false;
                        }
                    }
                }
            }
        }
    }

    let count = end - start;
    if count <= 4 {
        nodes.push(TriBvhNode {
            aabb,
            slab,
            escape: node_idx + 1,
            tri_start: start,
            tri_count: count,
        });
        return node_idx;
    }

    let span = sub3(aabb.max, aabb.min);
    let mut axis = 0usize;
    if span[1] > span[axis] {
        axis = 1;
    }
    if span[2] > span[axis] {
        axis = 2;
    }

    order[start..end].sort_by(|&a_i, &b_i| {
        let ca = tri_centroid(vertices, triangles[a_i])[axis];
        let cb = tri_centroid(vertices, triangles[b_i])[axis];
        ca.total_cmp(&cb).then_with(|| a_i.cmp(&b_i))
    });
    let mid = start + count / 2;

    nodes.push(TriBvhNode {
        aabb,
        slab,
        escape: 0,
        tri_start: usize::MAX,
        tri_count: 0,
    });
    build_tri_bvh(vertices, triangles, order, start, mid, nodes);
    build_tri_bvh(vertices, triangles, order, mid, end, nodes);
    let escape = nodes.len();
    nodes[node_idx].escape = escape;
    node_idx
}

fn build_scene_bvh(
    bodies: &[CompiledBody],
    order: &mut [usize],
    start: usize,
    end: usize,
    nodes: &mut Vec<SceneBvhNode>,
) -> usize {
    let node_idx = nodes.len();
    let mut aabb = Aabb3::empty();
    let mut slab: Option<OrientedSlab3> = None;
    let mut first_slab = true;
    for &bi in &order[start..end] {
        aabb = aabb.union(bodies[bi].swept_aabb);
        if first_slab {
            slab = bodies[bi].swept_slab;
            first_slab = false;
        } else {
            slab = OrientedSlab3::merge_collinear(slab, bodies[bi].swept_slab);
        }
    }

    let count = end - start;
    if count <= 2 {
        nodes.push(SceneBvhNode {
            aabb,
            slab,
            escape: node_idx + 1,
            body_start: start,
            body_count: count,
        });
        return node_idx;
    }

    let span = sub3(aabb.max, aabb.min);
    let mut axis = 0usize;
    if span[1] > span[axis] {
        axis = 1;
    }
    if span[2] > span[axis] {
        axis = 2;
    }

    order[start..end].sort_by(|&a_i, &b_i| {
        let ca = bodies[a_i].swept_aabb.center()[axis];
        let cb = bodies[b_i].swept_aabb.center()[axis];
        ca.total_cmp(&cb).then_with(|| bodies[a_i].id.cmp(&bodies[b_i].id))
    });
    let mid = start + count / 2;

    nodes.push(SceneBvhNode {
        aabb,
        slab,
        escape: 0,
        body_start: usize::MAX,
        body_count: 0,
    });
    build_scene_bvh(bodies, order, start, mid, nodes);
    build_scene_bvh(bodies, order, mid, end, nodes);
    let escape = nodes.len();
    nodes[node_idx].escape = escape;
    node_idx
}

// ============================================================================
// Pure deterministic vector, quaternion, AABB, and digest helpers
// ============================================================================

fn sample_body_pose(body: &CompiledBody, time: f64) -> RigidPose3 {
    let steps = body.traj.chord_count;
    let scaled = (time.clamp(0.0, 1.0)) * steps as f64;
    let k = (scaled.floor() as usize).min(steps - 1);
    let frac = (scaled - k as f64).clamp(0.0, 1.0);
    body.traj.poses[k].slerp(body.traj.poses[k + 1], frac)
}

fn body_point_velocity(body: &CompiledBody, local_pt: [f64; 3], time: f64, dt: f64) -> [f64; 3] {
    if body.is_static || dt <= 0.0 {
        return [0.0; 3];
    }
    let steps = body.traj.chord_count;
    let scaled = (time.clamp(0.0, 1.0)) * steps as f64;
    let k = (scaled.floor() as usize).min(steps - 1);
    let p0 = body.traj.poses[k].to_world(local_pt);
    let p1 = body.traj.poses[k + 1].to_world(local_pt);
    let chord_dt = dt / steps as f64;
    scale3(sub3(p1, p0), 1.0 / chord_dt)
}

fn transform_aabb(local: Aabb3, pose: RigidPose3) -> Aabb3 {
    let mut out = Aabb3::empty();
    for sx in 0..2 {
        let x = if sx == 0 { local.min[0] } else { local.max[0] };
        for sy in 0..2 {
            let y = if sy == 0 { local.min[1] } else { local.max[1] };
            for sz in 0..2 {
                let z = if sz == 0 { local.min[2] } else { local.max[2] };
                out = out.union(Aabb3::from_point(pose.to_world([x, y, z])));
            }
        }
    }
    out
}

fn tri_centroid(vertices: &[[f64; 3]], tri: [usize; 3]) -> [f64; 3] {
    let a = vertices[tri[0]];
    let b = vertices[tri[1]];
    let c = vertices[tri[2]];
    [
        (a[0] + b[0] + c[0]) / 3.0,
        (a[1] + b[1] + c[1]) / 3.0,
        (a[2] + b[2] + c[2]) / 3.0,
    ]
}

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
fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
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
fn dist_sq3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = sub3(a, b);
    dot3(d, d)
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    fs_math::det::sqrt(dot3(a, a))
}

#[inline]
fn safe_normalize3(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let n = norm3(v);
    if n > 1.0e-30 && n.is_finite() {
        scale3(v, 1.0 / n)
    } else {
        fallback
    }
}

#[inline]
fn quat_dot(a: [f64; 4], b: [f64; 4]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

#[inline]
fn quat_neg(q: [f64; 4]) -> [f64; 4] {
    [-q[0], -q[1], -q[2], -q[3]]
}

#[inline]
fn quat_conj(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

fn normalize_quat(q: [f64; 4]) -> Result<[f64; 4], SweptSolidError> {
    let n2 = quat_dot(q, q);
    if !n2.is_finite() || n2 <= 1.0e-30 {
        return Err(SweptSolidError::InvalidInput("zero or non-finite quaternion"));
    }
    let inv = 1.0 / fs_math::det::sqrt(n2);
    Ok([q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv])
}

#[inline]
fn quat_rotate(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [q[1], q[2], q[3]];
    let t = scale3(cross3(u, v), 2.0);
    add3(add3(v, scale3(t, q[0])), cross3(u, t))
}

fn quat_slerp(q0: [f64; 4], mut q1: [f64; 4], t: f64) -> [f64; 4] {
    let mut dot = quat_dot(q0, q1);
    if dot < 0.0 {
        q1 = quat_neg(q1);
        dot = -dot;
    }
    if dot > 0.999_999_9 {
        let raw = [
            q0[0] + (q1[0] - q0[0]) * t,
            q0[1] + (q1[1] - q0[1]) * t,
            q0[2] + (q1[2] - q0[2]) * t,
            q0[3] + (q1[3] - q0[3]) * t,
        ];
        let inv = 1.0 / fs_math::det::sqrt(quat_dot(raw, raw));
        return [raw[0] * inv, raw[1] * inv, raw[2] * inv, raw[3] * inv];
    }
    let theta = fs_math::det::acos(dot.clamp(-1.0, 1.0));
    let inv_sin = 1.0 / fs_math::det::sin(theta);
    let w0 = fs_math::det::sin((1.0 - t) * theta) * inv_sin;
    let w1 = fs_math::det::sin(t * theta) * inv_sin;
    [
        w0 * q0[0] + w1 * q1[0],
        w0 * q0[1] + w1 * q1[1],
        w0 * q0[2] + w1 * q1[2],
        w0 * q0[3] + w1 * q1[3],
    ]
}

fn wrap_near_angle(angle: f64, reference: f64) -> f64 {
    let tau = core::f64::consts::TAU;
    let k = ((reference - angle) / tau).round();
    angle + k * tau
}

fn wrap_near_triple(triple: [f64; 3], reference: [f64; 3]) -> [f64; 3] {
    [
        wrap_near_angle(triple[0], reference[0]),
        wrap_near_angle(triple[1], reference[1]),
        wrap_near_angle(triple[2], reference[2]),
    ]
}

fn compute_transport_digest(
    tracers: &[TracerParticle],
    outcomes: &[TracerOutcome],
) -> ContentHash {
    let mut buf = Vec::with_capacity(16 + tracers.len() * 64);
    buf.extend_from_slice(&(tracers.len() as u64).to_le_bytes());
    for (t, &o) in tracers.iter().zip(outcomes.iter()) {
        buf.extend_from_slice(&t.id.to_le_bytes());
        for &c in &t.position {
            buf.extend_from_slice(&c.to_bits().to_le_bytes());
        }
        for &c in &t.velocity {
            buf.extend_from_slice(&c.to_bits().to_le_bytes());
        }
        buf.extend_from_slice(&t.mass.to_bits().to_le_bytes());
        buf.extend_from_slice(&t.last_tick.to_le_bytes());
        match o {
            TracerOutcome::Free => buf.extend_from_slice(&[0, 0]),
            TracerOutcome::Collided { contacts } => buf.extend_from_slice(&[1, contacts]),
            TracerOutcome::RecoveredFromEmbed => buf.extend_from_slice(&[2, 0]),
            TracerOutcome::Trapped => buf.extend_from_slice(&[3, 0]),
        }
    }
    hash_domain(TRANSPORT_DIGEST_DOMAIN, &buf)
}
