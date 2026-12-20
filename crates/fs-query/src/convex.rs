//! Convex support machinery with certified separation enclosures
//! (bead rjnd, E1 query upgrades, part 2).
//!
//! [`ConvexSupportMap`] presents a compact convex set through its
//! support function; [`convex_separation`] runs a deterministic
//! Frank-Wolfe descent on the Minkowski difference and returns a
//! rigorous `[lo, hi]` enclosure of the Euclidean distance between the
//! two sets. Both bounds are certificates:
//!
//! - the UPPER bound is the outward-rounded norm of an actual
//!   difference of support points (a realized point of `A ⊖ B`),
//!   inflated by both shapes' declared support slack;
//! - the LOWER bound is the outward-rounded support-plane separation
//!   `-h_{A⊖B}(-d) = min_A d·x - max_B d·y` for the best certified
//!   direction found, deflated by the slacks and clamped at zero.
//!
//! Every iterate keeps both bounds valid, so an early stop (iteration
//! cap, slow nonsmooth convergence) yields a WIDE enclosure, never a
//! wrong one. A separation bracket containing zero still proves no
//! overlap; [`crate::convex_penetration_depth`] is a separate route that
//! requires a strictly positive common-ball witness.

use crate::{ContactInflation, QueryError};
use fs_exec::Cx;
use fs_geom::{Aabb, Point3, Vec3};

/// Default Frank-Wolfe iteration budget: enough for smooth shapes to
/// close the gap to rounding scale, while nonsmooth (polytope) pairs
/// honestly report the `1/k`-rate residual width instead of spinning.
pub const CONVEX_SEPARATION_DEFAULT_ITERATIONS: u32 = 256;

/// Hard iteration ceiling (work bound, not an accuracy promise).
pub const CONVEX_SEPARATION_MAX_ITERATIONS: u32 = 65_536;

/// Cancellation-poll stride in iterations.
const CHECKPOINT_STRIDE: u32 = 64;

/// A compact convex set presented by its support function.
///
/// Contract: `support_point(d)` returns a point of the set within
/// Euclidean distance `support_slack()` of a true supporting point in
/// direction `d` (the slack certifies the shape's own evaluation
/// rounding; zero means exact, e.g. corner selection). Returned points
/// and the slack must be finite; `interior_point()` must lie in the
/// set (it seeds the deterministic start direction).
pub trait ConvexSupportMap: Send + Sync {
    /// A point of the set (near-)maximizing `d · x`.
    fn support_point(&self, direction: Vec3) -> Point3;

    /// Any fixed point of the set (deterministic).
    fn interior_point(&self) -> Point3;

    /// Certified upper bound on the Euclidean error of
    /// [`Self::support_point`] results.
    fn support_slack(&self) -> f64;

    /// Certified radius of a Euclidean ball around `center` contained in
    /// this set.
    ///
    /// `None` means that this support-map implementation cannot prove the
    /// containment (not that the point is necessarily outside). A positive
    /// return is an overlap-proof capability used by the penetration route;
    /// zero is never enough because touching does not prove penetration.
    fn contained_ball_radius(&self, center: Point3) -> Option<f64> {
        let _ = center;
        None
    }

    /// Stable name for refusal messages.
    fn name(&self) -> &'static str;
}

/// Exact Euclidean ball as a support map.
#[derive(Debug, Clone, Copy)]
pub struct ConvexSphere {
    center: Point3,
    radius: f64,
    slack: f64,
}

impl ConvexSphere {
    /// Validated construction.
    ///
    /// # Errors
    /// [`QueryError::ConvexInvalidShape`] for non-finite centers or a
    /// non-finite/non-positive radius.
    pub fn new(center: Point3, radius: f64) -> Result<ConvexSphere, QueryError> {
        let finite = center.x.is_finite() && center.y.is_finite() && center.z.is_finite();
        if !finite || !radius.is_finite() || radius <= 0.0 {
            return Err(QueryError::ConvexInvalidShape {
                reason: "sphere needs a finite center and a positive finite radius",
            });
        }
        // support = c + r·d/|d|: normalization, scaling, and the three
        // additions cost a handful of ulps at the |c| + r scale. 2^-44
        // of that scale (~1e4 ulps) is a generous certified ceiling.
        let scale = center.x.abs().max(center.y.abs()).max(center.z.abs()) + radius;
        // det-ok: fixed in-range 2^-44 is exact binary64 (4xnt)
        let slack = (scale * 2f64.powi(-44)).next_up();
        Ok(ConvexSphere {
            center,
            radius,
            slack,
        })
    }
}

impl ConvexSupportMap for ConvexSphere {
    fn support_point(&self, direction: Vec3) -> Point3 {
        let n = direction.norm();
        if n > 0.0 && n.is_finite() {
            self.center.offset(direction.scale(self.radius / n))
        } else {
            // Degenerate direction: any boundary point supports SOME
            // direction; the fixed choice keeps runs deterministic.
            self.center.offset(Vec3::new(self.radius, 0.0, 0.0))
        }
    }

    fn interior_point(&self) -> Point3 {
        self.center
    }

    fn support_slack(&self) -> f64 {
        self.slack
    }

    fn contained_ball_radius(&self, center: Point3) -> Option<f64> {
        if !(center.x.is_finite() && center.y.is_finite() && center.z.is_finite()) {
            return None;
        }
        let distance_hi = norm_upper(center.delta_from(self.center));
        if !distance_hi.is_finite() {
            return None;
        }
        let radius = (self.radius - distance_hi).next_down();
        (radius > 0.0 && radius.is_finite()).then_some(radius)
    }

    fn name(&self) -> &'static str {
        "convex/sphere"
    }
}

/// Axis-aligned box as a support map (corner selection is exact).
#[derive(Debug, Clone, Copy)]
pub struct ConvexBox {
    aabb: Aabb,
}

impl ConvexBox {
    /// Validated construction.
    ///
    /// # Errors
    /// [`QueryError::ConvexInvalidShape`] for a non-finite or
    /// degenerate (min not strictly below max on every axis) box.
    pub fn new(aabb: Aabb) -> Result<ConvexBox, QueryError> {
        let solid = aabb.min.x.is_finite()
            && aabb.min.y.is_finite()
            && aabb.min.z.is_finite()
            && aabb.max.x.is_finite()
            && aabb.max.y.is_finite()
            && aabb.max.z.is_finite()
            && aabb.min.x < aabb.max.x
            && aabb.min.y < aabb.max.y
            && aabb.min.z < aabb.max.z;
        if solid {
            Ok(ConvexBox { aabb })
        } else {
            Err(QueryError::ConvexInvalidShape {
                reason: "box needs finite corners with min strictly below max per axis",
            })
        }
    }
}

impl ConvexSupportMap for ConvexBox {
    fn support_point(&self, direction: Vec3) -> Point3 {
        // Ties (zero components) break toward max: deterministic and a
        // valid supporting corner either way.
        let pick = |d: f64, lo: f64, hi: f64| if d < 0.0 { lo } else { hi };
        Point3::new(
            pick(direction.x, self.aabb.min.x, self.aabb.max.x),
            pick(direction.y, self.aabb.min.y, self.aabb.max.y),
            pick(direction.z, self.aabb.min.z, self.aabb.max.z),
        )
    }

    fn interior_point(&self) -> Point3 {
        Point3::new(
            f64::midpoint(self.aabb.min.x, self.aabb.max.x),
            f64::midpoint(self.aabb.min.y, self.aabb.max.y),
            f64::midpoint(self.aabb.min.z, self.aabb.max.z),
        )
    }

    fn support_slack(&self) -> f64 {
        0.0
    }

    fn contained_ball_radius(&self, center: Point3) -> Option<f64> {
        if !(center.x.is_finite() && center.y.is_finite() && center.z.is_finite()) {
            return None;
        }
        let radius = [
            (center.x - self.aabb.min.x).next_down(),
            (self.aabb.max.x - center.x).next_down(),
            (center.y - self.aabb.min.y).next_down(),
            (self.aabb.max.y - center.y).next_down(),
            (center.z - self.aabb.min.z).next_down(),
            (self.aabb.max.z - center.z).next_down(),
        ]
        .into_iter()
        .fold(f64::INFINITY, f64::min);
        (radius > 0.0 && radius.is_finite()).then_some(radius)
    }

    fn name(&self) -> &'static str {
        "convex/box"
    }
}

/// Oriented solid box as a support map.
///
/// The three axes are world-space unit vectors in local x/y/z order. The
/// constructor validates the frame instead of silently normalizing it so a
/// caller cannot smuggle scale or shear into a collision envelope.
#[derive(Debug, Clone, Copy)]
pub struct ConvexOrientedBox {
    center: Point3,
    axes: [Vec3; 3],
    half_extents: Vec3,
    slack: f64,
}

impl ConvexOrientedBox {
    /// Construct a finite, non-degenerate oriented box.
    ///
    /// # Errors
    /// [`QueryError::ConvexInvalidShape`] when the center, extents, or frame
    /// are non-finite, an extent is not positive, or the frame is not a
    /// right-handed orthonormal basis within the public tolerance.
    pub fn new(center: Point3, axes: [Vec3; 3], half_extents: Vec3) -> Result<Self, QueryError> {
        const FRAME_TOLERANCE: f64 = 1.0e-10;
        let finite_center = center.x.is_finite() && center.y.is_finite() && center.z.is_finite();
        let finite_extents = half_extents.x.is_finite()
            && half_extents.y.is_finite()
            && half_extents.z.is_finite()
            && half_extents.x > 0.0
            && half_extents.y > 0.0
            && half_extents.z > 0.0;
        let finite_axes = axes
            .iter()
            .all(|axis| axis.x.is_finite() && axis.y.is_finite() && axis.z.is_finite());
        let unit_axes = finite_axes
            && axes
                .iter()
                .all(|axis| (axis.dot(*axis) - 1.0).abs() <= FRAME_TOLERANCE);
        let orthogonal = unit_axes
            && axes[0].dot(axes[1]).abs() <= FRAME_TOLERANCE
            && axes[0].dot(axes[2]).abs() <= FRAME_TOLERANCE
            && axes[1].dot(axes[2]).abs() <= FRAME_TOLERANCE;
        let handedness = cross(axes[0], axes[1]).dot(axes[2]);
        let right_handed = orthogonal && (handedness - 1.0).abs() <= 4.0 * FRAME_TOLERANCE;
        if !(finite_center && finite_extents && right_handed) {
            return Err(QueryError::ConvexInvalidShape {
                reason: "oriented box needs a finite center, positive finite half extents, and a right-handed orthonormal frame",
            });
        }

        let center_scale = center.x.abs().max(center.y.abs()).max(center.z.abs());
        let extent_scale = half_extents.x + half_extents.y + half_extents.z;
        // Three scaled-axis additions plus the support-direction dots. This is
        // deliberately conservative; the slack is composed by the query.
        let slack = ((center_scale + extent_scale) * 2f64.powi(-42)).next_up();
        Ok(Self {
            center,
            axes,
            half_extents,
            slack,
        })
    }
}

impl ConvexSupportMap for ConvexOrientedBox {
    fn support_point(&self, direction: Vec3) -> Point3 {
        let extents = [
            self.half_extents.x,
            self.half_extents.y,
            self.half_extents.z,
        ];
        self.axes
            .iter()
            .zip(extents)
            .fold(self.center, |point, (axis, extent)| {
                let signed_extent = if direction.dot(*axis) < 0.0 {
                    -extent
                } else {
                    extent
                };
                point.offset(axis.scale(signed_extent))
            })
    }

    fn interior_point(&self) -> Point3 {
        self.center
    }

    fn support_slack(&self) -> f64 {
        self.slack
    }

    fn contained_ball_radius(&self, center: Point3) -> Option<f64> {
        if !(center.x.is_finite() && center.y.is_finite() && center.z.is_finite()) {
            return None;
        }
        let d = center.delta_from(self.center);
        let d_norm = norm_upper(d);
        if !d_norm.is_finite() {
            return None;
        }
        // Dual basis n_i satisfies n_i · axes[j] = delta_ij even up to FRAME_TOLERANCE,
        // so (h_i - |n_i · d|) / ||n_i|| is the exact Euclidean distance to the ±h_i faces.
        let det = cross(self.axes[0], self.axes[1]).dot(self.axes[2]);
        if !(det.is_finite() && det > 0.5) {
            return None;
        }
        let inv_det = 1.0 / det;
        let duals = [
            cross(self.axes[1], self.axes[2]).scale(inv_det),
            cross(self.axes[2], self.axes[0]).scale(inv_det),
            cross(self.axes[0], self.axes[1]).scale(inv_det),
        ];
        let extents = [
            self.half_extents.x,
            self.half_extents.y,
            self.half_extents.z,
        ];
        let guard = (self.slack + (d_norm * 2f64.powi(-40)).next_up()).next_up();
        let mut radius = f64::INFINITY;
        for (dual, extent) in duals.into_iter().zip(extents) {
            let n_norm_hi = norm_upper(dual);
            if !(n_norm_hi.is_finite() && n_norm_hi > 0.0) {
                return None;
            }
            let proj = d.dot(dual).abs().next_up();
            let face_dist = ((extent - proj) / n_norm_hi - guard).next_down();
            if !face_dist.is_finite() {
                return None;
            }
            radius = radius.min(face_dist);
        }
        (radius > 0.0 && radius.is_finite()).then_some(radius)
    }

    fn name(&self) -> &'static str {
        "convex/oriented-box"
    }
}

/// Exact compile-time `2^-44` binary64 rounding cushion (avoids runtime `powi`).
const TWO_POW_NEG_44: f64 = 1.0 / ((1u64 << 44) as f64);

fn point_is_finite(p: Point3) -> bool {
    p.x.is_finite() && p.y.is_finite() && p.z.is_finite()
}

/// Scale-safe unit direction helper with zero `.mul_add` / FMA.
fn unit_direction(direction: Vec3) -> Option<Vec3> {
    if !(direction.x.is_finite() && direction.y.is_finite() && direction.z.is_finite()) {
        return None;
    }
    let peak = direction
        .x
        .abs()
        .max(direction.y.abs())
        .max(direction.z.abs());
    if !(peak > 0.0 && peak.is_finite()) {
        return None;
    }
    let sx = direction.x / peak;
    let sy = direction.y / peak;
    let sz = direction.z / peak;
    let norm = (sx * sx + sy * sy + sz * sz).sqrt();
    if !(norm > 0.0 && norm.is_finite()) {
        return None;
    }
    let u = Vec3::new(sx / norm, sy / norm, sz / norm);
    (u.x.is_finite() && u.y.is_finite() && u.z.is_finite()).then_some(u)
}

/// Zero-thickness planar triangle as an exact [`ConvexSupportMap`].
///
/// Pairing a [`ConvexTriangle`] with [`MinkowskiMarginShape`] produces a
/// shell-inflated triangle plate with exact flat faces and a positive
/// [`ConvexSupportMap::contained_ball_radius`] without inward bevel collapse.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConvexTriangle {
    vertices: [Point3; 3],
}

impl ConvexTriangle {
    /// Construct a validated triangle support map from three finite 3D vertices.
    ///
    /// # Errors
    /// [`QueryError::ConvexInvalidShape`] if any vertex coordinate is non-finite.
    pub fn new(vertices: [Point3; 3]) -> Result<Self, QueryError> {
        if !vertices.iter().copied().all(point_is_finite) {
            return Err(QueryError::ConvexInvalidShape {
                reason: "triangle vertices must all be finite",
            });
        }
        Ok(Self { vertices })
    }

    /// Return the three triangle vertices.
    #[must_use]
    pub const fn vertices(&self) -> [Point3; 3] {
        self.vertices
    }

    /// Exact axis-aligned bounding box of the triangle.
    #[must_use]
    pub fn aabb(&self) -> Aabb {
        let [a, b, c] = self.vertices;
        Aabb {
            min: Point3::new(
                a.x.min(b.x).min(c.x),
                a.y.min(b.y).min(c.y),
                a.z.min(b.z).min(c.z),
            ),
            max: Point3::new(
                a.x.max(b.x).max(c.x),
                a.y.max(b.y).max(c.y),
                a.z.max(b.z).max(c.z),
            ),
        }
    }
}

impl ConvexSupportMap for ConvexTriangle {
    fn support_point(&self, direction: Vec3) -> Point3 {
        let Some(u) = unit_direction(direction) else {
            return self.vertices[0];
        };
        let mut best_idx = 0usize;
        let v0 = self.vertices[0];
        let mut best_dot = u.x * v0.x + u.y * v0.y + u.z * v0.z;
        for idx in 1..3 {
            let v = self.vertices[idx];
            let d = u.x * v.x + u.y * v.y + u.z * v.z;
            if d > best_dot {
                best_dot = d;
                best_idx = idx;
            }
        }
        self.vertices[best_idx]
    }

    fn interior_point(&self) -> Point3 {
        let [a, b, c] = self.vertices;
        Point3::new(
            a.x / 3.0 + b.x / 3.0 + c.x / 3.0,
            a.y / 3.0 + b.y / 3.0 + c.y / 3.0,
            a.z / 3.0 + b.z / 3.0 + c.z / 3.0,
        )
    }

    fn support_slack(&self) -> f64 {
        0.0
    }

    fn contained_ball_radius(&self, _center: Point3) -> Option<f64> {
        None
    }

    fn name(&self) -> &'static str {
        "convex/triangle"
    }
}

/// Zero-thickness line segment as an exact [`ConvexSupportMap`].
///
/// Wrapping a [`ConvexSegment`] in [`MinkowskiMarginShape`] yields an exact
/// capsule (`segment ⊕ B(0, r)`) without shrinking its core endpoints.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConvexSegment {
    endpoints: [Point3; 2],
}

impl ConvexSegment {
    /// Construct a validated line-segment support map from two finite 3D endpoints.
    ///
    /// # Errors
    /// [`QueryError::ConvexInvalidShape`] if either endpoint is non-finite.
    pub fn new(endpoints: [Point3; 2]) -> Result<Self, QueryError> {
        if !endpoints.iter().copied().all(point_is_finite) {
            return Err(QueryError::ConvexInvalidShape {
                reason: "segment endpoints must both be finite",
            });
        }
        Ok(Self { endpoints })
    }

    /// Return the two segment endpoints.
    #[must_use]
    pub const fn endpoints(&self) -> [Point3; 2] {
        self.endpoints
    }

    /// Exact axis-aligned bounding box of the segment.
    #[must_use]
    pub fn aabb(&self) -> Aabb {
        let [a, b] = self.endpoints;
        Aabb {
            min: Point3::new(a.x.min(b.x), a.y.min(b.y), a.z.min(b.z)),
            max: Point3::new(a.x.max(b.x), a.y.max(b.y), a.z.max(b.z)),
        }
    }
}

impl ConvexSupportMap for ConvexSegment {
    fn support_point(&self, direction: Vec3) -> Point3 {
        let Some(u) = unit_direction(direction) else {
            return self.endpoints[0];
        };
        let a = self.endpoints[0];
        let b = self.endpoints[1];
        let da = u.x * a.x + u.y * a.y + u.z * a.z;
        let db = u.x * b.x + u.y * b.y + u.z * b.z;
        if db > da { b } else { a }
    }

    fn interior_point(&self) -> Point3 {
        let [a, b] = self.endpoints;
        Point3::new(
            0.5 * a.x + 0.5 * b.x,
            0.5 * a.y + 0.5 * b.y,
            0.5 * a.z + 0.5 * b.z,
        )
    }

    fn support_slack(&self) -> f64 {
        0.0
    }

    fn contained_ball_radius(&self, _center: Point3) -> Option<f64> {
        None
    }

    fn name(&self) -> &'static str {
        "convex/segment"
    }
}

impl ConvexSupportMap for crate::hull::ConvexHull {
    fn support_point(&self, direction: Vec3) -> Point3 {
        if direction.x.is_finite()
            && direction.y.is_finite()
            && direction.z.is_finite()
            && (direction.x != 0.0 || direction.y != 0.0 || direction.z != 0.0)
        {
            let (_, v) = self.support_local([direction.x, direction.y, direction.z], None);
            Point3::new(v[0], v[1], v[2])
        } else {
            let v = self.vertices()[0];
            Point3::new(v[0], v[1], v[2])
        }
    }

    fn interior_point(&self) -> Point3 {
        let c = self.center();
        Point3::new(c[0], c[1], c[2])
    }

    fn support_slack(&self) -> f64 {
        0.0
    }

    fn contained_ball_radius(&self, center: Point3) -> Option<f64> {
        if !point_is_finite(center) {
            return None;
        }
        let verts = self.vertices();
        let hull_center = self.center();
        let hull_center_pt = Point3::new(hull_center[0], hull_center[1], hull_center[2]);
        let center_scale = center.x.abs().max(center.y.abs()).max(center.z.abs());
        let hull_scale = self.bounding_radius();
        let guard = ((center_scale + hull_scale) * TWO_POW_NEG_44).next_up();
        if !guard.is_finite() {
            return None;
        }
        let mut min_radius = f64::INFINITY;
        let mut any_face = false;
        for &[i0, i1, i2] in self.triangles() {
            let p0 = verts[i0 as usize];
            let p1 = verts[i1 as usize];
            let p2 = verts[i2 as usize];
            let v0 = Point3::new(p0[0], p0[1], p0[2]);
            let v1 = Point3::new(p1[0], p1[1], p1[2]);
            let v2 = Point3::new(p2[0], p2[1], p2[2]);
            let mut raw_n = cross(v1.delta_from(v0), v2.delta_from(v0));
            let n_hi = norm_upper(raw_n);
            if !(n_hi > 0.0 && n_hi.is_finite()) {
                continue;
            }
            // Verify outward orientation relative to the guaranteed interior centroid.
            let outward_check = raw_n.dot(v0.delta_from(hull_center_pt));
            if outward_check < 0.0 {
                raw_n = Vec3::new(-raw_n.x, -raw_n.y, -raw_n.z);
            }
            let delta = v0.delta_from(center);
            let clearance = (dot_lower(raw_n, delta) / n_hi - guard).next_down();
            if !clearance.is_finite() {
                return None;
            }
            any_face = true;
            min_radius = min_radius.min(clearance);
        }
        (any_face && min_radius > 0.0 && min_radius.is_finite()).then_some(min_radius)
    }

    fn name(&self) -> &'static str {
        "convex/hull"
    }
}

/// Outer Minkowski-ball shell wrapper `core ⊕ B(0, margin_radius_m)` over any
/// [`ConvexSupportMap`].
///
/// Unlike [`crate::gjk_epa::PosedConvex::margin`] (which uses a stripped-core
/// `0.5 * margin` convention during shrunk-core GJK), `margin_radius_m` here is
/// the **full** outer Minkowski shell radius `r >= 0` added outside `core`:
///
/// - `support_point(d) = core.support_point(d) + r * d / ||d||` (preserves
///   exact sharp core vertices and works cleanly on zero-thickness
///   [`ConvexTriangle`] and [`ConvexSegment`] cores without bevel collapse);
/// - [`Self::offset_supporting_face`] shifts every core supporting-face vertex
///   outward by `+r * n` into caller-owned storage (preserving exact flat-on-flat
///   MultiCCD contact patch area);
/// - mass properties remain strictly those of `core` (the outer collision shell
///   adds zero fictitious mass).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MinkowskiMarginShape<S> {
    core: S,
    margin_radius_m: f64,
    extra_slack: f64,
}

impl<S: ConvexSupportMap> MinkowskiMarginShape<S> {
    /// Wrap `core` in an outer Minkowski ball of full radius `margin_radius_m >= 0`.
    ///
    /// # Errors
    /// [`QueryError::ConvexInvalidShape`] if `margin_radius_m` is negative or
    /// non-finite, or if `core` reports a non-finite slack or cardinal support.
    pub fn new(core: S, margin_radius_m: f64) -> Result<Self, QueryError> {
        if !margin_radius_m.is_finite() || margin_radius_m < 0.0 {
            return Err(QueryError::ConvexInvalidShape {
                reason: "MinkowskiMarginShape margin_radius_m must be finite and >= 0",
            });
        }
        let core_slack = core.support_slack();
        if !core_slack.is_finite() || core_slack < 0.0 {
            return Err(QueryError::ConvexInvalidShape {
                reason: "MinkowskiMarginShape core support_slack must be finite and >= 0",
            });
        }
        let cardinal = [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, -1.0),
        ];
        let mut max_coord = 0.0_f64;
        for dir in cardinal {
            let p = core.support_point(dir);
            if !point_is_finite(p) {
                return Err(QueryError::ConvexInvalidShape {
                    reason: "MinkowskiMarginShape core produced a non-finite support point",
                });
            }
            max_coord = max_coord.max(p.x.abs()).max(p.y.abs()).max(p.z.abs());
        }
        let extra_slack = if margin_radius_m == 0.0 {
            0.0
        } else {
            let scale = max_coord + core_slack + margin_radius_m;
            let slack = (scale * TWO_POW_NEG_44).next_up();
            if !slack.is_finite() || !(core_slack + slack).next_up().is_finite() {
                return Err(QueryError::ConvexInvalidShape {
                    reason: "MinkowskiMarginShape support slack overflowed binary64",
                });
            }
            slack
        };
        Ok(Self {
            core,
            margin_radius_m,
            extra_slack,
        })
    }

    /// Borrow the wrapped core shape (mass properties come strictly from this core).
    #[must_use]
    pub const fn core(&self) -> &S {
        &self.core
    }

    /// Consume the wrapper and recover the inner core shape.
    #[must_use]
    pub fn into_core(self) -> S {
        self.core
    }

    /// Full outer Minkowski shell radius in metres (`>= 0`).
    #[must_use]
    pub const fn margin_radius_m(&self) -> f64 {
        self.margin_radius_m
    }

    /// Outer shape inner radius `core_inner_radius_m + margin_radius_m`.
    ///
    /// # Errors
    /// [`QueryError::ConvexInvalidShape`] if `core_inner_radius_m` is negative
    /// or non-finite, or the sum overflows.
    pub fn inner_radius(&self, core_inner_radius_m: f64) -> Result<f64, QueryError> {
        if !core_inner_radius_m.is_finite() || core_inner_radius_m < 0.0 {
            return Err(QueryError::ConvexInvalidShape {
                reason: "core_inner_radius_m must be finite and >= 0",
            });
        }
        let total = core_inner_radius_m + self.margin_radius_m;
        if !total.is_finite() {
            return Err(QueryError::ConvexInvalidShape {
                reason: "MinkowskiMarginShape inner radius overflowed",
            });
        }
        Ok(total)
    }

    /// Expand a core axis-aligned bounding box outward by `margin_radius_m` on
    /// every face (using outward rounding when `margin_radius_m > 0`).
    ///
    /// # Errors
    /// [`QueryError::ConvexInvalidShape`] if `core_aabb` is non-finite/inverted
    /// or expansion overflows.
    pub fn expanded_aabb(&self, core_aabb: Aabb) -> Result<Aabb, QueryError> {
        if !point_is_finite(core_aabb.min)
            || !point_is_finite(core_aabb.max)
            || core_aabb.min.x > core_aabb.max.x
            || core_aabb.min.y > core_aabb.max.y
            || core_aabb.min.z > core_aabb.max.z
        {
            return Err(QueryError::ConvexInvalidShape {
                reason: "core_aabb must be finite and non-inverted",
            });
        }
        if self.margin_radius_m == 0.0 {
            return Ok(core_aabb);
        }
        let r = self.margin_radius_m;
        let expanded = Aabb {
            min: Point3::new(
                (core_aabb.min.x - r).next_down(),
                (core_aabb.min.y - r).next_down(),
                (core_aabb.min.z - r).next_down(),
            ),
            max: Point3::new(
                (core_aabb.max.x + r).next_up(),
                (core_aabb.max.y + r).next_up(),
                (core_aabb.max.z + r).next_up(),
            ),
        };
        if !point_is_finite(expanded.min) || !point_is_finite(expanded.max) {
            return Err(QueryError::ConvexInvalidShape {
                reason: "expanded AABB overflowed binary64",
            });
        }
        Ok(expanded)
    }

    /// Shift every vertex of a world-space core supporting face outward by
    /// `+margin_radius_m * normalize(outward_normal_world)` into caller-owned
    /// `out` storage (zero heap allocations).
    ///
    /// Preserves exact polygon area and edge lengths for flat-on-flat MultiCCD
    /// clipping. For callers holding an opposing/inward search direction `d`
    /// (such as Jolt's `GetSupportingFace(d)`), use
    /// [`Self::offset_supporting_face_opposing`].
    ///
    /// # Errors
    /// [`QueryError::ConvexInvalidShape`] if `out` is smaller than
    /// `core_face_world`, `outward_normal_world` is zero/non-finite, or any
    /// vertex is non-finite.
    pub fn offset_supporting_face(
        &self,
        core_face_world: &[[f64; 3]],
        outward_normal_world: [f64; 3],
        out: &mut [[f64; 3]],
    ) -> Result<usize, QueryError> {
        if out.len() < core_face_world.len() {
            return Err(QueryError::ConvexInvalidShape {
                reason: "offset_supporting_face output buffer is smaller than input face",
            });
        }
        let Some(unit) = unit_direction(Vec3::new(
            outward_normal_world[0],
            outward_normal_world[1],
            outward_normal_world[2],
        )) else {
            return Err(QueryError::ConvexInvalidShape {
                reason: "outward_normal_world must be finite and nonzero",
            });
        };
        let shift = [
            unit.x * self.margin_radius_m,
            unit.y * self.margin_radius_m,
            unit.z * self.margin_radius_m,
        ];
        for (dst, src) in out.iter_mut().zip(core_face_world.iter()) {
            if !(src[0].is_finite() && src[1].is_finite() && src[2].is_finite()) {
                return Err(QueryError::ConvexInvalidShape {
                    reason: "core_face_world contains non-finite vertex",
                });
            }
            let shifted = [src[0] + shift[0], src[1] + shift[1], src[2] + shift[2]];
            if !(shifted[0].is_finite() && shifted[1].is_finite() && shifted[2].is_finite()) {
                return Err(QueryError::ConvexInvalidShape {
                    reason: "offset supporting face vertex overflowed",
                });
            }
            *dst = shifted;
        }
        Ok(core_face_world.len())
    }

    /// Shift every vertex of a world-space core supporting face along
    /// `-margin_radius_m * normalize(opposing_direction_world)` (Jolt
    /// `MarginShape::GetSupportingFace(d)` sign convention) into caller-owned
    /// `out` storage.
    pub fn offset_supporting_face_opposing(
        &self,
        core_face_world: &[[f64; 3]],
        opposing_direction_world: [f64; 3],
        out: &mut [[f64; 3]],
    ) -> Result<usize, QueryError> {
        self.offset_supporting_face(
            core_face_world,
            [
                -opposing_direction_world[0],
                -opposing_direction_world[1],
                -opposing_direction_world[2],
            ],
            out,
        )
    }
}

impl<S: ConvexSupportMap> ConvexSupportMap for MinkowskiMarginShape<S> {
    fn support_point(&self, direction: Vec3) -> Point3 {
        let base = self.core.support_point(direction);
        if self.margin_radius_m == 0.0 {
            return base;
        }
        if let Some(u) = unit_direction(direction) {
            base.offset(u.scale(self.margin_radius_m))
        } else {
            base.offset(Vec3::new(self.margin_radius_m, 0.0, 0.0))
        }
    }

    fn interior_point(&self) -> Point3 {
        self.core.interior_point()
    }

    fn support_slack(&self) -> f64 {
        if self.margin_radius_m == 0.0 {
            self.core.support_slack()
        } else {
            (self.core.support_slack() + self.extra_slack).next_up()
        }
    }

    fn contained_ball_radius(&self, center: Point3) -> Option<f64> {
        if !point_is_finite(center) {
            return None;
        }
        if let Some(core_r) = self.core.contained_ball_radius(center) {
            if self.margin_radius_m == 0.0 {
                return Some(core_r);
            }
            let r = (core_r + self.margin_radius_m).next_down();
            return (r > 0.0 && r.is_finite()).then_some(r);
        }
        if self.margin_radius_m == 0.0 {
            return None;
        }
        // `core.interior_point()` is guaranteed inside `core`, so the outer
        // Minkowski shell contains the entire ball `B(interior_point, r)` even
        // when `core` has zero 3D thickness (triangle or line segment).
        let dist_hi = norm_upper(center.delta_from(self.core.interior_point()));
        if !dist_hi.is_finite() {
            return None;
        }
        let r = (self.margin_radius_m - dist_hi).next_down();
        (r > 0.0 && r.is_finite()).then_some(r)
    }

    fn name(&self) -> &'static str {
        "convex/minkowski-margin"
    }
}

/// Cap any internal GJK rounding radius for a zero-margin box strictly at
/// `min(slop_m, 0.5 * min_half_extent_m)` so diagonal corner shortening
/// `(sqrt(3) - 1) * r` remains strictly below `slop_m` and thin slabs never
/// invert their core extents.
///
/// # Errors
/// [`QueryError::ConvexInvalidShape`] if `min_half_extent_m <= 0`, `slop_m < 0`,
/// or either value is non-finite.
pub fn zero_margin_box_rounding_cap(
    min_half_extent_m: f64,
    slop_m: f64,
) -> Result<f64, QueryError> {
    if !min_half_extent_m.is_finite() || min_half_extent_m <= 0.0 {
        return Err(QueryError::ConvexInvalidShape {
            reason: "min_half_extent_m must be finite and strictly positive",
        });
    }
    if !slop_m.is_finite() || slop_m < 0.0 {
        return Err(QueryError::ConvexInvalidShape {
            reason: "slop_m must be finite and nonnegative",
        });
    }
    Ok(slop_m.min(0.5 * min_half_extent_m))
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )
}

/// A certified separation verdict between two convex sets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConvexSeparation {
    /// Certified lower bound on the Euclidean distance (≥ 0).
    pub lo: f64,
    /// Certified upper bound on the Euclidean distance.
    pub hi: f64,
    /// `lo > 0`: the sets are PROVEN disjoint with at least this gap.
    /// When false, nothing is claimed either way (see module docs).
    pub separation_proven: bool,
    /// Iterations actually spent.
    pub iterations: u32,
    /// Witness point realized in `A` for the upper bound.
    pub witness_a: [f64; 3],
    /// Witness point realized in `B` for the upper bound.
    pub witness_b: [f64; 3],
}

/// Certified distance enclosure between two convex support maps via
/// deterministic Frank-Wolfe on the Minkowski difference.
///
/// `max_iterations` is clamped to
/// [`CONVEX_SEPARATION_MAX_ITERATIONS`]; zero refuses. The returned
/// `[lo, hi]` always contains the true set distance; the width is an
/// honest convergence report, not a promise (nonsmooth pairs tighten
/// at `1/k`).
///
/// # Errors
/// [`QueryError::ConvexInvalidShape`] for a zero iteration budget;
/// [`QueryError::ConvexInvalidSupport`] when a support map returns a
/// non-finite point or non-finite bound arithmetic appears;
/// [`QueryError::Cancelled`] on cancellation.
pub fn convex_separation(
    a: &dyn ConvexSupportMap,
    b: &dyn ConvexSupportMap,
    max_iterations: u32,
    cx: &Cx<'_>,
) -> Result<ConvexSeparation, QueryError> {
    if max_iterations == 0 {
        return Err(QueryError::ConvexInvalidShape {
            reason: "iteration budget must be positive",
        });
    }
    let budget = max_iterations.min(CONVEX_SEPARATION_MAX_ITERATIONS);
    let slack = {
        let s = (a.support_slack() + b.support_slack()).next_up();
        if !s.is_finite() || s < 0.0 {
            return Err(QueryError::ConvexInvalidSupport { at: [s, 0.0, 0.0] });
        }
        s
    };
    // Deterministic seed direction: interior difference, or +x when
    // the interiors coincide.
    let seed = a.interior_point().delta_from(b.interior_point());
    let d0 = if seed.norm() > 0.0 && seed.norm().is_finite() {
        seed
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let (mut pa, mut pb) = support_pair(a, b, d0.scale(-1.0))?;
    let mut v = pa.delta_from(pb);
    let mut best_lo = 0.0f64;
    let mut best = summarize(v, best_lo, slack, 0, pa, pb)?;
    for iteration in 0..budget {
        if iteration % CHECKPOINT_STRIDE == 0 && cx.checkpoint().is_err() {
            return Err(QueryError::Cancelled);
        }
        let vnorm = v.norm();
        if !vnorm.is_finite() {
            return Err(QueryError::ConvexInvalidSupport {
                at: [v.x, v.y, v.z],
            });
        }
        if vnorm == 0.0 {
            // A realized common point: distance is exactly bracketed
            // by the slack alone.
            best = summarize(v, 0.0, slack, iteration + 1, pa, pb)?;
            break;
        }
        // Support of A ⊖ B in direction -v (the minimizer of v·x),
        // realized in each set.
        let (sa, sb) = support_pair(a, b, v.scale(-1.0))?;
        let s = sa.delta_from(sb);
        // Certified support-plane bound: for the unit u = v/|v| and
        // every x in A⊖B, |x| ≥ u·x, so distance ≥ (min_x v·x)/|v|
        // = v·s/|v|. Rounded against the claim (dot down, norm up);
        // a non-positive numerator proves nothing beyond the trivial
        // distance ≥ 0.
        let dot_vs = dot_lower(v, s);
        if !dot_vs.is_finite() {
            return Err(QueryError::ConvexInvalidSupport {
                at: [s.x, s.y, s.z],
            });
        }
        if dot_vs > 0.0 {
            let plane_lo = (dot_vs / norm_upper(v)).next_down();
            if !plane_lo.is_finite() {
                return Err(QueryError::ConvexInvalidSupport {
                    at: [s.x, s.y, s.z],
                });
            }
            best_lo = best_lo.max(plane_lo);
        }
        // Exact line search on [v, s]: minimizes |v + t(s - v)|.
        let w = Vec3::new(s.x - v.x, s.y - v.y, s.z - v.z);
        let ww = w.dot(w);
        if ww > 0.0 && ww.is_finite() {
            let t = (-v.dot(w) / ww).clamp(0.0, 1.0);
            if t >= 1.0 {
                pa = sa;
                pb = sb;
                v = pa.delta_from(pb);
            } else if t > 0.0 {
                // The blended iterate stays a certified point of A ⊖ B
                // only up to convexity of both sets; realize it through
                // the same blend of the witnesses.
                pa = lerp(pa, sa, t);
                pb = lerp(pb, sb, t);
                v = pa.delta_from(pb);
            }
        }
        let candidate = summarize(v, best_lo, slack, iteration + 1, pa, pb)?;
        if candidate.hi < best.hi || candidate.lo > best.lo {
            best = ConvexSeparation {
                lo: best.lo.max(candidate.lo),
                hi: best.hi.min(candidate.hi),
                separation_proven: best.lo.max(candidate.lo) > 0.0,
                iterations: candidate.iterations,
                witness_a: candidate.witness_a,
                witness_b: candidate.witness_b,
            };
        }
        if best.hi - best.lo <= f64::EPSILON * best.hi.max(1.0) {
            break;
        }
    }
    Ok(best)
}

/// Certified convex separation with representation/motion uncertainty
/// composed into both sides of the distance bracket.
///
/// The ordinary support-map result is retained as the nominal geometric
/// enclosure. The two proof-bearing inflations are then added on the
/// uncertainty side: the lower endpoint moves down, the upper endpoint moves
/// up, and the separation verdict is re-derived. Exact-zero inflations are a
/// bitwise identity.
///
/// # Errors
/// The refusals from [`convex_separation`], plus
/// [`QueryError::InvalidContactInflation`] if the two finite radii cannot be
/// composed or applied without overflow.
pub fn convex_separation_with_inflation(
    a: &dyn ConvexSupportMap,
    b: &dyn ConvexSupportMap,
    max_iterations: u32,
    cx: &Cx<'_>,
    inflation_a: ContactInflation,
    inflation_b: ContactInflation,
) -> Result<ConvexSeparation, QueryError> {
    let nominal = convex_separation(a, b, max_iterations, cx)?;
    let inflation = inflation_a.compose(inflation_b)?;
    if inflation.radius() == 0.0 {
        return Ok(nominal);
    }
    let lo = inflation.deflate_nonnegative(nominal.lo)?;
    let hi = inflation.inflate_upper(nominal.hi)?;
    Ok(ConvexSeparation {
        lo,
        hi,
        separation_proven: lo > 0.0,
        ..nominal
    })
}

fn support_pair(
    a: &dyn ConvexSupportMap,
    b: &dyn ConvexSupportMap,
    direction: Vec3,
) -> Result<(Point3, Point3), QueryError> {
    let pa = a.support_point(direction);
    let pb = b.support_point(direction.scale(-1.0));
    for p in [pa, pb] {
        if !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()) {
            return Err(QueryError::ConvexInvalidSupport {
                at: [p.x, p.y, p.z],
            });
        }
    }
    Ok((pa, pb))
}

fn summarize(
    v: Vec3,
    lo: f64,
    slack: f64,
    iterations: u32,
    pa: Point3,
    pb: Point3,
) -> Result<ConvexSeparation, QueryError> {
    let hi = (norm_upper(v) + slack).next_up();
    let lo = ((lo - slack).next_down()).max(0.0);
    if !(hi.is_finite() && lo.is_finite()) {
        return Err(QueryError::ConvexInvalidSupport {
            at: [v.x, v.y, v.z],
        });
    }
    Ok(ConvexSeparation {
        lo,
        hi,
        separation_proven: lo > 0.0,
        iterations,
        witness_a: [pa.x, pa.y, pa.z],
        witness_b: [pb.x, pb.y, pb.z],
    })
}

fn lerp(p: Point3, q: Point3, t: f64) -> Point3 {
    Point3::new(
        p.x + t * (q.x - p.x),
        p.y + t * (q.y - p.y),
        p.z + t * (q.z - p.z),
    )
}

/// Upper bound on `|v|`: every squaring, sum, and root rounded up.
fn norm_upper(v: Vec3) -> f64 {
    let square_upper = |value: f64| {
        let square = value * value;
        if square == 0.0 { 0.0 } else { square.next_up() }
    };
    let sum = (square_upper(v.x) + square_upper(v.y)).next_up();
    let sum = (sum + square_upper(v.z)).next_up();
    if sum == 0.0 {
        0.0
    } else {
        sum.sqrt().next_up()
    }
}

/// Lower bound on `v·s`: the numerator of the support-plane bound,
/// rounded down termwise.
fn dot_lower(v: Vec3, s: Vec3) -> f64 {
    let sum = ((v.x * s.x).next_down() + (v.y * s.y).next_down()).next_down();
    (sum + (v.z * s.z).next_down()).next_down()
}

#[cfg(test)]
mod tests {
    use super::{ConvexOrientedBox, ConvexSupportMap};
    use fs_geom::{Point3, Vec3};

    const AXES: [Vec3; 3] = [
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    ];

    #[test]
    fn oriented_box_support_uses_the_declared_world_frame() {
        let shape = ConvexOrientedBox::new(
            Point3::new(1.0, 2.0, 3.0),
            AXES,
            Vec3::new(0.5, 0.25, 0.125),
        )
        .expect("valid quarter-turn box");
        let support = shape.support_point(Vec3::new(1.0, 1.0, -1.0));
        assert_eq!(support, Point3::new(1.25, 2.5, 2.875));
        assert!(shape.support_slack().is_finite());
        assert!(shape.support_slack() > 0.0);
    }

    #[test]
    fn oriented_box_refuses_scaled_left_handed_or_degenerate_frames() {
        let center = Point3::new(0.0, 0.0, 0.0);
        let extents = Vec3::new(1.0, 2.0, 3.0);
        let scaled = [
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        let left_handed = [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
        ];
        assert!(ConvexOrientedBox::new(center, scaled, extents).is_err());
        assert!(ConvexOrientedBox::new(center, left_handed, extents).is_err());
        assert!(ConvexOrientedBox::new(center, AXES, Vec3::new(1.0, 0.0, 1.0)).is_err());
    }

    #[test]
    fn oriented_box_contained_ball_radius_and_epa_penetration_work_under_rotation() {
        use crate::{convex_overlap_witness, convex_penetration_depth};
        use fs_alloc::{ArenaConfig, ArenaPool};
        use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};

        let s = core::f64::consts::FRAC_1_SQRT_2;
        let rot45 = [
            Vec3::new(s, s, 0.0),
            Vec3::new(-s, s, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        let a = ConvexOrientedBox::new(
            Point3::new(0.0, 0.0, 0.0),
            rot45,
            Vec3::new(0.5, 0.25, 0.2),
        )
        .expect("valid rotated box A");
        // Center distance to nearest face is 0.2 (z half-extent)
        let r_center = a
            .contained_ball_radius(Point3::new(0.0, 0.0, 0.0))
            .expect("center is strictly inside rotated box");
        assert!((r_center - 0.2).abs() < 1.0e-9, "got {r_center}");
        // Boundary, exterior, and extreme-overflow points must return None
        assert!(a.contained_ball_radius(Point3::new(0.0, 0.0, 0.2)).is_none());
        assert!(a.contained_ball_radius(Point3::new(1.0, 0.0, 0.0)).is_none());
        assert!(a.contained_ball_radius(Point3::new(1.0e308, 0.0, 0.0)).is_none());

        // Overlap A with an axis-aligned box B shifted along +X so penetration is known
        let b = ConvexOrientedBox::new(
            Point3::new(0.35, 0.0, 0.0),
            [
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 0.0, 1.0),
            ],
            Vec3::new(0.2, 0.2, 0.2),
        )
        .expect("valid box B");
        let common = Point3::new(0.20, 0.0, 0.0);
        let witness = convex_overlap_witness(&a, &b, common)
            .expect("overlapping oriented boxes must admit a certified common ball");
        assert!(witness.inradius_lower() > 0.02);

        let pool = ArenaPool::new(ArenaConfig::default());
        let gate = CancelGate::new_clock_free();
        let pen = pool
            .scope(|arena| {
                let cx = Cx::new(
                    &gate,
                    arena,
                    StreamKey {
                        seed: 7,
                        kernel_id: 1,
                        tile: 0,
                        iteration: 0,
                    },
                    Budget::INFINITE,
                    ExecMode::Deterministic,
                );
                convex_penetration_depth(&a, &b, &witness, 32, &cx)
            })
            .expect("EPA penetration depth must succeed on overlapping OBBs");
        assert!(pen.lo > 0.05 && pen.hi >= pen.lo);
        // Minkowski A - B outward normal points +X (toward B), so -normal pushes A away from B
        assert!(pen.normal[0] > 0.5, "expected +X normal, got {:?}", pen.normal);
    }

    #[test]
    fn minkowski_margin_shape_satisfies_support_sublinearity_on_all_cores() {
        use super::{ConvexBox, ConvexSegment, ConvexTriangle, MinkowskiMarginShape};
        use crate::hull::ConvexHull;
        use fs_geom::Aabb;

        let bx = MinkowskiMarginShape::new(
            ConvexBox::new(Aabb {
                min: Point3::new(-0.5, -0.25, -0.1),
                max: Point3::new(0.5, 0.25, 0.1),
            })
            .unwrap(),
            0.03,
        )
        .unwrap();
        let tri = MinkowskiMarginShape::new(
            ConvexTriangle::new([
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.0, 0.0, 0.0),
                Point3::new(0.2, 0.8, 0.0),
            ])
            .unwrap(),
            0.02,
        )
        .unwrap();
        let seg = MinkowskiMarginShape::new(
            ConvexSegment::new([Point3::new(-0.4, 0.1, 0.2), Point3::new(0.6, -0.3, 0.5)]).unwrap(),
            0.05,
        )
        .unwrap();
        let hull = MinkowskiMarginShape::new(
            ConvexHull::from_points(&[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.6, 0.5, 0.4],
            ])
            .unwrap(),
            0.015,
        )
        .unwrap();

        let dirs = [
            Vec3::new(1.0, 0.2, -0.3),
            Vec3::new(-0.4, 1.1, 0.5),
            Vec3::new(0.3, -0.7, 1.2),
            Vec3::new(-0.8, -0.6, -0.9),
            Vec3::new(0.0, 0.0, 1.0),
        ];

        fn assert_sublinear<S: ConvexSupportMap>(shape: &S, dirs: &[Vec3]) {
            let support_fn = |d: Vec3| -> f64 {
                let p = shape.support_point(d);
                d.x * p.x + d.y * p.y + d.z * p.z
            };
            for &d1 in dirs {
                for &d2 in dirs {
                    let sum = Vec3::new(d1.x + d2.x, d1.y + d2.y, d1.z + d2.z);
                    let lhs = support_fn(sum);
                    let rhs = support_fn(d1) + support_fn(d2);
                    let tol = 1.0e-12 * (1.0 + lhs.abs() + rhs.abs());
                    assert!(
                        lhs <= rhs + tol,
                        "{}: sublinearity violated: S(d1+d2)={lhs} > S(d1)+S(d2)={rhs}",
                        shape.name()
                    );
                }
            }
        }

        assert_sublinear(&bx, &dirs);
        assert_sublinear(&tri, &dirs);
        assert_sublinear(&seg, &dirs);
        assert_sublinear(&hull, &dirs);
    }

    #[test]
    fn minkowski_margin_preserves_exact_distances_and_flat_patch_area_on_sharp_shapes() {
        use super::{
            CONVEX_SEPARATION_DEFAULT_ITERATIONS, ConvexBox, ConvexSegment, ConvexTriangle,
            MinkowskiMarginShape, convex_separation, zero_margin_box_rounding_cap,
        };
        use crate::{convex_overlap_witness, convex_penetration_depth};
        use fs_alloc::{ArenaConfig, ArenaPool};
        use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
        use fs_geom::Aabb;

        // Sharp unit box at x in [-0.5, 0.5] with outer shell r_a = 0.02 vs
        // zero-thickness planar triangle at x = 0.70 with outer shell r_b = 0.03.
        // Core separation = 0.20 m -> outer separation = 0.20 - 0.05 = 0.15 m.
        let box_a = MinkowskiMarginShape::new(
            ConvexBox::new(Aabb {
                min: Point3::new(-0.5, -0.5, -0.5),
                max: Point3::new(0.5, 0.5, 0.5),
            })
            .unwrap(),
            0.02,
        )
        .unwrap();
        let tri_b = MinkowskiMarginShape::new(
            ConvexTriangle::new([
                Point3::new(0.70, -0.4, -0.4),
                Point3::new(0.70, 0.4, -0.4),
                Point3::new(0.70, 0.0, 0.4),
            ])
            .unwrap(),
            0.03,
        )
        .unwrap();
        // Segment at z = 0.80 with r_c = 0.05 -> gap from box_a (z_max = 0.50 + 0.02) = 0.23 m.
        let seg_c = MinkowskiMarginShape::new(
            ConvexSegment::new([Point3::new(-0.2, 0.0, 0.80), Point3::new(0.2, 0.0, 0.80)])
                .unwrap(),
            0.05,
        )
        .unwrap();

        let pool = ArenaPool::new(ArenaConfig::default());
        let gate = CancelGate::new_clock_free();
        pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 42,
                    kernel_id: 2,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            let sep_tri =
                convex_separation(&box_a, &tri_b, CONVEX_SEPARATION_DEFAULT_ITERATIONS, &cx)
                    .unwrap();
            assert!(sep_tri.separation_proven);
            assert!(
                sep_tri.lo <= 0.15 + 1.0e-12 && sep_tri.hi >= 0.15 - 1.0e-12,
                "expected bracket around 0.15, got [{}, {}]",
                sep_tri.lo,
                sep_tri.hi
            );
            assert!(
                sep_tri.hi - sep_tri.lo < 2.0e-2,
                "nonsmooth Frank-Wolfe bracket too wide: [{}, {}]",
                sep_tri.lo,
                sep_tri.hi
            );
            // Exact support plane separation along +X / -X equals 0.15 m to rounding precision
            // (sharp box corner x = 0.5 + 0.02 = 0.52; inflated triangle x = 0.70 - 0.03 = 0.67).
            let exact_plane_gap = tri_b.support_point(Vec3::new(-1.0, 0.0, 0.0)).x
                - box_a.support_point(Vec3::new(1.0, 0.0, 0.0)).x;
            assert!(
                (exact_plane_gap - 0.15).abs() < 1.0e-14,
                "outer Minkowski support gap mismatch: {exact_plane_gap}"
            );

            let sep_seg =
                convex_separation(&box_a, &seg_c, CONVEX_SEPARATION_DEFAULT_ITERATIONS, &cx)
                    .unwrap();
            assert!(sep_seg.separation_proven);
            assert!(
                sep_seg.lo <= 0.23 + 1.0e-12 && sep_seg.hi >= 0.23 - 1.0e-12,
                "expected bracket around 0.23, got [{}, {}]",
                sep_seg.lo,
                sep_seg.hi
            );

            // Overlapping shell-inflated 0-thickness triangle at x = 0.51 with r = 0.03
            // overlaps box_a (x_max = 0.52) by 0.04 m around x = 0.50.
            let tri_overlap = MinkowskiMarginShape::new(
                ConvexTriangle::new([
                    Point3::new(0.51, -0.3, -0.3),
                    Point3::new(0.51, 0.3, -0.3),
                    Point3::new(0.51, 0.0, 0.3),
                ])
                .unwrap(),
                0.03,
            )
            .unwrap();
            let witness = convex_overlap_witness(&box_a, &tri_overlap, Point3::new(0.495, 0.0, -0.1))
                .expect("margin-inflated planar triangle must provide a positive common ball");
            assert!(witness.inradius_lower() > 0.005);
            let pen = convex_penetration_depth(&box_a, &tri_overlap, &witness, 64, &cx).unwrap();
            assert!(
                pen.lo <= 0.04 + 1.0e-9 && pen.hi >= 0.04 - 1.0e-9,
                "expected penetration ~0.04, got [{}, {}]",
                pen.lo,
                pen.hi
            );
        });

        // Supporting face offset preserves exact polygon area (zero bevel shrinking)
        let core_face = [
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [0.5, 0.5, 0.5],
            [0.5, -0.5, 0.5],
        ];
        let mut shifted = [[0.0; 3]; 4];
        let n = box_a
            .offset_supporting_face(&core_face, [1.0, 0.0, 0.0], &mut shifted)
            .unwrap();
        assert_eq!(n, 4);
        for (s, c) in shifted.iter().zip(core_face.iter()) {
            assert!((s[0] - (c[0] + 0.02)).abs() < 1.0e-15);
            assert_eq!(s[1], c[1]);
            assert_eq!(s[2], c[2]);
        }
        let mut shifted_opp = [[0.0; 3]; 4];
        box_a
            .offset_supporting_face_opposing(&core_face, [-1.0, 0.0, 0.0], &mut shifted_opp)
            .unwrap();
        assert_eq!(shifted, shifted_opp);

        // Zero-margin box rounding cap bounds diagonal corner loss < slop
        let cap_bulky = zero_margin_box_rounding_cap(0.5, 1.0e-4).unwrap();
        assert_eq!(cap_bulky, 1.0e-4);
        assert!((3.0_f64.sqrt() - 1.0) * cap_bulky < 1.0e-4);
        let cap_thin = zero_margin_box_rounding_cap(1.0e-4, 1.0e-4).unwrap();
        assert_eq!(cap_thin, 5.0e-5);
        assert!(zero_margin_box_rounding_cap(0.0, 1.0e-4).is_err());
        assert!(zero_margin_box_rounding_cap(0.1, -1.0).is_err());
        assert!(MinkowskiMarginShape::new(box_a.into_core(), -1.0e-6).is_err());
    }
}
