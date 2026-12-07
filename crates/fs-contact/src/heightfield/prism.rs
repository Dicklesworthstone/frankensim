//! Primitive-vs-prism narrowphase kernels in heightfield-local coordinates
//! (bead `frankensim-mujoco-robotics-k6d9k.16`).
//!
//! Each kernel collides one validated bounded primitive (`Sphere`, `Capsule`,
//! `Box`, `Cylinder`, `Ellipsoid` from `fs_query::primitives`) against a single
//! 6-vertex CCW [`TrianglePrism`] of a [`HeightFieldChart`], applying internal-
//! edge and vertex-star Voronoi normal-cone clamping so rolling wheels, feet,
//! capsules, spheres, and boxes never snag on flat or smooth interior seams
//! while genuine convex ridges and steps expose their true obstacle normals.
//!
//! Zero heap allocations occur inside any kernel: all polygon clipping and
//! scratch buffers live on the stack.

use fs_geom::heightfield::{
    EdgeClampOutcome, FLAT_SEAM_TOLERANCE, HeightFieldChart, TriangleFeature, TrianglePrism,
    closest_point_on_triangle,
};
use fs_query::primitives::{
    ColliderPose, ColliderShape, ellipsoid_closest_point, segment_closest_weights,
};

use super::PrismContactKey;

/// Minimum admissible vector norm (matches `fs_query::primitives::MIN_VAL`).
const MIN_VAL: f64 = 1.0e-15;

/// Barycentric inside tolerance for projecting canonical plane contacts onto a
/// prism's top triangle or exterior quad.
const BARY_TOL: f64 = 1.0e-11;

/// Slight preference for face axes over edge-edge axes in SAT penetration
/// resolution (guards floating-point noise on flush face contacts without
/// suppressing genuine shallower convex-ridge edge contacts).
const SAT_EDGE_BIAS: f64 = 1.0e-7;

/// Maximum vertex count during Sutherland-Hodgman clipping of a quad (4 verts)
/// or triangle (3 verts) against up to 4 half-planes.
const MAX_CLIP_VERTS: usize = 12;

/// Iterations for exact 1D monotone subgradient bisection on `[0, 1]`
/// (`2^-64 < f64::EPSILON`, reaching full IEEE-754 double precision in `v`).
const SUBGRAD_BISECT_ITERS: usize = 64;

// ---------------------------------------------------------------------------
// Local pure-f64 vector helpers (no FMA, canonical +0.0 on unit vectors).
// ---------------------------------------------------------------------------

#[inline]
pub(super) fn canonical_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
pub(super) fn canonical_vec3(v: [f64; 3]) -> [f64; 3] {
    [
        canonical_zero(v[0]),
        canonical_zero(v[1]),
        canonical_zero(v[2]),
    ]
}

#[inline]
pub(super) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(super) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(super) fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub(super) fn add_scaled3(a: [f64; 3], b: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s]
}

#[inline]
pub(super) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(super) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(super) fn robust_norm3(a: [f64; 3]) -> f64 {
    let m = a[0].abs().max(a[1].abs()).max(a[2].abs());
    if m == 0.0 || !m.is_finite() {
        return m;
    }
    let b = [a[0] / m, a[1] / m, a[2] / m];
    m * dot3(b, b).sqrt()
}

#[inline]
pub(super) fn robust_unit3(a: [f64; 3]) -> Option<[f64; 3]> {
    if !(a[0].is_finite() && a[1].is_finite() && a[2].is_finite()) {
        return None;
    }
    let m = a[0].abs().max(a[1].abs()).max(a[2].abs());
    if m == 0.0 {
        return None;
    }
    let b = [a[0] / m, a[1] / m, a[2] / m];
    let len = dot3(b, b).sqrt();
    if !(len.is_finite() && len > 0.0) {
        return None;
    }
    Some(canonical_vec3([b[0] / len, b[1] / len, b[2] / len]))
}

/// Heightfield-local raw contact before world transform and frame construction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct LocalCandidate {
    pub(super) key: PrismContactKey,
    pub(super) position: [f64; 3],
    pub(super) normal: [f64; 3],
    pub(super) distance: f64,
    pub(super) intrinsic_tangent: Option<[f64; 3]>,
}

/// Zero-allocation collector backed by [`super::HeightFieldWorkspace`].
pub(super) struct LocalContactSink<'a> {
    pub(super) candidates: &'a mut Vec<LocalCandidate>,
    pub(super) clamped_normals: &'a mut usize,
    pub(super) rejected_ghost_contacts: &'a mut usize,
}

impl LocalContactSink<'_> {
    #[inline]
    fn push(
        &mut self,
        prism: &TrianglePrism,
        vert_idx: u8,
        position: [f64; 3],
        normal: [f64; 3],
        distance: f64,
        intrinsic_tangent: Option<[f64; 3]>,
    ) {
        self.candidates.push(LocalCandidate {
            key: PrismContactKey {
                row: prism.id.row as u32,
                col: prism.id.col as u32,
                tri: prism.id.tri,
                vert_idx,
            },
            position: canonical_vec3(position),
            normal: canonical_vec3(normal),
            distance: canonical_zero(distance),
            intrinsic_tangent,
        });
    }

    /// Apply heightfield feature normal-cone clamping; returns `Some(unit_normal)`
    /// if the contact survives or `None` when rejected as a ghost contact into
    /// an adjacent triangle.
    #[inline]
    fn clamp_top_feature(
        &mut self,
        chart: &HeightFieldChart,
        prism: &TrianglePrism,
        feature: TriangleFeature,
        n_raw: [f64; 3],
    ) -> Option<[f64; 3]> {
        let outcome = chart.clamp_feature_normal(prism.id, feature, n_raw)?;
        match outcome {
            EdgeClampOutcome::Unchanged(n) => Some(n),
            EdgeClampOutcome::Clamped(n) => {
                if robust_norm3(sub3(n, n_raw)) > FLAT_SEAM_TOLERANCE {
                    *self.clamped_normals += 1;
                }
                Some(n)
            }
            EdgeClampOutcome::RejectedIntoNeighbor { .. } => {
                *self.rejected_ghost_contacts += 1;
                None
            }
        }
    }
}

/// Dispatch one bounded primitive against one prism in heightfield-local coordinates.
pub(super) fn collide_primitive_prism(
    chart: &HeightFieldChart,
    prism: &TrianglePrism,
    shape: &ColliderShape,
    rel_pose: &ColliderPose,
    margin: f64,
    sink: &mut LocalContactSink<'_>,
) {
    match *shape {
        ColliderShape::Sphere { radius } => {
            collide_point_prism(
                chart,
                prism,
                rel_pose.position,
                radius,
                margin,
                0,
                None,
                sink,
            );
        }
        ColliderShape::Capsule {
            radius,
            half_length,
        } => {
            collide_capsule_prism(chart, prism, rel_pose, radius, half_length, margin, sink);
        }
        ColliderShape::Box { half_extents } => {
            collide_box_prism(chart, prism, rel_pose, half_extents, margin, sink);
        }
        ColliderShape::Cylinder {
            radius,
            half_length,
        } => {
            collide_cylinder_prism(chart, prism, rel_pose, radius, half_length, margin, sink);
        }
        ColliderShape::Ellipsoid { radii } => {
            collide_ellipsoid_prism(chart, prism, rel_pose, radii, margin, sink);
        }
        ColliderShape::Plane => {}
    }
}

// ---------------------------------------------------------------------------
// Shared geometry helpers (point-in-triangle, quad closest point, clipping)
// ---------------------------------------------------------------------------

/// True if point `q` (assumed on or near triangle `top`'s plane) lies within
/// the normal-extruded triangle boundary up to `BARY_TOL`.
#[inline]
fn point_in_extruded_triangle(q: [f64; 3], top: [[f64; 3]; 3], n_top: [f64; 3]) -> bool {
    let scale = robust_norm3(sub3(top[1], top[0]))
        .max(robust_norm3(sub3(top[2], top[1])))
        .max(robust_norm3(sub3(top[0], top[2])))
        .max(1.0e-12);
    let tol = BARY_TOL * scale;
    for k in 0..3 {
        let e = sub3(top[(k + 1) % 3], top[k]);
        let Some(out_dir) = robust_unit3(cross3(e, n_top)) else {
            return false;
        };
        if dot3(sub3(q, top[k]), out_dir) > tol {
            return false;
        }
    }
    true
}

/// Closest point on a vertical outer perimeter quad `[b0, b1, t1, t0]`.
#[inline]
fn closest_point_on_quad(
    p: [f64; 3],
    b0: [f64; 3],
    b1: [f64; 3],
    t1: [f64; 3],
    t0: [f64; 3],
) -> [f64; 3] {
    let (q1, _, _) = closest_point_on_triangle(p, b0, b1, t1);
    let (q2, _, _) = closest_point_on_triangle(p, b0, t1, t0);
    let d1 = sub3(p, q1);
    let d2 = sub3(p, q2);
    if dot3(d1, d1) <= dot3(d2, d2) { q1 } else { q2 }
}

/// True if `q` lies inside vertical exterior side quad `k` within tolerance.
#[inline]
fn point_in_outer_side_quad(q: [f64; 3], prism: &TrianglePrism, k: usize) -> bool {
    let k1 = (k + 1) % 3;
    let b0 = prism.bottom[k];
    let b1 = prism.bottom[k1];
    let t1 = prism.top[k1];
    let t0 = prism.top[k];
    let e_horiz = sub3(b1, b0);
    let len_h = robust_norm3(e_horiz);
    if len_h <= MIN_VAL {
        return false;
    }
    let e_dir = scale3(e_horiz, 1.0 / len_h);
    let s = dot3(sub3(q, b0), e_dir);
    let tol_h = BARY_TOL * len_h.max(1.0e-12);
    if s < -tol_h || s > len_h + tol_h {
        return false;
    }
    let u = (s / len_h).clamp(0.0, 1.0);
    let z_top = t0[2] + (t1[2] - t0[2]) * u;
    let z_bot = b0[2];
    let tol_z = BARY_TOL * (z_top - z_bot).abs().max(1.0);
    q[2] >= z_bot - tol_z && q[2] <= z_top + tol_z
}

/// Sutherland-Hodgman stack-buffer polygon clip against `dot(x - plane_pt, plane_out) <= tol`.
fn clip_polygon_against_plane(
    poly: &[[f64; 3]; MAX_CLIP_VERTS],
    count: usize,
    plane_pt: [f64; 3],
    plane_out: [f64; 3],
    tol: f64,
    out: &mut [[f64; 3]; MAX_CLIP_VERTS],
) -> usize {
    if count == 0 {
        return 0;
    }
    let mut d = [0.0_f64; MAX_CLIP_VERTS];
    for i in 0..count {
        d[i] = dot3(sub3(poly[i], plane_pt), plane_out);
    }
    let mut n_out = 0_usize;
    for i in 0..count {
        let j = (i + 1) % count;
        let in_i = d[i] <= tol;
        let in_j = d[j] <= tol;
        if in_i && n_out < MAX_CLIP_VERTS {
            out[n_out] = poly[i];
            n_out += 1;
        }
        if in_i != in_j && n_out < MAX_CLIP_VERTS {
            let denom = d[i] - d[j];
            if denom.abs() > MIN_VAL {
                let t = (d[i] / denom).clamp(0.0, 1.0);
                out[n_out] = add_scaled3(poly[i], sub3(poly[j], poly[i]), t);
                n_out += 1;
            }
        }
    }
    n_out
}

/// True if horizontal unit normal `n` (`n[2] ≈ 0`) points into the outward 2D
/// normal cone of outer perimeter vertex `(vr, vc)`.
fn horizontal_normal_in_boundary_cone(
    chart: &HeightFieldChart,
    vr: usize,
    vc: usize,
    n: [f64; 3],
) -> bool {
    let on_left = vc == 0;
    let on_right = vc == chart.ncell_cols();
    let on_bottom = vr == 0;
    let on_top = vr == chart.ncell_rows();
    if !(on_left || on_right || on_bottom || on_top) {
        return false;
    }
    let x_ok = if on_left && !on_right {
        n[0] <= FLAT_SEAM_TOLERANCE
    } else if on_right && !on_left {
        n[0] >= -FLAT_SEAM_TOLERANCE
    } else {
        n[0].abs() <= FLAT_SEAM_TOLERANCE
    };
    let y_ok = if on_bottom && !on_top {
        n[1] <= FLAT_SEAM_TOLERANCE
    } else if on_top && !on_bottom {
        n[1] >= -FLAT_SEAM_TOLERANCE
    } else {
        n[1].abs() <= FLAT_SEAM_TOLERANCE
    };
    x_ok && y_ok
}

/// Clamp a candidate normal on an outer vertical perimeter wall so coplanar
/// border wall seams experience zero lateral ghost tilt.
fn clamp_outer_wall_normal(
    chart: &HeightFieldChart,
    prism: &TrianglePrism,
    k: usize,
    q: [f64; 3],
    n_raw: [f64; 3],
) -> Option<[f64; 3]> {
    let n_wall = prism.side_normals[k];
    if dot3(n_raw, n_wall) < -FLAT_SEAM_TOLERANCE {
        return None;
    }
    let k1 = (k + 1) % 3;
    let e_len = robust_norm3(sub3(prism.bottom[k1], prism.bottom[k])).max(1.0e-12);
    let near_v0 = robust_norm3([q[0] - prism.bottom[k][0], q[1] - prism.bottom[k][1], 0.0])
        <= 1.0e-11 * e_len;
    let near_v1 = robust_norm3([q[0] - prism.bottom[k1][0], q[1] - prism.bottom[k1][1], 0.0])
        <= 1.0e-11 * e_len;
    let near_bot = (q[2] - prism.bottom[k][2]).abs() <= 1.0e-11;

    // On a flat perimeter wall interior, normal is strictly `n_wall`.
    if !near_v0 && !near_v1 && !near_bot {
        return Some(n_wall);
    }
    if near_v0 {
        let (vr, vc) = prism.grid_vertices[k];
        if !horizontal_normal_in_boundary_cone(chart, vr, vc, [n_raw[0], n_raw[1], 0.0]) {
            return None;
        }
    }
    if near_v1 {
        let (vr, vc) = prism.grid_vertices[k1];
        if !horizontal_normal_in_boundary_cone(chart, vr, vc, [n_raw[0], n_raw[1], 0.0]) {
            return None;
        }
    }
    if near_bot && n_raw[2] < 0.0 {
        return Some(n_raw);
    }
    if n_raw[2].abs() <= FLAT_SEAM_TOLERANCE {
        Some(robust_unit3([n_raw[0], n_raw[1], 0.0]).unwrap_or(n_wall))
    } else {
        Some(n_raw)
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: Point / Sphere vs Prism
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn collide_point_prism(
    chart: &HeightFieldChart,
    prism: &TrianglePrism,
    center: [f64; 3],
    radius: f64,
    margin: f64,
    vert_idx: u8,
    intrinsic_tangent: Option<[f64; 3]>,
    sink: &mut LocalContactSink<'_>,
) {
    let n_top = prism.top_normal;
    let d_top = dot3(sub3(center, prism.top[0]), n_top);
    let d_bot = prism.bottom[0][2] - center[2];
    let d_side = [
        dot3(sub3(center, prism.top[0]), prism.side_normals[0]),
        dot3(sub3(center, prism.top[1]), prism.side_normals[1]),
        dot3(sub3(center, prism.top[2]), prism.side_normals[2]),
    ];

    // Inside (or on boundary of) the convex 6-vertex prism: exit through the
    // shallowest EXTERIOR face (never an internal shared vertical wall!).
    if d_top <= 0.0 && d_bot <= 0.0 && d_side[0] <= 0.0 && d_side[1] <= 0.0 && d_side[2] <= 0.0 {
        let mut best_d = d_top;
        let mut best_n = n_top;
        for k in 0..3 {
            if prism.neighbors[k].is_none() && d_side[k] > best_d {
                best_d = d_side[k];
                best_n = prism.side_normals[k];
            }
        }
        if d_bot > best_d {
            best_d = d_bot;
            best_n = [0.0, 0.0, -1.0];
        }
        let dist = best_d - radius;
        if dist <= margin {
            let pos = add_scaled3(center, best_n, -0.5 * dist - radius);
            sink.push(prism, vert_idx, pos, best_n, dist, intrinsic_tangent);
        }
        return;
    }

    // Outside the prism: find the closest point among EXTERIOR surfaces only
    // (top triangle, outer perimeter side quads, and bottom triangle).
    let reach = radius + margin;
    let reach_sq = reach * reach;

    #[derive(Clone, Copy)]
    enum BestHit {
        Top {
            q: [f64; 3],
            feat: TriangleFeature,
            d_len: f64,
        },
        OuterWall {
            k: usize,
            q: [f64; 3],
            d_len: f64,
        },
        Bottom {
            q: [f64; 3],
            feat: TriangleFeature,
            d_len: f64,
        },
    }

    let mut best_d2 = reach_sq * (1.0 + 1.0e-12) + 1.0e-30;
    let mut best_hit: Option<BestHit> = None;

    // 1. Elevated top triangle.
    let (qt, feat_t, _) =
        closest_point_on_triangle(center, prism.top[0], prism.top[1], prism.top[2]);
    let diff_t = sub3(center, qt);
    let d2_t = dot3(diff_t, diff_t);
    let top_backface = feat_t == TriangleFeature::Face && d_top < 0.0;
    if !top_backface && d2_t <= best_d2 {
        let d_len = robust_norm3(diff_t);
        if d_len - radius <= margin {
            best_d2 = d2_t;
            best_hit = Some(BestHit::Top {
                q: qt,
                feat: feat_t,
                d_len,
            });
        }
    }

    // 2. Outer perimeter vertical side quads (skip internal shared walls).
    for k in 0..3 {
        if prism.neighbors[k].is_some() || d_side[k] < 0.0 {
            continue;
        }
        let k1 = (k + 1) % 3;
        let qw = closest_point_on_quad(
            center,
            prism.bottom[k],
            prism.bottom[k1],
            prism.top[k1],
            prism.top[k],
        );
        let diff_w = sub3(center, qw);
        let d2_w = dot3(diff_w, diff_w);
        // Strictly smaller so ties on the top perimeter edge defer to `Top`
        // (whose dihedral wedge spans `[n_top, n_wall]`).
        if d2_w < best_d2 - 1.0e-24 {
            let d_len = robust_norm3(diff_w);
            if d_len - radius <= margin {
                best_d2 = d2_w;
                best_hit = Some(BestHit::OuterWall { k, q: qw, d_len });
            }
        }
    }

    // 3. Flat bottom face (`z = -base_thickness_m`).
    if d_bot >= 0.0 {
        let (qb, feat_b, _) =
            closest_point_on_triangle(center, prism.bottom[0], prism.bottom[2], prism.bottom[1]);
        let diff_b = sub3(center, qb);
        let d2_b = dot3(diff_b, diff_b);
        if d2_b < best_d2 - 1.0e-24 {
            let d_len = robust_norm3(diff_b);
            if d_len - radius <= margin {
                best_hit = Some(BestHit::Bottom {
                    q: qb,
                    feat: feat_b,
                    d_len,
                });
            }
        }
    }

    let Some(hit) = best_hit else {
        return;
    };

    match hit {
        BestHit::Top { q, feat, d_len } => {
            let dist = d_len - radius;
            let n_raw = if d_len < MIN_VAL {
                n_top
            } else {
                robust_unit3(sub3(center, q)).unwrap_or(n_top)
            };
            let n_fin = match feat {
                TriangleFeature::Face => n_top,
                TriangleFeature::Edge(_) | TriangleFeature::Vertex(_) => {
                    let Some(n) = sink.clamp_top_feature(chart, prism, feat, n_raw) else {
                        return;
                    };
                    n
                }
            };
            let pos = add_scaled3(q, n_fin, 0.5 * dist);
            sink.push(prism, vert_idx, pos, n_fin, dist, intrinsic_tangent);
        }
        BestHit::OuterWall { k, q, d_len } => {
            let dist = d_len - radius;
            let n_wall = prism.side_normals[k];
            let n_raw = if d_len < MIN_VAL {
                n_wall
            } else {
                robust_unit3(sub3(center, q)).unwrap_or(n_wall)
            };
            let Some(n_fin) = clamp_outer_wall_normal(chart, prism, k, q, n_raw) else {
                *sink.rejected_ghost_contacts += 1;
                return;
            };
            let pos = add_scaled3(q, n_fin, 0.5 * dist);
            sink.push(prism, vert_idx, pos, n_fin, dist, intrinsic_tangent);
        }
        BestHit::Bottom { q, feat, d_len } => {
            let dist = d_len - radius;
            let n_bot = [0.0, 0.0, -1.0];
            let n_raw = if d_len < MIN_VAL {
                n_bot
            } else {
                robust_unit3(sub3(center, q)).unwrap_or(n_bot)
            };
            // On interior flat bottom seams, reject tilted ghost normals.
            if feat != TriangleFeature::Face {
                let is_outer = match feat {
                    TriangleFeature::Face => false,
                    // Bottom triangle vertex order is `[b0, b2, b1]`, mapping
                    // edge 0 -> b0-b2 (side 2), edge 1 -> b2-b1 (side 1), edge 2 -> b1-b0 (side 0).
                    TriangleFeature::Edge(0) => prism.neighbors[2].is_none(),
                    TriangleFeature::Edge(1) => prism.neighbors[1].is_none(),
                    TriangleFeature::Edge(2) => prism.neighbors[0].is_none(),
                    TriangleFeature::Vertex(0) => {
                        let (vr, vc) = prism.grid_vertices[0];
                        chart.is_boundary_vertex(vr, vc)
                    }
                    TriangleFeature::Vertex(1) => {
                        let (vr, vc) = prism.grid_vertices[2];
                        chart.is_boundary_vertex(vr, vc)
                    }
                    TriangleFeature::Vertex(2) => {
                        let (vr, vc) = prism.grid_vertices[1];
                        chart.is_boundary_vertex(vr, vc)
                    }
                    TriangleFeature::Edge(_) | TriangleFeature::Vertex(_) => false,
                };
                if !is_outer && robust_norm3(sub3(n_raw, n_bot)) > FLAT_SEAM_TOLERANCE {
                    *sink.rejected_ghost_contacts += 1;
                    return;
                }
            }
            let n_fin = if feat == TriangleFeature::Face {
                n_bot
            } else if robust_norm3(sub3(n_raw, n_bot)) <= FLAT_SEAM_TOLERANCE {
                n_bot
            } else {
                n_raw
            };
            let pos = add_scaled3(q, n_fin, 0.5 * dist);
            sink.push(prism, vert_idx, pos, n_fin, dist, intrinsic_tangent);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Capsule vs Prism
// ---------------------------------------------------------------------------

/// Clip segment `s0 + t * (s1 - s0)` (`t in [0, 1]`) against the 5 convex
/// prism half-spaces. Returns `Some((t_lo, t_hi))` when non-empty.
fn clip_segment_to_prism(s0: [f64; 3], s1: [f64; 3], prism: &TrianglePrism) -> Option<(f64, f64)> {
    let dir = sub3(s1, s0);
    let mut t_lo = 0.0_f64;
    let mut t_hi = 1.0_f64;

    let planes = [
        (prism.top[0], prism.top_normal),
        (prism.bottom[0], [0.0, 0.0, -1.0]),
        (prism.top[0], prism.side_normals[0]),
        (prism.top[1], prism.side_normals[1]),
        (prism.top[2], prism.side_normals[2]),
    ];
    for (pt, n) in planes {
        let num = dot3(sub3(s0, pt), n);
        let den = dot3(dir, n);
        if den.abs() <= MIN_VAL {
            if num > 0.0 {
                return None;
            }
        } else {
            let t = -num / den;
            if den < 0.0 {
                t_lo = t_lo.max(t);
            } else {
                t_hi = t_hi.min(t);
            }
            if t_lo > t_hi {
                return None;
            }
        }
    }
    Some((t_lo, t_hi))
}

fn collide_capsule_prism(
    chart: &HeightFieldChart,
    prism: &TrianglePrism,
    rel_pose: &ColliderPose,
    radius: f64,
    half_length: f64,
    margin: f64,
    sink: &mut LocalContactSink<'_>,
) {
    let axis = rel_pose.axis(2);
    let seg = scale3(axis, half_length);
    let s0 = sub3(rel_pose.position, seg);
    let s1 = add3(rel_pose.position, seg);
    let s_dir = sub3(s1, s0);

    // Quick separation checks against the 5 prism face planes.
    let reach = radius + margin;
    let n_top = prism.top_normal;
    if dot3(sub3(s0, prism.top[0]), n_top).min(dot3(sub3(s1, prism.top[0]), n_top)) > reach {
        return;
    }
    let bz = prism.bottom[0][2];
    if (bz - s0[2]).min(bz - s1[2]) > reach {
        return;
    }
    for k in 0..3 {
        let sn = prism.side_normals[k];
        if dot3(sub3(s0, prism.top[k]), sn).min(dot3(sub3(s1, prism.top[k]), sn)) > reach {
            return;
        }
    }

    let hint = Some(axis);

    // 1. Both capsule segment endpoints (exact match with `plane_capsule` on flat/inclined terrain).
    collide_point_prism(chart, prism, s1, radius, margin, 0, hint, sink);
    collide_point_prism(chart, prism, s0, radius, margin, 1, hint, sink);

    // 2. Interior segment points vs non-flat top edges (e.g. capsule bridging a
    //    convex ridge, curb, or outer footprint edge while both ends hover).
    let mut slot = 2_u8;
    for k in 0..3_usize {
        if chart.is_interior_flat_edge(prism.id, k as u8) {
            continue;
        }
        let e0 = prism.top[k];
        let e1 = prism.top[(k + 1) % 3];
        let e_dir = sub3(e1, e0);
        let sc = segment_closest_weights(s0, s1, e0, e1);
        for w in &sc.weights[..sc.count] {
            let u = w[0];
            let v = w[1];
            // Endpoints already evaluated in Step 1.
            if u <= 1.0e-9 || u >= 1.0 - 1.0e-9 {
                continue;
            }
            let ps = add_scaled3(s0, s_dir, u);
            let pe = add_scaled3(e0, e_dir, v);
            let diff = sub3(ps, pe);
            let d_len = robust_norm3(diff);
            let dist = d_len - radius;
            if dist > margin {
                continue;
            }
            let feat = if v <= 1.0e-12 {
                TriangleFeature::Vertex(k as u8)
            } else if v >= 1.0 - 1.0e-12 {
                TriangleFeature::Vertex(((k + 1) % 3) as u8)
            } else {
                TriangleFeature::Edge(k as u8)
            };
            let n_raw = if d_len < MIN_VAL {
                n_top
            } else {
                robust_unit3(diff).unwrap_or(n_top)
            };
            if let Some(n_fin) = sink.clamp_top_feature(chart, prism, feat, n_raw) {
                let pos = add_scaled3(pe, n_fin, 0.5 * dist);
                sink.push(prism, slot, pos, n_fin, dist, hint);
                slot = slot.saturating_add(1);
            }
        }
    }

    // 3. Exterior vertical perimeter pillar edges (for horizontal capsule striking a corner cliff).
    for k in 0..3_usize {
        let (vr, vc) = prism.grid_vertices[k];
        let is_corner =
            (vr == 0 || vr == chart.ncell_rows()) && (vc == 0 || vc == chart.ncell_cols());
        if !is_corner {
            continue;
        }
        let b = prism.bottom[k];
        let t = prism.top[k];
        let sc = segment_closest_weights(s0, s1, b, t);
        for w in &sc.weights[..sc.count] {
            let u = w[0];
            let v = w[1];
            if u <= 1.0e-9 || u >= 1.0 - 1.0e-9 || v <= 1.0e-9 || v >= 1.0 - 1.0e-9 {
                continue;
            }
            let ps = add_scaled3(s0, s_dir, u);
            let pe = [b[0], b[1], b[2] + (t[2] - b[2]) * v];
            let diff = sub3(ps, pe);
            let d_len = robust_norm3(diff);
            let dist = d_len - radius;
            if dist > margin || d_len < MIN_VAL {
                continue;
            }
            if let Some(n_raw) = robust_unit3(diff)
                && horizontal_normal_in_boundary_cone(chart, vr, vc, [n_raw[0], n_raw[1], 0.0])
            {
                let pos = add_scaled3(pe, n_raw, 0.5 * dist);
                sink.push(prism, slot, pos, n_raw, dist, hint);
                slot = slot.saturating_add(1);
            }
        }
    }

    // 4. Deep piercing case: both endpoints lie outside the prism while the
    //    middle of the capsule axis slices straight through a sharp ridge prism
    //    (skip when all 3 edges are interior flat seams, where an endpoint owns
    //    the deeper contact).
    let has_non_flat_edge = (0..3_u8).any(|k| !chart.is_interior_flat_edge(prism.id, k));
    if has_non_flat_edge
        && let Some((t_lo, t_hi)) = clip_segment_to_prism(s0, s1, prism)
        && t_lo > 1.0e-9
        && t_hi < 1.0 - 1.0e-9
    {
        let t_mid = 0.5 * (t_lo + t_hi);
        let p_mid = add_scaled3(s0, s_dir, t_mid);
        collide_point_prism(chart, prism, p_mid, radius, margin, slot, hint, sink);
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Box vs Prism (SAT + Voronoi Normal-Cone Admissibility + Clipping)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum BoxPrismAxis {
    PrismTop,
    PrismBottom,
    PrismOuterSide(usize),
    BoxFace {
        axis: usize,
        sign: f64,
    },
    EdgeEdge {
        box_axis: usize,
        prism_edge: usize,
        is_vertical: bool,
    },
    ClampedConvexEdge {
        prism_edge: usize,
        normal: [f64; 3],
    },
    ClampedConvexVertex {
        vertex_idx: usize,
        normal: [f64; 3],
    },
}

#[derive(Clone, Copy)]
enum SupportAdmissibility {
    Admissible,
    /// Rejected internal-seam edge axis whose nearest convex neighbor normal
    /// should also be tested as a candidate SAT axis (prevents upward curb-pop).
    ClampedConvexEdge {
        prism_edge: usize,
        normal: [f64; 3],
    },
    /// Rejected internal-seam vertex axis whose nearest convex ridge normal
    /// should also be tested as a candidate SAT axis.
    ClampedConvexVertex {
        vertex_idx: usize,
        normal: [f64; 3],
    },
    Rejected,
}

#[inline]
fn box_support_radius(ba: &[[f64; 3]; 3], h: [f64; 3], n: [f64; 3]) -> f64 {
    dot3(n, ba[0]).abs() * h[0] + dot3(n, ba[1]).abs() * h[1] + dot3(n, ba[2]).abs() * h[2]
}

#[inline]
fn prism_proj_bounds(pverts: &[[f64; 3]; 6], n: [f64; 3]) -> (f64, f64) {
    let mut lo = dot3(pverts[0], n);
    let mut hi = lo;
    for &v in &pverts[1..] {
        let p = dot3(v, n);
        lo = lo.min(p);
        hi = hi.max(p);
    }
    (lo, hi)
}

/// Determine whether candidate outward normal `n` (pointing from prism toward
/// box) is supported by an admissible exterior normal cone on `prism`.
fn classify_prism_support_normal(
    chart: &HeightFieldChart,
    prism: &TrianglePrism,
    pverts: &[[f64; 3]; 6],
    n: [f64; 3],
    prism_max: f64,
    sup_tol: f64,
) -> SupportAdmissibility {
    let mut top_mask = 0_u8;
    let mut bot_mask = 0_u8;
    for i in 0..3 {
        if dot3(pverts[i], n) >= prism_max - sup_tol {
            top_mask |= 1 << i;
        }
        if dot3(pverts[3 + i], n) >= prism_max - sup_tol {
            bot_mask |= 1 << i;
        }
    }

    let edge_from_2bits = |mask: u8| -> Option<usize> {
        match mask {
            0b011 => Some(0),
            0b110 => Some(1),
            0b101 => Some(2),
            _ => None,
        }
    };
    let vert_from_1bit = |mask: u8| -> Option<usize> {
        match mask {
            0b001 => Some(0),
            0b010 => Some(1),
            0b100 => Some(2),
            _ => None,
        }
    };

    if top_mask == 0b111 {
        // Flush with `PrismTop`, already evaluated directly.
        return SupportAdmissibility::Rejected;
    }

    if bot_mask == 0 {
        if let Some(k) = edge_from_2bits(top_mask) {
            return match chart.clamp_edge_normal(prism.id, k as u8, n) {
                Some(EdgeClampOutcome::Unchanged(_)) => SupportAdmissibility::Admissible,
                Some(EdgeClampOutcome::Clamped(clamped)) => {
                    if robust_norm3(sub3(n, clamped)) <= 1.0e-9 {
                        SupportAdmissibility::Admissible
                    } else if prism.neighbors[k].is_some()
                        && !chart.is_interior_flat_edge(prism.id, k as u8)
                        && robust_norm3(sub3(clamped, prism.top_normal)) > FLAT_SEAM_TOLERANCE
                    {
                        SupportAdmissibility::ClampedConvexEdge {
                            prism_edge: k,
                            normal: clamped,
                        }
                    } else {
                        SupportAdmissibility::Rejected
                    }
                }
                Some(EdgeClampOutcome::RejectedIntoNeighbor { clamped_normal }) => {
                    if prism.neighbors[k].is_some()
                        && !chart.is_interior_flat_edge(prism.id, k as u8)
                        && robust_norm3(sub3(clamped_normal, prism.top_normal))
                            > FLAT_SEAM_TOLERANCE
                    {
                        SupportAdmissibility::ClampedConvexEdge {
                            prism_edge: k,
                            normal: clamped_normal,
                        }
                    } else {
                        SupportAdmissibility::Rejected
                    }
                }
                None => SupportAdmissibility::Rejected,
            };
        }
        if let Some(vi) = vert_from_1bit(top_mask) {
            let (vr, vc) = prism.grid_vertices[vi];
            return match chart.clamp_vertex_normal(prism.id, vi as u8, n) {
                Some(EdgeClampOutcome::Unchanged(_)) => SupportAdmissibility::Admissible,
                Some(EdgeClampOutcome::Clamped(clamped)) => {
                    if robust_norm3(sub3(n, clamped)) <= 1.0e-9 {
                        SupportAdmissibility::Admissible
                    } else if !chart.is_interior_flat_vertex(vr, vc)
                        && robust_norm3(sub3(clamped, prism.top_normal)) > FLAT_SEAM_TOLERANCE
                    {
                        SupportAdmissibility::ClampedConvexVertex {
                            vertex_idx: vi,
                            normal: clamped,
                        }
                    } else {
                        SupportAdmissibility::Rejected
                    }
                }
                Some(EdgeClampOutcome::RejectedIntoNeighbor { clamped_normal }) => {
                    if !chart.is_interior_flat_vertex(vr, vc)
                        && robust_norm3(sub3(clamped_normal, prism.top_normal))
                            > FLAT_SEAM_TOLERANCE
                    {
                        SupportAdmissibility::ClampedConvexVertex {
                            vertex_idx: vi,
                            normal: clamped_normal,
                        }
                    } else {
                        SupportAdmissibility::Rejected
                    }
                }
                None => SupportAdmissibility::Rejected,
            };
        }
    }

    // Vertical side face or vertical pillar edge (`n[2] ≈ 0`).
    if top_mask != 0 && bot_mask != 0 {
        if let Some(k) = edge_from_2bits(top_mask) {
            if prism.neighbors[k].is_none() {
                return SupportAdmissibility::Admissible;
            }
            // Internal edge on a steep convex step (e.g. horizontal `-x` hitting
            // the top lip of an 85-deg riser): expose the riser's true normal.
            if let Some(EdgeClampOutcome::RejectedIntoNeighbor { clamped_normal }) =
                chart.clamp_edge_normal(prism.id, k as u8, n)
                && !chart.is_interior_flat_edge(prism.id, k as u8)
                && robust_norm3(sub3(clamped_normal, prism.top_normal)) > FLAT_SEAM_TOLERANCE
            {
                return SupportAdmissibility::ClampedConvexEdge {
                    prism_edge: k,
                    normal: clamped_normal,
                };
            }
            return SupportAdmissibility::Rejected;
        }
        if let Some(vi) = vert_from_1bit(top_mask) {
            let (vr, vc) = prism.grid_vertices[vi];
            if horizontal_normal_in_boundary_cone(chart, vr, vc, [n[0], n[1], 0.0]) {
                return SupportAdmissibility::Admissible;
            }
            if let Some(EdgeClampOutcome::RejectedIntoNeighbor { clamped_normal }) =
                chart.clamp_vertex_normal(prism.id, vi as u8, n)
                && !chart.is_interior_flat_vertex(vr, vc)
                && robust_norm3(sub3(clamped_normal, prism.top_normal)) > FLAT_SEAM_TOLERANCE
            {
                return SupportAdmissibility::ClampedConvexVertex {
                    vertex_idx: vi,
                    normal: clamped_normal,
                };
            }
            return SupportAdmissibility::Rejected;
        }
    }

    // Bottom face features (`top_mask == 0`, `n[2] < 0`).
    if top_mask == 0 {
        if bot_mask == 0b111 {
            return SupportAdmissibility::Rejected; // Already covered by PrismBottom.
        }
        if let Some(k) = edge_from_2bits(bot_mask) {
            return if prism.neighbors[k].is_none() {
                SupportAdmissibility::Admissible
            } else {
                SupportAdmissibility::Rejected
            };
        }
        if let Some(vi) = vert_from_1bit(bot_mask) {
            let (vr, vc) = prism.grid_vertices[vi];
            return if chart.is_boundary_vertex(vr, vc) {
                SupportAdmissibility::Admissible
            } else {
                SupportAdmissibility::Rejected
            };
        }
    }

    SupportAdmissibility::Rejected
}

/// Build the 4 CCW vertices of the box face whose outward normal is `sign * ba[face_axis]`.
fn box_face_quad(
    bc: [f64; 3],
    ba: &[[f64; 3]; 3],
    h: [f64; 3],
    face_axis: usize,
    sign: f64,
) -> [[f64; 3]; 4] {
    let u_ax = (face_axis + 1) % 3;
    let v_ax = (face_axis + 2) % 3;
    let fc = add_scaled3(bc, ba[face_axis], sign * h[face_axis]);
    let du = scale3(ba[u_ax], h[u_ax]);
    let dv = scale3(ba[v_ax], h[v_ax]);
    if sign > 0.0 {
        [
            sub3(sub3(fc, du), dv),
            sub3(add3(fc, du), dv),
            add3(add3(fc, du), dv),
            add3(sub3(fc, du), dv),
        ]
    } else {
        [
            sub3(sub3(fc, du), dv),
            add3(sub3(fc, du), dv),
            add3(add3(fc, du), dv),
            sub3(add3(fc, du), dv),
        ]
    }
}

/// Choose the box face whose outward normal minimizes `dot(face_n, ref_normal)`.
fn most_opposing_box_face(ba: &[[f64; 3]; 3], ref_normal: [f64; 3]) -> (usize, f64) {
    let mut best_axis = 0_usize;
    let mut best_sign = 1.0_f64;
    let mut best_dot = f64::INFINITY;
    for (ax, axis_vec) in ba.iter().enumerate() {
        let d = dot3(*axis_vec, ref_normal);
        if d < best_dot {
            best_dot = d;
            best_axis = ax;
            best_sign = 1.0;
        }
        if -d < best_dot {
            best_dot = -d;
            best_axis = ax;
            best_sign = -1.0;
        }
    }
    (best_axis, best_sign)
}

/// Clip a 2-point segment `[a, b]` against a box (6 half-planes `|dot(p - bc, ba[i])| <= h[i] + tol`).
fn clip_segment_to_box(
    a: [f64; 3],
    b: [f64; 3],
    bc: [f64; 3],
    ba: &[[f64; 3]; 3],
    h: [f64; 3],
    tol: f64,
) -> Option<([f64; 3], [f64; 3])> {
    let dir = sub3(b, a);
    let mut t_lo = 0.0_f64;
    let mut t_hi = 1.0_f64;
    for i in 0..3 {
        let o = dot3(sub3(a, bc), ba[i]);
        let d = dot3(dir, ba[i]);
        let lim = h[i] + tol;
        if d.abs() <= MIN_VAL {
            if o < -lim || o > lim {
                return None;
            }
        } else {
            let mut t0 = (-lim - o) / d;
            let mut t1 = (lim - o) / d;
            if t0 > t1 {
                core::mem::swap(&mut t0, &mut t1);
            }
            t_lo = t_lo.max(t0);
            t_hi = t_hi.min(t1);
            if t_lo > t_hi {
                return None;
            }
        }
    }
    Some((add_scaled3(a, dir, t_lo), add_scaled3(a, dir, t_hi)))
}

#[allow(clippy::too_many_lines)]
fn collide_box_prism(
    chart: &HeightFieldChart,
    prism: &TrianglePrism,
    rel_pose: &ColliderPose,
    h: [f64; 3],
    margin: f64,
    sink: &mut LocalContactSink<'_>,
) {
    let bc = rel_pose.position;
    let ba = [rel_pose.axis(0), rel_pose.axis(1), rel_pose.axis(2)];
    let pverts = [
        prism.top[0],
        prism.top[1],
        prism.top[2],
        prism.bottom[0],
        prism.bottom[1],
        prism.bottom[2],
    ];

    let edge_scale = robust_norm3(sub3(prism.top[1], prism.top[0]))
        .max(robust_norm3(sub3(prism.top[2], prism.top[1])))
        .max(robust_norm3(sub3(prism.top[0], prism.top[2])));
    let scale = h[0].max(h[1]).max(h[2]).max(edge_scale).max(1.0e-6);
    let sup_tol = 1.0e-9 * scale;
    let clip_tol = 1.0e-11 * scale;

    // 1. Prism top face (always admissible).
    let n_top = prism.top_normal;
    let gap_top = (dot3(bc, n_top) - box_support_radius(&ba, h, n_top)) - dot3(prism.top[0], n_top);
    if gap_top > margin {
        return;
    }
    let mut best_gap = gap_top;
    let mut best_normal = n_top;
    let mut best_kind = BoxPrismAxis::PrismTop;
    let mut best_is_face = true;

    // 2. Prism bottom face (always admissible).
    let n_bot = [0.0, 0.0, -1.0];
    let gap_bot = (prism.bottom[0][2] - bc[2]) - box_support_radius(&ba, h, n_bot);
    if gap_bot > margin {
        return;
    }
    if gap_bot > best_gap {
        best_gap = gap_bot;
        best_normal = n_bot;
        best_kind = BoxPrismAxis::PrismBottom;
    }

    // 3. Prism 3 vertical side faces (always separate; only outer perimeter can win).
    for k in 0..3 {
        let sn = prism.side_normals[k];
        let gap = (dot3(bc, sn) - box_support_radius(&ba, h, sn)) - dot3(prism.top[k], sn);
        if gap > margin {
            return;
        }
        if prism.neighbors[k].is_none() && gap > best_gap {
            best_gap = gap;
            best_normal = sn;
            best_kind = BoxPrismAxis::PrismOuterSide(k);
        }
    }

    // Helper closure to test a clamped convex ridge normal as an admissible face axis.
    let consider_clamped_convex = |kind: BoxPrismAxis,
                                   cn: [f64; 3],
                                   best_gap: &mut f64,
                                   best_normal: &mut [f64; 3],
                                   best_kind: &mut BoxPrismAxis,
                                   best_is_face: &mut bool|
     -> bool {
        let (_, pmax) = prism_proj_bounds(&pverts, cn);
        let gap = (dot3(bc, cn) - box_support_radius(&ba, h, cn)) - pmax;
        if gap > margin {
            return false; // Separated!
        }
        if gap > *best_gap + 1.0e-12 * scale {
            *best_gap = gap;
            *best_normal = cn;
            *best_kind = kind;
            *best_is_face = true;
        }
        true
    };

    let mut ghost_axis_rejected = false;

    // 4. Box 3 face axes (`±ba[i]`).
    for (i, &axis_vec) in ba.iter().enumerate() {
        let c_proj = dot3(bc, axis_vec);
        let (p_min, p_max) = prism_proj_bounds(&pverts, axis_vec);
        let gap_pos = (c_proj - h[i]) - p_max; // normal = +axis_vec
        let gap_neg = p_min - (c_proj + h[i]); // normal = -axis_vec
        if gap_pos > margin || gap_neg > margin {
            return;
        }
        let (gap, sign, n, sup_max) = if gap_pos >= gap_neg {
            (gap_pos, 1.0, axis_vec, p_max)
        } else {
            (gap_neg, -1.0, scale3(axis_vec, -1.0), -p_min)
        };
        if gap > best_gap + 1.0e-12 * scale {
            match classify_prism_support_normal(chart, prism, &pverts, n, sup_max, sup_tol) {
                SupportAdmissibility::Admissible => {
                    best_gap = gap;
                    best_normal = canonical_vec3(n);
                    best_kind = BoxPrismAxis::BoxFace { axis: i, sign };
                    best_is_face = true;
                }
                SupportAdmissibility::ClampedConvexEdge { prism_edge, normal } => {
                    if !consider_clamped_convex(
                        BoxPrismAxis::ClampedConvexEdge { prism_edge, normal },
                        normal,
                        &mut best_gap,
                        &mut best_normal,
                        &mut best_kind,
                        &mut best_is_face,
                    ) {
                        return;
                    }
                }
                SupportAdmissibility::ClampedConvexVertex { vertex_idx, normal } => {
                    if !consider_clamped_convex(
                        BoxPrismAxis::ClampedConvexVertex { vertex_idx, normal },
                        normal,
                        &mut best_gap,
                        &mut best_normal,
                        &mut best_kind,
                        &mut best_is_face,
                    ) {
                        return;
                    }
                }
                SupportAdmissibility::Rejected => {
                    ghost_axis_rejected = true;
                }
            }
        }
    }

    // 5. Edge-edge cross products: box axes x (3 top triangle edges + vertical edge).
    let top_edges = [
        sub3(prism.top[1], prism.top[0]),
        sub3(prism.top[2], prism.top[1]),
        sub3(prism.top[0], prism.top[2]),
    ];
    let has_outer_wall = prism.neighbors[0].is_none()
        || prism.neighbors[1].is_none()
        || prism.neighbors[2].is_none();

    for (i, &b_ax) in ba.iter().enumerate() {
        for (ek, &p_edge) in top_edges.iter().enumerate() {
            let e_len = robust_norm3(p_edge);
            if e_len <= MIN_VAL {
                continue;
            }
            let cr = cross3(b_ax, p_edge);
            if robust_norm3(cr) <= 1.0e-11 * e_len {
                continue;
            }
            let Some(ax) = robust_unit3(cr) else {
                continue;
            };
            let c_proj = dot3(bc, ax);
            let r_box = box_support_radius(&ba, h, ax);
            let (p_min, p_max) = prism_proj_bounds(&pverts, ax);
            let gap_pos = (c_proj - r_box) - p_max;
            let gap_neg = p_min - (c_proj + r_box);
            if gap_pos > margin || gap_neg > margin {
                return;
            }
            let (gap, n, sup_max) = if gap_pos >= gap_neg {
                (gap_pos, ax, p_max)
            } else {
                (gap_neg, canonical_vec3(scale3(ax, -1.0)), -p_min)
            };
            let thresh = if best_is_face {
                best_gap + SAT_EDGE_BIAS * scale
            } else {
                best_gap + 1.0e-12 * scale
            };
            if gap > thresh {
                match classify_prism_support_normal(chart, prism, &pverts, n, sup_max, sup_tol) {
                    SupportAdmissibility::Admissible => {
                        best_gap = gap;
                        best_normal = n;
                        best_kind = BoxPrismAxis::EdgeEdge {
                            box_axis: i,
                            prism_edge: ek,
                            is_vertical: false,
                        };
                        best_is_face = false;
                    }
                    SupportAdmissibility::ClampedConvexEdge { prism_edge, normal } => {
                        if !consider_clamped_convex(
                            BoxPrismAxis::ClampedConvexEdge { prism_edge, normal },
                            normal,
                            &mut best_gap,
                            &mut best_normal,
                            &mut best_kind,
                            &mut best_is_face,
                        ) {
                            return;
                        }
                    }
                    SupportAdmissibility::ClampedConvexVertex { vertex_idx, normal } => {
                        if !consider_clamped_convex(
                            BoxPrismAxis::ClampedConvexVertex { vertex_idx, normal },
                            normal,
                            &mut best_gap,
                            &mut best_normal,
                            &mut best_kind,
                            &mut best_is_face,
                        ) {
                            return;
                        }
                    }
                    SupportAdmissibility::Rejected => {
                        ghost_axis_rejected = true;
                    }
                }
            }
        }

        if has_outer_wall {
            let cr = cross3(b_ax, [0.0, 0.0, 1.0]);
            if robust_norm3(cr) > 1.0e-11
                && let Some(ax) = robust_unit3(cr)
            {
                let c_proj = dot3(bc, ax);
                let r_box = box_support_radius(&ba, h, ax);
                let (p_min, p_max) = prism_proj_bounds(&pverts, ax);
                let gap_pos = (c_proj - r_box) - p_max;
                let gap_neg = p_min - (c_proj + r_box);
                if gap_pos > margin || gap_neg > margin {
                    return;
                }
                let (gap, n, sup_max) = if gap_pos >= gap_neg {
                    (gap_pos, ax, p_max)
                } else {
                    (gap_neg, canonical_vec3(scale3(ax, -1.0)), -p_min)
                };
                let thresh = if best_is_face {
                    best_gap + SAT_EDGE_BIAS * scale
                } else {
                    best_gap + 1.0e-12 * scale
                };
                if gap > thresh
                    && matches!(
                        classify_prism_support_normal(chart, prism, &pverts, n, sup_max, sup_tol),
                        SupportAdmissibility::Admissible
                    )
                {
                    best_gap = gap;
                    best_normal = n;
                    best_kind = BoxPrismAxis::EdgeEdge {
                        box_axis: i,
                        prism_edge: 0,
                        is_vertical: true,
                    };
                    best_is_face = false;
                }
            }
        }
    }

    if ghost_axis_rejected {
        *sink.rejected_ghost_contacts += 1;
    }

    // 6. Generate contact manifold for the winning admissible axis.
    let mut slot = 0_u8;
    let mut buf_a = [[0.0_f64; 3]; MAX_CLIP_VERTS];
    let mut buf_b = [[0.0_f64; 3]; MAX_CLIP_VERTS];

    match best_kind {
        BoxPrismAxis::PrismTop => {
            let (fa, fsign) = most_opposing_box_face(&ba, n_top);
            let quad = box_face_quad(bc, &ba, h, fa, fsign);
            buf_a[..4].copy_from_slice(&quad);
            let mut cnt = 4_usize;
            for k in 0..3 {
                let e = sub3(prism.top[(k + 1) % 3], prism.top[k]);
                let Some(out_dir) = robust_unit3(cross3(e, n_top)) else {
                    return;
                };
                cnt = clip_polygon_against_plane(
                    &buf_a,
                    cnt,
                    prism.top[k],
                    out_dir,
                    clip_tol,
                    &mut buf_b,
                );
                buf_a[..cnt].copy_from_slice(&buf_b[..cnt]);
                if cnt == 0 {
                    return;
                }
            }
            for &w in &buf_a[..cnt] {
                let d = dot3(sub3(w, prism.top[0]), n_top);
                if d <= margin + 1.0e-12 * scale {
                    let d_clamped = d.min(margin);
                    let pos = add_scaled3(w, n_top, -0.5 * d_clamped);
                    sink.push(prism, slot, pos, n_top, d_clamped, None);
                    slot = slot.saturating_add(1);
                }
            }
        }
        BoxPrismAxis::PrismBottom => {
            let (fa, fsign) = most_opposing_box_face(&ba, n_bot);
            let quad = box_face_quad(bc, &ba, h, fa, fsign);
            buf_a[..4].copy_from_slice(&quad);
            let mut cnt = 4_usize;
            for k in 0..3 {
                cnt = clip_polygon_against_plane(
                    &buf_a,
                    cnt,
                    prism.bottom[k],
                    prism.side_normals[k],
                    clip_tol,
                    &mut buf_b,
                );
                buf_a[..cnt].copy_from_slice(&buf_b[..cnt]);
                if cnt == 0 {
                    return;
                }
            }
            for &w in &buf_a[..cnt] {
                let d = prism.bottom[0][2] - w[2];
                if d <= margin + 1.0e-12 * scale {
                    let d_clamped = d.min(margin);
                    let pos = add_scaled3(w, n_bot, -0.5 * d_clamped);
                    sink.push(prism, slot, pos, n_bot, d_clamped, None);
                    slot = slot.saturating_add(1);
                }
            }
        }
        BoxPrismAxis::PrismOuterSide(k) => {
            let n_side = prism.side_normals[k];
            let k1 = (k + 1) % 3;
            let (fa, fsign) = most_opposing_box_face(&ba, n_side);
            let quad = box_face_quad(bc, &ba, h, fa, fsign);
            buf_a[..4].copy_from_slice(&quad);
            let mut cnt = 4_usize;

            let Some(e_horiz) = robust_unit3(sub3(prism.bottom[k1], prism.bottom[k])) else {
                return;
            };
            let Some(top_out) = robust_unit3(cross3(sub3(prism.top[k1], prism.top[k]), n_side))
            else {
                return;
            };
            // Ensure `top_out` points upward (+z).
            let top_out = if top_out[2] < 0.0 {
                scale3(top_out, -1.0)
            } else {
                top_out
            };
            let clip_planes = [
                (prism.bottom[k], scale3(e_horiz, -1.0)),
                (prism.bottom[k1], e_horiz),
                (prism.bottom[k], [0.0, 0.0, -1.0]),
                (prism.top[k], top_out),
            ];
            for (pt, out_dir) in clip_planes {
                cnt = clip_polygon_against_plane(&buf_a, cnt, pt, out_dir, clip_tol, &mut buf_b);
                buf_a[..cnt].copy_from_slice(&buf_b[..cnt]);
                if cnt == 0 {
                    return;
                }
            }
            for &w in &buf_a[..cnt] {
                let d = dot3(sub3(w, prism.top[k]), n_side);
                if d <= margin + 1.0e-12 * scale {
                    let d_clamped = d.min(margin);
                    let pos = add_scaled3(w, n_side, -0.5 * d_clamped);
                    sink.push(prism, slot, pos, n_side, d_clamped, None);
                    slot = slot.saturating_add(1);
                }
            }
        }
        BoxPrismAxis::BoxFace { axis, sign } => {
            // `best_normal = sign * ba[axis]` points from prism toward box.
            // Reference box face sits at `dot(x - bc, best_normal) = -h[axis]`.
            let u_ax = (axis + 1) % 3;
            let v_ax = (axis + 2) % 3;
            let side_planes = [
                (add_scaled3(bc, ba[u_ax], h[u_ax]), ba[u_ax]),
                (add_scaled3(bc, ba[u_ax], -h[u_ax]), scale3(ba[u_ax], -1.0)),
                (add_scaled3(bc, ba[v_ax], h[v_ax]), ba[v_ax]),
                (add_scaled3(bc, ba[v_ax], -h[v_ax]), scale3(ba[v_ax], -1.0)),
            ];
            let inc = if best_normal[2] >= 0.0 {
                prism.top
            } else {
                [prism.bottom[0], prism.bottom[2], prism.bottom[1]]
            };
            buf_a[..3].copy_from_slice(&inc);
            let mut cnt = 3_usize;
            for (pt, out_dir) in side_planes {
                cnt = clip_polygon_against_plane(&buf_a, cnt, pt, out_dir, clip_tol, &mut buf_b);
                buf_a[..cnt].copy_from_slice(&buf_b[..cnt]);
                if cnt == 0 {
                    break;
                }
            }
            let face_n = scale3(ba[axis], sign);
            let face_plane_offset = dot3(bc, face_n) - h[axis];
            for &u in &buf_a[..cnt] {
                let d = face_plane_offset - dot3(u, face_n);
                if d <= margin + 1.0e-12 * scale {
                    let d_clamped = d.min(margin);
                    let pos = add_scaled3(u, best_normal, 0.5 * d_clamped);
                    sink.push(prism, slot, pos, best_normal, d_clamped, None);
                    slot = slot.saturating_add(1);
                }
            }
        }
        BoxPrismAxis::EdgeEdge {
            box_axis,
            prism_edge,
            is_vertical,
        } => {
            // Find the supporting box edge along `ba[box_axis]` facing `-best_normal`.
            let mut edge_center = bc;
            for k in 0..3 {
                if k == box_axis {
                    continue;
                }
                let s = if dot3(ba[k], best_normal) >= 0.0 {
                    -h[k]
                } else {
                    h[k]
                };
                edge_center = add_scaled3(edge_center, ba[k], s);
            }
            let b_half = scale3(ba[box_axis], h[box_axis]);
            let b0 = sub3(edge_center, b_half);
            let b1 = add3(edge_center, b_half);

            let (p0, p1) = if is_vertical {
                // Pick the vertical outer pillar vertex maximizing `dot(v, best_normal)`.
                let mut best_v = 0_usize;
                let mut best_p = f64::NEG_INFINITY;
                for vi in 0..3 {
                    let pr = dot3(prism.top[vi], best_normal);
                    if pr > best_p {
                        best_p = pr;
                        best_v = vi;
                    }
                }
                (prism.bottom[best_v], prism.top[best_v])
            } else {
                (prism.top[prism_edge], prism.top[(prism_edge + 1) % 3])
            };

            let sc = segment_closest_weights(p0, p1, b0, b1);
            let p_dir = sub3(p1, p0);
            let b_dir = sub3(b1, b0);
            for w in &sc.weights[..sc.count] {
                let pp = add_scaled3(p0, p_dir, w[0]);
                let pb = add_scaled3(b0, b_dir, w[1]);
                let d = dot3(sub3(pb, pp), best_normal);
                // When separated (`d > 0`), also verify true Euclidean distance <= margin.
                if d > 0.0 && robust_norm3(sub3(pb, pp)) > margin {
                    continue;
                }
                if d <= margin + 1.0e-12 * scale {
                    let pos = scale3(add3(pp, pb), 0.5);
                    sink.push(prism, slot, pos, best_normal, d.min(margin), None);
                    slot = slot.saturating_add(1);
                }
            }
        }
        BoxPrismAxis::ClampedConvexEdge { prism_edge, normal } => {
            *sink.clamped_normals += 1;
            let e0 = prism.top[prism_edge];
            let e1 = prism.top[(prism_edge + 1) % 3];
            let box_min = dot3(bc, normal) - box_support_radius(&ba, h, normal);
            if let Some((c0, c1)) = clip_segment_to_box(e0, e1, bc, &ba, h, margin + clip_tol) {
                let d0 = box_min - dot3(c0, normal);
                if d0 <= margin {
                    sink.push(
                        prism,
                        slot,
                        add_scaled3(c0, normal, 0.5 * d0),
                        normal,
                        d0,
                        None,
                    );
                    slot = slot.saturating_add(1);
                }
                if robust_norm3(sub3(c1, c0)) > 1.0e-11 * scale {
                    let d1 = box_min - dot3(c1, normal);
                    if d1 <= margin {
                        sink.push(
                            prism,
                            slot,
                            add_scaled3(c1, normal, 0.5 * d1),
                            normal,
                            d1,
                            None,
                        );
                    }
                }
            } else if best_gap <= margin {
                let mid = scale3(add3(e0, e1), 0.5);
                sink.push(
                    prism,
                    slot,
                    add_scaled3(mid, normal, 0.5 * best_gap),
                    normal,
                    best_gap,
                    None,
                );
            }
        }
        BoxPrismAxis::ClampedConvexVertex { vertex_idx, normal } => {
            *sink.clamped_normals += 1;
            let vp = prism.top[vertex_idx];
            if best_gap <= margin {
                sink.push(
                    prism,
                    slot,
                    add_scaled3(vp, normal, 0.5 * best_gap),
                    normal,
                    best_gap,
                    None,
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: Cylinder vs Prism
// ---------------------------------------------------------------------------

#[inline]
fn cylinder_support_radius(axis: [f64; 3], radius: f64, half_length: f64, n: [f64; 3]) -> f64 {
    let ca = dot3(n, axis).abs();
    let sa = (1.0 - ca * ca).max(0.0).sqrt();
    ca * half_length + sa * radius
}

/// Compute up to 4 canonical `plane_cylinder` surface witness points on the
/// cylinder facing `-normal`, matching `fs_query::primitives::plane_cylinder`.
fn canonical_plane_cylinder_witnesses(
    rel_pose: &ColliderPose,
    radius: f64,
    half_length: f64,
    plane_pt: [f64; 3],
    normal: [f64; 3],
    margin: f64,
) -> ([([f64; 3], f64); 4], usize) {
    let mut out = [([0.0; 3], 0.0); 4];
    let pos2 = rel_pose.position;
    let mut axis = rel_pose.axis(2);
    let mut prjaxis = dot3(normal, axis);
    if prjaxis > 0.0 {
        axis = scale3(axis, -1.0);
        prjaxis = -prjaxis;
    }
    let dist0 = dot3(sub3(pos2, plane_pt), normal);

    let tmp = cross3(axis, normal);
    let mut vec = cross3(axis, tmp);
    let len_sqr = dot3(vec, vec);
    if len_sqr >= MIN_VAL * MIN_VAL {
        vec = scale3(vec, radius / len_sqr.sqrt());
    } else {
        vec = scale3(rel_pose.axis(0), radius);
    }

    let prjvec = dot3(vec, normal);
    let axis_scaled = scale3(axis, half_length);
    let prjaxis_h = prjaxis * half_length;

    let d1 = dist0 + prjaxis_h + prjvec;
    if d1 > margin {
        return (out, 0);
    }
    let mut cnt = 0_usize;
    out[cnt] = (add3(add3(pos2, vec), axis_scaled), d1);
    cnt += 1;

    let d2 = dist0 - prjaxis_h + prjvec;
    if d2 <= margin {
        out[cnt] = (sub3(add3(pos2, vec), axis_scaled), d2);
        cnt += 1;
    }

    let prjvec1 = -prjvec * 0.5;
    let d3 = dist0 + prjaxis_h + prjvec1;
    if d3 <= margin {
        let side_dir = robust_unit3(cross3(vec, axis_scaled)).unwrap_or([1.0, 0.0, 0.0]);
        let side = scale3(side_dir, radius * 3.0_f64.sqrt() * 0.5);
        let base = add_scaled3(add3(pos2, axis_scaled), vec, -0.5);
        out[cnt] = (add3(base, side), d3);
        cnt += 1;
        out[cnt] = (sub3(base, side), d3);
        cnt += 1;
    }

    (out, cnt)
}

/// Outward contact normal (from local point `p_loc` toward the cylinder interior)
/// from `ColliderShape::Cylinder::closest_boundary_local`.
fn cylinder_inward_normal_local(
    radius: f64,
    half_length: f64,
    p_loc: [f64; 3],
    b_loc: [f64; 3],
    sd: f64,
) -> [f64; 3] {
    if sd > 1.0e-13 {
        if let Some(u) = robust_unit3(sub3(b_loc, p_loc)) {
            return u;
        }
    } else if sd < -1.0e-13
        && let Some(u) = robust_unit3(sub3(p_loc, b_loc))
    {
        return u;
    }
    // Right on the boundary: analytic inward normal from cap vs barrel.
    let radial = (b_loc[0] * b_loc[0] + b_loc[1] * b_loc[1]).sqrt();
    let dr = (radial - radius).abs();
    let dz = (b_loc[2].abs() - half_length).abs();
    if dz <= dr {
        if b_loc[2] >= 0.0 {
            [0.0, 0.0, -1.0]
        } else {
            [0.0, 0.0, 1.0]
        }
    } else if radial > MIN_VAL {
        [-b_loc[0] / radial, -b_loc[1] / radial, 0.0]
    } else {
        [-1.0, 0.0, 0.0]
    }
}

/// Resolve heightfield-frame inward cylinder normal at `p_loc`, breaking exact
/// interior medial-axis ties (the 45-degree barrel-vs-cap crease `dr == dz` and
/// the equatorial cap midplane `z == 0`) toward the branch most aligned with
/// `ref_normal` (typically `prism.top_normal`) so 1-ULP `SE(3)` rounding cannot
/// flip the contact exit direction into the ground.
fn cylinder_inward_normal_hf(
    radius: f64,
    half_length: f64,
    rel_pose: &ColliderPose,
    p_loc: [f64; 3],
    b_loc: [f64; 3],
    sd: f64,
    ref_normal: [f64; 3],
) -> [f64; 3] {
    if sd < 0.0 {
        let radial = (p_loc[0] * p_loc[0] + p_loc[1] * p_loc[1]).sqrt();
        let dr = radial - radius;
        let dz = p_loc[2].abs() - half_length;
        let tie_tol = 1.0e-11 * radius.max(half_length);
        if (dr - dz).abs() <= tie_tol {
            let n_bar = rel_pose.transform_vector(if radial > MIN_VAL {
                [-p_loc[0] / radial, -p_loc[1] / radial, 0.0]
            } else {
                [-1.0, 0.0, 0.0]
            });
            let n_cap_pos = rel_pose.transform_vector([0.0, 0.0, -1.0]);
            let n_cap_neg = rel_pose.transform_vector([0.0, 0.0, 1.0]);
            let n_cap = if p_loc[2].abs() <= tie_tol {
                if dot3(n_cap_pos, ref_normal) >= dot3(n_cap_neg, ref_normal) {
                    n_cap_pos
                } else {
                    n_cap_neg
                }
            } else if p_loc[2] >= 0.0 {
                n_cap_pos
            } else {
                n_cap_neg
            };
            return if dot3(n_bar, ref_normal) >= dot3(n_cap, ref_normal) {
                n_bar
            } else {
                n_cap
            };
        }
        if dz > dr && p_loc[2].abs() <= tie_tol {
            let n_pos = rel_pose.transform_vector([0.0, 0.0, -1.0]);
            let n_neg = rel_pose.transform_vector([0.0, 0.0, 1.0]);
            return if dot3(n_pos, ref_normal) >= dot3(n_neg, ref_normal) {
                n_pos
            } else {
                n_neg
            };
        }
    }
    rel_pose.transform_vector(cylinder_inward_normal_local(
        radius,
        half_length,
        p_loc,
        b_loc,
        sd,
    ))
}

/// Minimize a globally convex 1D function `f` on `[0, 1]` to full `f64`
/// machine precision by bisecting a monotone non-decreasing directional
/// subgradient `g(v) in ∂f(v)`.
///
/// Unlike derivative-free golden-section search (whose minimizer stalls at
/// `sqrt(eps) ~ 1e-8` near smooth quadratic minima), subgradient bisection
/// locates `v*` to `~1e-16` (`2^-53`), eliminating `SE(3)` position drift on
/// smooth ellipsoid and cylinder edge contacts.
fn bisect_convex_subgradient(mut subgrad: impl FnMut(f64) -> f64) -> f64 {
    if subgrad(0.0) >= 0.0 {
        return 0.0;
    }
    if subgrad(1.0) <= 0.0 {
        return 1.0;
    }
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..SUBGRAD_BISECT_ITERS {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        let g = subgrad(mid);
        if g < 0.0 {
            lo = mid;
        } else if g > 0.0 {
            hi = mid;
        } else {
            return mid;
        }
    }
    0.5 * (lo + hi)
}

/// Minimum distance from the origin to segment `[a, b]`.
#[inline]
fn segment_origin_dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    let ab = sub3(b, a);
    let len2 = dot3(ab, ab);
    if len2 <= MIN_VAL * MIN_VAL {
        return robust_norm3(a);
    }
    let t = (-dot3(a, ab) / len2).clamp(0.0, 1.0);
    robust_norm3(add_scaled3(a, ab, t))
}

#[allow(clippy::too_many_lines)]
fn collide_cylinder_prism(
    chart: &HeightFieldChart,
    prism: &TrianglePrism,
    rel_pose: &ColliderPose,
    radius: f64,
    half_length: f64,
    margin: f64,
    sink: &mut LocalContactSink<'_>,
) {
    let center = rel_pose.position;
    let axis = rel_pose.axis(2);
    let n_top = prism.top_normal;

    // Early separation checks against all 5 prism faces and the cylinder axis.
    let gap_top = (dot3(sub3(center, prism.top[0]), n_top))
        - cylinder_support_radius(axis, radius, half_length, n_top);
    if gap_top > margin {
        return;
    }
    let n_bot = [0.0, 0.0, -1.0];
    let gap_bot = (prism.bottom[0][2] - center[2])
        - cylinder_support_radius(axis, radius, half_length, n_bot);
    if gap_bot > margin {
        return;
    }
    let mut gap_side = [0.0_f64; 3];
    for k in 0..3 {
        let sn = prism.side_normals[k];
        gap_side[k] = dot3(sub3(center, prism.top[k]), sn)
            - cylinder_support_radius(axis, radius, half_length, sn);
        if gap_side[k] > margin {
            return;
        }
    }
    let pverts = [
        prism.top[0],
        prism.top[1],
        prism.top[2],
        prism.bottom[0],
        prism.bottom[1],
        prism.bottom[2],
    ];
    let (pa_min, pa_max) = prism_proj_bounds(&pverts, axis);
    let c_ax = dot3(center, axis);
    if (c_ax - half_length) - pa_max > margin || pa_min - (c_ax + half_length) > margin {
        return;
    }

    let mut max_outer_side_gap = f64::NEG_INFINITY;
    for k in 0..3_usize {
        if prism.neighbors[k].is_none() {
            max_outer_side_gap = max_outer_side_gap.max(gap_side[k]);
        }
    }

    let shape = ColliderShape::Cylinder {
        radius,
        half_length,
    };
    let r_bound = robust_norm3([radius, half_length, 0.0]) + margin;
    let mut slot = 0_u8;

    // E. Flat bottom face (when hit from underneath: shallower than top & outer walls).
    if gap_bot > gap_top && gap_bot >= max_outer_side_gap {
        let (bw, n_bw) = canonical_plane_cylinder_witnesses(
            rel_pose,
            radius,
            half_length,
            prism.bottom[0],
            n_bot,
            margin,
        );
        let bot_tri = [prism.bottom[0], prism.bottom[2], prism.bottom[1]];
        for &(w, d) in &bw[..n_bw] {
            let q = add_scaled3(w, n_bot, -d);
            if point_in_extruded_triangle(q, bot_tri, n_bot) {
                let pos = add_scaled3(w, n_bot, -0.5 * d);
                sink.push(prism, slot, pos, n_bot, d, None);
                slot = slot.saturating_add(1);
            }
        }
        return;
    }

    // D. Exterior perimeter vertical walls (when hit from outside the cliff).
    if max_outer_side_gap > gap_top {
        for k in 0..3_usize {
            if prism.neighbors[k].is_some() || gap_side[k] <= gap_top {
                continue;
            }
            let n_wall = prism.side_normals[k];
            let (sw, n_sw) = canonical_plane_cylinder_witnesses(
                rel_pose,
                radius,
                half_length,
                prism.top[k],
                n_wall,
                margin,
            );
            for &(w, d) in &sw[..n_sw] {
                let q = add_scaled3(w, n_wall, -d);
                if point_in_outer_side_quad(q, prism, k) {
                    let pos = add_scaled3(w, n_wall, -0.5 * d);
                    sink.push(prism, slot, pos, n_wall, d, None);
                    slot = slot.saturating_add(1);
                }
            }
        }
        if slot > 0 {
            return;
        }
    }

    // A. Canonical `plane_cylinder` top-face contacts projected onto `prism.top`.
    //    Reproduces `plane_cylinder` to <= 1e-14 on flat and inclined planes.
    let (wits, n_wits) = canonical_plane_cylinder_witnesses(
        rel_pose,
        radius,
        half_length,
        prism.top[0],
        n_top,
        margin,
    );
    for &(w, d) in &wits[..n_wits] {
        let q = add_scaled3(w, n_top, -d);
        if point_in_extruded_triangle(q, prism.top, n_top) {
            let pos = add_scaled3(w, n_top, -0.5 * d);
            sink.push(prism, slot, pos, n_top, d, None);
            slot = slot.saturating_add(1);
        }
    }

    // B. Non-flat top vertices against the cylinder (peaks, ridges, perimeter corners).
    for vi in 0..3_usize {
        let (vr, vc) = prism.grid_vertices[vi];
        if chart.is_interior_flat_vertex(vr, vc) {
            continue;
        }
        let vp = prism.top[vi];
        let p_loc = rel_pose.inverse_transform_point(vp);
        if robust_norm3(p_loc) > r_bound {
            continue;
        }
        let (b_loc, sd) = shape.closest_boundary_local(p_loc);
        if sd > margin {
            continue;
        }
        let n_raw =
            cylinder_inward_normal_hf(radius, half_length, rel_pose, p_loc, b_loc, sd, n_top);
        if let Some(n_fin) =
            sink.clamp_top_feature(chart, prism, TriangleFeature::Vertex(vi as u8), n_raw)
        {
            let pos = add_scaled3(vp, n_fin, 0.5 * sd);
            sink.push(prism, slot, pos, n_fin, sd, None);
            slot = slot.saturating_add(1);
        }
    }

    // C. Non-flat top edges against the cylinder (rolling wheels on 12 mm curbs,
    //    tilted rims on ridges, outer footprint borders).
    for k in 0..3_usize {
        if chart.is_interior_flat_edge(prism.id, k as u8) {
            continue;
        }
        let e0 = prism.top[k];
        let e1 = prism.top[(k + 1) % 3];
        let e0_loc = rel_pose.inverse_transform_point(e0);
        let e1_loc = rel_pose.inverse_transform_point(e1);
        if segment_origin_dist(e0_loc, e1_loc) > r_bound {
            continue;
        }
        let d_loc = sub3(e1_loc, e0_loc);

        // Candidate edge parameters `v in (0, 1)`:
        // 1. Axis-to-edge closest parameters (yields BOTH ends when edge || barrel!).
        // 2. Global convex minimum of `signed_distance_local` along the edge.
        let mut params = [0.0_f64; 3];
        let mut n_params = 0_usize;
        let sc = segment_closest_weights(
            [0.0, 0.0, -half_length],
            [0.0, 0.0, half_length],
            e0_loc,
            e1_loc,
        );
        for w in &sc.weights[..sc.count] {
            let v = w[1];
            if v > 1.0e-9 && v < 1.0 - 1.0e-9 {
                params[n_params] = v;
                n_params += 1;
            }
        }
        let v_opt = bisect_convex_subgradient(|v| {
            let p_loc = add_scaled3(e0_loc, d_loc, v);
            let (b_loc, sd) = shape.closest_boundary_local(p_loc);
            let n_in = cylinder_inward_normal_local(radius, half_length, p_loc, b_loc, sd);
            -dot3(n_in, d_loc)
        });
        if v_opt > 1.0e-9
            && v_opt < 1.0 - 1.0e-9
            && !params[..n_params]
                .iter()
                .any(|&p| (p - v_opt).abs() <= 1.0e-6)
        {
            params[n_params] = v_opt;
            n_params += 1;
        }

        for &v in &params[..n_params] {
            let p_loc = add_scaled3(e0_loc, d_loc, v);
            let (b_loc, sd) = shape.closest_boundary_local(p_loc);
            if sd > margin {
                continue;
            }
            let n_raw =
                cylinder_inward_normal_hf(radius, half_length, rel_pose, p_loc, b_loc, sd, n_top);
            if let Some(n_fin) =
                sink.clamp_top_feature(chart, prism, TriangleFeature::Edge(k as u8), n_raw)
            {
                let pe = add_scaled3(e0, sub3(e1, e0), v);
                let pos = add_scaled3(pe, n_fin, 0.5 * sd);
                sink.push(prism, slot, pos, n_fin, sd, None);
                slot = slot.saturating_add(1);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: Ellipsoid vs Prism (reusing Eberly `ellipsoid_closest_point`)
// ---------------------------------------------------------------------------

#[inline]
fn ellipsoid_support_point(rel_pose: &ColliderPose, radii: [f64; 3], dir_hf: [f64; 3]) -> [f64; 3] {
    let local_dir = rel_pose.inverse_transform_vector(dir_hf);
    let s = [
        local_dir[0] * radii[0],
        local_dir[1] * radii[1],
        local_dir[2] * radii[2],
    ];
    let w_loc = match robust_unit3(s) {
        Some(u) => [u[0] * radii[0], u[1] * radii[1], u[2] * radii[2]],
        None => [radii[0], 0.0, 0.0],
    };
    rel_pose.transform_point(w_loc)
}

#[inline]
fn ellipsoid_inward_normal_local(radii: [f64; 3], b_loc: [f64; 3]) -> [f64; 3] {
    let grad = [
        b_loc[0] / (radii[0] * radii[0]),
        b_loc[1] / (radii[1] * radii[1]),
        b_loc[2] / (radii[2] * radii[2]),
    ];
    let out = robust_unit3(grad).unwrap_or([1.0, 0.0, 0.0]);
    canonical_vec3([-out[0], -out[1], -out[2]])
}

/// Resolve heightfield-frame inward ellipsoid normal at `p_loc`, breaking exact
/// interior minor-axis focal-ellipse ties (`±b[min_ax]` equidistant) toward the
/// branch most aligned with `ref_normal` (`prism.top_normal`).
fn ellipsoid_inward_normal_hf(
    radii: [f64; 3],
    rel_pose: &ColliderPose,
    p_loc: [f64; 3],
    b_loc: [f64; 3],
    sd: f64,
    ref_normal: [f64; 3],
) -> [f64; 3] {
    let n1 = rel_pose.transform_vector(ellipsoid_inward_normal_local(radii, b_loc));
    if sd < 0.0 {
        let mut min_ax = 0_usize;
        if radii[1] < radii[min_ax] {
            min_ax = 1;
        }
        if radii[2] < radii[min_ax] {
            min_ax = 2;
        }
        let o1 = (min_ax + 1) % 3;
        let o2 = (min_ax + 2) % 3;
        if radii[min_ax] < radii[o1]
            && radii[min_ax] < radii[o2]
            && p_loc[min_ax].abs() <= 1.0e-11 * radii[min_ax]
            && b_loc[min_ax] != 0.0
        {
            let mut b_alt = b_loc;
            b_alt[min_ax] = -b_alt[min_ax];
            let n2 = rel_pose.transform_vector(ellipsoid_inward_normal_local(radii, b_alt));
            if dot3(n2, ref_normal) > dot3(n1, ref_normal) {
                return n2;
            }
        }
    }
    n1
}

/// Closest boundary point and signed distance of an axis-aligned ellipsoid,
/// delegating to [`ellipsoid_closest_point`] everywhere except the narrow
/// interior band `0 < |p[min_ax]| < 1e-3 * r_min` around a strictly unique
/// minor axis, where the unshifted `s + 1.0` denominator near `s = -1.0` loses
/// precision; there we solve the identical secular equation in the shifted
/// variable `t = s + 1.0 in [z_min, 1.0]` with zero cancellation.
fn ellipsoid_closest_stable(radii: [f64; 3], p_loc: [f64; 3]) -> ([f64; 3], f64) {
    let mut order = [0_usize, 1, 2];
    for i in 1..3 {
        let mut j = i;
        while j > 0 && radii[order[j]] > radii[order[j - 1]] {
            order.swap(j, j - 1);
            j -= 1;
        }
    }
    let e = [radii[order[0]], radii[order[1]], radii[order[2]]];
    let y = [
        p_loc[order[0]].abs(),
        p_loc[order[1]].abs(),
        p_loc[order[2]].abs(),
    ];
    let z = [y[0] / e[0], y[1] / e[1], y[2] / e[2]];
    let level = z[0] * z[0] + z[1] * z[1] + z[2] * z[2];
    if level < 1.0 && e[2] < e[1] && y[2] > 0.0 && y[2] < 1.0e-3 * e[2] {
        let r0 = (e[0] / e[2]) * (e[0] / e[2]);
        let r1 = (e[1] / e[2]) * (e[1] / e[2]);
        let d0 = r0 - 1.0;
        let d1 = r1 - 1.0;
        if d0.is_finite() && d1.is_finite() && d0 > 0.0 && d1 > 0.0 && z[2] > 0.0 {
            let n0 = r0 * z[0];
            let n1 = r1 * z[1];
            let mut t0 = z[2];
            let mut t1 = 1.0_f64;
            let mut t = t0;
            for _ in 0..128 {
                let mid = if t1 > 16.0 * t0 {
                    t0.sqrt() * t1.sqrt()
                } else {
                    0.5 * (t0 + t1)
                };
                if !(mid > t0 && mid < t1) {
                    t = 0.5 * (t0 + t1);
                    break;
                }
                let q0 = n0 / (mid + d0);
                let q1 = n1 / (mid + d1);
                let q2 = z[2] / mid;
                let g = q0 * q0 + q1 * q1 + q2 * q2 - 1.0;
                t = mid;
                if g > 0.0 {
                    t0 = mid;
                } else if g < 0.0 {
                    t1 = mid;
                } else {
                    break;
                }
            }
            let x = [r0 * y[0] / (t + d0), r1 * y[1] / (t + d1), y[2] / t];
            let dist = robust_norm3([x[0] - y[0], x[1] - y[1], x[2] - y[2]]);
            let mut closest = [0.0_f64; 3];
            for k in 0..3 {
                let ax = order[k];
                closest[ax] = x[k].copysign(if p_loc[ax] < 0.0 { -1.0 } else { 1.0 });
            }
            return (closest, -dist);
        }
    }
    ellipsoid_closest_point(radii, p_loc)
}

fn collide_ellipsoid_prism(
    chart: &HeightFieldChart,
    prism: &TrianglePrism,
    rel_pose: &ColliderPose,
    radii: [f64; 3],
    margin: f64,
    sink: &mut LocalContactSink<'_>,
) {
    let n_top = prism.top_normal;

    // A. Exact `plane_ellipsoid` support test against top face.
    let w_top = ellipsoid_support_point(rel_pose, radii, scale3(n_top, -1.0));
    let gap_top = dot3(sub3(w_top, prism.top[0]), n_top);
    if gap_top > margin {
        return;
    }
    let n_bot = [0.0, 0.0, -1.0];
    let w_bot = ellipsoid_support_point(rel_pose, radii, [0.0, 0.0, 1.0]);
    let gap_bot = prism.bottom[0][2] - w_bot[2];
    if gap_bot > margin {
        return;
    }
    let mut gap_side = [0.0_f64; 3];
    let mut w_side = [[0.0_f64; 3]; 3];
    for k in 0..3 {
        let sn = prism.side_normals[k];
        w_side[k] = ellipsoid_support_point(rel_pose, radii, scale3(sn, -1.0));
        gap_side[k] = dot3(sub3(w_side[k], prism.top[k]), sn);
        if gap_side[k] > margin {
            return;
        }
    }

    let mut max_outer_side_gap = f64::NEG_INFINITY;
    for k in 0..3_usize {
        if prism.neighbors[k].is_none() {
            max_outer_side_gap = max_outer_side_gap.max(gap_side[k]);
        }
    }

    let r_bound = radii[0].max(radii[1]).max(radii[2]) + margin;
    let mut slot = 0_u8;

    // E. Flat bottom face (when hit from underneath).
    if gap_bot > gap_top && gap_bot >= max_outer_side_gap {
        let bot_tri = [prism.bottom[0], prism.bottom[2], prism.bottom[1]];
        let q = add_scaled3(w_bot, n_bot, -gap_bot);
        if point_in_extruded_triangle(q, bot_tri, n_bot) {
            let pos = add_scaled3(w_bot, n_bot, -0.5 * gap_bot);
            sink.push(prism, slot, pos, n_bot, gap_bot, None);
        }
        return;
    }

    // D. Exterior perimeter vertical walls (when hit from outside the cliff).
    if max_outer_side_gap > gap_top {
        for k in 0..3_usize {
            if prism.neighbors[k].is_some() || gap_side[k] <= gap_top {
                continue;
            }
            let n_wall = prism.side_normals[k];
            let q = add_scaled3(w_side[k], n_wall, -gap_side[k]);
            if point_in_outer_side_quad(q, prism, k) {
                let pos = add_scaled3(w_side[k], n_wall, -0.5 * gap_side[k]);
                sink.push(prism, slot, pos, n_wall, gap_side[k], None);
                slot = slot.saturating_add(1);
            }
        }
        if slot > 0 {
            return;
        }
    }

    // Top face interior contact (exact match with `plane_ellipsoid` to <= 1e-14).
    let q_top = add_scaled3(w_top, n_top, -gap_top);
    if point_in_extruded_triangle(q_top, prism.top, n_top) {
        let pos = add_scaled3(w_top, n_top, -0.5 * gap_top);
        sink.push(prism, slot, pos, n_top, gap_top, None);
        slot = slot.saturating_add(1);
    }

    // B. Non-flat top vertices via exact Eberly `ellipsoid_closest_point`.
    for vi in 0..3_usize {
        let (vr, vc) = prism.grid_vertices[vi];
        if chart.is_interior_flat_vertex(vr, vc) {
            continue;
        }
        let vp = prism.top[vi];
        let p_loc = rel_pose.inverse_transform_point(vp);
        if robust_norm3(p_loc) > r_bound {
            continue;
        }
        let (b_loc, sd) = ellipsoid_closest_stable(radii, p_loc);
        if sd > margin {
            continue;
        }
        let n_raw = ellipsoid_inward_normal_hf(radii, rel_pose, p_loc, b_loc, sd, n_top);
        if let Some(n_fin) =
            sink.clamp_top_feature(chart, prism, TriangleFeature::Vertex(vi as u8), n_raw)
        {
            let pos = add_scaled3(vp, n_fin, 0.5 * sd);
            sink.push(prism, slot, pos, n_fin, sd, None);
            slot = slot.saturating_add(1);
        }
    }

    // C. Non-flat top edges via exact 1D convex subgradient bisection.
    for k in 0..3_usize {
        if chart.is_interior_flat_edge(prism.id, k as u8) {
            continue;
        }
        let e0 = prism.top[k];
        let e1 = prism.top[(k + 1) % 3];
        let e0_loc = rel_pose.inverse_transform_point(e0);
        let e1_loc = rel_pose.inverse_transform_point(e1);
        if segment_origin_dist(e0_loc, e1_loc) > r_bound {
            continue;
        }
        let d_loc = sub3(e1_loc, e0_loc);
        let v_opt = bisect_convex_subgradient(|v| {
            let p_loc = add_scaled3(e0_loc, d_loc, v);
            let (b_loc, _) = ellipsoid_closest_stable(radii, p_loc);
            let n_in = ellipsoid_inward_normal_local(radii, b_loc);
            -dot3(n_in, d_loc)
        });
        if v_opt <= 1.0e-9 || v_opt >= 1.0 - 1.0e-9 {
            continue;
        }
        let p_loc = add_scaled3(e0_loc, d_loc, v_opt);
        let (b_loc, sd) = ellipsoid_closest_stable(radii, p_loc);
        if sd > margin {
            continue;
        }
        let n_raw = ellipsoid_inward_normal_hf(radii, rel_pose, p_loc, b_loc, sd, n_top);
        if let Some(n_fin) =
            sink.clamp_top_feature(chart, prism, TriangleFeature::Edge(k as u8), n_raw)
        {
            let pe = add_scaled3(e0, sub3(e1, e0), v_opt);
            let pos = add_scaled3(pe, n_fin, 0.5 * sd);
            sink.push(prism, slot, pos, n_fin, sd, None);
            slot = slot.saturating_add(1);
        }
    }
}
