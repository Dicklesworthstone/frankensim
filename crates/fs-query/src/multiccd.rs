//! MultiCCD contact-patch generation modeled on MuJoCo 4.1.1's `mjc_multicontact`
//! (`engine_collision_gjk.c:2683-2916`).
//!
//! Consumes the 1..=3 support witnesses produced by GJK/EPA, identifies aligned
//! opposing faces (`dot(n1, n2) < -0.996` ≈ `5.1°`) or face-edge pairs
//! (`|dot(edge, face)| < 0.0888`), runs normalized-plane 3D Sutherland-Hodgman
//! clipping inside caller-owned [`GjkEpaScratch`] buffers (zero heap allocation
//! on warm calls), and reduces `> 4` clipped vertices to the globally optimal
//! maximum-area convex quadrilateral via [`hull4`].
#![forbid(unsafe_code)]

use crate::gjk_epa::{CcdResult, ConvexGeom, GjkEpaError, GjkEpaScratch, PosedConvex};
use crate::hull::ConvexHull;
use crate::primitives::{ColliderPose, MIN_VAL, add, add_scaled, cross, dot, neg, scale, sub};

/// Opposing-face cosine alignment threshold (`cos(5.12°) ≈ 0.996`, MuJoCo `mjFACE_TOL`).
pub const FACE_ALIGN_COS_TOL: f64 = 0.996;

/// Face-edge sine alignment threshold (`sin(5.09°) ≈ 0.0888`, MuJoCo `mjEDGE_TOL`).
pub const FACE_EDGE_SIN_TOL: f64 = 0.0888;

/// Number of vertices used to discretize cylinder caps for MultiCCD clipping.
pub const CYLINDER_CAP_SIDES: usize = 16;

/// Maximum number of contacts emitted in a single MultiCCD patch.
pub const MAX_MULTICCD_CONTACTS: usize = 8;

const MAX_CANDIDATE_FACES: usize = 16;
const MAX_CANDIDATE_EDGES: usize = 24;
const MAX_LOCAL_FACE_VERTS: usize = 64;
const PLANE_KEEP_SLACK: f64 = 1.0e-12;
const DEDUP_DIST2: f64 = 1.0e-24;

/// Classification of the emitted MultiCCD patch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchKind {
    /// No contacts within margin.
    Empty,
    /// Single GJK/EPA witness point (no aligned face-face or face-edge feature).
    Single,
    /// Clipped opposing face-face polygon manifold.
    FaceFace,
    /// Clipped edge-against-face segment manifold (up to 2 endpoints).
    FaceEdge,
    /// Infinite plane against convex face/edge/vertex.
    PlaneConvex,
}

/// One witness pair in a MultiCCD contact patch.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PatchWitness {
    /// World surface point on shape 1.
    pub x1: [f64; 3],
    /// World surface point on shape 2.
    pub x2: [f64; 3],
    /// Signed surface separation along `PatchResult::normal` (`< 0` = penetration).
    pub distance: f64,
}

/// Summary returned by [`multi_contact_patch`] and [`plane_convex_contacts`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PatchResult {
    /// Number of valid witnesses written into `out[..count]`.
    pub count: usize,
    /// Shared unit contact normal pointing **from shape 1 toward shape 2**.
    pub normal: [f64; 3],
    /// Feature pairing that generated the patch.
    pub kind: PatchKind,
}

/// Select the four indices `(a, b, c, d)` of a cyclic convex 3D polygon
/// (`hull.len() >= 4`) maximizing the convex quadrilateral area.
///
/// Uses an exact `O(n^2)` diagonal sweep so symmetric polygons such as a
/// 16-gon cylinder cap always yield an exact maximum-area square `[0, 4, 8, 12]`
/// without falling into greedy local optima.
#[must_use]
pub fn hull4(hull: &[[f64; 3]]) -> [usize; 4] {
    let n = hull.len();
    if n <= 4 {
        return [0, 1.min(n - 1), 2.min(n - 1), 3.min(n - 1)];
    }
    let mut best_area2 = -1.0_f64;
    let mut best = [0usize, 1, 2, 3];
    for a in 0..n {
        let mut b = (a + 1) % n;
        for c_off in 2..(n - 1) {
            let c = (a + c_off) % n;
            let ac = sub(hull[c], hull[a]);
            let mut cur_b = tri_double_area(ac, hull[a], hull[b]);
            loop {
                let bn = (b + 1) % n;
                if bn == c {
                    break;
                }
                let nb = tri_double_area(ac, hull[a], hull[bn]);
                if nb >= cur_b {
                    b = bn;
                    cur_b = nb;
                } else {
                    break;
                }
            }
            let mut d = (c + 1) % n;
            let mut cur_d = tri_double_area(ac, hull[a], hull[d]);
            for d_off in 2..(n - c_off) {
                let dn = (c + d_off) % n;
                let nd = tri_double_area(ac, hull[a], hull[dn]);
                if nd > cur_d {
                    d = dn;
                    cur_d = nd;
                }
            }
            let total = cur_b + cur_d;
            if total > best_area2 {
                best_area2 = total;
                best = [a, b, c, d];
            }
        }
    }
    best
}

#[inline]
fn tri_double_area(ac: [f64; 3], a: [f64; 3], p: [f64; 3]) -> f64 {
    let cr = cross(ac, sub(p, a));
    dot(cr, cr).sqrt()
}

/// Normalized-plane 3D Sutherland-Hodgman polygon/segment clipping into
/// `scratch.poly_a[..returned_count]` (zero heap allocations).
///
/// - `ref_face`: cyclic reference polygon vertices (`len() >= 3`).
/// - `ref_normal`: unit outward normal of `ref_face`.
/// - `inc_face`: incident polygon (`len() >= 3`) or open edge segment (`len() == 2`).
/// - `margin`: vertices with `dot(v - ref_face[0], ref_normal) > margin + 1e-12` are pruned.
pub fn clip_polygon_3d(
    ref_face: &[[f64; 3]],
    ref_normal: [f64; 3],
    inc_face: &[[f64; 3]],
    margin: f64,
    scratch: &mut GjkEpaScratch,
) -> usize {
    let n_ref = ref_face.len();
    let n_inc = inc_face.len();
    if n_ref < 3 || n_inc < 2 || n_ref > scratch.plane_n.len() {
        return 0;
    }

    // Reference centroid guarantees every edge side-plane points INWARD
    // regardless of caller winding convention.
    let mut ref_center = [0.0; 3];
    for &p in ref_face {
        ref_center = add(ref_center, p);
    }
    ref_center = scale(ref_center, 1.0 / (n_ref as f64));

    let mut n_planes = 0usize;
    for i in 0..n_ref {
        let v1 = ref_face[i];
        let v2 = ref_face[(i + 1) % n_ref];
        let edge = sub(v2, v1);
        let raw_n = cross(ref_normal, edge);
        let len = dot(raw_n, raw_n).sqrt();
        if len <= MIN_VAL {
            continue;
        }
        let mut pn = scale(raw_n, 1.0 / len);
        if dot(sub(ref_center, v1), pn) < 0.0 {
            pn = neg(pn);
        }
        scratch.plane_n[n_planes] = pn;
        scratch.plane_d[n_planes] = dot(pn, v1);
        n_planes += 1;
    }

    let max_buf = scratch.poly_a.len();
    let keep_limit = margin + PLANE_KEEP_SLACK;
    let ref_origin = ref_face[0];

    // Special case: open incident edge segment [P, Q].
    if n_inc == 2 {
        let mut p = inc_face[0];
        let mut q = inc_face[1];
        for e in 0..n_planes {
            let pn = scratch.plane_n[e];
            let pd = scratch.plane_d[e];
            let dp = dot(p, pn) - pd;
            let dq = dot(q, pn) - pd;
            let in_p = dp >= -MIN_VAL;
            let in_q = dq >= -MIN_VAL;
            if !in_p && !in_q {
                return 0;
            }
            if in_p && in_q {
                continue;
            }
            let denom = dp - dq;
            if denom.abs() > 0.0 {
                let t = (dp / denom).clamp(0.0, 1.0);
                let hit = add_scaled(p, sub(q, p), t);
                if !in_p {
                    p = hit;
                } else {
                    q = hit;
                }
            }
        }
        let mut count = 0usize;
        if dot(sub(p, ref_origin), ref_normal) <= keep_limit {
            scratch.poly_a[count] = p;
            count += 1;
        }
        if dot(sub(q, ref_origin), ref_normal) <= keep_limit {
            let diff = sub(q, p);
            if count == 0 || dot(diff, diff) > DEDUP_DIST2 {
                scratch.poly_a[count] = q;
                count += 1;
            }
        }
        return count;
    }

    let mut cur_len = n_inc.min(max_buf);
    scratch.poly_a[..cur_len].copy_from_slice(&inc_face[..cur_len]);

    let mut use_a_as_src = true;
    for e in 0..n_planes {
        if cur_len == 0 {
            break;
        }
        let pn = scratch.plane_n[e];
        let pd = scratch.plane_d[e];
        let (src, dst) = if use_a_as_src {
            (&scratch.poly_a[..cur_len], &mut scratch.poly_b[..])
        } else {
            (&scratch.poly_b[..cur_len], &mut scratch.poly_a[..])
        };
        let mut out_len = 0usize;
        for i in 0..cur_len {
            let p = src[i];
            let q = src[(i + 1) % cur_len];
            let dp = dot(p, pn) - pd;
            let dq = dot(q, pn) - pd;
            let in_p = dp >= -MIN_VAL;
            let in_q = dq >= -MIN_VAL;
            if !in_p && !in_q {
                continue;
            }
            if in_p && in_q {
                if out_len < dst.len() {
                    dst[out_len] = q;
                    out_len += 1;
                }
                continue;
            }
            let denom = dp - dq;
            if denom.abs() > 0.0 {
                let t = (dp / denom).clamp(0.0, 1.0);
                if out_len < dst.len() {
                    dst[out_len] = add_scaled(p, sub(q, p), t);
                    out_len += 1;
                }
            }
            if in_q && out_len < dst.len() {
                dst[out_len] = q;
                out_len += 1;
            }
        }
        cur_len = out_len;
        use_a_as_src = !use_a_as_src;
    }

    if !use_a_as_src {
        for i in 0..cur_len {
            scratch.poly_a[i] = scratch.poly_b[i];
        }
    }

    // Prune vertices above margin and deduplicate consecutive near-coincident points.
    let mut kept = 0usize;
    for i in 0..cur_len {
        let v = scratch.poly_a[i];
        if dot(sub(v, ref_origin), ref_normal) > keep_limit {
            continue;
        }
        if kept > 0 {
            let d = sub(v, scratch.poly_a[kept - 1]);
            if dot(d, d) <= DEDUP_DIST2 {
                continue;
            }
        }
        scratch.poly_a[kept] = v;
        kept += 1;
    }
    if kept > 1 {
        let d = sub(scratch.poly_a[kept - 1], scratch.poly_a[0]);
        if dot(d, d) <= DEDUP_DIST2 {
            kept -= 1;
        }
    }
    kept
}

/// Generate a MultiCCD contact patch from a completed GJK/EPA [`CcdResult`].
///
/// Falls back to writing the single seed witness `(ccd.x1, ccd.x2, ccd.distance)`
/// whenever `max_contacts <= 1`, `out.len() <= 1`, the query is past `margin`,
/// or no face-face / face-edge pair satisfies the alignment tolerances.
#[allow(clippy::too_many_lines)]
pub fn multi_contact_patch(
    obj1: &PosedConvex<'_>,
    obj2: &PosedConvex<'_>,
    ccd: &CcdResult,
    margin: f64,
    max_contacts: usize,
    scratch: &mut GjkEpaScratch,
    out: &mut [PatchWitness],
) -> PatchResult {
    let limit = max_contacts.min(out.len()).min(MAX_MULTICCD_CONTACTS);
    if limit == 0 || ccd.cutoff_exceeded || ccd.distance > margin + PLANE_KEEP_SLACK {
        return PatchResult {
            count: 0,
            normal: ccd.normal,
            kind: PatchKind::Empty,
        };
    }
    let seed = PatchWitness {
        x1: ccd.x1,
        x2: ccd.x2,
        distance: ccd.distance,
    };
    if limit == 1 || ccd.simplex.count == 0 {
        out[0] = seed;
        return PatchResult {
            count: 1,
            normal: ccd.normal,
            kind: PatchKind::Single,
        };
    }

    let (u1, nu1) = unique_indices(&ccd.simplex.index1, ccd.simplex.count);
    let (u2, nu2) = unique_indices(&ccd.simplex.index2, ccd.simplex.count);
    let dir_1_to_2 = ccd.normal;
    let dir_2_to_1 = neg(ccd.normal);

    let mut f1 = CandidateFaceList::default();
    let mut f2 = CandidateFaceList::default();
    collect_candidate_faces(obj1, &u1[..nu1], dir_1_to_2, &mut f1);
    collect_candidate_faces(obj2, &u2[..nu2], dir_2_to_1, &mut f2);

    // 1. Face-face alignment: dot(n1, n2) < -FACE_ALIGN_COS_TOL.
    if let Some((i1, i2)) = find_aligned_faces(&f1, &f2, dir_1_to_2) {
        let mut poly1 = [[0.0; 3]; MAX_LOCAL_FACE_VERTS];
        let mut poly2 = [[0.0; 3]; MAX_LOCAL_FACE_VERTS];
        let n1_v = extract_face_world(obj1, f1.ids[i1], &mut poly1);
        let n2_v = extract_face_world(obj2, f2.ids[i2], &mut poly2);
        if n1_v >= 3 && n2_v >= 3 {
            let n1_w = f1.normals[i1];
            let n2_w = f2.normals[i2];
            // Pick the face more closely aligned with the GJK/EPA contact normal
            // as reference plane (deterministic tie-break to shape 1).
            let a1 = dot(n1_w, dir_1_to_2);
            let a2 = dot(n2_w, dir_2_to_1);
            if a1 >= a2 {
                let clipped =
                    clip_polygon_3d(&poly1[..n1_v], n1_w, &poly2[..n2_v], margin, scratch);
                let written =
                    emit_clipped_ref1(&scratch.poly_a[..clipped], poly1[0], n1_w, 0.0, limit, out);
                if written > 0 {
                    return PatchResult {
                        count: written,
                        normal: n1_w,
                        kind: PatchKind::FaceFace,
                    };
                }
            } else {
                let clipped =
                    clip_polygon_3d(&poly2[..n2_v], n2_w, &poly1[..n1_v], margin, scratch);
                let written =
                    emit_clipped_ref2(&scratch.poly_a[..clipped], poly2[0], n2_w, 0.0, limit, out);
                if written > 0 {
                    return PatchResult {
                        count: written,
                        normal: neg(n2_w),
                        kind: PatchKind::FaceFace,
                    };
                }
            }
        }
    }

    // 2. Face-edge alignment: |dot(edge_unit, face_normal)| < FACE_EDGE_SIN_TOL.
    let mut best_fe: Option<(bool, usize, [f64; 3], [f64; 3], f64)> = None;
    if f2.len > 0 {
        let mut e1 = CandidateEdgeList::default();
        collect_candidate_edges(
            obj1,
            &u1[..nu1],
            &ccd.simplex.vert1,
            ccd.simplex.count,
            dir_1_to_2,
            &mut e1,
        );
        if let Some((ei, fi, score)) = find_aligned_face_edge(&e1, &f2, dir_2_to_1) {
            best_fe = Some((true, fi, e1.p0[ei], e1.p1[ei], score));
        }
    }
    if f1.len > 0 {
        let mut e2 = CandidateEdgeList::default();
        collect_candidate_edges(
            obj2,
            &u2[..nu2],
            &ccd.simplex.vert2,
            ccd.simplex.count,
            dir_2_to_1,
            &mut e2,
        );
        if let Some((ei, fi, score)) = find_aligned_face_edge(&e2, &f1, dir_1_to_2)
            && best_fe.is_none_or(|prev| score < prev.4)
        {
            best_fe = Some((false, fi, e2.p0[ei], e2.p1[ei], score));
        }
    }
    if let Some((edge_on_1, fi, ep0, ep1, _)) = best_fe {
        let mut ref_poly = [[0.0; 3]; MAX_LOCAL_FACE_VERTS];
        let seg = [ep0, ep1];
        if edge_on_1 {
            let n_ref = extract_face_world(obj2, f2.ids[fi], &mut ref_poly);
            let n2_w = f2.normals[fi];
            let cap_r = obj1.geom.core_radius();
            if n_ref >= 3 {
                let clipped =
                    clip_polygon_3d(&ref_poly[..n_ref], n2_w, &seg, margin + cap_r, scratch);
                let written = emit_clipped_ref2(
                    &scratch.poly_a[..clipped],
                    ref_poly[0],
                    n2_w,
                    cap_r,
                    limit.min(2),
                    out,
                );
                if written > 0 {
                    return PatchResult {
                        count: written,
                        normal: neg(n2_w),
                        kind: PatchKind::FaceEdge,
                    };
                }
            }
        } else {
            let n_ref = extract_face_world(obj1, f1.ids[fi], &mut ref_poly);
            let n1_w = f1.normals[fi];
            let cap_r = obj2.geom.core_radius();
            if n_ref >= 3 {
                let clipped =
                    clip_polygon_3d(&ref_poly[..n_ref], n1_w, &seg, margin + cap_r, scratch);
                let written = emit_clipped_ref1(
                    &scratch.poly_a[..clipped],
                    ref_poly[0],
                    n1_w,
                    cap_r,
                    limit.min(2),
                    out,
                );
                if written > 0 {
                    return PatchResult {
                        count: written,
                        normal: n1_w,
                        kind: PatchKind::FaceEdge,
                    };
                }
            }
        }
    }

    out[0] = seed;
    PatchResult {
        count: 1,
        normal: ccd.normal,
        kind: PatchKind::Single,
    }
}

/// Exact contact manifold between an infinite plane (shape 1: local `z = 0`,
/// solid `z <= 0`, outward normal `+z`) and any bounded [`PosedConvex`] (shape 2).
///
/// Emits `normal = +plane_pose.axis(2)` (pointing from plane toward convex).
/// Uses MultiCCD face selection and [`hull4`] reduction for flat/slightly tilted
/// hull, box, cylinder cap, and heightfield prism contacts.
///
/// # Errors
/// Refuses invalid plane pose, invalid convex shape/pose, non-finite/negative
/// `margin`, or plane-vs-plane pairs.
#[allow(clippy::too_many_lines)]
pub fn plane_convex_contacts(
    plane_pose: &ColliderPose,
    convex: &PosedConvex<'_>,
    margin: f64,
    max_contacts: usize,
    scratch: &mut GjkEpaScratch,
    out: &mut [PatchWitness],
) -> Result<PatchResult, GjkEpaError> {
    plane_pose.validate()?;
    convex.validate()?;
    if matches!(convex.geom, ConvexGeom::Plane) {
        return Err(GjkEpaError::UnboundedPlane);
    }
    if !margin.is_finite() || margin < 0.0 {
        return Err(GjkEpaError::InvalidConfig {
            reason: "margin must be finite and nonnegative",
        });
    }
    let n_plane = plane_pose.axis(2);
    let p_plane = plane_pose.position;
    let limit = max_contacts.min(out.len()).min(MAX_MULTICCD_CONTACTS);
    if limit == 0 {
        return Ok(PatchResult {
            count: 0,
            normal: n_plane,
            kind: PatchKind::Empty,
        });
    }

    let eff_margin = margin + 0.5 * convex.margin;
    let keep_limit = eff_margin + PLANE_KEEP_SLACK;
    let (deep_pt, deep_id) = convex.support_world(neg(n_plane), false, None);
    let deep_dist = dot(sub(deep_pt, p_plane), n_plane);
    if deep_dist > keep_limit {
        return Ok(PatchResult {
            count: 0,
            normal: n_plane,
            kind: PatchKind::Empty,
        });
    }

    if limit > 1 {
        let uid = if deep_id >= 0 { [deep_id] } else { [-1] };
        let mut faces = CandidateFaceList::default();
        collect_candidate_faces(
            convex,
            if deep_id >= 0 { &uid } else { &[] },
            neg(n_plane),
            &mut faces,
        );
        // Find the candidate face most anti-parallel to `n_plane`.
        let mut best_face: Option<(usize, f64)> = None;
        for i in 0..faces.len {
            let d = dot(n_plane, faces.normals[i]);
            if d < -FACE_ALIGN_COS_TOL && best_face.is_none_or(|b| d < b.1) {
                best_face = Some((i, d));
            }
        }
        // For hulls with multiple tied vertices on a flat face, scan polygons directly if
        // the single support vertex sits on a slightly rounded corner.
        if best_face.is_none()
            && let ConvexGeom::Hull(hull) = convex.geom
        {
            let mut poly_buf = [[0.0; 3]; MAX_LOCAL_FACE_VERTS];
            let mut best_poly: Option<(usize, f64)> = None;
            let local_down = convex.pose.inverse_transform_vector(neg(n_plane));
            for (pi, poly) in hull.polygons().iter().enumerate() {
                let align = dot(poly.normal, local_down);
                if align > FACE_ALIGN_COS_TOL && best_poly.is_none_or(|b| align > b.1) {
                    best_poly = Some((pi, align));
                }
            }
            if let Some((pi, _)) = best_poly {
                let nv = extract_hull_face(hull, &convex.pose, pi, &mut poly_buf);
                let mut kept = 0usize;
                for &v in &poly_buf[..nv] {
                    if dot(sub(v, p_plane), n_plane) <= keep_limit && kept < scratch.poly_a.len() {
                        scratch.poly_a[kept] = v;
                        kept += 1;
                    }
                }
                if kept > 0 {
                    let written = emit_clipped_ref1(
                        &scratch.poly_a[..kept],
                        p_plane,
                        n_plane,
                        0.0,
                        limit,
                        out,
                    );
                    if written > 0 {
                        return Ok(PatchResult {
                            count: written,
                            normal: n_plane,
                            kind: PatchKind::PlaneConvex,
                        });
                    }
                }
            }
        }

        if let Some((fi, _)) = best_face {
            let mut poly_buf = [[0.0; 3]; MAX_LOCAL_FACE_VERTS];
            let nv = extract_face_world(convex, faces.ids[fi], &mut poly_buf);
            let mut kept = 0usize;
            for &v in &poly_buf[..nv] {
                if dot(sub(v, p_plane), n_plane) <= keep_limit && kept < scratch.poly_a.len() {
                    scratch.poly_a[kept] = v;
                    kept += 1;
                }
            }
            if kept > 0 {
                let written =
                    emit_clipped_ref1(&scratch.poly_a[..kept], p_plane, n_plane, 0.0, limit, out);
                if written > 0 {
                    return Ok(PatchResult {
                        count: written,
                        normal: n_plane,
                        kind: PatchKind::PlaneConvex,
                    });
                }
            }
        }

        // Check edge-against-plane alignment (including capsule & cylinder side).
        let mut edges = CandidateEdgeList::default();
        let verts_arr = [deep_pt, [0.0; 3], [0.0; 3], [0.0; 3]];
        collect_candidate_edges(
            convex,
            if deep_id >= 0 { &uid } else { &[] },
            &verts_arr,
            1,
            neg(n_plane),
            &mut edges,
        );
        let mut best_edge: Option<(usize, f64)> = None;
        for ei in 0..edges.len {
            let e_dir = sub(edges.p1[ei], edges.p0[ei]);
            let len = dot(e_dir, e_dir).sqrt();
            if len <= MIN_VAL {
                continue;
            }
            let sin_val = (dot(e_dir, n_plane) / len).abs();
            if sin_val < FACE_EDGE_SIN_TOL && best_edge.is_none_or(|b| sin_val < b.1) {
                best_edge = Some((ei, sin_val));
            }
        }
        if let Some((ei, _)) = best_edge {
            let cap_r = convex.geom.core_radius();
            let mut kept = 0usize;
            for &v in &[edges.p0[ei], edges.p1[ei]] {
                if dot(sub(v, p_plane), n_plane) <= keep_limit + cap_r {
                    scratch.poly_a[kept] = v;
                    kept += 1;
                }
            }
            if kept > 0 {
                let written = emit_clipped_ref1(
                    &scratch.poly_a[..kept],
                    p_plane,
                    n_plane,
                    cap_r,
                    limit.min(2),
                    out,
                );
                if written > 0 {
                    return Ok(PatchResult {
                        count: written,
                        normal: n_plane,
                        kind: PatchKind::PlaneConvex,
                    });
                }
            }
        }
    }

    // Single deepest vertex witness.
    let x1 = add_scaled(deep_pt, n_plane, -deep_dist);
    out[0] = PatchWitness {
        x1,
        x2: deep_pt,
        distance: deep_dist,
    };
    Ok(PatchResult {
        count: 1,
        normal: n_plane,
        kind: PatchKind::PlaneConvex,
    })
}

// ---------------------------------------------------------------------------
// Internal face/edge extraction & witness emission helpers (zero heap alloc).
// ---------------------------------------------------------------------------

struct CandidateFaceList {
    ids: [usize; MAX_CANDIDATE_FACES],
    normals: [[f64; 3]; MAX_CANDIDATE_FACES],
    len: usize,
}

impl Default for CandidateFaceList {
    fn default() -> Self {
        Self {
            ids: [0; MAX_CANDIDATE_FACES],
            normals: [[0.0; 3]; MAX_CANDIDATE_FACES],
            len: 0,
        }
    }
}

impl CandidateFaceList {
    fn push(&mut self, id: usize, normal: [f64; 3]) {
        if self.len < MAX_CANDIDATE_FACES {
            for i in 0..self.len {
                if self.ids[i] == id {
                    return;
                }
            }
            self.ids[self.len] = id;
            self.normals[self.len] = normal;
            self.len += 1;
        }
    }
}

struct CandidateEdgeList {
    p0: [[f64; 3]; MAX_CANDIDATE_EDGES],
    p1: [[f64; 3]; MAX_CANDIDATE_EDGES],
    len: usize,
}

impl Default for CandidateEdgeList {
    fn default() -> Self {
        Self {
            p0: [[0.0; 3]; MAX_CANDIDATE_EDGES],
            p1: [[0.0; 3]; MAX_CANDIDATE_EDGES],
            len: 0,
        }
    }
}

impl CandidateEdgeList {
    fn push(&mut self, a: [f64; 3], b: [f64; 3]) {
        if self.len < MAX_CANDIDATE_EDGES {
            let d = sub(b, a);
            if dot(d, d) > DEDUP_DIST2 {
                self.p0[self.len] = a;
                self.p1[self.len] = b;
                self.len += 1;
            }
        }
    }
}

fn unique_indices(raw: &[i32; 4], count: usize) -> ([i32; 3], usize) {
    let mut out = [-1i32; 3];
    let mut n = 0usize;
    let take = count.min(3);
    for &id in &raw[..take] {
        if id < 0 {
            continue;
        }
        if !out[..n].contains(&id) {
            out[n] = id;
            n += 1;
        }
    }
    (out, n)
}

fn collect_candidate_faces(
    obj: &PosedConvex<'_>,
    verts: &[i32],
    outward_hint_world: [f64; 3],
    out: &mut CandidateFaceList,
) {
    match obj.geom {
        ConvexGeom::Box { .. } => {
            // Face IDs: 0=-X, 1=+X, 2=-Y, 3=+Y, 4=-Z, 5=+Z.
            if verts.is_empty() {
                for axis in 0..3 {
                    let ax = obj.pose.axis(axis);
                    if dot(ax, outward_hint_world) >= 0.0 {
                        out.push(2 * axis + 1, ax);
                    } else {
                        out.push(2 * axis, neg(ax));
                    }
                }
            } else {
                // Intersect incident faces across shared corner bit flags.
                for axis in 0..3 {
                    let bit = 1 << axis;
                    let first_set = (verts[0] & bit) != 0;
                    if verts.iter().all(|&v| ((v & bit) != 0) == first_set) {
                        let ax = obj.pose.axis(axis);
                        if first_set {
                            out.push(2 * axis + 1, ax);
                        } else {
                            out.push(2 * axis, neg(ax));
                        }
                    }
                }
                if out.len == 0 {
                    for axis in 0..3 {
                        let ax = obj.pose.axis(axis);
                        out.push(2 * axis + 1, ax);
                        out.push(2 * axis, neg(ax));
                    }
                }
            }
        }
        ConvexGeom::Cylinder { .. } => {
            // Face IDs: 0 = -Z cap, 1 = +Z cap (16-gon).
            let az = obj.pose.axis(2);
            if dot(az, outward_hint_world) >= 0.0 {
                out.push(1, az);
            } else {
                out.push(0, neg(az));
            }
        }
        ConvexGeom::Hull(hull) => {
            if !verts.is_empty() {
                let first = hull.vertex_polygons(verts[0] as usize);
                // Intersect polymap across all unique witness vertices.
                for &pid in first {
                    let shared = verts[1..]
                        .iter()
                        .all(|&v| hull.vertex_polygons(v as usize).binary_search(&pid).is_ok());
                    if shared {
                        let n_w = obj
                            .pose
                            .transform_vector(hull.polygons()[pid as usize].normal);
                        out.push(pid as usize, n_w);
                    }
                }
                // Fallback to union if witness vertices span adjacent faces.
                if out.len == 0 {
                    for &v in verts {
                        for &pid in hull.vertex_polygons(v as usize) {
                            let n_w = obj
                                .pose
                                .transform_vector(hull.polygons()[pid as usize].normal);
                            out.push(pid as usize, n_w);
                        }
                    }
                }
            } else {
                let local_hint = obj.pose.inverse_transform_vector(outward_hint_world);
                let (vid, _) = hull.hillclimb_support(local_hint, None);
                for &pid in hull.vertex_polygons(vid as usize) {
                    let n_w = obj
                        .pose
                        .transform_vector(hull.polygons()[pid as usize].normal);
                    out.push(pid as usize, n_w);
                }
            }
        }
        ConvexGeom::HFieldPrism { vertices } => {
            // Face IDs: 0=top (0,1,2), 1=bot (3,5,4), 2=(0,3,4,1), 3=(1,4,5,2), 4=(2,5,3,0).
            const PRISM_FACES: [&[usize]; 5] = [
                &[0, 1, 2],
                &[3, 5, 4],
                &[0, 3, 4, 1],
                &[1, 4, 5, 2],
                &[2, 5, 3, 0],
            ];
            let push_prism_face = |fi: usize, out: &mut CandidateFaceList| {
                let ids = PRISM_FACES[fi];
                let nn = cross(
                    sub(vertices[ids[1]], vertices[ids[0]]),
                    sub(vertices[ids[2]], vertices[ids[0]]),
                );
                let len = dot(nn, nn).sqrt();
                if len > MIN_VAL {
                    let n_w = obj.pose.transform_vector(scale(nn, 1.0 / len));
                    out.push(fi, n_w);
                }
            };
            if verts.is_empty() {
                for fi in 0..5 {
                    push_prism_face(fi, out);
                }
            } else {
                for fi in 0..5 {
                    if verts
                        .iter()
                        .all(|&v| PRISM_FACES[fi].contains(&(v as usize)))
                    {
                        push_prism_face(fi, out);
                    }
                }
                if out.len == 0 {
                    for fi in 0..5 {
                        push_prism_face(fi, out);
                    }
                }
            }
        }
        ConvexGeom::Plane
        | ConvexGeom::Sphere { .. }
        | ConvexGeom::Capsule { .. }
        | ConvexGeom::Ellipsoid { .. } => {}
    }
}

fn extract_face_world(
    obj: &PosedConvex<'_>,
    face_id: usize,
    dst: &mut [[f64; 3]; MAX_LOCAL_FACE_VERTS],
) -> usize {
    match obj.geom {
        ConvexGeom::Box { half_extents } => {
            let [hx, hy, hz] = half_extents;
            // All 6 faces ordered CCW when viewed from outside along outward normal.
            let local: [[f64; 3]; 4] = match face_id {
                0 => [
                    [-hx, -hy, -hz],
                    [-hx, -hy, hz],
                    [-hx, hy, hz],
                    [-hx, hy, -hz],
                ], // -X
                1 => [[hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [hx, -hy, hz]], // +X
                2 => [
                    [-hx, -hy, -hz],
                    [hx, -hy, -hz],
                    [hx, -hy, hz],
                    [-hx, -hy, hz],
                ], // -Y
                3 => [[-hx, hy, -hz], [-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz]], // +Y
                4 => [
                    [-hx, -hy, -hz],
                    [-hx, hy, -hz],
                    [hx, hy, -hz],
                    [hx, -hy, -hz],
                ], // -Z
                _ => [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]], // +Z
            };
            for (i, &p) in local.iter().enumerate() {
                dst[i] = obj.pose.transform_point(p);
            }
            4
        }
        ConvexGeom::Cylinder {
            radius,
            half_length,
        } => {
            let z = if face_id == 1 {
                half_length
            } else {
                -half_length
            };
            let sign = if face_id == 1 { 1.0 } else { -1.0 };
            for i in 0..CYLINDER_CAP_SIDES {
                let theta =
                    sign * (2.0 * core::f64::consts::PI * (i as f64)) / (CYLINDER_CAP_SIDES as f64);
                let (s, c) = theta.sin_cos();
                dst[i] = obj.pose.transform_point([radius * c, radius * s, z]);
            }
            CYLINDER_CAP_SIDES
        }
        ConvexGeom::Hull(hull) => extract_hull_face(hull, &obj.pose, face_id, dst),
        ConvexGeom::HFieldPrism { vertices } => {
            let ids: &[usize] = match face_id {
                0 => &[0, 1, 2],
                1 => &[3, 5, 4],
                2 => &[0, 3, 4, 1],
                3 => &[1, 4, 5, 2],
                _ => &[2, 5, 3, 0],
            };
            for (i, &id) in ids.iter().enumerate() {
                dst[i] = obj.pose.transform_point(vertices[id]);
            }
            ids.len()
        }
        _ => 0,
    }
}

fn extract_hull_face(
    hull: &ConvexHull,
    pose: &ColliderPose,
    poly_idx: usize,
    dst: &mut [[f64; 3]; MAX_LOCAL_FACE_VERTS],
) -> usize {
    let ids = hull.polygon_vertex_indices(poly_idx);
    let n = ids.len().min(MAX_LOCAL_FACE_VERTS);
    let verts = hull.vertices();
    for i in 0..n {
        dst[i] = pose.transform_point(verts[ids[i] as usize]);
    }
    n
}

fn collect_candidate_edges(
    obj: &PosedConvex<'_>,
    verts: &[i32],
    simplex_world: &[[f64; 3]; 4],
    simplex_count: usize,
    outward_hint_world: [f64; 3],
    out: &mut CandidateEdgeList,
) {
    match obj.geom {
        ConvexGeom::Capsule { half_length, .. } => {
            let a = obj.pose.transform_point([0.0, 0.0, -half_length]);
            let b = obj.pose.transform_point([0.0, 0.0, half_length]);
            out.push(a, b);
        }
        ConvexGeom::Cylinder {
            radius,
            half_length,
        } => {
            let local_d = obj.pose.inverse_transform_vector(outward_hint_world);
            let rlen = (local_d[0] * local_d[0] + local_d[1] * local_d[1]).sqrt();
            if rlen > MIN_VAL {
                let rx = radius * local_d[0] / rlen;
                let ry = radius * local_d[1] / rlen;
                let a = obj.pose.transform_point([rx, ry, -half_length]);
                let b = obj.pose.transform_point([rx, ry, half_length]);
                out.push(a, b);
            }
        }
        ConvexGeom::Box { half_extents } => {
            if verts.len() >= 2 {
                out.push(
                    box_corner_world(&obj.pose, half_extents, verts[0]),
                    box_corner_world(&obj.pose, half_extents, verts[1]),
                );
            } else if verts.len() == 1 {
                let v0 = verts[0];
                let p0 = box_corner_world(&obj.pose, half_extents, v0);
                for axis in 0..3 {
                    let nb = v0 ^ (1 << axis);
                    out.push(p0, box_corner_world(&obj.pose, half_extents, nb));
                }
            }
        }
        ConvexGeom::Hull(hull) => {
            let hv = hull.vertices();
            if verts.len() >= 2 {
                out.push(
                    obj.pose.transform_point(hv[verts[0] as usize]),
                    obj.pose.transform_point(hv[verts[1] as usize]),
                );
            } else if verts.len() == 1 {
                let v0 = verts[0] as usize;
                let p0 = obj.pose.transform_point(hv[v0]);
                for &nb in hull.vertex_neighbors(v0) {
                    out.push(p0, obj.pose.transform_point(hv[nb as usize]));
                }
            }
        }
        ConvexGeom::HFieldPrism { vertices } => {
            const PRISM_NEIGHBORS: [[usize; 3]; 6] = [
                [1, 2, 3],
                [0, 2, 4],
                [0, 1, 5],
                [0, 4, 5],
                [1, 3, 5],
                [2, 3, 4],
            ];
            if verts.len() >= 2 {
                out.push(
                    obj.pose.transform_point(vertices[verts[0] as usize]),
                    obj.pose.transform_point(vertices[verts[1] as usize]),
                );
            } else if verts.len() == 1 {
                let v0 = verts[0] as usize;
                let p0 = obj.pose.transform_point(vertices[v0]);
                for &nb in &PRISM_NEIGHBORS[v0] {
                    out.push(p0, obj.pose.transform_point(vertices[nb]));
                }
            }
        }
        _ => {
            if simplex_count >= 2 {
                out.push(simplex_world[0], simplex_world[1]);
            }
        }
    }
}

fn box_corner_world(pose: &ColliderPose, h: [f64; 3], code: i32) -> [f64; 3] {
    pose.transform_point([
        if (code & 1) != 0 { h[0] } else { -h[0] },
        if (code & 2) != 0 { h[1] } else { -h[1] },
        if (code & 4) != 0 { h[2] } else { -h[2] },
    ])
}

fn find_aligned_faces(
    f1: &CandidateFaceList,
    f2: &CandidateFaceList,
    dir_1_to_2: [f64; 3],
) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize, f64)> = None;
    for i in 0..f1.len {
        let n1 = f1.normals[i];
        // Face on obj1 must broadly face toward obj2 along the separation normal.
        if dot(n1, dir_1_to_2) <= 0.5 {
            continue;
        }
        for j in 0..f2.len {
            let n2 = f2.normals[j];
            let opp = dot(n1, n2);
            if opp < -FACE_ALIGN_COS_TOL {
                // Score combines anti-parallelism and alignment with dir_1_to_2.
                let score = -opp + 0.01 * (dot(n1, dir_1_to_2) - dot(n2, dir_1_to_2));
                if best.is_none_or(|b| score > b.2) {
                    best = Some((i, j, score));
                }
            }
        }
    }
    best.map(|(i, j, _)| (i, j))
}

fn find_aligned_face_edge(
    edges: &CandidateEdgeList,
    faces: &CandidateFaceList,
    face_outward_hint: [f64; 3],
) -> Option<(usize, usize, f64)> {
    let mut best: Option<(usize, usize, f64)> = None;
    for fi in 0..faces.len {
        let nf = faces.normals[fi];
        if dot(nf, face_outward_hint) <= 0.5 {
            continue;
        }
        for ei in 0..edges.len {
            let e = sub(edges.p1[ei], edges.p0[ei]);
            let len = dot(e, e).sqrt();
            if len <= MIN_VAL {
                continue;
            }
            let sin_val = (dot(e, nf) / len).abs();
            if sin_val < FACE_EDGE_SIN_TOL && best.is_none_or(|b| sin_val < b.2) {
                best = Some((ei, fi, sin_val));
            }
        }
    }
    best
}

/// Emit witnesses when shape 1 supplies the reference face (`normal = +n1`).
fn emit_clipped_ref1(
    poly: &[[f64; 3]],
    ref_point: [f64; 3],
    n1: [f64; 3],
    inc_radius: f64,
    limit: usize,
    out: &mut [PatchWitness],
) -> usize {
    let n = poly.len();
    if n == 0 || limit == 0 {
        return 0;
    }
    let make = |v: [f64; 3]| -> PatchWitness {
        let h = dot(sub(v, ref_point), n1);
        let x1 = add_scaled(v, n1, -h);
        let x2 = add_scaled(v, n1, -inc_radius);
        PatchWitness {
            x1,
            x2,
            distance: h - inc_radius,
        }
    };
    if limit == 2 && n > 2 {
        let (a, b) = farthest_pair(poly);
        out[0] = make(poly[a]);
        out[1] = make(poly[b]);
        return 2;
    }
    if limit <= 4 && n > 4 {
        let idx = hull4(poly);
        let take = limit.min(4);
        for i in 0..take {
            out[i] = make(poly[idx[i]]);
        }
        return take;
    }
    let take = n.min(limit);
    for i in 0..take {
        let pick = if n > limit { (i * n) / limit } else { i };
        out[i] = make(poly[pick]);
    }
    take
}

/// Emit witnesses when shape 2 supplies the reference face (`normal = -n2`).
fn emit_clipped_ref2(
    poly: &[[f64; 3]],
    ref_point: [f64; 3],
    n2: [f64; 3],
    inc_radius: f64,
    limit: usize,
    out: &mut [PatchWitness],
) -> usize {
    let n = poly.len();
    if n == 0 || limit == 0 {
        return 0;
    }
    let make = |v: [f64; 3]| -> PatchWitness {
        let h = dot(sub(v, ref_point), n2);
        let x2 = add_scaled(v, n2, -h);
        let x1 = add_scaled(v, n2, -inc_radius);
        PatchWitness {
            x1,
            x2,
            distance: h - inc_radius,
        }
    };
    if limit == 2 && n > 2 {
        let (a, b) = farthest_pair(poly);
        out[0] = make(poly[a]);
        out[1] = make(poly[b]);
        return 2;
    }
    if limit <= 4 && n > 4 {
        let idx = hull4(poly);
        let take = limit.min(4);
        for i in 0..take {
            out[i] = make(poly[idx[i]]);
        }
        return take;
    }
    let take = n.min(limit);
    for i in 0..take {
        let pick = if n > limit { (i * n) / limit } else { i };
        out[i] = make(poly[pick]);
    }
    take
}

fn farthest_pair(poly: &[[f64; 3]]) -> (usize, usize) {
    let mut best = (0usize, 1usize);
    let mut best_d2 = -1.0_f64;
    for i in 0..poly.len() {
        for j in (i + 1)..poly.len() {
            let d = sub(poly[j], poly[i]);
            let d2 = dot(d, d);
            if d2 > best_d2 {
                best_d2 = d2;
                best = (i, j);
            }
        }
    }
    best
}
