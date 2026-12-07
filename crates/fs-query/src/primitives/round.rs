//! Sphere, capsule, cylinder and ellipsoid kernels (MuJoCo
//! `engine_collision_primitive.c`: `mjraw_SphereSphere`,
//! `mjraw_SphereCapsule`, `mjc_SphereCylinder`, `mjraw_CapsuleCapsule`,
//! `mjc_segWeights`), plus the exact sphere-ellipsoid contact through
//! Eberly's point-ellipsoid distance.

use super::plane::raw_plane_sphere;
use super::{
    ColliderPose, ContactPoint, ContactQuery, MIN_VAL, PrimitiveError, add, add_scaled, cross, dot,
    emit, neg, normalize3, prepare, scale, sub,
};

/// Raw sphere-sphere test writing at most one contact at `out[k]`. `z1` and
/// `z2` are the two frames' z axes, used only when the centres coincide
/// (normal `z1 x z2`, or `(1, 0, 0)` when those are parallel).
#[allow(clippy::too_many_arguments)]
pub(crate) fn raw_sphere_sphere(
    out: &mut [ContactPoint],
    k: usize,
    query: &ContactQuery,
    pos1: [f64; 3],
    z1: [f64; 3],
    r1: f64,
    pos2: [f64; 3],
    z2: [f64; 3],
    r2: f64,
) -> usize {
    let dif = sub(pos1, pos2);
    let cdist_sqr = dot(dif, dif);
    let min_dist = query.margin + r1 + r2;
    if cdist_sqr > min_dist * min_dist {
        return 0;
    }
    let dist = cdist_sqr.sqrt() - r1 - r2;
    let (mut normal, len) = normalize3(sub(pos2, pos1));
    if len < MIN_VAL {
        normal = normalize3(cross(z1, z2)).0;
    }
    let pos = add_scaled(pos1, normal, r1 + dist / 2.0);
    emit(out, k, pos, normal, dist, None, query);
    1
}

/// Sphere against sphere. At most 1 contact.
///
/// # Errors
/// Query admission and an output slice shorter than 1.
pub fn sphere_sphere(
    out: &mut [ContactPoint],
    query: &ContactQuery,
    sphere1: &ColliderPose,
    radius1: f64,
    sphere2: &ColliderPose,
    radius2: f64,
) -> Result<usize, PrimitiveError> {
    prepare(out, query, 1)?;
    Ok(raw_sphere_sphere(
        out,
        0,
        query,
        sphere1.position,
        sphere1.axis(2),
        radius1,
        sphere2.position,
        sphere2.axis(2),
        radius2,
    ))
}

/// Raw sphere-capsule writing at most one contact at `out[k]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn raw_sphere_capsule(
    out: &mut [ContactPoint],
    k: usize,
    query: &ContactQuery,
    center: [f64; 3],
    z1: [f64; 3],
    r1: f64,
    capsule: &ColliderPose,
    r2: f64,
    half_length: f64,
) -> usize {
    let axis = capsule.axis(2);
    let x = dot(axis, sub(center, capsule.position)).clamp(-half_length, half_length);
    let nearest = add_scaled(capsule.position, axis, x);
    raw_sphere_sphere(out, k, query, center, z1, r1, nearest, axis, r2)
}

/// Sphere against capsule: sphere-sphere with the nearest segment point.
/// At most 1 contact.
///
/// # Errors
/// Query admission and an output slice shorter than 1.
pub fn sphere_capsule(
    out: &mut [ContactPoint],
    query: &ContactQuery,
    sphere: &ColliderPose,
    radius: f64,
    capsule: &ColliderPose,
    capsule_radius: f64,
    half_length: f64,
) -> Result<usize, PrimitiveError> {
    prepare(out, query, 1)?;
    Ok(raw_sphere_capsule(
        out,
        0,
        query,
        sphere.position,
        sphere.axis(2),
        radius,
        capsule,
        capsule_radius,
        half_length,
    ))
}

/// Sphere against cylinder with the Voronoi split of MuJoCo
/// `mjc_SphereCylinder`: side (sphere-sphere with the axis point), cap
/// (plane-sphere with the cap plane, normal flipped), deep interior (the
/// nearer of side and cap), or rim corner (sphere against the rim point).
/// At most 1 contact.
///
/// # Errors
/// Query admission and an output slice shorter than 1.
pub fn sphere_cylinder(
    out: &mut [ContactPoint],
    query: &ContactQuery,
    sphere: &ColliderPose,
    radius: f64,
    cylinder: &ColliderPose,
    cylinder_radius: f64,
    half_length: f64,
) -> Result<usize, PrimitiveError> {
    prepare(out, query, 1)?;
    let pos1 = sphere.position;
    let z1 = sphere.axis(2);
    let pos2 = cylinder.position;
    let axis = cylinder.axis(2);

    let vec = sub(pos1, pos2);
    let x = dot(axis, vec);
    let a_proj = scale(axis, x);
    let p_proj = sub(vec, a_proj);
    let p_proj_sqr = dot(p_proj, p_proj);

    let mut collide_side = x.abs() < half_length;
    let mut collide_cap = p_proj_sqr < cylinder_radius * cylinder_radius;
    if collide_side && collide_cap {
        // Deep penetration: the centre is inside; exit the nearer way.
        let dist_cap = half_length - x.abs();
        let dist_radius = cylinder_radius - p_proj_sqr.sqrt();
        if dist_cap < dist_radius {
            collide_side = false;
        } else {
            collide_cap = false;
        }
    }

    if collide_side {
        let axis_point = add(a_proj, pos2);
        return Ok(raw_sphere_sphere(
            out,
            0,
            query,
            pos1,
            z1,
            radius,
            axis_point,
            axis,
            cylinder_radius,
        ));
    }

    if collide_cap {
        let (cap_pos, cap_normal) = if x > 0.0 {
            (add_scaled(pos2, axis, half_length), axis)
        } else {
            (add_scaled(pos2, axis, -half_length), neg(axis))
        };
        let n = raw_plane_sphere(out, 0, query, cap_pos, cap_normal, pos1, radius, None);
        if n > 0 {
            // The cap plane was shape 1 in that call; the sphere is shape 1
            // here, so the normal (and the frame's second tangent) flip.
            out[0] = out[0].flipped();
        }
        return Ok(n);
    }

    // Rim corner: sphere against a point sphere on the rim.
    let rim_dir = scale(p_proj, cylinder_radius / p_proj_sqr.sqrt());
    let corner = add(
        add(
            scale(axis, if x > 0.0 { half_length } else { -half_length }),
            rim_dir,
        ),
        pos2,
    );
    Ok(raw_sphere_sphere(
        out, 0, query, pos1, z1, radius, corner, axis, 0.0,
    ))
}

/// Sphere against ellipsoid through the exact closest boundary point (see
/// [`ellipsoid_closest_point`]): `distance = signed distance of the centre
/// - radius`, normal along the ellipsoid's inward surface normal at the
/// closest point (from the sphere toward the ellipsoid). At most 1 contact.
///
/// # Errors
/// Query admission and an output slice shorter than 1.
pub fn sphere_ellipsoid(
    out: &mut [ContactPoint],
    query: &ContactQuery,
    sphere: &ColliderPose,
    radius: f64,
    ellipsoid: &ColliderPose,
    radii: [f64; 3],
) -> Result<usize, PrimitiveError> {
    prepare(out, query, 1)?;
    let local = ellipsoid.inverse_transform_point(sphere.position);
    let (closest, sd) = ellipsoid_closest_point(radii, local);
    let dist = sd - radius;
    if dist > query.margin {
        return Ok(0);
    }
    // Outward surface normal at the closest point (gradient of the implicit
    // function); the contact normal points into the ellipsoid.
    let grad = [
        closest[0] / (radii[0] * radii[0]),
        closest[1] / (radii[1] * radii[1]),
        closest[2] / (radii[2] * radii[2]),
    ];
    let (outward_local, _) = normalize3(grad);
    let normal = neg(ellipsoid.transform_vector(outward_local));
    let pos = add_scaled(sphere.position, normal, radius + dist / 2.0);
    emit(out, 0, pos, normal, dist, None, query);
    Ok(1)
}

/// Closest-point parameters of two segments (MuJoCo `mjc_segWeights`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SegmentClosest {
    /// Number of closest-point pairs: 1, or 2 for (near-)parallel segments.
    pub count: usize,
    /// `[s, t]` for each pair: `A + s (B - A)` and `C + t (D - C)`, both in
    /// `[0, 1]`.
    pub weights: [[f64; 2]; 2],
}

fn clamp_seg(s: f64, t: f64, s0: f64, s1: f64) -> [f64; 2] {
    if t < 0.0 {
        [s0.clamp(0.0, 1.0), 0.0]
    } else if t > 1.0 {
        [s1.clamp(0.0, 1.0), 1.0]
    } else {
        [s, t]
    }
}

/// Closest points of segments `AB` and `CD` (Ericson 5.1.9 Voronoi regions)
/// stabilized for near-parallel segments: the determinant is
/// `|AB x CD|^2` (Lagrange's identity) instead of `a e - b^2`, and the
/// numerator of `s` is `(AB x CD) . (CD x CA)` (Binet-Cauchy) instead of
/// `b f - c e`, so neither cancels catastrophically. Segments with
/// `sin^2(angle) <= 1e-8` are treated as parallel and yield two pairs: the
/// ends of the overlap of their projections.
#[must_use]
pub fn segment_closest_weights(
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    d: [f64; 3],
) -> SegmentClosest {
    const SIN2: f64 = 1e-8;
    let ab = sub(b, a);
    let cd = sub(d, c);
    let ca = sub(a, c);
    let dot1 = dot(ab, ab);
    let dot2 = dot(cd, cd);
    let dot3 = dot(cd, ca);
    let dot4 = dot(ab, ca);
    let dot5 = dot(ab, cd);
    let one = |w: [f64; 2]| SegmentClosest {
        count: 1,
        weights: [w, [0.0; 2]],
    };

    if dot1 <= MIN_VAL && dot2 <= MIN_VAL {
        return one([0.0, 0.0]);
    }
    if dot1 <= MIN_VAL {
        return one([0.0, (dot3 / dot2).clamp(0.0, 1.0)]);
    }
    if dot2 <= MIN_VAL {
        return one([(-dot4 / dot1).clamp(0.0, 1.0), 0.0]);
    }

    // Projections of C (t = 0) and D (t = 1) onto AB.
    let s0 = -dot4 / dot1;
    let s1 = (dot5 - dot4) / dot1;

    let ab_x_cd = cross(ab, cd);
    let det = dot(ab_x_cd, ab_x_cd);
    if det > SIN2 * dot1 * dot2 {
        let s = (dot(ab_x_cd, cross(cd, ca)) / det).clamp(0.0, 1.0);
        return one(clamp_seg(s, (dot5 * s + dot3) / dot2, s0, s1));
    }
    SegmentClosest {
        count: 2,
        weights: [
            clamp_seg(0.0, dot3 / dot2, s0, s1),
            clamp_seg(1.0, (dot5 + dot3) / dot2, s0, s1),
        ],
    }
}

/// Capsule against capsule: sphere-sphere at each closest-point pair of the
/// two segments ([`segment_closest_weights`]). Two contacts when the
/// segments are parallel within `sin^2 < 1e-8` and both pairs are within the
/// margin.
///
/// # Errors
/// Query admission and an output slice shorter than 2.
#[allow(clippy::too_many_arguments)]
pub fn capsule_capsule(
    out: &mut [ContactPoint],
    query: &ContactQuery,
    capsule1: &ColliderPose,
    radius1: f64,
    half_length1: f64,
    capsule2: &ColliderPose,
    radius2: f64,
    half_length2: f64,
) -> Result<usize, PrimitiveError> {
    prepare(out, query, 2)?;
    let z1 = capsule1.axis(2);
    let z2 = capsule2.axis(2);
    let axis1 = scale(z1, half_length1);
    let axis2 = scale(z2, half_length2);
    let p1 = sub(capsule1.position, axis1);
    let p2 = add(capsule1.position, axis1);
    let q1 = sub(capsule2.position, axis2);
    let q2 = add(capsule2.position, axis2);
    let closest = segment_closest_weights(p1, p2, q1, q2);
    let mut ncon = 0;
    for w in closest.weights.iter().take(closest.count) {
        let v1 = add_scaled(p1, sub(p2, p1), w[0]);
        let v2 = add_scaled(q1, sub(q2, q1), w[1]);
        ncon += raw_sphere_sphere(out, ncon, query, v1, z1, radius1, v2, z2, radius2);
    }
    Ok(ncon)
}

// ---------------------------------------------------------------------------
// Point-ellipsoid distance (D. Eberly, "Distance from a Point to an Ellipse,
// an Ellipsoid, or a Hyperellipsoid", Geometric Tools, robust bisection).
// ---------------------------------------------------------------------------

fn robust_length2(a: f64, b: f64) -> f64 {
    let m = a.abs().max(b.abs());
    if m == 0.0 {
        return 0.0;
    }
    let (x, y) = (a / m, b / m);
    m * (x * x + y * y).sqrt()
}

fn robust_length3(a: f64, b: f64, c: f64) -> f64 {
    let m = a.abs().max(b.abs()).max(c.abs());
    if m == 0.0 {
        return 0.0;
    }
    let (x, y, z) = (a / m, b / m, c / m);
    m * (x * x + y * y + z * z).sqrt()
}

/// Bisection stops when the midpoint repeats an endpoint; the bound below
/// (binary64 digits plus the exponent range) can never be reached first.
const MAX_BISECTIONS: usize = 1100;

/// Bisects the shifted secular root `t = s + 1.0 > 0` for `ellipse_closest`
/// (`r0 >= 1.0`, `dr0 = r0 - 1.0 >= 0.0`, `z0 > 0.0`, `z1 > 0.0`) so tiny
/// near-axis coordinates (`z1 << f64::EPSILON`) never suffer cancellation or
/// division by zero in `s + 1.0`.
fn root2_shifted(r0: f64, dr0: f64, z0: f64, z1: f64, g: f64) -> f64 {
    let n0 = r0 * z0;
    let mut t0 = if g < 0.0 { z1 } else { z1.max(1.0) };
    let mut t1 = if g < 0.0 { 1.0 } else { robust_length2(n0, z1) };
    let mut t = t1;
    for _ in 0..MAX_BISECTIONS {
        t = 0.5 * (t0 + t1);
        if t == t0 || t == t1 {
            break;
        }
        let ratio0 = n0 / (t + dr0);
        let ratio1 = z1 / t;
        let gs = ratio0 * ratio0 + ratio1 * ratio1 - 1.0;
        if gs > 0.0 {
            t0 = t;
        } else if gs < 0.0 {
            t1 = t;
        } else {
            break;
        }
    }
    t
}

/// Bisects the shifted secular root `t = s + 1.0 > 0` for `ellipsoid_closest_sorted`
/// (`r0 >= r1 >= 1.0`, `dr0 = r0 - 1.0 >= 0.0`, `dr1 = r1 - 1.0 >= 0.0`,
/// `z0, z1, z2 > 0.0`) without `s + 1.0` cancellation near `-1.0`.
#[allow(clippy::many_single_char_names, clippy::too_many_arguments)]
fn root3_shifted(r0: f64, r1: f64, dr0: f64, dr1: f64, z0: f64, z1: f64, z2: f64, g: f64) -> f64 {
    let n0 = r0 * z0;
    let n1 = r1 * z1;
    let mut t0 = if g < 0.0 { z2 } else { z2.max(1.0) };
    let mut t1 = if g < 0.0 {
        1.0
    } else {
        robust_length3(n0, n1, z2)
    };
    let mut t = t1;
    for _ in 0..MAX_BISECTIONS {
        t = 0.5 * (t0 + t1);
        if t == t0 || t == t1 {
            break;
        }
        let ratio0 = n0 / (t + dr0);
        let ratio1 = n1 / (t + dr1);
        let ratio2 = z2 / t;
        let gs = ratio0 * ratio0 + ratio1 * ratio1 + ratio2 * ratio2 - 1.0;
        if gs > 0.0 {
            t0 = t;
        } else if gs < 0.0 {
            t1 = t;
        } else {
            break;
        }
    }
    t
}

/// First-quadrant ellipse (`e0 >= e1 > 0`, `y0, y1 >= 0`): closest point.
fn ellipse_closest(e0: f64, e1: f64, y0: f64, y1: f64) -> [f64; 2] {
    let z1 = y1 / e1;
    if z1 > 0.0 {
        let z0 = y0 / e0;
        if z0 > 0.0 {
            let g = z0 * z0 + z1 * z1 - 1.0;
            if g != 0.0 {
                let q0 = e0 / e1;
                let r0 = q0 * q0;
                let dr0 = ((e0 - e1) / e1) * (q0 + 1.0);
                let tbar = root2_shifted(r0, dr0, z0, z1, g);
                [r0 * y0 / (tbar + dr0), y1 / tbar]
            } else {
                [y0, y1]
            }
        } else {
            [0.0, e1]
        }
    } else {
        let numer0 = e0 * y0;
        let denom0 = e0 * e0 - e1 * e1;
        if numer0 < denom0 {
            let xde0 = numer0 / denom0;
            [e0 * xde0, e1 * (1.0 - xde0 * xde0).sqrt()]
        } else {
            [e0, 0.0]
        }
    }
}

/// First-octant ellipsoid (`e0 >= e1 >= e2 > 0`, `y >= 0`): closest point.
#[allow(clippy::many_single_char_names)]
fn ellipsoid_closest_sorted(e: [f64; 3], y: [f64; 3]) -> [f64; 3] {
    let z2 = y[2] / e[2];
    if z2 > 0.0 {
        let z1 = y[1] / e[1];
        if z1 > 0.0 {
            let z0 = y[0] / e[0];
            if z0 > 0.0 {
                let g = z0 * z0 + z1 * z1 + z2 * z2 - 1.0;
                if g != 0.0 {
                    let q0 = e[0] / e[2];
                    let q1 = e[1] / e[2];
                    let r0 = q0 * q0;
                    let r1 = q1 * q1;
                    let dr0 = ((e[0] - e[2]) / e[2]) * (q0 + 1.0);
                    let dr1 = ((e[1] - e[2]) / e[2]) * (q1 + 1.0);
                    let tbar = root3_shifted(r0, r1, dr0, dr1, z0, z1, z2, g);
                    [
                        r0 * y[0] / (tbar + dr0),
                        r1 * y[1] / (tbar + dr1),
                        y[2] / tbar,
                    ]
                } else {
                    y
                }
            } else {
                let [x1, x2] = ellipse_closest(e[1], e[2], y[1], y[2]);
                [0.0, x1, x2]
            }
        } else if y[0] > 0.0 {
            let [x0, x2] = ellipse_closest(e[0], e[2], y[0], y[2]);
            [x0, 0.0, x2]
        } else {
            [0.0, 0.0, e[2]]
        }
    } else {
        let denom0 = e[0] * e[0] - e[2] * e[2];
        let denom1 = e[1] * e[1] - e[2] * e[2];
        let numer0 = e[0] * y[0];
        let numer1 = e[1] * y[1];
        if numer0 < denom0 && numer1 < denom1 {
            let xde0 = numer0 / denom0;
            let xde1 = numer1 / denom1;
            let discr = 1.0 - xde0 * xde0 - xde1 * xde1;
            if discr > 0.0 {
                return [e[0] * xde0, e[1] * xde1, e[2] * discr.sqrt()];
            }
        }
        let [x0, x1] = ellipse_closest(e[0], e[1], y[0], y[1]);
        [x0, x1, 0.0]
    }
}

/// Closest boundary point of the axis-aligned ellipsoid with semi-axes
/// `radii` (local frame) to `point`, and the signed distance (positive
/// outside, negative inside).
///
/// Eberly's robust method: axes are sorted by length, the query is folded
/// into the first octant, and the unique root of the Lagrange secular
/// equation on `(-e_min^2, inf)` is found by bisection until the midpoint
/// repeats an endpoint (deterministic, at most ~1100 halvings, typically
/// ~60). The planar sub-cases with zero coordinates follow the reference
/// exactly, including interior points on a principal plane whose closest
/// point leaves that plane. Valid inside and outside.
#[must_use]
pub fn ellipsoid_closest_point(radii: [f64; 3], point: [f64; 3]) -> ([f64; 3], f64) {
    // Sort axes by decreasing radius (stable, deterministic).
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
        point[order[0]].abs(),
        point[order[1]].abs(),
        point[order[2]].abs(),
    ];
    let x = ellipsoid_closest_sorted(e, y);
    let distance = robust_length3(x[0] - y[0], x[1] - y[1], x[2] - y[2]);
    let level = (y[0] / e[0]) * (y[0] / e[0])
        + (y[1] / e[1]) * (y[1] / e[1])
        + (y[2] / e[2]) * (y[2] / e[2]);
    let mut closest = [0.0; 3];
    for k in 0..3 {
        closest[order[k]] = x[k].copysign(if point[order[k]] < 0.0 { -1.0 } else { 1.0 });
    }
    let signed = if level < 1.0 { -distance } else { distance };
    (closest, signed)
}
