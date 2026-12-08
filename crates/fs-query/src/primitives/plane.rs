//! Plane kernels (MuJoCo `engine_collision_primitive.c`: `mjraw_PlaneSphere`,
//! `mjc_PlaneCapsule`, `mjc_PlaneCylinder`, `mjc_PlaneBox`; the ellipsoid uses
//! its analytic support point in place of `mjc_PlaneConvex`).
//!
//! The plane is always shape 1: every normal is the plane's `+z` axis.

use super::{
    ColliderPose, ContactPoint, ContactQuery, MIN_VAL, PrimitiveError, add, add_scaled, cross, dot,
    emit, normalize3, prepare, scale, sub,
};

/// Raw plane-sphere test writing at most one contact at `out[k]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn raw_plane_sphere(
    out: &mut [ContactPoint],
    k: usize,
    query: &ContactQuery,
    plane_pos: [f64; 3],
    normal: [f64; 3],
    center: [f64; 3],
    radius: f64,
    intrinsic_tangent: Option<[f64; 3]>,
) -> usize {
    let cdist = dot(sub(center, plane_pos), normal);
    if cdist > query.margin + radius {
        return 0;
    }
    let dist = cdist - radius;
    let pos = add_scaled(center, normal, -dist / 2.0 - radius);
    emit(out, k, pos, normal, dist, intrinsic_tangent, query);
    1
}

/// Plane (shape 1) against a sphere of `radius` centred at the sphere pose's
/// origin. At most 1 contact.
///
/// # Errors
/// Query admission and an output slice shorter than 1.
pub fn plane_sphere(
    out: &mut [ContactPoint],
    query: &ContactQuery,
    plane: &ColliderPose,
    sphere: &ColliderPose,
    radius: f64,
) -> Result<usize, PrimitiveError> {
    prepare(out, query, 1)?;
    Ok(raw_plane_sphere(
        out,
        0,
        query,
        plane.position,
        plane.axis(2),
        sphere.position,
        radius,
        None,
    ))
}

/// Plane against a capsule: one sphere test per segment end, each contact's
/// `tangent1` aligned with the capsule axis (unless the query hints
/// otherwise). At most 2 contacts.
///
/// # Errors
/// Query admission and an output slice shorter than 2.
pub fn plane_capsule(
    out: &mut [ContactPoint],
    query: &ContactQuery,
    plane: &ColliderPose,
    capsule: &ColliderPose,
    radius: f64,
    half_length: f64,
) -> Result<usize, PrimitiveError> {
    prepare(out, query, 2)?;
    let normal = plane.axis(2);
    let axis = capsule.axis(2);
    let segment = scale(axis, half_length);
    let n1 = raw_plane_sphere(
        out,
        0,
        query,
        plane.position,
        normal,
        add(capsule.position, segment),
        radius,
        Some(axis),
    );
    let n2 = raw_plane_sphere(
        out,
        n1,
        query,
        plane.position,
        normal,
        sub(capsule.position, segment),
        radius,
        Some(axis),
    );
    Ok(n1 + n2)
}

/// Plane against a cylinder. Up to 4 contacts: the rim point nearest the
/// plane, the opposite-cap rim point on the same side when within the
/// margin, and two more points of the near cap forming an equilateral
/// triangle with the first (`-v/2 ± (sqrt 3 / 2) r normalize(v x axis)`).
///
/// # Errors
/// Query admission and an output slice shorter than 4.
pub fn plane_cylinder(
    out: &mut [ContactPoint],
    query: &ContactQuery,
    plane: &ColliderPose,
    cylinder: &ColliderPose,
    radius: f64,
    half_length: f64,
) -> Result<usize, PrimitiveError> {
    prepare(out, query, 4)?;
    let margin = query.margin;
    let normal = plane.axis(2);
    let mut axis = cylinder.axis(2);
    let pos2 = cylinder.position;

    // Project; make sure the axis points toward the plane.
    let mut prjaxis = dot(normal, axis);
    if prjaxis > 0.0 {
        axis = scale(axis, -1.0);
        prjaxis = -prjaxis;
    }

    // Normal distance of the cylinder centre.
    let dist0 = dot(sub(pos2, plane.position), normal);

    // Remove the axial component of -normal by a double cross product.
    let tmp = cross(axis, normal);
    let mut vec = cross(axis, tmp);
    let eps_sqr = MIN_VAL * MIN_VAL;
    let len_sqr = dot(vec, vec);
    if len_sqr >= eps_sqr {
        vec = scale(vec, radius / len_sqr.sqrt());
    } else {
        // Disk parallel to the plane: the cylinder's x axis, scaled.
        vec = scale(cylinder.axis(0), radius);
    }

    let prjvec = dot(vec, normal);
    let axis_scaled = scale(axis, half_length);
    let prjaxis = prjaxis * half_length;

    let mut cnt = 0;
    let d1 = dist0 + prjaxis + prjvec;
    if d1 <= margin {
        let pos = add_scaled(add(add(pos2, vec), axis_scaled), normal, -d1 * 0.5);
        emit(out, cnt, pos, normal, d1, None, query);
        cnt += 1;
    } else {
        return Ok(0);
    }

    let d2 = dist0 - prjaxis + prjvec;
    if d2 <= margin {
        let pos = add_scaled(sub(add(pos2, vec), axis_scaled), normal, -d2 * 0.5);
        emit(out, cnt, pos, normal, d2, None, query);
        cnt += 1;
    }

    // Triangle points on the cap nearer the plane.
    let prjvec1 = -prjvec * 0.5;
    let d3 = dist0 + prjaxis + prjvec1;
    if d3 <= margin {
        let (side, _) = normalize3(cross(vec, axis_scaled));
        let side = scale(side, radius * 3.0_f64.sqrt() / 2.0);
        let base = add_scaled(add(pos2, axis_scaled), vec, -0.5);
        let pos_a = add_scaled(add(base, side), normal, -d3 * 0.5);
        emit(out, cnt, pos_a, normal, d3, None, query);
        cnt += 1;
        let pos_b = add_scaled(sub(base, side), normal, -d3 * 0.5);
        emit(out, cnt, pos_b, normal, d3, None, query);
        cnt += 1;
    }
    Ok(cnt)
}

/// Plane against a box: corners on the plane-facing half (`n . corner <= 0`)
/// within the margin, in corner order, at most 4.
///
/// # Errors
/// Query admission and an output slice shorter than 4.
pub fn plane_box(
    out: &mut [ContactPoint],
    query: &ContactQuery,
    plane: &ColliderPose,
    boxed: &ColliderPose,
    half_extents: [f64; 3],
) -> Result<usize, PrimitiveError> {
    prepare(out, query, 4)?;
    let norm = plane.axis(2);
    let dist = dot(sub(boxed.position, plane.position), norm);
    let mut cnt = 0;
    for i in 0..8 {
        let v = [
            if i & 1 != 0 {
                half_extents[0]
            } else {
                -half_extents[0]
            },
            if i & 2 != 0 {
                half_extents[1]
            } else {
                -half_extents[1]
            },
            if i & 4 != 0 {
                half_extents[2]
            } else {
                -half_extents[2]
            },
        ];
        let corner = boxed.transform_vector(v);
        let ldist = dot(norm, corner);
        if dist + ldist > query.margin || ldist > 0.0 {
            continue;
        }
        let d = dist + ldist;
        let pos = add_scaled(add(corner, boxed.position), norm, -d / 2.0);
        emit(out, cnt, pos, norm, d, None, query);
        cnt += 1;
        if cnt >= 4 {
            return Ok(4);
        }
    }
    Ok(cnt)
}

/// Plane against an ellipsoid: the ellipsoid's analytic support point in
/// the `-normal` direction (scale -> normalize -> scale) is the deepest
/// point. At most 1 contact.
///
/// # Errors
/// Query admission and an output slice shorter than 1.
pub fn plane_ellipsoid(
    out: &mut [ContactPoint],
    query: &ContactQuery,
    plane: &ColliderPose,
    ellipsoid: &ColliderPose,
    radii: [f64; 3],
) -> Result<usize, PrimitiveError> {
    prepare(out, query, 1)?;
    let normal = plane.axis(2);
    let local_dir = ellipsoid.inverse_transform_vector(scale(normal, -1.0));
    let s = [
        local_dir[0] * radii[0],
        local_dir[1] * radii[1],
        local_dir[2] * radii[2],
    ];
    let norm2 = dot(s, s);
    let local = if norm2 < MIN_VAL * MIN_VAL {
        [radii[0], 0.0, 0.0]
    } else {
        let inv = 1.0 / norm2.sqrt();
        [
            s[0] * inv * radii[0],
            s[1] * inv * radii[1],
            s[2] * inv * radii[2],
        ]
    };
    let deepest = ellipsoid.transform_point(local);
    let dist = dot(sub(deepest, plane.position), normal);
    if dist > query.margin {
        return Ok(0);
    }
    let pos = add_scaled(deepest, normal, -dist / 2.0);
    emit(out, 0, pos, normal, dist, None, query);
    Ok(1)
}
