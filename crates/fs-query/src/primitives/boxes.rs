//! Box kernels (MuJoCo `engine_collision_box.c`: `mjraw_SphereBox`,
//! `segmentBoxDepth` + `mjraw_CapsuleBox` with the 4.1.0 depth-shift fix
//! `026907613`, `mjc_clipHalfPlane` + `mjraw_BoxBox`).

use super::{
    ColliderPose, ContactPoint, ContactQuery, MIN_VAL, PrimitiveError, add_scaled, cross, dot,
    emit, normalize3, prepare, scale, sub,
};

/// Conservative rounding slack for unnormalized fast-reject tests
/// (`mjBOX_FASTEPS`).
const BOX_FASTEPS: f64 = 1e-10;
/// Slack on box-box separation tests, times the summed half sizes.
const BOXBOX_SEPEPS: f64 = 1e-13;
/// `sin^2` below which an edge-cross axis is rounding noise.
const BOXBOX_PAREPS: f64 = 1e-16;
/// Axis component below which an edge support corner is ambiguous.
const BOXBOX_SGNEPS: f64 = 1e-9;
/// Squared relative radius for clip-vertex deduplication.
const BOXBOX_DUPEPS: f64 = 1e-14;
/// Relative penalty on edge-axis separation on near-ties with a face axis.
const BOXBOX_EDGEBIAS: f64 = 1e-6;
/// Clip polygon capacity (`mjBOXBOX_MAXVERT`).
const BOXBOX_MAXVERT: usize = 12;
/// MuJoCo `mjMAXVAL`.
const MAX_VAL: f64 = 1e10;

/// Largest box-box manifold: a quad clipped by four half-planes keeps at
/// most 8 vertices, and every surviving vertex becomes a contact (no
/// culling to 4: that costs resting plate stacks 2-3 orders of magnitude).
pub const BOX_BOX_MAX_CONTACTS: usize = 8;

/// Sphere (centre `center`, `radius`) against a box, one contact at
/// `out[k]` at most. `margin` is explicit because the capsule-box depth
/// shift widens it.
#[allow(clippy::too_many_arguments)]
fn raw_sphere_box(
    out: &mut [ContactPoint],
    k: usize,
    query: &ContactQuery,
    margin: f64,
    center_world: [f64; 3],
    radius: f64,
    boxed: &ColliderPose,
    size: [f64; 3],
) -> usize {
    let center = boxed.inverse_transform_point(center_world);
    let clamped = [
        if size[0] > 0.0 {
            center[0].clamp(-size[0], size[0])
        } else {
            center[0]
        },
        if size[1] > 0.0 {
            center[1].clamp(-size[1], size[1])
        } else {
            center[1]
        },
        if size[2] > 0.0 {
            center[2].clamp(-size[2], size[2])
        } else {
            center[2]
        },
    ];

    // Reject before the square root when clearly outside the margin.
    let mut tmp = sub(clamped, center);
    let dist2 = dot(tmp, tmp);
    let bound = margin + radius;
    if bound >= 0.0 {
        let bound_hi = bound + BOX_FASTEPS * (radius + margin.abs());
        if dist2 > bound_hi * bound_hi {
            return 0;
        }
    }
    let mut dist = dist2.sqrt();
    if dist - radius > margin {
        return 0;
    }

    let local_pos;
    let normal;
    if dist <= MIN_VAL {
        // Centre inside the box: exit through the nearest face.
        let mut closest = (size[0] + size[1] + size[2]) * 2.0;
        let mut face = 0;
        for i in 0..6 {
            let sign = if i % 2 == 1 { 1.0 } else { -1.0 };
            let face_dist = (sign * size[i / 2] - center[i / 2]).abs();
            if closest > face_dist {
                closest = face_dist;
                face = i;
            }
        }
        let mut nearest = [0.0; 3];
        nearest[face / 2] = if face % 2 == 1 { -1.0 } else { 1.0 };
        local_pos = add_scaled(center, nearest, (radius - closest) / 2.0);
        normal = boxed.transform_vector(nearest);
        dist = -closest;
    } else {
        // Centre outside: contact midway between the surfaces.
        tmp = scale(tmp, 1.0 / dist);
        let deepest = add_scaled(center, tmp, radius);
        local_pos = [
            0.5 * clamped[0] + 0.5 * deepest[0],
            0.5 * clamped[1] + 0.5 * deepest[1],
            0.5 * clamped[2] + 0.5 * deepest[2],
        ];
        normal = boxed.transform_vector(tmp);
    }
    let pos = boxed.transform_point(local_pos);
    emit(out, k, pos, normal, dist - radius, None, query);
    1
}

/// Sphere against box: clamped closest point, a conservative fast reject
/// before any square root, and the nearest face when the centre is inside.
/// At most 1 contact.
///
/// # Errors
/// Query admission and an output slice shorter than 1.
pub fn sphere_box(
    out: &mut [ContactPoint],
    query: &ContactQuery,
    sphere: &ColliderPose,
    radius: f64,
    boxed: &ColliderPose,
    half_extents: [f64; 3],
) -> Result<usize, PrimitiveError> {
    prepare(out, query, 1)?;
    Ok(raw_sphere_box(
        out,
        0,
        query,
        query.margin,
        sphere.position,
        radius,
        boxed,
        half_extents,
    ))
}

/// Depth of the segment `p + t u`, `|t| <= half_length`, inside the box
/// `[-h, h]` (not positive when they do not intersect), and the exit
/// direction: the normal of the nearest face of the zonotope box ⊖ segment.
fn segment_box_depth(p: [f64; 3], u: [f64; 3], half_length: f64, h: [f64; 3]) -> (f64, [f64; 3]) {
    let mut depth = MAX_VAL;
    let mut n = [0.0; 3];
    for k in 0..6 {
        let mut e = [0.0; 3];
        e[k % 3] = 1.0;
        let mut c = e;
        if k >= 3 {
            let (unit, len) = normalize3(cross(e, u));
            if len < MIN_VAL {
                continue;
            }
            c = unit;
        }
        let cp = dot(c, p);
        let d = (h[0] * c[0]).abs()
            + (h[1] * c[1]).abs()
            + (h[2] * c[2]).abs()
            + half_length * dot(c, u).abs()
            - cp.abs();
        if d < depth {
            depth = d;
            n = scale(c, if cp < 0.0 { -1.0 } else { 1.0 });
        }
    }
    (depth, n)
}

/// Capsule-box kernel. Shape 1 is the capsule (centre `pos1`, world axis
/// `axis_world`), shape 2 the box. Writes at most 2 contacts from `out[0]`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn raw_capsule_box(
    out: &mut [ContactPoint],
    query: &ContactQuery,
    margin: f64,
    pos1: [f64; 3],
    axis_world: [f64; 3],
    radius: f64,
    halflength: f64,
    boxed: &ColliderPose,
    size2: [f64; 3],
    allow_shift: bool,
) -> usize {
    let pos2 = boxed.position;
    let mut secondpos = -4.0_f64;

    // Capsule centre and axis in the box frame.
    let pos = boxed.inverse_transform_point(pos1);
    let axis = boxed.inverse_transform_vector(axis_world);
    let halfaxis = scale(axis, halflength);

    // Fast SAT separation check and interior test along the 6 zonotope
    // face normals.
    let scale_m = 1.0
        + pos1[0].abs()
        + pos1[1].abs()
        + pos1[2].abs()
        + pos2[0].abs()
        + pos2[1].abs()
        + pos2[2].abs()
        + radius
        + halflength
        + size2[0]
        + size2[1]
        + size2[2]
        + margin.abs();
    let thresh = margin + radius + BOX_FASTEPS * scale_m;
    let thresh2 = if thresh > 0.0 { thresh * thresh } else { 0.0 };

    let d0 = size2[0].abs() + halflength * axis[0].abs() - pos[0].abs();
    let d1 = size2[1].abs() + halflength * axis[1].abs() - pos[1].abs();
    let d2 = size2[2].abs() + halflength * axis[2].abs() - pos[2].abs();
    if d0 < -thresh || d1 < -thresh || d2 < -thresh {
        return 0;
    }

    let mut inside = d0 > 0.0 && d1 > 0.0 && d2 > 0.0;
    for m in 0..3 {
        let m1 = (m + 1) % 3;
        let m2 = (m + 2) % 3;
        let cr1 = -axis[m2];
        let cr2 = axis[m1];
        let norm2 = cr1 * cr1 + cr2 * cr2;
        if norm2 < MIN_VAL * MIN_VAL {
            continue; // capsule parallel to box axis m
        }
        let cp = cr1 * pos[m1] + cr2 * pos[m2];
        let h_sum = (size2[m1] * cr1).abs() + (size2[m2] * cr2).abs();
        let du = h_sum - cp.abs();
        if du < 0.0 && (thresh <= 0.0 || du * du > thresh2 * norm2) {
            return 0;
        }
        if du < -BOX_FASTEPS * (h_sum + cp.abs()) {
            inside = false;
        }
    }

    // Centreline inside the box: shift out until touching, collide with a
    // widened margin, shift the contacts back (MuJoCo 4.1.0 `026907613`).
    if inside && allow_shift {
        let (depth, exit) = segment_box_depth(pos, axis, halflength, size2);
        if depth > 0.0 {
            let shift = depth + radius;
            let dif = boxed.transform_vector(exit);
            let shifted = add_scaled(pos1, dif, shift);
            let n = raw_capsule_box(
                out,
                query,
                margin + shift,
                shifted,
                axis_world,
                radius,
                halflength,
                boxed,
                size2,
                false,
            );
            for contact in out.iter_mut().take(n) {
                contact.distance -= shift;
                contact.position = add_scaled(contact.position, dif, -shift / 2.0);
            }
            return n;
        }
    }

    let mut axisdir = 0_i32;
    if halfaxis[0] > 0.0 {
        axisdir += 1;
    }
    if halfaxis[1] > 0.0 {
        axisdir += 2;
    }
    if halfaxis[2] > 0.0 {
        axisdir += 4;
    }

    let mut bestdist = margin + 2.0 * (radius + halflength + size2[0] + size2[1] + size2[2]);
    bestdist *= bestdist;
    let mut bestsegmentpos = 0.0_f64;
    let mut bestboxpos = 0.0_f64;
    let mut cltype = -4_i32;
    let mut clface = -1_i32;
    let mut clcorner = 0_i32;
    let mut cledge = 0_usize;

    // A box face closest to a capsule end?
    for i in [-1.0_f64, 1.0] {
        let mut tmp1 = add_scaled(pos, halfaxis, i);
        let tmp2 = tmp1;
        let mut c1 = 0;
        let mut c2 = -1_i32;
        for j in 0..3 {
            if tmp1[j] < -size2[j] {
                c1 += 1;
                c2 = j as i32;
                tmp1[j] = -size2[j];
            } else if tmp1[j] > size2[j] {
                c1 += 1;
                c2 = j as i32;
                tmp1[j] = size2[j];
            }
        }
        if c1 > 1 {
            continue;
        }
        let d = sub(tmp1, tmp2);
        let dist = dot(d, d);
        if dist < bestdist {
            bestdist = dist;
            bestsegmentpos = i;
            cltype = -2 + i as i32;
            clface = c2;
        }
    }

    // All 12 box edges: minimize |p_edge(x1) - p_cap(x2)|^2 on [-1, 1]^2.
    let mc = halflength * halflength;
    for j in 0..3 {
        let ma = size2[j] * size2[j];
        let mb = -size2[j] * halfaxis[j];
        let det = ma * mc - mb * mb;
        if det.abs() < MIN_VAL {
            continue; // capsule parallel to edge axis j
        }
        let idet = 1.0 / det;
        let ima = 1.0 / ma;
        let imc = 1.0 / mc;
        let dif_j = 0.0 - pos[j];
        let u = -size2[j] * dif_j;
        let mcu = mc * u;
        let mbu = mb * u;
        let x1_p = (u - mb) * ima;
        let x1_m = (u + mb) * ima;

        let a = if j == 0 { 1 } else { 0 };
        let b = if j == 2 { 1 } else { 2 };
        let sa = size2[a];
        let sb = size2[b];
        let i_vals = [0_i32, 1 << a, 1 << b, (1 << a) | (1 << b)];
        let da_vals = [-sa - pos[a], sa - pos[a], -sa - pos[a], sa - pos[a]];
        let db_vals = [-sb - pos[b], -sb - pos[b], sb - pos[b], sb - pos[b]];

        for k in 0..4 {
            let mut dif = [0.0; 3];
            dif[a] = da_vals[k];
            dif[b] = db_vals[k];
            dif[j] = dif_j;

            let v = dot(halfaxis, dif);
            let mut x1 = (mcu - mb * v) * idet;
            let mut x2 = (ma * v - mbu) * idet;

            let mut s1 = 1_i32;
            let mut s2 = 1_i32;
            if x1 > 1.0 {
                x1 = 1.0;
                s1 = 2;
                x2 = (v - mb) * imc;
            } else if x1 < -1.0 {
                x1 = -1.0;
                s1 = 0;
                x2 = (v + mb) * imc;
            }
            if x2 > 1.0 {
                x2 = 1.0;
                s2 = 2;
                x1 = x1_p;
                if x1 > 1.0 {
                    x1 = 1.0;
                    s1 = 2;
                } else if x1 < -1.0 {
                    x1 = -1.0;
                    s1 = 0;
                }
            } else if x2 < -1.0 {
                x2 = -1.0;
                s2 = 0;
                x1 = x1_m;
                if x1 > 1.0 {
                    x1 = 1.0;
                    s1 = 2;
                } else if x1 < -1.0 {
                    x1 = -1.0;
                    s1 = 0;
                }
            }

            dif = add_scaled(dif, halfaxis, -x2);
            dif[j] += size2[j] * x1;
            let dist = dot(dif, dif);
            if dist < bestdist - MIN_VAL {
                bestdist = dist;
                bestsegmentpos = x2;
                bestboxpos = x1;
                let c1 = s1 * 3 + s2;
                clcorner = i_vals[k] + (1 << j) * (c1 / 6);
                cledge = j;
                cltype = c1;
            }
        }
    }

    if cltype == -4 {
        return 0;
    }

    // Second contact along the capsule, by feature pair (see MuJoCo).
    'second: {
        if cltype >= 0 && cltype / 3 != 1 {
            // Closest to a box corner.
            let mut c1 = axisdir ^ clcorner;
            if c1 == 0 || c1 == 7 {
                break 'second; // pointing to or away from the corner
            }
            let (mul, de, dp);
            if c1 == 1 || c1 == 2 || c1 == 4 {
                mul = 1.0;
                de = 1.0 - bestsegmentpos;
                dp = 1.0 + bestsegmentpos;
            } else {
                mul = -1.0;
                c1 = 7 - c1;
                dp = 1.0 - bestsegmentpos;
                de = 1.0 + bestsegmentpos;
            }
            let (ax, ax1, ax2) = match c1 {
                1 => (0, 1, 2),
                2 => (1, 2, 0),
                _ => (2, 0, 1),
            };
            if axis[ax] * axis[ax] > 0.5 {
                // Second point along the box edge.
                secondpos = de;
                let e1 = 2.0 * size2[ax] / halfaxis[ax].abs();
                if e1 < secondpos {
                    secondpos = e1;
                }
                secondpos *= mul;
            } else {
                // Second point along a box face.
                secondpos = dp;
                let e1 = 2.0 * size2[ax1] / halfaxis[ax1].abs();
                if e1 < secondpos {
                    secondpos = e1;
                }
                let e1 = 2.0 * size2[ax2] / halfaxis[ax2].abs();
                if e1 < secondpos {
                    secondpos = e1;
                }
                secondpos *= -mul;
            }
        } else if cltype >= 0 {
            // On a box edge: T configuration (no second point) or X.
            let mut c1 = axisdir ^ clcorner;
            c1 &= 7 - (1 << cledge);
            if c1 != 1 && c1 != 2 && c1 != 4 {
                break 'second;
            }
            let ax = cledge;
            let (mut ax1, mut ax2) = match cledge {
                0 => (1, 2),
                1 => (2, 0),
                _ => (0, 1),
            };
            if axis[ax1].abs() > axis[ax2].abs() {
                ax1 = ax2;
            }
            ax2 = 3 - ax - ax1;
            let mul;
            if c1 & (1 << ax2) != 0 {
                mul = 1.0;
                secondpos = 1.0 - bestsegmentpos;
            } else {
                mul = -1.0;
                secondpos = 1.0 + bestsegmentpos;
            }
            let e1 = 2.0 * size2[ax2] / halfaxis[ax2].abs();
            if e1 < secondpos {
                secondpos = e1;
            }
            let e2 = if ((axisdir & (1 << ax)) != 0) == ((c1 & (1 << ax2)) != 0) {
                1.0 - bestboxpos
            } else {
                1.0 + bestboxpos
            };
            let e1 = size2[ax] * e2 / halfaxis[ax].abs();
            if e1 < secondpos {
                secondpos = e1;
            }
            secondpos *= mul;
        } else {
            // A capsule end closest to a box face.
            if clface == -1 {
                break 'second; // closest point inside the box
            }
            let mul = if cltype == -3 { 1.0 } else { -1.0 };
            secondpos = 2.0;
            let tmp1 = add_scaled(pos, halfaxis, -mul);
            for i in 0..3 {
                if i as i32 != clface {
                    let e1 = (size2[i] - tmp1[i]) / halfaxis[i] * mul;
                    if e1 > 0.0 && e1 < secondpos {
                        secondpos = e1;
                    }
                    let e1 = (-size2[i] - tmp1[i]) / halfaxis[i] * mul;
                    if e1 > 0.0 && e1 < secondpos {
                        secondpos = e1;
                    }
                }
            }
            secondpos *= mul;
        }
    }

    // Sphere at the first contact point of the segment.
    let first = boxed.transform_point(add_scaled(pos, halfaxis, bestsegmentpos));
    let mut n = raw_sphere_box(out, 0, query, margin, first, radius, boxed, size2);
    if secondpos > -3.0 {
        let second = boxed.transform_point(add_scaled(pos, halfaxis, secondpos + bestsegmentpos));
        n += raw_sphere_box(out, n, query, margin, second, radius, boxed, size2);
    }
    n
}

/// Capsule (shape 1) against box (shape 2): closest feature pair (box faces
/// against the capsule ends, all 12 box edges against the segment), a
/// second contact along the capsule when it lies along a face or edge, and
/// the single depth-shift recursion when the centreline pierces the box.
/// At most 2 contacts.
///
/// # Errors
/// Query admission and an output slice shorter than 2.
pub fn capsule_box(
    out: &mut [ContactPoint],
    query: &ContactQuery,
    capsule: &ColliderPose,
    radius: f64,
    half_length: f64,
    boxed: &ColliderPose,
    half_extents: [f64; 3],
) -> Result<usize, PrimitiveError> {
    prepare(out, query, 2)?;
    Ok(raw_capsule_box(
        out,
        query,
        query.margin,
        capsule.position,
        capsule.axis(2),
        radius,
        half_length,
        boxed,
        half_extents,
        true,
    ))
}

type ClipPoly = [[f64; 3]; BOXBOX_MAXVERT];

/// Incident-face corner signs in cyclic winding.
const CORNER_SIGN: [[f64; 2]; 4] = [[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]];

/// Sutherland-Hodgman clip of `polys[cur]` (`nin` vertices) against
/// `sign * v[coord] <= limit`. When every vertex is inside nothing is
/// copied; otherwise the result goes to the spare buffer. Returns the
/// buffer now holding the polygon and its vertex count.
fn clip_half_plane(
    polys: &mut [ClipPoly; 2],
    cur: usize,
    nin: usize,
    coord: usize,
    sign: f64,
    limit: f64,
) -> (usize, usize) {
    let mut d = [0.0; BOXBOX_MAXVERT];
    let mut all_inside = true;
    for k in 0..nin {
        d[k] = sign * polys[cur][k][coord] - limit;
        all_inside &= d[k] <= 0.0;
    }
    if all_inside {
        return (cur, nin);
    }
    let spare = 1 - cur;
    let mut nout = 0;
    for k in 0..nin {
        let p = polys[cur][k];
        let k1 = if k + 1 == nin { 0 } else { k + 1 };
        let (dp, dq) = (d[k], d[k1]);
        if dp <= 0.0 && nout < BOXBOX_MAXVERT {
            polys[spare][nout] = p;
            nout += 1;
        }
        if ((dp < 0.0 && dq > 0.0) || (dp > 0.0 && dq < 0.0)) && nout < BOXBOX_MAXVERT {
            let q = polys[cur][k1];
            let t = dp / (dp - dq);
            polys[spare][nout] = [
                p[0] + t * (q[0] - p[0]),
                p[1] + t * (q[1] - p[1]),
                p[2] + t * (q[2] - p[2]),
            ];
            nout += 1;
        }
    }
    (spare, nout)
}

/// Box (shape 1) against box (shape 2).
///
/// Stage 1 is a 15-axis separating-axis test (3 + 3 face normals, 9 edge
/// crosses; an edge cross with `sin^2 < 1e-16` is skipped as rounding
/// noise; an edge axis must beat the best face by a `1e-6` relative bias;
/// after the search a winning edge within ~8 degrees of the best face
/// (`|dot| > 0.99`) yields to the face unless better by 5% of the face
/// depth — the ODE face preference). Stage 2 is either one edge-edge
/// contact (ambiguous support signs, `|axis component| < 1e-9`, are
/// enumerated both ways) or the reference-face manifold: the incident face
/// is Sutherland-Hodgman clipped against the four side planes of the
/// reference face and EVERY surviving vertex within the margin becomes a
/// contact (up to [`BOX_BOX_MAX_CONTACTS`]; only near-duplicates within
/// `1e-14 (sx^2 + sy^2)` are dropped).
///
/// # Errors
/// Query admission and an output slice shorter than
/// [`BOX_BOX_MAX_CONTACTS`].
#[allow(clippy::too_many_lines)]
pub fn box_box(
    out: &mut [ContactPoint],
    query: &ContactQuery,
    box1: &ColliderPose,
    size1: [f64; 3],
    box2: &ColliderPose,
    size2: [f64; 3],
) -> Result<usize, PrimitiveError> {
    prepare(out, query, BOX_BOX_MAX_CONTACTS)?;
    let margin = query.margin;
    let pos1 = box1.position;
    let pos2 = box2.position;

    let pos21 = box1.inverse_transform_vector(sub(pos2, pos1));
    let pos12 = box2.inverse_transform_vector(sub(pos1, pos2));
    // rot[3 r + c] = component r (box1 frame) of box2 axis c.
    let mut rot = [0.0; 9];
    for r in 0..3 {
        let a1 = box1.axis(r);
        for c in 0..3 {
            rot[3 * r + c] = dot(a1, box2.axis(c));
        }
    }
    let rotabs = rot.map(f64::abs);

    // ---------------- stage 1: separating-axis test
    let septol =
        margin + BOXBOX_SEPEPS * (size1[0] + size1[1] + size1[2] + size2[0] + size2[1] + size2[2]);
    let mut sep_best = -MAX_VAL;
    let mut code: i32 = -1;

    for i in 0..3 {
        let radius2 =
            rotabs[3 * i] * size2[0] + rotabs[3 * i + 1] * size2[1] + rotabs[3 * i + 2] * size2[2];
        let sep = pos21[i].abs() - size1[i] - radius2;
        if sep > septol {
            return Ok(0);
        }
        if sep > sep_best {
            sep_best = sep;
            code = i as i32;
        }
    }
    for j in 0..3 {
        let radius1 = rotabs[j] * size1[0] + rotabs[3 + j] * size1[1] + rotabs[6 + j] * size1[2];
        let sep = pos12[j].abs() - size2[j] - radius1;
        if sep > septol {
            return Ok(0);
        }
        if sep > sep_best {
            sep_best = sep;
            code = 3 + j as i32;
        }
    }
    let sep_face = sep_best;
    let code_face = code;

    for i in 0..3 {
        for j in 0..3 {
            let i1 = (i + 1) % 3;
            let i2 = (i + 2) % 3;
            let mut ax1 = -rot[3 * i2 + j];
            let mut ax2 = rot[3 * i1 + j];
            let norm2 = ax1 * ax1 + ax2 * ax2;
            if norm2 < BOXBOX_PAREPS {
                continue;
            }
            let inv = 1.0 / norm2.sqrt();
            ax1 *= inv;
            ax2 *= inv;
            let radius1 = size1[i1] * ax1.abs() + size1[i2] * ax2.abs();
            let j1 = (j + 1) % 3;
            let j2 = (j + 2) % 3;
            let a2_1 = ax1 * rot[3 * i1 + j1] + ax2 * rot[3 * i2 + j1];
            let a2_2 = ax1 * rot[3 * i1 + j2] + ax2 * rot[3 * i2 + j2];
            let radius2 = size2[j1] * a2_1.abs() + size2[j2] * a2_2.abs();
            let sep = (ax1 * pos21[i1] + ax2 * pos21[i2]).abs() - radius1 - radius2;
            if sep > septol {
                return Ok(0);
            }
            if sep - BOXBOX_EDGEBIAS * sep.abs() > sep_best && sep > sep_face {
                sep_best = sep;
                code = 6 + 3 * i as i32 + j as i32;
            }
        }
    }
    if code < 0 {
        return Ok(0);
    }

    // Post-search ODE face preference.
    if code >= 6 {
        let i = ((code - 6) / 3) as usize;
        let j = ((code - 6) % 3) as usize;
        let i1 = (i + 1) % 3;
        let i2 = (i + 2) % 3;
        let mut axis = [0.0; 3];
        axis[i1] = -rot[3 * i2 + j];
        axis[i2] = rot[3 * i1 + j];
        let (axis, _) = normalize3(axis);
        let face_dot = if code_face < 3 {
            axis[code_face as usize].abs()
        } else {
            let f = (code_face - 3) as usize;
            (axis[0] * rot[f] + axis[1] * rot[3 + f] + axis[2] * rot[6 + f]).abs()
        };
        if face_dot > 0.99 && sep_best < sep_face + 0.05 * sep_face.abs() + MIN_VAL {
            code = code_face;
        }
    }

    // ---------------- stage 2a: edge-edge contact
    if code >= 6 {
        let i = ((code - 6) / 3) as usize;
        let j = ((code - 6) % 3) as usize;
        let i1 = (i + 1) % 3;
        let i2 = (i + 2) % 3;
        let j1 = (j + 1) % 3;
        let j2 = (j + 2) % 3;

        let mut axis = [0.0; 3];
        axis[i1] = -rot[3 * i2 + j];
        axis[i2] = rot[3 * i1 + j];
        let (mut axis, _) = normalize3(axis);
        if dot(axis, pos21) < 0.0 {
            axis = scale(axis, -1.0);
        }

        let a2 = [
            axis[0] * rot[0] + axis[1] * rot[3] + axis[2] * rot[6],
            axis[0] * rot[1] + axis[1] * rot[4] + axis[2] * rot[7],
            axis[0] * rot[2] + axis[1] * rot[5] + axis[2] * rot[8],
        ];
        let amb1 = if axis[i1].abs() < BOXBOX_SGNEPS {
            Some(i1)
        } else if axis[i2].abs() < BOXBOX_SGNEPS {
            Some(i2)
        } else {
            None
        };
        let amb2 = if a2[j1].abs() < BOXBOX_SGNEPS {
            Some(j1)
        } else if a2[j2].abs() < BOXBOX_SGNEPS {
            Some(j2)
        } else {
            None
        };

        let d2 = [rot[j], rot[3 + j], rot[6 + j]];
        let b = d2[i];
        let denom = 1.0 - b * b;

        let mut w1 = [0.0; 3];
        let mut w2 = [0.0; 3];
        let mut best_d2 = MAX_VAL;
        for v1 in 0..(if amb1.is_some() { 2 } else { 1 }) {
            for v2 in 0..(if amb2.is_some() { 2 } else { 1 }) {
                let mut c1 = [0.0; 3];
                c1[i1] = if axis[i1] >= 0.0 {
                    size1[i1]
                } else {
                    -size1[i1]
                };
                c1[i2] = if axis[i2] >= 0.0 {
                    size1[i2]
                } else {
                    -size1[i2]
                };
                if let Some(k) = amb1
                    && v1 == 1
                {
                    c1[k] = -c1[k];
                }
                let mut cc = [0.0; 3];
                cc[j1] = if a2[j1] >= 0.0 { -size2[j1] } else { size2[j1] };
                cc[j2] = if a2[j2] >= 0.0 { -size2[j2] } else { size2[j2] };
                if let Some(k) = amb2
                    && v2 == 1
                {
                    cc[k] = -cc[k];
                }
                let c2 = [
                    rot[0] * cc[0] + rot[1] * cc[1] + rot[2] * cc[2] + pos21[0],
                    rot[3] * cc[0] + rot[4] * cc[1] + rot[5] * cc[2] + pos21[1],
                    rot[6] * cc[0] + rot[7] * cc[1] + rot[8] * cc[2] + pos21[2],
                ];

                let e = sub(c2, c1);
                let d1e = e[i];
                let d2e = dot(d2, e);
                let mut s = if denom < MIN_VAL {
                    0.0
                } else {
                    (d1e - b * d2e) / denom
                };
                s = s.clamp(-size1[i], size1[i]);
                let t = (b * s - d2e).clamp(-size2[j], size2[j]);
                s = (d1e + b * t).clamp(-size1[i], size1[i]);

                let mut p1 = c1;
                p1[i] += s;
                let p2 = add_scaled(c2, d2, t);
                let gap = sub(p2, p1);
                let gap2 = dot(gap, gap);
                if gap2 < best_d2 {
                    best_d2 = gap2;
                    w1 = p1;
                    w2 = p2;
                }
            }
        }

        let dist = dot(sub(w2, w1), axis);
        if dist > septol {
            return Ok(0);
        }
        let mid = [
            0.5 * (w1[0] + w2[0]),
            0.5 * (w1[1] + w2[1]),
            0.5 * (w1[2] + w2[2]),
        ];
        let pos = box1.transform_point(mid);
        let normal = box1.transform_vector(axis);
        emit(out, 0, pos, normal, dist, None, query);
        return Ok(1);
    }

    // ---------------- stage 2b: face contact
    let ref1 = code < 3;
    let a = if ref1 {
        code as usize
    } else {
        (code - 3) as usize
    };
    let (sizeref, sizeinc) = if ref1 { (size1, size2) } else { (size2, size1) };
    let refpose = if ref1 { box1 } else { box2 };
    let posoi = if ref1 { pos21 } else { pos12 };

    // rinc[3 r + c] = component r of incident axis c, in the reference frame.
    let rinc = if ref1 {
        rot
    } else {
        [
            rot[0], rot[3], rot[6], rot[1], rot[4], rot[7], rot[2], rot[5], rot[8],
        ]
    };

    let sgn = if posoi[a] >= 0.0 { 1.0 } else { -1.0 };

    let mut binc = 0;
    for k in 1..3 {
        if rinc[3 * a + k].abs() > rinc[3 * a + binc].abs() {
            binc = k;
        }
    }
    let tinc = if sgn * rinc[3 * a + binc] > 0.0 {
        -1.0
    } else {
        1.0
    };

    let ax = (a + 1) % 3;
    let ay = (a + 2) % 3;
    let bu = (binc + 1) % 3;
    let bv = (binc + 2) % 3;

    let mut cx = [0.0; 3];
    let mut du = [0.0; 3];
    let mut dv = [0.0; 3];
    for r in 0..3 {
        let c = match r {
            0 => ax,
            1 => ay,
            _ => a,
        };
        cx[r] = posoi[c] + tinc * sizeinc[binc] * rinc[3 * c + binc];
        du[r] = sizeinc[bu] * rinc[3 * c + bu];
        dv[r] = sizeinc[bv] * rinc[3 * c + bv];
    }
    cx[2] = sgn * cx[2] - sizeref[a];
    du[2] *= sgn;
    dv[2] *= sgn;

    let mut polys: [ClipPoly; 2] = [[[0.0; 3]; BOXBOX_MAXVERT]; 2];
    for (k, [su, sv]) in CORNER_SIGN.iter().enumerate() {
        polys[0][k] = [
            cx[0] + su * du[0] + sv * dv[0],
            cx[1] + su * du[1] + sv * dv[1],
            cx[2] + su * du[2] + sv * dv[2],
        ];
    }

    let (mut cur, mut nvert) = (0, 4);
    (cur, nvert) = clip_half_plane(&mut polys, cur, nvert, 0, 1.0, sizeref[ax]);
    (cur, nvert) = clip_half_plane(&mut polys, cur, nvert, 0, -1.0, sizeref[ax]);
    (cur, nvert) = clip_half_plane(&mut polys, cur, nvert, 1, 1.0, sizeref[ay]);
    (cur, nvert) = clip_half_plane(&mut polys, cur, nvert, 1, -1.0, sizeref[ay]);

    // Accept vertices within the margin band; drop only near-duplicates.
    let mut accepted = [[0.0; 3]; BOXBOX_MAXVERT];
    let mut naccept = 0;
    let dupe2 = BOXBOX_DUPEPS * (sizeref[ax] * sizeref[ax] + sizeref[ay] * sizeref[ay]);
    let capacity = out.len().min(BOXBOX_MAXVERT);
    for k in 0..nvert {
        let v = polys[cur][k];
        if v[2] > margin {
            continue;
        }
        let dupe = accepted[..naccept].iter().any(|q| {
            let dx = q[0] - v[0];
            let dy = q[1] - v[1];
            dx * dx + dy * dy < dupe2
        });
        if !dupe && naccept < capacity {
            accepted[naccept] = v;
            naccept += 1;
        }
    }
    if naccept == 0 {
        return Ok(0);
    }

    // World normal from shape 1 toward shape 2.
    let nsign = if ref1 { sgn } else { -sgn };
    let normal = scale(refpose.axis(a), nsign);
    for (k, v) in accepted.iter().take(naccept).enumerate() {
        let mut posc = [0.0; 3];
        posc[ax] = v[0];
        posc[ay] = v[1];
        posc[a] = sgn * (sizeref[a] + 0.5 * v[2]);
        let pos = refpose.transform_point(posc);
        emit(out, k, pos, normal, v[2], None, query);
    }
    Ok(naccept)
}
