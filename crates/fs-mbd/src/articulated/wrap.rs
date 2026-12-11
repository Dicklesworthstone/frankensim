//! Analytical tendon wrapping over spheres, cylinders, parallel-axis
//! multi-idler chains, and multi-turn hinged spools
//! (bead `frankensim-mujoco-robotics-k6d9k.35`).
//!
//! Directly adopts MuJoCo 4.0–4.1's wrapping geometry
//! (`engine_util_misc.c:35-890`, `engine_core_smooth.c:807-1086`):
//!
//! - **Homotopic `sidesite` circle wrap (`a65050166`):** never uses the legacy
//!   half-plane rule; computes signed polyline winding
//!   `winding(end0, side) + winding(side, end1)` around the circle center so
//!   wraps `> 180°` and `> 270°` stay continuous with zero length jump across
//!   chord separation.
//! - **Inside wrap (`||side_local|| < r`):** iterative Newton solver tightened
//!   to `1e-13` residual tolerance so finite-difference Jacobians agree to
//!   `<= 1e-10`.
//! - **Cylinder axial unrolling:** linear distribution of `dz` over cumulative
//!   planar arc/tangent length (`sqrt(wlen^2 + dz^2)`).
//! - **Closed-form parallel-axis multi-idler chains (`fa79308f9`):** two-chain
//!   funnel over homotopic local orientations with shortest-path DAG DP
//!   fallback, supporting smooth lift-off and touchdown, plus compile-time
//!   non-parallel axis refusal.
//! - **Multi-turn hinged cylinder spools (`a40c5690f`):** tracks arbitrary
//!   multi-turn winding via `initial_turns_rad + (q - q0)` with **zero extra
//!   state**.
//!
//! ## Determinism & Safety
//! - Strictly safe Rust (`#![forbid(unsafe_code)]`).
//! - Zero `.mul_add` / FMA; cross-ISA deterministic transcendentals via
//!   `fs_math::det`.
//! - Zero `HashMap` / `HashSet` / `RefCell`; zero warm heap allocations when
//!   reusing [`WrapChainScratch`].

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use core::f64::consts::{FRAC_PI_2, PI, TAU};
use core::fmt;

use fs_math::det;

/// Row-major 3×3 matrix.
pub type Mat3x3 = [[f64; 3]; 3];

/// Numerical floor matching MuJoCo `mjMINVAL`.
const MIN_VAL: f64 = 1.0e-15;

/// Sentinel for unreachable DP edges.
const MAX_VAL: f64 = 1.0e300;

/// Orthonormality tolerance for `SO(3)` rotation matrices.
pub const WRAP_ORTHONORMAL_TOL: f64 = 1.0e-6;

/// Tolerance on `1 - |axis_k . axis_0|` for parallel-axis idler chains and spool hinges.
pub const PARALLEL_AXIS_TOL: f64 = 1.0e-5;

/// Tightened Newton tolerance for `wrap_inside_2d` (guarantees smooth FD Jacobians).
const INSIDE_NEWTON_TOL: f64 = 1.0e-13;

/// Maximum Newton iterations for `wrap_inside_2d`.
const INSIDE_MAX_ITERS: usize = 40;

/// Typed refusal returned by wrapping geometry helpers.
#[derive(Debug, Clone, PartialEq)]
pub enum WrapError {
    /// A coordinate, radius, or angle was `NaN` or infinite.
    NonFinite {
        /// Descriptive parameter label.
        field: &'static str,
    },
    /// A geometric parameter violated its valid domain (e.g. non-positive radius).
    InvalidParameter {
        /// Concise failure explanation.
        what: &'static str,
    },
    /// A rotation matrix failed `SO(3)` validation (`R^T R = I`, `det = +1`).
    NotOrthonormal {
        /// Descriptive field label.
        field: &'static str,
        /// Worst observed error.
        max_error: f64,
    },
    /// A cylinder in a multi-idler chain had an axis not parallel to the reference cylinder.
    NonParallelIdlerChain {
        /// Zero-based idler index in the chain.
        index: usize,
        /// Observed `|axis_k . axis_0|` (`< 1 - PARALLEL_AXIS_TOL`).
        alignment: f64,
    },
}

impl fmt::Display for WrapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite { field } => write!(f, "tendon wrap: non-finite `{field}`"),
            Self::InvalidParameter { what } => write!(f, "tendon wrap: {what}"),
            Self::NotOrthonormal { field, max_error } => {
                write!(
                    f,
                    "tendon wrap: `{field}` not in SO(3) (err {max_error:.3e})"
                )
            }
            Self::NonParallelIdlerChain { index, alignment } => write!(
                f,
                "tendon wrap: idler {index} axis is not parallel to chain reference (|dot| = {alignment:.6})"
            ),
        }
    }
}

impl std::error::Error for WrapError {}

/// Single-geom analytical wrapping surface kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WrapGeomKind {
    /// Sphere centered at the geom origin of radius `r`.
    Sphere,
    /// Infinite circular cylinder along the geom's local `z` axis of radius `r`.
    Cylinder,
}

/// Output of single-geom [`wrap_sphere_or_cylinder`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WrapResult {
    /// `true` when the tendon contacts/wraps the geom (`false` = straight chord `x0 -> x1`).
    pub wrapped: bool,
    /// Geodesic arc length on the surface `[m]` (3D helical length on cylinders; `0.0` if unwrapped or inside-wrap).
    pub arc_length: f64,
    /// Entry tangent point on the surface in world coordinates `[m]`.
    pub point0_world: [f64; 3],
    /// Exit tangent point on the surface in world coordinates `[m]`.
    pub point1_world: [f64; 3],
    /// `true` when `||side_local|| < radius` routed through the inside-wrap solver.
    pub used_inside_wrap: bool,
}

/// Signed angle swept from 2D vector `p` to 2D vector `q` around the origin, in `(-pi, pi]`.
#[inline]
#[must_use]
pub fn winding_angle_2d(p: [f64; 2], q: [f64; 2]) -> f64 {
    det::atan2(p[0] * q[1] - p[1] * q[0], p[0] * q[0] + p[1] * q[1])
}

#[inline]
fn sweep_2d(c: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    winding_angle_2d([a[0] - c[0], a[1] - c[1]], [b[0] - c[0], b[1] - c[1]])
}

#[inline]
fn dist_2d(a: [f64; 2], b: [f64; 2]) -> f64 {
    det::hypot(b[0] - a[0], b[1] - a[1])
}

#[inline]
fn seg_dist2_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1]];
    let ap = [p[0] - a[0], p[1] - a[1]];
    let dd = ab[0] * ab[0] + ab[1] * ab[1];
    let t = if dd > 0.0_f64 {
        ((ap[0] * ab[0] + ap[1] * ab[1]) / dd).clamp(0.0_f64, 1.0_f64)
    } else {
        0.0_f64
    };
    let ex = ap[0] - t * ab[0];
    let ey = ap[1] - t * ab[1];
    ex * ex + ey * ey
}

fn is_intersect_2d(p1: [f64; 2], p2: [f64; 2], p3: [f64; 2], p4: [f64; 2]) -> bool {
    let u = [p2[0] - p1[0], p2[1] - p1[1]];
    let v = [p4[0] - p3[0], p4[1] - p3[1]];
    let det_uv = v[1] * u[0] - v[0] * u[1];
    if det_uv.abs() < MIN_VAL {
        return false;
    }
    let s = if det_uv > 0.0_f64 { 1.0_f64 } else { -1.0_f64 };
    let w = [p1[0] - p3[0], p1[1] - p3[1]];
    let d = [p2[0] - p4[0], p2[1] - p4[1]];
    let a0 = (v[0] * w[1] - v[1] * w[0]) * s;
    let a1 = (v[0] * d[1] - v[1] * d[0]) * s;
    let b0 = (u[0] * w[1] - u[1] * w[0]) * s;
    let b1 = (u[0] * d[1] - u[1] * d[0]) * s;
    a0 >= 0.0_f64 && a1 < 0.0_f64 && b0 >= 0.0_f64 && b1 < 0.0_f64
}

fn length_circle_2d(p0: [f64; 2], p1: [f64; 2], ccw: bool, radius: f64) -> f64 {
    let cross = p0[1] * p1[0] - p0[0] * p1[1];
    let dot = p0[0] * p1[0] + p0[1] * p1[1];
    let mut angle = det::atan2(cross.abs(), dot);
    if angle > 1.0e-6_f64 && ((cross > 0.0_f64 && ccw) || (cross < 0.0_f64 && !ccw)) {
        angle = TAU - angle;
    }
    radius * angle
}

/// Bound `atan2(y, x)` to `[oct * pi/4, (oct + 1) * pi/4]` with `oct in [-4, 3]`
/// using only comparisons (zero transcendentals). Returns `None` at the negative
/// x-axis branch cut (`y == 0 && x <= 0`) or on `NaN`, instructing the caller to
/// fall back to [`det::atan2`].
///
/// Direct safe-Rust port of MuJoCo `241af7b` `winding_octant` (`engine_util_misc.c:94-119`).
#[inline]
fn winding_octant_2d(y: f64, x: f64) -> Option<i32> {
    if y > 0.0_f64 {
        if x >= 0.0_f64 {
            Some(if y <= x { 0 } else { 1 })
        } else if x < 0.0_f64 {
            Some(if y >= -x { 2 } else { 3 })
        } else {
            None
        }
    } else if y < 0.0_f64 {
        if x >= 0.0_f64 {
            Some(if -y <= x { -1 } else { -2 })
        } else if x < 0.0_f64 {
            Some(if -y >= -x { -3 } else { -4 })
        } else {
            None
        }
    } else if y == 0.0_f64 && x > 0.0_f64 {
        Some(0)
    } else {
        None
    }
}

/// Homotopic `sidesite` winding decision with octant fast path (MuJoCo `241af7b`
/// `wrap_side_winding`, `engine_util_misc.c:122-153`).
///
/// Returns `Some(wside)` where `wside = winding(end0, side) + winding(side, end1)`
/// when the homotopic path wraps the circle, or `None` when the chord is clear
/// and homotopically straight (`|w1 + w2 - w3| < pi`).
///
/// For clear straight chords whose octant bound proves `|w1 + w2 - w3| <= 3*pi/4 < pi`,
/// returns `None` with **zero** `det::atan2` evaluations.
#[inline]
fn wrap_side_winding_2d(
    end0: [f64; 2],
    end1: [f64; 2],
    side: [f64; 2],
    clear: bool,
) -> Option<f64> {
    let y1 = end0[0] * side[1] - end0[1] * side[0];
    let x1 = end0[0] * side[0] + end0[1] * side[1];
    let y2 = side[0] * end1[1] - side[1] * end1[0];
    let x2 = side[0] * end1[0] + side[1] * end1[1];

    if clear {
        let y3 = end0[0] * end1[1] - end0[1] * end1[0];
        let x3 = end0[0] * end1[0] + end0[1] * end1[1];
        let octs = match (
            winding_octant_2d(y1, x1),
            winding_octant_2d(y2, x2),
            winding_octant_2d(y3, x3),
        ) {
            (Some(o1), Some(o2), Some(o3)) => Some(o1 + o2 - o3),
            _ => None,
        };
        if let Some(diff) = octs {
            if (-2..=1).contains(&diff) {
                return None;
            }
        }
        let wside = det::atan2(y1, x1) + det::atan2(y2, x2);
        let definitely_wraps = octs.is_some_and(|diff| !(-6..=5).contains(&diff));
        if !definitely_wraps && (wside - det::atan2(y3, x3)).abs() < PI {
            return None;
        }
        return Some(wside);
    }

    Some(det::atan2(y1, x1) + det::atan2(y2, x2))
}

/// 2D circle wrap around the origin of radius `radius` using MuJoCo 4.0.0's
/// homotopic `sidesite` winding rule (`a65050166`) with `241af7b`'s octant-based
/// `atan2`-free fast path for clear non-wrapping chords.
///
/// Supports arbitrary wraps up to `< 2*pi` (`> 180°`, `> 270°`) with zero
/// discontinuity when the straight chord separates from the circle.
/// Returns `Some((pnt0, pnt1, arc_length))` when wrapped, or `None` when the
/// shortest homotopic path is the straight segment `end0 -> end1`.
#[must_use]
pub fn wrap_circle_2d(
    end0: [f64; 2],
    end1: [f64; 2],
    side: Option<[f64; 2]>,
    radius: f64,
) -> Option<([f64; 2], [f64; 2], f64)> {
    let sqlen0 = end0[0] * end0[0] + end0[1] * end0[1];
    let sqlen1 = end1[0] * end1[0] + end1[1] * end1[1];
    let sqrad = radius * radius;
    if sqlen0 < sqrad || sqlen1 < sqrad || radius < MIN_VAL {
        return None;
    }
    let dif = [end1[0] - end0[0], end1[1] - end0[1]];
    let dd = dif[0] * dif[0] + dif[1] * dif[1];
    if dd < MIN_VAL {
        return None;
    }

    let a = (-(dif[0] * end0[0] + dif[1] * end0[1]) / dd).clamp(0.0_f64, 1.0_f64);
    let near = [a * dif[0] + end0[0], a * dif[1] + end0[1]];
    let clear = near[0] * near[0] + near[1] * near[1] > sqrad;

    let (ccw, wside) = if let Some(s) = side {
        let ws = wrap_side_winding_2d(end0, end1, s, clear)?;
        (ws > 0.0_f64, ws)
    } else {
        if clear {
            return None;
        }
        (false, 0.0_f64)
    };

    let sqrt0 = det::sqrt((sqlen0 - sqrad).max(0.0_f64));
    let sqrt1 = det::sqrt((sqlen1 - sqrad).max(0.0_f64));

    let mut sol = [[[0.0_f64; 2]; 2]; 2];
    let mut good = [0.0_f64; 2];
    for (i, &sgn) in [1.0_f64, -1.0_f64].iter().enumerate() {
        sol[i][0][0] = (end0[0] * sqrad + sgn * radius * end0[1] * sqrt0) / sqlen0;
        sol[i][0][1] = (end0[1] * sqrad - sgn * radius * end0[0] * sqrt0) / sqlen0;
        sol[i][1][0] = (end1[0] * sqrad - sgn * radius * end1[1] * sqrt1) / sqlen1;
        sol[i][1][1] = (end1[1] * sqrad + sgn * radius * end1[0] * sqrt1) / sqlen1;
        let dx = sol[i][0][0] - sol[i][1][0];
        let dy = sol[i][0][1] - sol[i][1][1];
        good[i] = -(dx * dx + dy * dy);
        if is_intersect_2d(end0, sol[i][0], end1, sol[i][1]) {
            good[i] = -1.0e4_f64;
        }
    }

    let chosen = if side.is_some() {
        usize::from(ccw)
    } else if good[0] > good[1] {
        0
    } else {
        1
    };
    let p0 = sol[chosen][0];
    let p1 = sol[chosen][1];
    if is_intersect_2d(end0, p0, end1, p1) {
        return None;
    }

    let arc_len = if side.is_some() {
        let arc = wside - winding_angle_2d(end0, p0) - winding_angle_2d(p1, end1);
        radius * arc.abs()
    } else {
        length_circle_2d(p0, p1, chosen == 1, radius)
    };
    Some((p0, p1, arc_len))
}

/// 2D inside-wrap reflection point (`||side_local|| < radius`, matching MuJoCo
/// `wrap_inside` tightened to `1e-13` Newton residual).
///
/// Returns `Some(pnt)` (a single contact point with zero arc length where the
/// tendon reflects off the outside of the circle because the interior sidesite
/// forces contact) or `None` when either endpoint lies inside the circle or the
/// straight chord already intersects the circle.
#[must_use]
pub fn wrap_inside_2d(end0: [f64; 2], end1: [f64; 2], radius: f64) -> Option<[f64; 2]> {
    let len0 = det::hypot(end0[0], end0[1]);
    let len1 = det::hypot(end1[0], end1[1]);
    let dif = [end1[0] - end0[0], end1[1] - end0[1]];
    let dd = dif[0] * dif[0] + dif[1] * dif[1];
    if len0 <= radius || len1 <= radius || radius < MIN_VAL || len0 < MIN_VAL || len1 < MIN_VAL {
        return None;
    }
    if dd > MIN_VAL {
        let a = -(dif[0] * end0[0] + dif[1] * end0[1]) / dd;
        if a > 0.0_f64 && a < 1.0_f64 {
            let tx = end0[0] + a * dif[0];
            let ty = end0[1] + a * dif[1];
            if det::hypot(tx, ty) <= radius {
                return None;
            }
        }
    }

    // Fallback midpoint projection onto the circle.
    let avg = [0.5_f64 * (end0[0] + end1[0]), 0.5_f64 * (end0[1] + end1[1])];
    let avg_n = det::hypot(avg[0], avg[1]);
    let fallback = if avg_n > MIN_VAL {
        [radius * avg[0] / avg_n, radius * avg[1] / avg_n]
    } else {
        [radius, 0.0_f64]
    };

    let ca = radius / len0;
    let cb = radius / len1;
    let cos_g = ((len0 * len0 + len1 * len1) - dd) / (2.0_f64 * len0 * len1);
    if cos_g < -1.0_f64 + MIN_VAL {
        return None;
    }
    if cos_g > 1.0_f64 - MIN_VAL {
        return Some(fallback);
    }
    let g_ang = det::acos(cos_g.clamp(-1.0_f64, 1.0_f64));

    let mut phi = FRAC_PI_2;
    let mut z = det::sin(phi);
    let mut f = (det::asin((ca * z).clamp(-1.0_f64, 1.0_f64))
        + det::asin((cb * z).clamp(-1.0_f64, 1.0_f64)))
        - 2.0_f64 * phi
        + g_ang;
    if f > 0.0_f64 {
        return Some(fallback);
    }

    let mut converged = f.abs() <= INSIDE_NEWTON_TOL;
    for _ in 0..INSIDE_MAX_ITERS {
        if converged {
            break;
        }
        let da = ca / det::sqrt((1.0_f64 - (z * z) * (ca * ca)).max(MIN_VAL));
        let db = cb / det::sqrt((1.0_f64 - (z * z) * (cb * cb)).max(MIN_VAL));
        let df = det::cos(phi) * (da + db) - 2.0_f64;
        if df > -MIN_VAL {
            return Some(fallback);
        }
        let phi1 = phi - f / df;
        if phi1 > phi + 1.0e-11_f64 || phi1 < 0.0_f64 {
            return Some(fallback);
        }
        let step = (phi - phi1).abs();
        phi = phi1;
        z = det::sin(phi);
        f = (det::asin((ca * z).clamp(-1.0_f64, 1.0_f64))
            + det::asin((cb * z).clamp(-1.0_f64, 1.0_f64)))
            - 2.0_f64 * phi
            + g_ang;
        if f > 1.0e-11_f64 {
            return Some(fallback);
        }
        if f.abs() <= INSIDE_NEWTON_TOL || step <= 1.0e-15_f64 {
            converged = true;
        }
    }
    if !converged {
        return Some(fallback);
    }

    let (vec_raw, ang) = if end0[0] * end1[1] - end0[1] * end1[0] > 0.0_f64 {
        (end0, phi - det::asin((ca * z).clamp(-1.0_f64, 1.0_f64)))
    } else {
        (end1, phi - det::asin((cb * z).clamp(-1.0_f64, 1.0_f64)))
    };
    let vn = det::hypot(vec_raw[0], vec_raw[1]);
    let v = [vec_raw[0] / vn, vec_raw[1] / vn];
    let c = det::cos(ang);
    let s = det::sin(ang);
    Some([
        radius * (c * v[0] - s * v[1]),
        radius * (s * v[0] + c * v[1]),
    ])
}

/// Analytical 3D sphere or cylinder wrap with homotopic `sidesite` rule,
/// iterative `wrap_inside` when `||side_local|| < radius`, and helical axial
/// `z`-unrolling for cylinders (matching MuJoCo `mju_wrap`).
pub fn wrap_sphere_or_cylinder(
    kind: WrapGeomKind,
    x0_world: [f64; 3],
    x1_world: [f64; 3],
    geom_pos: [f64; 3],
    geom_rot: &Mat3x3,
    radius: f64,
    side_world: Option<[f64; 3]>,
) -> Result<WrapResult, WrapError> {
    check_vec3_finite(x0_world, "x0_world")?;
    check_vec3_finite(x1_world, "x1_world")?;
    check_vec3_finite(geom_pos, "geom_pos")?;
    validate_so3(geom_rot, "geom_rot")?;
    if !radius.is_finite() {
        return Err(WrapError::NonFinite { field: "radius" });
    }
    if radius <= 0.0_f64 {
        return Err(WrapError::InvalidParameter {
            what: "wrap geom radius must be > 0",
        });
    }
    if let Some(sw) = side_world {
        check_vec3_finite(sw, "side_world")?;
    }

    let no_wrap = WrapResult {
        wrapped: false,
        arc_length: 0.0_f64,
        point0_world: x0_world,
        point1_world: x1_world,
        used_inside_wrap: false,
    };

    let p0 = mat3_t_mul_vec(geom_rot, sub3(x0_world, geom_pos));
    let p1 = mat3_t_mul_vec(geom_rot, sub3(x1_world, geom_pos));
    if norm3(p0) < MIN_VAL || norm3(p1) < MIN_VAL {
        return Ok(no_wrap);
    }

    let (axis0, axis1) = match kind {
        WrapGeomKind::Sphere => {
            let a0 = normalize3(p0);
            let mut nrm = cross3(p0, p1);
            let nlen = norm3(nrm);
            if nlen < MIN_VAL {
                let mut i = 0usize;
                if a0[1].abs() > a0[0].abs() && a0[1].abs() > a0[2].abs() {
                    i = 1;
                }
                if a0[2].abs() > a0[0].abs() && a0[2].abs() > a0[1].abs() {
                    i = 2;
                }
                let mut seed = [1.0_f64, 1.0_f64, 1.0_f64];
                seed[i] = 0.0_f64;
                nrm = normalize3(cross3(a0, seed));
            } else {
                nrm = scale3(nrm, 1.0_f64 / nlen);
            }
            let a1 = normalize3(cross3(nrm, a0));
            (a0, a1)
        }
        WrapGeomKind::Cylinder => ([1.0_f64, 0.0_f64, 0.0_f64], [0.0_f64, 1.0_f64, 0.0_f64]),
    };

    let d0 = [dot3(p0, axis0), dot3(p0, axis1)];
    let d1 = [dot3(p1, axis0), dot3(p1, axis1)];

    let mut sd_2d = None;
    let mut use_inside = false;
    if let Some(sw) = side_world {
        let side_local = mat3_t_mul_vec(geom_rot, sub3(sw, geom_pos));
        if norm3(side_local) < radius {
            use_inside = true;
        } else {
            let sx = dot3(side_local, axis0);
            let sy = dot3(side_local, axis1);
            let sn = det::hypot(sx, sy);
            if sn > MIN_VAL {
                sd_2d = Some([radius * sx / sn, radius * sy / sn]);
            }
        }
    }

    let (pnt0, pnt1, mut wlen) = if use_inside {
        let Some(p) = wrap_inside_2d(d0, d1, radius) else {
            return Ok(no_wrap);
        };
        (p, p, 0.0_f64)
    } else {
        let Some(hit) = wrap_circle_2d(d0, d1, sd_2d, radius) else {
            return Ok(no_wrap);
        };
        hit
    };

    let mut res0 = add3(scale3(axis0, pnt0[0]), scale3(axis1, pnt0[1]));
    let mut res1 = add3(scale3(axis0, pnt1[0]), scale3(axis1, pnt1[1]));

    if kind == WrapGeomKind::Cylinder {
        let l0 = det::hypot(p0[0] - res0[0], p0[1] - res0[1]);
        let l1 = det::hypot(p1[0] - res1[0], p1[1] - res1[1]);
        let total_planar = (l0 + wlen) + l1;
        if total_planar > MIN_VAL {
            let dz = p1[2] - p0[2];
            res0[2] = p0[2] + dz * (l0 / total_planar);
            res1[2] = p0[2] + dz * ((l0 + wlen) / total_planar);
            let h = (res1[2] - res0[2]).abs();
            wlen = det::hypot(wlen, h);
        } else {
            res0[2] = p0[2];
            res1[2] = p1[2];
            wlen = (p1[2] - p0[2]).abs();
        }
    }

    let point0_world = add3(geom_pos, mat3_mul_vec(geom_rot, res0));
    let point1_world = add3(geom_pos, mat3_mul_vec(geom_rot, res1));
    Ok(WrapResult {
        wrapped: true,
        arc_length: wlen,
        point0_world,
        point1_world,
        used_inside_wrap: use_inside,
    })
}

// ---------------------------------------------------------------------------
// Parallel-axis multi-idler chain & multi-turn hinged spool (`fa79308f9`/`a40c5690f`)
// ---------------------------------------------------------------------------

/// One parallel-axis cylinder idler posed in world coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IdlerCylinderWorld {
    /// Center of the cylinder in world coordinates `[m]`.
    pub pos: [f64; 3],
    /// Row-major `SO(3)` orientation whose local `z` column (`rot[*][2]`) is the cylinder axis.
    pub rot: Mat3x3,
    /// Strictly positive cylinder radius `[m]`.
    pub radius: f64,
    /// World-frame sidesite position defining the homotopy class around this cylinder `[m]`.
    pub side_world: [f64; 3],
    /// Owning articulated link index (`None` for world-fixed idler).
    pub link: Option<usize>,
}

/// Hinged cylinder spool posed in world coordinates (tracks arbitrary multi-turn
/// winding from joint coordinate `hinge_q - hinge_q0` with zero extra state).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpoolCylinderWorld {
    /// Center of the spool drum in world coordinates `[m]`.
    pub pos: [f64; 3],
    /// Row-major `SO(3)` orientation whose local `z` column is the cylinder axis.
    pub rot: Mat3x3,
    /// Strictly positive drum radius `[m]`.
    pub radius: f64,
    /// Initial winding angle at `q = hinge_q0` `[rad]` (e.g. `5.0 * TAU` for 5 turns).
    pub initial_turns_rad: f64,
    /// Current revolute hinge position `q` `[rad]`.
    pub hinge_q: f64,
    /// Reference revolute hinge position `q0` `[rad]`.
    pub hinge_q0: f64,
    /// Unit hinge axis expressed in world coordinates (parallel/antiparallel to drum `z`).
    pub hinge_axis_world: [f64; 3],
    /// Owning articulated link index of the spool drum.
    pub link: usize,
}

/// Validate that every cylinder `z` axis in `idler_rots` is parallel (or antiparallel)
/// to `ref_axis` within [`PARALLEL_AXIS_TOL`].
pub fn validate_parallel_axes(
    ref_axis: [f64; 3],
    idler_axes: &[[f64; 3]],
) -> Result<(), WrapError> {
    let ref_u = normalize3(ref_axis);
    for (idx, &ax) in idler_axes.iter().enumerate() {
        let u = normalize3(ax);
        let alignment = dot3(ref_u, u).abs();
        if 1.0_f64 - alignment > PARALLEL_AXIS_TOL {
            return Err(WrapError::NonParallelIdlerChain {
                index: idx,
                alignment,
            });
        }
    }
    Ok(())
}

/// Predicted signed winding angle `[rad]` of a hinged spool drum
/// (`mj_spoolWind`, `engine_core_smooth.c:807-822`).
#[inline]
#[must_use]
pub fn spool_predicted_wind(spool: &SpoolCylinderWorld) -> f64 {
    let z_axis = [spool.rot[0][2], spool.rot[1][2], spool.rot[2][2]];
    let sgn = if dot3(spool.hinge_axis_world, z_axis) < 0.0_f64 {
        -1.0_f64
    } else {
        1.0_f64
    };
    -sgn * (spool.initial_turns_rad + (spool.hinge_q - spool.hinge_q0))
}

/// Branch of the angle from `anchor` to `ref_pt` around the cylinder axis
/// nearest to `predicted_wind` (`mj_spoolChainWind`, `engine_core_smooth.c:834-838`).
#[inline]
#[must_use]
pub fn spool_chain_wind(predicted_wind: f64, anchor: [f64; 2], ref_pt: [f64; 2]) -> f64 {
    let angle = winding_angle_2d(anchor, ref_pt);
    angle + TAU * ((predicted_wind - angle) / TAU).round()
}

/// Signed helical arc angle on the spool drum from `entry` to `exit`
/// (`mj_spoolChainArc`, `engine_core_smooth.c:844-847`).
#[inline]
#[must_use]
pub fn spool_chain_arc(
    wind: f64,
    anchor: [f64; 2],
    entry: [f64; 2],
    exit: [f64; 2],
    ref_pt: [f64; 2],
) -> f64 {
    (wind - winding_angle_2d(anchor, entry)) - winding_angle_2d(exit, ref_pt)
}

/// One emitted 3D straight segment from a multi-idler / spool chain used for
/// LCA-truncated tendon Jacobian accumulation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChainStraightSegment {
    /// Start point in world coordinates `[m]`.
    pub p0_world: [f64; 3],
    /// End point in world coordinates `[m]`.
    pub p1_world: [f64; 3],
    /// Unit tangent direction from `p0` to `p1` (valid even for zero-length pinched tangents).
    pub dir_world: [f64; 3],
    /// Euclidean segment length `[m]`.
    pub length: f64,
    /// Owning link of `p0` (`None` = world).
    pub link0: Option<usize>,
    /// Owning link of `p1` (`None` = world).
    pub link1: Option<usize>,
}

/// Reusable caller-owned workspace eliminating heap allocations inside
/// [`wrap_chain_3d`] after first sizing.
#[derive(Debug, Clone, Default)]
pub struct WrapChainScratch {
    center: Vec<[f64; 2]>,
    radius: Vec<f64>,
    side: Vec<[f64; 2]>,
    pnt: Vec<([f64; 2], [f64; 2])>,
    angle: Vec<f64>,
    active: Vec<bool>,
    dir: Vec<[f64; 2]>,
    poly: Vec<[f64; 2]>,
    pre: Vec<f64>,
    keep: Vec<bool>,
    orient: Vec<i8>,
    elem: Vec<usize>,
    ori: Vec<i8>,
    left: Vec<usize>,
    right: Vec<usize>,
    // DP scratch
    nelem: Vec<usize>,
    nori: Vec<i8>,
    valid: Vec<bool>,
    arg: Vec<i32>,
    tan: Vec<([f64; 2], [f64; 2])>,
    best: Vec<f64>,
    // 3D emitted wrap points & segments
    wpnt: Vec<[f64; 3]>,
    wlink: Vec<Option<usize>>,
    segments: Vec<ChainStraightSegment>,
}

impl WrapChainScratch {
    /// Construct empty scratch storage.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-size internal vectors for chains with up to `max_idlers` cylinders.
    #[must_use]
    pub fn with_capacity(max_idlers: usize) -> Self {
        let mut s = Self::default();
        s.reserve_for(max_idlers);
        s
    }

    /// Ensure sufficient capacity for `m` idler cylinders without reallocating later.
    pub fn reserve_for(&mut self, m: usize) {
        let nn = 2 * m + 2;
        let nn2 = nn * nn;
        reserve_exact_min(&mut self.center, m);
        reserve_exact_min(&mut self.radius, m);
        reserve_exact_min(&mut self.side, m);
        reserve_exact_min(&mut self.pnt, m);
        reserve_exact_min(&mut self.angle, m);
        reserve_exact_min(&mut self.active, m);
        reserve_exact_min(&mut self.dir, m + 1);
        reserve_exact_min(&mut self.poly, m + 2);
        reserve_exact_min(&mut self.pre, m * (m + 2));
        reserve_exact_min(&mut self.keep, m);
        reserve_exact_min(&mut self.orient, m);
        reserve_exact_min(&mut self.elem, m + 2);
        reserve_exact_min(&mut self.ori, m + 2);
        reserve_exact_min(&mut self.left, m + 2);
        reserve_exact_min(&mut self.right, m + 2);
        reserve_exact_min(&mut self.nelem, nn);
        reserve_exact_min(&mut self.nori, nn);
        reserve_exact_min(&mut self.valid, nn2);
        reserve_exact_min(&mut self.arg, nn2);
        reserve_exact_min(&mut self.tan, nn2);
        reserve_exact_min(&mut self.best, nn2);
        reserve_exact_min(&mut self.wpnt, nn + 4);
        reserve_exact_min(&mut self.wlink, nn + 4);
        reserve_exact_min(&mut self.segments, m + 3);
    }

    /// Straight 3D tangent segments from the latest [`wrap_chain_3d`] call.
    #[inline]
    #[must_use]
    pub fn segments(&self) -> &[ChainStraightSegment] {
        &self.segments
    }

    /// Active contact flag per idler from the latest [`wrap_chain_3d`] call.
    #[inline]
    #[must_use]
    pub fn active_idlers(&self) -> &[bool] {
        &self.active
    }

    /// Signed arc angles `[rad]` per idler from the latest [`wrap_chain_3d`] call.
    #[inline]
    #[must_use]
    pub fn idler_angles(&self) -> &[f64] {
        &self.angle
    }

    /// Allocation fingerprint `(total_capacity, pointer_checksum)` across all internal buffers
    /// for `#![forbid(unsafe_code)]` zero-warm-allocation regression tests.
    #[must_use]
    pub fn allocation_fingerprint(&self) -> (usize, usize) {
        let cap = self.center.capacity()
            + self.radius.capacity()
            + self.side.capacity()
            + self.pnt.capacity()
            + self.angle.capacity()
            + self.active.capacity()
            + self.dir.capacity()
            + self.poly.capacity()
            + self.pre.capacity()
            + self.keep.capacity()
            + self.orient.capacity()
            + self.elem.capacity()
            + self.ori.capacity()
            + self.left.capacity()
            + self.right.capacity()
            + self.nelem.capacity()
            + self.nori.capacity()
            + self.valid.capacity()
            + self.arg.capacity()
            + self.tan.capacity()
            + self.best.capacity()
            + self.wpnt.capacity()
            + self.wlink.capacity()
            + self.segments.capacity();
        let ptr_mix = (self.center.as_ptr() as usize)
            ^ (self.pre.as_ptr() as usize).rotate_left(7)
            ^ (self.best.as_ptr() as usize).rotate_left(13)
            ^ (self.tan.as_ptr() as usize).rotate_left(19)
            ^ (self.wpnt.as_ptr() as usize).rotate_left(23)
            ^ (self.segments.as_ptr() as usize).rotate_left(29);
        (cap, ptr_mix)
    }
}

fn reserve_exact_min<T>(v: &mut Vec<T>, min_cap: usize) {
    if v.capacity() < min_cap {
        v.reserve(min_cap - v.len());
    }
}

/// Summary receipt returned by [`wrap_chain_3d`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WrapChainSummary {
    /// Total 3D chain length including helical arcs and straight tangent segments `[m]`.
    pub total_length: f64,
    /// `true` when the optional spool drum is actively wound (false if paid out or absent).
    pub spool_wound: bool,
    /// Signed helical arc angle on the spool drum `[rad]` (`0.0` if paid out or absent).
    pub spool_arc_rad: f64,
    /// Number of idlers currently in contact (`active[k] == true`).
    pub active_idler_count: usize,
    /// Number of emitted straight segments stored in `scratch.segments()`.
    pub segment_count: usize,
}

/// Solve a 3D parallel-axis multi-idler cylinder chain, optionally preceded by
/// a multi-turn hinged cylinder spool (`engine_core_smooth.c:885-1086`).
///
/// Straight segments are written into `scratch.segments()` with zero warm heap
/// allocations.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn wrap_chain_3d(
    site0_world: [f64; 3],
    link0: Option<usize>,
    site1_world: [f64; 3],
    link1: Option<usize>,
    spool: Option<&SpoolCylinderWorld>,
    idlers: &[IdlerCylinderWorld],
    scratch: &mut WrapChainScratch,
) -> Result<WrapChainSummary, WrapError> {
    check_vec3_finite(site0_world, "site0_world")?;
    check_vec3_finite(site1_world, "site1_world")?;
    if spool.is_none() && idlers.is_empty() {
        return Err(WrapError::InvalidParameter {
            what: "wrap_chain_3d requires a spool or at least one idler cylinder",
        });
    }

    let (frame_pos, frame_rot) = if let Some(sp) = spool {
        check_vec3_finite(sp.pos, "spool.pos")?;
        validate_so3(&sp.rot, "spool.rot")?;
        check_vec3_finite(sp.hinge_axis_world, "spool.hinge_axis_world")?;
        if !sp.radius.is_finite() || sp.radius <= 0.0_f64 {
            return Err(WrapError::InvalidParameter {
                what: "spool radius must be finite and > 0",
            });
        }
        if !(sp.initial_turns_rad.is_finite() && sp.hinge_q.is_finite() && sp.hinge_q0.is_finite())
        {
            return Err(WrapError::NonFinite {
                field: "spool.winding",
            });
        }
        (sp.pos, sp.rot)
    } else {
        let g0 = &idlers[0];
        check_vec3_finite(g0.pos, "idler.pos")?;
        validate_so3(&g0.rot, "idler.rot")?;
        (g0.pos, g0.rot)
    };

    let ref_z = [frame_rot[0][2], frame_rot[1][2], frame_rot[2][2]];
    let n = idlers.len();
    scratch.reserve_for(n);
    scratch.center.clear();
    scratch.radius.clear();
    scratch.side.clear();
    for (k, idl) in idlers.iter().enumerate() {
        check_vec3_finite(idl.pos, "idler.pos")?;
        check_vec3_finite(idl.side_world, "idler.side_world")?;
        validate_so3(&idl.rot, "idler.rot")?;
        if !idl.radius.is_finite() || idl.radius <= 0.0_f64 {
            return Err(WrapError::InvalidParameter {
                what: "idler radius must be finite and > 0",
            });
        }
        let zk = [idl.rot[0][2], idl.rot[1][2], idl.rot[2][2]];
        let align = dot3(ref_z, zk).abs();
        if 1.0_f64 - align > PARALLEL_AXIS_TOL {
            return Err(WrapError::NonParallelIdlerChain {
                index: k,
                alignment: align,
            });
        }
        let loc_c = mat3_t_mul_vec(&frame_rot, sub3(idl.pos, frame_pos));
        let loc_s = mat3_t_mul_vec(&frame_rot, sub3(idl.side_world, frame_pos));
        scratch.center.push([loc_c[0], loc_c[1]]);
        scratch.radius.push(idl.radius);
        scratch.side.push([loc_s[0], loc_s[1]]);
    }

    let p0 = mat3_t_mul_vec(&frame_rot, sub3(site0_world, frame_pos));
    let p1 = mat3_t_mul_vec(&frame_rot, sub3(site1_world, frame_pos));
    let end = ([p0[0], p0[1]], [p1[0], p1[1]]);

    let mut wound = false;
    let mut dentry = [0.0_f64; 2];
    let mut dexit = [0.0_f64; 2];
    let mut darc = 0.0_f64;
    let mut len0 = 0.0_f64;
    let mut len2 = 0.0_f64;

    if let Some(sp) = spool {
        let r0 = sp.radius;
        let sqrad = r0 * r0;
        let sqlen0 = p0[0] * p0[0] + p0[1] * p0[1];
        let sqlen1 = p1[0] * p1[0] + p1[1] * p1[1];
        if sqlen0 >= MIN_VAL && r0 >= MIN_VAL && (n > 0 || sqlen1 >= sqrad) {
            let ref_pt = if n > 0 { scratch.center[0] } else { end.1 };
            let wind = spool_chain_wind(spool_predicted_wind(sp), end.0, ref_pt);
            let o0: i8 = if wind > 0.0_f64 { 1 } else { -1 };
            let origin = [0.0_f64, 0.0_f64];
            let lenc = solve_planar_chain(
                (origin, end.1),
                r0,
                o0,
                Some(&mut dexit),
                Some(origin),
                scratch,
            );
            let mut valid = sqlen1 >= sqrad;
            if !valid {
                for &act in &scratch.active {
                    if act {
                        valid = true;
                        break;
                    }
                }
            }
            if valid {
                if sqlen0 > sqrad {
                    let s0 = det::sqrt(sqlen0 - sqrad);
                    let inv = 1.0_f64 / sqlen0;
                    let o0f = f64::from(o0);
                    dentry = [
                        (p0[0] * sqrad - o0f * r0 * p0[1] * s0) * inv,
                        (p0[1] * sqrad + o0f * r0 * p0[0] * s0) * inv,
                    ];
                } else {
                    let sc = r0 / det::sqrt(sqlen0);
                    dentry = [p0[0] * sc, p0[1] * sc];
                }
                darc = spool_chain_arc(wind, end.0, dentry, dexit, ref_pt);
                wound = f64::from(o0) * darc > 0.0_f64;
                let l0 = dist_2d(end.0, dentry);
                len0 = l0 + r0 * darc.abs();
                len2 = len0 + lenc;
            }
        }
    }

    if !wound {
        let poly0 = spool.map(|_| [0.0_f64, 0.0_f64]);
        len2 = solve_planar_chain(end, 0.0_f64, 0, None, poly0, scratch);
        darc = 0.0_f64;
    }

    // Linear axial z-unrolling along cumulative planar length.
    let slope = if len2 > MIN_VAL {
        (p1[2] - p0[2]) / len2
    } else {
        0.0_f64
    };
    let helix_scale = det::sqrt(1.0_f64 + slope * slope);

    scratch.wpnt.clear();
    scratch.wlink.clear();
    scratch.segments.clear();
    scratch.wpnt.push(site0_world);
    scratch.wlink.push(link0);

    let mut total_len = 0.0_f64;
    let mut cum = 0.0_f64;
    let mut prev = end.0;

    if wound && let Some(sp) = spool {
        let arc_s = sp.radius * darc.abs();
        let steps = [len0 - arc_s, arc_s];
        let pts = [dentry, dexit];
        for e in 0..2 {
            cum += steps[e];
            let loc = [pts[e][0], pts[e][1], p0[2] + slope * cum];
            scratch
                .wpnt
                .push(add3(frame_pos, mat3_mul_vec(&frame_rot, loc)));
            scratch.wlink.push(Some(sp.link));
        }
        prev = dexit;
        total_len += arc_s * helix_scale;
    }

    let mut active_count = 0usize;
    for k in 0..n {
        if !scratch.active[k] {
            continue;
        }
        active_count += 1;
        let (pin, pout) = scratch.pnt[k];
        let arc = scratch.radius[k] * scratch.angle[k].abs();
        let steps = [dist_2d(prev, pin), arc];
        let pts = [pin, pout];
        for e in 0..2 {
            cum += steps[e];
            let loc = [pts[e][0], pts[e][1], p0[2] + slope * cum];
            scratch
                .wpnt
                .push(add3(frame_pos, mat3_mul_vec(&frame_rot, loc)));
            scratch.wlink.push(idlers[k].link);
        }
        prev = pout;
        total_len += arc * helix_scale;
    }

    scratch.wpnt.push(site1_world);
    scratch.wlink.push(link1);

    let npnt = scratch.wpnt.len();
    let mut k = 0usize;
    while k + 1 < npnt {
        let a = scratch.wpnt[k];
        let b = scratch.wpnt[k + 1];
        let diff = sub3(b, a);
        let seglen = norm3(diff);
        total_len += seglen;
        let dir_world = if seglen >= MIN_VAL {
            scale3(diff, 1.0_f64 / seglen)
        } else {
            let dir_idx = if wound {
                (k / 2).checked_sub(1)
            } else {
                Some(k / 2)
            };
            if let Some(di) = dir_idx
                && di < scratch.dir.len()
            {
                let d2 = scratch.dir[di];
                let u = normalize3([d2[0], d2[1], slope]);
                mat3_mul_vec(&frame_rot, u)
            } else {
                [0.0_f64; 3]
            }
        };
        scratch.segments.push(ChainStraightSegment {
            p0_world: a,
            p1_world: b,
            dir_world,
            length: seglen,
            link0: scratch.wlink[k],
            link1: scratch.wlink[k + 1],
        });
        k += 2;
    }

    Ok(WrapChainSummary {
        total_length: total_len,
        spool_wound: wound,
        spool_arc_rad: darc,
        active_idler_count: active_count,
        segment_count: scratch.segments.len(),
    })
}

// ---------------------------------------------------------------------------
// Planar circle chain solver (two-chain funnel + DAG shortest-path DP)
// ---------------------------------------------------------------------------

#[inline]
fn chain_center(end: ([f64; 2], [f64; 2]), centers: &[[f64; 2]], i: usize) -> [f64; 2] {
    if i == 0 {
        end.0
    } else if i > centers.len() {
        end.1
    } else {
        centers[i - 1]
    }
}

#[inline]
fn chain_radius(r0: f64, radii: &[f64], i: usize) -> f64 {
    if i == 0 {
        r0
    } else if i > radii.len() {
        0.0_f64
    } else {
        radii[i - 1]
    }
}

#[inline]
fn chain_orient(o0: i8, orient: &[i8], i: usize) -> i8 {
    if i == 0 {
        o0
    } else if i > orient.len() {
        0
    } else {
        orient[i - 1]
    }
}

#[inline]
fn chain_winding(pre: &[f64], m: usize, k: usize, i: usize, j: usize) -> f64 {
    let base = (k - 1) * (m + 2);
    pre[base + j] - pre[base + i]
}

#[allow(clippy::too_many_arguments)]
fn chain_tangent(
    end: ([f64; 2], [f64; 2]),
    centers: &[[f64; 2]],
    radii: &[f64],
    r0: f64,
    i: usize,
    oi: i8,
    j: usize,
    oj: i8,
) -> ([f64; 2], [f64; 2], [f64; 2]) {
    let ci = chain_center(end, centers, i);
    let cj = chain_center(end, centers, j);
    let ri = chain_radius(r0, radii, i);
    let rj = chain_radius(r0, radii, j);
    let dif = [cj[0] - ci[0], cj[1] - ci[1]];
    let dist = det::hypot(dif[0], dif[1]);
    let oif = f64::from(oi);
    let ojf = f64::from(oj);
    let rho = oif * ri - ojf * rj;
    let x = if dist > MIN_VAL {
        rho / dist
    } else if rho < 0.0_f64 {
        -2.0_f64
    } else {
        2.0_f64
    };
    let phi = det::atan2(dif[1], dif[0]) + det::asin(x.clamp(-1.0_f64, 1.0_f64));
    let u = [det::cos(phi), det::sin(phi)];

    let mut ti = [ci[0] + oif * ri * u[1], ci[1] - oif * ri * u[0]];
    let mut tj = [cj[0] + ojf * rj * u[1], cj[1] - ojf * rj * u[0]];
    if x.abs() >= 1.0_f64 && i16::from(oi) * i16::from(oj) < 0 && ri > 0.0_f64 && rj > 0.0_f64 {
        let rsum = ri + rj;
        let p = [
            (rj * ci[0] + ri * cj[0]) / rsum,
            (rj * ci[1] + ri * cj[1]) / rsum,
        ];
        ti = p;
        tj = p;
    }
    (ti, tj, u)
}

#[allow(clippy::too_many_arguments)]
fn chain_check(
    centers: &[[f64; 2]],
    radii: &[f64],
    poly: &[[f64; 2]],
    pre: &[f64],
    k: usize,
    i: usize,
    ti: [f64; 2],
    j: usize,
    tj: [f64; 2],
) -> bool {
    let ck = centers[k - 1];
    let rk = radii[k - 1];
    if seg_dist2_2d(ck, ti, tj) < rk * rk {
        return false;
    }
    let w = (sweep_2d(ck, poly[i], ti) + sweep_2d(ck, ti, tj)) + sweep_2d(ck, tj, poly[j]);
    (w - chain_winding(pre, centers.len(), k, i, j)).abs() < PI
}

#[allow(clippy::too_many_arguments)]
fn chain_valid(
    centers: &[[f64; 2]],
    radii: &[f64],
    poly: &[[f64; 2]],
    pre: &[f64],
    keep: &[bool],
    i: usize,
    ti: [f64; 2],
    j: usize,
    tj: [f64; 2],
    check_all: bool,
) -> bool {
    let m = centers.len();
    for k in 1..=m {
        if !keep[k - 1] || k == i || k == j || (!check_all && (k < i || k > j)) {
            continue;
        }
        if !chain_check(centers, radii, poly, pre, k, i, ti, j, tj) {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn chain_angle(
    centers: &[[f64; 2]],
    poly: &[[f64; 2]],
    pre: &[f64],
    h: usize,
    th: [f64; 2],
    tin: [f64; 2],
    a: usize,
    tout: [f64; 2],
    tb: [f64; 2],
    b: usize,
) -> f64 {
    let ca = centers[a - 1];
    let rest = (sweep_2d(ca, poly[h], th) + sweep_2d(ca, th, tin))
        + (sweep_2d(ca, tout, tb) + sweep_2d(ca, tb, poly[b]));
    chain_winding(pre, centers.len(), a, h, b) - rest
}

#[allow(clippy::too_many_lines)]
fn solve_planar_chain(
    end: ([f64; 2], [f64; 2]),
    r0: f64,
    o0_raw: i8,
    mut start_out: Option<&mut [f64; 2]>,
    poly0: Option<[f64; 2]>,
    s: &mut WrapChainScratch,
) -> f64 {
    let m = s.center.len();
    let o0 = if r0 > 0.0_f64 { o0_raw } else { 0 };

    s.poly.clear();
    s.poly.resize(m + 2, [0.0_f64; 2]);
    s.poly[0] = poly0.unwrap_or(end.0);
    s.poly[m + 1] = end.1;
    for k in 0..m {
        let dx = s.side[k][0] - s.center[k][0];
        let dy = s.side[k][1] - s.center[k][1];
        let dn = det::hypot(dx, dy);
        let (ux, uy) = if dn > MIN_VAL {
            (dx / dn, dy / dn)
        } else {
            (1.0_f64, 0.0_f64)
        };
        s.poly[k + 1] = [
            s.center[k][0] + s.radius[k] * ux,
            s.center[k][1] + s.radius[k] * uy,
        ];
    }

    s.pre.clear();
    s.pre.resize(m * (m + 2), 0.0_f64);
    s.orient.clear();
    s.orient.resize(m, 1);
    for k in 0..m {
        let base = k * (m + 2);
        s.pre[base] = 0.0_f64;
        for q in 0..=m {
            s.pre[base + q + 1] = s.pre[base + q] + sweep_2d(s.center[k], s.poly[q], s.poly[q + 1]);
        }
        s.orient[k] = if s.pre[base + k + 2] - s.pre[base + k] > 0.0_f64 {
            1
        } else {
            -1
        };
    }

    s.keep.clear();
    s.keep.resize(m, false);
    for k in 0..m {
        let ck = s.center[k];
        let rk = s.radius[k];
        let mut ok = rk >= MIN_VAL && dist_2d(end.0, ck) >= rk && dist_2d(end.1, ck) >= rk;
        for j in 0..m {
            if !ok {
                break;
            }
            if j != k && dist_2d(ck, s.center[j]) + rk <= s.radius[j] && (rk < s.radius[j] || j < k)
            {
                ok = false;
            }
        }
        s.keep[k] = ok;
    }

    // 1. Two-chain funnel with local orientations.
    s.elem.clear();
    s.left.clear();
    s.right.clear();
    let mut hleft = 0usize;
    let mut hright = 0usize;
    s.elem.push(0);
    for v in 1..=(m + 1) {
        if v <= m && !s.keep[v - 1] {
            continue;
        }
        let ccw = chain_orient(o0, &s.orient, v) >= 0;
        if ccw {
            while s.left.len() > hleft {
                let prev = if s.left.len() - hleft > 1 {
                    s.left[s.left.len() - 2]
                } else {
                    *s.elem.last().unwrap()
                };
                let tail = *s.left.last().unwrap();
                let (ti, tj, _) = chain_tangent(
                    end,
                    &s.center,
                    &s.radius,
                    r0,
                    prev,
                    chain_orient(o0, &s.orient, prev),
                    v,
                    chain_orient(o0, &s.orient, v),
                );
                if !chain_check(&s.center, &s.radius, &s.poly, &s.pre, tail, prev, ti, v, tj) {
                    break;
                }
                s.left.pop();
            }
            if s.left.len() == hleft {
                while s.right.len() > hright {
                    let apex = *s.elem.last().unwrap();
                    let head = s.right[hright];
                    let (ti, tj, _) = chain_tangent(
                        end,
                        &s.center,
                        &s.radius,
                        r0,
                        apex,
                        chain_orient(o0, &s.orient, apex),
                        v,
                        chain_orient(o0, &s.orient, v),
                    );
                    if chain_check(&s.center, &s.radius, &s.poly, &s.pre, head, apex, ti, v, tj) {
                        break;
                    }
                    s.elem.push(head);
                    hright += 1;
                }
            }
            s.left.push(v);
        } else {
            while s.right.len() > hright {
                let prev = if s.right.len() - hright > 1 {
                    s.right[s.right.len() - 2]
                } else {
                    *s.elem.last().unwrap()
                };
                let tail = *s.right.last().unwrap();
                let (ti, tj, _) = chain_tangent(
                    end,
                    &s.center,
                    &s.radius,
                    r0,
                    prev,
                    chain_orient(o0, &s.orient, prev),
                    v,
                    chain_orient(o0, &s.orient, v),
                );
                if !chain_check(&s.center, &s.radius, &s.poly, &s.pre, tail, prev, ti, v, tj) {
                    break;
                }
                s.right.pop();
            }
            if s.right.len() == hright {
                while s.left.len() > hleft {
                    let apex = *s.elem.last().unwrap();
                    let head = s.left[hleft];
                    let (ti, tj, _) = chain_tangent(
                        end,
                        &s.center,
                        &s.radius,
                        r0,
                        apex,
                        chain_orient(o0, &s.orient, apex),
                        v,
                        chain_orient(o0, &s.orient, v),
                    );
                    if chain_check(&s.center, &s.radius, &s.poly, &s.pre, head, apex, ti, v, tj) {
                        break;
                    }
                    s.elem.push(head);
                    hleft += 1;
                }
            }
            s.right.push(v);
        }
    }
    for q in hleft..s.left.len() {
        let idx = s.left[q];
        s.elem.push(idx);
    }

    s.ori.clear();
    for &el in &s.elem {
        s.ori.push(chain_orient(o0, &s.orient, el));
    }
    let (len, consistent) = eval_chain_path(end, r0, start_out.as_deref_mut(), s);
    if consistent {
        return len;
    }

    // 2. Fallback: DAG shortest-path DP checking all circles, then only skipped circles.
    for check_all in [true, false] {
        if solve_chain_dp(end, r0, o0, check_all, s) {
            let (dp_len, _) = eval_chain_path(end, r0, start_out.as_deref_mut(), s);
            return dp_len;
        }
    }

    // 3. Final fallback (degenerate overlapping circles): touch all touchable circles.
    s.elem.clear();
    s.ori.clear();
    s.elem.push(0);
    s.ori.push(o0);
    for k in 1..=m {
        if s.keep[k - 1] {
            s.elem.push(k);
            s.ori.push(s.orient[k - 1]);
        }
    }
    s.elem.push(m + 1);
    s.ori.push(0);
    eval_chain_path(end, r0, start_out, s).0
}

fn solve_chain_dp(
    end: ([f64; 2], [f64; 2]),
    r0: f64,
    o0: i8,
    check_all: bool,
    s: &mut WrapChainScratch,
) -> bool {
    let m = s.center.len();
    s.nelem.clear();
    s.nori.clear();
    s.nelem.push(0);
    s.nori.push(o0);
    for k in 1..=m {
        if s.keep[k - 1] {
            s.nelem.push(k);
            s.nori.push(1);
            s.nelem.push(k);
            s.nori.push(-1);
        }
    }
    s.nelem.push(m + 1);
    s.nori.push(0);

    let n = s.nelem.len();
    let n2 = n * n;
    s.valid.clear();
    s.valid.resize(n2, false);
    s.arg.clear();
    s.arg.resize(n2, -1);
    s.tan.clear();
    s.tan.resize(n2, ([0.0_f64; 2], [0.0_f64; 2]));
    s.best.clear();
    s.best.resize(n2, MAX_VAL);

    for a in 0..n {
        for b in 0..n {
            if s.nelem[a] < s.nelem[b] {
                let ab = a * n + b;
                let (ti, tj, _) = chain_tangent(
                    end, &s.center, &s.radius, r0, s.nelem[a], s.nori[a], s.nelem[b], s.nori[b],
                );
                s.tan[ab] = (ti, tj);
                s.valid[ab] = chain_valid(
                    &s.center, &s.radius, &s.poly, &s.pre, &s.keep, s.nelem[a], ti, s.nelem[b], tj,
                    check_all,
                );
            }
        }
    }

    for b in 1..n {
        if s.valid[b] {
            let (t0, t1) = s.tan[b];
            s.best[b] = dist_2d(t0, t1);
        }
    }

    for a in 1..(n - 1) {
        let ra = chain_radius(r0, &s.radius, s.nelem[a]);
        for b in (a + 1)..n {
            let ab = a * n + b;
            if !s.valid[ab] {
                continue;
            }
            let (tout, tb) = s.tan[ab];
            let seg_len = dist_2d(tout, tb);
            for h in 0..a {
                let ha = h * n + a;
                if s.nelem[h] >= s.nelem[a] || s.best[ha] >= MAX_VAL {
                    continue;
                }
                let (th, tin) = s.tan[ha];
                let alpha = chain_angle(
                    &s.center, &s.poly, &s.pre, s.nelem[h], th, tin, s.nelem[a], tout, tb,
                    s.nelem[b],
                );
                if f64::from(s.nori[a]) * alpha < -MIN_VAL {
                    continue;
                }
                let cand = (s.best[ha] + ra * alpha.abs()) + seg_len;
                if cand < s.best[ab] {
                    s.best[ab] = cand;
                    s.arg[ab] = h as i32;
                }
            }
        }
    }

    let mut last: i32 = -1;
    let mut best_len = MAX_VAL;
    for a in 0..(n - 1) {
        let v = s.best[a * n + (n - 1)];
        if v < best_len {
            best_len = v;
            last = a as i32;
        }
    }
    if last < 0 {
        return false;
    }

    s.elem.clear();
    s.ori.clear();
    s.elem.push(m + 1);
    s.ori.push(0);
    let mut a = last;
    let mut b = n - 1;
    while a >= 0 {
        let au = a as usize;
        s.elem.push(s.nelem[au]);
        s.ori.push(s.nori[au]);
        let h = s.arg[au * n + b];
        b = au;
        a = h;
    }
    s.elem.reverse();
    s.ori.reverse();
    true
}

fn eval_chain_path(
    end: ([f64; 2], [f64; 2]),
    r0: f64,
    mut start_out: Option<&mut [f64; 2]>,
    s: &mut WrapChainScratch,
) -> (f64, bool) {
    let m = s.center.len();
    let npath = s.elem.len();
    s.pnt.clear();
    s.pnt.resize(m, ([0.0_f64; 2], [0.0_f64; 2]));
    s.angle.clear();
    s.angle.resize(m, 0.0_f64);
    s.active.clear();
    s.active.resize(m, false);
    s.dir.clear();
    s.dir.resize(npath.saturating_sub(1), [0.0_f64; 2]);

    let mut len = 0.0_f64;
    let mut consistent = true;
    let mut prev = ([0.0_f64; 2], [0.0_f64; 2]);
    for q in 0..(npath - 1) {
        let (ti, tj, u) = chain_tangent(
            end,
            &s.center,
            &s.radius,
            r0,
            s.elem[q],
            s.ori[q],
            s.elem[q + 1],
            s.ori[q + 1],
        );
        s.dir[q] = u;
        len += dist_2d(ti, tj);
        if q == 0
            && let Some(ref mut so) = start_out
        {
            **so = ti;
        }
        if consistent
            && !chain_valid(
                &s.center,
                &s.radius,
                &s.poly,
                &s.pre,
                &s.keep,
                s.elem[q],
                ti,
                s.elem[q + 1],
                tj,
                true,
            )
        {
            consistent = false;
        }
        if q > 0 {
            let a = s.elem[q];
            let alpha = chain_angle(
                &s.center,
                &s.poly,
                &s.pre,
                s.elem[q - 1],
                prev.0,
                prev.1,
                a,
                ti,
                tj,
                s.elem[q + 1],
            );
            if f64::from(s.ori[q]) * alpha < -MIN_VAL {
                consistent = false;
            }
            len += s.radius[a - 1] * alpha.abs();
            s.angle[a - 1] = alpha;
            s.active[a - 1] = true;
            s.pnt[a - 1] = (prev.1, ti);
        }
        prev = (ti, tj);
    }
    (len, consistent)
}

// ---------------------------------------------------------------------------
// Internal FMA-off 3D vector & SO(3) helpers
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
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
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
fn norm3(v: [f64; 3]) -> f64 {
    let ax = v[0].abs();
    let ay = v[1].abs();
    let az = v[2].abs();
    let m = ax.max(ay).max(az);
    if m == 0.0_f64 {
        return 0.0_f64;
    }
    m * det::sqrt(((ax / m) * (ax / m) + (ay / m) * (ay / m)) + (az / m) * (az / m))
}

#[inline]
fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let n = norm3(v);
    if n > MIN_VAL {
        scale3(v, 1.0_f64 / n)
    } else {
        [0.0_f64; 3]
    }
}

#[inline]
fn mat3_mul_vec(r: &Mat3x3, v: [f64; 3]) -> [f64; 3] {
    [
        (r[0][0] * v[0] + r[0][1] * v[1]) + r[0][2] * v[2],
        (r[1][0] * v[0] + r[1][1] * v[1]) + r[1][2] * v[2],
        (r[2][0] * v[0] + r[2][1] * v[1]) + r[2][2] * v[2],
    ]
}

#[inline]
fn mat3_t_mul_vec(r: &Mat3x3, v: [f64; 3]) -> [f64; 3] {
    [
        (r[0][0] * v[0] + r[1][0] * v[1]) + r[2][0] * v[2],
        (r[0][1] * v[0] + r[1][1] * v[1]) + r[2][1] * v[2],
        (r[0][2] * v[0] + r[1][2] * v[1]) + r[2][2] * v[2],
    ]
}

#[inline]
fn check_vec3_finite(v: [f64; 3], field: &'static str) -> Result<(), WrapError> {
    if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() {
        Ok(())
    } else {
        Err(WrapError::NonFinite { field })
    }
}

/// Validate that row-major matrix `r` lies in `SO(3)` (`R^T R = I`, `det = +1`).
pub fn validate_so3(r: &Mat3x3, field: &'static str) -> Result<(), WrapError> {
    for row in r {
        check_vec3_finite(*row, field)?;
    }
    let mut max_err = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            let d = (r[0][i] * r[0][j] + r[1][i] * r[1][j]) + r[2][i] * r[2][j];
            let target = if i == j { 1.0_f64 } else { 0.0_f64 };
            max_err = max_err.max((d - target).abs());
        }
    }
    let det_r = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    max_err = max_err.max((det_r - 1.0_f64).abs());
    if max_err > WRAP_ORTHONORMAL_TOL {
        return Err(WrapError::NotOrthonormal {
            field,
            max_error: max_err,
        });
    }
    Ok(())
}
