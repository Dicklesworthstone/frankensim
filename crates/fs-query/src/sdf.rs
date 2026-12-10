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
use core::f64::consts::{FRAC_1_SQRT_2, PI, TAU};
use fs_math::det;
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
// Parametric assembly SDFs (Torus, Bowl, Bolt, Nut, InvoluteGear)
// ---------------------------------------------------------------------------

const FRAC_SQRT_3_2: f64 = 0.866_025_403_784_438_6;
const INV_SQRT_3: f64 = 0.577_350_269_189_625_7;
const TWO_OVER_SQRT_3: f64 = 1.154_700_538_379_251_5;

/// Parametric engineering and kitchen/assembly signed distance shapes
/// (inspired by MuJoCo `plugin/sdf/{torus,bowl,bolt,nut,gear}.cc`, upgraded
/// with exact analytic gradients for `Torus`/`Bowl` and explicit physical
/// geometry parameters with zero hidden fitted polynomials).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParametricSdf {
    /// Torus in the local `xy` plane (axis `+z`) with centerline radius
    /// `major_radius_m` and tube radius `minor_radius_m`.
    Torus {
        /// Major centerline radius `[m]` (`> 0`).
        major_radius_m: f64,
        /// Minor tube radius `[m]` (`> 0`).
        minor_radius_m: f64,
    },
    /// Hollow spherical-cap bowl centered at the local origin, cut open above
    /// `z = rim_height_m`, with wall half-thickness `wall_half_thickness_m`
    /// (total wall thickness `2 * wall_half_thickness_m`).
    Bowl {
        /// Mid-surface spherical radius `[m]` (`> 0`).
        radius_m: f64,
        /// Rim plane height along local `z` `[m]` (`|rim_height_m| <= radius_m`).
        rim_height_m: f64,
        /// Half wall thickness `[m]` (`> 0`).
        wall_half_thickness_m: f64,
    },
    /// Parametric hex-head threaded bolt: threaded shank along
    /// `z in [-shank_length_m, 0]` and hex head along `z in [0, head_height_m]`.
    Bolt {
        /// Thread pitch radius `[m]` (`> 0`).
        pitch_radius_m: f64,
        /// Axial advance per full thread revolution `[m]` (`> 0`).
        thread_pitch_m: f64,
        /// Peak-to-valley radial thread depth `[m]` (`>= 0`, `< 2 * pitch_radius_m`).
        thread_depth_m: f64,
        /// Threaded shank length below the head bearing face `z = 0` `[m]` (`> 0`).
        shank_length_m: f64,
        /// Hex head across-flats half-width (apothem) `[m]`
        /// (`> pitch_radius_m + 0.5 * thread_depth_m`).
        head_apothem_m: f64,
        /// Hex head axial height above `z = 0` `[m]` (`> 0`).
        head_height_m: f64,
        /// Optional `45°` lead-in / top-head chamfer `[m]` (`>= 0`).
        chamfer_m: f64,
        /// `true` for standard right-handed helix, `false` for left-handed.
        right_handed: bool,
    },
    /// Parametric hex nut centered on `z in [-height_m / 2, +height_m / 2]`
    /// with a mating internal helical V-thread bore.
    Nut {
        /// Nominal bolt thread pitch radius `[m]` (`> 0`).
        pitch_radius_m: f64,
        /// Axial advance per full thread revolution `[m]` (`> 0`).
        thread_pitch_m: f64,
        /// Peak-to-valley radial thread depth `[m]` (`>= 0`, `< 2 * pitch_radius_m`).
        thread_depth_m: f64,
        /// Outer hex across-flats half-width (apothem) `[m]`
        /// (`> pitch_radius_m + 0.5 * thread_depth_m + clearance_m`).
        outer_apothem_m: f64,
        /// Nut axial thickness `[m]` (`> 0`).
        height_m: f64,
        /// Radial thread clearance added to the internal bore `[m]` (`>= 0`).
        clearance_m: f64,
        /// Optional `45°` entrance countersink / outer bevel `[m]` (`>= 0`).
        chamfer_m: f64,
        /// `true` for standard right-handed helix, `false` for left-handed.
        right_handed: bool,
    },
    /// Parametric extruded involute spur gear centered on
    /// `z in [-thickness_m / 2, +thickness_m / 2]` with explicit pressure angle.
    InvoluteGear {
        /// Pitch circle diameter `D = module * teeth` `[m]` (`> 0`).
        pitch_diameter_m: f64,
        /// Integer tooth count `N` (`>= 6`).
        teeth: u32,
        /// Axial face width `[m]` (`> 0`).
        thickness_m: f64,
        /// Center bore diameter `[m]` (`>= 0`, `< root_diameter`; `0` = solid hub).
        bore_diameter_m: f64,
        /// Explicit involute pressure angle `[rad]` (`0 < angle < pi/4`, e.g. `20°`).
        pressure_angle_rad: f64,
        /// Angular phase offset `[rad]` around local `+z`.
        phase_angle_rad: f64,
        /// Smooth tip-edge blend radius `[m]` (`>= 0`).
        tip_fillet_m: f64,
    },
}

impl ParametricSdf {
    /// Construct an ISO 53 standard `20°` pressure-angle involute spur gear.
    #[must_use]
    pub fn iso_involute_gear(
        pitch_diameter_m: f64,
        teeth: u32,
        thickness_m: f64,
        bore_diameter_m: f64,
    ) -> Self {
        Self::InvoluteGear {
            pitch_diameter_m,
            teeth,
            thickness_m,
            bore_diameter_m,
            pressure_angle_rad: 20.0_f64.to_radians(),
            phase_angle_rad: 0.0,
            tip_fillet_m: 0.0035 * pitch_diameter_m,
        }
    }

    /// Construct a matched `(Bolt, Nut)` pair with identical thread pitch,
    /// depth, handedness, and explicit radial `clearance_m`.
    #[must_use]
    pub fn matched_bolt_and_nut(
        pitch_radius_m: f64,
        thread_pitch_m: f64,
        thread_depth_m: f64,
        shank_length_m: f64,
        head_apothem_m: f64,
        head_height_m: f64,
        nut_height_m: f64,
        clearance_m: f64,
        chamfer_m: f64,
        right_handed: bool,
    ) -> (Self, Self) {
        let bolt = Self::Bolt {
            pitch_radius_m,
            thread_pitch_m,
            thread_depth_m,
            shank_length_m,
            head_apothem_m,
            head_height_m,
            chamfer_m,
            right_handed,
        };
        let nut = Self::Nut {
            pitch_radius_m,
            thread_pitch_m,
            thread_depth_m,
            outer_apothem_m: head_apothem_m,
            height_m: nut_height_m,
            clearance_m,
            chamfer_m,
            right_handed,
        };
        (bolt, nut)
    }

    /// Validate all physical parameters of this parametric SDF.
    pub fn validate(&self) -> Result<(), PrimitiveError> {
        let reject = |reason: &'static str| Err(PrimitiveError::InvalidQuery { reason });
        match *self {
            Self::Torus {
                major_radius_m,
                minor_radius_m,
            } => {
                if !(major_radius_m.is_finite() && major_radius_m > 0.0) {
                    return reject("torus major_radius_m must be finite and positive");
                }
                if !(minor_radius_m.is_finite() && minor_radius_m > 0.0) {
                    return reject("torus minor_radius_m must be finite and positive");
                }
                Ok(())
            }
            Self::Bowl {
                radius_m,
                rim_height_m,
                wall_half_thickness_m,
            } => {
                if !(radius_m.is_finite() && radius_m > 0.0) {
                    return reject("bowl radius_m must be finite and positive");
                }
                if !(rim_height_m.is_finite() && rim_height_m.abs() <= radius_m) {
                    return reject("bowl rim_height_m must satisfy |rim_height_m| <= radius_m");
                }
                if !(wall_half_thickness_m.is_finite() && wall_half_thickness_m > 0.0) {
                    return reject("bowl wall_half_thickness_m must be finite and positive");
                }
                Ok(())
            }
            Self::Bolt {
                pitch_radius_m,
                thread_pitch_m,
                thread_depth_m,
                shank_length_m,
                head_apothem_m,
                head_height_m,
                chamfer_m,
                ..
            } => {
                if !(pitch_radius_m.is_finite() && pitch_radius_m > 0.0) {
                    return reject("bolt pitch_radius_m must be finite and positive");
                }
                if !(thread_pitch_m.is_finite() && thread_pitch_m > 0.0) {
                    return reject("bolt thread_pitch_m must be finite and positive");
                }
                if !(thread_depth_m.is_finite()
                    && thread_depth_m >= 0.0
                    && 0.5 * thread_depth_m < pitch_radius_m)
                {
                    return reject("bolt thread_depth_m must be in [0, 2 * pitch_radius_m)");
                }
                if !(shank_length_m.is_finite() && shank_length_m > 0.0) {
                    return reject("bolt shank_length_m must be finite and positive");
                }
                if !(head_apothem_m.is_finite()
                    && head_apothem_m > pitch_radius_m + 0.5 * thread_depth_m)
                {
                    return reject("bolt head_apothem_m must exceed thread major radius");
                }
                if !(head_height_m.is_finite() && head_height_m > 0.0) {
                    return reject("bolt head_height_m must be finite and positive");
                }
                if !(chamfer_m.is_finite()
                    && chamfer_m >= 0.0
                    && chamfer_m < head_height_m
                    && chamfer_m < shank_length_m)
                {
                    return reject("bolt chamfer_m must be nonnegative and smaller than head/shank");
                }
                Ok(())
            }
            Self::Nut {
                pitch_radius_m,
                thread_pitch_m,
                thread_depth_m,
                outer_apothem_m,
                height_m,
                clearance_m,
                chamfer_m,
                ..
            } => {
                if !(pitch_radius_m.is_finite() && pitch_radius_m > 0.0) {
                    return reject("nut pitch_radius_m must be finite and positive");
                }
                if !(thread_pitch_m.is_finite() && thread_pitch_m > 0.0) {
                    return reject("nut thread_pitch_m must be finite and positive");
                }
                if !(thread_depth_m.is_finite()
                    && thread_depth_m >= 0.0
                    && 0.5 * thread_depth_m < pitch_radius_m)
                {
                    return reject("nut thread_depth_m must be in [0, 2 * pitch_radius_m)");
                }
                if !(clearance_m.is_finite() && clearance_m >= 0.0) {
                    return reject("nut clearance_m must be finite and nonnegative");
                }
                let max_bore_r = pitch_radius_m + 0.5 * thread_depth_m + clearance_m;
                if !(outer_apothem_m.is_finite() && outer_apothem_m > max_bore_r) {
                    return reject("nut outer_apothem_m must exceed threaded bore major radius");
                }
                if !(height_m.is_finite() && height_m > 0.0) {
                    return reject("nut height_m must be finite and positive");
                }
                if !(chamfer_m.is_finite() && chamfer_m >= 0.0 && 2.0 * chamfer_m < height_m) {
                    return reject("nut chamfer_m must be nonnegative and < height_m / 2");
                }
                Ok(())
            }
            Self::InvoluteGear {
                pitch_diameter_m,
                teeth,
                thickness_m,
                bore_diameter_m,
                pressure_angle_rad,
                phase_angle_rad,
                tip_fillet_m,
            } => {
                if !(pitch_diameter_m.is_finite() && pitch_diameter_m > 0.0) {
                    return reject("gear pitch_diameter_m must be finite and positive");
                }
                if teeth < 6 {
                    return reject("gear teeth must be >= 6");
                }
                if !(thickness_m.is_finite() && thickness_m > 0.0) {
                    return reject("gear thickness_m must be finite and positive");
                }
                if !(pressure_angle_rad.is_finite()
                    && pressure_angle_rad > 0.0
                    && pressure_angle_rad < 0.25 * PI)
                {
                    return reject("gear pressure_angle_rad must be in (0, pi/4)");
                }
                if !phase_angle_rad.is_finite() {
                    return reject("gear phase_angle_rad must be finite");
                }
                if !(tip_fillet_m.is_finite() && tip_fillet_m >= 0.0) {
                    return reject("gear tip_fillet_m must be finite and nonnegative");
                }
                let module_m = pitch_diameter_m / (teeth as f64);
                let root_diameter_m = pitch_diameter_m - 2.5 * module_m;
                if !(bore_diameter_m.is_finite()
                    && bore_diameter_m >= 0.0
                    && bore_diameter_m < root_diameter_m)
                {
                    return reject("gear bore_diameter_m must be in [0, root_diameter)");
                }
                Ok(())
            }
        }
    }

    /// Returns `true` for shapes whose signed distance is exact Euclidean
    /// everywhere (`Torus` and `Bowl`).
    #[must_use]
    pub const fn is_exact_signed_distance(&self) -> bool {
        matches!(self, Self::Torus { .. } | Self::Bowl { .. })
    }

    /// Characteristic length scale used for central-difference gradient step sizing.
    #[must_use]
    fn characteristic_scale(&self) -> f64 {
        match *self {
            Self::Torus {
                major_radius_m,
                minor_radius_m,
            } => major_radius_m.min(minor_radius_m),
            Self::Bowl {
                radius_m,
                wall_half_thickness_m,
                ..
            } => radius_m.min(wall_half_thickness_m),
            Self::Bolt {
                pitch_radius_m,
                thread_pitch_m,
                ..
            }
            | Self::Nut {
                pitch_radius_m,
                thread_pitch_m,
                ..
            } => pitch_radius_m.min(thread_pitch_m),
            Self::InvoluteGear {
                pitch_diameter_m,
                teeth,
                thickness_m,
                ..
            } => (pitch_diameter_m / (teeth.max(1) as f64)).min(thickness_m),
        }
    }

    /// Local-frame signed distance `[m]` (`< 0` inside, `> 0` outside).
    #[must_use]
    pub fn distance_local(&self, p: [f64; 3]) -> f64 {
        match *self {
            Self::Torus {
                major_radius_m,
                minor_radius_m,
            } => {
                let rho = (p[0] * p[0] + p[1] * p[1]).sqrt();
                let q = rho - major_radius_m;
                (q * q + p[2] * p[2]).sqrt() - minor_radius_m
            }
            Self::Bowl {
                radius_m,
                rim_height_m,
                wall_half_thickness_m,
            } => {
                let width = (radius_m * radius_m - rim_height_m * rim_height_m)
                    .max(0.0)
                    .sqrt();
                let rho = (p[0] * p[0] + p[1] * p[1]).sqrt();
                let base = if rim_height_m * rho < width * p[2] {
                    let dr = rho - width;
                    let dz = p[2] - rim_height_m;
                    (dr * dr + dz * dz).sqrt()
                } else {
                    (norm3(p) - radius_m).abs()
                };
                base - wall_half_thickness_m
            }
            Self::Bolt {
                pitch_radius_m,
                thread_pitch_m,
                thread_depth_m,
                shank_length_m,
                head_apothem_m,
                head_height_m,
                chamfer_m,
                right_handed,
            } => {
                let rho = (p[0] * p[0] + p[1] * p[1]).sqrt();
                let d_thread = helical_v_thread_sdf(
                    p,
                    rho,
                    pitch_radius_m,
                    thread_pitch_m,
                    thread_depth_m,
                    right_handed,
                );
                let mut shank = extrude_slab(d_thread, p[2], -shank_length_m, 0.0);
                if chamfer_m > 0.0 {
                    let r_max = pitch_radius_m + 0.5 * thread_depth_m;
                    let tip_chamfer =
                        (-(p[2] + shank_length_m) + (rho - (r_max - chamfer_m))) * FRAC_1_SQRT_2;
                    shank = shank.max(tip_chamfer);
                }

                let d_hex2 = hex_2d_sdf(p[0], p[1], head_apothem_m);
                let mut head = extrude_slab(d_hex2, p[2], 0.0, head_height_m);
                if chamfer_m > 0.0 {
                    let top_chamfer =
                        ((p[2] - head_height_m) + (rho - (head_apothem_m - chamfer_m)))
                            * FRAC_1_SQRT_2;
                    head = head.max(top_chamfer);
                }
                shank.min(head)
            }
            Self::Nut {
                pitch_radius_m,
                thread_pitch_m,
                thread_depth_m,
                outer_apothem_m,
                height_m,
                clearance_m,
                chamfer_m,
                right_handed,
            } => {
                let rho = (p[0] * p[0] + p[1] * p[1]).sqrt();
                let half_h = 0.5 * height_m;
                let d_hex2 = hex_2d_sdf(p[0], p[1], outer_apothem_m);
                let mut body = extrude_slab(d_hex2, p[2], -half_h, half_h);
                if chamfer_m > 0.0 {
                    let outer_chamfer =
                        ((p[2].abs() - half_h) + (rho - (outer_apothem_m - chamfer_m)))
                            * FRAC_1_SQRT_2;
                    body = body.max(outer_chamfer);
                }

                let bore_pitch_r = pitch_radius_m + clearance_m;
                let mut d_hole = helical_v_thread_sdf(
                    p,
                    rho,
                    bore_pitch_r,
                    thread_pitch_m,
                    thread_depth_m,
                    right_handed,
                );
                if chamfer_m > 0.0 {
                    let r_bore_max = bore_pitch_r + 0.5 * thread_depth_m;
                    let countersink = ((rho - (r_bore_max + chamfer_m))
                        + (half_h - p[2].abs()))
                        * FRAC_1_SQRT_2;
                    d_hole = d_hole.min(countersink);
                }
                body.max(-d_hole)
            }
            Self::InvoluteGear {
                pitch_diameter_m,
                teeth,
                thickness_m,
                bore_diameter_m,
                pressure_angle_rad,
                phase_angle_rad,
                tip_fillet_m,
            } => {
                let d2 = involute_gear_2d_sdf(
                    p[0],
                    p[1],
                    pitch_diameter_m,
                    teeth,
                    bore_diameter_m,
                    pressure_angle_rad,
                    phase_angle_rad,
                    tip_fillet_m,
                );
                let half_t = 0.5 * thickness_m;
                extrude_slab(d2, p[2], -half_t, half_t)
            }
        }
    }

    /// Local-frame outward gradient.
    ///
    /// Exact analytic for `Torus` and `Bowl`; scale-aware `O(h^2)` central
    /// finite difference for `Bolt`, `Nut`, and `InvoluteGear`.
    #[must_use]
    pub fn gradient_local(&self, p: [f64; 3]) -> [f64; 3] {
        match *self {
            Self::Torus { major_radius_m, .. } => {
                let rho = (p[0] * p[0] + p[1] * p[1]).sqrt();
                let q = rho - major_radius_m;
                let len_qz = (q * q + p[2] * p[2]).sqrt();
                if len_qz < SDF_MIN_VAL {
                    return [0.0, 0.0, 1.0];
                }
                let gr = q / len_qz;
                let gz = p[2] / len_qz;
                if rho >= SDF_MIN_VAL {
                    [gr * (p[0] / rho), gr * (p[1] / rho), gz]
                } else {
                    [gr, 0.0, gz]
                }
            }
            Self::Bowl {
                radius_m,
                rim_height_m,
                ..
            } => {
                let width = (radius_m * radius_m - rim_height_m * rim_height_m)
                    .max(0.0)
                    .sqrt();
                let rho = (p[0] * p[0] + p[1] * p[1]).sqrt();
                if rim_height_m * rho < width * p[2] {
                    let dr = rho - width;
                    let dz = p[2] - rim_height_m;
                    let len = (dr * dr + dz * dz).sqrt();
                    if len < SDF_MIN_VAL {
                        return [0.0, 0.0, 1.0];
                    }
                    let gr = dr / len;
                    let gz = dz / len;
                    if rho >= SDF_MIN_VAL {
                        [gr * (p[0] / rho), gr * (p[1] / rho), gz]
                    } else {
                        [gr, 0.0, gz]
                    }
                } else {
                    let pnorm = norm3(p);
                    if pnorm < SDF_MIN_VAL {
                        return [0.0, 0.0, -1.0];
                    }
                    let sgn = if pnorm >= radius_m { 1.0 } else { -1.0 };
                    let inv = sgn / pnorm;
                    [p[0] * inv, p[1] * inv, p[2] * inv]
                }
            }
            Self::Bolt { .. } | Self::Nut { .. } | Self::InvoluteGear { .. } => {
                let h = (1.0e-6 * self.characteristic_scale()).max(1.0e-9);
                let inv_2h = 0.5 / h;
                let dx = self.distance_local([p[0] + h, p[1], p[2]])
                    - self.distance_local([p[0] - h, p[1], p[2]]);
                let dy = self.distance_local([p[0], p[1] + h, p[2]])
                    - self.distance_local([p[0], p[1] - h, p[2]]);
                let dz = self.distance_local([p[0], p[1], p[2] + h])
                    - self.distance_local([p[0], p[1], p[2] - h]);
                [dx * inv_2h, dy * inv_2h, dz * inv_2h]
            }
        }
    }

    /// Tight local-frame axis-aligned bounding box `(min, max)` `[m]`.
    #[must_use]
    pub fn local_aabb(&self) -> ([f64; 3], [f64; 3]) {
        match *self {
            Self::Torus {
                major_radius_m,
                minor_radius_m,
            } => {
                let r = major_radius_m + minor_radius_m;
                ([-r, -r, -minor_radius_m], [r, r, minor_radius_m])
            }
            Self::Bowl {
                radius_m,
                rim_height_m,
                wall_half_thickness_m,
            } => {
                let width = (radius_m * radius_m - rim_height_m * rim_height_m)
                    .max(0.0)
                    .sqrt();
                let r_max = (if rim_height_m >= 0.0 { radius_m } else { width })
                    + wall_half_thickness_m;
                (
                    [-r_max, -r_max, -radius_m - wall_half_thickness_m],
                    [r_max, r_max, rim_height_m + wall_half_thickness_m],
                )
            }
            Self::Bolt {
                shank_length_m,
                head_apothem_m,
                head_height_m,
                ..
            } => {
                let r_hex = head_apothem_m * TWO_OVER_SQRT_3;
                (
                    [-r_hex, -r_hex, -shank_length_m],
                    [r_hex, r_hex, head_height_m],
                )
            }
            Self::Nut {
                outer_apothem_m,
                height_m,
                ..
            } => {
                let r_hex = outer_apothem_m * TWO_OVER_SQRT_3;
                let half_h = 0.5 * height_m;
                ([-r_hex, -r_hex, -half_h], [r_hex, r_hex, half_h])
            }
            Self::InvoluteGear {
                pitch_diameter_m,
                teeth,
                thickness_m,
                ..
            } => {
                let module_m = pitch_diameter_m / (teeth as f64);
                let r_outer = 0.5 * pitch_diameter_m + module_m;
                let half_t = 0.5 * thickness_m;
                ([-r_outer, -r_outer, -half_t], [r_outer, r_outer, half_t])
            }
        }
    }

    /// Bounding sphere `(local_center, radius)` `[m]` enclosing this shape.
    #[must_use]
    pub fn local_bounding_sphere(&self) -> ([f64; 3], f64) {
        let (lo, hi) = self.local_aabb();
        let c = scale3(add3(lo, hi), 0.5);
        let h = scale3(sub3(hi, lo), 0.5);
        (c, norm3(h))
    }
}

/// Exact 2D regular hexagon SDF with across-flats half-width `apothem`
/// (Inigo Quilez fold, zero trig calls).
#[inline]
fn hex_2d_sdf(x: f64, y: f64, apothem: f64) -> f64 {
    let mut px = x.abs();
    let mut py = y.abs();
    let t = 2.0 * (-FRAC_SQRT_3_2 * px + 0.5 * py).min(0.0);
    px -= t * (-FRAC_SQRT_3_2);
    py -= t * 0.5;
    let half_edge = INV_SQRT_3 * apothem;
    px -= px.clamp(-half_edge, half_edge);
    py -= apothem;
    let dist = (px * px + py * py).sqrt();
    if py < 0.0 { -dist } else { dist }
}

/// Exact 3D extrusion of a 2D SDF `d2` over `z in [z_lo, z_hi]`.
#[inline]
fn extrude_slab(d2: f64, z: f64, z_lo: f64, z_hi: f64) -> f64 {
    let zc = 0.5 * (z_lo + z_hi);
    let zh = 0.5 * (z_hi - z_lo);
    let dz = (z - zc).abs() - zh;
    let ox = d2.max(0.0);
    let oz = dz.max(0.0);
    d2.max(dz).min(0.0) + (ox * ox + oz * oz).sqrt()
}

/// Helical V-thread cylinder SDF (`< 0` inside thread body, `> 0` outside).
#[inline]
fn helical_v_thread_sdf(
    p: [f64; 3],
    rho: f64,
    pitch_radius: f64,
    pitch: f64,
    depth: f64,
    right_handed: bool,
) -> f64 {
    if depth <= 0.0 {
        return rho - pitch_radius;
    }
    let az = det::atan2(p[1], p[0]);
    let hand = if right_handed { 1.0 } else { -1.0 };
    let u = p[2] / pitch - hand * (az / TAU);
    let frac = u - u.floor();
    let tri = (frac - 0.5).abs();
    let r_surf = pitch_radius + depth * (2.0 * tri - 0.5);
    let slope = (2.0 * depth) / pitch;
    let flank_cos = 1.0 / (1.0 + slope * slope).sqrt();
    (rho - r_surf) * flank_cos
}

/// Polynomial `C^1` smooth union (`min`) with blend width `k >= 0`.
#[inline]
fn smooth_union(a: f64, b: f64, k: f64) -> f64 {
    if k <= SDF_MIN_VAL {
        return a.min(b);
    }
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    b * (1.0 - h) + a * h - k * h * (1.0 - h)
}

/// Polynomial `C^1` smooth intersection (`max`) with blend width `k >= 0`.
#[inline]
fn smooth_intersection(a: f64, b: f64, k: f64) -> f64 {
    -smooth_union(-a, -b, k)
}

/// 2D cross-section SDF of an involute spur gear with explicit pressure angle
/// `pressure_angle_rad` (ISO 53 proportions: addendum = `m`, dedendum = `1.25 m`).
#[allow(clippy::too_many_arguments)]
fn involute_gear_2d_sdf(
    x: f64,
    y: f64,
    pitch_diameter_m: f64,
    teeth: u32,
    bore_diameter_m: f64,
    pressure_angle_rad: f64,
    phase_angle_rad: f64,
    tip_fillet_m: f64,
) -> f64 {
    let n = teeth as f64;
    let r_pitch = 0.5 * pitch_diameter_m;
    let module_m = pitch_diameter_m / n;
    let r_outer = r_pitch + module_m;
    let r_root = r_pitch - 1.25 * module_m;
    let r_bore = 0.5 * bore_diameter_m;
    let rho = (x * x + y * y).sqrt();

    if bore_diameter_m > 0.0 && rho < r_bore {
        return r_bore - rho;
    }

    let r_base = r_pitch * det::cos(pressure_angle_rad);
    let alpha_stride = TAU / n;
    let inv_psi = det::tan(pressure_angle_rad) - pressure_angle_rad;
    let shift = 0.5 * alpha_stride - 2.0 * inv_psi;

    let fi = det::atan2(y, x) + phase_angle_rad;
    let half_shift = 0.5 * shift;
    let fia = (fi + half_shift).rem_euclid(alpha_stride) - half_shift;
    let fib = (-fi - half_shift).rem_euclid(alpha_stride) - half_shift;

    let mut dist_a = -1.0e6 * r_outer;
    let mut dist_b = -1.0e6 * r_outer;
    if rho > r_base {
        let ratio = (r_base / rho).clamp(-1.0, 1.0);
        let acos_rb_rho = det::acos(ratio);
        let theta_a = fia + acos_rb_rho;
        let theta_b = fib + acos_rb_rho;
        let ta = (rho * rho - r_base * r_base).max(0.0).sqrt();
        dist_a = ta - r_base * theta_a;
        dist_b = ta - r_base * theta_b;
    }

    let gear_outer = rho - r_outer;
    let gear_root = rho - r_root;
    let tooth_flanks = dist_a.max(dist_b);
    let tooth_span = alpha_stride - shift;
    let base_walls = r_base * (fia - tooth_span).max(fib - tooth_span);

    let mut cogs = base_walls.max(tooth_flanks);
    cogs = smooth_intersection(gear_outer, cogs, tip_fillet_m);
    let root_fillet = (r_base - r_root).max(0.0);
    cogs = smooth_union(gear_root, cogs, root_fillet);
    if bore_diameter_m > 0.0 {
        let bore = rho - r_bore;
        cogs = cogs.max(-bore);
    }
    cogs
}

// ---------------------------------------------------------------------------
// Unified SDF geometry & posed wrapper
// ---------------------------------------------------------------------------

/// A borrowed SDF geometry chart: an analytic [`ColliderShape`], a parametric
/// assembly [`ParametricSdf`], or a `C^0` [`OctreeSdf`].
#[derive(Clone, Copy, Debug)]
pub enum SdfGeometry<'a> {
    /// Analytic smooth primitive SDF.
    Primitive(ColliderShape),
    /// Parametric engineering / assembly SDF (`Torus`, `Bowl`, `Bolt`, `Nut`,
    /// `InvoluteGear`).
    Parametric(ParametricSdf),
    /// Discretized `C^0` angle-weighted-pseudonormal octree SDF.
    Octree(&'a OctreeSdf),
}

impl SdfGeometry<'_> {
    /// Returns `true` when this chart evaluates exact 1-Lipschitz Euclidean
    /// distance strictly outside the surface (`distance >= 0`).
    ///
    /// Exact for `Plane`, `Sphere`, `Capsule`, `Cylinder`, exterior `Box`,
    /// `Torus`, and `Bowl`; `false` for approximate IQ `Ellipsoid`, CSG
    /// `Bolt`/`Nut`/`InvoluteGear`, and trilinear `Octree`.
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
            Self::Parametric(p) => p.is_exact_signed_distance(),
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
            Self::Parametric(p) => p.is_exact_signed_distance(),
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
            Self::Parametric(shape) => shape.distance_local(local_p),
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
            Self::Parametric(shape) => shape.distance_local(local_p),
            Self::Octree(oct) => oct.distance(local_p),
        }
    }

    /// Smooth local-frame gradient.
    #[inline]
    #[must_use]
    pub fn gradient_local(&self, local_p: [f64; 3]) -> [f64; 3] {
        match self {
            Self::Primitive(shape) => primitive_gradient(shape, local_p),
            Self::Parametric(shape) => shape.gradient_local(local_p),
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
            Self::Parametric(shape) => Some(shape.local_aabb()),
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
            Self::Parametric(shape) => Some(shape.local_bounding_sphere()),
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
            Self::Parametric(shape) => shape.validate(),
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

    /// Construct from a [`ParametricSdf`] and validated pose.
    pub fn from_parametric(
        shape: ParametricSdf,
        pose: ColliderPose,
    ) -> Result<Self, PrimitiveError> {
        Self::new(SdfGeometry::Parametric(shape), pose)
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
