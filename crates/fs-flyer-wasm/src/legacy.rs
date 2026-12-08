//! Retained legacy monolithic Wright Flyer aerodynamic/propulsion Component and system.
//!
//! Retained unmodified as the same-binary regression oracle under Operating Rule 5 and
//! `docs/MIGRATION_PROTOCOL.md` §1 (bead `frankensim-rc-1109-root-3gc12.11.20.9`).
//! Active flight simulation lives in [`crate::system::FlyerFlightSystem`], composed from
//! general `fs-wing::component::LiftingSurfaceComponent`, two
//! `fs-airscrew::component::RotorComponent`s, `fs-mbd::component::RigidBody`,
//! `fs-system::elements::Mass`, and `crate::system::FlyerRailSkidContactComponent`.

#![allow(dead_code, clippy::too_many_lines, clippy::missing_errors_doc)]

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use fs_airscrew::bemt_solve;
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_atmo::ou::StationaryOuPath;
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_flyer::aerowarp::ReducedAeroelasticWarp;
use fs_flyer::aircraft::{OpenLoopDesign, wright_openloop_v1};
use fs_flyer::lateral::FLYER_ROLL_INERTIA_KG_M2;
use fs_flyer::longitudinal::IYY_KG_M2;
use fs_flyer::propcoupling::spatial::DiskAxes;
use fs_flyer::spine::SixDofState;
use fs_flyer::spine::rotors::geared::{GearedAssembly, GearedRotor};
use fs_flyer::spine::rotors::propulsion::surfaces::{
    GroundPlane, InducedDragGroup, LiftingSurfaces, Panel, SectionProperties, StripSpec, SurfaceId,
};
use fs_flyer::spine::rotors::propulsion::{
    GearedPropulsion, PropellerHandedness, PropellerMount, PropulsionInputs,
};
use fs_ga::Mat3;
use fs_math::det;
use fs_mbd::component::RigidBody;
use fs_mbd::{Gravity, MassProperties, RigidBodyIntegrator, RigidBodyState, UnitQuaternion, Vec3};
use fs_ports::component::{Class, Component, PortRole, PortSpec, PortTangent, Proposal, Receipt};
use fs_ports::PortKind;
use fs_system::{
    Ledger, NodeId, RouteTemperature, SolveConfig, StepReport, System, SystemBuilder, heat_sink,
};

use crate::system::{
    DAMPER_LEVEL_ROLL_RAD, Dual, FlyerControls, FlyerDynamicCard, FlyerDynamicSnapshot,
    FlyerGustSpec, FlyerRailSkidContactComponent, FlyerSystemError, GRAVITY_MPS2,
    GROUND_CLEARANCE_BAND_M, GROUND_CLEARANCE_FLOOR_M, MAX_WIND_MPS, Outcome, PitchDamper,
    REST_HOLD_S, REST_SPEED_MPS, RailSkidContactState, SNAPSHOT_F64S, STEP_RETRIES,
    advance_ou_bounded, apply_wind_gust, check_step_and_inputs, d3_add, d3_const, d3_cross,
    d3_dot, d3_norm, d3_scale, d3_scale_f, d3_sub, dq_right_exp, dq_rotate_body_to_world,
    dq_rotate_world_to_body, euler_from_quat, format_sys_err, from_vec3, nz, sid,
    step_length_independent, to_vec3, v3_add, v3_cross, v3_dot, v3_norm, v3_scale, v3_sub,
};

const REF_DYNAMIC_PRESSURE_PA: f64 = 76.8;
const MIN_AERO_V_XZ_MPS: f64 = 1.6;

/// C^1 smooth lower floor: returns `x` identically for `x >= floor + band`,
/// `floor` identically for `x <= floor - band`, and a monotone quadratic blend
/// (`slope in [0, 1]`) in between.
#[inline]
fn smooth_floor(x: f64, floor: f64, band: f64) -> f64 {
    let lo = floor - band;
    let hi = floor + band;
    if x >= hi {
        x
    } else if x <= lo {
        floor
    } else {
        let d = x - lo;
        floor + (d * d) / (4.0 * band)
    }
}

/// C^1 Hermite smoothstep mapping `[edge0, edge1]` -> `[0, 1]`.
#[inline]
fn smoothstep_range(x: f64, edge0: f64, edge1: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}


#[inline]
fn smooth_floor_dual(x: Dual, floor: f64, band: f64) -> Dual {
    let lo = floor - band;
    let hi = floor + band;
    if x.v >= hi {
        x
    } else if x.v <= lo {
        Dual::c(floor)
    } else {
        let d = x.v - lo;
        Dual {
            v: floor + (d * d) / (4.0 * band),
            d: (d / (2.0 * band)) * x.d,
        }
    }
}

#[inline]
fn smoothstep_range_dual(x: Dual, edge0: f64, edge1: f64) -> Dual {
    if x.v <= edge0 {
        return Dual::c(0.0);
    }
    if x.v >= edge1 {
        return Dual::c(1.0);
    }
    let inv = 1.0 / (edge1 - edge0);
    let t = (x.v - edge0) * inv;
    let dt = x.d * inv;
    Dual {
        v: t * t * (3.0 - 2.0 * t),
        d: 6.0 * t * (1.0 - t) * dt,
    }
}

/// 2-direction dual number for differentiating Biot-Savart vortex kernels w.r.t.
/// the 2-D tangent plane of the unit wake direction `stream`.
#[derive(Clone, Copy)]
struct Dual2 {
    v: f64,
    d1: f64,
    d2: f64,
}

impl Dual2 {
    #[inline]
    const fn c(v: f64) -> Self {
        Self {
            v,
            d1: 0.0,
            d2: 0.0,
        }
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self {
            v: self.v + o.v,
            d1: self.d1 + o.d1,
            d2: self.d2 + o.d2,
        }
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self {
            v: self.v - o.v,
            d1: self.d1 - o.d1,
            d2: self.d2 - o.d2,
        }
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self {
            v: self.v * o.v,
            d1: self.v * o.d1 + self.d1 * o.v,
            d2: self.v * o.d2 + self.d2 * o.v,
        }
    }

    #[inline]
    fn div(self, o: Self) -> Self {
        let inv2 = 1.0 / (o.v * o.v);
        Self {
            v: self.v / o.v,
            d1: (self.d1 * o.v - self.v * o.d1) * inv2,
            d2: (self.d2 * o.v - self.v * o.d2) * inv2,
        }
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        Self {
            v: self.v * s,
            d1: self.d1 * s,
            d2: self.d2 * s,
        }
    }

    #[inline]
    fn sqrt(self) -> Self {
        let r = self.v.sqrt();
        if r > 0.0 {
            let f = 0.5 / r;
            Self {
                v: r,
                d1: self.d1 * f,
                d2: self.d2 * f,
            }
        } else {
            Self::c(0.0)
        }
    }
}

/// Plain f64 Biot-Savart segment (exact match to `fs-wing` `seg` for fixed bound legs).
#[inline]
fn f64_seg(p: [f64; 3], p1: [f64; 3], p2: [f64; 3]) -> [f64; 3] {
    const CORE: f64 = 1.0e-8;
    let r1 = v3_sub(p, p1);
    let r2 = v3_sub(p, p2);
    let n1 = v3_norm(r1);
    let n2 = v3_norm(r2);
    let c = v3_cross(r1, r2);
    let c2 = v3_dot(c, c);
    if c2 < CORE || n1 < CORE || n2 < CORE {
        return [0.0; 3];
    }
    let r0 = v3_sub(p2, p1);
    let k = (v3_dot(r0, r1) / n1 - v3_dot(r0, r2) / n2) / (4.0 * core::f64::consts::PI * c2);
    [c[0] * k, c[1] * k, c[2] * k]
}

/// Fast 2-direction dual Biot-Savart for a trailing leg between fixed `anchor`
/// and moving `far = anchor - FAR * stream`. `sign = +1.0` for `seg(far, anchor)`,
/// `sign = -1.0` for `seg(anchor, far)`.
#[inline]
fn d2_trailing_leg(
    p: [f64; 3],
    anchor: [f64; 3],
    s: [Dual2; 3],
    sign: f64,
) -> [Dual2; 3] {
    const CORE: f64 = 1.0e-8;
    const FAR: f64 = 1.0e4;
    // r_anc = p - anchor (constant), r_far = r_anc + FAR * s, r_dir = anchor - far = FAR * s
    let ra = v3_sub(p, anchor);
    let na = v3_norm(ra);
    if na < CORE {
        return [Dual2::c(0.0); 3];
    }
    let rf = [
        s[0].scale(FAR).add(Dual2::c(ra[0])),
        s[1].scale(FAR).add(Dual2::c(ra[1])),
        s[2].scale(FAR).add(Dual2::c(ra[2])),
    ];
    let nf = rf[0].mul(rf[0]).add(rf[1].mul(rf[1])).add(rf[2].mul(rf[2])).sqrt();
    if nf.v < CORE {
        return [Dual2::c(0.0); 3];
    }
    // c = r_far x r_anc (for seg(far, anc)); for seg(anc, far) both c and r0 flip sign -> cancels!
    // Wait: seg(p1, p2) has c = r1 x r2 and r0 = p2 - p1.
    // For seg(far, anc): r1 = rf, r2 = ra, r0 = +FAR*s -> c = rf x ra = (FAR*s) x ra, dot(r0, r1)/n1 - dot(r0, r2)/n2.
    // For seg(anc, far): r1 = ra, r2 = rf, r0 = -FAR*s -> c = ra x rf = -(rf x ra),
    //   dot(r0, r1)/n1 - dot(r0, r2)/n2 = -(dot(FAR*s, ra)/na - dot(FAR*s, rf)/nf) = +(dot(FAR*s, rf)/nf - dot(FAR*s, ra)/na)!
    // So seg(anc, far) == -seg(far, anc) identically!
    let r0 = [s[0].scale(FAR), s[1].scale(FAR), s[2].scale(FAR)];
    let c = [
        r0[1].scale(ra[2]).sub(r0[2].scale(ra[1])),
        r0[2].scale(ra[0]).sub(r0[0].scale(ra[2])),
        r0[0].scale(ra[1]).sub(r0[1].scale(ra[0])),
    ];
    let c2 = c[0].mul(c[0]).add(c[1].mul(c[1])).add(c[2].mul(c[2]));
    if c2.v < CORE {
        return [Dual2::c(0.0); 3];
    }
    let d_far = r0[0].mul(rf[0]).add(r0[1].mul(rf[1])).add(r0[2].mul(rf[2]));
    let d_anc = r0[0].scale(ra[0]).add(r0[1].scale(ra[1])).add(r0[2].scale(ra[2]));
    let k = d_far
        .div(nf)
        .sub(d_anc.scale(1.0 / na))
        .div(c2.scale((4.0 * core::f64::consts::PI) * sign));
    [c[0].mul(k), c[1].mul(k), c[2].mul(k)]
}

fn vortex_velocity_with_stream_grad(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    stream: [f64; 3],
    e1: [f64; 3],
    e2: [f64; 3],
    include_bound: bool,
) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let s = [
        Dual2 {
            v: stream[0],
            d1: e1[0],
            d2: e2[0],
        },
        Dual2 {
            v: stream[1],
            d1: e1[1],
            d2: e2[1],
        },
        Dual2 {
            v: stream[2],
            d1: e1[2],
            d2: e2[2],
        },
    ];
    let v1 = d2_trailing_leg(p, a, s, 1.0);
    let v3 = d2_trailing_leg(p, b, s, -1.0);
    let mut sum = [v1[0].add(v3[0]), v1[1].add(v3[1]), v1[2].add(v3[2])];
    if include_bound {
        let v2 = f64_seg(p, a, b);
        sum[0].v += v2[0];
        sum[1].v += v2[1];
        sum[2].v += v2[2];
    }
    (
        [sum[0].v, sum[1].v, sum[2].v],
        [sum[0].d1, sum[1].d1, sum[2].d1],
        [sum[0].d2, sum[1].d2, sum[2].d2],
    )
}

/// 5-direction dual number for differentiating ground-image Biot-Savart vortex
/// kernels w.r.t. `(stream_e1, stream_e2, ground_g1, ground_g2, ground_offset)`.
#[derive(Clone, Copy)]
struct Dual5 {
    v: f64,
    d: [f64; 5],
}

impl Dual5 {
    #[inline]
    const fn c(v: f64) -> Self {
        Self { v, d: [0.0; 5] }
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self {
            v: self.v + o.v,
            d: core::array::from_fn(|i| self.d[i] + o.d[i]),
        }
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self {
            v: self.v - o.v,
            d: core::array::from_fn(|i| self.d[i] - o.d[i]),
        }
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self {
            v: self.v * o.v,
            d: core::array::from_fn(|i| self.v * o.d[i] + self.d[i] * o.v),
        }
    }

    #[inline]
    fn div(self, o: Self) -> Self {
        let inv2 = 1.0 / (o.v * o.v);
        Self {
            v: self.v / o.v,
            d: core::array::from_fn(|i| (self.d[i] * o.v - self.v * o.d[i]) * inv2),
        }
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        Self {
            v: self.v * s,
            d: core::array::from_fn(|i| self.d[i] * s),
        }
    }

    #[inline]
    fn sqrt(self) -> Self {
        let r = self.v.sqrt();
        if r > 0.0 {
            let f = 0.5 / r;
            Self {
                v: r,
                d: core::array::from_fn(|i| self.d[i] * f),
            }
        } else {
            Self::c(0.0)
        }
    }
}

#[inline]
fn d5_sub_const_p(p: [f64; 3], q: [Dual5; 3]) -> [Dual5; 3] {
    [
        Dual5::c(p[0]).sub(q[0]),
        Dual5::c(p[1]).sub(q[1]),
        Dual5::c(p[2]).sub(q[2]),
    ]
}

#[inline]
fn d5_dot(a: [Dual5; 3], b: [Dual5; 3]) -> Dual5 {
    a[0].mul(b[0]).add(a[1].mul(b[1])).add(a[2].mul(b[2]))
}

#[inline]
fn d5_cross(a: [Dual5; 3], b: [Dual5; 3]) -> [Dual5; 3] {
    [
        a[1].mul(b[2]).sub(a[2].mul(b[1])),
        a[2].mul(b[0]).sub(a[0].mul(b[2])),
        a[0].mul(b[1]).sub(a[1].mul(b[0])),
    ]
}

#[inline]
fn d5_seg(p: [f64; 3], p1: [Dual5; 3], p2: [Dual5; 3]) -> [Dual5; 3] {
    const CORE: f64 = 1.0e-8;
    let r1 = d5_sub_const_p(p, p1);
    let r2 = d5_sub_const_p(p, p2);
    let n1 = d5_dot(r1, r1).sqrt();
    let n2 = d5_dot(r2, r2).sqrt();
    let c = d5_cross(r1, r2);
    let c2 = d5_dot(c, c);
    if c2.v < CORE || n1.v < CORE || n2.v < CORE {
        return [Dual5::c(0.0); 3];
    }
    let r0 = [p2[0].sub(p1[0]), p2[1].sub(p1[1]), p2[2].sub(p1[2])];
    let k = d5_dot(r0, r1)
        .div(n1)
        .sub(d5_dot(r0, r2).div(n2))
        .div(c2.scale(4.0 * core::f64::consts::PI));
    [c[0].mul(k), c[1].mul(k), c[2].mul(k)]
}

#[inline]
fn d5_trailing_leg(
    p: [f64; 3],
    anchor: [Dual5; 3],
    ms: [Dual5; 3],
    sign: f64,
) -> [Dual5; 3] {
    const CORE: f64 = 1.0e-8;
    const FAR: f64 = 1.0e4;
    let ra = d5_sub_const_p(p, anchor);
    let na = d5_dot(ra, ra).sqrt();
    if na.v < CORE {
        return [Dual5::c(0.0); 3];
    }
    let r0 = [ms[0].scale(FAR), ms[1].scale(FAR), ms[2].scale(FAR)];
    let rf = [ra[0].add(r0[0]), ra[1].add(r0[1]), ra[2].add(r0[2])];
    let nf = d5_dot(rf, rf).sqrt();
    if nf.v < CORE {
        return [Dual5::c(0.0); 3];
    }
    let c = d5_cross(r0, ra);
    let c2 = d5_dot(c, c);
    if c2.v < CORE {
        return [Dual5::c(0.0); 3];
    }
    let k = d5_dot(r0, rf)
        .div(nf)
        .sub(d5_dot(r0, ra).div(na))
        .div(c2.scale((4.0 * core::f64::consts::PI) * sign));
    [c[0].mul(k), c[1].mul(k), c[2].mul(k)]
}

#[inline]
fn d5_mirror_point(pt: [f64; 3], n: [Dual5; 3], off: Dual5) -> [Dual5; 3] {
    let signed = n[0]
        .scale(pt[0])
        .add(n[1].scale(pt[1]))
        .add(n[2].scale(pt[2]))
        .sub(off);
    let two_s = signed.scale(2.0);
    [
        Dual5::c(pt[0]).sub(two_s.mul(n[0])),
        Dual5::c(pt[1]).sub(two_s.mul(n[1])),
        Dual5::c(pt[2]).sub(two_s.mul(n[2])),
    ]
}

/// Induced velocity and exact 5-direction gradient of the unit-strength IMAGE
/// horseshoe across `ground` w.r.t. `(stream_e1, stream_e2, ground_g1, ground_g2, offset_m)`.
fn image_horseshoe_velocity_with_grad(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    stream: [f64; 3],
    e1: [f64; 3],
    e2: [f64; 3],
    ground: GroundPlane,
    g1: [f64; 3],
    g2: [f64; 3],
) -> ([f64; 3], [[f64; 3]; 5]) {
    let s: [Dual5; 3] = core::array::from_fn(|c| Dual5 {
        v: stream[c],
        d: [e1[c], e2[c], 0.0, 0.0, 0.0],
    });
    let n: [Dual5; 3] = core::array::from_fn(|c| Dual5 {
        v: ground.normal[c],
        d: [0.0, 0.0, g1[c], g2[c], 0.0],
    });
    let off = Dual5 {
        v: ground.offset_m,
        d: [0.0, 0.0, 0.0, 0.0, 1.0],
    };
    let proj2 = d5_dot(n, s).scale(2.0);
    let ms = [
        s[0].sub(proj2.mul(n[0])),
        s[1].sub(proj2.mul(n[1])),
        s[2].sub(proj2.mul(n[2])),
    ];
    let a_img = d5_mirror_point(b, n, off);
    let b_img = d5_mirror_point(a, n, off);
    let v1 = d5_trailing_leg(p, a_img, ms, 1.0);
    let v2 = d5_seg(p, a_img, b_img);
    let v3 = d5_trailing_leg(p, b_img, ms, -1.0);
    let sum = [
        v1[0].add(v2[0]).add(v3[0]),
        v1[1].add(v2[1]).add(v3[1]),
        v1[2].add(v2[2]).add(v3[2]),
    ];
    let val = [sum[0].v, sum[1].v, sum[2].v];
    let grad = core::array::from_fn(|m| [sum[0].d[m], sum[1].d[m], sum[2].d[m]]);
    (val, grad)
}

const FLAT_PLATE_CD90: f64 = 1.98;

fn separated_weight_dual(alpha: Dual) -> (Dual, u8) {
    let mag = alpha.abs();
    if mag.v <= 0.30 {
        (Dual::c(0.0), 0)
    } else if mag.v < 0.45 {
        let t = mag.sub(Dual::c(0.30)).scale(1.0 / 0.15);
        let w = t.mul(t).mul(Dual::c(3.0).sub(t.scale(2.0)));
        (w, 1)
    } else {
        (Dual::c(1.0), 2)
    }
}

fn section_lift_dual(alpha: Dual, camber: f64) -> Dual {
    let (weight, regime) = separated_weight_dual(alpha);
    let attached = alpha.add(Dual::c(2.0 * camber)).scale(core::f64::consts::TAU);
    if regime == 0 {
        return attached;
    }
    let separated = alpha.sin().mul(alpha.cos()).scale(FLAT_PLATE_CD90);
    if regime == 2 {
        separated
    } else {
        attached
            .mul(Dual::c(1.0).sub(weight))
            .add(separated.mul(weight))
    }
}

fn section_profile_drag_dual(alpha: Dual, attached_cd: f64) -> Dual {
    let (weight, regime) = separated_weight_dual(alpha);
    if regime == 0 {
        return Dual::c(attached_cd);
    }
    let s = alpha.sin();
    let separated = s.mul(s).scale(FLAT_PLATE_CD90);
    if regime == 2 {
        separated
    } else {
        Dual::c(attached_cd)
            .mul(Dual::c(1.0).sub(weight))
            .add(separated.mul(weight))
    }
}

fn section_quarter_chord_moment_dual(alpha: Dual, camber: f64) -> Dual {
    let (weight, regime) = separated_weight_dual(alpha);
    let attached = Dual::c(-core::f64::consts::PI * camber);
    if regime == 0 {
        return attached;
    }
    let normal = alpha.sin().scale(FLAT_PLATE_CD90);
    let cp_offset = Dual::c(1.0).sub(alpha.cos()).scale(0.25);
    let separated = normal.mul(cp_offset).neg();
    if regime == 2 {
        separated
    } else {
        attached
            .mul(Dual::c(1.0).sub(weight))
            .add(separated.mul(weight))
    }
}

/// Dense partial-pivoting LU factorization for small coupled tangent matrices (~30x30).
#[derive(Debug, Clone)]
struct SmallLu {
    n: usize,
    lu: Vec<f64>,
    perm: Vec<usize>,
}

impl SmallLu {
    fn factor(mut a: Vec<f64>, n: usize) -> Result<Self, FlyerSystemError> {
        let mut perm: Vec<usize> = (0..n).collect();
        for k in 0..n {
            let mut piv = k;
            let mut best = a[perm[k] * n + k].abs();
            for r in (k + 1)..n {
                let mag = a[perm[r] * n + k].abs();
                if mag > best {
                    best = mag;
                    piv = r;
                }
            }
            if !best.is_finite() || best <= 1.0e-14 {
                return Err(FlyerSystemError::AeroRefusal(format!(
                    "coupled aero tangent matrix singular at pivot {k}"
                )));
            }
            perm.swap(k, piv);
            let pk = perm[k];
            let diag = a[pk * n + k];
            for r in (k + 1)..n {
                let pr = perm[r];
                let f = a[pr * n + k] / diag;
                a[pr * n + k] = f;
                for c in (k + 1)..n {
                    a[pr * n + c] -= f * a[pk * n + c];
                }
            }
        }
        Ok(Self { n, lu: a, perm })
    }

    fn solve(&self, rhs: &[f64], out: &mut [f64]) {
        let n = self.n;
        for r in 0..n {
            let pr = self.perm[r];
            let mut s = rhs[pr];
            for c in 0..r {
                s -= self.lu[pr * n + c] * out[c];
            }
            out[r] = s;
        }
        for r in (0..n).rev() {
            let pr = self.perm[r];
            let mut s = out[r];
            for c in (r + 1)..n {
                s -= self.lu[pr * n + c] * out[c];
            }
            out[r] = s / self.lu[pr * n + r];
        }
    }
}


// ============================================================================
// Component 1: FlyerAeroPropulsionComponent (real Weissinger VLM + BEMT + Warp)
// ============================================================================

/// State owned by [`FlyerAeroPropulsionComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct AeroPropulsionState {
    /// Shadow world NED CG position [m] tracked from `v_mid_world * dt`.
    pub pos_world_m: [f64; 3],
    /// Shadow body->world orientation tracked via `right_exp(omega_mid * dt)`.
    pub orientation: UnitQuaternion,
    /// Common twin-propeller shaft angular speed [rad/s] (stores `0.5 * I_rot * omega^2`).
    pub omega_prop_rad_s: f64,
    /// Diagnostic: last step body-up circulatory lift [N].
    pub last_lift_n: f64,
    /// Diagnostic: last step total aerodynamic drag [N].
    pub last_drag_n: f64,
    /// Diagnostic: last step combined twin-propeller thrust [N].
    pub last_thrust_n: f64,
    /// Diagnostic: last step airspeed magnitude [m/s].
    pub last_airspeed_mps: f64,
    /// Diagnostic: last step angle of attack [rad].
    pub last_alpha_rad: f64,
    /// Diagnostic: last step sideslip angle [rad].
    pub last_beta_rad: f64,
    /// Diagnostic: last step combined twin-propeller aerodynamic load torque [N*m].
    pub last_prop_torque_nm: f64,
    /// Diagnostic: whether the coupled `fs-flyer` Weissinger VLM + BEMT solver executed.
    pub used_weissinger_bemt: bool,
    /// Weight of the lattice solution against the fixed low-speed closure on the
    /// last step, 0 to 1.
    pub lattice_weight: f64,
    /// Canard deflection applied on the last step [rad], a command held at the stop.
    pub canard_applied_rad: f64,
    /// Wing-warp command applied on the last step [rad].
    pub warp_applied_rad: f64,
    /// Converged twin-propeller induced slipstream [m/s] from the previous step,
    /// used strictly as a fixed-point warm start for `GearedPropulsion::evaluate`.
    pub last_w_slip: Option<[f64; 2]>,
}

impl AeroPropulsionState {
    /// Construct initial aero/propulsion state aligned with `card`.
    ///
    /// # Errors
    /// Returns [`FlyerSystemError::RigidBody`] if initial pitch orientation fails.
    pub fn initial(card: &FlyerDynamicCard) -> Result<Self, FlyerSystemError> {
        let orientation =
            UnitQuaternion::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), card.initial_pitch_rad)
                .map_err(|e| FlyerSystemError::RigidBody(e.to_string()))?;
        Ok(Self {
            pos_world_m: card.initial_pos_world_m,
            orientation,
            omega_prop_rad_s: card.initial_omega_prop_rad_s,
            last_lift_n: 0.0,
            last_drag_n: 0.0,
            last_thrust_n: 0.0,
            last_airspeed_mps: v3_norm(v3_sub(card.initial_vel_world_mps, card.wind_world_mps)),
            last_alpha_rad: card.initial_pitch_rad,
            last_beta_rad: 0.0,
            last_prop_torque_nm: 0.0,
            used_weissinger_bemt: false,
            lattice_weight: 0.0,
            canard_applied_rad: card.initial_canard_rad,
            warp_applied_rad: 0.0,
            last_w_slip: None,
        })
    }

    /// Stored twin-propeller + chain rotational kinetic energy [J].
    #[must_use]
    pub fn stored_energy_j(&self, card: &FlyerDynamicCard) -> f64 {
        0.5 * card.prop_inertia_total_kg_m2 * self.omega_prop_rad_s * self.omega_prop_rad_s
    }
}

/// Exact bitwise cache key for [`FlyerAeroPropulsionComponent`]'s pure
/// single-slot base-evaluation & linearization memoization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AeroCacheKey {
    old_pos: [u64; 3],
    old_quat: [u64; 4],
    old_omega_prop: u64,
    old_w_slip: Option<[u64; 2]>,
    dt_s: u64,
    inputs: [u64; 13],
}

impl AeroCacheKey {
    #[inline]
    fn from_call(old: &AeroPropulsionState, dt_s: f64, inputs: &[f64]) -> Self {
        let q = old.orientation.components();
        Self {
            old_pos: [
                old.pos_world_m[0].to_bits(),
                old.pos_world_m[1].to_bits(),
                old.pos_world_m[2].to_bits(),
            ],
            old_quat: [q[0].to_bits(), q[1].to_bits(), q[2].to_bits(), q[3].to_bits()],
            old_omega_prop: old.omega_prop_rad_s.to_bits(),
            old_w_slip: old.last_w_slip.map(|w| [w[0].to_bits(), w[1].to_bits()]),
            dt_s: dt_s.to_bits(),
            inputs: core::array::from_fn(|i| inputs[i].to_bits()),
        }
    }
}

/// Converged nonlinear Weissinger + BEMT state retained for lazy exact-IFT
/// linearization on subsequent `PortTangent::jvp`/`vjp` calls at the same key.
#[derive(Debug, Clone)]
struct CachedWeissState {
    gamma: Vec<f64>,
    alpha_eff_rad: Vec<f64>,
    strip_velocity_mps: Vec<[f64; 3]>,
    w_slip: [f64; 2],
    thrust_n: [f64; 2],
    torque_nm: [f64; 2],
    prop_abs_omega: [f64; 2],
    freestream: [f64; 3],
    omega_mid_body: [f64; 3],
    rho: f64,
    ground: Option<GroundPlane>,
}

/// Pre-factored implicit-function-theorem linearization of the coupled
/// 28-strip nonlinear lifting-line + 2-disk BEMT equilibrium at one operating
/// point. Built lazily on the first `jvp`/`vjp` call at a key and reused across
/// all Newton Jacobian columns at that iterate.
#[derive(Debug, Clone)]
struct WeissLinearization {
    n_s: usize,
    n_modes: usize,
    stream: [f64; 3],
    vmag: f64,
    e1: [f64; 3],
    e2: [f64; 3],
    g1: [f64; 3],
    g2: [f64; 3],
    strip_gamma: Vec<f64>,
    ratios: Vec<Vec<f64>>,
    dr_dp: [Vec<Vec<f64>>; 5],
    d_vec: Vec<[f64; 3]>,
    w_vec: Vec<[f64; 3]>,
    dw_dp: [Vec<[f64; 3]>; 5],
    h_mat: [Vec<f64>; 2],
    dh_dp: [[f64; 2]; 5],
    dt_dv: [f64; 2],
    dq_dv: [f64; 2],
    dt_dom: [f64; 2],
    dq_dom: [f64; 2],
    c_v_disk: [f64; 2],
    inv_2rho_a: f64,
    cl_val: Vec<f64>,
    cl_prime: Vec<f64>,
    lu: SmallLu,
}

#[derive(Debug, Clone)]
struct CachedAeroBase {
    key: AeroCacheKey,
    w_weiss: f64,
    weiss: Option<CachedWeissState>,
    linearization: Option<Box<WeissLinearization>>,
}

/// Real `fs-flyer` aerodynamic & twin-propeller component on `fs_ports::component::Component`.
///
/// Port layout:
/// - `airframe_force` (`FlowIn`, width 3, `MechanicalForceVelocity`): `-v_mid_world` -> `+F_aero_world`
/// - `airframe_torque` (`FlowIn`, width 3, `RotationalTorqueAngularVelocity`): `-omega_mid_body` -> `+tau_aero_body`
/// - `wind_inflow` (`FlowIn`, width 3, `MechanicalForceVelocity`): `+v_wind_world` -> `+F_aero_world`
/// - `engine_drive` (`EffortIn`, width 1, `RotationalTorqueAngularVelocity`): `Q_drive_total_nm` -> `omega_prop_mid`
/// - `control` (`SignalIn`, width 2): `[delta_canard_rad, warp_cmd_rad]`
/// - `heat` (`EffortIn`, width 1, `Heat`): `T_amb_k` -> `-P_wake_heat_w`
///
/// Galilean power identity across `airframe_force` + `wind_inflow`:
/// `P_in = F_aero · (-v_mid) + F_aero · (+v_wind) = -F_aero · (v_mid - v_wind) = -F_aero · v_rel`.
#[derive(Debug)]
pub struct FlyerAeroPropulsionComponent {
    card: FlyerDynamicCard,
    design: OpenLoopDesign,
    assembly: GearedAssembly<2>,
    mounts: [PropellerMount; 2],
    panels: Vec<Panel>,
    base_strips: Vec<StripSpec>,
    properties: Vec<SectionProperties>,
    groups: Vec<InducedDragGroup>,
    rudder_strip_start: usize,
    sample_arms_m: Vec<[f64; 3]>,
    strip_frames: Vec<([f64; 3], [f64; 3], [f64; 3])>,
    strip_widths_m: Vec<f64>,
    strip_mids_m: Vec<[f64; 3]>,
    strip_arms_m: Vec<[f64; 3]>,
    disk_arms_m: [[f64; 3]; 2],
    strip_wash: Vec<[f64; 2]>,
    parasite_arm_m: [f64; 3],
    parasite_cda_eff: f64,
    warp_model: ReducedAeroelasticWarp,
    ports: [PortSpec; 6],
    cache: RefCell<Option<CachedAeroBase>>,
}

impl Clone for FlyerAeroPropulsionComponent {
    fn clone(&self) -> Self {
        Self {
            card: self.card.clone(),
            design: self.design.clone(),
            assembly: self.assembly.clone(),
            mounts: self.mounts,
            panels: self.panels.clone(),
            base_strips: self.base_strips.clone(),
            properties: self.properties.clone(),
            groups: self.groups.clone(),
            rudder_strip_start: self.rudder_strip_start,
            sample_arms_m: self.sample_arms_m.clone(),
            strip_frames: self.strip_frames.clone(),
            strip_widths_m: self.strip_widths_m.clone(),
            strip_mids_m: self.strip_mids_m.clone(),
            strip_arms_m: self.strip_arms_m.clone(),
            disk_arms_m: self.disk_arms_m,
            strip_wash: self.strip_wash.clone(),
            parasite_arm_m: self.parasite_arm_m,
            parasite_cda_eff: self.parasite_cda_eff,
            warp_model: self.warp_model.clone(),
            ports: self.ports.clone(),
            cache: RefCell::new(None),
        }
    }
}

fn build_geared_assembly(card: &FlyerDynamicCard, design: &OpenLoopDesign) -> GearedAssembly<2> {
    let (ixx, iyy, izz) = if card.mass_properties().is_ok() {
        (card.ixx_kg_m2, card.iyy_kg_m2, card.izz_kg_m2)
    } else {
        (FLYER_ROLL_INERTIA_KG_M2, IYY_KG_M2, 1_040.0)
    };
    let rotor_j = if card.prop_inertia_total_kg_m2.is_finite() && card.prop_inertia_total_kg_m2 > 0.0
    {
        0.5 * card.prop_inertia_total_kg_m2
    } else {
        1.45
    };
    GearedAssembly::new(
        design.gross_mass_kg,
        Mat3 {
            m: [ixx, 0.0, 0.0, 0.0, iyy, 0.0, 0.0, 0.0, izz],
        },
        [
            GearedRotor {
                axis_body: [1.0, 0.0, 0.0],
                axial_inertia_kgm2: rotor_j,
                ratio: 1.0,
            },
            GearedRotor {
                axis_body: [1.0, 0.0, 0.0],
                axial_inertia_kgm2: rotor_j,
                ratio: -1.0,
            },
        ],
    )
    .expect("Flyer geared assembly admits physical mass and counter-rotating rotors")
}

fn build_flyer_surfaces(
    design: &OpenLoopDesign,
    card: &FlyerDynamicCard,
) -> (
    Vec<Panel>,
    Vec<StripSpec>,
    Vec<SectionProperties>,
    Vec<InducedDragGroup>,
    usize,
) {
    let (mut panels, mut base_strips) = design
        .layout(0.0)
        .expect("wright_openloop_v1 four-plane layout admits");
    let ns_wing = design.n_span_wing;
    let wing_strips = 2 * ns_wing;
    let canard_per_plane = (base_strips.len() - wing_strips) / 2;
    let mut properties = Vec::with_capacity(base_strips.len() + 4);
    for s in 0..base_strips.len() {
        let (canard_gain, group) = if s < ns_wing {
            (0.0, 0)
        } else if s < wing_strips {
            (0.0, 1)
        } else if s < wing_strips + canard_per_plane {
            (1.0, 2)
        } else {
            (1.0, 3)
        };
        properties.push(SectionProperties {
            camber_ratio: design.camber_ratio,
            attached_cd: design.cd0_wing,
            canard_gain,
            induced_drag_group: group,
        });
    }
    let mut groups = vec![
        InducedDragGroup {
            span_m: design.wing_span_m,
            oswald_e: design.oswald_e,
        },
        InducedDragGroup {
            span_m: design.wing_span_m,
            oswald_e: design.oswald_e,
        },
        InducedDragGroup {
            span_m: design.canard_span_m,
            oswald_e: design.oswald_e,
        },
        InducedDragGroup {
            span_m: design.canard_span_m,
            oswald_e: design.oswald_e,
        },
    ];

    // Twin vertical movable rudders as SurfaceId::Vertical panels in their own
    // induced-drag groups. Directed span runs bottom-to-top (-z in FRD) so
    // SectionFrame::incidence_normal = chord x span = [1,0,0] x [0,0,-1] = [0,+1,0]:
    //   - positive sideslip (+v_lat) -> positive alpha_incident -> Fy < 0 -> Mz > 0 (weathercock)
    //   - positive yaw rate (+r) -> negative v_lat at aft arm -> Fy > 0 -> Mz < 0 (yaw damping)
    //   - positive warp (+delta_w) -> twist_rad = +slaving * delta_w -> Fy < 0 -> Mz > 0 (proverse)
    let rudder_strip_start = base_strips.len();
    let rudder_chord = if card.rudder_chord_m.is_finite() && card.rudder_chord_m > 0.0 {
        card.rudder_chord_m
    } else {
        0.4572
    };
    let rudder_area = if card.rudder_area_m2.is_finite() && card.rudder_area_m2 > 0.0 {
        card.rudder_area_m2
    } else {
        1.86
    };
    let rudder_arm = if card.rudder_arm_m.is_finite() {
        card.rudder_arm_m
    } else {
        -3.35
    };
    let rudder_z_center = if card.rudder_z_center_m.is_finite() {
        card.rudder_z_center_m
    } else {
        -0.945
    };
    let half_spacing = if card.rudder_half_spacing_m.is_finite() && card.rudder_half_spacing_m > 0.0
    {
        card.rudder_half_spacing_m
    } else {
        0.20
    };
    let rudder_span = (0.5 * rudder_area) / rudder_chord;
    let x_le = rudder_arm + 0.5 * rudder_chord;
    let x_qc = x_le - 0.25 * rudder_chord;
    let x_cp = x_le - 0.75 * rudder_chord;
    let n_span_rudder = 2_usize;
    let dz = rudder_span / n_span_rudder as f64;
    let z_bottom = rudder_z_center + 0.5 * rudder_span;

    for y_vane in [-half_spacing, half_spacing] {
        let group = groups.len();
        groups.push(InducedDragGroup {
            span_m: rudder_span,
            oswald_e: design.oswald_e,
        });
        for s in 0..n_span_rudder {
            let z_a = z_bottom - (s as f64) * dz;
            let z_b = z_bottom - ((s + 1) as f64) * dz;
            let z_mid = 0.5 * (z_a + z_b);
            let panel_idx = panels.len();
            panels.push(Panel {
                surface: SurfaceId::Vertical,
                a: [x_qc, y_vane, z_a],
                b: [x_qc, y_vane, z_b],
                ctrl: [x_cp, y_vane, z_mid],
                normal: [0.0, -1.0, 0.0],
                width_m: dz,
            });
            base_strips.push(StripSpec {
                panel_indices: vec![panel_idx],
                chord_m: rudder_chord,
                twist_rad: 0.0,
            });
            properties.push(SectionProperties {
                camber_ratio: 0.0,
                attached_cd: design.cd0_wing,
                canard_gain: 0.0,
                induced_drag_group: group,
            });
        }
    }

    (panels, base_strips, properties, groups, rudder_strip_start)
}

impl FlyerAeroPropulsionComponent {
    /// Construct the Wright Flyer aerodynamic & propulsion component wrapping
    /// `fs_flyer::aircraft::wright_openloop_v1()` on the framed spatial owner
    /// (`GearedPropulsion::new_spatial` + `LiftingSurfaces`) and
    /// `ReducedAeroelasticWarp::wright_v1()`.
    #[must_use]
    pub fn new(card: FlyerDynamicCard) -> Self {
        let design = wright_openloop_v1();
        let assembly = build_geared_assembly(&card, &design);
        let mounts = [
            PropellerMount {
                rotor_index: 0,
                handedness: PropellerHandedness::Positive,
                thrust_direction_body: [1.0, 0.0, 0.0],
            },
            PropellerMount {
                rotor_index: 1,
                handedness: PropellerHandedness::Negative,
                thrust_direction_body: [1.0, 0.0, 0.0],
            },
        ];
        let (panels, base_strips, properties, groups, rudder_strip_start) =
            build_flyer_surfaces(&design, &card);
        let disk_centers = [design.disks[0].center_m, design.disks[1].center_m];
        let disk_axes = DiskAxes::new([[1.0, 0.0, 0.0]; 2]).expect("axial disk axes");
        let mut sample_arms_m = Vec::with_capacity(base_strips.len() + 2);
        let mut strip_frames = Vec::with_capacity(base_strips.len());
        let mut strip_widths_m = Vec::with_capacity(base_strips.len());
        let mut strip_mids_m = Vec::with_capacity(base_strips.len());
        let mut strip_arms_m = Vec::with_capacity(base_strips.len());
        let mut strip_wash = Vec::with_capacity(base_strips.len());
        for strip in &base_strips {
            let front = &panels[strip.panel_indices[0]];
            let mid = [
                0.5 * (front.a[0] + front.b[0]),
                0.5 * (front.a[1] + front.b[1]),
                0.5 * (front.a[2] + front.b[2]),
            ];
            let arm = v3_sub(mid, design.cg_m);
            let seg = v3_sub(front.b, front.a);
            let width = v3_norm(seg);
            let span = v3_scale(seg, 1.0 / width);
            let fwd = v3_sub(mid, front.ctrl);
            let chord_raw = v3_sub(fwd, v3_scale(span, v3_dot(fwd, span)));
            let chord = v3_scale(chord_raw, 1.0 / v3_norm(chord_raw));
            let normal = v3_cross(chord, span);
            sample_arms_m.push(arm);
            strip_frames.push((chord, span, normal));
            strip_widths_m.push(width);
            strip_mids_m.push(mid);
            strip_arms_m.push(arm);
            strip_wash.push(
                disk_axes
                    .wash_factors(mid, disk_centers, design.rotor.radius_m)
                    .expect("spatial wash factors"),
            );
        }
        let disk_arms_m = [
            v3_sub(design.disks[0].center_m, design.cg_m),
            v3_sub(design.disks[1].center_m, design.cg_m),
        ];
        for arm in disk_arms_m {
            sample_arms_m.push(arm);
        }
        let base_cda: f64 = design
            .ledger
            .components
            .iter()
            .map(|c| c.area_m2 * c.cd)
            .sum();
        let parasite_cda_eff = base_cda + base_cda * design.ledger.unresolved_interference_frac;
        let parasite_arm_m = [0.0, 0.0, design.drag_z_m - design.cg_m[2]];
        let warp_model = ReducedAeroelasticWarp::wright_v1();
        let ports = [
            PortSpec::power(
                sid("airframe_force"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                nz(3),
            )
            .expect("aero.airframe_force"),
            PortSpec::power(
                sid("airframe_torque"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::FlowIn,
                nz(3),
            )
            .expect("aero.airframe_torque"),
            PortSpec::power(
                sid("wind_inflow"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                nz(3),
            )
            .expect("aero.wind_inflow"),
            PortSpec::power(
                sid("engine_drive"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::EffortIn,
                nz(1),
            )
            .expect("aero.engine_drive"),
            PortSpec::signal_in(sid("control"), nz(2)),
            PortSpec::heat(sid("heat"), PortRole::EffortIn).expect("aero.heat"),
        ];
        Self {
            card,
            design,
            assembly,
            mounts,
            panels,
            base_strips,
            properties,
            groups,
            rudder_strip_start,
            sample_arms_m,
            strip_frames,
            strip_widths_m,
            strip_mids_m,
            strip_arms_m,
            disk_arms_m,
            strip_wash,
            parasite_arm_m,
            parasite_cda_eff,
            warp_model,
            ports,
            cache: RefCell::new(None),
        }
    }

    /// Reference to the wrapped `fs-flyer` open-loop aerodynamic/propulsion design.
    #[must_use]
    pub fn design(&self) -> &OpenLoopDesign {
        &self.design
    }

    /// Compute the body-FRD certified flat ground plane (`z_world = 0`) at
    /// midpoint pose `(pos_mid, q_mid)` when `card.ground_effect` is enabled.
    ///
    /// For every state with `min_panel_clearance >= 0.30 m` (all rail and flight
    /// poses), the plane is bit-identical to the physical sand plane `z_world = 0`.
    /// When a panel nears/crosses `z_world = 0` on the skids (e.g., `wright_openloop_v1`
    /// lower canard at `z_panel - cg_z = 1.65 m > skid_drop_m = 1.35 m`), a C^1
    /// smooth floor holds a `0.20 m` vortex-image clearance below the lowest panel.
    fn ground_plane_for_state(&self, pos_mid: [f64; 3], q_mid: UnitQuaternion) -> Option<GroundPlane> {
        if !self.card.ground_effect {
            return None;
        }
        let n_body = from_vec3(q_mid.rotate_world_to_body(Vec3::new(0.0, 0.0, 1.0)));
        let raw_offset_m = v3_dot(n_body, self.design.cg_m) - pos_mid[2];
        let mut max_proj = f64::NEG_INFINITY;
        for p in &self.panels {
            max_proj = max_proj
                .max(v3_dot(n_body, p.a))
                .max(v3_dot(n_body, p.b))
                .max(v3_dot(n_body, p.ctrl));
        }
        let raw_clearance = raw_offset_m - max_proj;
        let eff_clearance =
            smooth_floor(raw_clearance, GROUND_CLEARANCE_FLOOR_M, GROUND_CLEARANCE_BAND_M);
        Some(GroundPlane {
            normal: n_body,
            offset_m: max_proj + eff_clearance,
            certificate_slope: 0.0,
            certificate_rms_m: 0.0,
        })
    }

    fn ground_plane_dual(
        &self,
        pos_mid_d: [Dual; 3],
        q_mid: [Dual; 4],
    ) -> Option<([Dual; 3], Dual)> {
        if !self.card.ground_effect {
            return None;
        }
        let n_body_d = dq_rotate_world_to_body(q_mid, d3_const([0.0, 0.0, 1.0]));
        let raw_offset_d = d3_dot(n_body_d, d3_const(self.design.cg_m)).sub(pos_mid_d[2]);
        let n_val = [n_body_d[0].v, n_body_d[1].v, n_body_d[2].v];
        let mut best_proj = f64::NEG_INFINITY;
        let mut best_pt = [0.0_f64; 3];
        for p in &self.panels {
            for pt in [p.a, p.b, p.ctrl] {
                let proj = v3_dot(n_val, pt);
                if proj > best_proj {
                    best_proj = proj;
                    best_pt = pt;
                }
            }
        }
        let max_proj_d = d3_dot(n_body_d, d3_const(best_pt));
        let raw_clr_d = raw_offset_d.sub(max_proj_d);
        let eff_clr_d =
            smooth_floor_dual(raw_clr_d, GROUND_CLEARANCE_FLOOR_M, GROUND_CLEARANCE_BAND_M);
        Some((n_body_d, max_proj_d.add(eff_clr_d)))
    }
}

impl Component for FlyerAeroPropulsionComponent {
    type State = AeroPropulsionState;
    type Error = FlyerSystemError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        Ok(state.stored_energy_j(&self.card))
    }

    fn propose(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        check_step_and_inputs(dt_s, inputs, cx)?;
        // Inputs layout (13 scalars):
        // [0..3]  airframe_force FlowIn:  -v_mid_world
        // [3..6]  airframe_torque FlowIn: -omega_mid_body
        // [6..9]  wind_inflow FlowIn:     +v_wind_world
        // [9]     engine_drive EffortIn:  Q_drive_total_nm
        // [10..12] control SignalIn:      [delta_canard_rad, warp_cmd_rad]
        // [12]    heat EffortIn:          T_amb_k
        let v_mid_world = [-inputs[0], -inputs[1], -inputs[2]];
        let omega_mid_body = [-inputs[3], -inputs[4], -inputs[5]];
        let v_wind_world = [inputs[6], inputs[7], inputs[8]];
        let q_drive_nm = inputs[9];
        let delta_canard_rad = inputs[10].clamp(-self.card.canard_stop_rad, self.card.canard_stop_rad);
        let warp_cmd_rad = inputs[11].clamp(-0.148, 0.148);
        let t_amb_k = inputs[12];
        if !(t_amb_k > 0.0) {
            return Err(FlyerSystemError::InvalidTemperature(t_amb_k));
        }

        let pos1 = v3_add(old.pos_world_m, v3_scale(v_mid_world, dt_s));
        let q_mid = old
            .orientation
            .right_exp(to_vec3(v3_scale(omega_mid_body, 0.5 * dt_s)))
            .map_err(|e| FlyerSystemError::RigidBody(e.to_string()))?;
        let q1 = old
            .orientation
            .right_exp(to_vec3(v3_scale(omega_mid_body, dt_s)))
            .map_err(|e| FlyerSystemError::RigidBody(e.to_string()))?;

        let v_rel_world = v3_sub(v_mid_world, v_wind_world);
        let v_rel_body = from_vec3(q_mid.rotate_world_to_body(to_vec3(v_rel_world)));
        let u = v_rel_body[0];
        let v_lat = v_rel_body[1];
        let w = v_rel_body[2];
        let v_xz = (u * u + w * w).sqrt();
        let v_air = (u * u + v_lat * v_lat + w * w).sqrt();
        let alpha = det::atan2(w, u);
        let beta = det::atan2(v_lat, v_xz.max(1.0e-6));

        let rho = self.card.rho_kg_m3;
        let i_rot = self.card.prop_inertia_total_kg_m2;
        let omega0 = old.omega_prop_rad_s.max(0.0);
        let p_rate = omega_mid_body[0];
        let q_pitch = omega_mid_body[1];
        let r_rate = omega_mid_body[2];
        let min_local_u = self.sample_arms_m.iter().fold(u, |acc, &arm| {
            let local_u = u + (q_pitch * arm[2] - r_rate * arm[1]);
            acc.min(local_u)
        });

        // Estimate midpoint propeller angular speed for aerodynamic evaluation
        let k_q_static = 0.088 * (rho / 1.294);
        let omega_guess = {
            // 1-step linearized predictor of I_rot*(om1-om0)/dt = q_drive - k_q*om_mid^2
            let q_est0 = k_q_static * omega0 * omega0;
            let om1_est = (omega0 + (dt_s / i_rot) * (q_drive_nm - q_est0)).max(0.0);
            0.5 * (omega0 + om1_est)
        };
        let min_prop_spin = omega_guess - p_rate.abs();

        // C^1 smoothstep weight into the fs-flyer Weissinger VLM + BEMT domain so Newton
        // never encounters a hard jump near stall, low airspeed, reversed strip inflow,
        // or fs-airscrew's pinned root-station stall-blend refusal slit near V/omega ~ 0.068.
        let w_v = smoothstep_range(v_xz, MIN_AERO_V_XZ_MPS, 2.4);
        let w_j = smoothstep_range(v_xz / omega_guess.max(1.0), 0.075, 0.090);
        let w_u = smoothstep_range(min_local_u, 0.6, 1.4);
        let w_a = 1.0 - smoothstep_range(alpha.abs(), 0.45, 0.54);
        let w_om = smoothstep_range(min_prop_spin, 10.8, 12.5)
            * (1.0 - smoothstep_range(omega_guess + p_rate.abs(), 114.0, 118.0));
        let w_p = 1.0 - smoothstep_range(p_rate.abs(), 2.0, 2.7);
        let w_q = 1.0 - smoothstep_range(q_pitch.abs(), 2.0, 2.7);
        let w_weiss = w_v * w_j * w_u * w_a * w_om * w_p * w_q;

        // Low-speed / engine-off / post-stall smooth closure (evaluated whenever w_weiss < 1.0)
        let eval_low_speed = || -> [f64; 10] {
            let q_v = 0.5 * rho * v_air;
            let fx_drag = -q_v * 3.8 * u;
            let fy_drag = -q_v * 6.0 * v_lat;
            let fz_drag = -q_v * 52.0 * w;
            let k_t_static = 0.34 * (rho / 1.294);
            let thrust = k_t_static * omega_guess * omega_guess;
            let q_prop = k_q_static * omega_guess * omega_guess;
            let fx = fx_drag + thrust;
            let drag_mag = (fx_drag * fx_drag + fy_drag * fy_drag + fz_drag * fz_drag).sqrt();
            let c_rot = rho * (v_air + 1.0);
            let [c_roll, c_pitch, c_yaw] = self.card.low_speed_rot_damping_m4;
            let mx = -c_roll * c_rot * omega_mid_body[0];
            let my = -c_pitch * c_rot * omega_mid_body[1];
            let mz = -c_yaw * c_rot * omega_mid_body[2];
            [
                fx, fy_drag, fz_drag, mx, my, mz, q_prop, -fz_drag, drag_mag, thrust,
            ]
        };

        let pos_mid = v3_scale(v3_add(old.pos_world_m, pos1), 0.5);
        let eval_weissinger = || -> Result<([f64; 10], CachedWeissState), FlyerSystemError> {
            let map_refusal =
                |e: fs_flyer::Refusal| FlyerSystemError::AeroRefusal(format!("{}: {}", e.code, e.message));
            let q_dyn = 0.5 * rho * v_air * v_air;

            // Step B + C: real aeroelastic wing-warping via ReducedAeroelasticWarp fed into
            // the 16 wing strips' StripSpec::twist_rad, and slaved twin vertical rudders
            // (SurfaceId::Vertical) deflected by rudder_warp_slaving_ratio * warp_cmd_rad.
            let mut strips = self.base_strips.clone();
            let loaded_twist = if warp_cmd_rad != 0.0 && q_dyn > 0.0 {
                match self.warp_model.evaluate(warp_cmd_rad, q_dyn, alpha) {
                    Ok(rep) => {
                        let wing_count = (2 * self.design.n_span_wing).min(rep.strips.len());
                        for s in 0..wing_count {
                            let st = rep.strips[s];
                            strips[s].twist_rad += st.commanded_rad * st.effectiveness;
                        }
                        warp_cmd_rad * rep.mean_effectiveness
                    }
                    Err(_) => 0.0,
                }
            } else {
                0.0
            };
            if self.card.rudder_linked && warp_cmd_rad != 0.0 {
                let rudder_twist = self.card.rudder_warp_slaving_ratio * warp_cmd_rad;
                for strip in &mut strips[self.rudder_strip_start..] {
                    strip.twist_rad += rudder_twist;
                }
            }

            let surfaces = LiftingSurfaces::new(
                &self.panels,
                &strips,
                &self.properties,
                &self.groups,
            )
            .map_err(map_refusal)?;
            let ground_plane = self.ground_plane_for_state(pos_mid, q_mid);
            let mut propulsion =
                GearedPropulsion::new_spatial(&self.design, &self.assembly, self.mounts)
                    .map_err(map_refusal)?
                    .with_lifting_surfaces(&surfaces)
                    .map_err(map_refusal)?;
            if let Some(ground) = ground_plane {
                propulsion = propulsion.with_ground_plane(ground).map_err(map_refusal)?;
            }
            let rigid = SixDofState {
                pos_m: pos_mid,
                vel_mps: v_mid_world,
                quat: q_mid.components(),
                omega_body: omega_mid_body,
            };
            let geared_state = self
                .assembly
                .state_from_speed(rigid, 0.0, omega_guess)
                .map_err(map_refusal)?;
            let eval = propulsion
                .evaluate(
                    &geared_state,
                    PropulsionInputs {
                        density_kg_m3: rho,
                        canard_rad: delta_canard_rad,
                        motor_nm: 0.0,
                        gravity_world_mps2: [0.0; 3],
                    },
                    &|_| Ok(v_wind_world),
                    old.last_w_slip,
                )
                .map_err(map_refusal)?;

            let [fx, fy, fz] = eval.aerodynamic_force_body_n;
            let [mx, my, mz_lattice] = eval.loads.carrier.moment_nm;

            let lift_n = eval
                .coupled
                .strip_velocity_mps
                .as_deref()
                .map_or(-fz, |local| {
                    let mut lift = 0.0;
                    for (s, strip) in strips.iter().enumerate() {
                        let v = local[s];
                        for &j in &strip.panel_indices {
                            let p = &self.panels[j];
                            let seg = v3_sub(p.b, p.a);
                            let vz = v[0] * seg[1] - v[1] * seg[0];
                            lift -= rho * eval.coupled.gamma[j] * vz;
                        }
                    }
                    lift
                });
            let thrust_total = eval.coupled.thrust_n[0] + eval.coupled.thrust_n[1];
            let f_aero_only = [fx - thrust_total, fy, fz];
            let drag_n = if v_air > 0.0 {
                (-v3_dot(f_aero_only, v_rel_body) / v_air).max(0.0)
            } else {
                0.0
            };

            // All lateral & directional loads (sideforce, roll from warp, roll damping,
            // rudder yaw, weathercock, yaw damping) come directly from the framed spatial
            // lattice + parasite ledger. Only the declared first-order differential
            // induced-drag yaw bundle (not resolved by CG-lumped InducedDragGroup) is added.
            let q_ratio = q_dyn / REF_DYNAMIC_PRESSURE_PA;
            let n_induced = q_ratio * self.card.induced_yaw_nm_per_rad_at_ref_q * loaded_twist;
            let mz = mz_lattice + n_induced;

            let q_prop = (eval.coupled.torque_nm[0] + eval.coupled.torque_nm[1]).max(0.0);
            let strip_velocity_mps = eval.coupled.strip_velocity_mps.unwrap_or_default();
            let cached_weiss = CachedWeissState {
                gamma: eval.coupled.gamma,
                alpha_eff_rad: eval.coupled.strip_alpha_eff_rad,
                strip_velocity_mps,
                w_slip: eval.coupled.w_slip,
                thrust_n: eval.coupled.thrust_n,
                torque_nm: eval.coupled.torque_nm,
                prop_abs_omega: eval.propeller_absolute_speed_rad_s,
                freestream: v_rel_body,
                omega_mid_body,
                rho,
                ground: ground_plane,
            };
            Ok((
                [
                    fx,
                    fy,
                    fz,
                    mx,
                    my,
                    mz,
                    q_prop,
                    lift_n,
                    drag_n,
                    thrust_total,
                ],
                cached_weiss,
            ))
        };

        let (vals, used_weissinger, next_w_slip, weiss_state) = if w_weiss >= 1.0 - 1.0e-12 {
            let (hi, ws) = eval_weissinger()?;
            let w_slip = ws.w_slip;
            (hi, true, Some(w_slip), Some(ws))
        } else if w_weiss <= 1.0e-12 {
            (eval_low_speed(), false, None, None)
        } else {
            let (hi, ws) = eval_weissinger()?;
            let w_slip = ws.w_slip;
            let lo = eval_low_speed();
            let mut blended = [0.0_f64; 10];
            for i in 0..10 {
                blended[i] = w_weiss * hi[i] + (1.0 - w_weiss) * lo[i];
            }
            (blended, true, Some(w_slip), Some(ws))
        };

        let [
            fx_body,
            fy_body,
            fz_body,
            mx_body,
            my_body,
            mz_body,
            q_prop_total,
            lift_n,
            drag_n,
            thrust_n,
        ] = vals;

        // Exact midpoint propeller shaft energy update:
        //   0.5 * I_rot * (omega1^2 - omega0^2) == (q_drive_nm - q_prop_eff) * omega_prop_mid * dt
        let raw_omega1 = omega0 + (dt_s / i_rot) * (q_drive_nm - q_prop_total);
        let (omega1, q_prop_eff) = if raw_omega1 >= 0.0 {
            (raw_omega1, q_prop_total)
        } else {
            (0.0, q_drive_nm + i_rot * omega0 / dt_s)
        };
        let omega_prop_mid = 0.5 * (omega0 + omega1);
        let stored_before = old.stored_energy_j(&self.card);
        let stored_after = 0.5 * i_rot * omega1 * omega1;
        let stored_change_j = stored_after - stored_before;

        // Rotate body-frame aero + thrust force to world NED frame at midpoint attitude
        let f_aero_world = from_vec3(q_mid.rotate_body_to_world(Vec3::new(fx_body, fy_body, fz_body)));
        let tau_aero_body = [mx_body, my_body, mz_body];

        // Exact First- & Second-Law wake + propeller slipstream dissipation:
        //   P_ports_in = F_aero · (-v_mid) + tau_aero · (-omega_mid) + F_aero · (+v_wind) + Q_drive * omega_prop_mid
        //              = Q_drive * omega_prop_mid - F_aero · v_rel - tau_aero · omega_mid
        //   P_diss     = P_ports_in - stored_change_j / dt_s
        //              = q_prop_eff * omega_prop_mid - F_aero · v_rel - tau_aero · omega_mid
        let p_ports_in =
            q_drive_nm * omega_prop_mid - v3_dot(f_aero_world, v_rel_world) - v3_dot(tau_aero_body, omega_mid_body);
        let p_diss_raw = p_ports_in - stored_change_j / dt_s;
        let power_scale = (q_drive_nm * omega_prop_mid).abs()
            + (v3_norm(f_aero_world) * v3_norm(v_rel_world))
            + (v3_norm(tau_aero_body) * v3_norm(omega_mid_body))
            + (stored_before.max(stored_after) / dt_s)
            + 1.0;
        if p_diss_raw < -1.0e-7 * power_scale {
            return Err(FlyerSystemError::SecondLawViolation { power_w: p_diss_raw });
        }
        let p_diss = p_diss_raw.max(0.0);
        let dissipated_j = p_diss * dt_s;
        let q_heat = -p_diss;

        // Populate outputs (11 scalars):
        // [0..3]  airframe_force effort:  +F_aero_world
        // [3..6]  airframe_torque effort: +tau_aero_body
        // [6..9]  wind_inflow effort:     +F_aero_world
        // [9]     engine_drive flow:      omega_prop_mid
        // [10]    heat flow:              -p_diss
        outputs[0..3].copy_from_slice(&f_aero_world);
        outputs[3..6].copy_from_slice(&tau_aero_body);
        outputs[6..9].copy_from_slice(&f_aero_world);
        outputs[9] = omega_prop_mid;
        outputs[10] = q_heat;

        *new = AeroPropulsionState {
            pos_world_m: pos1,
            orientation: q1,
            omega_prop_rad_s: omega1,
            last_lift_n: lift_n,
            last_drag_n: drag_n,
            last_thrust_n: thrust_n,
            last_airspeed_mps: v_air,
            last_alpha_rad: alpha,
            last_beta_rad: beta,
            last_prop_torque_nm: q_prop_eff,
            used_weissinger_bemt: used_weissinger,
            lattice_weight: w_weiss,
            canard_applied_rad: delta_canard_rad,
            warp_applied_rad: warp_cmd_rad,
            last_w_slip: next_w_slip,
        };

        // Pure single-slot memoization keyed on the exact input/state bits so
        // subsequent PortTangent calls at the identical iterate reuse this
        // converged nonlinear state without altering any bit of `propose`.
        *self.cache.borrow_mut() = Some(CachedAeroBase {
            key: AeroCacheKey::from_call(old, dt_s, inputs),
            w_weiss,
            weiss: weiss_state,
            linearization: None,
        });

        let scale_j = stored_before
            + stored_after
            + dissipated_j
            + (v3_norm(f_aero_world) * (v3_norm(v_mid_world) + v3_norm(v_wind_world)) * dt_s)
            + (v3_norm(tau_aero_body) * v3_norm(omega_mid_body) * dt_s)
            + (q_drive_nm * omega_prop_mid * dt_s).abs()
            + 1.0;

        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: dissipated_j / t_amb_k,
            energy_tolerance_j: 512.0 * f64::EPSILON * scale_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl FlyerAeroPropulsionComponent {
    fn build_weiss_linearization(
        &self,
        ws: &CachedWeissState,
    ) -> Result<WeissLinearization, FlyerSystemError> {
        let n_s = self.base_strips.len();
        let n = n_s + 2;
        let freestream = ws.freestream;
        let vmag = v3_norm(freestream);
        let stream = v3_scale(freestream, 1.0 / vmag);
        let ref_axis = if stream[2].abs() < 0.9 {
            [0.0, 0.0, 1.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let e1_raw = v3_cross(stream, ref_axis);
        let e1 = v3_scale(e1_raw, 1.0 / v3_norm(e1_raw));
        let e2 = v3_cross(stream, e1);

        let (n_modes, g1, g2) = if let Some(ground) = ws.ground {
            let gn = ground.normal;
            let g_ref = if gn[0].abs() < 0.9 {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            let g1_raw = v3_cross(gn, g_ref);
            let g1 = v3_scale(g1_raw, 1.0 / v3_norm(g1_raw));
            let g2 = v3_cross(gn, g1);
            (5_usize, g1, g2)
        } else {
            (2_usize, [0.0; 3], [0.0; 3])
        };

        let n_p = self.panels.len();
        // Differentiate the linear chord-row split `ratios(stream, ground)` along
        // the 2-D stream tangent plane `(e1, e2)` and (when ground effect is active)
        // the 3-D ground-plane tangent `(g1, g2, offset_m)`.
        let mut a_mat = vec![0.0_f64; n_p * n_p];
        let mut da_m: [Vec<f64>; 5] = core::array::from_fn(|m| {
            if m < n_modes {
                vec![0.0_f64; n_p * n_p]
            } else {
                Vec::new()
            }
        });
        let mut b0 = vec![0.0_f64; n_p];
        let mut db1 = vec![0.0_f64; n_p];
        let mut db2 = vec![0.0_f64; n_p];
        for i in 0..n_p {
            let pi = &self.panels[i];
            for j in 0..n_p {
                let pj = &self.panels[j];
                let (mut vel, dv1, dv2) =
                    vortex_velocity_with_stream_grad(pi.ctrl, pj.a, pj.b, stream, e1, e2, true);
                let mut dv = [dv1, dv2, [0.0; 3], [0.0; 3], [0.0; 3]];
                if let Some(ground) = ws.ground {
                    let (v_img, dv_img) = image_horseshoe_velocity_with_grad(
                        pi.ctrl, pj.a, pj.b, stream, e1, e2, ground, g1, g2,
                    );
                    vel = v3_add(vel, v_img);
                    for m in 0..5 {
                        dv[m] = v3_add(dv[m], dv_img[m]);
                    }
                }
                a_mat[i * n_p + j] = v3_dot(vel, pi.normal);
                for m in 0..n_modes {
                    da_m[m][i * n_p + j] = v3_dot(dv[m], pi.normal);
                }
            }
            b0[i] = -v3_dot(stream, pi.normal);
            db1[i] = -v3_dot(e1, pi.normal);
            db2[i] = -v3_dot(e2, pi.normal);
        }
        let a_lu = SmallLu::factor(a_mat, n_p)?;
        let mut g_lin = vec![0.0_f64; n_p];
        a_lu.solve(&b0, &mut g_lin);
        let mut dg_m: [Vec<f64>; 5] = core::array::from_fn(|m| {
            if m < n_modes {
                vec![0.0_f64; n_p]
            } else {
                Vec::new()
            }
        });
        let mut rhs_lin = vec![0.0_f64; n_p];
        for m in 0..n_modes {
            for i in 0..n_p {
                let mut s = match m {
                    0 => db1[i],
                    1 => db2[i],
                    _ => 0.0,
                };
                for j in 0..n_p {
                    s -= da_m[m][i * n_p + j] * g_lin[j];
                }
                rhs_lin[i] = s;
            }
            a_lu.solve(&rhs_lin, &mut dg_m[m]);
        }

        let mut strip_gamma: Vec<f64> = Vec::with_capacity(n_s);
        let mut ratios: Vec<Vec<f64>> = Vec::with_capacity(n_s);
        let mut dr_dp: [Vec<Vec<f64>>; 5] = core::array::from_fn(|m| {
            if m < n_modes {
                Vec::with_capacity(n_s)
            } else {
                Vec::new()
            }
        });
        for strip in &self.base_strips {
            let g_nl: f64 = strip.panel_indices.iter().map(|&j| ws.gamma[j]).sum();
            strip_gamma.push(g_nl);
            let total: f64 = strip.panel_indices.iter().map(|&j| g_lin[j]).sum();
            if total.abs() > 1.0e-14 && strip.panel_indices.len() > 1 {
                let r: Vec<f64> = strip
                    .panel_indices
                    .iter()
                    .map(|&j| g_lin[j] / total)
                    .collect();
                for m in 0..n_modes {
                    let dt_m: f64 = strip.panel_indices.iter().map(|&j| dg_m[m][j]).sum();
                    let d_m: Vec<f64> = strip
                        .panel_indices
                        .iter()
                        .enumerate()
                        .map(|(k, &j)| (dg_m[m][j] - r[k] * dt_m) / total)
                        .collect();
                    dr_dp[m].push(d_m);
                }
                ratios.push(r);
            } else {
                let row_len = strip.panel_indices.len();
                ratios.push(vec![1.0 / row_len as f64; row_len]);
                for m in 0..n_modes {
                    dr_dp[m].push(vec![0.0; row_len]);
                }
            }
        }

        let mut d_vec = vec![[0.0_f64; 3]; n_s * n_s];
        let mut w_vec = vec![[0.0_f64; 3]; n_s];
        let mut dw_dp: [Vec<[f64; 3]>; 5] = core::array::from_fn(|m| {
            if m < n_modes {
                vec![[0.0_f64; 3]; n_s]
            } else {
                Vec::new()
            }
        });
        for s in 0..n_s {
            let mid = self.strip_mids_m[s];
            for t in 0..n_s {
                let mut cell = [0.0_f64; 3];
                let gt = strip_gamma[t];
                for (row_k, &j) in self.base_strips[t].panel_indices.iter().enumerate() {
                    let p = &self.panels[j];
                    let (mut vel, dv1, dv2) =
                        vortex_velocity_with_stream_grad(mid, p.a, p.b, stream, e1, e2, false);
                    let mut dv = [dv1, dv2, [0.0; 3], [0.0; 3], [0.0; 3]];
                    if let Some(ground) = ws.ground {
                        let (v_img, dv_img) = image_horseshoe_velocity_with_grad(
                            mid, p.a, p.b, stream, e1, e2, ground, g1, g2,
                        );
                        vel = v3_add(vel, v_img);
                        for m in 0..5 {
                            dv[m] = v3_add(dv[m], dv_img[m]);
                        }
                    }
                    let rk = ratios[t][row_k];
                    let gj = ws.gamma[j];
                    for c in 0..3 {
                        cell[c] += vel[c] * rk;
                        w_vec[s][c] += vel[c] * gj;
                    }
                    for m in 0..n_modes {
                        let dr_m = gt * dr_dp[m][t][row_k];
                        for c in 0..3 {
                            dw_dp[m][s][c] += dv[m][c] * gj + vel[c] * dr_m;
                        }
                    }
                }
                d_vec[s * n_s + t] = cell;
            }
        }

        let mut h_mat = [vec![0.0_f64; n_s], vec![0.0_f64; n_s]];
        let mut dh_dp = [[0.0_f64; 2]; 5];
        let mut v_disk = [0.0_f64; 2];
        for k in 0..2 {
            let center = self.design.disks[k].center_m;
            let mut v_wing_x = 0.0_f64;
            for t in 0..n_s {
                let mut cell_x = 0.0_f64;
                let gt = strip_gamma[t];
                for (row_k, &j) in self.base_strips[t].panel_indices.iter().enumerate() {
                    let p = &self.panels[j];
                    let (mut vel, dv1, dv2) =
                        vortex_velocity_with_stream_grad(center, p.a, p.b, stream, e1, e2, true);
                    let mut dv = [dv1, dv2, [0.0; 3], [0.0; 3], [0.0; 3]];
                    if let Some(ground) = ws.ground {
                        let (v_img, dv_img) = image_horseshoe_velocity_with_grad(
                            center, p.a, p.b, stream, e1, e2, ground, g1, g2,
                        );
                        vel = v3_add(vel, v_img);
                        for m in 0..5 {
                            dv[m] = v3_add(dv[m], dv_img[m]);
                        }
                    }
                    cell_x += vel[0] * ratios[t][row_k];
                    let gj = ws.gamma[j];
                    v_wing_x += vel[0] * gj;
                    for m in 0..n_modes {
                        dh_dp[m][k] += dv[m][0] * gj + vel[0] * (gt * dr_dp[m][t][row_k]);
                    }
                }
                h_mat[k][t] = cell_x;
            }
            let v_inc_disk = v3_add(freestream, v3_cross(ws.omega_mid_body, self.disk_arms_m[k]));
            v_disk[k] = v_inc_disk[0] + v_wing_x;
        }

        let om_disk = [ws.prop_abs_omega[0], -ws.prop_abs_omega[1]];
        let mut dt_dv = [0.0_f64; 2];
        let mut dq_dv = [0.0_f64; 2];
        let mut dt_dom = [0.0_f64; 2];
        let mut dq_dom = [0.0_f64; 2];
        let map_bemt = |e: fs_airscrew::Refusal| {
            FlyerSystemError::AeroRefusal(format!("{}: {}", e.code, e.message))
        };
        for k in 0..2 {
            if k == 1
                && v_disk[1].to_bits() == v_disk[0].to_bits()
                && om_disk[1].to_bits() == om_disk[0].to_bits()
            {
                dt_dv[1] = dt_dv[0];
                dq_dv[1] = dq_dv[0];
                dt_dom[1] = dt_dom[0];
                dq_dom[1] = dq_dom[0];
                continue;
            }
            // 1-sided forward difference anchored at the already-converged BEMT point
            // halves BEMT evaluations in tangent assembly while retaining O(1e-5) slope accuracy.
            let hv = (1.0e-5 * v_disk[k].abs().max(1.0)).min(0.25 * v_disk[k].abs().max(1.0e-3));
            let hom = (1.0e-5 * om_disk[k].abs().max(1.0)).min(0.25 * om_disk[k].abs().max(1.0e-3));
            let vp = bemt_solve(&self.design.rotor, ws.rho, v_disk[k] + hv, om_disk[k])
                .map_err(map_bemt)?;
            dt_dv[k] = (vp.thrust_n - ws.thrust_n[k]) / hv;
            dq_dv[k] = (vp.torque_nm - ws.torque_nm[k]) / hv;

            let op = bemt_solve(&self.design.rotor, ws.rho, v_disk[k], om_disk[k] + hom)
                .map_err(map_bemt)?;
            dt_dom[k] = (op.thrust_n - ws.thrust_n[k]) / hom;
            dq_dom[k] = (op.torque_nm - ws.torque_nm[k]) / hom;
        }

        let disk_area =
            core::f64::consts::PI * self.design.rotor.radius_m * self.design.rotor.radius_m;
        let inv_2rho_a = 1.0 / (2.0 * ws.rho * disk_area);
        let mut mat = vec![0.0_f64; n * n];
        let mut cl_val = Vec::with_capacity(n_s);
        let mut cl_prime = Vec::with_capacity(n_s);

        for s in 0..n_s {
            let (chord_u, _span_u, norm_u) = self.strip_frames[s];
            let v_s = ws.strip_velocity_mps[s];
            let uc = v3_dot(v_s, chord_u);
            let un = v3_dot(v_s, norm_u);
            let vs2 = uc * uc + un * un;
            let vs = vs2.sqrt();
            let n_inc = [
                (uc * norm_u[0] - un * chord_u[0]) / vs,
                (uc * norm_u[1] - un * chord_u[1]) / vs,
                (uc * norm_u[2] - un * chord_u[2]) / vs,
            ];
            let cl_d = section_lift_dual(
                Dual::var(ws.alpha_eff_rad[s], 1.0),
                self.properties[s].camber_ratio,
            );
            cl_val.push(cl_d.v);
            cl_prime.push(cl_d.d);
            let c_m = self.base_strips[s].chord_m;
            let wc = v3_dot(w_vec[s], chord_u);
            let wn = v3_dot(w_vec[s], norm_u);
            let num = uc * wn - un * wc;

            for t in 0..n_s {
                let diag = if s == t { 1.0 } else { 0.0 };
                mat[s * n + t] = diag + 0.5 * c_m * cl_d.d * v3_dot(d_vec[s * n_s + t], n_inc);
            }
            for k in 0..2 {
                let dv = [self.strip_wash[s][k], 0.0, 0.0];
                let duc = v3_dot(dv, chord_u);
                let dun = v3_dot(dv, norm_u);
                let dvs = (uc * duc + un * dun) / vs;
                let d_alpha_inc = (uc * dun - un * duc) / vs2;
                let d_num = duc * wn - dun * wc;
                let d_w_over_v =
                    (d_num * vs2 - num * 2.0 * (uc * duc + un * dun)) / (vs2 * vs2);
                mat[s * n + n_s + k] = 0.5 * c_m * cl_d.v * dvs
                    + 0.5 * vs * c_m * cl_d.d * (d_alpha_inc + d_w_over_v);
            }
        }

        let mut c_v_disk = [0.0_f64; 2];
        for k in 0..2 {
            let xk = ws.w_slip[k];
            let cv = xk - inv_2rho_a * dt_dv[k];
            c_v_disk[k] = cv;
            let row = n_s + k;
            for t in 0..n_s {
                mat[row * n + t] = cv * h_mat[k][t];
            }
            mat[row * n + n_s + k] = v_disk[k] + 2.0 * xk;
        }

        let lu = SmallLu::factor(mat, n)?;
        Ok(WeissLinearization {
            n_s,
            n_modes,
            stream,
            vmag,
            e1,
            e2,
            g1,
            g2,
            strip_gamma,
            ratios,
            dr_dp,
            d_vec,
            w_vec,
            dw_dp,
            h_mat,
            dh_dp,
            dt_dv,
            dq_dv,
            dt_dom,
            dq_dom,
            c_v_disk,
            inv_2rho_a,
            cl_val,
            cl_prime,
            lu,
        })
    }

    fn ensure_cache_and_linearization(
        &self,
        old: &AeroPropulsionState,
        dt_s: f64,
        inputs: &[f64],
        cx: &Cx<'_>,
    ) -> Result<(), FlyerSystemError> {
        let key = AeroCacheKey::from_call(old, dt_s, inputs);
        let hit = self
            .cache
            .borrow()
            .as_ref()
            .is_some_and(|entry| entry.key == key);
        if !hit {
            let mut dummy_new = old.clone();
            let mut dummy_out = [0.0_f64; 11];
            let _ = self.propose(old, dt_s, inputs, &mut dummy_new, &mut dummy_out, cx)?;
        }
        let mut borrow = self.cache.borrow_mut();
        let entry = borrow
            .as_mut()
            .expect("propose populated AeroPropulsion cache");
        if entry.w_weiss > 1.0e-12 && entry.linearization.is_none() {
            let ws = entry
                .weiss
                .as_ref()
                .expect("cached Weissinger state present when w_weiss > 1e-12");
            let lin = self.build_weiss_linearization(ws)?;
            entry.linearization = Some(Box::new(lin));
        }
        Ok(())
    }

    fn eval_jvp_cached(
        &self,
        cached: &CachedAeroBase,
        old: &AeroPropulsionState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
    ) {
        let v_mid_w = [
            Dual::var(-inputs[0], -d_inputs[0]),
            Dual::var(-inputs[1], -d_inputs[1]),
            Dual::var(-inputs[2], -d_inputs[2]),
        ];
        let omega_mid_b = [
            Dual::var(-inputs[3], -d_inputs[3]),
            Dual::var(-inputs[4], -d_inputs[4]),
            Dual::var(-inputs[5], -d_inputs[5]),
        ];
        let v_wind_w = [
            Dual::var(inputs[6], d_inputs[6]),
            Dual::var(inputs[7], d_inputs[7]),
            Dual::var(inputs[8], d_inputs[8]),
        ];
        let q_drive = Dual::var(inputs[9], d_inputs[9]);
        let delta_canard = Dual::var(inputs[10], d_inputs[10])
            .clamp_const(-self.card.canard_stop_rad, self.card.canard_stop_rad);
        let warp_cmd = Dual::var(inputs[11], d_inputs[11]).clamp_const(-0.148, 0.148);

        let q_mid = dq_right_exp(old.orientation, d3_scale_f(omega_mid_b, 0.5 * dt_s));
        let v_rel_w = d3_sub(v_mid_w, v_wind_w);
        let v_rel_b = dq_rotate_world_to_body(q_mid, v_rel_w);
        let u = v_rel_b[0];
        let v_lat = v_rel_b[1];
        let w = v_rel_b[2];
        let v_xz = u.mul(u).add(w.mul(w)).sqrt();
        let v_air = d3_norm(v_rel_b);
        let alpha = Dual::atan2(w, u);

        let rho = self.card.rho_kg_m3;
        let i_rot = self.card.prop_inertia_total_kg_m2;
        let omega0 = old.omega_prop_rad_s.max(0.0);
        let p_rate = omega_mid_b[0];
        let q_pitch = omega_mid_b[1];
        let r_rate = omega_mid_b[2];

        let mut min_local_u = u;
        for &arm in &self.sample_arms_m {
            let local_u = u.add(q_pitch.scale(arm[2]).sub(r_rate.scale(arm[1])));
            min_local_u = min_local_u.min_dual(local_u);
        }

        let k_q_static = 0.088 * (rho / 1.294);
        let q_est0 = k_q_static * omega0 * omega0;
        let om1_est = Dual::c(omega0)
            .add(q_drive.sub(Dual::c(q_est0)).scale(dt_s / i_rot))
            .max_zero();
        let omega_guess = Dual::c(omega0).add(om1_est).scale(0.5);
        let min_prop_spin = omega_guess.sub(p_rate.abs());

        let w_v = smoothstep_range_dual(v_xz, MIN_AERO_V_XZ_MPS, 2.4);
        let om_denom = if omega_guess.v >= 1.0 {
            omega_guess
        } else {
            Dual::c(1.0)
        };
        let w_j = smoothstep_range_dual(v_xz.div(om_denom), 0.075, 0.090);
        let w_u = smoothstep_range_dual(min_local_u, 0.6, 1.4);
        let w_a = Dual::c(1.0).sub(smoothstep_range_dual(alpha.abs(), 0.45, 0.54));
        let w_om = smoothstep_range_dual(min_prop_spin, 10.8, 12.5).mul(
            Dual::c(1.0).sub(smoothstep_range_dual(
                omega_guess.add(p_rate.abs()),
                114.0,
                118.0,
            )),
        );
        let w_p = Dual::c(1.0).sub(smoothstep_range_dual(p_rate.abs(), 2.0, 2.7));
        let w_q = Dual::c(1.0).sub(smoothstep_range_dual(q_pitch.abs(), 2.0, 2.7));
        let w_weiss = w_v.mul(w_j).mul(w_u).mul(w_a).mul(w_om).mul(w_p).mul(w_q);

        let eval_low_speed_dual = || -> [Dual; 7] {
            let q_v = v_air.scale(0.5 * rho);
            let fx_drag = q_v.mul(u).scale(-3.8);
            let fy_drag = q_v.mul(v_lat).scale(-6.0);
            let fz_drag = q_v.mul(w).scale(-52.0);
            let k_t_static = 0.34 * (rho / 1.294);
            let om2 = omega_guess.mul(omega_guess);
            let thrust = om2.scale(k_t_static);
            let q_prop = om2.scale(k_q_static);
            let fx = fx_drag.add(thrust);
            let c_rot = v_air.add(Dual::c(1.0)).scale(rho);
            let [c_roll, c_pitch, c_yaw] = self.card.low_speed_rot_damping_m4;
            let mx = c_rot.mul(omega_mid_b[0]).scale(-c_roll);
            let my = c_rot.mul(omega_mid_b[1]).scale(-c_pitch);
            let mz = c_rot.mul(omega_mid_b[2]).scale(-c_yaw);
            [fx, fy_drag, fz_drag, mx, my, mz, q_prop]
        };

        let eval_weiss_dual = |ws: &CachedWeissState, lin: &WeissLinearization| -> [Dual; 7] {
            let n_s = lin.n_s;
            let n = n_s + 2;
            let q_dyn = d3_dot(v_rel_b, v_rel_b).scale(0.5 * rho);

            // Strip twist derivatives from warp, linked rudder, and canard
            let mut d_twist = vec![0.0_f64; n_s];
            let loaded_twist = if q_dyn.v > 0.0 {
                let wing_count = (2 * self.design.n_span_wing).min(self.warp_model.basis.len());
                let mut eff_sum = Dual::c(0.0);
                let mut w_sum = 0.0_f64;
                for i in 0..wing_count {
                    let c_i = self.warp_model.chord_m[i];
                    let k_aero = q_dyn.scale(
                        self.warp_model.compliance_rad_per_nm[i]
                            * c_i
                            * c_i
                            * self.warp_model.width_m[i]
                            * self.warp_model.cl_alpha,
                    );
                    let eff = Dual::c(1.0).div(Dual::c(1.0).add(k_aero));
                    let basis_i = self.warp_model.basis[i];
                    let twist_i = warp_cmd.scale(basis_i).mul(eff);
                    d_twist[i] += twist_i.d;
                    let w_abs = basis_i.abs();
                    eff_sum = eff_sum.add(eff.scale(w_abs));
                    w_sum += w_abs;
                }
                let mean_eff = if w_sum > 0.0 {
                    eff_sum.scale(1.0 / w_sum)
                } else {
                    Dual::c(1.0)
                };
                warp_cmd.mul(mean_eff)
            } else {
                Dual::c(0.0)
            };
            if self.card.rudder_linked {
                let d_rud = self.card.rudder_warp_slaving_ratio * warp_cmd.d;
                for dt_s_slot in &mut d_twist[self.rudder_strip_start..] {
                    *dt_s_slot += d_rud;
                }
            }
            for s in 0..n_s {
                let g = self.properties[s].canard_gain;
                if g != 0.0 {
                    d_twist[s] += g * delta_canard.d;
                }
            }

            // Stream tangent coordinates (ds1, ds2) + ground-plane tangent (dg1, dg2, d_off)
            let dv_fs = [v_rel_b[0].d, v_rel_b[1].d, v_rel_b[2].d];
            let proj = v3_dot(dv_fs, lin.stream);
            let d_stream = [
                (dv_fs[0] - proj * lin.stream[0]) / lin.vmag,
                (dv_fs[1] - proj * lin.stream[1]) / lin.vmag,
                (dv_fs[2] - proj * lin.stream[2]) / lin.vmag,
            ];
            let mut dp = [v3_dot(d_stream, lin.e1), v3_dot(d_stream, lin.e2), 0.0, 0.0, 0.0];
            if lin.n_modes > 2 {
                let pos_mid_d = d3_add(d3_const(old.pos_world_m), d3_scale_f(v_mid_w, 0.5 * dt_s));
                if let Some((n_body_d, offset_d)) = self.ground_plane_dual(pos_mid_d, q_mid) {
                    let dn = [n_body_d[0].d, n_body_d[1].d, n_body_d[2].d];
                    dp[2] = v3_dot(dn, lin.g1);
                    dp[3] = v3_dot(dn, lin.g2);
                    dp[4] = offset_d.d;
                }
            }

            let mut dv_inc_strips = Vec::with_capacity(n_s);
            let mut rhs = vec![0.0_f64; n];
            for s in 0..n_s {
                let v_inc_s = d3_add(v_rel_b, d3_cross(omega_mid_b, d3_const(self.strip_arms_m[s])));
                let dv_inc = [v_inc_s[0].d, v_inc_s[1].d, v_inc_s[2].d];
                dv_inc_strips.push(dv_inc);

                let (chord_u, _span_u, norm_u) = self.strip_frames[s];
                let v_s = ws.strip_velocity_mps[s];
                let uc = v3_dot(v_s, chord_u);
                let un = v3_dot(v_s, norm_u);
                let vs2 = uc * uc + un * un;
                let vs = vs2.sqrt();
                let n_inc = [
                    (uc * norm_u[0] - un * chord_u[0]) / vs,
                    (uc * norm_u[1] - un * chord_u[1]) / vs,
                    (uc * norm_u[2] - un * chord_u[2]) / vs,
                ];
                let wc = v3_dot(lin.w_vec[s], chord_u);
                let wn = v3_dot(lin.w_vec[s], norm_u);
                let num = uc * wn - un * wc;

                let duc = v3_dot(dv_inc, chord_u);
                let dun = v3_dot(dv_inc, norm_u);
                let dvs = (uc * duc + un * dun) / vs;
                let d_alpha_inc = (uc * dun - un * duc) / vs2;
                let d_num = duc * wn - dun * wc;
                let d_w_over_v_u =
                    (d_num * vs2 - num * 2.0 * (uc * duc + un * dun)) / (vs2 * vs2);
                let mut dw_param = [0.0_f64; 3];
                for m in 0..lin.n_modes {
                    let dpm = dp[m];
                    dw_param[0] += dpm * lin.dw_dp[m][s][0];
                    dw_param[1] += dpm * lin.dw_dp[m][s][1];
                    dw_param[2] += dpm * lin.dw_dp[m][s][2];
                }
                let d_alpha_param = v3_dot(dw_param, n_inc) / vs;
                let c_m = self.base_strips[s].chord_m;
                let df_du = 0.5 * c_m * lin.cl_val[s] * dvs
                    + 0.5
                        * vs
                        * c_m
                        * lin.cl_prime[s]
                        * (d_alpha_inc + d_twist[s] + d_w_over_v_u + d_alpha_param);
                rhs[s] = -df_du;
            }

            let d_om_disk = [
                omega_guess.d + omega_mid_b[0].d,
                omega_guess.d - omega_mid_b[0].d,
            ];
            let mut dv_inc_disk_x = [0.0_f64; 2];
            for k in 0..2 {
                let v_inc_d = d3_add(v_rel_b, d3_cross(omega_mid_b, d3_const(self.disk_arms_m[k])));
                let mut dv_x = v_inc_d[0].d;
                for m in 0..lin.n_modes {
                    dv_x += dp[m] * lin.dh_dp[m][k];
                }
                dv_inc_disk_x[k] = dv_x;
                rhs[n_s + k] =
                    -lin.c_v_disk[k] * dv_x + lin.inv_2rho_a * lin.dt_dom[k] * d_om_disk[k];
            }

            let mut sol = vec![0.0_f64; n];
            lin.lu.solve(&rhs, &mut sol);
            let dg = &sol[..n_s];
            let dx = [sol[n_s], sol[n_s + 1]];

            // Reconstruct panel gamma duals, strip velocity duals, and alpha_eff duals
            let mut gamma_d = vec![Dual::c(0.0); self.panels.len()];
            let mut v_local_d = Vec::with_capacity(n_s);
            let mut alpha_eff_d = Vec::with_capacity(n_s);
            for s in 0..n_s {
                let gs = lin.strip_gamma[s];
                for (row_k, &j) in self.base_strips[s].panel_indices.iter().enumerate() {
                    let mut d_ratio = 0.0_f64;
                    for m in 0..lin.n_modes {
                        d_ratio += dp[m] * lin.dr_dp[m][s][row_k];
                    }
                    let d_gam = dg[s] * lin.ratios[s][row_k] + gs * d_ratio;
                    gamma_d[j] = Dual::var(ws.gamma[j], d_gam);
                }
                let dv_wash_x = self.strip_wash[s][0] * dx[0] + self.strip_wash[s][1] * dx[1];
                let dv_loc = [
                    dv_inc_strips[s][0] + dv_wash_x,
                    dv_inc_strips[s][1],
                    dv_inc_strips[s][2],
                ];
                let v_s = ws.strip_velocity_mps[s];
                v_local_d.push([
                    Dual::var(v_s[0], dv_loc[0]),
                    Dual::var(v_s[1], dv_loc[1]),
                    Dual::var(v_s[2], dv_loc[2]),
                ]);

                let (chord_u, _span_u, norm_u) = self.strip_frames[s];
                let uc = v3_dot(v_s, chord_u);
                let un = v3_dot(v_s, norm_u);
                let vs2 = uc * uc + un * un;
                let vs = vs2.sqrt();
                let n_inc = [
                    (uc * norm_u[0] - un * chord_u[0]) / vs,
                    (uc * norm_u[1] - un * chord_u[1]) / vs,
                    (uc * norm_u[2] - un * chord_u[2]) / vs,
                ];
                let wc = v3_dot(lin.w_vec[s], chord_u);
                let wn = v3_dot(lin.w_vec[s], norm_u);
                let num = uc * wn - un * wc;
                let duc = v3_dot(dv_loc, chord_u);
                let dun = v3_dot(dv_loc, norm_u);
                let d_alpha_inc = (uc * dun - un * duc) / vs2;
                let d_num = duc * wn - dun * wc;
                let d_w_over_v_u =
                    (d_num * vs2 - num * 2.0 * (uc * duc + un * dun)) / (vs2 * vs2);
                let mut dw_tot = [0.0_f64; 3];
                for m in 0..lin.n_modes {
                    let dpm = dp[m];
                    dw_tot[0] += dpm * lin.dw_dp[m][s][0];
                    dw_tot[1] += dpm * lin.dw_dp[m][s][1];
                    dw_tot[2] += dpm * lin.dw_dp[m][s][2];
                }
                for t in 0..n_s {
                    let dgt = dg[t];
                    let cell = lin.d_vec[s * n_s + t];
                    dw_tot[0] += cell[0] * dgt;
                    dw_tot[1] += cell[1] * dgt;
                    dw_tot[2] += cell[2] * dgt;
                }
                let d_a = d_alpha_inc + d_twist[s] + d_w_over_v_u + v3_dot(dw_tot, n_inc) / vs;
                alpha_eff_d.push(Dual::var(ws.alpha_eff_rad[s], d_a));
            }

            // 1. Circulatory Kutta-Joukowsky wrench + grouped induced drag loads
            let mut force = [Dual::c(0.0); 3];
            let mut moment = [Dual::c(0.0); 3];
            let mut group_forces = vec![[Dual::c(0.0); 3]; self.groups.len()];
            for s in 0..n_s {
                let g_idx = self.properties[s].induced_drag_group;
                let v_loc = v_local_d[s];
                for &j in &self.base_strips[s].panel_indices {
                    let p = &self.panels[j];
                    let seg = d3_const(v3_sub(p.b, p.a));
                    let arm = d3_const([
                        0.5 * (p.a[0] + p.b[0]) - self.design.cg_m[0],
                        0.5 * (p.a[1] + p.b[1]) - self.design.cg_m[1],
                        0.5 * (p.a[2] + p.b[2]) - self.design.cg_m[2],
                    ]);
                    let f_p = d3_scale(d3_cross(v_loc, seg), gamma_d[j].scale(rho));
                    force = d3_add(force, f_p);
                    moment = d3_add(moment, d3_cross(arm, f_p));
                    group_forces[g_idx] = d3_add(group_forces[g_idx], f_p);
                }
            }

            // 2. Profile drag + quarter-chord pitching couple
            for s in 0..n_s {
                let (chord_u, span_u, norm_u) = self.strip_frames[s];
                let v_loc = v_local_d[s];
                let uc = d3_dot(v_loc, d3_const(chord_u));
                let un = d3_dot(v_loc, d3_const(norm_u));
                let spd2 = uc.mul(uc).add(un.mul(un));
                let spd = spd2.sqrt();
                let v_sec = d3_add(
                    d3_scale(d3_const(chord_u), uc),
                    d3_scale(d3_const(norm_u), un),
                );
                let q_s = spd2.scale(0.5 * rho);
                let sec = self.properties[s];
                let cd = section_profile_drag_dual(alpha_eff_d[s], sec.attached_cd);
                let area = self.base_strips[s].chord_m * self.strip_widths_m[s];
                let prof_f = d3_scale(v_sec, q_s.mul(cd).scale(-area).div(spd));
                let cm = section_quarter_chord_moment_dual(alpha_eff_d[s], sec.camber_ratio);
                force = d3_add(force, prof_f);
                moment = d3_add(
                    moment,
                    d3_add(
                        d3_cross(d3_const(self.strip_arms_m[s]), prof_f),
                        d3_scale(
                            d3_const(span_u),
                            q_s.mul(cm).scale(area * self.base_strips[s].chord_m),
                        ),
                    ),
                );
            }

            // 3. Grouped induced drag
            let cg_spd2 = d3_dot(v_rel_b, v_rel_b);
            let cg_spd = cg_spd2.sqrt();
            let q_cg = cg_spd2.scale(0.5 * rho);
            let dir = d3_scale(v_rel_b, Dual::c(1.0).div(cg_spd));
            for (g, &load) in self.groups.iter().zip(&group_forces) {
                let transverse = d3_sub(load, d3_scale(dir, d3_dot(load, dir)));
                let denom = q_cg.scale(core::f64::consts::PI * g.oswald_e * g.span_m * g.span_m);
                let drag = d3_dot(transverse, transverse).div(denom);
                force = d3_sub(force, d3_scale(dir, drag));
            }

            // 4. Parasite drag wrench (wright_openloop_v1 scalar ledger at drag_z_m)
            let v_par = d3_add(v_rel_b, d3_cross(omega_mid_b, d3_const(self.parasite_arm_m)));
            let par_spd = d3_norm(v_par);
            if par_spd.v > 0.0 {
                let par_f = d3_scale(v_par, par_spd.scale(-0.5 * rho * self.parasite_cda_eff));
                force = d3_add(force, par_f);
                moment = d3_add(moment, d3_cross(d3_const(self.parasite_arm_m), par_f));
            }

            // 5. Twin propellers thrust, moment, and load torque
            let mut torque_sum = Dual::c(0.0);
            for k in 0..2 {
                let mut dv_disk_tot = dv_inc_disk_x[k];
                for t in 0..n_s {
                    dv_disk_tot += lin.h_mat[k][t] * dg[t];
                }
                let dt_k = lin.dt_dv[k] * dv_disk_tot + lin.dt_dom[k] * d_om_disk[k];
                let dq_k = lin.dq_dv[k] * dv_disk_tot + lin.dq_dom[k] * d_om_disk[k];
                let thrust_d = Dual::var(ws.thrust_n[k], dt_k);
                let torque_d = Dual::var(ws.torque_nm[k], dq_k);
                let pf = [thrust_d, Dual::c(0.0), Dual::c(0.0)];
                force = d3_add(force, pf);
                moment = d3_add(moment, d3_cross(d3_const(self.disk_arms_m[k]), pf));
                torque_sum = torque_sum.add(torque_d);
            }

            // 6. Declared differential induced-drag yaw bundle
            let n_ind = q_dyn
                .scale(self.card.induced_yaw_nm_per_rad_at_ref_q / REF_DYNAMIC_PRESSURE_PA)
                .mul(loaded_twist);
            moment[2] = moment[2].add(n_ind);

            let q_prop = torque_sum.max_zero();
            [
                force[0], force[1], force[2], moment[0], moment[1], moment[2], q_prop,
            ]
        };

        let vals_d = if w_weiss.v >= 1.0 - 1.0e-12 {
            let ws = cached.weiss.as_ref().expect("cached Weiss state");
            let lin = cached
                .linearization
                .as_deref()
                .expect("cached Weiss linearization");
            eval_weiss_dual(ws, lin)
        } else if w_weiss.v <= 1.0e-12 {
            eval_low_speed_dual()
        } else {
            let ws = cached.weiss.as_ref().expect("cached Weiss state");
            let lin = cached
                .linearization
                .as_deref()
                .expect("cached Weiss linearization");
            let hi = eval_weiss_dual(ws, lin);
            let lo = eval_low_speed_dual();
            let one_m = Dual::c(1.0).sub(w_weiss);
            core::array::from_fn(|i| w_weiss.mul(hi[i]).add(one_m.mul(lo[i])))
        };

        let f_body = [vals_d[0], vals_d[1], vals_d[2]];
        let tau_body = [vals_d[3], vals_d[4], vals_d[5]];
        let q_prop_total = vals_d[6];

        let raw_omega1 = Dual::c(omega0).add(q_drive.sub(q_prop_total).scale(dt_s / i_rot));
        let omega1 = raw_omega1.max_zero();
        let omega_prop_mid = Dual::c(omega0).add(omega1).scale(0.5);
        let stored_before = old.stored_energy_j(&self.card);
        let stored_after = omega1.mul(omega1).scale(0.5 * i_rot);
        let stored_change_j = stored_after.sub(Dual::c(stored_before));

        let f_aero_world = dq_rotate_body_to_world(q_mid, f_body);
        let p_ports_in = q_drive
            .mul(omega_prop_mid)
            .sub(d3_dot(f_aero_world, v_rel_w))
            .sub(d3_dot(tau_body, omega_mid_b));
        let p_diss_raw = p_ports_in.sub(stored_change_j.scale(1.0 / dt_s));
        let p_diss = p_diss_raw.max_zero();
        let q_heat = p_diss.neg();

        d_outputs[0] = f_aero_world[0].d;
        d_outputs[1] = f_aero_world[1].d;
        d_outputs[2] = f_aero_world[2].d;
        d_outputs[3] = tau_body[0].d;
        d_outputs[4] = tau_body[1].d;
        d_outputs[5] = tau_body[2].d;
        d_outputs[6] = f_aero_world[0].d;
        d_outputs[7] = f_aero_world[1].d;
        d_outputs[8] = f_aero_world[2].d;
        d_outputs[9] = omega_prop_mid.d;
        d_outputs[10] = q_heat.d;
    }
}

impl PortTangent for FlyerAeroPropulsionComponent {
    fn jvp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        check_step_and_inputs(dt_s, inputs, cx)?;
        if !d_inputs.iter().all(|v| v.is_finite()) {
            return Err(FlyerSystemError::NonFiniteInput);
        }
        if !(inputs[12] > 0.0) {
            return Err(FlyerSystemError::InvalidTemperature(inputs[12]));
        }
        self.ensure_cache_and_linearization(old, dt_s, inputs, cx)?;
        let borrow = self.cache.borrow();
        let cached = borrow.as_ref().expect("cache populated");
        self.eval_jvp_cached(cached, old, dt_s, inputs, d_inputs, d_outputs);
        Ok(())
    }

    fn vjp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        check_step_and_inputs(dt_s, inputs, cx)?;
        if !bar_outputs.iter().all(|v| v.is_finite()) {
            return Err(FlyerSystemError::NonFiniteInput);
        }
        if !(inputs[12] > 0.0) {
            return Err(FlyerSystemError::InvalidTemperature(inputs[12]));
        }
        self.ensure_cache_and_linearization(old, dt_s, inputs, cx)?;
        let borrow = self.cache.borrow();
        let cached = borrow.as_ref().expect("cache populated");
        let mut unit = [0.0_f64; 13];
        let mut col = [0.0_f64; 11];
        // Input 12 (T_amb_k) affects only receipt entropy, never port outputs.
        for k in 0..12 {
            unit[k] = 1.0;
            self.eval_jvp_cached(cached, old, dt_s, inputs, &unit, &mut col);
            unit[k] = 0.0;
            let mut acc = 0.0_f64;
            for r in 0..11 {
                acc += bar_outputs[r] * col[r];
            }
            bar_inputs[k] = acc;
        }
        bar_inputs[12] = 0.0;
        Ok(())
    }
}


/// Sealed 6-DOF convergence Wright Flyer system stepped by [`fs_system::System`].
pub struct LegacyFlyerFlightSystem {
    card: FlyerDynamicCard,
    mass_props: MassProperties,
    system: System,
    controls: Rc<RefCell<FlyerControls>>,
    /// Declared seeded `fs-atmo` OU gust configuration (`None` = steady wind).
    gust_spec: Rc<Cell<Option<FlyerGustSpec>>>,
    /// Committed `fs-atmo` 3-axis OU path at the last accepted simulation tick.
    /// Boundary evaluations clone this tiny 3-mode state so shortened or retried
    /// steps never rewind the sequential path.
    gust_path: Rc<RefCell<Option<StationaryOuPath>>>,
    /// Effective world-NED wind `[wx, wy, wz]` (mean + gust) served on the
    /// `wind_inflow` boundary during the latest evaluation (or at `t = 0`).
    last_effective_wind: Rc<Cell<[f64; 3]>>,
    /// Canard deflection the control boundary serves this step: the command plus
    /// any damper correction, held at the stop.
    applied_canard: Rc<Cell<f64>>,
    last_omega_prop: Rc<Cell<f64>>,
    n_airframe: NodeId,
    n_aero: NodeId,
    n_contact: NodeId,
    pool: ArenaPool,
    gate: CancelGate,
    step_seq: u64,
    rest_time_s: Cell<f64>,
    last_step: Cell<(f64, u32, u32)>,
}

impl LegacyFlyerFlightSystem {
    /// Construct and seal a 6-DOF convergence Wright Flyer on `fs_system::System`.
    ///
    /// # Errors
    /// Returns [`FlyerSystemError`] if `card` fails validation or `fs-mbd` refuses mass/pose.
    pub fn new(card: FlyerDynamicCard) -> Result<Self, FlyerSystemError> {
        card.validate()?;
        let mass_props = card.mass_properties()?;
        let gravity = Gravity::new(Vec3::new(0.0, 0.0, GRAVITY_MPS2))
            .map_err(|e| FlyerSystemError::RigidBody(e.to_string()))?;
        let rigid_body = RigidBody::new(RigidBodyIntegrator::new(gravity), mass_props)
            .map_err(|e| FlyerSystemError::RigidBody(e.to_string()))?;

        let init_gust_path = match card.gusts {
            Some(spec) => Some(spec.build_path_at_tick(0)?),
            None => None,
        };
        let init_effective_wind = match &init_gust_path {
            Some(path) => {
                let a = path.amplitudes();
                apply_wind_gust(card.wind_world_mps, [a[0], a[1], a[2]])
            }
            None => card.wind_world_mps,
        };

        let init_body = card.initial_rigid_body_state()?;
        let mut init_aero = AeroPropulsionState::initial(&card)?;
        init_aero.last_airspeed_mps = v3_norm(v3_sub(card.initial_vel_world_mps, init_effective_wind));
        let init_contact = RailSkidContactState::initial(&card)?;

        let aero_comp = FlyerAeroPropulsionComponent::new(card.clone());
        let shaft_drive = aero_comp.design().shaft_drive;
        let contact_comp = FlyerRailSkidContactComponent::new(card.clone());

        let controls = Rc::new(RefCell::new(FlyerControls {
            delta_canard_rad: card.initial_canard_rad,
            warp_cmd_rad: 0.0,
            throttle: card.initial_throttle,
            wind_world_mps: card.wind_world_mps,
            assist: None,
        }));
        let gust_spec = Rc::new(Cell::new(card.gusts));
        let gust_path = Rc::new(RefCell::new(init_gust_path));
        let last_effective_wind = Rc::new(Cell::new(init_effective_wind));
        let applied_canard = Rc::new(Cell::new(card.initial_canard_rad));
        let last_omega_prop = Rc::new(Cell::new(card.initial_omega_prop_rad_s));

        let mut b = SystemBuilder::new();
        let n_airframe = b
            .add_with_tangent("airframe", rigid_body, init_body)
            .expect("add airframe RigidBody");
        let n_aero = b
            .add_with_tangent("aero_propulsion", aero_comp, init_aero)
            .expect("add aero_propulsion");
        let n_contact = b
            .add_with_tangent("rail_skid_contact", contact_comp, init_contact)
            .expect("add rail_skid_contact");

        let p_body_f = b.port(n_airframe, "force").expect("airframe.force");
        let p_body_t = b.port(n_airframe, "torque").expect("airframe.torque");

        let p_aero_f = b
            .port(n_aero, "airframe_force")
            .expect("aero.airframe_force");
        let p_aero_t = b
            .port(n_aero, "airframe_torque")
            .expect("aero.airframe_torque");
        let p_aero_wind = b.port(n_aero, "wind_inflow").expect("aero.wind_inflow");
        let p_aero_eng = b.port(n_aero, "engine_drive").expect("aero.engine_drive");
        let p_aero_ctrl = b.port(n_aero, "control").expect("aero.control");
        let p_aero_heat = b.port(n_aero, "heat").expect("aero.heat");

        let p_cnt_f = b
            .port(n_contact, "airframe_force")
            .expect("contact.airframe_force");
        let p_cnt_t = b
            .port(n_contact, "airframe_torque")
            .expect("contact.airframe_torque");
        let p_cnt_heat = b.port(n_contact, "heat").expect("contact.heat");

        // Energy-conserving common-flow junctions summing aero + contact wrenches onto fs-mbd RigidBody
        b.common_flow(p_body_f, &[p_aero_f, p_cnt_f])
            .expect("common_flow airframe.force");
        b.common_flow(p_body_t, &[p_aero_t, p_cnt_t])
            .expect("common_flow airframe.torque");

        // Audited thermal sinks
        let t_amb = card.ambient_temp_k;
        b.heat_route(
            p_aero_heat,
            &[],
            Some(heat_sink("atmosphere_ambient", t_amb).expect("atmosphere_ambient sink")),
            RouteTemperature::Fixed(t_amb),
        )
        .expect("route atmosphere_ambient");
        b.heat_route(
            p_cnt_heat,
            &[],
            Some(heat_sink("ground_skid_ambient", t_amb).expect("ground_skid_ambient sink")),
            RouteTemperature::Fixed(t_amb),
        )
        .expect("route ground_skid_ambient");

        // Declared 3-D wind field boundary (Galilean-invariant power port),
        // adding the seeded `fs-atmo` OU gust perturbation when configured.
        {
            let ctrl = Rc::clone(&controls);
            let gusts = Rc::clone(&gust_path);
            let eff_wind = Rc::clone(&last_effective_wind);
            b.boundary(
                p_aero_wind,
                Box::new(move |t0, dt, out| {
                    let base = ctrl.borrow().wind_world_mps;
                    let w = if let Some(committed) = gusts.borrow().as_ref() {
                        let raw_tick = ((t0 + 0.5 * dt) * fs_atmo::TICK_HZ).round();
                        let target = if raw_tick.is_finite() {
                            (raw_tick as i64).max(committed.tick())
                        } else {
                            committed.tick()
                        };
                        let amps = if target == committed.tick() {
                            let a = committed.amplitudes();
                            [a[0], a[1], a[2]]
                        } else {
                            let mut probe = committed.clone();
                            let _ = advance_ou_bounded(&mut probe, target);
                            let a = probe.amplitudes();
                            [a[0], a[1], a[2]]
                        };
                        apply_wind_gust(base, amps)
                    } else {
                        base
                    };
                    eff_wind.set(w);
                    out[0] = w[0];
                    out[1] = w[1];
                    out[2] = w[2];
                }),
            )
            .expect("boundary aero.wind_inflow");
        }
        // Sourced Wright 4-cylinder engine shaft drive torque boundary
        {
            let ctrl = Rc::clone(&controls);
            let om_cell = Rc::clone(&last_omega_prop);
            b.boundary(
                p_aero_eng,
                Box::new(move |_t0, _dt, out| {
                    let th = ctrl.borrow().throttle.clamp(0.0, 1.0);
                    let om = om_cell.get().max(0.0);
                    out[0] = if th <= 0.0 {
                        0.0
                    } else {
                        match shaft_drive.evaluate(om.max(1.0), th) {
                            Ok(pt) => pt.prop_torque_nm.max(0.0),
                            Err(_) => 0.0,
                        }
                    };
                }),
            )
            .expect("boundary aero.engine_drive");
        }
        // Pilot control signal boundary: the canard as the engine last applied it
        // (command plus damper, at the stop) and the warp command. Engine torque
        // enters on engine_drive.
        {
            let ctrl = Rc::clone(&controls);
            let canard = Rc::clone(&applied_canard);
            b.boundary(
                p_aero_ctrl,
                Box::new(move |_t0, _dt, out| {
                    out[0] = canard.get();
                    out[1] = ctrl.borrow().warp_cmd_rad;
                }),
            )
            .expect("boundary aero.control");
        }

        let mut system = b.seal().expect("seal LegacyFlyerFlightSystem");
        let mut cfg = SolveConfig::default();
        cfg.max_iterations = 32;
        cfg.relative_tolerance = 1.0e-9;
        cfg.absolute_tolerance = 1.0e-8;
        system.set_config(cfg);

        Ok(Self {
            card,
            mass_props,
            system,
            controls,
            gust_spec,
            gust_path,
            last_effective_wind,
            applied_canard,
            last_omega_prop,
            n_airframe,
            n_aero,
            n_contact,
            pool: ArenaPool::new(ArenaConfig::default()),
            gate: CancelGate::new_clock_free(),
            step_seq: 0,
            rest_time_s: Cell::new(0.0),
            last_step: Cell::new((0.0, 0, 0)),
        })
    }

    /// The aircraft as a browser launch builds it: in a steady headwind of `headwind_mps`
    /// along the flight line (negative for a tailwind), the wind the aircraft's own before
    /// the first step, so the first snapshot already carries it. A launch that starts in the
    /// air (`start_at_trim_airspeed`) is given the trim airspeed in that wind: over the
    /// ground it flies that much slower into a headwind.
    ///
    /// # Errors
    /// [`FlyerSystemError::InvalidCard`] for a wind outside `[-MAX_WIND_MPS, MAX_WIND_MPS]` or not finite, and
    /// whatever [`Self::new`] refuses in the card.
    pub fn launched(
        mut card: FlyerDynamicCard,
        headwind_mps: f64,
        start_at_trim_airspeed: bool,
    ) -> Result<Self, FlyerSystemError> {
        if !headwind_mps.is_finite() || headwind_mps.abs() > MAX_WIND_MPS {
            return Err(FlyerSystemError::InvalidCard(format!(
                "headwind {headwind_mps} m/s is not finite or lies outside +/-{MAX_WIND_MPS} m/s"
            )));
        }
        if start_at_trim_airspeed {
            card.initial_vel_world_mps[0] -= headwind_mps;
        }
        // A headwind blows against the flight line: along -x, as every card declares its wind.
        card.wind_world_mps = [-headwind_mps, 0.0, 0.0];
        Self::new(card)
    }

    /// Update pilot controls and mean wind vector for subsequent steps.
    pub fn set_controls(&mut self, controls: FlyerControls) {
        *self.controls.borrow_mut() = controls;
        self.refresh_effective_wind();
    }

    /// Current control settings.
    #[must_use]
    pub fn controls(&self) -> FlyerControls {
        *self.controls.borrow()
    }

    /// Enable or disable the seeded `fs-atmo` Ornstein-Uhlenbeck wind-gust sequence.
    ///
    /// Anchors the 3-mode `StationaryOuPath` at `STATIONARY_ANCHOR_TICK` and
    /// advances it to the current simulation tick so replays from the same
    /// seed and time repeat bit-for-bit.
    ///
    /// # Errors
    /// Returns [`FlyerSystemError::InvalidCard`] if `gusts` fails `fs-atmo` validation.
    pub fn set_gusts(&mut self, gusts: Option<FlyerGustSpec>) -> Result<(), FlyerSystemError> {
        let path = match gusts {
            Some(spec) => {
                let tick = (self.system.time_s() * fs_atmo::TICK_HZ).round() as i64;
                Some(spec.build_path_at_tick(tick)?)
            }
            None => None,
        };
        self.gust_spec.set(gusts);
        *self.gust_path.borrow_mut() = path;
        self.refresh_effective_wind();
        Ok(())
    }

    /// Active seeded gust specification, if any.
    #[must_use]
    pub fn gusts(&self) -> Option<FlyerGustSpec> {
        self.gust_spec.get()
    }

    fn refresh_effective_wind(&self) {
        let base = self.controls.borrow().wind_world_mps;
        let w = match self.gust_path.borrow().as_ref() {
            Some(path) => {
                let a = path.amplitudes();
                apply_wind_gust(base, [a[0], a[1], a[2]])
            }
            None => base,
        };
        self.last_effective_wind.set(w);
    }

    /// Turn the pitch damper on (`Some`) or off (`None`); it keeps the other inputs.
    pub fn set_assist(&mut self, damper: Option<PitchDamper>) {
        self.controls.borrow_mut().assist = damper;
    }

    /// The pitch damper's correction for the accepted state: zero with no damper set, until the
    /// launch rail has released, while the sand holds the aircraft or below the lattice's flying
    /// speed, and for a damper with no travel.
    ///
    /// Within [`DAMPER_LEVEL_ROLL_RAD`] of level wings the damper holds the nose near its
    /// reference pitch and damps its rate. Past that bank Euler pitch no longer says which
    /// way the nose points, and only the rate term acts.
    #[must_use]
    pub fn assist_correction_rad(&self) -> f64 {
        let ctrl = self.controls.borrow();
        let Some(damper) = ctrl.assist else {
            return 0.0;
        };
        // A damper with nonsense for its travel corrects nothing, rather than panicking in the clamp.
        if !damper.authority_rad.is_finite() || damper.authority_rad < 0.0 {
            return 0.0;
        }
        let (Some(body), Some(cnt), Some(aero)) = (
            self.system.state::<RigidBodyState>(self.n_airframe),
            self.system.state::<RailSkidContactState>(self.n_contact),
            self.system.state::<AeroPropulsionState>(self.n_aero),
        ) else {
            return 0.0;
        };
        // The damper waits for the launch rail to let go. On the recorded 17 December launch the
        // machine runs off the rail's end nose-down; a damper free to act through the roll carries
        // it off instead, into a hands-off flight, and the page would show that by default.
        // It is off as well for an aircraft the sand holds, or below the lattice's flying speed.
        if !cnt.rail_released || cnt.skid_in_contact || aero.lattice_weight <= 0.0 {
            return 0.0;
        }
        let euler = euler_from_quat(body.pose().orientation());
        let rate = from_vec3(self.mass_props.angular_velocity_body(body.angular_momentum_body()))[1];
        let error = damper.k_q * rate
            + if euler[0].abs() <= DAMPER_LEVEL_ROLL_RAD {
                damper.k_theta * (euler[1] - damper.pitch_ref_rad)
            } else {
                0.0
            };
        let correction = -error;
        if correction.is_finite() {
            correction.clamp(-damper.authority_rad, damper.authority_rad)
        } else {
            0.0
        }
    }

    /// Serve the canard the control port will see this step: the command plus the
    /// damper's correction, held at the stop.
    fn apply_controls(&self) {
        let commanded = self.controls.borrow().delta_canard_rad;
        let applied = (commanded + self.assist_correction_rad())
            .clamp(-self.card.canard_stop_rad, self.card.canard_stop_rad);
        self.applied_canard.set(applied);
    }

    /// Declared physical card.
    #[must_use]
    pub fn card(&self) -> &FlyerDynamicCard {
        &self.card
    }

    /// Cumulative `fs_system::Ledger` auditing First & Second Law conservation.
    #[must_use]
    pub fn ledger(&self) -> &Ledger {
        self.system.ledger()
    }

    /// Advance the coupled 6-DOF Wright Flyer by one implicit `fs_system::System` step.
    ///
    /// A step the kernel cannot close at `dt_s` is retried at half the length, three
    /// times at most: the same model on a shorter step, never a looser tolerance.
    /// A step the kernel cuts at an event (a first touch, the rail's end) is shorter than
    /// `dt_s` as well: the report and the snapshot's `dt_accepted_s` carry the length
    /// actually taken, so `n` steps advance no more than `n * dt_s`.
    ///
    /// # Errors
    /// Returns [`FlyerSystemError`] on invalid `dt_s`. A refusal that does not depend on
    /// the step's length (a non-finite port input, a non-physical temperature, a
    /// cancellation) is returned as itself at once; any other is returned after the last
    /// retry, as [`FlyerSystemError::SystemStep`]. A refused step changes nothing.
    pub fn step(&mut self, dt_s: f64) -> Result<StepReport, FlyerSystemError> {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(FlyerSystemError::InvalidDt(dt_s));
        }
        if let Some(aero) = self.system.state::<AeroPropulsionState>(self.n_aero) {
            self.last_omega_prop.set(aero.omega_prop_rad_s);
        }
        self.apply_controls();
        let gate = &self.gate;
        let mut attempt = dt_s;
        let mut last_refusal = String::new();
        for _ in 0..STEP_RETRIES {
            self.step_seq += 1;
            let seq = self.step_seq;
            let system = &mut self.system;
            let report = self.pool.scope(|arena| {
                let key = StreamKey {
                    seed: 1903_12_17,
                    kernel_id: 0x464C_5952, // "FLYR"
                    tile: 0,
                    iteration: seq,
                };
                let cx = Cx::new(gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
                system.step(attempt, &cx)
            });
            match report {
                Ok(rep) => {
                    self.record_accepted(&rep);
                    return Ok(rep);
                }
                Err(err) => match step_length_independent(&err) {
                    Some(error) => return Err(error),
                    None => {
                        last_refusal = format_sys_err(&err);
                        attempt *= 0.5;
                    }
                },
            }
        }
        Err(FlyerSystemError::SystemStep(format!(
            "{last_refusal} (not closed at 1/2, 1/4 and 1/8 of the step either)"
        )))
    }

    /// Book-keeping after an accepted step: the propeller speed the engine drive
    /// reads, the committed OU gust tick, the rest clock behind [`Outcome::Stopped`],
    /// and the step's own report.
    fn record_accepted(&mut self, rep: &StepReport) {
        if let Some(path) = self.gust_path.borrow_mut().as_mut() {
            let target = (self.system.time_s() * fs_atmo::TICK_HZ).round() as i64;
            if target > path.tick() {
                let _ = advance_ou_bounded(path, target);
            }
        }
        if let Some(aero) = self.system.state::<AeroPropulsionState>(self.n_aero) {
            self.last_omega_prop.set(aero.omega_prop_rad_s);
        }
        let speed = self
            .system
            .state::<RigidBodyState>(self.n_airframe)
            .map(|body| {
                body.center_of_mass_velocity_world(self.mass_props)
                    .map_or(f64::INFINITY, |v| v3_norm(from_vec3(v)))
            })
            .unwrap_or(f64::INFINITY);
        let on_skids = self
            .system
            .state::<RailSkidContactState>(self.n_contact)
            .is_some_and(|cnt| cnt.skid_in_contact);
        let rest_time = if on_skids && speed < REST_SPEED_MPS {
            self.rest_time_s.get() + rep.dt_s
        } else {
            0.0
        };
        self.rest_time_s.set(rest_time);
        self.last_step
            .set((rep.dt_s, rep.iterations, rep.shortenings));
    }

    /// Read the complete physical snapshot from the live `fs_system::System` state & `Ledger`.
    #[must_use]
    pub fn snapshot(&self) -> FlyerDynamicSnapshot {
        let body = self
            .system
            .state::<RigidBodyState>(self.n_airframe)
            .expect("airframe state");
        let aero = self
            .system
            .state::<AeroPropulsionState>(self.n_aero)
            .expect("aero state");
        let cnt = self
            .system
            .state::<RailSkidContactState>(self.n_contact)
            .expect("contact state");

        let pos = from_vec3(body.pose().position_world());
        let vel = from_vec3(
            body.center_of_mass_velocity_world(self.mass_props)
                .unwrap_or(Vec3::ZERO),
        );
        let omega = from_vec3(
            self.mass_props
                .angular_velocity_body(body.angular_momentum_body()),
        );
        let euler = euler_from_quat(body.pose().orientation());

        let ledger = self.system.ledger();
        let gravity = Gravity::new(Vec3::new(0.0, 0.0, GRAVITY_MPS2)).expect("gravity");
        let airframe_energy_j = RigidBodyIntegrator::new(gravity)
            .diagnostics(*body, self.mass_props)
            .map_or(0.0, |d| d.mechanical_energy);
        let mut atmosphere_heat_j = 0.0;
        let mut ground_skid_heat_j = 0.0;
        for s in &ledger.sinks {
            match s.name.as_str() {
                "atmosphere_ambient" => atmosphere_heat_j = s.heat_j.value(),
                "ground_skid_ambient" => ground_skid_heat_j = s.heat_j.value(),
                _ => {}
            }
        }
        let controls = *self.controls.borrow();
        let rest_time = self.rest_time_s.get();
        let outcome = if rest_time >= REST_HOLD_S {
            // At rest on the sand is at rest, even with the launch truck still under its tail.
            Outcome::Stopped
        } else if cnt.on_rail {
            Outcome::OnRail
        } else if !cnt.skid_in_contact {
            Outcome::Airborne
        } else {
            Outcome::OnSkids
        };
        let (dt_accepted_s, newton_iterations, shortenings) = self.last_step.get();
        let assist_active = controls.assist.is_some() && self.assist_correction_rad() != 0.0;

        FlyerDynamicSnapshot {
            time_s: self.system.time_s(),
            steps: ledger.steps,
            pos_world_m: pos,
            altitude_m: -pos[2],
            vel_world_mps: vel,
            euler_rad: euler,
            omega_body_rad_s: omega,
            omega_prop_rad_s: aero.omega_prop_rad_s,
            airspeed_mps: aero.last_airspeed_mps,
            alpha_rad: aero.last_alpha_rad,
            beta_rad: aero.last_beta_rad,
            lift_n: aero.last_lift_n,
            drag_n: aero.last_drag_n,
            thrust_n: aero.last_thrust_n,
            used_weissinger_bemt: aero.used_weissinger_bemt,
            on_rail: cnt.on_rail,
            rail_released: cnt.rail_released,
            skid_in_contact: cnt.skid_in_contact,
            rail_normal_n: cnt.rail_normal_n,
            skid_normal_n: cnt.skid_normal_n,
            skid_friction_n: cnt.skid_friction_n,
            sliding_distance_m: cnt.sliding_distance_m,
            airframe_energy_j,
            ledger_energy_residual_j: ledger.energy_residual_j(),
            ledger_entropy_generated_j_per_k: ledger.entropy_generated_j_per_k(),
            atmosphere_heat_j,
            ground_skid_heat_j,
            commanded_canard_rad: controls.delta_canard_rad,
            applied_canard_rad: self.applied_canard.get(),
            commanded_warp_rad: controls.warp_cmd_rad,
            wind_world_mps: self.last_effective_wind.get(),
            lattice_weight: aero.lattice_weight,
            prop_torque_nm: aero.last_prop_torque_nm,
            mass_kg: self.card.mass_kg,
            weight_n: self.card.mass_kg * GRAVITY_MPS2,
            assist_active,
            newton_iterations,
            dt_accepted_s,
            outcome,
            shortenings,
        }
    }

    /// Render the current snapshot as an RFC-8259 JSON object inside `{"ok":{...}}`.
    #[must_use]
    pub fn snapshot_json(&self) -> String {
        let s = self.snapshot();
        format!(
            "{{\"ok\":{{\"time_s\":{:.6},\"steps\":{},\"x_m\":{:.6},\"y_m\":{:.6},\"altitude_m\":{:.6},\"vx_mps\":{:.6},\"vy_mps\":{:.6},\"vz_mps\":{:.6},\"phi_rad\":{:.6},\"theta_rad\":{:.6},\"psi_rad\":{:.6},\"p_rad_s\":{:.6},\"q_rad_s\":{:.6},\"r_rad_s\":{:.6},\"omega_prop_rad_s\":{:.6},\"airspeed_mps\":{:.6},\"alpha_rad\":{:.6},\"beta_rad\":{:.6},\"lift_n\":{:.6},\"drag_n\":{:.6},\"thrust_n\":{:.6},\"used_weissinger_bemt\":{},\"on_rail\":{},\"rail_released\":{},\"skid_in_contact\":{},\"rail_normal_n\":{:.6},\"skid_normal_n\":{:.6},\"skid_friction_n\":{:.6},\"sliding_distance_m\":{:.6},\"airframe_energy_j\":{:.6},\"ledger_energy_residual_j\":{:.12e},\"ledger_entropy_generated_j_per_k\":{:.9},\"atmosphere_heat_j\":{:.6},\"ground_skid_heat_j\":{:.6},\"commanded_canard_rad\":{:.6},\"applied_canard_rad\":{:.6},\"commanded_warp_rad\":{:.6},\"wind_x_mps\":{:.6},\"wind_y_mps\":{:.6},\"wind_z_mps\":{:.6},\"lattice_weight\":{:.6},\"prop_torque_nm\":{:.6},\"mass_kg\":{:.3},\"weight_n\":{:.3},\"assist_active\":{},\"newton_iterations\":{},\"dt_accepted_s\":{:.6},\"outcome\":{},\"shortenings\":{}}}}}",
            s.time_s,
            s.steps,
            s.pos_world_m[0],
            s.pos_world_m[1],
            s.altitude_m,
            s.vel_world_mps[0],
            s.vel_world_mps[1],
            s.vel_world_mps[2],
            s.euler_rad[0],
            s.euler_rad[1],
            s.euler_rad[2],
            s.omega_body_rad_s[0],
            s.omega_body_rad_s[1],
            s.omega_body_rad_s[2],
            s.omega_prop_rad_s,
            s.airspeed_mps,
            s.alpha_rad,
            s.beta_rad,
            s.lift_n,
            s.drag_n,
            s.thrust_n,
            s.used_weissinger_bemt,
            s.on_rail,
            s.rail_released,
            s.skid_in_contact,
            s.rail_normal_n,
            s.skid_normal_n,
            s.skid_friction_n,
            s.sliding_distance_m,
            s.airframe_energy_j,
            s.ledger_energy_residual_j,
            s.ledger_entropy_generated_j_per_k,
            s.atmosphere_heat_j,
            s.ground_skid_heat_j,
            s.commanded_canard_rad,
            s.applied_canard_rad,
            s.commanded_warp_rad,
            s.wind_world_mps[0],
            s.wind_world_mps[1],
            s.wind_world_mps[2],
            s.lattice_weight,
            s.prop_torque_nm,
            s.mass_kg,
            s.weight_n,
            s.assist_active,
            s.newton_iterations,
            s.dt_accepted_s,
            s.outcome as u32,
            s.shortenings,
        )
    }

    /// Write the snapshot into `out` as [`SNAPSHOT_F64S`] `f64` words, the layout
    /// the page reads through a transferred `Float64Array`:
    ///
    /// | words | field |
    /// |---|---|
    /// | 0 | `time_s` |
    /// | 1..4 | `pos_world_m` (NED; the third word is `z`, altitude is its negation) |
    /// | 4..7 | `vel_world_mps` |
    /// | 7..10 | `euler_rad` (roll, pitch, yaw) |
    /// | 10..13 | `omega_body_rad_s` |
    /// | 13 | `omega_prop_rad_s` |
    /// | 14 | `airspeed_mps` |
    /// | 15 | `alpha_rad` |
    /// | 16 | `lift_n` |
    /// | 17 | `drag_n` |
    /// | 18 | `thrust_n` |
    /// | 19 | `lattice_weight` |
    /// | 20 | `on_rail` as 0 or 1 |
    /// | 21 | `rail_released` as 0 or 1 |
    /// | 22 | `skid_in_contact` as 0 or 1 |
    /// | 23 | `rail_normal_n` |
    /// | 24 | `skid_normal_n` |
    /// | 25 | `skid_friction_n` |
    /// | 26 | `sliding_distance_m` |
    /// | 27 | `airframe_energy_j` |
    /// | 28 | `ledger_energy_residual_j` |
    /// | 29 | `ledger_entropy_generated_j_per_k` |
    /// | 30 | `atmosphere_heat_j` |
    /// | 31 | `ground_skid_heat_j` |
    /// | 32 | `applied_canard_rad` |
    /// | 33 | `commanded_warp_rad` |
    /// | 34 | `commanded_canard_rad` |
    /// | 35..38 | `wind_world_mps` |
    /// | 38 | `prop_torque_nm` |
    /// | 39 | `mass_kg` |
    /// | 40 | `weight_n` |
    /// | 41 | `assist_active` as 0 or 1 |
    /// | 42 | `newton_iterations` |
    /// | 43 | `dt_accepted_s` |
    /// | 44 | `outcome` code (`OnRail` 0, `Airborne` 1, `OnSkids` 2, `Stopped` 3) |
    /// | 45 | `beta_rad` |
    /// | 46 | accepted `steps` |
    /// | 47 | `shortenings` of the last step |
    ///
    /// # Errors
    /// [`FlyerSystemError::InvalidSnapshotBuffer`] when `out` does not have exactly that length.
    pub fn snapshot_into(&self, out: &mut [f64]) -> Result<(), FlyerSystemError> {
        if out.len() != SNAPSHOT_F64S {
            return Err(FlyerSystemError::InvalidSnapshotBuffer {
                expected: SNAPSHOT_F64S,
                got: out.len(),
            });
        }
        let s = self.snapshot();
        let flag = |b: bool| if b { 1.0 } else { 0.0 };
        let words: [f64; SNAPSHOT_F64S] = [
            s.time_s,
            s.pos_world_m[0],
            s.pos_world_m[1],
            s.pos_world_m[2],
            s.vel_world_mps[0],
            s.vel_world_mps[1],
            s.vel_world_mps[2],
            s.euler_rad[0],
            s.euler_rad[1],
            s.euler_rad[2],
            s.omega_body_rad_s[0],
            s.omega_body_rad_s[1],
            s.omega_body_rad_s[2],
            s.omega_prop_rad_s,
            s.airspeed_mps,
            s.alpha_rad,
            s.lift_n,
            s.drag_n,
            s.thrust_n,
            s.lattice_weight,
            flag(s.on_rail),
            flag(s.rail_released),
            flag(s.skid_in_contact),
            s.rail_normal_n,
            s.skid_normal_n,
            s.skid_friction_n,
            s.sliding_distance_m,
            s.airframe_energy_j,
            s.ledger_energy_residual_j,
            s.ledger_entropy_generated_j_per_k,
            s.atmosphere_heat_j,
            s.ground_skid_heat_j,
            s.applied_canard_rad,
            s.commanded_warp_rad,
            s.commanded_canard_rad,
            s.wind_world_mps[0],
            s.wind_world_mps[1],
            s.wind_world_mps[2],
            s.prop_torque_nm,
            s.mass_kg,
            s.weight_n,
            flag(s.assist_active),
            f64::from(s.newton_iterations),
            s.dt_accepted_s,
            f64::from(s.outcome as u32),
            s.beta_rad,
            s.steps as f64,
            f64::from(s.shortenings),
        ];
        out.copy_from_slice(&words);
        Ok(())
    }
}

