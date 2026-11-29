//! Convergence-architecture 6-DOF Wright Flyer system on `fs_system::System`
//! (Bead `frankensim-rc-1109-root-3gc12.13.3`, Do Item 1).
//!
//! Composes three independently conformant `fs_ports::component::Component` owners
//! through energy-conserving common-flow junctions and audited thermal sinks:
//!
//! 0. `airframe` — [`fs_mbd::component::RigidBody`] (reused verbatim from `fs-mbd`:
//!    full 6-DOF energy-momentum midpoint rigid body under world NED gravity,
//!    with physically valid principal inertia satisfying the 3-D triangle inequality;
//!    lateral roll/yaw dynamics emerge directly on this single body with no separate
//!    lateral integrator).
//! 1. `aero_propulsion` — [`FlyerAeroPropulsionComponent`]: calls the framed spatial
//!    owner [`fs_flyer::spine::rotors::propulsion::GearedPropulsion::new_spatial`]
//!    with [`fs_flyer::spine::rotors::propulsion::surfaces::LiftingSurfaces`]
//!    (coupled multisurface Weissinger biplane wings + biplane canard + twin vertical
//!    rudder `SurfaceId::Vertical` panels, 3-D BEMT twin propellers, parasite drag
//!    ledger, and `ShaftDrive`) together with [`fs_flyer::aerowarp::ReducedAeroelasticWarp`]
//!    fed directly into wing strip twist and a declared 3-D wind field (`wind_inflow`
//!    Galilean-invariant power boundary).
//!    Tracks twin-propeller rotational kinetic energy `0.5 * I_rot * omega_prop^2` and
//!    routes wake drag + propeller slipstream + rotational aerodynamic damping to
//!    `atmosphere_ambient`.
//! 2. `rail_skid_contact` — [`FlyerRailSkidContactComponent`]: geometric variational
//!    6-DOF unilateral contact for BOTH the 4-point launch monorail truck (a flat
//!    rail of declared length that ends: a pad past its end has no support, and
//!    the elastic energy stored in a pad that runs off the end is released into
//!    the dolly; low iron-roller rolling resistance; one-way force-based liftoff
//!    release with zero speed threshold) and the 4-point ash-skid landing gear on
//!    Kitty Hawk sand (non-adhesive unilateral normal spring + damping +
//!    regularized isotropic Coulomb friction), plus optional conservative
//!    gravitational potential for the 1904 Huffman Prairie catapult derrick weight.
//!    **Zero terminate-on-contact (`if h <= 0 -> Ended`), zero position clamping.**

use std::cell::{Cell, RefCell};
use std::fmt;
use std::num::NonZeroUsize;
use std::rc::Rc;
use std::sync::LazyLock;

use fs_airscrew::bemt_solve;
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_atmo::ou::{MAX_ADVANCE_TICKS, OuMode, StationaryOuPath};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_flyer::aerowarp::ReducedAeroelasticWarp;
use fs_flyer::aircraft::{OpenLoopDesign, wright_openloop_v1};
use fs_flyer::lateral::FLYER_ROLL_INERTIA_KG_M2;
use fs_flyer::longitudinal::IYY_KG_M2;
use fs_flyer::propcoupling::spatial::DiskAxes;
use fs_flyer::simloop::{CATAPULT_1904_V1, CatapultSpec, RAIL_MU};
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
use fs_mbd::{
    Gravity, MassProperties, Pose, RigidBodyIntegrator, RigidBodyState, UnitQuaternion, Vec3,
};
use fs_ports::component::{Class, Component, PortRole, PortSpec, PortTangent, Proposal, Receipt};
use fs_ports::{PortKind, StableId};
use fs_system::{
    Ledger, NodeId, RouteTemperature, SolveConfig, StepReport, System, SystemBuilder, SystemError,
    heat_sink,
};

const GRAVITY_MPS2: f64 = 9.80665;
const DAMP_SMOOTH_M: f64 = 1.0e-4;
/// Canard travel stop [rad]: the +/-30 deg the dossier records as photo-inferred
/// (`data/wright-flyer/flyer-reference.json`, `canard_travel_deg`). A command
/// beyond it is held at the stop.
pub const CANARD_STOP_RAD: f64 = core::f64::consts::PI / 6.0;
/// Lateral guideway damping of one launch-truck pad [N*s/m] (declared estimate).
const RAIL_GUIDEWAY_DAMPING_N_S_PER_M: f64 = 4_000.0;
/// A loaded launch-truck pad this close to the rail's end leaves with its next
/// step: the step before it is cut so the pad ends inside this band, and the
/// support changes between steps instead of under a Newton iteration [m].
const RAIL_END_BAND_M: f64 = 1.0e-3;
/// A skid point this close to the sand already counts as touching. A first touch
/// is an event: the step before it is cut so the point ends just above the sand,
/// and the contact opens between steps instead of under a Newton iteration [m].
const SKID_TOUCH_BAND_M: f64 = 2.0e-4;
/// Attempts made to close one step: the asked length, then halves.
const STEP_RETRIES: usize = 4;
const REF_DYNAMIC_PRESSURE_PA: f64 = 76.8;
const MIN_AERO_V_XZ_MPS: f64 = 1.6;
/// Below this ground speed, on the skids, the aircraft counts as at rest [m/s].
const REST_SPEED_MPS: f64 = 0.05;
/// The aircraft is at rest once it has stayed below [`REST_SPEED_MPS`] this long [s].
const REST_HOLD_S: f64 = 1.0;

/// The most wind any launch or control input may carry [m/s]: a gale is past anything the model was written for.
pub const MAX_WIND_MPS: f64 = 40.0;
/// Minimum panel clearance above the aerodynamic vortex-image plane [m] (~1 canard chord).
/// For all rail and normal flight poses (`raw_min_clearance >= 0.80 m`; on the 2.4 m
/// Kitty Hawk rail, `raw_min_clearance = 0.94 m`), the image plane is bit-identical to
/// the physical sand plane `z_world = 0`. Only when the aircraft pitches sharply nose-down
/// off the rail or rests on its skids (where the legacy `wright_openloop_v1` lower canard
/// sits `1.65 m` below CG vs `skid_drop_m = 1.35 m`) does the C^1 smooth floor hold a
/// `0.60 m` lifting-line clearance so discrete horseshoes never approach within a chord
/// of their mirror images or falsely refuse a skid landing.
const GROUND_CLEARANCE_FLOOR_M: f64 = 0.60;
const GROUND_CLEARANCE_BAND_M: f64 = 0.20;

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

fn sid(name: &str) -> StableId {
    StableId::new(name).expect("static Flyer port/node id")
}

fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).expect("nonzero port width")
}

#[inline]
fn v3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn v3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn v3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn v3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn v3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn v3_norm(a: [f64; 3]) -> f64 {
    v3_dot(a, a).sqrt()
}

#[inline]
fn to_vec3(a: [f64; 3]) -> Vec3 {
    Vec3::new(a[0], a[1], a[2])
}

#[inline]
fn from_vec3(v: Vec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

/// Exact rotation-average scale factor `2 * tan(theta/2) / theta` satisfying
/// `(R1 - R0) r = 0.5 * (R0 + R1) * (scale * (dt * omega) x r)` identically for `R1 = R0 * exp(dt * omega)`.
#[inline]
fn exp_midpoint_rot_scale(theta: f64) -> f64 {
    if theta > 1.0e-6 {
        let half = 0.5 * theta;
        2.0 * (det::sin(half) / det::cos(half)) / theta
    } else {
        let t2 = theta * theta;
        1.0 + t2 / 12.0 + t2 * t2 / 120.0
    }
}

/// Exact discrete-gradient scalar force for a 1-D unilateral quadratic spring
/// `U(p) = 0.5 * k * max(0, p)^2`, cancellation-free at `p1 == p0`, with
/// `f * (p1 - p0) == U(p1) - U(p0)` identically to floating-point roundoff.
#[inline]
fn unilateral_quadratic_secant(k: f64, p0: f64, p1: f64) -> f64 {
    if k <= 0.0 || (p0 <= 0.0 && p1 <= 0.0) {
        return 0.0;
    }
    if p0 > 0.0 && p1 > 0.0 {
        return 0.5 * k * (p0 + p1);
    }
    let dp = p1 - p0;
    if dp.abs() <= 1.0e-15 {
        let pm = 0.5 * (p0 + p1);
        return if pm > 0.0 { k * pm } else { 0.0 };
    }
    let u0 = if p0 > 0.0 { 0.5 * k * p0 * p0 } else { 0.0 };
    let u1 = if p1 > 0.0 { 0.5 * k * p1 * p1 } else { 0.0 };
    (u1 - u0) / dp
}

/// Exact discrete-gradient slope `alpha in [0, 1]` of `ramp(x) = max(0, x - x_edge)`
/// satisfying `alpha * (x1 - x0) == ramp(x1) - ramp(x0)` identically.
#[inline]
fn ramp_secant(x0: f64, x1: f64, x_edge: f64) -> f64 {
    if x0 <= x_edge && x1 <= x_edge {
        return 0.0;
    }
    if x0 >= x_edge && x1 >= x_edge {
        return 1.0;
    }
    let dx = x1 - x0;
    if dx.abs() <= 1.0e-15 {
        return if 0.5 * (x0 + x1) > x_edge { 1.0 } else { 0.0 };
    }
    let r0 = (x0 - x_edge).max(0.0);
    let r1 = (x1 - x_edge).max(0.0);
    (r1 - r0) / dx
}

/// Smooth `tanh(x) / x` with exact `1.0` limit at `x -> 0` for isotropic regularized Coulomb friction.
#[inline]
fn tanh_over_x(x: f64) -> f64 {
    if x.abs() < 1.0e-5 {
        let x2 = x * x;
        1.0 - x2 / 3.0 + (2.0 / 15.0) * x2 * x2
    } else {
        det::tanh(x) / x
    }
}

// ============================================================================
// First-order dual arithmetic & tangent helpers for PortTangent
// ============================================================================

/// Scalar dual number `(value, derivative)` for exact first-order JVPs.
#[derive(Clone, Copy, Debug)]
struct Dual {
    v: f64,
    d: f64,
}

impl Dual {
    #[inline]
    const fn c(v: f64) -> Self {
        Self { v, d: 0.0 }
    }

    #[inline]
    const fn var(v: f64, d: f64) -> Self {
        Self { v, d }
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self {
            v: self.v + o.v,
            d: self.d + o.d,
        }
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self {
            v: self.v - o.v,
            d: self.d - o.d,
        }
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self {
            v: self.v * o.v,
            d: self.v * o.d + self.d * o.v,
        }
    }

    #[inline]
    fn div(self, o: Self) -> Self {
        Self {
            v: self.v / o.v,
            d: (self.d * o.v - self.v * o.d) / (o.v * o.v),
        }
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        Self {
            v: self.v * s,
            d: self.d * s,
        }
    }

    #[inline]
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            d: -self.d,
        }
    }

    #[inline]
    fn sqrt(self) -> Self {
        let r = self.v.sqrt();
        Self {
            v: r,
            d: if r > 0.0 { 0.5 * self.d / r } else { 0.0 },
        }
    }

    #[inline]
    fn abs(self) -> Self {
        if self.v >= 0.0 { self } else { self.neg() }
    }

    #[inline]
    fn sin(self) -> Self {
        Self {
            v: det::sin(self.v),
            d: det::cos(self.v) * self.d,
        }
    }

    #[inline]
    fn cos(self) -> Self {
        Self {
            v: det::cos(self.v),
            d: -det::sin(self.v) * self.d,
        }
    }

    #[inline]
    fn tanh(self) -> Self {
        let t = det::tanh(self.v);
        Self {
            v: t,
            d: (1.0 - t * t) * self.d,
        }
    }

    #[inline]
    fn atan2(y: Self, x: Self) -> Self {
        let r2 = x.v * x.v + y.v * y.v;
        Self {
            v: det::atan2(y.v, x.v),
            d: if r2 > 0.0 {
                (x.v * y.d - y.v * x.d) / r2
            } else {
                0.0
            },
        }
    }

    #[inline]
    fn max_zero(self) -> Self {
        if self.v > 0.0 { self } else { Self::c(0.0) }
    }

    #[inline]
    fn min_dual(self, o: Self) -> Self {
        if self.v <= o.v { self } else { o }
    }

    #[inline]
    fn clamp_const(self, lo: f64, hi: f64) -> Self {
        if self.v <= lo {
            Self::c(lo)
        } else if self.v >= hi {
            Self::c(hi)
        } else {
            self
        }
    }
}

#[inline]
fn d3_const(a: [f64; 3]) -> [Dual; 3] {
    [Dual::c(a[0]), Dual::c(a[1]), Dual::c(a[2])]
}

#[inline]
fn d3_add(a: [Dual; 3], b: [Dual; 3]) -> [Dual; 3] {
    [a[0].add(b[0]), a[1].add(b[1]), a[2].add(b[2])]
}

#[inline]
fn d3_sub(a: [Dual; 3], b: [Dual; 3]) -> [Dual; 3] {
    [a[0].sub(b[0]), a[1].sub(b[1]), a[2].sub(b[2])]
}

#[inline]
fn d3_scale(a: [Dual; 3], s: Dual) -> [Dual; 3] {
    [a[0].mul(s), a[1].mul(s), a[2].mul(s)]
}

#[inline]
fn d3_scale_f(a: [Dual; 3], s: f64) -> [Dual; 3] {
    [a[0].scale(s), a[1].scale(s), a[2].scale(s)]
}

#[inline]
fn d3_dot(a: [Dual; 3], b: [Dual; 3]) -> Dual {
    a[0].mul(b[0]).add(a[1].mul(b[1])).add(a[2].mul(b[2]))
}

#[inline]
fn d3_cross(a: [Dual; 3], b: [Dual; 3]) -> [Dual; 3] {
    [
        a[1].mul(b[2]).sub(a[2].mul(b[1])),
        a[2].mul(b[0]).sub(a[0].mul(b[2])),
        a[0].mul(b[1]).sub(a[1].mul(b[0])),
    ]
}

#[inline]
fn d3_norm(a: [Dual; 3]) -> Dual {
    d3_dot(a, a).sqrt()
}

#[inline]
fn dq_mul(a: [Dual; 4], b: [Dual; 4]) -> [Dual; 4] {
    [
        a[0].mul(b[0])
            .sub(a[1].mul(b[1]))
            .sub(a[2].mul(b[2]))
            .sub(a[3].mul(b[3])),
        a[0].mul(b[1])
            .add(a[1].mul(b[0]))
            .add(a[2].mul(b[3]))
            .sub(a[3].mul(b[2])),
        a[0].mul(b[2])
            .sub(a[1].mul(b[3]))
            .add(a[2].mul(b[0]))
            .add(a[3].mul(b[1])),
        a[0].mul(b[3])
            .add(a[1].mul(b[2]))
            .sub(a[2].mul(b[1]))
            .add(a[3].mul(b[0])),
    ]
}

/// Exact dual `q0.right_exp(rot_vec)`, smooth across `rot_vec = 0`.
fn dq_right_exp(q0: UnitQuaternion, rot_vec: [Dual; 3]) -> [Dual; 4] {
    let half = d3_scale_f(rot_vec, 0.5);
    let t2 = d3_dot(half, half);
    let (cosine, sine_over_theta) = if t2.v < 1.0e-12 {
        let t4 = t2.mul(t2);
        (
            Dual::c(1.0).sub(t2.scale(0.5)).add(t4.scale(1.0 / 24.0)),
            Dual::c(1.0)
                .sub(t2.scale(1.0 / 6.0))
                .add(t4.scale(1.0 / 120.0)),
        )
    } else {
        let theta = t2.sqrt();
        (theta.cos(), theta.sin().div(theta))
    };
    let step = [
        cosine,
        sine_over_theta.mul(half[0]),
        sine_over_theta.mul(half[1]),
        sine_over_theta.mul(half[2]),
    ];
    let q0_c = q0.components();
    dq_mul(
        [
            Dual::c(q0_c[0]),
            Dual::c(q0_c[1]),
            Dual::c(q0_c[2]),
            Dual::c(q0_c[3]),
        ],
        step,
    )
}

#[inline]
fn dq_rotate_body_to_world(q: [Dual; 4], u: [Dual; 3]) -> [Dual; 3] {
    let qv = [q[1], q[2], q[3]];
    let t = d3_scale_f(d3_cross(qv, u), 2.0);
    d3_add(d3_add(u, d3_scale(t, q[0])), d3_cross(qv, t))
}

#[inline]
fn dq_rotate_world_to_body(q: [Dual; 4], w: [Dual; 3]) -> [Dual; 3] {
    let qv = [q[1].neg(), q[2].neg(), q[3].neg()];
    let t = d3_scale_f(d3_cross(qv, w), 2.0);
    d3_add(d3_add(w, d3_scale(t, q[0])), d3_cross(qv, t))
}

/// Exact dual `exp_midpoint_rot_scale(|rot_vec|)`, smooth across `rot_vec = 0`.
fn exp_midpoint_rot_scale_dual(rot_vec: [Dual; 3]) -> Dual {
    let t2 = d3_dot(rot_vec, rot_vec);
    if t2.v < 1.0e-12 {
        Dual::c(1.0)
            .add(t2.scale(1.0 / 12.0))
            .add(t2.mul(t2).scale(1.0 / 120.0))
    } else {
        let theta = t2.sqrt();
        let half = theta.scale(0.5);
        half.sin().div(half.cos()).scale(2.0).div(theta)
    }
}

/// Exact dual `tanh(sqrt(x2)) / sqrt(x2)`, smooth across `x2 = 0`.
fn tanh_over_sqrt_dual(x2: Dual) -> Dual {
    if x2.v < 1.0e-10 {
        Dual::c(1.0)
            .sub(x2.scale(1.0 / 3.0))
            .add(x2.mul(x2).scale(2.0 / 15.0))
    } else {
        let x = x2.sqrt();
        x.tanh().div(x)
    }
}

fn unilateral_quadratic_secant_dual(k: f64, p0: f64, p1: Dual) -> Dual {
    if k <= 0.0 || (p0 <= 0.0 && p1.v <= 0.0) {
        return Dual::c(0.0);
    }
    if p0 > 0.0 && p1.v > 0.0 {
        return Dual::c(p0).add(p1).scale(0.5 * k);
    }
    let dp = p1.sub(Dual::c(p0));
    if dp.v.abs() <= 1.0e-15 {
        let pm = Dual::c(p0).add(p1).scale(0.5);
        return if pm.v > 0.0 {
            pm.scale(k)
        } else {
            Dual::c(0.0)
        };
    }
    let u0 = if p0 > 0.0 {
        Dual::c(0.5 * k * p0 * p0)
    } else {
        Dual::c(0.0)
    };
    let u1 = if p1.v > 0.0 {
        p1.mul(p1).scale(0.5 * k)
    } else {
        Dual::c(0.0)
    };
    u1.sub(u0).div(dp)
}

fn ramp_secant_dual(x0: f64, x1: Dual, x_edge: f64) -> Dual {
    if x0 <= x_edge && x1.v <= x_edge {
        return Dual::c(0.0);
    }
    if x0 >= x_edge && x1.v >= x_edge {
        return Dual::c(1.0);
    }
    let dx = x1.sub(Dual::c(x0));
    if dx.v.abs() <= 1.0e-15 {
        return if 0.5 * (x0 + x1.v) > x_edge {
            Dual::c(1.0)
        } else {
            Dual::c(0.0)
        };
    }
    let r0 = Dual::c((x0 - x_edge).max(0.0));
    let r1 = x1.sub(Dual::c(x_edge)).max_zero();
    r1.sub(r0).div(dx)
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

/// Extract aerospace ZYX Euler angles `(roll_phi, pitch_theta, yaw_psi)` in radians
/// from a body->world NED unit quaternion.
#[must_use]
pub fn euler_from_quat(q: UnitQuaternion) -> [f64; 3] {
    let [w, x, y, z] = q.components();
    let sin_phi = 2.0 * (w * x + y * z);
    let cos_phi = 1.0 - 2.0 * (x * x + y * y);
    let phi = det::atan2(sin_phi, cos_phi);
    let sin_theta = (2.0 * (w * y - z * x)).clamp(-1.0, 1.0);
    let cos_theta = (1.0 - sin_theta * sin_theta).max(0.0).sqrt();
    let theta = det::atan2(sin_theta, cos_theta);
    let sin_psi = 2.0 * (w * z + x * y);
    let cos_psi = 1.0 - 2.0 * (y * y + z * z);
    let psi = det::atan2(sin_psi, cos_psi);
    [phi, theta, psi]
}

/// Error returned by the Wright Flyer convergence components and system wrapper.
#[derive(Debug, Clone, PartialEq)]
pub enum FlyerSystemError {
    /// Invalid physical parameter card.
    InvalidCard(String),
    /// Step duration must be finite and positive.
    InvalidDt(f64),
    /// Non-finite port input.
    NonFiniteInput,
    /// Non-positive ambient temperature.
    InvalidTemperature(f64),
    /// Cancellation triggered via `fs_exec::Cx`.
    Cancelled,
    /// Rigid-body dynamics error from `fs-mbd`.
    RigidBody(String),
    /// Aerodynamic/propulsion owner refusal from `fs-flyer`.
    AeroRefusal(String),
    /// Thermodynamic Second-Law violation (`dissipated_j < 0`).
    SecondLawViolation {
        /// Net unphysical negative dissipation power [W].
        power_w: f64,
    },
    /// Sealed `fs_system::System` step failure.
    SystemStep(String),
    /// A snapshot buffer of the wrong length was handed to `snapshot_into`.
    InvalidSnapshotBuffer {
        /// Words the layout has.
        expected: usize,
        /// Words the buffer has.
        got: usize,
    },
}

impl fmt::Display for FlyerSystemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCard(msg) => write!(f, "invalid Flyer dynamic card: {msg}"),
            Self::InvalidDt(dt) => write!(f, "invalid timestep dt_s={dt}"),
            Self::NonFiniteInput => write!(f, "non-finite input on Flyer port"),
            Self::InvalidTemperature(t) => write!(f, "invalid ambient temperature {t} K"),
            Self::Cancelled => write!(f, "Flyer step cancelled"),
            Self::RigidBody(msg) => write!(f, "fs-mbd rigid-body error: {msg}"),
            Self::AeroRefusal(msg) => write!(f, "fs-flyer aero refusal: {msg}"),
            Self::SecondLawViolation { power_w } => {
                write!(f, "Flyer Second-Law violation: negative dissipation {power_w} W")
            }
            Self::SystemStep(msg) => write!(f, "fs-system step error: {msg}"),
            Self::InvalidSnapshotBuffer { expected, got } => {
                write!(f, "snapshot needs {expected} words, got {got}")
            }
        }
    }
}

impl std::error::Error for FlyerSystemError {}

fn check_step_and_inputs(dt_s: f64, inputs: &[f64], cx: &Cx<'_>) -> Result<(), FlyerSystemError> {
    cx.checkpoint().map_err(|_| FlyerSystemError::Cancelled)?;
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(FlyerSystemError::InvalidDt(dt_s));
    }
    if !inputs.iter().all(|v| v.is_finite()) {
        return Err(FlyerSystemError::NonFiniteInput);
    }
    Ok(())
}

// ============================================================================
// Parameter Card
// ============================================================================

/// Declared seeded Ornstein-Uhlenbeck wind-gust model backed by
/// [`fs_atmo::ou::StationaryOuPath`].
///
/// Advances three independent exact-discrete OU modes (world NED `[x, y, z]`)
/// on the `fs-atmo` 120 Hz clock with counter-addressed Philox innovations from
/// `STATIONARY_ANCHOR_TICK`, so a given `(seed, sigma_mps, tau_s)` repeats
/// bit-for-bit across runs and survives step shortening or retries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlyerGustSpec {
    /// Deterministic Philox stream seed.
    pub seed: u64,
    /// Stationary RMS gust amplitude `[along_x, cross_y, vertical_z]` in world NED [m/s].
    /// Each component must be finite and in `[0, MAX_WIND_MPS]`.
    pub sigma_mps: [f64; 3],
    /// Integral correlation time `[tau_x, tau_y, tau_z]` [s] (finite and `> 0`).
    pub tau_s: [f64; 3],
}

impl FlyerGustSpec {
    /// Estimated coastal marine boundary-layer gusts for the 17 December 1903
    /// Kitty Hawk sand flat (`sigma = [1.8, 1.2, 0.4]` m/s, `tau = [2.5, 2.0, 1.0]` s).
    ///
    /// **Estimated** (no high-frequency anemometer time series survives from
    /// 17 December 1903; sized to neutral open-sand turbulence intensity
    /// `I_u ~ 0.15` on a 12 m/s mean wind, `L_u ~ 30 m`).
    #[must_use]
    pub const fn kitty_hawk_dec17_estimated(seed: u64) -> Self {
        Self {
            seed,
            sigma_mps: [1.8, 1.2, 0.4],
            tau_s: [2.5, 2.0, 1.0],
        }
    }

    /// Validate all OU parameters through `fs-atmo::ou::OuMode`.
    ///
    /// # Errors
    /// Returns [`FlyerSystemError::InvalidCard`] on non-finite, negative RMS,
    /// RMS exceeding [`MAX_WIND_MPS`], or non-positive correlation time.
    pub fn validate(&self) -> Result<(), FlyerSystemError> {
        for i in 0..3 {
            if !self.sigma_mps[i].is_finite() || self.sigma_mps[i] > MAX_WIND_MPS {
                return Err(FlyerSystemError::InvalidCard(format!(
                    "gust sigma_mps[{i}] = {} outside [0, {MAX_WIND_MPS}]",
                    self.sigma_mps[i]
                )));
            }
            OuMode::from_correlation_time(self.sigma_mps[i], self.tau_s[i]).map_err(|e| {
                FlyerSystemError::InvalidCard(format!("gust axis {i} ({}): {}", e.code, e.message))
            })?;
        }
        Ok(())
    }

    /// Build the canonical `StationaryOuPath` anchored at `STATIONARY_ANCHOR_TICK`
    /// and advanced to `target_tick` (typically `0` at `t = 0`).
    fn build_path_at_tick(&self, target_tick: i64) -> Result<StationaryOuPath, FlyerSystemError> {
        self.validate()?;
        let mut modes = Vec::with_capacity(3);
        for i in 0..3 {
            let m = OuMode::from_correlation_time(self.sigma_mps[i], self.tau_s[i]).map_err(
                |e| FlyerSystemError::InvalidCard(format!("gust axis {i}: {}", e.message)),
            )?;
            modes.push(m);
        }
        let mut path = StationaryOuPath::stationary_at_anchor(self.seed, modes)
            .map_err(|e| FlyerSystemError::InvalidCard(format!("gust path: {}", e.message)))?;
        advance_ou_bounded(&mut path, target_tick)?;
        Ok(path)
    }
}

fn advance_ou_bounded(path: &mut StationaryOuPath, target_tick: i64) -> Result<(), FlyerSystemError> {
    while path.tick() < target_tick {
        let next = target_tick.min(path.tick().saturating_add(MAX_ADVANCE_TICKS));
        path.advance_to(next)
            .map_err(|e| FlyerSystemError::InvalidCard(format!("gust advance: {}", e.message)))?;
    }
    Ok(())
}

/// Add a bounded gust perturbation to the base wind without hiding NaNs and
/// keeping total wind speed within [`MAX_WIND_MPS`].
#[inline]
fn apply_wind_gust(base_wind: [f64; 3], gust: [f64; 3]) -> [f64; 3] {
    let w = v3_add(base_wind, gust);
    if !w.iter().all(|v| v.is_finite()) {
        return w;
    }
    let speed = v3_norm(w);
    if speed > MAX_WIND_MPS {
        v3_scale(w, MAX_WIND_MPS / speed)
    } else {
        w
    }
}

/// Declared physical parameter card for the 6-DOF convergence Wright Flyer.
///
/// Sourced parameters inherit directly from [`fs_flyer::aircraft::wright_openloop_v1`].
/// Estimated parameters (roll/yaw inertias, sand bearing stiffness/friction, truck
/// support stiffness, twin-propeller rotational inertia) are declared explicitly here.
#[derive(Debug, Clone, PartialEq)]
pub struct FlyerDynamicCard {
    /// Gross aircraft + pilot mass [kg] (1903 Wright Flyer I sourced: 340.2 kg).
    pub mass_kg: f64,
    /// Principal roll inertia `Ixx` [kg*m^2] (Estimated strip bound: ~802.8 kg*m^2).
    pub ixx_kg_m2: f64,
    /// Principal pitch inertia `Iyy` [kg*m^2] (Culick/Jex reconstruction: 392.0 kg*m^2).
    pub iyy_kg_m2: f64,
    /// Principal yaw inertia `Izz` [kg*m^2] (Physically valid solid-body bound
    /// satisfying `Izz < Ixx + Iyy`, replacing legacy unphysical `4 * Ixx = 3211`).
    pub izz_kg_m2: f64,
    /// Combined rotational inertia of twin counter-rotating propellers + chain drive
    /// referred to the common propeller shaft [kg*m^2].
    pub prop_inertia_total_kg_m2: f64,
    /// Air density [kg/m^3] (Kitty Hawk Dec-17 cold sea-level: 1.294).
    pub rho_kg_m3: f64,
    /// Ambient air/sand temperature [K] for entropy accounting (Kitty Hawk Dec-17: 277.0 K).
    pub ambient_temp_k: f64,
    /// Declared 3-D world NED wind velocity [m/s] (headwind along `-x`, crosswind `+y`, downdraft `+z`).
    pub wind_world_mps: [f64; 3],
    /// Monorail launch track length [m] (1903 Kitty Hawk: 60 ft = 18.288 m).
    pub rail_length_m: f64,
    /// CG height above sand while resting on launch rail [m] (2.4 m).
    pub rail_cg_height_m: f64,
    /// Initial launch pitch attitude on the rail cradle [rad] (+nose-up).
    pub rail_rest_pitch_rad: f64,
    /// Iron-roller launch truck rolling resistance coefficient (`RAIL_MU = 0.05`).
    pub rail_mu: f64,
    /// Per-point unilateral launch truck support stiffness [N/m].
    pub rail_point_stiffness_n_per_m: f64,
    /// Per-point launch truck normal damping [N*s/m].
    pub rail_point_damping_n_s_per_m: f64,
    /// Vertical distance from CG down to ash-skid runners [m] (FRD `+z`).
    pub skid_drop_m: f64,
    /// Half lateral spacing between left and right ash skids [m].
    pub skid_half_track_m: f64,
    /// Forward ash-skid contact x-coordinate from CG [m].
    pub skid_front_x_m: f64,
    /// Aft ash-skid contact x-coordinate from CG [m].
    pub skid_rear_x_m: f64,
    /// Per-point Kitty Hawk sand bearing stiffness [N/m].
    pub sand_stiffness_n_per_m: f64,
    /// Per-point sand normal compaction damping [N*s/m].
    pub sand_damping_n_s_per_m: f64,
    /// Ash-skid on Kitty Hawk sand Coulomb friction coefficient.
    pub sand_mu: f64,
    /// Regularized Coulomb slip velocity scale [m/s].
    pub friction_v_reg_mps: f64,
    /// Canard travel stop [rad] (the dossier's photo-inferred +/-30 deg).
    pub canard_stop_rad: f64,
    /// Optional 1904 Huffman Prairie catapult derrick tow (modeled as conservative
    /// falling-weight potential energy `F_tow * max(0, L_pull - x)`).
    pub catapult: Option<CatapultSpec>,
    /// Whether the vertical rudder is linked to wing warping (`true` = 1903 Flyer,
    /// `false` = 1901 glider adverse-yaw counterfactual).
    pub rudder_linked: bool,
    /// Sourced warp-to-rudder slaving ratio (`delta_r = ratio * delta_w`) when
    /// `rudder_linked` is true (`data/wright-flyer/flyer-reference.json`
    /// `rudder_warp_slaving`: `2.5`, AIAA 2004-0211).
    pub rudder_warp_slaving_ratio: f64,
    /// Sourced total projected area of the twin movable vertical rudders [m^2]
    /// (`data/wright-flyer/flyer-reference.json` `rudder_area_m2`: `1.86` = 20 ft^2).
    pub rudder_area_m2: f64,
    /// Sourced chord of each twin vertical rudder vane [m]
    /// (`data/wright-flyer/flyer-reference.json` `rudder_area_m2` note: `1.5 ft` = `0.4572 m`).
    pub rudder_chord_m: f64,
    /// Sourced wing-LE-to-rudder area-centroid longitudinal arm [m] (negative = aft;
    /// `fs_flyer::RudderGeometry::arm_m = -3.35 m`, `2.756 m` aft of `cg_m[0] = -0.594 m`).
    pub rudder_arm_m: f64,
    /// Estimated vertical centroid of the twin rudder vanes in wing-LE FRD frame [m]
    /// (midpoint `-0.945 m` of the `1.89 m` wing bay; absent from primary sources per C023).
    pub rudder_z_center_m: f64,
    /// Estimated half lateral spacing between the twin vertical rudder vanes [m]
    /// (`0.20 m`, i.e., `0.40 m` spacing; absent from primary sources per C023).
    pub rudder_half_spacing_m: f64,
    /// Declared/estimated differential induced-drag yaw coefficient at
    /// `REF_DYNAMIC_PRESSURE_PA = 76.8 Pa` [N*m/rad] (`fs_flyer::lateral`
    /// `K_INDUCED_YAW_NM_PER_RAD_AT_REF_Q = -42.0`, first-order `CL_trim * dCL`
    /// differential induced-drag yaw not resolved by CG-lumped `InducedDragGroup`).
    pub induced_yaw_nm_per_rad_at_ref_q: f64,
    /// Declared/estimated rotational aerodynamic damping factors `[roll, pitch, yaw]` [m^4]
    /// for the low-speed / post-stall / engine-off smooth closure outside the Weissinger
    /// lattice domain (declared engineering closure in `fs-flyer-wasm`, not historical data).
    pub low_speed_rot_damping_m4: [f64; 3],
    /// Initial CG position in world NED [m] (`z = -altitude`).
    pub initial_pos_world_m: [f64; 3],
    /// Initial world NED velocity [m/s].
    pub initial_vel_world_mps: [f64; 3],
    /// Initial pitch attitude [rad] (+nose-up).
    pub initial_pitch_rad: f64,
    /// Initial twin-propeller shaft speed [rad/s] (0.0 for unpowered glide/landing).
    pub initial_omega_prop_rad_s: f64,
    /// Initial canard deflection [rad].
    pub initial_canard_rad: f64,
    /// Initial engine throttle fraction in `[0, 1]`.
    pub initial_throttle: f64,
    /// Whether launch rail starts already released (`true` for airborne/skid-landing scenarios).
    pub start_airborne: bool,
    /// Whether exact `fs-wing` flat-plane vortex images across the Kitty Hawk /
    /// Huffman Prairie ground plane (`z_world = 0`) are active in the lifting-surface
    /// influence operator and propeller inflow.
    pub ground_effect: bool,
    /// Optional seeded `fs-atmo` Ornstein-Uhlenbeck wind-gust sequence added on
    /// top of `wind_world_mps` (`None` = steady wind).
    pub gusts: Option<FlyerGustSpec>,
}

/// The registered design's fixed-control trim in the December 17 air:
/// `(pitch, canard deflection, propeller speed, airspeed)`. It is a property of
/// `wright_openloop_v1()`, so it is solved once per process and every aircraft
/// built from that design reuses it.
static DEC17_TRIM: LazyLock<(f64, f64, f64, f64)> = LazyLock::new(|| {
    let trim = wright_openloop_v1()
        .trim(1.294, [13.0, 0.06, 0.1, 45.0])
        .expect("wright_openloop_v1 trims at the December 17 air");
    (
        trim.alpha_rad,
        trim.delta_canard_rad,
        trim.omega_prop_rad_s,
        trim.v_mps,
    )
});

impl FlyerDynamicCard {
    /// Sourced 1903-12-17 Kitty Hawk first-flight configuration:
    /// 60 ft (`18.288 m`) launch monorail, 27 mph (`12.07008 m/s`) steady headwind,
    /// cold sea-level air (`1.294 kg/m^3`, `277 K`), full engine throttle, no catapult.
    #[must_use]
    pub fn kitty_hawk_dec17_1903() -> Self {
        let design = wright_openloop_v1();
        let (theta_trim, dc_trim, omega_trim, _) = *DEC17_TRIM;
        let mut card = Self {
            mass_kg: design.gross_mass_kg,
            ixx_kg_m2: FLYER_ROLL_INERTIA_KG_M2,
            iyy_kg_m2: IYY_KG_M2,
            izz_kg_m2: 1_040.0,
            prop_inertia_total_kg_m2: 2.90,
            rho_kg_m3: 1.294,
            ambient_temp_k: 277.0,
            wind_world_mps: [-12.070_08, 0.0, 0.0], // 27.0 mph headwind
            rail_length_m: 18.288,                  // 60 ft rail
            rail_cg_height_m: 2.4,
            rail_rest_pitch_rad: theta_trim,
            rail_mu: RAIL_MU,
            rail_point_stiffness_n_per_m: 60_000.0,
            rail_point_damping_n_s_per_m: 3_500.0,
            skid_drop_m: 1.35,
            skid_half_track_m: 0.95,
            skid_front_x_m: 2.4,
            skid_rear_x_m: -1.4,
            sand_stiffness_n_per_m: 35_000.0,
            sand_damping_n_s_per_m: 4_500.0,
            sand_mu: 0.55,
            friction_v_reg_mps: 0.05,
            canard_stop_rad: CANARD_STOP_RAD,
            catapult: None,
            rudder_linked: true,
            rudder_warp_slaving_ratio: 2.5,
            rudder_area_m2: 1.86,
            rudder_chord_m: 0.4572,
            rudder_arm_m: -3.35,
            rudder_z_center_m: -0.945,
            rudder_half_spacing_m: 0.20,
            induced_yaw_nm_per_rad_at_ref_q: -42.0,
            low_speed_rot_damping_m4: [45.0, 22.0, 55.0],
            initial_pos_world_m: [0.0, 0.0, -2.4],
            initial_vel_world_mps: [0.0, 0.0, 0.0],
            initial_pitch_rad: theta_trim,
            initial_omega_prop_rad_s: omega_trim,
            initial_canard_rad: dc_trim,
            initial_throttle: 1.0,
            start_airborne: false,
            ground_effect: true,
            gusts: None,
        };
        // Settle initial CG depth to exact static equilibrium on the 4-point launch truck
        let static_sag = (card.mass_kg * GRAVITY_MPS2) / (4.0 * card.rail_point_stiffness_n_per_m);
        card.initial_pos_world_m[2] = -card.rail_cg_height_m + static_sag;
        card
    }

    /// 1904 Huffman Prairie catapult-assisted launch, on the conditions the registered
    /// `fs_flyer::simloop::huffman_scenario` declares, each a declared choice where no source publishes it.
    /// The catapult is the registered [`CATAPULT_1904_V1`] 1,400 lb derrick falling weight (`2,073 N` over
    /// `14.6 m`); the rail is `30 m` and the wind near-calm (`2 m/s`), the reason the catapult existed; the air is
    /// the scenario's `1.17 kg/m^3` (summer Dayton at 815 ft, estimated), which `294 K` gives at that height.
    #[must_use]
    pub fn huffman_1904_catapult() -> Self {
        let mut card = Self::kitty_hawk_dec17_1903();
        card.catapult = Some(CATAPULT_1904_V1);
        card.rail_length_m = 30.0;
        card.wind_world_mps = [-2.0, 0.0, 0.0];
        card.rho_kg_m3 = 1.17;
        card.ambient_temp_k = 294.0;
        card
    }

    /// Calm-air, engine-off Kitty Hawk sand skid-landing sandbox for testing unilateral
    /// skid impact + Coulomb friction braking without any artificial termination.
    #[must_use]
    pub fn skid_landing_sandbox(initial_vx_mps: f64, initial_clearance_m: f64) -> Self {
        let mut card = Self::kitty_hawk_dec17_1903();
        card.wind_world_mps = [0.0, 0.0, 0.0];
        card.catapult = None;
        card.initial_pitch_rad = 0.0;
        card.initial_pos_world_m = [0.0, 0.0, -(card.skid_drop_m + initial_clearance_m)];
        card.initial_vel_world_mps = [initial_vx_mps, 0.0, 0.0];
        card.initial_omega_prop_rad_s = 0.0;
        card.initial_canard_rad = 0.0;
        card.initial_throttle = 0.0;
        card.start_airborne = true;
        card
    }

    /// Free airborne cruise card initialized at the exact `wright_openloop_v1()` trim point
    /// for 6-DOF roll/yaw wing-warping and coupled flight verification.
    #[must_use]
    pub fn airborne_trim_cruise(rudder_linked: bool) -> Self {
        let (_, _, _, trim_speed_mps) = *DEC17_TRIM;
        let mut card = Self::kitty_hawk_dec17_1903();
        card.wind_world_mps = [0.0, 0.0, 0.0];
        card.catapult = None;
        card.rudder_linked = rudder_linked;
        card.initial_pos_world_m = [0.0, 0.0, -15.0];
        card.initial_vel_world_mps = [trim_speed_mps, 0.0, 0.0];
        // Pitch, propeller speed and canard already carry this trim from the card.
        card.initial_throttle = 1.0;
        card.start_airborne = true;
        card
    }

    /// Validate all physical parameters and the 3-D solid-body inertia triangle inequality.
    ///
    /// # Errors
    /// Returns [`FlyerSystemError::InvalidCard`] on any non-finite or non-physical parameter.
    pub fn validate(&self) -> Result<(), FlyerSystemError> {
        let pos = [
            ("mass_kg", self.mass_kg),
            ("ixx_kg_m2", self.ixx_kg_m2),
            ("iyy_kg_m2", self.iyy_kg_m2),
            ("izz_kg_m2", self.izz_kg_m2),
            ("prop_inertia_total_kg_m2", self.prop_inertia_total_kg_m2),
            ("rho_kg_m3", self.rho_kg_m3),
            ("ambient_temp_k", self.ambient_temp_k),
            ("rail_length_m", self.rail_length_m),
            ("rail_cg_height_m", self.rail_cg_height_m),
            (
                "rail_point_stiffness_n_per_m",
                self.rail_point_stiffness_n_per_m,
            ),
            ("skid_drop_m", self.skid_drop_m),
            ("skid_half_track_m", self.skid_half_track_m),
            ("sand_stiffness_n_per_m", self.sand_stiffness_n_per_m),
            ("friction_v_reg_mps", self.friction_v_reg_mps),
            ("canard_stop_rad", self.canard_stop_rad),
            ("rudder_area_m2", self.rudder_area_m2),
            ("rudder_chord_m", self.rudder_chord_m),
            ("rudder_half_spacing_m", self.rudder_half_spacing_m),
        ];
        for (name, val) in pos {
            if !val.is_finite() || val <= 0.0 {
                return Err(FlyerSystemError::InvalidCard(format!(
                    "{name} must be finite and > 0, got {val}"
                )));
            }
        }
        let nonneg = [
            ("rail_mu", self.rail_mu),
            (
                "rail_point_damping_n_s_per_m",
                self.rail_point_damping_n_s_per_m,
            ),
            ("sand_damping_n_s_per_m", self.sand_damping_n_s_per_m),
            ("sand_mu", self.sand_mu),
            ("initial_omega_prop_rad_s", self.initial_omega_prop_rad_s),
            ("rudder_warp_slaving_ratio", self.rudder_warp_slaving_ratio),
            ("low_speed_rot_damping_m4[0]", self.low_speed_rot_damping_m4[0]),
            ("low_speed_rot_damping_m4[1]", self.low_speed_rot_damping_m4[1]),
            ("low_speed_rot_damping_m4[2]", self.low_speed_rot_damping_m4[2]),
        ];
        for (name, val) in nonneg {
            if !val.is_finite() || val < 0.0 {
                return Err(FlyerSystemError::InvalidCard(format!(
                    "{name} must be finite and >= 0, got {val}"
                )));
            }
        }
        if !self.wind_world_mps.iter().all(|v| v.is_finite())
            || !self.initial_pos_world_m.iter().all(|v| v.is_finite())
            || !self.initial_vel_world_mps.iter().all(|v| v.is_finite())
            || !self.rail_rest_pitch_rad.is_finite()
            || !self.initial_pitch_rad.is_finite()
            || !self.initial_canard_rad.is_finite()
            || !self.initial_throttle.is_finite()
            || !(0.0..=1.0).contains(&self.initial_throttle)
            || !self.rudder_arm_m.is_finite()
            || !self.rudder_z_center_m.is_finite()
            || !self.induced_yaw_nm_per_rad_at_ref_q.is_finite()
            || !self.skid_front_x_m.is_finite()
            || !self.skid_rear_x_m.is_finite()
            || self.skid_front_x_m <= self.skid_rear_x_m
        {
            return Err(FlyerSystemError::InvalidCard(
                "non-finite vector/attitude or invalid skid span".into(),
            ));
        }
        if let Some(cat) = self.catapult {
            if !cat.pull_force_n.is_finite()
                || cat.pull_force_n < 0.0
                || !cat.pull_length_m.is_finite()
                || cat.pull_length_m < 0.0
            {
                return Err(FlyerSystemError::InvalidCard(
                    "invalid catapult spec".into(),
                ));
            }
        }
        if let Some(gusts) = self.gusts {
            gusts.validate()?;
        }
        self.mass_properties()?;
        Ok(())
    }

    /// Construct the validated `fs-mbd` [`MassProperties`] (enforces triangle inequality).
    ///
    /// # Errors
    /// Returns [`FlyerSystemError::InvalidCard`] if `fs-mbd` rejects the inertia triple.
    pub fn mass_properties(&self) -> Result<MassProperties, FlyerSystemError> {
        MassProperties::new(
            self.mass_kg,
            Vec3::ZERO,
            Vec3::new(self.ixx_kg_m2, self.iyy_kg_m2, self.izz_kg_m2),
        )
        .map_err(|e| FlyerSystemError::InvalidCard(format!("fs-mbd MassProperties: {e}")))
    }

    /// Initial [`RigidBodyState`] for `fs_mbd::component::RigidBody`.
    ///
    /// # Errors
    /// Returns [`FlyerSystemError::RigidBody`] if quaternion or pose validation fails.
    pub fn initial_rigid_body_state(&self) -> Result<RigidBodyState, FlyerSystemError> {
        let orientation =
            UnitQuaternion::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), self.initial_pitch_rad)
                .map_err(|e| FlyerSystemError::RigidBody(e.to_string()))?;
        let pose = Pose::new(to_vec3(self.initial_pos_world_m), orientation)
            .map_err(|e| FlyerSystemError::RigidBody(e.to_string()))?;
        let p_world = to_vec3(v3_scale(self.initial_vel_world_mps, self.mass_kg));
        RigidBodyState::new(pose, p_world, Vec3::ZERO)
            .map_err(|e| FlyerSystemError::RigidBody(e.to_string()))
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

// ============================================================================
// Component 2: FlyerRailSkidContactComponent (6-DOF variational contact)
// ============================================================================

/// State owned by [`FlyerRailSkidContactComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct RailSkidContactState {
    /// Shadow world NED CG position [m].
    pub pos_world_m: [f64; 3],
    /// Shadow body->world orientation.
    pub orientation: UnitQuaternion,
    /// True once the aircraft has lifted clear off the launch rail truck (one-way release).
    pub rail_released: bool,
    /// Diagnostic: true if any launch-truck point carries compressive load this step.
    pub on_rail: bool,
    /// Diagnostic: true if any ash-skid point touches Kitty Hawk sand this step.
    pub skid_in_contact: bool,
    /// Diagnostic: total upward rail normal force [N].
    pub rail_normal_n: f64,
    /// Diagnostic: total upward ash-skid sand normal force [N].
    pub skid_normal_n: f64,
    /// Diagnostic: total horizontal ash-skid friction magnitude [N].
    pub skid_friction_n: f64,
    /// Diagnostic: peak upward ash-skid normal force recorded [N].
    pub peak_skid_normal_n: f64,
    /// Diagnostic: maximum sand penetration depth recorded [m].
    pub peak_skid_penetration_m: f64,
    /// Diagnostic: cumulative horizontal sliding distance on sand [m].
    pub sliding_distance_m: f64,
}

impl RailSkidContactState {
    /// Construct initial rail/skid contact state aligned with `card`.
    ///
    /// # Errors
    /// Returns [`FlyerSystemError::RigidBody`] if initial orientation fails.
    pub fn initial(card: &FlyerDynamicCard) -> Result<Self, FlyerSystemError> {
        let orientation =
            UnitQuaternion::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), card.initial_pitch_rad)
                .map_err(|e| FlyerSystemError::RigidBody(e.to_string()))?;
        Ok(Self {
            pos_world_m: card.initial_pos_world_m,
            orientation,
            rail_released: card.start_airborne,
            on_rail: !card.start_airborne,
            skid_in_contact: false,
            rail_normal_n: 0.0,
            skid_normal_n: 0.0,
            skid_friction_n: 0.0,
            peak_skid_normal_n: 0.0,
            peak_skid_penetration_m: 0.0,
            sliding_distance_m: 0.0,
        })
    }

    /// Stored elastic contact potential (ash skids + launch truck) + 1904 catapult
    /// falling-weight gravitational potential [J].
    #[must_use]
    pub fn stored_energy_j(&self, card: &FlyerDynamicCard) -> f64 {
        let mut u = 0.0;
        // 1. 4 ash-skid points against Kitty Hawk sand plane z = 0
        for r_body in skid_contact_points(card) {
            let rw = from_vec3(self.orientation.rotate_body_to_world(to_vec3(r_body)));
            let pen = self.pos_world_m[2] + rw[2];
            if pen > 0.0 {
                u += 0.5 * card.sand_stiffness_n_per_m * pen * pen;
            }
        }
        // 2. 4 launch-truck cradle points on the flat monorail (while unreleased and over it)
        if !self.rail_released {
            for r_body in rail_truck_points(card) {
                let rw = from_vec3(self.orientation.rotate_body_to_world(to_vec3(r_body)));
                let pen = rail_penetration(card, self.pos_world_m, rw);
                if pen > 0.0 {
                    u += 0.5 * card.rail_point_stiffness_n_per_m * pen * pen;
                }
            }
        }
        // 3. Optional 1904 Huffman Prairie catapult falling-weight potential energy
        if let Some(cat) = card.catapult {
            let rem = (cat.pull_length_m - self.pos_world_m[0]).max(0.0);
            u += cat.pull_force_n * rem;
        }
        u
    }
}

/// 4 ash-skid contact point body-frame offsets from CG (FRD: +x forward, +y right, +z down).
fn skid_contact_points(card: &FlyerDynamicCard) -> [[f64; 3]; 4] {
    [
        [card.skid_front_x_m, -card.skid_half_track_m, card.skid_drop_m],
        [card.skid_front_x_m, card.skid_half_track_m, card.skid_drop_m],
        [card.skid_rear_x_m, -card.skid_half_track_m, card.skid_drop_m],
        [card.skid_rear_x_m, card.skid_half_track_m, card.skid_drop_m],
    ]
}

/// 4 launch-truck cradle support points in body FRD frame, pre-tilted by `-rail_rest_pitch_rad`
/// so all 4 points sit flush on the horizontal monorail at the nominal launch pitch attitude.
fn rail_truck_points(card: &FlyerDynamicCard) -> [[f64; 3]; 4] {
    let c = det::cos(-card.rail_rest_pitch_rad);
    let s = det::sin(-card.rail_rest_pitch_rad);
    // Rotate horizontal truck pad positions (lx, ly, 0) into body FRD frame:
    // world = R_y(+theta_rest) * body  =>  body = R_y(-theta_rest) * world
    // R_y(a) * [lx, ly, 0] = [c*lx, ly, -s*lx]
    let pads = [
        [1.2, -0.6],
        [1.2, 0.6],
        [-1.2, -0.6],
        [-1.2, 0.6],
    ];
    pads.map(|[lx, ly]| [c * lx, ly, -s * lx])
}

/// Penetration of one launch-truck pad into the flat monorail [m]: positive
/// while compressed, negative while clear, and negative infinity once the pad's
/// world `x` is past the rail end, where the rail offers no support at all.
#[inline]
fn rail_penetration(
    card: &FlyerDynamicCard,
    cg_world_m: [f64; 3],
    pad_offset_world_m: [f64; 3],
) -> f64 {
    if cg_world_m[0] + pad_offset_world_m[0] > card.rail_length_m {
        return f64::NEG_INFINITY;
    }
    cg_world_m[2] + pad_offset_world_m[2] + card.rail_cg_height_m
}

/// Geometric variational 6-DOF unilateral launch-rail truck & Kitty Hawk sand ash-skid contact.
///
/// Port layout:
/// - `airframe_force` (`FlowIn`, width 3, `MechanicalForceVelocity`): `-v_mid_world` -> `+F_contact_world`
/// - `airframe_torque` (`FlowIn`, width 3, `RotationalTorqueAngularVelocity`): `-omega_mid_body` -> `+tau_contact_body`
/// - `heat` (`EffortIn`, width 1, `Heat`): `T_amb_k` -> `-P_skid_heat_w`
#[derive(Debug, Clone)]
pub struct FlyerRailSkidContactComponent {
    card: FlyerDynamicCard,
    ports: [PortSpec; 3],
}

impl FlyerRailSkidContactComponent {
    /// Construct the unilateral rail & ash-skid contact component from `card`.
    #[must_use]
    pub fn new(card: FlyerDynamicCard) -> Self {
        let ports = [
            PortSpec::power(
                sid("airframe_force"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                nz(3),
            )
            .expect("contact.airframe_force"),
            PortSpec::power(
                sid("airframe_torque"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::FlowIn,
                nz(3),
            )
            .expect("contact.airframe_torque"),
            PortSpec::heat(sid("heat"), PortRole::EffortIn).expect("contact.heat"),
        ];
        Self { card, ports }
    }
}

impl Component for FlyerRailSkidContactComponent {
    type State = RailSkidContactState;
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
        let v_mid_world = [-inputs[0], -inputs[1], -inputs[2]];
        let omega_mid_body = [-inputs[3], -inputs[4], -inputs[5]];
        let t_amb_k = inputs[6];
        if !(t_amb_k > 0.0) {
            return Err(FlyerSystemError::InvalidTemperature(t_amb_k));
        }

        let x0 = old.pos_world_m;
        let dx = v3_scale(v_mid_world, dt_s);
        let x1 = v3_add(x0, dx);
        let q0 = old.orientation;
        let dtheta_vec = v3_scale(omega_mid_body, dt_s);
        let q1 = q0
            .right_exp(to_vec3(dtheta_vec))
            .map_err(|e| FlyerSystemError::RigidBody(e.to_string()))?;
        let scale_rot = exp_midpoint_rot_scale(v3_norm(dtheta_vec));

        // Helper closures for R_bar * u and R_bar^T * w (exact adjoint pair)
        let r_bar_mul = |u: [f64; 3]| -> [f64; 3] {
            let a = from_vec3(q0.rotate_body_to_world(to_vec3(u)));
            let b = from_vec3(q1.rotate_body_to_world(to_vec3(u)));
            v3_scale(v3_add(a, b), 0.5)
        };
        let r_bar_t_mul = |w: [f64; 3]| -> [f64; 3] {
            let a = from_vec3(q0.rotate_world_to_body(to_vec3(w)));
            let b = from_vec3(q1.rotate_world_to_body(to_vec3(w)));
            v3_scale(v3_add(a, b), 0.5)
        };

        let mut f_el_world = [0.0_f64; 3];
        let mut tau_el_body = [0.0_f64; 3];
        let mut f_diss_world = [0.0_f64; 3];
        let mut tau_diss_body = [0.0_f64; 3];

        let mut u0 = 0.0_f64;
        let mut u1 = 0.0_f64;

        let mut skid_normal_total = 0.0_f64;
        let mut skid_fric_total = 0.0_f64;
        let mut max_skid_pen = 0.0_f64;
        let mut any_skid_contact = false;
        let mut slip_dist_step = 0.0_f64;

        // 1. 4 ash-skid contact points on Kitty Hawk sand plane (z = 0)
        for r_body in skid_contact_points(&self.card) {
            let rw0 = from_vec3(q0.rotate_body_to_world(to_vec3(r_body)));
            let rw1 = from_vec3(q1.rotate_body_to_world(to_vec3(r_body)));
            let p0 = x0[2] + rw0[2];
            let p1 = x1[2] + rw1[2];
            if p0 < -SKID_TOUCH_BAND_M && p1 > 0.0 {
                // First touch inside this step. End it with the point a hair above
                // the sand, so the contact opens between steps.
                let to_touch = (-0.5 * SKID_TOUCH_BAND_M - p0) / (p1 - p0) * dt_s;
                if to_touch > 0.0 && to_touch < dt_s {
                    return Ok(Proposal::Shorten { dt_s: to_touch });
                }
            }
            if p0 > 0.0 {
                u0 += 0.5 * self.card.sand_stiffness_n_per_m * p0 * p0;
            }
            if p1 > 0.0 {
                u1 += 0.5 * self.card.sand_stiffness_n_per_m * p1 * p1;
            }
            if p0 <= 0.0 && p1 <= 0.0 {
                continue;
            }
            let f_el_n = unilateral_quadratic_secant(self.card.sand_stiffness_n_per_m, p0, p1);
            let f_n_w = [0.0, 0.0, -f_el_n];
            let tau_n_b = v3_scale(v3_cross(r_body, r_bar_t_mul(f_n_w)), scale_rot);
            f_el_world = v3_add(f_el_world, f_n_w);
            tau_el_body = v3_add(tau_el_body, tau_n_b);

            let pen_pos = 0.5 * (p0.max(0.0) + p1.max(0.0));
            max_skid_pen = max_skid_pen.max(p1.max(0.0));
            if pen_pos > 0.0 {
                any_skid_contact = true;
                let s_ramp = pen_pos / (pen_pos + DAMP_SMOOTH_M);
                let v_pt = v3_add(
                    v_mid_world,
                    r_bar_mul(v3_scale(v3_cross(omega_mid_body, r_body), scale_rot)),
                );
                // Non-adhesive normal sand damping (resists v_pt[2]; never pulls downward)
                let f_z_damp_raw = -self.card.sand_damping_n_s_per_m * s_ramp * v_pt[2];
                // Total upward force = f_el_n - f_z_damp >= 0  =>  f_z_damp <= f_el_n
                let f_z_damp = f_z_damp_raw.min(f_el_n);
                let n_compressive = (f_el_n - f_z_damp).max(0.0);
                skid_normal_total += n_compressive;

                // Regularized isotropic 2-D Coulomb ash-on-sand friction
                let vt = (v_pt[0] * v_pt[0] + v_pt[1] * v_pt[1]).sqrt();
                let coeff = self.card.sand_mu
                    * n_compressive
                    * tanh_over_x(vt / self.card.friction_v_reg_mps)
                    / self.card.friction_v_reg_mps;
                let fx_f = -coeff * v_pt[0];
                let fy_f = -coeff * v_pt[1];
                skid_fric_total += (fx_f * fx_f + fy_f * fy_f).sqrt();
                slip_dist_step = slip_dist_step.max(vt * dt_s);

                let f_d_w = [fx_f, fy_f, f_z_damp];
                let tau_d_b = v3_scale(v3_cross(r_body, r_bar_t_mul(f_d_w)), scale_rot);
                f_diss_world = v3_add(f_diss_world, f_d_w);
                tau_diss_body = v3_add(tau_diss_body, tau_d_b);
            }
        }

        // 2. 4-point launch monorail truck unilateral support (active until released)
        let mut rail_normal_total = 0.0_f64;
        let mut any_rail_contact = false;
        let mut any_rail_pen_at_end = false;
        let mut max_rail_p1 = f64::NEG_INFINITY;
        // Elastic energy that truck pads carry at the start of a step and hand
        // to the dolly by leaving the rail end during it [J].
        let mut released_j = 0.0_f64;
        if !old.rail_released {
            let rail_end = self.card.rail_length_m;
            for r_body in rail_truck_points(&self.card) {
                let rw0 = from_vec3(q0.rotate_body_to_world(to_vec3(r_body)));
                let rw1 = from_vec3(q1.rotate_body_to_world(to_vec3(r_body)));
                // `stored_energy_j` counts a pad while its world x is over the rail.
                let x_pad0 = x0[0] + rw0[0];
                let over0 = x_pad0 <= rail_end;
                let over1 = x1[0] + rw1[0] <= rail_end;
                let p0 = if over0 {
                    x0[2] + rw0[2] + self.card.rail_cg_height_m
                } else {
                    f64::NEG_INFINITY
                };
                let p1 = if over1 {
                    x1[2] + rw1[2] + self.card.rail_cg_height_m
                } else {
                    f64::NEG_INFINITY
                };
                if over1 {
                    max_rail_p1 = max_rail_p1.max(p1);
                }
                if p0 > 0.0 {
                    u0 += 0.5 * self.card.rail_point_stiffness_n_per_m * p0 * p0;
                }
                if p1 > 0.0 {
                    u1 += 0.5 * self.card.rail_point_stiffness_n_per_m * p1 * p1;
                    any_rail_pen_at_end = true;
                }
                if p0 > 0.0 && !over1 {
                    // A loaded pad runs off the rail end inside this step. Away from
                    // the end that is an event: end the step with the pad just short of
                    // it, so the support changes between steps and never under a Newton
                    // iteration. Inside the band the pad leaves with this step: it does
                    // no work over it, and the elastic energy it started with is
                    // released into the dolly (booked below as heat).
                    let v_pad_x = v3_add(
                        v_mid_world,
                        r_bar_mul(v3_scale(v3_cross(omega_mid_body, r_body), scale_rot)),
                    )[0];
                    if x_pad0 <= rail_end - RAIL_END_BAND_M && v_pad_x > 0.0 {
                        let to_band = (rail_end - 0.5 * RAIL_END_BAND_M - x_pad0) / v_pad_x;
                        if to_band > 0.0 && to_band < dt_s {
                            return Ok(Proposal::Shorten { dt_s: to_band });
                        }
                    }
                    released_j += 0.5 * self.card.rail_point_stiffness_n_per_m * p0 * p0;
                    continue;
                }
                if p0 <= 0.0 && p1 <= 0.0 {
                    continue;
                }
                // The rail is flat: its support is vertical and does no work along x.
                let f_el_n =
                    unilateral_quadratic_secant(self.card.rail_point_stiffness_n_per_m, p0, p1);
                let f_n_pt = [0.0, 0.0, -f_el_n];
                let tau_n_b = v3_scale(v3_cross(r_body, r_bar_t_mul(f_n_pt)), scale_rot);
                f_el_world[2] -= f_el_n;
                tau_el_body = v3_add(tau_el_body, tau_n_b);

                let pen_pos = 0.5 * (p0.max(0.0) + p1.max(0.0));
                if pen_pos > 0.0 {
                    any_rail_contact = true;
                    let s_ramp = pen_pos / (pen_pos + DAMP_SMOOTH_M);
                    let v_pt = v3_add(
                        v_mid_world,
                        r_bar_mul(v3_scale(v3_cross(omega_mid_body, r_body), scale_rot)),
                    );
                    let f_z_damp_raw = -self.card.rail_point_damping_n_s_per_m * s_ramp * v_pt[2];
                    let f_z_damp = f_z_damp_raw.min(f_el_n);
                    let n_comp = (f_el_n - f_z_damp).max(0.0);
                    rail_normal_total += n_comp;

                    // Iron-wheel dolly rolling resistance along +x rail + lateral guideway friction
                    let fx_roll = -self.card.rail_mu
                        * n_comp
                        * tanh_over_x(v_pt[0].abs() / self.card.friction_v_reg_mps)
                        * (v_pt[0] / self.card.friction_v_reg_mps);
                    let fy_guide = -RAIL_GUIDEWAY_DAMPING_N_S_PER_M * s_ramp * v_pt[1];
                    let f_d_w = [fx_roll, fy_guide, f_z_damp];
                    let tau_d_b = v3_scale(v3_cross(r_body, r_bar_t_mul(f_d_w)), scale_rot);
                    f_diss_world = v3_add(f_diss_world, f_d_w);
                    tau_diss_body = v3_add(tau_diss_body, tau_d_b);
                }
            }
        }
        // Release the rail truck once no pad is over the rail any more and all are
        // clear of it (or past its end): V_rail is 0 identically at release, so
        // stored_energy_j stays continuous there.
        let next_rail_released = old.rail_released
            || (!any_rail_pen_at_end
                && !any_rail_contact
                && (max_rail_p1 < -0.02 || x1[0] > self.card.rail_length_m));

        // 3. Optional 1904 Huffman Prairie catapult derrick falling weight (conservative potential!)
        if let Some(cat) = self.card.catapult {
            let rem0 = (cat.pull_length_m - x0[0]).max(0.0);
            let rem1 = (cat.pull_length_m - x1[0]).max(0.0);
            u0 += cat.pull_force_n * rem0;
            u1 += cat.pull_force_n * rem1;
            // rem(x) = max(0, L - x)  =>  -(u1 - u0) = F_tow * (1 - ramp_secant(x0, x1, L)) * (x1 - x0)
            let active_frac = 1.0 - ramp_secant(x0[0], x1[0], cat.pull_length_m);
            f_el_world[0] += cat.pull_force_n * active_frac;
        }

        let f_total_world = v3_add(f_el_world, f_diss_world);
        let tau_total_body = v3_add(tau_el_body, tau_diss_body);

        let p_diss_raw =
            -(v3_dot(f_diss_world, v_mid_world) + v3_dot(tau_diss_body, omega_mid_body));
        let diss_scale = v3_norm(f_diss_world) * v3_norm(v_mid_world)
            + v3_norm(tau_diss_body) * v3_norm(omega_mid_body)
            + 1.0;
        if p_diss_raw < -1.0e-9 * diss_scale {
            return Err(FlyerSystemError::SecondLawViolation { power_w: p_diss_raw });
        }
        let p_diss = p_diss_raw.max(0.0);
        // The released pad energy leaves the aircraft as heat in the dolly.
        let dissipated_j = p_diss * dt_s + released_j;
        let q_heat = -(dissipated_j / dt_s);

        outputs[0..3].copy_from_slice(&f_total_world);
        outputs[3..6].copy_from_slice(&tau_total_body);
        outputs[6] = q_heat;

        *new = RailSkidContactState {
            pos_world_m: x1,
            orientation: q1,
            rail_released: next_rail_released,
            on_rail: any_rail_contact,
            skid_in_contact: any_skid_contact,
            rail_normal_n: rail_normal_total,
            skid_normal_n: skid_normal_total,
            skid_friction_n: skid_fric_total,
            peak_skid_normal_n: old.peak_skid_normal_n.max(skid_normal_total),
            peak_skid_penetration_m: old.peak_skid_penetration_m.max(max_skid_pen),
            sliding_distance_m: old.sliding_distance_m + slip_dist_step,
        };

        let stored_change_j = u1 - u0;
        let scale_j = u0
            + u1
            + dissipated_j
            + (v3_norm(f_total_world) * v3_norm(v_mid_world) * dt_s)
            + (v3_norm(tau_total_body) * v3_norm(omega_mid_body) * dt_s)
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

impl FlyerRailSkidContactComponent {
    fn eval_jvp(
        &self,
        old: &RailSkidContactState,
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
        let x0 = old.pos_world_m;
        let x1 = d3_add(d3_const(x0), d3_scale_f(v_mid_w, dt_s));
        let q0 = old.orientation;
        let dtheta = d3_scale_f(omega_mid_b, dt_s);
        let q1 = dq_right_exp(q0, dtheta);
        let scale_rot = exp_midpoint_rot_scale_dual(dtheta);

        let r_bar_mul = |u: [Dual; 3]| -> [Dual; 3] {
            let q0c = q0.components();
            let q0d = [
                Dual::c(q0c[0]),
                Dual::c(q0c[1]),
                Dual::c(q0c[2]),
                Dual::c(q0c[3]),
            ];
            let a = dq_rotate_body_to_world(q0d, u);
            let b = dq_rotate_body_to_world(q1, u);
            d3_scale_f(d3_add(a, b), 0.5)
        };
        let r_bar_t_mul = |w: [Dual; 3]| -> [Dual; 3] {
            let q0c = q0.components();
            let q0d = [
                Dual::c(q0c[0]),
                Dual::c(q0c[1]),
                Dual::c(q0c[2]),
                Dual::c(q0c[3]),
            ];
            let a = dq_rotate_world_to_body(q0d, w);
            let b = dq_rotate_world_to_body(q1, w);
            d3_scale_f(d3_add(a, b), 0.5)
        };

        let mut f_el_w = [Dual::c(0.0); 3];
        let mut tau_el_b = [Dual::c(0.0); 3];
        let mut f_diss_w = [Dual::c(0.0); 3];
        let mut tau_diss_b = [Dual::c(0.0); 3];
        let inv_vreg2 = 1.0 / (self.card.friction_v_reg_mps * self.card.friction_v_reg_mps);

        // 1. 4 ash-skid contact points on Kitty Hawk sand plane (z = 0)
        for r_body in skid_contact_points(&self.card) {
            let rw0 = from_vec3(q0.rotate_body_to_world(to_vec3(r_body)));
            let rw1 = dq_rotate_body_to_world(q1, d3_const(r_body));
            let p0 = x0[2] + rw0[2];
            let p1 = x1[2].add(rw1[2]);
            if p0 <= 0.0 && p1.v <= 0.0 {
                continue;
            }
            let f_el_n = unilateral_quadratic_secant_dual(self.card.sand_stiffness_n_per_m, p0, p1);
            let f_n_w = [Dual::c(0.0), Dual::c(0.0), f_el_n.neg()];
            let tau_n_b = d3_scale(d3_cross(d3_const(r_body), r_bar_t_mul(f_n_w)), scale_rot);
            f_el_w = d3_add(f_el_w, f_n_w);
            tau_el_b = d3_add(tau_el_b, tau_n_b);

            let pen_pos = Dual::c(p0.max(0.0)).add(p1.max_zero()).scale(0.5);
            if pen_pos.v > 0.0 {
                let s_ramp = pen_pos.div(pen_pos.add(Dual::c(DAMP_SMOOTH_M)));
                let v_pt = d3_add(
                    v_mid_w,
                    r_bar_mul(d3_scale(d3_cross(omega_mid_b, d3_const(r_body)), scale_rot)),
                );
                let f_z_damp_raw = s_ramp
                    .mul(v_pt[2])
                    .scale(-self.card.sand_damping_n_s_per_m);
                let f_z_damp = f_z_damp_raw.min_dual(f_el_n);
                let n_comp = f_el_n.sub(f_z_damp).max_zero();

                let vt_sq_reg = v_pt[0].mul(v_pt[0]).add(v_pt[1].mul(v_pt[1])).scale(inv_vreg2);
                let coeff = n_comp
                    .mul(tanh_over_sqrt_dual(vt_sq_reg))
                    .scale(self.card.sand_mu / self.card.friction_v_reg_mps);
                let fx_f = coeff.mul(v_pt[0]).neg();
                let fy_f = coeff.mul(v_pt[1]).neg();
                let f_d_w = [fx_f, fy_f, f_z_damp];
                let tau_d_b = d3_scale(d3_cross(d3_const(r_body), r_bar_t_mul(f_d_w)), scale_rot);
                f_diss_w = d3_add(f_diss_w, f_d_w);
                tau_diss_b = d3_add(tau_diss_b, tau_d_b);
            }
        }

        // 2. 4-point launch monorail truck unilateral support
        if !old.rail_released {
            let rail_end = self.card.rail_length_m;
            for r_body in rail_truck_points(&self.card) {
                let rw0 = from_vec3(q0.rotate_body_to_world(to_vec3(r_body)));
                let rw1 = dq_rotate_body_to_world(q1, d3_const(r_body));
                let x_pad0 = x0[0] + rw0[0];
                let over0 = x_pad0 <= rail_end;
                let over1 = x1[0].v + rw1[0].v <= rail_end;
                let p0 = if over0 {
                    x0[2] + rw0[2] + self.card.rail_cg_height_m
                } else {
                    f64::NEG_INFINITY
                };
                if p0 > 0.0 && !over1 {
                    continue;
                }
                let p1 = if over1 {
                    x1[2].add(rw1[2]).add(Dual::c(self.card.rail_cg_height_m))
                } else {
                    Dual::c(f64::NEG_INFINITY)
                };
                if p0 <= 0.0 && p1.v <= 0.0 {
                    continue;
                }
                let f_el_n = unilateral_quadratic_secant_dual(
                    self.card.rail_point_stiffness_n_per_m,
                    p0,
                    p1,
                );
                let f_n_pt = [Dual::c(0.0), Dual::c(0.0), f_el_n.neg()];
                let tau_n_b = d3_scale(d3_cross(d3_const(r_body), r_bar_t_mul(f_n_pt)), scale_rot);
                f_el_w[2] = f_el_w[2].sub(f_el_n);
                tau_el_b = d3_add(tau_el_b, tau_n_b);

                let pen_pos = Dual::c(p0.max(0.0)).add(p1.max_zero()).scale(0.5);
                if pen_pos.v > 0.0 {
                    let s_ramp = pen_pos.div(pen_pos.add(Dual::c(DAMP_SMOOTH_M)));
                    let v_pt = d3_add(
                        v_mid_w,
                        r_bar_mul(d3_scale(d3_cross(omega_mid_b, d3_const(r_body)), scale_rot)),
                    );
                    let f_z_damp_raw = s_ramp
                        .mul(v_pt[2])
                        .scale(-self.card.rail_point_damping_n_s_per_m);
                    let f_z_damp = f_z_damp_raw.min_dual(f_el_n);
                    let n_comp = f_el_n.sub(f_z_damp).max_zero();

                    let vx_sq_reg = v_pt[0].mul(v_pt[0]).scale(inv_vreg2);
                    let fx_roll = n_comp
                        .mul(tanh_over_sqrt_dual(vx_sq_reg))
                        .mul(v_pt[0])
                        .scale(-self.card.rail_mu / self.card.friction_v_reg_mps);
                    let fy_guide = s_ramp
                        .mul(v_pt[1])
                        .scale(-RAIL_GUIDEWAY_DAMPING_N_S_PER_M);
                    let f_d_w = [fx_roll, fy_guide, f_z_damp];
                    let tau_d_b =
                        d3_scale(d3_cross(d3_const(r_body), r_bar_t_mul(f_d_w)), scale_rot);
                    f_diss_w = d3_add(f_diss_w, f_d_w);
                    tau_diss_b = d3_add(tau_diss_b, tau_d_b);
                }
            }
        }

        // 3. Optional 1904 Huffman Prairie catapult derrick falling weight
        if let Some(cat) = self.card.catapult {
            let active_frac = Dual::c(1.0).sub(ramp_secant_dual(x0[0], x1[0], cat.pull_length_m));
            f_el_w[0] = f_el_w[0].add(active_frac.scale(cat.pull_force_n));
        }

        let f_total_w = d3_add(f_el_w, f_diss_w);
        let tau_total_b = d3_add(tau_el_b, tau_diss_b);
        let p_diss_raw = d3_dot(f_diss_w, v_mid_w)
            .add(d3_dot(tau_diss_b, omega_mid_b))
            .neg();
        let p_diss = p_diss_raw.max_zero();
        // `released_j` depends only on `old`, so its derivative wrt `inputs` is 0.
        let q_heat = p_diss.neg();

        d_outputs[0] = f_total_w[0].d;
        d_outputs[1] = f_total_w[1].d;
        d_outputs[2] = f_total_w[2].d;
        d_outputs[3] = tau_total_b[0].d;
        d_outputs[4] = tau_total_b[1].d;
        d_outputs[5] = tau_total_b[2].d;
        d_outputs[6] = q_heat.d;
    }
}

impl PortTangent for FlyerRailSkidContactComponent {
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
        if !(inputs[6] > 0.0) {
            return Err(FlyerSystemError::InvalidTemperature(inputs[6]));
        }
        self.eval_jvp(old, dt_s, inputs, d_inputs, d_outputs);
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
        if !(inputs[6] > 0.0) {
            return Err(FlyerSystemError::InvalidTemperature(inputs[6]));
        }
        let mut unit = [0.0_f64; 7];
        let mut col = [0.0_f64; 7];
        // Input 6 (T_amb_k) affects only receipt entropy, never port outputs.
        for k in 0..6 {
            unit[k] = 1.0;
            self.eval_jvp(old, dt_s, inputs, &unit, &mut col);
            unit[k] = 0.0;
            let mut acc = 0.0_f64;
            for r in 0..7 {
                acc += bar_outputs[r] * col[r];
            }
            bar_inputs[k] = acc;
        }
        bar_inputs[6] = 0.0;
        Ok(())
    }
}

// ============================================================================
// Sealed 6-DOF Wright Flyer System Wrapper
// ============================================================================

/// Pilot / external control commands held for one step of [`FlyerFlightSystem`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlyerControls {
    /// Canard deflection commanded on the control port [rad] (+nose-up), before
    /// any [`PitchDamper`] correction.
    pub delta_canard_rad: f64,
    /// Wing-warping command [rad] (+right-wing-down; drives linked rudder if enabled).
    pub warp_cmd_rad: f64,
    /// Engine throttle fraction in `[0, 1]`.
    pub throttle: f64,
    /// World NED wind velocity [m/s].
    pub wind_world_mps: [f64; 3],
    /// Pitch damper added to the canard command before each step, when present.
    pub assist: Option<PitchDamper>,
}

/// Bank beyond which the damper stops holding a pitch attitude and only damps the pitch rate [rad]. Euler pitch is
/// the nose's elevation only while the wings are near level; past a right angle it has turned the other way.
const DAMPER_LEVEL_ROLL_RAD: f64 = 60.0_f64.to_radians();

/// A pitch damper the engine applies to the canard command before each step:
/// `command - k_theta * (pitch - pitch_ref) - k_q * pitch_rate` while the wings are near
/// level, `command - k_q * pitch_rate` in a steep bank, the correction held within
/// `authority_rad`, only once the launch rail has released, and never for an aircraft the sand
/// holds or below the lattice's flying speed. The gains are the ones the kernel's emergence
/// tests were written with. They are hand-tuned for this model and are not a historical pilot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PitchDamper {
    /// Pitch attitude the damper holds [rad].
    pub pitch_ref_rad: f64,
    /// Deflection per radian of pitch error.
    pub k_theta: f64,
    /// Deflection per radian per second of pitch rate.
    pub k_q: f64,
    /// Largest correction added to the command [rad].
    pub authority_rad: f64,
}

impl PitchDamper {
    /// The emergence tests' damper, holding 0.02 rad (1.1 degrees) above the launch pitch.
    #[must_use]
    pub fn emergence_test(card: &FlyerDynamicCard) -> Self {
        Self {
            pitch_ref_rad: card.initial_pitch_rad + 0.02,
            k_theta: 1.4,
            k_q: 0.55,
            authority_rad: 0.35,
        }
    }
}

/// What the aircraft is doing, read from the accepted state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// The launch truck still carries load.
    OnRail = 0,
    /// Off the rail, not on the skids.
    Airborne = 1,
    /// Skids on the sand, still moving.
    OnSkids = 2,
    /// On the skids below [`REST_SPEED_MPS`] for at least [`REST_HOLD_S`].
    Stopped = 3,
}

/// Number of `f64` words [`FlyerFlightSystem::snapshot_into`] writes.
pub const SNAPSHOT_F64S: usize = 48;

/// Complete physical snapshot of the 6-DOF convergence Wright Flyer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlyerDynamicSnapshot {
    /// Simulation time [s].
    pub time_s: f64,
    /// Accepted `fs_system::System` steps.
    pub steps: u64,
    /// World NED position `[x_forward, y_right, z_down]` [m].
    pub pos_world_m: [f64; 3],
    /// CG altitude above Kitty Hawk sand `-z` [m].
    pub altitude_m: f64,
    /// World NED velocity `[vx, vy, vz]` [m/s].
    pub vel_world_mps: [f64; 3],
    /// Aerospace ZYX Euler angles `[roll_phi, pitch_theta, yaw_psi]` [rad].
    pub euler_rad: [f64; 3],
    /// Body FRD angular velocity `[p_roll, q_pitch, r_yaw]` [rad/s].
    pub omega_body_rad_s: [f64; 3],
    /// Twin-propeller common shaft speed [rad/s].
    pub omega_prop_rad_s: f64,
    /// Airspeed magnitude [m/s].
    pub airspeed_mps: f64,
    /// Angle of attack [rad].
    pub alpha_rad: f64,
    /// Sideslip angle [rad].
    pub beta_rad: f64,
    /// Body-up circulatory lift [N].
    pub lift_n: f64,
    /// Total aerodynamic drag [N].
    pub drag_n: f64,
    /// Combined twin-propeller thrust [N].
    pub thrust_n: f64,
    /// True if coupled `fs-flyer` Weissinger VLM + BEMT solver executed on the last step.
    pub used_weissinger_bemt: bool,
    /// True while launch rail truck carries compressive load.
    pub on_rail: bool,
    /// True once launch rail truck has released cleanly.
    pub rail_released: bool,
    /// True while ash skids touch Kitty Hawk sand.
    pub skid_in_contact: bool,
    /// Upward rail normal reaction [N].
    pub rail_normal_n: f64,
    /// Upward ash-skid normal reaction [N].
    pub skid_normal_n: f64,
    /// Horizontal ash-skid Coulomb friction force [N].
    pub skid_friction_n: f64,
    /// Cumulative ash-skid sliding distance [m].
    pub sliding_distance_m: f64,
    /// Airframe mechanical energy `KE_trans + KE_rot + m*g*h` [J].
    pub airframe_energy_j: f64,
    /// First-Law cumulative energy residual from `fs_system::Ledger` [J].
    pub ledger_energy_residual_j: f64,
    /// Second-Law cumulative entropy generated from `fs_system::Ledger` [J/K].
    pub ledger_entropy_generated_j_per_k: f64,
    /// Heat dissipated into the atmosphere (drag wake + propeller slipstream + air damping) [J].
    pub atmosphere_heat_j: f64,
    /// Heat dissipated into the rail / Kitty Hawk sand (rolling + ash-skid Coulomb friction + compaction) [J].
    pub ground_skid_heat_j: f64,
    /// Canard deflection commanded on the control port [rad], before any damper.
    pub commanded_canard_rad: f64,
    /// Canard deflection applied after the damper [rad], held at the stop.
    pub applied_canard_rad: f64,
    /// Wing-warp command on the control port [rad].
    pub commanded_warp_rad: f64,
    /// World NED wind held on the wind boundary [m/s].
    pub wind_world_mps: [f64; 3],
    /// Weight of the lattice solution against the fixed low-speed closure, 0 to 1.
    pub lattice_weight: f64,
    /// Aerodynamic load torque on both propellers together [N*m].
    pub prop_torque_nm: f64,
    /// Gross mass [kg].
    pub mass_kg: f64,
    /// Weight [N].
    pub weight_n: f64,
    /// True while the pitch damper is active.
    pub assist_active: bool,
    /// Newton iterations of the last accepted step.
    pub newton_iterations: u32,
    /// Length of the last accepted step [s].
    pub dt_accepted_s: f64,
    /// What the aircraft is doing.
    pub outcome: Outcome,
    /// Times the last accepted step was shortened before it was taken.
    pub shortenings: u32,
}

/// Sealed 6-DOF convergence Wright Flyer system stepped by [`fs_system::System`].
pub struct FlyerFlightSystem {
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

impl FlyerFlightSystem {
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

        let mut system = b.seal().expect("seal FlyerFlightSystem");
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

fn format_sys_err(err: &SystemError) -> String {
    format!("{err:?}")
}

/// The refusal itself when it does not depend on how long the step was, so that a shorter
/// step cannot cure it: a port that carried a non-finite number, a non-physical temperature,
/// or a cancellation. `None` when the step is worth retrying shorter.
fn step_length_independent(err: &SystemError) -> Option<FlyerSystemError> {
    if let SystemError::Component { error, .. } = err {
        if let Some(owner) = error.downcast_ref::<FlyerSystemError>() {
            return match owner {
                FlyerSystemError::NonFiniteInput => Some(FlyerSystemError::NonFiniteInput),
                FlyerSystemError::InvalidTemperature(t) => Some(FlyerSystemError::InvalidTemperature(*t)),
                _ => None,
            };
        }
    }
    matches!(err, SystemError::Cancelled).then_some(FlyerSystemError::Cancelled)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_ports::component::conformance::{Case, Observed, check_component};

    fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
        let pool = ArenaPool::new(ArenaConfig::default());
        pool.scope(|arena| {
            let key = StreamKey {
                seed: 1903,
                kernel_id: 7,
                tile: 0,
                iteration: 1,
            };
            let cx = Cx::new(gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            f(&cx)
        })
    }

    #[test]
    fn all_three_flyer_components_pass_fs_ports_conformance() {
        let gate = CancelGate::new_clock_free();
        let card = FlyerDynamicCard::airborne_trim_cruise(true);
        let dt = 1.0 / 120.0;

        // 1. Native fs_mbd::component::RigidBody with Flyer 6-DOF MassProperties
        let props = card.mass_properties().expect("valid 3-D Flyer inertia");
        let gravity = Gravity::new(Vec3::new(0.0, 0.0, GRAVITY_MPS2)).unwrap();
        let body_comp = RigidBody::new(RigidBodyIntegrator::new(gravity), props).unwrap();
        let body_state = card.initial_rigid_body_state().unwrap();
        let body_stale = RigidBodyState::new(
            Pose::new(Vec3::new(50.0, 2.0, -5.0), UnitQuaternion::IDENTITY).unwrap(),
            Vec3::new(100.0, 10.0, -20.0),
            Vec3::new(5.0, -3.0, 2.0),
        )
        .unwrap();
        let body_inputs = [120.0, -15.0, -3_200.0, 25.0, -12.0, 18.0];
        let body_obs = with_cx(&gate, |cx| {
            check_component(
                &body_comp,
                &Case {
                    state: &body_state,
                    stale: &body_stale,
                    dt_s: dt,
                    inputs: &body_inputs,
                },
                cx,
            )
        })
        .expect("fs-mbd RigidBody must conform");
        assert!(matches!(body_obs, Observed::Stepped { .. }));

        // 2. FlyerAeroPropulsionComponent (real Weissinger VLM + BEMT + aeroelastic warp)
        let aero_comp = FlyerAeroPropulsionComponent::new(card.clone());
        let aero_state = AeroPropulsionState::initial(&card).unwrap();
        let mut aero_stale = aero_state.clone();
        aero_stale.omega_prop_rad_s = 12.0;
        let drive_pt = aero_comp
            .design()
            .drive_at(aero_state.omega_prop_rad_s)
            .unwrap();
        // Inputs: -v_mid (3), -omega_mid (3), +v_wind (3), Q_drive (1), [dc, warp] (2), T_amb (1)
        let aero_inputs = [
            -card.initial_vel_world_mps[0],
            -0.2,
            0.1,
            -0.05,
            -0.02,
            0.03,
            -2.0,
            0.3,
            0.0,
            drive_pt.prop_torque_nm,
            card.initial_canard_rad,
            0.04,
            card.ambient_temp_k,
        ];
        let aero_obs = with_cx(&gate, |cx| {
            check_component(
                &aero_comp,
                &Case {
                    state: &aero_state,
                    stale: &aero_stale,
                    dt_s: dt,
                    inputs: &aero_inputs,
                },
                cx,
            )
        })
        .expect("FlyerAeroPropulsionComponent must conform under real Weissinger+BEMT");
        assert!(matches!(aero_obs, Observed::Stepped { .. }));

        // 3. FlyerRailSkidContactComponent (skids touching Kitty Hawk sand + sliding)
        let mut skid_card = FlyerDynamicCard::skid_landing_sandbox(4.0, -0.02);
        skid_card.catapult = Some(CATAPULT_1904_V1);
        let cnt_comp = FlyerRailSkidContactComponent::new(skid_card.clone());
        let cnt_state = RailSkidContactState::initial(&skid_card).unwrap();
        let mut cnt_stale = cnt_state.clone();
        cnt_stale.pos_world_m[0] = 9.0;
        let cnt_inputs = [-4.0, 0.3, -0.2, -0.1, 0.08, -0.05, skid_card.ambient_temp_k];
        let cnt_obs = with_cx(&gate, |cx| {
            check_component(
                &cnt_comp,
                &Case {
                    state: &cnt_state,
                    stale: &cnt_stale,
                    dt_s: dt,
                    inputs: &cnt_inputs,
                },
                cx,
            )
        })
        .expect("FlyerRailSkidContactComponent must conform under 6-DOF skid+catapult contact");
        assert!(matches!(cnt_obs, Observed::Stepped { .. }));
    }

    #[test]
    fn skid_landing_stops_purely_by_sand_friction_with_exact_energy_to_heat() {
        // Emergence test (Bead .13.3): NO terminate-on-contact, NO velocity clamp.
        // Drop an unpowered Flyer from 0.15 m clearance at 6.0 m/s forward speed onto
        // Kitty Hawk sand; verify ash skids catch the impact, brake to rest via Coulomb
        // sand friction, and convert kinetic + potential energy to sand/air heat with
        // machine-precision Ledger closure.
        let card = FlyerDynamicCard::skid_landing_sandbox(6.0, 0.15);
        let mut sim = FlyerFlightSystem::new(card.clone()).expect("build skid sandbox");
        let s0 = sim.snapshot();
        let ke0 = 0.5 * card.mass_kg * 6.0 * 6.0;
        let dt = 1.0 / 120.0;

        let mut touched_sand = false;
        let mut peak_skid_normal = 0.0_f64;
        for _ in 0..360 {
            // 3.0 seconds — well past stopping time v0 / (mu * g) ≈ 1.11 s
            sim.step(dt).expect("skid landing step must converge");
            let s = sim.snapshot();
            if s.skid_in_contact {
                touched_sand = true;
            }
            peak_skid_normal = peak_skid_normal.max(s.skid_normal_n);
        }

        let s_end = sim.snapshot();
        assert!(touched_sand, "skids must physically contact Kitty Hawk sand");
        assert!(
            peak_skid_normal > card.mass_kg * GRAVITY_MPS2,
            "impact normal force {peak_skid_normal:.1} N must exceed static weight"
        );
        assert!(
            s_end.vel_world_mps[0].abs() < 0.02,
            "skid friction must bring Flyer to rest, got vx={:.4} m/s",
            s_end.vel_world_mps[0]
        );
        assert!(
            s_end.altitude_m > 1.2 && s_end.altitude_m < 1.4,
            "Flyer CG must rest on skids (~1.33 m above sand, not penetrate or terminate), got h={:.3} m",
            s_end.altitude_m
        );
        // Theoretical stopping distance on flat sand: x ~ v0^2 / (2 * mu * g) ≈ 3.34 m (+ free-fall glide ~1.0 m)
        assert!(
            s_end.pos_world_m[0] > 2.0 && s_end.pos_world_m[0] < 6.0,
            "realistic skid stopping distance expected in [2, 6] m, got {:.2} m",
            s_end.pos_world_m[0]
        );
        // Energy-to-heat audit: all lost kinetic + potential energy became sand + air heat
        let e_lost = s0.airframe_energy_j - s_end.airframe_energy_j;
        let heat_total = s_end.ground_skid_heat_j + s_end.atmosphere_heat_j;
        assert!(
            s_end.ground_skid_heat_j > 0.85 * ke0,
            "sand skid friction must absorb dominant KE: ground_heat={:.1} J vs KE0={:.1} J",
            s_end.ground_skid_heat_j,
            ke0
        );
        // Residual elastic sand compression at static equilibrium is ~40 J; verify full Ledger closure!
        assert!(
            (e_lost - heat_total).abs() < 80.0,
            "mechanical energy drop {e_lost:.1} J must match total heat {heat_total:.1} J + small static sand elastic storage"
        );
        assert!(
            s_end.ledger_energy_residual_j.abs() < 1.0e-6,
            "First-Law Ledger residual must be < 1e-6 J, got {:.3e} J",
            s_end.ledger_energy_residual_j
        );
        assert!(
            s_end.ledger_entropy_generated_j_per_k > 0.0,
            "Second-Law entropy generation must be strictly positive"
        );
    }

    #[test]
    fn coupled_6dof_wing_warp_produces_roll_and_1901_vs_1903_yaw_on_single_body() {
        // Proves lateral roll/yaw dynamics emerge directly on the single fs-mbd 6-DOF
        // RigidBody with ZERO separate lateral integrator:
        // - 1901 unlinked rudder: +warp rolls right (phi > 0) with ADVERSE yaw left (psi < 0)
        // - 1903 linked rudder:   +warp rolls right (phi > 0) with PROVERSE yaw right (psi > 0)
        let dt = 1.0 / 120.0;

        let mut sim_1901 =
            FlyerFlightSystem::new(FlyerDynamicCard::airborne_trim_cruise(false)).unwrap();
        let mut ctrl_1901 = sim_1901.controls();
        ctrl_1901.warp_cmd_rad = 0.08;
        sim_1901.set_controls(ctrl_1901);

        let mut sim_1903 =
            FlyerFlightSystem::new(FlyerDynamicCard::airborne_trim_cruise(true)).unwrap();
        let mut ctrl_1903 = sim_1903.controls();
        ctrl_1903.warp_cmd_rad = 0.08;
        sim_1903.set_controls(ctrl_1903);

        let mut min_r01 = 0.0_f64;
        for _ in 0..60 {
            sim_1901.step(dt).expect("1901 unlinked step");
            sim_1903.step(dt).expect("1903 linked step");
            min_r01 = min_r01.min(sim_1901.snapshot().omega_body_rad_s[2]);
        }

        let s01 = sim_1901.snapshot();
        let s03 = sim_1903.snapshot();
        assert!(s01.used_weissinger_bemt && s03.used_weissinger_bemt);
        assert!(
            s01.euler_rad[0] > 0.01
                && s01.euler_rad[0] < 0.8
                && s03.euler_rad[0] > 0.01
                && s03.euler_rad[0] < 0.8,
            "positive warp must bank right wing down within physical lattice bounds on the 6-DOF body: phi01={:.4}, phi03={:.4}",
            s01.euler_rad[0],
            s03.euler_rad[0]
        );
        assert!(
            s01.euler_rad[2] < -1.0e-4 && min_r01 < -1.0e-4,
            "1901 unlinked rudder must exhibit initial adverse yaw (nose left before bank-sideslip weathercocking): psi01={:.5}, min_r01={:.5}",
            s01.euler_rad[2],
            min_r01
        );
        assert!(
            s03.euler_rad[2] > 1.0e-4 && s03.omega_body_rad_s[2] > 0.0,
            "1903 linked rudder must reverse adverse yaw to proverse yaw (nose right): psi03={:.5}, r03={:.5}",
            s03.euler_rad[2],
            s03.omega_body_rad_s[2]
        );
        assert!(
            s01.ledger_energy_residual_j.abs() < 1.0e-5
                && s03.ledger_energy_residual_j.abs() < 1.0e-5,
            "6-DOF coupled roll/yaw flight must close Ledger: r01={:.3e}, r03={:.3e}",
            s01.ledger_energy_residual_j,
            s03.ledger_energy_residual_j
        );
    }

    #[test]
    fn huffman_1904_catapult_launch_lifts_off_flies_and_closes_ledger() {
        // Emergence test: the 1904 Huffman catapult (conservative 1,400 lb derrick falling weight)
        // accelerates the 6-DOF Wright Flyer down its 30 m rail in the registered scenario's near-calm
        // air under real Weissinger VLM + BEMT aerodynamics; unilateral lift release occurs cleanly
        // without a speed threshold. A signal-port pilot pitch damper stabilizes the statically unstable
        // canard through climb so we prove full launch -> airborne flight -> Ledger closure.
        let card = FlyerDynamicCard::huffman_1904_catapult();
        let dc_trim = card.initial_canard_rad;
        let theta_target = card.initial_pitch_rad + 0.03;
        let mut sim = FlyerFlightSystem::new(card.clone()).unwrap();
        let dt = 1.0 / 60.0;

        let mut saw_on_rail = false;
        let mut liftoff_time_s = None;
        let mut liftoff_x_m = 0.0;
        let mut peak_altitude_m = 0.0_f64;
        let mut peak_lift_n = 0.0_f64;
        let mut weissinger_steps = 0_u64;

        for _ in 0..420 {
            // 7.0 s at 60 Hz: the catapult's run down the rail, then the stabilised climb (controller strictly on signal port).
            let s_pre = sim.snapshot();
            let mut ctrl = sim.controls();
            // The pilot holds the nose at its target from the start of the roll, as the Wrights did: with the lever
            // left at its trim the registered conditions reach flying speed only at the rail's end.
            let theta = s_pre.euler_rad[1];
            let q = s_pre.omega_body_rad_s[1];
            ctrl.delta_canard_rad = (dc_trim - 1.4 * (theta - theta_target) - 0.55 * q).clamp(-0.35, 0.35);
            sim.set_controls(ctrl);
            sim.step(dt).unwrap_or_else(|e| {
                panic!(
                    "catapult launch step: {e:?} at t={:.3} x={:.3} h={:.3} Vair={:.3} vel={:?} alpha={:.4} theta={:.4} q={:.4} om_prop={:.3} dc={:.4} lift={:.1} on_rail={} released={}",
                    s_pre.time_s, s_pre.pos_world_m[0], s_pre.altitude_m, s_pre.airspeed_mps,
                    s_pre.vel_world_mps, s_pre.alpha_rad, s_pre.euler_rad[1],
                    s_pre.omega_body_rad_s[1], s_pre.omega_prop_rad_s, ctrl.delta_canard_rad,
                    s_pre.lift_n, s_pre.on_rail, s_pre.rail_released
                )
            });
            let s = sim.snapshot();
            if s.used_weissinger_bemt {
                weissinger_steps += 1;
            }
            if s.on_rail {
                saw_on_rail = true;
            }
            if liftoff_time_s.is_none() && s.rail_released {
                liftoff_time_s = Some(s.time_s);
                liftoff_x_m = s.pos_world_m[0];
            }
            peak_altitude_m = peak_altitude_m.max(s.altitude_m);
            peak_lift_n = peak_lift_n.max(s.lift_n);
        }

        let s_end = sim.snapshot();
        assert!(saw_on_rail, "must begin supported on launch rail truck");
        assert!(
            weissinger_steps > 100,
            "real Weissinger VLM + BEMT solver must govern launch & flight ({weissinger_steps} steps)"
        );
        let t_lo = liftoff_time_s.expect("1904 catapult launch must lift cleanly off the rail");
        assert!(
            liftoff_x_m < card.rail_length_m,
            "unilateral force-based liftoff must occur before rail end ({liftoff_x_m:.2} m < {} m, t={t_lo:.2} s)",
            card.rail_length_m
        );
        assert!(
            peak_altitude_m > card.rail_cg_height_m + 0.3,
            "airborne climb must rise well above rail height: peak_h={peak_altitude_m:.2} m, peak_lift={peak_lift_n:.1} N"
        );
        assert!(
            s_end.ledger_energy_residual_j.abs() < 1.0e-5,
            "catapult launch + flight must close First-Law Ledger: {:.3e} J",
            s_end.ledger_energy_residual_j
        );
    }

    #[test]
    fn kitty_hawk_1903_dec17_honest_launch_or_measured_shortfall_with_skid_drop() {
        // Emergence test (Bead .13.3): Run the exact sourced 1903-12-17 Kitty Hawk setup
        // (60 ft = 18.288 m rail, 27 mph = 12.07 m/s headwind, rho = 1.294, NO catapult)
        // through the 6-DOF convergence system until it either lifts off the 60-ft rail
        // or clears the rail end and settles onto its ash skids.
        let card = FlyerDynamicCard::kitty_hawk_dec17_1903();
        let weight_n = card.mass_kg * GRAVITY_MPS2;
        let dc_trim = card.initial_canard_rad;
        let theta_target = card.initial_pitch_rad + 0.02;
        let mut sim = FlyerFlightSystem::new(card.clone()).unwrap();
        let dt = 1.0 / 40.0;

        let mut lifted_before_rail_end = false;
        let mut liftoff_x_m = f64::NAN;
        let mut liftoff_t_s = f64::NAN;
        let mut peak_altitude_m = 0.0_f64;
        let mut peak_lift_on_rail_n = 0.0_f64;
        let mut peak_thrust_on_rail_n = 0.0_f64;
        let mut rail_exit_airspeed_mps = 0.0_f64;
        let mut touched_sand = false;
        let mut post_event_ticks = 0_u32;

        for _ in 0..480 {
            // Up to 12.0 s at 40 Hz — enough for full 60-ft rail roll + liftoff or skid drop
            let s_pre = sim.snapshot();
            if s_pre.rail_released {
                let mut ctrl = sim.controls();
                ctrl.delta_canard_rad = (dc_trim
                    - 1.4 * (s_pre.euler_rad[1] - theta_target)
                    - 0.55 * s_pre.omega_body_rad_s[1])
                    .clamp(-0.35, 0.35);
                sim.set_controls(ctrl);
            }
            sim.step(dt).unwrap_or_else(|error| {
                panic!(
                    "1903 Dec-17 step must never crash or terminate: {error}; state x={:.3} m h={:.3} m \
                     pitch={:.4} rad q={:.4} rad/s alpha={:.4} rad V={:.3} m/s on_rail={} released={} skid={}",
                    s_pre.pos_world_m[0],
                    s_pre.altitude_m,
                    s_pre.euler_rad[1],
                    s_pre.omega_body_rad_s[1],
                    s_pre.alpha_rad,
                    s_pre.airspeed_mps,
                    s_pre.on_rail,
                    s_pre.rail_released,
                    s_pre.skid_in_contact,
                )
            });
            let s = sim.snapshot();
            peak_altitude_m = peak_altitude_m.max(s.altitude_m);
            if s.pos_world_m[0] <= card.rail_length_m {
                peak_lift_on_rail_n = peak_lift_on_rail_n.max(s.lift_n);
                peak_thrust_on_rail_n = peak_thrust_on_rail_n.max(s.thrust_n);
                rail_exit_airspeed_mps = s.airspeed_mps;
                if s.rail_released && !lifted_before_rail_end {
                    lifted_before_rail_end = true;
                    liftoff_x_m = s.pos_world_m[0];
                    liftoff_t_s = s.time_s;
                }
            }
            if s.skid_in_contact {
                touched_sand = true;
            }
            if lifted_before_rail_end || touched_sand {
                post_event_ticks += 1;
                if post_event_ticks >= 40 {
                    // 1.0 s of clean post-liftoff flight or post-touchdown skid settling
                    break;
                }
            }
        }

        let s_end = sim.snapshot();
        let lift_shortfall_n = (weight_n - peak_lift_on_rail_n).max(0.0);
        let airborne_climb_after_rail =
            s_end.rail_released && peak_altitude_m > card.rail_cg_height_m + 0.1;
        eprintln!(
            "1903-12-17 Kitty Hawk 6-DOF emergence: lifted_on_rail={lifted_before_rail_end} \
             (x_lo={liftoff_x_m:.2} m, t_lo={liftoff_t_s:.2} s), rail_exit_Vair={rail_exit_airspeed_mps:.2} m/s, \
             peak_lift_on_rail={peak_lift_on_rail_n:.1} N (weight={weight_n:.1} N, shortfall={lift_shortfall_n:.1} N), \
             peak_thrust={peak_thrust_on_rail_n:.1} N, peak_h={peak_altitude_m:.2} m, x_end={:.2} m, \
             airborne_after_rail={airborne_climb_after_rail}, touched_sand={touched_sand}, ledger_res={:.3e} J",
            s_end.pos_world_m[0], s_end.ledger_energy_residual_j
        );
        if lifted_before_rail_end {
            assert!(
                s_end.pos_world_m[0] > liftoff_x_m && peak_altitude_m > card.rail_cg_height_m + 0.1,
                "after lifting off the rail at x={liftoff_x_m:.2} m, Flyer must climb airborne past liftoff: x_end={:.2} m, peak_h={peak_altitude_m:.2} m",
                s_end.pos_world_m[0]
            );
        } else {
            assert!(
                s_end.pos_world_m[0] > 18.0,
                "without early liftoff, 1903 Flyer must travel down the full 60-ft Kitty Hawk rail, got x={:.2} m",
                s_end.pos_world_m[0]
            );
        }
        assert!(
            peak_lift_on_rail_n > 2_500.0 && peak_thrust_on_rail_n > 350.0,
            "real Weissinger VLM + BEMT must generate physical Flyer lift & thrust"
        );
        assert!(
            lifted_before_rail_end || airborne_climb_after_rail || touched_sand,
            "without terminate-on-contact, Flyer must lift off, climb airborne past rail end, or settle onto sand skids (x_end={:.2} m, peak_h={peak_altitude_m:.2} m)",
            s_end.pos_world_m[0]
        );
        assert!(
            s_end.ledger_energy_residual_j.abs() < 1.0e-4,
            "1903 Dec-17 full run must close First-Law Ledger: {:.3e} J",
            s_end.ledger_energy_residual_j
        );
    }

    #[test]
    fn launch_truck_pad_past_the_rail_end_has_no_support() {
        let card = FlyerDynamicCard::kitty_hawk_dec17_1903();
        // Over the rail, a centimetre into it: supported.
        let resting = [0.0, 0.0, -card.rail_cg_height_m + 0.01];
        assert!(rail_penetration(&card, resting, [0.0, 0.0, 0.0]) > 0.0);
        // The last millimetre of rail still carries the pad.
        let last = [card.rail_length_m - 0.001, 0.0, -card.rail_cg_height_m + 0.01];
        assert!(rail_penetration(&card, last, [0.0, 0.0, 0.0]) > 0.0);
        // One millimetre past the end there is no rail, however low the pad is.
        let past = [card.rail_length_m + 0.001, 0.0, -card.rail_cg_height_m - 0.5];
        assert_eq!(rail_penetration(&card, past, [0.0, 0.0, 0.0]), f64::NEG_INFINITY);
    }

    #[test]
    fn canard_command_is_held_at_the_dossier_travel_stop() {
        let mut sim = FlyerFlightSystem::new(FlyerDynamicCard::airborne_trim_cruise(true)).unwrap();
        let stop = sim.card().canard_stop_rad;
        assert!((stop - core::f64::consts::PI / 6.0).abs() < 1.0e-12);
        let mut ctrl = sim.controls();
        ctrl.delta_canard_rad = 2.0; // far past the stop
        sim.set_controls(ctrl);
        sim.step(1.0 / 30.0).unwrap();
        let s = sim.snapshot();
        assert!((s.applied_canard_rad - stop).abs() < 1.0e-12, "applied {}", s.applied_canard_rad);
        // The command is echoed as it was sent; the stop shows on the applied value.
        assert!((s.commanded_canard_rad - 2.0).abs() < 1.0e-12);
        assert!(!s.assist_active);
    }

    #[test]
    fn snapshot_into_writes_the_documented_layout_and_refuses_other_lengths() {
        let mut sim = FlyerFlightSystem::new(FlyerDynamicCard::airborne_trim_cruise(true)).unwrap();
        // Inputs no two of which agree, so two swapped words cannot pass for each other.
        sim.set_controls(FlyerControls {
            delta_canard_rad: 0.1,
            warp_cmd_rad: 0.05,
            throttle: 0.9,
            wind_world_mps: [-1.0, 0.5, 0.25],
            assist: Some(PitchDamper::emergence_test(sim.card())),
        });
        // The damper's correction is read off the state before a step, and the lattice's loads exist only after
        // the first one: the second step's applied canard is the first to carry it.
        sim.step(1.0 / 30.0).unwrap();
        sim.step(1.0 / 30.0).unwrap();
        let mut words = vec![f64::NAN; SNAPSHOT_F64S];
        sim.snapshot_into(&mut words).unwrap();
        let s = sim.snapshot();
        assert!(words.iter().all(|w| w.is_finite()));
        // The layout word for word, as the page's `protocol.ts` reads it.
        let flag = |b: bool| f64::from(u8::from(b));
        let expected = [
            s.time_s,                           // 0
            s.pos_world_m[0],                   // 1
            s.pos_world_m[1],                   // 2
            s.pos_world_m[2],                   // 3
            s.vel_world_mps[0],                 // 4
            s.vel_world_mps[1],                 // 5
            s.vel_world_mps[2],                 // 6
            s.euler_rad[0],                     // 7
            s.euler_rad[1],                     // 8
            s.euler_rad[2],                     // 9
            s.omega_body_rad_s[0],              // 10
            s.omega_body_rad_s[1],              // 11
            s.omega_body_rad_s[2],              // 12
            s.omega_prop_rad_s,                 // 13
            s.airspeed_mps,                     // 14
            s.alpha_rad,                        // 15
            s.lift_n,                           // 16
            s.drag_n,                           // 17
            s.thrust_n,                         // 18
            s.lattice_weight,                   // 19
            flag(s.on_rail),                    // 20
            flag(s.rail_released),              // 21
            flag(s.skid_in_contact),            // 22
            s.rail_normal_n,                    // 23
            s.skid_normal_n,                    // 24
            s.skid_friction_n,                  // 25
            s.sliding_distance_m,               // 26
            s.airframe_energy_j,                // 27
            s.ledger_energy_residual_j,         // 28
            s.ledger_entropy_generated_j_per_k, // 29
            s.atmosphere_heat_j,                // 30
            s.ground_skid_heat_j,               // 31
            s.applied_canard_rad,               // 32
            s.commanded_warp_rad,               // 33
            s.commanded_canard_rad,             // 34
            s.wind_world_mps[0],                // 35
            s.wind_world_mps[1],                // 36
            s.wind_world_mps[2],                // 37
            s.prop_torque_nm,                   // 38
            s.mass_kg,                          // 39
            s.weight_n,                         // 40
            flag(s.assist_active),              // 41
            f64::from(s.newton_iterations),     // 42
            s.dt_accepted_s,                    // 43
            f64::from(s.outcome as u32),        // 44
            s.beta_rad,                         // 45
            s.steps as f64,                     // 46
            f64::from(s.shortenings),           // 47
        ];
        assert_eq!(words, expected);
        // The words that could hide a swap differ: the damper moves the applied canard off the command, and the wind
        // has three components.
        assert_ne!(words[32], words[34], "applied against commanded canard");
        assert_ne!(words[35], words[36]);
        assert_ne!(words[36], words[37]);
        let mut short = vec![0.0; SNAPSHOT_F64S - 1];
        assert!(matches!(
            sim.snapshot_into(&mut short),
            Err(FlyerSystemError::InvalidSnapshotBuffer {
                expected: SNAPSHOT_F64S,
                got: 47
            })
        ));
    }

    #[test]
    fn skid_landing_comes_to_rest_and_reports_stopped() {
        let card = FlyerDynamicCard::skid_landing_sandbox(6.0, 0.15);
        let mut sim = FlyerFlightSystem::new(card).unwrap();
        assert_eq!(sim.snapshot().outcome, Outcome::Airborne);
        let mut saw_skids = false;
        let mut stopped_at = None;
        let mut logged_s = -1_i64;
        for k in 0..600 {
            sim.step(1.0 / 60.0).unwrap();
            let s = sim.snapshot();
            let speed = v3_norm(s.vel_world_mps);
            if i64::from(k / 60) != logged_s {
                logged_s = i64::from(k / 60);
                eprintln!(
                    "skid landing t={:.2} s outcome={:?} speed={speed:.4} m/s skid={} h={:.4} omega=({:.4}, {:.4}, {:.4}) rest_time={:.3}",
                    s.time_s, s.outcome, s.skid_in_contact, s.altitude_m,
                    s.omega_body_rad_s[0], s.omega_body_rad_s[1], s.omega_body_rad_s[2], sim.rest_time_s.get(),
                );
            }
            match s.outcome {
                Outcome::OnSkids => saw_skids = true,
                Outcome::Stopped => {
                    stopped_at = Some(s.time_s);
                    break;
                }
                _ => {}
            }
        }
        assert!(saw_skids, "the skids touch the sand before the aircraft is at rest");
        let t = stopped_at.unwrap_or_else(|| {
            panic!(
                "sand friction did not bring the Flyer to rest inside 10 s: outcome={:?} speed={:.4} m/s",
                sim.snapshot().outcome,
                v3_norm(sim.snapshot().vel_world_mps)
            )
        });
        eprintln!("skid landing: at rest (below {REST_SPEED_MPS} m/s for {REST_HOLD_S} s) at t={t:.2} s");
    }

    #[test]
    fn declared_pitch_damper_opposes_the_pitch_error_and_stays_off_the_sand() {
        let card = FlyerDynamicCard::airborne_trim_cruise(true);
        let damper = PitchDamper::emergence_test(&card);
        let mut sim = FlyerFlightSystem::new(card).unwrap();
        sim.set_assist(Some(damper));
        // The nose is taken above the damper's reference and then below it: the correction must always oppose the
        // error it was computed from, by exactly that error or its authority, whichever is smaller.
        let mut error_positive = false;
        let mut error_negative = false;
        let mut worst = 0.0_f64;
        for (held_rad, wanted_negative) in [(0.3, false), (-0.2, true)] {
            let mut ctrl = sim.controls();
            ctrl.delta_canard_rad = held_rad;
            sim.set_controls(ctrl);
            for _ in 0..60 {
                sim.step(1.0 / 30.0).unwrap();
                let s = sim.snapshot();
                assert_eq!(s.outcome, Outcome::Airborne, "the disturbance has not put it on the sand");
                let error =
                    damper.k_theta * (s.euler_rad[1] - damper.pitch_ref_rad) + damper.k_q * s.omega_body_rad_s[1];
                let correction = sim.assist_correction_rad();
                assert!(correction * error <= 0.0, "correction {correction} does not oppose the error {error}");
                worst = worst.max((correction.abs() - error.abs().min(damper.authority_rad)).abs());
                error_positive |= error > 1.0e-3;
                error_negative |= error < -1.0e-3;
                if wanted_negative && error < -1.0e-3 {
                    break;
                }
            }
        }
        assert!(error_positive, "the nose went above the reference");
        assert!(error_negative, "the nose went below the reference");
        assert!(worst < 1.0e-12, "the correction is the error, clamped: off by {worst}");
        // An aircraft the sand holds gets no correction, and the snapshot does not call the damper active.
        let card = FlyerDynamicCard::skid_landing_sandbox(6.0, 0.15);
        let mut sim = FlyerFlightSystem::new(card.clone()).unwrap();
        sim.set_assist(Some(PitchDamper::emergence_test(&card)));
        for _ in 0..900 {
            sim.step(1.0 / 60.0).unwrap();
            if sim.snapshot().skid_in_contact {
                break;
            }
        }
        assert!(sim.snapshot().skid_in_contact);
        assert_eq!(sim.assist_correction_rad(), 0.0);
        assert!(!sim.snapshot().assist_active);
        // A damper with nonsense for its travel corrects nothing rather than panicking.
        sim.set_assist(Some(PitchDamper {
            authority_rad: f64::NAN,
            ..damper
        }));
        assert_eq!(sim.assist_correction_rad(), 0.0);
    }

    #[test]
    fn a_launch_sets_its_wind_at_once_and_an_airborne_one_trims_in_it() {
        // A headwind blows along -x, and at rest it is the airspeed.
        let sim = FlyerFlightSystem::launched(FlyerDynamicCard::kitty_hawk_dec17_1903(), 12.07, false).unwrap();
        let s = sim.snapshot();
        assert!((s.wind_world_mps[0] + 12.07).abs() < 1.0e-12, "wind {:?}", s.wind_world_mps);
        assert!((s.airspeed_mps - 12.07).abs() < 1.0e-9, "airspeed at rest {}", s.airspeed_mps);
        // A launch that starts in the air has the trim airspeed in whatever wind it is given.
        let calm = FlyerDynamicCard::airborne_trim_cruise(true);
        let trim_speed_mps = calm.initial_vel_world_mps[0];
        let mut sim = FlyerFlightSystem::launched(calm, 5.0, true).unwrap();
        let s = sim.snapshot();
        assert!((s.airspeed_mps - trim_speed_mps).abs() < 1.0e-9, "airspeed {}", s.airspeed_mps);
        assert!((s.vel_world_mps[0] - (trim_speed_mps - 5.0)).abs() < 1.0e-12);
        // The loads are solved by the first step: at the trim airspeed they still carry the weight.
        sim.step(1.0 / 30.0).unwrap();
        let s = sim.snapshot();
        assert!((s.lift_n - s.weight_n).abs() < 0.05 * s.weight_n, "still at trim: lift {}", s.lift_n);
        // Winds the model was not written for are refused before anything is built.
        for wind in [f64::NAN, 41.0, -41.0] {
            assert!(FlyerFlightSystem::launched(FlyerDynamicCard::airborne_trim_cruise(true), wind, false).is_err());
        }
    }

    #[test]
    fn the_damper_waits_for_the_rail_on_the_recorded_launch() {
        // Check BOTH with ground effect (lifts off the rail under real vortex images)
        // and without ground effect (runs to rail end with lift below weight): in both
        // cases the pitch damper must stay strictly silent while the rail carries load.
        for ground_effect in [true, false] {
            let mut card = FlyerDynamicCard::kitty_hawk_dec17_1903();
            card.ground_effect = ground_effect;
            let mut sim = FlyerFlightSystem::launched(card.clone(), 12.070_08, false).unwrap();
            sim.set_assist(Some(PitchDamper::emergence_test(&card)));
            let mut carried = 0_u32;
            for _ in 0..600 {
                sim.step(1.0 / 30.0).unwrap();
                let s = sim.snapshot();
                if s.rail_released {
                    break;
                }
                assert!(
                    !s.on_rail || sim.assist_correction_rad() == 0.0,
                    "the damper acted on the rail (ground_effect={ground_effect})"
                );
                if s.lift_n >= s.weight_n {
                    carried += 1;
                }
            }
            assert!(
                sim.snapshot().rail_released,
                "the launch roll must release from the rail (ground_effect={ground_effect})"
            );
            if ground_effect {
                assert!(
                    carried > 0,
                    "with ground effect, rail-roll lift exceeds weight before liftoff"
                );
            } else {
                // Without ground effect the lift never carries the weight along the 60-ft rail.
                assert_eq!(carried, 0);
            }
        }
    }

    #[test]
    fn a_non_finite_input_is_refused_at_once_and_not_retried() {
        let mut sim = FlyerFlightSystem::launched(FlyerDynamicCard::airborne_trim_cruise(true), 0.0, false).unwrap();
        let mut ctrl = sim.controls();
        ctrl.wind_world_mps[1] = f64::NAN;
        sim.set_controls(ctrl);
        assert!(matches!(sim.step(1.0 / 30.0), Err(FlyerSystemError::NonFiniteInput)));
    }

    /// What one launch came to under the page's own pilot.
    struct LaunchFacts {
        rail_exit_time_s: Option<f64>,
        rail_exit_airspeed_mps: f64,
        /// Longest stretch off the rail and off the sand with the lift carrying the weight [s].
        flown_s: f64,
        peak_altitude_m: f64,
        x_m: f64,
        time_s: f64,
        outcome: Outcome,
        refused: Option<String>,
    }

    /// Fly a launch the way the page does: the lever at its trim, full throttle, the steady wind, steps of 1/30 s,
    /// until the aircraft is at rest or `limit_s` has passed.
    fn fly_like_the_page(
        card: FlyerDynamicCard,
        headwind_mps: f64,
        assist: bool,
        starts_in_air: bool,
        limit_s: f64,
    ) -> LaunchFacts {
        let mut sim = FlyerFlightSystem::launched(card.clone(), headwind_mps, starts_in_air).unwrap();
        if assist {
            sim.set_assist(Some(PitchDamper::emergence_test(&card)));
        }
        let mut facts = LaunchFacts {
            rail_exit_time_s: None,
            rail_exit_airspeed_mps: 0.0,
            flown_s: 0.0,
            peak_altitude_m: 0.0,
            x_m: 0.0,
            time_s: 0.0,
            outcome: Outcome::OnRail,
            refused: None,
        };
        let mut stretch_s = 0.0_f64;
        let dt = 1.0 / 30.0;
        for _ in 0..(limit_s / dt) as usize {
            if let Err(error) = sim.step(dt) {
                let s = sim.snapshot();
                eprintln!(
                    "REFUSED at t={:.4} x={:.3} h={:.3} Vair={:.3} vel={:?} euler={:?} om={:?} alpha={:.4} dc={:.4} lift={:.1} on_rail={} rel={} skid={}",
                    s.time_s, s.pos_world_m[0], s.altitude_m, s.airspeed_mps,
                    s.vel_world_mps, s.euler_rad, s.omega_body_rad_s, s.alpha_rad,
                    s.applied_canard_rad, s.lift_n, s.on_rail, s.rail_released, s.skid_in_contact
                );
                facts.refused = Some(error.to_string());
                break;
            }
            let s = sim.snapshot();
            if s.on_rail {
                facts.rail_exit_airspeed_mps = s.airspeed_mps;
            } else if s.rail_released && facts.rail_exit_time_s.is_none() {
                facts.rail_exit_time_s = Some(s.time_s);
            }
            if s.outcome == Outcome::Airborne && s.lift_n >= s.weight_n {
                stretch_s += dt;
                facts.flown_s = facts.flown_s.max(stretch_s);
            } else {
                stretch_s = 0.0;
            }
            facts.peak_altitude_m = facts.peak_altitude_m.max(s.altitude_m);
            facts.x_m = s.pos_world_m[0];
            facts.time_s = s.time_s;
            facts.outcome = s.outcome;
            if s.outcome == Outcome::Stopped {
                break;
            }
        }
        facts
    }

    /// The page's result card quotes these numbers. Run by hand (`--ignored`): it flies twenty-four launches.
    #[test]
    #[ignore]
    fn page_launches_report_their_outcomes() {
        for (name, card, default_wind, starts_in_air) in [
            ("kittyHawkDec17", FlyerDynamicCard::kitty_hawk_dec17_1903(), 12.070_08, false),
            ("huffman1904Catapult", FlyerDynamicCard::huffman_1904_catapult(), 2.0, false),
            ("airborneTrim", FlyerDynamicCard::airborne_trim_cruise(true), 0.0, true),
        ] {
            for assist in [false, true] {
                for headwind in [default_wind, 0.0, default_wind + 5.0, 17.9] {
                    let f = fly_like_the_page(card.clone(), headwind, assist, starts_in_air, 30.0);
                    eprintln!(
                        "LAUNCH {name} wind={headwind:.2} assist={assist}: rail_exit_t={:.2} rail_exit_airspeed={:.2} flown_s={:.2} peak_alt_m={:.2} x_end_m={:.2} t_end_s={:.2} outcome={:?} refused={:?}",
                        f.rail_exit_time_s.unwrap_or(f64::NAN),
                        f.rail_exit_airspeed_mps,
                        f.flown_s,
                        f.peak_altitude_m,
                        f.x_m,
                        f.time_s,
                        f.outcome,
                        f.refused
                    );
                }
            }
        }
    }

    #[test]
    fn sourced_december_17_launch_under_the_declared_damper_is_recorded() {
        // Emergence record for bead .13.3 with the page's only pilot: the damper,
        // whose gains are hand-tuned for this model, not a historical pilot. The test
        // pins what must hold whatever the physics says (no refused step, a closed
        // ledger, a full rail roll, real lift and thrust) and prints what happened.
        let card = FlyerDynamicCard::kitty_hawk_dec17_1903();
        let weight_n = card.mass_kg * GRAVITY_MPS2;
        let mut sim = FlyerFlightSystem::new(card.clone()).unwrap();
        sim.set_assist(Some(PitchDamper::emergence_test(&card)));
        let dt = 1.0 / 30.0;
        let mut peak_lift_on_rail_n = 0.0_f64;
        let mut peak_thrust_on_rail_n = 0.0_f64;
        let mut rail_exit_airspeed_mps = 0.0_f64;
        let mut rail_exit_time_s = f64::NAN;
        let mut min_h_after_rail_m = f64::INFINITY;
        let mut peak_sink_mps = 0.0_f64;
        let mut refused = None;
        for _ in 0..(14.0 / dt) as usize {
            if let Err(error) = sim.step(dt) {
                refused = Some(error.to_string());
                break;
            }
            let s = sim.snapshot();
            if s.on_rail {
                peak_lift_on_rail_n = peak_lift_on_rail_n.max(s.lift_n);
                peak_thrust_on_rail_n = peak_thrust_on_rail_n.max(s.thrust_n);
                rail_exit_airspeed_mps = s.airspeed_mps;
                rail_exit_time_s = s.time_s;
            } else {
                min_h_after_rail_m = min_h_after_rail_m.min(s.altitude_m);
                peak_sink_mps = peak_sink_mps.max(s.vel_world_mps[2]);
            }
        }
        let s_end = sim.snapshot();
        eprintln!(
            "1903-12-17 under the declared damper, dt=1/30 s: rail_exit Vair={rail_exit_airspeed_mps:.2} m/s at t={rail_exit_time_s:.2} s, \
             peak lift on rail={peak_lift_on_rail_n:.1} N (weight {weight_n:.1} N, shortfall {:.1} N), peak thrust={peak_thrust_on_rail_n:.1} N, \
             min h after the rail={min_h_after_rail_m:.2} m, peak sink={peak_sink_mps:.2} m/s, \
             end: t={:.2} s x={:.2} m h={:.2} m outcome={:?} skid slide={:.2} m lattice={} ledger_res={:.3e} J refused={:?}",
            (weight_n - peak_lift_on_rail_n).max(0.0),
            s_end.time_s,
            s_end.pos_world_m[0],
            s_end.altitude_m,
            s_end.outcome,
            s_end.sliding_distance_m,
            s_end.lattice_weight,
            s_end.ledger_energy_residual_j,
            refused,
        );
        assert!(refused.is_none(), "the sourced launch must not be refused: {refused:?}");
        assert!(s_end.pos_world_m[0] > card.rail_length_m, "the launch roll reaches the rail end");
        assert!(peak_lift_on_rail_n > 2_500.0 && peak_thrust_on_rail_n > 350.0);
        assert!(rail_exit_airspeed_mps > 10.0);
        assert!(
            s_end.ledger_energy_residual_j.abs() < 1.0e-4,
            "ledger closes: {:.3e} J",
            s_end.ledger_energy_residual_j
        );
    }

    fn probe_aero_wrench(
        rudder_linked: bool,
        v_body_mps: [f64; 3],
        omega_body_rad_s: [f64; 3],
        warp_cmd_rad: f64,
    ) -> ([f64; 3], [f64; 3]) {
        let gate = CancelGate::new_clock_free();
        let mut card = FlyerDynamicCard::airborne_trim_cruise(rudder_linked);
        // Zero pitch so body and world axes coincide on this isolated probe.
        card.initial_pitch_rad = 0.0;
        let comp = FlyerAeroPropulsionComponent::new(card.clone());
        let old = AeroPropulsionState::initial(&card).unwrap();
        let mut new = old.clone();
        let drive_pt = comp.design().drive_at(old.omega_prop_rad_s).unwrap();
        // Inputs: -v_mid (3), -omega_mid (3), +v_wind (3), Q_drive (1), [dc, warp] (2), T_amb (1)
        let inputs = [
            -v_body_mps[0],
            -v_body_mps[1],
            -v_body_mps[2],
            -omega_body_rad_s[0],
            -omega_body_rad_s[1],
            -omega_body_rad_s[2],
            0.0,
            0.0,
            0.0,
            drive_pt.prop_torque_nm,
            card.initial_canard_rad,
            warp_cmd_rad,
            card.ambient_temp_k,
        ];
        let mut outputs = [0.0_f64; 11];
        let prop = with_cx(&gate, |cx| {
            comp.propose(&old, 1.0 / 120.0, &inputs, &mut new, &mut outputs, cx)
        })
        .expect("isolated spatial lattice probe must converge");
        assert!(matches!(prop, Proposal::Step(_)));
        assert!(new.used_weissinger_bemt && new.lattice_weight > 0.999);
        // Rotate world force back into midpoint body frame so sideslip force is in body axes.
        let q_mid = old
            .orientation
            .right_exp(to_vec3(v3_scale(omega_body_rad_s, 0.5 / 120.0)))
            .unwrap();
        let f_body = from_vec3(
            q_mid.rotate_world_to_body(Vec3::new(outputs[0], outputs[1], outputs[2])),
        );
        let tau_body = [outputs[3], outputs[4], outputs[5]];
        (f_body, tau_body)
    }

    #[test]
    fn lattice_roll_moment_opposes_roll_rate() {
        let v_trim = FlyerDynamicCard::airborne_trim_cruise(true).initial_vel_world_mps[0];
        let (_, tau_pos) = probe_aero_wrench(true, [v_trim, 0.0, 0.8], [0.25, 0.0, 0.0], 0.0);
        let (_, tau_neg) = probe_aero_wrench(true, [v_trim, 0.0, 0.8], [-0.25, 0.0, 0.0], 0.0);
        assert!(
            tau_pos[0] < -100.0,
            "positive roll rate must draw negative roll damping torque from the lattice, got Mx={:.2} N*m",
            tau_pos[0]
        );
        assert!(
            tau_neg[0] > 100.0,
            "negative roll rate must draw positive roll damping torque from the lattice, got Mx={:.2} N*m",
            tau_neg[0]
        );
        assert!(
            (tau_pos[0] + tau_neg[0]).abs() < 1.0e-3 * tau_pos[0].abs(),
            "roll damping must be antisymmetric in roll rate: Mx(+p)={:.3}, Mx(-p)={:.3}",
            tau_pos[0],
            tau_neg[0]
        );
    }

    #[test]
    fn lattice_side_force_opposes_sideslip_and_rudder_yaw_has_weathercock_sign() {
        let v_trim = FlyerDynamicCard::airborne_trim_cruise(true).initial_vel_world_mps[0];
        // Positive lateral body velocity (+v_lat -> positive sideslip beta > 0) must produce
        // negative side force (Fy < 0) and positive weathercock yaw moment (Mz > 0, nose right).
        let (f_pos, tau_pos) = probe_aero_wrench(true, [v_trim, 2.0, 0.8], [0.0, 0.0, 0.0], 0.0);
        let (f_neg, tau_neg) = probe_aero_wrench(true, [v_trim, -2.0, 0.8], [0.0, 0.0, 0.0], 0.0);
        assert!(
            f_pos[1] < -20.0 && f_neg[1] > 20.0,
            "side force must oppose sideslip: Fy(+beta)={:.2} N, Fy(-beta)={:.2} N",
            f_pos[1],
            f_neg[1]
        );
        assert!(
            tau_pos[2] > 50.0 && tau_neg[2] < -50.0,
            "aft vertical rudders must produce weathercock yaw into sideslip: Mz(+beta)={:.2} N*m, Mz(-beta)={:.2} N*m",
            tau_pos[2],
            tau_neg[2]
        );
        // Pure positive yaw rate (+r -> aft rudder sweeps left) must draw opposing yaw damping.
        let (_, tau_r) = probe_aero_wrench(true, [v_trim, 0.0, 0.8], [0.0, 0.0, 0.25], 0.0);
        assert!(
            tau_r[2] < -50.0,
            "positive yaw rate must draw negative yaw damping from the vertical rudders, got Mz={:.2} N*m",
            tau_r[2]
        );
    }

    #[test]
    fn lattice_wing_warp_and_linked_rudder_signs_and_bounds() {
        let v_trim = FlyerDynamicCard::airborne_trim_cruise(true).initial_vel_world_mps[0];
        let (_, tau_unlinked) = probe_aero_wrench(false, [v_trim, 0.0, 0.8], [0.0, 0.0, 0.0], 0.08);
        let (_, tau_linked) = probe_aero_wrench(true, [v_trim, 0.0, 0.8], [0.0, 0.0, 0.0], 0.08);
        assert!(
            tau_unlinked[0] > 200.0 && tau_unlinked[0] < 4_000.0,
            "positive wing warp through StripSpec::twist_rad must roll right within physical lattice bounds, got Mx={:.2} N*m",
            tau_unlinked[0]
        );
        assert!(
            tau_linked[0] > 200.0 && tau_linked[0] < 4_000.0,
            "linked-rudder wing warp roll must remain positive and bounded, got Mx={:.2} N*m",
            tau_linked[0]
        );
        assert!(
            tau_linked[2] > 100.0 && tau_linked[2] > tau_unlinked[2] + 100.0,
            "slaved twin vertical rudders must supply proverse yaw: Mz_linked={:.2} N*m vs Mz_unlinked={:.2} N*m",
            tau_linked[2],
            tau_unlinked[2]
        );
    }

    #[test]
    fn rail_skid_contact_port_tangent_conforms_across_regimes() {
        use fs_ports::component::conformance::check_port_tangent;
        let gate = CancelGate::new();
        with_cx(&gate, |cx| {
            // 1. On-rail launch truck compressed with forward rolling + lateral speed + catapult
            let cat_card = FlyerDynamicCard::huffman_1904_catapult();
            let comp_cat = FlyerRailSkidContactComponent::new(cat_card.clone());
            let mut s_rail = RailSkidContactState::initial(&cat_card).unwrap();
            s_rail.pos_world_m[2] += 0.008;
            let stale_rail = RailSkidContactState::initial(&cat_card).unwrap();
            let inputs_rail = [-6.5, -0.35, -0.12, -0.04, -0.08, -0.03, cat_card.ambient_temp_k];
            check_port_tangent(
                &comp_cat,
                &Case {
                    state: &s_rail,
                    stale: &stale_rail,
                    dt_s: 1.0 / 30.0,
                    inputs: &inputs_rail,
                },
                1.0e-6,
                1.0e-6,
                cx,
            )
            .expect("on-rail + catapult PortTangent conforms");

            // 2. Ash-skid sand contact + Coulomb sliding + 3D pitch/roll rates
            let skid_card = FlyerDynamicCard::skid_landing_sandbox(6.0, 0.0);
            let comp_skid = FlyerRailSkidContactComponent::new(skid_card.clone());
            let mut s_skid = RailSkidContactState::initial(&skid_card).unwrap();
            s_skid.pos_world_m[2] = -skid_card.skid_drop_m + 0.015;
            let stale_skid = RailSkidContactState::initial(&skid_card).unwrap();
            let inputs_skid = [-5.2, -0.8, -0.25, -0.06, -0.11, -0.05, skid_card.ambient_temp_k];
            check_port_tangent(
                &comp_skid,
                &Case {
                    state: &s_skid,
                    stale: &stale_skid,
                    dt_s: 1.0 / 60.0,
                    inputs: &inputs_skid,
                },
                1.0e-6,
                1.0e-6,
                cx,
            )
            .expect("ash-skid sand contact PortTangent conforms");

            // 3. Airborne (no contact active)
            let air_card = FlyerDynamicCard::airborne_trim_cruise(true);
            let comp_air = FlyerRailSkidContactComponent::new(air_card.clone());
            let s_air = RailSkidContactState::initial(&air_card).unwrap();
            let inputs_air = [-13.5, -0.2, 0.4, -0.1, 0.05, -0.08, air_card.ambient_temp_k];
            check_port_tangent(
                &comp_air,
                &Case {
                    state: &s_air,
                    stale: &s_air,
                    dt_s: 1.0 / 30.0,
                    inputs: &inputs_air,
                },
                1.0e-9,
                1.0e-9,
                cx,
            )
            .expect("airborne contact PortTangent conforms");
        });
    }

    #[test]
    fn aero_propulsion_port_tangent_matches_finite_differences_and_adjoint() {
        use fs_ports::component::conformance::check_port_tangent;
        let gate = CancelGate::new();
        with_cx(&gate, |cx| {
            // 1. Full 44-panel Weissinger + BEMT + aeroelastic warp + linked rudder in 3-D flight
            let card = FlyerDynamicCard::airborne_trim_cruise(true);
            let comp = FlyerAeroPropulsionComponent::new(card.clone());
            let mut state = AeroPropulsionState::initial(&card).unwrap();
            state.orientation = UnitQuaternion::from_axis_angle(Vec3::new(0.3, 1.0, -0.2), 0.14).unwrap();
            let stale = AeroPropulsionState::initial(&card).unwrap();
            let v_trim = card.initial_vel_world_mps[0];
            let inputs = [
                -v_trim,
                -0.8,
                -0.35,
                -0.12,
                -0.08,
                -0.09,
                -1.2,
                0.3,
                -0.1,
                170.0,
                card.initial_canard_rad + 0.04,
                0.05,
                card.ambient_temp_k,
            ];
            check_port_tangent(
                &comp,
                &Case {
                    state: &state,
                    stale: &stale,
                    dt_s: 1.0 / 30.0,
                    inputs: &inputs,
                },
                5.0e-4,
                1.0e-4,
                cx,
            )
            .expect("Weissinger+BEMT PortTangent conforms");
            // Assert column-by-column JVP vs central FD accuracy across all 6 coupled Newton unknowns.
            let h_col = 1.0e-5;
            for col in 0..6 {
                let mut p_in = inputs;
                let mut m_in = inputs;
                p_in[col] += h_col;
                m_in[col] -= h_col;
                let mut st_p = state.clone();
                let mut st_m = state.clone();
                let mut out_p = [0.0; 11];
                let mut out_m = [0.0; 11];
                let mut dir = [0.0; 13];
                dir[col] = 1.0;
                let mut jvp = [0.0; 11];
                comp.propose(&state, 1.0 / 30.0, &p_in, &mut st_p, &mut out_p, cx).unwrap();
                comp.propose(&state, 1.0 / 30.0, &m_in, &mut st_m, &mut out_m, cx).unwrap();
                comp.jvp(&state, 1.0 / 30.0, &inputs, &dir, &mut jvp, cx).unwrap();
                for r in 0..11 {
                    let fd = (out_p[r] - out_m[r]) / (2.0 * h_col);
                    let err = (fd - jvp[r]).abs();
                    let scale = fd.abs().max(jvp[r].abs()).max(1.0);
                    assert!(
                        err <= 5.0e-4 * scale,
                        "Weissinger+BEMT JVP mismatch at col {col}, row {r}: fd={fd:.6}, jvp={:.6}, rel={:.3e}",
                        jvp[r],
                        err / scale
                    );
                }
            }

            // 2. Low-speed / engine-off closure (interior of smooth omega > 0, w_weiss == 0 domain).
            // Note: check_port_tangent scales its FD step by max(|inputs|) = T_amb_k (278 K),
            // giving step ~ 1.7e-3 m/s on a cubic dissipation term (~3e-6 O(h^2) truncation).
            let lo_card = FlyerDynamicCard::skid_landing_sandbox(0.8, 0.1);
            let lo_comp = FlyerAeroPropulsionComponent::new(lo_card.clone());
            let mut lo_state = AeroPropulsionState::initial(&lo_card).unwrap();
            lo_state.omega_prop_rad_s = 6.0;
            let lo_inputs = [
                -0.8,
                -0.2,
                -0.15,
                -0.1,
                0.08,
                -0.05,
                0.0,
                0.0,
                0.0,
                15.0,
                0.0,
                0.0,
                lo_card.ambient_temp_k,
            ];
            check_port_tangent(
                &lo_comp,
                &Case {
                    state: &lo_state,
                    stale: &lo_state,
                    dt_s: 1.0 / 60.0,
                    inputs: &lo_inputs,
                },
                1.0e-5,
                1.0e-6,
                cx,
            )
            .expect("low-speed aero PortTangent conforms");
            // Tight O(1e-6) perturbation check confirms exactness to 1e-9.
            let h = 1.0e-6;
            let dir = [0.3, -0.4, 0.25, -0.2, 0.15, -0.1, 0.1, -0.05, 0.08, 0.5, 0.0, 0.0, 0.0];
            let mut plus = lo_inputs;
            let mut minus = lo_inputs;
            for i in 0..13 {
                plus[i] += h * dir[i];
                minus[i] -= h * dir[i];
            }
            let mut st_p = lo_state.clone();
            let mut st_m = lo_state.clone();
            let mut out_p = [0.0; 11];
            let mut out_m = [0.0; 11];
            let mut jvp = [0.0; 11];
            lo_comp.propose(&lo_state, 1.0 / 60.0, &plus, &mut st_p, &mut out_p, cx).unwrap();
            lo_comp.propose(&lo_state, 1.0 / 60.0, &minus, &mut st_m, &mut out_m, cx).unwrap();
            lo_comp.jvp(&lo_state, 1.0 / 60.0, &lo_inputs, &dir, &mut jvp, cx).unwrap();
            for i in 0..11 {
                let fd = (out_p[i] - out_m[i]) / (2.0 * h);
                assert!(
                    (fd - jvp[i]).abs() <= 1.0e-7 * fd.abs().max(1.0),
                    "low-speed JVP mismatch on output {i}: fd={fd}, jvp={}",
                    jvp[i]
                );
            }
        });
    }

    #[test]
    fn ground_effect_at_rail_exit_matches_independent_image_vortex_estimate() {
        // Bead frankensim-rc-1109-root-3gc12.13.3.2 acceptance:
        // Compare the sourced 17 December 1903 launch rail-exit lift WITH and WITHOUT
        // exact `fs-wing` flat-plane vortex images at the EXACT same state (h = 2.4 m,
        // V_air = 15.0 m/s, launch pitch & trim canard) against an independent analytic
        // single-bound-vortex image pair estimate at h = 2.4 m.
        let gate = CancelGate::new_clock_free();
        let mut card_free = FlyerDynamicCard::kitty_hawk_dec17_1903();
        card_free.ground_effect = false;
        let mut card_ground = FlyerDynamicCard::kitty_hawk_dec17_1903();
        card_ground.ground_effect = true;

        let comp_free = FlyerAeroPropulsionComponent::new(card_free.clone());
        let comp_ground = FlyerAeroPropulsionComponent::new(card_ground.clone());
        let state = AeroPropulsionState::initial(&card_free).unwrap();
        let drive_pt = comp_free
            .design()
            .drive_at(state.omega_prop_rad_s)
            .unwrap();
        // Rail-exit state: 15.0 m/s relative airspeed into the 27 mph (12.07 m/s) headwind
        // -> ground speed ~2.93 m/s along the rail at h = 2.4 m, zero angular rates.
        let v_air = 15.0;
        let v_wind_x = card_free.wind_world_mps[0];
        let v_ground_x = v_air + v_wind_x;
        let inputs = [
            -v_ground_x,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            v_wind_x,
            0.0,
            0.0,
            drive_pt.prop_torque_nm,
            card_free.initial_canard_rad,
            0.0,
            card_free.ambient_temp_k,
        ];
        let mut st_free = state.clone();
        let mut st_ground = state.clone();
        let mut out_free = [0.0_f64; 11];
        let mut out_ground = [0.0_f64; 11];
        with_cx(&gate, |cx| {
            comp_free
                .propose(&state, 1.0 / 30.0, &inputs, &mut st_free, &mut out_free, cx)
                .expect("free-air rail-exit solve");
            comp_ground
                .propose(
                    &state,
                    1.0 / 30.0,
                    &inputs,
                    &mut st_ground,
                    &mut out_ground,
                    cx,
                )
                .expect("ground-effect rail-exit solve");
        });
        assert!(st_free.used_weissinger_bemt && st_ground.used_weissinger_bemt);
        let l_free = st_free.last_lift_n;
        let l_ground = st_ground.last_lift_n;
        let delta_l = l_ground - l_free;
        let weight_n = card_free.mass_kg * GRAVITY_MPS2;

        // Independent single-bound-vortex image pair estimate at h = 2.4 m, b = 12.29 m:
        //   Bound circulation Gamma = L_free / (rho * V * b).
        //   Mirror trailing vortex pair at depth 2*h induces midspan upwash
        //     dw = Gamma * b / (pi * (b^2 + 16 * h^2)),
        //   giving upwash incidence d_alpha = dw / V.
        //   On the Flyer biplane (wing area S = 2 * b * c, effective lifting-line slope
        //   CL_alpha ~ 2*pi / (1 + 2 / (b / c)) ≈ 4.75, reduced by ~0.75 for spanwise
        //   averaging & biplane gap): dL_est = q * S * CL_alpha_eff * d_alpha.
        let d = comp_free.design();
        let b = d.wing_span_m;
        let h = card_free.rail_cg_height_m;
        let s_wing = 2.0 * b * d.wing_chord_m;
        let q = 0.5 * card_free.rho_kg_m3 * v_air * v_air;
        let gamma_est = l_free / (card_free.rho_kg_m3 * v_air * b);
        let dw_mid = gamma_est * b / (core::f64::consts::PI * (b * b + 16.0 * h * h));
        let d_alpha_est = dw_mid / v_air;
        let ar = b / d.wing_chord_m;
        let cl_alpha_eff = (2.0 * core::f64::consts::PI / (1.0 + 2.0 / ar)) * 0.75;
        let delta_l_est = q * s_wing * cl_alpha_eff * d_alpha_est;

        eprintln!(
            "RAIL-EXIT GROUND EFFECT (h={h:.2} m, V_air={v_air:.2} m/s, W={weight_n:.1} N): \
             L_free={l_free:.1} N, L_ground={l_ground:.1} N, delta_L={delta_l:+.1} N ({:+.2}%), \
             single-vortex image-pair estimate={delta_l_est:+.1} N (ratio={:.3}), \
             D_free={:.1} N, D_ground={:.1} N, T_free={:.1} N, T_ground={:.1} N",
            100.0 * delta_l / l_free,
            delta_l / delta_l_est,
            st_free.last_drag_n,
            st_ground.last_drag_n,
            st_free.last_thrust_n,
            st_ground.last_thrust_n,
        );

        assert!(
            delta_l > 0.0,
            "vortex images across the ground plane must increase rail-exit lift: delta_L={delta_l:.1} N"
        );
        // Physical band: the 44-panel biplane + lower canard lattice must agree with the
        // single-bound-vortex image pair estimate within a factor of 2 (band [0.5, 2.0]).
        let ratio = delta_l / delta_l_est;
        assert!(
            (0.5..=2.0).contains(&ratio),
            "lattice ground-effect lift gain {delta_l:.1} N outside [0.5, 2.0] x independent estimate {delta_l_est:.1} N (ratio={ratio:.3})"
        );
    }

    #[test]
    fn ground_effect_port_tangent_conforms_at_rail_height() {
        use fs_ports::component::conformance::check_port_tangent;
        let gate = CancelGate::new_clock_free();
        with_cx(&gate, |cx| {
            let mut card = FlyerDynamicCard::kitty_hawk_dec17_1903();
            card.ground_effect = true;
            let comp = FlyerAeroPropulsionComponent::new(card.clone());
            let mut state = AeroPropulsionState::initial(&card).unwrap();
            // Nonzero pitch + roll at rail height (h = 2.4 m) so tilted GroundPlane
            // normal (g1, g2) and vertical offset sensitivities are all exercised!
            state.orientation =
                UnitQuaternion::from_axis_angle(Vec3::new(0.25, 1.0, -0.15), 0.10).unwrap();
            let stale = AeroPropulsionState::initial(&card).unwrap();
            let inputs = [
                -3.0,
                -0.6,
                -0.25,
                -0.10,
                -0.08,
                -0.07,
                -12.070_08,
                0.35,
                -0.10,
                170.0,
                card.initial_canard_rad + 0.03,
                0.04,
                card.ambient_temp_k,
            ];
            check_port_tangent(
                &comp,
                &Case {
                    state: &state,
                    stale: &stale,
                    dt_s: 1.0 / 30.0,
                    inputs: &inputs,
                },
                5.0e-4,
                1.0e-4,
                cx,
            )
            .expect("ground-effect Weissinger+BEMT PortTangent conforms at h = 2.4 m");

            // Column-by-column JVP vs central FD across all 6 coupled Newton unknowns.
            let h_col = 1.0e-5;
            for col in 0..6 {
                let mut p_in = inputs;
                let mut m_in = inputs;
                p_in[col] += h_col;
                m_in[col] -= h_col;
                let mut st_p = state.clone();
                let mut st_m = state.clone();
                let mut out_p = [0.0; 11];
                let mut out_m = [0.0; 11];
                let mut dir = [0.0; 13];
                dir[col] = 1.0;
                let mut jvp = [0.0; 11];
                comp.propose(&state, 1.0 / 30.0, &p_in, &mut st_p, &mut out_p, cx)
                    .unwrap();
                comp.propose(&state, 1.0 / 30.0, &m_in, &mut st_m, &mut out_m, cx)
                    .unwrap();
                comp.jvp(&state, 1.0 / 30.0, &inputs, &dir, &mut jvp, cx)
                    .unwrap();
                for r in 0..11 {
                    let fd = (out_p[r] - out_m[r]) / (2.0 * h_col);
                    let err = (fd - jvp[r]).abs();
                    let scale = fd.abs().max(jvp[r].abs()).max(1.0);
                    assert!(
                        err <= 5.0e-4 * scale,
                        "ground-effect JVP mismatch at col {col}, row {r}: fd={fd:.6}, jvp={:.6}, rel={:.3e}",
                        jvp[r],
                        err / scale
                    );
                }
            }
        });
    }

    #[test]
    fn seeded_ou_gusts_repeat_bit_for_bit_and_change_trajectory() {
        // Bead frankensim-rc-1109-root-3gc12.13.3.2 acceptance:
        // Fixed-seed fs-atmo OU gusts repeat bit-for-bit across runs, vary with
        // seed, diverge from steady wind, close the Ledger, and refuse invalid params.
        for bad in [
            FlyerGustSpec {
                seed: 1,
                sigma_mps: [-0.5, 0.0, 0.0],
                tau_s: [2.0, 2.0, 1.0],
            },
            FlyerGustSpec {
                seed: 1,
                sigma_mps: [1.0, 0.0, 0.0],
                tau_s: [0.0, 2.0, 1.0],
            },
            FlyerGustSpec {
                seed: 1,
                sigma_mps: [f64::NAN, 0.0, 0.0],
                tau_s: [2.0, 2.0, 1.0],
            },
            FlyerGustSpec {
                seed: 1,
                sigma_mps: [MAX_WIND_MPS + 1.0, 0.0, 0.0],
                tau_s: [2.0, 2.0, 1.0],
            },
        ] {
            let mut card = FlyerDynamicCard::kitty_hawk_dec17_1903();
            card.gusts = Some(bad);
            assert!(
                matches!(FlyerFlightSystem::new(card), Err(FlyerSystemError::InvalidCard(_))),
                "invalid gust spec {bad:?} must refuse"
            );
        }

        let mut card_a = FlyerDynamicCard::kitty_hawk_dec17_1903();
        card_a.gusts = Some(FlyerGustSpec::kitty_hawk_dec17_estimated(1903_12_17));
        let mut card_b = card_a.clone();
        card_b.gusts = Some(FlyerGustSpec::kitty_hawk_dec17_estimated(1903_12_18));
        let card_steady = FlyerDynamicCard::kitty_hawk_dec17_1903();

        let mut sim_a1 = FlyerFlightSystem::new(card_a.clone()).unwrap();
        let mut sim_a2 = FlyerFlightSystem::new(card_a.clone()).unwrap();
        let mut sim_b = FlyerFlightSystem::new(card_b).unwrap();
        let mut sim_steady = FlyerFlightSystem::new(card_steady).unwrap();

        let dt = 1.0 / 30.0;
        let mut w1 = vec![0.0_f64; SNAPSHOT_F64S];
        let mut w2 = vec![0.0_f64; SNAPSHOT_F64S];
        let mut wind_x_min = f64::INFINITY;
        let mut wind_x_max = f64::NEG_INFINITY;
        for step in 0..120 {
            sim_a1.step(dt).expect("gust run A1 step");
            sim_a2.step(dt).expect("gust run A2 step");
            sim_b.step(dt).expect("gust run B step");
            sim_steady.step(dt).expect("steady run step");

            sim_a1.snapshot_into(&mut w1).unwrap();
            sim_a2.snapshot_into(&mut w2).unwrap();
            for (idx, (&a, &b)) in w1.iter().zip(&w2).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "seeded gust replay must match bit-for-bit at step {step}, word {idx}: {a} vs {b}"
                );
            }
            let wx = sim_a1.snapshot().wind_world_mps[0];
            wind_x_min = wind_x_min.min(wx);
            wind_x_max = wind_x_max.max(wx);
        }

        let sa = sim_a1.snapshot();
        let sb = sim_b.snapshot();
        let ss = sim_steady.snapshot();
        assert!(
            wind_x_max - wind_x_min > 0.5,
            "OU gust sequence must actually vary wind along the rail: range [{wind_x_min:.2}, {wind_x_max:.2}] m/s"
        );
        assert!(
            (sa.pos_world_m[0] - sb.pos_world_m[0]).abs() > 1.0e-3
                || (sa.wind_world_mps[0] - sb.wind_world_mps[0]).abs() > 1.0e-3,
            "distinct seeds must produce distinct gust realizations"
        );
        assert!(
            (sa.pos_world_m[0] - ss.pos_world_m[0]).abs() > 1.0e-2,
            "gusts must move the aircraft trajectory relative to steady wind: x_gust={:.3} vs x_steady={:.3}",
            sa.pos_world_m[0],
            ss.pos_world_m[0]
        );
        assert!(
            sa.ledger_energy_residual_j.abs() < 1.0e-4,
            "gust run must close First-Law Ledger: {:.3e} J",
            sa.ledger_energy_residual_j
        );
    }

    #[test]
    fn sourced_december_17_launch_with_ground_effect_and_gusts_is_recorded() {
        // Honest comparison of the sourced 17 December 1903 launch (60 ft rail,
        // 27 mph headwind, rho = 1.294, dt = 1/30 s, declared pitch damper):
        //   1. Free-air baseline (ground_effect = false, steady wind)
        //   2. Ground effect active (ground_effect = true, steady wind)
        //   3. Ground effect + estimated Kitty Hawk OU gusts (3 fixed seeds)
        let dt = 1.0 / 30.0;
        let run_case = |label: &str, ground_effect: bool, gusts: Option<FlyerGustSpec>| {
            let mut card = FlyerDynamicCard::kitty_hawk_dec17_1903();
            card.ground_effect = ground_effect;
            card.gusts = gusts;
            let weight_n = card.mass_kg * GRAVITY_MPS2;
            let mut sim = FlyerFlightSystem::new(card.clone()).unwrap();
            sim.set_assist(Some(PitchDamper::emergence_test(&card)));
            let mut peak_lift_on_rail_n = 0.0_f64;
            let mut peak_thrust_n = 0.0_f64;
            let mut rail_exit_v = 0.0_f64;
            let mut rail_exit_t = f64::NAN;
            let mut peak_h = 0.0_f64;
            let mut flown_s = 0.0_f64;
            let mut stretch_s = 0.0_f64;
            let mut refused = None;
            for _ in 0..(14.0 / dt) as usize {
                let s_pre = sim.snapshot();
                if let Err(err) = sim.step(dt) {
                    refused = Some(format!(
                        "{err} (at t={:.3} x={:.3} h={:.3} Vair={:.3} alpha={:.4} beta={:.4} euler={:?} om={:?} wind={:?} dc={:.4} lift={:.1})",
                        s_pre.time_s, s_pre.pos_world_m[0], s_pre.altitude_m, s_pre.airspeed_mps,
                        s_pre.alpha_rad, s_pre.beta_rad, s_pre.euler_rad, s_pre.omega_body_rad_s,
                        s_pre.wind_world_mps, s_pre.applied_canard_rad, s_pre.lift_n
                    ));
                    break;
                }
                let s = sim.snapshot();
                peak_h = peak_h.max(s.altitude_m);
                peak_thrust_n = peak_thrust_n.max(s.thrust_n);
                if s.on_rail {
                    peak_lift_on_rail_n = peak_lift_on_rail_n.max(s.lift_n);
                    rail_exit_v = s.airspeed_mps;
                    rail_exit_t = s.time_s;
                }
                if s.outcome == Outcome::Airborne && s.lift_n >= s.weight_n {
                    stretch_s += s.dt_accepted_s;
                    flown_s = flown_s.max(stretch_s);
                } else {
                    stretch_s = 0.0;
                }
            }
            let end = sim.snapshot();
            eprintln!(
                "DEC17 [{label}]: rail_exit t={rail_exit_t:.2} s Vair={rail_exit_v:.2} m/s, \
                 peak_lift_on_rail={peak_lift_on_rail_n:.1} N (W={weight_n:.1} N, diff={:+.1} N), \
                 peak_T={peak_thrust_n:.1} N, flown={flown_s:.2} s, peak_h={peak_h:.2} m, \
                 end x={:.2} m h={:.2} m outcome={:?} ledger_res={:.3e} J refused={refused:?}",
                peak_lift_on_rail_n - weight_n,
                end.pos_world_m[0],
                end.altitude_m,
                end.outcome,
                end.ledger_energy_residual_j,
            );
            assert!(refused.is_none(), "[{label}] refused: {refused:?}");
            assert!(
                end.ledger_energy_residual_j.abs() < 1.0e-4,
                "[{label}] ledger residual: {:.3e} J",
                end.ledger_energy_residual_j
            );
            (peak_lift_on_rail_n, flown_s, end.pos_world_m[0])
        };

        let (l_free, _, _) = run_case("free-air steady", false, None);
        let (l_ground, _, _) = run_case("ground-effect steady", true, None);
        assert!(
            l_ground > l_free,
            "ground effect must increase peak lift on the 60-ft rail: {l_ground:.1} vs {l_free:.1} N"
        );
        for seed in [1903_12_17_u64, 1903_12_18, 1903_12_19] {
            let label = format!("ground-effect gusts seed={seed}");
            let _ = run_case(
                &label,
                true,
                Some(FlyerGustSpec::kitty_hawk_dec17_estimated(seed)),
            );
        }
    }

    #[test]
    fn calm_wind_1903_rail_launch_settles_on_sand_without_refusal() {
        let f = fly_like_the_page(
            FlyerDynamicCard::kitty_hawk_dec17_1903(),
            0.0,
            false,
            false,
            15.0,
        );
        eprintln!(
            "CALM 1903 assist=false: rail_exit_t={:?} V={:.2} flown={:.2} x={:.2} t={:.2} outcome={:?} refused={:?}",
            f.rail_exit_time_s, f.rail_exit_airspeed_mps, f.flown_s, f.x_m, f.time_s, f.outcome, f.refused
        );
        assert!(f.refused.is_none(), "calm-wind 1903 launch must not refuse: {:?}", f.refused);
        assert_eq!(f.outcome, Outcome::Stopped);
    }
}
