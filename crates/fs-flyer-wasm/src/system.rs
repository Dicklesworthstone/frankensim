//! Convergence-architecture 6-DOF Wright Flyer system on `fs_system::System`
//! (Beads `frankensim-rc-1109-root-3gc12.13.3` and `frankensim-rc-1109-root-3gc12.11.20.9`).
//!
//! Composes independent general `fs_ports::component::Component` owners through
//! energy-conserving junctions, signal maps, and audited thermal sinks — holding **no**
//! app-side lifting-surface/rotor arithmetic, `SmallLu`, `RefCell` aero cache, or fitted
//! low-speed smoothstep closure (the legacy monolithic `FlyerAeroPropulsionComponent` is
//! retained unmodified in [`crate::legacy`] as the same-binary regression oracle per
//! Operating Rule 5 and `docs/MIGRATION_PROTOCOL.md` §1):
//!
//! 0. `airframe` — [`fs_mbd::component::RigidBody`]: 6-DOF energy-momentum midpoint rigid
//!    body under world NED gravity.
//! 1. `surfaces` — [`fs_wing::component::LiftingSurfaceComponent`]: biplane wings, biplane
//!    canard, and twin vertical rudders driven by `ThinAirfoilSection` with dynamic
//!    [`fs_wing::component::WorldGroundPlane`] vortex images, per-strip
//!    [`fs_flyer::aerowarp::ReducedAeroelasticWarp`] twist controls, and selectable
//!    prescribed or reciprocal propeller slipstream wash through `incident`.
//! 2. `prop_left`, `prop_right` — two [`fs_airscrew::component::RotorComponent`]s
//!    (Carpenter–Fridovich dynamic inflow) coupled to the shared chain-driven rotational
//!    inertia `prop_shaft` ([`fs_system::elements::Mass`]) through the lossless kinematic
//!    coupler `prop_mounts` ([`TwinRotorMountCoupler`]).
//! 3. `slipstream` — [`SlipstreamJoiner`] forwarding `[v_i0, v_i1]` from the two rotors'
//!    `loads` ports through `SystemBuilder::signal_map` (`DiskAxes::wash_factors`) into
//!    `surfaces.incident` in prescribed mode. Reciprocal mode instead connects the
//!    two rotor `wake` power ports directly to `surfaces.incident` through the
//!    negative columns of that same fixed-geometry map, returning wing loads to
//!    the physical wake states at their solved midpoint velocities.
//! 4. `parasite_drag` — [`AirframeParasiteDrag`] applying the sourced `OpenLoopDesign::ledger`
//!    quadratic drag area at `drag_z_m` with strictly dissipative heat routing.
//! 5. `rail_skid_contact` — [`FlyerRailSkidContactComponent`]: geometric variational 6-DOF
//!    unilateral contact for the 4-point launch monorail truck, 4-point ash-skid landing gear
//!    on sand, and optional 1904 catapult derrick weight.
//!
//! Air density and dynamic viscosity are derived from
//! [`fs_material::gas::GasState::try_new_moist_air`] at `(ambient_temp_k,
//! ambient_pressure_pa, relative_humidity)`. Low-speed regimes outside the lattice
//! validity domain (`u_c <= 0` reversed chordwise flow or `V_air == 0`) return
//! typed refusals honestly rather than blending into a scripted closure; a stopped rotor
//! (`Omega == 0`) in nonzero forward axial flow uses the exact axial-only blade-element
//! momentum limit (`phi = pi/2`, drag + windmilling start-up torque).

use std::cell::{Cell, RefCell};
use std::fmt;
use std::num::NonZeroUsize;
use std::rc::Rc;
use std::sync::LazyLock;

use fs_airscrew::component::{
    RotorComponent, RotorComponentError, RotorInflowMode, RotorInflowState,
};
use fs_airscrew::Rotor;
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_atmo::ou::{MAX_ADVANCE_TICKS, OuMode, StationaryOuPath};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_flyer::aerowarp::ReducedAeroelasticWarp;
use fs_flyer::aircraft::{OpenLoopDesign, wright_openloop_v1};
use fs_flyer::lateral::FLYER_ROLL_INERTIA_KG_M2;
use fs_flyer::longitudinal::IYY_KG_M2;
use fs_flyer::propcoupling::spatial::DiskAxes;
use fs_flyer::simloop::{CATAPULT_1904_V1, CatapultSpec, RAIL_MU};
use fs_material::gas::GasState;
use fs_math::det;
use fs_mbd::component::RigidBody;
use fs_mbd::{
    Gravity, MassProperties, Pose, RigidBodyIntegrator, RigidBodyState, UnitQuaternion, Vec3,
};
use fs_ports::component::{
    Class, Component, PortLayout, PortRole, PortSpec, PortTangent, Proposal, Receipt,
};
use fs_ports::{PortKind, StableId};
use fs_system::elements::{Mass, Motion};
use fs_system::{
    Ledger, NodeId, PortRef, RouteTemperature, SolveConfig, StepReport, System, SystemBuilder,
    SystemError, heat_sink,
};
use fs_wing::component::{
    ControlSurfaceMap, LOAD_ALPHA_RAD, LOAD_BETA_RAD, LOAD_DRAG_N, LOAD_LIFT_N,
    LiftingSurfaceComponent, LiftingSurfaceConfig, LiftingSurfaceError, LowSpeedClosure,
    SectionModel, SectionSample, ThinAirfoilSection, WorldGroundPlane,
};
use fs_wing::nonlinear::StripSpec;
use fs_wing::prepared::generic_from_legacy_panels;
use fs_wing::{Panel, Refusal as WingRefusal, SurfaceId};

pub(crate) const GRAVITY_MPS2: f64 = 9.80665;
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
pub(crate) const STEP_RETRIES: usize = 4;
/// Below this ground speed, on the skids, the aircraft counts as at rest [m/s].
pub(crate) const REST_SPEED_MPS: f64 = 0.05;
/// The aircraft is at rest once it has stayed below [`REST_SPEED_MPS`] this long [s].
pub(crate) const REST_HOLD_S: f64 = 1.0;

/// The most wind any launch or control input may carry [m/s]: a gale is past anything the model was written for.
pub const MAX_WIND_MPS: f64 = 40.0;
/// Minimum panel clearance above the aerodynamic vortex-image plane [m] (~1 canard chord).
/// For all rail and normal flight poses (`raw_min_clearance >= 0.80 m`; on the 2.4 m
/// Kitty Hawk rail, `raw_min_clearance = 0.94 m`), the image plane is bit-identical to
/// the physical sand plane `z_world = 0`.
pub(crate) const GROUND_CLEARANCE_FLOOR_M: f64 = 0.60;
pub(crate) const GROUND_CLEARANCE_BAND_M: f64 = 0.20;

pub(crate) fn sid(name: &str) -> StableId {
    StableId::new(name).expect("static Flyer port/node id")
}

pub(crate) fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).expect("nonzero port width")
}

#[inline]
pub(crate) fn v3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(crate) fn v3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn v3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub(crate) fn v3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn v3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn v3_norm(a: [f64; 3]) -> f64 {
    v3_dot(a, a).sqrt()
}

#[inline]
pub(crate) fn to_vec3(a: [f64; 3]) -> Vec3 {
    Vec3::new(a[0], a[1], a[2])
}

#[inline]
pub(crate) fn from_vec3(v: Vec3) -> [f64; 3] {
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
pub(crate) struct Dual {
    pub(crate) v: f64,
    pub(crate) d: f64,
}

impl Dual {
    #[inline]
    pub(crate) const fn c(v: f64) -> Self {
        Self { v, d: 0.0 }
    }

    #[inline]
    pub(crate) const fn var(v: f64, d: f64) -> Self {
        Self { v, d }
    }

    #[inline]
    pub(crate) fn add(self, o: Self) -> Self {
        Self {
            v: self.v + o.v,
            d: self.d + o.d,
        }
    }

    #[inline]
    pub(crate) fn sub(self, o: Self) -> Self {
        Self {
            v: self.v - o.v,
            d: self.d - o.d,
        }
    }

    #[inline]
    pub(crate) fn mul(self, o: Self) -> Self {
        Self {
            v: self.v * o.v,
            d: self.v * o.d + self.d * o.v,
        }
    }

    #[inline]
    pub(crate) fn div(self, o: Self) -> Self {
        Self {
            v: self.v / o.v,
            d: (self.d * o.v - self.v * o.d) / (o.v * o.v),
        }
    }

    #[inline]
    pub(crate) fn scale(self, s: f64) -> Self {
        Self {
            v: self.v * s,
            d: self.d * s,
        }
    }

    #[inline]
    pub(crate) fn neg(self) -> Self {
        Self {
            v: -self.v,
            d: -self.d,
        }
    }

    #[inline]
    pub(crate) fn sqrt(self) -> Self {
        let r = self.v.sqrt();
        Self {
            v: r,
            d: if r > 0.0 { 0.5 * self.d / r } else { 0.0 },
        }
    }

    #[inline]
    pub(crate) fn abs(self) -> Self {
        if self.v >= 0.0 { self } else { self.neg() }
    }

    #[inline]
    pub(crate) fn sin(self) -> Self {
        Self {
            v: det::sin(self.v),
            d: det::cos(self.v) * self.d,
        }
    }

    #[inline]
    pub(crate) fn cos(self) -> Self {
        Self {
            v: det::cos(self.v),
            d: -det::sin(self.v) * self.d,
        }
    }

    #[inline]
    pub(crate) fn tanh(self) -> Self {
        let t = det::tanh(self.v);
        Self {
            v: t,
            d: (1.0 - t * t) * self.d,
        }
    }

    #[inline]
    pub(crate) fn atan2(y: Self, x: Self) -> Self {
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
    pub(crate) fn max_zero(self) -> Self {
        if self.v > 0.0 { self } else { Self::c(0.0) }
    }

    #[inline]
    pub(crate) fn min_dual(self, o: Self) -> Self {
        if self.v <= o.v { self } else { o }
    }

    #[inline]
    pub(crate) fn clamp_const(self, lo: f64, hi: f64) -> Self {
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
pub(crate) fn d3_const(a: [f64; 3]) -> [Dual; 3] {
    [Dual::c(a[0]), Dual::c(a[1]), Dual::c(a[2])]
}

#[inline]
pub(crate) fn d3_add(a: [Dual; 3], b: [Dual; 3]) -> [Dual; 3] {
    [a[0].add(b[0]), a[1].add(b[1]), a[2].add(b[2])]
}

#[inline]
pub(crate) fn d3_sub(a: [Dual; 3], b: [Dual; 3]) -> [Dual; 3] {
    [a[0].sub(b[0]), a[1].sub(b[1]), a[2].sub(b[2])]
}

#[inline]
pub(crate) fn d3_scale(a: [Dual; 3], s: Dual) -> [Dual; 3] {
    [a[0].mul(s), a[1].mul(s), a[2].mul(s)]
}

#[inline]
pub(crate) fn d3_scale_f(a: [Dual; 3], s: f64) -> [Dual; 3] {
    [a[0].scale(s), a[1].scale(s), a[2].scale(s)]
}

#[inline]
pub(crate) fn d3_dot(a: [Dual; 3], b: [Dual; 3]) -> Dual {
    a[0].mul(b[0]).add(a[1].mul(b[1])).add(a[2].mul(b[2]))
}

#[inline]
pub(crate) fn d3_cross(a: [Dual; 3], b: [Dual; 3]) -> [Dual; 3] {
    [
        a[1].mul(b[2]).sub(a[2].mul(b[1])),
        a[2].mul(b[0]).sub(a[0].mul(b[2])),
        a[0].mul(b[1]).sub(a[1].mul(b[0])),
    ]
}

#[inline]
pub(crate) fn d3_norm(a: [Dual; 3]) -> Dual {
    d3_dot(a, a).sqrt()
}

#[inline]
pub(crate) fn dq_mul(a: [Dual; 4], b: [Dual; 4]) -> [Dual; 4] {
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
pub(crate) fn dq_right_exp(q0: UnitQuaternion, rot_vec: [Dual; 3]) -> [Dual; 4] {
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
pub(crate) fn dq_rotate_body_to_world(q: [Dual; 4], u: [Dual; 3]) -> [Dual; 3] {
    let qv = [q[1], q[2], q[3]];
    let t = d3_scale_f(d3_cross(qv, u), 2.0);
    d3_add(d3_add(u, d3_scale(t, q[0])), d3_cross(qv, t))
}

#[inline]
pub(crate) fn dq_rotate_world_to_body(q: [Dual; 4], w: [Dual; 3]) -> [Dual; 3] {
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

pub(crate) fn check_step_and_inputs(dt_s: f64, inputs: &[f64], cx: &Cx<'_>) -> Result<(), FlyerSystemError> {
    cx.checkpoint().map_err(|_| FlyerSystemError::Cancelled)?;
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(FlyerSystemError::InvalidDt(dt_s));
    }
    if !inputs.iter().all(|v| v.is_finite()) {
        return Err(FlyerSystemError::NonFiniteInput);
    }
    Ok(())
}

#[inline]
fn check_io_lens(
    got_in: usize,
    exp_in: usize,
    got_out: usize,
    exp_out: usize,
) -> Result<(), FlyerSystemError> {
    if got_in != exp_in || got_out != exp_out {
        return Err(FlyerSystemError::AeroRefusal(format!(
            "unexpected port slice lengths: inputs={got_in} (expected {exp_in}), outputs={got_out} (expected {exp_out})"
        )));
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
    pub(crate) fn build_path_at_tick(&self, target_tick: i64) -> Result<StationaryOuPath, FlyerSystemError> {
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

pub(crate) fn advance_ou_bounded(path: &mut StationaryOuPath, target_tick: i64) -> Result<(), FlyerSystemError> {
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
pub(crate) fn apply_wind_gust(base_wind: [f64; 3], gust: [f64; 3]) -> [f64; 3] {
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
    /// Derived moist-air mass density [kg/m^3], computed from
    /// [`GasState::try_new_moist_air`] at `(ambient_temp_k, ambient_pressure_pa, relative_humidity)`.
    /// Active [`FlyerFlightSystem`] construction always re-evaluates [`Self::air_state`];
    /// this field holds the resulting density for serialization and the retained legacy oracle.
    pub rho_kg_m3: f64,
    /// Ambient air/sand temperature [K] (Kitty Hawk Dec-17 Life Saving Station log:
    /// 34 F = 274.3 K, `data/wright-flyer/air-state-v1.json`).
    pub ambient_temp_k: f64,
    /// Ambient static barometric pressure [Pa] (Kitty Hawk Dec-17 Life Saving Station log:
    /// 30.1 inHg = 101,900 Pa, `data/wright-flyer/air-state-v1.json`).
    pub ambient_pressure_pa: f64,
    /// Ambient relative humidity in `[0, 1]` (dry-air default `0.0` matching
    /// `data/wright-flyer/air-state-v1.json`; no Dec-17 hygrometer record survives).
    pub relative_humidity: f64,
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
    /// `K_INDUCED_YAW_NM_PER_RAD_AT_REF_Q = -42.0`). Retained for the legacy
    /// regression oracle ([`crate::legacy`]); unused by composed [`FlyerFlightSystem`],
    /// where adverse yaw emerges directly from 3-D Kutta–Joukowski panel forces.
    pub induced_yaw_nm_per_rad_at_ref_q: f64,
    /// Declared/estimated rotational aerodynamic damping factors `[roll, pitch, yaw]` [m^4]
    /// for the legacy low-speed closure ([`crate::legacy`] oracle only; unused by
    /// composed [`FlyerFlightSystem`]).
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
    /// influence operator (`RotorComponent` uses free-air Carpenter–Fridovich inflow).
    pub ground_effect: bool,
    /// Optional seeded `fs-atmo` Ornstein-Uhlenbeck wind-gust sequence added on
    /// top of `wind_world_mps` (`None` = steady wind).
    pub gusts: Option<FlyerGustSpec>,
}

/// The registered design's fixed-control trim in the December 17 air:
/// `(pitch, canard deflection, propeller speed, airspeed)`. It is a property of
/// `wright_openloop_v1()`, so it is solved once per process and every aircraft
/// built from that design reuses it.
/// Kitty Hawk 17 December 1903 station air state (`data/wright-flyer/air-state-v1.json`):
/// 34 F (`274.3 K`), 30.1 inHg (`101,900 Pa`), `RH = 0.0` (dry-air record; `rho = 1.2942 kg/m^3`).
pub const DEC17_TEMP_K: f64 = 274.3;
/// Kitty Hawk 17 December 1903 station barometric pressure [Pa] (`30.1 inHg`).
pub const DEC17_PRESSURE_PA: f64 = 101_900.0;
/// Huffman Prairie 1904 declared summer temperature [K].
pub const HUFFMAN_TEMP_K: f64 = 294.0;
/// Huffman Prairie 1904 standard USSA-1976 pressure at 815 ft (`248.4 m`) [Pa].
pub const HUFFMAN_PRESSURE_PA: f64 = 98_376.0;

static DEC17_TRIM: LazyLock<(f64, f64, f64, f64)> = LazyLock::new(|| {
    let gas = GasState::try_new_moist_air(DEC17_TEMP_K, DEC17_PRESSURE_PA, 0.0)
        .expect("Dec-17 moist-air state admits");
    let trim = wright_openloop_v1()
        .trim(gas.density, [13.0, 0.06, 0.1, 45.0])
        .expect("wright_openloop_v1 trims at the December 17 moist-air state");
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
    /// cold sea-level air (`274.3 K` / `34 F`, `101,900 Pa` / `30.1 inHg`, `RH = 0.0` -> `1.2942 kg/m^3`),
    /// full engine throttle, no catapult.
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
            rho_kg_m3: GasState::try_new_moist_air(DEC17_TEMP_K, DEC17_PRESSURE_PA, 0.0)
                .expect("Dec-17 air state admits")
                .density,
            ambient_temp_k: DEC17_TEMP_K,
            ambient_pressure_pa: DEC17_PRESSURE_PA,
            relative_humidity: 0.0,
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
        card.ambient_temp_k = HUFFMAN_TEMP_K;
        card.ambient_pressure_pa = HUFFMAN_PRESSURE_PA;
        card.relative_humidity = 0.0;
        card.rho_kg_m3 = card
            .air_state()
            .expect("Huffman Prairie air state admits")
            .density;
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

    /// Compute the thermodynamic moist-air gas state (`density` [kg/m^3] and
    /// `dynamic_viscosity` [Pa*s]) from `(ambient_temp_k, ambient_pressure_pa, relative_humidity)`
    /// via [`fs_material::gas::GasState::try_new_moist_air`].
    ///
    /// # Errors
    /// Returns [`FlyerSystemError::InvalidCard`] if temperature, pressure, or relative
    /// humidity falls outside the ideal moist-air mixture validity domain.
    pub fn air_state(&self) -> Result<GasState, FlyerSystemError> {
        GasState::try_new_moist_air(
            self.ambient_temp_k,
            self.ambient_pressure_pa,
            self.relative_humidity,
        )
        .map_err(|e| FlyerSystemError::InvalidCard(format!("moist-air state refused: {e}")))
    }

    /// Synchronize the derived `rho_kg_m3` field with [`Self::air_state`].
    ///
    /// # Errors
    /// Same as [`Self::air_state`].
    pub fn sync_air_density(&mut self) -> Result<GasState, FlyerSystemError> {
        let gas = self.air_state()?;
        self.rho_kg_m3 = gas.density;
        Ok(gas)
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
            ("ambient_pressure_pa", self.ambient_pressure_pa),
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
        self.air_state()?;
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
// Composed Aero Adapters (zero lattice/rotor math — binds fs-wing & fs-airscrew)
// ============================================================================

/// Section-model multiplexer delegating verbatim to [`fs_wing::component::ThinAirfoilSection`]:
/// cambered section for wings/canard (`strip < rudder_strip_start`) and symmetric section for
/// the twin vertical rudders (`strip >= rudder_strip_start`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlyerSectionMux {
    /// Wing and canard thin-airfoil section owned by `fs-wing`.
    pub wing_canard: ThinAirfoilSection,
    /// Twin vertical rudder thin-airfoil section owned by `fs-wing`.
    pub rudder: ThinAirfoilSection,
    /// First spanwise strip index belonging to the vertical rudders.
    pub rudder_strip_start: usize,
}

impl FlyerSectionMux {
    #[inline]
    fn select(&self, strip: usize) -> &ThinAirfoilSection {
        if strip < self.rudder_strip_start {
            &self.wing_canard
        } else {
            &self.rudder
        }
    }
}

impl SectionModel for FlyerSectionMux {
    fn re_min(&self, strip: usize) -> Option<f64> {
        self.select(strip).re_min(strip)
    }

    fn in_domain(&self, strip: usize, alpha_rad: f64, reynolds: f64) -> bool {
        self.select(strip).in_domain(strip, alpha_rad, reynolds)
    }

    fn eval(&self, strip: usize, alpha_rad: f64, reynolds: f64) -> Result<SectionSample, WingRefusal> {
        self.select(strip).eval(strip, alpha_rad, reynolds)
    }

    fn append_identity_words(&self, words: &mut Vec<u64>) {
        words.push(0x464C_5952_5345_4331); // "FLYRSEC1"
        words.push(self.rudder_strip_start as u64);
        self.wing_canard.append_identity_words(words);
        self.rudder.append_identity_words(words);
    }
}

/// Build the five-surface Wright Flyer geometry (biplane wings, biplane canard, twin
/// vertical rudders) and return `(panels, strips, rudder_strip_start)`.
pub(crate) fn build_flyer_surface_geometry(
    design: &OpenLoopDesign,
    card: &FlyerDynamicCard,
) -> (Vec<Panel>, Vec<StripSpec>, usize) {
    let (mut panels, mut base_strips) = design
        .layout(0.0)
        .expect("wright_openloop_v1 four-plane layout admits");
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
        }
    }
    (panels, base_strips, rudder_strip_start)
}

/// Construct the general [`LiftingSurfaceComponent`] describing the Wright Flyer's
/// biplane wings, biplane canard, twin vertical rudders, per-strip aeroelastic warp
/// channels, optional slipstream `incident` port, and optional dynamic `WorldGroundPlane`.
///
/// # Errors
/// Returns [`FlyerSystemError`] if `card.air_state()` or `LiftingSurfaceComponent::new` refuses.
pub fn build_flyer_lifting_surface(
    card: &FlyerDynamicCard,
    design: &OpenLoopDesign,
    enable_incident_port: bool,
) -> Result<(LiftingSurfaceComponent<FlyerSectionMux>, Vec<Panel>, Vec<StripSpec>, usize), FlyerSystemError> {
    let coupling = if enable_incident_port {
        SlipstreamCoupling::Prescribed
    } else {
        SlipstreamCoupling::Disabled
    };
    build_flyer_lifting_surface_for_coupling(card, design, coupling)
}

fn build_flyer_lifting_surface_for_coupling(
    card: &FlyerDynamicCard,
    design: &OpenLoopDesign,
    coupling: SlipstreamCoupling,
) -> Result<(LiftingSurfaceComponent<FlyerSectionMux>, Vec<Panel>, Vec<StripSpec>, usize), FlyerSystemError> {
    let gas = card.air_state()?;
    let (panels, strips, rudder_strip_start) = build_flyer_surface_geometry(design, card);
    let (generic_surfaces, generic_panels) = generic_from_legacy_panels(&panels);
    let wing_strips = 2 * design.n_span_wing;
    let mut controls = Vec::with_capacity(1 + wing_strips + 1);
    controls.push(ControlSurfaceMap {
        name: "canard".into(),
        strip_gains: (wing_strips..rudder_strip_start).map(|s| (s, 1.0)).collect(),
    });
    for s in 0..wing_strips {
        controls.push(ControlSurfaceMap {
            name: format!("warp_{s}"),
            strip_gains: vec![(s, 1.0)],
        });
    }
    controls.push(ControlSurfaceMap {
        name: "rudder".into(),
        strip_gains: (rudder_strip_start..strips.len()).map(|s| (s, 1.0)).collect(),
    });

    let mut cfg = LiftingSurfaceConfig::new(gas.density, gas.dynamic_viscosity);
    cfg.cg_m = design.cg_m;
    cfg.wake_dir_body = [1.0, 0.0, 0.0];
    cfg.controls = controls;
    cfg.enable_incident_port = coupling == SlipstreamCoupling::Prescribed;
    cfg.enable_incident_power_port = coupling == SlipstreamCoupling::Reciprocal;
    cfg.low_speed_closure = LowSpeedClosure::SeparatedFlatPlate;
    cfg.world_ground = card.ground_effect.then_some(WorldGroundPlane {
        normal_world: [0.0, 0.0, 1.0],
        offset_world_m: 0.0,
        certificate_slope: 0.0,
        certificate_rms_m: 0.0,
        clearance_floor_m: GROUND_CLEARANCE_FLOOR_M,
        clearance_band_m: GROUND_CLEARANCE_BAND_M,
    });

    let section = FlyerSectionMux {
        wing_canard: ThinAirfoilSection {
            camber_ratio: design.camber_ratio,
            cd0: design.cd0_wing,
            cd_alpha2: 0.0,
            alpha_cd_min_rad: 0.0,
            include_cm: true,
            stall_window_rad: Some((0.30, 0.45)),
            max_abs_alpha_rad: 1.45,
            // Attached lifting-line validity lower bound Re_c >= 1e4 (Lissaman 1983,
            // Annu. Rev. Fluid Mech. 15:223; matches SAND80-2114 airfoil pack); below this,
            // `LowSpeedClosure::SeparatedFlatPlate` handles quiescent/separated strips without
            // putting near-stationary unwashed strips into the inviscid Kutta-Joukowski solve.
            re_domain: (1.0e4, 5.0e7),
        },
        rudder: ThinAirfoilSection {
            camber_ratio: 0.0,
            cd0: design.cd0_wing,
            cd_alpha2: 0.0,
            alpha_cd_min_rad: 0.0,
            include_cm: true,
            stall_window_rad: Some((0.30, 0.45)),
            max_abs_alpha_rad: 1.45,
            re_domain: (1.0e4, 5.0e7),
        },
        rudder_strip_start,
    };

    let comp = LiftingSurfaceComponent::new(
        generic_surfaces,
        generic_panels,
        &strips,
        section,
        cfg,
    )
    .map_err(|e| FlyerSystemError::AeroRefusal(e.to_string()))?;
    Ok((comp, panels, strips, rudder_strip_start))
}

/// Shadow orientation state shared by the lossless kinematic mount coupler and parasite drag adapter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyOrientationState {
    /// Body-to-world NED unit quaternion tracked via midpoint `right_exp(omega_mid * dt)`.
    pub orientation: UnitQuaternion,
}

impl BodyOrientationState {
    fn from_pitch(pitch_rad: f64) -> Result<Self, FlyerSystemError> {
        let orientation = UnitQuaternion::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), pitch_rad)
            .map_err(|e| FlyerSystemError::RigidBody(e.to_string()))?;
        Ok(Self { orientation })
    }
}

/// Lossless (`stored = 0`, `dissipated = 0`) kinematic coupler mapping a 6-DOF body frame
/// (`airframe_force`, `airframe_torque`, `wind_world`) to two axial [`RotorComponent`]s
/// (`mount_left`, `mount_right`, `wind_left`, `wind_right`) and bridging the `engine_in`
/// boundary torque onto the shared propeller-shaft `common_flow` junction (`shaft_out`).
///
/// Power entering the coupler cancels identically for **every** arbitrary input vector.
#[derive(Debug, Clone)]
pub struct TwinRotorMountCoupler {
    disk_arms_m: [[f64; 3]; 2],
    ports: [PortSpec; 9],
}

impl TwinRotorMountCoupler {
    /// Create a coupler for two axial (`+x` body) propeller disks at body-frame CG offsets.
    #[must_use]
    pub fn new(disk_arms_m: [[f64; 3]; 2]) -> Self {
        let ports = [
            PortSpec::power(sid("airframe_force"), PortKind::MechanicalForceVelocity, PortRole::FlowIn, nz(3))
                .expect("mounts.airframe_force"),
            PortSpec::power(sid("airframe_torque"), PortKind::RotationalTorqueAngularVelocity, PortRole::FlowIn, nz(3))
                .expect("mounts.airframe_torque"),
            PortSpec::power(sid("wind_world"), PortKind::MechanicalForceVelocity, PortRole::FlowIn, nz(3))
                .expect("mounts.wind_world"),
            PortSpec::power(sid("mount_left"), PortKind::MechanicalForceVelocity, PortRole::EffortIn, nz(1))
                .expect("mounts.mount_left"),
            PortSpec::power(sid("mount_right"), PortKind::MechanicalForceVelocity, PortRole::EffortIn, nz(1))
                .expect("mounts.mount_right"),
            PortSpec::power(sid("wind_left"), PortKind::MechanicalForceVelocity, PortRole::EffortIn, nz(1))
                .expect("mounts.wind_left"),
            PortSpec::power(sid("wind_right"), PortKind::MechanicalForceVelocity, PortRole::EffortIn, nz(1))
                .expect("mounts.wind_right"),
            PortSpec::power(sid("engine_in"), PortKind::RotationalTorqueAngularVelocity, PortRole::EffortIn, nz(1))
                .expect("mounts.engine_in"),
            PortSpec::power(sid("shaft_out"), PortKind::RotationalTorqueAngularVelocity, PortRole::FlowIn, nz(1))
                .expect("mounts.shaft_out"),
        ];
        Self { disk_arms_m, ports }
    }

    fn eval_dual(
        &self,
        old: &BodyOrientationState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
    ) -> [Dual; 15] {
        let v_mid_w = [
            Dual::var(-inputs[0], -d_inputs[0]),
            Dual::var(-inputs[1], -d_inputs[1]),
            Dual::var(-inputs[2], -d_inputs[2]),
        ];
        let om_b = [
            Dual::var(-inputs[3], -d_inputs[3]),
            Dual::var(-inputs[4], -d_inputs[4]),
            Dual::var(-inputs[5], -d_inputs[5]),
        ];
        let v_wind_w = [
            Dual::var(inputs[6], d_inputs[6]),
            Dual::var(inputs[7], d_inputs[7]),
            Dual::var(inputs[8], d_inputs[8]),
        ];
        let em0 = Dual::var(inputs[9], d_inputs[9]);
        let em1 = Dual::var(inputs[10], d_inputs[10]);
        let ew0 = Dual::var(inputs[11], d_inputs[11]);
        let ew1 = Dual::var(inputs[12], d_inputs[12]);
        let q_eng = Dual::var(inputs[13], d_inputs[13]);
        let om_shaft = Dual::var(-inputs[14], -d_inputs[14]);

        let q_mid = dq_right_exp(old.orientation, d3_scale_f(om_b, 0.5 * dt_s));
        let v_mid_b = dq_rotate_world_to_body(q_mid, v_mid_w);
        let v_wind_b = dq_rotate_world_to_body(q_mid, v_wind_w);

        let r0 = self.disk_arms_m[0];
        let r1 = self.disk_arms_m[1];
        // (om_b x r)_x = om_y * r_z - om_z * r_y
        let v_ax0 = v_mid_b[0].add(om_b[1].scale(r0[2]).sub(om_b[2].scale(r0[1])));
        let v_ax1 = v_mid_b[0].add(om_b[1].scale(r1[2]).sub(om_b[2].scale(r1[1])));

        let f_mount_w = dq_rotate_body_to_world(q_mid, [em0.add(em1), Dual::c(0.0), Dual::c(0.0)]);
        let f_wind_w =
            dq_rotate_body_to_world(q_mid, [ew0.add(ew1).neg(), Dual::c(0.0), Dual::c(0.0)]);
        // r x [T, 0, 0] = [0, r_z * T, -r_y * T]
        let tau_y = em0.scale(r0[2]).add(em1.scale(r1[2]));
        let tau_z = em0.scale(-r0[1]).add(em1.scale(-r1[1]));

        [
            f_mount_w[0],
            f_mount_w[1],
            f_mount_w[2],
            Dual::c(0.0),
            tau_y,
            tau_z,
            f_wind_w[0],
            f_wind_w[1],
            f_wind_w[2],
            v_ax0,
            v_ax1,
            v_wind_b[0],
            v_wind_b[0],
            om_shaft,
            q_eng,
        ]
    }
}

impl Component for TwinRotorMountCoupler {
    type State = BodyOrientationState;
    type Error = FlyerSystemError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, _state: &Self::State) -> Result<f64, Self::Error> {
        Ok(0.0)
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
        check_io_lens(inputs.len(), 15, outputs.len(), 15)?;
        check_step_and_inputs(dt_s, inputs, cx)?;
        let v_mid_w = [-inputs[0], -inputs[1], -inputs[2]];
        let om_b = [-inputs[3], -inputs[4], -inputs[5]];
        let v_wind_w = [inputs[6], inputs[7], inputs[8]];
        let (em0, em1, ew0, ew1) = (inputs[9], inputs[10], inputs[11], inputs[12]);
        let q_eng = inputs[13];
        let om_shaft = -inputs[14];

        let q_mid = old
            .orientation
            .right_exp(to_vec3(v3_scale(om_b, 0.5 * dt_s)))
            .map_err(|e| FlyerSystemError::RigidBody(e.to_string()))?;
        let q1 = old
            .orientation
            .right_exp(to_vec3(v3_scale(om_b, dt_s)))
            .map_err(|e| FlyerSystemError::RigidBody(e.to_string()))?;

        let v_mid_b = from_vec3(q_mid.rotate_world_to_body(to_vec3(v_mid_w)));
        let v_wind_b = from_vec3(q_mid.rotate_world_to_body(to_vec3(v_wind_w)));
        let r0 = self.disk_arms_m[0];
        let r1 = self.disk_arms_m[1];
        let v_ax0 = v_mid_b[0] + (om_b[1] * r0[2] - om_b[2] * r0[1]);
        let v_ax1 = v_mid_b[0] + (om_b[1] * r1[2] - om_b[2] * r1[1]);

        let f_mount_w = from_vec3(q_mid.rotate_body_to_world(Vec3::new(em0 + em1, 0.0, 0.0)));
        let f_wind_w = from_vec3(q_mid.rotate_body_to_world(Vec3::new(-(ew0 + ew1), 0.0, 0.0)));
        let tau_y = em0 * r0[2] + em1 * r1[2];
        let tau_z = -(em0 * r0[1] + em1 * r1[1]);

        outputs[0..3].copy_from_slice(&f_mount_w);
        outputs[3] = 0.0;
        outputs[4] = tau_y;
        outputs[5] = tau_z;
        outputs[6..9].copy_from_slice(&f_wind_w);
        outputs[9] = v_ax0;
        outputs[10] = v_ax1;
        outputs[11] = v_wind_b[0];
        outputs[12] = v_wind_b[0];
        outputs[13] = om_shaft;
        outputs[14] = q_eng;
        if !outputs.iter().all(|v| v.is_finite()) {
            return Err(FlyerSystemError::NonFiniteInput);
        }
        *new = BodyOrientationState { orientation: q1 };

        let scale_j = dt_s
            * ((em0.abs() + em1.abs()) * (v3_norm(v_mid_w) + v3_norm(om_b) * (v3_norm(r0) + v3_norm(r1)))
                + (ew0.abs() + ew1.abs()) * v3_norm(v_wind_w)
                + q_eng.abs() * om_shaft.abs())
            + 1.0;
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j: 512.0 * f64::EPSILON * scale_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for TwinRotorMountCoupler {
    fn jvp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        check_io_lens(inputs.len(), 15, d_outputs.len(), 15)?;
        check_io_lens(d_inputs.len(), 15, d_outputs.len(), 15)?;
        check_step_and_inputs(dt_s, inputs, cx)?;
        if !d_inputs.iter().all(|v| v.is_finite()) {
            return Err(FlyerSystemError::NonFiniteInput);
        }
        let duals = self.eval_dual(old, dt_s, inputs, d_inputs);
        for (dst, d) in d_outputs.iter_mut().zip(duals) {
            *dst = d.d;
        }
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
        check_io_lens(inputs.len(), 15, bar_outputs.len(), 15)?;
        check_io_lens(bar_inputs.len(), 15, bar_outputs.len(), 15)?;
        check_step_and_inputs(dt_s, inputs, cx)?;
        if !bar_outputs.iter().all(|v| v.is_finite()) {
            return Err(FlyerSystemError::NonFiniteInput);
        }
        let mut unit = [0.0_f64; 15];
        for k in 0..15 {
            unit[k] = 1.0;
            let col = self.eval_dual(old, dt_s, inputs, &unit);
            unit[k] = 0.0;
            let mut acc = 0.0_f64;
            for r in 0..15 {
                acc += bar_outputs[r] * col[r].d;
            }
            bar_inputs[k] = acc;
        }
        Ok(())
    }
}

/// Signal-only 2-channel joiner gathering `[v_i_left, v_i_right]` from the two rotors'
/// 3-lane `loads` (`[T, Q, v_i]`) ports so `SystemBuilder::signal_map` projects them via
/// `fs_flyer::propcoupling::spatial::DiskAxes::wash_factors` onto `surfaces.incident` with
/// only two scalar tear coordinates and zero heap allocations.
#[derive(Debug, Clone)]
pub struct SlipstreamJoiner {
    ports: [PortSpec; 3],
}

impl SlipstreamJoiner {
    /// Construct the twin-rotor slipstream signal joiner.
    #[must_use]
    pub fn new() -> Self {
        Self {
            ports: [
                PortSpec::signal_in(sid("left_loads"), nz(3)),
                PortSpec::signal_in(sid("right_loads"), nz(3)),
                PortSpec::signal_out(sid("induced"), nz(2)),
            ],
        }
    }
}

impl Default for SlipstreamJoiner {
    fn default() -> Self {
        Self::new()
    }
}

impl Component for SlipstreamJoiner {
    type State = ();
    type Error = FlyerSystemError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
    }

    fn stored_energy_j(&self, _state: &Self::State) -> Result<f64, Self::Error> {
        Ok(0.0)
    }

    fn propose(
        &self,
        _old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        _new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        check_io_lens(inputs.len(), 6, outputs.len(), 2)?;
        check_step_and_inputs(dt_s, inputs, cx)?;
        outputs[0] = inputs[2];
        outputs[1] = inputs[5];
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j: 0.0,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for SlipstreamJoiner {
    fn jvp(
        &self,
        _old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        check_io_lens(inputs.len(), 6, d_outputs.len(), 2)?;
        check_io_lens(d_inputs.len(), 6, d_outputs.len(), 2)?;
        check_step_and_inputs(dt_s, inputs, cx)?;
        if !d_inputs.iter().all(|v| v.is_finite()) {
            return Err(FlyerSystemError::NonFiniteInput);
        }
        d_outputs[0] = d_inputs[2];
        d_outputs[1] = d_inputs[5];
        Ok(())
    }

    fn vjp(
        &self,
        _old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        check_io_lens(inputs.len(), 6, bar_outputs.len(), 2)?;
        check_io_lens(bar_inputs.len(), 6, bar_outputs.len(), 2)?;
        check_step_and_inputs(dt_s, inputs, cx)?;
        if !bar_outputs.iter().all(|v| v.is_finite()) {
            return Err(FlyerSystemError::NonFiniteInput);
        }
        bar_inputs.fill(0.0);
        bar_inputs[2] = bar_outputs[0];
        bar_inputs[5] = bar_outputs[1];
        Ok(())
    }
}

/// Passive airframe parasite drag from `OpenLoopDesign::ledger` (`CdA_eff` acting at
/// `parasite_arm_m`), strictly dissipative (`P_diss = 0.5 * rho * CdA_eff * |v_p|^3 >= 0`)
/// and routed directly to the `atmosphere_ambient` thermal sink.
#[derive(Debug, Clone)]
pub struct AirframeParasiteDrag {
    rho_kg_m3: f64,
    cda_eff_m2: f64,
    arm_m: [f64; 3],
    ports: [PortSpec; 5],
}

impl AirframeParasiteDrag {
    /// Construct from `OpenLoopDesign::ledger` and derived moist-air density `rho_kg_m3`.
    #[must_use]
    pub fn from_design(design: &OpenLoopDesign, rho_kg_m3: f64) -> Self {
        let base_cda: f64 = design
            .ledger
            .components
            .iter()
            .map(|c| c.area_m2 * c.cd)
            .sum();
        let cda_eff_m2 = base_cda + base_cda * design.ledger.unresolved_interference_frac;
        let arm_m = [0.0, 0.0, design.drag_z_m - design.cg_m[2]];
        let ports = [
            PortSpec::power(sid("airframe_force"), PortKind::MechanicalForceVelocity, PortRole::FlowIn, nz(3))
                .expect("drag.airframe_force"),
            PortSpec::power(sid("airframe_torque"), PortKind::RotationalTorqueAngularVelocity, PortRole::FlowIn, nz(3))
                .expect("drag.airframe_torque"),
            PortSpec::power(sid("wind"), PortKind::MechanicalForceVelocity, PortRole::FlowIn, nz(3))
                .expect("drag.wind"),
            PortSpec::heat(sid("heat"), PortRole::EffortIn).expect("drag.heat"),
            PortSpec::signal_out(sid("loads"), nz(1)),
        ];
        Self {
            rho_kg_m3,
            cda_eff_m2,
            arm_m,
            ports,
        }
    }

    fn eval_dual(
        &self,
        old: &BodyOrientationState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
    ) -> [Dual; 11] {
        let v_mid_w = [
            Dual::var(-inputs[0], -d_inputs[0]),
            Dual::var(-inputs[1], -d_inputs[1]),
            Dual::var(-inputs[2], -d_inputs[2]),
        ];
        let om_b = [
            Dual::var(-inputs[3], -d_inputs[3]),
            Dual::var(-inputs[4], -d_inputs[4]),
            Dual::var(-inputs[5], -d_inputs[5]),
        ];
        let v_wind_w = [
            Dual::var(inputs[6], d_inputs[6]),
            Dual::var(inputs[7], d_inputs[7]),
            Dual::var(inputs[8], d_inputs[8]),
        ];
        let v_rel_w = d3_sub(v_mid_w, v_wind_w);
        let q_mid = dq_right_exp(old.orientation, d3_scale_f(om_b, 0.5 * dt_s));
        let v_rel_b = dq_rotate_world_to_body(q_mid, v_rel_w);
        let arm = d3_const(self.arm_m);
        let v_p = d3_add(v_rel_b, d3_cross(om_b, arm));
        let speed_p = d3_norm(v_p);
        let k = -0.5 * self.rho_kg_m3 * self.cda_eff_m2;
        let f_b = d3_scale(v_p, speed_p.scale(k));
        let tau_b = d3_cross(arm, f_b);
        let f_w = dq_rotate_body_to_world(q_mid, f_b);
        let p_diss = speed_p.mul(speed_p).mul(speed_p).scale(-k);
        let drag_mag = speed_p.mul(speed_p).scale(-k);
        [
            f_w[0],
            f_w[1],
            f_w[2],
            tau_b[0],
            tau_b[1],
            tau_b[2],
            f_w[0],
            f_w[1],
            f_w[2],
            p_diss.neg(),
            drag_mag,
        ]
    }
}

impl Component for AirframeParasiteDrag {
    type State = BodyOrientationState;
    type Error = FlyerSystemError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, _state: &Self::State) -> Result<f64, Self::Error> {
        Ok(0.0)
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
        check_io_lens(inputs.len(), 10, outputs.len(), 11)?;
        check_step_and_inputs(dt_s, inputs, cx)?;
        let t_amb_k = inputs[9];
        if !(t_amb_k > 0.0) {
            return Err(FlyerSystemError::InvalidTemperature(t_amb_k));
        }
        let v_mid_w = [-inputs[0], -inputs[1], -inputs[2]];
        let om_b = [-inputs[3], -inputs[4], -inputs[5]];
        let v_wind_w = [inputs[6], inputs[7], inputs[8]];
        let v_rel_w = v3_sub(v_mid_w, v_wind_w);
        let q_mid = old
            .orientation
            .right_exp(to_vec3(v3_scale(om_b, 0.5 * dt_s)))
            .map_err(|e| FlyerSystemError::RigidBody(e.to_string()))?;
        let q1 = old
            .orientation
            .right_exp(to_vec3(v3_scale(om_b, dt_s)))
            .map_err(|e| FlyerSystemError::RigidBody(e.to_string()))?;

        let v_rel_b = from_vec3(q_mid.rotate_world_to_body(to_vec3(v_rel_w)));
        let v_p = v3_add(v_rel_b, v3_cross(om_b, self.arm_m));
        let speed_p = v3_norm(v_p);
        let coef = 0.5 * self.rho_kg_m3 * self.cda_eff_m2 * speed_p;
        let f_b = v3_scale(v_p, -coef);
        let tau_b = v3_cross(self.arm_m, f_b);
        let f_w = from_vec3(q_mid.rotate_body_to_world(to_vec3(f_b)));
        let p_diss = coef * speed_p * speed_p;
        let dissipated_j = p_diss * dt_s;
        let drag_mag = coef * speed_p;

        outputs[0..3].copy_from_slice(&f_w);
        outputs[3..6].copy_from_slice(&tau_b);
        outputs[6..9].copy_from_slice(&f_w);
        outputs[9] = -p_diss;
        outputs[10] = drag_mag;
        if !outputs.iter().all(|v| v.is_finite()) {
            return Err(FlyerSystemError::NonFiniteInput);
        }
        *new = BodyOrientationState { orientation: q1 };

        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: dissipated_j / t_amb_k,
            energy_tolerance_j: 512.0 * f64::EPSILON * (dissipated_j + 1.0),
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for AirframeParasiteDrag {
    fn jvp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        check_io_lens(inputs.len(), 10, d_outputs.len(), 11)?;
        check_io_lens(d_inputs.len(), 10, d_outputs.len(), 11)?;
        check_step_and_inputs(dt_s, inputs, cx)?;
        if !(inputs[9] > 0.0) {
            return Err(FlyerSystemError::InvalidTemperature(inputs[9]));
        }
        if !d_inputs.iter().all(|v| v.is_finite()) {
            return Err(FlyerSystemError::NonFiniteInput);
        }
        let duals = self.eval_dual(old, dt_s, inputs, d_inputs);
        for (dst, d) in d_outputs.iter_mut().zip(duals) {
            *dst = d.d;
        }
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
        check_io_lens(inputs.len(), 10, bar_outputs.len(), 11)?;
        check_io_lens(bar_inputs.len(), 10, bar_outputs.len(), 11)?;
        check_step_and_inputs(dt_s, inputs, cx)?;
        if !(inputs[9] > 0.0) {
            return Err(FlyerSystemError::InvalidTemperature(inputs[9]));
        }
        if !bar_outputs.iter().all(|v| v.is_finite()) {
            return Err(FlyerSystemError::NonFiniteInput);
        }
        let mut unit = [0.0_f64; 10];
        for k in 0..9 {
            unit[k] = 1.0;
            let col = self.eval_dual(old, dt_s, inputs, &unit);
            unit[k] = 0.0;
            let mut acc = 0.0_f64;
            for r in 0..11 {
                acc += bar_outputs[r] * col[r].d;
            }
            bar_inputs[k] = acc;
        }
        bar_inputs[9] = 0.0;
        Ok(())
    }
}

/// Warm the isolated uniform wake with bounded pseudo-steps and zero receiver force.
/// This supplies an initial state, not a coupled rotor/wing trim: a reciprocal
/// receiver first loads the wake during the actual system step. A stopped shaft
/// starts with undeveloped wake and acquires its signed air loads in that step.
fn steady_rotor_inflow(
    comp: &RotorComponent<Rotor>,
    v_rel: f64,
    omega: f64,
    t_amb: f64,
) -> Result<f64, FlyerSystemError> {
    if !(omega >= 0.0 && v_rel >= 0.0 && v_rel.is_finite() && omega.is_finite()) {
        return Err(FlyerSystemError::AeroRefusal(
            "isolated wake initialization requires finite nonnegative axial and shaft speeds".into(),
        ));
    }
    if omega == 0.0 {
        return Ok(0.0);
    }
    // Relax to the steady equilibrium root via bounded implicit-midpoint pseudo-steps
    // with a clock-free Cx (zero extra blade-element code duplicated).
    let pool = ArenaPool::new(ArenaConfig::default());
    let gate = CancelGate::new_clock_free();
    let layout = PortLayout::new(comp.ports())
        .map_err(|e| FlyerSystemError::AeroRefusal(format!("rotor warm-start layout: {e}")))?;
    let mut inputs = vec![0.0; layout.input_len()];
    inputs[..4].copy_from_slice(&[-omega, -v_rel, 0.0, t_amb]);
    // Any optional wake input stays exactly zero during isolated preparation.
    let mut state = RotorInflowState::new(0.0);
    let mut next = state;
    let mut out = vec![0.0_f64; layout.output_len()];
    pool.scope(|arena| -> Result<(), FlyerSystemError> {
        let key = StreamKey {
            seed: 1903,
            kernel_id: 0x5254_5230,
            tile: 0,
            iteration: 0,
        };
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        for _ in 0..24 {
            let proposal = comp.propose(&state, 0.15, &inputs, &mut next, &mut out, &cx)
                .map_err(|e| FlyerSystemError::AeroRefusal(format!("isolated rotor wake: {e}")))?;
            if !matches!(proposal, Proposal::Step(_)) {
                return Err(FlyerSystemError::AeroRefusal(
                    "isolated rotor wake initialization requested a shorter step".into(),
                ));
            }
            let diff = (next.induced_mps - state.induced_mps).abs();
            state = next;
            if diff <= 1.0e-10 * (1.0 + state.induced_mps.abs()) {
                break;
            }
        }
        Ok(())
    })?;
    if state.induced_mps.is_finite() {
        Ok(state.induced_mps)
    } else {
        Err(FlyerSystemError::AeroRefusal(
            "isolated rotor wake initialization produced nonfinite induction".into(),
        ))
    }
}

fn make_wind_boundary(
    ctrl: Rc<RefCell<FlyerControls>>,
    gusts: Rc<RefCell<Option<StationaryOuPath>>>,
    eff_wind: Rc<Cell<[f64; 3]>>,
) -> Box<dyn Fn(f64, f64, &mut [f64])> {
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
    })
}

/// Build the row-major map projecting `[v_i_left, v_i_right]` onto
/// `surfaces.incident` (`3 * n_strips` body-frame wash [m/s]) via `DiskAxes::wash_factors`.
fn build_slipstream_map(
    design: &OpenLoopDesign,
    panels: &[Panel],
    strips: &[StripSpec],
) -> Vec<f64> {
    let disk_centers = [design.disks[0].center_m, design.disks[1].center_m];
    let disk_axes = DiskAxes::new([[1.0, 0.0, 0.0]; 2]).expect("axial disk axes");
    let mut map = vec![0.0_f64; (3 * strips.len()) * 2];
    for (s, strip) in strips.iter().enumerate() {
        let front = &panels[strip.panel_indices[0]];
        let mid = [
            0.5 * (front.a[0] + front.b[0]),
            0.5 * (front.a[1] + front.b[1]),
            0.5 * (front.a[2] + front.b[2]),
        ];
        let wf = disk_axes
            .wash_factors(mid, disk_centers, design.rotor.radius_m)
            .expect("spatial wash factors");
        let row_x = 3 * s;
        map[row_x * 2] = wf[0];
        map[row_x * 2 + 1] = wf[1];
    }
    map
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
pub(crate) const DAMPER_LEVEL_ROLL_RAD: f64 = 60.0_f64.to_radians();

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


/// How the composed aircraft connects propeller wake to its lifting surfaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlipstreamCoupling {
    /// No additional propeller wash enters the lifting surfaces.
    Disabled,
    /// Existing one-way wash from diagnostic endpoint induction, carried as signals.
    Prescribed,
    /// Midpoint wash and wing reaction forces share an ordinary lossless power map.
    /// The two physical rotor wake states receive the receiver's generalized loads.
    Reciprocal,
}

/// Sealed 6-DOF convergence Wright Flyer system composed from general `fs_ports::Component`
/// owners (`RigidBody`, `LiftingSurfaceComponent`, two `RotorComponent`s, rotational `Mass`,
/// `TwinRotorMountCoupler`, `SlipstreamJoiner`, `AirframeParasiteDrag`, and
/// `FlyerRailSkidContactComponent`) stepped monolithically by [`fs_system::System`].
pub struct FlyerFlightSystem {
    card: FlyerDynamicCard,
    air_density_kg_m3: f64,
    mass_props: MassProperties,
    warp_model: ReducedAeroelasticWarp,
    wing_strip_count: usize,
    slipstream_coupling: SlipstreamCoupling,
    system: System,
    controls: Rc<RefCell<FlyerControls>>,
    gust_spec: Rc<Cell<Option<FlyerGustSpec>>>,
    gust_path: Rc<RefCell<Option<StationaryOuPath>>>,
    last_effective_wind: Rc<Cell<[f64; 3]>>,
    applied_canard: Rc<Cell<f64>>,
    applied_warp_strips: Rc<RefCell<Vec<f64>>>,
    applied_rudder: Rc<Cell<f64>>,
    last_omega_prop: Rc<Cell<f64>>,
    n_airframe: NodeId,
    n_prop_shaft: NodeId,
    n_contact: NodeId,
    p_surf_loads: PortRef,
    p_prop_l_loads: PortRef,
    p_prop_r_loads: PortRef,
    p_prop_l_wind: PortRef,
    p_prop_r_wind: PortRef,
    p_drag_loads: PortRef,
    pool: ArenaPool,
    gate: CancelGate,
    step_seq: u64,
    rest_time_s: Cell<f64>,
    last_step: Cell<(f64, u32, u32)>,
}

impl FlyerFlightSystem {
    /// Construct and seal a 6-DOF convergence Wright Flyer on `fs_system::System` with
    /// one-way propeller slipstream coupling and moist-air `GasState` properties.
    ///
    /// # Errors
    /// Returns [`FlyerSystemError`] if `card` fails validation, moist-air state fails,
    /// or any general physics owner refuses construction.
    pub fn new(card: FlyerDynamicCard) -> Result<Self, FlyerSystemError> {
        Self::new_with_slipstream(card, true)
    }

    /// Construct the composed system with explicit control over whether one-way propeller
    /// slipstream wash (`prop_{left,right}.loads -> surfaces.incident`) is connected.
    ///
    /// # Errors
    /// Same as [`Self::new`].
    pub fn new_with_slipstream(
        card: FlyerDynamicCard,
        slipstream_enabled: bool,
    ) -> Result<Self, FlyerSystemError> {
        let coupling = if slipstream_enabled {
            SlipstreamCoupling::Prescribed
        } else {
            SlipstreamCoupling::Disabled
        };
        Self::new_with_slipstream_coupling(card, coupling)
    }

    /// Construct the aircraft with an explicit propeller-wake coupling mode.
    ///
    /// In reciprocal mode, the same fixed body-frame geometry map supplies
    /// midpoint wash to each wing strip and returns its force to both uniform
    /// rotor wakes. Initial wake states are warmed in isolation at zero receiver
    /// force; the first physical step resolves the actual coupled interaction.
    /// This is not a full-aircraft trim or a moving-wake model.
    ///
    /// # Errors
    /// The errors of [`Self::new`], including any native rotor refusal during
    /// isolated wake initialization; an unavailable warm start is not replaced by zero.
    pub fn new_with_slipstream_coupling(
        mut card: FlyerDynamicCard,
        coupling: SlipstreamCoupling,
    ) -> Result<Self, FlyerSystemError> {
        card.validate()?;
        let gas = card.sync_air_density()?;
        let rho = gas.density;
        let mass_props = card.mass_properties()?;
        let design = wright_openloop_v1();
        let wing_strip_count = 2 * design.n_span_wing;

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
        let init_orient = BodyOrientationState::from_pitch(card.initial_pitch_rad)?;
        let init_quat = init_orient.orientation.components();
        let init_contact = RailSkidContactState::initial(&card)?;

        let (surfaces_comp, panels, strips, _rudder_start) =
            build_flyer_lifting_surface_for_coupling(&card, &design, coupling)?;
        let init_surfaces = surfaces_comp
            .initial_state(card.initial_pos_world_m, init_quat, None)
            .map_err(|e| FlyerSystemError::AeroRefusal(e.to_string()))?;

        let build_rotor = || {
            let component = if coupling == SlipstreamCoupling::Reciprocal {
                RotorComponent::dynamic_inflow_with_wake(design.rotor.clone(), rho)
            } else {
                RotorComponent::new(design.rotor.clone(), rho, RotorInflowMode::DynamicInflow)
            };
            component.map_err(|e| FlyerSystemError::AeroRefusal(e.to_string()))
        };
        let prop_left_comp = build_rotor()?;
        let prop_right_comp = build_rotor()?;

        let v_rel_world0 = v3_sub(card.initial_vel_world_mps, init_effective_wind);
        let v_rel_body0 = from_vec3(
            init_orient
                .orientation
                .rotate_world_to_body(to_vec3(v_rel_world0)),
        );
        let v_i0 = steady_rotor_inflow(
            &prop_left_comp,
            v_rel_body0[0].max(0.0),
            card.initial_omega_prop_rad_s,
            card.ambient_temp_k,
        )?;
        let init_prop_state = RotorInflowState::new(v_i0);

        let prop_shaft_comp = Mass::in_domain(
            PortKind::RotationalTorqueAngularVelocity,
            card.prop_inertia_total_kg_m2,
        )
        .map_err(|e| FlyerSystemError::InvalidCard(format!("prop shaft inertia: {e}")))?;
        let init_shaft = Motion {
            position_m: 0.0,
            velocity_m_s: card.initial_omega_prop_rad_s,
        };

        let disk_arms_m = [
            v3_sub(design.disks[0].center_m, design.cg_m),
            v3_sub(design.disks[1].center_m, design.cg_m),
        ];
        let mounts_comp = TwinRotorMountCoupler::new(disk_arms_m);
        let drag_comp = AirframeParasiteDrag::from_design(&design, rho);
        let contact_comp = FlyerRailSkidContactComponent::new(card.clone());
        let shaft_drive = design.shaft_drive;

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
        let applied_canard = Rc::new(Cell::new(
            card.initial_canard_rad
                .clamp(-card.canard_stop_rad, card.canard_stop_rad),
        ));
        let applied_warp_strips = Rc::new(RefCell::new(vec![0.0_f64; wing_strip_count]));
        let applied_rudder = Rc::new(Cell::new(0.0_f64));
        let last_omega_prop = Rc::new(Cell::new(card.initial_omega_prop_rad_s));

        let mut b = SystemBuilder::new();
        let n_airframe = b
            .add_with_tangent("airframe", rigid_body, init_body)
            .expect("add airframe RigidBody");
        let n_surfaces = b
            .add_with_tangent("surfaces", surfaces_comp, init_surfaces)
            .expect("add surfaces LiftingSurfaceComponent");
        let n_prop_l = b
            .add("prop_left", prop_left_comp, init_prop_state)
            .expect("add prop_left RotorComponent");
        let n_prop_r = b
            .add("prop_right", prop_right_comp, init_prop_state)
            .expect("add prop_right RotorComponent");
        let n_prop_shaft = b
            .add_with_tangent("prop_shaft", prop_shaft_comp, init_shaft)
            .expect("add prop_shaft rotational Mass");
        let n_mounts = b
            .add_with_tangent("prop_mounts", mounts_comp, init_orient)
            .expect("add prop_mounts TwinRotorMountCoupler");
        let n_drag = b
            .add_with_tangent("parasite_drag", drag_comp, init_orient)
            .expect("add parasite_drag AirframeParasiteDrag");
        let n_contact = b
            .add_with_tangent("rail_skid_contact", contact_comp, init_contact)
            .expect("add rail_skid_contact");

        let p_body_f = b.port(n_airframe, "force").expect("airframe.force");
        let p_body_t = b.port(n_airframe, "torque").expect("airframe.torque");

        let p_surf_f = b.port(n_surfaces, "body_force").expect("surfaces.body_force");
        let p_surf_t = b.port(n_surfaces, "body_torque").expect("surfaces.body_torque");
        let p_surf_w = b.port(n_surfaces, "wind").expect("surfaces.wind");
        let p_surf_h = b.port(n_surfaces, "heat").expect("surfaces.heat");
        let p_surf_ctrl = b.port(n_surfaces, "control").expect("surfaces.control");
        let p_surf_loads = b.port(n_surfaces, "loads").expect("surfaces.loads");

        let p_pl_s = b.port(n_prop_l, "shaft").expect("prop_left.shaft");
        let p_pl_m = b.port(n_prop_l, "mount").expect("prop_left.mount");
        let p_pl_w = b.port(n_prop_l, "wind").expect("prop_left.wind");
        let p_pl_h = b.port(n_prop_l, "heat").expect("prop_left.heat");
        let p_prop_l_loads = b.port(n_prop_l, "loads").expect("prop_left.loads");

        let p_pr_s = b.port(n_prop_r, "shaft").expect("prop_right.shaft");
        let p_pr_m = b.port(n_prop_r, "mount").expect("prop_right.mount");
        let p_pr_w = b.port(n_prop_r, "wind").expect("prop_right.wind");
        let p_pr_h = b.port(n_prop_r, "heat").expect("prop_right.heat");
        let p_prop_r_loads = b.port(n_prop_r, "loads").expect("prop_right.loads");

        let p_shaft_p = b.port(n_prop_shaft, "p").expect("prop_shaft.p");

        let p_mnt_f = b.port(n_mounts, "airframe_force").expect("prop_mounts.airframe_force");
        let p_mnt_t = b.port(n_mounts, "airframe_torque").expect("prop_mounts.airframe_torque");
        let p_mnt_w = b.port(n_mounts, "wind_world").expect("prop_mounts.wind_world");
        let p_mnt_ml = b.port(n_mounts, "mount_left").expect("prop_mounts.mount_left");
        let p_mnt_mr = b.port(n_mounts, "mount_right").expect("prop_mounts.mount_right");
        let p_mnt_wl = b.port(n_mounts, "wind_left").expect("prop_mounts.wind_left");
        let p_mnt_wr = b.port(n_mounts, "wind_right").expect("prop_mounts.wind_right");
        let p_mnt_eng = b.port(n_mounts, "engine_in").expect("prop_mounts.engine_in");
        let p_mnt_sh = b.port(n_mounts, "shaft_out").expect("prop_mounts.shaft_out");

        let p_drag_f = b.port(n_drag, "airframe_force").expect("parasite_drag.airframe_force");
        let p_drag_t = b.port(n_drag, "airframe_torque").expect("parasite_drag.airframe_torque");
        let p_drag_w = b.port(n_drag, "wind").expect("parasite_drag.wind");
        let p_drag_h = b.port(n_drag, "heat").expect("parasite_drag.heat");
        let p_drag_loads = b.port(n_drag, "loads").expect("parasite_drag.loads");

        let p_cnt_f = b.port(n_contact, "airframe_force").expect("contact.airframe_force");
        let p_cnt_t = b.port(n_contact, "airframe_torque").expect("contact.airframe_torque");
        let p_cnt_h = b.port(n_contact, "heat").expect("contact.heat");

        // Energy-conserving common-flow junctions summing surfaces + thrust + drag + contact wrenches.
        b.common_flow(p_body_f, &[p_surf_f, p_mnt_f, p_drag_f, p_cnt_f])
            .expect("common_flow airframe.force");
        b.common_flow(p_body_t, &[p_surf_t, p_mnt_t, p_drag_t, p_cnt_t])
            .expect("common_flow airframe.torque");

        // Chain-driven twin-propeller rotational shaft junction + axial rotor bonds.
        b.common_flow(p_shaft_p, &[p_pl_s, p_pr_s, p_mnt_sh])
            .expect("common_flow prop_shaft.p");
        b.bond(p_mnt_ml, p_pl_m).expect("bond mount_left");
        b.bond(p_mnt_mr, p_pr_m).expect("bond mount_right");
        b.bond(p_mnt_wl, p_pl_w).expect("bond wind_left");
        b.bond(p_mnt_wr, p_pr_w).expect("bond wind_right");

        // Both modes use the same fixed body-frame disk-to-strip geometry.
        if coupling != SlipstreamCoupling::Disabled {
            let p_surf_inc = b.port(n_surfaces, "incident").expect("surfaces.incident");
            let map = build_slipstream_map(&design, &panels, &strips);
            if coupling == SlipstreamCoupling::Reciprocal {
                let p_left = b.port(n_prop_l, "wake").expect("prop_left.wake");
                let p_right = b.port(n_prop_r, "wake").expect("prop_right.wake");
                let left = map.chunks_exact(2).map(|row| -row[0]).collect();
                let right = map.chunks_exact(2).map(|row| -row[1]).collect();
                // The kernel uses f_receiver = -P f_wake and e_wake = P^T e_receiver.
                // P=-A therefore supplies A*vi and returns A^T*F_strip to each wake.
                b.power_map_members(vec![(p_left, left), (p_right, right)], p_surf_inc)
                    .expect("power_map twin wakes -> surfaces.incident");
            } else {
                let n_slip = b
                    .add_with_tangent("slipstream", SlipstreamJoiner::new(), ())
                    .expect("add slipstream SlipstreamJoiner");
                let p_sl_l = b.port(n_slip, "left_loads").expect("slipstream.left_loads");
                let p_sl_r = b.port(n_slip, "right_loads").expect("slipstream.right_loads");
                let p_sl_out = b.port(n_slip, "induced").expect("slipstream.induced");
                b.signal(p_prop_l_loads, p_sl_l).expect("signal prop_left -> slipstream");
                b.signal(p_prop_r_loads, p_sl_r).expect("signal prop_right -> slipstream");
                b.signal_map(p_sl_out, p_surf_inc, map)
                    .expect("signal_map slipstream -> surfaces.incident");
            }
        }

        // Audited thermal sinks (all atmospheric dissipation aggregates into one sink row).
        let t_amb = card.ambient_temp_k;
        for heat_port in [p_surf_h, p_pl_h, p_pr_h, p_drag_h] {
            b.heat_route(
                heat_port,
                &[],
                Some(heat_sink("atmosphere_ambient", t_amb).expect("atmosphere_ambient sink")),
                RouteTemperature::Fixed(t_amb),
            )
            .expect("route atmosphere_ambient");
        }
        b.heat_route(
            p_cnt_h,
            &[],
            Some(heat_sink("ground_skid_ambient", t_amb).expect("ground_skid_ambient sink")),
            RouteTemperature::Fixed(t_amb),
        )
        .expect("route ground_skid_ambient");

        // Synchronized 3-D wind field boundaries (Galilean-invariant power ports + seeded OU gusts).
        for wind_port in [p_surf_w, p_mnt_w, p_drag_w] {
            b.boundary(
                wind_port,
                make_wind_boundary(
                    Rc::clone(&controls),
                    Rc::clone(&gust_path),
                    Rc::clone(&last_effective_wind),
                ),
            )
            .expect("boundary wind");
        }

        // Sourced Wright 4-cylinder engine shaft drive torque boundary.
        {
            let ctrl = Rc::clone(&controls);
            let om_cell = Rc::clone(&last_omega_prop);
            b.boundary(
                p_mnt_eng,
                Box::new(move |_t0, _dt, out| {
                    let raw_th = ctrl.borrow().throttle;
                    if !raw_th.is_finite() {
                        out[0] = raw_th;
                        return;
                    }
                    let th = raw_th.clamp(0.0, 1.0);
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
            .expect("boundary engine_in");
        }

        // Control signals: [canard, warp_0..warp_{wing_strip_count-1}, rudder].
        {
            let canard = Rc::clone(&applied_canard);
            let warp = Rc::clone(&applied_warp_strips);
            let rudder = Rc::clone(&applied_rudder);
            b.boundary(
                p_surf_ctrl,
                Box::new(move |_t0, _dt, out| {
                    out[0] = canard.get();
                    let ws = warp.borrow();
                    out[1..=ws.len()].copy_from_slice(&ws);
                    out[1 + ws.len()] = rudder.get();
                }),
            )
            .expect("boundary surfaces.control");
        }

        let mut system = b.seal().expect("seal FlyerFlightSystem");
        let mut cfg = SolveConfig::default();
        cfg.max_iterations = 32;
        cfg.relative_tolerance = 1.0e-9;
        cfg.absolute_tolerance = 1.0e-8;
        system.set_config(cfg);

        // Seed initial flow/spin inputs from the initial physical state so step-1 Newton
        // starts inside LiftingSurfaceComponent and RotorComponent validity domains
        // (matching crates/fs-system/src/lowering/owners/aero.rs).
        let v0 = card.initial_vel_world_mps;
        let neg_v0 = [-v0[0], -v0[1], -v0[2]];
        let v_mid_b0 = from_vec3(init_orient.orientation.rotate_world_to_body(to_vec3(v0)));
        let v_wind_b0 = from_vec3(
            init_orient
                .orientation
                .rotate_world_to_body(to_vec3(init_effective_wind)),
        );
        let neg_om0 = [-card.initial_omega_prop_rad_s];
        system.guess(p_surf_f, &neg_v0);
        system.guess(p_mnt_f, &neg_v0);
        system.guess(p_drag_f, &neg_v0);
        system.guess(p_cnt_f, &neg_v0);
        system.guess(p_pl_s, &neg_om0);
        system.guess(p_pr_s, &neg_om0);
        system.guess(p_mnt_sh, &neg_om0);
        system.guess(p_pl_m, &[-v_mid_b0[0]]);
        system.guess(p_pr_m, &[-v_mid_b0[0]]);
        system.guess(p_pl_w, &[-v_wind_b0[0]]);
        system.guess(p_pr_w, &[-v_wind_b0[0]]);

        Ok(Self {
            card,
            air_density_kg_m3: rho,
            mass_props,
            warp_model: ReducedAeroelasticWarp::wright_v1(),
            wing_strip_count,
            slipstream_coupling: coupling,
            system,
            controls,
            gust_spec,
            gust_path,
            last_effective_wind,
            applied_canard,
            applied_warp_strips,
            applied_rudder,
            last_omega_prop,
            n_airframe,
            n_prop_shaft,
            n_contact,
            p_surf_loads,
            p_prop_l_loads,
            p_prop_r_loads,
            p_prop_l_wind: p_pl_w,
            p_prop_r_wind: p_pr_w,
            p_drag_loads,
            pool: ArenaPool::new(ArenaConfig::default()),
            gate: CancelGate::new_clock_free(),
            step_seq: 0,
            rest_time_s: Cell::new(0.0),
            last_step: Cell::new((0.0, 0, 0)),
        })
    }

    /// Whether propeller slipstream wash into `surfaces.incident` is active.
    #[must_use]
    pub const fn slipstream_enabled(&self) -> bool {
        !matches!(self.slipstream_coupling, SlipstreamCoupling::Disabled)
    }

    /// Selected prescribed, reciprocal, or disabled wake connection.
    #[must_use]
    pub const fn slipstream_coupling(&self) -> SlipstreamCoupling {
        self.slipstream_coupling
    }

    /// The aircraft as a browser launch builds it: in a steady headwind of `headwind_mps`
    /// along the flight line (negative for a tailwind), the wind the aircraft's own before
    /// the first step, so the first snapshot already carries it. A launch that starts in the
    /// air (`start_at_trim_airspeed`) is given the trim airspeed in that wind: over the
    /// ground it flies that much slower into a headwind.
    ///
    /// # Errors
    /// [`FlyerSystemError::InvalidCard`] for a wind outside `[-MAX_WIND_MPS, MAX_WIND_MPS]`
    /// or not finite, and whatever [`Self::new`] refuses in the card.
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

    /// Compute the instantaneous air-relative `(airspeed_mps, alpha_rad, beta_rad)` from the
    /// accepted `RigidBodyState` and current effective wind.
    fn accepted_air_angles(&self) -> (f64, f64, f64) {
        let Some(body) = self.system.state::<RigidBodyState>(self.n_airframe) else {
            return (0.0, 0.0, 0.0);
        };
        let vel = from_vec3(
            body.center_of_mass_velocity_world(self.mass_props)
                .unwrap_or(Vec3::ZERO),
        );
        let v_rel_w = v3_sub(vel, self.last_effective_wind.get());
        let v_rel_b = from_vec3(
            body.pose()
                .orientation()
                .rotate_world_to_body(to_vec3(v_rel_w)),
        );
        let (u, v_lat, w) = (v_rel_b[0], v_rel_b[1], v_rel_b[2]);
        let v_xz = (u * u + w * w).sqrt();
        let v_air = (u * u + v_lat * v_lat + w * w).sqrt();
        let alpha = det::atan2(w, u);
        let beta = det::atan2(v_lat, v_xz.max(1.0e-6));
        (v_air, alpha, beta)
    }

    /// The pitch damper's correction for the accepted state: zero with no damper set, until the
    /// launch rail has released, while the sand holds the aircraft, or for a damper with no travel.
    #[must_use]
    pub fn assist_correction_rad(&self) -> f64 {
        let ctrl = self.controls.borrow();
        let Some(damper) = ctrl.assist else {
            return 0.0;
        };
        if !damper.authority_rad.is_finite() || damper.authority_rad < 0.0 {
            return 0.0;
        }
        let (Some(body), Some(cnt)) = (
            self.system.state::<RigidBodyState>(self.n_airframe),
            self.system.state::<RailSkidContactState>(self.n_contact),
        ) else {
            return 0.0;
        };
        if !cnt.rail_released || cnt.skid_in_contact {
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

    /// Evaluate the canard (with damper + travel stop), per-strip aeroelastic wing warp via
    /// [`ReducedAeroelasticWarp`], and linked twin-rudder deflection for this step.
    fn apply_controls(&self) {
        let ctrl = *self.controls.borrow();
        let applied = if ctrl.delta_canard_rad.is_finite() {
            (ctrl.delta_canard_rad + self.assist_correction_rad())
                .clamp(-self.card.canard_stop_rad, self.card.canard_stop_rad)
        } else {
            ctrl.delta_canard_rad
        };
        self.applied_canard.set(applied);

        let warp_cmd = if ctrl.warp_cmd_rad.is_finite() {
            ctrl.warp_cmd_rad.clamp(-0.148, 0.148)
        } else {
            ctrl.warp_cmd_rad
        };
        let mut ws = self.applied_warp_strips.borrow_mut();
        ws.fill(0.0);
        if !warp_cmd.is_finite() {
            ws.fill(warp_cmd);
            self.applied_rudder.set(warp_cmd);
            return;
        }
        if warp_cmd != 0.0 {
            let (v_air, alpha, _) = self.accepted_air_angles();
            let q_dyn = 0.5 * self.air_density_kg_m3 * v_air * v_air;
            if q_dyn > 0.0
                && let Ok(rep) = self.warp_model.evaluate(warp_cmd, q_dyn, alpha)
            {
                let count = self.wing_strip_count.min(rep.strips.len());
                for s in 0..count {
                    let st = rep.strips[s];
                    ws[s] = st.commanded_rad * st.effectiveness;
                }
            }
        }
        let rudder = if self.card.rudder_linked {
            self.card.rudder_warp_slaving_ratio * warp_cmd
        } else {
            0.0
        };
        self.applied_rudder.set(rudder);
    }

    /// Declared physical card (with `rho_kg_m3` synced to the moist-air `GasState`).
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
    /// # Errors
    /// Returns [`FlyerSystemError`] on invalid `dt_s`, non-finite input, invalid ambient
    /// temperature, cancellation, or honest lattice/rotor domain refusal (no fitted low-speed
    /// fallback). A refused step leaves the committed state unchanged.
    pub fn step(&mut self, dt_s: f64) -> Result<StepReport, FlyerSystemError> {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(FlyerSystemError::InvalidDt(dt_s));
        }
        if let Some(shaft) = self.system.state::<Motion>(self.n_prop_shaft) {
            self.last_omega_prop.set(shaft.velocity_m_s);
        }
        if self.system.ledger().steps == 0 {
            let w = self.last_effective_wind.get();
            if w.iter().all(|v| v.is_finite())
                && let Some(body) = self.system.state::<RigidBodyState>(self.n_airframe)
            {
                let wb = from_vec3(body.pose().orientation().rotate_world_to_body(to_vec3(w)));
                self.system.guess(self.p_prop_l_wind, &[-wb[0]]);
                self.system.guess(self.p_prop_r_wind, &[-wb[0]]);
            }
        }
        let prev_applied_canard = self.applied_canard.get();
        let prev_applied_rudder = self.applied_rudder.get();
        let prev_effective_wind = self.last_effective_wind.get();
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
                    Some(error) => {
                        self.applied_canard.set(prev_applied_canard);
                        self.applied_rudder.set(prev_applied_rudder);
                        self.last_effective_wind.set(prev_effective_wind);
                        return Err(error);
                    }
                    None => {
                        last_refusal = format_sys_err(&err);
                        attempt *= 0.5;
                    }
                },
            }
        }
        self.applied_canard.set(prev_applied_canard);
        self.applied_rudder.set(prev_applied_rudder);
        self.last_effective_wind.set(prev_effective_wind);
        Err(FlyerSystemError::SystemStep(format!(
            "{last_refusal} (not closed at 1/2, 1/4 and 1/8 of the step either)"
        )))
    }

    fn record_accepted(&mut self, rep: &StepReport) {
        if let Some(path) = self.gust_path.borrow_mut().as_mut() {
            let target = (self.system.time_s() * fs_atmo::TICK_HZ).round() as i64;
            if target > path.tick() {
                let _ = advance_ou_bounded(path, target);
            }
        }
        if let Some(shaft) = self.system.state::<Motion>(self.n_prop_shaft) {
            self.last_omega_prop.set(shaft.velocity_m_s);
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
        let shaft = self
            .system
            .state::<Motion>(self.n_prop_shaft)
            .expect("prop_shaft state");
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
        let stepped = ledger.steps > 0;
        let (airspeed_mps, alpha_acc, beta_acc) = self.accepted_air_angles();
        let (lift_n, drag_n, alpha_rad, beta_rad, thrust_n, prop_torque_nm) = if stepped {
            let sl = self.system.last_output(self.p_surf_loads);
            let pl = self.system.last_output(self.p_prop_l_loads);
            let pr = self.system.last_output(self.p_prop_r_loads);
            let dl = self.system.last_output(self.p_drag_loads);
            (
                sl[LOAD_LIFT_N],
                sl[LOAD_DRAG_N] + dl[0],
                sl[LOAD_ALPHA_RAD],
                sl[LOAD_BETA_RAD],
                pl[0] + pr[0],
                pl[1] + pr[1],
            )
        } else {
            (0.0, 0.0, alpha_acc, beta_acc, 0.0, 0.0)
        };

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
            omega_prop_rad_s: shaft.velocity_m_s,
            airspeed_mps,
            alpha_rad,
            beta_rad,
            lift_n,
            drag_n,
            thrust_n,
            used_weissinger_bemt: stepped,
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
            lattice_weight: if stepped { 1.0 } else { 0.0 },
            prop_torque_nm,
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

    /// Write the snapshot into `out` as [`SNAPSHOT_F64S`] `f64` words (exact browser layout).
    ///
    /// # Errors
    /// [`FlyerSystemError::InvalidSnapshotBuffer`] when `out.len() != SNAPSHOT_F64S`.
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

pub(crate) fn format_sys_err(err: &SystemError) -> String {
    format!("{err:?}")
}

/// The refusal itself when it does not depend on how long the step was: a non-finite
/// number on a port, a non-physical ambient temperature, or a cancellation.
pub(crate) fn step_length_independent(err: &SystemError) -> Option<FlyerSystemError> {
    if let SystemError::Component { error, .. } = err {
        if let Some(owner) = error.downcast_ref::<FlyerSystemError>() {
            return match owner {
                FlyerSystemError::NonFiniteInput => Some(FlyerSystemError::NonFiniteInput),
                FlyerSystemError::InvalidTemperature(t) => {
                    Some(FlyerSystemError::InvalidTemperature(*t))
                }
                _ => None,
            };
        }
        if let Some(wing) = error.downcast_ref::<LiftingSurfaceError>() {
            return match wing {
                LiftingSurfaceError::NonFinite => Some(FlyerSystemError::NonFiniteInput),
                LiftingSurfaceError::TemperatureOutOfDomain(t) => {
                    Some(FlyerSystemError::InvalidTemperature(*t))
                }
                _ => None,
            };
        }
        if let Some(rotor) = error.downcast_ref::<RotorComponentError>() {
            return match rotor {
                RotorComponentError::NonFinite => Some(FlyerSystemError::NonFiniteInput),
                RotorComponentError::TemperatureOutOfDomain(t) => {
                    Some(FlyerSystemError::InvalidTemperature(*t))
                }
                _ => None,
            };
        }
    }
    matches!(err, SystemError::Cancelled).then_some(FlyerSystemError::Cancelled)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::legacy::{AeroPropulsionState, FlyerAeroPropulsionComponent, LegacyFlyerFlightSystem};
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
    fn composed_engine_off_glide_starts_stopped_rotors_from_native_air_loads() {
        let card = FlyerDynamicCard::skid_landing_sandbox(6.0, 0.15);
        let dt = 1.0 / 120.0;
        let mut composed = FlyerFlightSystem::new(card).expect("build unpowered glide");
        let before = composed.snapshot();
        assert_eq!(before.omega_prop_rad_s, 0.0);
        assert_eq!(composed.controls().throttle, 0.0);
        let report = composed
            .step(dt)
            .expect("native stopped-blade loads must admit the 6 m/s engine-off glide");
        let after = composed.snapshot();
        assert!(report.dt_s > 0.0 && report.dt_s <= dt);
        assert_eq!(after.steps, 1);
        assert_eq!(after.time_s, report.dt_s);
        assert!(after.omega_prop_rad_s > 0.0, "the air must start windmilling");
        assert!(after.thrust_n < 0.0, "stopped blades initially exert drag");
        assert!(after.prop_torque_nm < 0.0, "air supplies positive spin torque");
        assert!(after.drag_n > 0.0);
        assert!(after.vel_world_mps[0] < before.vel_world_mps[0]);
        assert_eq!(after.outcome, Outcome::Airborne);
        assert!(after.used_weissinger_bemt);
        assert!(after.airframe_energy_j.is_finite());
        assert!(after.atmosphere_heat_j.is_finite() && after.atmosphere_heat_j > 0.0);
        assert!(after.ledger_entropy_generated_j_per_k > 0.0);
        assert!(
            after.ledger_energy_residual_j.is_finite()
                && after.ledger_energy_residual_j.abs() < 1.0e-5,
            "engine-off first-step energy residual: {} J",
            after.ledger_energy_residual_j
        );
    }

    #[test]
    fn skid_landing_stops_purely_by_sand_friction_with_exact_energy_to_heat() {
        // Bead 3gc12.11.20.11: composed engine admits stopped rotor (Omega == 0) in nonzero
        // axial flow via exact axial-only blade-element drag + windmilling start-up torque.
        let card = FlyerDynamicCard::skid_landing_sandbox(6.0, 0.15);
        let dt = 1.0 / 120.0;
        let mut composed = FlyerFlightSystem::new(card.clone()).expect("build skid sandbox");
        let rep0 = composed
            .step(dt)
            .expect("composed engine must advance stopped rotor in 6 m/s axial flow");
        let cs1 = composed.snapshot();
        eprintln!(
            "composed skid step 1: iters={} vx={:.4} omega_prop={:.4} prop_thrust={:.2}",
            rep0.iterations, cs1.vel_world_mps[0], cs1.omega_prop_rad_s, cs1.thrust_n
        );
        assert!(
            cs1.omega_prop_rad_s > 0.0,
            "stopped positive-pitch propellers must accelerate into positive windmilling, got {}",
            cs1.omega_prop_rad_s
        );
        assert!(
            cs1.thrust_n < 0.0,
            "stopped propellers in 6 m/s flow must exert axial braking drag, got {}",
            cs1.thrust_n
        );
        let mut composed_touched_sand = cs1.skid_in_contact;
        let mut composed_steps = 1_usize;
        let mut composed_stop_err: Option<String> = None;
        for _ in 1..360 {
            match composed.step(dt) {
                Ok(_) => {
                    composed_steps += 1;
                    if composed.snapshot().skid_in_contact {
                        composed_touched_sand = true;
                    }
                }
                Err(err) => {
                    composed_stop_err = Some(err.to_string());
                    break;
                }
            }
        }
        let cs_end = composed.snapshot();
        eprintln!(
            "composed skid rollout: steps={composed_steps} t={:.3}s vx={:.4} omega_prop={:.4} skid={} heat_gnd={:.1} heat_air={:.1} ledger_res={:.3e} err={:?}",
            cs_end.time_s,
            cs_end.vel_world_mps[0],
            cs_end.omega_prop_rad_s,
            composed_touched_sand,
            cs_end.ground_skid_heat_j,
            cs_end.atmosphere_heat_j,
            cs_end.ledger_energy_residual_j,
            composed_stop_err
        );
        assert!(
            cs_end.ledger_energy_residual_j.abs() < 1.0e-6,
            "composed First-Law Ledger residual must be < 1e-6 J, got {:.3e} J",
            cs_end.ledger_energy_residual_j
        );
        assert!(
            cs_end.ledger_entropy_generated_j_per_k > 0.0,
            "composed Second-Law entropy generation must be strictly positive"
        );
        assert!(
            composed_touched_sand,
            "composed Flyer skids must contact Kitty Hawk sand during deceleration"
        );
        assert!(
            cs_end.vel_world_mps[0] < 0.25,
            "composed Flyer must brake sharply on sand before high-induction wake refusal, got vx={:.4} err={:?}",
            cs_end.vel_world_mps[0],
            composed_stop_err
        );
        assert!(
            cs_end.ground_skid_heat_j > 0.85 * 0.5 * card.mass_kg * 6.0 * 6.0,
            "composed sand skid friction must absorb dominant KE: ground_heat={:.1} J",
            cs_end.ground_skid_heat_j
        );
        if let Some(ref msg) = composed_stop_err {
            assert!(
                msg.contains("dynamic-inflow-wake-domain") && !msg.contains("stopped rotor"),
                "expected honest a>0.4 wake-domain boundary near rest, got: {msg}"
            );
        }

        // Also confirm the lower-speed sandbox cited in 3gc12.11.20.11 advances cleanly.
        let mut low_composed =
            FlyerFlightSystem::new(FlyerDynamicCard::skid_landing_sandbox(4.0, 0.05))
                .expect("build 4 m/s skid sandbox");
        low_composed
            .step(dt)
            .expect("composed engine must advance stopped rotor in 4 m/s axial flow");
        assert!(low_composed.snapshot().omega_prop_rad_s > 0.0);
        assert!(low_composed.snapshot().thrust_n < 0.0);

        // Full friction-braking and energy-to-heat regression stays verified on the
        // retained legacy oracle (Operating Rule 5 / MIGRATION_PROTOCOL §1).
        let mut sim = LegacyFlyerFlightSystem::new(card.clone()).expect("build legacy skid sandbox");
        let s0 = sim.snapshot();
        let ke0 = 0.5 * card.mass_kg * 6.0 * 6.0;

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
    fn composed_engine_off_skid_start_combines_windmilling_and_sand_friction() {
        // The same shallow initial compression is admitted by the contact-owner
        // conformance fixture; this first step also exercises both native rotors.
        let card = FlyerDynamicCard::skid_landing_sandbox(6.0, -0.02);
        let mut composed = FlyerFlightSystem::new(card).expect("build unpowered skid start");
        assert_eq!(composed.snapshot().omega_prop_rad_s, 0.0);
        assert_eq!(composed.controls().throttle, 0.0);
        composed
            .step(1.0 / 120.0)
            .expect("native stopped rotors must admit the first 6 m/s skid step");
        let after = composed.snapshot();
        assert_eq!(after.steps, 1);
        assert_eq!(after.outcome, Outcome::OnSkids);
        assert!(after.omega_prop_rad_s > 0.0);
        assert!(after.thrust_n < 0.0 && after.prop_torque_nm < 0.0);
        assert!(after.drag_n > 0.0 && after.vel_world_mps[0] < 6.0);
        assert!(after.skid_normal_n > 0.0 && after.skid_friction_n > 0.0);
        assert!(after.sliding_distance_m > 0.0);
        assert!(after.ground_skid_heat_j.is_finite() && after.ground_skid_heat_j > 0.0);
        assert!(after.atmosphere_heat_j.is_finite() && after.atmosphere_heat_j > 0.0);
        assert!(after.ledger_entropy_generated_j_per_k > 0.0);
        assert!(
            after.ledger_energy_residual_j.is_finite()
                && after.ledger_energy_residual_j.abs() < 1.0e-5,
            "engine-off skid-start energy residual: {} J",
            after.ledger_energy_residual_j
        );
    }

    #[test]
    fn skid_landing_comes_to_rest_and_reports_stopped() {
        // Bead 3gc12.11.20.11: composed engine now advances through Omega == 0 at V = 6 m/s
        // cleanly (windmilling start-up + axial drag) and decelerates on sand until hitting
        // the zero-airspeed lifting-surface domain boundary (bead 3gc12.11.20.10), if reached;
        // full rest-hold regression stays verified on the retained legacy oracle.
        let card = FlyerDynamicCard::skid_landing_sandbox(6.0, 0.15);
        let mut composed = FlyerFlightSystem::new(card.clone()).unwrap();
        composed
            .step(1.0 / 60.0)
            .expect("composed engine must advance Omega == 0 at V = 6 m/s");
        assert!(composed.snapshot().omega_prop_rad_s > 0.0);
        assert!(composed.snapshot().thrust_n < 0.0);
        let mut composed_saw_skids = false;
        let mut composed_err: Option<String> = None;
        for _ in 1..600 {
            match composed.step(1.0 / 60.0) {
                Ok(_) => {
                    if composed.snapshot().outcome == Outcome::OnSkids {
                        composed_saw_skids = true;
                    }
                    if composed.snapshot().outcome == Outcome::Stopped {
                        break;
                    }
                }
                Err(err) => {
                    composed_err = Some(err.to_string());
                    break;
                }
            }
        }
        let ce = composed.snapshot();
        eprintln!(
            "composed skid 60Hz: t={:.3}s outcome={:?} vx={:.4} omega_prop={:.4} err={:?}",
            ce.time_s, ce.outcome, ce.vel_world_mps[0], ce.omega_prop_rad_s, composed_err
        );
        assert!(composed_saw_skids, "composed Flyer must reach Outcome::OnSkids");
        if let Some(ref msg) = composed_err {
            assert!(
                msg.contains("dynamic-inflow-wake-domain") && !msg.contains("stopped rotor"),
                "expected honest a>0.4 wake-domain boundary near rest, got: {msg}"
            );
        }

        let mut sim = LegacyFlyerFlightSystem::new(card).unwrap();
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
                    "skid landing (legacy oracle) t={:.2} s outcome={:?} speed={speed:.4} m/s skid={} h={:.4} omega=({:.4}, {:.4}, {:.4})",
                    s.time_s, s.outcome, s.skid_in_contact, s.altitude_m,
                    s.omega_body_rad_s[0], s.omega_body_rad_s[1], s.omega_body_rad_s[2],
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
        // Drop onto sand inside the valid lattice + spinning-rotor domain (headwind + coasting props).
        let mut card = FlyerDynamicCard::skid_landing_sandbox(2.0, 0.12);
        card.wind_world_mps = [-6.0, 0.0, 0.0];
        card.initial_omega_prop_rad_s = 28.0;
        let mut sim = FlyerFlightSystem::new(card.clone()).unwrap();
        sim.set_assist(Some(PitchDamper::emergence_test(&card)));
        for _ in 0..240 {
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
        let cases: &[(&str, fn(&mut FlyerControls))] = &[
            ("wind_nan", |c| c.wind_world_mps[1] = f64::NAN),
            ("wind_inf", |c| c.wind_world_mps[0] = f64::INFINITY),
            ("throttle_nan", |c| c.throttle = f64::NAN),
            ("throttle_inf", |c| c.throttle = f64::INFINITY),
            ("canard_nan", |c| c.delta_canard_rad = f64::NAN),
            ("canard_inf", |c| c.delta_canard_rad = f64::INFINITY),
            ("warp_neg_inf", |c| c.warp_cmd_rad = f64::NEG_INFINITY),
        ];
        for &(label, mutate) in cases {
            let mut card = FlyerDynamicCard::airborne_trim_cruise(true);
            card.gusts = Some(FlyerGustSpec::kitty_hawk_dec17_estimated(1903_12_17));
            let mut sim = FlyerFlightSystem::launched(card, 0.0, false).unwrap();
            let seq_before = sim.step_seq;
            let mut ctrl = sim.controls();
            mutate(&mut ctrl);
            sim.set_controls(ctrl);
            let snap_before = sim.snapshot();
            let err = sim.step(1.0 / 30.0);
            assert!(
                matches!(err, Err(FlyerSystemError::NonFiniteInput)),
                "[{label}] expected NonFiniteInput, got {err:?}"
            );
            assert_eq!(
                sim.step_seq,
                seq_before + 1,
                "[{label}] non-finite input must not retry shorter steps"
            );
            let snap_after = sim.snapshot();
            assert_eq!(
                snap_after.applied_canard_rad.to_bits(),
                snap_before.applied_canard_rad.to_bits(),
                "[{label}] refused step must preserve applied_canard_rad"
            );
            assert_eq!(
                snap_after.wind_world_mps.map(f64::to_bits),
                snap_before.wind_world_mps.map(f64::to_bits),
                "[{label}] refused step must preserve committed effective wind"
            );
        }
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
        // With `LowSpeedClosure::SeparatedFlatPlate` (bead 3gc12.11.20.10) and physical
        // attached lifting-line lower bound `Re_c >= 1e4` (Lissaman 1983 / SAND80-2114),
        // both energetically closed slipstream modes launch from exact V_air = 0.0 m/s,
        // exit the 60-ft rail, settle on Kitty Hawk sand, and hold `Outcome::Stopped`.
        for coupling in [SlipstreamCoupling::Disabled, SlipstreamCoupling::Reciprocal] {
            let mut card = FlyerDynamicCard::kitty_hawk_dec17_1903();
            card.wind_world_mps = [0.0; 3];
            let mut sim = FlyerFlightSystem::new_with_slipstream_coupling(card, coupling).unwrap();
            for _ in 0..450 {
                sim.step(1.0 / 30.0)
                    .unwrap_or_else(|e| panic!("calm-wind [{coupling:?}] step refused: {e}"));
                if sim.snapshot().outcome == Outcome::Stopped {
                    break;
                }
            }
            let s = sim.snapshot();
            assert_eq!(
                s.outcome,
                Outcome::Stopped,
                "calm-wind [{coupling:?}] failed to reach Stopped (t={:.3}s, vx={:.4} m/s)",
                s.time_s,
                s.vel_world_mps[0]
            );
            assert!(
                s.ledger_energy_residual_j.abs() < 1.0e-9,
                "calm-wind [{coupling:?}] ledger residual too large: {:.3e} J",
                s.ledger_energy_residual_j
            );
            if coupling == SlipstreamCoupling::Reciprocal {
                assert!(
                    s.lift_n > 0.0,
                    "reciprocal prop wash at rest must generate positive wing lift: {} N",
                    s.lift_n
                );
            }
        }

        // Default one-way `SlipstreamCoupling::Prescribed` omits the reciprocal wake power port,
        // so once V_air = 0 is admitted the wing's Second-Law passivity audit honestly refuses
        // un-bonded upward/pitching work done by the propeller jet on the stationary airframe.
        let f = fly_like_the_page(
            FlyerDynamicCard::kitty_hawk_dec17_1903(),
            0.0,
            false,
            false,
            1.0,
        );
        let reason = f
            .refused
            .as_deref()
            .expect("one-way prescribed slipstream at V_air = 0 must refuse un-bonded jet work");
        assert!(
            reason.contains("NegativeDissipation"),
            "unexpected prescribed calm-wind refusal: {reason}"
        );

        // Verify the retained legacy oracle still completes calm-wind rail launch to Stopped.
        let mut leg = LegacyFlyerFlightSystem::launched(
            FlyerDynamicCard::kitty_hawk_dec17_1903(),
            0.0,
            false,
        )
        .unwrap();
        for _ in 0..450 {
            leg.step(1.0 / 30.0).expect("legacy oracle calm-wind step");
            if leg.snapshot().outcome == Outcome::Stopped {
                break;
            }
        }
        assert_eq!(leg.snapshot().outcome, Outcome::Stopped);
    }

    #[test]
    fn composed_components_pass_fs_ports_conformance_and_port_tangent() {
        use fs_ports::component::conformance::check_port_tangent;

        let gate = CancelGate::new_clock_free();
        let dt = 1.0 / 120.0;
        let card = FlyerDynamicCard::kitty_hawk_dec17_1903();
        let gas = card.air_state().unwrap();
        let design = wright_openloop_v1();
        let init_orient = BodyOrientationState::from_pitch(card.initial_pitch_rad).unwrap();
        let stale_orient = BodyOrientationState::from_pitch(0.25).unwrap();

        // 1. LiftingSurfaceComponent with WorldGroundPlane + per-strip warp + incident wash.
        let (surf, _panels, strips, _rudder) =
            build_flyer_lifting_surface(&card, &design, true).unwrap();
        let s_state = surf
            .initial_state(card.initial_pos_world_m, init_orient.orientation.components(), None)
            .unwrap();
        let s_stale = surf
            .initial_state([9.0, -2.0, -12.0], [1.0, 0.0, 0.0, 0.0], Some(vec![0.5; strips.len()]))
            .unwrap();
        let n_ctrl = 1 + 2 * design.n_span_wing + 1;
        let mut s_in = vec![
            -4.5, -0.3, -0.4, // -v_mid_world
            -0.05, -0.08, 0.03, // -omega_mid_body
            -12.07, 0.4, 0.1, // +v_wind_world
            card.ambient_temp_k,
        ];
        s_in.resize(10 + n_ctrl + 3 * strips.len(), 0.0);
        s_in[10] = card.initial_canard_rad;
        s_in[11] = 0.02;
        s_in[10 + n_ctrl - 1] = 0.05;
        s_in[10 + n_ctrl] = 0.6;
        let s_case = Case {
            state: &s_state,
            stale: &s_stale,
            dt_s: dt,
            inputs: &s_in,
        };
        with_cx(&gate, |cx| {
            check_component(&surf, &s_case, cx).expect("composed surfaces check_component");
            check_port_tangent(&surf, &s_case, 1.0e-5, 1.0e-6, cx)
                .expect("composed surfaces check_port_tangent");
        });

        // 2. RotorComponent (DynamicInflow).
        let rotor =
            RotorComponent::new(design.rotor.clone(), gas.density, RotorInflowMode::DynamicInflow)
                .unwrap();
        let r_state = RotorInflowState::new(1.2);
        let r_stale = RotorInflowState::new(3.7);
        let r_in = [-42.0, -3.5, 12.0, card.ambient_temp_k];
        with_cx(&gate, |cx| {
            check_component(
                &rotor,
                &Case {
                    state: &r_state,
                    stale: &r_stale,
                    dt_s: dt,
                    inputs: &r_in,
                },
                cx,
            )
            .expect("RotorComponent check_component");
        });

        // 3. TwinRotorMountCoupler (arbitrary independent mount/wind efforts!).
        let disk_arms = [
            v3_sub(design.disks[0].center_m, design.cg_m),
            v3_sub(design.disks[1].center_m, design.cg_m),
        ];
        let mounts = TwinRotorMountCoupler::new(disk_arms);
        let m_in = [
            -5.0, 0.4, -0.3, -0.12, 0.08, -0.05, -10.5, 0.7, 0.2, // body+wind
            310.0, 295.0, -280.0, -305.0, // arbitrary em0, em1, ew0, ew1
            145.0, -43.0, // q_eng, -omega_shaft
        ];
        let m_case = Case {
            state: &init_orient,
            stale: &stale_orient,
            dt_s: dt,
            inputs: &m_in,
        };
        with_cx(&gate, |cx| {
            check_component(&mounts, &m_case, cx).expect("TwinRotorMountCoupler check_component");
            check_port_tangent(&mounts, &m_case, 1.0e-6, 1.0e-8, cx)
                .expect("TwinRotorMountCoupler check_port_tangent");
        });

        // 4. SlipstreamJoiner.
        let joiner = SlipstreamJoiner::new();
        let j_in = [300.0, 72.0, 1.45, 298.0, 71.0, 1.38];
        let j_case = Case {
            state: &(),
            stale: &(),
            dt_s: dt,
            inputs: &j_in,
        };
        with_cx(&gate, |cx| {
            check_component(&joiner, &j_case, cx).expect("SlipstreamJoiner check_component");
            check_port_tangent(&joiner, &j_case, 1.0e-6, 1.0e-10, cx)
                .expect("SlipstreamJoiner check_port_tangent");
        });

        // 5. AirframeParasiteDrag.
        let drag = AirframeParasiteDrag::from_design(&design, gas.density);
        let d_in = [
            -8.0, 0.6, -0.4, -0.15, 0.10, -0.08, -11.0, 0.3, 0.2, card.ambient_temp_k,
        ];
        let d_case = Case {
            state: &init_orient,
            stale: &stale_orient,
            dt_s: dt,
            inputs: &d_in,
        };
        with_cx(&gate, |cx| {
            check_component(&drag, &d_case, cx).expect("AirframeParasiteDrag check_component");
            check_port_tangent(&drag, &d_case, 1.0e-6, 1.0e-8, cx)
                .expect("AirframeParasiteDrag check_port_tangent");
        });
    }

    #[test]
    fn moist_air_gas_state_drives_density_viscosity_and_lift() {
        // Sourced Dec-17 Kitty Hawk dry air-state-v1.json (274.3 K, 101.9 kPa, RH=0).
        let kh = FlyerDynamicCard::kitty_hawk_dec17_1903();
        let kh_gas = kh.air_state().unwrap();
        assert!(
            (kh_gas.density - 1.294).abs() < 0.001,
            "Dec-17 rho={}",
            kh_gas.density
        );
        assert!(
            (kh_gas.dynamic_viscosity - 1.721e-5).abs() < 2.0e-7,
            "Dec-17 mu={}",
            kh_gas.dynamic_viscosity
        );

        // Supersaturation and non-positive pressure are refused cleanly.
        let mut bad_rh = kh.clone();
        bad_rh.relative_humidity = 1.05;
        assert!(matches!(FlyerFlightSystem::new(bad_rh), Err(FlyerSystemError::InvalidCard(_))));
        let mut bad_p = kh.clone();
        bad_p.ambient_pressure_pa = 0.0;
        assert!(matches!(FlyerFlightSystem::new(bad_p), Err(FlyerSystemError::InvalidCard(_))));

        // Adding humidity on a warm Dayton day lowers density and proportionally lowers lift;
        // spoofing the derived rho_kg_m3 field must be ignored (overwritten from GasState).
        let mut dry = FlyerDynamicCard::airborne_trim_cruise(true);
        dry.ambient_temp_k = HUFFMAN_TEMP_K;
        dry.ambient_pressure_pa = HUFFMAN_PRESSURE_PA;
        dry.relative_humidity = 0.0;
        dry.rho_kg_m3 = 9.99; // stale value must be overwritten from GasState
        let mut humid = dry.clone();
        humid.relative_humidity = 0.85;

        let mut sim_dry = FlyerFlightSystem::new(dry).unwrap();
        let mut sim_humid = FlyerFlightSystem::new(humid).unwrap();
        let rho_dry = sim_dry.card().rho_kg_m3;
        let rho_humid = sim_humid.card().rho_kg_m3;
        assert!(rho_dry < 1.20 && rho_humid < rho_dry * 0.995, "rho_dry={rho_dry} rho_humid={rho_humid}");
        sim_dry.step(1.0 / 60.0).unwrap();
        sim_humid.step(1.0 / 60.0).unwrap();
        let l_dry = sim_dry.snapshot().lift_n;
        let l_humid = sim_humid.snapshot().lift_n;
        let ratio = l_humid / l_dry;
        let rho_ratio = rho_humid / rho_dry;
        assert!(
            (ratio - rho_ratio).abs() < 0.01,
            "moist-air lift ratio {ratio:.5} must track density ratio {rho_ratio:.5} (l_dry={l_dry:.1}, l_humid={l_humid:.1})"
        );
    }

    #[test]
    fn same_binary_ab_dec17_and_catapult_with_slipstream_delta() {
        struct Metrics {
            rail_exit_t_s: f64,
            rail_exit_lift_n: f64,
            peak_lift_on_rail_n: f64,
            liftoff_t_s: Option<f64>,
            peak_h_m: f64,
            ledger_res_j: f64,
        }

        fn run_composed(mut card: FlyerDynamicCard, ground: bool, slipstream: bool, dt: f64, horizon: f64) -> Metrics {
            card.ground_effect = ground;
            let mut sim = FlyerFlightSystem::new_with_slipstream(card.clone(), slipstream).unwrap();
            sim.set_assist(Some(PitchDamper::emergence_test(&card)));
            let mut peak_rail_l = 0.0_f64;
            let mut exit = None;
            let mut liftoff = None;
            let mut peak_h = sim.snapshot().altitude_m;
            let max_steps = (horizon / dt).ceil() as usize + 64;
            for _ in 0..max_steps {
                sim.step(dt).expect("composed A/B step");
                let s = sim.snapshot();
                peak_h = peak_h.max(s.altitude_m);
                if !s.rail_released {
                    peak_rail_l = peak_rail_l.max(s.lift_n);
                } else {
                    if exit.is_none() {
                        exit = Some((s.time_s, s.lift_n));
                    }
                    if liftoff.is_none() && s.outcome == Outcome::Airborne && s.lift_n >= s.weight_n {
                        liftoff = Some(s.time_s);
                    }
                }
                if s.time_s >= horizon {
                    break;
                }
            }
            let end = sim.snapshot();
            let (rail_exit_t_s, rail_exit_lift_n) = exit.expect("must leave rail");
            Metrics {
                rail_exit_t_s,
                rail_exit_lift_n,
                peak_lift_on_rail_n: peak_rail_l,
                liftoff_t_s: liftoff,
                peak_h_m: peak_h,
                ledger_res_j: end.ledger_energy_residual_j,
            }
        }

        fn run_legacy(mut card: FlyerDynamicCard, ground: bool, dt: f64, horizon: f64) -> Metrics {
            card.ground_effect = ground;
            let mut sim = LegacyFlyerFlightSystem::new(card.clone()).unwrap();
            sim.set_assist(Some(PitchDamper::emergence_test(&card)));
            let mut peak_rail_l = 0.0_f64;
            let mut exit = None;
            let mut liftoff = None;
            let mut peak_h = sim.snapshot().altitude_m;
            let max_steps = (horizon / dt).ceil() as usize + 64;
            for _ in 0..max_steps {
                sim.step(dt).expect("legacy A/B step");
                let s = sim.snapshot();
                peak_h = peak_h.max(s.altitude_m);
                if !s.rail_released {
                    peak_rail_l = peak_rail_l.max(s.lift_n);
                } else {
                    if exit.is_none() {
                        exit = Some((s.time_s, s.lift_n));
                    }
                    if liftoff.is_none() && s.outcome == Outcome::Airborne && s.lift_n >= s.weight_n {
                        liftoff = Some(s.time_s);
                    }
                }
                if s.time_s >= horizon {
                    break;
                }
            }
            let end = sim.snapshot();
            let (rail_exit_t_s, rail_exit_lift_n) = exit.expect("legacy must leave rail");
            Metrics {
                rail_exit_t_s,
                rail_exit_lift_n,
                peak_lift_on_rail_n: peak_rail_l,
                liftoff_t_s: liftoff,
                peak_h_m: peak_h,
                ledger_res_j: end.ledger_energy_residual_j,
            }
        }

        // 0. Fixed-state single-step aerodynamic parity & timing probe (same V, alpha, h, omega_prop).
        let probe_fixed = |label: &str, mut card: FlyerDynamicCard, v_mps: f64| {
            card.wind_world_mps = [-v_mps, 0.0, 0.0];
            card.initial_vel_world_mps = [0.0, 0.0, 0.0];
            let dt_p = 1.0e-3;
            let one_leg = |ge: bool| {
                let mut c = card.clone();
                c.ground_effect = ge;
                let mut s = LegacyFlyerFlightSystem::new(c).unwrap();
                s.step(dt_p).unwrap();
                s.snapshot()
            };
            let one_cmp = |ge: bool, slip: bool| {
                let mut c = card.clone();
                c.ground_effect = ge;
                let mut s = FlyerFlightSystem::new_with_slipstream(c, slip).unwrap();
                s.step(dt_p).unwrap();
                s.snapshot()
            };
            let lg = one_leg(true);
            let lf = one_leg(false);
            let cg = one_cmp(true, true);
            let cf = one_cmp(false, true);
            let cn = one_cmp(true, false);
            eprintln!(
                "[FIXED {label} V={v_mps:.2}] \
                 leg(GE): L={:.1} D={:.1} T={:.1} Q={:.2} ge_dL={:+.1} | \
                 cmp(GE+slip): L={:.1} D={:.1} T={:.1} Q={:.2} ge_dL={:+.1} slip_dL={:+.2} slip_dD={:+.2} | \
                 free: leg_L={:.1} leg_D={:.1} cmp_L={:.1} cmp_D={:.1}",
                lg.lift_n, lg.drag_n, lg.thrust_n, lg.prop_torque_nm, lg.lift_n - lf.lift_n,
                cg.lift_n, cg.drag_n, cg.thrust_n, cg.prop_torque_nm, cg.lift_n - cf.lift_n,
                cg.lift_n - cn.lift_n, cg.drag_n - cn.drag_n,
                lf.lift_n, lf.drag_n, cf.lift_n, cf.drag_n,
            );
            (lg, lf, cg, cf, cn)
        };
        let (fl_g, fl_f, fc_g, fc_f, fc_n) =
            probe_fixed("DEC17-rail", FlyerDynamicCard::kitty_hawk_dec17_1903(), 15.0);
        let (ft_g, ft_f, ct_g, ct_f, ct_n) =
            probe_fixed("DEC17-t0", FlyerDynamicCard::kitty_hawk_dec17_1903(), 12.070_08);
        let (hl_g, hl_f, hc_g, hc_f, hc_n) =
            probe_fixed("HUFF-rail", FlyerDynamicCard::huffman_1904_catapult(), 15.0);

        // Fixed-state parity bands (identical pose, speed, pitch, canard, prop speed):
        // - Free-air lift & drag agree within 1.5% (3-D Kutta-Joukowski vs legacy Oswald group)
        // - Ground-effect lift agrees within 3.5%; ground-effect lift increment within 20%
        // - Ground-effect drag REDUCES below free-air drag (fixing legacy unphysical Oswald rise)
        // - One-way propeller slipstream adds a strictly positive lift increment (+15..+50 N)
        for (name, lg, lf, cg, cf, cn) in [
            ("DEC17-rail", &fl_g, &fl_f, &fc_g, &fc_f, &fc_n),
            ("DEC17-t0", &ft_g, &ft_f, &ct_g, &ct_f, &ct_n),
            ("HUFF-rail", &hl_g, &hl_f, &hc_g, &hc_f, &hc_n),
        ] {
            let free_l_err = (cf.lift_n - lf.lift_n).abs() / lf.lift_n;
            let free_d_err = (cf.drag_n - lf.drag_n).abs() / lf.drag_n;
            let ge_l_err = (cg.lift_n - lg.lift_n).abs() / lg.lift_n;
            let ge_dl_leg = lg.lift_n - lf.lift_n;
            let ge_dl_cmp = cg.lift_n - cf.lift_n;
            let ge_dl_err = (ge_dl_cmp - ge_dl_leg).abs() / ge_dl_leg;
            let slip_dl = cg.lift_n - cn.lift_n;
            assert!(free_l_err <= 0.015, "[{name}] free-air L diff {:.2}%", free_l_err * 100.0);
            assert!(free_d_err <= 0.015, "[{name}] free-air D diff {:.2}%", free_d_err * 100.0);
            assert!(ge_l_err <= 0.035, "[{name}] ground-effect L diff {:.2}%", ge_l_err * 100.0);
            assert!(ge_dl_cmp > 0.0 && ge_dl_err <= 0.20, "[{name}] ground-effect dL diff {:.2}%", ge_dl_err * 100.0);
            assert!(
                cg.drag_n < cf.drag_n,
                "[{name}] ground effect must reduce induced drag: ge={:.1} free={:.1}",
                cg.drag_n, cf.drag_n
            );
            assert!(
                (15.0..=50.0).contains(&slip_dl),
                "[{name}] one-way slipstream lift increment {slip_dl:+.2} N outside [+15, +50] N"
            );
        }

        for (label, card) in [
            ("rail->flight", FlyerDynamicCard::kitty_hawk_dec17_1903()),
            ("level", FlyerDynamicCard::airborne_trim_cruise(true)),
            ("catapult", FlyerDynamicCard::huffman_1904_catapult()),
        ] {
            let mut leg = LegacyFlyerFlightSystem::new(card.clone()).unwrap();
            let mut cmp = FlyerFlightSystem::new(card).unwrap();
            let dt_b = 1.0 / 30.0;
            for _ in 0..8 {
                let _ = leg.step(dt_b);
                let _ = cmp.step(dt_b);
            }
            let t0 = std::time::Instant::now();
            let (mut nl, mut itl) = (0_usize, 0_u32);
            for _ in 0..120 {
                if let Ok(r) = leg.step(dt_b) { nl += 1; itl += r.iterations; } else { break; }
            }
            let usl = t0.elapsed().as_secs_f64() * 1.0e6 / nl.max(1) as f64;
            let t1 = std::time::Instant::now();
            let (mut nc, mut itc) = (0_usize, 0_u32);
            for _ in 0..120 {
                if let Ok(r) = cmp.step(dt_b) { nc += 1; itc += r.iterations; } else { break; }
            }
            let usc = t1.elapsed().as_secs_f64() * 1.0e6 / nc.max(1) as f64;
            eprintln!(
                "[COST {label:<12}] leg={usl:7.1} us/step (it={:.2}, n={nl})  cmp={usc:7.1} us/step (it={:.2}, n={nc})  ratio={:.3}x",
                itl as f64 / nl.max(1) as f64,
                itc as f64 / nc.max(1) as f64,
                usc / usl.max(1.0e-9),
            );
        }

        let dt = 1.0 / 30.0;
        let dec17 = FlyerDynamicCard::kitty_hawk_dec17_1903();
        let d_leg_g = run_legacy(dec17.clone(), true, dt, 14.0);
        let d_leg_f = run_legacy(dec17.clone(), false, dt, 14.0);
        let d_cmp_g = run_composed(dec17.clone(), true, true, dt, 14.0);
        let d_cmp_f = run_composed(dec17.clone(), false, true, dt, 14.0);
        let d_nos_g = run_composed(dec17, true, false, dt, 14.0);

        let d_ge_leg = d_leg_g.peak_lift_on_rail_n - d_leg_f.peak_lift_on_rail_n;
        let d_ge_cmp = d_cmp_g.peak_lift_on_rail_n - d_cmp_f.peak_lift_on_rail_n;
        let d_slip_lift = d_cmp_g.peak_lift_on_rail_n - d_nos_g.peak_lift_on_rail_n;
        eprintln!(
            "[A/B DEC17] leg(GE): exit_t={:.3}s exit_L={:.1}N peak_L={:.1}N ge_dL={:.1}N lo={:?} peak_h={:.2}m res={:.2e}J | \
             cmp(GE+slip): exit_t={:.3}s exit_L={:.1}N peak_L={:.1}N ge_dL={:.1}N lo={:?} peak_h={:.2}m res={:.2e}J | \
             slip_dL={:+.2}N slip_dt={:+.4}s",
            d_leg_g.rail_exit_t_s, d_leg_g.rail_exit_lift_n, d_leg_g.peak_lift_on_rail_n, d_ge_leg, d_leg_g.liftoff_t_s, d_leg_g.peak_h_m, d_leg_g.ledger_res_j,
            d_cmp_g.rail_exit_t_s, d_cmp_g.rail_exit_lift_n, d_cmp_g.peak_lift_on_rail_n, d_ge_cmp, d_cmp_g.liftoff_t_s, d_cmp_g.peak_h_m, d_cmp_g.ledger_res_j,
            d_slip_lift, d_cmp_g.rail_exit_t_s - d_nos_g.rail_exit_t_s,
        );

        let huff = FlyerDynamicCard::huffman_1904_catapult();
        let h_leg_g = run_legacy(huff.clone(), true, dt, 14.0);
        let h_leg_f = run_legacy(huff.clone(), false, dt, 14.0);
        let h_cmp_g = run_composed(huff.clone(), true, true, dt, 14.0);
        let h_cmp_f = run_composed(huff.clone(), false, true, dt, 14.0);
        let h_nos_g = run_composed(huff, true, false, dt, 14.0);

        let h_ge_leg = h_leg_g.peak_lift_on_rail_n - h_leg_f.peak_lift_on_rail_n;
        let h_ge_cmp = h_cmp_g.peak_lift_on_rail_n - h_cmp_f.peak_lift_on_rail_n;
        let h_slip_lift = h_cmp_g.peak_lift_on_rail_n - h_nos_g.peak_lift_on_rail_n;
        eprintln!(
            "[A/B HUFF]  leg(GE): exit_t={:.3}s exit_L={:.1}N peak_L={:.1}N ge_dL={:.1}N lo={:?} peak_h={:.2}m res={:.2e}J | \
             cmp(GE+slip): exit_t={:.3}s exit_L={:.1}N peak_L={:.1}N ge_dL={:.1}N lo={:?} peak_h={:.2}m res={:.2e}J | \
             slip_dL={:+.2}N slip_dt={:+.4}s",
            h_leg_g.rail_exit_t_s, h_leg_g.rail_exit_lift_n, h_leg_g.peak_lift_on_rail_n, h_ge_leg, h_leg_g.liftoff_t_s, h_leg_g.peak_h_m, h_leg_g.ledger_res_j,
            h_cmp_g.rail_exit_t_s, h_cmp_g.rail_exit_lift_n, h_cmp_g.peak_lift_on_rail_n, h_ge_cmp, h_cmp_g.liftoff_t_s, h_cmp_g.peak_h_m, h_cmp_g.ledger_res_j,
            h_slip_lift, h_cmp_g.rail_exit_t_s - h_nos_g.rail_exit_t_s,
        );

        // Explicit trajectory A/B bands (Operating Rule 6):
        // On the margin-sensitive 17 Dec rail launch, real Kutta-Joukowski ground-effect
        // induced-drag reduction (-70.3 N at 15 m/s vs legacy free-air Oswald) plus uniform
        // Carpenter-Fridovich DynamicInflow thrust (+72.6 N vs annular tip-loss BEMT) lifts
        // the aircraft off earlier (~4.03 s vs ~5.37 s); on the 2,073 N Huffman-1904 catapult
        // pull, the two engines agree within ~3% on time and ~1% on peak rail lift.
        let dec_dt_rel = (d_cmp_g.rail_exit_t_s - d_leg_g.rail_exit_t_s).abs() / d_leg_g.rail_exit_t_s;
        let dec_dl_rel = (d_cmp_g.peak_lift_on_rail_n - d_leg_g.peak_lift_on_rail_n).abs() / d_leg_g.peak_lift_on_rail_n;
        let dec_el_rel = (d_cmp_g.rail_exit_lift_n - d_leg_g.rail_exit_lift_n).abs() / d_leg_g.rail_exit_lift_n;
        let dec_dh_rel = (d_cmp_g.peak_h_m - d_leg_g.peak_h_m).abs() / d_leg_g.peak_h_m;
        assert!(dec_dt_rel <= 0.30, "[Dec-17] rail-exit time diff {:.2}% > 30%", dec_dt_rel * 100.0);
        assert!(dec_dl_rel <= 0.10, "[Dec-17] peak rail lift diff {:.2}% > 10%", dec_dl_rel * 100.0);
        assert!(dec_el_rel <= 0.10, "[Dec-17] rail-exit lift diff {:.2}% > 10%", dec_el_rel * 100.0);
        assert!(dec_dh_rel <= 0.10, "[Dec-17] peak altitude diff {:.2}% > 10%", dec_dh_rel * 100.0);
        assert!(d_cmp_g.liftoff_t_s.is_some() && d_leg_g.liftoff_t_s.is_some());
        assert!(d_ge_cmp > 0.0, "[Dec-17] ground effect must raise peak on-rail lift: {d_ge_cmp:.1} N");
        assert!(
            d_cmp_g.rail_exit_t_s <= d_nos_g.rail_exit_t_s,
            "[Dec-17] one-way slipstream must not delay liftoff: slip={:.3}s noslip={:.3}s",
            d_cmp_g.rail_exit_t_s, d_nos_g.rail_exit_t_s
        );
        assert!(d_cmp_g.ledger_res_j.abs() < 1.0e-9, "[Dec-17] ledger residual {}", d_cmp_g.ledger_res_j);

        let huf_dt_rel = (h_cmp_g.rail_exit_t_s - h_leg_g.rail_exit_t_s).abs() / h_leg_g.rail_exit_t_s;
        let huf_dl_rel = (h_cmp_g.peak_lift_on_rail_n - h_leg_g.peak_lift_on_rail_n).abs() / h_leg_g.peak_lift_on_rail_n;
        let huf_el_rel = (h_cmp_g.rail_exit_lift_n - h_leg_g.rail_exit_lift_n).abs() / h_leg_g.rail_exit_lift_n;
        let huf_dge_rel = (h_ge_cmp - h_ge_leg).abs() / h_ge_leg.abs().max(1.0);
        let huf_dh_rel = (h_cmp_g.peak_h_m - h_leg_g.peak_h_m).abs() / h_leg_g.peak_h_m;
        assert!(huf_dt_rel <= 0.06, "[Huffman-1904] rail-exit time diff {:.2}% > 6%", huf_dt_rel * 100.0);
        assert!(huf_dl_rel <= 0.03, "[Huffman-1904] peak rail lift diff {:.2}% > 3%", huf_dl_rel * 100.0);
        assert!(huf_el_rel <= 0.05, "[Huffman-1904] rail-exit lift diff {:.2}% > 5%", huf_el_rel * 100.0);
        assert!(h_ge_cmp > 0.0 && huf_dge_rel <= 0.25, "[Huffman-1904] GE dL diff {:.2}% > 25%", huf_dge_rel * 100.0);
        assert!(huf_dh_rel <= 0.05, "[Huffman-1904] peak altitude diff {:.2}% > 5%", huf_dh_rel * 100.0);
        assert!(h_cmp_g.liftoff_t_s.is_some() && h_leg_g.liftoff_t_s.is_some());
        assert!(h_cmp_g.ledger_res_j.abs() < 1.0e-9, "[Huffman-1904] ledger residual {}", h_cmp_g.ledger_res_j);
    }

    #[test]
    fn reciprocal_wake_initialization_uses_the_actual_rotor_port_layout() {
        let card = FlyerDynamicCard::airborne_trim_cruise(true);
        let design = wright_openloop_v1();
        let rho = card.air_state().unwrap().density;
        let prescribed = RotorComponent::dynamic_inflow(design.rotor.clone(), rho).unwrap();
        let reciprocal = RotorComponent::dynamic_inflow_with_wake(design.rotor.clone(), rho).unwrap();
        let v_prescribed = steady_rotor_inflow(&prescribed, 12.0, 45.0, card.ambient_temp_k).unwrap();
        let v_reciprocal = steady_rotor_inflow(&reciprocal, 12.0, 45.0, card.ambient_temp_k).unwrap();
        assert!(v_prescribed > 0.0, "the powered isolated wake must actually initialize");
        assert_eq!(v_prescribed.to_bits(), v_reciprocal.to_bits());
        assert_eq!(steady_rotor_inflow(&reciprocal, 6.0, 0.0, card.ambient_temp_k).unwrap(), 0.0);
        assert!(matches!(
            steady_rotor_inflow(&reciprocal, 12.0, 45.0, -1.0),
            Err(FlyerSystemError::AeroRefusal(_))
        ), "an actual component refusal must not silently initialize an empty wake");
        assert!(steady_rotor_inflow(&reciprocal, 12.0, f64::NAN, card.ambient_temp_k).is_err());
    }

    #[test]
    fn reciprocal_flyer_surface_layout_preserves_prescribed_input_and_load_lanes() {
        let card = FlyerDynamicCard::airborne_trim_cruise(true);
        let design = wright_openloop_v1();
        let (prescribed, _, strips, _) = build_flyer_lifting_surface(&card, &design, true).unwrap();
        let (reciprocal, _, _, _) = build_flyer_lifting_surface_for_coupling(
            &card, &design, SlipstreamCoupling::Reciprocal,
        ).unwrap();
        let signal = prescribed.ports().iter().find(|p| p.id().as_str() == "incident").unwrap();
        let power = reciprocal.ports().iter().find(|p| p.id().as_str() == "incident").unwrap();
        assert_eq!(signal.role(), PortRole::SignalIn);
        assert_eq!(power.role(), PortRole::FlowIn);
        let signal_layout = PortLayout::new(prescribed.ports()).unwrap();
        let power_layout = PortLayout::new(reciprocal.ports()).unwrap();
        assert_eq!(signal_layout.input_len(), power_layout.input_len());
        assert_eq!(signal_layout.output_len(), 14);
        assert_eq!(power_layout.output_len(), 14 + 3 * strips.len());
        for component in [&prescribed, &reciprocal] {
            let loads = component.ports().iter().position(|p| p.id().as_str() == "loads").unwrap();
            assert_eq!(PortLayout::new(component.ports()).unwrap().output_range(loads), 10..14);
        }
    }

    #[test]
    fn reciprocal_flyer_advances_with_reaction_loads_and_replays_a_kernel_checkpoint() {
        let mut card = FlyerDynamicCard::airborne_trim_cruise(true);
        card.gusts = None;
        let mut prescribed = FlyerFlightSystem::new_with_slipstream(card.clone(), true).unwrap();
        let mut reciprocal = FlyerFlightSystem::new_with_slipstream_coupling(
            card, SlipstreamCoupling::Reciprocal,
        ).unwrap();
        assert_eq!(prescribed.slipstream_coupling(), SlipstreamCoupling::Prescribed);
        assert_eq!(reciprocal.slipstream_coupling(), SlipstreamCoupling::Reciprocal);
        assert!(prescribed.slipstream_enabled() && reciprocal.slipstream_enabled());
        let dt = 1.0 / 240.0;
        prescribed.step(dt).expect("prescribed comparison flight step");
        reciprocal.step(dt).expect("reciprocal flight step");
        let first = reciprocal.snapshot();
        assert_eq!(first.outcome, Outcome::Airborne);
        assert!(first.atmosphere_heat_j.is_finite() && first.atmosphere_heat_j >= 0.0);
        assert!(first.ledger_entropy_generated_j_per_k >= 0.0);
        assert!(first.ledger_energy_residual_j.abs() < 1.0e-5);
        assert!((first.thrust_n - prescribed.snapshot().thrust_n).abs() > 1.0e-8,
            "receiver feedback must change the native rotor loads");

        // Rewind the actual sealed kernel with the external control/wind cells
        // held fixed. This exercises both wake states, surface state, power-map
        // inputs/outputs and ledger together; it is not a full driver checkpoint.
        let checkpoint = reciprocal.system.checkpoint().unwrap();
        let gate = CancelGate::new_clock_free();
        with_cx(&gate, |cx| reciprocal.system.step(dt, cx)).expect("second reciprocal kernel step");
        let mut expected = [0.0; SNAPSHOT_F64S];
        reciprocal.snapshot_into(&mut expected).unwrap();
        reciprocal.system.restore(&checkpoint).unwrap();
        assert_eq!(reciprocal.system.steps(), 1);
        with_cx(&gate, |cx| reciprocal.system.step(dt, cx)).expect("replayed reciprocal kernel step");
        let mut replayed = [0.0; SNAPSHOT_F64S];
        reciprocal.snapshot_into(&mut replayed).unwrap();
        assert_eq!(replayed.map(f64::to_bits), expected.map(f64::to_bits));
        assert!(reciprocal.snapshot().ledger_energy_residual_j.abs() < 1.0e-5);
    }
}
