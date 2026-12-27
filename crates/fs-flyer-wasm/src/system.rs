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
//! (`Omega == 0`) in nonzero axial flow uses the exact axial-only blade-element
//! momentum limit (`phi = pi/2`, drag + windmilling start-up torque). The propellers work in
//! wind from ahead and from behind ([`AxialFlow::Any`]).

use std::cell::{Cell, RefCell};
use std::fmt;
use std::num::NonZeroUsize;
use std::rc::Rc;
use std::sync::LazyLock;

use fs_airscrew::component::{
    RotorComponent, RotorComponentError, RotorInflowMode, RotorInflowState,
};
use fs_airscrew::Rotor;
use fs_airscrew::drive::ShaftDrive;
use fs_airscrew::dynamic_inflow::AxialFlow;
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_atmo::ou::{MAX_ADVANCE_TICKS, OuMode, StationaryOuPath};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_flyer::aerowarp::ReducedAeroelasticWarp;
use fs_flyer::aircraft::{OpenLoopDesign, wright_openloop_v1, wright_rotor_v1};
use fs_flyer::longitudinal::eig4;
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
    ControlSurfaceMap, InducedAngle, LOAD_ALPHA_RAD, LOAD_BETA_RAD, LOAD_DRAG_N, LOAD_LIFT_N,
    LiftingSurfaceComponent, LiftingSurfaceConfig, LiftingSurfaceError, LiftingSurfaceState,
    LowSpeedClosure, MeanLine, SectionModel, SectionSample, ThinAirfoilSection, ThinCamber,
    WorldGroundPlane,
};
use fs_wing::control_linkage::MechState;
use fs_wing::free_control::FreeControlReport;
use fs_wing::nonlinear::StripSpec;
use fs_wing::prepared::{GenericSurface, generic_from_legacy_panels};
use fs_wing::{Panel, Refusal as WingRefusal, SurfaceId};

use crate::flight_effects::{
    BoundaryLayerWindRuntime, BoundaryLayerWindSpec, CanardGeometry, CanardHingeLoad,
    CanardLinkageRuntime, CanardLinkageSpec, run_free_control_sweep,
};
use crate::flight_physics_2980::{
    AirframeImpactReport, AirframeStrikePoint, AirframeStrikeRuntime, EngineCurveSpec,
    EngineFailureMode, FluidAddedMassComponent, FluidAddedMassState, FlyerPhysicsOptions,
    UnsteadyWakeLagComponent, airframe_strike_points, run_library_prelaunch_equilibration,
};
use crate::tunnel::FLYER_CHORD_TO_SKIDS_DEG;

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
/// Attempts made to close one step: the asked length, then halves, to 1/256. A skid or a runner
/// struck hard turns the stiff contact within one step; the shorter ones follow it.
pub(crate) const STEP_RETRIES: usize = 9;

/// Relative tolerance of a step's first solve.
const STEP_RELATIVE_TOLERANCE: f64 = 1.0e-9;

/// Limits of a step solved to `relative_tolerance`.
fn solve_to(relative_tolerance: f64) -> SolveConfig {
    SolveConfig {
        max_iterations: 32,
        relative_tolerance,
        absolute_tolerance: 1.0e-8,
        ..SolveConfig::default()
    }
}

/// Below this ground speed, on the skids, the aircraft counts as at rest [m/s].
pub(crate) const REST_SPEED_MPS: f64 = 0.05;
/// The aircraft is at rest once it has stayed below [`REST_SPEED_MPS`] this long [s].
pub(crate) const REST_HOLD_S: f64 = 1.0;

/// The most wind any launch or control input may carry [m/s]: a gale is past anything the model was written for.
pub const MAX_WIND_MPS: f64 = 40.0;
/// What the 1903 section does to the air beyond its sourced 1/20 camber. `crate::tunnel` finds these numbers from
/// `data/wright-flyer/tunnel-measurements-v1.tsv` and holds them against the measurements they were not taken from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FlyerSection {
    /// Where along the chord the camber is deepest. It sets the zero-lift angle, the moment and the angle of
    /// smooth entry, all by thin-airfoil theory.
    pub(crate) crest: f64,
    /// Turning at the leading edge, either way from smooth entry, that separates the flow [rad]
    /// ([`ThinAirfoilSection::stall_turn_rad`]).
    pub(crate) stall_turn_rad: f64,
}

/// The section every wing, canard and rudder strip flies with.
pub(crate) const FLYER_SECTION: FlyerSection = FlyerSection {
    crest: 0.21,
    stall_turn_rad: 0.157,
};

/// Drag area of the airframe beyond the parts `wright_ledger_v1` estimates one by one [m^2], from the measured drag of
/// the full-size replica.
pub(crate) const UNLISTED_DRAG_AREA_M2: f64 = 2.25;
/// Past the stall window a section is a separated flat plate, `cl = 1.98 sin cos`, `cd = 1.98 sin^2`, at any
/// angle. Air that still crosses a strip from front to back meets it within a right angle, plus the strip's
/// rigging and control angles.
const SECTION_MAX_ALPHA_RAD: f64 = 3.0;
/// Least clearance of the lattice above the plane its images are mirrored in [m]. With 0.25 m or more under its
/// lowest panel the plane is the sand itself; nearer, as with a wing tip in the sand, it moves down so far that no
/// vortex meets its own image.
pub(crate) const GROUND_CLEARANCE_FLOOR_M: f64 = 0.15;
pub(crate) const GROUND_CLEARANCE_BAND_M: f64 = 0.10;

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
/// Estimated parameters (sand bearing stiffness/friction, truck support stiffness,
/// twin-propeller rotational inertia) are declared explicitly here.
#[derive(Debug, Clone, PartialEq)]
pub struct FlyerDynamicCard {
    /// Which of the Wrights' aircraft this is.
    pub flyer: Flyer,
    /// Gross aircraft + pilot mass [kg] (1903 Wright Flyer I sourced: 340.2 kg).
    pub mass_kg: f64,
    /// Principal roll inertia `Ixx` [kg*m^2]: 1,318 slug ft^2, the reconstruction of Jex and Culick (AIAA 85-1804)
    /// that the UIUC simulation carries, as the other two. `fs_flyer::FlyerDesign::mass_build_up` comes within 15 %
    /// of all three from the parts.
    pub ixx_kg_m2: f64,
    /// Principal pitch inertia `Iyy` [kg*m^2]: 271 slug ft^2.
    pub iyy_kg_m2: f64,
    /// Principal yaw inertia `Izz` [kg*m^2]: 1,343 slug ft^2.
    pub izz_kg_m2: f64,
    /// Engine power at its rated speed [W], full throttle: 12 hp once the engine is hot. Cold, it gave about 16 hp
    /// for its first seconds (`data/wright-flyer/flyer-reference.json`, `engine_power_w`).
    pub engine_power_w: f64,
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
    /// Height of the centre of gravity above the sand while the aircraft waits on its launch truck [m], before the
    /// truck gives under its weight.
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
    /// Middle of the rudders ahead of the leading edge of the lower wing, along the chord [m] (negative: behind it).
    /// No source states where they stood; these three are read off the three-views in AIAA 2004-0211.
    pub rudder_arm_m: f64,
    /// Middle of the rudders below that edge, square to the chord [m] (negative: above it).
    pub rudder_z_center_m: f64,
    /// Half the distance between the twin rudders [m].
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
    /// Pitch attitude of level flight with this balance [rad], which the pitch damper holds.
    pub level_pitch_rad: f64,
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
    /// How far the centre of gravity lies ahead of the registered design's [m] (negative: behind it).
    /// [`Self::with_design`] sets it, with everything on the card that is measured from it.
    pub cg_forward_m: f64,
    /// Area of the elevator's two planes together [m^2].
    pub elevator_area_m2: f64,
    /// How far the wing tips hang below the middle [m] (negative: above it).
    pub wing_droop_m: f64,
    /// The most the wing-warping control twists the wing tips, either way [rad].
    pub warp_stop_rad: f64,
    /// Airspeed of level flight with this design [m/s].
    pub level_speed_mps: f64,
    /// Initial pitch rate [rad/s] (+nose-up).
    pub initial_pitch_rate_rad_s: f64,
}

/// The farthest [`FlyerDynamicCard::with_cg_forward`] moves the centre of gravity, either way [m]: a quarter of the
/// wing chord.
pub const MAX_CG_SHIFT_M: f64 = 0.5;
/// The strongest engine [`FlyerDynamicCard::with_engine_power`] takes [W]: 25 hp, twice the Wrights' and a little.
pub const MAX_ENGINE_POWER_W: f64 = 18_642.0;
/// Droop of the 1903 wing tips below the middle [m]: 10 in (`data/wright-flyer/flyer-reference.json`,
/// `anhedral_droop_m`).
pub const WING_DROOP_1903_M: f64 = 0.254;
/// Travel of the 1903 wing warping [rad]: 8.5 deg (AIAA 2004-0211).
pub const WARP_STOP_1903_RAD: f64 = 0.148;

/// The Wrights' aircraft the engine flies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flyer {
    /// The aircraft of 17 December 1903.
    Of1903,
    /// The Flyer III as it flew in the autumn of 1905, rebuilt after the crash of 14 July: a larger elevator farther
    /// ahead, a larger rudder farther behind, level wings and more power.
    Of1905,
}

impl Flyer {
    /// The aircraft of a year.
    #[must_use]
    pub fn of_year(year: f64) -> Option<Self> {
        [Self::Of1903, Self::Of1905]
            .into_iter()
            .find(|flyer| flyer.year() == year)
    }

    /// Its year.
    #[must_use]
    pub const fn year(self) -> f64 {
        match self {
            Self::Of1903 => 1903.0,
            Self::Of1905 => 1905.0,
        }
    }

    /// The aircraft as the Wrights flew it.
    #[must_use]
    pub fn design(self) -> FlyerDesign {
        let built = self.as_built();
        FlyerDesign {
            cg_forward_m: 0.0,
            elevator_area_m2: 2.0 * built.canard_span_m * built.canard_chord_m,
            wing_droop_m: match self {
                Self::Of1903 => WING_DROOP_1903_M,
                Self::Of1905 => 0.0,
            },
            engine_power_w: built.shaft_drive.rated_power_w(),
            warp_stop_rad: WARP_STOP_1903_RAD,
        }
    }

    /// Where the propellers turn: ahead of the leading edge of the lower wing and above it, with level skids, and to
    /// either side [m]. Read off the three-views in AIAA 2004-0211.
    const fn propellers_at_m(self) -> [f64; 3] {
        match self {
            Self::Of1903 => [-2.14, 1.02, 1.59],
            Self::Of1905 => [-2.14, 0.90, 1.54],
        }
    }

    /// Angle between the wing chord and the skid runners [deg]. For 1905 it is read off the Library of Congress side
    /// view reprinted in AIAA 2004-0211, where the lower wing's chord falls 29 in 321.
    const fn chord_to_skids_deg(self) -> f64 {
        match self {
            Self::Of1903 => FLYER_CHORD_TO_SKIDS_DEG,
            Self::Of1905 => 5.2,
        }
    }

    /// A place that a drawing with level skids has `ahead_m` of the leading edge of the lower wing and `above_m` over
    /// it, on the design's axes, which lie along and square to the wing chord: forwards and downwards [m].
    fn on_chord_axes(self, ahead_m: f64, above_m: f64) -> [f64; 2] {
        let (up, along) = det::sin_cos(self.chord_to_skids_deg().to_radians());
        [
            ahead_m * along + above_m * up,
            ahead_m * up - above_m * along,
        ]
    }

    /// The library's 1903 design with what is known better here, or made into the aircraft of 1905.
    fn as_built(self) -> OpenLoopDesign {
        let mut design = wright_openloop_v1();
        design.rotor = propeller_1903(design.rotor.radius_m);
        if self == Self::Of1905 {
            // AIAA 2004-0211: span 40.5 ft, the chord of 1903; centre of gravity 12.8 % of the chord behind the
            // leading edge (Papachristodoulou and Culick); 710 lb empty. The pilot is that of 1903, 145 lb. The
            // height of the centre of gravity is not published and stays that of 1903.
            design.wing_span_m = 12.344;
            design.cg_m[0] = -0.128 * design.wing_chord_m;
            design.gross_mass_kg = 855.0 * 0.453_592_37;
            // "6 ft separation" (<https://wright-brothers.org>, Flyer III); the side view has 1.76 m.
            design.wing_gap_m = 1.83;
            // 15.6 ft of span and 83 ft^2. The chord is what gives that area to rectangular planes; the real ones
            // were 3.1 ft deep with rounded ends.
            design.canard_span_m = 4.755;
            design.canard_chord_m = 0.811;
            // 21 hp at 1400 rpm, two propellers of 8 ft at 490 rpm (<https://wright-brothers.org>, Flyer III), which
            // the chains of 1903 give within a hundredth. The blade's widths and angles in 1905 are not published:
            // these are Wilbur's of 1903.
            design.rotor = propeller_1903(4.0 * 0.3048);
            design.shaft_drive = ShaftDrive::new(
                21.0 * 745.7,
                1400.0 / 60.0 * core::f64::consts::TAU,
                23.0 / 8.0,
                1.0,
                0.0,
            )
            .expect("a finite positive drive");
            for disk in &mut design.disks {
                disk.omega_rad_s = design.shaft_drive.rated_prop_speed_rad_s();
            }
        }
        let [ahead_m, above_m, aside_m] = self.propellers_at_m();
        let [ahead_m, below_m] = self.on_chord_axes(ahead_m, above_m);
        for (disk, side) in design.disks.iter_mut().zip([-1.0, 1.0]) {
            disk.center_m = [ahead_m, side * aside_m, below_m];
        }
        let (ahead_m, above_m) = match self {
            Self::Of1903 => (CANARD_AHEAD_M, CANARD_ABOVE_M),
            // 11.7 ft (AIAA 2004-0211; the side view has 3.51 m), and 2.95 ft between the planes (AIAA 2003-0097; the
            // side view has them at 0.475 and 1.345 m).
            Self::Of1905 => (3.57, [0.46, 1.36]),
        };
        let [middle_m, _] = self.on_chord_axes(ahead_m, 0.5 * (above_m[0] + above_m[1]));
        design.canard_x_le_m = middle_m + 0.25 * design.canard_chord_m;
        design.canard_z_m = above_m.map(|above_m| self.on_chord_axes(ahead_m, above_m)[1]);
        design
    }

    /// Its level flight at full throttle in the December 17 air, out of ground effect. It is a property of the
    /// design, so it is solved once per process.
    fn level(self) -> LevelFlight {
        static LEVEL: [LazyLock<LevelFlight>; 2] = [
            LazyLock::new(|| {
                Flyer::Of1903.level_near(LevelFlight {
                    speed_mps: 12.2,
                    alpha_rad: 0.097,
                    canard_rad: -0.07,
                    omega_prop_rad_s: 37.3,
                })
            }),
            LazyLock::new(|| {
                Flyer::Of1905.level_near(LevelFlight {
                    speed_mps: 15.3,
                    alpha_rad: 0.04,
                    canard_rad: 0.0,
                    omega_prop_rad_s: 49.0,
                })
            }),
        ];
        *LEVEL[match self {
            Self::Of1903 => 0,
            Self::Of1905 => 1,
        }]
    }

    fn level_near(self, guess: LevelFlight) -> LevelFlight {
        guess
            .solve(&FlyerDynamicCard::dec17_with(self, guess))
            .expect("the Wrights' aircraft holds its height on its own engine")
    }
}

/// What may be changed about a [`Flyer`]. [`Self::of_1903`] is the aircraft of 17 December 1903.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlyerDesign {
    /// Centre of gravity ahead of the registered place [m] (negative: behind it).
    pub cg_forward_m: f64,
    /// Area of the elevator's two planes together [m^2]. The planes keep their proportions and their quarter chord
    /// keeps its place; the weight and the drag of a larger frame are not counted.
    pub elevator_area_m2: f64,
    /// How far the wing tips hang below the middle [m] (negative: above it).
    pub wing_droop_m: f64,
    /// Engine power at its rated speed [W].
    pub engine_power_w: f64,
    /// The most the warping control twists the wing tips, either way [rad].
    pub warp_stop_rad: f64,
}

/// One value of a [`FlyerDesign`] with the limits the engine takes it in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DesignRange {
    /// Its field of [`FlyerDesign`].
    pub name: &'static str,
    /// Its unit.
    pub unit: &'static str,
    /// The value the Wrights' aircraft had.
    pub registered: f64,
    /// Least and most.
    pub limits: [f64; 2],
    /// Where that value comes from.
    pub source: &'static str,
}

impl FlyerDesign {
    /// The aircraft of 17 December 1903.
    #[must_use]
    pub fn of_1903() -> Self {
        Flyer::Of1903.design()
    }

    /// Its values, in the order of [`Self::ranges`].
    #[must_use]
    pub const fn values(self) -> [f64; 5] {
        [
            self.cg_forward_m,
            self.elevator_area_m2,
            self.wing_droop_m,
            self.engine_power_w,
            self.warp_stop_rad,
        ]
    }

    /// The design with these values, in the order of [`Self::ranges`].
    #[must_use]
    pub const fn from_values(v: [f64; 5]) -> Self {
        Self {
            cg_forward_m: v[0],
            elevator_area_m2: v[1],
            wing_droop_m: v[2],
            engine_power_w: v[3],
            warp_stop_rad: v[4],
        }
    }

    /// Each value's unit, limits and source for one of the Wrights' aircraft. The limits are where a visitor may go,
    /// not where the aircraft still flies: a design inside them that holds no level flight is refused by
    /// [`FlyerDynamicCard::with_design`].
    #[must_use]
    pub fn ranges(flyer: Flyer) -> [DesignRange; 5] {
        let [cg, elevator, droop, power, warp] = flyer.design().values();
        let in_1903 = flyer == Flyer::Of1903;
        [
            DesignRange {
                name: "cg_forward_m",
                unit: "m",
                registered: cg,
                limits: [-MAX_CG_SHIFT_M, MAX_CG_SHIFT_M],
                source: if in_1903 {
                    "estimated at 30 % of the chord behind the leading edge; Papachristodoulou and Culick give \
                     29.7 % (AIAA 2004-0211)"
                } else {
                    "12.8 % of the chord behind the leading edge: Papachristodoulou and Culick (AIAA 2004-0211)"
                },
            },
            DesignRange {
                name: "elevator_area_m2",
                unit: "m^2",
                registered: elevator,
                limits: [2.0, 9.0],
                source: if in_1903 {
                    "48 ft^2 (AIAA 2004-0211)"
                } else {
                    "83 ft^2 (AIAA 2004-0211)"
                },
            },
            DesignRange {
                name: "wing_droop_m",
                unit: "m",
                registered: droop,
                limits: [-0.6, 0.6],
                source: if in_1903 {
                    "10 in (wright-brothers.org)"
                } else {
                    "none (AIAA 2004-0211)"
                },
            },
            DesignRange {
                name: "engine_power_w",
                unit: "W",
                registered: power,
                limits: [5_000.0, MAX_ENGINE_POWER_W],
                source: if in_1903 {
                    "12 hp once hot (wright-brothers.org, NASM)"
                } else {
                    "21 hp at 1400 rpm (wright-brothers.org)"
                },
            },
            DesignRange {
                name: "warp_stop_rad",
                unit: "rad",
                registered: warp,
                limits: [0.0, 0.26],
                source: "8.5 deg (AIAA 2004-0211)",
            },
        ]
    }

    /// # Errors
    /// [`FlyerSystemError::InvalidCard`] naming the value outside its limits, and them.
    fn admit(self) -> Result<Self, FlyerSystemError> {
        // The limits are the same for every aircraft.
        for (range, v) in Self::ranges(Flyer::Of1903).iter().zip(self.values()) {
            let [low, high] = range.limits;
            if !(low..=high).contains(&v) {
                return Err(FlyerSystemError::InvalidCard(format!(
                    "{} must lie between {low} and {high} {}, not {v}",
                    range.name, range.unit
                )));
            }
        }
        Ok(self)
    }
}

/// How the aircraft moves in pitch from its level flight when nobody touches the controls, linearized from the
/// system that flies, out of ground effect, the elevator and the propellers' speed held.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PitchStability {
    /// How far the neutral point lies behind the centre of gravity, over the wing chord. Below zero the aircraft
    /// turns away from its flight path by itself.
    pub static_margin: f64,
    /// Rate at which its fastest-growing motion grows [1/s]; below zero every motion dies away.
    pub growth_per_s: f64,
    /// How fast that motion swings [rad/s]; zero when it only runs away.
    pub swing_rad_s: f64,
}

/// The 1903 propeller by Wilbur Wright's own method. He set every part of the blade 7 deg steeper than the air meets
/// it at his design point: 24 mph, 330 rpm and air drawn in 7.7 ft/s faster. That is 27 deg at four fifths of the
/// radius (notebook H, pp. 8-10, as worked through by R. Boucher, "Wright propellers"). The blade widens from 2 in at
/// the hub to 8 in at the tip (<https://wright-brothers.org>, 1903 Propellers). No measured table of the 1903 blade is
/// published; NASA's 1911 blade has 26.5 deg at four fifths (NTRS 20020080869).
fn propeller_1903(radius_m: f64) -> Rotor {
    const INCH: f64 = 0.0254;
    let mut rotor = wright_rotor_v1();
    rotor.radius_m = radius_m;
    let through_mps = 24.0 * 0.447_04 + 7.7 * 0.3048;
    let omega = 330.0 / 60.0 * core::f64::consts::TAU;
    for station in &mut rotor.stations {
        let r_m = station.r_over_r * rotor.radius_m;
        station.beta_rad = det::atan2(through_mps, omega * r_m) + 7.0_f64.to_radians();
        station.chord_m = (2.0 + 6.0 * station.r_over_r) * INCH;
    }
    rotor
}

/// How far the launch truck holds the skids off the ground [m]: "a small truck which held the machine about 8 inches
/// off the ground" (National Park Service, Historical Handbook 34, 1961, "The Powered Machine, 1903").
const TRUCK_HOLDS_SKIDS_M: f64 = 8.0 * 0.0254;

/// The canard's quarter chord ahead of the leading edge of the lower wing, along the skid rail [m]: 7.32 ft
/// (AIAA 2004-0211). The Library of Congress three-view reprinted there has 2.22 m.
const CANARD_AHEAD_M: f64 = 2.23;
/// The canard's lower and upper plane above that edge, square to the skid rail [m]. Read off the same three-view (0.28
/// and 0.87) and Figure 11 of Culick and Jex 1984 (0.25 and 0.91).
const CANARD_ABOVE_M: [f64; 2] = [0.26, 0.89];

/// The aircraft of `card` with its centre of gravity and its elevator area. The library's 1903 design still has the
/// canard 0.5 m too far forward and under the lower wing instead of over it; [`Flyer::as_built`] puts it where the
/// drawings have it. The wings' droop is [`build_flyer_surface_geometry`]'s.
pub(crate) fn design_of(card: &FlyerDynamicCard) -> OpenLoopDesign {
    let mut design = card.flyer.as_built();
    design.cg_m[0] += card.cg_forward_m;
    let built_m2 = 2.0 * design.canard_span_m * design.canard_chord_m;
    if card.elevator_area_m2 != built_m2 {
        let larger = det::sqrt(card.elevator_area_m2 / built_m2);
        let quarter_chord_m = design.canard_x_le_m - 0.25 * design.canard_chord_m;
        design.canard_span_m *= larger;
        design.canard_chord_m *= larger;
        design.canard_x_le_m = quarter_chord_m + 0.25 * design.canard_chord_m;
    }
    design
}

/// Kitty Hawk 17 December 1903 station air state (`data/wright-flyer/air-state-v1.json`):
/// 34 F (`274.3 K`), 30.1 inHg (`101,900 Pa`), `RH = 0.0` (dry-air record; `rho = 1.2942 kg/m^3`).
pub const DEC17_TEMP_K: f64 = 274.3;
/// Kitty Hawk 17 December 1903 station barometric pressure [Pa] (`30.1 inHg`).
pub const DEC17_PRESSURE_PA: f64 = 101_900.0;
/// Huffman Prairie 1904 declared summer temperature [K].
pub const HUFFMAN_TEMP_K: f64 = 294.0;
/// Huffman Prairie 1904 standard USSA-1976 pressure at 815 ft (`248.4 m`) [Pa].
pub const HUFFMAN_PRESSURE_PA: f64 = 98_376.0;

impl FlyerDynamicCard {
    /// Sourced 1903-12-17 Kitty Hawk first-flight configuration:
    /// 60 ft (`18.288 m`) launch monorail, 21 mph (`9.38784 m/s`) steady headwind as read at the site,
    /// cold sea-level air (`274.3 K` / `34 F`, `101,900 Pa` / `30.1 inHg`, `RH = 0.0` -> `1.2942 kg/m^3`),
    /// full engine throttle, no catapult.
    #[must_use]
    pub fn kitty_hawk_dec17_1903() -> Self {
        Self::kitty_hawk_dec17(Flyer::Of1903)
    }

    /// The conditions of [`Self::kitty_hawk_dec17_1903`] with `flyer` on the rail.
    #[must_use]
    pub fn kitty_hawk_dec17(flyer: Flyer) -> Self {
        Self::dec17_with(flyer, flyer.level())
    }

    /// The December 17 launch, its canard and propellers set for this level flight.
    fn dec17_with(flyer: Flyer, level: LevelFlight) -> Self {
        let as_flown = flyer.design();
        let [rudder_arm_m, rudder_z_center_m] = flyer.on_chord_axes(-3.56, 0.63);
        let mut card = Self {
            flyer,
            mass_kg: flyer.as_built().gross_mass_kg,
            ixx_kg_m2: fs_flyer::PUBLISHED_IXX_KGM2,
            iyy_kg_m2: fs_flyer::PUBLISHED_IYY_KGM2,
            izz_kg_m2: fs_flyer::PUBLISHED_IZZ_KGM2,
            engine_power_w: as_flown.engine_power_w,
            prop_inertia_total_kg_m2: 2.90,
            rho_kg_m3: GasState::try_new_moist_air(DEC17_TEMP_K, DEC17_PRESSURE_PA, 0.0)
                .expect("Dec-17 air state admits")
                .density,
            ambient_temp_k: DEC17_TEMP_K,
            ambient_pressure_pa: DEC17_PRESSURE_PA,
            relative_humidity: 0.0,
            // 21 mph, read at the site: "all against twenty one mile wind" (the brothers' telegram), "a little over 20
            // miles (corrected)" (Orville's diary). The Weather Bureau's station in the town read 27.
            wind_world_mps: [-9.387_84, 0.0, 0.0],
            rail_length_m: 18.288, // 60 ft rail
            rail_cg_height_m: 0.0, // set below, from the skids
            rail_rest_pitch_rad: flyer.chord_to_skids_deg().to_radians(),
            rail_mu: RAIL_MU,
            rail_point_stiffness_n_per_m: 60_000.0,
            rail_point_damping_n_s_per_m: 3_500.0,
            // The runners are 0.48 m under the leading edge of the lower wing on the side view in AIAA 2004-0211,
            // and "four feet, eight inches apart" (Historical Handbook 34).
            skid_drop_m: 1.04,
            skid_half_track_m: 0.711,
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
            rudder_arm_m,
            rudder_z_center_m,
            rudder_half_spacing_m: 0.22,
            induced_yaw_nm_per_rad_at_ref_q: -42.0,
            low_speed_rot_damping_m4: [45.0, 22.0, 55.0],
            initial_pos_world_m: [0.0; 3], // set below, on the truck
            initial_vel_world_mps: [0.0, 0.0, 0.0],
            initial_pitch_rad: flyer.chord_to_skids_deg().to_radians(),
            level_pitch_rad: level.alpha_rad,
            initial_omega_prop_rad_s: level.omega_prop_rad_s,
            initial_canard_rad: level.canard_rad,
            initial_throttle: 1.0,
            start_airborne: false,
            ground_effect: true,
            gusts: None,
            cg_forward_m: as_flown.cg_forward_m,
            elevator_area_m2: as_flown.elevator_area_m2,
            wing_droop_m: as_flown.wing_droop_m,
            warp_stop_rad: as_flown.warp_stop_rad,
            level_speed_mps: level.speed_mps,
            initial_pitch_rate_rad_s: 0.0,
        };
        if flyer == Flyer::Of1905 {
            // 1,331, 563 and 1,645 slug ft^2 (AIAA 2004-0211): the values of 1903 with the elevator's and the
            // rudder's share exchanged.
            [card.ixx_kg_m2, card.iyy_kg_m2, card.izz_kg_m2] =
                [1331.0, 563.0, 1645.0].map(|slug_ft2| slug_ft2 * 1.355_817_9);
            // +-15 deg on the blueprints (AIAA 2004-0211).
            card.canard_stop_rad = 15.0_f64.to_radians();
            // 34.8 ft^2, 2.5 ft deep (AIAA 2004-0211). The place is read off the side view, the spacing off the plan.
            card.rudder_area_m2 = 3.233;
            card.rudder_chord_m = 0.762;
            [card.rudder_arm_m, card.rudder_z_center_m] = flyer.on_chord_axes(-4.16, 1.04);
            card.rudder_half_spacing_m = 0.30;
            // In 1905 the rudder had a handle of its own, +-15 deg (AIAA 2004-0211). This engine has no such control:
            // the rudder goes with the warping, full with full, as a pilot's two hands would move in a plain turn.
            card.rudder_warp_slaving_ratio = 15.0 / 8.5;
            // The runners off the side view: 0.57 m under the leading edge, level from 0.86 m ahead of it to 2.20 m
            // behind. The truck is that of 1903.
            card.skid_drop_m = 1.15;
            card.skid_front_x_m = 1.06;
            card.skid_rear_x_m = -2.00;
            card.skid_half_track_m = 0.86;
        }
        // The skids lie level on the truck.
        card.rail_cg_height_m =
            TRUCK_HOLDS_SKIDS_M + card.skid_drop_m * det::cos(card.rail_rest_pitch_rad);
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
        Self::huffman_catapult(Flyer::Of1903)
    }

    /// The conditions of [`Self::huffman_1904_catapult`] with `flyer` on the rail.
    #[must_use]
    pub fn huffman_catapult(flyer: Flyer) -> Self {
        let mut card = Self::kitty_hawk_dec17(flyer);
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
        card.initial_pos_world_m = [0.0, 0.0, -(card.skid_drop_m + initial_clearance_m)];
        card.initial_vel_world_mps = [initial_vx_mps, 0.0, 0.0];
        card.initial_omega_prop_rad_s = 0.0;
        card.initial_canard_rad = 0.0;
        card.initial_throttle = 0.0;
        card.start_airborne = true;
        card
    }

    /// A start in the air, 15 m up in level flight, still air and the engine at full throttle.
    #[must_use]
    pub fn airborne_trim_cruise(rudder_linked: bool) -> Self {
        let mut card = Self::airborne_level(Flyer::Of1903);
        card.rudder_linked = rudder_linked;
        card
    }

    /// The conditions of [`Self::airborne_trim_cruise`] for `flyer`, its rudder linked to the warping.
    #[must_use]
    pub fn airborne_level(flyer: Flyer) -> Self {
        let mut card = Self::kitty_hawk_dec17(flyer);
        card.wind_world_mps = [0.0, 0.0, 0.0];
        card.catapult = None;
        card.initial_pos_world_m = [0.0, 0.0, -15.0];
        card.initial_vel_world_mps = [card.level_speed_mps, 0.0, 0.0];
        card.initial_pitch_rad = card.level_pitch_rad;
        card.initial_throttle = 1.0;
        card.start_airborne = true;
        card
    }

    /// What was changed about this aircraft.
    #[must_use]
    pub const fn design(&self) -> FlyerDesign {
        FlyerDesign {
            cg_forward_m: self.cg_forward_m,
            elevator_area_m2: self.elevator_area_m2,
            wing_droop_m: self.wing_droop_m,
            engine_power_w: self.engine_power_w,
            warp_stop_rad: self.warp_stop_rad,
        }
    }

    fn set_design(&mut self, to: FlyerDesign) {
        self.cg_forward_m = to.cg_forward_m;
        self.elevator_area_m2 = to.elevator_area_m2;
        self.wing_droop_m = to.wing_droop_m;
        self.engine_power_w = to.engine_power_w;
        self.warp_stop_rad = to.warp_stop_rad;
    }

    /// The same launch with the centre of gravity `cg_forward_m` ahead of the registered place, as a pilot lying
    /// farther forward or ballast in the nose would put it ([`Self::with_design`]).
    ///
    /// # Errors
    /// [`FlyerSystemError::InvalidCard`] past [`MAX_CG_SHIFT_M`], or where the canard cannot balance the aircraft: the
    /// 1903 machine's stalls first when the centre of gravity goes 0.137 m forward, the 1905 machine's beyond 0.18 m.
    pub fn with_cg_forward(self, cg_forward_m: f64) -> Result<Self, FlyerSystemError> {
        let design = self.design();
        self.with_design(FlyerDesign {
            cg_forward_m,
            ..design
        })
    }

    /// The same launch with an engine of `engine_power_w` at its rated speed ([`Self::with_design`]).
    ///
    /// # Errors
    /// [`FlyerSystemError::InvalidCard`] outside its limits, or where the power holds no level flight.
    pub fn with_engine_power(self, engine_power_w: f64) -> Result<Self, FlyerSystemError> {
        let design = self.design();
        self.with_design(FlyerDesign {
            engine_power_w,
            ..design
        })
    }

    /// The same launch with the aircraft changed to `design` and trimmed again for it: the canard's rest, the pitch
    /// the damper holds, the propeller speed and, for a start in the air, the pitch and the airspeed are those of its
    /// level flight. The mass and the inertia stay the card's: what was moved or enlarged is not described.
    ///
    /// # Errors
    /// [`FlyerSystemError::InvalidCard`] for a value outside its limits ([`FlyerDesign::ranges`]), or a design that
    /// holds no level flight.
    pub fn with_design(mut self, design: FlyerDesign) -> Result<Self, FlyerSystemError> {
        let design = design.admit()?;
        let was = self.design();
        if design == was {
            return Ok(self);
        }
        // From the aircraft as the Wrights flew it in short steps, each one starting where the last one flew level.
        let mut level = self.flyer.level();
        let from = self.flyer.design().values();
        let to = design.values();
        // How far each value may go in one step; the warping stop has no part in level flight.
        let stride = [0.1, 0.5, 0.2, 800.0, f64::INFINITY];
        let steps = (0..to.len())
            .map(|k| (to[k] - from[k]).abs() / stride[k])
            .fold(0.0_f64, f64::max)
            .ceil();
        for step in 1..=steps as u32 {
            let part = f64::from(step) / steps;
            let mut card = Self::dec17_with(self.flyer, level);
            card.set_design(FlyerDesign::from_values(core::array::from_fn(|k| {
                from[k] + (to[k] - from[k]) * part
            })));
            level = level.solve(&card)?;
        }
        let shift = design.cg_forward_m - was.cg_forward_m;
        self.set_design(design);
        // The weight moves along the wing chord, which stands at an angle to the skids and the rail.
        let (up, along) = det::sin_cos(self.rail_rest_pitch_rad);
        self.skid_front_x_m -= shift / along;
        self.skid_rear_x_m -= shift / along;
        self.skid_drop_m += shift * up / along;
        self.rail_cg_height_m += shift * up;
        self.level_speed_mps = level.speed_mps;
        self.level_pitch_rad = level.alpha_rad;
        self.initial_canard_rad = level.canard_rad;
        self.initial_omega_prop_rad_s = level.omega_prop_rad_s;
        if self.start_airborne {
            self.initial_pitch_rad = level.alpha_rad;
            self.initial_vel_world_mps = [level.speed_mps, 0.0, 0.0];
        } else {
            self.initial_pos_world_m[2] -= shift * up;
        }
        Ok(self)
    }

    /// How this aircraft moves in pitch from its level flight, hands off.
    ///
    /// # Errors
    /// Whatever the aircraft's own system refuses near that flight.
    pub fn pitch_stability(&self) -> Result<PitchStability, FlyerSystemError> {
        let level = LevelFlight {
            speed_mps: self.level_speed_mps,
            alpha_rad: self.level_pitch_rad,
            canard_rad: self.initial_canard_rad,
            omega_prop_rad_s: self.initial_omega_prop_rad_s,
        };
        // The motion is described by the velocity along the ground and downwards, the pitch rate and the pitch.
        let at = [level.speed_mps, 0.0, 0.0, level.alpha_rad];
        let mut a = [[0.0_f64; 4]; 4];
        for (k, h) in [1.0e-3, 1.0e-3, 1.0e-4, 1.0e-4].into_iter().enumerate() {
            let shifted = |by: f64| {
                let mut x = at;
                x[k] += by;
                level.rates(self, x)
            };
            let (above, below) = (shifted(h)?, shifted(-h)?);
            for i in 0..3 {
                a[i][k] = (above[i] - below[i]) / (2.0 * h);
            }
        }
        a[3][2] = 1.0;
        // Turning the aircraft in its flight path adds to the angle of attack alone: what that does to the pitch
        // over what it does to the lift is the neutral point's distance from the centre of gravity.
        let moment = self.iyy_kg_m2 * a[2][3];
        let lift = -self.mass_kg * a[1][3];
        let fastest = eig4(&a)
            .into_iter()
            .max_by(|p, q| p.re.total_cmp(&q.re))
            .expect("four of them");
        Ok(PitchStability {
            static_margin: -moment / lift / design_of(self).wing_chord_m,
            growth_per_s: fastest.re,
            swing_rad_s: fastest.im.abs(),
        })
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
            ("engine_power_w", self.engine_power_w),
            ("skid_drop_m", self.skid_drop_m),
            ("skid_half_track_m", self.skid_half_track_m),
            ("sand_stiffness_n_per_m", self.sand_stiffness_n_per_m),
            ("friction_v_reg_mps", self.friction_v_reg_mps),
            ("canard_stop_rad", self.canard_stop_rad),
            ("rudder_area_m2", self.rudder_area_m2),
            ("rudder_chord_m", self.rudder_chord_m),
            ("rudder_half_spacing_m", self.rudder_half_spacing_m),
            ("elevator_area_m2", self.elevator_area_m2),
            ("level_speed_mps", self.level_speed_mps),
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
            ("warp_stop_rad", self.warp_stop_rad),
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
            || !self.level_pitch_rad.is_finite()
            || !self.initial_pitch_rate_rad_s.is_finite()
            || !self.wing_droop_m.is_finite()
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
        let spin = Vec3::new(0.0, self.iyy_kg_m2 * self.initial_pitch_rate_rad_s, 0.0);
        RigidBodyState::new(pose, p_world, spin)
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
    if card.wing_droop_m != 0.0 {
        // The tips hang in proportion to their distance from the middle, as AIAA 2004-0211 models it. Each panel
        // tilts with its edge, across the span only.
        let slope = card.wing_droop_m / (0.5 * design.wing_span_m);
        for p in &mut panels {
            if !matches!(p.surface, SurfaceId::WingLower | SurfaceId::WingUpper) {
                continue;
            }
            p.a[2] += slope * p.a[1].abs();
            p.b[2] += slope * p.b[1].abs();
            p.ctrl[2] = 0.5 * (p.a[2] + p.b[2]);
            let (dy, dz) = (p.b[1] - p.a[1], p.b[2] - p.a[2]);
            let along = det::sqrt(dy * dy + dz * dz);
            p.normal = [0.0, dz / along, -dy / along];
            p.width_m = along;
        }
    }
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

pub(crate) fn build_flyer_lifting_surface_for_coupling(
    card: &FlyerDynamicCard,
    design: &OpenLoopDesign,
    coupling: SlipstreamCoupling,
) -> Result<
    (
        LiftingSurfaceComponent<FlyerSectionMux>,
        Vec<Panel>,
        Vec<StripSpec>,
        usize,
    ),
    FlyerSystemError,
> {
    build_surfaces_with(card, design, coupling, FLYER_SECTION)
}

pub(crate) fn build_flyer_wing_canard_section(
    design: &OpenLoopDesign,
    section: FlyerSection,
) -> Result<ThinAirfoilSection, FlyerSystemError> {
    let camber = ThinCamber::from_mean_line(MeanLine::NacaFourDigit {
        max_camber: design.camber_ratio,
        max_camber_pos: section.crest,
    })
    .map_err(|e| FlyerSystemError::AeroRefusal(format!("{}: {}", e.code, e.message)))?;
    Ok(ThinAirfoilSection {
        camber,
        cd0: design.cd0_wing,
        cd_alpha2: 0.0,
        alpha_cd_min_rad: camber.smooth_entry_rad,
        include_cm: true,
        stall_turn_rad: Some(section.stall_turn_rad),
        max_abs_alpha_rad: SECTION_MAX_ALPHA_RAD,
        // Attached lifting-line validity lower bound Re_c >= 1e4 (Lissaman 1983,
        // Annu. Rev. Fluid Mech. 15:223; matches SAND80-2114 airfoil pack); below this,
        // `LowSpeedClosure::SeparatedFlatPlate` handles quiescent/separated strips without
        // putting near-stationary unwashed strips into the inviscid Kutta-Joukowski solve.
        re_domain: (1.0e4, 5.0e7),
    })
}

/// The aircraft's lifting surfaces with a section of the caller's choice.
pub(crate) fn build_surfaces_with(
    card: &FlyerDynamicCard,
    design: &OpenLoopDesign,
    coupling: SlipstreamCoupling,
    section: FlyerSection,
) -> Result<(LiftingSurfaceComponent<FlyerSectionMux>, Vec<Panel>, Vec<StripSpec>, usize), FlyerSystemError> {
    let gas = card.air_state()?;
    let (panels, strips, rudder_strip_start) = build_flyer_surface_geometry(design, card);
    let (mut generic_surfaces, mut generic_panels) = generic_from_legacy_panels(&panels);
    // The two rudder vanes stand side by side: each is an outside flow to the other.
    let right_vane = generic_surfaces.len();
    generic_surfaces.push(GenericSurface::new(right_vane, "vertical_right"));
    let vane_strips = (strips.len() - rudder_strip_start) / 2;
    for strip in &strips[rudder_strip_start + vane_strips..] {
        for &panel in &strip.panel_indices {
            generic_panels[panel].surface_index = right_vane;
        }
    }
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
    cfg.induced_angle = InducedAngle::Exact;
    cfg.world_ground = card.ground_effect.then_some(WorldGroundPlane {
        normal_world: [0.0, 0.0, 1.0],
        offset_world_m: 0.0,
        certificate_slope: 0.0,
        certificate_rms_m: 0.0,
        clearance_floor_m: GROUND_CLEARANCE_FLOOR_M,
        clearance_band_m: GROUND_CLEARANCE_BAND_M,
    });

    let wing_canard = build_flyer_wing_canard_section(design, section)?;
    let section = FlyerSectionMux {
        wing_canard,
        rudder: ThinAirfoilSection {
            camber: ThinCamber::parabolic(0.0),
            alpha_cd_min_rad: 0.0,
            ..wing_canard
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
        let cda_eff_m2 = base_cda
            + base_cda * design.ledger.unresolved_interference_frac
            + UNLISTED_DRAG_AREA_M2;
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

    /// The drag area of everything that does not lift, interference included [m^2].
    pub(crate) fn cda_m2(&self) -> f64 {
        self.cda_eff_m2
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
    boundary_wind: Rc<RefCell<Option<BoundaryLayerWindRuntime>>>,
    cg_pos_world: Rc<Cell<[f64; 3]>>,
    eff_wind: Rc<Cell<[f64; 3]>>,
) -> Box<dyn Fn(f64, f64, &mut [f64])> {
    Box::new(move |t0, dt, out| {
        let mut bw_borrow = boundary_wind.borrow_mut();
        let w = if let Some(bw) = bw_borrow.as_mut() {
            match bw.sample_at(cg_pos_world.get(), t0 + 0.5 * dt) {
                Ok(sampled) => sampled,
                Err(_) => [f64::NAN; 3],
            }
        } else {
            let base = ctrl.borrow().wind_world_mps;
            if let Some(committed) = gusts.borrow().as_ref() {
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
            }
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
    /// Launch-truck pads that have run off the end of the rail, in the order of `rail_truck_points`. The end is a
    /// step down: a pad past it hangs below the running surface, and sliding back does not put it on the rail again.
    pub pads_past_end: [bool; 4],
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
    /// Diagnostic: instantaneous total wingtip sand normal force [N] (zero when strikes disabled).
    pub wingtip_normal_n: f64,
    /// Diagnostic: instantaneous total wingtip sand friction magnitude [N].
    pub wingtip_friction_n: f64,
    /// Diagnostic: instantaneous total canard sand normal force [N].
    pub canard_normal_n: f64,
    /// Diagnostic: instantaneous total canard sand friction magnitude [N].
    pub canard_friction_n: f64,
    /// Diagnostic: instantaneous yawing moment generated by wingtip/canard sand contact [N*m].
    pub strike_yaw_moment_nm: f64,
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
            pads_past_end: [false; 4],
            on_rail: !card.start_airborne,
            skid_in_contact: false,
            rail_normal_n: 0.0,
            skid_normal_n: 0.0,
            skid_friction_n: 0.0,
            peak_skid_normal_n: 0.0,
            peak_skid_penetration_m: 0.0,
            sliding_distance_m: 0.0,
            wingtip_normal_n: 0.0,
            wingtip_friction_n: 0.0,
            canard_normal_n: 0.0,
            canard_friction_n: 0.0,
            strike_yaw_moment_nm: 0.0,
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
            for (r_body, past_end) in rail_truck_points(card).into_iter().zip(self.pads_past_end) {
                if past_end {
                    continue;
                }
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

/// 4 ash-skid contact point body-frame offsets from CG (FRD: +x forward, +y right, +z down). The skids lie along the
/// launch rail, so the wing chord stands at `rail_rest_pitch_rad` to them.
fn skid_contact_points(card: &FlyerDynamicCard) -> [[f64; 3]; 4] {
    let (s, c) = (
        det::sin(card.rail_rest_pitch_rad),
        det::cos(card.rail_rest_pitch_rad),
    );
    let at = |x: f64, side: f64| {
        [
            c * x,
            side * card.skid_half_track_m,
            card.skid_drop_m + s * x,
        ]
    };
    [
        at(card.skid_front_x_m, -1.0),
        at(card.skid_front_x_m, 1.0),
        at(card.skid_rear_x_m, -1.0),
        at(card.skid_rear_x_m, 1.0),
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
    // The truck carries the same places of the airframe wherever its centre of gravity is.
    pads.map(|[lx, ly]| {
        let lx = lx - card.cg_forward_m;
        [c * lx, ly, -s * lx]
    })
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
const RAIL_HOLD_WIRE_K_N_PER_M: f64 = 60_000.0;
const RAIL_HOLD_WIRE_C_N_S_PER_M: f64 = 4_000.0;

#[derive(Debug, Clone)]
pub struct FlyerRailSkidContactComponent {
    card: FlyerDynamicCard,
    ports: [PortSpec; 3],
    strike_points: Option<[AirframeStrikePoint; 6]>,
    hold_back_wire: Rc<Cell<bool>>,
}

impl FlyerRailSkidContactComponent {
    /// Construct the unilateral rail & ash-skid contact component from `card`.
    #[must_use]
    pub fn new(card: FlyerDynamicCard) -> Self {
        Self::with_extensions(card, None, Rc::new(Cell::new(false)))
    }

    /// Construct with optional physical wingtip/canard sand contact points and hold-back wire.
    pub(crate) fn with_extensions(
        card: FlyerDynamicCard,
        strike_points: Option<[AirframeStrikePoint; 6]>,
        hold_back_wire: Rc<Cell<bool>>,
    ) -> Self {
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
        Self {
            card,
            ports,
            strike_points,
            hold_back_wire,
        }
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
        let mut u = state.stored_energy_j(&self.card);
        if let Some(ref pts) = self.strike_points {
            for pt in pts {
                let rw = from_vec3(
                    state
                        .orientation
                        .rotate_body_to_world(to_vec3(pt.body_offset_m)),
                );
                let pen = state.pos_world_m[2] + rw[2];
                if pen > 0.0 {
                    u += 0.5 * self.card.sand_stiffness_n_per_m * pen * pen;
                }
            }
        }
        if self.hold_back_wire.get() {
            u += 0.5 * RAIL_HOLD_WIRE_K_N_PER_M * state.pos_world_m[0] * state.pos_world_m[0];
        }
        Ok(u)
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
        // Each spring force times the length of the coordinates its compression is the difference of [J].
        let mut force_times_reach_j = 0.0_f64;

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
            force_times_reach_j += f_el_n * (x0[2].abs() + v3_norm(r_body));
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
        let mut pads_past_end = old.pads_past_end;
        if !old.rail_released {
            let rail_end = self.card.rail_length_m;
            for (r_body, past_end) in rail_truck_points(&self.card)
                .into_iter()
                .zip(&mut pads_past_end)
            {
                let rw0 = from_vec3(q0.rotate_body_to_world(to_vec3(r_body)));
                let rw1 = from_vec3(q1.rotate_body_to_world(to_vec3(r_body)));
                // `stored_energy_j` counts a pad while its world x is over the rail.
                let x_pad0 = x0[0] + rw0[0];
                let over0 = !*past_end && x_pad0 <= rail_end;
                let over1 = over0 && x1[0] + rw1[0] <= rail_end;
                *past_end = !over1;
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
                force_times_reach_j += f_el_n * (x0[2].abs() + v3_norm(r_body));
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

        // 4. Optional physical wingtip & canard sand-strike contacts (opt-in via `airframe_strikes`).
        let mut wingtip_normal_n = 0.0_f64;
        let mut wingtip_friction_n = 0.0_f64;
        let mut canard_normal_n = 0.0_f64;
        let mut canard_friction_n = 0.0_f64;
        let mut strike_yaw_moment_nm = 0.0_f64;
        if let Some(ref pts) = self.strike_points {
            for pt in pts {
                let r_body = pt.body_offset_m;
                let rw0 = from_vec3(q0.rotate_body_to_world(to_vec3(r_body)));
                let rw1 = from_vec3(q1.rotate_body_to_world(to_vec3(r_body)));
                let p0 = x0[2] + rw0[2];
                let p1 = x1[2] + rw1[2];
                if p0 < -SKID_TOUCH_BAND_M && p1 > 0.0 {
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
                force_times_reach_j += f_el_n * (x0[2].abs() + v3_norm(r_body));
                let f_n_w = [0.0, 0.0, -f_el_n];
                let tau_n_b = v3_scale(v3_cross(r_body, r_bar_t_mul(f_n_w)), scale_rot);
                f_el_world = v3_add(f_el_world, f_n_w);
                tau_el_body = v3_add(tau_el_body, tau_n_b);
                strike_yaw_moment_nm += tau_n_b[2];

                let pen_pos = 0.5 * (p0.max(0.0) + p1.max(0.0));
                if pen_pos > 0.0 {
                    let s_ramp = pen_pos / (pen_pos + DAMP_SMOOTH_M);
                    let v_pt = v3_add(
                        v_mid_world,
                        r_bar_mul(v3_scale(v3_cross(omega_mid_body, r_body), scale_rot)),
                    );
                    let f_z_damp_raw = -self.card.sand_damping_n_s_per_m * s_ramp * v_pt[2];
                    let f_z_damp = f_z_damp_raw.min(f_el_n);
                    let n_comp = (f_el_n - f_z_damp).max(0.0);

                    let vt = (v_pt[0] * v_pt[0] + v_pt[1] * v_pt[1]).sqrt();
                    let coeff = self.card.sand_mu
                        * n_comp
                        * tanh_over_x(vt / self.card.friction_v_reg_mps)
                        / self.card.friction_v_reg_mps;
                    let fx_f = -coeff * v_pt[0];
                    let fy_f = -coeff * v_pt[1];
                    let fric_mag = (fx_f * fx_f + fy_f * fy_f).sqrt();
                    if pt.is_wingtip {
                        wingtip_normal_n += n_comp;
                        wingtip_friction_n += fric_mag;
                    } else {
                        canard_normal_n += n_comp;
                        canard_friction_n += fric_mag;
                    }
                    let f_d_w = [fx_f, fy_f, f_z_damp];
                    let tau_d_b = v3_scale(v3_cross(r_body, r_bar_t_mul(f_d_w)), scale_rot);
                    f_diss_world = v3_add(f_diss_world, f_d_w);
                    tau_diss_body = v3_add(tau_diss_body, tau_d_b);
                    strike_yaw_moment_nm += tau_d_b[2];
                }
            }
        }

        // 5. Optional prelaunch longitudinal hold-back wire (only active during rail settling).
        if self.hold_back_wire.get() {
            u0 += 0.5 * RAIL_HOLD_WIRE_K_N_PER_M * x0[0] * x0[0];
            u1 += 0.5 * RAIL_HOLD_WIRE_K_N_PER_M * x1[0] * x1[0];
            let x_mid = 0.5 * (x0[0] + x1[0]);
            f_el_world[0] -= RAIL_HOLD_WIRE_K_N_PER_M * x_mid;
            f_diss_world[0] -= RAIL_HOLD_WIRE_C_N_S_PER_M * v_mid_world[0];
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
            pads_past_end,
            on_rail: any_rail_contact,
            skid_in_contact: any_skid_contact,
            rail_normal_n: rail_normal_total,
            skid_normal_n: skid_normal_total,
            skid_friction_n: skid_fric_total,
            peak_skid_normal_n: old.peak_skid_normal_n.max(skid_normal_total),
            peak_skid_penetration_m: old.peak_skid_penetration_m.max(max_skid_pen),
            sliding_distance_m: old.sliding_distance_m + slip_dist_step,
            wingtip_normal_n,
            wingtip_friction_n,
            canard_normal_n,
            canard_friction_n,
            strike_yaw_moment_nm,
        };

        let stored_change_j = u1 - u0;
        let scale_j = u0
            + u1
            + dissipated_j
            + (v3_norm(f_total_world) * v3_norm(v_mid_world) * dt_s)
            + (v3_norm(tau_total_body) * v3_norm(omega_mid_body) * dt_s)
            + 1.0;
        // A compression of a millimetre is the difference of coordinates of metres. Their rounding, times the
        // force, can exceed all the energy a machine that all but floats on its skids has in them.
        let coordinate_rounding_j = 32.0 * f64::EPSILON * force_times_reach_j;

        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: dissipated_j / t_amb_k,
            energy_tolerance_j: 512.0 * f64::EPSILON * scale_j + coordinate_rounding_j,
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
            for (r_body, past_end) in rail_truck_points(&self.card)
                .into_iter()
                .zip(old.pads_past_end)
            {
                let rw0 = from_vec3(q0.rotate_body_to_world(to_vec3(r_body)));
                let rw1 = dq_rotate_body_to_world(q1, d3_const(r_body));
                let x_pad0 = x0[0] + rw0[0];
                let over0 = !past_end && x_pad0 <= rail_end;
                let over1 = over0 && x1[0].v + rw1[0].v <= rail_end;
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

        // 4. Optional physical wingtip & canard sand-strike contacts (dual tangent)
        if let Some(ref pts) = self.strike_points {
            for pt in pts {
                let r_body = pt.body_offset_m;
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
                    let tau_d_b =
                        d3_scale(d3_cross(d3_const(r_body), r_bar_t_mul(f_d_w)), scale_rot);
                    f_diss_w = d3_add(f_diss_w, f_d_w);
                    tau_diss_b = d3_add(tau_diss_b, tau_d_b);
                }
            }
        }

        // 5. Optional prelaunch longitudinal hold-back wire (dual tangent)
        if self.hold_back_wire.get() {
            let x_mid = Dual::c(x0[0]).add(x1[0]).scale(0.5);
            f_el_w[0] = f_el_w[0].sub(x_mid.scale(RAIL_HOLD_WIRE_K_N_PER_M));
            f_diss_w[0] = f_diss_w[0].sub(v_mid_w[0].scale(RAIL_HOLD_WIRE_C_N_S_PER_M));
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
    /// The emergence tests' damper, holding the pitch of level flight.
    #[must_use]
    pub fn emergence_test(card: &FlyerDynamicCard) -> Self {
        Self {
            pitch_ref_rad: card.level_pitch_rad,
            k_theta: 1.4,
            k_q: 0.55,
            authority_rad: 0.35,
        }
    }
}

/// Holds the wings level through the warping, as the [`PitchDamper`] holds the nose: the cradle's command becomes
/// `command - k_phi * bank - k_p * roll_rate`, held at the warping's own stop, and only while neither the rail nor the
/// sand holds the aircraft. The cradle then asks for a bank of `command / k_phi`. Together the two are a modern
/// stabilizer. The brothers had nothing like it, and its gains were tuned by hand for this model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WingLeveler {
    /// Warp per radian of bank.
    pub k_phi: f64,
    /// Warp per radian per second of roll rate.
    pub k_p: f64,
}

impl WingLeveler {
    /// The gains the page flies with. With 0.3 and 0.2, tuned on an earlier and lighter wing, the 1903 aircraft kept
    /// 4.7 of 4.9 degrees of bank after 8 s; with these it keeps 0.1, and the 1905 aircraft less.
    pub const TUNED: Self = Self {
        k_phi: 1.0,
        k_p: 0.6,
    };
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
    /// Wing-warp command on the control port [rad], with what a [`WingLeveler`] makes of it.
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

/// Flight at a constant height and airspeed at full throttle, the canard and the propellers in balance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LevelFlight {
    /// Airspeed [m/s].
    pub speed_mps: f64,
    /// Angle of attack of the wing chord, and so the pitch [rad].
    pub alpha_rad: f64,
    /// Canard deflection that holds the pitch [rad].
    pub canard_rad: f64,
    /// Propeller speed at which the engine's torque and the air's balance [rad/s].
    pub omega_prop_rad_s: f64,
}

impl LevelFlight {
    /// Rates of change of the velocity along the ground and downwards [m/s^2], the pitch rate and the propellers'
    /// speed [rad/s^2] that the aircraft's own system gives over one short step, out of ground effect, from a
    /// velocity along the ground and downwards [m/s], a pitch rate [rad/s] and a pitch [rad]. The canard and the
    /// propellers are this flight's.
    fn rates(
        self,
        card: &FlyerDynamicCard,
        [along_mps, down_mps, pitch_rate_rad_s, pitch_rad]: [f64; 4],
    ) -> Result<[f64; 4], FlyerSystemError> {
        const STEP_S: f64 = 1.0e-3;
        let mut card = card.clone();
        card.wind_world_mps = [0.0; 3];
        card.gusts = None;
        card.catapult = None;
        card.ground_effect = false;
        card.start_airborne = true;
        card.initial_throttle = 1.0;
        card.initial_pos_world_m = [0.0, 0.0, -15.0];
        card.initial_vel_world_mps = [along_mps, 0.0, down_mps];
        card.initial_pitch_rad = pitch_rad;
        card.initial_pitch_rate_rad_s = pitch_rate_rad_s;
        card.initial_canard_rad = self.canard_rad;
        card.initial_omega_prop_rad_s = self.omega_prop_rad_s;
        let mut system =
            FlyerFlightSystem::new_with_slipstream_coupling(card, SlipstreamCoupling::Reciprocal)?;
        system.step(STEP_S)?;
        let s = system.snapshot();
        Ok([
            (s.vel_world_mps[0] - along_mps) / STEP_S,
            (s.vel_world_mps[2] - down_mps) / STEP_S,
            (s.omega_body_rad_s[1] - pitch_rate_rad_s) / STEP_S,
            (s.omega_prop_rad_s - self.omega_prop_rad_s) / STEP_S,
        ])
    }

    /// The level flight of the aircraft `card` describes, out of ground effect, found from `self` by Newton's method
    /// on the four accelerations the aircraft's own system takes over one short step. An aircraft with power to spare
    /// has two, a fast one and a slow one near the stall; `self` decides which is found.
    ///
    /// # Errors
    /// The system's refusals, or [`FlyerSystemError::InvalidCard`] when none is found.
    pub fn solve(self, card: &FlyerDynamicCard) -> Result<Self, FlyerSystemError> {
        let accelerations = |x: [f64; 4]| {
            Self {
                speed_mps: x[0],
                alpha_rad: x[1],
                canard_rad: x[2],
                omega_prop_rad_s: x[3],
            }
            .rates(card, [x[0], 0.0, 0.0, x[1]])
        };
        let mut x = [
            self.speed_mps,
            self.alpha_rad,
            self.canard_rad,
            self.omega_prop_rad_s,
        ];
        for _ in 0..20 {
            let here = accelerations(x)?;
            if here.iter().all(|a| a.abs() < 1.0e-6) {
                return Ok(Self {
                    speed_mps: x[0],
                    alpha_rad: x[1],
                    canard_rad: x[2],
                    omega_prop_rad_s: x[3],
                });
            }
            let mut a = [[0.0; 5]; 4];
            for (k, h) in [1.0e-4, 1.0e-5, 1.0e-5, 1.0e-3].into_iter().enumerate() {
                let mut moved = x;
                moved[k] += h;
                let there = accelerations(moved)?;
                for i in 0..4 {
                    a[i][k] = (there[i] - here[i]) / h;
                    a[i][4] = -here[i];
                }
            }
            for k in 0..4 {
                let pivot = (k..4)
                    .max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))
                    .unwrap_or(k);
                a.swap(k, pivot);
                for i in 0..4 {
                    if i != k {
                        let factor = a[i][k] / a[k][k];
                        for j in k..5 {
                            a[i][j] -= factor * a[k][j];
                        }
                    }
                }
            }
            let step: [f64; 4] = core::array::from_fn(|k| a[k][4] / a[k][k]);
            // At most half a metre a second, a few degrees and a few radians a second at a time.
            let most = [0.5, 0.05, 0.1, 5.0];
            let cut = (0..4).fold(1.0_f64, |cut, k| {
                cut.min(most[k] / step[k].abs().max(most[k]))
            });
            for k in 0..4 {
                x[k] += cut * step[k];
            }
        }
        Err(FlyerSystemError::InvalidCard(
            "the aircraft cannot hold its height".into(),
        ))
    }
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
    leveler: Option<WingLeveler>,
    gust_spec: Rc<Cell<Option<FlyerGustSpec>>>,
    gust_path: Rc<RefCell<Option<StationaryOuPath>>>,
    boundary_wind: Rc<RefCell<Option<BoundaryLayerWindRuntime>>>,
    last_cg_pos_world: Rc<Cell<[f64; 3]>>,
    last_effective_wind: Rc<Cell<[f64; 3]>>,
    canard_geometry: CanardGeometry,
    canard_linkage: Option<CanardLinkageRuntime>,
    applied_canard: Rc<Cell<f64>>,
    applied_warp_strips: Rc<RefCell<Vec<f64>>>,
    applied_rudder: Rc<Cell<f64>>,
    last_omega_prop: Rc<Cell<f64>>,
    physics_options: FlyerPhysicsOptions,
    engine_curve: Rc<RefCell<Option<(EngineCurveSpec, fs_airscrew::drive::ShaftDrive)>>>,
    strike_runtime: Option<AirframeStrikeRuntime>,
    added_mass_comp: Option<FluidAddedMassComponent>,
    unsteady_wake_comp: Option<UnsteadyWakeLagComponent>,
    n_airframe: NodeId,
    n_surfaces: NodeId,
    n_prop_shaft: NodeId,
    n_contact: NodeId,
    /// Force and moment of the wings, the propellers, the struts and the ground on the airframe.
    p_airframe_loads: [(PortRef, PortRef); 4],
    p_surf_incident: Option<PortRef>,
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
        card: FlyerDynamicCard,
        coupling: SlipstreamCoupling,
    ) -> Result<Self, FlyerSystemError> {
        Self::new_with_physics_options(card, coupling, FlyerPhysicsOptions::default())
    }

    /// Construct the aircraft with explicit propeller-wake coupling and opt-in
    /// Bead `.29.80` flight physics extensions (airframe strikes, realistic engine
    /// torque curve, prelaunch rail settling, joint added mass, and unsteady wake memory).
    ///
    /// Leaving `options` at [`FlyerPhysicsOptions::default`] executes zero extra
    /// components or branches and reproduces the baseline flight bit-for-bit.
    ///
    /// # Errors
    /// Propagates card, owner-component, or equilibration refusals.
    pub fn new_with_physics_options(
        card: FlyerDynamicCard,
        coupling: SlipstreamCoupling,
        options: FlyerPhysicsOptions,
    ) -> Result<Self, FlyerSystemError> {
        if options.prelaunch_settle && !card.start_airborne {
            let mut settle_opts = options;
            settle_opts.prelaunch_settle = false;
            let mut pre = Self::build_system_inner(card.clone(), coupling, settle_opts, true)?;
            for _ in 0..15 {
                if pre.step(1.0 / 30.0).is_err() {
                    break;
                }
            }
            let settled = pre.snapshot();
            let mut settled_card = card;
            settled_card.initial_pos_world_m = [0.0, 0.0, settled.pos_world_m[2]];
            settled_card.initial_vel_world_mps = [0.0, 0.0, 0.0];
            settled_card.initial_pitch_rad = settled.euler_rad[1];
            settled_card.initial_pitch_rate_rad_s = 0.0;
            if settled.omega_prop_rad_s.is_finite() && settled.omega_prop_rad_s >= 0.0 {
                settled_card.initial_omega_prop_rad_s = settled.omega_prop_rad_s;
            }
            let mut sim = Self::build_system_inner(settled_card, coupling, settle_opts, false)?;
            sim.physics_options = options;
            return Ok(sim);
        }
        Self::build_system_inner(card, coupling, options, false)
    }

    fn build_system_inner(
        mut card: FlyerDynamicCard,
        coupling: SlipstreamCoupling,
        options: FlyerPhysicsOptions,
        engage_hold_back_wire: bool,
    ) -> Result<Self, FlyerSystemError> {
        card.validate()?;
        let gas = card.sync_air_density()?;
        let rho = gas.density;
        let mass_props = card.mass_properties()?;
        let design = design_of(&card);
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
            // A Flyer blown backwards or tumbling meets its propellers from behind.
            component
                .map(|rotor| rotor.over(AxialFlow::Any).finite_blades())
                .map_err(|e| FlyerSystemError::AeroRefusal(e.to_string()))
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
        let strike_pts = options
            .airframe_strikes
            .then(|| airframe_strike_points(&design, &card));
        let hold_wire_cell = Rc::new(Cell::new(engage_hold_back_wire));
        let contact_comp =
            FlyerRailSkidContactComponent::with_extensions(card.clone(), strike_pts, hold_wire_cell);
        let strike_runtime = if options.airframe_strikes {
            Some(AirframeStrikeRuntime::new(
                &design,
                &card,
                card.initial_pos_world_m,
                init_orient.orientation,
            )?)
        } else {
            None
        };
        let shaft_drive = design.shaft_drive;
        let engine_curve_init = match options.engine_curve {
            Some(spec) => Some((spec, spec.build_shaft_drive(&shaft_drive)?)),
            None => None,
        };
        let engine_curve = Rc::new(RefCell::new(engine_curve_init));
        let engine_share = card.engine_power_w / shaft_drive.rated_power_w();

        let added_mass_comp = if options.added_mass {
            Some(FluidAddedMassComponent::from_design(&design, &card, rho)?)
        } else {
            None
        };
        let unsteady_wake_comp = if options.unsteady_wake {
            Some(UnsteadyWakeLagComponent::from_design(&design, &card, rho)?)
        } else {
            None
        };

        let controls = Rc::new(RefCell::new(FlyerControls {
            delta_canard_rad: card.initial_canard_rad,
            warp_cmd_rad: 0.0,
            throttle: card.initial_throttle,
            wind_world_mps: card.wind_world_mps,
            assist: None,
        }));
        let gust_spec = Rc::new(Cell::new(card.gusts));
        let gust_path = Rc::new(RefCell::new(init_gust_path));
        let boundary_wind = Rc::new(RefCell::new(None::<BoundaryLayerWindRuntime>));
        let last_cg_pos_world = Rc::new(Cell::new(card.initial_pos_world_m));
        let last_effective_wind = Rc::new(Cell::new(init_effective_wind));
        let slipstream_map = if coupling != SlipstreamCoupling::Disabled {
            build_slipstream_map(&design, &panels, &strips)
        } else {
            Vec::new()
        };
        let wing_canard_section = build_flyer_wing_canard_section(&design, FLYER_SECTION)?;
        let canard_geometry = CanardGeometry::new(
            &design,
            panels.clone(),
            strips.clone(),
            wing_canard_section,
            rho,
            gas.dynamic_viscosity,
            slipstream_map.clone(),
        );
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

        let added_mass_ports = if let Some(ref am_comp) = added_mass_comp {
            let v_b0 = from_vec3(
                init_orient
                    .orientation
                    .rotate_world_to_body(to_vec3(card.initial_vel_world_mps)),
            );
            let init_am = FluidAddedMassState {
                orientation: init_orient.orientation,
                nu_body: [
                    v_b0[0],
                    v_b0[1],
                    v_b0[2],
                    0.0,
                    card.initial_pitch_rate_rad_s,
                    0.0,
                ],
            };
            let n_am = b
                .add_with_tangent("added_mass", am_comp.clone(), init_am)
                .expect("add added_mass FluidAddedMassComponent");
            Some((
                b.port(n_am, "airframe_force").expect("added_mass.airframe_force"),
                b.port(n_am, "airframe_torque").expect("added_mass.airframe_torque"),
            ))
        } else {
            None
        };

        let unsteady_wake_ports = if let Some(ref wk_comp) = unsteady_wake_comp {
            let init_wk = wk_comp.initial_state(&card)?;
            let n_wk = b
                .add("unsteady_wake", wk_comp.clone(), init_wk)
                .expect("add unsteady_wake UnsteadyWakeLagComponent");
            Some((
                b.port(n_wk, "airframe_force").expect("wake_lag.airframe_force"),
                b.port(n_wk, "airframe_torque").expect("wake_lag.airframe_torque"),
                b.port(n_wk, "wind").expect("wake_lag.wind"),
                b.port(n_wk, "heat").expect("wake_lag.heat"),
                b.port(n_wk, "canard_cmd").expect("wake_lag.canard_cmd"),
            ))
        } else {
            None
        };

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

        // Energy-conserving common-flow junctions summing surfaces + thrust + drag + contact
        // (+ optional added mass and unsteady wake lag) wrenches.
        let mut force_members = vec![p_surf_f, p_mnt_f, p_drag_f, p_cnt_f];
        let mut torque_members = vec![p_surf_t, p_mnt_t, p_drag_t, p_cnt_t];
        if let Some((p_am_f, p_am_t)) = added_mass_ports {
            force_members.push(p_am_f);
            torque_members.push(p_am_t);
        }
        if let Some((p_wk_f, p_wk_t, ..)) = unsteady_wake_ports {
            force_members.push(p_wk_f);
            torque_members.push(p_wk_t);
        }
        b.common_flow(p_body_f, &force_members)
            .expect("common_flow airframe.force");
        b.common_flow(p_body_t, &torque_members)
            .expect("common_flow airframe.torque");

        // Chain-driven twin-propeller rotational shaft junction + axial rotor bonds.
        b.common_flow(p_shaft_p, &[p_pl_s, p_pr_s, p_mnt_sh])
            .expect("common_flow prop_shaft.p");
        b.bond(p_mnt_ml, p_pl_m).expect("bond mount_left");
        b.bond(p_mnt_mr, p_pr_m).expect("bond mount_right");
        b.bond(p_mnt_wl, p_pl_w).expect("bond wind_left");
        b.bond(p_mnt_wr, p_pr_w).expect("bond wind_right");

        // Both modes use the same fixed body-frame disk-to-strip geometry.
        let p_surf_incident = b.port(n_surfaces, "incident").ok();
        if coupling != SlipstreamCoupling::Disabled {
            let p_surf_inc = p_surf_incident.expect("surfaces.incident");
            let map = slipstream_map;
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
        let mut atmo_heat_ports = vec![p_surf_h, p_pl_h, p_pr_h, p_drag_h];
        if let Some((_, _, _, p_wk_h, _)) = unsteady_wake_ports {
            atmo_heat_ports.push(p_wk_h);
        }
        for heat_port in atmo_heat_ports {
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

        // Synchronized 3-D wind field boundaries (Galilean-invariant power ports + seeded OU/Mann gusts).
        let mut wind_ports = vec![p_surf_w, p_mnt_w, p_drag_w];
        if let Some((_, _, p_wk_w, _, _)) = unsteady_wake_ports {
            wind_ports.push(p_wk_w);
        }
        for wind_port in wind_ports {
            b.boundary(
                wind_port,
                make_wind_boundary(
                    Rc::clone(&controls),
                    Rc::clone(&gust_path),
                    Rc::clone(&boundary_wind),
                    Rc::clone(&last_cg_pos_world),
                    Rc::clone(&last_effective_wind),
                ),
            )
            .expect("boundary wind");
        }
        if let Some((_, _, _, _, p_wk_canard)) = unsteady_wake_ports {
            let canard = Rc::clone(&applied_canard);
            b.boundary(
                p_wk_canard,
                Box::new(move |_t0, _dt, out| {
                    out[0] = canard.get();
                }),
            )
            .expect("boundary wake_lag.canard_cmd");
        }

        // Sourced Wright 4-cylinder engine shaft drive torque boundary.
        {
            let ctrl = Rc::clone(&controls);
            let om_cell = Rc::clone(&last_omega_prop);
            let ec_cell = Rc::clone(&engine_curve);
            b.boundary(
                p_mnt_eng,
                Box::new(move |t0, dt, out| {
                    let raw_th = ctrl.borrow().throttle;
                    if !raw_th.is_finite() {
                        out[0] = raw_th;
                        return;
                    }
                    let th = raw_th.clamp(0.0, 1.0);
                    let om = om_cell.get().max(0.0);
                    if let Some((spec, drive)) = *ec_cell.borrow() {
                        out[0] = spec.prop_torque_nm(&drive, engine_share, om, th, t0 + 0.5 * dt);
                        return;
                    }
                    out[0] = if th <= 0.0 {
                        0.0
                    } else {
                        match shaft_drive.evaluate(om.max(1.0), th) {
                            Ok(pt) => engine_share * pt.prop_torque_nm.max(0.0),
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
        system.set_config(solve_to(STEP_RELATIVE_TOLERANCE));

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
        if let Some((p_am_f, p_am_t)) = added_mass_ports {
            system.guess(p_am_f, &neg_v0);
            system.guess(p_am_t, &[0.0, -card.initial_pitch_rate_rad_s, 0.0]);
        }
        if let Some((p_wk_f, p_wk_t, ..)) = unsteady_wake_ports {
            system.guess(p_wk_f, &neg_v0);
            system.guess(p_wk_t, &[0.0, -card.initial_pitch_rate_rad_s, 0.0]);
        }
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
            leveler: None,
            gust_spec,
            gust_path,
            boundary_wind,
            last_cg_pos_world,
            last_effective_wind,
            canard_geometry,
            canard_linkage: None,
            applied_canard,
            applied_warp_strips,
            applied_rudder,
            last_omega_prop,
            physics_options: options,
            engine_curve,
            strike_runtime,
            added_mass_comp,
            unsteady_wake_comp,
            n_airframe,
            n_surfaces,
            n_prop_shaft,
            n_contact,
            p_airframe_loads: [
                (p_surf_f, p_surf_t),
                (p_mnt_f, p_mnt_t),
                (p_drag_f, p_drag_t),
                (p_cnt_f, p_cnt_t),
            ],
            p_surf_incident,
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
    /// ground it flies that much slower into a headwind. `coupling` is how the propeller wake
    /// meets the wings.
    ///
    /// # Errors
    /// [`FlyerSystemError::InvalidCard`] for a wind outside `[-MAX_WIND_MPS, MAX_WIND_MPS]`
    /// or not finite, and whatever [`Self::new_with_slipstream_coupling`] refuses.
    pub fn launched(
        card: FlyerDynamicCard,
        headwind_mps: f64,
        start_at_trim_airspeed: bool,
        coupling: SlipstreamCoupling,
    ) -> Result<Self, FlyerSystemError> {
        Self::launched_with_options(
            card,
            headwind_mps,
            start_at_trim_airspeed,
            coupling,
            FlyerPhysicsOptions::default(),
        )
    }

    /// [`Self::launched`] with explicit opt-in [`FlyerPhysicsOptions`] (strikes, realistic
    /// engine torque curve, prelaunch rail settling, joint added mass, unsteady wake memory).
    ///
    /// # Errors
    /// Propagates wind validation or [`Self::new_with_physics_options`] refusals.
    pub fn launched_with_options(
        mut card: FlyerDynamicCard,
        headwind_mps: f64,
        start_at_trim_airspeed: bool,
        coupling: SlipstreamCoupling,
        options: FlyerPhysicsOptions,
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
        Self::new_with_physics_options(card, coupling, options)
    }

    /// Active Bead `.29.80` flight physics options.
    #[must_use]
    pub const fn physics_options(&self) -> FlyerPhysicsOptions {
        self.physics_options
    }

    /// Accumulated physical airframe & propeller sand-strike impact report (present when
    /// `options.airframe_strikes` is enabled).
    #[must_use]
    pub fn impact_report(&self) -> Option<&AirframeImpactReport> {
        self.strike_runtime.as_ref().map(AirframeStrikeRuntime::report)
    }

    /// Set or clear an in-flight engine failure / power-loss schedule (activates the
    /// realistic engine drive if not yet enabled).
    ///
    /// # Errors
    /// Returns [`FlyerSystemError::InvalidCard`] on out-of-range failure parameters.
    pub fn set_engine_failure(&mut self, mode: EngineFailureMode) -> Result<(), FlyerSystemError> {
        let mut spec = self
            .physics_options
            .engine_curve
            .unwrap_or_else(EngineCurveSpec::wright_1903_realistic);
        spec.failure = mode;
        let design = design_of(&self.card);
        let drive = spec.build_shaft_drive(&design.shaft_drive)?;
        *self.engine_curve.borrow_mut() = Some((spec, drive));
        self.physics_options.engine_curve = Some(spec);
        Ok(())
    }

    /// Run [`fs_flyer::equilibrate::equilibrate`] directly against this aircraft's design
    /// and card for the canonical rail or free-air branch.
    ///
    /// # Errors
    /// Propagates `fs_flyer::equilibrate` refusals.
    pub fn prelaunch_equilibration_check(
        &self,
        seed: u64,
    ) -> Result<fs_flyer::equilibrate::Tick0State, FlyerSystemError> {
        let design = design_of(&self.card);
        let branch = if self.card.start_airborne {
            fs_flyer::equilibrate::PrelaunchBranch::FreeAirEquilibrated
        } else {
            fs_flyer::equilibrate::PrelaunchBranch::HeldOnRailEquilibrated
        };
        run_library_prelaunch_equilibration(&design, &self.card, branch, seed)
    }

    /// Reference to the composed [`FluidAddedMassComponent`], when `options.added_mass` is enabled.
    #[must_use]
    pub const fn added_mass_component(&self) -> Option<&FluidAddedMassComponent> {
        self.added_mass_comp.as_ref()
    }

    /// Reference to the composed [`UnsteadyWakeLagComponent`], when `options.unsteady_wake` is enabled.
    #[must_use]
    pub const fn unsteady_wake_component(&self) -> Option<&UnsteadyWakeLagComponent> {
        self.unsteady_wake_comp.as_ref()
    }

    /// Exact flown [`fs_airscrew::Rotor`] geometry used by both propellers and blade-strike checks.
    #[must_use]
    pub fn flown_rotor(&self) -> fs_airscrew::Rotor {
        design_of(&self.card).rotor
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

    /// Enable or disable the height-dependent Kitty Hawk boundary-layer wind
    /// (`fs_atmo::FlatSiteLogLaw` + optional wall-blocked `fs_atmo::mann_field` turbulence).
    /// Setting `None` restores the uniform mean-wind + optional OU gust path bit-for-bit.
    ///
    /// # Errors
    /// Returns [`FlyerSystemError::InvalidCard`] if the log-law or Mann parameters fail admission.
    pub fn set_boundary_layer_wind(
        &mut self,
        spec: Option<BoundaryLayerWindSpec>,
    ) -> Result<(), FlyerSystemError> {
        let runtime = match spec {
            Some(s) => Some(BoundaryLayerWindRuntime::new(s, self.system.time_s())?),
            None => None,
        };
        *self.boundary_wind.borrow_mut() = runtime;
        self.refresh_effective_wind();
        Ok(())
    }

    /// Active boundary-layer wind specification, if enabled.
    #[must_use]
    pub fn boundary_layer_wind(&self) -> Option<BoundaryLayerWindSpec> {
        self.boundary_wind.borrow().as_ref().map(BoundaryLayerWindRuntime::spec)
    }

    /// Sample the active boundary-layer wind at an arbitrary world NED point and time [m/s].
    /// Returns `Ok(None)` when boundary-layer wind is disabled.
    ///
    /// # Errors
    /// Propagates non-finite input or `fs-atmo` sampling refusals.
    pub fn sample_boundary_layer_wind(
        &self,
        pos_world_m: [f64; 3],
        time_s: f64,
    ) -> Result<Option<[f64; 3]>, FlyerSystemError> {
        let mut bw = self.boundary_wind.borrow_mut();
        match bw.as_mut() {
            Some(rt) => rt.sample_at(pos_world_m, time_s).map(Some),
            None => Ok(None),
        }
    }

    /// Enable or disable the 1-DOF overbalanced mechanical canard linkage
    /// (`fs_wing::hinge` + `fs_wing::control_linkage::CanardMechanism`).
    /// Setting `None` restores rigid direct command application bit-for-bit.
    ///
    /// # Errors
    /// Returns [`FlyerSystemError::InvalidCard`] if `spec` fails `CanardMechanism::admit()`.
    pub fn set_canard_linkage(
        &mut self,
        spec: Option<CanardLinkageSpec>,
    ) -> Result<(), FlyerSystemError> {
        self.canard_linkage = match spec {
            Some(s) => Some(CanardLinkageRuntime::new(s, self.applied_canard.get())?),
            None => None,
        };
        Ok(())
    }

    /// Active mechanical canard linkage specification, if enabled.
    #[must_use]
    pub fn canard_linkage(&self) -> Option<CanardLinkageSpec> {
        self.canard_linkage.map(|rt| rt.spec())
    }

    /// Release (`true`) or hold (`false`) the canard pitch lever when mechanical linkage is active.
    pub fn set_lever_released(&mut self, released: bool) {
        if let Some(rt) = self.canard_linkage.as_mut() {
            rt.set_lever_released(released);
        }
    }

    /// Current 1-DOF canard mechanism state `(delta_rad, rate_rad_s)`, when linkage is active.
    #[must_use]
    pub fn canard_mech_state(&self) -> Option<MechState> {
        self.canard_linkage.map(|rt| rt.state())
    }

    /// Evaluate the exact coupled-solution biplane canard aerodynamic hinge load
    /// from the committed lattice circulations and accepted body/propeller flow via
    /// [`fs_wing::hinge::hinge_load_with_incident`].
    ///
    /// # Errors
    /// Returns [`FlyerSystemError::AeroRefusal`] if `fs_wing::hinge` refuses or state is missing.
    pub fn evaluate_canard_hinge_load(&self) -> Result<CanardHingeLoad, FlyerSystemError> {
        let hinge_pct = self
            .canard_linkage
            .map_or(fs_wing::control_linkage::CANARD_MECH_V1.hinge_axis_pct_chord, |rt| {
                rt.spec().mechanism.hinge_axis_pct_chord
            });
        let body = self
            .system
            .state::<RigidBodyState>(self.n_airframe)
            .ok_or_else(|| FlyerSystemError::AeroRefusal("missing airframe state".into()))?;
        let surfaces = self
            .system
            .state::<LiftingSurfaceState>(self.n_surfaces)
            .ok_or_else(|| FlyerSystemError::AeroRefusal("missing surfaces state".into()))?;
        let vel = from_vec3(
            body.center_of_mass_velocity_world(self.mass_props)
                .map_err(|e| FlyerSystemError::RigidBody(e.to_string()))?,
        );
        let v_rel_w = v3_sub(vel, self.last_effective_wind.get());
        let v_rel_b = from_vec3(
            body.pose()
                .orientation()
                .rotate_world_to_body(to_vec3(v_rel_w)),
        );
        let omega_b = from_vec3(
            self.mass_props
                .angular_velocity_body(body.angular_momentum_body()),
        );
        let rotor_induction = if self.system.ledger().steps > 0
            && self.slipstream_coupling != SlipstreamCoupling::Disabled
        {
            [
                self.system.last_output(self.p_prop_l_loads)[2],
                self.system.last_output(self.p_prop_r_loads)[2],
            ]
        } else {
            [0.0, 0.0]
        };
        self.canard_geometry.evaluate_hinge_load(
            hinge_pct,
            &surfaces.gamma_anchor,
            v_rel_b,
            omega_b,
            rotor_induction,
            self.applied_canard.get(),
        )
    }

    /// Last coupled aerodynamic canard hinge moment [N*m] (+ = nose-up = `+delta_canard`).
    #[must_use]
    pub fn canard_hinge_moment_nm(&self) -> f64 {
        if let Some(rt) = self.canard_linkage {
            rt.last_aero_hinge_moment_nm()
        } else if self.system.ledger().steps > 0 {
            self.evaluate_canard_hinge_load()
                .map_or(0.0, |rep| rep.total_nm)
        } else {
            0.0
        }
    }

    /// Last pilot lever force applied to the mechanical canard linkage [N] (`0` when released/off).
    #[must_use]
    pub fn canard_pilot_force_n(&self) -> f64 {
        self.canard_linkage
            .map_or(0.0, |rt| rt.last_pilot_force_n())
    }

    /// Cumulative discrete First-Law energy residual of the 1-DOF canard mechanism [J].
    #[must_use]
    pub fn canard_energy_residual_j(&self) -> f64 {
        self.canard_linkage
            .map_or(0.0, |rt| rt.energy_residual_j())
    }

    /// Run [`fs_wing::free_control::free_control_analysis`] directly against this engine's
    /// coupled [`LiftingSurfaceComponent`] equilibrium hinge-moment sweep at the aircraft's
    /// current accepted pose, velocity, wind, and rotor induction.
    ///
    /// # Errors
    /// Propagates [`fs_wing::free_control::free_control_analysis`] or lifting-surface refusals.
    pub fn free_control_report(&self, samples: usize) -> Result<FreeControlReport, FlyerSystemError> {
        let mech = self
            .canard_linkage
            .map_or(fs_wing::control_linkage::CANARD_MECH_V1, |rt| rt.spec().mechanism);
        mech.admit()
            .map_err(|r| FlyerSystemError::InvalidCard(format!("{}: {}", r.code, r.message)))?;
        let design = design_of(&self.card);
        let (surfaces_comp, ..) = build_flyer_lifting_surface_for_coupling(
            &self.card,
            &design,
            SlipstreamCoupling::Disabled,
        )?;
        let body = self
            .system
            .state::<RigidBodyState>(self.n_airframe)
            .ok_or_else(|| FlyerSystemError::AeroRefusal("missing airframe state".into()))?;
        let pos = from_vec3(body.pose().position_world());
        let quat = body.pose().orientation().components();
        let vel = from_vec3(
            body.center_of_mass_velocity_world(self.mass_props)
                .map_err(|e| FlyerSystemError::RigidBody(e.to_string()))?,
        );
        let omega = from_vec3(
            self.mass_props
                .angular_velocity_body(body.angular_momentum_body()),
        );
        let wind = self.last_effective_wind.get();
        let v_rel_b = from_vec3(
            body.pose()
                .orientation()
                .rotate_world_to_body(to_vec3(v3_sub(vel, wind))),
        );
        let init_surfaces = surfaces_comp
            .initial_state(pos, quat, None)
            .map_err(|e| FlyerSystemError::AeroRefusal(e.to_string()))?;
        let n_ctrl = 1 + self.wing_strip_count + 1;
        let base_inputs_len = 10 + n_ctrl;
        let pool = ArenaPool::new(ArenaConfig::default());
        let gate = CancelGate::new_clock_free();
        run_free_control_sweep(&mech, samples, &|delta_rad| {
            let mut inputs = vec![0.0_f64; base_inputs_len];
            // Port order on LiftingSurfaceComponent: body_force (-v_world), body_torque (-omega),
            // wind (+wind_world), heat (T_amb), control ([canard, warp..., rudder]).
            inputs[0] = -vel[0];
            inputs[1] = -vel[1];
            inputs[2] = -vel[2];
            inputs[3] = -omega[0];
            inputs[4] = -omega[1];
            inputs[5] = -omega[2];
            inputs[6] = wind[0];
            inputs[7] = wind[1];
            inputs[8] = wind[2];
            inputs[9] = self.card.ambient_temp_k;
            inputs[10] = delta_rad;
            let mut trial_surfaces = init_surfaces.clone();
            let mut outputs = [0.0_f64; 14];
            let proposal = pool.scope(|arena| {
                let key = StreamKey {
                    seed: 0x4652_4545,
                    kernel_id: 0x4354_524C,
                    tile: 0,
                    iteration: 0,
                };
                let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
                surfaces_comp.propose(
                    &init_surfaces,
                    1.0e-3,
                    &inputs,
                    &mut trial_surfaces,
                    &mut outputs,
                    &cx,
                )
            });
            proposal.map_err(|e| fs_flyer::Refusal {
                code: "free-control-lattice-refusal",
                message: e.to_string(),
                ranked_repairs: vec!["evaluate at an attached-flow flight speed".into()],
            })?;
            let load = self
                .canard_geometry
                .evaluate_hinge_load(
                    mech.hinge_axis_pct_chord,
                    &trial_surfaces.gamma_anchor,
                    v_rel_b,
                    omega,
                    [0.0, 0.0],
                    delta_rad,
                )
                .map_err(|e| fs_flyer::Refusal {
                    code: "free-control-hinge-refusal",
                    message: e.to_string(),
                    ranked_repairs: vec!["check hinge axis and flow state".into()],
                })?;
            Ok(load.total_nm)
        })
    }

    fn refresh_effective_wind(&self) {
        if let Some(bw) = self.boundary_wind.borrow_mut().as_mut() {
            if let Ok(w) = bw.sample_at(self.last_cg_pos_world.get(), self.system.time_s()) {
                self.last_effective_wind.set(w);
            }
            return;
        }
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

    /// Turn the wing leveller on (`Some`) or off (`None`).
    pub fn set_wing_leveler(&mut self, leveler: Option<WingLeveler>) {
        self.leveler = leveler;
    }

    /// Attitude [rad] and body turning rates [rad/s] while neither the rail nor the sand holds the aircraft.
    fn flying_attitude(&self) -> Option<([f64; 3], [f64; 3])> {
        let body = self.system.state::<RigidBodyState>(self.n_airframe)?;
        let ground = self.system.state::<RailSkidContactState>(self.n_contact)?;
        if !ground.rail_released || ground.skid_in_contact {
            return None;
        }
        let rates = self
            .mass_props
            .angular_velocity_body(body.angular_momentum_body());
        Some((euler_from_quat(body.pose().orientation()), from_vec3(rates)))
    }

    /// The warp command for the accepted state: the cradle's, or what the wing leveller makes of it.
    fn warp_command_rad(&self) -> f64 {
        let asked = self.controls.borrow().warp_cmd_rad;
        match (self.leveler, self.flying_attitude()) {
            (Some(leveler), Some((euler, rates))) if asked.is_finite() => {
                let stop = self.card.warp_stop_rad;
                (asked - leveler.k_phi * euler[0] - leveler.k_p * rates[0]).clamp(-stop, stop)
            }
            _ => asked,
        }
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
        let Some((euler, rates)) = self.flying_attitude() else {
            return 0.0;
        };
        let error = damper.k_q * rates[1]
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

        let mut warp_cmd = self.warp_command_rad();
        if warp_cmd.is_finite() {
            warp_cmd = warp_cmd.clamp(-self.card.warp_stop_rad, self.card.warp_stop_rad);
        }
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
        let target_canard_rad = self.applied_canard.get();
        let m_aero_start_nm = if self.canard_linkage.is_some() {
            if self.system.ledger().steps > 0 {
                self.evaluate_canard_hinge_load()?.total_nm
            } else {
                0.0
            }
        } else {
            0.0
        };
        let gate = &self.gate;
        let mut attempt = dt_s;
        let mut last_refusal = String::new();
        for _ in 0..STEP_RETRIES {
            let mut trial_linkage = self.canard_linkage;
            if let Some(ref mut rt) = trial_linkage {
                let prev_delta = rt.state().delta_rad;
                let next_mech = rt.advance(m_aero_start_nm, target_canard_rad, attempt)?;
                let mid_delta = (0.5 * (prev_delta + next_mech.delta_rad))
                    .clamp(-self.card.canard_stop_rad, self.card.canard_stop_rad);
                self.applied_canard.set(mid_delta);
            }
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
                match system.step(attempt, &cx) {
                    // A torque is solved to a fraction of the largest torque on the aircraft. With the engine
                    // shut, the propellers turning in the wind carry so little power that this fraction is more
                    // than the energy check of their shaft allows, and a shorter step leaves the same share.
                    // At its default tolerance the kernel judges each torque by its own size.
                    Err(SystemError::Interface { .. }) => {
                        system.set_config(solve_to(SolveConfig::default().relative_tolerance));
                        let closer = system.step(attempt, &cx);
                        system.set_config(solve_to(STEP_RELATIVE_TOLERANCE));
                        closer
                    }
                    first => first,
                }
            });
            match report {
                Ok(rep) => {
                    if let Some(rt) = trial_linkage {
                        self.canard_linkage = Some(rt);
                        self.applied_canard.set(
                            rt.state()
                                .delta_rad
                                .clamp(-self.card.canard_stop_rad, self.card.canard_stop_rad),
                        );
                    }
                    self.record_accepted(&rep);
                    if self.canard_linkage.is_some()
                        && let Ok(load) = self.evaluate_canard_hinge_load()
                        && let Some(rt) = self.canard_linkage.as_mut()
                    {
                        rt.set_observed_aero_hinge_moment_nm(load.total_nm);
                    }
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
            "{last_refusal} (not closed at any shorter step down to 1/{} either)",
            1_u32 << (STEP_RETRIES - 1)
        )))
    }

    fn record_accepted(&mut self, rep: &StepReport) {
        if let Some(body) = self.system.state::<RigidBodyState>(self.n_airframe) {
            self.last_cg_pos_world
                .set(from_vec3(body.pose().position_world()));
        }
        if let Some(bw) = self.boundary_wind.borrow_mut().as_mut() {
            bw.commit_to_time(self.system.time_s());
        }
        if let Some(path) = self.gust_path.borrow_mut().as_mut() {
            let target = (self.system.time_s() * fs_atmo::TICK_HZ).round() as i64;
            if target > path.tick() {
                let _ = advance_ou_bounded(path, target);
            }
        }
        if let Some(shaft) = self.system.state::<Motion>(self.n_prop_shaft) {
            self.last_omega_prop.set(shaft.velocity_m_s);
        }
        if let Some(ref mut strike_rt) = self.strike_runtime
            && let Some(body) = self.system.state::<RigidBodyState>(self.n_airframe)
            && let Some(shaft) = self.system.state::<Motion>(self.n_prop_shaft)
            && let Some(cnt) = self.system.state::<RailSkidContactState>(self.n_contact)
        {
            let t0 = (self.system.time_s() - rep.dt_s).max(0.0);
            strike_rt.observe_accepted_step(
                t0,
                rep.dt_s,
                from_vec3(body.pose().position_world()),
                body.pose().orientation(),
                shaft.position_m,
                shaft.velocity_m_s,
                cnt.wingtip_normal_n,
                cnt.wingtip_friction_n,
                cnt.canard_normal_n,
                cnt.canard_friction_n,
                cnt.strike_yaw_moment_nm,
            );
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
            commanded_warp_rad: self.warp_command_rad(),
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

    /// Words [`Self::air_into`] writes.
    #[must_use]
    pub fn air_len(&self) -> usize {
        let surfaces = self.system.state::<LiftingSurfaceState>(self.n_surfaces);
        crate::air::AIR_HEAD + 4 * surfaces.expect("surfaces state").gamma_anchor.len()
    }

    /// Write what the last accepted step says about the air into `out`: [`crate::air::AIR_HEAD`] words, then the
    /// circulation of every strip and the force on it, in the order given there. Before the first step the
    /// loads and circulations are zero.
    ///
    /// # Errors
    /// [`FlyerSystemError::InvalidSnapshotBuffer`] for a buffer of another length, and
    /// [`FlyerSystemError::AeroRefusal`] without [`SlipstreamCoupling::Reciprocal`], which alone reports the
    /// force on each strip.
    pub fn air_into(&self, out: &mut [f64]) -> Result<(), FlyerSystemError> {
        let (Some(strip_forces), SlipstreamCoupling::Reciprocal) =
            (self.p_surf_incident, self.slipstream_coupling)
        else {
            return Err(FlyerSystemError::AeroRefusal(
                "the force on each strip needs SlipstreamCoupling::Reciprocal".into(),
            ));
        };
        let gamma = &self
            .system
            .state::<LiftingSurfaceState>(self.n_surfaces)
            .expect("surfaces state")
            .gamma_anchor;
        let expected = self.air_len();
        if out.len() != expected {
            return Err(FlyerSystemError::InvalidSnapshotBuffer {
                expected,
                got: out.len(),
            });
        }
        let body = self
            .system
            .state::<RigidBodyState>(self.n_airframe)
            .expect("airframe state");
        let velocity = body
            .center_of_mass_velocity_world(self.mass_props)
            .map_err(|e| FlyerSystemError::RigidBody(e.to_string()))?;
        let read = |port: PortRef| {
            let v = self.system.last_output(port);
            [v[0], v[1], v[2]]
        };
        let (mut force, mut torque) = ([0.0; 3], [0.0; 3]);
        for (f, t) in self.p_airframe_loads {
            force = v3_add(force, read(f));
            torque = v3_add(torque, read(t));
        }
        let left = self.system.last_output(self.p_prop_l_loads);
        let right = self.system.last_output(self.p_prop_r_loads);
        let mut at = 0;
        let mut write = |words: &[f64]| {
            out[at..at + words.len()].copy_from_slice(words);
            at += words.len();
        };
        write(&[self.system.time_s()]);
        write(&from_vec3(body.pose().position_world()));
        write(&body.pose().orientation().components());
        write(&from_vec3(velocity));
        write(&from_vec3(
            self.mass_props
                .angular_velocity_body(body.angular_momentum_body()),
        ));
        write(&self.last_effective_wind.get());
        write(&[left[2], right[2], left[0], right[0]]);
        write(&force);
        write(&torque);
        write(&read(self.p_airframe_loads[3].0));
        write(&[self.system.last_output(self.p_drag_loads)[0]]);
        write(gamma);
        // The port gives the wing's push on the stream; the stream pushes the wing the other way.
        for &push in self.system.last_output(strip_forces) {
            write(&[-push]);
        }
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

    /// Parked in a gale the wing carries nearly all the weight, and the skids hold a fraction of a joule. The energy
    /// check must not mistake the rounding of a millimetre, taken from coordinates of metres, for energy made.
    #[test]
    fn a_machine_that_all_but_floats_on_its_skids_balances_its_energy() {
        let gate = CancelGate::new_clock_free();
        let card = FlyerDynamicCard::skid_landing_sandbox(6.0, 0.0);
        let contact = FlyerRailSkidContactComponent::new(card.clone());
        let mut state = RailSkidContactState::initial(&card).unwrap();
        let stale = state.clone();
        state.pos_world_m[2] = -card.skid_drop_m + 60.0 / card.sand_stiffness_n_per_m;
        with_cx(&gate, |cx| {
            for k in 0..400 {
                // Slow drifts and rockings of a few millimetres per second, none like another.
                let slow = |n: i32| 2.0e-3 * det::sin(f64::from(k * 7 + n * 13) + 0.1);
                let inputs = [
                    slow(0),
                    slow(1),
                    slow(2),
                    slow(3),
                    slow(4),
                    slow(5),
                    card.ambient_temp_k,
                ];
                check_component(
                    &contact,
                    &Case {
                        state: &state,
                        stale: &stale,
                        dt_s: 1.0 / 30.0,
                        inputs: &inputs,
                    },
                    cx,
                )
                .unwrap_or_else(|e| panic!("drift {k}: {e:?}"));
            }
        });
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
            "composed Flyer must brake sharply on sand, got vx={:.4} err={:?}",
            cs_end.vel_world_mps[0],
            composed_stop_err
        );
        assert!(
            cs_end.ground_skid_heat_j > 0.85 * 0.5 * card.mass_kg * 6.0 * 6.0,
            "composed sand skid friction must absorb dominant KE: ground_heat={:.1} J",
            cs_end.ground_skid_heat_j
        );
        assert_eq!(
            composed_stop_err, None,
            "the rollout must reach rest without a refused step"
        );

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
            (card.skid_drop_m - 0.1..card.skid_drop_m).contains(&s_end.altitude_m),
            "the aircraft must rest on its skids, a little way into the sand, got h={:.3} m",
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
        // Lateral motion emerges on the one rigid body from panel forces, with no lateral integrator:
        // - with the rudder fixed (1901) a warp to the right rolls right and swings the nose left (adverse yaw);
        // - with the rudder on the warp cables (1903) the nose follows the roll at the airspeed of the telegram, 31 mph.
        // Adverse yaw grows with the lift coefficient: in the slower level flight that 12 hp hold, the linked rudder no
        // longer reverses it and leaves less than a third.
        let dt = 1.0 / 120.0;
        let warped = |linked: bool, telegram_speed: bool| {
            let mut card = FlyerDynamicCard::airborne_trim_cruise(linked);
            if telegram_speed {
                let power_w = 17.0 / 12.0 * card.engine_power_w;
                card = card.with_engine_power(power_w).unwrap();
                assert!(
                    (card.initial_vel_world_mps[0] - 13.86).abs() < 0.1,
                    "{:?}",
                    card.initial_vel_world_mps
                );
            }
            let mut sim = FlyerFlightSystem::new(card).unwrap();
            let mut ctrl = sim.controls();
            ctrl.warp_cmd_rad = 0.08;
            sim.set_controls(ctrl);
            for _ in 0..60 {
                sim.step(dt).expect("warped step");
            }
            let s = sim.snapshot();
            assert!(s.used_weissinger_bemt);
            assert!(
                s.ledger_energy_residual_j.abs() < 1.0e-5,
                "ledger {:.3e} J",
                s.ledger_energy_residual_j
            );
            assert!(
                s.euler_rad[0] > 0.01 && s.euler_rad[0] < 0.8,
                "the right wing goes down: {:.4}",
                s.euler_rad[0]
            );
            (s.euler_rad[2], s.omega_body_rad_s[2])
        };
        for telegram_speed in [true, false] {
            let (fixed, fixed_rate) = warped(false, telegram_speed);
            let (linked, linked_rate) = warped(true, telegram_speed);
            println!(
                "telegram speed {telegram_speed}: yaw after 0.5 s, fixed rudder {fixed:.5}, linked {linked:.5} rad"
            );
            assert!(
                fixed < -1.0e-2 && fixed_rate < -1.0e-2,
                "a fixed rudder leaves the adverse yaw: {fixed:.5}"
            );
            if telegram_speed {
                assert!(
                    linked > 1.0e-3 && linked_rate > 0.0,
                    "the linked rudder reverses it: {linked:.5}, {linked_rate:.5}"
                );
            } else {
                assert!(
                    linked.abs() < fixed.abs() / 3.0,
                    "the linked rudder leaves less than a third: {linked:.5}"
                );
            }
        }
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
        // (60 ft = 18.288 m rail, 21 mph = 9.39 m/s headwind, rho = 1.294, NO catapult)
        // through the 6-DOF convergence system until it either lifts off the 60-ft rail
        // or clears the rail end and settles onto its ash skids.
        let card = FlyerDynamicCard::kitty_hawk_dec17_1903();
        let weight_n = card.mass_kg * GRAVITY_MPS2;
        let dc_trim = card.initial_canard_rad;
        let theta_target = card.level_pitch_rad;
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

        for _ in 0..800 {
            // Up to 20 s at 40 Hz: the rail roll takes about ten, then it climbs or comes down on the skids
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
                if post_event_ticks >= 80 {
                    // 2.0 s after leaving the rail or touching the sand: the nose drops as the truck lets go and the
                    // aircraft sinks for half a second before it climbs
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

    /// With the engine shut the propellers turn in the wind and carry little power. The energy check of their
    /// shaft once refused such a step at every length, after 6.3 s of this launch.
    #[test]
    fn a_launch_with_the_engine_shut_is_blown_back_without_a_refused_step() {
        let mut sim = FlyerFlightSystem::launched(
            FlyerDynamicCard::kitty_hawk_dec17_1903(),
            12.517,
            false,
            SlipstreamCoupling::Reciprocal,
        )
        .unwrap();
        let mut controls = sim.controls();
        controls.throttle = 0.0;
        sim.set_controls(controls);
        for _ in 0..300 {
            if let Err(error) = sim.step(1.0 / 30.0) {
                panic!("refused after {:.2} s: {error}", sim.snapshot().time_s);
            }
        }
        let s = sim.snapshot();
        assert!(
            s.pos_world_m[0] < -5.0,
            "the wind has it at {:?}",
            s.pos_world_m
        );
        assert!(s.omega_prop_rad_s > 0.0, "the wind turns the propellers");
        assert!(
            s.ledger_energy_residual_j.abs() < 1.0e-5,
            "energy residual {} J",
            s.ledger_energy_residual_j
        );
    }

    #[test]
    fn skid_landing_comes_to_rest_and_reports_stopped() {
        // Bead 3gc12.11.20.11: composed engine now advances through Omega == 0 at V = 6 m/s
        // cleanly (windmilling start-up + axial drag) and decelerates on sand to rest; the
        // rest-hold regression stays verified on the retained legacy oracle too.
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
        assert!(
            composed_saw_skids,
            "composed Flyer must reach Outcome::OnSkids"
        );
        assert_eq!(
            composed_err, None,
            "the skids must bring the Flyer to rest without a refused step"
        );
        assert_eq!(ce.outcome, Outcome::Stopped);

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
        // error it was computed from, by exactly that error or its authority, whichever is smaller. Held up that hard
        // the machine stalls and rolls over, and past `DAMPER_LEVEL_ROLL_RAD` the damper only slows the pitching.
        let mut error_positive = false;
        let mut error_negative = false;
        let mut rolled_over = false;
        let mut worst = 0.0_f64;
        for (held_rad, wanted_negative) in [(0.3, false), (-0.2, true)] {
            let mut ctrl = sim.controls();
            ctrl.delta_canard_rad = held_rad;
            sim.set_controls(ctrl);
            for _ in 0..60 {
                sim.step(1.0 / 30.0).unwrap();
                let s = sim.snapshot();
                assert_eq!(s.outcome, Outcome::Airborne, "the disturbance has not put it on the sand");
                let level = s.euler_rad[0].abs() <= DAMPER_LEVEL_ROLL_RAD;
                rolled_over |= !level;
                let attitude = if level {
                    s.euler_rad[1] - damper.pitch_ref_rad
                } else {
                    0.0
                };
                let error = damper.k_theta * attitude + damper.k_q * s.omega_body_rad_s[1];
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
        assert!(
            rolled_over,
            "the bank passed the limit of the attitude hold"
        );
        assert!(
            worst < 1.0e-12,
            "the correction is the error, clamped: off by {worst}"
        );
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
    fn a_wing_leveler_brings_the_wings_back_and_the_bare_aircraft_does_not() {
        let stop = WARP_STOP_1903_RAD;
        // The cradle over for half a second banks the aircraft; what its wings do then is the test.
        let banked = |leveler: Option<WingLeveler>, asked_rad: f64, seconds: f64| {
            let mut sim = FlyerFlightSystem::new_with_slipstream_coupling(
                FlyerDynamicCard::airborne_trim_cruise(true),
                SlipstreamCoupling::Reciprocal,
            )
            .expect("the aircraft builds");
            sim.set_assist(Some(PitchDamper::emergence_test(sim.card())));
            let mut banks = Vec::new();
            while sim.snapshot().time_s < 0.5 + seconds {
                let released = sim.snapshot().time_s >= 0.5;
                let mut controls = sim.controls();
                controls.warp_cmd_rad = if released { asked_rad } else { stop };
                sim.set_controls(controls);
                sim.set_wing_leveler(if released { leveler } else { None });
                sim.step(1.0 / 30.0).expect("a step in the air");
                let s = sim.snapshot();
                assert_eq!(s.outcome, Outcome::Airborne);
                if released {
                    let want = leveler.map_or(asked_rad, |l| {
                        (asked_rad - l.k_phi * s.euler_rad[0] - l.k_p * s.omega_body_rad_s[0])
                            .clamp(-stop, stop)
                    });
                    assert_eq!(s.commanded_warp_rad.to_bits(), want.to_bits());
                    banks.push(s.euler_rad[0]);
                }
            }
            banks
        };
        let held = banked(Some(WingLeveler::TUNED), 0.0, 8.0);
        let bare = banked(None, 0.0, 8.0);
        let asked = banked(Some(WingLeveler::TUNED), 0.05, 8.0);
        let last = |banks: &[f64]| banks[banks.len() - 1].to_degrees();
        println!(
            "bank after half a second of full warping {:.1} deg; 8 s later {:.2} deg with the leveller, {:.1} without; \
             {:.1} with the cradle a third over",
            held[0].to_degrees(),
            last(&held),
            last(&bare),
            last(&asked)
        );
        assert!(last(&held).abs() < 0.2 * held[0].to_degrees().abs());
        assert!(last(&bare).abs() > last(&held).abs());
        assert!(
            last(&asked) > last(&held) + 2.0,
            "the cradle asks for a bank to the right"
        );
        // On the rail it leaves the cradle's command alone.
        let mut sim = FlyerFlightSystem::new(FlyerDynamicCard::kitty_hawk_dec17_1903()).unwrap();
        sim.set_wing_leveler(Some(WingLeveler {
            k_phi: 1.0e6,
            k_p: 1.0e6,
        }));
        sim.step(1.0 / 30.0).unwrap();
        assert_eq!(sim.snapshot().commanded_warp_rad, 0.0);
    }

    #[test]
    fn a_launch_sets_its_wind_at_once_and_an_airborne_one_trims_in_it() {
        // A headwind blows along -x, and at rest it is the airspeed.
        let sim = FlyerFlightSystem::launched(
            FlyerDynamicCard::kitty_hawk_dec17_1903(),
            12.07,
            false,
            SlipstreamCoupling::Prescribed,
        )
        .unwrap();
        let s = sim.snapshot();
        assert!((s.wind_world_mps[0] + 12.07).abs() < 1.0e-12, "wind {:?}", s.wind_world_mps);
        assert!((s.airspeed_mps - 12.07).abs() < 1.0e-9, "airspeed at rest {}", s.airspeed_mps);
        // A launch that starts in the air has the trim airspeed in whatever wind it is given.
        let calm = FlyerDynamicCard::airborne_trim_cruise(true);
        let trim_speed_mps = calm.initial_vel_world_mps[0];
        let mut sim =
            FlyerFlightSystem::launched(calm, 5.0, true, SlipstreamCoupling::Prescribed).unwrap();
        let s = sim.snapshot();
        assert!((s.airspeed_mps - trim_speed_mps).abs() < 1.0e-9, "airspeed {}", s.airspeed_mps);
        assert!((s.vel_world_mps[0] - (trim_speed_mps - 5.0)).abs() < 1.0e-12);
        // The loads are solved by the first step: at the trim airspeed they still carry the weight.
        sim.step(1.0 / 30.0).unwrap();
        let s = sim.snapshot();
        assert!((s.lift_n - s.weight_n).abs() < 0.05 * s.weight_n, "still at trim: lift {}", s.lift_n);
        // Winds the model was not written for are refused before anything is built.
        for wind in [f64::NAN, 41.0, -41.0] {
            assert!(
                FlyerFlightSystem::launched(
                    FlyerDynamicCard::airborne_trim_cruise(true),
                    wind,
                    false,
                    SlipstreamCoupling::Prescribed
                )
                .is_err()
            );
        }
    }

    #[test]
    fn the_damper_waits_for_the_rail_on_the_recorded_launch() {
        // Check BOTH with ground effect in 35 mph (the wind alone lifts it off the rail, under real vortex images)
        // and without it in the 21 mph of the site (it runs to the rail end with lift below weight): in both
        // cases the pitch damper must stay strictly silent while the rail carries load.
        for (ground_effect, wind_mps) in [(true, 15.646_4), (false, 9.387_84)] {
            let mut card = FlyerDynamicCard::kitty_hawk_dec17_1903();
            card.ground_effect = ground_effect;
            card.wind_world_mps = [-wind_mps, 0.0, 0.0];
            let mut sim = FlyerFlightSystem::new(card.clone()).unwrap();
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
            let s = sim.snapshot();
            if ground_effect {
                assert!(s.rail_released, "the wind lifts it off the rail");
                assert!(
                    carried > 0,
                    "with ground effect, rail-roll lift exceeds weight before liftoff"
                );
            } else {
                // Without ground effect the lift never carries the weight along the 60-ft rail: it creeps over the end
                // and puts its nose in the sand with the tail still on the rail.
                assert_eq!(carried, 0);
                assert!(
                    s.pos_world_m[0] > 17.0 && s.skid_in_contact,
                    "x {:.2} m",
                    s.pos_world_m[0]
                );
            }
        }
    }

    /// The 1903 machine balances behind the place where it would hold its own pitch. Each launch here is trimmed
    /// for its balance and flown twice, hands off and with the same tap on the lever. How fast the tap takes it
    /// away from the flight it would have had is solved.
    #[test]
    fn a_centre_of_gravity_farther_forward_slows_the_departure() {
        let pitch_rad = |cg_forward_m: f64, tap_rad: f64| -> Vec<f64> {
            let card = FlyerDynamicCard::airborne_trim_cruise(true)
                .with_cg_forward(cg_forward_m)
                .expect("a balance the canard can hold");
            let rest = card.initial_canard_rad;
            let mut sim =
                FlyerFlightSystem::launched(card, 0.0, true, SlipstreamCoupling::Reciprocal)
                    .expect("the aircraft builds");
            let mut controls = sim.controls();
            let mut pitch = vec![sim.snapshot().euler_rad[1]];
            for step in 0..45 {
                controls.delta_canard_rad = rest + if step < 6 { tap_rad } else { 0.0 };
                sim.set_controls(controls);
                sim.step(1.0 / 30.0)
                    .expect("the first second and a half of flight");
                pitch.push(sim.snapshot().euler_rad[1]);
            }
            assert!(sim.snapshot().ledger_energy_residual_j.abs() < 1.0e-6);
            pitch
        };
        let departure_rad = |cg_forward_m: f64| {
            let (tapped, hands_off) = (pitch_rad(cg_forward_m, 0.02), pitch_rad(cg_forward_m, 0.0));
            for k in [0, 6, 15, 30, 45] {
                println!(
                    "centre of gravity {cg_forward_m:+.2} m forward, {:.1} s: hands off {:+.4} rad from trim, tapped {:+.4}",
                    k as f64 / 30.0,
                    hands_off[k] - hands_off[0],
                    tapped[k] - tapped[0]
                );
            }
            (tapped[45] - hands_off[45]).abs()
        };
        let [aft, registered, forward] = [-0.1, 0.0, 0.1].map(departure_rad);
        assert!(
            aft > registered && registered > 1.5 * forward,
            "{aft} {registered} {forward}"
        );
    }

    #[test]
    fn a_shifted_centre_of_gravity_moves_what_is_measured_from_it_and_nothing_else() {
        let card = FlyerDynamicCard::kitty_hawk_dec17_1903();
        assert_eq!(card.clone().with_cg_forward(0.0).unwrap(), card);
        let moved = card.clone().with_cg_forward(0.1).unwrap();
        for (point, before) in rail_truck_points(&moved)
            .into_iter()
            .zip(rail_truck_points(&FlyerDynamicCard {
                cg_forward_m: 0.0,
                ..moved.clone()
            }))
            .chain(
                skid_contact_points(&moved)
                    .into_iter()
                    .zip(skid_contact_points(&card)),
            )
        {
            // The truck's points lie on the rail at the rest pitch, so they move along it.
            let along = ((point[0] - before[0]).powi(2) + (point[2] - before[2]).powi(2)).sqrt();
            assert!((along - 0.1).abs() < 1.0e-12, "{point:?} {before:?}");
        }
        // It starts as deep in its truck as before: the centre of gravity rises with the chord it moves along.
        let into_truck = |c: &FlyerDynamicCard| c.initial_pos_world_m[2] + c.rail_cg_height_m;
        assert!((into_truck(&moved) - into_truck(&card)).abs() < 1.0e-12);
        assert!(moved.initial_pos_world_m[2] < card.initial_pos_world_m[2] - 0.007);
        assert_eq!(
            (moved.mass_kg, moved.iyy_kg_m2),
            (card.mass_kg, card.iyy_kg_m2)
        );
        for refused in [f64::NAN, MAX_CG_SHIFT_M + 0.01] {
            assert!(matches!(
                card.clone().with_cg_forward(refused),
                Err(FlyerSystemError::InvalidCard(_))
            ));
        }
    }

    fn wing_panels(droop_m: f64) -> Vec<Panel> {
        let mut card = FlyerDynamicCard::kitty_hawk_dec17_1903();
        card.wing_droop_m = droop_m;
        let (panels, ..) = build_flyer_surface_geometry(&design_of(&card), &card);
        panels
    }

    #[test]
    fn the_wings_droop_ten_inches_and_only_the_wings() {
        let (flat, drooped) = (wing_panels(0.0), wing_panels(WING_DROOP_1903_M));
        let laid_out = design_of(&FlyerDynamicCard::kitty_hawk_dec17_1903())
            .layout(0.0)
            .expect("the registered layout")
            .0;
        assert_eq!(flat[..laid_out.len()], laid_out[..]);
        let half_span_m = 0.5 * wright_openloop_v1().wing_span_m;
        let mut tips = 0;
        for (f, d) in flat.iter().zip(&drooped) {
            if !matches!(d.surface, SurfaceId::WingLower | SurfaceId::WingUpper) {
                assert_eq!(f, d);
                continue;
            }
            for (at, flat_at) in [(d.a, f.a), (d.b, f.b)] {
                let lower = at[2] - flat_at[2];
                assert!((lower - WING_DROOP_1903_M * at[1].abs() / half_span_m).abs() < 1.0e-12);
                if (at[1].abs() - half_span_m).abs() < 1.0e-9 {
                    tips += 1;
                    assert!((lower - WING_DROOP_1903_M).abs() < 1.0e-12);
                }
            }
            let edge = [d.b[0] - d.a[0], d.b[1] - d.a[1], d.b[2] - d.a[2]];
            assert!(v3_dot(edge, d.normal).abs() < 1.0e-12, "square to its edge");
            assert!((v3_norm(d.normal) - 1.0).abs() < 1.0e-12 && d.normal[2] < 0.0);
            // The upper side of a hanging half faces away from the middle.
            assert!(d.normal[1] * d.ctrl[1] > 0.0, "{:?} {:?}", d.ctrl, d.normal);
        }
        assert!(tips > 0);
    }

    /// Wind from the right pushes a wing with hanging tips over towards the wind and one with raised tips away from
    /// it. The flat wing is in between.
    #[test]
    fn a_crosswind_rolls_hanging_wings_towards_it() {
        let roll_rad_s = |droop_m: f64, crosswind_mps: f64| {
            let card = FlyerDynamicCard::airborne_trim_cruise(true);
            let design = FlyerDesign {
                wing_droop_m: droop_m,
                ..card.design()
            };
            let mut card = card.with_design(design).expect("it holds level flight");
            card.wind_world_mps = [0.0, crosswind_mps, 0.0];
            let mut sim = FlyerFlightSystem::new_with_slipstream_coupling(
                card,
                SlipstreamCoupling::Reciprocal,
            )
            .expect("the aircraft builds");
            for _ in 0..12 {
                sim.step(1.0 / 120.0).expect("a tenth of a second");
            }
            sim.snapshot().omega_body_rad_s[0]
        };
        let [hanging, flat, raised] =
            [WING_DROOP_1903_M, 0.0, -WING_DROOP_1903_M].map(|d| roll_rad_s(d, -3.0));
        let mirrored = roll_rad_s(WING_DROOP_1903_M, 3.0);
        println!(
            "roll rate after 0.1 s in 3 m/s from the right: hanging {hanging:+.5}, flat {flat:+.5}, raised {raised:+.5} rad/s; from the left {mirrored:+.5}"
        );
        assert!(hanging > flat && flat > raised);
        // The aircraft is the same on both sides, so the two should cancel to rounding. They cancel to 3.3e-4 because
        // the split of a wing's lift between its rows also blows on the upright rudders (frankensim-nhe73).
        assert!(
            (hanging + mirrored).abs() < 1.0e-3 * hanging.abs(),
            "{hanging} {mirrored}"
        );
    }

    /// The engine's own linearization: a centre of gravity farther forward gives a larger static margin and a slower
    /// departure, and the rate it gives is the rate at which the aircraft leaves level flight when it is flown.
    #[test]
    fn pitch_stability_is_the_flown_aircrafts() {
        let card = FlyerDynamicCard::airborne_trim_cruise(true);
        let rows = [-0.1, 0.0, 0.1].map(|cg_forward_m| {
            let card = card
                .clone()
                .with_cg_forward(cg_forward_m)
                .expect("a balance");
            let stability = card.pitch_stability().expect("linearized");
            println!("centre of gravity {cg_forward_m:+.2} m forward: {stability:?}");
            (card, stability)
        });
        for pair in rows.windows(2) {
            assert!(pair[0].1.static_margin < pair[1].1.static_margin);
            assert!(pair[0].1.growth_per_s > pair[1].1.growth_per_s);
        }
        // Papachristodoulou and Culick, in AIAA 2004-0211: centre of gravity at 29.7 % of the chord, neutral point at
        // 3.9 %.
        println!("published static margin {:.3}", 0.039 - 0.297);
        assert!(rows[1].1.static_margin < 0.0 && rows[1].1.growth_per_s > 0.0);

        // Two flights from level flight a hair apart, before they leave the neighbourhood of it.
        let flown = |nudge_rad: f64| {
            let mut card = rows[1].0.clone();
            card.initial_pitch_rad += nudge_rad;
            card.ground_effect = false;
            let mut sim = FlyerFlightSystem::new_with_slipstream_coupling(
                card,
                SlipstreamCoupling::Reciprocal,
            )
            .expect("the aircraft builds");
            let mut pitch = Vec::new();
            for _ in 0..360 {
                sim.step(1.0 / 240.0).expect("a second and a half");
                pitch.push(sim.snapshot().euler_rad[1]);
            }
            pitch
        };
        let (up, down) = (flown(1.0e-5), flown(-1.0e-5));
        let apart = |k: usize| (up[k] - down[k]).abs();
        let grown_per_s = (apart(359) / apart(239)).ln() / 0.5;
        println!("flown: grows at {grown_per_s:.4} per second");
        assert!((grown_per_s / rows[1].1.growth_per_s - 1.0).abs() < 0.1);
    }

    #[test]
    fn a_design_outside_its_limits_is_refused_by_name() {
        let card = FlyerDynamicCard::kitty_hawk_dec17_1903();
        let of_1903 = FlyerDesign::of_1903();
        assert_eq!(card.design(), of_1903);
        assert_eq!(FlyerDesign::from_values(of_1903.values()), of_1903);
        for (k, range) in FlyerDesign::ranges(Flyer::Of1903).iter().enumerate() {
            let [low, high] = range.limits;
            for flyer in [Flyer::Of1903, Flyer::Of1905] {
                let registered = FlyerDesign::ranges(flyer)[k].registered;
                assert_eq!(registered, flyer.design().values()[k]);
                assert!((low..=high).contains(&registered), "{}", range.name);
            }
            for outside in [
                low - 0.01 * (high - low),
                high + 0.01 * (high - low),
                f64::NAN,
            ] {
                let mut values = of_1903.values();
                values[k] = outside;
                let refused = card
                    .clone()
                    .with_design(FlyerDesign::from_values(values))
                    .expect_err("outside its limits")
                    .to_string();
                assert!(refused.contains(range.name), "{refused}");
            }
        }
    }

    /// The Flyer III of 1905 against what is published about it and was not put in: its neutral point, the speed of
    /// its long flight, and the simulator pilots' verdict that it needs much less attention than the machine of 1903.
    #[test]
    fn the_flyer_of_1905_is_steadier_than_that_of_1903() {
        let [old, new] = [Flyer::Of1903, Flyer::Of1905].map(|flyer| {
            assert_eq!(Flyer::of_year(flyer.year()), Some(flyer));
            let card = FlyerDynamicCard::airborne_level(flyer);
            card.validate().expect("a whole card");
            assert_eq!(card.design(), flyer.design());
            let stability = card.pitch_stability().expect("linearized");
            println!(
                "{flyer:?}: level at {:.2} m/s, pitch {:.2} deg, canard {:.2} deg, propellers {:.0} rpm, {stability:?}",
                card.level_speed_mps,
                card.level_pitch_rad.to_degrees(),
                card.initial_canard_rad.to_degrees(),
                card.initial_omega_prop_rad_s * 60.0 / core::f64::consts::TAU,
            );
            (card, stability)
        });
        assert_eq!(Flyer::of_year(1904.0), None);
        // Papachristodoulou and Culick, in AIAA 2004-0211: 14.6 % of the chord ahead of the leading edge, with the
        // centre of gravity 12.8 % behind it. On 5 October 1905 it covered 24 miles in 39 min 23.8 s, in circles.
        println!(
            "published for 1905: static margin {:.3}, {:.1} m/s over the ground, 490 rpm",
            -0.146 - 0.128,
            24.0 * 1609.344 / (39.0 * 60.0 + 23.8)
        );
        assert!(new.1.static_margin < 0.0);
        assert!(new.1.growth_per_s < old.1.growth_per_s);
        assert!(new.0.level_speed_mps > old.0.level_speed_mps);
        assert!(new.0.initial_canard_rad.abs() < new.0.canard_stop_rad);
        // Its elevator is where the side view of 1905 has it, 11.7 ft ahead of the wing's leading edge.
        let design = design_of(&new.0);
        let quarter_m = design.canard_x_le_m - 0.25 * design.canard_chord_m;
        assert!((quarter_m - 11.7 * 0.3048).abs() < 0.1, "{quarter_m}");
    }

    /// A larger elevator is a larger pair of planes at the same place, and a wider warping travel is one the pilot can
    /// use.
    #[test]
    fn elevator_and_warping_follow_the_design() {
        let card = FlyerDynamicCard::airborne_trim_cruise(true);
        let changed = card
            .clone()
            .with_design(FlyerDesign {
                elevator_area_m2: 6.0,
                warp_stop_rad: 0.2,
                ..card.design()
            })
            .expect("it holds level flight");
        let (before, after) = (design_of(&card), design_of(&changed));
        assert!((2.0 * after.canard_span_m * after.canard_chord_m - 6.0).abs() < 1.0e-12);
        let quarter = |d: &OpenLoopDesign| d.canard_x_le_m - 0.25 * d.canard_chord_m;
        assert!((quarter(&after) - quarter(&before)).abs() < 1.0e-12);
        let (a, b) = (
            card.pitch_stability().expect("1903"),
            changed.pitch_stability().expect("a larger elevator"),
        );
        println!("elevator 1903 {a:?}, 6 m2 {b:?}");
        // It stands ahead of the centre of gravity: more of it takes the neutral point farther forward.
        assert!(b.static_margin < a.static_margin);
        let rolled = |card: FlyerDynamicCard| {
            let mut sim = FlyerFlightSystem::new_with_slipstream_coupling(
                card,
                SlipstreamCoupling::Reciprocal,
            )
            .expect("the aircraft builds");
            let mut controls = sim.controls();
            controls.warp_cmd_rad = 0.2;
            sim.set_controls(controls);
            for _ in 0..12 {
                sim.step(1.0 / 120.0).expect("a tenth of a second");
            }
            sim.snapshot().omega_body_rad_s[0]
        };
        let (narrow, wide) = (
            rolled(card.clone()),
            rolled(FlyerDynamicCard {
                warp_stop_rad: 0.2,
                ..card
            }),
        );
        println!(
            "roll rate after 0.1 s of full warping: {narrow:.4} at 0.148 rad, {wide:.4} at 0.2 rad"
        );
        assert!((wide / narrow - 0.2 / WARP_STOP_1903_RAD).abs() < 0.1);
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
            let mut sim =
                FlyerFlightSystem::launched(card, 0.0, false, SlipstreamCoupling::Prescribed)
                    .unwrap();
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
        /// Largest departure of the energy ledger from closed [J].
        worst_ledger_j: f64,
        /// Mean wall time of a step [ms].
        step_ms: f64,
    }

    /// Fly a launch the way the page does: the lever at its trim, full throttle, the wind steady or with the page's
    /// gusts for `gust_seed`, steps of 1/30 s, until the aircraft is at rest or `limit_s` has passed.
    fn fly_like_the_page(
        card: FlyerDynamicCard,
        headwind_mps: f64,
        assist: bool,
        starts_in_air: bool,
        limit_s: f64,
        coupling: SlipstreamCoupling,
        gust_seed: Option<u64>,
    ) -> LaunchFacts {
        let mut sim =
            FlyerFlightSystem::launched(card.clone(), headwind_mps, starts_in_air, coupling)
                .unwrap();
        if assist {
            sim.set_assist(Some(PitchDamper::emergence_test(&card)));
        }
        sim.set_gusts(gust_seed.map(FlyerGustSpec::kitty_hawk_dec17_estimated))
            .unwrap();
        let started = std::time::Instant::now();
        let mut steps = 0.0_f64;
        let mut facts = LaunchFacts {
            rail_exit_time_s: None,
            rail_exit_airspeed_mps: 0.0,
            flown_s: 0.0,
            peak_altitude_m: 0.0,
            x_m: 0.0,
            time_s: 0.0,
            outcome: Outcome::OnRail,
            refused: None,
            worst_ledger_j: 0.0,
            step_ms: 0.0,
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
            facts.worst_ledger_j = facts.worst_ledger_j.max(s.ledger_energy_residual_j.abs());
            steps += 1.0;
            if s.outcome == Outcome::Stopped {
                break;
            }
        }
        facts.step_ms = started.elapsed().as_secs_f64() * 1.0e3 / steps.max(1.0);
        facts
    }

    /// What a visitor may do to the machine, flown as the page flies it: the lever left alone or thrown from stop to
    /// stop every two seconds, the hip cradle hard over one way and then the other; the page's gusts, as strong as the
    /// wind is; full power until a second after landing. Until the aircraft is at rest or `limit_s` has passed.
    /// Returns the refusal, if any, the steps taken, the most a step was shortened and the ledger's worst departure [J].
    fn visitor_flight(
        seed: u64,
        headwind_mps: f64,
        pattern: usize,
        limit_s: f64,
    ) -> (Option<String>, u32, u32, f64) {
        let card = FlyerDynamicCard::kitty_hawk_dec17_1903();
        let mut sim = FlyerFlightSystem::launched(
            card.clone(),
            headwind_mps,
            false,
            SlipstreamCoupling::Reciprocal,
        )
        .unwrap();
        if seed % 2 == 0 {
            sim.set_assist(Some(PitchDamper::emergence_test(&card)));
        }
        if headwind_mps > 0.0 {
            let mut gusts = FlyerGustSpec::kitty_hawk_dec17_estimated(seed);
            gusts.sigma_mps = gusts.sigma_mps.map(|s| s * headwind_mps / 12.07);
            sim.set_gusts(Some(gusts)).unwrap();
        }
        let (mut steps, mut shortened, mut ledger_j) = (0, 0, 0.0_f64);
        let (mut down_since_s, mut throttle) = (None, 1.0);
        loop {
            let s = sim.snapshot();
            if s.outcome == Outcome::OnSkids {
                let since_s = *down_since_s.get_or_insert(s.time_s);
                if s.time_s - since_s >= 1.0 {
                    throttle = 0.0;
                }
            } else {
                down_since_s = None;
            }
            if s.outcome == Outcome::Stopped || s.time_s >= limit_s {
                return (None, steps, shortened, ledger_j);
            }
            let stop = card.canard_stop_rad;
            let (lever, warp) = match pattern {
                0 => (0.0, 0.0),
                1 => (
                    if (0.5 * s.time_s) as u32 % 2 == 0 {
                        stop
                    } else {
                        -stop
                    },
                    0.0,
                ),
                _ => (0.0, if s.time_s < 3.0 { 0.148 } else { -0.148 }),
            };
            sim.set_controls(FlyerControls {
                delta_canard_rad: (card.initial_canard_rad + lever).clamp(-stop, stop),
                warp_cmd_rad: warp,
                throttle,
                ..sim.controls()
            });
            if let Err(error) = sim.step(1.0 / 30.0) {
                return (
                    Some(format!("t={:.2} s: {error}", s.time_s)),
                    steps,
                    shortened,
                    ledger_j,
                );
            }
            let s = sim.snapshot();
            steps += 1;
            shortened = shortened.max(s.shortenings);
            ledger_j = ledger_j.max(s.ledger_energy_residual_j.abs());
        }
    }

    /// Bead 3gc12.29.49: whatever the wind and the pilot do, the engine flies it to the end. `seeds` gust seeds by five
    /// headwinds by three hands on the controls, the pitch assist on for the even seeds.
    fn visitor_flights(seeds: u64, limit_s: f64) {
        let winds = [0.0, 7.0, 11.0, 12.07, 15.6];
        // Dead calm has no gusts, so two seeds, with and without the assist, are all there is.
        let flights: Vec<_> = (0..seeds)
            .flat_map(|seed| winds.map(|wind| (seed, wind)))
            .filter(|&(seed, wind)| wind > 0.0 || seed < 2)
            .flat_map(|(seed, wind)| [0, 1, 2].map(|pattern| (seed, wind, pattern)))
            .collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let started = std::time::Instant::now();
        let mut flown: Vec<_> = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..6)
                .map(|_| {
                    scope.spawn(|| {
                        let mut mine = Vec::new();
                        while let Some(&(seed, wind, pattern)) =
                            flights.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                        {
                            mine.push((
                                (seed, wind, pattern),
                                visitor_flight(seed, wind, pattern, limit_s),
                            ));
                        }
                        mine
                    })
                })
                .collect();
            threads
                .into_iter()
                .flat_map(|thread| thread.join().unwrap())
                .collect()
        });
        flown.sort_by(|a, b| b.1.2.cmp(&a.1.2).then(b.1.3.total_cmp(&a.1.3)));
        let steps: u32 = flown.iter().map(|f| f.1.1).sum();
        eprintln!(
            "VISITORS {} flights, {steps} steps in {:.0} s; the hardest:",
            flown.len(),
            started.elapsed().as_secs_f64()
        );
        for (case, (refused, steps, shortened, ledger_j)) in flown
            .iter()
            .enumerate()
            .filter(|(k, f)| *k < 20 || f.1.0.is_some())
            .map(|(_, f)| f)
        {
            eprintln!(
                "  {case:?}: {steps} steps, shortened {shortened}x, ledger {ledger_j:.1e} J, {refused:?}"
            );
        }
        assert_eq!(
            flown.iter().filter(|f| f.1.0.is_some()).count(),
            0,
            "refused flights"
        );
        assert!(
            flown.iter().all(|f| f.1.3 < 1.0e-6),
            "the ledger closes on every flight"
        );
    }

    #[test]
    fn a_visitor_flies_in_any_wind_with_any_hand_on_the_lever() {
        visitor_flights(2, 8.0);
    }

    /// The whole survey, in an optimized build: `cargo test --release -- --ignored visitors_fly`.
    #[test]
    #[ignore = "2406 flights: minutes in an optimized build"]
    fn two_hundred_visitors_fly_in_five_winds() {
        visitor_flights(200, 12.0);
    }

    /// Level flight, found by the solver, is level flight: hands off, the first second keeps the height, the speed and
    /// the propellers' speed. (After that the aircraft leaves it by itself: it is unstable.)
    #[test]
    fn level_flight_stays_level_for_a_second() {
        let card = FlyerDynamicCard::airborne_trim_cruise(true);
        let level = Flyer::Of1903.level();
        println!("{level:?}");
        let mut sim =
            FlyerFlightSystem::launched(card, 0.0, true, SlipstreamCoupling::Reciprocal).unwrap();
        let start = sim.snapshot();
        for _ in 0..30 {
            sim.step(1.0 / 30.0).unwrap();
        }
        let s = sim.snapshot();
        println!(
            "after 1 s: height {:+.3} m, speed {:+.3} m/s, pitch {:+.4} rad, propellers {:.1} rpm, thrust {:.0} N, drag {:.0} N, lift {:.0} N of {:.0} N",
            s.altitude_m - start.altitude_m,
            s.airspeed_mps - level.speed_mps,
            s.euler_rad[1] - level.alpha_rad,
            s.omega_prop_rad_s * 60.0 / core::f64::consts::TAU,
            s.thrust_n,
            s.drag_n,
            s.lift_n,
            s.weight_n
        );
        assert!((s.altitude_m - start.altitude_m).abs() < 0.05);
        assert!((s.airspeed_mps - level.speed_mps).abs() < 0.05);
        assert!((s.omega_prop_rad_s - level.omega_prop_rad_s).abs() < 0.1);
    }

    /// The page's result card quotes these numbers. Run by hand (`--ignored`): it flies every launch the page offers
    /// in five headwinds, the 1903 one with three gust seeds as well, under the one-way and the reciprocal wake.
    #[test]
    #[ignore]
    fn page_launches_report_their_outcomes() {
        let steady: &[Option<u64>] = &[None];
        let gusty: &[Option<u64>] = &[None, Some(1), Some(2), Some(3)];
        for coupling in [
            SlipstreamCoupling::Prescribed,
            SlipstreamCoupling::Reciprocal,
        ] {
            let (mut flown, mut refused) = (0_u32, 0_u32);
            for (name, card, default_wind, starts_in_air, seeds) in [
                (
                    "kittyHawkDec17",
                    FlyerDynamicCard::kitty_hawk_dec17_1903(),
                    12.070_08,
                    false,
                    gusty,
                ),
                (
                    "huffman1904Catapult",
                    FlyerDynamicCard::huffman_1904_catapult(),
                    2.0,
                    false,
                    steady,
                ),
                (
                    "airborneTrim",
                    FlyerDynamicCard::airborne_trim_cruise(true),
                    0.0,
                    true,
                    steady,
                ),
            ] {
                for assist in [false, true] {
                    for headwind in [default_wind, 0.0, default_wind + 5.0, 17.9, 11.0] {
                        for &seed in seeds {
                            let f = fly_like_the_page(
                                card.clone(),
                                headwind,
                                assist,
                                starts_in_air,
                                30.0,
                                coupling,
                                seed,
                            );
                            flown += 1;
                            refused += u32::from(f.refused.is_some());
                            eprintln!(
                                "LAUNCH {coupling:?} {name} wind={headwind:.2} gust={seed:?} assist={assist}: rail_exit_t={:.2} rail_exit_airspeed={:.2} flown_s={:.2} peak_alt_m={:.2} x_end_m={:.2} t_end_s={:.2} outcome={:?} ledger_j={:.1e} step_ms={:.2} refused={:?}",
                                f.rail_exit_time_s.unwrap_or(f64::NAN),
                                f.rail_exit_airspeed_mps,
                                f.flown_s,
                                f.peak_altitude_m,
                                f.x_m,
                                f.time_s,
                                f.outcome,
                                f.worst_ledger_j,
                                f.step_ms,
                                f.refused
                            );
                        }
                    }
                }
            }
            eprintln!("LAUNCHES {coupling:?}: {flown} flown, {refused} stopped by a refusal");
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

    /// Rolling along the rail without climbing or sinking, the aircraft is held back by the friction coefficient times
    /// its weight. (The recorded launch cannot check this: a fifth more friction hardly changes its speed.)
    #[test]
    fn the_rail_holds_a_rolling_aircraft_back_by_its_weight_times_the_friction() {
        let gate = CancelGate::new_clock_free();
        with_cx(&gate, |cx| {
            let held_back_n = |rail_mu: f64| {
                let mut card = FlyerDynamicCard::kitty_hawk_dec17_1903();
                card.rail_mu = rail_mu;
                let mut state = RailSkidContactState::initial(&card).unwrap();
                state.pos_world_m[2] = -card.rail_cg_height_m
                    + card.mass_kg * GRAVITY_MPS2 / (4.0 * card.rail_point_stiffness_n_per_m);
                let inputs = [-2.0, 0.0, 0.0, 0.0, 0.0, 0.0, card.ambient_temp_k];
                let mut outputs = [0.0; 7];
                FlyerRailSkidContactComponent::new(card)
                    .propose(
                        &state,
                        1.0 / 60.0,
                        &inputs,
                        &mut state.clone(),
                        &mut outputs,
                        cx,
                    )
                    .unwrap();
                -outputs[0]
            };
            let card = FlyerDynamicCard::kitty_hawk_dec17_1903();
            let expected_n = card.rail_mu * card.mass_kg * GRAVITY_MPS2;
            let off = |friction_n: f64| (friction_n / expected_n - 1.0).abs();
            assert!(
                off(held_back_n(card.rail_mu)) < 0.001,
                "{} N",
                held_back_n(card.rail_mu)
            );
            assert!(
                off(held_back_n(1.2 * card.rail_mu)) > 0.1,
                "a fifth too much friction shows"
            );
        });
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

            // 3. Front pads off the end of the rail, and a gust blowing the aircraft back over it: those pads stay
            // off, the rear ones carry on, and the energy balances.
            let card = FlyerDynamicCard::kitty_hawk_dec17_1903();
            let contact = FlyerRailSkidContactComponent::new(card.clone());
            let mut state = RailSkidContactState::initial(&card).unwrap();
            state.pos_world_m[0] = card.rail_length_m - 1.0;
            state.pos_world_m[2] += 0.008;
            let mut next = state.clone();
            let mut outputs = [0.0; 7];
            let mut ahead = |state: &RailSkidContactState, v_mps: f64| {
                let inputs = [-v_mps, 0.0, -0.05, 0.0, 0.0, 0.0, card.ambient_temp_k];
                let dt_s = 1.0 / 30.0;
                let done = contact
                    .propose(state, dt_s, &inputs, &mut next, &mut outputs, cx)
                    .unwrap();
                let Proposal::Step(receipt) = done else {
                    panic!("{done:?}")
                };
                let work_j = -(outputs[0] * v_mps + outputs[2] * 0.05) * dt_s;
                let kept_j = receipt.stored_change_j + receipt.dissipated_j;
                assert!(
                    (work_j - kept_j).abs() < 1.0e-9 * (work_j.abs() + 1.0),
                    "{work_j} J in, {kept_j} J kept"
                );
                check_port_tangent(
                    &contact,
                    &Case {
                        state,
                        stale: state,
                        dt_s,
                        inputs: &inputs,
                    },
                    1.0e-6,
                    1.0e-6,
                    cx,
                )
                .expect("the derivative stays finite and right past the end of the rail");
                next.clone()
            };
            state.pos_world_m[0] = card.rail_length_m - 1.19;
            let off = ahead(&state, 0.0);
            assert_eq!(
                off.pads_past_end,
                [true, true, false, false],
                "the front pads are 1.2 m ahead"
            );
            let back = ahead(&off, -3.0);
            assert!(
                back.pos_world_m[0] + 1.2 < card.rail_length_m,
                "blown back over the rail"
            );
            assert_eq!(back.pads_past_end, off.pads_past_end);
            assert!(back.on_rail, "the rear pads still carry it");

            // 4. Airborne (no contact active)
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
        // exact `fs-wing` flat-plane vortex images at the EXACT same state (on the rail,
        // V_air = 15.0 m/s, launch pitch & trim canard) against an independent analytic
        // single-bound-vortex image pair estimate at the same height.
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
        // -> ground speed ~2.93 m/s along the rail, zero angular rates.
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

        // Independent single-bound-vortex image pair estimate, b = 12.29 m:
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
            // Nonzero pitch + roll at rail height so tilted GroundPlane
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
            .expect("ground-effect Weissinger+BEMT PortTangent conforms on the rail");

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

        // The one-way slipstream has no wake power port. The separated wing now takes up more than the work the jet
        // does on it unaccounted, so the same launch goes through there too.
        let f = fly_like_the_page(
            FlyerDynamicCard::kitty_hawk_dec17_1903(),
            0.0,
            false,
            false,
            1.0,
            SlipstreamCoupling::Prescribed,
            None,
        );
        assert!(f.refused.is_none(), "calm one-way launch: {:?}", f.refused);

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
    fn ground_effect_and_slipstream_act_the_right_way_on_the_launches() {
        // This test once held the composed engine to the retired one within a few per cent. The retired wing lifts a
        // quarter more than the full-scale wind tunnel measured (see `tunnel.rs`), so agreeing with it is no merit; what
        // stays are the signs and sizes the two effects must have, one state and one launch at a time.
        let fixed = |card: &FlyerDynamicCard, speed_mps: f64, ground: bool, slipstream: bool| {
            let mut card = card.clone();
            card.wind_world_mps = [-speed_mps, 0.0, 0.0];
            card.initial_vel_world_mps = [0.0; 3];
            card.ground_effect = ground;
            let mut sim = FlyerFlightSystem::new_with_slipstream(card, slipstream).unwrap();
            sim.step(1.0e-3).unwrap();
            sim.snapshot()
        };
        // The lift and the time 10 m down the rail, and the time of leaving it. A catapult launch lifts a hair before
        // the rail ends; whether the truck lets go then or the aircraft settles back first is a matter of newtons, so
        // times of leaving do not compare two launches.
        let launch = |card: &FlyerDynamicCard, ground: bool, slipstream: bool| {
            let mut card = card.clone();
            card.ground_effect = ground;
            let mut sim = FlyerFlightSystem::new_with_slipstream(card.clone(), slipstream).unwrap();
            sim.set_assist(Some(PitchDamper::emergence_test(&card)));
            let (mut at_ten_m, mut exit_s) = (None, f64::INFINITY);
            for _ in 0..600 {
                sim.step(1.0 / 30.0).expect("launch step");
                let s = sim.snapshot();
                if at_ten_m.is_none() && s.pos_world_m[0] >= 10.0 {
                    assert!(!s.rail_released, "still on the rail");
                    at_ten_m = Some((s.lift_n, s.time_s));
                }
                if s.rail_released && exit_s.is_infinite() {
                    exit_s = s.time_s;
                }
            }
            let residual_j = sim.snapshot().ledger_energy_residual_j;
            assert!(
                residual_j.abs() < 1.0e-9,
                "ledger residual {residual_j:.3e} J"
            );
            let (lift_n, ten_m_s) = at_ten_m.expect("the aircraft rolls 10 m");
            (lift_n, ten_m_s, exit_s)
        };
        for (name, card) in [
            ("17 December", FlyerDynamicCard::kitty_hawk_dec17_1903()),
            ("catapult", FlyerDynamicCard::huffman_1904_catapult()),
        ] {
            for speed_mps in [12.0, 15.0] {
                let near = fixed(&card, speed_mps, true, true);
                let free = fixed(&card, speed_mps, false, true);
                let still = fixed(&card, speed_mps, true, false);
                println!(
                    "{name} {speed_mps} m/s: lift {:.0} N, ground {:+.0} N, slipstream {:+.1} N; drag {:.0} N, ground {:+.0} N",
                    near.lift_n,
                    near.lift_n - free.lift_n,
                    near.lift_n - still.lift_n,
                    near.drag_n,
                    near.drag_n - free.drag_n
                );
                assert!(near.lift_n > free.lift_n, "[{name}] the ground adds lift");
                // At one attitude the ground raises lift, and with it what drag is left of the induced part. What it
                // takes away shows in the drag that each newton of lift costs.
                assert!(
                    near.drag_n / near.lift_n < 0.9 * free.drag_n / free.lift_n,
                    "[{name}] the ground takes induced drag away"
                );
                assert!(
                    (10.0..=50.0).contains(&(near.lift_n - still.lift_n)),
                    "[{name}] the propellers draw air over the wings"
                );
            }
            let (lift_near, ten_near, exit_near) = launch(&card, true, true);
            let (lift_free, _, _) = launch(&card, false, true);
            let (_, ten_still, exit_still) = launch(&card, true, false);
            println!(
                "{name}: 10 m at {ten_near:.2} s, {ten_still:.2} s without slipstream; lift there {lift_near:.0} N, {lift_free:.0} N without ground; leaves at {exit_near:.2} s, {exit_still:.2} s without slipstream"
            );
            assert!(
                lift_near > lift_free,
                "[{name}] the ground adds lift on the rail"
            );
            assert!(exit_near < 12.0, "[{name}] the aircraft leaves the rail");
            assert!(
                (ten_near - ten_still).abs() < 0.1,
                "[{name}] the slipstream lifts and drags: no great change of time"
            );
        }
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
