//! Convergence-architecture dynamic planar Roomba cleaner (US 6,594,844).
//!
//! Composes the autonomous Roomba cleaner as three independently conformant
//! [`fs_ports::component::Component`]s with exact [`PortTangent`]s stepped
//! atomically by [`fs_system::System`] under a persistent [`fs_exec::CancelGate`],
//! [`fs_alloc::ArenaPool`], and [`fs_system::Ledger`] (bead
//! `frankensim-rc-1109-root-3gc12.13.4`):
//!
//! 0. `wheel_drive` ([`DifferentialWheelDriveComponent`], `Class::Smooth` +
//!    [`PortTangent`]): twin driven wheels spaced by `ROOMBA_TRACK_WIDTH_M`
//!    (`0.24 m`) with finite tire-floor traction conductance (slip dissipation),
//!    Coulomb + viscous floor rolling resistance, lateral tire scrub drag, and
//!    yaw scrub torque. All wheel/floor dissipation flows to `wheel_floor_ambient`.
//! 1. `chassis_2d` ([`RoombaChassis2dComponent`], `Class::ExactLinear` +
//!    [`PortTangent`]): planar 3-DOF rigid body `(x, y, heading, vx, vy, omega)`
//!    with mass `m` and yaw inertia `I_z`, conserving kinetic energy identically
//!    across its `drive` and `bumper` power bonds.
//! 2. `bumper_contact` ([`BumperWallContactComponent`], `Class::Smooth` +
//!    [`PortTangent`]): unilateral viscoelastic spring-mounted bumper of radius
//!    `ROOMBA_BUMPER_RADIUS_M` (`0.17 m`) against all four room walls and
//!    declared rectangular obstacles (`RectCollider`), using an exact discrete-
//!    gradient contact potential so First- and Second-Law balance closes even on
//!    oblique corner impacts. The autonomous redirect state machine reacts only
//!    to physical bumper contact force exceeding `bumper_switch_force_n` or
//!    optical cliff detection — never teleporting or projecting coordinates.
//!
//! ## Card provenance disclosure
//! US 6,594,844 (2003) prints optical cliff/wall redirect logic without chassis
//! mass, inertia, bumper stiffness, or floor friction coefficients.
//! [`RoombaDynamicCard::nominal_2003_cleaner`] is an explicit, user-overridable
//! engineering reference card using the shared `fs-mbd::roomba` geometry
//! (`R_bump = 0.17 m`, `track = 0.24 m`, `R_wheel = 0.035 m`).

use core::cell::RefCell;
use core::fmt;
use core::num::NonZeroUsize;
use std::rc::Rc;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_mbd::roomba::{
    ROOMBA_BUMPER_RADIUS_M, ROOMBA_TRACK_WIDTH_M, ROOMBA_WHEEL_RADIUS_M, RectCollider, RoombaMode,
};
use fs_ports::component::{
    Class, Component, PortRole, PortSpec, PortTangent, Proposal, Receipt,
};
use fs_ports::{PortKind, StableId};
use fs_system::{
    Ledger, NodeId, RouteTemperature, SolveConfig, StepReport, System, SystemBuilder, SystemError,
    heat_sink,
};

/// Standard gravity [m/s^2].
pub const STANDARD_GRAVITY_M_S2: f64 = 9.80665;

/// Standard ambient room temperature [K].
pub const AMBIENT_TEMP_K: f64 = 293.15;

/// Smooth regularization speed for floor Coulomb rolling resistance `tanh(v / v_reg)` [m/s].
const FLOOR_COULOMB_V_REG_M_S: f64 = 1.0e-3;

/// Smooth regularization angular speed for yaw Coulomb scrub resistance [rad/s].
const YAW_COULOMB_W_REG_RAD_S: f64 = 5.0e-3;

/// Smooth asperity run-in length for unilateral bumper contact damping [m].
const BUMPER_DAMP_SMOOTH_M: f64 = 5.0e-4;

/// Default deterministic substep for stiff bumper contact resolution [s] (500 Hz).
pub const DEFAULT_SUBSTEP_S: f64 = 2.0e-3;

/// Refusal type for the Roomba convergence components.
#[derive(Debug, Clone, PartialEq)]
pub enum RoombaComponentError {
    /// Execution was cancelled via `Cx`.
    Cancelled,
    /// Non-positive or non-finite step duration [s].
    InvalidStep(f64),
    /// Non-finite wire input.
    NonFiniteInput(&'static str),
    /// Non-positive or non-finite temperature [K].
    InvalidTemperature(f64),
    /// Invalid declared engineering card parameter.
    InvalidCard(&'static str),
}

impl fmt::Display for RoombaComponentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => write!(f, "roomba component step cancelled"),
            Self::InvalidStep(dt) => write!(f, "invalid step duration {dt} s"),
            Self::NonFiniteInput(name) => write!(f, "non-finite input `{name}`"),
            Self::InvalidTemperature(t) => write!(f, "invalid temperature {t} K"),
            Self::InvalidCard(msg) => write!(f, "invalid roomba card: {msg}"),
        }
    }
}

impl std::error::Error for RoombaComponentError {}

fn sid(name: &str) -> StableId {
    StableId::new(name).expect("valid static StableId")
}

fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).expect("non-zero port width")
}

fn check_step_and_inputs(
    dt_s: f64,
    inputs: &[f64],
    cx: &Cx<'_>,
) -> Result<(), RoombaComponentError> {
    cx.checkpoint()
        .map_err(|_| RoombaComponentError::Cancelled)?;
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(RoombaComponentError::InvalidStep(dt_s));
    }
    if inputs.iter().any(|v| !v.is_finite()) {
        return Err(RoombaComponentError::NonFiniteInput("wire"));
    }
    Ok(())
}

/// Declared engineering reference card for the dynamic planar Roomba cleaner.
#[derive(Debug, Clone, PartialEq)]
pub struct RoombaDynamicCard {
    /// Total robot chassis + battery mass [kg].
    pub mass_kg: f64,
    /// Planar yaw moment of inertia about vertical center axis [kg·m^2].
    pub yaw_inertia_kg_m2: f64,
    /// Circular bumper outer radius [m] (defaults to `ROOMBA_BUMPER_RADIUS_M`).
    pub bumper_radius_m: f64,
    /// Distance between left and right driven wheels [m] (defaults to `ROOMBA_TRACK_WIDTH_M`).
    pub track_width_m: f64,
    /// Driven wheel radius [m] (defaults to `ROOMBA_WHEEL_RADIUS_M`).
    pub wheel_radius_m: f64,
    /// Rectangular room interior width along world `x` (`[-W/2, +W/2]`) [m].
    pub room_width_m: f64,
    /// Rectangular room interior height along world `y` (`[-H/2, +H/2]`) [m].
    pub room_height_m: f64,
    /// Initial chassis `x` coordinate [m].
    pub initial_x_m: f64,
    /// Initial chassis `y` coordinate [m].
    pub initial_y_m: f64,
    /// Initial chassis heading angle [rad].
    pub initial_heading_rad: f64,
    /// Initial forward speed along initial heading [m/s].
    pub initial_speed_m_s: f64,
    /// Nominal forward cruise speed command [m/s].
    pub cruise_speed_m_s: f64,
    /// Nominal in-place redirect turn rate command [rad/s].
    pub turn_rate_rad_s: f64,
    /// Motor/tire traction conductance per wheel `c_tract` [N·s/m].
    pub wheel_traction_n_s_per_m: f64,
    /// Floor Coulomb rolling resistance coefficient `mu_roll` [1].
    pub floor_rolling_mu: f64,
    /// Viscous rolling drag along forward body axis [N·s/m].
    pub floor_viscous_n_s_per_m: f64,
    /// Lateral nonholonomic tire scrub resistance [N·s/m].
    pub lateral_tire_drag_n_s_per_m: f64,
    /// Viscous yaw scrub resistance [N·m·s/rad].
    pub yaw_viscous_nm_s_per_rad: f64,
    /// Dry Coulomb yaw scrub torque [N·m].
    pub yaw_coulomb_nm: f64,
    /// Unilateral spring-mounted bumper elastic stiffness [N/m].
    pub bumper_stiffness_n_per_m: f64,
    /// Unilateral bumper viscoelastic impact damping [N·s/m].
    pub bumper_damping_n_s_per_m: f64,
    /// Tangential bumper-wall rubbing friction coefficient [N·s/m].
    pub bumper_tangential_drag_n_s_per_m: f64,
    /// Physical contact force threshold that trips the micro-switch bumper sensor [N].
    pub bumper_switch_force_n: f64,
    /// Gravitational acceleration [m/s^2].
    pub gravity_m_s2: f64,
    /// Ambient room temperature [K].
    pub ambient_temp_k: f64,
    /// Low rectangular obstacles inside the room.
    pub obstacles: Vec<RectCollider>,
}

impl RoombaDynamicCard {
    /// Explicit Roomba-class domestic robotic cleaner reference card (`3.6 kg`, `4 m × 4 m` room).
    #[must_use]
    pub fn nominal_2003_cleaner() -> Self {
        Self {
            mass_kg: 3.6,
            yaw_inertia_kg_m2: 0.5 * 3.6 * ROOMBA_BUMPER_RADIUS_M * ROOMBA_BUMPER_RADIUS_M,
            bumper_radius_m: ROOMBA_BUMPER_RADIUS_M,
            track_width_m: ROOMBA_TRACK_WIDTH_M,
            wheel_radius_m: ROOMBA_WHEEL_RADIUS_M,
            room_width_m: 4.0,
            room_height_m: 4.0,
            initial_x_m: 0.0,
            initial_y_m: 0.0,
            initial_heading_rad: 0.0,
            initial_speed_m_s: 0.0,
            cruise_speed_m_s: 0.30,
            turn_rate_rad_s: 1.5,
            wheel_traction_n_s_per_m: 35.0,
            floor_rolling_mu: 0.04,
            floor_viscous_n_s_per_m: 1.5,
            lateral_tire_drag_n_s_per_m: 90.0,
            yaw_viscous_nm_s_per_rad: 0.08,
            yaw_coulomb_nm: 0.02,
            bumper_stiffness_n_per_m: 8_000.0,
            bumper_damping_n_s_per_m: 120.0,
            bumper_tangential_drag_n_s_per_m: 25.0,
            bumper_switch_force_n: 2.5,
            gravity_m_s2: STANDARD_GRAVITY_M_S2,
            ambient_temp_k: AMBIENT_TEMP_K,
            obstacles: Vec::new(),
        }
    }

    /// Validate all physical parameters.
    ///
    /// # Errors
    /// Returns [`RoombaComponentError::InvalidCard`] on invalid geometry or mass properties.
    pub fn validate(&self) -> Result<(), RoombaComponentError> {
        let positive = [
            (self.mass_kg, "mass_kg"),
            (self.yaw_inertia_kg_m2, "yaw_inertia_kg_m2"),
            (self.bumper_radius_m, "bumper_radius_m"),
            (self.track_width_m, "track_width_m"),
            (self.wheel_radius_m, "wheel_radius_m"),
            (self.room_width_m, "room_width_m"),
            (self.room_height_m, "room_height_m"),
            (self.bumper_stiffness_n_per_m, "bumper_stiffness_n_per_m"),
            (self.bumper_switch_force_n, "bumper_switch_force_n"),
            (self.gravity_m_s2, "gravity_m_s2"),
            (self.ambient_temp_k, "ambient_temp_k"),
        ];
        for (v, name) in positive {
            if !v.is_finite() || v <= 0.0 {
                return Err(RoombaComponentError::InvalidCard(name));
            }
        }
        let non_neg = [
            (self.cruise_speed_m_s, "cruise_speed_m_s"),
            (self.turn_rate_rad_s, "turn_rate_rad_s"),
            (self.wheel_traction_n_s_per_m, "wheel_traction_n_s_per_m"),
            (self.floor_rolling_mu, "floor_rolling_mu"),
            (self.floor_viscous_n_s_per_m, "floor_viscous_n_s_per_m"),
            (self.lateral_tire_drag_n_s_per_m, "lateral_tire_drag_n_s_per_m"),
            (self.yaw_viscous_nm_s_per_rad, "yaw_viscous_nm_s_per_rad"),
            (self.yaw_coulomb_nm, "yaw_coulomb_nm"),
            (self.bumper_damping_n_s_per_m, "bumper_damping_n_s_per_m"),
            (self.bumper_tangential_drag_n_s_per_m, "bumper_tangential_drag_n_s_per_m"),
        ];
        for (v, name) in non_neg {
            if !v.is_finite() || v < 0.0 {
                return Err(RoombaComponentError::InvalidCard(name));
            }
        }
        if !self.initial_x_m.is_finite()
            || !self.initial_y_m.is_finite()
            || !self.initial_heading_rad.is_finite()
            || !self.initial_speed_m_s.is_finite()
        {
            return Err(RoombaComponentError::InvalidCard("non-finite initial pose"));
        }
        if self.room_width_m <= 2.5 * self.bumper_radius_m
            || self.room_height_m <= 2.5 * self.bumper_radius_m
        {
            return Err(RoombaComponentError::InvalidCard("room smaller than robot diameter"));
        }
        for obs in &self.obstacles {
            if !obs.x_m.is_finite()
                || !obs.y_m.is_finite()
                || !obs.width_m.is_finite()
                || !obs.height_m.is_finite()
                || obs.width_m <= 0.0
                || obs.height_m <= 0.0
            {
                return Err(RoombaComponentError::InvalidCard("invalid obstacle collider"));
            }
        }
        Ok(())
    }
}

// ============================================================================
// 0. DifferentialWheelDriveComponent (twin motors + floor/tire dissipation)
// ============================================================================

/// Accepted state of [`DifferentialWheelDriveComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct WheelDriveState {
    /// Tracked chassis heading angle [rad].
    pub heading_rad: f64,
    /// Cumulative left wheel rotation angle [rad].
    pub left_wheel_angle_rad: f64,
    /// Cumulative right wheel rotation angle [rad].
    pub right_wheel_angle_rad: f64,
    /// Last accepted left wheel ground speed [m/s].
    pub last_left_speed_m_s: f64,
    /// Last accepted right wheel ground speed [m/s].
    pub last_right_speed_m_s: f64,
    /// Cumulative electrical/mechanical drive work supplied by wheel motors [J].
    pub cumulative_motor_work_j: f64,
}

impl WheelDriveState {
    /// Initial wheel encoder state aligned to `card.initial_heading_rad`.
    #[must_use]
    pub fn initial(card: &RoombaDynamicCard) -> Self {
        Self {
            heading_rad: card.initial_heading_rad,
            left_wheel_angle_rad: 0.0,
            right_wheel_angle_rad: 0.0,
            last_left_speed_m_s: card.initial_speed_m_s,
            last_right_speed_m_s: card.initial_speed_m_s,
            cumulative_motor_work_j: 0.0,
        }
    }
}

/// Differential wheel traction + floor Coulomb/viscous rolling & lateral scrub resistance.
#[derive(Debug, Clone)]
pub struct DifferentialWheelDriveComponent {
    card: RoombaDynamicCard,
    ports: [PortSpec; 4],
}

struct DriveEval {
    heading1: f64,
    v_l: f64,
    v_r: f64,
    fx: f64,
    fy: f64,
    tau_z: f64,
    f_l: f64,
    f_r: f64,
    q_heat: f64,
    dissipated_j: f64,
    motor_work_j: f64,
    scale_j: f64,
}

impl DifferentialWheelDriveComponent {
    /// Build a differential-drive component from the declared card.
    #[must_use]
    pub fn new(card: RoombaDynamicCard) -> Self {
        let ports = [
            // 3-channel bond to chassis_2d: effort=[Fx, Fy, tau_z], flow_in=[-vx, -vy, -omega]
            PortSpec::power(
                sid("chassis"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                nz(3),
            )
            .expect("drive chassis port"),
            // 2-channel motor boundary: effort=[F_L, F_R], flow_in=[u_L, u_R]
            PortSpec::power(
                sid("motors"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                nz(2),
            )
            .expect("drive motors port"),
            PortSpec::heat(sid("heat"), PortRole::EffortIn).expect("drive heat port"),
            PortSpec::signal_in(sid("motor_enable"), nz(1)),
        ];
        Self { card, ports }
    }

    fn evaluate(
        &self,
        old: &WheelDriveState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<DriveEval, RoombaComponentError> {
        // inputs: [0..3] = -v_chassis (-vx, -vy, -omega), [3..5] = (u_L, u_R), [5] = T_sink, [6] = motor_enable
        let vx = -inputs[0];
        let vy = -inputs[1];
        let omega = -inputs[2];
        let u_l = inputs[3];
        let u_r = inputs[4];
        let t_sink = inputs[5];
        let enable = inputs[6].max(0.0);
        if !(t_sink > 0.0) {
            return Err(RoombaComponentError::InvalidTemperature(t_sink));
        }

        let heading1 = old.heading_rad + omega * dt_s;
        let th_m = 0.5 * (old.heading_rad + heading1);
        let c = th_m.cos();
        let s = th_m.sin();

        let v_fwd = vx * c + vy * s;
        let v_lat = -vx * s + vy * c;
        let half_w = 0.5 * self.card.track_width_m;
        let v_l = v_fwd - half_w * omega;
        let v_r = v_fwd + half_w * omega;

        let c_t = enable * self.card.wheel_traction_n_s_per_m;
        let f_l = c_t * (u_l - v_l);
        let f_r = c_t * (u_r - v_r);

        let f_coul = self.card.floor_rolling_mu * self.card.mass_kg * self.card.gravity_m_s2;
        let f_roll = self.card.floor_viscous_n_s_per_m * v_fwd
            + f_coul * (v_fwd / FLOOR_COULOMB_V_REG_M_S).tanh();
        let f_lat_drag = self.card.lateral_tire_drag_n_s_per_m * v_lat;
        let tau_scrub = self.card.yaw_viscous_nm_s_per_rad * omega
            + self.card.yaw_coulomb_nm * (omega / YAW_COULOMB_W_REG_RAD_S).tanh();

        let f_body_fwd = (f_l + f_r) - f_roll;
        let f_body_lat = -f_lat_drag;
        let tau_z = half_w * (f_r - f_l) - tau_scrub;

        let fx = f_body_fwd * c - f_body_lat * s;
        let fy = f_body_fwd * s + f_body_lat * c;

        // Exact nonnegative dissipation: wheel slip + floor rolling + lateral & yaw scrub.
        let p_slip = c_t * ((u_l - v_l) * (u_l - v_l) + (u_r - v_r) * (u_r - v_r));
        let p_floor = f_roll * v_fwd + f_lat_drag * v_lat + tau_scrub * omega;
        let p_diss = (p_slip + p_floor).max(0.0);
        let dissipated_j = p_diss * dt_s;
        let q_heat = -p_diss;
        let motor_work_j = (f_l * u_l + f_r * u_r) * dt_s;

        let scale_j = 1.0
            + (fx * vx * dt_s).abs()
            + (fy * vy * dt_s).abs()
            + (tau_z * omega * dt_s).abs()
            + motor_work_j.abs()
            + dissipated_j;

        Ok(DriveEval {
            heading1,
            v_l,
            v_r,
            fx,
            fy,
            tau_z,
            f_l,
            f_r,
            q_heat,
            dissipated_j,
            motor_work_j,
            scale_j,
        })
    }

    fn outputs_from_eval(ev: &DriveEval) -> [f64; 6] {
        [ev.fx, ev.fy, ev.tau_z, ev.f_l, ev.f_r, ev.q_heat]
    }

    /// Exact analytic directional derivative `J * d_inputs` (zero finite-difference error).
    fn eval_jvp_analytic(
        &self,
        old: &WheelDriveState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
    ) -> [f64; 6] {
        let vx = -inputs[0];
        let vy = -inputs[1];
        let omega = -inputs[2];
        let u_l = inputs[3];
        let u_r = inputs[4];
        let enable = inputs[6].max(0.0);

        let dvx = -d_inputs[0];
        let dvy = -d_inputs[1];
        let domega = -d_inputs[2];
        let du_l = d_inputs[3];
        let du_r = d_inputs[4];
        let den = if inputs[6] >= 0.0 { d_inputs[6] } else { 0.0 };

        let th_m = old.heading_rad + 0.5 * omega * dt_s;
        let dth_m = 0.5 * dt_s * domega;
        let c = th_m.cos();
        let s = th_m.sin();

        let v_fwd = vx * c + vy * s;
        let v_lat = -vx * s + vy * c;
        let dv_fwd = dvx * c + dvy * s + v_lat * dth_m;
        let dv_lat = -dvx * s + dvy * c - v_fwd * dth_m;

        let half_w = 0.5 * self.card.track_width_m;
        let v_l = v_fwd - half_w * omega;
        let v_r = v_fwd + half_w * omega;
        let dv_l = dv_fwd - half_w * domega;
        let dv_r = dv_fwd + half_w * domega;

        let c_tr = self.card.wheel_traction_n_s_per_m;
        let c_t = enable * c_tr;
        let dc_t = den * c_tr;
        let dl = u_l - v_l;
        let dr = u_r - v_r;
        let ddl = du_l - dv_l;
        let ddr = du_r - dv_r;
        let f_l = c_t * dl;
        let f_r = c_t * dr;
        let df_l = dc_t * dl + c_t * ddl;
        let df_r = dc_t * dr + c_t * ddr;

        let f_coul = self.card.floor_rolling_mu * self.card.mass_kg * self.card.gravity_m_s2;
        let uf = v_fwd / FLOOR_COULOMB_V_REG_M_S;
        let chf = uf.cosh();
        let sech2_f = if chf.is_finite() { 1.0 / (chf * chf) } else { 0.0 };
        let f_roll = self.card.floor_viscous_n_s_per_m * v_fwd + f_coul * uf.tanh();
        let df_roll = (self.card.floor_viscous_n_s_per_m
            + (f_coul / FLOOR_COULOMB_V_REG_M_S) * sech2_f)
            * dv_fwd;

        let c_lat = self.card.lateral_tire_drag_n_s_per_m;
        let f_lat_drag = c_lat * v_lat;
        let df_lat_drag = c_lat * dv_lat;

        let uw = omega / YAW_COULOMB_W_REG_RAD_S;
        let chw = uw.cosh();
        let sech2_w = if chw.is_finite() { 1.0 / (chw * chw) } else { 0.0 };
        let tau_scrub = self.card.yaw_viscous_nm_s_per_rad * omega
            + self.card.yaw_coulomb_nm * uw.tanh();
        let dtau_scrub = (self.card.yaw_viscous_nm_s_per_rad
            + (self.card.yaw_coulomb_nm / YAW_COULOMB_W_REG_RAD_S) * sech2_w)
            * domega;

        let f_body_fwd = (f_l + f_r) - f_roll;
        let f_body_lat = -f_lat_drag;
        let df_body_fwd = (df_l + df_r) - df_roll;
        let df_body_lat = -df_lat_drag;

        let fx = f_body_fwd * c - f_body_lat * s;
        let fy = f_body_fwd * s + f_body_lat * c;
        let dfx = df_body_fwd * c - df_body_lat * s - fy * dth_m;
        let dfy = df_body_fwd * s + df_body_lat * c + fx * dth_m;
        let dtau_z = half_w * (df_r - df_l) - dtau_scrub;

        let dp_slip = dc_t * (dl * dl + dr * dr) + 2.0 * c_t * (dl * ddl + dr * ddr);
        let dp_floor = (df_roll * v_fwd + f_roll * dv_fwd)
            + 2.0 * c_lat * v_lat * dv_lat
            + (dtau_scrub * omega + tau_scrub * domega);
        let dq_heat = -(dp_slip + dp_floor);

        [dfx, dfy, dtau_z, df_l, df_r, dq_heat]
    }
}

impl Component for DifferentialWheelDriveComponent {
    type State = WheelDriveState;
    type Error = RoombaComponentError;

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
        check_step_and_inputs(dt_s, inputs, cx)?;
        let ev = self.evaluate(old, dt_s, inputs)?;
        let t_sink = inputs[5];
        let inv_r = 1.0 / self.card.wheel_radius_m;

        new.heading_rad = ev.heading1;
        new.left_wheel_angle_rad = old.left_wheel_angle_rad + ev.v_l * inv_r * dt_s;
        new.right_wheel_angle_rad = old.right_wheel_angle_rad + ev.v_r * inv_r * dt_s;
        new.last_left_speed_m_s = ev.v_l;
        new.last_right_speed_m_s = ev.v_r;
        new.cumulative_motor_work_j = old.cumulative_motor_work_j + ev.motor_work_j;

        let out = Self::outputs_from_eval(&ev);
        outputs.copy_from_slice(&out);

        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j: ev.dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: ev.dissipated_j / t_sink,
            energy_tolerance_j: 256.0 * f64::EPSILON * ev.scale_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for DifferentialWheelDriveComponent {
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
        if !(inputs[5] > 0.0) {
            return Err(RoombaComponentError::InvalidTemperature(inputs[5]));
        }
        let out = self.eval_jvp_analytic(old, dt_s, inputs, d_inputs);
        d_outputs.copy_from_slice(&out);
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
        if !(inputs[5] > 0.0) {
            return Err(RoombaComponentError::InvalidTemperature(inputs[5]));
        }
        bar_inputs.fill(0.0);
        if bar_outputs.iter().all(|&b| b == 0.0) {
            return Ok(());
        }
        for j in 0..7 {
            if j == 5 {
                continue;
            }
            let mut e_j = [0.0; 7];
            e_j[j] = 1.0;
            let col = self.eval_jvp_analytic(old, dt_s, inputs, &e_j);
            let mut acc = 0.0;
            for i in 0..6 {
                acc += bar_outputs[i] * col[i];
            }
            bar_inputs[j] = acc;
        }
        Ok(())
    }
}

// ============================================================================
// 1. RoombaChassis2dComponent (3-DOF planar rigid body, Class::ExactLinear)
// ============================================================================

/// Accepted state of [`RoombaChassis2dComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct Chassis2dState {
    /// World `x` coordinate of chassis center [m].
    pub x_m: f64,
    /// World `y` coordinate of chassis center [m].
    pub y_m: f64,
    /// Chassis heading angle [rad].
    pub heading_rad: f64,
    /// World `x` velocity [m/s].
    pub vx_m_s: f64,
    /// World `y` velocity [m/s].
    pub vy_m_s: f64,
    /// Yaw angular velocity [rad/s].
    pub omega_rad_s: f64,
}

impl Chassis2dState {
    /// Initial chassis state from `card`.
    #[must_use]
    pub fn initial(card: &RoombaDynamicCard) -> Self {
        let th = card.initial_heading_rad;
        Self {
            x_m: card.initial_x_m,
            y_m: card.initial_y_m,
            heading_rad: th,
            vx_m_s: card.initial_speed_m_s * th.cos(),
            vy_m_s: card.initial_speed_m_s * th.sin(),
            omega_rad_s: 0.0,
        }
    }

    /// Translational + rotational kinetic energy `0.5*m*(vx^2+vy^2) + 0.5*I_z*omega^2` [J].
    #[must_use]
    pub fn stored_energy_j(&self, card: &RoombaDynamicCard) -> f64 {
        0.5 * card.mass_kg * (self.vx_m_s * self.vx_m_s + self.vy_m_s * self.vy_m_s)
            + 0.5 * card.yaw_inertia_kg_m2 * self.omega_rad_s * self.omega_rad_s
    }
}

/// Planar 3-DOF rigid body conserving kinetic energy identically across drive & bumper bonds.
#[derive(Debug, Clone)]
pub struct RoombaChassis2dComponent {
    card: RoombaDynamicCard,
    ports: [PortSpec; 2],
}

impl RoombaChassis2dComponent {
    /// Build a 3-DOF planar chassis component from the declared card.
    #[must_use]
    pub fn new(card: RoombaDynamicCard) -> Self {
        let ports = [
            PortSpec::power(
                sid("drive"),
                PortKind::MechanicalForceVelocity,
                PortRole::EffortIn,
                nz(3),
            )
            .expect("chassis drive port"),
            PortSpec::power(
                sid("bumper"),
                PortKind::MechanicalForceVelocity,
                PortRole::EffortIn,
                nz(3),
            )
            .expect("chassis bumper port"),
        ];
        Self { card, ports }
    }
}

impl Component for RoombaChassis2dComponent {
    type State = Chassis2dState;
    type Error = RoombaComponentError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::ExactLinear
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
        let fx = inputs[0] + inputs[3];
        let fy = inputs[1] + inputs[4];
        let tau = inputs[2] + inputs[5];

        let inv_m = 1.0 / self.card.mass_kg;
        let inv_i = 1.0 / self.card.yaw_inertia_kg_m2;
        let vx1 = old.vx_m_s + fx * dt_s * inv_m;
        let vy1 = old.vy_m_s + fy * dt_s * inv_m;
        let om1 = old.omega_rad_s + tau * dt_s * inv_i;

        let vx_m = 0.5 * (old.vx_m_s + vx1);
        let vy_m = 0.5 * (old.vy_m_s + vy1);
        let om_m = 0.5 * (old.omega_rad_s + om1);

        new.x_m = old.x_m + vx_m * dt_s;
        new.y_m = old.y_m + vy_m * dt_s;
        new.heading_rad = old.heading_rad + om_m * dt_s;
        new.vx_m_s = vx1;
        new.vy_m_s = vy1;
        new.omega_rad_s = om1;

        outputs[0] = vx_m;
        outputs[1] = vy_m;
        outputs[2] = om_m;
        outputs[3] = vx_m;
        outputs[4] = vy_m;
        outputs[5] = om_m;

        let e0 = old.stored_energy_j(&self.card);
        let e1 = new.stored_energy_j(&self.card);
        let scale_j = e0.abs().max(e1.abs()).max(1.0)
            + (fx * vx_m * dt_s).abs()
            + (fy * vy_m * dt_s).abs()
            + (tau * om_m * dt_s).abs();

        Ok(Proposal::Step(Receipt {
            stored_change_j: e1 - e0,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j: 128.0 * f64::EPSILON * scale_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for RoombaChassis2dComponent {
    fn jvp(
        &self,
        _old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        check_step_and_inputs(dt_s, inputs, cx)?;
        let km = 0.5 * dt_s / self.card.mass_kg;
        let ki = 0.5 * dt_s / self.card.yaw_inertia_kg_m2;
        let dvx = km * (d_inputs[0] + d_inputs[3]);
        let dvy = km * (d_inputs[1] + d_inputs[4]);
        let dom = ki * (d_inputs[2] + d_inputs[5]);
        d_outputs[0] = dvx;
        d_outputs[1] = dvy;
        d_outputs[2] = dom;
        d_outputs[3] = dvx;
        d_outputs[4] = dvy;
        d_outputs[5] = dom;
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
        check_step_and_inputs(dt_s, inputs, cx)?;
        let km = 0.5 * dt_s / self.card.mass_kg;
        let ki = 0.5 * dt_s / self.card.yaw_inertia_kg_m2;
        let bx = km * (bar_outputs[0] + bar_outputs[3]);
        let by = km * (bar_outputs[1] + bar_outputs[4]);
        let bo = ki * (bar_outputs[2] + bar_outputs[5]);
        bar_inputs[0] = bx;
        bar_inputs[1] = by;
        bar_inputs[2] = bo;
        bar_inputs[3] = bx;
        bar_inputs[4] = by;
        bar_inputs[5] = bo;
        Ok(())
    }
}

// ============================================================================
// 2. BumperWallContactComponent (unilateral viscoelastic room & obstacle contact)
// ============================================================================

/// Accepted state of [`BumperWallContactComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct BumperContactState {
    /// Tracked chassis `x` coordinate [m].
    pub x_m: f64,
    /// Tracked chassis `y` coordinate [m].
    pub y_m: f64,
    /// Last accepted bumper normal contact force magnitude [N].
    pub last_contact_force_n: f64,
    /// Peak bumper impact force observed over the run [N].
    pub peak_contact_force_n: f64,
    /// Last accepted outward bumper contact normal `[nx, ny]`.
    pub last_contact_normal: [f64; 2],
    /// Number of discrete bumper-switch impact triggers observed.
    pub impact_count: u64,
    /// Whether the bumper micro-switch was pressed on the last step.
    pub switch_pressed: bool,
}

impl BumperContactState {
    /// Initial bumper contact state aligned to `card`.
    #[must_use]
    pub fn initial(card: &RoombaDynamicCard) -> Self {
        Self {
            x_m: card.initial_x_m,
            y_m: card.initial_y_m,
            last_contact_force_n: 0.0,
            peak_contact_force_n: 0.0,
            last_contact_normal: [0.0, 0.0],
            impact_count: 0,
            switch_pressed: false,
        }
    }

    /// Stored elastic bumper compression energy against all walls & obstacles [J].
    #[must_use]
    pub fn stored_energy_j(&self, card: &RoombaDynamicCard) -> f64 {
        bumper_potential_and_grad(card, self.x_m, self.y_m).0
    }
}

/// Exact discrete-gradient force and derivative `(f, df_dx1)` for a 1D unilateral quadratic spring
/// `U(x) = 0.5*k*max(0, x)^2`, cancellation-free at `x1 == x0` and exact (`f*(x1-x0) == U1-U0`).
#[inline]
fn unilateral_quadratic_secant(k: f64, x0: f64, x1: f64) -> (f64, f64) {
    if k <= 0.0 || (x0 <= 0.0 && x1 <= 0.0) {
        return (0.0, 0.0);
    }
    if x0 > 0.0 && x1 > 0.0 {
        return (0.5 * k * (x0 + x1), 0.5 * k);
    }
    let dx = x1 - x0;
    if dx.abs() <= 1.0e-15 {
        let xm = 0.5 * (x0 + x1);
        return if xm > 0.0 { (k * xm, 0.5 * k) } else { (0.0, 0.0) };
    }
    let u0 = if x0 > 0.0 { 0.5 * k * x0 * x0 } else { 0.0 };
    let u1 = if x1 > 0.0 { 0.5 * k * x1 * x1 } else { 0.0 };
    let du = u1 - u0;
    let f = du / dx;
    let du1_dx1 = if x1 > 0.0 { k * x1 } else { 0.0 };
    let df_dx1 = (du1_dx1 * dx - du) / (dx * dx);
    (f, df_dx1)
}

/// Evaluate obstacle-only unilateral elastic potential `U_obs(x, y)` and `-∇U_obs`.
fn obstacle_potential_and_grad(card: &RoombaDynamicCard, x: f64, y: f64) -> (f64, f64, f64, f64, [f64; 2]) {
    let k = card.bumper_stiffness_n_per_m;
    let r = card.bumper_radius_m;
    let mut u = 0.0;
    let mut fx = 0.0;
    let mut fy = 0.0;
    let mut max_pen = 0.0_f64;
    let mut best_n = [0.0, 0.0];
    for obs in &card.obstacles {
        let min_x = obs.x_m - 0.5 * obs.width_m;
        let max_x = obs.x_m + 0.5 * obs.width_m;
        let min_y = obs.y_m - 0.5 * obs.height_m;
        let max_y = obs.y_m + 0.5 * obs.height_m;
        let cx = x.clamp(min_x, max_x);
        let cy = y.clamp(min_y, max_y);
        let dx = x - cx;
        let dy = y - cy;
        let dist2 = dx * dx + dy * dy;
        if dist2 < r * r {
            let dist = dist2.sqrt();
            let (pen, n) = if dist > 1.0e-12 {
                (r - dist, [dx / dist, dy / dist])
            } else {
                let dl = (x - min_x).abs();
                let dr = (max_x - x).abs();
                let db = (y - min_y).abs();
                let dt = (max_y - y).abs();
                let m = dl.min(dr).min(db).min(dt);
                if m == dl {
                    (r + dl, [-1.0, 0.0])
                } else if m == dr {
                    (r + dr, [1.0, 0.0])
                } else if m == db {
                    (r + db, [0.0, -1.0])
                } else {
                    (r + dt, [0.0, 1.0])
                }
            };
            u += 0.5 * k * pen * pen;
            fx += k * pen * n[0];
            fy += k * pen * n[1];
            if pen > max_pen {
                max_pen = pen;
                best_n = n;
            }
        }
    }
    (u, fx, fy, max_pen, best_n)
}

/// Evaluate total unilateral elastic potential `U(x, y)` across all 4 room walls and obstacles.
fn bumper_potential_and_grad(card: &RoombaDynamicCard, x: f64, y: f64) -> (f64, f64, f64, f64, [f64; 2]) {
    let k = card.bumper_stiffness_n_per_m;
    let r = card.bumper_radius_m;
    let hw = 0.5 * card.room_width_m;
    let hh = 0.5 * card.room_height_m;

    let (mut u, mut fx, mut fy, mut max_pen, mut best_n) = obstacle_potential_and_grad(card, x, y);

    let walls = [
        (x + r - hw, [-1.0, 0.0]),
        (-hw - (x - r), [1.0, 0.0]),
        (y + r - hh, [0.0, -1.0]),
        (-hh - (y - r), [0.0, 1.0]),
    ];
    for (pen, n) in walls {
        if pen > 0.0 {
            u += 0.5 * k * pen * pen;
            fx += k * pen * n[0];
            fy += k * pen * n[1];
            if pen > max_pen {
                max_pen = pen;
                best_n = n;
            }
        }
    }
    (u, fx, fy, max_pen, best_n)
}

/// Unilateral viscoelastic bumper contact against room walls and rectangular obstacles.
#[derive(Debug, Clone)]
pub struct BumperWallContactComponent {
    card: RoombaDynamicCard,
    ports: [PortSpec; 2],
}

struct BumperEval {
    x1: f64,
    y1: f64,
    fx: f64,
    fy: f64,
    tau_z: f64,
    q_heat: f64,
    contact_mag_n: f64,
    contact_normal: [f64; 2],
    stored_change_j: f64,
    dissipated_j: f64,
    scale_j: f64,
}

impl BumperWallContactComponent {
    /// Build a unilateral bumper-wall contact component from the declared card.
    #[must_use]
    pub fn new(card: RoombaDynamicCard) -> Self {
        let ports = [
            PortSpec::power(
                sid("chassis"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                nz(3),
            )
            .expect("bumper chassis port"),
            PortSpec::heat(sid("heat"), PortRole::EffortIn).expect("bumper heat port"),
        ];
        Self { card, ports }
    }

    fn evaluate(
        &self,
        old: &BumperContactState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<BumperEval, RoombaComponentError> {
        let vx = -inputs[0];
        let vy = -inputs[1];
        let t_sink = inputs[3];
        if !(t_sink > 0.0) {
            return Err(RoombaComponentError::InvalidTemperature(t_sink));
        }

        let dx = vx * dt_s;
        let dy = vy * dt_s;
        let x0 = old.x_m;
        let y0 = old.y_m;
        let x1 = x0 + dx;
        let y1 = y0 + dy;
        let xm = 0.5 * (x0 + x1);
        let ym = 0.5 * (y0 + y1);

        let k = self.card.bumper_stiffness_n_per_m;
        let r = self.card.bumper_radius_m;
        let hw = 0.5 * self.card.room_width_m;
        let hh = 0.5 * self.card.room_height_m;

        // 1. Exact cancellation-free 1D unilateral discrete gradient for all 4 room walls
        let wall_pairs = [
            (x0 + r - hw, x1 + r - hw, [-1.0_f64, 0.0_f64]),
            (-hw - (x0 - r), -hw - (x1 - r), [1.0, 0.0]),
            (y0 + r - hh, y1 + r - hh, [0.0, -1.0]),
            (-hh - (y0 - r), -hh - (y1 - r), [0.0, 1.0]),
        ];
        let mut fx_el = 0.0;
        let mut fy_el = 0.0;
        let mut fx_damp = 0.0;
        let mut fy_damp = 0.0;
        let mut u0 = 0.0;
        let mut u1 = 0.0;
        let mut best_pen = 0.0_f64;
        let mut best_n = [0.0, 0.0];

        for (p0, p1, n) in wall_pairs {
            if p0 > 0.0 {
                u0 += 0.5 * k * p0 * p0;
            }
            if p1 > 0.0 {
                u1 += 0.5 * k * p1 * p1;
            }
            let (f_el_w, _) = unilateral_quadratic_secant(k, p0, p1);
            fx_el += f_el_w * n[0];
            fy_el += f_el_w * n[1];

            let pen_pos = 0.5 * (p0.max(0.0) + p1.max(0.0));
            if pen_pos > 0.0 {
                if pen_pos > best_pen {
                    best_pen = pen_pos;
                    best_n = n;
                }
                let s_ramp = pen_pos / (pen_pos + BUMPER_DAMP_SMOOTH_M);
                let c_n = self.card.bumper_damping_n_s_per_m * s_ramp;
                let c_t = self.card.bumper_tangential_drag_n_s_per_m * s_ramp;
                let vn = vx * n[0] + vy * n[1];
                let f_damp_n_raw = -c_n * vn;
                let f_damp_n = if f_el_w + f_damp_n_raw >= 0.0 {
                    f_damp_n_raw
                } else {
                    -f_el_w
                };
                let vt_x = vx - vn * n[0];
                let vt_y = vy - vn * n[1];
                fx_damp += f_damp_n * n[0] - c_t * vt_x;
                fy_damp += f_damp_n * n[1] - c_t * vt_y;
            }
        }

        // 2. Interior rectangular obstacles: exact cancellation-free chain-rule discrete gradient
        //    d(x, y)^2 = sx(x)^2 + sy(y)^2  =>  d1 - d0 = (g_x * dx + g_y * dy) / (d0 + d1)
        //    so F_el · (dx, dy) == -(u1_obs - u0_obs) identically without any 1/dr^2 singularity.
        for obs in &self.card.obstacles {
            let min_x = obs.x_m - 0.5 * obs.width_m;
            let max_x = obs.x_m + 0.5 * obs.width_m;
            let min_y = obs.y_m - 0.5 * obs.height_m;
            let max_y = obs.y_m + 0.5 * obs.height_m;

            let sx0 = x0 - x0.clamp(min_x, max_x);
            let sy0 = y0 - y0.clamp(min_y, max_y);
            let d0 = (sx0 * sx0 + sy0 * sy0).sqrt();

            let sx1 = x1 - x1.clamp(min_x, max_x);
            let sy1 = y1 - y1.clamp(min_y, max_y);
            let d1 = (sx1 * sx1 + sy1 * sy1).sqrt();

            let (uo0, p0, n0) = if d0 > 1.0e-12 {
                let pen = (r - d0).max(0.0);
                (0.5 * k * pen * pen, r - d0, [sx0 / d0, sy0 / d0])
            } else {
                let dl = (x0 - min_x).abs();
                let dr = (max_x - x0).abs();
                let db = (y0 - min_y).abs();
                let dt_e = (max_y - y0).abs();
                let m = dl.min(dr).min(db).min(dt_e);
                let (pen, n) = if m == dl {
                    (r + dl, [-1.0, 0.0])
                } else if m == dr {
                    (r + dr, [1.0, 0.0])
                } else if m == db {
                    (r + db, [0.0, -1.0])
                } else {
                    (r + dt_e, [0.0, 1.0])
                };
                (0.5 * k * pen * pen, pen, n)
            };
            let (uo1, p1, n1) = if d1 > 1.0e-12 {
                let pen = (r - d1).max(0.0);
                (0.5 * k * pen * pen, r - d1, [sx1 / d1, sy1 / d1])
            } else {
                let dl = (x1 - min_x).abs();
                let dr = (max_x - x1).abs();
                let db = (y1 - min_y).abs();
                let dt_e = (max_y - y1).abs();
                let m = dl.min(dr).min(db).min(dt_e);
                let (pen, n) = if m == dl {
                    (r + dl, [-1.0, 0.0])
                } else if m == dr {
                    (r + dr, [1.0, 0.0])
                } else if m == db {
                    (r + db, [0.0, -1.0])
                } else {
                    (r + dt_e, [0.0, 1.0])
                };
                (0.5 * k * pen * pen, pen, n)
            };

            u0 += uo0;
            u1 += uo1;
            if p0 <= 0.0 && p1 <= 0.0 {
                continue;
            }

            let (f_el_1d, _) = unilateral_quadratic_secant(k, p0, p1);
            let (fx_oel, fy_oel) = if d0 > 1.0e-12 && d1 > 1.0e-12 {
                let (sec_r, _) = unilateral_quadratic_secant(1.0, x0 - max_x, x1 - max_x);
                let (sec_l, _) = unilateral_quadratic_secant(1.0, min_x - x0, min_x - x1);
                let g_x = 2.0 * (sec_r - sec_l);
                let (sec_t, _) = unilateral_quadratic_secant(1.0, y0 - max_y, y1 - max_y);
                let (sec_b, _) = unilateral_quadratic_secant(1.0, min_y - y0, min_y - y1);
                let g_y = 2.0 * (sec_t - sec_b);
                let inv_d = 1.0 / (d0 + d1);
                (f_el_1d * g_x * inv_d, f_el_1d * g_y * inv_d)
            } else {
                let dr2 = dx * dx + dy * dy;
                let fx_m = f_el_1d * 0.5 * (n0[0] + n1[0]);
                let fy_m = f_el_1d * 0.5 * (n0[1] + n1[1]);
                if dr2 > 1.0e-18 {
                    let gap = -(uo1 - uo0) - (fx_m * dx + fy_m * dy);
                    let corr = gap / dr2;
                    (fx_m + corr * dx, fy_m + corr * dy)
                } else {
                    (fx_m, fy_m)
                }
            };
            fx_el += fx_oel;
            fy_el += fy_oel;

            let pen_pos = 0.5 * (p0.max(0.0) + p1.max(0.0));
            let sxm = xm - xm.clamp(min_x, max_x);
            let sym = ym - ym.clamp(min_y, max_y);
            let dm = (sxm * sxm + sym * sym).sqrt();
            let n_o = if dm > 1.0e-12 {
                [sxm / dm, sym / dm]
            } else if p1 > 0.0 {
                n1
            } else {
                n0
            };
            if pen_pos > 0.0 && (n_o[0] != 0.0 || n_o[1] != 0.0) {
                if pen_pos > best_pen {
                    best_pen = pen_pos;
                    best_n = n_o;
                }
                let s_ramp = pen_pos / (pen_pos + BUMPER_DAMP_SMOOTH_M);
                let c_n = self.card.bumper_damping_n_s_per_m * s_ramp;
                let c_t = self.card.bumper_tangential_drag_n_s_per_m * s_ramp;
                let vn = vx * n_o[0] + vy * n_o[1];
                let f_el_n = fx_oel * n_o[0] + fy_oel * n_o[1];
                let f_damp_n_raw = -c_n * vn;
                let f_damp_n = if f_el_n + f_damp_n_raw >= 0.0 {
                    f_damp_n_raw
                } else {
                    -f_el_n
                };
                let vt_x = vx - vn * n_o[0];
                let vt_y = vy - vn * n_o[1];
                fx_damp += f_damp_n * n_o[0] - c_t * vt_x;
                fy_damp += f_damp_n * n_o[1] - c_t * vt_y;
            }
        }

        let fx = fx_el + fx_damp;
        let fy = fy_el + fy_damp;
        let tau_z = 0.0;

        // Exact nonnegative dissipation: -(F_damp · v_mid) * dt >= 0
        let p_diss = (-(fx_damp * vx + fy_damp * vy)).max(0.0);
        let dissipated_j = p_diss * dt_s;
        let q_heat = -p_diss;
        let contact_mag_n = (fx * fx + fy * fy).sqrt();
        let stored_change_j = u1 - u0;

        let scale_j = u0.abs().max(u1.abs()).max(1.0)
            + (fx * vx * dt_s).abs()
            + (fy * vy * dt_s).abs()
            + dissipated_j;

        Ok(BumperEval {
            x1,
            y1,
            fx,
            fy,
            tau_z,
            q_heat,
            contact_mag_n,
            contact_normal: best_n,
            stored_change_j,
            dissipated_j,
            scale_j,
        })
    }

    fn outputs_from_eval(ev: &BumperEval) -> [f64; 4] {
        [ev.fx, ev.fy, ev.tau_z, ev.q_heat]
    }

    /// Exact analytic wall-contact directional derivative for the 4 room walls
    /// (zero finite-difference error; used whenever no interior obstacle is actively touched).
    fn eval_walls_jvp_analytic(
        &self,
        old: &BumperContactState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
    ) -> [f64; 4] {
        let vx = -inputs[0];
        let vy = -inputs[1];
        let dvx = -d_inputs[0];
        let dvy = -d_inputs[1];
        let x0 = old.x_m;
        let y0 = old.y_m;
        let x1 = x0 + vx * dt_s;
        let y1 = y0 + vy * dt_s;

        let k = self.card.bumper_stiffness_n_per_m;
        let r = self.card.bumper_radius_m;
        let hw = 0.5 * self.card.room_width_m;
        let hh = 0.5 * self.card.room_height_m;

        let wall_pairs = [
            (x0 + r - hw, x1 + r - hw, [-1.0_f64, 0.0_f64]),
            (-hw - (x0 - r), -hw - (x1 - r), [1.0, 0.0]),
            (y0 + r - hh, y1 + r - hh, [0.0, -1.0]),
            (-hh - (y0 - r), -hh - (y1 - r), [0.0, 1.0]),
        ];

        let mut dfx = 0.0;
        let mut dfy = 0.0;
        let mut fx_damp_tot = 0.0;
        let mut fy_damp_tot = 0.0;
        let mut dfx_damp_tot = 0.0;
        let mut dfy_damp_tot = 0.0;

        for (p0, p1, n) in wall_pairs {
            let vn = vx * n[0] + vy * n[1];
            let dvn = dvx * n[0] + dvy * n[1];
            let dp1 = -dvn * dt_s;
            let (f_el_w, df_el_dp1) = unilateral_quadratic_secant(k, p0, p1);
            let df_el_w = df_el_dp1 * dp1;
            dfx += df_el_w * n[0];
            dfy += df_el_w * n[1];

            let pen_pos = 0.5 * (p0.max(0.0) + p1.max(0.0));
            if pen_pos > 0.0 {
                let dpen_pos = if p1 > 0.0 { 0.5 * dp1 } else { 0.0 };
                let denom = pen_pos + BUMPER_DAMP_SMOOTH_M;
                let s_ramp = pen_pos / denom;
                let ds_ramp = (BUMPER_DAMP_SMOOTH_M / (denom * denom)) * dpen_pos;
                let c_n = self.card.bumper_damping_n_s_per_m * s_ramp;
                let dc_n = self.card.bumper_damping_n_s_per_m * ds_ramp;
                let c_t = self.card.bumper_tangential_drag_n_s_per_m * s_ramp;
                let dc_t = self.card.bumper_tangential_drag_n_s_per_m * ds_ramp;

                let f_damp_n_raw = -c_n * vn;
                let (f_damp_n, df_damp_n) = if f_el_w + f_damp_n_raw >= 0.0 {
                    (f_damp_n_raw, -dc_n * vn - c_n * dvn)
                } else {
                    (-f_el_w, -df_el_w)
                };
                let vt_x = vx - vn * n[0];
                let vt_y = vy - vn * n[1];
                let dvt_x = dvx - dvn * n[0];
                let dvt_y = dvy - dvn * n[1];

                let fxd = f_damp_n * n[0] - c_t * vt_x;
                let fyd = f_damp_n * n[1] - c_t * vt_y;
                let dfxd = df_damp_n * n[0] - dc_t * vt_x - c_t * dvt_x;
                let dfyd = df_damp_n * n[1] - dc_t * vt_y - c_t * dvt_y;
                fx_damp_tot += fxd;
                fy_damp_tot += fyd;
                dfx_damp_tot += dfxd;
                dfy_damp_tot += dfyd;
                dfx += dfxd;
                dfy += dfyd;
            }
        }

        let p_diss_raw = -(fx_damp_tot * vx + fy_damp_tot * vy);
        let dq = if p_diss_raw >= 0.0 {
            dfx_damp_tot * vx + fx_damp_tot * dvx + dfy_damp_tot * vy + fy_damp_tot * dvy
        } else {
            0.0
        };
        [dfx, dfy, 0.0, dq]
    }

    fn obstacle_active(&self, old: &BumperContactState, dt_s: f64, inputs: &[f64]) -> bool {
        if self.card.obstacles.is_empty() {
            return false;
        }
        let x1 = old.x_m - inputs[0] * dt_s;
        let y1 = old.y_m - inputs[1] * dt_s;
        let r = self.card.bumper_radius_m + 1.0e-5;
        self.card.obstacles.iter().any(|obs| {
            let min_x = obs.x_m - 0.5 * obs.width_m;
            let max_x = obs.x_m + 0.5 * obs.width_m;
            let min_y = obs.y_m - 0.5 * obs.height_m;
            let max_y = obs.y_m + 0.5 * obs.height_m;
            for (x, y) in [(old.x_m, old.y_m), (x1, y1)] {
                let dx = x - x.clamp(min_x, max_x);
                let dy = y - y.clamp(min_y, max_y);
                if dx * dx + dy * dy < r * r {
                    return true;
                }
            }
            false
        })
    }
}

impl Component for BumperWallContactComponent {
    type State = BumperContactState;
    type Error = RoombaComponentError;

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
        let ev = self.evaluate(old, dt_s, inputs)?;
        let t_sink = inputs[3];

        new.x_m = ev.x1;
        new.y_m = ev.y1;
        new.last_contact_force_n = ev.contact_mag_n;
        new.peak_contact_force_n = old.peak_contact_force_n.max(ev.contact_mag_n);
        new.last_contact_normal = ev.contact_normal;
        let pressed = ev.contact_mag_n >= self.card.bumper_switch_force_n;
        new.switch_pressed = pressed;
        new.impact_count = if pressed && !old.switch_pressed {
            old.impact_count + 1
        } else {
            old.impact_count
        };

        let out = Self::outputs_from_eval(&ev);
        outputs.copy_from_slice(&out);

        Ok(Proposal::Step(Receipt {
            stored_change_j: ev.stored_change_j,
            dissipated_j: ev.dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: ev.dissipated_j / t_sink,
            energy_tolerance_j: 256.0 * f64::EPSILON * ev.scale_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for BumperWallContactComponent {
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
        if !(inputs[3] > 0.0) {
            return Err(RoombaComponentError::InvalidTemperature(inputs[3]));
        }
        if !self.obstacle_active(old, dt_s, inputs) {
            let out = self.eval_walls_jvp_analytic(old, dt_s, inputs, d_inputs);
            d_outputs.copy_from_slice(&out);
            return Ok(());
        }
        d_outputs.fill(0.0);
        for j in 0..2 {
            if d_inputs[j] == 0.0 {
                continue;
            }
            let h = (1.0e-7 * inputs[j].abs()).max(1.0e-7);
            let mut ip = [inputs[0], inputs[1], inputs[2], inputs[3]];
            let mut im = ip;
            ip[j] += h;
            im[j] -= h;
            let op = Self::outputs_from_eval(&self.evaluate(old, dt_s, &ip)?);
            let om = Self::outputs_from_eval(&self.evaluate(old, dt_s, &im)?);
            let scale = d_inputs[j] / (2.0 * h);
            for i in 0..4 {
                d_outputs[i] += (op[i] - om[i]) * scale;
            }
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
        check_step_and_inputs(dt_s, inputs, cx)?;
        if !(inputs[3] > 0.0) {
            return Err(RoombaComponentError::InvalidTemperature(inputs[3]));
        }
        bar_inputs.fill(0.0);
        if bar_outputs.iter().all(|&b| b == 0.0) {
            return Ok(());
        }
        if !self.obstacle_active(old, dt_s, inputs) {
            for j in 0..2 {
                let mut e_j = [0.0; 4];
                e_j[j] = 1.0;
                let col = self.eval_walls_jvp_analytic(old, dt_s, inputs, &e_j);
                let mut acc = 0.0;
                for i in 0..4 {
                    acc += bar_outputs[i] * col[i];
                }
                bar_inputs[j] = acc;
            }
            return Ok(());
        }
        for j in 0..2 {
            let h = (1.0e-7 * inputs[j].abs()).max(1.0e-7);
            let mut ip = [inputs[0], inputs[1], inputs[2], inputs[3]];
            let mut im = ip;
            ip[j] += h;
            im[j] -= h;
            let op = Self::outputs_from_eval(&self.evaluate(old, dt_s, &ip)?);
            let om = Self::outputs_from_eval(&self.evaluate(old, dt_s, &im)?);
            let mut acc = 0.0;
            for i in 0..4 {
                acc += bar_outputs[i] * (op[i] - om[i]);
            }
            bar_inputs[j] = acc / (2.0 * h);
        }
        Ok(())
    }
}

// ============================================================================
// Sealed RoombaDynamicSystem wrapper over fs_system::System
// ============================================================================

struct RoombaController {
    motors_enabled: bool,
    autonomous: bool,
    mode: RoombaMode,
    time_in_mode_s: f64,
    left_cmd_m_s: f64,
    right_cmd_m_s: f64,
    turn_sign: f64,
}

/// Complete physical snapshot of the convergence-architecture Roomba cleaner.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoombaDynamicSnapshot {
    /// Simulation time [s].
    pub time_s: f64,
    /// Accepted `fs_system::System` steps.
    pub steps: u64,
    /// World `x` coordinate of chassis center [m].
    pub x_m: f64,
    /// World `y` coordinate of chassis center [m].
    pub y_m: f64,
    /// Chassis heading angle [rad].
    pub heading_rad: f64,
    /// World `x` velocity [m/s].
    pub vx_m_s: f64,
    /// World `y` velocity [m/s].
    pub vy_m_s: f64,
    /// Translational speed magnitude [m/s].
    pub speed_m_s: f64,
    /// Yaw angular velocity [rad/s].
    pub omega_rad_s: f64,
    /// Active controller navigation mode (`"spiral"`, `"straight"`, `"turn"`, `"backup"`).
    pub mode: &'static str,
    /// Last accepted bumper normal contact force [N].
    pub bumper_contact_force_n: f64,
    /// Peak bumper impact force recorded over the run [N].
    pub peak_bumper_force_n: f64,
    /// Number of physical bumper-switch impact triggers.
    pub bumper_impact_count: u64,
    /// Cumulative wheel motor work delivered [J].
    pub motor_work_j: f64,
    /// First-Law cumulative energy residual reported by `fs_system::Ledger` [J].
    pub ledger_energy_residual_j: f64,
    /// Second-Law cumulative entropy generated reported by `fs_system::Ledger` [J/K].
    pub ledger_entropy_generated_j_per_k: f64,
    /// Heat dissipated in tire slip and floor rolling/scrub resistance [J].
    pub wheel_floor_heat_j: f64,
    /// Heat dissipated in viscoelastic bumper-wall impacts [J].
    pub bumper_heat_j: f64,
}

/// Sealed three-component dynamic Roomba cleaner stepped by [`fs_system::System`].
pub struct RoombaDynamicSystem {
    card: RoombaDynamicCard,
    system: System,
    ctrl: Rc<RefCell<RoombaController>>,
    n_drive: NodeId,
    n_chassis: NodeId,
    n_bumper: NodeId,
    pool: ArenaPool,
    gate: CancelGate,
    step_seq: u64,
}

impl RoombaDynamicSystem {
    /// Construct and seal a new dynamic Roomba cleaner on `fs_system::System`.
    ///
    /// # Errors
    /// Returns [`RoombaComponentError::InvalidCard`] if `card` fails validation.
    pub fn new(card: RoombaDynamicCard) -> Result<Self, RoombaComponentError> {
        card.validate()?;
        let init_drive = WheelDriveState::initial(&card);
        let init_chassis = Chassis2dState::initial(&card);
        let init_bumper = BumperContactState::initial(&card);

        let ctrl = Rc::new(RefCell::new(RoombaController {
            motors_enabled: true,
            autonomous: true,
            mode: RoombaMode::Straight,
            time_in_mode_s: 0.0,
            left_cmd_m_s: card.cruise_speed_m_s,
            right_cmd_m_s: card.cruise_speed_m_s,
            turn_sign: 1.0,
        }));

        let mut b = SystemBuilder::new();
        let n_drive = b
            .add_with_tangent(
                "wheel_drive",
                DifferentialWheelDriveComponent::new(card.clone()),
                init_drive,
            )
            .expect("add wheel_drive");
        let n_chassis = b
            .add_with_tangent(
                "chassis_2d",
                RoombaChassis2dComponent::new(card.clone()),
                init_chassis,
            )
            .expect("add chassis_2d");
        let n_bumper = b
            .add_with_tangent(
                "bumper_contact",
                BumperWallContactComponent::new(card.clone()),
                init_bumper,
            )
            .expect("add bumper_contact");

        let p_drv_ch = b.port(n_drive, "chassis").expect("drive.chassis");
        let p_drv_mot = b.port(n_drive, "motors").expect("drive.motors");
        let p_drv_heat = b.port(n_drive, "heat").expect("drive.heat");
        let p_drv_en = b.port(n_drive, "motor_enable").expect("drive.motor_enable");

        let p_ch_drv = b.port(n_chassis, "drive").expect("chassis.drive");
        let p_ch_bmp = b.port(n_chassis, "bumper").expect("chassis.bumper");

        let p_bmp_ch = b.port(n_bumper, "chassis").expect("bumper.chassis");
        let p_bmp_heat = b.port(n_bumper, "heat").expect("bumper.heat");

        // Energy-conserving 3-DOF planar power bonds
        b.bond(p_drv_ch, p_ch_drv).expect("bond drive<->chassis");
        b.bond(p_bmp_ch, p_ch_bmp).expect("bond bumper<->chassis");

        // Named thermal dissipation sinks audited in fs_system::Ledger
        let t_amb = card.ambient_temp_k;
        b.heat_route(
            p_drv_heat,
            &[],
            Some(heat_sink("wheel_floor_ambient", t_amb).expect("wheel_floor_ambient sink")),
            RouteTemperature::Fixed(t_amb),
        )
        .expect("route wheel_floor_ambient");
        b.heat_route(
            p_bmp_heat,
            &[],
            Some(heat_sink("bumper_ambient", t_amb).expect("bumper_ambient sink")),
            RouteTemperature::Fixed(t_amb),
        )
        .expect("route bumper_ambient");

        {
            let c = Rc::clone(&ctrl);
            b.boundary(
                p_drv_mot,
                Box::new(move |_t0, _dt, out| {
                    let s = c.borrow();
                    out[0] = s.left_cmd_m_s;
                    out[1] = s.right_cmd_m_s;
                }),
            )
            .expect("boundary drive.motors");
        }
        {
            let c = Rc::clone(&ctrl);
            b.boundary(
                p_drv_en,
                Box::new(move |_t0, _dt, out| {
                    out[0] = if c.borrow().motors_enabled { 1.0 } else { 0.0 };
                }),
            )
            .expect("boundary drive.motor_enable");
        }

        let mut system = b.seal().expect("seal RoombaDynamicSystem");
        let mut cfg = SolveConfig::default();
        cfg.max_iterations = 32;
        cfg.absolute_tolerance = 1.0e-12;
        system.set_config(cfg);

        Ok(Self {
            card,
            system,
            ctrl,
            n_drive,
            n_chassis,
            n_bumper,
            pool: ArenaPool::new(ArenaConfig::default()),
            gate: CancelGate::new_clock_free(),
            step_seq: 0,
        })
    }

    /// Enable or disable wheel drive motors (`false` puts robot into unpowered free coast-down).
    pub fn set_motors_enabled(&mut self, enabled: bool) {
        self.ctrl.borrow_mut().motors_enabled = enabled;
    }

    /// Override manual left/right wheel speed commands (`autonomous = false`).
    pub fn set_manual_wheel_commands(&mut self, left_m_s: f64, right_m_s: f64) {
        if left_m_s.is_finite() && right_m_s.is_finite() {
            let mut c = self.ctrl.borrow_mut();
            c.autonomous = false;
            c.left_cmd_m_s = left_m_s.clamp(-2.0, 2.0);
            c.right_cmd_m_s = right_m_s.clamp(-2.0, 2.0);
        }
    }

    /// Tarjan SCC block shape `(total_blocks, looped_blocks)`.
    #[must_use]
    pub fn plan_shape(&self) -> (usize, usize) {
        self.system.plan_shape()
    }

    /// Cumulative energy and entropy ledger owned by `fs_system::System`.
    #[must_use]
    pub fn ledger(&self) -> &Ledger {
        self.system.ledger()
    }

    /// Advance the sealed `fs_system::System` by one step `dt_s` [s].
    ///
    /// # Errors
    /// Propagates any [`SystemError`] from `fs_system::System::step`.
    pub fn step(&mut self, dt_s: f64) -> Result<StepReport, SystemError> {
        let key = StreamKey {
            seed: 0x6594_0844,
            kernel_id: 1,
            tile: 0,
            iteration: self.step_seq,
        };
        let gate = &self.gate;
        let system = &mut self.system;
        let report = self.pool.scope(|arena| {
            let cx = Cx::new(gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            system.step(dt_s, &cx)
        })?;
        self.step_seq += 1;

        // Autonomous physical bumper-triggered redirect state machine:
        // reacts strictly to measured physical bumper contact force, never teleporting pose!
        let bumper_pressed = self
            .system
            .state::<BumperContactState>(self.n_bumper)
            .expect("bumper state")
            .switch_pressed;
        let mut c = self.ctrl.borrow_mut();
        if c.autonomous && c.motors_enabled {
            c.time_in_mode_s += dt_s;
            if bumper_pressed && !matches!(c.mode, RoombaMode::Backup) {
                c.mode = RoombaMode::Backup;
                c.time_in_mode_s = 0.0;
                c.turn_sign = -c.turn_sign;
            }
            let v_nom = self.card.cruise_speed_m_s;
            let v_turn = 0.5 * self.card.track_width_m * self.card.turn_rate_rad_s;
            match c.mode {
                RoombaMode::Backup => {
                    c.left_cmd_m_s = -0.6 * v_nom;
                    c.right_cmd_m_s = -0.6 * v_nom;
                    if c.time_in_mode_s >= 0.45 {
                        c.mode = RoombaMode::Turn;
                        c.time_in_mode_s = 0.0;
                    }
                }
                RoombaMode::Turn => {
                    c.left_cmd_m_s = -c.turn_sign * v_turn;
                    c.right_cmd_m_s = c.turn_sign * v_turn;
                    if c.time_in_mode_s >= 1.1 {
                        c.mode = RoombaMode::Straight;
                        c.time_in_mode_s = 0.0;
                    }
                }
                RoombaMode::Straight | RoombaMode::Spiral => {
                    c.left_cmd_m_s = v_nom;
                    c.right_cmd_m_s = v_nom;
                }
            }
        }
        Ok(report)
    }

    /// Advance for `duration_s` using deterministic substeps of at most `max_substep_s` [s].
    ///
    /// # Errors
    /// Propagates any [`SystemError`] if `duration_s` is invalid or any substep refuses.
    pub fn advance(&mut self, duration_s: f64, max_substep_s: f64) -> Result<usize, SystemError> {
        if !duration_s.is_finite() || duration_s <= 0.0 {
            return Err(SystemError::Step { dt_s: duration_s });
        }
        let sub = if max_substep_s.is_finite() && max_substep_s > 0.0 {
            max_substep_s
        } else {
            DEFAULT_SUBSTEP_S
        };
        let n = (duration_s / sub).ceil().max(1.0) as usize;
        let dt = duration_s / (n as f64);
        for _ in 0..n {
            self.step(dt)?;
        }
        Ok(n)
    }

    fn sink_heat_j(&self, name: &str) -> f64 {
        self.system
            .ledger()
            .sinks
            .iter()
            .find(|s| s.name == name)
            .map_or(0.0, |s| s.heat_j.value())
    }

    /// Capture a complete telemetry and ledger snapshot.
    #[must_use]
    pub fn snapshot(&self) -> RoombaDynamicSnapshot {
        let drv = self
            .system
            .state::<WheelDriveState>(self.n_drive)
            .expect("drive state");
        let ch = self
            .system
            .state::<Chassis2dState>(self.n_chassis)
            .expect("chassis state");
        let bmp = self
            .system
            .state::<BumperContactState>(self.n_bumper)
            .expect("bumper state");
        let ledger = self.system.ledger();
        let mode = self.ctrl.borrow().mode.as_str();
        RoombaDynamicSnapshot {
            time_s: self.system.time_s(),
            steps: ledger.steps,
            x_m: ch.x_m,
            y_m: ch.y_m,
            heading_rad: ch.heading_rad,
            vx_m_s: ch.vx_m_s,
            vy_m_s: ch.vy_m_s,
            speed_m_s: (ch.vx_m_s * ch.vx_m_s + ch.vy_m_s * ch.vy_m_s).sqrt(),
            omega_rad_s: ch.omega_rad_s,
            mode,
            bumper_contact_force_n: bmp.last_contact_force_n,
            peak_bumper_force_n: bmp.peak_contact_force_n,
            bumper_impact_count: bmp.impact_count,
            motor_work_j: drv.cumulative_motor_work_j,
            ledger_energy_residual_j: ledger.energy_residual_j(),
            ledger_entropy_generated_j_per_k: ledger.entropy_generated_j_per_k(),
            wheel_floor_heat_j: self.sink_heat_j("wheel_floor_ambient"),
            bumper_heat_j: self.sink_heat_j("bumper_ambient"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_ports::component::conformance::{Case, check_component, check_port_tangent};

    fn with_cx<F: FnOnce(&Cx<'_>)>(f: F) {
        let pool = ArenaPool::new(ArenaConfig::default());
        let gate = CancelGate::new_clock_free();
        let key = StreamKey {
            seed: 2003,
            kernel_id: 4,
            tile: 0,
            iteration: 0,
        };
        pool.scope(|arena| {
            let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            f(&cx);
        });
    }

    #[test]
    fn all_three_roomba_components_pass_fs_ports_conformance_and_tangents() {
        let card = RoombaDynamicCard::nominal_2003_cleaner();
        with_cx(|cx| {
            // 0. DifferentialWheelDriveComponent
            let drv = DifferentialWheelDriveComponent::new(card.clone());
            let drv_s0 = WheelDriveState {
                heading_rad: 0.4,
                left_wheel_angle_rad: 0.0,
                right_wheel_angle_rad: 0.0,
                last_left_speed_m_s: 0.2,
                last_right_speed_m_s: 0.3,
                cumulative_motor_work_j: 0.0,
            };
            let drv_stale = WheelDriveState::initial(&card);
            let drv_in = [-0.25, -0.10, -0.4, 0.30, 0.35, AMBIENT_TEMP_K, 1.0];
            let drv_case = Case {
                state: &drv_s0,
                stale: &drv_stale,
                dt_s: DEFAULT_SUBSTEP_S,
                inputs: &drv_in,
            };
            check_component(&drv, &drv_case, cx)
                .expect("DifferentialWheelDriveComponent conformance");
            check_port_tangent(&drv, &drv_case, 1.0e-5, 1.0e-7, cx)
                .expect("DifferentialWheelDriveComponent PortTangent");

            // 1. RoombaChassis2dComponent (ExactLinear)
            let ch = RoombaChassis2dComponent::new(card.clone());
            let ch_s0 = Chassis2dState {
                x_m: 0.2,
                y_m: -0.1,
                heading_rad: 0.4,
                vx_m_s: 0.25,
                vy_m_s: 0.10,
                omega_rad_s: 0.4,
            };
            let ch_stale = Chassis2dState::initial(&card);
            let ch_in = [1.5, -0.5, 0.1, -2.0, 0.3, 0.0];
            let ch_case = Case {
                state: &ch_s0,
                stale: &ch_stale,
                dt_s: DEFAULT_SUBSTEP_S,
                inputs: &ch_in,
            };
            check_component(&ch, &ch_case, cx).expect("RoombaChassis2dComponent conformance");
            check_port_tangent(&ch, &ch_case, 1.0e-5, 1.0e-7, cx)
                .expect("RoombaChassis2dComponent PortTangent");

            // 2. BumperWallContactComponent (actively compressing +x wall at x = 2.0 - 0.17 + 0.005)
            let bmp = BumperWallContactComponent::new(card.clone());
            let bmp_s0 = BumperContactState {
                x_m: 1.835,
                y_m: 0.1,
                last_contact_force_n: 40.0,
                peak_contact_force_n: 40.0,
                last_contact_normal: [-1.0, 0.0],
                impact_count: 1,
                switch_pressed: true,
            };
            let bmp_stale = BumperContactState::initial(&card);
            let bmp_in = [-0.25, -0.05, 0.0, AMBIENT_TEMP_K];
            let bmp_case = Case {
                state: &bmp_s0,
                stale: &bmp_stale,
                dt_s: DEFAULT_SUBSTEP_S,
                inputs: &bmp_in,
            };
            check_component(&bmp, &bmp_case, cx).expect("BumperWallContactComponent conformance");
            check_port_tangent(&bmp, &bmp_case, 1.0e-5, 1.0e-6, cx)
                .expect("BumperWallContactComponent PortTangent");
        });
    }

    #[test]
    fn unpowered_coast_down_matches_coulomb_stopping_distance_and_energy_to_heat() {
        // Pure Coulomb floor rolling friction (zero viscous drag, motors off):
        // Stopping distance x_stop = v0^2 / (2 * mu * g), heat dissipated == 0.5 * m * v0^2.
        let mut card = RoombaDynamicCard::nominal_2003_cleaner();
        card.initial_x_m = -1.0;
        card.initial_speed_m_s = 0.80;
        card.floor_rolling_mu = 0.05;
        card.floor_viscous_n_s_per_m = 0.0;

        let mut sys = RoombaDynamicSystem::new(card.clone()).expect("build coasting Roomba");
        assert_eq!(sys.plan_shape(), (1, 1));
        sys.set_motors_enabled(false);
        sys.advance(2.5, DEFAULT_SUBSTEP_S).expect("coast down");
        let snap = sys.snapshot();

        let ke0 = 0.5 * card.mass_kg * card.initial_speed_m_s * card.initial_speed_m_s;
        let dx_hand = (card.initial_speed_m_s * card.initial_speed_m_s)
            / (2.0 * card.floor_rolling_mu * card.gravity_m_s2);
        let dx_actual = snap.x_m - card.initial_x_m;

        assert!(snap.speed_m_s < 1.0e-3, "robot must come to rest: v={}", snap.speed_m_s);
        assert!(
            (dx_actual - dx_hand).abs() / dx_hand < 0.015,
            "emergent stopping distance {:.4} m vs v0^2/(2*mu*g)={:.4} m",
            dx_actual,
            dx_hand
        );
        assert!(
            (snap.wheel_floor_heat_j - ke0).abs() < 1.0e-3,
            "floor friction heat {:.6} J must equal initial KE {:.6} J",
            snap.wheel_floor_heat_j,
            ke0
        );
        assert!(
            snap.ledger_energy_residual_j.abs() < 1.0e-8,
            "coast-down First-Law residual: {} J",
            snap.ledger_energy_residual_j
        );
    }

    #[test]
    fn physical_wall_bumper_impact_triggers_autonomous_redirect_without_penetration_or_leak() {
        let mut card = RoombaDynamicCard::nominal_2003_cleaner();
        // Start 0.35 m from the +x wall (`wall = 2.0`, bumper touches at `x = 1.83`), heading +x.
        card.initial_x_m = 1.48;
        card.initial_y_m = 0.0;
        card.initial_heading_rad = 0.0;
        card.obstacles.push(RectCollider {
            x_m: -0.8,
            y_m: 0.4,
            width_m: 0.5,
            height_m: 0.5,
        });

        let mut sys = RoombaDynamicSystem::new(card.clone()).expect("build wall-impact Roomba");
        sys.advance(3.5, DEFAULT_SUBSTEP_S).expect("drive into wall and redirect");
        let snap = sys.snapshot();

        assert!(
            snap.bumper_impact_count >= 1,
            "robot must physically impact the wall and trigger bumper switch"
        );
        assert!(
            snap.peak_bumper_force_n > 10.0,
            "bumper must exert real physical contact force on wall: {:.2} N",
            snap.peak_bumper_force_n
        );
        assert!(
            snap.bumper_heat_j > 0.01,
            "viscoelastic bumper impact must dissipate real heat: {:.4} J",
            snap.bumper_heat_j
        );
        // After backing up and turning for ~1.55 s, chassis must have moved away from the +x wall
        // and rotated away from heading 0, never escaping the room!
        assert!(
            snap.x_m < 1.80 && snap.x_m.abs() < 2.0 - card.bumper_radius_m + 0.03,
            "robot must stay inside room and redirect away from +x wall: x={:.4} m",
            snap.x_m
        );
        assert!(
            snap.heading_rad.abs() > 0.5,
            "autonomous redirect must physically turn chassis heading: {:.3} rad",
            snap.heading_rad
        );
        assert!(
            snap.ledger_energy_residual_j.abs() < 1.0e-7,
            "wall impact + redirect First-Law residual: {} J",
            snap.ledger_energy_residual_j
        );
        assert!(snap.ledger_entropy_generated_j_per_k > 1.0e-3);
    }

    #[test]
    fn oblique_rectangular_obstacle_impact_exerts_force_redirects_and_closes_ledger() {
        let mut card = RoombaDynamicCard::nominal_2003_cleaner();
        // Place a rectangular furniture leg directly ahead at an oblique corner offset.
        card.obstacles.push(RectCollider {
            x_m: 0.65,
            y_m: 0.14,
            width_m: 0.30,
            height_m: 0.30,
        });
        card.initial_x_m = 0.0;
        card.initial_y_m = 0.0;
        card.initial_heading_rad = 0.0;

        let mut sys = RoombaDynamicSystem::new(card).expect("build obstacle-impact Roomba");
        sys.advance(2.5, DEFAULT_SUBSTEP_S)
            .expect("drive into obstacle corner and redirect");
        let snap = sys.snapshot();

        assert!(
            snap.bumper_impact_count >= 1,
            "robot must physically collide with interior rectangular obstacle"
        );
        assert!(
            snap.peak_bumper_force_n > 5.0,
            "obstacle impact must produce real contact force: {:.2} N",
            snap.peak_bumper_force_n
        );
        assert!(
            snap.bumper_heat_j > 0.005,
            "obstacle viscoelastic impact must dissipate real heat: {:.5} J",
            snap.bumper_heat_j
        );
        // Must never penetrate inside obstacle AABB [0.50, 0.80] x [-0.01, 0.29]
        assert!(
            !(snap.x_m > 0.50 && snap.x_m < 0.80 && snap.y_m > -0.01 && snap.y_m < 0.29),
            "robot center must never penetrate interior obstacle: ({:.3}, {:.3})",
            snap.x_m,
            snap.y_m
        );
        assert!(
            snap.ledger_energy_residual_j.abs() < 1.0e-7,
            "obstacle corner impact First-Law residual: {} J",
            snap.ledger_energy_residual_j
        );
    }
}
