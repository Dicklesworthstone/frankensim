//! Convergence-architecture dynamic Elias Howe US 4,750 lockstitch sewing machine.
//!
//! Composes Elias Howe's 1846 lockstitch sewing machine as three independently
//! conformant [`fs_ports::component::Component`]s with exact [`PortTangent`]s
//! stepped atomically by [`fs_system::System`] under a persistent
//! [`fs_exec::CancelGate`], [`fs_alloc::ArenaPool`], and [`fs_system::Ledger`]
//! (bead `frankensim-rc-1109-root-3gc12.13.4`):
//!
//! 0. `main_shaft` ([`MainShaftFlywheelComponent`], `Class::Smooth` +
//!    [`PortTangent`]): cast-iron handwheel & cam shaft inertia driven by a
//!    treadle/handwheel belt (with slip dissipation) against journal bearing
//!    drag, validated against `fs_mbd::howe::step_howe_topology`.
//! 1. `needle_thread` ([`NeedleThreadComponent`], `Class::Smooth` +
//!    [`PortTangent`]): curved eye-pointed needle piercing cloth (dissipating
//!    cloth penetration drag into `cloth_needle_ambient`) and unilateral
//!    elastic upper-thread take-up tension spring that tightens ONLY when the
//!    dynamic shuttle physically passed through the needle's open loop window
//!    during the current revolution (Claim 1 lockstitch interlock).
//! 2. `shuttle_trough` ([`ShuttleTroughComponent`], `Class::Smooth` +
//!    [`PortTangent`]): wrought-iron bobbin shuttle K translating along
//!    prismatic trough I (axis validated via `fs_mbd::articulated::JointModel::prismatic`)
//!    with real mass `m_shuttle`, Coulomb + viscous trough friction, and
//!    compliant leather picker-stave drive from the main-shaft shuttle cam.
//!
//! ## Card provenance disclosure
//! US 4,750 (1846) prints only the needle-eye offset (`1/8 in`) and baster-point
//! pitch (`3/4 in`), with no flywheel inertia, shuttle mass, or friction values.
//! [`HoweMachineCard::nominal_1846_lockstitch`] is an explicit, user-overridable
//! engineering reference card. Shuttle lag, stitch interlocking, thread tension
//! spikes, coast-down stopping, and energy/entropy balance emerge from dynamics.

use core::cell::RefCell;
use core::f64::consts::{PI, TAU};
use core::fmt;
use core::num::NonZeroUsize;
use std::rc::Rc;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ga::Vec3;
use fs_mbd::articulated::{JointKind, JointModel};
use fs_mbd::howe::{HoweTopologyParams, step_howe_topology};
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

/// Standard ambient workshop temperature [K].
pub const AMBIENT_TEMP_K: f64 = 293.15;

/// Regularization speed for cast-iron trough Coulomb friction `tanh(v / v_reg)` [m/s].
const TROUGH_COULOMB_V_REG_M_S: f64 = 2.0e-3;

/// Default deterministic substep for picker/shuttle dynamics [s] (2 kHz).
pub const DEFAULT_SUBSTEP_S: f64 = 5.0e-4;

/// Refusal type for the Howe sewing-machine convergence components.
#[derive(Debug, Clone, PartialEq)]
pub enum HoweComponentError {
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
    /// Internal implicit-midpoint scalar solve failed to converge.
    InnerSolveFailed(&'static str),
}

impl fmt::Display for HoweComponentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => write!(f, "howe component step cancelled"),
            Self::InvalidStep(dt) => write!(f, "invalid step duration {dt} s"),
            Self::NonFiniteInput(name) => write!(f, "non-finite input `{name}`"),
            Self::InvalidTemperature(t) => write!(f, "invalid temperature {t} K"),
            Self::InvalidCard(msg) => write!(f, "invalid howe machine card: {msg}"),
            Self::InnerSolveFailed(msg) => write!(f, "howe inner midpoint solve failed: {msg}"),
        }
    }
}

impl std::error::Error for HoweComponentError {}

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
) -> Result<(), HoweComponentError> {
    cx.checkpoint().map_err(|_| HoweComponentError::Cancelled)?;
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(HoweComponentError::InvalidStep(dt_s));
    }
    if inputs.iter().any(|v| !v.is_finite()) {
        return Err(HoweComponentError::NonFiniteInput("wire"));
    }
    Ok(())
}

/// Cancellation-free `sin(x) / x` with exact value `1.0` at `x = 0`.
#[inline]
fn sinc(x: f64) -> f64 {
    if x.abs() < 1.0e-4 {
        let x2 = x * x;
        1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 - x2 / 5040.0))
    } else {
        x.sin() / x
    }
}

/// Exact derivative `d(sinc(x)) / dx` with exact value `0.0` at `x = 0`.
#[inline]
fn dsinc_dx(x: f64) -> f64 {
    if x.abs() < 1.0e-4 {
        let x2 = x * x;
        x * (-1.0 / 3.0 + x2 * (1.0 / 30.0 - x2 / 840.0))
    } else {
        (x * x.cos() - x.sin()) / (x * x)
    }
}

/// Declared engineering reference card for Elias Howe's US 4,750 sewing machine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoweMachineCard {
    /// Main shaft + handwheel + cams rotational inertia [kg·m^2].
    pub shaft_inertia_kg_m2: f64,
    /// Treadle / handwheel belt drive conductance [N·m·s/rad].
    pub belt_drive_conductance_nm_s_per_rad: f64,
    /// Target main-shaft angular velocity when driven [rad/s] (~180 stitches/min = 6π rad/s).
    pub target_shaft_omega_rad_s: f64,
    /// Main-shaft journal bearing viscous drag [N·m·s/rad].
    pub shaft_bearing_viscous_nm_s_per_rad: f64,
    /// Curved needle stroke amplitude [m].
    pub needle_stroke_m: f64,
    /// Cloth penetration viscous drag on needle during cloth-piercing phase [N·s/m].
    pub cloth_needle_drag_n_s_per_m: f64,
    /// Lockstitch upper-thread tension drag during stitch-set take-up [N·m·s/rad].
    pub thread_takeup_drag_nm_s_per_rad: f64,
    /// Wrought-iron shuttle K + bobbin mass [kg].
    pub shuttle_mass_kg: f64,
    /// Full reciprocating stroke of shuttle K in trough I [m].
    pub shuttle_stroke_m: f64,
    /// Compliant leather picker-stave drive stiffness [N/m].
    pub picker_stiffness_n_per_m: f64,
    /// Compliant leather picker-stave impact damping [N·s/m].
    pub picker_damping_n_s_per_m: f64,
    /// Sliding Coulomb friction coefficient of shuttle K in cast-iron trough I [1].
    pub trough_friction_mu: f64,
    /// Viscous lubricant drag along trough I [N·s/m].
    pub trough_viscous_n_s_per_m: f64,
    /// Assembly edit: whether Claim 1's aligned shuttle-through-needle-loop track is installed.
    pub has_claim_1_interlock: bool,
    /// Assembly edit: whether upper & bobbin threads are loaded.
    pub thread_loaded: bool,
    /// Initial shaft angular speed [rad/s].
    pub initial_omega_rad_s: f64,
    /// Gravitational acceleration [m/s^2].
    pub gravity_m_s2: f64,
    /// Ambient temperature [K].
    pub ambient_temp_k: f64,
}

impl HoweMachineCard {
    /// Explicit 1846 benchtop lockstitch sewing machine reference card.
    #[must_use]
    pub fn nominal_1846_lockstitch() -> Self {
        Self {
            shaft_inertia_kg_m2: 0.015,
            belt_drive_conductance_nm_s_per_rad: 0.35,
            target_shaft_omega_rad_s: 18.0, // ~172 stitches/min
            shaft_bearing_viscous_nm_s_per_rad: 0.004,
            needle_stroke_m: 0.036,
            cloth_needle_drag_n_s_per_m: 28.0,
            thread_takeup_drag_nm_s_per_rad: 0.045,
            shuttle_mass_kg: 0.085,
            shuttle_stroke_m: 0.090,
            picker_stiffness_n_per_m: 1_800.0,
            picker_damping_n_s_per_m: 6.5,
            trough_friction_mu: 0.14,
            trough_viscous_n_s_per_m: 0.45,
            has_claim_1_interlock: true,
            thread_loaded: true,
            initial_omega_rad_s: 0.0,
            gravity_m_s2: STANDARD_GRAVITY_M_S2,
            ambient_temp_k: AMBIENT_TEMP_K,
        }
    }

    /// Validate all card parameters and confirm source-order topology via `fs-mbd::howe`.
    ///
    /// # Errors
    /// Returns [`HoweComponentError::InvalidCard`] on invalid parameters.
    pub fn validate(&self) -> Result<(), HoweComponentError> {
        let positive = [
            (self.shaft_inertia_kg_m2, "shaft_inertia_kg_m2"),
            (self.needle_stroke_m, "needle_stroke_m"),
            (self.shuttle_mass_kg, "shuttle_mass_kg"),
            (self.shuttle_stroke_m, "shuttle_stroke_m"),
            (self.picker_stiffness_n_per_m, "picker_stiffness_n_per_m"),
            (self.gravity_m_s2, "gravity_m_s2"),
            (self.ambient_temp_k, "ambient_temp_k"),
        ];
        for (v, name) in positive {
            if !v.is_finite() || v <= 0.0 {
                return Err(HoweComponentError::InvalidCard(name));
            }
        }
        let non_neg = [
            (self.belt_drive_conductance_nm_s_per_rad, "belt_drive_conductance"),
            (self.target_shaft_omega_rad_s, "target_shaft_omega_rad_s"),
            (self.shaft_bearing_viscous_nm_s_per_rad, "shaft_bearing_viscous"),
            (self.cloth_needle_drag_n_s_per_m, "cloth_needle_drag"),
            (self.thread_takeup_drag_nm_s_per_rad, "thread_takeup_drag"),
            (self.picker_damping_n_s_per_m, "picker_damping"),
            (self.trough_friction_mu, "trough_friction_mu"),
            (self.trough_viscous_n_s_per_m, "trough_viscous"),
            (self.initial_omega_rad_s, "initial_omega_rad_s"),
        ];
        for (v, name) in non_neg {
            if !v.is_finite() || v < 0.0 {
                return Err(HoweComponentError::InvalidCard(name));
            }
        }
        step_howe_topology(HoweTopologyParams {
            crank_angle_rad: 0.0,
            loop_slack_normalized: 0.65,
            claim_1_interlock_enabled: self.has_claim_1_interlock,
        })
        .map_err(|_| HoweComponentError::InvalidCard("fs-mbd Howe topology refused"))?;
        Ok(())
    }
}

// ============================================================================
// 0. MainShaftFlywheelComponent (handwheel inertia + treadle belt + bearings)
// ============================================================================

/// Accepted state of [`MainShaftFlywheelComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct MainShaftState {
    /// Continuous main-shaft crank angle [rad].
    pub theta_rad: f64,
    /// Main-shaft angular velocity [rad/s].
    pub omega_rad_s: f64,
    /// Cumulative mechanical work supplied by the treadle/handwheel belt [J].
    pub cumulative_drive_work_j: f64,
}

impl MainShaftState {
    /// Initial shaft state at `theta = 0` with `card.initial_omega_rad_s`.
    #[must_use]
    pub fn initial(card: &HoweMachineCard) -> Self {
        Self {
            theta_rad: 0.0,
            omega_rad_s: card.initial_omega_rad_s,
            cumulative_drive_work_j: 0.0,
        }
    }

    /// Rotational kinetic energy `0.5 * I_shaft * omega^2` [J].
    #[must_use]
    pub fn stored_energy_j(&self, card: &HoweMachineCard) -> f64 {
        0.5 * card.shaft_inertia_kg_m2 * self.omega_rad_s * self.omega_rad_s
    }
}

/// Main crank & handwheel rotational inertia driven by a slipping treadle belt.
#[derive(Debug, Clone)]
pub struct MainShaftFlywheelComponent {
    card: HoweMachineCard,
    ports: [PortSpec; 5],
}

struct ShaftEval {
    theta1: f64,
    omega1: f64,
    omega_mid: f64,
    tau_belt: f64,
    q_heat: f64,
    stored_change_j: f64,
    dissipated_j: f64,
    drive_work_j: f64,
    dom_mid_dtau_ext: f64,
    dom_mid_domega_cmd: f64,
    dom_mid_denable: f64,
    dq_dom_mid: f64,
    dq_domega_cmd: f64,
    dq_denable: f64,
    enable: f64,
    omega_cmd: f64,
    scale_j: f64,
}

impl MainShaftFlywheelComponent {
    /// Build a new main-shaft flywheel component from the declared card.
    #[must_use]
    pub fn new(card: HoweMachineCard) -> Self {
        let ports = [
            PortSpec::power(
                sid("needle"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::EffortIn,
                nz(1),
            )
            .expect("shaft needle port"),
            PortSpec::power(
                sid("shuttle"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::EffortIn,
                nz(1),
            )
            .expect("shaft shuttle port"),
            PortSpec::power(
                sid("treadle"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::FlowIn,
                nz(1),
            )
            .expect("shaft treadle port"),
            PortSpec::heat(sid("heat"), PortRole::EffortIn).expect("shaft heat port"),
            PortSpec::signal_in(sid("drive_enable"), nz(1)),
        ];
        Self { card, ports }
    }

    fn evaluate(
        &self,
        old: &MainShaftState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<ShaftEval, HoweComponentError> {
        let tau_needle = inputs[0];
        let tau_shuttle = inputs[1];
        let omega_cmd = inputs[2];
        let t_sink = inputs[3];
        let enable = inputs[4].max(0.0);
        if !(t_sink > 0.0) {
            return Err(HoweComponentError::InvalidTemperature(t_sink));
        }

        // Exact closed-form linear implicit midpoint solve for omega1:
        // I*(om1 - om0)/dt = tau_needle + tau_shuttle + enable*c_b*(omega_cmd - om_mid) - c_brg*om_mid
        let i_s = self.card.shaft_inertia_kg_m2;
        let c_b = self.card.belt_drive_conductance_nm_s_per_rad;
        let c_brg = self.card.shaft_bearing_viscous_nm_s_per_rad;
        let om0 = old.omega_rad_s;
        let a = i_s / dt_s + 0.5 * (enable * c_b + c_brg);
        let rhs = (i_s / dt_s - 0.5 * (enable * c_b + c_brg)) * om0
            + tau_needle
            + tau_shuttle
            + enable * c_b * omega_cmd;
        let omega1 = rhs / a;
        let omega_mid = 0.5 * (om0 + omega1);
        let theta1 = old.theta_rad + omega_mid * dt_s;

        let tau_belt = enable * c_b * (omega_cmd - omega_mid);
        let p_slip = enable * c_b * (omega_cmd - omega_mid) * (omega_cmd - omega_mid);
        let p_brg = c_brg * omega_mid * omega_mid;
        let p_diss = (p_slip + p_brg).max(0.0);
        let dissipated_j = p_diss * dt_s;
        let q_heat = -p_diss;
        let drive_work_j = tau_belt * omega_cmd * dt_s;

        let e0 = old.stored_energy_j(&self.card);
        let e1 = 0.5 * i_s * omega1 * omega1;
        let stored_change_j = e1 - e0;

        let dom_mid_dtau_ext = 0.5 / a;
        let dom_mid_domega_cmd = 0.5 * (enable * c_b) / a;
        let dom_mid_denable = if inputs[4] >= 0.0 {
            0.5 * c_b * (omega_cmd - omega_mid) / a
        } else {
            0.0
        };
        let dq_dom_mid = 2.0 * enable * c_b * (omega_cmd - omega_mid) - 2.0 * c_brg * omega_mid;
        let dq_domega_cmd = -2.0 * enable * c_b * (omega_cmd - omega_mid);
        let dq_denable = if inputs[4] >= 0.0 {
            -c_b * (omega_cmd - omega_mid) * (omega_cmd - omega_mid)
        } else {
            0.0
        };

        let scale_j = e0.abs().max(e1.abs()).max(1.0)
            + ((tau_needle + tau_shuttle) * omega_mid * dt_s).abs()
            + drive_work_j.abs()
            + dissipated_j;

        Ok(ShaftEval {
            theta1,
            omega1,
            omega_mid,
            tau_belt,
            q_heat,
            stored_change_j,
            dissipated_j,
            drive_work_j,
            dom_mid_dtau_ext,
            dom_mid_domega_cmd,
            dom_mid_denable,
            dq_dom_mid,
            dq_domega_cmd,
            dq_denable,
            enable,
            omega_cmd,
            scale_j,
        })
    }
}

impl Component for MainShaftFlywheelComponent {
    type State = MainShaftState;
    type Error = HoweComponentError;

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

        new.theta_rad = ev.theta1;
        new.omega_rad_s = ev.omega1;
        new.cumulative_drive_work_j = old.cumulative_drive_work_j + ev.drive_work_j;

        outputs[0] = ev.omega_mid;
        outputs[1] = ev.omega_mid;
        outputs[2] = ev.tau_belt;
        outputs[3] = ev.q_heat;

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

impl PortTangent for MainShaftFlywheelComponent {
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
        let ev = self.evaluate(old, dt_s, inputs)?;
        let c_b = self.card.belt_drive_conductance_nm_s_per_rad;
        let dom = ev.dom_mid_dtau_ext * (d_inputs[0] + d_inputs[1])
            + ev.dom_mid_domega_cmd * d_inputs[2]
            + ev.dom_mid_denable * d_inputs[4];
        let den_eff = if inputs[4] >= 0.0 { d_inputs[4] } else { 0.0 };

        d_outputs[0] = dom;
        d_outputs[1] = dom;
        d_outputs[2] =
            den_eff * c_b * (ev.omega_cmd - ev.omega_mid) + ev.enable * c_b * (d_inputs[2] - dom);
        d_outputs[3] = ev.dq_dom_mid * dom
            + ev.dq_domega_cmd * d_inputs[2]
            + ev.dq_denable * d_inputs[4];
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
        let ev = self.evaluate(old, dt_s, inputs)?;
        let c_b = self.card.belt_drive_conductance_nm_s_per_rad;
        let b_om = bar_outputs[0] + bar_outputs[1];
        let b_belt = bar_outputs[2];
        let b_q = bar_outputs[3];
        let bar_om_mid = b_om - b_belt * ev.enable * c_b + b_q * ev.dq_dom_mid;
        let den_scale = if inputs[4] >= 0.0 { 1.0 } else { 0.0 };

        bar_inputs[0] = bar_om_mid * ev.dom_mid_dtau_ext;
        bar_inputs[1] = bar_om_mid * ev.dom_mid_dtau_ext;
        bar_inputs[2] =
            bar_om_mid * ev.dom_mid_domega_cmd + b_belt * ev.enable * c_b + b_q * ev.dq_domega_cmd;
        bar_inputs[3] = 0.0;
        bar_inputs[4] = bar_om_mid * ev.dom_mid_denable
            + b_belt * den_scale * c_b * (ev.omega_cmd - ev.omega_mid)
            + b_q * ev.dq_denable;
        Ok(())
    }
}

// ============================================================================
// 1. NeedleThreadComponent (curved needle piercing cloth + lockstitch take-up)
// ============================================================================

/// Accepted state of [`NeedleThreadComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct NeedleThreadState {
    /// Continuous main-shaft crank angle [rad].
    pub theta_rad: f64,
    /// Last accepted shuttle normalized position `x_s / (0.5 * stroke)` for crossing detection.
    pub prev_shuttle_pos_m: f64,
    /// Whether the physical shuttle passed through the needle's open loop during this turn.
    pub loop_caught_this_turn: bool,
    /// Highest revolution index completed.
    pub max_turn_reached: i64,
    /// Total physically interlocked lockstitches formed (shuttle passed through open needle loop).
    pub lockstitch_count: u64,
    /// Peak thread take-up torque observed during stitch setting [N·m].
    pub peak_takeup_torque_nm: f64,
}

impl NeedleThreadState {
    /// Initial needle/thread state at `theta = 0` aligned with initial shuttle equilibrium position.
    #[must_use]
    pub fn initial(card: &HoweMachineCard) -> Self {
        Self {
            theta_rad: 0.0,
            prev_shuttle_pos_m: ShuttleTroughState::cam_target_x_m(card, 0.0),
            loop_caught_this_turn: false,
            max_turn_reached: 0,
            lockstitch_count: 0,
            peak_takeup_torque_nm: 0.0,
        }
    }
}

/// Curved needle cloth-piercing drag and dynamic Claim 1 lockstitch thread take-up load.
#[derive(Debug, Clone)]
pub struct NeedleThreadComponent {
    card: HoweMachineCard,
    ports: [PortSpec; 3],
}

impl NeedleThreadComponent {
    /// Build a needle & lockstitch-thread component from the declared card.
    #[must_use]
    pub fn new(card: HoweMachineCard) -> Self {
        let ports = [
            PortSpec::power(
                sid("shaft"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::FlowIn,
                nz(1),
            )
            .expect("needle shaft port"),
            PortSpec::heat(sid("heat"), PortRole::EffortIn).expect("needle heat port"),
            PortSpec::signal_in(sid("shuttle_pos"), nz(1)),
        ];
        Self { card, ports }
    }

    fn eval_torque_heat_and_derivs(
        &self,
        old: &NeedleThreadState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<(f64, f64, f64, f64, f64, f64, f64), HoweComponentError> {
        let f_shaft = inputs[0]; // -omega_mid via bond
        let t_sink = inputs[1];
        if !(t_sink > 0.0) {
            return Err(HoweComponentError::InvalidTemperature(t_sink));
        }
        let omega_mid = -f_shaft;
        let dom_df = -1.0;
        let dtheta = omega_mid * dt_s;
        let theta1 = old.theta_rad + dtheta;
        let th_mid = 0.5 * (old.theta_rad + theta1);
        let dth_mid_df = -0.5 * dt_s;
        let phi = th_mid.rem_euclid(TAU);

        // Smooth cloth-piercing engagement bell centered around bottom dead center:
        // w_cloth = max(0, -cos(phi))^2 (C^1 smooth, vanishes with zero slope at 0.5π and 1.5π).
        let neg_cos = -phi.cos();
        let (cloth_w, dcloth_w_dphi) = if neg_cos > 0.0 {
            (neg_cos * neg_cos, 2.0 * neg_cos * phi.sin())
        } else {
            (0.0, 0.0)
        };
        let u_s = 0.5 * dtheta;
        let du_s_df = -0.5 * dt_s;
        let s_th = th_mid.sin();
        let c_th = th_mid.cos();
        let sc = sinc(u_s);
        let dsc = dsinc_dx(u_s);
        let half_s = 0.5 * self.card.needle_stroke_m;
        let dx_dth = half_s * s_th * sc;
        let d_dx_dth_df = half_s * (c_th * dth_mid_df * sc + s_th * dsc * du_s_df);

        let k_c = self.card.cloth_needle_drag_n_s_per_m;
        let c_cloth_rot = k_c * cloth_w * dx_dth * dx_dth;
        let dc_cloth_df = k_c
            * (dcloth_w_dphi * dth_mid_df * dx_dth * dx_dth
                + 2.0 * cloth_w * dx_dth * d_dx_dth_df);

        // Lockstitch take-up drag during retraction/set window [1.55π, 1.95π] ONLY when
        // thread is loaded AND Claim 1 shuttle physically caught the loop in this revolution!
        let (takeup_w, dtakeup_w_dphi) = if self.card.thread_loaded && old.loop_caught_this_turn {
            if phi > 1.55 * PI && phi < 1.95 * PI {
                let u = (phi - 1.55 * PI) / (0.40 * PI);
                let s = (PI * u).sin();
                let c = (PI * u).cos();
                (s * s, (2.0 * s * c) / 0.40)
            } else {
                (0.0, 0.0)
            }
        } else {
            (0.0, 0.0)
        };
        let c_takeup = self.card.thread_takeup_drag_nm_s_per_rad * takeup_w;
        let dc_takeup_df = self.card.thread_takeup_drag_nm_s_per_rad * dtakeup_w_dphi * dth_mid_df;

        let c_tot = c_cloth_rot + c_takeup;
        let dc_tot_df = dc_cloth_df + dc_takeup_df;

        // Opposing resistive torque on shaft: tau_on_shaft = -c_tot * omega_mid
        let tau_on_shaft = -c_tot * omega_mid;
        let dtau_df = -(dc_tot_df * omega_mid + c_tot * dom_df);
        let p_diss = c_tot * omega_mid * omega_mid;
        let dq_heat_df = -(dc_tot_df * omega_mid * omega_mid + 2.0 * c_tot * omega_mid * dom_df);
        let takeup_torque = (c_takeup * omega_mid).abs();
        Ok((
            theta1,
            tau_on_shaft,
            -p_diss,
            p_diss * dt_s,
            takeup_torque,
            dtau_df,
            dq_heat_df,
        ))
    }
}

impl Component for NeedleThreadComponent {
    type State = NeedleThreadState;
    type Error = HoweComponentError;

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
        let (theta1, tau_out, q_heat, dissipated_j, takeup_torque, _, _) =
            self.eval_torque_heat_and_derivs(old, dt_s, inputs)?;
        let t_sink = inputs[1];
        let shuttle_x = inputs[2];

        let phi1 = theta1.rem_euclid(TAU);
        let new_turn = (theta1 / TAU).floor() as i64;
        // Loop is physically open while needle begins retracting near BDC: phi in [1.05π, 1.55π].
        // A real Claim 1 interlock occurs ONLY when shuttle K actually crosses the needle line x = 0
        // during the open-loop phase AND Claim 1's aligned track is installed!
        let loop_open = (1.05 * PI..=1.55 * PI).contains(&phi1);
        let crossed_needle_line = (old.prev_shuttle_pos_m < 0.0 && shuttle_x >= 0.0)
            || (old.prev_shuttle_pos_m > 0.0 && shuttle_x <= 0.0);
        let caught_now =
            self.card.has_claim_1_interlock && self.card.thread_loaded && loop_open && crossed_needle_line;

        new.theta_rad = theta1;
        new.prev_shuttle_pos_m = shuttle_x;
        new.peak_takeup_torque_nm = old.peak_takeup_torque_nm.max(takeup_torque);

        if new_turn > old.max_turn_reached {
            let formed = if old.loop_caught_this_turn || caught_now { 1 } else { 0 };
            new.lockstitch_count = old.lockstitch_count + formed;
            new.loop_caught_this_turn = false;
            new.max_turn_reached = new_turn;
        } else {
            new.lockstitch_count = old.lockstitch_count;
            new.loop_caught_this_turn = old.loop_caught_this_turn || caught_now;
            new.max_turn_reached = old.max_turn_reached;
        }

        outputs[0] = tau_out;
        outputs[1] = q_heat;

        let scale_j = 1.0 + dissipated_j + (tau_out * inputs[0] * dt_s).abs();
        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: dissipated_j / t_sink,
            energy_tolerance_j: 256.0 * f64::EPSILON * scale_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for NeedleThreadComponent {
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
        let (_, _, _, _, _, dtau_df, dq_df) =
            self.eval_torque_heat_and_derivs(old, dt_s, inputs)?;
        d_outputs[0] = dtau_df * d_inputs[0];
        d_outputs[1] = dq_df * d_inputs[0];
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
        let (_, _, _, _, _, dtau_df, dq_df) =
            self.eval_torque_heat_and_derivs(old, dt_s, inputs)?;
        bar_inputs[0] = bar_outputs[0] * dtau_df + bar_outputs[1] * dq_df;
        bar_inputs[1] = 0.0;
        bar_inputs[2] = 0.0;
        Ok(())
    }
}

// ============================================================================
// 2. ShuttleTroughComponent (shuttle K mass in prismatic trough I + picker cam)
// ============================================================================

/// Accepted state of [`ShuttleTroughComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct ShuttleTroughState {
    /// Tracked main-shaft cam angle [rad].
    pub theta_rad: f64,
    /// Shuttle K displacement along prismatic trough I (`0` = needle line) [m].
    pub x_m: f64,
    /// Shuttle K velocity along prismatic trough I [m/s].
    pub v_m_s: f64,
    /// Peak shuttle speed observed [m/s].
    pub peak_speed_m_s: f64,
}

impl ShuttleTroughState {
    /// Initial shuttle resting at cam equilibrium `x_cam(0) = -0.5 * stroke`.
    #[must_use]
    pub fn initial(card: &HoweMachineCard) -> Self {
        let x0 = Self::cam_target_x_m(card, 0.0);
        Self {
            theta_rad: 0.0,
            x_m: x0,
            v_m_s: 0.0,
            peak_speed_m_s: 0.0,
        }
    }

    /// Picker-stave cam target displacement along trough I [m].
    ///
    /// Phased so the shuttle crosses the needle line (`x = 0`) moving left->right at
    /// `phi = 1.25π` (right inside the US 4,750 open-loop window `[1.05π, 1.55π]`).
    #[must_use]
    pub fn cam_target_x_m(card: &HoweMachineCard, theta_rad: f64) -> f64 {
        0.5 * card.shuttle_stroke_m * (theta_rad - 1.25 * PI).sin()
    }

    /// Shuttle kinetic + compliant leather picker elastic energy [J].
    #[must_use]
    pub fn stored_energy_j(&self, card: &HoweMachineCard) -> f64 {
        let ke = 0.5 * card.shuttle_mass_kg * self.v_m_s * self.v_m_s;
        let delta = Self::cam_target_x_m(card, self.theta_rad) - self.x_m;
        let u_pick = 0.5 * card.picker_stiffness_n_per_m * delta * delta;
        ke + u_pick
    }
}

/// Wrought-iron shuttle K driven by compliant leather picker-staves along prismatic trough I.
#[derive(Debug, Clone)]
pub struct ShuttleTroughComponent {
    card: HoweMachineCard,
    trough_axis: [f64; 3],
    ports: [PortSpec; 3],
}

struct ShuttleEval {
    theta1: f64,
    x1: f64,
    v1: f64,
    tau_on_shaft: f64,
    q_heat: f64,
    stored_change_j: f64,
    dissipated_j: f64,
    dtau_df: f64,
    dq_df: f64,
    dx1_df: f64,
    scale_j: f64,
}

impl ShuttleTroughComponent {
    /// Build a shuttle-trough component, validating trough I's prismatic joint via `fs-mbd`.
    #[must_use]
    pub fn new(card: HoweMachineCard) -> Self {
        let trough_joint =
            JointModel::prismatic(Vec3::new(1.0, 0.0, 0.0), None).expect("prismatic trough joint");
        debug_assert_eq!(trough_joint.kind(), JointKind::Prismatic);
        let ax = trough_joint.motion_subspace().linear;
        let ports = [
            PortSpec::power(
                sid("shaft"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::FlowIn,
                nz(1),
            )
            .expect("shuttle shaft port"),
            PortSpec::heat(sid("heat"), PortRole::EffortIn).expect("shuttle heat port"),
            PortSpec::signal_out(sid("shuttle_pos"), nz(1)),
        ];
        Self {
            card,
            trough_axis: [ax.x, ax.y, ax.z],
            ports,
        }
    }

    /// Prismatic trough axis validated through `fs_mbd::articulated::JointModel::prismatic`.
    #[must_use]
    pub const fn trough_axis(&self) -> [f64; 3] {
        self.trough_axis
    }

    fn evaluate(
        &self,
        old: &ShuttleTroughState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<ShuttleEval, HoweComponentError> {
        let f_shaft = inputs[0]; // -omega_mid via bond
        let t_sink = inputs[1];
        if !(t_sink > 0.0) {
            return Err(HoweComponentError::InvalidTemperature(t_sink));
        }

        let omega_mid = -f_shaft;
        let dtheta = omega_mid * dt_s;
        let theta0 = old.theta_rad;
        let theta1 = theta0 + dtheta;
        let th_mid = 0.5 * (theta0 + theta1);

        // Exact cancellation-free secant dx_cam / dtheta:
        // sin(a1) - sin(a0) = 2 * cos(a_mid) * sin(dtheta/2) = cos(a_mid) * sinc(0.5*dtheta) * dtheta
        let amp = 0.5 * self.card.shuttle_stroke_m;
        let dx_cam_dtheta = amp * (th_mid - 1.25 * PI).cos() * sinc(0.5 * dtheta);
        let x_cam0 = ShuttleTroughState::cam_target_x_m(&self.card, theta0);
        let x_cam1 = ShuttleTroughState::cam_target_x_m(&self.card, theta1);
        let v_cam_sec = dx_cam_dtheta * omega_mid;

        let m_s = self.card.shuttle_mass_kg;
        let k_p = self.card.picker_stiffness_n_per_m;
        let c_p = self.card.picker_damping_n_s_per_m;
        let c_tr = self.card.trough_viscous_n_s_per_m;
        let f_coul = self.card.trough_friction_mu * m_s * self.card.gravity_m_s2;
        let inv_vr = 1.0 / TROUGH_COULOMB_V_REG_M_S;
        let m_over_dt = m_s / dt_s;
        let x0 = old.x_m;
        let v0 = old.v_m_s;
        let delta0 = x_cam0 - x0;

        // Implicit midpoint residual for shuttle velocity v1:
        // R(v1) = m_s*(v1 - v0)/dt - (k_p*0.5*(delta0 + delta1) + c_p*(v_cam_sec - v_mid))
        //         + c_tr*v_mid + f_coul*tanh(v_mid / v_reg) = 0
        // Strictly increasing everywhere (dR/dv1 >= m_s/dt > 0).
        let eval_r = |v1: f64| -> (f64, f64) {
            let vm = 0.5 * (v0 + v1);
            let x1 = x0 + vm * dt_s;
            let delta1 = x_cam1 - x1;
            let d_mid = 0.5 * (delta0 + delta1);
            let u = vm * inv_vr;
            let th = u.tanh();
            let ch = u.cosh();
            let sech2 = if ch.is_finite() { 1.0 / (ch * ch) } else { 0.0 };
            let f_pick = k_p * d_mid + c_p * (v_cam_sec - vm);
            let r = m_over_dt * (v1 - v0) - f_pick + c_tr * vm + f_coul * th;
            let dr = m_over_dt
                + 0.25 * k_p * dt_s
                + 0.5 * (c_p + c_tr + f_coul * inv_vr * sech2);
            (r, dr)
        };

        let (r0, dr0) = eval_r(v0);
        let span = r0.abs() / m_over_dt + 1.0e-3;
        let mut lo = v0 - span;
        let mut hi = v0 + span;
        let mut v1 = (v0 - r0 / dr0).clamp(lo, hi);
        let tol = 16.0
            * f64::EPSILON
            * (r0.abs() + m_over_dt * (v0.abs() + v_cam_sec.abs() + 1.0) + f_coul);
        let mut converged = false;
        for _ in 0..48 {
            let (r, dr) = eval_r(v1);
            if r.abs() <= tol || (hi - lo) <= 4.0 * f64::EPSILON * (1.0 + v1.abs()) {
                converged = true;
                break;
            }
            if r > 0.0 {
                hi = v1;
            } else {
                lo = v1;
            }
            let cand = v1 - r / dr;
            if cand > lo && cand < hi {
                v1 = cand;
            } else {
                v1 = 0.5 * (lo + hi);
            }
        }
        if !converged || !v1.is_finite() {
            return Err(HoweComponentError::InnerSolveFailed("shuttle midpoint solve"));
        }

        let v_mid = 0.5 * (v0 + v1);
        let x1 = x0 + v_mid * dt_s;
        let delta1 = x_cam1 - x1;
        let d_mid = 0.5 * (delta0 + delta1);
        let v_rel = v_cam_sec - v_mid;
        let f_pick = k_p * d_mid + c_p * v_rel;

        // Reaction torque applied TO main shaft: opposes cam velocity when pushing shuttle
        // Bond power entering ShuttleTrough = tau_on_shaft * (-omega_mid) = +f_pick * v_cam_sec!
        let tau_on_shaft = -f_pick * dx_cam_dtheta;

        // Exact nonnegative dissipation: picker hysteresis + trough Coulomb/viscous friction
        let u_tr = v_mid * inv_vr;
        let th_tr = u_tr.tanh();
        let ch_tr = u_tr.cosh();
        let sech2_tr = if ch_tr.is_finite() {
            1.0 / (ch_tr * ch_tr)
        } else {
            0.0
        };
        let p_pick_damp = c_p * v_rel * v_rel;
        let p_trough = (c_tr * v_mid + f_coul * th_tr) * v_mid;
        let p_diss = (p_pick_damp + p_trough).max(0.0);
        let dissipated_j = p_diss * dt_s;
        let q_heat = -p_diss;

        // Exact implicit-function derivatives w.r.t. f_shaft = -omega_mid (zero finite differences)
        let u_s = 0.5 * dtheta;
        let du_s_df = -0.5 * dt_s;
        let dth_mid_df = -0.5 * dt_s;
        let dx_cam1_df = -dt_s * amp * (theta1 - 1.25 * PI).cos();
        let d_dx_cam_dtheta_df = amp
            * (-(th_mid - 1.25 * PI).sin() * dth_mid_df * sinc(u_s)
                + (th_mid - 1.25 * PI).cos() * dsinc_dx(u_s) * du_s_df);
        let dv_cam_sec_df = d_dx_cam_dtheta_df * omega_mid - dx_cam_dtheta;

        let dr_dv1 = m_over_dt + 0.25 * k_p * dt_s + 0.5 * (c_p + c_tr + f_coul * inv_vr * sech2_tr);
        let dr_df = -0.5 * k_p * dx_cam1_df - c_p * dv_cam_sec_df;
        let dv1_df = -dr_df / dr_dv1;
        let dv_mid_df = 0.5 * dv1_df;
        let dx1_df = dt_s * dv_mid_df;
        let d_dmid_df = 0.5 * (dx_cam1_df - dx1_df);
        let dv_rel_df = dv_cam_sec_df - dv_mid_df;
        let df_pick_df = k_p * d_dmid_df + c_p * dv_rel_df;
        let dtau_df = -(df_pick_df * dx_cam_dtheta + f_pick * d_dx_cam_dtheta_df);
        let dp_pick_df = 2.0 * c_p * v_rel * dv_rel_df;
        let dp_trough_df =
            (2.0 * c_tr * v_mid + f_coul * (th_tr + u_tr * sech2_tr)) * dv_mid_df;
        let dq_df = -(dp_pick_df + dp_trough_df);

        let e0 = old.stored_energy_j(&self.card);
        let e1 = 0.5 * m_s * v1 * v1 + 0.5 * k_p * delta1 * delta1;
        let stored_change_j = e1 - e0;

        let scale_j = e0.abs().max(e1.abs()).max(1.0)
            + (tau_on_shaft * omega_mid * dt_s).abs()
            + dissipated_j;

        Ok(ShuttleEval {
            theta1,
            x1,
            v1,
            tau_on_shaft,
            q_heat,
            stored_change_j,
            dissipated_j,
            dtau_df,
            dq_df,
            dx1_df,
            scale_j,
        })
    }
}

impl Component for ShuttleTroughComponent {
    type State = ShuttleTroughState;
    type Error = HoweComponentError;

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
        let t_sink = inputs[1];

        new.theta_rad = ev.theta1;
        new.x_m = ev.x1;
        new.v_m_s = ev.v1;
        new.peak_speed_m_s = old.peak_speed_m_s.max(ev.v1.abs());

        outputs[0] = ev.tau_on_shaft;
        outputs[1] = ev.q_heat;
        outputs[2] = ev.x1;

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

impl PortTangent for ShuttleTroughComponent {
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
        let ev = self.evaluate(old, dt_s, inputs)?;
        d_outputs[0] = ev.dtau_df * d_inputs[0];
        d_outputs[1] = ev.dq_df * d_inputs[0];
        d_outputs[2] = ev.dx1_df * d_inputs[0];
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
        let ev = self.evaluate(old, dt_s, inputs)?;
        bar_inputs[0] = bar_outputs[0] * ev.dtau_df
            + bar_outputs[1] * ev.dq_df
            + bar_outputs[2] * ev.dx1_df;
        bar_inputs[1] = 0.0;
        Ok(())
    }
}

// ============================================================================
// Sealed HoweSewingSystem wrapper over fs_system::System
// ============================================================================

/// Complete physical snapshot of the convergence-architecture Howe lockstitch machine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoweDynamicSnapshot {
    /// Simulation time [s].
    pub time_s: f64,
    /// Accepted `fs_system::System` steps.
    pub steps: u64,
    /// Continuous main-shaft crank angle [rad].
    pub crank_angle_rad: f64,
    /// Main-shaft angular velocity [rad/s].
    pub shaft_omega_rad_s: f64,
    /// Effective sewing cadence [stitches/min].
    pub stitches_per_minute: f64,
    /// Shuttle K physical displacement along trough I [m].
    pub shuttle_x_m: f64,
    /// Shuttle K velocity along trough I [m/s].
    pub shuttle_v_m_s: f64,
    /// Peak shuttle speed observed [m/s].
    pub peak_shuttle_speed_m_s: f64,
    /// Total physically interlocked lockstitches formed.
    pub lockstitch_count: u64,
    /// Peak lockstitch thread take-up torque observed [N·m].
    pub peak_takeup_torque_nm: f64,
    /// Cumulative treadle/handwheel mechanical drive work [J].
    pub drive_work_j: f64,
    /// First-Law cumulative energy residual reported by `fs_system::Ledger` [J].
    pub ledger_energy_residual_j: f64,
    /// Second-Law cumulative entropy generated reported by `fs_system::Ledger` [J/K].
    pub ledger_entropy_generated_j_per_k: f64,
    /// Heat dissipated in main-shaft belt slip and bearings [J].
    pub shaft_heat_j: f64,
    /// Heat dissipated in needle cloth piercing and thread stitch-set [J].
    pub needle_cloth_heat_j: f64,
    /// Heat dissipated in shuttle trough friction and picker bumpers [J].
    pub shuttle_trough_heat_j: f64,
}

/// Sealed three-component Elias Howe US 4,750 sewing machine stepped by [`fs_system::System`].
pub struct HoweSewingSystem {
    card: HoweMachineCard,
    system: System,
    drive_enabled: Rc<RefCell<bool>>,
    n_shaft: NodeId,
    n_needle: NodeId,
    n_shuttle: NodeId,
    pool: ArenaPool,
    gate: CancelGate,
    step_seq: u64,
}

impl HoweSewingSystem {
    /// Construct and seal a new Howe lockstitch sewing machine on `fs_system::System`.
    ///
    /// # Errors
    /// Returns [`HoweComponentError::InvalidCard`] if `card` fails validation.
    pub fn new(card: HoweMachineCard) -> Result<Self, HoweComponentError> {
        card.validate()?;
        let drive_enabled = Rc::new(RefCell::new(true));

        let mut b = SystemBuilder::new();
        let n_shaft = b
            .add_with_tangent(
                "main_shaft",
                MainShaftFlywheelComponent::new(card),
                MainShaftState::initial(&card),
            )
            .expect("add main_shaft");
        let n_needle = b
            .add_with_tangent(
                "needle_thread",
                NeedleThreadComponent::new(card),
                NeedleThreadState::initial(&card),
            )
            .expect("add needle_thread");
        let n_shuttle = b
            .add_with_tangent(
                "shuttle_trough",
                ShuttleTroughComponent::new(card),
                ShuttleTroughState::initial(&card),
            )
            .expect("add shuttle_trough");

        let p_sh_ndl = b.port(n_shaft, "needle").expect("shaft.needle");
        let p_sh_sht = b.port(n_shaft, "shuttle").expect("shaft.shuttle");
        let p_sh_trd = b.port(n_shaft, "treadle").expect("shaft.treadle");
        let p_sh_heat = b.port(n_shaft, "heat").expect("shaft.heat");
        let p_sh_en = b.port(n_shaft, "drive_enable").expect("shaft.drive_enable");

        let p_ndl_sh = b.port(n_needle, "shaft").expect("needle.shaft");
        let p_ndl_heat = b.port(n_needle, "heat").expect("needle.heat");
        let p_ndl_spos = b.port(n_needle, "shuttle_pos").expect("needle.shuttle_pos");

        let p_sht_sh = b.port(n_shuttle, "shaft").expect("shuttle.shaft");
        let p_sht_heat = b.port(n_shuttle, "heat").expect("shuttle.heat");
        let p_sht_pos = b.port(n_shuttle, "shuttle_pos").expect("shuttle.shuttle_pos");

        // Energy-conserving rotational power bonds
        b.bond(p_sh_ndl, p_ndl_sh).expect("bond shaft<->needle");
        b.bond(p_sh_sht, p_sht_sh).expect("bond shaft<->shuttle");

        // Causal physical position signal: shuttle K position -> needle loop interlock sensor
        b.signal(p_sht_pos, p_ndl_spos)
            .expect("signal shuttle_pos->needle");

        let t_amb = card.ambient_temp_k;
        b.heat_route(
            p_sh_heat,
            &[],
            Some(heat_sink("shaft_ambient", t_amb).expect("shaft_ambient sink")),
            RouteTemperature::Fixed(t_amb),
        )
        .expect("route shaft_ambient");
        b.heat_route(
            p_ndl_heat,
            &[],
            Some(heat_sink("needle_cloth_ambient", t_amb).expect("needle_cloth_ambient sink")),
            RouteTemperature::Fixed(t_amb),
        )
        .expect("route needle_cloth_ambient");
        b.heat_route(
            p_sht_heat,
            &[],
            Some(heat_sink("shuttle_trough_ambient", t_amb).expect("shuttle_trough_ambient sink")),
            RouteTemperature::Fixed(t_amb),
        )
        .expect("route shuttle_trough_ambient");

        let omega_cmd = card.target_shaft_omega_rad_s;
        b.boundary(p_sh_trd, Box::new(move |_t0, _dt, out| out[0] = omega_cmd))
            .expect("boundary shaft.treadle");
        {
            let en = Rc::clone(&drive_enabled);
            b.boundary(
                p_sh_en,
                Box::new(move |_t0, _dt, out| out[0] = if *en.borrow() { 1.0 } else { 0.0 }),
            )
            .expect("boundary shaft.drive_enable");
        }

        let mut system = b.seal().expect("seal HoweSewingSystem");
        let mut cfg = SolveConfig::default();
        cfg.max_iterations = 32;
        cfg.absolute_tolerance = 1.0e-12;
        system.set_config(cfg);

        Ok(Self {
            card,
            system,
            drive_enabled,
            n_shaft,
            n_needle,
            n_shuttle,
            pool: ArenaPool::new(ArenaConfig::default()),
            gate: CancelGate::new_clock_free(),
            step_seq: 0,
        })
    }

    /// Enable or disable treadle/handwheel belt drive (`false` = unpowered coast-down).
    pub fn set_drive_enabled(&mut self, enabled: bool) {
        *self.drive_enabled.borrow_mut() = enabled;
    }

    /// Declared machine card.
    #[must_use]
    pub const fn card(&self) -> &HoweMachineCard {
        &self.card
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
            seed: 0x4750_1846,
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
    pub fn snapshot(&self) -> HoweDynamicSnapshot {
        let sh = self
            .system
            .state::<MainShaftState>(self.n_shaft)
            .expect("shaft state");
        let ndl = self
            .system
            .state::<NeedleThreadState>(self.n_needle)
            .expect("needle state");
        let sht = self
            .system
            .state::<ShuttleTroughState>(self.n_shuttle)
            .expect("shuttle state");
        let ledger = self.system.ledger();
        HoweDynamicSnapshot {
            time_s: self.system.time_s(),
            steps: ledger.steps,
            crank_angle_rad: sh.theta_rad,
            shaft_omega_rad_s: sh.omega_rad_s,
            stitches_per_minute: sh.omega_rad_s * 60.0 / TAU,
            shuttle_x_m: sht.x_m,
            shuttle_v_m_s: sht.v_m_s,
            peak_shuttle_speed_m_s: sht.peak_speed_m_s,
            lockstitch_count: ndl.lockstitch_count,
            peak_takeup_torque_nm: ndl.peak_takeup_torque_nm,
            drive_work_j: sh.cumulative_drive_work_j,
            ledger_energy_residual_j: ledger.energy_residual_j(),
            ledger_entropy_generated_j_per_k: ledger.entropy_generated_j_per_k(),
            shaft_heat_j: self.sink_heat_j("shaft_ambient"),
            needle_cloth_heat_j: self.sink_heat_j("needle_cloth_ambient"),
            shuttle_trough_heat_j: self.sink_heat_j("shuttle_trough_ambient"),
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
            seed: 1846,
            kernel_id: 5,
            tile: 0,
            iteration: 0,
        };
        pool.scope(|arena| {
            let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            f(&cx);
        });
    }

    #[test]
    fn all_three_howe_components_pass_fs_ports_conformance_and_tangents() {
        let card = HoweMachineCard::nominal_1846_lockstitch();
        with_cx(|cx| {
            let shaft = MainShaftFlywheelComponent::new(card);
            let sh_s0 = MainShaftState {
                theta_rad: 1.0,
                omega_rad_s: 14.0,
                cumulative_drive_work_j: 0.0,
            };
            let sh_stale = MainShaftState::initial(&card);
            let sh_in = [-0.2, -0.15, 18.0, AMBIENT_TEMP_K, 0.8];
            let sh_case = Case {
                state: &sh_s0,
                stale: &sh_stale,
                dt_s: DEFAULT_SUBSTEP_S,
                inputs: &sh_in,
            };
            check_component(&shaft, &sh_case, cx).expect("MainShaftFlywheelComponent conformance");
            check_port_tangent(&shaft, &sh_case, 1.0e-5, 1.0e-7, cx)
                .expect("MainShaftFlywheelComponent PortTangent");

            let needle = NeedleThreadComponent::new(card);
            let ndl_s0 = NeedleThreadState {
                theta_rad: 1.75 * PI,
                prev_shuttle_pos_m: -0.01,
                loop_caught_this_turn: true,
                max_turn_reached: 0,
                lockstitch_count: 0,
                peak_takeup_torque_nm: 0.0,
            };
            let ndl_stale = NeedleThreadState::initial(&card);
            let ndl_in = [-16.0, AMBIENT_TEMP_K, 0.01];
            let ndl_case = Case {
                state: &ndl_s0,
                stale: &ndl_stale,
                dt_s: DEFAULT_SUBSTEP_S,
                inputs: &ndl_in,
            };
            check_component(&needle, &ndl_case, cx).expect("NeedleThreadComponent conformance");
            check_port_tangent(&needle, &ndl_case, 1.0e-5, 1.0e-7, cx)
                .expect("NeedleThreadComponent PortTangent");

            let shuttle = ShuttleTroughComponent::new(card);
            assert_eq!(shuttle.trough_axis(), [1.0, 0.0, 0.0]);
            let sht_s0 = ShuttleTroughState {
                theta_rad: 1.2 * PI,
                x_m: -0.005,
                v_m_s: 0.65,
                peak_speed_m_s: 0.65,
            };
            let sht_stale = ShuttleTroughState::initial(&card);
            let sht_in = [-16.0, AMBIENT_TEMP_K];
            let sht_case = Case {
                state: &sht_s0,
                stale: &sht_stale,
                dt_s: DEFAULT_SUBSTEP_S,
                inputs: &sht_in,
            };
            check_component(&shuttle, &sht_case, cx).expect("ShuttleTroughComponent conformance");
            check_port_tangent(&shuttle, &sht_case, 1.0e-5, 1.0e-7, cx)
                .expect("ShuttleTroughComponent PortTangent");
        });
    }

    #[test]
    fn dynamic_shuttle_forms_lockstitches_while_removed_claim_1_and_coast_down_close_ledger() {
        let card = HoweMachineCard::nominal_1846_lockstitch();
        let mut nominal = HoweSewingSystem::new(card).expect("nominal Howe");
        assert_eq!(nominal.plan_shape(), (1, 1));

        let mut no_claim1_card = card;
        no_claim1_card.has_claim_1_interlock = false;
        let mut no_claim1 = HoweSewingSystem::new(no_claim1_card).expect("no-claim-1 Howe");

        nominal.advance(2.0, DEFAULT_SUBSTEP_S).expect("sew 2s nominal");
        no_claim1.advance(2.0, DEFAULT_SUBSTEP_S).expect("sew 2s no-claim-1");

        let s_nom = nominal.snapshot();
        let s_nc1 = no_claim1.snapshot();

        assert!(
            s_nom.lockstitch_count >= 4,
            "dynamic shuttle passing through open needle loop must form real lockstitches: {}",
            s_nom.lockstitch_count
        );
        assert!(
            s_nom.peak_takeup_torque_nm > 0.3,
            "interlocked thread take-up must load main shaft: {:.3} N·m",
            s_nom.peak_takeup_torque_nm
        );
        assert_eq!(
            s_nc1.lockstitch_count, 0,
            "removing Claim 1 track alignment must yield zero lockstitches"
        );
        assert_eq!(
            s_nc1.peak_takeup_torque_nm, 0.0,
            "uninterlocked thread must exert zero stitch-set take-up torque"
        );
        assert!(s_nom.shuttle_trough_heat_j > 0.1);
        assert!(s_nom.needle_cloth_heat_j > s_nc1.needle_cloth_heat_j + 0.1);
        assert!(
            s_nom.ledger_energy_residual_j.abs() < 1.0e-8,
            "nominal sewing First-Law residual: {} J",
            s_nom.ledger_energy_residual_j
        );
        assert!(s_nc1.ledger_energy_residual_j.abs() < 1.0e-8);

        // Cut treadle drive and verify handwheel + shuttle coast down cleanly, converting
        // stored rotational + shuttle kinetic & picker energy into sink heat with exact closure.
        let total_stored_j = |s: &HoweSewingSystem| {
            let sh = s
                .system
                .state::<MainShaftState>(s.n_shaft)
                .expect("shaft state")
                .stored_energy_j(&card);
            let sht = s
                .system
                .state::<ShuttleTroughState>(s.n_shuttle)
                .expect("shuttle state")
                .stored_energy_j(&card);
            sh + sht
        };
        let e_before_coast = total_stored_j(&nominal);
        let q_before_coast =
            s_nom.shaft_heat_j + s_nom.needle_cloth_heat_j + s_nom.shuttle_trough_heat_j;
        nominal.set_drive_enabled(false);
        nominal.advance(6.0, DEFAULT_SUBSTEP_S).expect("coast down");
        let s_coast = nominal.snapshot();
        let e_after_coast = total_stored_j(&nominal);
        let q_after_coast =
            s_coast.shaft_heat_j + s_coast.needle_cloth_heat_j + s_coast.shuttle_trough_heat_j;
        assert!(
            s_coast.shaft_omega_rad_s < 1.0,
            "unpowered sewing machine must coast down under friction: {:.3} rad/s",
            s_coast.shaft_omega_rad_s
        );
        assert!(
            ((e_before_coast - e_after_coast) - (q_after_coast - q_before_coast)).abs() < 1.0e-7,
            "coasting stored-energy loss ({:.6} J) must equal friction heat gain ({:.6} J)",
            e_before_coast - e_after_coast,
            q_after_coast - q_before_coast
        );
        assert!(
            s_coast.ledger_energy_residual_j.abs() < 1.0e-8,
            "coast-down First-Law residual: {} J",
            s_coast.ledger_energy_residual_j
        );
        assert!(s_coast.ledger_entropy_generated_j_per_k > 1.0e-3);
    }

    #[test]
    fn jammed_shuttle_trough_misses_open_loop_window_and_forms_zero_lockstitches() {
        // Dynamic emergence counterfactual: Claim 1 alignment is ENABLED, but severe trough
        // binding (high viscous/Coulomb drag) stalls shuttle K before it can cross x = 0 inside
        // the open-loop window -> zero lockstitches form, proving stitches emerge from real
        // shuttle kinematics rather than main-shaft angle.
        let mut jammed_card = HoweMachineCard::nominal_1846_lockstitch();
        jammed_card.has_claim_1_interlock = true;
        jammed_card.trough_friction_mu = 250.0; // rusted/seized trough (~208 N binding force)
        jammed_card.picker_stiffness_n_per_m = 250.0; // compliant picker cannot break shuttle free

        let mut jammed = HoweSewingSystem::new(jammed_card).expect("jammed Howe");
        jammed.advance(1.5, DEFAULT_SUBSTEP_S).expect("sew with jammed shuttle");
        let snap = jammed.snapshot();

        assert!(
            snap.crank_angle_rad > 3.0 * TAU,
            "main shaft must complete multiple turns while shuttle is bound: theta={:.2}",
            snap.crank_angle_rad
        );
        assert_eq!(
            snap.lockstitch_count, 0,
            "bound shuttle that never crosses needle line must form zero lockstitches even with Claim 1 installed"
        );
        assert_eq!(snap.peak_takeup_torque_nm, 0.0);
        assert!(
            snap.ledger_energy_residual_j.abs() < 1.0e-8,
            "jammed shuttle First-Law residual: {} J",
            snap.ledger_energy_residual_j
        );
    }
}
