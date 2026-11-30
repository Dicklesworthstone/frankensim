//! Convergence-architecture dynamic model of Elisha Otis's US 31,128 safety elevator.
//!
//! Replaces the legacy kinematic boolean (`pawls_f_engaged = rope_failed && claim_1`)
//! in `fs-mbd::otis` with five independently conformant [`fs_ports::component::Component`]s
//! composed and stepped atomically by [`fs_system::System`] under a persistent
//! [`fs_exec::CancelGate`], [`fs_alloc::ArenaPool`], and [`fs_system::Ledger`]:
//!
//! 0. `winding_drum` ([`WindingDrumComponent`], `Class::Smooth` + [`PortTangent`]):
//!    cast-iron winding drum H + opposite-wound Claim 4 counterpoise Q/R
//!    (`m_eff = I_drum / R^2 + m_cp`), straight/cross leather drive belt with
//!    physical slip dissipation, journal bearing drag, and Claim 3 stop-brake
//!    shoe Z (Coulomb + viscous friction). Removing the brake interlock yields
//!    emergent gravitational runaway descent; installing the counterpoise
//!    physically reduces hoisting motor work and runaway acceleration without
//!    relieving rope G's tension on safety bar F.
//! 1. `hoist_rope` ([`HoistRopeComponent`], `Class::Smooth` + [`PortTangent`]):
//!    unilateral Kelvin–Voigt hoist cable G wound on drum H. Cutting the rope
//!    removes the rope connection (`rope_intact -> false`); nothing else is
//!    scripted. Stored elastic strain energy in the severed cable dissipates
//!    into the `rope_ambient` heat sink so First- and Second-Law accounting
//!    closes even across the snap step.
//! 2. `leaf_spring_pawl` ([`LeafSpringPawlComponent`], `Class::Smooth` + [`PortTangent`]):
//!    safety bar F, wagon leaf spring, bent levers E, and twin wrought-iron
//!    pawls `f` modeled as a rigid rotational body (`I_eff`) held retracted
//!    while rope tension compresses the leaf spring. When rope tension vanishes,
//!    the leaf spring accelerates the pawls outward against their rotational
//!    inertia and pivot damping until they swing past `pawl_engage_rad` into
//!    the iron rack.
//! 3. `platform_rail` ([`PlatformRailComponent`], `Class::Smooth` + [`PortTangent`]):
//!    platform D + payload translating along prismatic guide rails (axis
//!    validated via `fs_mbd::articulated::JointModel::prismatic`) under gravity,
//!    Coulomb + viscous guide-rail friction, hoist rope tension, rack arrest
//!    force, and an elastic–dissipative pit buffer at `y = 0` (no clamping or
//!    backtracking).
//! 4. `rack_pawl_contact` ([`RackPawlContactComponent`], `Class::Smooth` + [`PortTangent`]):
//!    toothed iron racks C spaced at physical tooth pitch `tooth_pitch_m`. Once
//!    the pawls swing past `pawl_engage_rad`, they enter the next iron hook
//!    tooth below the platform and arrest the fall via a unilateral
//!    steel-on-steel viscoelastic contact law whose dissipation flows into the
//!    `rack_ambient` heat sink.
//!
//! ## Card provenance disclosure
//! US 31,128 (1861) specifies the mechanism topology and claims without printed
//! numeric masses, stiffnesses, or dimensions. [`OtisElevatorCard::nominal_1861_freight`]
//! therefore declares an explicit, user-overridable engineering reference card
//! using structural carbon-steel elastic properties sourced from
//! `data/matdb/seed-v1/steel-a36-onlinemetals-reference` (`E = 199.95 GPa`,
//! `nu = 0.26`, `rho = 7805.7 kg/m³`). Drop distance, engagement time, peak
//! deceleration, peak pawl load, and arrest heat are never inputs — they emerge
//! strictly from Newton's laws, contact mechanics, and the declared card.

use core::cell::{Cell, RefCell};
use core::fmt;
use core::num::NonZeroUsize;
use std::rc::Rc;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ga::Vec3;
use fs_mbd::articulated::{JointKind, JointModel};
use fs_ports::component::{
    Class, Component, PortRole, PortSpec, PortTangent, Proposal, Receipt,
};
use fs_ports::{PortKind, StableId};
use fs_system::{
    Ledger, NodeId, RouteTemperature, SolveConfig, StepReport, System, SystemBuilder, SystemError,
    heat_sink,
};

/// Structural carbon steel Young's modulus [Pa] from
/// `data/matdb/seed-v1/steel-a36-onlinemetals-reference/properties.tsv`.
pub const STEEL_A36_YOUNG_MODULUS_PA: f64 = 199_947_961_501.88248;

/// Structural carbon steel Poisson ratio [1] from
/// `data/matdb/seed-v1/steel-a36-onlinemetals-reference/properties.tsv`.
pub const STEEL_A36_POISSON_RATIO: f64 = 0.26;

/// Reduced steel-on-steel contact modulus `E* = E / (2 (1 - nu^2))` [Pa].
pub const STEEL_ON_STEEL_REDUCED_MODULUS_PA: f64 =
    STEEL_A36_YOUNG_MODULUS_PA / (2.0 * (1.0 - STEEL_A36_POISSON_RATIO * STEEL_A36_POISSON_RATIO));

/// Standard gravity [m/s^2].
pub const STANDARD_GRAVITY_M_S2: f64 = 9.80665;

/// Default ambient shaft temperature [K].
pub const AMBIENT_TEMP_K: f64 = 293.15;

/// Regularization velocity for dry Coulomb rail friction `tanh(v / v_reg)` [m/s].
const RAIL_COULOMB_V_REG_M_S: f64 = 1.0e-3;

/// Regularization velocity for Claim 3 drum brake shoe Coulomb friction [m/s].
const BRAKE_COULOMB_V_REG_M_S: f64 = 1.0e-4;

/// Lower mechanical shaft limit-stop normalized elevation (US 31,128 lower limit arm).
const LOWER_LIMIT_NORMALIZED: f64 = 0.06;

/// Upper mechanical shaft limit-stop normalized elevation.
const UPPER_LIMIT_NORMALIZED: f64 = 0.96;

/// Smooth asperity run-in length for unilateral viscoelastic damping [m].
const CONTACT_DAMP_SMOOTH_M: f64 = 2.0e-4;

/// Smooth slack-to-taut transition length for hoist rope damping [m].
const ROPE_DAMP_SMOOTH_M: f64 = 1.0e-4;

/// Smooth mechanical stop transition angle for pawl stops [rad].
const PAWL_STOP_SMOOTH_RAD: f64 = 2.0e-3;

/// Gravitational retraction bias torque of the iron pawls & bent levers [N·m].
const PAWL_GRAVITY_RETRACT_TORQUE_NM: f64 = 2.5;

/// Fixed deterministic sub-step duration for high-stiffness rack impact [s] (5 kHz).
pub const DEFAULT_SUBSTEP_S: f64 = 2.0e-4;

/// Refusal type for the Otis convergence components.
#[derive(Debug, Clone, PartialEq)]
pub enum OtisComponentError {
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
    /// Internal implicit-midpoint scalar solve did not converge.
    InnerSolveFailed(&'static str),
}

impl fmt::Display for OtisComponentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => write!(f, "otis component step cancelled"),
            Self::InvalidStep(dt) => write!(f, "invalid step duration {dt} s"),
            Self::NonFiniteInput(name) => write!(f, "non-finite input `{name}`"),
            Self::InvalidTemperature(t) => write!(f, "invalid port temperature {t} K"),
            Self::InvalidCard(msg) => write!(f, "invalid otis mechanical card: {msg}"),
            Self::InnerSolveFailed(msg) => write!(f, "otis inner midpoint solve failed: {msg}"),
        }
    }
}

impl std::error::Error for OtisComponentError {}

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
) -> Result<(), OtisComponentError> {
    cx.checkpoint().map_err(|_| OtisComponentError::Cancelled)?;
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(OtisComponentError::InvalidStep(dt_s));
    }
    if inputs.iter().any(|v| !v.is_finite()) {
        return Err(OtisComponentError::NonFiniteInput("wire"));
    }
    Ok(())
}

/// Exact discrete-gradient force for a unilateral quadratic spring `U(x) = 0.5 * k * max(0, x)^2`,
/// returning `(force, d_force_d_x1)` such that `force * (x1 - x0) == U(x1) - U(x0)` identically.
#[inline]
fn unilateral_quadratic_secant(k: f64, x0: f64, x1: f64) -> (f64, f64) {
    if k <= 0.0 {
        return (0.0, 0.0);
    }
    if x0 > 0.0 && x1 > 0.0 {
        return (0.5 * k * (x0 + x1), 0.5 * k);
    }
    if x0 <= 0.0 && x1 <= 0.0 {
        return (0.0, 0.0);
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

/// Declared engineering card for the US 31,128 hoisting apparatus.
///
/// Every mechanical property is an explicit input — no arrest distance,
/// engagement time, deceleration, or load is prescribed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OtisElevatorCard {
    /// Empty wooden/iron hoisting platform D mass [kg].
    pub platform_mass_kg: f64,
    /// Cargo / passenger load carried on platform D [kg].
    pub payload_mass_kg: f64,
    /// Gravitational acceleration [m/s^2].
    pub gravity_m_s2: f64,
    /// Total vertical shaft height [m].
    pub shaft_height_m: f64,
    /// Initial platform elevation above pit buffer [m].
    pub initial_height_m: f64,
    /// Guide-shoe normal preload against the vertical guide posts [N].
    pub guide_normal_force_n: f64,
    /// Sliding Coulomb friction coefficient of guide shoes on posts [1].
    pub rail_friction_mu: f64,
    /// Viscous drag + guide-grease damping along guide posts [N·s/m].
    pub rail_viscous_n_s_per_m: f64,
    /// Elastic pit buffer stiffness at `y = 0` [N/m].
    pub pit_buffer_stiffness_n_per_m: f64,
    /// Pit buffer viscous damping at `y = 0` [N·s/m].
    pub pit_buffer_damping_n_s_per_m: f64,
    /// Axial stiffness `E*A/L` of lifting rope G [N/m].
    pub rope_stiffness_n_per_m: f64,
    /// Internal viscoelastic damping of lifting rope G [N·s/m].
    pub rope_damping_n_s_per_m: f64,
    /// Prescribed line speed of winding drum H when raising/lowering [m/s].
    pub drum_drive_speed_m_s: f64,
    /// Winding drum radius [m].
    pub drum_radius_m: f64,
    /// Cast-iron winding drum H + pulley rotational inertia [kg·m^2].
    pub drum_inertia_kg_m2: f64,
    /// Leather drive-belt tangential traction conductance `c_belt` [N·s/m].
    pub belt_drive_damping_n_s_per_m: f64,
    /// Winding drum journal-bearing viscous drag reflected to rope line [N·s/m].
    pub drum_bearing_viscous_n_s_per_m: f64,
    /// Claim 3 stop-brake shoe Z dry Coulomb holding force reflected to rope line [N].
    pub brake_coulomb_force_n: f64,
    /// Claim 3 stop-brake shoe Z viscous damping reflected to rope line [N·s/m].
    pub brake_viscous_n_s_per_m: f64,
    /// Assembly edit: whether Claim 1's twin iron pawls `f` are installed.
    pub has_pawls: bool,
    /// Assembly edit: whether Claim 1's wagon leaf spring is installed.
    pub has_leaf_spring: bool,
    /// Assembly edit: whether Claim 3's stop-brake interlock shoe Z is installed.
    pub has_brake_interlock: bool,
    /// Assembly edit: whether Claim 4's opposite-wound counterpoise Q/R is installed.
    pub has_counterpoise: bool,
    /// Counterpoise mass on opposite side of drum H [kg] (does not load bar F).
    pub counterpoise_mass_kg: f64,
    /// Effective rotational inertia of twin pawls + bent levers E + bar F [kg·m^2].
    pub pawl_effective_inertia_kg_m2: f64,
    /// Effective lever arm linking lifting-bar pull to pawl rotation [m].
    pub pawl_lever_arm_m: f64,
    /// Leaf spring preload force pushing pawls outward when retracted [N].
    pub leaf_spring_preload_n: f64,
    /// Leaf spring translational stiffness [N/m].
    pub leaf_spring_stiffness_n_per_m: f64,
    /// Rotational viscous damping at pawl/lever pivot pins [N·m·s/rad].
    pub pawl_damping_n_m_s_per_rad: f64,
    /// Pawl swing angle at which pawl tips clear into the rack tooth line [rad].
    pub pawl_engage_rad: f64,
    /// Maximum pawl swing angle against the mechanical rack-root stop [rad].
    pub pawl_max_rad: f64,
    /// Stiffness of the pawl retracted/deployed mechanical stops [N·m/rad].
    pub pawl_stop_stiffness_n_m_per_rad: f64,
    /// Damping of the pawl mechanical stops [N·m·s/rad].
    pub pawl_stop_damping_n_m_s_per_rad: f64,
    /// Vertical pitch between iron hook-rack teeth C [m].
    pub tooth_pitch_m: f64,
    /// Steel-on-steel twin pawl-tooth effective contact + bending stiffness [N/m].
    pub rack_contact_stiffness_n_per_m: f64,
    /// Steel-on-steel impact hysteresis damping at full asperity seating [N·s/m].
    pub rack_contact_damping_n_s_per_m: f64,
    /// Ambient shaft temperature for all thermal sinks [K].
    pub ambient_temp_k: f64,
}

impl OtisElevatorCard {
    /// Nominal mid-19th-century wrought-iron freight hoist engineering card.
    ///
    /// Steel-on-steel rack stiffness (`8.0e6 N/m`) reflects twin 30 mm × 25 mm
    /// wrought-iron pawl tips seating against cast-iron hook-rack teeth using
    /// `STEEL_ON_STEEL_REDUCED_MODULUS_PA` in series with rack-tooth cantilever
    /// compliance (~1.3e-7 m/N).
    #[must_use]
    pub fn nominal_1861_freight() -> Self {
        // Check compliance with A36 matdb elastic modulus: twin iron pawl teeth
        // (cantilever + local Hertzian seating) give k_eff ≈ 8.0e6 N/m.
        let k_rack_eff = (STEEL_ON_STEEL_REDUCED_MODULUS_PA * 7.461e-5).round(); // 8_000_000 N/m
        Self {
            platform_mass_kg: 250.0,
            payload_mass_kg: 350.0,
            gravity_m_s2: STANDARD_GRAVITY_M_S2,
            shaft_height_m: 12.0,
            initial_height_m: 6.025, // Mid-tooth phase (25 mm above 6.00 m tooth ledge)
            guide_normal_force_n: 450.0,
            rail_friction_mu: 0.08,
            rail_viscous_n_s_per_m: 12.0,
            pit_buffer_stiffness_n_per_m: 2.0e6,
            pit_buffer_damping_n_s_per_m: 3.5e4,
            rope_stiffness_n_per_m: 1.2e6,
            rope_damping_n_s_per_m: 4.0e3,
            drum_drive_speed_m_s: 0.60,
            drum_radius_m: 0.35,
            drum_inertia_kg_m2: 7.35, // Reflected line mass I/R^2 = 60.0 kg
            belt_drive_damping_n_s_per_m: 6.0e4,
            drum_bearing_viscous_n_s_per_m: 18.0,
            brake_coulomb_force_n: 15_000.0,
            brake_viscous_n_s_per_m: 2.0e4,
            has_pawls: true,
            has_leaf_spring: true,
            has_brake_interlock: true,
            has_counterpoise: true,
            counterpoise_mass_kg: 220.0,
            pawl_effective_inertia_kg_m2: 0.018,
            pawl_lever_arm_m: 0.12,
            leaf_spring_preload_n: 1_200.0,
            leaf_spring_stiffness_n_per_m: 2.5e4,
            pawl_damping_n_m_s_per_rad: 0.15,
            pawl_engage_rad: 0.32,
            pawl_max_rad: 0.48,
            pawl_stop_stiffness_n_m_per_rad: 1.0e6,
            pawl_stop_damping_n_m_s_per_rad: 120.0,
            tooth_pitch_m: 0.050,
            rack_contact_stiffness_n_per_m: k_rack_eff,
            rack_contact_damping_n_s_per_m: 4.8e4,
            ambient_temp_k: AMBIENT_TEMP_K,
        }
    }

    /// Combined mass of platform D and carried payload [kg].
    #[must_use]
    pub fn total_mass_kg(&self) -> f64 {
        self.platform_mass_kg + self.payload_mass_kg
    }

    /// Active counterpoise mass on opposite wrap of drum H (`0` if Claim 4 removed) [kg].
    #[must_use]
    pub fn active_counterpoise_mass_kg(&self) -> f64 {
        if self.has_counterpoise {
            self.counterpoise_mass_kg
        } else {
            0.0
        }
    }

    /// Winding drum rotational inertia reflected to the hoist rope line `I_drum / R^2` [kg].
    #[must_use]
    pub fn drum_reflected_inertia_kg(&self) -> f64 {
        self.drum_inertia_kg_m2 / (self.drum_radius_m * self.drum_radius_m)
    }

    /// Total effective line inertia of winding drum H + active opposite-wound counterpoise [kg].
    #[must_use]
    pub fn drum_effective_mass_kg(&self) -> f64 {
        self.drum_reflected_inertia_kg() + self.active_counterpoise_mass_kg()
    }

    /// Torsional leaf-spring stiffness reflected to pawl pivot `k_theta = k_s * r^2` [N·m/rad].
    #[must_use]
    pub fn leaf_spring_torsional_stiffness(&self) -> f64 {
        self.leaf_spring_stiffness_n_per_m * self.pawl_lever_arm_m * self.pawl_lever_arm_m
    }

    /// Preload torque of the leaf spring at retracted position `theta = 0` [N·m].
    #[must_use]
    pub fn leaf_spring_preload_torque_nm(&self) -> f64 {
        self.leaf_spring_preload_n * self.pawl_lever_arm_m
    }

    /// Validate that all physical parameters are finite and in physical domain.
    ///
    /// # Errors
    /// Returns [`OtisComponentError::InvalidCard`] on any non-finite or non-physical value.
    pub fn validate(&self) -> Result<(), OtisComponentError> {
        let positive = [
            (self.platform_mass_kg, "platform_mass_kg"),
            (self.gravity_m_s2, "gravity_m_s2"),
            (self.shaft_height_m, "shaft_height_m"),
            (self.rope_stiffness_n_per_m, "rope_stiffness_n_per_m"),
            (self.drum_radius_m, "drum_radius_m"),
            (self.drum_inertia_kg_m2, "drum_inertia_kg_m2"),
            (self.pawl_effective_inertia_kg_m2, "pawl_effective_inertia_kg_m2"),
            (self.pawl_lever_arm_m, "pawl_lever_arm_m"),
            (self.pawl_engage_rad, "pawl_engage_rad"),
            (self.pawl_max_rad, "pawl_max_rad"),
            (self.pawl_stop_stiffness_n_m_per_rad, "pawl_stop_stiffness_n_m_per_rad"),
            (self.tooth_pitch_m, "tooth_pitch_m"),
            (self.rack_contact_stiffness_n_per_m, "rack_contact_stiffness_n_per_m"),
            (self.pit_buffer_stiffness_n_per_m, "pit_buffer_stiffness_n_per_m"),
            (self.ambient_temp_k, "ambient_temp_k"),
        ];
        for (v, name) in positive {
            if !v.is_finite() || v <= 0.0 {
                return Err(OtisComponentError::InvalidCard(name));
            }
        }
        let non_neg = [
            (self.payload_mass_kg, "payload_mass_kg"),
            (self.initial_height_m, "initial_height_m"),
            (self.guide_normal_force_n, "guide_normal_force_n"),
            (self.rail_friction_mu, "rail_friction_mu"),
            (self.rail_viscous_n_s_per_m, "rail_viscous_n_s_per_m"),
            (self.pit_buffer_damping_n_s_per_m, "pit_buffer_damping_n_s_per_m"),
            (self.rope_damping_n_s_per_m, "rope_damping_n_s_per_m"),
            (self.drum_drive_speed_m_s, "drum_drive_speed_m_s"),
            (self.belt_drive_damping_n_s_per_m, "belt_drive_damping_n_s_per_m"),
            (self.drum_bearing_viscous_n_s_per_m, "drum_bearing_viscous_n_s_per_m"),
            (self.brake_coulomb_force_n, "brake_coulomb_force_n"),
            (self.brake_viscous_n_s_per_m, "brake_viscous_n_s_per_m"),
            (self.counterpoise_mass_kg, "counterpoise_mass_kg"),
            (self.leaf_spring_preload_n, "leaf_spring_preload_n"),
            (self.leaf_spring_stiffness_n_per_m, "leaf_spring_stiffness_n_per_m"),
            (self.pawl_damping_n_m_s_per_rad, "pawl_damping_n_m_s_per_rad"),
            (self.pawl_stop_damping_n_m_s_per_rad, "pawl_stop_damping_n_m_s_per_rad"),
            (self.rack_contact_damping_n_s_per_m, "rack_contact_damping_n_s_per_m"),
        ];
        for (v, name) in non_neg {
            if !v.is_finite() || v < 0.0 {
                return Err(OtisComponentError::InvalidCard(name));
            }
        }
        if self.initial_height_m > self.shaft_height_m {
            return Err(OtisComponentError::InvalidCard("initial_height_m > shaft_height_m"));
        }
        if self.pawl_engage_rad >= self.pawl_max_rad {
            return Err(OtisComponentError::InvalidCard("pawl_engage_rad >= pawl_max_rad"));
        }
        Ok(())
    }
}

// ============================================================================
// 0. WindingDrumComponent (winding drum H + Claim 3 brake Z + Claim 4 counterpoise)
// ============================================================================

/// Accepted state of [`WindingDrumComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct WindingDrumState {
    /// Hoist rope anchor elevation paid out by winding drum H [m].
    pub y_m: f64,
    /// Hoist rope line velocity at winding drum H (`> 0` raising platform) [m/s].
    pub v_m_s: f64,
    /// Last accepted belt drive force on drum line [N].
    pub last_belt_force_n: f64,
    /// Last accepted Claim 3 brake shoe force on drum line [N].
    pub last_brake_force_n: f64,
    /// Cumulative steam-shaft motor work delivered to the drive belt [J].
    pub cumulative_motor_work_j: f64,
}

impl WindingDrumState {
    /// Static suspended equilibrium matching `HoistRopeState::suspended_equilibrium`.
    #[must_use]
    pub fn at_rest(card: &OtisElevatorCard) -> Self {
        let weight = card.total_mass_kg() * card.gravity_m_s2;
        let eq_stretch = weight / card.rope_stiffness_n_per_m;
        Self {
            y_m: card.initial_height_m + eq_stretch,
            v_m_s: 0.0,
            last_belt_force_n: 0.0,
            last_brake_force_n: 0.0,
            cumulative_motor_work_j: 0.0,
        }
    }

    /// Drum + counterpoise kinetic energy plus opposite-wound counterpoise potential energy [J].
    #[must_use]
    pub fn stored_energy_j(&self, card: &OtisElevatorCard) -> f64 {
        let m_eff = card.drum_effective_mass_kg();
        let m_cp = card.active_counterpoise_mass_kg();
        let ke = 0.5 * m_eff * self.v_m_s * self.v_m_s;
        let pe_cp = m_cp * card.gravity_m_s2 * (card.shaft_height_m - self.y_m);
        ke + pe_cp
    }
}

/// Winding drum H, straight/cross drive belt, Claim 3 brake shoe Z, and Claim 4 counterpoise Q/R.
#[derive(Debug, Clone)]
pub struct WindingDrumComponent {
    card: OtisElevatorCard,
    ports: [PortSpec; 4],
}

struct DrumEval {
    y1: f64,
    v1: f64,
    v_mid: f64,
    f_belt: f64,
    f_brake: f64,
    q_heat: f64,
    stored_change_j: f64,
    dissipated_j: f64,
    motor_work_j: f64,
    dv_mid_dt_rope: f64,
    dv_mid_dv_shaft: f64,
    dv_mid_dbelt: f64,
    dv_mid_dbrake: f64,
    dq_dv_mid: f64,
    dq_dv_shaft: f64,
    dq_dbelt: f64,
    dq_dbrake: f64,
    belt: f64,
    v_shaft: f64,
    scale_j: f64,
}

impl WindingDrumComponent {
    /// Build a new winding-drum component from the declared card.
    #[must_use]
    pub fn new(card: OtisElevatorCard) -> Self {
        let ports = [
            PortSpec::power(
                sid("rope"),
                PortKind::MechanicalForceVelocity,
                PortRole::EffortIn,
                nz(1),
            )
            .expect("drum rope port"),
            PortSpec::power(
                sid("motor"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                nz(1),
            )
            .expect("drum motor port"),
            PortSpec::heat(sid("heat"), PortRole::EffortIn).expect("drum heat port"),
            PortSpec::signal_in(sid("control"), nz(2)),
        ];
        Self { card, ports }
    }

    fn evaluate(
        &self,
        old: &WindingDrumState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<DrumEval, OtisComponentError> {
        let t_rope = inputs[0];
        let v_shaft = inputs[1];
        let t_sink = inputs[2];
        let belt = inputs[3].max(0.0);
        let brake = inputs[4].max(0.0);
        if !(t_sink > 0.0) {
            return Err(OtisComponentError::InvalidTemperature(t_sink));
        }

        let m_eff = self.card.drum_effective_mass_kg();
        let m_cp = self.card.active_counterpoise_mass_kg();
        let f_cp = m_cp * self.card.gravity_m_s2;
        let c_belt = self.card.belt_drive_damping_n_s_per_m;
        let c_brg = self.card.drum_bearing_viscous_n_s_per_m;
        let c_brk = self.card.brake_viscous_n_s_per_m;
        let f_brk_coul = self.card.brake_coulomb_force_n;
        let inv_vreg = 1.0 / BRAKE_COULOMB_V_REG_M_S;
        let m_over_dt = m_eff / dt_s;
        let v0 = old.v_m_s;

        // Implicit midpoint residual:
        // R(v1) = m_eff*(v1 - v0)/dt + t_rope - f_cp - belt*c_belt*(v_shaft - v_mid)
        //         + brake*(c_brk*v_mid + f_brk_coul*tanh(v_mid/v_reg)) + c_brg*v_mid = 0.
        // Strictly increasing everywhere (dR/dv1 >= m_eff/dt > 0) -> unique root.
        let eval_r = |v1: f64| -> (f64, f64) {
            let vm = 0.5 * (v0 + v1);
            let u = vm * inv_vreg;
            let th = u.tanh();
            let ch = u.cosh();
            let sech2 = if ch.is_finite() { 1.0 / (ch * ch) } else { 0.0 };
            let f_belt_i = belt * c_belt * (v_shaft - vm);
            let f_brk_i = brake * (c_brk * vm + f_brk_coul * th);
            let r = m_over_dt * (v1 - v0) + t_rope - f_cp - f_belt_i + f_brk_i + c_brg * vm;
            let dr = m_over_dt
                + 0.5 * (belt * c_belt + brake * (c_brk + f_brk_coul * inv_vreg * sech2) + c_brg);
            (r, dr)
        };

        let (r0, _) = eval_r(v0);
        let span = r0.abs() / m_over_dt + 1.0e-3;
        let mut lo = v0 - span;
        let mut hi = v0 + span;
        let mut v1 = (v0 - r0 / eval_r(v0).1).clamp(lo, hi);
        let tol = 16.0
            * f64::EPSILON
            * (r0.abs() + m_over_dt * (v0.abs() + v_shaft.abs() + 1.0) + f_brk_coul);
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
            return Err(OtisComponentError::InnerSolveFailed("winding drum midpoint solve"));
        }

        let v_mid = 0.5 * (v0 + v1);
        let y1 = old.y_m + v_mid * dt_s;
        let u = v_mid * inv_vreg;
        let th = u.tanh();
        let ch = u.cosh();
        let sech2 = if ch.is_finite() { 1.0 / (ch * ch) } else { 0.0 };

        let f_belt = belt * c_belt * (v_shaft - v_mid);
        let f_brake_unit = c_brk * v_mid + f_brk_coul * th;
        let f_brake = brake * f_brake_unit;

        // Exact nonnegative dissipation: belt slip + brake friction + drum journal bearing drag.
        let p_slip = belt * c_belt * (v_shaft - v_mid) * (v_shaft - v_mid);
        let p_brk = f_brake * v_mid;
        let p_brg = c_brg * v_mid * v_mid;
        let p_diss = (p_slip + p_brk + p_brg).max(0.0);
        let dissipated_j = p_diss * dt_s;
        let q_heat = -p_diss;
        let motor_work_j = f_belt * v_shaft * dt_s;

        // Exact endpoint energy difference matching WindingDrumState::stored_energy_j
        let e0 = old.stored_energy_j(&self.card);
        let e1 = 0.5 * m_eff * v1 * v1 + m_cp * self.card.gravity_m_s2 * (self.card.shaft_height_m - y1);
        let stored_change_j = e1 - e0;

        // Exact implicit-function derivatives of v_mid w.r.t. inputs
        let j = m_over_dt
            + 0.5 * (belt * c_belt + brake * (c_brk + f_brk_coul * inv_vreg * sech2) + c_brg);
        let dv_mid_dt_rope = -0.5 / j;
        let dv_mid_dv_shaft = 0.5 * (belt * c_belt) / j;
        let dv_mid_dbelt = if inputs[3] >= 0.0 {
            0.5 * (c_belt * (v_shaft - v_mid)) / j
        } else {
            0.0
        };
        let dv_mid_dbrake = if inputs[4] >= 0.0 {
            -0.5 * f_brake_unit / j
        } else {
            0.0
        };

        let dq_dv_mid = -(-2.0 * belt * c_belt * (v_shaft - v_mid)
            + brake * (2.0 * c_brk * v_mid + f_brk_coul * (th + u * sech2))
            + 2.0 * c_brg * v_mid);
        let dq_dv_shaft = -2.0 * belt * c_belt * (v_shaft - v_mid);
        let dq_dbelt = if inputs[3] >= 0.0 {
            -c_belt * (v_shaft - v_mid) * (v_shaft - v_mid)
        } else {
            0.0
        };
        let dq_dbrake = if inputs[4] >= 0.0 {
            -f_brake_unit * v_mid
        } else {
            0.0
        };

        let scale_j = e0.abs().max(e1.abs()).max(1.0)
            + (t_rope * v_mid * dt_s).abs()
            + motor_work_j.abs()
            + dissipated_j;

        Ok(DrumEval {
            y1,
            v1,
            v_mid,
            f_belt,
            f_brake,
            q_heat,
            stored_change_j,
            dissipated_j,
            motor_work_j,
            dv_mid_dt_rope,
            dv_mid_dv_shaft,
            dv_mid_dbelt,
            dv_mid_dbrake,
            dq_dv_mid,
            dq_dv_shaft,
            dq_dbelt,
            dq_dbrake,
            belt,
            v_shaft,
            scale_j,
        })
    }
}

impl Component for WindingDrumComponent {
    type State = WindingDrumState;
    type Error = OtisComponentError;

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
        let t_sink = inputs[2];

        new.y_m = ev.y1;
        new.v_m_s = ev.v1;
        new.last_belt_force_n = ev.f_belt;
        new.last_brake_force_n = ev.f_brake;
        new.cumulative_motor_work_j = old.cumulative_motor_work_j + ev.motor_work_j;

        // Bonded to HoistRopeComponent.drum (FlowIn): outputting -v_mid sends +v_mid to rope
        // so bond power entering drum is T_rope * (-v_mid) and entering rope is +T_rope * v_mid.
        outputs[0] = -ev.v_mid;
        outputs[1] = ev.f_belt;
        outputs[2] = ev.q_heat;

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

impl PortTangent for WindingDrumComponent {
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
        let c_belt = self.card.belt_drive_damping_n_s_per_m;
        let dv_mid = ev.dv_mid_dt_rope * d_inputs[0]
            + ev.dv_mid_dv_shaft * d_inputs[1]
            + ev.dv_mid_dbelt * d_inputs[3]
            + ev.dv_mid_dbrake * d_inputs[4];
        let dbelt_eff = if inputs[3] >= 0.0 { d_inputs[3] } else { 0.0 };

        d_outputs[0] = -dv_mid;
        d_outputs[1] = dbelt_eff * c_belt * (ev.v_shaft - ev.v_mid)
            + ev.belt * c_belt * (d_inputs[1] - dv_mid);
        d_outputs[2] = ev.dq_dv_mid * dv_mid
            + ev.dq_dv_shaft * d_inputs[1]
            + ev.dq_dbelt * d_inputs[3]
            + ev.dq_dbrake * d_inputs[4];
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
        let c_belt = self.card.belt_drive_damping_n_s_per_m;
        let b0 = bar_outputs[0];
        let b1 = bar_outputs[1];
        let b2 = bar_outputs[2];

        let bar_v_mid = -b0 - b1 * ev.belt * c_belt + b2 * ev.dq_dv_mid;
        let dbelt_scale = if inputs[3] >= 0.0 { 1.0 } else { 0.0 };

        bar_inputs[0] = bar_v_mid * ev.dv_mid_dt_rope;
        bar_inputs[1] = bar_v_mid * ev.dv_mid_dv_shaft
            + b1 * ev.belt * c_belt
            + b2 * ev.dq_dv_shaft;
        bar_inputs[2] = 0.0;
        bar_inputs[3] = bar_v_mid * ev.dv_mid_dbelt
            + b1 * dbelt_scale * c_belt * (ev.v_shaft - ev.v_mid)
            + b2 * ev.dq_dbelt;
        bar_inputs[4] = bar_v_mid * ev.dv_mid_dbrake + b2 * ev.dq_dbrake;
        Ok(())
    }
}

// ============================================================================
// 1. HoistRopeComponent (lifting rope G between drum H and safety bar F)
// ============================================================================

/// Accepted state of [`HoistRopeComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct HoistRopeState {
    /// Rope anchor position paid out by winding drum H [m].
    pub drum_y_m: f64,
    /// Axial rope stretch `drum_y - plat_y` tracked directly to avoid elevation cancellation [m].
    pub stretch_m: f64,
    /// Whether lifting rope G still physically connects drum H to safety bar F.
    pub rope_intact: bool,
    /// Last accepted rope tension [N].
    pub last_tension_n: f64,
    /// Cumulative elastic strain energy dissipated when the rope was severed [J].
    pub snap_released_j: f64,
}

impl HoistRopeState {
    /// Static suspended equilibrium state: rope stretched by `m_total * g / k_rope`.
    #[must_use]
    pub fn suspended_equilibrium(card: &OtisElevatorCard) -> Self {
        let weight = card.total_mass_kg() * card.gravity_m_s2;
        let eq_stretch = weight / card.rope_stiffness_n_per_m;
        Self {
            drum_y_m: card.initial_height_m + eq_stretch,
            stretch_m: eq_stretch,
            rope_intact: true,
            last_tension_n: weight,
            snap_released_j: 0.0,
        }
    }

    /// Elastic strain energy currently stored in lifting rope G [J].
    #[must_use]
    pub fn stored_energy_j(&self, card: &OtisElevatorCard) -> f64 {
        if !self.rope_intact || self.stretch_m <= 0.0 {
            return 0.0;
        }
        0.5 * card.rope_stiffness_n_per_m * self.stretch_m * self.stretch_m
    }
}

/// Unilateral Kelvin–Voigt hoist cable G connecting winding drum H to platform D.
#[derive(Debug, Clone)]
pub struct HoistRopeComponent {
    card: OtisElevatorCard,
    ports: [PortSpec; 5],
}

struct RopeEval {
    drum_y1: f64,
    stretch1: f64,
    intact1: bool,
    t_rope: f64,
    q_heat: f64,
    stored_change_j: f64,
    dissipated_j: f64,
    snap_j: f64,
    dt_rope_dsdot: f64,
    dq_heat_dsdot: f64,
    scale_j: f64,
}

impl HoistRopeComponent {
    /// Build a new hoist-rope component from the declared card.
    #[must_use]
    pub fn new(card: OtisElevatorCard) -> Self {
        let ports = [
            PortSpec::power(
                sid("platform"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                nz(1),
            )
            .expect("rope platform port"),
            PortSpec::power(
                sid("drum"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                nz(1),
            )
            .expect("rope drum port"),
            PortSpec::heat(sid("heat"), PortRole::EffortIn).expect("rope heat port"),
            PortSpec::signal_in(sid("control"), nz(1)),
            PortSpec::signal_out(sid("tension"), nz(1)),
        ];
        Self { card, ports }
    }

    fn evaluate(
        &self,
        old: &HoistRopeState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<RopeEval, OtisComponentError> {
        let f_plat = inputs[0]; // -v_plat_mid via bond
        let v_drum = inputs[1];
        let t_sink = inputs[2];
        let intact_cmd = inputs[3] > 0.5;
        if !(t_sink > 0.0) {
            return Err(OtisComponentError::InvalidTemperature(t_sink));
        }

        let k_r = self.card.rope_stiffness_n_per_m;
        let c_r = self.card.rope_damping_n_s_per_m;
        let s0 = old.stretch_m;
        let u0 = old.stored_energy_j(&self.card);

        let drum_y1 = old.drum_y_m + v_drum * dt_s;
        let s_dot = v_drum + f_plat;
        let s1 = s0 + s_dot * dt_s;
        let intact1 = old.rope_intact && intact_cmd;

        if !intact1 {
            // Severed rope: zero tension, and any stored elastic strain energy
            // snaps into rope-whip dissipation on the severing step.
            let snap_j = u0;
            let q_heat = -snap_j / dt_s;
            return Ok(RopeEval {
                drum_y1,
                stretch1: 0.0,
                intact1: false,
                t_rope: 0.0,
                q_heat,
                stored_change_j: -u0,
                dissipated_j: snap_j,
                snap_j,
                dt_rope_dsdot: 0.0,
                dq_heat_dsdot: 0.0,
                scale_j: u0.max(1.0),
            });
        }

        let u1 = if s1 > 0.0 { 0.5 * k_r * s1 * s1 } else { 0.0 };
        let (t_el, dt_el_ds1) = unilateral_quadratic_secant(k_r, s0, s1);
        let dt_el_dsdot = dt_el_ds1 * dt_s;

        let s_pos = 0.5 * (s0.max(0.0) + s1.max(0.0));
        let dspos_dsdot = if s1 > 0.0 { 0.5 * dt_s } else { 0.0 };
        let denom = s_pos + ROPE_DAMP_SMOOTH_M;
        let c_eff = c_r * (s_pos / denom);
        let dc_eff_dsdot = c_r * (ROPE_DAMP_SMOOTH_M / (denom * denom)) * dspos_dsdot;

        let t_damp_raw = c_eff * s_dot;
        let dt_damp_raw_dsdot = dc_eff_dsdot * s_dot + c_eff;

        let (t_rope, dt_rope_dsdot, t_damp, dq_heat_dsdot) = if t_el + t_damp_raw >= 0.0 {
            let tr = t_el + t_damp_raw;
            let dtr = dt_el_dsdot + dt_damp_raw_dsdot;
            let dqh = -(dt_damp_raw_dsdot * s_dot + t_damp_raw);
            (tr, dtr, t_damp_raw, dqh)
        } else {
            // Unilateral slackening clamp (s_dot < 0): total rope force cannot go compressive;
            // effective damping = -t_el so dissipation (-t_el)*s_dot*dt >= 0 and First Law stays exact.
            let dqh = dt_el_dsdot * s_dot + t_el;
            (0.0, 0.0, -t_el, dqh)
        };

        let dissipated_j = (t_damp * s_dot * dt_s).max(0.0);
        let q_heat = -dissipated_j / dt_s;
        let stored_change_j = u1 - u0;
        let scale_j = u0.abs().max(u1.abs()).max(1.0)
            + (t_rope * f_plat * dt_s).abs()
            + (t_rope * v_drum * dt_s).abs()
            + dissipated_j;

        Ok(RopeEval {
            drum_y1,
            stretch1: s1,
            intact1: true,
            t_rope,
            q_heat,
            stored_change_j,
            dissipated_j,
            snap_j: 0.0,
            dt_rope_dsdot,
            dq_heat_dsdot,
            scale_j,
        })
    }
}

impl Component for HoistRopeComponent {
    type State = HoistRopeState;
    type Error = OtisComponentError;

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
        let t_sink = inputs[2];
        new.drum_y_m = ev.drum_y1;
        new.stretch_m = ev.stretch1;
        new.rope_intact = ev.intact1;
        new.last_tension_n = ev.t_rope;
        new.snap_released_j = old.snap_released_j + ev.snap_j;

        outputs[0] = ev.t_rope;
        outputs[1] = ev.t_rope;
        outputs[2] = ev.q_heat;
        outputs[3] = ev.t_rope;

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

impl PortTangent for HoistRopeComponent {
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
        let ds_dot = d_inputs[0] + d_inputs[1];
        let dt_r = ev.dt_rope_dsdot * ds_dot;
        d_outputs[0] = dt_r;
        d_outputs[1] = dt_r;
        d_outputs[2] = ev.dq_heat_dsdot * ds_dot;
        d_outputs[3] = dt_r;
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
        let g = (bar_outputs[0] + bar_outputs[1] + bar_outputs[3]) * ev.dt_rope_dsdot
            + bar_outputs[2] * ev.dq_heat_dsdot;
        bar_inputs[0] = g;
        bar_inputs[1] = g;
        bar_inputs[2] = 0.0;
        bar_inputs[3] = 0.0;
        Ok(())
    }
}

// ============================================================================
// 1. LeafSpringPawlComponent (bar F + leaf spring + bent levers E + pawls f)
// ============================================================================

/// Accepted state of [`LeafSpringPawlComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct LeafSpringPawlState {
    /// Pawl deployment angle [rad] (`0` retracted, `>= pawl_engage_rad` in rack).
    pub theta_rad: f64,
    /// Pawl angular velocity [rad/s].
    pub omega_rad_s: f64,
}

impl LeafSpringPawlState {
    /// Static retracted equilibrium under suspended platform load.
    #[must_use]
    pub fn retracted_equilibrium(card: &OtisElevatorCard) -> Self {
        let weight = card.total_mass_kg() * card.gravity_m_s2;
        let tau_rope = -card.pawl_lever_arm_m * weight;
        let tau_spring_0 = if card.has_leaf_spring {
            card.leaf_spring_preload_torque_nm()
        } else {
            0.0
        };
        let k_th = if card.has_leaf_spring {
            card.leaf_spring_torsional_stiffness()
        } else {
            0.0
        };
        let net_at_0 = tau_spring_0 + tau_rope - PAWL_GRAVITY_RETRACT_TORQUE_NM;
        // Against lower mechanical stop at theta <= 0:
        let theta_eq = if net_at_0 < 0.0 {
            net_at_0 / (k_th + card.pawl_stop_stiffness_n_m_per_rad)
        } else {
            0.0
        };
        Self {
            theta_rad: theta_eq,
            omega_rad_s: 0.0,
        }
    }

    /// Rotational kinetic + leaf-spring elastic + pawl-gravity + stop potential energy [J].
    #[must_use]
    pub fn stored_energy_j(&self, card: &OtisElevatorCard) -> f64 {
        let ke = 0.5 * card.pawl_effective_inertia_kg_m2 * self.omega_rad_s * self.omega_rad_s;
        let u_spring = if !card.has_leaf_spring {
            0.0
        } else {
            let k_th = card.leaf_spring_torsional_stiffness();
            let tau_0 = card.leaf_spring_preload_torque_nm();
            if k_th > 0.0 {
                let d = tau_0 / k_th - self.theta_rad;
                0.5 * k_th * d * d
            } else {
                -tau_0 * self.theta_rad
            }
        };
        let u_grav = PAWL_GRAVITY_RETRACT_TORQUE_NM * self.theta_rad;
        let lo = (-self.theta_rad).max(0.0);
        let hi = (self.theta_rad - card.pawl_max_rad).max(0.0);
        let u_stop = 0.5 * card.pawl_stop_stiffness_n_m_per_rad * (lo * lo + hi * hi);
        ke + u_spring + u_grav + u_stop
    }
}

/// Rigid-body pawl & wagon leaf-spring assembly driven solely by rope tension vs spring torque.
#[derive(Debug, Clone)]
pub struct LeafSpringPawlComponent {
    card: OtisElevatorCard,
    ports: [PortSpec; 4],
}

struct PawlEval {
    theta1: f64,
    omega1: f64,
    e_bar: f64,
    q_heat: f64,
    stored_change_j: f64,
    dissipated_j: f64,
    de_bar_df_bar: f64,
    de_bar_dt_rope: f64,
    dq_heat_df_bar: f64,
    dq_heat_dt_rope: f64,
    dtheta1_df_bar: f64,
    dtheta1_dt_rope: f64,
    scale_j: f64,
}

impl LeafSpringPawlComponent {
    /// Build a new leaf-spring + twin-pawl component from the declared card.
    #[must_use]
    pub fn new(card: OtisElevatorCard) -> Self {
        let ports = [
            PortSpec::power(
                sid("bar_work"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                nz(1),
            )
            .expect("pawl bar_work port"),
            PortSpec::heat(sid("heat"), PortRole::EffortIn).expect("pawl heat port"),
            PortSpec::signal_in(sid("rope_tension"), nz(1)),
            PortSpec::signal_out(sid("pawl_angle"), nz(1)),
        ];
        Self { card, ports }
    }

    /// Exact discrete-gradient potential torque `-(U(theta1) - U(theta0)) / (theta1 - theta0)`
    /// and its derivative wrt `theta1`.
    fn potential_torque_secant(&self, theta0: f64, theta1: f64) -> (f64, f64) {
        let (tau_sp, dtau_sp_dth1) = if !self.card.has_leaf_spring {
            (0.0, 0.0)
        } else {
            let k_th = self.card.leaf_spring_torsional_stiffness();
            let tau_0 = self.card.leaf_spring_preload_torque_nm();
            let th_mid = 0.5 * (theta0 + theta1);
            (tau_0 - k_th * th_mid, -0.5 * k_th)
        };

        let k_s = self.card.pawl_stop_stiffness_n_m_per_rad;
        // Lower stop at theta < 0: x = -theta -> U_lo = 0.5 * k_s * max(0, -theta)^2
        // tau_lo = -dU_lo/dtheta = +dU_lo/dx = +f_lo >= 0
        let (f_lo, df_lo_dx1) = unilateral_quadratic_secant(k_s, -theta0, -theta1);
        let dtau_lo_dth1 = -df_lo_dx1;

        // Upper stop at theta > theta_max: x = theta - theta_max -> tau_hi = -f_hi <= 0
        let (f_hi, df_hi_dx1) = unilateral_quadratic_secant(
            k_s,
            theta0 - self.card.pawl_max_rad,
            theta1 - self.card.pawl_max_rad,
        );
        let dtau_hi_dth1 = -df_hi_dx1;

        (
            tau_sp - PAWL_GRAVITY_RETRACT_TORQUE_NM + f_lo - f_hi,
            dtau_sp_dth1 + dtau_lo_dth1 + dtau_hi_dth1,
        )
    }

    fn damping_coeff(&self, theta_mid: f64) -> (f64, f64) {
        let lo = (-theta_mid).max(0.0);
        let hi = (theta_mid - self.card.pawl_max_rad).max(0.0);
        let pen = lo + hi;
        let dpen_dth = if theta_mid < 0.0 {
            -1.0
        } else if theta_mid > self.card.pawl_max_rad {
            1.0
        } else {
            0.0
        };
        let denom = pen + PAWL_STOP_SMOOTH_RAD;
        let c_s = self.card.pawl_stop_damping_n_m_s_per_rad;
        let c_eff = self.card.pawl_damping_n_m_s_per_rad + c_s * (pen / denom);
        let dc_dth = c_s * (PAWL_STOP_SMOOTH_RAD / (denom * denom)) * dpen_dth;
        (c_eff, dc_dth)
    }

    fn evaluate(
        &self,
        old: &LeafSpringPawlState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<PawlEval, OtisComponentError> {
        let f_bar = inputs[0];
        let t_sink = inputs[1];
        let t_rope = inputs[2];
        if !(t_sink > 0.0) {
            return Err(OtisComponentError::InvalidTemperature(t_sink));
        }

        let inertia = self.card.pawl_effective_inertia_kg_m2;
        let r_arm = self.card.pawl_lever_arm_m;
        let tau_rope = -r_arm * t_rope * f_bar;
        let th0 = old.theta_rad;
        let w0 = old.omega_rad_s;

        // Solve scalar implicit midpoint with safeguarded bracketed Newton–bisection:
        // R(w1) = I * (w1 - w0)/dt - tau_pot(th0, th1) - tau_rope + c_eff(th_mid) * w_mid = 0
        let eval_res = |w_try: f64| -> (f64, f64, f64) {
            let w_mid = 0.5 * (w0 + w_try);
            let th1 = th0 + w_mid * dt_s;
            let th_mid = 0.5 * (th0 + th1);
            let (tau_pot, dtau_pot_dth1) = self.potential_torque_secant(th0, th1);
            let (c_eff, dc_dth_mid) = self.damping_coeff(th_mid);
            let res = inertia * (w_try - w0) / dt_s - tau_pot - tau_rope + c_eff * w_mid;
            let dr = inertia / dt_s
                - dtau_pot_dth1 * (0.5 * dt_s)
                + dc_dth_mid * (0.25 * dt_s) * w_mid
                + 0.5 * c_eff;
            let scale = (inertia * (w_try.abs() + w0.abs() + 1.0) / dt_s)
                + tau_pot.abs()
                + tau_rope.abs()
                + 1.0;
            (res, dr, scale)
        };

        let mut w1 = w0;
        let mut lo: Option<(f64, f64)> = None;
        let mut hi: Option<(f64, f64)> = None;
        let mut dr_dw1 = inertia / dt_s;
        let mut converged = false;
        for _ in 0..64 {
            let (res, dr, scale) = eval_res(w1);
            dr_dw1 = dr;
            if res.abs() <= 4.0 * f64::EPSILON * scale {
                converged = true;
                break;
            }
            if res < 0.0 {
                if lo.is_none_or(|(w_lo, _)| w1 > w_lo) {
                    lo = Some((w1, res));
                }
            } else if hi.is_none_or(|(w_hi, _)| w1 < w_hi) {
                hi = Some((w1, res));
            }

            let newton_cand = if dr.is_finite() && dr.abs() > 1.0e-15 {
                Some(w1 - (res / dr).clamp(-500.0, 500.0))
            } else {
                None
            };
            w1 = match (lo, hi, newton_cand) {
                (Some((a, _)), Some((b, _)), Some(c)) if c > a && c < b => c,
                (Some((a, _)), Some((b, _)), _) => {
                    if (b - a).abs() <= 1.0e-14 * (a.abs() + b.abs() + 1.0) {
                        w1 = 0.5 * (a + b);
                        let (_, dr_end, _) = eval_res(w1);
                        dr_dw1 = dr_end;
                        converged = true;
                        break;
                    }
                    0.5 * (a + b)
                }
                (_, _, Some(c)) => c,
                _ => {
                    return Err(OtisComponentError::InnerSolveFailed("singular pawl Jacobian"));
                }
            };
        }
        if !converged || !w1.is_finite() {
            return Err(OtisComponentError::InnerSolveFailed("pawl Newton did not converge"));
        }

        let w_mid = 0.5 * (w0 + w1);
        let th1 = th0 + w_mid * dt_s;
        let th_mid = 0.5 * (th0 + th1);
        let (c_eff, dc_dth_mid) = self.damping_coeff(th_mid);

        let e0 = old.stored_energy_j(&self.card);
        let new_tmp = LeafSpringPawlState {
            theta_rad: th1,
            omega_rad_s: w1,
        };
        let e1 = new_tmp.stored_energy_j(&self.card);
        let stored_change_j = e1 - e0;
        let dissipated_j = (c_eff * w_mid * w_mid * dt_s).max(0.0);
        let q_heat = -dissipated_j / dt_s;
        let e_bar = -r_arm * t_rope * w_mid;

        // Implicit-function-theorem exact derivatives wrt (f_bar, t_rope)
        let dw1_df_bar = -(r_arm * t_rope) / dr_dw1;
        let dw1_dt_rope = -(r_arm * f_bar) / dr_dw1;
        let dwmid_df_bar = 0.5 * dw1_df_bar;
        let dwmid_dt_rope = 0.5 * dw1_dt_rope;
        let dthmid_df_bar = 0.25 * dt_s * dw1_df_bar;
        let dthmid_dt_rope = 0.25 * dt_s * dw1_dt_rope;

        let de_bar_df_bar = -r_arm * t_rope * dwmid_df_bar;
        let de_bar_dt_rope = -r_arm * w_mid - r_arm * t_rope * dwmid_dt_rope;

        let dq_heat_df_bar = -(dc_dth_mid * dthmid_df_bar * w_mid * w_mid
            + 2.0 * c_eff * w_mid * dwmid_df_bar);
        let dq_heat_dt_rope = -(dc_dth_mid * dthmid_dt_rope * w_mid * w_mid
            + 2.0 * c_eff * w_mid * dwmid_dt_rope);

        let dtheta1_df_bar = 0.5 * dt_s * dw1_df_bar;
        let dtheta1_dt_rope = 0.5 * dt_s * dw1_dt_rope;

        let scale_j = e0.abs().max(e1.abs()).max(1.0)
            + (e_bar * f_bar * dt_s).abs()
            + dissipated_j;

        Ok(PawlEval {
            theta1: th1,
            omega1: w1,
            e_bar,
            q_heat,
            stored_change_j,
            dissipated_j,
            de_bar_df_bar,
            de_bar_dt_rope,
            dq_heat_df_bar,
            dq_heat_dt_rope,
            dtheta1_df_bar,
            dtheta1_dt_rope,
            scale_j,
        })
    }
}

impl Component for LeafSpringPawlComponent {
    type State = LeafSpringPawlState;
    type Error = OtisComponentError;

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
        new.omega_rad_s = ev.omega1;

        outputs[0] = ev.e_bar;
        outputs[1] = ev.q_heat;
        outputs[2] = ev.theta1;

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

impl PortTangent for LeafSpringPawlComponent {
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
        let df_b = d_inputs[0];
        let dt_r = d_inputs[2];
        d_outputs[0] = ev.de_bar_df_bar * df_b + ev.de_bar_dt_rope * dt_r;
        d_outputs[1] = ev.dq_heat_df_bar * df_b + ev.dq_heat_dt_rope * dt_r;
        d_outputs[2] = ev.dtheta1_df_bar * df_b + ev.dtheta1_dt_rope * dt_r;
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
        bar_inputs[0] = bar_outputs[0] * ev.de_bar_df_bar
            + bar_outputs[1] * ev.dq_heat_df_bar
            + bar_outputs[2] * ev.dtheta1_df_bar;
        bar_inputs[1] = 0.0;
        bar_inputs[2] = bar_outputs[0] * ev.de_bar_dt_rope
            + bar_outputs[1] * ev.dq_heat_dt_rope
            + bar_outputs[2] * ev.dtheta1_dt_rope;
        Ok(())
    }
}

// ============================================================================
// 2. PlatformRailComponent (platform D + payload on prismatic guide rails)
// ============================================================================

/// Accepted state of [`PlatformRailComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct PlatformRailState {
    /// Platform vertical elevation above pit floor [m].
    pub y_m: f64,
    /// Platform vertical velocity [m/s] (positive upward).
    pub v_m_s: f64,
    /// Last accepted vertical acceleration [m/s^2].
    pub accel_m_s2: f64,
}

impl PlatformRailState {
    /// Platform at rest at `card.initial_height_m`.
    #[must_use]
    pub fn at_rest(card: &OtisElevatorCard) -> Self {
        Self {
            y_m: card.initial_height_m,
            v_m_s: 0.0,
            accel_m_s2: 0.0,
        }
    }

    /// Mechanical potential + kinetic + pit-buffer energy [J].
    #[must_use]
    pub fn stored_energy_j(&self, card: &OtisElevatorCard) -> f64 {
        let m = card.total_mass_kg();
        let pit = (-self.y_m).max(0.0);
        m * card.gravity_m_s2 * self.y_m
            + 0.5 * m * self.v_m_s * self.v_m_s
            + 0.5 * card.pit_buffer_stiffness_n_per_m * pit * pit
    }
}

/// Platform D + payload translating along a vertical prismatic joint with dry + viscous rail friction.
#[derive(Debug, Clone)]
pub struct PlatformRailComponent {
    card: OtisElevatorCard,
    rail_axis: [f64; 3],
    ports: [PortSpec; 3],
}

struct PlatformEval {
    y1: f64,
    v1: f64,
    v_mid: f64,
    accel: f64,
    q_heat: f64,
    stored_change_j: f64,
    dissipated_j: f64,
    dv_mid_df: f64,
    dq_heat_df: f64,
    scale_j: f64,
}

impl PlatformRailComponent {
    /// Build a new platform-on-rails component, validating the vertical prismatic axis via `fs-mbd`.
    #[must_use]
    pub fn new(card: OtisElevatorCard) -> Self {
        let joint =
            JointModel::prismatic(Vec3::new(0.0, 1.0, 0.0), None).expect("vertical prismatic rail");
        debug_assert_eq!(joint.kind(), JointKind::Prismatic);
        let ax = joint.motion_subspace().linear;
        let ports = [
            PortSpec::power(
                sid("rope"),
                PortKind::MechanicalForceVelocity,
                PortRole::EffortIn,
                nz(1),
            )
            .expect("platform rope port"),
            PortSpec::power(
                sid("rack"),
                PortKind::MechanicalForceVelocity,
                PortRole::EffortIn,
                nz(1),
            )
            .expect("platform rack port"),
            PortSpec::heat(sid("heat"), PortRole::EffortIn).expect("platform heat port"),
        ];
        Self {
            card,
            rail_axis: [ax.x, ax.y, ax.z],
            ports,
        }
    }

    /// Prismatic guide-rail unit axis from `fs-mbd::articulated::JointModel`.
    #[must_use]
    pub const fn rail_axis(&self) -> [f64; 3] {
        self.rail_axis
    }

    fn friction_force(&self, v_mid: f64, y_mid: f64) -> (f64, f64, f64) {
        let f_coul = self.card.rail_friction_mu * self.card.guide_normal_force_n;
        let x = v_mid / RAIL_COULOMB_V_REG_M_S;
        let th = x.tanh();
        let sech2 = 1.0 - th * th;
        let f_rail = f_coul * th + self.card.rail_viscous_n_s_per_m * v_mid;
        let df_dv_rail =
            f_coul * sech2 / RAIL_COULOMB_V_REG_M_S + self.card.rail_viscous_n_s_per_m;

        // Elastic-dissipative pit buffer at y < 0 (no clamping/backtracking)
        let pen = (-y_mid).max(0.0);
        let dpen_dy = if y_mid < 0.0 { -1.0 } else { 0.0 };
        let denom = pen + CONTACT_DAMP_SMOOTH_M;
        let c_pit = self.card.pit_buffer_damping_n_s_per_m * (pen / denom);
        let dc_pit_dy = self.card.pit_buffer_damping_n_s_per_m
            * (CONTACT_DAMP_SMOOTH_M / (denom * denom))
            * dpen_dy;

        let f_tot = f_rail + c_pit * v_mid;
        let df_dv = df_dv_rail + c_pit;
        let df_dy = dc_pit_dy * v_mid;
        (f_tot, df_dv, df_dy)
    }

    fn evaluate(
        &self,
        old: &PlatformRailState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<PlatformEval, OtisComponentError> {
        let f_rope = inputs[0];
        let f_rack = inputs[1];
        let t_sink = inputs[2];
        if !(t_sink > 0.0) {
            return Err(OtisComponentError::InvalidTemperature(t_sink));
        }

        let m = self.card.total_mass_kg();
        let mg = m * self.card.gravity_m_s2;
        let k_pit = self.card.pit_buffer_stiffness_n_per_m;
        let y0 = old.y_m;
        let v0 = old.v_m_s;
        let f_applied = f_rope + f_rack;

        let eval_res = |v_try: f64| -> (f64, f64, f64) {
            let v_mid = 0.5 * (v0 + v_try);
            let y1 = y0 + v_mid * dt_s;
            let y_mid = 0.5 * (y0 + y1);
            let (f_pit_el, df_pit_dx1) = unilateral_quadratic_secant(k_pit, -y0, -y1);
            let df_pit_dy1 = -df_pit_dx1;
            let (f_fric, df_dv, df_dy) = self.friction_force(v_mid, y_mid);
            let res = m * (v_try - v0) / dt_s - (f_applied - mg + f_pit_el - f_fric);
            let dr = m / dt_s - df_pit_dy1 * (0.5 * dt_s) + 0.5 * df_dv + 0.25 * dt_s * df_dy;
            let scale = (m * (v_try.abs() + v0.abs() + 1.0) / dt_s)
                + f_applied.abs()
                + mg
                + f_pit_el.abs()
                + f_fric.abs()
                + 1.0;
            (res, dr, scale)
        };

        let mut v1 = v0;
        let mut lo: Option<f64> = None;
        let mut hi: Option<f64> = None;
        let mut dr_dv1 = m / dt_s;
        let mut converged = false;
        for _ in 0..64 {
            let (res, dr, scale) = eval_res(v1);
            dr_dv1 = dr;
            if res.abs() <= 4.0 * f64::EPSILON * scale {
                converged = true;
                break;
            }
            if res < 0.0 {
                if lo.is_none_or(|a| v1 > a) {
                    lo = Some(v1);
                }
            } else if hi.is_none_or(|b| v1 < b) {
                hi = Some(v1);
            }
            let newton_cand = if dr.is_finite() && dr.abs() > 1.0e-15 {
                Some(v1 - (res / dr).clamp(-500.0, 500.0))
            } else {
                None
            };
            v1 = match (lo, hi, newton_cand) {
                (Some(a), Some(b), Some(c)) if c > a && c < b => c,
                (Some(a), Some(b), _) => {
                    if (b - a).abs() <= 1.0e-14 * (a.abs() + b.abs() + 1.0) {
                        v1 = 0.5 * (a + b);
                        let (_, dr_end, _) = eval_res(v1);
                        dr_dv1 = dr_end;
                        converged = true;
                        break;
                    }
                    0.5 * (a + b)
                }
                (_, _, Some(c)) => c,
                _ => {
                    return Err(OtisComponentError::InnerSolveFailed("singular platform Jacobian"));
                }
            };
        }
        if !converged || !v1.is_finite() {
            return Err(OtisComponentError::InnerSolveFailed("platform Newton did not converge"));
        }

        let v_mid = 0.5 * (v0 + v1);
        let y1 = y0 + v_mid * dt_s;
        let y_mid = 0.5 * (y0 + y1);
        let (f_fric, df_dv, df_dy) = self.friction_force(v_mid, y_mid);

        let pit0 = (-y0).max(0.0);
        let pit1 = (-y1).max(0.0);
        let e0 = mg * y0 + 0.5 * m * v0 * v0 + 0.5 * k_pit * pit0 * pit0;
        let e1 = mg * y1 + 0.5 * m * v1 * v1 + 0.5 * k_pit * pit1 * pit1;
        let stored_change_j = e1 - e0;
        let dissipated_j = (f_fric * v_mid * dt_s).max(0.0);
        let q_heat = -dissipated_j / dt_s;

        // Exact implicit-function-theorem derivatives wrt f_rope and f_rack (identical!)
        let dv1_df = 1.0 / dr_dv1;
        let dv_mid_df = 0.5 * dv1_df;
        let dy_mid_df = 0.25 * dt_s * dv1_df;
        let dq_heat_df = -((df_dv * dv_mid_df + df_dy * dy_mid_df) * v_mid + f_fric * dv_mid_df);

        let scale_j = e0.abs().max(e1.abs()).max(1.0)
            + (f_rope * v_mid * dt_s).abs()
            + (f_rack * v_mid * dt_s).abs()
            + dissipated_j;

        Ok(PlatformEval {
            y1,
            v1,
            v_mid,
            accel: (v1 - v0) / dt_s,
            q_heat,
            stored_change_j,
            dissipated_j,
            dv_mid_df,
            dq_heat_df,
            scale_j,
        })
    }
}

impl Component for PlatformRailComponent {
    type State = PlatformRailState;
    type Error = OtisComponentError;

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
        let t_sink = inputs[2];
        new.y_m = ev.y1;
        new.v_m_s = ev.v1;
        new.accel_m_s2 = ev.accel;

        outputs[0] = ev.v_mid;
        outputs[1] = ev.v_mid;
        outputs[2] = ev.q_heat;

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

impl PortTangent for PlatformRailComponent {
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
        let df = d_inputs[0] + d_inputs[1];
        let dv = ev.dv_mid_df * df;
        d_outputs[0] = dv;
        d_outputs[1] = dv;
        d_outputs[2] = ev.dq_heat_df * df;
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
        let g = (bar_outputs[0] + bar_outputs[1]) * ev.dv_mid_df + bar_outputs[2] * ev.dq_heat_df;
        bar_inputs[0] = g;
        bar_inputs[1] = g;
        bar_inputs[2] = 0.0;
        Ok(())
    }
}

// ============================================================================
// 3. RackPawlContactComponent (toothed iron racks C + steel-on-steel arrest)
// ============================================================================

/// Accepted state of [`RackPawlContactComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct RackPawlContactState {
    /// Platform elevation tracked consistently from platform velocity [m].
    pub plat_y_m: f64,
    /// Elevation of the specific iron hook-rack tooth currently engaged by the pawls [m].
    pub engaged_tooth_y_m: Option<f64>,
    /// Signed penetration `engaged_tooth_y_m - plat_y_m` tracked directly to avoid cancellation [m].
    pub signed_penetration_m: f64,
    /// Last accepted upward arrest force exerted by the iron rack on the pawls [N].
    pub last_rack_force_n: f64,
    /// Peak rack arrest force observed over the run [N].
    pub peak_rack_force_n: f64,
    /// Maximum elastic steel-on-steel tooth penetration observed [m].
    pub max_penetration_m: f64,
}

impl RackPawlContactState {
    /// Initial disengaged state at `card.initial_height_m`.
    #[must_use]
    pub fn disengaged(card: &OtisElevatorCard) -> Self {
        Self {
            plat_y_m: card.initial_height_m,
            engaged_tooth_y_m: None,
            signed_penetration_m: 0.0,
            last_rack_force_n: 0.0,
            peak_rack_force_n: 0.0,
            max_penetration_m: 0.0,
        }
    }

    /// Elastic strain energy currently stored in pawl-tooth compression [J].
    #[must_use]
    pub fn stored_energy_j(&self, card: &OtisElevatorCard) -> f64 {
        if self.engaged_tooth_y_m.is_none() || self.signed_penetration_m <= 0.0 {
            return 0.0;
        }
        0.5 * card.rack_contact_stiffness_n_per_m
            * self.signed_penetration_m
            * self.signed_penetration_m
    }
}

/// Toothed iron hook-racks C with unilateral steel-on-steel viscoelastic arrest contact.
#[derive(Debug, Clone)]
pub struct RackPawlContactComponent {
    card: OtisElevatorCard,
    ports: [PortSpec; 3],
}

struct RackEval {
    plat_y1: f64,
    tooth_y: Option<f64>,
    signed_pen1: f64,
    f_rack: f64,
    pen1: f64,
    q_heat: f64,
    stored_change_j: f64,
    dissipated_j: f64,
    df_rack_df_plat: f64,
    dq_heat_df_plat: f64,
    scale_j: f64,
}

impl RackPawlContactComponent {
    /// Build a new iron rack-pawl contact component from the declared card.
    #[must_use]
    pub fn new(card: OtisElevatorCard) -> Self {
        let ports = [
            PortSpec::power(
                sid("platform"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                nz(1),
            )
            .expect("rack platform port"),
            PortSpec::heat(sid("heat"), PortRole::EffortIn).expect("rack heat port"),
            PortSpec::signal_in(sid("pawl_angle"), nz(1)),
        ];
        Self { card, ports }
    }

    fn evaluate(
        &self,
        old: &RackPawlContactState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<RackEval, OtisComponentError> {
        let f_plat = inputs[0]; // -v_plat_mid via bond (positive when falling!)
        let t_sink = inputs[1];
        let theta = inputs[2];
        if !(t_sink > 0.0) {
            return Err(OtisComponentError::InvalidTemperature(t_sink));
        }

        let y0 = old.plat_y_m;
        let y1 = y0 - f_plat * dt_s;
        let k_c = self.card.rack_contact_stiffness_n_per_m;
        let c_c = self.card.rack_contact_damping_n_s_per_m;
        let pitch = self.card.tooth_pitch_m;

        let u0 = old.stored_energy_j(&self.card);

        let (tooth_y, d0) = if !self.card.has_pawls {
            (None, 0.0)
        } else if let Some(ty) = old.engaged_tooth_y_m {
            let d0_cur = old.signed_penetration_m;
            let d1_cur = d0_cur + f_plat * dt_s;
            if theta < 0.85 * self.card.pawl_engage_rad && d0_cur < 0.0 && d1_cur < 0.0 {
                (None, 0.0)
            } else {
                (Some(ty), d0_cur)
            }
        } else if theta >= self.card.pawl_engage_rad {
            // Next iron hook tooth ledge strictly at or below current pawl tip elevation.
            let ty = (y0 / pitch).floor() * pitch;
            (Some(ty), ty - y0)
        } else {
            (None, 0.0)
        };

        let Some(ty) = tooth_y else {
            return Ok(RackEval {
                plat_y1: y1,
                tooth_y: None,
                signed_pen1: 0.0,
                f_rack: 0.0,
                pen1: 0.0,
                q_heat: 0.0,
                stored_change_j: -u0,
                dissipated_j: 0.0,
                df_rack_df_plat: 0.0,
                dq_heat_df_plat: 0.0,
                scale_j: u0.max(1.0),
            });
        };

        let d1 = d0 + f_plat * dt_s;
        let u1 = if d1 > 0.0 { 0.5 * k_c * d1 * d1 } else { 0.0 };
        let (f_el, df_el_dd1) = unilateral_quadratic_secant(k_c, d0, d1);
        let df_el_df_plat = df_el_dd1 * dt_s;

        let d_pos = 0.5 * (d0.max(0.0) + d1.max(0.0));
        let ddpos_df = if d1 > 0.0 { 0.5 * dt_s } else { 0.0 };
        let denom = d_pos + CONTACT_DAMP_SMOOTH_M;
        let c_eff = c_c * (d_pos / denom);
        let dc_eff_df = c_c * (CONTACT_DAMP_SMOOTH_M / (denom * denom)) * ddpos_df;

        let f_damp_raw = c_eff * f_plat;
        let df_damp_raw_df = dc_eff_df * f_plat + c_eff;

        let (f_rack, df_rack_df_plat, f_damp, dq_heat_df_plat) = if f_el + f_damp_raw >= 0.0 {
            let fr = f_el + f_damp_raw;
            let dfr = df_el_df_plat + df_damp_raw_df;
            let dqh = -(df_damp_raw_df * f_plat + f_damp_raw);
            (fr, dfr, f_damp_raw, dqh)
        } else {
            // Unilateral rebound separation clamp (f_plat < 0): contact cannot pull downward.
            let dqh = df_el_df_plat * f_plat + f_el;
            (0.0, 0.0, -f_el, dqh)
        };

        let dissipated_j = (f_damp * f_plat * dt_s).max(0.0);
        let q_heat = -dissipated_j / dt_s;
        let stored_change_j = u1 - u0;
        let scale_j = u0.abs().max(u1.abs()).max(1.0)
            + (f_rack * f_plat * dt_s).abs()
            + dissipated_j;

        Ok(RackEval {
            plat_y1: y1,
            tooth_y: Some(ty),
            signed_pen1: d1,
            f_rack,
            pen1: d1.max(0.0),
            q_heat,
            stored_change_j,
            dissipated_j,
            df_rack_df_plat,
            dq_heat_df_plat,
            scale_j,
        })
    }
}

impl Component for RackPawlContactComponent {
    type State = RackPawlContactState;
    type Error = OtisComponentError;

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
        new.plat_y_m = ev.plat_y1;
        new.engaged_tooth_y_m = ev.tooth_y;
        new.signed_penetration_m = ev.signed_pen1;
        new.last_rack_force_n = ev.f_rack;
        new.peak_rack_force_n = old.peak_rack_force_n.max(ev.f_rack);
        new.max_penetration_m = old.max_penetration_m.max(ev.pen1);

        outputs[0] = ev.f_rack;
        outputs[1] = ev.q_heat;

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

impl PortTangent for RackPawlContactComponent {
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
        d_outputs[0] = ev.df_rack_df_plat * d_inputs[0];
        d_outputs[1] = ev.dq_heat_df_plat * d_inputs[0];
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
        bar_inputs[0] =
            bar_outputs[0] * ev.df_rack_df_plat + bar_outputs[1] * ev.dq_heat_df_plat;
        bar_inputs[1] = 0.0;
        bar_inputs[2] = 0.0;
        Ok(())
    }
}

// ============================================================================
// Sealed OtisSafetySystem wrapper over fs_system::System
// ============================================================================

/// Live user/operator inputs applied between steps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OtisControls {
    /// Hoist drive command: `-1` lower, `0` stop, `1` raise.
    pub drive_command: i8,
    /// Whether stop rope U has been pulled.
    pub stop_rope_pulled: bool,
    /// Whether lifting rope G remains connected (`false` removes the rope connection).
    pub rope_intact: bool,
}

impl Default for OtisControls {
    fn default() -> Self {
        Self {
            drive_command: 0,
            stop_rope_pulled: false,
            rope_intact: true,
        }
    }
}

/// Complete physical snapshot of the convergence-architecture Otis safety elevator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OtisDynamicSnapshot {
    /// Simulation time [s].
    pub time_s: f64,
    /// Accepted `fs_system::System` steps.
    pub steps: u64,
    /// Platform elevation above pit buffer [m].
    pub platform_y_m: f64,
    /// Normalized platform position in `[0, 1]` for 3D renderers.
    pub platform_position_normalized: f64,
    /// Counterpoise normalized position when Claim 4 is present.
    pub counterpoise_position_normalized: f64,
    /// Platform vertical velocity [m/s].
    pub platform_v_m_s: f64,
    /// Platform vertical acceleration [m/s^2].
    pub platform_accel_m_s2: f64,
    /// Winding drum rope anchor elevation [m].
    pub drum_y_m: f64,
    /// Winding drum rope line velocity [m/s].
    pub drum_v_m_s: f64,
    /// Winding drum angle [rad].
    pub drum_angle_rad: f64,
    /// Cumulative hoisting motor work supplied via drive belt [J].
    pub drum_motor_work_j: f64,
    /// Physical hoist rope tension [N].
    pub rope_tension_n: f64,
    /// Whether hoist rope G is still intact.
    pub rope_intact: bool,
    /// Pawl swing angle [rad].
    pub pawl_angle_rad: f64,
    /// Normalized pawl swing `[0, 1]` (`1.0` at full rack seating).
    pub pawl_deployment_normalized: f64,
    /// Pawl angular velocity [rad/s].
    pub pawl_omega_rad_s: f64,
    /// Whether the pawls have physically entered the iron rack tooth line.
    pub pawls_engaged_in_rack: bool,
    /// Elevation of the engaged iron rack tooth ledge [m], or `NaN` when disengaged.
    pub engaged_tooth_y_m: f64,
    /// Current upward steel-on-steel arrest force exerted by the rack [N].
    pub rack_contact_force_n: f64,
    /// Peak rack arrest force recorded so far [N].
    pub peak_rack_force_n: f64,
    /// Peak upward deceleration recorded after rope cut [m/s^2].
    pub peak_arrest_decel_m_s2: f64,
    /// Total drop distance from height at rope cut [m] (`0.0` before cut).
    pub drop_distance_since_cut_m: f64,
    /// Time elapsed between rope cut and first rack contact [s] (`NaN` before arrest).
    pub time_to_pawl_engage_s: f64,
    /// Whether the platform has come to a damped arrest on the rack.
    pub arrested_on_rack: bool,
    /// First-Law cumulative energy residual reported by `fs_system::Ledger` [J].
    pub ledger_energy_residual_j: f64,
    /// Second-Law cumulative entropy generated reported by `fs_system::Ledger` [J/K].
    pub ledger_entropy_generated_j_per_k: f64,
    /// Heat absorbed by the steel-on-steel rack contact sink [J].
    pub rack_heat_j: f64,
    /// Heat absorbed by the guide-rail friction sink [J].
    pub rail_heat_j: f64,
    /// Heat absorbed by the hoist rope hysteresis + snap sink [J].
    pub rope_heat_j: f64,
    /// Heat absorbed by the pawl pivot/stop sink [J].
    pub pawl_heat_j: f64,
    /// Heat absorbed by the drum brake + drive-belt slip + journal sink [J].
    pub drum_heat_j: f64,
}

/// Sealed five-component US 31,128 Otis safety elevator stepped by [`fs_system::System`].
pub struct OtisSafetySystem {
    card: OtisElevatorCard,
    system: System,
    controls: Rc<RefCell<OtisControls>>,
    last_drum_y_m: Rc<Cell<f64>>,
    n_drum: NodeId,
    n_rope: NodeId,
    n_pawl: NodeId,
    n_plat: NodeId,
    n_rack: NodeId,
    pool: ArenaPool,
    gate: CancelGate,
    step_seq: u64,
    cut_time_s: Option<f64>,
    cut_height_m: Option<f64>,
    engage_time_s: Option<f64>,
    min_y_since_cut_m: f64,
    peak_decel_since_cut_m_s2: f64,
}

impl OtisSafetySystem {
    /// Construct and seal a new Otis safety elevator on `fs_system::System`.
    ///
    /// # Errors
    /// Returns [`OtisComponentError::InvalidCard`] if `card` fails physical validation.
    pub fn new(card: OtisElevatorCard) -> Result<Self, OtisComponentError> {
        card.validate()?;

        let controls = Rc::new(RefCell::new(OtisControls::default()));
        let init_drum = WindingDrumState::at_rest(&card);
        let init_rope = HoistRopeState::suspended_equilibrium(&card);
        let init_pawl = LeafSpringPawlState::retracted_equilibrium(&card);
        let init_plat = PlatformRailState::at_rest(&card);
        let init_rack = RackPawlContactState::disengaged(&card);
        let last_drum_y_m = Rc::new(Cell::new(init_drum.y_m));

        let mut b = SystemBuilder::new();
        let n_drum = b
            .add_with_tangent("winding_drum", WindingDrumComponent::new(card), init_drum)
            .expect("add winding_drum");
        let n_rope = b
            .add_with_tangent("hoist_rope", HoistRopeComponent::new(card), init_rope)
            .expect("add hoist_rope");
        let n_pawl = b
            .add_with_tangent("leaf_spring_pawl", LeafSpringPawlComponent::new(card), init_pawl)
            .expect("add leaf_spring_pawl");
        let n_plat = b
            .add_with_tangent("platform_rail", PlatformRailComponent::new(card), init_plat)
            .expect("add platform_rail");
        let n_rack = b
            .add_with_tangent("rack_pawl_contact", RackPawlContactComponent::new(card), init_rack)
            .expect("add rack_pawl_contact");

        let p_drum_rope = b.port(n_drum, "rope").expect("drum.rope");
        let p_drum_motor = b.port(n_drum, "motor").expect("drum.motor");
        let p_drum_heat = b.port(n_drum, "heat").expect("drum.heat");
        let p_drum_ctrl = b.port(n_drum, "control").expect("drum.control");

        let p_rope_plat = b.port(n_rope, "platform").expect("rope.platform");
        let p_rope_drum = b.port(n_rope, "drum").expect("rope.drum");
        let p_rope_heat = b.port(n_rope, "heat").expect("rope.heat");
        let p_rope_ctrl = b.port(n_rope, "control").expect("rope.control");
        let p_rope_tens = b.port(n_rope, "tension").expect("rope.tension");

        let p_pawl_work = b.port(n_pawl, "bar_work").expect("pawl.bar_work");
        let p_pawl_heat = b.port(n_pawl, "heat").expect("pawl.heat");
        let p_pawl_tens = b.port(n_pawl, "rope_tension").expect("pawl.rope_tension");
        let p_pawl_ang = b.port(n_pawl, "pawl_angle").expect("pawl.pawl_angle");

        let p_plat_rope = b.port(n_plat, "rope").expect("plat.rope");
        let p_plat_rack = b.port(n_plat, "rack").expect("plat.rack");
        let p_plat_heat = b.port(n_plat, "heat").expect("plat.heat");

        let p_rack_plat = b.port(n_rack, "platform").expect("rack.platform");
        let p_rack_heat = b.port(n_rack, "heat").expect("rack.heat");
        let p_rack_ang = b.port(n_rack, "pawl_angle").expect("rack.pawl_angle");

        // Energy-conserving mechanical power bonds
        b.bond(p_drum_rope, p_rope_drum).expect("bond drum<->rope");
        b.bond(p_rope_plat, p_plat_rope).expect("bond rope<->platform");
        b.bond(p_rack_plat, p_plat_rack).expect("bond rack<->platform");

        // Causal signal wires: rope tension -> leaf spring/pawls -> rack tooth contact
        b.signal(p_rope_tens, p_pawl_tens).expect("signal tension->pawl");
        b.signal(p_pawl_ang, p_rack_ang).expect("signal pawl->rack");

        // Named thermal dissipation sinks audited in fs_system::Ledger
        let t_amb = card.ambient_temp_k;
        b.heat_route(
            p_drum_heat,
            &[],
            Some(heat_sink("drum_ambient", t_amb).expect("drum_ambient sink")),
            RouteTemperature::Fixed(t_amb),
        )
        .expect("route drum_ambient");
        b.heat_route(
            p_rope_heat,
            &[],
            Some(heat_sink("rope_ambient", t_amb).expect("rope_ambient sink")),
            RouteTemperature::Fixed(t_amb),
        )
        .expect("route rope_ambient");
        b.heat_route(
            p_pawl_heat,
            &[],
            Some(heat_sink("pawl_ambient", t_amb).expect("pawl_ambient sink")),
            RouteTemperature::Fixed(t_amb),
        )
        .expect("route pawl_ambient");
        b.heat_route(
            p_plat_heat,
            &[],
            Some(heat_sink("rail_ambient", t_amb).expect("rail_ambient sink")),
            RouteTemperature::Fixed(t_amb),
        )
        .expect("route rail_ambient");
        b.heat_route(
            p_rack_heat,
            &[],
            Some(heat_sink("rack_ambient", t_amb).expect("rack_ambient sink")),
            RouteTemperature::Fixed(t_amb),
        )
        .expect("route rack_ambient");

        // Line-shaft steam belt motor velocity boundary + shipper/brake control boundary
        // (respects US 31,128 lower/upper shaft limit stops and Claim 3 brake interlock).
        {
            let ctrl = Rc::clone(&controls);
            let drum_y = Rc::clone(&last_drum_y_m);
            let drive_speed = card.drum_drive_speed_m_s;
            let shaft_h = card.shaft_height_m;
            b.boundary(
                p_drum_motor,
                Box::new(move |_t0, _dt, out| {
                    let c = ctrl.borrow();
                    let y = drum_y.get();
                    let hit_upper =
                        c.drive_command > 0 && y >= UPPER_LIMIT_NORMALIZED * shaft_h;
                    let hit_lower =
                        c.drive_command < 0 && y <= LOWER_LIMIT_NORMALIZED * shaft_h;
                    let active =
                        !c.stop_rope_pulled && c.drive_command != 0 && !hit_upper && !hit_lower;
                    out[0] = if active {
                        f64::from(c.drive_command) * drive_speed
                    } else {
                        0.0
                    };
                }),
            )
            .expect("boundary drum.motor");
        }
        {
            let ctrl = Rc::clone(&controls);
            let drum_y = Rc::clone(&last_drum_y_m);
            let has_brake = card.has_brake_interlock;
            let shaft_h = card.shaft_height_m;
            b.boundary(
                p_drum_ctrl,
                Box::new(move |_t0, _dt, out| {
                    let c = ctrl.borrow();
                    let y = drum_y.get();
                    let hit_upper =
                        c.drive_command > 0 && y >= UPPER_LIMIT_NORMALIZED * shaft_h;
                    let hit_lower =
                        c.drive_command < 0 && y <= LOWER_LIMIT_NORMALIZED * shaft_h;
                    let active =
                        !c.stop_rope_pulled && c.drive_command != 0 && !hit_upper && !hit_lower;
                    if active {
                        out[0] = 1.0; // Straight or cross drive belt engaged
                        out[1] = 0.0; // Brake shoe Z lifted
                    } else {
                        out[0] = 0.0; // Belts shifted to loose pulleys
                        out[1] = if has_brake { 1.0 } else { 0.0 }; // Claim 3 brake interlock
                    }
                }),
            )
            .expect("boundary drum.control");
        }
        {
            let ctrl = Rc::clone(&controls);
            b.boundary(
                p_rope_ctrl,
                Box::new(move |_t0, _dt, out| {
                    out[0] = if ctrl.borrow().rope_intact { 1.0 } else { 0.0 };
                }),
            )
            .expect("boundary rope.control");
        }
        b.boundary(p_pawl_work, Box::new(|_t0, _dt, out| out[0] = 1.0))
            .expect("boundary pawl.bar_work");

        let mut system = b.seal().expect("seal OtisSafetySystem");
        let mut solve_cfg = SolveConfig::default();
        solve_cfg.max_iterations = 48;
        system.set_config(solve_cfg);

        Ok(Self {
            card,
            system,
            controls,
            last_drum_y_m,
            n_drum,
            n_rope,
            n_pawl,
            n_plat,
            n_rack,
            pool: ArenaPool::new(ArenaConfig::default()),
            gate: CancelGate::new_clock_free(),
            step_seq: 0,
            cut_time_s: None,
            cut_height_m: None,
            engage_time_s: None,
            min_y_since_cut_m: card.initial_height_m,
            peak_decel_since_cut_m_s2: 0.0,
        })
    }

    /// Declared mechanical card.
    #[must_use]
    pub const fn card(&self) -> &OtisElevatorCard {
        &self.card
    }

    /// Number of sealed `Component`s in the graph (5).
    #[must_use]
    pub fn component_count(&self) -> usize {
        self.system.ledger().nodes.len()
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

    /// Set hoist drive command (`-1` lower, `0` stop, `1` raise).
    pub fn set_drive(&mut self, command: i8) {
        self.controls.borrow_mut().drive_command = command.clamp(-1, 1);
    }

    /// Pull or release stop rope U.
    pub fn set_stop_rope(&mut self, pulled: bool) {
        self.controls.borrow_mut().stop_rope_pulled = pulled;
    }

    /// Cut lifting rope G at the current simulation time.
    ///
    /// This only severs the hoist rope connection — pawl deployment, rack tooth
    /// engagement, and platform arrest emerge strictly from leaf-spring and
    /// contact dynamics.
    pub fn cut_rope(&mut self) {
        let mut ctrl = self.controls.borrow_mut();
        if ctrl.rope_intact {
            ctrl.rope_intact = false;
            self.cut_time_s = Some(self.system.time_s());
            let y = self.platform_state().y_m;
            self.cut_height_m = Some(y);
            self.min_y_since_cut_m = y;
            self.peak_decel_since_cut_m_s2 = 0.0;
        }
    }

    /// Read accepted winding-drum state.
    #[must_use]
    pub fn drum_state(&self) -> &WindingDrumState {
        self.system
            .state::<WindingDrumState>(self.n_drum)
            .expect("winding_drum state")
    }

    /// Read accepted hoist-rope state.
    #[must_use]
    pub fn rope_state(&self) -> &HoistRopeState {
        self.system
            .state::<HoistRopeState>(self.n_rope)
            .expect("hoist_rope state")
    }

    /// Read accepted leaf-spring / pawl state.
    #[must_use]
    pub fn pawl_state(&self) -> &LeafSpringPawlState {
        self.system
            .state::<LeafSpringPawlState>(self.n_pawl)
            .expect("leaf_spring_pawl state")
    }

    /// Read accepted platform-on-rails state.
    #[must_use]
    pub fn platform_state(&self) -> &PlatformRailState {
        self.system
            .state::<PlatformRailState>(self.n_plat)
            .expect("platform_rail state")
    }

    /// Read accepted iron rack-pawl contact state.
    #[must_use]
    pub fn rack_state(&self) -> &RackPawlContactState {
        self.system
            .state::<RackPawlContactState>(self.n_rack)
            .expect("rack_pawl_contact state")
    }

    /// Advance the sealed `fs_system::System` by one step `dt_s` [s].
    ///
    /// # Errors
    /// Propagates any [`SystemError`] from `fs_system::System::step`.
    pub fn step(&mut self, dt_s: f64) -> Result<StepReport, SystemError> {
        let key = StreamKey {
            seed: 0x0715_1861,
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
        self.last_drum_y_m.set(self.drum_state().y_m);

        if self.cut_time_s.is_some() {
            let (plat_y, plat_accel) = {
                let plat = self.platform_state();
                (plat.y_m, plat.accel_m_s2)
            };
            self.min_y_since_cut_m = self.min_y_since_cut_m.min(plat_y);
            if plat_accel > self.peak_decel_since_cut_m_s2 {
                self.peak_decel_since_cut_m_s2 = plat_accel;
            }
            if self.engage_time_s.is_none() && self.rack_state().engaged_tooth_y_m.is_some() {
                self.engage_time_s = Some(self.system.time_s());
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

    /// Capture a complete telemetry snapshot from the accepted states and ledger.
    #[must_use]
    pub fn snapshot(&self) -> OtisDynamicSnapshot {
        let drum = self.drum_state();
        let rope = self.rope_state();
        let pawl = self.pawl_state();
        let plat = self.platform_state();
        let rack = self.rack_state();
        let ledger = self.system.ledger();
        let y_norm = (plat.y_m / self.card.shaft_height_m).clamp(0.0, 1.0);
        let cp_norm = if self.card.has_counterpoise {
            ((self.card.shaft_height_m - drum.y_m) / self.card.shaft_height_m).clamp(0.0, 1.0)
        } else {
            y_norm
        };
        let drop_m = self
            .cut_height_m
            .map_or(0.0, |y0| (y0 - self.min_y_since_cut_m).max(0.0));
        let t_eng = match (self.cut_time_s, self.engage_time_s) {
            (Some(tc), Some(te)) => (te - tc).max(0.0),
            _ => f64::NAN,
        };
        let arrested = !rope.rope_intact
            && rack.engaged_tooth_y_m.is_some()
            && rack.last_rack_force_n > 0.5 * self.card.total_mass_kg() * self.card.gravity_m_s2
            && plat.v_m_s.abs() < 0.05;

        OtisDynamicSnapshot {
            time_s: self.system.time_s(),
            steps: ledger.steps,
            platform_y_m: plat.y_m,
            platform_position_normalized: y_norm,
            counterpoise_position_normalized: cp_norm,
            platform_v_m_s: plat.v_m_s,
            platform_accel_m_s2: plat.accel_m_s2,
            drum_y_m: drum.y_m,
            drum_v_m_s: drum.v_m_s,
            drum_angle_rad: drum.y_m / self.card.drum_radius_m,
            drum_motor_work_j: drum.cumulative_motor_work_j,
            rope_tension_n: rope.last_tension_n,
            rope_intact: rope.rope_intact,
            pawl_angle_rad: pawl.theta_rad,
            pawl_deployment_normalized: (pawl.theta_rad / self.card.pawl_max_rad).clamp(0.0, 1.0),
            pawl_omega_rad_s: pawl.omega_rad_s,
            pawls_engaged_in_rack: rack.engaged_tooth_y_m.is_some(),
            engaged_tooth_y_m: rack.engaged_tooth_y_m.unwrap_or(f64::NAN),
            rack_contact_force_n: rack.last_rack_force_n,
            peak_rack_force_n: rack.peak_rack_force_n,
            peak_arrest_decel_m_s2: self.peak_decel_since_cut_m_s2,
            drop_distance_since_cut_m: drop_m,
            time_to_pawl_engage_s: t_eng,
            arrested_on_rack: arrested,
            ledger_energy_residual_j: ledger.energy_residual_j(),
            ledger_entropy_generated_j_per_k: ledger.entropy_generated_j_per_k(),
            rack_heat_j: self.sink_heat_j("rack_ambient"),
            rail_heat_j: self.sink_heat_j("rail_ambient"),
            rope_heat_j: self.sink_heat_j("rope_ambient"),
            pawl_heat_j: self.sink_heat_j("pawl_ambient"),
            drum_heat_j: self.sink_heat_j("drum_ambient"),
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
            seed: 42,
            kernel_id: 7,
            tile: 0,
            iteration: 0,
        };
        pool.scope(|arena| {
            let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            f(&cx);
        });
    }

    #[test]
    fn all_five_otis_components_pass_fs_ports_conformance_and_tangents() {
        let card = OtisElevatorCard::nominal_1861_freight();
        with_cx(|cx| {
            // 0. WindingDrumComponent (interior belt + brake operating point + full-load check)
            let drum = WindingDrumComponent::new(card);
            let drum_s0 = WindingDrumState {
                y_m: 6.0,
                v_m_s: 0.45,
                last_belt_force_n: 0.0,
                last_brake_force_n: 0.0,
                cumulative_motor_work_j: 0.0,
            };
            let drum_stale = WindingDrumState::at_rest(&card);
            // Moderate load keeps check_port_tangent's uniform step = scale*eps^(1/3) small
            // relative to dimensionless control inputs [0,1] (eliminating cubic O(h^2) FD bias).
            let drum_in = [400.0, 0.60, AMBIENT_TEMP_K, 0.7, 0.25];
            let drum_case = Case {
                state: &drum_s0,
                stale: &drum_stale,
                dt_s: DEFAULT_SUBSTEP_S,
                inputs: &drum_in,
            };
            check_component(&drum, &drum_case, cx).expect("WindingDrumComponent conformance");
            check_port_tangent(&drum, &drum_case, 1.0e-5, 1.0e-7, cx)
                .expect("WindingDrumComponent PortTangent");
            let drum_in_full = [5_800.0, 0.60, AMBIENT_TEMP_K, 1.0, 0.0];
            let drum_case_full = Case {
                state: &drum_s0,
                stale: &drum_stale,
                dt_s: DEFAULT_SUBSTEP_S,
                inputs: &drum_in_full,
            };
            check_component(&drum, &drum_case_full, cx)
                .expect("WindingDrumComponent full-load conformance");

            // 1. HoistRopeComponent (taut operating point)
            let rope = HoistRopeComponent::new(card);
            let rope_s0 = HoistRopeState::suspended_equilibrium(&card);
            let mut rope_stale = rope_s0.clone();
            rope_stale.drum_y_m += 0.05;
            let rope_in = [-0.2, 0.6, AMBIENT_TEMP_K, 1.0];
            let rope_case = Case {
                state: &rope_s0,
                stale: &rope_stale,
                dt_s: DEFAULT_SUBSTEP_S,
                inputs: &rope_in,
            };
            check_component(&rope, &rope_case, cx).expect("HoistRopeComponent conformance");
            check_port_tangent(&rope, &rope_case, 1.0e-5, 1.0e-7, cx)
                .expect("HoistRopeComponent PortTangent");

            // 1. LeafSpringPawlComponent (mid-deployment operating point)
            let pawl = LeafSpringPawlComponent::new(card);
            let pawl_s0 = LeafSpringPawlState {
                theta_rad: 0.15,
                omega_rad_s: 12.0,
            };
            let pawl_stale = LeafSpringPawlState {
                theta_rad: 0.0,
                omega_rad_s: 0.0,
            };
            let pawl_in = [1.0, AMBIENT_TEMP_K, 250.0];
            let pawl_case = Case {
                state: &pawl_s0,
                stale: &pawl_stale,
                dt_s: DEFAULT_SUBSTEP_S,
                inputs: &pawl_in,
            };
            check_component(&pawl, &pawl_case, cx).expect("LeafSpringPawlComponent conformance");
            check_port_tangent(&pawl, &pawl_case, 1.0e-5, 1.0e-7, cx)
                .expect("LeafSpringPawlComponent PortTangent");

            // 2. PlatformRailComponent (descending under load)
            let plat = PlatformRailComponent::new(card);
            assert_eq!(plat.rail_axis(), [0.0, 1.0, 0.0]);
            let plat_s0 = PlatformRailState {
                y_m: 5.5,
                v_m_s: -0.8,
                accel_m_s2: 0.0,
            };
            let plat_stale = PlatformRailState::at_rest(&card);
            let plat_in = [1_500.0, 3_000.0, AMBIENT_TEMP_K];
            let plat_case = Case {
                state: &plat_s0,
                stale: &plat_stale,
                dt_s: DEFAULT_SUBSTEP_S,
                inputs: &plat_in,
            };
            check_component(&plat, &plat_case, cx).expect("PlatformRailComponent conformance");
            check_port_tangent(&plat, &plat_case, 1.0e-5, 1.0e-7, cx)
                .expect("PlatformRailComponent PortTangent");

            // 3. RackPawlContactComponent (engaged and compressing iron tooth)
            let rack = RackPawlContactComponent::new(card);
            let rack_s0 = RackPawlContactState {
                plat_y_m: 5.998,
                engaged_tooth_y_m: Some(6.000),
                signed_penetration_m: 0.002,
                last_rack_force_n: 16_000.0,
                peak_rack_force_n: 16_000.0,
                max_penetration_m: 0.002,
            };
            let rack_stale = RackPawlContactState::disengaged(&card);
            let rack_in = [0.6, AMBIENT_TEMP_K, 0.42];
            let rack_case = Case {
                state: &rack_s0,
                stale: &rack_stale,
                dt_s: DEFAULT_SUBSTEP_S,
                inputs: &rack_in,
            };
            check_component(&rack, &rack_case, cx).expect("RackPawlContactComponent conformance");
            check_port_tangent(&rack, &rack_case, 1.0e-5, 1.0e-7, cx)
                .expect("RackPawlContactComponent PortTangent");
        });
    }

    #[test]
    fn cut_rope_emerges_pawl_engagement_drop_distance_deceleration_and_load_against_hand_calc() {
        let card = OtisElevatorCard::nominal_1861_freight();
        let mut sys = OtisSafetySystem::new(card).expect("build nominal Otis");
        assert_eq!(sys.component_count(), 5);
        assert_eq!(sys.plan_shape(), (1, 1));

        // Hold briefly suspended: pawls stay retracted, zero rack force.
        sys.advance(0.02, DEFAULT_SUBSTEP_S).expect("suspended hold");
        let pre = sys.snapshot();
        assert!(!pre.pawls_engaged_in_rack, "pawls must remain retracted while rope is taut");
        assert!(pre.pawl_angle_rad <= 0.01);
        assert_eq!(pre.rack_contact_force_n, 0.0);
        assert!(
            (pre.rope_tension_n - card.total_mass_kg() * card.gravity_m_s2).abs() < 25.0,
            "taut rope holds platform weight: {} N",
            pre.rope_tension_n
        );

        // Cut the rope — nothing else is scripted.
        sys.cut_rope();
        sys.advance(0.35, DEFAULT_SUBSTEP_S).expect("post-cut arrest");
        let post = sys.snapshot();

        assert!(post.pawls_engaged_in_rack, "leaf spring must swing pawls into iron rack");
        assert!(post.arrested_on_rack, "steel-on-steel rack contact must arrest platform");
        assert!(
            (post.rack_contact_force_n - card.total_mass_kg() * card.gravity_m_s2).abs() < 150.0,
            "settled rack supports full platform weight: {} N",
            post.rack_contact_force_n
        );

        // Hand calculation 1: Pawl engagement time from leaf-spring torque & inertia.
        // tau(theta) = tau_0 - k_theta * theta, average over [0, theta_engage] is tau_avg.
        let tau_0 = card.leaf_spring_preload_torque_nm();
        let k_th = card.leaf_spring_torsional_stiffness();
        let tau_avg = tau_0 - 0.5 * k_th * card.pawl_engage_rad;
        let t_eng_hand =
            (2.0 * card.pawl_effective_inertia_kg_m2 * card.pawl_engage_rad / tau_avg).sqrt();
        assert!(
            (post.time_to_pawl_engage_s - t_eng_hand).abs() / t_eng_hand < 0.25,
            "emergent engagement time {:.4} s vs hand calc {:.4} s",
            post.time_to_pawl_engage_s,
            t_eng_hand
        );

        // Hand calculation 2: Drop distance before arrest.
        // Initial height 6.025 m, tooth ledge at 6.000 m -> 25 mm clearance + elastic tooth deflection.
        let m = card.total_mass_kg();
        let a_fall = card.gravity_m_s2
            - (card.rail_friction_mu * card.guide_normal_force_n) / m;
        let dy_clear = 0.025; // 6.025 m -> 6.000 m tooth ledge
        let v_impact_hand = (2.0 * a_fall * dy_clear).sqrt();
        let omega_n = (card.rack_contact_stiffness_n_per_m / m).sqrt();
        let zeta = card.rack_contact_damping_n_s_per_m / (2.0 * m * omega_n);
        let d_eq = m * card.gravity_m_s2 / card.rack_contact_stiffness_n_per_m;
        // Damped peak overshoot factor exp(-zeta * pi / (2 * sqrt(1 - zeta^2)))
        let damp_factor = (-zeta * core::f64::consts::FRAC_PI_2 / (1.0 - zeta * zeta).sqrt()).exp();
        let d_peak_hand = d_eq + (v_impact_hand / omega_n) * damp_factor;
        let dy_drop_hand = dy_clear + d_peak_hand;
        assert!(
            (post.drop_distance_since_cut_m - dy_drop_hand).abs() < 0.004,
            "emergent drop {:.4} m vs hand calc {:.4} m",
            post.drop_distance_since_cut_m,
            dy_drop_hand
        );

        // Hand calculation 3: Peak pawl load and peak deceleration from viscoelastic arrest.
        let f_peak_undamped = m * card.gravity_m_s2 + (card.rack_contact_stiffness_n_per_m * m).sqrt() * v_impact_hand;
        assert!(
            post.peak_rack_force_n > 0.45 * f_peak_undamped
                && post.peak_rack_force_n < 1.25 * f_peak_undamped,
            "emergent peak pawl load {:.0} N vs viscoelastic scale {:.0} N",
            post.peak_rack_force_n,
            f_peak_undamped
        );
        let a_peak_expected = (post.peak_rack_force_n - m * card.gravity_m_s2) / m;
        assert!(
            (post.peak_arrest_decel_m_s2 - a_peak_expected).abs() / a_peak_expected < 0.12,
            "emergent peak decel {:.1} m/s^2 vs F_peak/m - g = {:.1} m/s^2",
            post.peak_arrest_decel_m_s2,
            a_peak_expected
        );

        // Parametric emergence verification:
        // (a) 4x heavier pawl inertia must ~double engagement time!
        let mut heavy_pawl = card;
        heavy_pawl.pawl_effective_inertia_kg_m2 *= 4.0;
        let mut sys_heavy = OtisSafetySystem::new(heavy_pawl).expect("heavy pawl Otis");
        sys_heavy.cut_rope();
        sys_heavy.advance(0.35, DEFAULT_SUBSTEP_S).expect("heavy pawl arrest");
        let ratio_t = sys_heavy.snapshot().time_to_pawl_engage_s / post.time_to_pawl_engage_s;
        assert!(
            (ratio_t - 2.0).abs() < 0.25,
            "4x pawl inertia must ~double engagement time: ratio = {ratio_t:.3}"
        );

        // (b) Larger tooth pitch (120 mm vs 50 mm from 6.09 m) increases drop & impact load!
        let mut coarse_rack = card;
        coarse_rack.tooth_pitch_m = 0.120;
        coarse_rack.initial_height_m = 6.090; // 90 mm above 6.000 m tooth ledge
        let mut sys_coarse = OtisSafetySystem::new(coarse_rack).expect("coarse rack Otis");
        sys_coarse.cut_rope();
        sys_coarse.advance(0.40, DEFAULT_SUBSTEP_S).expect("coarse rack arrest");
        let snap_coarse = sys_coarse.snapshot();
        assert!(
            snap_coarse.drop_distance_since_cut_m > post.drop_distance_since_cut_m + 0.055,
            "coarser tooth pitch must increase drop distance: {:.4} m vs {:.4} m",
            snap_coarse.drop_distance_since_cut_m,
            post.drop_distance_since_cut_m
        );
        assert!(
            snap_coarse.peak_rack_force_n > post.peak_rack_force_n * 1.4,
            "longer free-fall before tooth impact must raise peak pawl load: {:.0} N vs {:.0} N",
            snap_coarse.peak_rack_force_n,
            post.peak_rack_force_n
        );
    }

    #[test]
    fn removing_pawls_or_leaf_spring_yields_emergent_free_fall_at_g_minus_rail_friction() {
        // Counterfactual 1: Assembly edit removing the pawls (has_pawls = false).
        let mut no_pawls = OtisElevatorCard::nominal_1861_freight();
        no_pawls.has_pawls = false;
        no_pawls.rail_viscous_n_s_per_m = 0.0; // Pure Coulomb rail friction for exact hand check
        let mut sys_np = OtisSafetySystem::new(no_pawls).expect("no-pawls Otis");
        sys_np.cut_rope();
        let t_fall = 0.50;
        sys_np.advance(t_fall, DEFAULT_SUBSTEP_S).expect("no-pawls fall");
        let snap_np = sys_np.snapshot();

        let m = no_pawls.total_mass_kg();
        let a_expected =
            no_pawls.gravity_m_s2 - (no_pawls.rail_friction_mu * no_pawls.guide_normal_force_n) / m;
        let dy_expected = 0.5 * a_expected * t_fall * t_fall;
        let v_expected = -a_expected * t_fall;

        assert!(!snap_np.pawls_engaged_in_rack);
        assert_eq!(snap_np.rack_contact_force_n, 0.0);
        assert!(
            (snap_np.drop_distance_since_cut_m - dy_expected).abs() / dy_expected < 0.01,
            "no-pawls drop {:.4} m vs g-minus-friction hand calc {:.4} m",
            snap_np.drop_distance_since_cut_m,
            dy_expected
        );
        assert!(
            (snap_np.platform_v_m_s - v_expected).abs() / v_expected.abs() < 0.01,
            "no-pawls velocity {:.4} m/s vs {:.4} m/s",
            snap_np.platform_v_m_s,
            v_expected
        );

        // Counterfactual 2: Assembly edit removing the leaf spring (has_leaf_spring = false).
        // Pawls remain physically present, but without the leaf spring nothing swings them out!
        let mut no_spring = OtisElevatorCard::nominal_1861_freight();
        no_spring.has_leaf_spring = false;
        no_spring.rail_viscous_n_s_per_m = 0.0;
        let mut sys_ns = OtisSafetySystem::new(no_spring).expect("no-spring Otis");
        sys_ns.cut_rope();
        sys_ns.advance(t_fall, DEFAULT_SUBSTEP_S).expect("no-spring fall");
        let snap_ns = sys_ns.snapshot();

        assert!(
            !snap_ns.pawls_engaged_in_rack,
            "without leaf spring, pawls must not swing into rack"
        );
        assert!(
            (snap_ns.drop_distance_since_cut_m - dy_expected).abs() / dy_expected < 0.01,
            "no-spring drop {:.4} m vs free fall {:.4} m",
            snap_ns.drop_distance_since_cut_m,
            dy_expected
        );
    }

    #[test]
    fn energy_at_arrest_closes_first_and_second_laws_in_system_ledger() {
        let card = OtisElevatorCard::nominal_1861_freight();
        let mut sys = OtisSafetySystem::new(card).expect("build Otis for ledger test");

        // 1. Hoist upward for 0.25 s (external motor work enters via rope.drum power boundary).
        sys.set_drive(1);
        sys.advance(0.25, DEFAULT_SUBSTEP_S).expect("raise phase");
        // 2. Stop drum with Claim 3 brake interlock for 0.05 s.
        sys.set_drive(0);
        sys.advance(0.05, DEFAULT_SUBSTEP_S).expect("stop phase");
        let e_plat_before_cut = sys.platform_state().stored_energy_j(&card);
        let e_rope_before_cut = sys.rope_state().stored_energy_j(&card);
        let q_rack_before_cut = sys.snapshot().rack_heat_j;
        let q_rail_before_cut = sys.snapshot().rail_heat_j;

        // 3. Cut lifting rope G and let platform fall, engage pawls, impact rack, and damp to rest.
        sys.cut_rope();
        sys.advance(0.40, DEFAULT_SUBSTEP_S).expect("arrest & settle phase");
        let snap = sys.snapshot();
        let ledger = sys.ledger();

        assert!(snap.arrested_on_rack, "platform must be arrested on iron rack");
        assert!(
            ledger.energy_residual_j().abs() < 1.0e-8,
            "First-Law energy balance must close tightly across hoist + rope snap + arrest: {} J",
            ledger.energy_residual_j()
        );
        assert!(
            ledger.entropy_generated_j_per_k() > 0.1,
            "Second-Law entropy must be strictly positive from contact/friction/snap dissipation: {} J/K",
            ledger.entropy_generated_j_per_k()
        );

        // Verify exact physical energy conversion from rope cut to arrest:
        // Lost platform mechanical energy (ΔPE + ΔKE) == rack elastic strain + rack impact heat + rail friction heat.
        let d_me_plat = e_plat_before_cut - sys.platform_state().stored_energy_j(&card);
        let u_rack_final = sys.rack_state().stored_energy_j(&card);
        let dq_rack = snap.rack_heat_j - q_rack_before_cut;
        let dq_rail = snap.rail_heat_j - q_rail_before_cut;
        assert!(
            dq_rack > 50.0,
            "arrest must convert drop kinetic energy into steel-on-steel rack impact heat: {dq_rack:.2} J"
        );
        assert!(
            snap.rope_heat_j >= e_rope_before_cut - 1.0e-3,
            "severed rope elastic energy ({e_rope_before_cut:.2} J) must appear in rope_ambient heat ({:.2} J)",
            snap.rope_heat_j
        );
        let arrest_budget_gap = (d_me_plat - (u_rack_final + dq_rack + dq_rail)).abs();
        assert!(
            arrest_budget_gap < 1.0e-6,
            "platform Δ(PE+KE) ({d_me_plat:.6} J) must match rack strain ({u_rack_final:.6} J) + rack heat ({dq_rack:.6} J) + rail heat ({dq_rail:.6} J), gap={arrest_budget_gap:e}"
        );
    }

    #[test]
    fn pit_buffer_catches_free_falling_platform_without_clamping_or_ledger_leak() {
        let mut card = OtisElevatorCard::nominal_1861_freight();
        card.has_pawls = false;
        card.initial_height_m = 0.25; // Short drop right onto the pit buffer
        let mut sys = OtisSafetySystem::new(card).expect("pit buffer Otis");
        sys.cut_rope();
        sys.advance(0.60, DEFAULT_SUBSTEP_S).expect("pit buffer catch");
        let snap = sys.snapshot();
        // Platform settles slightly below y=0 by static buffer compression mg/k_pit (~2.9 mm), never clamped!
        let expected_y = -(card.total_mass_kg() * card.gravity_m_s2) / card.pit_buffer_stiffness_n_per_m;
        assert!(
            (snap.platform_y_m - expected_y).abs() < 2.0e-3,
            "pit buffer settled at {:.5} m vs static compression {:.5} m",
            snap.platform_y_m,
            expected_y
        );
        assert!(
            snap.ledger_energy_residual_j.abs() < 1.0e-8,
            "pit buffer impact First-Law residual: {} J",
            snap.ledger_energy_residual_j
        );
        assert!(snap.rail_heat_j > 100.0, "pit buffer damping dissipated fall energy into heat");
    }

    #[test]
    fn claim_3_brake_removal_and_claim_4_counterpoise_emerge_from_drum_dynamics() {
        // Claim 3 counterfactual: removing stop-brake shoe Z while stopped causes emergent
        // gravitational runaway descent (NOT a prescribed velocity!) matching exact Atwood accel:
        // a_runaway = ((m_plat - m_cp) * g - F_rail_coul) / (m_plat + m_cp + I_drum / R^2).
        let mut no_brake_cp = OtisElevatorCard::nominal_1861_freight();
        no_brake_cp.has_brake_interlock = false;
        no_brake_cp.has_counterpoise = true;
        no_brake_cp.rail_viscous_n_s_per_m = 0.0;
        no_brake_cp.drum_bearing_viscous_n_s_per_m = 0.0;

        let mut no_brake_no_cp_pawls = no_brake_cp;
        no_brake_no_cp_pawls.has_counterpoise = false;

        let mut no_brake_no_cp_free = no_brake_no_cp_pawls;
        no_brake_no_cp_free.has_pawls = false;

        let mut with_brake = OtisElevatorCard::nominal_1861_freight();
        with_brake.has_brake_interlock = true;

        let mut sys_brk = OtisSafetySystem::new(with_brake).expect("with brake");
        let mut sys_run_cp = OtisSafetySystem::new(no_brake_cp).expect("no brake with cp");
        let mut sys_run_catch =
            OtisSafetySystem::new(no_brake_no_cp_pawls).expect("no brake no cp with pawls");
        let mut sys_run_nocp =
            OtisSafetySystem::new(no_brake_no_cp_free).expect("no brake no cp free");

        let t_run = 0.40;
        sys_brk.advance(t_run, DEFAULT_SUBSTEP_S).expect("brake hold");
        sys_run_cp.advance(t_run, DEFAULT_SUBSTEP_S).expect("runaway with cp");
        sys_run_catch
            .advance(t_run, DEFAULT_SUBSTEP_S)
            .expect("runaway auto-catch");
        sys_run_nocp
            .advance(t_run, DEFAULT_SUBSTEP_S)
            .expect("runaway without cp");

        let s_brk = sys_brk.snapshot();
        let s_cp = sys_run_cp.snapshot();
        let s_catch = sys_run_catch.snapshot();
        let s_nocp = sys_run_nocp.snapshot();

        // With Claim 3 brake interlock, platform remains firmly held (< 1 mm creep).
        assert!(
            (s_brk.platform_y_m - with_brake.initial_height_m).abs() < 1.0e-3,
            "Claim 3 brake must hold stopped platform: dy = {:.6} m",
            s_brk.platform_y_m - with_brake.initial_height_m
        );

        // Emergent Claim 1 + 3 + 4 interaction: without brake AND without counterpoise,
        // the light drum (60 kg) accelerates fast enough that rope tension drops below the
        // 1200 N leaf-spring preload, AUTOMATICALLY firing Claim 1 pawls to arrest the runaway
        // even though the hoist rope is still intact!
        assert!(
            s_catch.rope_intact && s_catch.pawls_engaged_in_rack && s_catch.platform_v_m_s.abs() < 0.05,
            "slackening rope during uncounterpoised runaway must emergently trip Claim 1 pawls: engaged={}, v={:.4}",
            s_catch.pawls_engaged_in_rack,
            s_catch.platform_v_m_s
        );
        assert!(s_catch.ledger_energy_residual_j.abs() < 1.0e-8);

        // Without Claim 3 brake, counterpoised runaway (T_rope ~ 3344 N > 1200 N) and
        // uncounterpoised pawl-less runaway match exact closed-form Atwood acceleration!
        let m_p = no_brake_cp.total_mass_kg();
        let m_d = no_brake_cp.drum_reflected_inertia_kg();
        let m_c = no_brake_cp.counterpoise_mass_kg;
        let g = no_brake_cp.gravity_m_s2;
        let f_rail = no_brake_cp.rail_friction_mu * no_brake_cp.guide_normal_force_n;

        let a_cp_hand = ((m_p - m_c) * g - f_rail) / (m_p + m_d + m_c);
        let a_nocp_hand = (m_p * g - f_rail) / (m_p + m_d);
        let v_cp_hand = -a_cp_hand * t_run;
        let v_nocp_hand = -a_nocp_hand * t_run;

        assert!(
            (s_cp.platform_v_m_s - v_cp_hand).abs() / v_cp_hand.abs() < 0.03,
            "Claim 3 runaway w/ counterpoise v={:.4} m/s vs Atwood hand calc {:.4} m/s",
            s_cp.platform_v_m_s,
            v_cp_hand
        );
        assert!(
            (s_nocp.platform_v_m_s - v_nocp_hand).abs() / v_nocp_hand.abs() < 0.03,
            "Claim 3 runaway w/o counterpoise v={:.4} m/s vs Atwood hand calc {:.4} m/s",
            s_nocp.platform_v_m_s,
            v_nocp_hand
        );
        assert!(
            s_nocp.platform_v_m_s < s_cp.platform_v_m_s * 1.5,
            "uncounterpoised runaway ({:.3} m/s) must be substantially faster than counterpoised ({:.3} m/s)",
            s_nocp.platform_v_m_s,
            s_cp.platform_v_m_s
        );
        assert!(s_cp.ledger_energy_residual_j.abs() < 1.0e-8);
        assert!(s_nocp.ledger_energy_residual_j.abs() < 1.0e-8);

        // Claim 4 hoisting work check: opposite-wound counterpoise must physically reduce
        // steam motor work while lifting, yet leave full platform weight on safety rope G!
        let mut hoist_cp = OtisSafetySystem::new(OtisElevatorCard::nominal_1861_freight()).expect("hoist cp");
        let mut no_cp_card = OtisElevatorCard::nominal_1861_freight();
        no_cp_card.has_counterpoise = false;
        let mut hoist_nocp = OtisSafetySystem::new(no_cp_card).expect("hoist nocp");

        hoist_cp.set_drive(1);
        hoist_nocp.set_drive(1);
        hoist_cp.advance(0.60, DEFAULT_SUBSTEP_S).expect("raise with cp");
        hoist_nocp.advance(0.60, DEFAULT_SUBSTEP_S).expect("raise without cp");
        let h_cp = hoist_cp.snapshot();
        let h_nocp = hoist_nocp.snapshot();

        assert!(
            h_cp.drum_motor_work_j < h_nocp.drum_motor_work_j * 0.72,
            "Claim 4 counterpoise must cut hoist motor work: {:.1} J vs {:.1} J",
            h_cp.drum_motor_work_j,
            h_nocp.drum_motor_work_j
        );
        assert!(
            (h_cp.rope_tension_n - h_nocp.rope_tension_n).abs() < 250.0,
            "Claim 4 counterpoise must not relieve rope G tension on safety bar F: {:.1} N vs {:.1} N",
            h_cp.rope_tension_n,
            h_nocp.rope_tension_n
        );
        assert!(h_cp.ledger_energy_residual_j.abs() < 1.0e-8);
        assert!(h_nocp.ledger_energy_residual_j.abs() < 1.0e-8);
    }
}
