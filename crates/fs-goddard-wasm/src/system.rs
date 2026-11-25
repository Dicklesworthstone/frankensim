//! Convergence-architecture variable-mass Goddard liquid-rocket flight system.
//!
//! Composes a choked calorically-perfect de Laval nozzle thruster (calling
//! `fs_mbd::goddard::step_goddard_rocket`) with a variable-mass vertical rocket
//! airframe (gravity, altitude-varying exponential atmosphere drag, and elastic–
//! dissipative launch-pad contact) as two independently conformant
//! [`fs_ports::component::Component`]s with exact [`PortTangent`]s stepped
//! atomically by [`fs_system::System`] under a persistent [`fs_exec::CancelGate`],
//! [`fs_alloc::ArenaPool`], and [`fs_system::Ledger`] (bead
//! `frankensim-rc-1109-root-3gc12.13.4`):
//!
//! 0. `nozzle_thruster` ([`GoddardNozzleThrusterComponent`], `Class::Smooth` +
//!    [`PortTangent`]): stores propellant chemical stagnation enthalpy
//!    `m_prop * c_p * T_c`, computes real choked mass flow and altitude-varying
//!    pressure/momentum thrust via `fs_mbd::goddard::step_goddard_rocket`,
//!    exhausts cleanly at tank depletion, and rejects hot moving exhaust-plume
//!    enthalpy + kinetic energy into the `exhaust_plume` sink.
//! 1. `rocket_airframe` ([`GoddardAirframeComponent`], `Class::Smooth` +
//!    [`PortTangent`]): integrates exact midpoint variable-mass rocket dynamics
//!    `m_mid * dv/dt = F_thrust - m_mid * g - F_drag(y, v) + F_pad(y, v)` while
//!    exchanging both mechanical thrust power (`F_thrust * v_mid`) and expelled-
//!    propellant convective mechanical energy (`mdot * (0.25*(v0^2+v1^2) + g*y_mid)`)
//!    across a 2-channel energy-conserving power bond so First- and Second-Law
//!    closure holds to machine precision even across supersonic flight.
//!
//! ## Card provenance disclosure
//! US 1,102,653 (1914) prints no liquid-propellant chemistry, masses, or flight
//! trajectory numbers. [`GoddardRocketCard::nominal_1926_liquid_reference`] is
//! an explicit, user-overridable engineering reference card modeled at ~1926
//! Auburn liquid-rocket scale. Burnout speed, Tsiolkovsky delta-v, apogee
//! altitude, and drag loss emerge strictly from nozzle thermodynamics and
//! variable-mass mechanics.

use core::cell::RefCell;
use core::fmt;
use core::num::NonZeroUsize;
use std::rc::Rc;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_mbd::goddard::{GoddardParams, GoddardResult, step_goddard_rocket};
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

/// Standard sea-level atmospheric pressure [Pa].
pub const SEA_LEVEL_PRESSURE_PA: f64 = 101_325.0;

/// Standard sea-level air density [kg/m^3].
pub const SEA_LEVEL_DENSITY_KG_M3: f64 = 1.225;

/// Standard ambient temperature [K].
pub const AMBIENT_TEMP_K: f64 = 293.15;

/// Smooth regularization for quadratic aerodynamic drag `v * sqrt(v^2 + eps^2)` [m/s].
const DRAG_V_SMOOTH_M_S: f64 = 1.0e-4;

/// Smooth regularization for non-negative altitude `0.5 * (y + sqrt(y^2 + eps^2))` [m].
const ALT_SMOOTH_M: f64 = 1.0e-2;

/// Smooth asperity run-in length for unilateral launch-pad contact damping [m].
const PAD_DAMP_SMOOTH_M: f64 = 2.0e-4;

/// Default deterministic flight integration substep [s] (200 Hz).
pub const DEFAULT_SUBSTEP_S: f64 = 5.0e-3;

/// Refusal type for the Goddard convergence components.
#[derive(Debug, Clone, PartialEq)]
pub enum GoddardComponentError {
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
    /// Underlying `fs-mbd::goddard` isentropic nozzle solver refused this operating point.
    NozzleRefused(&'static str),
    /// Internal implicit-midpoint scalar solve failed to converge.
    InnerSolveFailed(&'static str),
}

impl fmt::Display for GoddardComponentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => write!(f, "goddard component step cancelled"),
            Self::InvalidStep(dt) => write!(f, "invalid step duration {dt} s"),
            Self::NonFiniteInput(name) => write!(f, "non-finite input `{name}`"),
            Self::InvalidTemperature(t) => write!(f, "invalid temperature {t} K"),
            Self::InvalidCard(msg) => write!(f, "invalid goddard rocket card: {msg}"),
            Self::NozzleRefused(msg) => write!(f, "fs-mbd de Laval nozzle refused: {msg}"),
            Self::InnerSolveFailed(msg) => write!(f, "goddard inner midpoint solve failed: {msg}"),
        }
    }
}

impl std::error::Error for GoddardComponentError {}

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
) -> Result<(), GoddardComponentError> {
    cx.checkpoint()
        .map_err(|_| GoddardComponentError::Cancelled)?;
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(GoddardComponentError::InvalidStep(dt_s));
    }
    if inputs.iter().any(|v| !v.is_finite()) {
        return Err(GoddardComponentError::NonFiniteInput("wire"));
    }
    Ok(())
}

/// Smooth `C^infinity` approximation to `max(0, y)` and its derivative `dy_pos / dy`.
#[inline]
fn smooth_nonneg(y: f64, eps: f64) -> (f64, f64) {
    let r = (y * y + eps * eps).sqrt();
    (0.5 * (y + r), 0.5 * (1.0 + y / r))
}

/// Exact discrete-gradient force for unilateral quadratic pad spring `U(x) = 0.5*k*max(0, x)^2`.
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
        return if xm > 0.0 {
            (k * xm, 0.5 * k)
        } else {
            (0.0, 0.0)
        };
    }
    let u0 = if x0 > 0.0 { 0.5 * k * x0 * x0 } else { 0.0 };
    let u1 = if x1 > 0.0 { 0.5 * k * x1 * x1 } else { 0.0 };
    let du = u1 - u0;
    let f = du / dx;
    let du1_dx1 = if x1 > 0.0 { k * x1 } else { 0.0 };
    let df_dx1 = (du1_dx1 * dx - du) / (dx * dx);
    (f, df_dx1)
}

/// Declared engineering reference card for the convergence-architecture Goddard rocket.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GoddardRocketCard {
    /// Dry airframe + engine structure mass [kg].
    pub dry_mass_kg: f64,
    /// Initial usable propellant mass loaded in tanks [kg].
    pub initial_propellant_mass_kg: f64,
    /// Combustion chamber stagnation pressure [psi].
    pub chamber_pressure_psi: f64,
    /// Combustion chamber stagnation temperature [K].
    pub chamber_temperature_k: f64,
    /// Specific gas constant of combustion exhaust gas [J/(kg·K)].
    pub specific_gas_constant_j_kg_k: f64,
    /// Calorically-perfect exhaust heat capacity ratio `gamma = c_p / c_v`.
    pub heat_capacity_ratio: f64,
    /// De Laval nozzle sonic throat area [cm^2].
    pub throat_area_cm2: f64,
    /// De Laval nozzle exit-to-throat area expansion ratio `A_e / A_t >= 1`.
    pub expansion_ratio: f64,
    /// Sea-level ambient atmospheric pressure [Pa] (`0.0` for vacuum flight).
    pub sea_level_pressure_pa: f64,
    /// Sea-level ambient air density [kg/m^3] (`0.0` for drag-free flight).
    pub sea_level_density_kg_m3: f64,
    /// Isothermal atmospheric scale height [m].
    pub atmosphere_scale_height_m: f64,
    /// Effective aerodynamic drag area `C_d * A_ref` [m^2].
    pub drag_area_cd_a_m2: f64,
    /// Gravitational acceleration [m/s^2].
    pub gravity_m_s2: f64,
    /// Elastic launch-pad contact stiffness at `y < 0` [N/m].
    pub pad_stiffness_n_per_m: f64,
    /// Viscous launch-pad contact damping at `y < 0` [N·s/m].
    pub pad_damping_n_s_per_m: f64,
    /// Ambient sink temperature for exhaust plume & aerodynamic drag dissipation [K].
    pub ambient_temp_k: f64,
}

impl GoddardRocketCard {
    /// Explicit Auburn-scale liquid-propellant reference card (~9.2 kg wet, 3 s burn).
    #[must_use]
    pub fn nominal_1926_liquid_reference() -> Self {
        Self {
            dry_mass_kg: 8.0,
            initial_propellant_mass_kg: 1.2,
            chamber_pressure_psi: 350.0,
            chamber_temperature_k: 2_500.0,
            specific_gas_constant_j_kg_k: 365.0,
            heat_capacity_ratio: 1.24,
            throat_area_cm2: 2.4,
            expansion_ratio: 3.0,
            sea_level_pressure_pa: SEA_LEVEL_PRESSURE_PA,
            sea_level_density_kg_m3: SEA_LEVEL_DENSITY_KG_M3,
            atmosphere_scale_height_m: 8_500.0,
            drag_area_cd_a_m2: 0.008,
            gravity_m_s2: STANDARD_GRAVITY_M_S2,
            pad_stiffness_n_per_m: 2.0e5,
            pad_damping_n_s_per_m: 2.0e3,
            ambient_temp_k: AMBIENT_TEMP_K,
        }
    }

    /// Initial wet liftoff mass `m_dry + m_prop` [kg].
    #[must_use]
    pub fn initial_wet_mass_kg(&self) -> f64 {
        self.dry_mass_kg + self.initial_propellant_mass_kg
    }

    /// Nozzle exit cross-sectional area `A_e = A_t * eps` [m^2].
    #[must_use]
    pub fn exit_area_m2(&self) -> f64 {
        (self.throat_area_cm2 * 1.0e-4) * self.expansion_ratio
    }

    /// Propellant chamber stagnation enthalpy `c_p * T_c = (gamma/(gamma-1)) * R * T_c` [J/kg].
    #[must_use]
    pub fn stagnation_enthalpy_j_per_kg(&self) -> f64 {
        let cp = self.heat_capacity_ratio / (self.heat_capacity_ratio - 1.0)
            * self.specific_gas_constant_j_kg_k;
        cp * self.chamber_temperature_k
    }

    /// Smooth exponential ambient atmospheric pressure `P_atm(y)` and `dP_atm/dy`.
    #[must_use]
    pub fn ambient_pressure_and_deriv(&self, y_m: f64) -> (f64, f64) {
        if self.sea_level_pressure_pa <= 0.0 {
            return (0.0, 0.0);
        }
        let (y_pos, dy_pos) = smooth_nonneg(y_m, ALT_SMOOTH_M);
        let inv_h = 1.0 / self.atmosphere_scale_height_m;
        let p = self.sea_level_pressure_pa * (-y_pos * inv_h).exp();
        let dp = -p * inv_h * dy_pos;
        (p, dp)
    }

    /// Smooth exponential ambient atmospheric density `rho(y)` and `drho/dy`.
    #[must_use]
    pub fn ambient_density_and_deriv(&self, y_m: f64) -> (f64, f64) {
        if self.sea_level_density_kg_m3 <= 0.0 {
            return (0.0, 0.0);
        }
        let (y_pos, dy_pos) = smooth_nonneg(y_m, ALT_SMOOTH_M);
        let inv_h = 1.0 / self.atmosphere_scale_height_m;
        let rho = self.sea_level_density_kg_m3 * (-y_pos * inv_h).exp();
        let drho = -rho * inv_h * dy_pos;
        (rho, drho)
    }

    /// Evaluate the authoritative `fs-mbd::goddard` isentropic de Laval nozzle at `ambient_pa`.
    ///
    /// # Errors
    /// Returns [`GoddardComponentError::NozzleRefused`] if `step_goddard_rocket` refuses.
    pub fn evaluate_nozzle(&self, ambient_pa: f64) -> Result<GoddardResult, GoddardComponentError> {
        step_goddard_rocket(&GoddardParams {
            chamber_pressure_psi: self.chamber_pressure_psi,
            chamber_temperature_k: self.chamber_temperature_k,
            specific_gas_constant_j_kg_k: self.specific_gas_constant_j_kg_k,
            heat_capacity_ratio: self.heat_capacity_ratio,
            throat_area_cm2: self.throat_area_cm2,
            expansion_ratio: self.expansion_ratio,
            ambient_pressure_pa: ambient_pa,
        })
        .map_err(|_| GoddardComponentError::NozzleRefused("step_goddard_rocket refused"))
    }

    /// Validate all physical parameters and verify nozzle admissibility at sea level and vacuum.
    ///
    /// # Errors
    /// Returns [`GoddardComponentError::InvalidCard`] or [`GoddardComponentError::NozzleRefused`].
    pub fn validate(&self) -> Result<GoddardResult, GoddardComponentError> {
        let positive = [
            (self.dry_mass_kg, "dry_mass_kg"),
            (self.chamber_pressure_psi, "chamber_pressure_psi"),
            (self.chamber_temperature_k, "chamber_temperature_k"),
            (self.specific_gas_constant_j_kg_k, "specific_gas_constant_j_kg_k"),
            (self.throat_area_cm2, "throat_area_cm2"),
            (self.atmosphere_scale_height_m, "atmosphere_scale_height_m"),
            (self.gravity_m_s2, "gravity_m_s2"),
            (self.pad_stiffness_n_per_m, "pad_stiffness_n_per_m"),
            (self.ambient_temp_k, "ambient_temp_k"),
        ];
        for (v, name) in positive {
            if !v.is_finite() || v <= 0.0 {
                return Err(GoddardComponentError::InvalidCard(name));
            }
        }
        let non_neg = [
            (self.initial_propellant_mass_kg, "initial_propellant_mass_kg"),
            (self.sea_level_pressure_pa, "sea_level_pressure_pa"),
            (self.sea_level_density_kg_m3, "sea_level_density_kg_m3"),
            (self.drag_area_cd_a_m2, "drag_area_cd_a_m2"),
            (self.pad_damping_n_s_per_m, "pad_damping_n_s_per_m"),
        ];
        for (v, name) in non_neg {
            if !v.is_finite() || v < 0.0 {
                return Err(GoddardComponentError::InvalidCard(name));
            }
        }
        if !self.heat_capacity_ratio.is_finite()
            || self.heat_capacity_ratio <= 1.0
            || self.heat_capacity_ratio > 5.0 / 3.0
        {
            return Err(GoddardComponentError::InvalidCard("heat_capacity_ratio out of (1, 5/3]"));
        }
        if !self.expansion_ratio.is_finite() || self.expansion_ratio < 1.0 || self.expansion_ratio > 100.0 {
            return Err(GoddardComponentError::InvalidCard("expansion_ratio out of [1, 100]"));
        }
        // Verify nozzle at both sea-level ambient and vacuum.
        let _sl = self.evaluate_nozzle(self.sea_level_pressure_pa)?;
        let vac = self.evaluate_nozzle(0.0)?;
        let v_eff_vac = vac.thrust_newtons / vac.mass_flow_kg_per_sec;
        if 0.5 * v_eff_vac * v_eff_vac >= self.stagnation_enthalpy_j_per_kg() {
            return Err(GoddardComponentError::InvalidCard(
                "vacuum jet kinetic energy exceeds chamber stagnation enthalpy",
            ));
        }
        Ok(vac)
    }
}

// ============================================================================
// 0. GoddardNozzleThrusterComponent (propellant tank + choked de Laval nozzle)
// ============================================================================

/// Accepted state of [`GoddardNozzleThrusterComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct NozzleThrusterState {
    /// Remaining unburned propellant mass in tanks [kg].
    pub propellant_mass_kg: f64,
    /// Integrated vehicle altitude matching airframe `y_m` [m].
    pub altitude_m: f64,
    /// Last accepted total thrust `F_mom + (p_e - p_a)*A_e` [N].
    pub last_thrust_n: f64,
    /// Last accepted propellant mass flow rate [kg/s].
    pub last_mass_flow_kg_s: f64,
    /// Last accepted effective exhaust velocity `F / mdot` [m/s].
    pub last_v_eff_m_s: f64,
    /// Cumulative impulse `∫ F_thrust dt` delivered so far [N·s].
    pub total_impulse_n_s: f64,
}

impl NozzleThrusterState {
    /// Initial fully-fueled thruster sitting on the launch pad matching airframe static compression.
    #[must_use]
    pub fn fueled_on_pad(card: &GoddardRocketCard) -> Self {
        let y_eq = -(card.initial_wet_mass_kg() * card.gravity_m_s2) / card.pad_stiffness_n_per_m;
        Self {
            propellant_mass_kg: card.initial_propellant_mass_kg,
            altitude_m: y_eq,
            last_thrust_n: 0.0,
            last_mass_flow_kg_s: 0.0,
            last_v_eff_m_s: 0.0,
            total_impulse_n_s: 0.0,
        }
    }

    /// Stored chemical stagnation enthalpy in remaining propellant `m_prop * c_p * T_c` [J].
    #[must_use]
    pub fn stored_energy_j(&self, card: &GoddardRocketCard) -> f64 {
        self.propellant_mass_kg * card.stagnation_enthalpy_j_per_kg()
    }
}

/// Choked calorically-perfect de Laval thruster owned by `fs-mbd::goddard`.
#[derive(Debug, Clone)]
pub struct GoddardNozzleThrusterComponent {
    card: GoddardRocketCard,
    /// Precomputed vacuum nozzle solution from `fs_mbd::goddard::step_goddard_rocket`.
    /// Because a choked supersonic nozzle has fixed throat flow `mdot_vac`, exit speed
    /// `v_e`, and exit pressure `p_e`, total thrust at any admitted ambient pressure
    /// `p_a <= p_e` equals `F_vac - p_a * A_e` identically.
    vac_nozzle: GoddardResult,
    ports: [PortSpec; 3],
}

struct ThrusterEval {
    m_prop1: f64,
    y1: f64,
    thrust_n: f64,
    mdot_kg_s: f64,
    v_eff_m_s: f64,
    q_plume_w: f64,
    stored_change_j: f64,
    dissipated_j: f64,
    dthrust_df0: f64,
    dthrust_dthrottle: f64,
    dmdot_dthrottle: f64,
    dq_df0: f64,
    dq_df1: f64,
    dq_dthrottle: f64,
    scale_j: f64,
}

impl GoddardNozzleThrusterComponent {
    /// Construct a validated de Laval thruster from the declared rocket card.
    ///
    /// # Errors
    /// Returns [`GoddardComponentError`] if `card` fails validation or nozzle admission.
    pub fn new(card: GoddardRocketCard) -> Result<Self, GoddardComponentError> {
        let vac_nozzle = card.validate()?;
        let ports = [
            // 2-channel bond to airframe:
            //   ch 0: effort = F_thrust [N],   flow_in = -v_mid [m/s]
            //   ch 1: effort = mdot [kg/s],    flow_in = +e_spec [J/kg]
            PortSpec::power(
                sid("propulsion"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                nz(2),
            )
            .expect("thruster propulsion port"),
            PortSpec::heat(sid("plume"), PortRole::EffortIn).expect("thruster plume port"),
            PortSpec::signal_in(sid("throttle"), nz(1)),
        ];
        Ok(Self {
            card,
            vac_nozzle,
            ports,
        })
    }

    /// Reference vacuum isentropic nozzle output computed by `fs-mbd::goddard`.
    #[must_use]
    pub const fn vacuum_nozzle(&self) -> &GoddardResult {
        &self.vac_nozzle
    }

    fn evaluate(
        &self,
        old: &NozzleThrusterState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<ThrusterEval, GoddardComponentError> {
        let f0 = inputs[0]; // -v_mid via bond
        let e_spec = inputs[1]; // +0.25*(v0^2+v1^2) + g*y_mid via bond
        let t_sink = inputs[2];
        let throttle_raw = inputs[3];
        if !(t_sink > 0.0) {
            return Err(GoddardComponentError::InvalidTemperature(t_sink));
        }

        let v_mid = -f0;
        let y1 = old.altitude_m + v_mid * dt_s;
        let y_mid = 0.5 * (old.altitude_m + y1);
        let dy_mid_df0 = -0.5 * dt_s;

        let throttle = throttle_raw.max(0.0);
        let mdot_nom = self.vac_nozzle.mass_flow_kg_per_sec;
        let max_mdot = (old.propellant_mass_kg / dt_s).max(0.0);
        let requested_mdot = mdot_nom * throttle;
        let (mdot_kg_s, dmdot_dthrottle, active_burn) = if old.propellant_mass_kg <= 0.0
            || throttle <= 0.0
        {
            (0.0, 0.0, false)
        } else if requested_mdot <= max_mdot {
            (requested_mdot, mdot_nom, true)
        } else {
            (max_mdot, 0.0, true)
        };

        let m_prop1 = (old.propellant_mass_kg - mdot_kg_s * dt_s).max(0.0);
        let e_chem = self.card.stagnation_enthalpy_j_per_kg();

        let (p_atm, dp_atm_dy) = self.card.ambient_pressure_and_deriv(y_mid);
        let a_e = self.card.exit_area_m2();
        // Exact altitude-dependent thrust per unit throttle from choked vacuum thrust:
        // F_full(y) = F_vac - P_atm(y) * A_e  (equals step_goddard_rocket(p_atm).thrust_newtons).
        let f_vac = self.vac_nozzle.thrust_newtons;
        let v_eff = (f_vac - p_atm * a_e) / mdot_nom;
        let dv_eff_df0 = -(dp_atm_dy * a_e / mdot_nom) * dy_mid_df0;

        let (thrust_n, dthrust_df0, dthrust_dthrottle) = if active_burn {
            let f = mdot_kg_s * v_eff;
            (f, mdot_kg_s * dv_eff_df0, dmdot_dthrottle * v_eff)
        } else {
            (0.0, 0.0, 0.0)
        };

        let e0 = old.stored_energy_j(&self.card);
        let e1 = m_prop1 * e_chem;
        let stored_change_j = e1 - e0;

        // Exact energy balance of the nozzle control volume:
        //   P_plume_out = mdot * (e_chem + e_spec) + F_thrust * f0
        // Because e_spec >= 0.5*v_mid^2 + g*y_mid and e_chem > 0.5*v_eff^2,
        // P_plume_out >= mdot * (c_p*T_exit + 0.5*(v_mid - v_eff)^2 + g*y_mid) >= 0.
        // Refuse if unphysical inputs ever produce negative plume dissipation rather than desyncing q_plume_w.
        let p_plume_raw = mdot_kg_s * (e_chem + e_spec) + thrust_n * f0;
        let p_scale = (mdot_kg_s * e_chem).abs().max(1.0);
        if p_plume_raw < -1.0e-9 * p_scale {
            return Err(GoddardComponentError::InnerSolveFailed(
                "negative exhaust plume dissipation power",
            ));
        }
        let p_plume = p_plume_raw.max(0.0);
        let dissipated_j = p_plume * dt_s;
        let q_plume_w = -p_plume;

        let dq_df0 = -(dthrust_df0 * f0 + thrust_n);
        let dq_df1 = -mdot_kg_s;
        let dq_dthrottle = -(dmdot_dthrottle * (e_chem + e_spec) + dthrust_dthrottle * f0);

        let scale_j = e0.abs().max(e1.abs()).max(1.0)
            + (thrust_n * f0 * dt_s).abs()
            + (mdot_kg_s * e_spec * dt_s).abs()
            + dissipated_j;

        Ok(ThrusterEval {
            m_prop1,
            y1,
            thrust_n,
            mdot_kg_s,
            v_eff_m_s: if active_burn { v_eff } else { 0.0 },
            q_plume_w,
            stored_change_j,
            dissipated_j,
            dthrust_df0,
            dthrust_dthrottle,
            dmdot_dthrottle,
            dq_df0,
            dq_df1,
            dq_dthrottle,
            scale_j,
        })
    }
}

impl Component for GoddardNozzleThrusterComponent {
    type State = NozzleThrusterState;
    type Error = GoddardComponentError;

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

        new.propellant_mass_kg = ev.m_prop1;
        new.altitude_m = ev.y1;
        new.last_thrust_n = ev.thrust_n;
        new.last_mass_flow_kg_s = ev.mdot_kg_s;
        new.last_v_eff_m_s = ev.v_eff_m_s;
        new.total_impulse_n_s = old.total_impulse_n_s + ev.thrust_n * dt_s;

        outputs[0] = ev.thrust_n;
        outputs[1] = ev.mdot_kg_s;
        outputs[2] = ev.q_plume_w;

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

impl PortTangent for GoddardNozzleThrusterComponent {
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
        d_outputs[0] = ev.dthrust_df0 * d_inputs[0] + ev.dthrust_dthrottle * d_inputs[3];
        d_outputs[1] = ev.dmdot_dthrottle * d_inputs[3];
        d_outputs[2] =
            ev.dq_df0 * d_inputs[0] + ev.dq_df1 * d_inputs[1] + ev.dq_dthrottle * d_inputs[3];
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
        bar_inputs[0] = bar_outputs[0] * ev.dthrust_df0 + bar_outputs[2] * ev.dq_df0;
        bar_inputs[1] = bar_outputs[2] * ev.dq_df1;
        bar_inputs[2] = 0.0;
        bar_inputs[3] = bar_outputs[0] * ev.dthrust_dthrottle
            + bar_outputs[1] * ev.dmdot_dthrottle
            + bar_outputs[2] * ev.dq_dthrottle;
        Ok(())
    }
}

// ============================================================================
// 1. GoddardAirframeComponent (variable-mass vertical flight + aero drag + pad)
// ============================================================================

/// Accepted state of [`GoddardAirframeComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct RocketAirframeState {
    /// Vehicle altitude above the launch pad (`y = 0`) [m].
    pub y_m: f64,
    /// Vertical velocity (`> 0` ascending) [m/s].
    pub v_m_s: f64,
    /// Current total vehicle mass `m_dry + m_prop` [kg].
    pub mass_kg: f64,
    /// Last accepted vertical acceleration [m/s^2].
    pub accel_m_s2: f64,
    /// Peak altitude achieved over the flight [m].
    pub peak_altitude_m: f64,
    /// Peak upward velocity achieved over the flight [m/s].
    pub peak_velocity_m_s: f64,
    /// Velocity recorded at propellant burnout [m/s].
    pub burnout_velocity_m_s: f64,
    /// Altitude recorded at propellant burnout [m].
    pub burnout_altitude_m: f64,
    /// Whether the engine has burned out after firing.
    pub burned_out: bool,
    /// Whether the engine has ever fired (`mdot > 0`).
    pub ever_fired: bool,
}

impl RocketAirframeState {
    /// Vehicle sitting at rest on the launch pad with static pad compression `-m*g / k_pad`.
    #[must_use]
    pub fn on_launch_pad(card: &GoddardRocketCard) -> Self {
        let m0 = card.initial_wet_mass_kg();
        let y_eq = -(m0 * card.gravity_m_s2) / card.pad_stiffness_n_per_m;
        Self {
            y_m: y_eq,
            v_m_s: 0.0,
            mass_kg: m0,
            accel_m_s2: 0.0,
            peak_altitude_m: y_eq.max(0.0),
            peak_velocity_m_s: 0.0,
            burnout_velocity_m_s: 0.0,
            burnout_altitude_m: 0.0,
            burned_out: false,
            ever_fired: false,
        }
    }

    /// Vehicle mechanical energy: kinetic + gravitational potential + pad elastic strain [J].
    #[must_use]
    pub fn stored_energy_j(&self, card: &GoddardRocketCard) -> f64 {
        let ke = 0.5 * self.mass_kg * self.v_m_s * self.v_m_s;
        let pe = self.mass_kg * card.gravity_m_s2 * self.y_m;
        let pen = (-self.y_m).max(0.0);
        let u_pad = 0.5 * card.pad_stiffness_n_per_m * pen * pen;
        ke + pe + u_pad
    }
}

/// Variable-mass vertical rocket body subject to thrust, gravity, drag, and pad contact.
#[derive(Debug, Clone)]
pub struct GoddardAirframeComponent {
    card: GoddardRocketCard,
    ports: [PortSpec; 2],
}

struct AirframeEval {
    y1: f64,
    v1: f64,
    m1: f64,
    v_mid: f64,
    accel: f64,
    e_spec: f64,
    q_heat: f64,
    stored_change_j: f64,
    dissipated_j: f64,
    dv_mid_df: f64,
    dv_mid_dmdot: f64,
    de_spec_dv_mid: f64,
    dq_dv_mid: f64,
    scale_j: f64,
}

impl GoddardAirframeComponent {
    /// Build a new variable-mass rocket airframe component from the declared card.
    #[must_use]
    pub fn new(card: GoddardRocketCard) -> Self {
        let ports = [
            PortSpec::power(
                sid("propulsion"),
                PortKind::MechanicalForceVelocity,
                PortRole::EffortIn,
                nz(2),
            )
            .expect("airframe propulsion port"),
            PortSpec::heat(sid("heat"), PortRole::EffortIn).expect("airframe heat port"),
        ];
        Self { card, ports }
    }

    fn evaluate(
        &self,
        old: &RocketAirframeState,
        dt_s: f64,
        inputs: &[f64],
    ) -> Result<AirframeEval, GoddardComponentError> {
        let f_thrust = inputs[0];
        let mdot = inputs[1];
        let t_sink = inputs[2];
        if !(t_sink > 0.0) {
            return Err(GoddardComponentError::InvalidTemperature(t_sink));
        }

        let m0 = old.mass_kg;
        let m1 = m0 - mdot * dt_s;
        if !(m1 > 0.0) {
            return Err(GoddardComponentError::InnerSolveFailed("non-positive airframe mass"));
        }
        let m_mid = 0.5 * (m0 + m1);
        let dm_mid_dmdot = -0.5 * dt_s;
        let g = self.card.gravity_m_s2;
        let cd_a = self.card.drag_area_cd_a_m2;
        let k_pad = self.card.pad_stiffness_n_per_m;
        let c_pad = self.card.pad_damping_n_s_per_m;
        let y0 = old.y_m;
        let v0 = old.v_m_s;
        let pen0 = -y0;

        // Evaluate midpoint residual R(v1) = m_mid*(v1-v0)/dt - f_thrust + m_mid*g + f_drag - f_pad = 0
        // together with its exact derivative dR/dv1 and dissipation terms.
        let eval_at = |v1: f64| -> (f64, f64, f64, f64, f64, f64) {
            let v_mid = 0.5 * (v0 + v1);
            let y1 = y0 + v_mid * dt_s;
            let y_mid = 0.5 * (y0 + y1);
            let dy_mid_dv1 = 0.25 * dt_s;
            let dy1_dv1 = 0.5 * dt_s;

            let (rho, drho_dy) = self.card.ambient_density_and_deriv(y_mid);
            let v_abs_s = (v_mid * v_mid + DRAG_V_SMOOTH_M_S * DRAG_V_SMOOTH_M_S).sqrt();
            let f_drag = 0.5 * rho * cd_a * v_mid * v_abs_s;
            let df_drag_dv_mid =
                0.5 * rho * cd_a * (v_abs_s + (v_mid * v_mid) / v_abs_s);
            let df_drag_dv1 = 0.5 * df_drag_dv_mid + (0.5 * drho_dy * cd_a * v_mid * v_abs_s) * dy_mid_dv1;

            let pen1 = -y1;
            let dpen1_dv1 = -dy1_dv1;
            let (f_pad_el, df_el_dpen1) = unilateral_quadratic_secant(k_pad, pen0, pen1);
            let df_el_dv1 = df_el_dpen1 * dpen1_dv1;

            let pen_pos = 0.5 * (pen0.max(0.0) + pen1.max(0.0));
            let dpen_pos_dv1 = if pen1 > 0.0 { 0.5 * dpen1_dv1 } else { 0.0 };
            let denom = pen_pos + PAD_DAMP_SMOOTH_M;
            let c_eff = c_pad * (pen_pos / denom);
            let dc_eff_dv1 = c_pad * (PAD_DAMP_SMOOTH_M / (denom * denom)) * dpen_pos_dv1;
            let f_pad_damp_raw = -c_eff * v_mid;
            let df_damp_raw_dv1 = -dc_eff_dv1 * v_mid - 0.5 * c_eff;

            let (f_pad, df_pad_dv1, f_pad_damp, df_pdamp_dv1) =
                if f_pad_el + f_pad_damp_raw >= 0.0 {
                    (f_pad_el + f_pad_damp_raw, df_el_dv1 + df_damp_raw_dv1, f_pad_damp_raw, df_damp_raw_dv1)
                } else {
                    (0.0, 0.0, -f_pad_el, -df_el_dv1)
                };

            let r = m_mid * (v1 - v0) / dt_s - f_thrust + m_mid * g + f_drag - f_pad;
            let dr = m_mid / dt_s + df_drag_dv1 - df_pad_dv1;
            // Dissipation power P_diss = f_drag * v_mid + f_pad_damp * (-v_mid) >= 0
            let p_diss = f_drag * v_mid - f_pad_damp * v_mid;
            let dp_diss_dv1 = df_drag_dv1 * v_mid + 0.5 * f_drag
                - (df_pdamp_dv1 * v_mid + 0.5 * f_pad_damp);
            (r, dr, f_drag, f_pad, p_diss, dp_diss_dv1)
        };

        // Compute tight bracket using guaranteed positive stiffness & drag monotonicity
        let (r0, dr0, _, _, _, _) = eval_at(v0);
        let mut v1 = v0 - r0 / dr0.max(m_mid / dt_s);
        let mut span = (r0.abs() / (m_mid / dt_s) + 1.0).max(1.0);
        let mut lo = v0 - span;
        let mut hi = v0 + span;
        for _ in 0..24 {
            if eval_at(lo).0 <= 0.0 && eval_at(hi).0 >= 0.0 {
                break;
            }
            span *= 2.0;
            lo = v0 - span;
            hi = v0 + span;
        }
        v1 = v1.clamp(lo, hi);
        let tol = 16.0
            * f64::EPSILON
            * (r0.abs() + (m_mid / dt_s) * (v0.abs() + 1.0) + f_thrust.abs() + m_mid * g);
        let mut converged = false;
        for _ in 0..48 {
            let (r, dr, _, _, _, _) = eval_at(v1);
            if r.abs() <= tol || (hi - lo) <= 4.0 * f64::EPSILON * (1.0 + v1.abs()) {
                converged = true;
                break;
            }
            if r > 0.0 {
                hi = v1;
            } else {
                lo = v1;
            }
            let cand = if dr > 0.0 { v1 - r / dr } else { 0.5 * (lo + hi) };
            if cand > lo && cand < hi {
                v1 = cand;
            } else {
                v1 = 0.5 * (lo + hi);
            }
        }
        if !converged || !v1.is_finite() {
            return Err(GoddardComponentError::InnerSolveFailed("airframe midpoint solve"));
        }

        let (_, dr_dv1, _, _, p_diss_raw, dp_diss_dv1) = eval_at(v1);
        let v_mid = 0.5 * (v0 + v1);
        let y1 = y0 + v_mid * dt_s;
        let y_mid = 0.5 * (y0 + y1);
        let accel = (v1 - v0) / dt_s;

        // Exact expelled-propellant specific mechanical energy carried out the nozzle:
        // e_spec = 0.25*(v0^2 + v1^2) + g*y_mid.
        let e_spec = 0.25 * (v0 * v0 + v1 * v1) + g * y_mid;
        // Since v1 = 2*v_mid - v0, d(e_spec)/d(v_mid) = v1 + 0.5*g*dt.
        let de_spec_dv_mid = v1 + 0.5 * g * dt_s;

        let p_diss = p_diss_raw.max(0.0);
        let dissipated_j = p_diss * dt_s;
        let q_heat = -p_diss;
        let dq_dv_mid = if p_diss_raw >= 0.0 {
            -2.0 * dp_diss_dv1
        } else {
            0.0
        };

        // Exact implicit derivatives of v_mid w.r.t. F_thrust and mdot:
        // ∂R/∂F_thrust = -1 -> dv1/dF = +1/dr_dv1 -> dv_mid/dF = +0.5/dr_dv1
        // ∂R/∂mdot = dm_mid_dmdot * (accel + g) -> dv_mid/dmdot = -0.5 * dm_mid_dmdot * (accel + g) / dr_dv1
        let dv_mid_df = 0.5 / dr_dv1;
        let dv_mid_dmdot = -0.5 * dm_mid_dmdot * (accel + g) / dr_dv1;

        let e0 = old.stored_energy_j(&self.card);
        let pen1 = (-y1).max(0.0);
        let e1 = 0.5 * m1 * v1 * v1 + m1 * g * y1 + 0.5 * k_pad * pen1 * pen1;
        let stored_change_j = e1 - e0;

        let scale_j = e0.abs().max(e1.abs()).max(1.0)
            + (f_thrust * v_mid * dt_s).abs()
            + (mdot * e_spec * dt_s).abs()
            + dissipated_j;

        Ok(AirframeEval {
            y1,
            v1,
            m1,
            v_mid,
            accel,
            e_spec,
            q_heat,
            stored_change_j,
            dissipated_j,
            dv_mid_df,
            dv_mid_dmdot,
            de_spec_dv_mid,
            dq_dv_mid,
            scale_j,
        })
    }
}

impl Component for GoddardAirframeComponent {
    type State = RocketAirframeState;
    type Error = GoddardComponentError;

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
        let mdot = inputs[1];
        let t_sink = inputs[2];

        new.y_m = ev.y1;
        new.v_m_s = ev.v1;
        new.mass_kg = ev.m1;
        new.accel_m_s2 = ev.accel;
        new.peak_altitude_m = old.peak_altitude_m.max(ev.y1);
        new.peak_velocity_m_s = old.peak_velocity_m_s.max(ev.v1);
        new.ever_fired = old.ever_fired || mdot > 0.0;
        if !old.burned_out && new.ever_fired && ev.m1 <= self.card.dry_mass_kg + 1.0e-9 {
            new.burned_out = true;
            new.burnout_velocity_m_s = ev.v1;
            new.burnout_altitude_m = ev.y1;
        } else {
            new.burned_out = old.burned_out;
            new.burnout_velocity_m_s = old.burnout_velocity_m_s;
            new.burnout_altitude_m = old.burnout_altitude_m;
        }

        // Bonded to thruster.propulsion (FlowIn):
        //   outputs[0] = +v_mid  -> thruster sees -v_mid (power to airframe = +F_thrust * v_mid)
        //   outputs[1] = -e_spec -> thruster sees +e_spec (power from airframe to plume = +mdot * e_spec)
        outputs[0] = ev.v_mid;
        outputs[1] = -ev.e_spec;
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

impl PortTangent for GoddardAirframeComponent {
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
        let dv_mid = ev.dv_mid_df * d_inputs[0] + ev.dv_mid_dmdot * d_inputs[1];
        d_outputs[0] = dv_mid;
        d_outputs[1] = -ev.de_spec_dv_mid * dv_mid;
        d_outputs[2] = ev.dq_dv_mid * dv_mid;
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
        let bar_v_mid =
            bar_outputs[0] - bar_outputs[1] * ev.de_spec_dv_mid + bar_outputs[2] * ev.dq_dv_mid;
        bar_inputs[0] = bar_v_mid * ev.dv_mid_df;
        bar_inputs[1] = bar_v_mid * ev.dv_mid_dmdot;
        bar_inputs[2] = 0.0;
        Ok(())
    }
}

// ============================================================================
// Sealed GoddardFlightSystem wrapper over fs_system::System
// ============================================================================

/// Complete physical snapshot of the convergence-architecture Goddard rocket flight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GoddardDynamicSnapshot {
    /// Simulation time [s].
    pub time_s: f64,
    /// Accepted `fs_system::System` steps.
    pub steps: u64,
    /// Vehicle altitude above the launch pad [m].
    pub altitude_m: f64,
    /// Vertical velocity [m/s].
    pub velocity_m_s: f64,
    /// Vertical acceleration [m/s^2].
    pub accel_m_s2: f64,
    /// Total instantaneous vehicle mass `m_dry + m_prop` [kg].
    pub total_mass_kg: f64,
    /// Remaining propellant mass [kg].
    pub propellant_mass_kg: f64,
    /// Instantaneous de Laval nozzle thrust [N].
    pub thrust_n: f64,
    /// Instantaneous choked propellant mass flow rate [kg/s].
    pub mass_flow_kg_s: f64,
    /// Instantaneous effective exhaust velocity `F / mdot` [m/s].
    pub effective_exhaust_velocity_m_s: f64,
    /// Cumulative impulse delivered so far [N·s].
    pub total_impulse_n_s: f64,
    /// Peak altitude achieved over the flight [m].
    pub peak_altitude_m: f64,
    /// Peak upward velocity achieved over the flight [m/s].
    pub peak_velocity_m_s: f64,
    /// Velocity at propellant burnout [m/s].
    pub burnout_velocity_m_s: f64,
    /// Altitude at propellant burnout [m].
    pub burnout_altitude_m: f64,
    /// Whether the propellant tank has burned out.
    pub burned_out: bool,
    /// First-Law cumulative energy residual reported by `fs_system::Ledger` [J].
    pub ledger_energy_residual_j: f64,
    /// Second-Law cumulative entropy generated reported by `fs_system::Ledger` [J/K].
    pub ledger_entropy_generated_j_per_k: f64,
    /// Energy carried out into the exhaust plume sink [J].
    pub exhaust_plume_heat_j: f64,
    /// Heat dissipated by atmospheric drag and launch-pad contact [J].
    pub aero_pad_heat_j: f64,
}

/// Sealed two-component Goddard rocket flight system stepped by [`fs_system::System`].
pub struct GoddardFlightSystem {
    card: GoddardRocketCard,
    system: System,
    throttle: Rc<RefCell<f64>>,
    n_thruster: NodeId,
    n_airframe: NodeId,
    pool: ArenaPool,
    gate: CancelGate,
    step_seq: u64,
}

impl GoddardFlightSystem {
    /// Construct and seal a new Goddard rocket flight system on `fs_system::System`.
    ///
    /// # Errors
    /// Returns [`GoddardComponentError`] if `card` fails validation or nozzle admission.
    pub fn new(card: GoddardRocketCard) -> Result<Self, GoddardComponentError> {
        let thruster = GoddardNozzleThrusterComponent::new(card)?;
        let airframe = GoddardAirframeComponent::new(card);
        let throttle = Rc::new(RefCell::new(1.0_f64));

        let init_thruster = NozzleThrusterState::fueled_on_pad(&card);
        let init_airframe = RocketAirframeState::on_launch_pad(&card);

        let mut b = SystemBuilder::new();
        let n_thruster = b
            .add_with_tangent("nozzle_thruster", thruster, init_thruster)
            .expect("add nozzle_thruster");
        let n_airframe = b
            .add_with_tangent("rocket_airframe", airframe, init_airframe)
            .expect("add rocket_airframe");

        let p_thr_prop = b.port(n_thruster, "propulsion").expect("thruster.propulsion");
        let p_thr_plume = b.port(n_thruster, "plume").expect("thruster.plume");
        let p_thr_throt = b.port(n_thruster, "throttle").expect("thruster.throttle");

        let p_air_prop = b.port(n_airframe, "propulsion").expect("airframe.propulsion");
        let p_air_heat = b.port(n_airframe, "heat").expect("airframe.heat");

        // 2-channel energy-conserving power bond: thrust work + expelled-propellant energy
        b.bond(p_thr_prop, p_air_prop)
            .expect("bond thruster<->airframe");

        // Named thermal dissipation sinks audited in fs_system::Ledger
        let t_amb = card.ambient_temp_k;
        b.heat_route(
            p_thr_plume,
            &[],
            Some(heat_sink("exhaust_plume", t_amb).expect("exhaust_plume sink")),
            RouteTemperature::Fixed(t_amb),
        )
        .expect("route exhaust_plume");
        b.heat_route(
            p_air_heat,
            &[],
            Some(heat_sink("aero_and_pad", t_amb).expect("aero_and_pad sink")),
            RouteTemperature::Fixed(t_amb),
        )
        .expect("route aero_and_pad");

        {
            let th = Rc::clone(&throttle);
            b.boundary(p_thr_throt, Box::new(move |_t0, _dt, out| out[0] = *th.borrow()))
                .expect("boundary thruster.throttle");
        }

        let mut system = b.seal().expect("seal GoddardFlightSystem");
        let mut cfg = SolveConfig::default();
        cfg.max_iterations = 32;
        cfg.absolute_tolerance = 1.0e-12;
        system.set_config(cfg);

        Ok(Self {
            card,
            system,
            throttle,
            n_thruster,
            n_airframe,
            pool: ArenaPool::new(ArenaConfig::default()),
            gate: CancelGate::new_clock_free(),
            step_seq: 0,
        })
    }

    /// Declared rocket card.
    #[must_use]
    pub const fn card(&self) -> &GoddardRocketCard {
        &self.card
    }

    /// Set engine throttle (`0.0` = engine off / cutoff, `1.0` = nominal full thrust).
    pub fn set_throttle(&mut self, value: f64) {
        if value.is_finite() {
            *self.throttle.borrow_mut() = value.clamp(0.0, 1.0);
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
            seed: 0x1926_0316,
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
    pub fn snapshot(&self) -> GoddardDynamicSnapshot {
        let thr = self
            .system
            .state::<NozzleThrusterState>(self.n_thruster)
            .expect("thruster state");
        let air = self
            .system
            .state::<RocketAirframeState>(self.n_airframe)
            .expect("airframe state");
        let ledger = self.system.ledger();
        GoddardDynamicSnapshot {
            time_s: self.system.time_s(),
            steps: ledger.steps,
            altitude_m: air.y_m,
            velocity_m_s: air.v_m_s,
            accel_m_s2: air.accel_m_s2,
            total_mass_kg: air.mass_kg,
            propellant_mass_kg: thr.propellant_mass_kg,
            thrust_n: thr.last_thrust_n,
            mass_flow_kg_s: thr.last_mass_flow_kg_s,
            effective_exhaust_velocity_m_s: thr.last_v_eff_m_s,
            total_impulse_n_s: thr.total_impulse_n_s,
            peak_altitude_m: air.peak_altitude_m,
            peak_velocity_m_s: air.peak_velocity_m_s,
            burnout_velocity_m_s: air.burnout_velocity_m_s,
            burnout_altitude_m: air.burnout_altitude_m,
            burned_out: air.burned_out,
            ledger_energy_residual_j: ledger.energy_residual_j(),
            ledger_entropy_generated_j_per_k: ledger.entropy_generated_j_per_k(),
            exhaust_plume_heat_j: self.sink_heat_j("exhaust_plume"),
            aero_pad_heat_j: self.sink_heat_j("aero_and_pad"),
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
            seed: 1926,
            kernel_id: 3,
            tile: 0,
            iteration: 0,
        };
        pool.scope(|arena| {
            let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
            f(&cx);
        });
    }

    #[test]
    fn both_goddard_components_pass_fs_ports_conformance_and_tangents() {
        let card = GoddardRocketCard::nominal_1926_liquid_reference();
        with_cx(|cx| {
            let thruster = GoddardNozzleThrusterComponent::new(card).expect("build thruster");
            let thr_s0 = NozzleThrusterState {
                propellant_mass_kg: 0.8,
                altitude_m: 150.0,
                last_thrust_n: 0.0,
                last_mass_flow_kg_s: 0.0,
                last_v_eff_m_s: 0.0,
                total_impulse_n_s: 0.0,
            };
            let thr_stale = NozzleThrusterState::fueled_on_pad(&card);
            // Keep input magnitudes moderate so uniform central-diff step in check_port_tangent stays tight
            let thr_in = [-80.0, 4_600.0, AMBIENT_TEMP_K, 0.8];
            let thr_case = Case {
                state: &thr_s0,
                stale: &thr_stale,
                dt_s: DEFAULT_SUBSTEP_S,
                inputs: &thr_in,
            };
            check_component(&thruster, &thr_case, cx)
                .expect("GoddardNozzleThrusterComponent conformance");
            check_port_tangent(&thruster, &thr_case, 1.0e-5, 1.0e-6, cx)
                .expect("GoddardNozzleThrusterComponent PortTangent");

            let air = GoddardAirframeComponent::new(card);
            let air_s0 = RocketAirframeState {
                y_m: 150.0,
                v_m_s: 80.0,
                mass_kg: 8.8,
                accel_m_s2: 0.0,
                peak_altitude_m: 150.0,
                peak_velocity_m_s: 80.0,
                burnout_velocity_m_s: 0.0,
                burnout_altitude_m: 0.0,
                burned_out: false,
                ever_fired: true,
            };
            let air_stale = RocketAirframeState::on_launch_pad(&card);
            let air_in = [750.0, 0.35, AMBIENT_TEMP_K];
            let air_case = Case {
                state: &air_s0,
                stale: &air_stale,
                dt_s: DEFAULT_SUBSTEP_S,
                inputs: &air_in,
            };
            check_component(&air, &air_case, cx).expect("GoddardAirframeComponent conformance");
            check_port_tangent(&air, &air_case, 1.0e-5, 1.0e-6, cx)
                .expect("GoddardAirframeComponent PortTangent");
        });
    }

    #[test]
    fn vacuum_flight_matches_tsiolkovsky_burnout_and_ballistic_apogee_with_ledger_closure() {
        let mut vac_card = GoddardRocketCard::nominal_1926_liquid_reference();
        vac_card.sea_level_pressure_pa = 0.0;
        vac_card.sea_level_density_kg_m3 = 0.0;

        let nozzle = vac_card.evaluate_nozzle(0.0).expect("vacuum nozzle");
        let m0 = vac_card.initial_wet_mass_kg();
        let mf = vac_card.dry_mass_kg;
        let mdot = nozzle.mass_flow_kg_per_sec;
        let t_burn = vac_card.initial_propellant_mass_kg / mdot;
        let v_eff = nozzle.thrust_newtons / mdot;

        // Exact analytic Tsiolkovsky burnout velocity with gravity loss:
        //   v_bo = v_eff * ln(m0 / mf) - g * t_burn
        // Exact analytic burnout altitude:
        //   y_bo = v_eff * t_burn * (1 - (mf / (m0 - mf)) * ln(m0 / mf)) - 0.5 * g * t_burn^2
        // Exact analytic vacuum ballistic apogee:
        //   y_apogee = y_bo + v_bo^2 / (2 * g)
        let v_bo_exact = v_eff * (m0 / mf).ln() - vac_card.gravity_m_s2 * t_burn;
        let y_bo_exact = v_eff * t_burn * (1.0 - (mf / (m0 - mf)) * (m0 / mf).ln())
            - 0.5 * vac_card.gravity_m_s2 * t_burn * t_burn;
        let y_apogee_exact = y_bo_exact + (v_bo_exact * v_bo_exact) / (2.0 * vac_card.gravity_m_s2);
        let t_apogee_exact = t_burn + v_bo_exact / vac_card.gravity_m_s2;

        let mut sys = GoddardFlightSystem::new(vac_card).expect("build vacuum Goddard");
        assert_eq!(sys.plan_shape(), (1, 1));
        sys.advance(t_apogee_exact + 1.0, DEFAULT_SUBSTEP_S)
            .expect("vacuum flight to apogee");
        let snap = sys.snapshot();

        assert!(snap.burned_out, "propellant must exhaust cleanly");
        assert!(snap.propellant_mass_kg <= 1.0e-12);
        assert!(
            (snap.burnout_velocity_m_s - v_bo_exact).abs() / v_bo_exact < 0.005,
            "emergent burnout v={:.3} m/s vs Tsiolkovsky {:.3} m/s",
            snap.burnout_velocity_m_s,
            v_bo_exact
        );
        assert!(
            (snap.burnout_altitude_m - y_bo_exact).abs() / y_bo_exact < 0.01,
            "emergent burnout y={:.2} m vs analytic {:.2} m",
            snap.burnout_altitude_m,
            y_bo_exact
        );
        assert!(
            (snap.peak_altitude_m - y_apogee_exact).abs() / y_apogee_exact < 0.005,
            "emergent vacuum apogee={:.2} m vs ballistic {:.2} m",
            snap.peak_altitude_m,
            y_apogee_exact
        );
        assert!(
            snap.ledger_energy_residual_j.abs() < 1.0e-6,
            "First-Law vacuum flight residual: {} J",
            snap.ledger_energy_residual_j
        );
        assert!(
            snap.ledger_entropy_generated_j_per_k > 100.0,
            "Second-Law exhaust plume entropy: {} J/K",
            snap.ledger_entropy_generated_j_per_k
        );
    }

    #[test]
    fn atmospheric_drag_and_back_pressure_reduce_apogee_and_cutoff_stays_on_pad() {
        let atm_card = GoddardRocketCard::nominal_1926_liquid_reference();
        let mut vac_card = atm_card;
        vac_card.sea_level_pressure_pa = 0.0;
        vac_card.sea_level_density_kg_m3 = 0.0;

        let mut sys_atm = GoddardFlightSystem::new(atm_card).expect("atm Goddard");
        let mut sys_vac = GoddardFlightSystem::new(vac_card).expect("vac Goddard");
        let mut sys_off = GoddardFlightSystem::new(atm_card).expect("pad-rest Goddard");
        sys_off.set_throttle(0.0);

        sys_atm.advance(35.0, DEFAULT_SUBSTEP_S).expect("atm flight");
        sys_vac.advance(38.0, DEFAULT_SUBSTEP_S).expect("vac flight");
        sys_off.advance(1.0, DEFAULT_SUBSTEP_S).expect("pad hold");

        let s_atm = sys_atm.snapshot();
        let s_vac = sys_vac.snapshot();
        let s_off = sys_off.snapshot();

        assert!(
            s_atm.peak_altitude_m > 1_000.0 && s_atm.peak_altitude_m < s_vac.peak_altitude_m * 0.85,
            "atmosphere + drag must substantially reduce apogee: atm={:.1} m vs vac={:.1} m",
            s_atm.peak_altitude_m,
            s_vac.peak_altitude_m
        );
        assert!(
            s_atm.aero_pad_heat_j > 50_000.0,
            "aerodynamic drag must dissipate substantial flight energy into aero_and_pad sink: {:.1} J",
            s_atm.aero_pad_heat_j
        );
        assert!(
            s_atm.ledger_energy_residual_j.abs() < 1.0e-6,
            "atmospheric flight First-Law residual: {} J",
            s_atm.ledger_energy_residual_j
        );
        assert!(
            s_off.altitude_m.abs() < 1.0e-2 && s_off.velocity_m_s.abs() < 1.0e-3,
            "zero-throttle rocket must stay at rest on launch pad: y={:.5} m, v={:.5} m/s",
            s_off.altitude_m,
            s_off.velocity_m_s
        );
        assert!(s_off.ledger_energy_residual_j.abs() < 1.0e-8);
    }
}
