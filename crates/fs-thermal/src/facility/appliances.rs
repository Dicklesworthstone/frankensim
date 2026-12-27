//! Commercial thermal appliance `Component`s and shared impinging-jet /
//! radiative enclosure laws owned directly in L3 `fs-thermal`.
//!
//! Promotes the core thermal appliance physics out of CLI/test harnesses into
//! reusable, First- and Second-Law audited [`fs_ports::component::Component`] v1
//! implementations (Operating Rules 1 & 2, beads `.29.40` and `.29.76`):
//!
//! - [`martin_1977_single_round_nozzle_nu`] & [`martin_1977_round_nozzle_array_nu`]:
//!   Shared, domain-checked Martin (1977) impinging-jet Nusselt correlations.
//! - [`parallel_rectangles_view_factor`]: Analytical diffuse view factor between
//!   aligned parallel rectangular plates (Incropera & DeWitt Table 13.1).
//! - [`DishBoosterTankComponent`]: Pressurized flow-through sanitizing hot-water
//!   booster heater (`180 F` / `355.37 K` NSF-3 final rinse) with exact
//!   implicit-midpoint mixed-tank conservation and analytical `PortTangent`.
//! - [`WaterBathCirculatorComponent`]: Thermostated immersion circulator /
//!   sous-vide water bath with tub thermal mass, conductive/radiative skin loss,
//!   open-surface Chilton-Colburn evaporative cooling, and exact energy closure.
//! - [`AirFryerCavityComponent`]: High-velocity impinging-jet convection air
//!   fryer coupling Martin (1977) nozzle-array convection, exhaust vent enthalpy,
//!   and insulated liner losses with exact implicit-midpoint conservation.
//! - [`RadiantToasterComponent`]: Dual-sided radiant toaster solving an exact
//!   3-surface gray-diffuse Stefan-Boltzmann enclosure (elements <-> toast <->
//!   chassis) coupled to element thermal mass with analytical `PortTangent`.
//! - [`PanSurfaceSafetyGate`]: Hard surface-temperature safety gate enforcing
//!   PTFE (`260.0 C` / `533.15 K`), tin-lined copper (`231.93 C` / `505.08 K`),
//!   and arbitrary cookware surface ceilings across every pan-heating family.
//!
//! All transcendentals use `fs_math::det` exclusively (zero `.powi`/`.powf`/
//! `.mul_add` calls) and `#![deny(unsafe_code)]` holds across the crate.

use core::f64::consts::PI;

use fs_exec::Cx;
use fs_exec::solver::snapshot_v2::StateIdentityCharterV2;
use fs_math::det;
use fs_ports::component::{Class, Component, EndOfStep, PortRole, PortSpec, PortTangent, Proposal, Receipt};

use super::{
    KitchenElementError, check_len, electrical_power_port, finite, heat_port, inputs_finite,
    non_negative, positive, roundoff, signal_in_port, signal_out_port, temperature, unit_interval,
};

/// Stefan-Boltzmann constant [W / (m^2 K^4)] (CODATA 2018 exact).
const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;

/// Standard specific heat of liquid water near 60-85 C [J / (kg K)].
const DEFAULT_WATER_CP_J_KG_K: f64 = 4_184.0;

/// Standard latent heat of vaporization of liquid water at 65 C [J / kg].
const WATER_LATENT_HEAT_J_KG: f64 = 2_346_000.0;

/// NSF/ANSI 3 commercial dishmachine final sanitizing rinse minimum temperature:
/// `180 F = (180 - 32) * 5/9 + 273.15 = 355.372222... K`.
pub const NSF3_SANITIZING_RINSE_MIN_K: f64 = (180.0 - 32.0) * (5.0 / 9.0) + 273.15;

/// Hard PTFE fluoropolymer cookware surface decomposition ceiling:
/// `260.0 C = 533.15 K` (Saito et al. 2002; Ellis et al. 2001).
pub const PTFE_MAX_SAFE_TEMP_K: f64 = 533.15;

/// Hard tin-lined copper cookware surface melting ceiling:
/// `231.93 C = 505.08 K` (ITS-90 pure Sn freezing point, Preston-Thomas 1990).
pub const TIN_LINED_COPPER_MAX_SAFE_TEMP_K: f64 = 505.08;

/// Deterministic power `base^exp` for strictly positive finite `base` via `fs_math::det`.
#[inline]
fn det_pow(base: f64, exp: f64) -> f64 {
    det::exp(exp * det::ln(base))
}

/// Exact fourth power using multiplication only.
#[inline]
fn pow4(x: f64) -> f64 {
    let x2 = x * x;
    x2 * x2
}

/// Deterministic saturation vapor pressure of liquid water [Pa] via the
/// Buck (1981) equation over `273.15 K ..= 373.15 K`.
fn water_sat_vapor_pressure_pa(t_k: f64) -> (f64, f64) {
    let tc = (t_k - 273.15).clamp(0.0, 100.0);
    let denom = tc + 257.14;
    let a = 18.678 - tc / 234.5;
    let exponent = a * tc / denom;
    let p_sat = 611.21 * det::exp(exponent);
    // Exact derivative d(exponent)/dT for T inside (273.15, 373.15).
    let da_dt = -1.0 / 234.5;
    let num_dt = da_dt * tc + a;
    let dexp_dt = (num_dt * denom - a * tc) / (denom * denom);
    let dp_dt = if t_k > 273.15 && t_k < 373.15 {
        p_sat * dexp_dt
    } else {
        0.0
    };
    (p_sat, dp_dt)
}

// ===========================================================================
// Shared Heat-Transfer Laws: Martin (1977) Impinging Jets & Parallel View Factor
// ===========================================================================

/// Area-averaged Nusselt number for a single round impinging gas nozzle
/// according to Martin (1977), *Advances in Heat Transfer*, Vol. 13, Eq. (2.23).
///
/// Admitted domain:
/// - `2_000.0 <= re <= 400_000.0` (jet Reynolds number based on nozzle diameter `D`)
/// - `2.0 <= h_over_d <= 12.0` (nozzle-to-plate spacing `H / D`)
/// - `2.5 <= r_over_d <= 7.5` (impingement averaging radius `r / D`)
/// - `pr > 0.0` (fluid Prandtl number)
///
/// # Errors
/// Returns [`KitchenElementError::Parameter`] whenever any argument lies outside
/// Martin's correlated experimental validity envelope.
pub fn martin_1977_single_round_nozzle_nu(
    re: f64,
    pr: f64,
    h_over_d: f64,
    r_over_d: f64,
) -> Result<f64, KitchenElementError> {
    if !(re.is_finite() && (2_000.0..=400_000.0).contains(&re)) {
        return Err(KitchenElementError::Parameter {
            name: "martin_1977_single_round re (2000..=400000)",
            value: re,
        });
    }
    if !(pr.is_finite() && pr > 0.0) {
        return Err(KitchenElementError::Parameter {
            name: "martin_1977_single_round pr",
            value: pr,
        });
    }
    if !(h_over_d.is_finite() && (2.0..=12.0).contains(&h_over_d)) {
        return Err(KitchenElementError::Parameter {
            name: "martin_1977_single_round h_over_d (2..=12)",
            value: h_over_d,
        });
    }
    if !(r_over_d.is_finite() && (2.5..=7.5).contains(&r_over_d)) {
        return Err(KitchenElementError::Parameter {
            name: "martin_1977_single_round r_over_d (2.5..=7.5)",
            value: r_over_d,
        });
    }
    let inv_r = 1.0 / r_over_d;
    let g = inv_r * (1.0 - 1.1 * inv_r) / (1.0 + 0.1 * (h_over_d - 6.0) * inv_r);
    let f_re = 2.0 * det::sqrt(re) * det::sqrt(1.0 + 0.005 * det_pow(re, 0.55));
    let nu = g * f_re * det_pow(pr, 0.42);
    positive("martin_1977_single_round nu", nu)
}

/// Area-averaged Nusselt number for an array of round impinging gas nozzles
/// according to Martin (1977), *Advances in Heat Transfer*, Vol. 13, Eq. (2.31)
/// (commercial impingement ovens and high-velocity air fryers).
///
/// Admitted domain:
/// - `2_000.0 <= re <= 100_000.0` (nozzle Reynolds number based on `D`)
/// - `2.0 <= h_over_d <= 12.0` (nozzle-to-target distance `H / D`)
/// - `0.004 <= open_area_ratio <= 0.04` (`f = (pi / 4) * (D / S)^2`)
/// - `pr > 0.0` (fluid Prandtl number)
///
/// # Errors
/// Returns [`KitchenElementError::Parameter`] whenever any argument lies outside
/// Martin's correlated validity envelope.
pub fn martin_1977_round_nozzle_array_nu(
    re: f64,
    pr: f64,
    h_over_d: f64,
    open_area_ratio: f64,
) -> Result<f64, KitchenElementError> {
    if !(re.is_finite() && (2_000.0..=100_000.0).contains(&re)) {
        return Err(KitchenElementError::Parameter {
            name: "martin_1977_array re (2000..=100000)",
            value: re,
        });
    }
    if !(pr.is_finite() && pr > 0.0) {
        return Err(KitchenElementError::Parameter {
            name: "martin_1977_array pr",
            value: pr,
        });
    }
    if !(h_over_d.is_finite() && (2.0..=12.0).contains(&h_over_d)) {
        return Err(KitchenElementError::Parameter {
            name: "martin_1977_array h_over_d (2..=12)",
            value: h_over_d,
        });
    }
    if !(open_area_ratio.is_finite() && (0.004..=0.04).contains(&open_area_ratio)) {
        return Err(KitchenElementError::Parameter {
            name: "martin_1977_array open_area_ratio (0.004..=0.04)",
            value: open_area_ratio,
        });
    }
    let sqrt_f = det::sqrt(open_area_ratio);
    let ratio = h_over_d / (0.6 / sqrt_f);
    let r2 = ratio * ratio;
    let r6 = r2 * r2 * r2;
    let k_factor = det_pow(1.0 + r6, -0.05);
    let g_factor = 2.0 * sqrt_f * (1.0 - 2.2 * sqrt_f) / (1.0 + 0.2 * (h_over_d - 6.0) * sqrt_f);
    let nu = k_factor * g_factor * 0.5 * det_pow(re, 2.0 / 3.0) * det_pow(pr, 0.42);
    positive("martin_1977_array nu", nu)
}

/// Analytical diffuse radiation view factor `F_{12}` between two identical,
/// aligned parallel rectangular plates of dimensions `width_m x length_m`
/// separated by distance `spacing_m` (Incropera & DeWitt Table 13.1).
///
/// # Errors
/// Refuses non-positive or non-finite dimensions.
pub fn parallel_rectangles_view_factor(
    width_m: f64,
    length_m: f64,
    spacing_m: f64,
) -> Result<f64, KitchenElementError> {
    let w = positive("width_m [m]", width_m)?;
    let l = positive("length_m [m]", length_m)?;
    let s = positive("spacing_m [m]", spacing_m)?;
    let x = w / s;
    let y = l / s;
    let x2 = x * x;
    let y2 = y * y;
    let sx = det::sqrt(1.0 + x2);
    let sy = det::sqrt(1.0 + y2);
    let term_ln = 0.5 * det::ln((1.0 + x2) * (1.0 + y2) / (1.0 + x2 + y2));
    let term_x = x * sy * det::atan(x / sy) - x * det::atan(x);
    let term_y = y * sx * det::atan(y / sx) - y * det::atan(y);
    let f12 = (2.0 / (PI * x * y)) * (term_ln + term_x + term_y);
    unit_interval("parallel_rectangles_view_factor", f12.clamp(0.0, 1.0))
}

// ===========================================================================
// 1. DishBoosterTankComponent (Pressurized NSF-3 Sanitizing Booster Heater)
// ===========================================================================

/// Physical parameters of a pressurized commercial dish-pit booster heater tank.
#[derive(Debug, Clone, PartialEq)]
pub struct DishBoosterTankConfig {
    /// Rated electrical heating element input [W] (`> 0`).
    pub element_power_w: f64,
    /// Water mass stored inside the pressurized tank [kg] (`> 0`).
    pub tank_water_mass_kg: f64,
    /// Liquid water specific heat [J / (kg K)] (`> 0`, default `4184.0`).
    pub water_cp_j_kg_k: f64,
    /// Standing jacket heat loss conductance to kitchen air [W / K] (`>= 0`).
    pub standing_loss_w_k: f64,
    /// Thermostat deadband below setpoint [K] (`> 0`).
    pub thermostat_differential_k: f64,
    /// Upper pressure-vessel temperature safety limit [K] (`> 360.0`, e.g. `372.15 K`).
    pub max_safe_temp_k: f64,
}

impl DishBoosterTankConfig {
    /// Validate physical configuration bounds.
    pub fn validate(&self) -> Result<(), KitchenElementError> {
        positive("element_power_w [W]", self.element_power_w)?;
        positive("tank_water_mass_kg [kg]", self.tank_water_mass_kg)?;
        positive("water_cp_j_kg_k [J/(kg K)]", self.water_cp_j_kg_k)?;
        non_negative("standing_loss_w_k [W/K]", self.standing_loss_w_k)?;
        positive(
            "thermostat_differential_k [K]",
            self.thermostat_differential_k,
        )?;
        temperature("max_safe_temp_k [K]", self.max_safe_temp_k)?;
        Ok(())
    }

    /// Standard commercial electric booster tank (`tank_water_mass_kg` water,
    /// `element_power_w` heater, `1.5 W/K` insulated jacket loss, `1.5 K` deadband).
    #[must_use]
    pub const fn commercial_electric(element_power_w: f64, tank_water_mass_kg: f64) -> Self {
        Self {
            element_power_w,
            tank_water_mass_kg,
            water_cp_j_kg_k: DEFAULT_WATER_CP_J_KG_K,
            standing_loss_w_k: 1.5,
            thermostat_differential_k: 1.5,
            max_safe_temp_k: 372.15,
        }
    }

    /// Steady-state continuous rinse recovery capacity in US gallons per hour
    /// (GPH) at temperature rise `temp_rise_f` [degF] above supply water,
    /// accounting for standing jacket losses at `setpoint_k` in room `room_k`
    /// (`1 US gal water at 180 F = 3.681 kg`).
    #[must_use]
    pub fn steady_state_gph_capacity(
        &self,
        temp_rise_f: f64,
        setpoint_k: f64,
        room_k: f64,
    ) -> f64 {
        let delta_t_k = temp_rise_f * (5.0 / 9.0);
        let standing_w = self.standing_loss_w_k * (setpoint_k - room_k).max(0.0);
        let net_w = (self.element_power_w - standing_w).max(0.0);
        let m_dot_kg_s = net_w / (self.water_cp_j_kg_k * delta_t_k);
        // Density of water at 180 F (82.2 C) is 970.4 kg/m^3 -> 3.6734 kg/US gal.
        const KG_PER_US_GAL_AT_180F: f64 = 970.4 * 0.003_785_411_784;
        m_dot_kg_s * 3_600.0 / KG_PER_US_GAL_AT_180F
    }
}

/// Accepted state of [`DishBoosterTankComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct DishBoosterTankState {
    /// Bulk mixed tank water temperature [K] (`> 0`).
    pub tank_temp_k: f64,
    /// Hysteretic thermostat relay state (`true` = heating element energized).
    pub heating: bool,
}

impl DishBoosterTankState {
    /// Initial tank state at `initial_temp_k` [K] with heater off.
    pub fn at_temperature(initial_temp_k: f64) -> Result<Self, KitchenElementError> {
        Ok(Self {
            tank_temp_k: temperature("initial_temp_k [K]", initial_temp_k)?,
            heating: false,
        })
    }

    fn is_valid(&self) -> bool {
        self.tank_temp_k.is_finite() && self.tank_temp_k > 0.0
    }
}

/// Pressurized flow-through commercial dish-pit sanitizing booster heater
/// (`Component` v1 + `PortTangent`, exact implicit-midpoint First-Law closure).
///
/// Ports:
/// - `supply_power`: `Power(Electrical)` `EffortIn` (in: `V_rms [V]`, out: `I [A]`)
/// - `rinse_heat`: `Heat` `EffortIn` (in: `T_supply [K]`, out: net sensible heat into tank `[W]`)
/// - `room_loss`: `Heat` `EffortIn` (in: `T_room [K]`, out: heat into tank from room `[W]`)
/// - `control`: `SignalIn` width 3 (`[enable in 0..=1, draw_kg_s >= 0, setpoint_k > 0]`)
/// - `telemetry`: `SignalOut` width 5 (`[tank_temp_k, element_w, rinse_delivered_w, standing_loss_w, below_180f_flag]`)
#[derive(Debug, Clone)]
pub struct DishBoosterTankComponent {
    config: DishBoosterTankConfig,
    ports: [PortSpec; 5],
}

impl DishBoosterTankComponent {
    /// Construct a validated dish-pit booster heater component.
    pub fn new(config: DishBoosterTankConfig) -> Result<Self, KitchenElementError> {
        config.validate()?;
        Ok(Self {
            config,
            ports: [
                electrical_power_port("supply_power", PortRole::EffortIn)?,
                heat_port("rinse_heat", PortRole::EffortIn)?,
                heat_port("room_loss", PortRole::EffortIn)?,
                signal_in_port("control", 3)?,
                signal_out_port("telemetry", 5)?,
            ],
        })
    }

    /// Borrow configuration parameters.
    #[must_use]
    pub const fn config(&self) -> &DishBoosterTankConfig {
        &self.config
    }

    #[inline]
    fn heat_capacity_j_k(&self) -> f64 {
        self.config.tank_water_mass_kg * self.config.water_cp_j_kg_k
    }

    fn thermostat_next(&self, old: &DishBoosterTankState, setpoint_k: f64) -> bool {
        let on_threshold = setpoint_k - self.config.thermostat_differential_k;
        if old.tank_temp_k <= on_threshold {
            true
        } else if old.tank_temp_k >= setpoint_k {
            false
        } else {
            old.heating
        }
    }

    fn parse_inputs(inputs: &[f64]) -> Result<(f64, f64, f64, f64, f64, f64), KitchenElementError> {
        check_len("inputs", inputs.len(), 6)?;
        let v_rms = positive("supply_voltage_v [V]", inputs[0])?;
        let t_supply = temperature("supply_temp_k [K]", inputs[1])?;
        let t_room = temperature("room_temp_k [K]", inputs[2])?;
        let enable = unit_interval("enable", inputs[3])?;
        let draw_kg_s = non_negative("draw_mass_rate_kg_s [kg/s]", inputs[4])?;
        let setpoint_k = temperature("setpoint_k [K]", inputs[5])?;
        Ok((v_rms, t_supply, t_room, enable, draw_kg_s, setpoint_k))
    }
}

impl Component for DishBoosterTankComponent {
    type State = DishBoosterTankState;
    type Error = KitchenElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-thermal::facility::DishBoosterTankComponent",
        state_family: "dish-booster-tank",
        schema_grammar: "tank_temp_k f64; heating u64 (0|1)",
        codec_grammar: "two u64 words: tank_temp_k bits, heating flag",
        codec_version: 1,
    });

    fn encode_state(&self, state: &DishBoosterTankState, words: &mut Vec<u64>) -> bool {
        if !state.is_valid() {
            return false;
        }
        words.extend([state.tank_temp_k.to_bits(), u64::from(state.heating)]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<DishBoosterTankState> {
        let &[t_bits, heat_word] = words else {
            return None;
        };
        let heating = match heat_word {
            0 => false,
            1 => true,
            _ => return None,
        };
        let state = DishBoosterTankState {
            tank_temp_k: f64::from_bits(t_bits),
            heating,
        };
        state.is_valid().then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([
            self.config.element_power_w.to_bits(),
            self.config.tank_water_mass_kg.to_bits(),
            self.config.water_cp_j_kg_k.to_bits(),
            self.config.standing_loss_w_k.to_bits(),
            self.config.thermostat_differential_k.to_bits(),
            self.config.max_safe_temp_k.to_bits(),
        ]);
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(&self, state: &DishBoosterTankState) -> Result<f64, KitchenElementError> {
        if !state.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "tank_temp_k [K]",
                value: state.tank_temp_k,
            });
        }
        finite("stored_energy_j [J]", self.heat_capacity_j_k() * state.tank_temp_k)
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Untold
    }

    fn propose(
        &self,
        old: &DishBoosterTankState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut DishBoosterTankState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("outputs", outputs.len(), 8)?;
        if !old.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "old.tank_temp_k [K]",
                value: old.tank_temp_k,
            });
        }
        let (v_rms, t_supply, t_room, enable, draw_kg_s, setpoint_k) = Self::parse_inputs(inputs)?;
        if setpoint_k > self.config.max_safe_temp_k {
            return Err(KitchenElementError::Parameter {
                name: "setpoint_k exceeds max_safe_temp_k [K]",
                value: setpoint_k,
            });
        }

        let heating = self.thermostat_next(old, setpoint_k);
        let p_elem = if heating {
            enable * self.config.element_power_w
        } else {
            0.0
        };
        let c_j_k = self.heat_capacity_j_k();
        let g_flow = draw_kg_s * self.config.water_cp_j_kg_k;
        let g_room = self.config.standing_loss_w_k;
        let g_tot = g_flow + g_room;

        // Enforce unconditional positivity and non-oscillatory implicit midpoint.
        if 0.5 * g_tot * dt_s >= c_j_k {
            let dt_safe = (c_j_k / g_tot).min(0.5 * dt_s);
            return Ok(Proposal::Shorten { dt_s: dt_safe });
        }

        let c_over_dt = c_j_k / dt_s;
        let delta_t = (p_elem
            + g_flow * (t_supply - old.tank_temp_k)
            + g_room * (t_room - old.tank_temp_k))
            / (c_over_dt + 0.5 * g_tot);
        let t_new = old.tank_temp_k + delta_t;
        if !(delta_t.is_finite() && t_new.is_finite() && t_new > 0.0) {
            return Ok(Proposal::Shorten { dt_s: 0.5 * dt_s });
        }

        let t_bar = old.tank_temp_k + 0.5 * delta_t;
        let current_a = p_elem / v_rms;
        let q_flow_in = g_flow * (t_supply - t_bar);
        let q_room_in = g_room * (t_room - t_bar);
        let stored_change_j = c_j_k * delta_t;

        let s_gen_elem = dt_s * p_elem / t_bar;
        let s_gen_flow = dt_s * g_flow * (t_supply - t_bar) * (t_supply - t_bar) / (t_supply * t_bar);
        let s_gen_room = dt_s * g_room * (t_room - t_bar) * (t_room - t_bar) / (t_room * t_bar);
        let s_gen = (s_gen_elem + s_gen_flow + s_gen_room).max(0.0);
        let scale_j = dt_s * (p_elem.abs() + q_flow_in.abs() + q_room_in.abs())
            + stored_change_j.abs();

        *new = DishBoosterTankState {
            tank_temp_k: t_new,
            heating,
        };
        outputs[0] = current_a;
        outputs[1] = q_flow_in;
        outputs[2] = q_room_in;
        outputs[3] = t_new;
        outputs[4] = p_elem;
        outputs[5] = -q_flow_in;
        outputs[6] = -q_room_in;
        outputs[7] = if t_new < NSF3_SANITIZING_RINSE_MIN_K {
            1.0
        } else {
            0.0
        };

        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j: dt_s * p_elem,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: s_gen,
            energy_tolerance_j: roundoff(scale_j),
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for DishBoosterTankComponent {
    fn jvp(
        &self,
        old: &DishBoosterTankState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("d_inputs", d_inputs.len(), 6)?;
        check_len("d_outputs", d_outputs.len(), 8)?;
        inputs_finite(d_inputs)?;
        let (v_rms, t_supply, t_room, enable, draw_kg_s, setpoint_k) = Self::parse_inputs(inputs)?;

        let heating = self.thermostat_next(old, setpoint_k);
        let p_coeff = if heating {
            self.config.element_power_w
        } else {
            0.0
        };
        let p_elem = enable * p_coeff;
        let dp_elem = d_inputs[3] * p_coeff;

        let c_j_k = self.heat_capacity_j_k();
        let cp = self.config.water_cp_j_kg_k;
        let g_flow = draw_kg_s * cp;
        let dg_flow = d_inputs[4] * cp;
        let g_room = self.config.standing_loss_w_k;
        let g_tot = g_flow + g_room;

        let c_over_dt = c_j_k / dt_s;
        let denom = c_over_dt + 0.5 * g_tot;
        let delta_t = (p_elem
            + g_flow * (t_supply - old.tank_temp_k)
            + g_room * (t_room - old.tank_temp_k))
            / denom;
        let t_bar = old.tank_temp_k + 0.5 * delta_t;

        // Differentiate: (C/dt + 0.5*G_tot)*t_new = (C/dt - 0.5*G_tot)*t_old + P + G_flow*T_s + G_room*T_r
        // => denom * dt_new = dp_elem + dg_flow*(t_supply - t_bar) + g_flow*d_t_supply + g_room*d_t_room
        let dt_new = (dp_elem
            + dg_flow * (t_supply - t_bar)
            + g_flow * d_inputs[1]
            + g_room * d_inputs[2])
            / denom;
        let dt_bar = 0.5 * dt_new;

        let d_current = (dp_elem * v_rms - p_elem * d_inputs[0]) / (v_rms * v_rms);
        let dq_flow = dg_flow * (t_supply - t_bar) + g_flow * (d_inputs[1] - dt_bar);
        let dq_room = g_room * (d_inputs[2] - dt_bar);

        d_outputs[0] = d_current;
        d_outputs[1] = dq_flow;
        d_outputs[2] = dq_room;
        d_outputs[3] = dt_new;
        d_outputs[4] = dp_elem;
        d_outputs[5] = -dq_flow;
        d_outputs[6] = -dq_room;
        d_outputs[7] = 0.0;
        Ok(())
    }

    fn vjp(
        &self,
        old: &DishBoosterTankState,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("bar_outputs", bar_outputs.len(), 8)?;
        check_len("bar_inputs", bar_inputs.len(), 6)?;
        inputs_finite(bar_outputs)?;
        let (v_rms, t_supply, t_room, enable, draw_kg_s, setpoint_k) = Self::parse_inputs(inputs)?;

        let heating = self.thermostat_next(old, setpoint_k);
        let p_coeff = if heating {
            self.config.element_power_w
        } else {
            0.0
        };
        let p_elem = enable * p_coeff;

        let c_j_k = self.heat_capacity_j_k();
        let cp = self.config.water_cp_j_kg_k;
        let g_flow = draw_kg_s * cp;
        let g_room = self.config.standing_loss_w_k;
        let g_tot = g_flow + g_room;

        let c_over_dt = c_j_k / dt_s;
        let denom = c_over_dt + 0.5 * g_tot;
        let delta_t = (p_elem
            + g_flow * (t_supply - old.tank_temp_k)
            + g_room * (t_room - old.tank_temp_k))
            / denom;
        let t_bar = old.tank_temp_k + 0.5 * delta_t;

        let b_q_flow = bar_outputs[1] - bar_outputs[5];
        let b_q_room = bar_outputs[2] - bar_outputs[6];
        let b_t_bar = -g_flow * b_q_flow - g_room * b_q_room;
        let b_t_new = bar_outputs[3] + 0.5 * b_t_bar;
        let b_rhs = b_t_new / denom;

        let b_p_elem = bar_outputs[0] / v_rms + bar_outputs[4] + b_rhs;
        let b_g_flow = (t_supply - t_bar) * (b_q_flow + b_rhs);

        bar_inputs[0] = -bar_outputs[0] * p_elem / (v_rms * v_rms);
        bar_inputs[1] = g_flow * (b_q_flow + b_rhs);
        bar_inputs[2] = g_room * (b_q_room + b_rhs);
        bar_inputs[3] = p_coeff * b_p_elem;
        bar_inputs[4] = cp * b_g_flow;
        bar_inputs[5] = 0.0;
        Ok(())
    }
}

// ===========================================================================
// 2. WaterBathCirculatorComponent (Sous-Vide Immersion Circulator Bath)
// ===========================================================================

/// Physical parameters of a thermostated immersion circulator (sous-vide bath).
#[derive(Debug, Clone, PartialEq)]
pub struct WaterBathCirculatorConfig {
    /// Maximum circulator heating element power [W] (`> 0`).
    pub max_element_power_w: f64,
    /// Water mass in bath [kg] (`> 0`).
    pub water_mass_kg: f64,
    /// Additional thermal mass of tub, lid, and circulator body [J / K] (`>= 0`).
    pub tub_heat_capacity_j_k: f64,
    /// Bath water free-surface area [m^2] (`> 0`).
    pub surface_area_m2: f64,
    /// Overall conductive + exterior convective/radiative wall & lid conductance [W / K] (`>= 0`).
    pub wall_loss_ua_w_k: f64,
    /// Open (uncovered) surface fraction in `[0, 1]` (`0.0` = sealed lid/balls, `1.0` = open bath).
    pub open_surface_fraction: f64,
    /// Convective heat transfer coefficient from bath water to immersed food pouch [W / (m^2 K)] (`> 0`).
    pub bath_to_food_h_w_m2_k: f64,
    /// Immersed food pouch external surface area [m^2] (`>= 0`).
    pub food_area_m2: f64,
    /// Proportional control gain [W / K] (`> 0`).
    pub proportional_gain_w_k: f64,
    /// Airside convective mass-transfer film coefficient over open water [W / (m^2 K)] (`> 0`).
    pub air_conv_h_w_m2_k: f64,
    /// Ambient barometric pressure [Pa] (`> 0`, e.g. `101325.0`).
    pub ambient_pressure_pa: f64,
}

impl WaterBathCirculatorConfig {
    /// Validate physical configuration parameters.
    pub fn validate(&self) -> Result<(), KitchenElementError> {
        positive("max_element_power_w [W]", self.max_element_power_w)?;
        positive("water_mass_kg [kg]", self.water_mass_kg)?;
        non_negative("tub_heat_capacity_j_k [J/K]", self.tub_heat_capacity_j_k)?;
        positive("surface_area_m2 [m^2]", self.surface_area_m2)?;
        non_negative("wall_loss_ua_w_k [W/K]", self.wall_loss_ua_w_k)?;
        unit_interval("open_surface_fraction", self.open_surface_fraction)?;
        positive("bath_to_food_h_w_m2_k [W/(m^2 K)]", self.bath_to_food_h_w_m2_k)?;
        non_negative("food_area_m2 [m^2]", self.food_area_m2)?;
        positive("proportional_gain_w_k [W/K]", self.proportional_gain_w_k)?;
        positive("air_conv_h_w_m2_k [W/(m^2 K)]", self.air_conv_h_w_m2_k)?;
        positive("ambient_pressure_pa [Pa]", self.ambient_pressure_pa)?;
        Ok(())
    }

    /// Standard 12 L commercial polycarbonate sous-vide bath (`1200 W` circulator).
    #[must_use]
    pub const fn commercial_12l(open_surface_fraction: f64, food_area_m2: f64) -> Self {
        Self {
            max_element_power_w: 1_200.0,
            water_mass_kg: 10.0,
            tub_heat_capacity_j_k: 2_800.0,
            surface_area_m2: 0.085,
            wall_loss_ua_w_k: 1.85,
            open_surface_fraction,
            bath_to_food_h_w_m2_k: 350.0,
            food_area_m2,
            proportional_gain_w_k: 600.0,
            air_conv_h_w_m2_k: 8.5,
            ambient_pressure_pa: 101_325.0,
        }
    }
}

/// Accepted state of [`WaterBathCirculatorComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct WaterBathCirculatorState {
    /// Bulk circulated water + tub temperature [K].
    pub bath_temp_k: f64,
}

impl WaterBathCirculatorState {
    /// Initial water bath state at `initial_temp_k` [K].
    pub fn at_temperature(initial_temp_k: f64) -> Result<Self, KitchenElementError> {
        Ok(Self {
            bath_temp_k: temperature("initial_temp_k [K]", initial_temp_k)?,
        })
    }

    fn is_valid(&self) -> bool {
        self.bath_temp_k.is_finite() && self.bath_temp_k > 0.0
    }
}

/// Thermostated immersion circulator / sous-vide water bath (`Component` v1 + `PortTangent`).
///
/// Ports:
/// - `supply_power`: `Power(Electrical)` `EffortIn` (in: `V_rms [V]`, out: `I [A]`)
/// - `food_bath`: `Heat` `EffortIn` (in: `T_food_surface [K]`, out: heat rate INTO bath from food `[W]`)
/// - `room_ambient`: `Heat` `EffortIn` (in: `T_room [K]`, out: net heat rate INTO bath from room `[W]`,
///   combining jacket loss, open-water convection, and open-water Chilton-Colburn evaporation)
/// - `control`: `SignalIn` width 3 (`[enable in 0..=1, setpoint_k > 0, room_rh in 0..=1]`)
/// - `telemetry`: `SignalOut` width 5 (`[bath_temp_k, element_w, food_heat_delivered_w, evap_loss_w, wall_conv_loss_w]`)
#[derive(Debug, Clone)]
pub struct WaterBathCirculatorComponent {
    config: WaterBathCirculatorConfig,
    ports: [PortSpec; 5],
}

impl WaterBathCirculatorComponent {
    /// Construct a validated sous-vide water bath circulator component.
    pub fn new(config: WaterBathCirculatorConfig) -> Result<Self, KitchenElementError> {
        config.validate()?;
        Ok(Self {
            config,
            ports: [
                electrical_power_port("supply_power", PortRole::EffortIn)?,
                heat_port("food_bath", PortRole::EffortIn)?,
                heat_port("room_ambient", PortRole::EffortIn)?,
                signal_in_port("control", 3)?,
                signal_out_port("telemetry", 5)?,
            ],
        })
    }

    /// Borrow configuration parameters.
    #[must_use]
    pub const fn config(&self) -> &WaterBathCirculatorConfig {
        &self.config
    }

    #[inline]
    fn heat_capacity_j_k(&self) -> f64 {
        self.config.water_mass_kg * DEFAULT_WATER_CP_J_KG_K + self.config.tub_heat_capacity_j_k
    }

    /// Open-surface evaporative heat rejection [W] and its derivatives
    /// `(q_evap_out, dq_dt_bar, dq_dt_room, dq_drh)` using the Lewis-Chilton-Colburn
    /// analogy (`Le^(2/3) ≈ 0.89`, `c_p_air = 1007 J/(kg K)`, `M_w/M_a = 0.62198`).
    fn evaporative_loss_w(&self, t_bar: f64, t_room: f64, room_rh: f64) -> (f64, f64, f64, f64) {
        let a_open = self.config.surface_area_m2 * self.config.open_surface_fraction;
        if a_open <= 0.0 {
            return (0.0, 0.0, 0.0, 0.0);
        }
        // Lewis mass-transfer coefficient k_m = h / (c_p_air * Le^(2/3)) [kg / (m^2 s)]
        let k_m = self.config.air_conv_h_w_m2_k / (1_007.0 * 0.89);
        let scale = a_open * k_m * WATER_LATENT_HEAT_J_KG * 0.621_98 / self.config.ambient_pressure_pa;
        let (p_sat_surf, dp_sat_surf) = water_sat_vapor_pressure_pa(t_bar);
        let (p_sat_room, dp_sat_room) = water_sat_vapor_pressure_pa(t_room);
        let dp = p_sat_surf - room_rh * p_sat_room;
        if dp <= 0.0 {
            (0.0, 0.0, 0.0, 0.0)
        } else {
            (
                scale * dp,
                scale * dp_sat_surf,
                -scale * room_rh * dp_sat_room,
                -scale * p_sat_room,
            )
        }
    }

    fn parse_inputs(inputs: &[f64]) -> Result<(f64, f64, f64, f64, f64, f64), KitchenElementError> {
        check_len("inputs", inputs.len(), 6)?;
        let v_rms = positive("supply_voltage_v [V]", inputs[0])?;
        let t_food = temperature("food_surface_temp_k [K]", inputs[1])?;
        let t_room = temperature("room_temp_k [K]", inputs[2])?;
        let enable = unit_interval("enable", inputs[3])?;
        let setpoint_k = temperature("setpoint_k [K]", inputs[4])?;
        let room_rh = unit_interval("room_rh", inputs[5])?;
        Ok((v_rms, t_food, t_room, enable, setpoint_k, room_rh))
    }

    fn element_power_and_derivs(
        &self,
        t_old: f64,
        enable: f64,
        setpoint_k: f64,
    ) -> (f64, f64, f64) {
        let raw = self.config.proportional_gain_w_k * (setpoint_k - t_old);
        if raw <= 0.0 {
            (0.0, 0.0, 0.0)
        } else if raw >= self.config.max_element_power_w {
            (enable * self.config.max_element_power_w, self.config.max_element_power_w, 0.0)
        } else {
            (enable * raw, raw, enable * self.config.proportional_gain_w_k)
        }
    }

    /// Solve implicit-midpoint bath temperature `T_new` via safeguarded Newton iteration.
    fn solve_step(
        &self,
        t_old: f64,
        dt_s: f64,
        p_elem: f64,
        t_food: f64,
        t_room: f64,
        room_rh: f64,
    ) -> Option<f64> {
        let c_over_dt = self.heat_capacity_j_k() / dt_s;
        let g_food = self.config.bath_to_food_h_w_m2_k * self.config.food_area_m2;
        let g_wall_conv = self.config.wall_loss_ua_w_k
            + self.config.air_conv_h_w_m2_k
                * self.config.surface_area_m2
                * self.config.open_surface_fraction;

        let mut t_new = t_old;
        for _ in 0..32 {
            let t_bar = 0.5 * (t_old + t_new);
            let (q_evap, dq_evap_dtbar, _, _) = self.evaporative_loss_w(t_bar, t_room, room_rh);
            let residual = c_over_dt * (t_new - t_old)
                - p_elem
                - g_food * (t_food - t_bar)
                - g_wall_conv * (t_room - t_bar)
                + q_evap;
            let jac = c_over_dt + 0.5 * (g_food + g_wall_conv + dq_evap_dtbar);
            if !(residual.is_finite() && jac.is_finite() && jac > 0.0) {
                return None;
            }
            let step = residual / jac;
            t_new -= step;
            if !(t_new.is_finite() && t_new > 250.0 && t_new < 373.15) {
                return None;
            }
            if step.abs() <= 1.0e-13 * t_new.abs().max(1.0) {
                return Some(t_new);
            }
        }
        None
    }
}

impl Component for WaterBathCirculatorComponent {
    type State = WaterBathCirculatorState;
    type Error = KitchenElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-thermal::facility::WaterBathCirculatorComponent",
        state_family: "water-bath-circulator",
        schema_grammar: "bath_temp_k f64",
        codec_grammar: "one u64 word: bath_temp_k bits",
        codec_version: 1,
    });

    fn encode_state(&self, state: &WaterBathCirculatorState, words: &mut Vec<u64>) -> bool {
        if !state.is_valid() {
            return false;
        }
        words.push(state.bath_temp_k.to_bits());
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<WaterBathCirculatorState> {
        let &[bits] = words else {
            return None;
        };
        let state = WaterBathCirculatorState {
            bath_temp_k: f64::from_bits(bits),
        };
        state.is_valid().then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([
            self.config.max_element_power_w.to_bits(),
            self.config.water_mass_kg.to_bits(),
            self.config.tub_heat_capacity_j_k.to_bits(),
            self.config.surface_area_m2.to_bits(),
            self.config.wall_loss_ua_w_k.to_bits(),
            self.config.open_surface_fraction.to_bits(),
            self.config.bath_to_food_h_w_m2_k.to_bits(),
            self.config.food_area_m2.to_bits(),
            self.config.proportional_gain_w_k.to_bits(),
            self.config.air_conv_h_w_m2_k.to_bits(),
            self.config.ambient_pressure_pa.to_bits(),
        ]);
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &WaterBathCirculatorState) -> Result<f64, KitchenElementError> {
        if !state.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "bath_temp_k [K]",
                value: state.bath_temp_k,
            });
        }
        finite("stored_energy_j [J]", self.heat_capacity_j_k() * state.bath_temp_k)
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Untold
    }

    fn propose(
        &self,
        old: &WaterBathCirculatorState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut WaterBathCirculatorState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("outputs", outputs.len(), 8)?;
        if !old.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "old.bath_temp_k [K]",
                value: old.bath_temp_k,
            });
        }
        let (v_rms, t_food, t_room, enable, setpoint_k, room_rh) = Self::parse_inputs(inputs)?;
        if setpoint_k >= 373.15 {
            return Err(KitchenElementError::Parameter {
                name: "sous-vide setpoint_k must remain strictly below 373.15 K",
                value: setpoint_k,
            });
        }

        let (p_elem, _, _) = self.element_power_and_derivs(old.bath_temp_k, enable, setpoint_k);
        let Some(t_new) = self.solve_step(old.bath_temp_k, dt_s, p_elem, t_food, t_room, room_rh)
        else {
            return Ok(Proposal::Shorten { dt_s: 0.5 * dt_s });
        };

        let t_bar = 0.5 * (old.bath_temp_k + t_new);
        let g_food = self.config.bath_to_food_h_w_m2_k * self.config.food_area_m2;
        let g_wall_conv = self.config.wall_loss_ua_w_k
            + self.config.air_conv_h_w_m2_k
                * self.config.surface_area_m2
                * self.config.open_surface_fraction;
        let q_food_in = g_food * (t_food - t_bar);
        let q_wall_conv_out = g_wall_conv * (t_bar - t_room);
        let (q_evap_out, _, _, _) = self.evaporative_loss_w(t_bar, t_room, room_rh);
        let q_room_in = -(q_wall_conv_out + q_evap_out);

        let stored_change_j = self.heat_capacity_j_k() * (t_new - old.bath_temp_k);
        let s_gen_elem = dt_s * p_elem / t_bar;
        let s_gen_food = dt_s * g_food * (t_food - t_bar) * (t_food - t_bar) / (t_food * t_bar);
        let s_gen_wall =
            dt_s * g_wall_conv * (t_room - t_bar) * (t_room - t_bar) / (t_room * t_bar);
        let s_gen_evap = if q_evap_out > 0.0 {
            dt_s * q_evap_out * (1.0 / t_room - 1.0 / t_bar).max(0.0)
        } else {
            0.0
        };
        let scale_j = dt_s * (p_elem.abs() + q_food_in.abs() + q_room_in.abs())
            + stored_change_j.abs();

        *new = WaterBathCirculatorState { bath_temp_k: t_new };
        outputs[0] = p_elem / v_rms;
        outputs[1] = q_food_in;
        outputs[2] = q_room_in;
        outputs[3] = t_new;
        outputs[4] = p_elem;
        outputs[5] = -q_food_in;
        outputs[6] = q_evap_out;
        outputs[7] = q_wall_conv_out;

        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j: dt_s * p_elem,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: (s_gen_elem + s_gen_food + s_gen_wall + s_gen_evap).max(0.0),
            energy_tolerance_j: roundoff(scale_j) + 1.0e-9 * scale_j.max(1.0),
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for WaterBathCirculatorComponent {
    fn jvp(
        &self,
        old: &WaterBathCirculatorState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("d_inputs", d_inputs.len(), 6)?;
        check_len("d_outputs", d_outputs.len(), 8)?;
        inputs_finite(d_inputs)?;
        let (v_rms, t_food, t_room, enable, setpoint_k, room_rh) = Self::parse_inputs(inputs)?;

        let (p_elem, dp_denable, dp_dset) =
            self.element_power_and_derivs(old.bath_temp_k, enable, setpoint_k);
        let dp_elem = dp_denable * d_inputs[3] + dp_dset * d_inputs[4];
        let t_new = self
            .solve_step(old.bath_temp_k, dt_s, p_elem, t_food, t_room, room_rh)
            .ok_or(KitchenElementError::Parameter {
                name: "water bath step did not converge for jvp",
                value: dt_s,
            })?;
        let t_bar = 0.5 * (old.bath_temp_k + t_new);
        let c_over_dt = self.heat_capacity_j_k() / dt_s;
        let g_food = self.config.bath_to_food_h_w_m2_k * self.config.food_area_m2;
        let g_wall_conv = self.config.wall_loss_ua_w_k
            + self.config.air_conv_h_w_m2_k
                * self.config.surface_area_m2
                * self.config.open_surface_fraction;
        let (_, dq_evap_dtbar, dq_evap_dtroom, dq_evap_drh) =
            self.evaporative_loss_w(t_bar, t_room, room_rh);

        let jac = c_over_dt + 0.5 * (g_food + g_wall_conv + dq_evap_dtbar);
        let rhs = dp_elem + g_food * d_inputs[1] + g_wall_conv * d_inputs[2]
            - dq_evap_dtroom * d_inputs[2]
            - dq_evap_drh * d_inputs[5];
        let dt_new = rhs / jac;
        let dt_bar = 0.5 * dt_new;

        let d_current = (dp_elem * v_rms - p_elem * d_inputs[0]) / (v_rms * v_rms);
        let dq_food_in = g_food * (d_inputs[1] - dt_bar);
        let dq_wall_out = g_wall_conv * (dt_bar - d_inputs[2]);
        let dq_evap_out =
            dq_evap_dtbar * dt_bar + dq_evap_dtroom * d_inputs[2] + dq_evap_drh * d_inputs[5];
        let dq_room_in = -(dq_wall_out + dq_evap_out);

        d_outputs[0] = d_current;
        d_outputs[1] = dq_food_in;
        d_outputs[2] = dq_room_in;
        d_outputs[3] = dt_new;
        d_outputs[4] = dp_elem;
        d_outputs[5] = -dq_food_in;
        d_outputs[6] = dq_evap_out;
        d_outputs[7] = dq_wall_out;
        Ok(())
    }

    fn vjp(
        &self,
        old: &WaterBathCirculatorState,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("bar_outputs", bar_outputs.len(), 8)?;
        check_len("bar_inputs", bar_inputs.len(), 6)?;
        inputs_finite(bar_outputs)?;
        let (v_rms, t_food, t_room, enable, setpoint_k, room_rh) = Self::parse_inputs(inputs)?;

        let (p_elem, dp_denable, dp_dset) =
            self.element_power_and_derivs(old.bath_temp_k, enable, setpoint_k);
        let t_new = self
            .solve_step(old.bath_temp_k, dt_s, p_elem, t_food, t_room, room_rh)
            .ok_or(KitchenElementError::Parameter {
                name: "water bath step did not converge for vjp",
                value: dt_s,
            })?;
        let t_bar = 0.5 * (old.bath_temp_k + t_new);
        let c_over_dt = self.heat_capacity_j_k() / dt_s;
        let g_food = self.config.bath_to_food_h_w_m2_k * self.config.food_area_m2;
        let g_wall_conv = self.config.wall_loss_ua_w_k
            + self.config.air_conv_h_w_m2_k
                * self.config.surface_area_m2
                * self.config.open_surface_fraction;
        let (_, dq_evap_dtbar, dq_evap_dtroom, dq_evap_drh) =
            self.evaporative_loss_w(t_bar, t_room, room_rh);
        let jac = c_over_dt + 0.5 * (g_food + g_wall_conv + dq_evap_dtbar);

        let b_q_food_in = bar_outputs[1] - bar_outputs[5];
        let b_q_evap_out = bar_outputs[6] - bar_outputs[2];
        let b_q_wall_out = bar_outputs[7] - bar_outputs[2];

        let b_t_bar =
            -g_food * b_q_food_in + g_wall_conv * b_q_wall_out + dq_evap_dtbar * b_q_evap_out;
        let b_t_new = bar_outputs[3] + 0.5 * b_t_bar;
        let b_rhs = b_t_new / jac;

        let b_p_elem = bar_outputs[0] / v_rms + bar_outputs[4] + b_rhs;
        bar_inputs[0] = -bar_outputs[0] * p_elem / (v_rms * v_rms);
        bar_inputs[1] = g_food * (b_q_food_in + b_rhs);
        bar_inputs[2] =
            -g_wall_conv * b_q_wall_out + dq_evap_dtroom * b_q_evap_out + (g_wall_conv - dq_evap_dtroom) * b_rhs;
        bar_inputs[3] = dp_denable * b_p_elem;
        bar_inputs[4] = dp_dset * b_p_elem;
        bar_inputs[5] = dq_evap_drh * (b_q_evap_out - b_rhs);
        Ok(())
    }
}

// ===========================================================================
// 3. AirFryerCavityComponent (Impinging-Jet High-Velocity Convection Air Fryer)
// ===========================================================================

/// Physical parameters of a commercial/countertop impinging-jet air fryer.
#[derive(Debug, Clone, PartialEq)]
pub struct AirFryerCavityConfig {
    /// Heating element electrical input [W] (`> 0`).
    pub element_power_w: f64,
    /// Thermal capacity of liner, basket, fan, and cavity air [J / K] (`> 0`).
    pub cavity_heat_capacity_j_k: f64,
    /// Conductive + ambient wall heat loss conductance [W / K] (`>= 0`).
    pub wall_loss_ua_w_k: f64,
    /// Exhaust vent mass flow rate times air specific heat (`rho * V_dot * c_p`) [W / K] (`>= 0`).
    pub vent_conductance_w_k: f64,
    /// Exposed food basket surface area [m^2] (`>= 0`).
    pub food_area_m2: f64,
    /// Impinging-jet convective HTC to food [W / (m^2 K)] (`> 0`), computed from
    /// [`martin_1977_round_nozzle_array_nu`] or a declared measured identification.
    pub impinging_h_w_m2_k: f64,
    /// Thermostat hysteresis deadband [K] (`> 0`).
    pub thermostat_differential_k: f64,
}

impl AirFryerCavityConfig {
    /// Construct an air fryer whose food-surface HTC is derived directly from
    /// Martin (1977) round-nozzle-array impinging-jet correlation.
    #[allow(clippy::too_many_arguments)]
    pub fn from_martin_impingement(
        element_power_w: f64,
        cavity_heat_capacity_j_k: f64,
        wall_loss_ua_w_k: f64,
        vent_conductance_w_k: f64,
        food_area_m2: f64,
        nozzle_diameter_m: f64,
        jet_velocity_m_s: f64,
        h_over_d: f64,
        open_area_ratio: f64,
        air_k_w_m_k: f64,
        air_nu_m2_s: f64,
        air_pr: f64,
        thermostat_differential_k: f64,
    ) -> Result<Self, KitchenElementError> {
        let d = positive("nozzle_diameter_m [m]", nozzle_diameter_m)?;
        let v = positive("jet_velocity_m_s [m/s]", jet_velocity_m_s)?;
        let k = positive("air_k_w_m_k [W/(m K)]", air_k_w_m_k)?;
        let nu_visc = positive("air_nu_m2_s [m^2/s]", air_nu_m2_s)?;
        let re = v * d / nu_visc;
        let nu_jet = martin_1977_round_nozzle_array_nu(re, air_pr, h_over_d, open_area_ratio)?;
        let h_imp = nu_jet * k / d;
        let cfg = Self {
            element_power_w,
            cavity_heat_capacity_j_k,
            wall_loss_ua_w_k,
            vent_conductance_w_k,
            food_area_m2,
            impinging_h_w_m2_k: h_imp,
            thermostat_differential_k,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate physical configuration bounds.
    pub fn validate(&self) -> Result<(), KitchenElementError> {
        positive("element_power_w [W]", self.element_power_w)?;
        positive("cavity_heat_capacity_j_k [J/K]", self.cavity_heat_capacity_j_k)?;
        non_negative("wall_loss_ua_w_k [W/K]", self.wall_loss_ua_w_k)?;
        non_negative("vent_conductance_w_k [W/K]", self.vent_conductance_w_k)?;
        non_negative("food_area_m2 [m^2]", self.food_area_m2)?;
        positive("impinging_h_w_m2_k [W/(m^2 K)]", self.impinging_h_w_m2_k)?;
        positive(
            "thermostat_differential_k [K]",
            self.thermostat_differential_k,
        )?;
        Ok(())
    }
}

/// Accepted state of [`AirFryerCavityComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct AirFryerCavityState {
    /// Cavity air + liner/basket temperature [K].
    pub cavity_temp_k: f64,
    /// Thermostat relay state (`true` = heating element energized).
    pub heating: bool,
}

impl AirFryerCavityState {
    /// Initial cavity state at `initial_temp_k` [K].
    pub fn at_temperature(initial_temp_k: f64) -> Result<Self, KitchenElementError> {
        Ok(Self {
            cavity_temp_k: temperature("initial_temp_k [K]", initial_temp_k)?,
            heating: false,
        })
    }

    fn is_valid(&self) -> bool {
        self.cavity_temp_k.is_finite() && self.cavity_temp_k > 0.0
    }
}

/// Impinging-jet convection air fryer cavity (`Component` v1 + `PortTangent`).
///
/// Ports:
/// - `supply_power`: `Power(Electrical)` `EffortIn` (in: `V_rms [V]`, out: `I [A]`)
/// - `food_surface`: `Heat` `EffortIn` (in: `T_food [K]`, out: heat rate INTO cavity `[W]`)
/// - `room_ambient`: `Heat` `EffortIn` (in: `T_room [K]`, out: heat rate INTO cavity `[W]`)
/// - `control`: `SignalIn` width 2 (`[enable in 0..=1, setpoint_k > 0]`)
/// - `telemetry`: `SignalOut` width 5 (`[cavity_temp_k, element_w, food_heat_delivered_w, loss_and_vent_w, impinging_h_w_m2_k]`)
#[derive(Debug, Clone)]
pub struct AirFryerCavityComponent {
    config: AirFryerCavityConfig,
    ports: [PortSpec; 5],
}

impl AirFryerCavityComponent {
    /// Construct a validated impinging-jet air fryer cavity component.
    pub fn new(config: AirFryerCavityConfig) -> Result<Self, KitchenElementError> {
        config.validate()?;
        Ok(Self {
            config,
            ports: [
                electrical_power_port("supply_power", PortRole::EffortIn)?,
                heat_port("food_surface", PortRole::EffortIn)?,
                heat_port("room_ambient", PortRole::EffortIn)?,
                signal_in_port("control", 2)?,
                signal_out_port("telemetry", 5)?,
            ],
        })
    }

    /// Borrow configuration parameters.
    #[must_use]
    pub const fn config(&self) -> &AirFryerCavityConfig {
        &self.config
    }

    fn thermostat_next(&self, old: &AirFryerCavityState, setpoint_k: f64) -> bool {
        let on_threshold = setpoint_k - self.config.thermostat_differential_k;
        if old.cavity_temp_k <= on_threshold {
            true
        } else if old.cavity_temp_k >= setpoint_k {
            false
        } else {
            old.heating
        }
    }

    fn parse_inputs(inputs: &[f64]) -> Result<(f64, f64, f64, f64, f64), KitchenElementError> {
        check_len("inputs", inputs.len(), 5)?;
        let v_rms = positive("supply_voltage_v [V]", inputs[0])?;
        let t_food = temperature("food_temp_k [K]", inputs[1])?;
        let t_room = temperature("room_temp_k [K]", inputs[2])?;
        let enable = unit_interval("enable", inputs[3])?;
        let setpoint_k = temperature("setpoint_k [K]", inputs[4])?;
        Ok((v_rms, t_food, t_room, enable, setpoint_k))
    }
}

impl Component for AirFryerCavityComponent {
    type State = AirFryerCavityState;
    type Error = KitchenElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-thermal::facility::AirFryerCavityComponent",
        state_family: "air-fryer-cavity",
        schema_grammar: "cavity_temp_k f64; heating u64 (0|1)",
        codec_grammar: "two u64 words: cavity_temp_k bits, heating flag",
        codec_version: 1,
    });

    fn encode_state(&self, state: &AirFryerCavityState, words: &mut Vec<u64>) -> bool {
        if !state.is_valid() {
            return false;
        }
        words.extend([state.cavity_temp_k.to_bits(), u64::from(state.heating)]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<AirFryerCavityState> {
        let &[t_bits, heat_word] = words else {
            return None;
        };
        let heating = match heat_word {
            0 => false,
            1 => true,
            _ => return None,
        };
        let state = AirFryerCavityState {
            cavity_temp_k: f64::from_bits(t_bits),
            heating,
        };
        state.is_valid().then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([
            self.config.element_power_w.to_bits(),
            self.config.cavity_heat_capacity_j_k.to_bits(),
            self.config.wall_loss_ua_w_k.to_bits(),
            self.config.vent_conductance_w_k.to_bits(),
            self.config.food_area_m2.to_bits(),
            self.config.impinging_h_w_m2_k.to_bits(),
            self.config.thermostat_differential_k.to_bits(),
        ]);
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(&self, state: &AirFryerCavityState) -> Result<f64, KitchenElementError> {
        if !state.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "cavity_temp_k [K]",
                value: state.cavity_temp_k,
            });
        }
        finite(
            "stored_energy_j [J]",
            self.config.cavity_heat_capacity_j_k * state.cavity_temp_k,
        )
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Untold
    }

    fn propose(
        &self,
        old: &AirFryerCavityState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut AirFryerCavityState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("outputs", outputs.len(), 8)?;
        if !old.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "old.cavity_temp_k [K]",
                value: old.cavity_temp_k,
            });
        }
        let (v_rms, t_food, t_room, enable, setpoint_k) = Self::parse_inputs(inputs)?;
        let heating = self.thermostat_next(old, setpoint_k);
        let p_elem = if heating {
            enable * self.config.element_power_w
        } else {
            0.0
        };
        let c_j_k = self.config.cavity_heat_capacity_j_k;
        let g_food = self.config.impinging_h_w_m2_k * self.config.food_area_m2;
        let g_room = self.config.wall_loss_ua_w_k + self.config.vent_conductance_w_k;
        let g_tot = g_food + g_room;

        if 0.5 * g_tot * dt_s >= c_j_k {
            return Ok(Proposal::Shorten {
                dt_s: (c_j_k / g_tot).min(0.5 * dt_s),
            });
        }

        let c_over_dt = c_j_k / dt_s;
        let delta_t = (p_elem
            + g_food * (t_food - old.cavity_temp_k)
            + g_room * (t_room - old.cavity_temp_k))
            / (c_over_dt + 0.5 * g_tot);
        let t_new = old.cavity_temp_k + delta_t;
        if !(delta_t.is_finite() && t_new.is_finite() && t_new > 0.0) {
            return Ok(Proposal::Shorten { dt_s: 0.5 * dt_s });
        }

        let t_bar = old.cavity_temp_k + 0.5 * delta_t;
        let q_food_in = g_food * (t_food - t_bar);
        let q_room_in = g_room * (t_room - t_bar);
        let stored_change_j = c_j_k * delta_t;
        let s_gen = (dt_s * p_elem / t_bar
            + dt_s * g_food * (t_food - t_bar) * (t_food - t_bar) / (t_food * t_bar)
            + dt_s * g_room * (t_room - t_bar) * (t_room - t_bar) / (t_room * t_bar))
            .max(0.0);
        let scale_j = dt_s * (p_elem.abs() + q_food_in.abs() + q_room_in.abs())
            + stored_change_j.abs();

        *new = AirFryerCavityState {
            cavity_temp_k: t_new,
            heating,
        };
        outputs[0] = p_elem / v_rms;
        outputs[1] = q_food_in;
        outputs[2] = q_room_in;
        outputs[3] = t_new;
        outputs[4] = p_elem;
        outputs[5] = -q_food_in;
        outputs[6] = -q_room_in;
        outputs[7] = self.config.impinging_h_w_m2_k;

        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j: dt_s * p_elem,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: s_gen,
            energy_tolerance_j: roundoff(scale_j),
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for AirFryerCavityComponent {
    fn jvp(
        &self,
        old: &AirFryerCavityState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("d_inputs", d_inputs.len(), 5)?;
        check_len("d_outputs", d_outputs.len(), 8)?;
        inputs_finite(d_inputs)?;
        let (v_rms, _, _, enable, setpoint_k) = Self::parse_inputs(inputs)?;
        let heating = self.thermostat_next(old, setpoint_k);
        let p_coeff = if heating {
            self.config.element_power_w
        } else {
            0.0
        };
        let p_elem = enable * p_coeff;
        let dp_elem = d_inputs[3] * p_coeff;

        let g_food = self.config.impinging_h_w_m2_k * self.config.food_area_m2;
        let g_room = self.config.wall_loss_ua_w_k + self.config.vent_conductance_w_k;
        let denom = self.config.cavity_heat_capacity_j_k / dt_s + 0.5 * (g_food + g_room);
        let dt_new = (dp_elem + g_food * d_inputs[1] + g_room * d_inputs[2]) / denom;
        let dt_bar = 0.5 * dt_new;

        let d_current = (dp_elem * v_rms - p_elem * d_inputs[0]) / (v_rms * v_rms);
        let dq_food = g_food * (d_inputs[1] - dt_bar);
        let dq_room = g_room * (d_inputs[2] - dt_bar);

        d_outputs[0] = d_current;
        d_outputs[1] = dq_food;
        d_outputs[2] = dq_room;
        d_outputs[3] = dt_new;
        d_outputs[4] = dp_elem;
        d_outputs[5] = -dq_food;
        d_outputs[6] = -dq_room;
        d_outputs[7] = 0.0;
        Ok(())
    }

    fn vjp(
        &self,
        old: &AirFryerCavityState,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("bar_outputs", bar_outputs.len(), 8)?;
        check_len("bar_inputs", bar_inputs.len(), 5)?;
        inputs_finite(bar_outputs)?;
        let (v_rms, _, _, enable, setpoint_k) = Self::parse_inputs(inputs)?;
        let heating = self.thermostat_next(old, setpoint_k);
        let p_coeff = if heating {
            self.config.element_power_w
        } else {
            0.0
        };
        let p_elem = enable * p_coeff;

        let g_food = self.config.impinging_h_w_m2_k * self.config.food_area_m2;
        let g_room = self.config.wall_loss_ua_w_k + self.config.vent_conductance_w_k;
        let denom = self.config.cavity_heat_capacity_j_k / dt_s + 0.5 * (g_food + g_room);

        let b_q_food = bar_outputs[1] - bar_outputs[5];
        let b_q_room = bar_outputs[2] - bar_outputs[6];
        let b_t_bar = -g_food * b_q_food - g_room * b_q_room;
        let b_rhs = (bar_outputs[3] + 0.5 * b_t_bar) / denom;
        let b_p_elem = bar_outputs[0] / v_rms + bar_outputs[4] + b_rhs;

        bar_inputs[0] = -bar_outputs[0] * p_elem / (v_rms * v_rms);
        bar_inputs[1] = g_food * (b_q_food + b_rhs);
        bar_inputs[2] = g_room * (b_q_room + b_rhs);
        bar_inputs[3] = p_coeff * b_p_elem;
        bar_inputs[4] = 0.0;
        Ok(())
    }
}

// ===========================================================================
// 4. RadiantToasterComponent (3-Surface Gray-Diffuse Enclosure Dual-Side Toaster)
// ===========================================================================

/// Physical parameters of a dual-sided radiant toaster (pop-up or conveyor).
#[derive(Debug, Clone, PartialEq)]
pub struct RadiantToasterConfig {
    /// Rated electrical power of all active heater elements [W] (`> 0`).
    pub element_power_w: f64,
    /// Total element thermal mass (nichrome ribbon / quartz tubes) [J / K] (`> 0`).
    pub element_heat_capacity_j_k: f64,
    /// Single slice face width [m] (`> 0`).
    pub slice_width_m: f64,
    /// Single slice face height [m] (`> 0`).
    pub slice_height_m: f64,
    /// Gap between heater plane and toast face [m] (`> 0`).
    pub element_to_toast_gap_m: f64,
    /// Number of toasted faces (`2` per slice for dual-sided toasting, `>= 1`).
    pub toast_face_count: usize,
    /// Enclosing slot/chassis internal area per face pair [m^2] (`> 0`).
    pub chassis_area_m2: f64,
    /// Gray emissivities `[element, toast, chassis]` each in `(0, 1)`.
    pub emissivities: [f64; 3],
    /// Convective conductance from hot elements to slot air/chassis [W / K] (`>= 0`).
    pub element_conv_to_chassis_w_k: f64,
}

impl RadiantToasterConfig {
    /// Validate physical toaster parameters.
    pub fn validate(&self) -> Result<(), KitchenElementError> {
        positive("element_power_w [W]", self.element_power_w)?;
        positive("element_heat_capacity_j_k [J/K]", self.element_heat_capacity_j_k)?;
        positive("slice_width_m [m]", self.slice_width_m)?;
        positive("slice_height_m [m]", self.slice_height_m)?;
        positive("element_to_toast_gap_m [m]", self.element_to_toast_gap_m)?;
        if self.toast_face_count == 0 {
            return Err(KitchenElementError::Parameter {
                name: "toast_face_count",
                value: 0.0,
            });
        }
        positive("chassis_area_m2 [m^2]", self.chassis_area_m2)?;
        for &eps in &self.emissivities {
            if !(eps.is_finite() && eps > 0.0 && eps < 1.0) {
                return Err(KitchenElementError::Parameter {
                    name: "toaster emissivity must lie in (0, 1)",
                    value: eps,
                });
            }
        }
        non_negative(
            "element_conv_to_chassis_w_k [W/K]",
            self.element_conv_to_chassis_w_k,
        )?;
        Ok(())
    }

    /// Standard 2-slice commercial pop-up toaster (`1800 W`, 4 toasted faces,
    /// `110 mm x 110 mm` slice, `16 mm` element-to-slice gap).
    #[must_use]
    pub const fn commercial_two_slice() -> Self {
        Self {
            element_power_w: 1_800.0,
            element_heat_capacity_j_k: 45.0,
            slice_width_m: 0.11,
            slice_height_m: 0.11,
            element_to_toast_gap_m: 0.016,
            toast_face_count: 4,
            chassis_area_m2: 0.09,
            emissivities: [0.88, 0.85, 0.25],
            element_conv_to_chassis_w_k: 0.45,
        }
    }
}

/// Accepted state of [`RadiantToasterComponent`].
#[derive(Debug, Clone, PartialEq)]
pub struct RadiantToasterState {
    /// Heater element temperature [K].
    pub element_temp_k: f64,
}

impl RadiantToasterState {
    /// Initial toaster element state at `initial_temp_k` [K].
    pub fn at_temperature(initial_temp_k: f64) -> Result<Self, KitchenElementError> {
        Ok(Self {
            element_temp_k: temperature("initial_temp_k [K]", initial_temp_k)?,
        })
    }

    fn is_valid(&self) -> bool {
        self.element_temp_k.is_finite() && self.element_temp_k > 0.0
    }
}

/// Exact `3x3` linear solver (Gaussian elimination with partial pivoting) for
/// the 3-surface gray-diffuse enclosure radiosity system.
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut pivot_row = col;
        let mut pivot_abs = a[col][col].abs();
        for (row, r_vals) in a.iter().enumerate().skip(col + 1) {
            if r_vals[col].abs() > pivot_abs {
                pivot_abs = r_vals[col].abs();
                pivot_row = row;
            }
        }
        if !(pivot_abs.is_finite() && pivot_abs > 1.0e-30) {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let diag = a[col][col];
        for row in (col + 1)..3 {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            for k in (col + 1)..3 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0; 3];
    for row in (0..3).rev() {
        let mut sum = b[row];
        for k in (row + 1)..3 {
            sum -= a[row][k] * x[k];
        }
        x[row] = sum / a[row][row];
        if !x[row].is_finite() {
            return None;
        }
    }
    Some(x)
}

/// Precomputed exact linear radiosity transfer matrix `M` [m^2] mapping
/// blackbody emissive powers `E_b = [sigma T_0^4, sigma T_1^4, sigma T_2^4]`
/// to outward net radiative heat rates `Q_i = sum_j M[i][j] * E_b[j]` [W],
/// satisfying exact reciprocity `M[i][j] = M[j][i]` and exact closure
/// `sum_i M[i][j] = 0` for all `j`.
fn enclosure_radiation_matrix(areas: [f64; 3], f: [[f64; 3]; 3], eps: [f64; 3]) -> Option<[[f64; 3]; 3]> {
    // Surface equation:
    // (A_i * eps_i / (1 - eps_i) + sum_{k!=i} A_i F_{ik}) * J_i - sum_{k!=i} A_i F_{ik} J_k
    //   = (A_i * eps_i / (1 - eps_i)) * E_{b,i}
    // And Q_i = (A_i * eps_i / (1 - eps_i)) * (E_{b,i} - J_i).
    let mut c_surf = [0.0; 3];
    for i in 0..3 {
        c_surf[i] = areas[i] * eps[i] / (1.0 - eps[i]);
    }
    let mut mat = [[0.0; 3]; 3];
    for i in 0..3 {
        let mut off_sum = 0.0;
        for j in 0..3 {
            if i != j {
                let g_ij = areas[i] * f[i][j];
                mat[i][j] = -g_ij;
                off_sum += g_ij;
            }
        }
        mat[i][i] = c_surf[i] + off_sum;
    }

    // Solve for each column j of J wrt E_{b,j} = 1.
    let mut transfer = [[0.0; 3]; 3];
    for j in 0..3 {
        let mut rhs = [0.0; 3];
        rhs[j] = c_surf[j];
        let j_col = solve_3x3(mat, rhs)?;
        for i in 0..3 {
            let delta = if i == j { 1.0 } else { 0.0 };
            transfer[i][j] = c_surf[i] * (delta - j_col[i]);
        }
    }
    Some(transfer)
}

/// Dual-sided radiant toaster (`Component` v1 + `PortTangent`) with exact
/// 3-surface gray-diffuse Stefan-Boltzmann radiosity closure.
///
/// Ports:
/// - `supply_power`: `Power(Electrical)` `EffortIn` (in: `V_rms [V]`, out: `I [A]`)
/// - `toast_surface`: `Heat` `EffortIn` (in: `T_toast [K]`, out: heat rate INTO toaster from toast `[W]`)
/// - `chassis_ambient`: `Heat` `EffortIn` (in: `T_chassis [K]`, out: heat rate INTO toaster from chassis `[W]`)
/// - `control`: `SignalIn` width 1 (`[duty in 0..=1]`)
/// - `telemetry`: `SignalOut` width 5 (`[element_temp_k, element_w, toast_absorbed_w, chassis_loss_w, view_factor_elem_to_toast]`)
#[derive(Debug, Clone)]
pub struct RadiantToasterComponent {
    config: RadiantToasterConfig,
    view_factor_elem_to_toast: f64,
    rad_matrix: [[f64; 3]; 3],
    ports: [PortSpec; 5],
}

impl RadiantToasterComponent {
    /// Construct a validated dual-sided radiant toaster component.
    pub fn new(config: RadiantToasterConfig) -> Result<Self, KitchenElementError> {
        config.validate()?;
        let f12 = parallel_rectangles_view_factor(
            config.slice_width_m,
            config.slice_height_m,
            config.element_to_toast_gap_m,
        )?;
        let a_toast = config.slice_width_m * config.slice_height_m * (config.toast_face_count as f64);
        let a_elem = a_toast;
        let a_chassis = config.chassis_area_m2;
        let f13 = (1.0 - f12).max(0.0);
        let f31 = a_elem * f13 / a_chassis;
        let f32 = a_toast * f13 / a_chassis;
        let f33 = 1.0 - f31 - f32;
        if f33 < 0.0 {
            return Err(KitchenElementError::Parameter {
                name: "chassis_area_m2 too small to close 3-surface enclosure (F33 < 0)",
                value: a_chassis,
            });
        }
        let view_factors = [
            [0.0, f12, f13],
            [f12, 0.0, f13],
            [f31, f32, f33],
        ];
        let rad_matrix = enclosure_radiation_matrix(
            [a_elem, a_toast, a_chassis],
            view_factors,
            config.emissivities,
        )
        .ok_or(KitchenElementError::Parameter {
            name: "radiant toaster enclosure matrix singular",
            value: f12,
        })?;
        Ok(Self {
            config,
            view_factor_elem_to_toast: f12,
            rad_matrix,
            ports: [
                electrical_power_port("supply_power", PortRole::EffortIn)?,
                heat_port("toast_surface", PortRole::EffortIn)?,
                heat_port("chassis_ambient", PortRole::EffortIn)?,
                signal_in_port("control", 1)?,
                signal_out_port("telemetry", 5)?,
            ],
        })
    }

    /// Borrow configuration parameters.
    #[must_use]
    pub const fn config(&self) -> &RadiantToasterConfig {
        &self.config
    }

    /// Analytical view factor from heater elements to toast faces.
    #[must_use]
    pub const fn view_factor_elem_to_toast(&self) -> f64 {
        self.view_factor_elem_to_toast
    }

    /// Net outward radiative heat `[Q_elem, Q_toast, Q_chassis]` [W] at temperatures
    /// `[t_elem, t_toast, t_chassis]` [K]. Always sums to `0` up to roundoff.
    fn net_radiative_out_w(&self, t_elem: f64, t_toast: f64, t_chassis: f64) -> [f64; 3] {
        let eb = [
            STEFAN_BOLTZMANN * pow4(t_elem),
            STEFAN_BOLTZMANN * pow4(t_toast),
            STEFAN_BOLTZMANN * pow4(t_chassis),
        ];
        let mut q = [0.0; 3];
        for i in 0..3 {
            q[i] = self.rad_matrix[i][0] * eb[0]
                + self.rad_matrix[i][1] * eb[1]
                + self.rad_matrix[i][2] * eb[2];
        }
        q
    }

    fn solve_step(
        &self,
        t_old: f64,
        dt_s: f64,
        p_elem: f64,
        t_toast: f64,
        t_chassis: f64,
    ) -> Option<f64> {
        let c_over_dt = self.config.element_heat_capacity_j_k / dt_s;
        let g_conv = self.config.element_conv_to_chassis_w_k;
        let m00 = self.rad_matrix[0][0];
        let eb_other = self.rad_matrix[0][1] * STEFAN_BOLTZMANN * pow4(t_toast)
            + self.rad_matrix[0][2] * STEFAN_BOLTZMANN * pow4(t_chassis);

        let mut t_new = t_old;
        for _ in 0..40 {
            let t_bar = 0.5 * (t_old + t_new);
            let q_elem_rad = m00 * STEFAN_BOLTZMANN * pow4(t_bar) + eb_other;
            let residual = c_over_dt * (t_new - t_old)
                - p_elem
                + q_elem_rad
                + g_conv * (t_bar - t_chassis);
            let dq_dtbar = 4.0 * m00 * STEFAN_BOLTZMANN * (t_bar * t_bar * t_bar);
            let jac = c_over_dt + 0.5 * (dq_dtbar + g_conv);
            if !(residual.is_finite() && jac.is_finite() && jac > 0.0) {
                return None;
            }
            let step = residual / jac;
            t_new -= step;
            if !(t_new.is_finite() && t_new > 100.0 && t_new < 3_500.0) {
                return None;
            }
            if step.abs() <= 1.0e-13 * t_new.abs().max(1.0) {
                return Some(t_new);
            }
        }
        None
    }

    fn parse_inputs(inputs: &[f64]) -> Result<(f64, f64, f64, f64), KitchenElementError> {
        check_len("inputs", inputs.len(), 4)?;
        let v_rms = positive("supply_voltage_v [V]", inputs[0])?;
        let t_toast = temperature("toast_temp_k [K]", inputs[1])?;
        let t_chassis = temperature("chassis_temp_k [K]", inputs[2])?;
        let duty = unit_interval("duty", inputs[3])?;
        Ok((v_rms, t_toast, t_chassis, duty))
    }
}

impl Component for RadiantToasterComponent {
    type State = RadiantToasterState;
    type Error = KitchenElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-thermal::facility::RadiantToasterComponent",
        state_family: "radiant-toaster",
        schema_grammar: "element_temp_k f64",
        codec_grammar: "one u64 word: element_temp_k bits",
        codec_version: 1,
    });

    fn encode_state(&self, state: &RadiantToasterState, words: &mut Vec<u64>) -> bool {
        if !state.is_valid() {
            return false;
        }
        words.push(state.element_temp_k.to_bits());
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<RadiantToasterState> {
        let &[bits] = words else {
            return None;
        };
        let state = RadiantToasterState {
            element_temp_k: f64::from_bits(bits),
        };
        state.is_valid().then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.extend([
            self.config.element_power_w.to_bits(),
            self.config.element_heat_capacity_j_k.to_bits(),
            self.config.slice_width_m.to_bits(),
            self.config.slice_height_m.to_bits(),
            self.config.element_to_toast_gap_m.to_bits(),
            self.config.toast_face_count as u64,
            self.config.chassis_area_m2.to_bits(),
            self.config.emissivities[0].to_bits(),
            self.config.emissivities[1].to_bits(),
            self.config.emissivities[2].to_bits(),
            self.config.element_conv_to_chassis_w_k.to_bits(),
        ]);
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &RadiantToasterState) -> Result<f64, KitchenElementError> {
        if !state.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "element_temp_k [K]",
                value: state.element_temp_k,
            });
        }
        finite(
            "stored_energy_j [J]",
            self.config.element_heat_capacity_j_k * state.element_temp_k,
        )
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Untold
    }

    fn propose(
        &self,
        old: &RadiantToasterState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut RadiantToasterState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("outputs", outputs.len(), 8)?;
        if !old.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "old.element_temp_k [K]",
                value: old.element_temp_k,
            });
        }
        let (v_rms, t_toast, t_chassis, duty) = Self::parse_inputs(inputs)?;
        let p_elem = duty * self.config.element_power_w;
        let Some(t_new) = self.solve_step(old.element_temp_k, dt_s, p_elem, t_toast, t_chassis)
        else {
            return Ok(Proposal::Shorten { dt_s: 0.5 * dt_s });
        };

        let t_bar = 0.5 * (old.element_temp_k + t_new);
        let q_rad = self.net_radiative_out_w(t_bar, t_toast, t_chassis);
        let q_conv_chassis = self.config.element_conv_to_chassis_w_k * (t_bar - t_chassis);
        // Port sign: heat rate INTO the toaster component.
        // Because q_rad[0] + q_rad[1] + q_rad[2] == 0:
        //   q_toast_in + q_chassis_in = q_rad[1] + q_rad[2] - q_conv_chassis
        //                             = -q_rad[0] - q_conv_chassis
        let q_toast_in = q_rad[1];
        let q_chassis_in = q_rad[2] - q_conv_chassis;
        let stored_change_j = self.config.element_heat_capacity_j_k * (t_new - old.element_temp_k);

        let s_gen_elem = dt_s * p_elem / t_bar;
        let s_gen_rad = -dt_s * (q_rad[0] / t_bar + q_rad[1] / t_toast + q_rad[2] / t_chassis);
        let s_gen_conv = dt_s
            * self.config.element_conv_to_chassis_w_k
            * (t_bar - t_chassis)
            * (t_bar - t_chassis)
            / (t_bar * t_chassis);
        let scale_j = dt_s * (p_elem.abs() + q_toast_in.abs() + q_chassis_in.abs())
            + stored_change_j.abs();

        *new = RadiantToasterState {
            element_temp_k: t_new,
        };
        outputs[0] = p_elem / v_rms;
        outputs[1] = q_toast_in;
        outputs[2] = q_chassis_in;
        outputs[3] = t_new;
        outputs[4] = p_elem;
        outputs[5] = -q_toast_in;
        outputs[6] = -q_chassis_in;
        outputs[7] = self.view_factor_elem_to_toast;

        Ok(Proposal::Step(Receipt {
            stored_change_j,
            dissipated_j: dt_s * p_elem,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: (s_gen_elem + s_gen_rad + s_gen_conv).max(0.0),
            energy_tolerance_j: roundoff(scale_j) + 1.0e-9 * scale_j.max(1.0),
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for RadiantToasterComponent {
    fn jvp(
        &self,
        old: &RadiantToasterState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("d_inputs", d_inputs.len(), 4)?;
        check_len("d_outputs", d_outputs.len(), 8)?;
        inputs_finite(d_inputs)?;
        let (v_rms, t_toast, t_chassis, duty) = Self::parse_inputs(inputs)?;
        let p_elem = duty * self.config.element_power_w;
        let dp_elem = d_inputs[3] * self.config.element_power_w;
        let t_new = self
            .solve_step(old.element_temp_k, dt_s, p_elem, t_toast, t_chassis)
            .ok_or(KitchenElementError::Parameter {
                name: "radiant toaster step did not converge for jvp",
                value: dt_s,
            })?;
        let t_bar = 0.5 * (old.element_temp_k + t_new);
        let c_over_dt = self.config.element_heat_capacity_j_k / dt_s;
        let g_conv = self.config.element_conv_to_chassis_w_k;

        let deb_dt = [
            4.0 * STEFAN_BOLTZMANN * (t_bar * t_bar * t_bar),
            4.0 * STEFAN_BOLTZMANN * (t_toast * t_toast * t_toast),
            4.0 * STEFAN_BOLTZMANN * (t_chassis * t_chassis * t_chassis),
        ];
        let jac = c_over_dt + 0.5 * (self.rad_matrix[0][0] * deb_dt[0] + g_conv);
        let rhs = dp_elem
            - self.rad_matrix[0][1] * deb_dt[1] * d_inputs[1]
            - (self.rad_matrix[0][2] * deb_dt[2] - g_conv) * d_inputs[2];
        let dt_new = rhs / jac;
        let dt_bar = 0.5 * dt_new;

        let deb = [
            deb_dt[0] * dt_bar,
            deb_dt[1] * d_inputs[1],
            deb_dt[2] * d_inputs[2],
        ];
        let dq_toast_in = self.rad_matrix[1][0] * deb[0]
            + self.rad_matrix[1][1] * deb[1]
            + self.rad_matrix[1][2] * deb[2];
        let dq_chassis_in = self.rad_matrix[2][0] * deb[0]
            + self.rad_matrix[2][1] * deb[1]
            + self.rad_matrix[2][2] * deb[2]
            - g_conv * (dt_bar - d_inputs[2]);

        d_outputs[0] = (dp_elem * v_rms - p_elem * d_inputs[0]) / (v_rms * v_rms);
        d_outputs[1] = dq_toast_in;
        d_outputs[2] = dq_chassis_in;
        d_outputs[3] = dt_new;
        d_outputs[4] = dp_elem;
        d_outputs[5] = -dq_toast_in;
        d_outputs[6] = -dq_chassis_in;
        d_outputs[7] = 0.0;
        Ok(())
    }

    fn vjp(
        &self,
        old: &RadiantToasterState,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("bar_outputs", bar_outputs.len(), 8)?;
        check_len("bar_inputs", bar_inputs.len(), 4)?;
        inputs_finite(bar_outputs)?;
        let (v_rms, t_toast, t_chassis, duty) = Self::parse_inputs(inputs)?;
        let p_elem = duty * self.config.element_power_w;
        let t_new = self
            .solve_step(old.element_temp_k, dt_s, p_elem, t_toast, t_chassis)
            .ok_or(KitchenElementError::Parameter {
                name: "radiant toaster step did not converge for vjp",
                value: dt_s,
            })?;
        let t_bar = 0.5 * (old.element_temp_k + t_new);
        let c_over_dt = self.config.element_heat_capacity_j_k / dt_s;
        let g_conv = self.config.element_conv_to_chassis_w_k;

        let deb_dt = [
            4.0 * STEFAN_BOLTZMANN * (t_bar * t_bar * t_bar),
            4.0 * STEFAN_BOLTZMANN * (t_toast * t_toast * t_toast),
            4.0 * STEFAN_BOLTZMANN * (t_chassis * t_chassis * t_chassis),
        ];
        let jac = c_over_dt + 0.5 * (self.rad_matrix[0][0] * deb_dt[0] + g_conv);

        let b_q_toast = bar_outputs[1] - bar_outputs[5];
        let b_q_chassis = bar_outputs[2] - bar_outputs[6];

        let b_t_bar = (self.rad_matrix[1][0] * b_q_toast + self.rad_matrix[2][0] * b_q_chassis)
            * deb_dt[0]
            - g_conv * b_q_chassis;
        let b_rhs = (bar_outputs[3] + 0.5 * b_t_bar) / jac;
        let b_p_elem = bar_outputs[0] / v_rms + bar_outputs[4] + b_rhs;

        bar_inputs[0] = -bar_outputs[0] * p_elem / (v_rms * v_rms);
        bar_inputs[1] = (self.rad_matrix[1][1] * b_q_toast
            + self.rad_matrix[2][1] * b_q_chassis
            - self.rad_matrix[0][1] * b_rhs)
            * deb_dt[1];
        bar_inputs[2] = (self.rad_matrix[1][2] * b_q_toast
            + self.rad_matrix[2][2] * b_q_chassis
            - self.rad_matrix[0][2] * b_rhs)
            * deb_dt[2]
            + g_conv * (b_q_chassis + b_rhs);
        bar_inputs[3] = self.config.element_power_w * b_p_elem;
        Ok(())
    }
}

// ===========================================================================
// 5. PanSurfaceSafetyGate (Hard PTFE 260 C & Tin 231.93 C Ceiling Enforcer)
// ===========================================================================

/// Enforcement mode for [`PanSurfaceSafetyGate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PanSurfaceSafetyMode {
    /// Hard refusal: returns [`KitchenElementError::SurfaceCeilingExceeded`] the
    /// instant sensed pan surface temperature exceeds `max_safe_temp_k`.
    HardRefusal,
    /// Latching interlock: latches `enable = 0.0` at or above `max_safe_temp_k`
    /// without aborting the step (for thermal cutout controls).
    LatchingCutout,
}

/// Accepted state of [`PanSurfaceSafetyGate`].
#[derive(Debug, Clone, PartialEq)]
pub struct PanSurfaceSafetyState {
    /// Last accepted surface temperature [K].
    pub last_temp_k: f64,
    /// Highest surface temperature observed across accepted steps [K].
    pub peak_temp_k: f64,
    /// Whether the safety gate has latched open (relevant in `LatchingCutout` mode).
    pub tripped: bool,
}

impl PanSurfaceSafetyState {
    /// Initial safe state at `initial_temp_k` [K].
    pub fn initial(initial_temp_k: f64) -> Result<Self, KitchenElementError> {
        let t = temperature("initial_temp_k [K]", initial_temp_k)?;
        Ok(Self {
            last_temp_k: t,
            peak_temp_k: t,
            tripped: false,
        })
    }

    fn is_valid(&self) -> bool {
        self.last_temp_k.is_finite()
            && self.last_temp_k > 0.0
            && self.peak_temp_k.is_finite()
            && self.peak_temp_k >= self.last_temp_k
    }
}

/// Pan-surface thermal ceiling guard (`Component` v1 + `PortTangent`) enforcing
/// cookware material safety limits across every pan-heating appliance family
/// (gas hob, induction hob, electric range, griddle, skillet, boiling vessel).
///
/// Ports:
/// - `surface_temp`: `SignalIn` width 1 (sensed cookware surface temperature [K])
/// - `gate`: `SignalOut` width 2 (`[enable (1.0 safe | 0.0 tripped), headroom_k = max_safe_temp_k - temp_k]`)
#[derive(Debug, Clone)]
pub struct PanSurfaceSafetyGate {
    surface_id: String,
    max_safe_temp_k: f64,
    mode: PanSurfaceSafetyMode,
    ports: [PortSpec; 2],
}

impl PanSurfaceSafetyGate {
    /// Construct a safety gate for `surface_id` with upper temperature limit
    /// `max_safe_temp_k` [K].
    pub fn new(
        surface_id: impl Into<String>,
        max_safe_temp_k: f64,
        mode: PanSurfaceSafetyMode,
    ) -> Result<Self, KitchenElementError> {
        let surface_id = surface_id.into();
        if surface_id.trim().is_empty() {
            return Err(KitchenElementError::Parameter {
                name: "surface_id must be non-empty",
                value: 0.0,
            });
        }
        let max_safe = temperature("max_safe_temp_k [K]", max_safe_temp_k)?;
        Ok(Self {
            surface_id,
            max_safe_temp_k: max_safe,
            mode,
            ports: [signal_in_port("surface_temp", 1)?, signal_out_port("gate", 2)?],
        })
    }

    /// Canonical PTFE nonstick cookware gate refusing any surface temperature
    /// above `260.0 C` (`533.15 K`).
    pub fn ptfe_nonstick_hard_refusal() -> Result<Self, KitchenElementError> {
        Self::new(
            "cookware-ptfe-nonstick",
            PTFE_MAX_SAFE_TEMP_K,
            PanSurfaceSafetyMode::HardRefusal,
        )
    }

    /// Canonical tin-lined copper cookware gate refusing any surface temperature
    /// above the ITS-90 pure tin melting point `231.93 C` (`505.08 K`).
    pub fn tin_lined_copper_hard_refusal() -> Result<Self, KitchenElementError> {
        Self::new(
            "cookware-tin-lined-copper",
            TIN_LINED_COPPER_MAX_SAFE_TEMP_K,
            PanSurfaceSafetyMode::HardRefusal,
        )
    }

    /// Surface identifier bound to this safety gate.
    #[must_use]
    pub fn surface_id(&self) -> &str {
        &self.surface_id
    }

    /// Maximum admissible surface temperature [K].
    #[must_use]
    pub const fn max_safe_temp_k(&self) -> f64 {
        self.max_safe_temp_k
    }

    /// Stateless point check refusing any temperature strictly exceeding `max_safe_temp_k`.
    pub fn check_temperature_k(&self, temp_k: f64) -> Result<f64, KitchenElementError> {
        let t = temperature("surface_temp_k [K]", temp_k)?;
        if t > self.max_safe_temp_k {
            return Err(KitchenElementError::SurfaceCeilingExceeded {
                surface: self.surface_id.clone(),
                temp_k: t,
                max_safe_temp_k: self.max_safe_temp_k,
            });
        }
        Ok(self.max_safe_temp_k - t)
    }
}

impl Component for PanSurfaceSafetyGate {
    type State = PanSurfaceSafetyState;
    type Error = KitchenElementError;

    const STATE_CHARTER: Option<StateIdentityCharterV2> = Some(StateIdentityCharterV2 {
        owner: "fs-thermal::facility::PanSurfaceSafetyGate",
        state_family: "pan-surface-safety-gate",
        schema_grammar: "last_temp_k f64; peak_temp_k f64; tripped u64 (0|1)",
        codec_grammar: "three u64 words: last_temp_k bits, peak_temp_k bits, tripped flag",
        codec_version: 1,
    });

    fn encode_state(&self, state: &PanSurfaceSafetyState, words: &mut Vec<u64>) -> bool {
        if !state.is_valid() {
            return false;
        }
        words.extend([
            state.last_temp_k.to_bits(),
            state.peak_temp_k.to_bits(),
            u64::from(state.tripped),
        ]);
        true
    }

    fn decode_state(&self, words: &[u64]) -> Option<PanSurfaceSafetyState> {
        let &[last_bits, peak_bits, trip_word] = words else {
            return None;
        };
        let tripped = match trip_word {
            0 => false,
            1 => true,
            _ => return None,
        };
        let state = PanSurfaceSafetyState {
            last_temp_k: f64::from_bits(last_bits),
            peak_temp_k: f64::from_bits(peak_bits),
            tripped,
        };
        state.is_valid().then_some(state)
    }

    fn identity_words(&self, words: &mut Vec<u64>) {
        words.push(self.max_safe_temp_k.to_bits());
        words.push(match self.mode {
            PanSurfaceSafetyMode::HardRefusal => 0,
            PanSurfaceSafetyMode::LatchingCutout => 1,
        });
        words.push(self.surface_id.len() as u64);
        for &b in self.surface_id.as_bytes() {
            words.push(u64::from(b));
        }
    }

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::NonSmooth
    }

    fn stored_energy_j(&self, _state: &PanSurfaceSafetyState) -> Result<f64, KitchenElementError> {
        Ok(0.0)
    }

    fn end_of_step(&self, _port: usize) -> EndOfStep {
        EndOfStep::Untold
    }

    fn propose(
        &self,
        old: &PanSurfaceSafetyState,
        dt_s: f64,
        inputs: &[f64],
        new: &mut PanSurfaceSafetyState,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("inputs", inputs.len(), 1)?;
        check_len("outputs", outputs.len(), 2)?;
        if !old.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "old.last_temp_k [K]",
                value: old.last_temp_k,
            });
        }
        let temp_k = temperature("surface_temp_k [K]", inputs[0])?;
        let exceeded = temp_k > self.max_safe_temp_k;
        if exceeded && self.mode == PanSurfaceSafetyMode::HardRefusal {
            return Err(KitchenElementError::SurfaceCeilingExceeded {
                surface: self.surface_id.clone(),
                temp_k,
                max_safe_temp_k: self.max_safe_temp_k,
            });
        }
        let tripped = old.tripped || exceeded;
        *new = PanSurfaceSafetyState {
            last_temp_k: temp_k,
            peak_temp_k: old.peak_temp_k.max(temp_k),
            tripped,
        };
        outputs[0] = if tripped { 0.0 } else { 1.0 };
        outputs[1] = self.max_safe_temp_k - temp_k;
        Ok(Proposal::Step(Receipt::lossless(0.0, 0.0)))
    }
}

impl PortTangent for PanSurfaceSafetyGate {
    fn jvp(
        &self,
        old: &PanSurfaceSafetyState,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("inputs", inputs.len(), 1)?;
        check_len("d_inputs", d_inputs.len(), 1)?;
        check_len("d_outputs", d_outputs.len(), 2)?;
        inputs_finite(d_inputs)?;
        if !old.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "old.last_temp_k [K]",
                value: old.last_temp_k,
            });
        }
        let temp_k = temperature("surface_temp_k [K]", inputs[0])?;
        if temp_k > self.max_safe_temp_k && self.mode == PanSurfaceSafetyMode::HardRefusal {
            return Err(KitchenElementError::SurfaceCeilingExceeded {
                surface: self.surface_id.clone(),
                temp_k,
                max_safe_temp_k: self.max_safe_temp_k,
            });
        }
        d_outputs[0] = 0.0;
        d_outputs[1] = -d_inputs[0];
        Ok(())
    }

    fn vjp(
        &self,
        old: &PanSurfaceSafetyState,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), KitchenElementError> {
        cx.checkpoint()?;
        positive("dt_s [s]", dt_s)?;
        check_len("inputs", inputs.len(), 1)?;
        check_len("bar_outputs", bar_outputs.len(), 2)?;
        check_len("bar_inputs", bar_inputs.len(), 1)?;
        inputs_finite(bar_outputs)?;
        if !old.is_valid() {
            return Err(KitchenElementError::Parameter {
                name: "old.last_temp_k [K]",
                value: old.last_temp_k,
            });
        }
        let temp_k = temperature("surface_temp_k [K]", inputs[0])?;
        if temp_k > self.max_safe_temp_k && self.mode == PanSurfaceSafetyMode::HardRefusal {
            return Err(KitchenElementError::SurfaceCeilingExceeded {
                surface: self.surface_id.clone(),
                temp_k,
                max_safe_temp_k: self.max_safe_temp_k,
            });
        }
        bar_inputs[0] = -bar_outputs[1];
        Ok(())
    }
}
