//! The three mandatory kitchen null baselines.
//!
//! Every `KQ1`/`KQ2`/`KQ3` physics model must strictly beat ALL THREE null baselines on the
//! exact same scenario inputs and reference data:
//! 1. `static-nameplate`: nameplate BTU/W x static efficiency spreadsheet (no thermal mass lag,
//!    no recovery lag, no moisture or phase change).
//! 2. `lumped-const-h`: isothermal 0D lumped-capacitance ODE with constant HTC `h` (zero internal
//!    Biot core-vs-surface gradient, no phase-change plateau, no water activity).
//! 3. `fldt-stub-v0`: exact mathematical replica of FLDT's linear `thermal.rs` cooking/cooling/
//!    carrier stubs (`exp(-(k / phi^0.65) * t)`, 6-hour flat walk-in BTU spread, static
//!    `cook_yield_ppm`) and `spatial_sim.rs` 5-waypoint linear congestion heuristic
//!    (`yield_sec = crew_count * (turns + 1) * 2`).
//!
//! A hood's capture-and-containment exhaust has no thermal trajectory, so the nulls take the rates
//! a designer reads off paper instead of modelling the plume: the hood's listed exhaust rate
//! (`static-nameplate`), the mechanical code's rate for the appliance's duty (`lumped-const-h`),
//! and the larger of the two, never undercutting either (`fldt-stub-v0`). Both rates are scenario
//! inputs (`hood_listed_exhaust_m3_s`, `hood_code_exhaust_m3_s`); a scenario that grades the
//! capture exhaust without them is refused.

/// Physical operating parameters of a kitchen benchmark scenario used to compute all 3 null
/// baselines deterministically from first inputs (never hardcoded answers).
#[derive(Debug, Clone, PartialEq)]
pub struct ScenarioPhysicalInputs {
    /// Whether the scenario is heating (`true`) or cooling (`false`).
    pub is_heating: bool,
    /// Initial food/box temperature in Kelvin `[K]`.
    pub initial_temp_k: f64,
    /// Appliance cavity, oil, bath, or ambient environment temperature in Kelvin `[K]`.
    pub ambient_or_setpoint_k: f64,
    /// Rated electrical or fuel input power in Watts `[W]` (or rated cooling capacity for coolers).
    pub rated_power_w: f64,
    /// Static nameplate efficiency fraction in `(0, 1]`.
    pub static_efficiency: f64,
    /// Load mass in kilograms `[kg]`.
    pub mass_kg: f64,
    /// Bulk specific heat capacity in `[J/(kg*K)]`.
    pub specific_heat_j_per_kg_k: f64,
    /// Constant convective heat-transfer coefficient `h` for lumped-capacitance null `[W/(m^2*K)]`.
    pub const_h_w_per_m2_k: f64,
    /// Exposed surface area `[m^2]`.
    pub surface_area_m2: f64,
    /// FLDT carrier insulation factor `phi` (`> 0`) for `exp(-(k / phi^0.65) * t)` decay stub.
    pub fldt_carrier_phi: f64,
    /// FLDT carrier base decay constant `k` `[1/s]`.
    pub fldt_decay_k_per_s: f64,
    /// FLDT linear cook duration base `[s]`.
    pub fldt_base_duration_s: f64,
    /// FLDT linear cook duration slope per kg `[s/kg]`.
    pub fldt_slope_s_per_kg: f64,
    /// FLDT static cook yield loss in percentage points (constant, independent of T/RH).
    pub fldt_static_yield_loss_pct: f64,
    /// FLDT spatial crew count (for `yield_sec = crew_count * (turns + 1) * 2`).
    pub crew_count: u32,
    /// FLDT spatial corridor turns count.
    pub turns: u32,
    /// Base uncontested dock-out time in minutes (for FLDT 5-waypoint heuristic).
    pub base_dock_out_min: f64,
    /// The hood's listed exhaust rate `[m^3/s]` (its listing label), when a hood is graded.
    pub hood_listed_exhaust_m3_s: Option<f64>,
    /// The mechanical code's exhaust rate for the hood over this appliance `[m^3/s]`, when a hood
    /// is graded.
    pub hood_code_exhaust_m3_s: Option<f64>,
}

impl ScenarioPhysicalInputs {
    /// Validate that all physical parameters are finite and strictly positive where required.
    pub fn validate(&self) -> Result<(), String> {
        let checks = [
            ("initial_temp_k", self.initial_temp_k, 190.0, 1200.0),
            (
                "ambient_or_setpoint_k",
                self.ambient_or_setpoint_k,
                190.0,
                1200.0,
            ),
            ("rated_power_w", self.rated_power_w, 1e-6, 1e8),
            ("static_efficiency", self.static_efficiency, 1e-6, 1.0),
            ("mass_kg", self.mass_kg, 1e-6, 1e6),
            (
                "specific_heat_j_per_kg_k",
                self.specific_heat_j_per_kg_k,
                1.0,
                1e5,
            ),
            ("const_h_w_per_m2_k", self.const_h_w_per_m2_k, 1e-6, 1e6),
            ("surface_area_m2", self.surface_area_m2, 1e-6, 1e4),
            ("fldt_carrier_phi", self.fldt_carrier_phi, 1e-6, 1e6),
            ("fldt_decay_k_per_s", self.fldt_decay_k_per_s, 0.0, 1.0),
            ("fldt_base_duration_s", self.fldt_base_duration_s, 0.0, 1e7),
            ("fldt_slope_s_per_kg", self.fldt_slope_s_per_kg, 0.0, 1e7),
            (
                "fldt_static_yield_loss_pct",
                self.fldt_static_yield_loss_pct,
                0.0,
                100.0,
            ),
            ("base_dock_out_min", self.base_dock_out_min, 0.0, 1e5),
        ];
        for (name, val, lo, hi) in checks {
            if !val.is_finite() || val < lo || val > hi {
                return Err(format!(
                    "scenario physical input {name}={val} outside valid physical domain [{lo}, {hi}]"
                ));
            }
        }
        for (name, val) in [
            ("hood_listed_exhaust_m3_s", self.hood_listed_exhaust_m3_s),
            ("hood_code_exhaust_m3_s", self.hood_code_exhaust_m3_s),
        ] {
            if let Some(v) = val
                && (!v.is_finite() || v <= 0.0 || v > 100.0)
            {
                return Err(format!(
                    "scenario physical input {name}={v} outside valid physical domain (0, 100]"
                ));
            }
        }
        Ok(())
    }

    /// The capture-exhaust nulls' two paper rates `[m^3/s]`: listed and code.
    fn hood_rates(&self) -> (f64, f64) {
        (
            self.hood_listed_exhaust_m3_s.unwrap_or(f64::NAN),
            self.hood_code_exhaust_m3_s.unwrap_or(f64::NAN),
        )
    }
}

/// Null baseline identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum NullBaselineKind {
    /// Null-1: nameplate BTU/kW x static efficiency spreadsheet.
    StaticNameplate,
    /// Null-2: isothermal 0D lumped-capacitance ODE with constant HTC `h`.
    LumpedConstH,
    /// Null-3: exact replica of FLDT `thermal.rs` / `spatial_sim.rs` heuristics.
    FldtStubV0,
}

impl NullBaselineKind {
    /// Stable canonical wire identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StaticNameplate => "static-nameplate",
            Self::LumpedConstH => "lumped-const-h",
            Self::FldtStubV0 => "fldt-stub-v0",
        }
    }
}

/// Complete predicted observables produced by one null baseline on a given time grid.
#[derive(Debug, Clone, PartialEq)]
pub struct NullPrediction {
    /// Which null baseline produced this prediction.
    pub kind: NullBaselineKind,
    /// Predicted core temperature trace `[K]` on the scenario timestamps.
    pub core_temp_k: Vec<f64>,
    /// Predicted surface temperature trace `[K]` on the scenario timestamps.
    pub surface_temp_k: Vec<f64>,
    /// Predicted appliance recovery time `[s]`.
    pub recovery_time_s: f64,
    /// Predicted cook/moisture yield loss `[%]`.
    pub yield_loss_pct: f64,
    /// Predicted cumulative energy draw `[J]` (converted to kWh during metric grading).
    pub energy_j: f64,
    /// Predicted crust sog-out duration `[s]` (nulls ignore headspace RH / Tg).
    pub sog_out_s: f64,
    /// Predicted walk-in peak air temperature excursion `[K]` (delta above nominal setpoint).
    pub walkin_peak_delta_k: f64,
    /// Predicted exhaust hood capture efficiency `[%]`.
    pub hood_capture_pct: f64,
    /// Predicted dock-out P90 makespan `[min]`.
    pub dock_out_p90_min: f64,
    /// Predicted 4K station occupancy IoU in `[0, 1]`.
    pub occupancy_iou: f64,
    /// Predicted production rate of a cooking test, loads of `mass_kg` cooked back to back
    /// `[kg/s]` (zero when the load starts at the medium's temperature: nothing to cook).
    pub production_rate_kg_s: f64,
    /// Predicted cooking-energy efficiency, energy to food over energy in `[%]`.
    pub cooking_efficiency_pct: f64,
    /// Predicted hood capture-and-containment exhaust `[m^3/s]` (not a number when the scenario
    /// gives no hood rates).
    pub capture_exhaust_m3_s: f64,
}

/// Compute Null-1 (`static-nameplate`): nameplate power x static efficiency spreadsheet.
///
/// Ignores internal thermal diffusion gradients, recovery slump, phase-change plateaus,
/// moisture transport, and transient walk-in BTU walls.
#[must_use]
pub fn evaluate_static_nameplate(
    inputs: &ScenarioPhysicalInputs,
    timestamps_s: &[f64],
) -> NullPrediction {
    let t0 = timestamps_s.first().copied().unwrap_or(0.0);
    let t_end = timestamps_s.last().copied().unwrap_or(t0);
    let duration_s = (t_end - t0).max(0.0);
    let thermal_cap = inputs.mass_kg * inputs.specific_heat_j_per_kg_k;
    let net_power_w = inputs.rated_power_w * inputs.static_efficiency;
    let rate_k_per_s = net_power_w / thermal_cap;

    let mut temp_k = Vec::with_capacity(timestamps_s.len());
    for &t in timestamps_s {
        let dt = (t - t0).max(0.0);
        let val = if inputs.is_heating {
            (inputs.initial_temp_k + rate_k_per_s * dt).min(inputs.ambient_or_setpoint_k)
        } else {
            (inputs.initial_temp_k - rate_k_per_s * dt).max(inputs.ambient_or_setpoint_k)
        };
        temp_k.push(val);
    }

    // Nameplate spreadsheet assumes zero recovery slump, zero moisture yield loss,
    // constant full-power energy draw over the active ramp, and flat 0 K walk-in excursion.
    let ideal_delta_t = (inputs.ambient_or_setpoint_k - inputs.initial_temp_k).abs();
    let active_time_s = if rate_k_per_s > 0.0 {
        (ideal_delta_t / rate_k_per_s).min(duration_s)
    } else {
        duration_s
    };
    // A cooking test at nameplate: each load comes up to the medium's temperature at the full
    // net input with nothing lagging, and the next goes straight in (no recovery), so the rate is
    // the net input over the load's sensible heat per kg; the efficiency is the static one.
    let production_rate_kg_s = if ideal_delta_t > 0.0 {
        net_power_w / (inputs.specific_heat_j_per_kg_k * ideal_delta_t)
    } else {
        0.0
    };

    NullPrediction {
        kind: NullBaselineKind::StaticNameplate,
        core_temp_k: temp_k.clone(),
        surface_temp_k: temp_k,
        recovery_time_s: 0.0,
        yield_loss_pct: 0.0,
        energy_j: inputs.rated_power_w * active_time_s,
        sog_out_s: duration_s,
        walkin_peak_delta_k: 0.0,
        hood_capture_pct: 100.0 * inputs.static_efficiency,
        dock_out_p90_min: inputs.base_dock_out_min,
        occupancy_iou: 0.25,
        production_rate_kg_s,
        cooking_efficiency_pct: 100.0 * inputs.static_efficiency,
        // The hood runs at its listed rate.
        capture_exhaust_m3_s: inputs.hood_rates().0,
    }
}

/// Compute Null-2 (`lumped-const-h`): exact isothermal 0D lumped-capacitance ODE.
///
/// Solves `m * c_p * dT/dt = h * A * (T_inf - T)` analytically:
/// `T(t) = T_inf + (T_0 - T_inf) * exp(-t / tau)` where `tau = (m * c_p) / (h * A)`.
/// Core and surface temperatures are identical (Biot = 0 isothermal assumption), with no
/// latent freezing/boiling plateau and no water-activity crispness coupling.
#[must_use]
pub fn evaluate_lumped_const_h(
    inputs: &ScenarioPhysicalInputs,
    timestamps_s: &[f64],
) -> NullPrediction {
    let t0 = timestamps_s.first().copied().unwrap_or(0.0);
    let t_end = timestamps_s.last().copied().unwrap_or(t0);
    let duration_s = (t_end - t0).max(0.0);
    let thermal_cap = inputs.mass_kg * inputs.specific_heat_j_per_kg_k;
    let ua = inputs.const_h_w_per_m2_k * inputs.surface_area_m2;
    let inv_tau = ua / thermal_cap;

    let mut temp_k = Vec::with_capacity(timestamps_s.len());
    for &t in timestamps_s {
        let dt = (t - t0).max(0.0);
        let decay = (-inv_tau * dt).exp();
        let val = inputs.ambient_or_setpoint_k
            + (inputs.initial_temp_k - inputs.ambient_or_setpoint_k) * decay;
        temp_k.push(val);
    }

    // Lumped-capacitance energy integrated analytically: Q = m * c_p * |T(t_end) - T_0| / eta.
    let t_final = temp_k.last().copied().unwrap_or(inputs.initial_temp_k);
    let sensible_j = thermal_cap * (t_final - inputs.initial_temp_k).abs();
    let energy_j = sensible_j / inputs.static_efficiency;

    // 1 time constant recovery proxy; zero internal moisture/crust gradient.
    let tau_s = if inv_tau > 0.0 {
        1.0 / inv_tau
    } else {
        duration_s
    };
    let walkin_peak_delta_k = if inputs.is_heating {
        0.0
    } else {
        // Constant-h lumped box averages initial peak heat load over rated capacity.
        let q0 = ua * (inputs.initial_temp_k - inputs.ambient_or_setpoint_k).abs();
        ((q0 - inputs.rated_power_w).max(0.0) / ua.max(1.0)).min(25.0)
    };
    // A cooking test with a constant h: each load cooks for one time constant and the medium
    // recovers over the recovery proxy before the next goes in; every joule drawn beyond the
    // static efficiency's loss reaches the food, as in the energy above.
    let recovery_time_s = tau_s.min(duration_s);
    let production_rate_kg_s = if (inputs.ambient_or_setpoint_k - inputs.initial_temp_k).abs() > 0.0
    {
        inputs.mass_kg / (tau_s + recovery_time_s)
    } else {
        0.0
    };

    NullPrediction {
        kind: NullBaselineKind::LumpedConstH,
        core_temp_k: temp_k.clone(),
        surface_temp_k: temp_k,
        recovery_time_s,
        yield_loss_pct: 0.5 * inputs.fldt_static_yield_loss_pct,
        energy_j,
        sog_out_s: 0.5 * duration_s,
        walkin_peak_delta_k,
        hood_capture_pct: 80.0,
        dock_out_p90_min: inputs.base_dock_out_min,
        occupancy_iou: 0.35,
        production_rate_kg_s,
        cooking_efficiency_pct: 100.0 * inputs.static_efficiency,
        // The hood runs at the code's rate for the appliance's duty.
        capture_exhaust_m3_s: inputs.hood_rates().1,
    }
}

/// Compute Null-3 (`fldt-stub-v0`): exact replica of FLDT's `thermal.rs` & `spatial_sim.rs` stubs.
///
/// - Heating: linear mass duration `t_cook = t_base + slope * mass` with linear ramp.
/// - Cooling / passive carrier transit: FLDT `thermal.rs:330-358` 0D exponential
///   `exp(-(k / phi^0.65) * t)` decoupled from headspace RH and crust `a_w`, plus 6-hour flat
///   BTU spread missing Stage-1 walk-in peaks.
/// - Static `cook_yield_ppm` (constant percentage independent of cavity T/RH).
/// - Spatial flow (`spatial_sim.rs:212-300`): `yield_sec = crew_count * (turns + 1) * 2`.
#[must_use]
pub fn evaluate_fldt_stub_v0(
    inputs: &ScenarioPhysicalInputs,
    timestamps_s: &[f64],
) -> NullPrediction {
    let t0 = timestamps_s.first().copied().unwrap_or(0.0);
    let t_end = timestamps_s.last().copied().unwrap_or(t0);
    let duration_s = (t_end - t0).max(0.0);

    let linear_dur_s =
        (inputs.fldt_base_duration_s + inputs.fldt_slope_s_per_kg * inputs.mass_kg).max(1.0);
    // Exact FLDT exponent: k / phi^0.65 (uses exp(0.65 * ln(phi)) to avoid powi/subtlety).
    let phi_pow = (0.65 * inputs.fldt_carrier_phi.ln()).exp();
    let eff_decay = inputs.fldt_decay_k_per_s / phi_pow.max(1e-12);

    let mut temp_k = Vec::with_capacity(timestamps_s.len());
    for &t in timestamps_s {
        let dt = (t - t0).max(0.0);
        let val = if inputs.is_heating {
            let frac = (dt / linear_dur_s).clamp(0.0, 1.0);
            inputs.initial_temp_k + (inputs.ambient_or_setpoint_k - inputs.initial_temp_k) * frac
        } else {
            inputs.ambient_or_setpoint_k
                + (inputs.initial_temp_k - inputs.ambient_or_setpoint_k) * (-eff_decay * dt).exp()
        };
        temp_k.push(val);
    }

    // FLDT spreads walk-in cooling BTU flatly over 6 hours (21,600 s), completely missing Stage-1 spike.
    let total_sensible_j = inputs.mass_kg
        * inputs.specific_heat_j_per_kg_k
        * (inputs.initial_temp_k - inputs.ambient_or_setpoint_k).abs();
    let flat_6h_w = total_sensible_j / 21_600.0;
    let walkin_peak_delta_k = if inputs.is_heating {
        0.0
    } else {
        // Under flat 6-hour spread, FLDT typically predicts near-zero excursion unless flat load > rated.
        ((flat_6h_w - inputs.rated_power_w).max(0.0) / 250.0).min(15.0)
    };

    // FLDT spatial_sim.rs:212-300 linear congestion formula: yield_sec = crew_count * (turns + 1) * 2
    let yield_sec = f64::from(inputs.crew_count) * f64::from(inputs.turns.saturating_add(1)) * 2.0;
    let dock_out_p90_min = inputs.base_dock_out_min + yield_sec / 60.0;

    // FLDT thermal.rs assumes fixed linear energy proportional to linear_dur_s clamped to horizon.
    let active_s = linear_dur_s.min(duration_s);
    let energy_j = inputs.rated_power_w * inputs.static_efficiency * active_s;
    // A cooking test on the linear stubs: each load takes its linear duration plus the 10 %
    // recovery stub, and the draw over the linear duration delivers the load's sensible heat.
    let (production_rate_kg_s, cooking_efficiency_pct) = if total_sensible_j > 0.0 {
        let drawn_j = inputs.rated_power_w * inputs.static_efficiency * linear_dur_s;
        (
            inputs.mass_kg / (1.1 * linear_dur_s),
            100.0 * (total_sensible_j / drawn_j).min(1.0),
        )
    } else {
        (0.0, 100.0 * inputs.static_efficiency)
    };

    NullPrediction {
        kind: NullBaselineKind::FldtStubV0,
        core_temp_k: temp_k.clone(),
        surface_temp_k: temp_k,
        recovery_time_s: 0.1 * linear_dur_s,
        yield_loss_pct: inputs.fldt_static_yield_loss_pct,
        energy_j,
        // Hand-authored linear decay proxy: fixed 45 min regardless of headspace RH.
        sog_out_s: 2700.0,
        walkin_peak_delta_k,
        // FLDT 2D 152mm overhang check emits binary heuristic (85%).
        hood_capture_pct: 85.0,
        dock_out_p90_min,
        // 5 static waypoints yield low spatial IoU.
        occupancy_iou: 0.42,
        production_rate_kg_s,
        cooking_efficiency_pct,
        // The larger paper rate: never below the listing or the code (NaN when either is absent).
        capture_exhaust_m3_s: {
            let (listed, code) = inputs.hood_rates();
            if listed.is_nan() || code.is_nan() {
                f64::NAN
            } else {
                listed.max(code)
            }
        },
    }
}

/// Evaluate all three mandatory null baselines on the exact same scenario inputs and time grid.
#[must_use]
pub fn evaluate_all_nulls(
    inputs: &ScenarioPhysicalInputs,
    timestamps_s: &[f64],
) -> [NullPrediction; 3] {
    [
        evaluate_static_nameplate(inputs, timestamps_s),
        evaluate_lumped_const_h(inputs, timestamps_s),
        evaluate_fldt_stub_v0(inputs, timestamps_s),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_inputs() -> ScenarioPhysicalInputs {
        ScenarioPhysicalInputs {
            is_heating: true,
            initial_temp_k: 277.15,
            ambient_or_setpoint_k: 453.15,
            rated_power_w: 3500.0,
            static_efficiency: 0.85,
            mass_kg: 1.5,
            specific_heat_j_per_kg_k: 3520.0,
            const_h_w_per_m2_k: 45.0,
            surface_area_m2: 0.06,
            fldt_carrier_phi: 1.0,
            fldt_decay_k_per_s: 2.0e-4,
            fldt_base_duration_s: 120.0,
            fldt_slope_s_per_kg: 180.0,
            fldt_static_yield_loss_pct: 18.0,
            crew_count: 4,
            turns: 3,
            base_dock_out_min: 40.0,
            hood_listed_exhaust_m3_s: None,
            hood_code_exhaust_m3_s: None,
        }
    }

    #[test]
    fn capture_exhaust_nulls_read_the_listing_the_code_and_the_larger() {
        let mut inputs = sample_inputs();
        let [a, b, c] = evaluate_all_nulls(&inputs, &[0.0, 1.0]);
        assert!(a.capture_exhaust_m3_s.is_nan());
        assert!(b.capture_exhaust_m3_s.is_nan());
        assert!(c.capture_exhaust_m3_s.is_nan());
        inputs.hood_listed_exhaust_m3_s = Some(0.6);
        inputs.hood_code_exhaust_m3_s = Some(0.9);
        inputs.validate().expect("valid inputs");
        let [a, b, c] = evaluate_all_nulls(&inputs, &[0.0, 1.0]);
        assert!((a.capture_exhaust_m3_s - 0.6).abs() < 1.0e-15);
        assert!((b.capture_exhaust_m3_s - 0.9).abs() < 1.0e-15);
        assert!((c.capture_exhaust_m3_s - 0.9).abs() < 1.0e-15);
        inputs.hood_code_exhaust_m3_s = Some(-1.0);
        assert!(inputs.validate().is_err());
    }

    #[test]
    fn all_three_nulls_produce_distinct_physical_trajectories() {
        let inputs = sample_inputs();
        inputs.validate().expect("valid inputs");
        let ts: Vec<f64> = (0..=10).map(|i| f64::from(i) * 30.0).collect();
        let [n1, n2, n3] = evaluate_all_nulls(&inputs, &ts);
        assert_eq!(n1.kind, NullBaselineKind::StaticNameplate);
        assert_eq!(n2.kind, NullBaselineKind::LumpedConstH);
        assert_eq!(n3.kind, NullBaselineKind::FldtStubV0);
        // At t=150s, nameplate (saturated fast), lumped-const-h (exponential), and fldt linear differ.
        assert!((n1.core_temp_k[5] - n2.core_temp_k[5]).abs() > 1.0);
        assert!((n2.core_temp_k[5] - n3.core_temp_k[5]).abs() > 1.0);
        // FLDT spatial heuristic: 4 * (3 + 1) * 2 = 32 s -> 40 + 32/60 min.
        assert!((n3.dock_out_p90_min - (40.0 + 32.0 / 60.0)).abs() < 1e-12);
    }

    #[test]
    fn nulls_predict_a_cooking_tests_production_and_efficiency_from_their_own_physics() {
        let inputs = sample_inputs();
        let ts = [0.0, 600.0];
        let [n1, n2, n3] = evaluate_all_nulls(&inputs, &ts);
        let dt = inputs.ambient_or_setpoint_k - inputs.initial_temp_k;
        let net_w = inputs.rated_power_w * inputs.static_efficiency;
        // Nameplate: the net input over the sensible heat per kg, no recovery.
        let rate = net_w / (inputs.specific_heat_j_per_kg_k * dt);
        assert!((n1.production_rate_kg_s - rate).abs() <= 1e-15 * rate);
        assert!((n1.cooking_efficiency_pct - 85.0).abs() < 1e-12);
        // Constant h: one time constant of cooking and the recovery proxy per load, which is
        // one time constant capped at the trace (600 s here, shorter than tau).
        let tau = inputs.mass_kg * inputs.specific_heat_j_per_kg_k
            / (inputs.const_h_w_per_m2_k * inputs.surface_area_m2);
        let rate = inputs.mass_kg / (tau + tau.min(ts[1]));
        assert!((n2.production_rate_kg_s - rate).abs() <= 1e-12 * rate);
        assert!((n2.cooking_efficiency_pct - 85.0).abs() < 1e-12);
        // FLDT: the linear duration plus its 10 % recovery stub; its draw over the linear
        // duration (120 s + 180 s/kg x 1.5 kg = 390 s at 2975 W) exceeds the load's 929 kJ of
        // sensible heat, so its efficiency is the ratio.
        let dur = inputs.fldt_base_duration_s + inputs.fldt_slope_s_per_kg * inputs.mass_kg;
        assert!((n3.production_rate_kg_s - inputs.mass_kg / (1.1 * dur)).abs() < 1e-15);
        let sensible = inputs.mass_kg * inputs.specific_heat_j_per_kg_k * dt;
        let eff = 100.0 * (sensible / (net_w * dur)).min(1.0);
        assert!((n3.cooking_efficiency_pct - eff).abs() < 1e-12, "{eff}");
        // A load already at the medium's temperature has nothing to cook.
        let mut flat = inputs;
        flat.initial_temp_k = flat.ambient_or_setpoint_k;
        for n in evaluate_all_nulls(&flat, &ts) {
            assert!(
                n.production_rate_kg_s.abs() < f64::MIN_POSITIVE,
                "{:?}",
                n.kind
            );
            assert!(n.cooking_efficiency_pct.is_finite());
        }
    }
}
