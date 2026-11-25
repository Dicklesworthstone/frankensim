//! Browser and native boundary for Nikolaus Otto's US 194,047 four-stroke engine.
//!
//! Ships two surfaces:
//! - [`system::OttoFourStrokeSystem`] and [`OttoDynamicEngine`]: convergence-architecture
//!   2-component `fs_system::System` coupling an ideal-gas cylinder cavity with
//!   Wiebe combustion heat release and exhaust blowdown (`GasCylinderComponent`)
//!   to the US 194,047 slider-crank and flywheel inertia (`SliderCrankFlywheelComponent`)
//!   with exact `fs_system::Ledger` First- and Second-Law closure (bead
//!   `frankensim-rc-1109-root-3gc12.13.4`).
//! - [`otto_topology_step`]: legacy source-bounded kinematic slider-crank surface
//!   owned by `fs-mbd::otto`, retained intact for backward compatibility.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use core::fmt::Write as _;
use fs_mbd::otto::{OttoTopologyError, OttoTopologyParams, step_otto_topology};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

pub mod system;

use system::{DEFAULT_SUBSTEP_S, OttoDynamicSnapshot, OttoEngineCard, OttoFourStrokeSystem};

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn refusal_json(code: &str, message: &str, repair: &str) -> String {
    format!(
        "{{\"refusal\":{{\"code\":\"{}\",\"message\":\"{}\",\"repairs\":[\"{}\"]}}}}",
        escape_json(code),
        escape_json(message),
        escape_json(repair),
    )
}

fn json_f64(value: f64) -> String {
    if value.is_finite() {
        format!("{value}")
    } else {
        "null".to_string()
    }
}

fn snapshot_ok_json(snap: &OttoDynamicSnapshot) -> String {
    let mut out = String::with_capacity(1_024);
    let _ = write!(
        out,
        "{{\"ok\":{{\
         \"time_s\":{},\
         \"steps\":{},\
         \"crank_angle_rad\":{},\
         \"cycle_angle_rad\":{},\
         \"omega_rad_s\":{},\
         \"engine_rpm\":{},\
         \"cylinder_pressure_pa\":{},\
         \"cylinder_temp_k\":{},\
         \"cylinder_volume_m3\":{},\
         \"peak_pressure_pa\":{},\
         \"peak_temp_k\":{},\
         \"completed_cycles\":{},\
         \"last_cycle_work_j\":{},\
         \"last_cycle_heat_in_j\":{},\
         \"emergent_thermal_efficiency\":{},\
         \"ledger_energy_residual_j\":{},\
         \"ledger_entropy_generated_j_per_k\":{},\
         \"combustion_sink_heat_j\":{},\
         \"exhaust_wall_heat_j\":{},\
         \"brake_bearing_heat_j\":{}\
         }}}}",
        json_f64(snap.time_s),
        snap.steps,
        json_f64(snap.crank_angle_rad),
        json_f64(snap.cycle_angle_rad),
        json_f64(snap.omega_rad_s),
        json_f64(snap.engine_rpm),
        json_f64(snap.cylinder_pressure_pa),
        json_f64(snap.cylinder_temp_k),
        json_f64(snap.cylinder_volume_m3),
        json_f64(snap.peak_pressure_pa),
        json_f64(snap.peak_temp_k),
        snap.completed_cycles,
        json_f64(snap.last_cycle_work_j),
        json_f64(snap.last_cycle_heat_in_j),
        json_f64(snap.emergent_thermal_efficiency),
        json_f64(snap.ledger_energy_residual_j),
        json_f64(snap.ledger_entropy_generated_j_per_k),
        json_f64(snap.combustion_sink_heat_j),
        json_f64(snap.exhaust_wall_heat_j),
        json_f64(snap.brake_bearing_heat_j),
    );
    out
}

/// Stateful browser/native handle to the convergence-architecture Otto four-stroke engine.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct OttoDynamicEngine {
    inner: OttoFourStrokeSystem,
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl OttoDynamicEngine {
    /// Construct a nominal 1877 Deutz-class four-stroke gas engine.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(constructor))]
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: OttoFourStrokeSystem::new(OttoEngineCard::nominal_1877_four_stroke())
                .expect("nominal Otto card is valid"),
        }
    }

    /// Construct with custom compression ratio (clamped to `[2.0, 18.0]`) and Prony brake load (`[0.0, 200.0]` N·m).
    #[must_use]
    pub fn with_compression_and_load(compression_ratio: f64, prony_brake_torque_nm: f64) -> Self {
        let mut card = OttoEngineCard::nominal_1877_four_stroke();
        if compression_ratio.is_finite() {
            card.compression_ratio = compression_ratio.clamp(2.0, 18.0);
        }
        if prony_brake_torque_nm.is_finite() {
            card.prony_brake_torque_nm = prony_brake_torque_nm.clamp(0.0, 200.0);
        }
        Self {
            inner: OttoFourStrokeSystem::new(card).expect("clamped custom Otto card is valid"),
        }
    }

    /// Set fuel admission scale (`0.0` = fuel cutoff, `1.0` = nominal gas charge).
    pub fn set_fuel_scale(&mut self, scale: f64) {
        self.inner.set_fuel_scale(scale);
    }

    /// Advance the sealed `fs_system::System` by `duration_s` [s] and return JSON telemetry.
    #[must_use]
    pub fn step(&mut self, duration_s: f64) -> String {
        if !duration_s.is_finite() || duration_s <= 0.0 || duration_s > 5.0 {
            return refusal_json(
                "invalid-step",
                "duration_s must be finite and in (0, 5.0] seconds",
                "Pass a positive step duration <= 5.0 s",
            );
        }
        match self.inner.advance(duration_s, DEFAULT_SUBSTEP_S) {
            Ok(_) => snapshot_ok_json(&self.inner.snapshot()),
            Err(err) => refusal_json(
                "system-step-refusal",
                &err.to_string(),
                "Inspect engine state or reduce step duration",
            ),
        }
    }

    /// Return the current telemetry and ledger JSON without advancing time.
    #[must_use]
    pub fn snapshot_json(&self) -> String {
        snapshot_ok_json(&self.inner.snapshot())
    }
}

impl Default for OttoDynamicEngine {
    fn default() -> Self {
        Self::new()
    }
}

/// Admit and close one source-order US 194,047 mechanism pose (legacy kinematic surface).
///
/// Dimensions are finite, positive caller-declared display geometry in a
/// consistent unit. `engine_rpm` is admitted in the museum range `[0, 600]`.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
pub fn otto_topology_step(
    crank_angle_rad: f64,
    crank_radius: f64,
    connecting_rod_length: f64,
    engine_rpm: f64,
) -> String {
    let result = match step_otto_topology(OttoTopologyParams {
        crank_angle_rad,
        crank_radius,
        connecting_rod_length,
        engine_rpm,
    }) {
        Ok(result) => result,
        Err(OttoTopologyError::InvalidInput) => {
            return refusal_json(
                "input-outside-domain",
                "angle and geometry must be finite, geometry positive, and engine speed in [0, 600] rpm",
                "Use finite display geometry and a speed inside the registered museum control domain",
            );
        }
        Err(OttoTopologyError::ImpossibleLinkage) => {
            return refusal_json(
                "impossible-linkage",
                "the connecting rod must be longer than the crank radius",
                "Increase rod length or reduce crank radius before stepping",
            );
        }
        Err(OttoTopologyError::Multibody(_)) => {
            return refusal_json(
                "multibody-refusal",
                "the generic revolute/prismatic joint owner refused the composition",
                "Inspect the fs-mbd Otto topology contract",
            );
        }
    };

    let mut output = String::with_capacity(1_500);
    let _ = write!(
        output,
        "{{\"ok\":{{\
         \"scalar_joint_coordinates\":{},\
         \"independent_drive_dofs\":{},\
         \"crank_axis\":[{},{},{}],\
         \"piston_axis\":[{},{},{}],\
         \"side_shaft_axis\":[{},{},{}],\
         \"slide_valve_axis\":[{},{},{}],\
         \"exhaust_valve_axis\":[{},{},{}],\
         \"governor_axis\":[{},{},{}],\
         \"cycle_angle_rad\":{},\
         \"crank_pin_x\":{},\
         \"crank_pin_y\":{},\
         \"piston_pin_x\":{},\
         \"piston_pin_y\":{},\
         \"connecting_rod_angle_rad\":{},\
         \"connecting_rod_span\":{},\
         \"side_shaft_angle_rad\":{},\
         \"slide_valve_normalized\":{},\
         \"exhaust_lift_normalized\":{},\
         \"governor_spread_normalized\":{},\
         \"cycle_phase\":\"{}\"\
         }}}}",
        result.scalar_joint_coordinates,
        result.independent_drive_dofs,
        result.crank_axis[0],
        result.crank_axis[1],
        result.crank_axis[2],
        result.piston_axis[0],
        result.piston_axis[1],
        result.piston_axis[2],
        result.side_shaft_axis[0],
        result.side_shaft_axis[1],
        result.side_shaft_axis[2],
        result.slide_valve_axis[0],
        result.slide_valve_axis[1],
        result.slide_valve_axis[2],
        result.exhaust_valve_axis[0],
        result.exhaust_valve_axis[1],
        result.exhaust_valve_axis[2],
        result.governor_axis[0],
        result.governor_axis[1],
        result.governor_axis[2],
        result.cycle_angle_rad,
        result.crank_pin_x,
        result.crank_pin_y,
        result.piston_pin_x,
        result.piston_pin_y,
        result.connecting_rod_angle_rad,
        result.connecting_rod_span,
        result.side_shaft_angle_rad,
        result.slide_valve_normalized,
        result.exhaust_lift_normalized,
        result.governor_spread_normalized,
        result.cycle_phase,
    );
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_closed_generic_joint_pose() {
        let output = otto_topology_step(core::f64::consts::FRAC_PI_2, 0.65, 2.4, 180.0);
        assert!(output.contains("\"scalar_joint_coordinates\":8"));
        assert!(output.contains("\"independent_drive_dofs\":1"));
        assert!(output.contains("\"piston_axis\":[1,0,0]"));
        assert!(output.contains("\"connecting_rod_span\":2.4"));
        assert!(output.contains("\"cycle_phase\":\"intake\""));
    }

    #[test]
    fn emits_exhaust_lift_from_half_speed_source_order() {
        let output = otto_topology_step(3.5 * core::f64::consts::PI, 0.65, 2.4, 180.0);
        assert!(output.contains("\"cycle_phase\":\"exhaust\""));
        assert!(output.contains("\"exhaust_lift_normalized\":1"));
    }

    #[test]
    fn invalid_geometry_refuses_without_partial_success() {
        let refusal = otto_topology_step(0.0, 0.65, 0.65, 180.0);
        assert!(refusal.contains("\"code\":\"impossible-linkage\""));
        assert!(!refusal.contains("\"ok\""));
    }

    #[test]
    fn dynamic_otto_wasm_handle_runs_thermodynamic_cycles_and_refuses_bad_step() {
        let mut eng = OttoDynamicEngine::new();
        assert!(eng.step(-0.5).contains("\"code\":\"invalid-step\""));
        let out = eng.step(1.0);
        assert!(out.contains("\"ok\":{"));
        assert!(out.contains("\"completed_cycles\":"));

        // Extreme constructor parameters must clamp safely without panicking.
        let mut extreme = OttoDynamicEngine::with_compression_and_load(1.0e9, 1.0e9);
        assert!(extreme.step(0.05).contains("\"ok\":{"));
        let mut negative = OttoDynamicEngine::with_compression_and_load(-5.0, -10.0);
        assert!(negative.step(0.05).contains("\"ok\":{"));
    }
}
