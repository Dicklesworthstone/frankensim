//! Unified browser (WASM) surface for closed-form and kinematic mechanism screens
//! owned by `fs-flux`, `fs-conduction`, and `fs-mbd`.
//!
//! Consolidates eight legacy single-patent browser wrapper crates
//! (`fs-crump-wasm`, `fs-daimler-wasm`, `fs-davinci-wasm`, `fs-edison-wasm`,
//! `fs-kamen-wasm`, `fs-salisbury-wasm`, `fs-tesla-wasm`, `fs-versatran-wasm`)
//! into one device-agnostic screen facade inside `fs-wasm`. Every generic physical
//! law remains owned by its L3 physics crate; this module performs input admission
//! and deterministic JSON envelope formatting only.

use core::f64::consts::{PI, TAU};
use core::fmt::Write as _;

use fs_conduction::incandescent::{
    IncandescentRadiativeError, IncandescentRadiativeInput, solve_incandescent_radiative_balance,
};
use fs_conduction::{FirstModeSlabInput, step_first_mode_slab_cooling};
use fs_flux::lc::{QuarterWaveParams, step_quarter_wave};
use fs_flux::{CircularCapillaryInput, step_newtonian_circular_capillary};
use fs_mbd::daimler::{DaimlerMarineError, DaimlerMarineParams, step_daimler_marine};
use fs_mbd::davinci::{DaVinciTopologyError, DaVinciTopologyParams, step_davinci_topology};
use fs_mbd::salisbury::{SalisburyHandError, SalisburyHandParams, step_salisbury_hand};
use fs_mbd::tri_wheel_cluster::{
    TriWheelStairError, TriWheelStairInput, step_tri_wheel_stair_contact,
};
use fs_mbd::versatran::{VersatranTopologyError, VersatranTopologyParams, step_versatran_topology};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::wasm_bindgen;

/// Honest classification for closed-form steady / single-point screens.
pub const CLOSED_FORM_CLASSIFICATION: &str = "closed-form illustration";
/// Honest classification for kinematic pose / topology screens.
pub const KINEMATIC_CLASSIFICATION: &str = "kinematic illustration";

/// Maximum admitted frequency for the distributed quarter-wave screen `[Hz]`.
pub const MAX_FREQUENCY_HZ: f64 = 1_000_000_000.0;
/// Maximum admitted wave speed for the distributed quarter-wave screen `[m/s]`.
pub const MAX_PROPAGATION_SPEED_MPS: f64 = 400_000_000.0;
/// Maximum admitted conductor length for the distributed quarter-wave screen `[m]`.
pub const MAX_CONDUCTOR_LENGTH_M: f64 = 1_000_000_000.0;

fn refusal_json(code: &str, message: &str, repair: &str) -> String {
    format!(
        "{{\"refusal\":{{\"code\":\"{code}\",\"message\":\"{message}\",\"repairs\":[\"{repair}\"]}}}}"
    )
}

fn ranked_refusal_json(code: &str, message: &str, first: &str, second: &str) -> String {
    format!(
        "{{\"refusal\":{{\"code\":\"{code}\",\"message\":\"{message}\",\"ranked_repairs\":[\"{first}\",\"{second}\"]}}}}"
    )
}

// ---------------------------------------------------------------------------
// 1. Capillary extrusion + first-mode slab cooling screen (fs-flux + fs-conduction)
// ---------------------------------------------------------------------------

/// Compose generic circular-capillary flow (`fs-flux`) and reduced slab cooling
/// (`fs-conduction`) in SI units.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn crump_fdm_step(
    dynamic_viscosity_pa_s: f64,
    capillary_length_m: f64,
    capillary_radius_m: f64,
    volumetric_flow_m3_s: f64,
    layer_thickness_m: f64,
    thermal_diffusivity_m2_s: f64,
    initial_temperature_k: f64,
    boundary_temperature_k: f64,
    threshold_temperature_k: f64,
) -> String {
    let capillary = match step_newtonian_circular_capillary(CircularCapillaryInput {
        dynamic_viscosity_pa_s,
        length_m: capillary_length_m,
        radius_m: capillary_radius_m,
        volumetric_flow_m3_s,
    }) {
        Ok(step) => step,
        Err(_) => {
            return refusal_json(
                "capillary-input-outside-domain",
                "the generic circular-capillary owner refused a non-finite, non-positive, reverse-flow, or overflowing input",
                "Use finite positive viscosity and geometry with a finite non-negative SI flow rate",
            );
        }
    };

    let thermal_input = FirstModeSlabInput {
        thickness_m: layer_thickness_m,
        thermal_diffusivity_m2_s,
        initial_temperature_k,
        boundary_temperature_k,
        threshold_temperature_k,
    };
    let thermal = match step_first_mode_slab_cooling(thermal_input) {
        Ok(step) => step,
        Err(_) => {
            return refusal_json(
                "thermal-screen-input-outside-domain",
                "the generic first-mode slab owner requires finite positive SI inputs with initial temperature above threshold above boundary",
                "Supply a monotone cooling interval and positive layer thickness and diffusivity",
            );
        }
    };
    let threshold_temperature_check_k =
        match thermal.temperature_at_s(thermal_input, thermal.time_to_threshold_s) {
            Ok(value) => value,
            Err(_) => {
                return refusal_json(
                    "thermal-screen-evaluation-failed",
                    "the admitted thermal-screen result could not be evaluated at its threshold time",
                    "Inspect the fs-conduction reduced-slab contract",
                );
            }
        };

    let mut output = String::with_capacity(720);
    let _ = write!(
        output,
        "{{\"ok\":{{\
         \"capillary_owner\":\"fs-flux::capillary::step_newtonian_circular_capillary\",\
         \"thermal_owner\":\"fs-conduction::reduced_slab::step_first_mode_slab_cooling\",\
         \"pressure_drop_pa\":{},\
         \"wall_shear_rate_per_s\":{},\
         \"hydraulic_power_w\":{},\
         \"cooling_time_constant_s\":{},\
         \"time_to_threshold_s\":{},\
         \"threshold_temperature_check_k\":{},\
         \"capillary_boundary\":\"newtonian-incompressible-fully-developed-laminar-no-slip-circular-land\",\
         \"thermal_boundary\":\"one-dimensional-fixed-boundary-first-mode-screen-no-phase-change\"\
        }}}}",
        capillary.pressure_drop_pa,
        capillary.wall_shear_rate_per_s,
        capillary.hydraulic_power_w,
        thermal.time_constant_s,
        thermal.time_to_threshold_s,
        threshold_temperature_check_k,
    );
    output
}

// ---------------------------------------------------------------------------
// 2. Steady Joule-to-gray-body filament radiative balance (fs-conduction)
// ---------------------------------------------------------------------------

/// Evaluate one steady Joule-to-gray-body radiative filament balance (`fs-conduction`).
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
pub fn edison_radiative_step(
    voltage_v: f64,
    hot_resistance_ohm: f64,
    radiating_area_m2: f64,
    emissivity: f64,
    ambient_temperature_k: f64,
) -> String {
    let state = match solve_incandescent_radiative_balance(IncandescentRadiativeInput {
        voltage_v,
        hot_resistance_ohm,
        radiating_area_m2,
        emissivity,
        ambient_temperature_k,
    }) {
        Ok(state) => state,
        Err(error) => {
            let (code, message, repair) = match error {
                IncandescentRadiativeError::NonFinite => (
                    "non-finite-input",
                    "every radiative-balance input must be finite",
                    "Supply finite SI values",
                ),
                IncandescentRadiativeError::NegativeVoltage => (
                    "negative-voltage",
                    "voltage magnitude cannot be negative",
                    "Supply a non-negative terminal-potential magnitude",
                ),
                IncandescentRadiativeError::NonPositiveResistance => (
                    "non-positive-resistance",
                    "hot filament resistance must be positive",
                    "Supply a declared positive operating-point resistance",
                ),
                IncandescentRadiativeError::NonPositiveArea => (
                    "non-positive-area",
                    "filament radiating area must be positive",
                    "Supply a declared positive surface area in square metres",
                ),
                IncandescentRadiativeError::InvalidEmissivity => (
                    "invalid-emissivity",
                    "gray-body emissivity must lie in (0, 1]",
                    "Supply a declared emissivity no greater than one",
                ),
                IncandescentRadiativeError::NonPositiveAmbientTemperature => (
                    "non-positive-ambient-temperature",
                    "radiative surroundings temperature must be positive",
                    "Supply ambient absolute temperature in kelvin",
                ),
                IncandescentRadiativeError::Unrepresentable => (
                    "unrepresentable-balance",
                    "the declared balance exceeds numerical current, power, or temperature range",
                    "Supply operating-point SI values with representable derived quantities",
                ),
            };
            return refusal_json(code, message, repair);
        }
    };

    let mut output = String::with_capacity(380);
    let _ = write!(
        output,
        "{{\"ok\":{{\
         \"voltage_v\":{},\
         \"current_a\":{},\
         \"joule_power_w\":{},\
         \"filament_temperature_k\":{},\
         \"radiative_power_w\":{},\
         \"relative_energy_closure\":{}\
         }}}}",
        state.voltage_v,
        state.current_a,
        state.joule_power_w,
        state.filament_temperature_k,
        state.radiative_power_w,
        state.relative_energy_closure,
    );
    output
}

// ---------------------------------------------------------------------------
// 3. Distributed quarter-wave transmission-line screen (fs-flux::lc)
// ---------------------------------------------------------------------------

/// Evaluate one distributed quarter-wave transmission-line resonance screen (`fs-flux::lc`).
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
pub fn tesla_transformer_step(
    frequency_hz: f64,
    propagation_speed_mps: f64,
    conductor_length_m: f64,
) -> String {
    if ![frequency_hz, propagation_speed_mps, conductor_length_m]
        .iter()
        .all(|v| v.is_finite())
    {
        return ranked_refusal_json(
            "non-finite-input",
            "every quarter-wave boundary input must be finite",
            "replace NaN or infinity with a finite value",
            "check host-side unit conversion before calling the kernel",
        );
    }
    let admitted = (0.0..=MAX_FREQUENCY_HZ).contains(&frequency_hz)
        && frequency_hz > 0.0
        && (0.0..=MAX_PROPAGATION_SPEED_MPS).contains(&propagation_speed_mps)
        && propagation_speed_mps > 0.0
        && (0.0..=MAX_CONDUCTOR_LENGTH_M).contains(&conductor_length_m)
        && conductor_length_m > 0.0;
    if !admitted {
        return ranked_refusal_json(
            "input-outside-domain",
            "quarter-wave boundary input is outside the admitted positive finite domain",
            "use positive frequency propagation-speed and conductor-length values",
            "split larger studies into values below the documented boundary caps",
        );
    }

    let result = step_quarter_wave(&QuarterWaveParams {
        frequency_hz,
        propagation_speed_mps,
        conductor_length_m,
    });
    if ![
        result.wavelength_m,
        result.quarter_wave_length_m,
        result.electrical_length_rad,
        result.quarter_wave_error_rad,
        result.length_error_m,
        result.length_ratio,
        result.remote_terminal_profile_fraction,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return ranked_refusal_json(
            "non-finite-output",
            "quarter-wave kernel produced a non-finite result",
            "reduce the admitted input magnitudes",
            "inspect the owning fs-flux kernel before retrying",
        );
    }
    if result.wavelength_m <= 0.0
        || result.quarter_wave_length_m <= 0.0
        || result.electrical_length_rad <= 0.0
        || result.length_ratio <= 0.0
        || !(0.0..=1.0).contains(&result.remote_terminal_profile_fraction)
    {
        return ranked_refusal_json(
            "output-outside-domain",
            "quarter-wave kernel produced a non-positive result",
            "increase inputs above floating-point underflow scale",
            "inspect the owning fs-flux kernel before retrying",
        );
    }
    format!(
        "{{\"ok\":{{\"wavelength_m\":{},\"quarter_wave_length_m\":{},\
         \"electrical_length_rad\":{},\"quarter_wave_error_rad\":{},\
         \"length_error_m\":{},\"length_ratio\":{},\
         \"remote_terminal_profile_fraction\":{}}}}}",
        result.wavelength_m,
        result.quarter_wave_length_m,
        result.electrical_length_rad,
        result.quarter_wave_error_rad,
        result.length_error_m,
        result.length_ratio,
        result.remote_terminal_profile_fraction,
    )
}

// ---------------------------------------------------------------------------
// 4. Reversible-clutch shaft selector topology (fs-mbd::daimler)
// ---------------------------------------------------------------------------

/// Step the reversible-clutch shaft selector topology (`fs-mbd::daimler`).
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
pub fn daimler_marine_step(shaft_selection: i32, cooling_pump_enabled: bool) -> String {
    if !matches!(shaft_selection, -1..=1) {
        return refusal_json(
            "input-outside-domain",
            "shaft_selection must be -1 (astern), 0 (neutral), or 1 (ahead)",
            "Choose one of the three source-facing drive states",
        );
    }
    let result = match step_daimler_marine(DaimlerMarineParams {
        shaft_selection: shaft_selection as i8,
        cooling_pump_enabled,
    }) {
        Ok(result) => result,
        Err(DaimlerMarineError::InvalidShaftSelection) => {
            return refusal_json(
                "input-outside-domain",
                "the multibody owner refused the shaft selector",
                "Choose -1, 0, or 1",
            );
        }
        Err(DaimlerMarineError::Multibody(_)) => {
            return refusal_json(
                "multibody-refusal",
                "the generic prismatic-joint owner refused the composition",
                "Inspect the fs-mbd prismatic shaft contract",
            );
        }
    };

    let mut output = String::with_capacity(640);
    let _ = write!(
        output,
        "{{\"ok\":{{\
         \"shaft_translation_along_axis_normalized\":{},\
         \"shaft_axis\":[{},{},{}],\
         \"shaft_joint_dofs\":{},\
         \"motor_rotation_sign\":{},\
         \"propeller_rotation_sign\":{},\
         \"ahead_coupling_engaged\":{},\
         \"astern_gearing_engaged\":{},\
         \"neutral\":{},\
         \"thrust_can_maintain_ahead_contact\":{},\
         \"passive_fore_aft_cooling_path_present\":{},\
         \"cooling_pump_active\":{}\
         }}}}",
        result.shaft_translation_along_axis_normalized,
        result.shaft_axis[0],
        result.shaft_axis[1],
        result.shaft_axis[2],
        result.shaft_joint_dofs,
        result.motor_rotation_sign,
        result.propeller_rotation_sign,
        result.ahead_coupling_engaged,
        result.astern_gearing_engaged,
        result.neutral,
        result.thrust_can_maintain_ahead_contact,
        result.passive_fore_aft_cooling_path_present,
        result.cooling_pump_active,
    );
    output
}

// ---------------------------------------------------------------------------
// 5. 6-DOF remote-center tool-manipulator topology (fs-mbd::davinci)
// ---------------------------------------------------------------------------

/// Admit one normalized 6-DOF tool-manipulator topology state (`fs-mbd::davinci`).
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn davinci_topology_step(
    base_yaw_rad: f64,
    carriage_pitch_rad: f64,
    distal_pitch_rad: f64,
    distal_yaw_rad: f64,
    tool_roll_rad: f64,
    insertion_normalized: f64,
    compatibility_identifier_present: bool,
) -> String {
    let result = match step_davinci_topology(DaVinciTopologyParams {
        base_yaw_rad,
        carriage_pitch_rad,
        distal_pitch_rad,
        distal_yaw_rad,
        tool_roll_rad,
        insertion_normalized,
        compatibility_identifier_present,
    }) {
        Ok(result) => result,
        Err(DaVinciTopologyError::InvalidInput) => {
            return refusal_json(
                "input-outside-domain",
                "angles must be finite and normalized insertion must be in [-1, 1]",
                "Use finite radians and clamp the dimensionless insertion coordinate",
            );
        }
        Err(DaVinciTopologyError::Multibody(_)) => {
            return refusal_json(
                "multibody-refusal",
                "the generic revolute/prismatic joint owner refused the composition",
                "Inspect the fs-mbd manipulator topology contract",
            );
        }
    };

    let mut output = String::with_capacity(760);
    let _ = write!(
        output,
        "{{\"ok\":{{\
         \"joint_dofs\":{},\
         \"base_yaw_axis\":[{},{},{}],\
         \"carriage_pitch_axis\":[{},{},{}],\
         \"insertion_axis\":[{},{},{}],\
         \"distal_pitch_axis\":[{},{},{}],\
         \"distal_yaw_axis\":[{},{},{}],\
         \"tool_roll_axis\":[{},{},{}],\
         \"base_yaw_rad\":{},\
         \"carriage_pitch_rad\":{},\
         \"distal_pitch_rad\":{},\
         \"distal_yaw_rad\":{},\
         \"tool_roll_rad\":{},\
         \"insertion_normalized\":{},\
         \"compatibility_identifier_present\":{}\
         }}}}",
        result.joint_dofs,
        result.base_yaw_axis[0],
        result.base_yaw_axis[1],
        result.base_yaw_axis[2],
        result.carriage_pitch_axis[0],
        result.carriage_pitch_axis[1],
        result.carriage_pitch_axis[2],
        result.insertion_axis[0],
        result.insertion_axis[1],
        result.insertion_axis[2],
        result.distal_pitch_axis[0],
        result.distal_pitch_axis[1],
        result.distal_pitch_axis[2],
        result.distal_yaw_axis[0],
        result.distal_yaw_axis[1],
        result.distal_yaw_axis[2],
        result.tool_roll_axis[0],
        result.tool_roll_axis[1],
        result.tool_roll_axis[2],
        result.base_yaw_rad,
        result.carriage_pitch_rad,
        result.distal_pitch_rad,
        result.distal_yaw_rad,
        result.tool_roll_rad,
        result.insertion_normalized,
        result.compatibility_identifier_present,
    );
    output
}

// ---------------------------------------------------------------------------
// 6. Tri-wheel planetary stair-contact geometry (fs-mbd::tri_wheel_cluster)
// ---------------------------------------------------------------------------

const INCH_M: f64 = 0.0254;
const KAMEN_SYSTEM_CENTRE_OFFSET_M: f64 = 21.0 * INCH_M;
const KAMEN_CLUSTER_RADIUS_M: f64 = 5.581 * INCH_M;
const KAMEN_ADJACENT_WHEEL_CENTRE_DISTANCE_M: f64 = 9.667 * INCH_M;
const KAMEN_STAIR_TREAD_M: f64 = 10.9 * INCH_M;
const KAMEN_STAIR_RISE_M: f64 = 6.85 * INCH_M;
const KAMEN_RISER_TO_UPPER_CONTACT_M: f64 = 3.011 * INCH_M;
const KAMEN_WHEEL_RADIUS_M: f64 = 3.81 * INCH_M;
const KAMEN_CONTACT_TOLERANCE_M: f64 = 1.0e-8;

#[derive(Clone, Copy)]
struct TriWheelSourcePose {
    name: &'static str,
    figure: &'static str,
    axle_x_m: f64,
    axle_y_m: f64,
    carrier_rotation_rad: f64,
    chassis_pitch_rad: f64,
    stair_active: bool,
}

fn tri_wheel_source_pose(state_index: u8) -> Option<TriWheelSourcePose> {
    let adjacent_dist = 3.0_f64.sqrt() * KAMEN_CLUSTER_RADIUS_M;
    let start_rotation = -(PI / 3.0 - (KAMEN_STAIR_RISE_M / adjacent_dist).asin());
    let wheel_a_angle = -PI / 2.0 + start_rotation;
    let start_axle_x = -KAMEN_WHEEL_RADIUS_M - KAMEN_CLUSTER_RADIUS_M * wheel_a_angle.cos();
    let start_axle_y = KAMEN_WHEEL_RADIUS_M - KAMEN_CLUSTER_RADIUS_M * wheel_a_angle.sin();
    let start_pitch = wheel_a_angle + (TAU - 2.814) - PI / 2.0;

    let wheel_b_angle = PI / 6.0 + start_rotation;
    let transfer_pitch = wheel_b_angle + (TAU - 5.236) - PI / 2.0;

    let climb_rotation = start_rotation - 2.0 * PI / 3.0;
    let climb_wheel_b_angle = PI / 6.0 + climb_rotation;
    let climb_axle_x = KAMEN_STAIR_TREAD_M
        - KAMEN_WHEEL_RADIUS_M
        - KAMEN_CLUSTER_RADIUS_M * climb_wheel_b_angle.cos();
    let climb_axle_y = KAMEN_STAIR_RISE_M + KAMEN_WHEEL_RADIUS_M
        - KAMEN_CLUSTER_RADIUS_M * climb_wheel_b_angle.sin();
    let climb_pitch = climb_wheel_b_angle + (TAU - 2.814) - PI / 2.0;

    match state_index {
        0 => Some(TriWheelSourcePose {
            name: "ground_support",
            figure: "claim-16-four-ground-wheels-comparison",
            axle_x_m: 0.0,
            axle_y_m: KAMEN_WHEEL_RADIUS_M + KAMEN_CLUSTER_RADIUS_M / 2.0,
            carrier_rotation_rad: -PI / 3.0,
            chassis_pitch_rad: 0.0,
            stair_active: false,
        }),
        1 => Some(TriWheelSourcePose {
            name: "balance",
            figure: "figure-39a",
            axle_x_m: 0.0,
            axle_y_m: KAMEN_WHEEL_RADIUS_M + KAMEN_CLUSTER_RADIUS_M,
            carrier_rotation_rad: 0.0,
            chassis_pitch_rad: 0.0,
            stair_active: false,
        }),
        2 => Some(TriWheelSourcePose {
            name: "stair_start",
            figure: "figure-39b",
            axle_x_m: start_axle_x,
            axle_y_m: start_axle_y,
            carrier_rotation_rad: start_rotation,
            chassis_pitch_rad: start_pitch,
            stair_active: true,
        }),
        3 => Some(TriWheelSourcePose {
            name: "weight_transfer",
            figure: "figure-41b",
            axle_x_m: start_axle_x,
            axle_y_m: start_axle_y,
            carrier_rotation_rad: start_rotation,
            chassis_pitch_rad: transfer_pitch,
            stair_active: true,
        }),
        4 => Some(TriWheelSourcePose {
            name: "climb",
            figure: "figure-42c",
            axle_x_m: climb_axle_x,
            axle_y_m: climb_axle_y,
            carrier_rotation_rad: climb_rotation,
            chassis_pitch_rad: climb_pitch,
            stair_active: true,
        }),
        5 => Some(TriWheelSourcePose {
            name: "transition",
            figure: "figure-38-zero-crossing-on-upper-tread",
            axle_x_m: 1.5 * KAMEN_STAIR_TREAD_M,
            axle_y_m: 2.0 * KAMEN_STAIR_RISE_M + KAMEN_WHEEL_RADIUS_M + KAMEN_CLUSTER_RADIUS_M,
            carrier_rotation_rad: -4.0 * PI / 3.0,
            chassis_pitch_rad: 0.0,
            stair_active: true,
        }),
        _ => None,
    }
}

/// Resolve one source-dimensioned tri-wheel stair-contact state (`fs-mbd::tri_wheel_cluster`).
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
pub fn kamen_cluster_step(state_index: u8) -> String {
    let Some(pose) = tri_wheel_source_pose(state_index) else {
        return refusal_json(
            "state-outside-domain",
            "state index must be in the inclusive range 0 through 5",
            "Choose one of the six declared source-reading states",
        );
    };

    let result = match step_tri_wheel_stair_contact(TriWheelStairInput {
        cluster_radius_m: KAMEN_CLUSTER_RADIUS_M,
        wheel_radius_m: KAMEN_WHEEL_RADIUS_M,
        axle_x_m: pose.axle_x_m,
        axle_y_m: pose.axle_y_m,
        carrier_rotation_rad: pose.carrier_rotation_rad,
        stair_rise_m: KAMEN_STAIR_RISE_M,
        stair_tread_m: KAMEN_STAIR_TREAD_M,
        stair_active: pose.stair_active,
        contact_tolerance_m: KAMEN_CONTACT_TOLERANCE_M,
    }) {
        Ok(result) => result,
        Err(TriWheelStairError::InvalidInput(_)) => {
            return refusal_json(
                "invalid-source-pose",
                "the source-dimensioned tri-wheel pose contains an invalid scalar",
                "Inspect the dimension mapping",
            );
        }
        Err(TriWheelStairError::PenetratingSupport { .. }) => {
            return refusal_json(
                "support-penetration",
                "the rigid wheel geometry penetrates a horizontal support",
                "Correct the source-pose transform before rendering",
            );
        }
        Err(TriWheelStairError::PenetratingRiser { .. }) => {
            return refusal_json(
                "riser-penetration",
                "the rigid wheel geometry intersects a finite vertical stair riser",
                "Correct the pose mapping before rendering",
            );
        }
        Err(TriWheelStairError::Unsupported { .. }) => {
            return refusal_json(
                "unsupported-pose",
                "no wheel touches a horizontal support in the selected state",
                "Correct the source-pose transform before rendering",
            );
        }
    };

    let riser_clearance_json = result.signed_riser_clearances_m.map(|value| {
        value.map_or_else(|| "null".to_owned(), |clearance_m| clearance_m.to_string())
    });
    let minimum_riser_clearance_json = result
        .minimum_riser_clearance_m
        .map_or_else(|| "null".to_owned(), |clearance_m| clearance_m.to_string());
    let mut output = String::with_capacity(1_800);
    let _ = write!(
        output,
        "{{\"ok\":{{\
         \"owner\":\"fs-mbd::tri_wheel_cluster::step_tri_wheel_stair_contact\",\
         \"boundary\":\"rigid-planar-three-equal-wheels-horizontal-support-and-finite-riser-clearance-no-force-friction-compliance-impact-motor-controller-or-sensor\",\
         \"source_receipt\":\"us-5701965-table-1-figures-39-through-42\",\
         \"state\":\"{}\",\
         \"source_figure\":\"{}\",\
         \"system_centre_offset_m\":{},\
         \"cluster_radius_m\":{},\
         \"adjacent_wheel_centre_distance_m\":{},\
         \"wheel_radius_m\":{},\
         \"stair_rise_m\":{},\
         \"stair_tread_m\":{},\
         \"riser_to_upper_contact_m\":{},\
         \"axle_x_m\":{},\
         \"axle_y_m\":{},\
         \"carrier_rotation_rad\":{},\
         \"chassis_pitch_rad\":{},\
         \"stair_active\":{},\
         \"wheel_centres_m\":[[{},{}],[{},{}],[{},{}]],\
         \"signed_vertical_gaps_m\":[{},{},{}],\
         \"contact_mask\":[{},{},{}],\
         \"contact_count\":{},\
         \"minimum_gap_m\":{},\
         \"signed_riser_clearances_m\":[{},{},{}],\
         \"riser_contact_mask\":[{},{},{}],\
         \"riser_contact_count\":{},\
         \"minimum_riser_clearance_m\":{}\
         }}}}",
        pose.name,
        pose.figure,
        KAMEN_SYSTEM_CENTRE_OFFSET_M,
        KAMEN_CLUSTER_RADIUS_M,
        KAMEN_ADJACENT_WHEEL_CENTRE_DISTANCE_M,
        KAMEN_WHEEL_RADIUS_M,
        KAMEN_STAIR_RISE_M,
        KAMEN_STAIR_TREAD_M,
        KAMEN_RISER_TO_UPPER_CONTACT_M,
        pose.axle_x_m,
        pose.axle_y_m,
        pose.carrier_rotation_rad,
        pose.chassis_pitch_rad,
        pose.stair_active,
        result.wheel_centres_m[0][0],
        result.wheel_centres_m[0][1],
        result.wheel_centres_m[1][0],
        result.wheel_centres_m[1][1],
        result.wheel_centres_m[2][0],
        result.wheel_centres_m[2][1],
        result.signed_vertical_gaps_m[0],
        result.signed_vertical_gaps_m[1],
        result.signed_vertical_gaps_m[2],
        result.contact_mask[0],
        result.contact_mask[1],
        result.contact_mask[2],
        result.contact_count,
        result.minimum_gap_m,
        riser_clearance_json[0],
        riser_clearance_json[1],
        riser_clearance_json[2],
        result.riser_contact_mask[0],
        result.riser_contact_mask[1],
        result.riser_contact_mask[2],
        result.riser_contact_count,
        minimum_riser_clearance_json,
    );
    output
}

// ---------------------------------------------------------------------------
// 7. Multi-digit tendon-pulley static torque law (fs-mbd::salisbury)
// ---------------------------------------------------------------------------

/// Evaluate the four-tension / three-torque tendon transmission relation (`fs-mbd::salisbury`).
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn salisbury_hand_step(
    tension_t1_n: f64,
    tension_t2_n: f64,
    tension_t3_n: f64,
    tension_t4_n: f64,
    radius_scale_m: f64,
    first_idler_fixed: bool,
) -> String {
    let result = match step_salisbury_hand(SalisburyHandParams {
        tension_t1_n,
        tension_t2_n,
        tension_t3_n,
        tension_t4_n,
        radius_scale_m,
        first_idler_fixed,
    }) {
        Ok(result) => result,
        Err(SalisburyHandError::InvalidInput) => {
            return refusal_json(
                "input-outside-domain",
                "cable tensions must be finite and non-negative and the declared radius scale must be finite and positive",
                "Use non-negative newtons and a positive radius in metres",
            );
        }
        Err(SalisburyHandError::Multibody(_)) => {
            return refusal_json(
                "multibody-refusal",
                "the generic revolute-joint owner refused the hand topology",
                "Inspect the fs-mbd tendon-hand contract",
            );
        }
    };

    let mut output = String::with_capacity(720);
    let _ = write!(
        output,
        "{{\"ok\":{{\
         \"scalar_joint_coordinates\":{},\
         \"digit_count\":{},\
         \"palm_root_present\":{},\
         \"joint_parent_coordinates\":[{},{},{},{},{},{},{},{},{}],\
         \"cable_end_count\":{},\
         \"axis_1\":[{},{},{}],\
         \"axis_2\":[{},{},{}],\
         \"axis_3\":[{},{},{}],\
         \"tendon_tensions_n\":[{},{},{},{}],\
         \"pulley_radii_m\":[{},{},{}],\
         \"joint_torques_nm\":[{},{},{}],\
         \"claim_1_routing_present\":{},\
         \"claim_2_first_idler_fixed\":{},\
         \"historical_dynamics_available\":{}\
        }}}}",
        result.scalar_joint_coordinates,
        result.digit_count,
        result.palm_root_present,
        result.joint_parent_coordinates[0],
        result.joint_parent_coordinates[1],
        result.joint_parent_coordinates[2],
        result.joint_parent_coordinates[3],
        result.joint_parent_coordinates[4],
        result.joint_parent_coordinates[5],
        result.joint_parent_coordinates[6],
        result.joint_parent_coordinates[7],
        result.joint_parent_coordinates[8],
        result.cable_end_count,
        result.axis_1[0],
        result.axis_1[1],
        result.axis_1[2],
        result.axis_2[0],
        result.axis_2[1],
        result.axis_2[2],
        result.axis_3[0],
        result.axis_3[1],
        result.axis_3[2],
        result.tendon_tensions_n[0],
        result.tendon_tensions_n[1],
        result.tendon_tensions_n[2],
        result.tendon_tensions_n[3],
        result.pulley_radii_m[0],
        result.pulley_radii_m[1],
        result.pulley_radii_m[2],
        result.joint_torques_nm[0],
        result.joint_torques_nm[1],
        result.joint_torques_nm[2],
        result.claim_1_routing_present,
        result.claim_2_first_idler_fixed,
        result.historical_dynamics_available,
    );
    output
}

// ---------------------------------------------------------------------------
// 8. Cylindrical-coordinate industrial manipulator topology (fs-mbd::versatran)
// ---------------------------------------------------------------------------

/// Admit one cylindrical-coordinate industrial manipulator topology state (`fs-mbd::versatran`).
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn versatran_topology_step(
    column_rotation_rad: f64,
    arm_vertical_normalized: f64,
    arm_horizontal_normalized: f64,
    wrist_rotation_rad: f64,
    wrist_swing_rad: f64,
    work_member_rack_normalized: f64,
    automatic_program_mode_selected: bool,
) -> String {
    let result = match step_versatran_topology(VersatranTopologyParams {
        column_rotation_rad,
        arm_vertical_normalized,
        arm_horizontal_normalized,
        wrist_rotation_rad,
        wrist_swing_rad,
        work_member_rack_normalized,
        automatic_program_mode_selected,
    }) {
        Ok(result) => result,
        Err(VersatranTopologyError::InvalidInput) => {
            return refusal_json(
                "input-outside-domain",
                "rotations must be finite and normalized arm/rack coordinates must be in [0, 1]",
                "Use finite radians and clamp each dimensionless coordinate to its declared interval",
            );
        }
        Err(VersatranTopologyError::Multibody(_)) => {
            return refusal_json(
                "multibody-refusal",
                "the generic revolute/prismatic joint owner refused the composition",
                "Inspect the fs-mbd industrial manipulator contract",
            );
        }
    };

    let mut output = String::with_capacity(1_200);
    let _ = write!(
        output,
        "{{\"ok\":{{\
         \"scalar_channels\":{},\
         \"geometric_motion_joints\":{},\
         \"work_member_operation_channels\":{},\
         \"revolute_joint_count\":{},\
         \"prismatic_joint_count\":{},\
         \"column_rotation_axis\":[{},{},{}],\
         \"arm_vertical_axis\":[{},{},{}],\
         \"arm_horizontal_axis\":[{},{},{}],\
         \"wrist_rotation_axis\":[{},{},{}],\
         \"wrist_swing_axis\":[{},{},{}],\
         \"work_member_rack_axis\":[{},{},{}],\
         \"column_rotation_rad\":{},\
         \"arm_vertical_normalized\":{},\
         \"arm_horizontal_normalized\":{},\
         \"wrist_rotation_rad\":{},\
         \"wrist_swing_rad\":{},\
         \"work_member_rack_normalized\":{},\
         \"automatic_program_mode_selected\":{},\
         \"historical_geometry_available\":{},\
         \"historical_dynamics_available\":{}\
         }}}}",
        result.scalar_channels,
        result.geometric_motion_joints,
        result.work_member_operation_channels,
        result.revolute_joint_count,
        result.prismatic_joint_count,
        result.column_rotation_axis[0],
        result.column_rotation_axis[1],
        result.column_rotation_axis[2],
        result.arm_vertical_axis[0],
        result.arm_vertical_axis[1],
        result.arm_vertical_axis[2],
        result.arm_horizontal_axis[0],
        result.arm_horizontal_axis[1],
        result.arm_horizontal_axis[2],
        result.wrist_rotation_axis[0],
        result.wrist_rotation_axis[1],
        result.wrist_rotation_axis[2],
        result.wrist_swing_axis[0],
        result.wrist_swing_axis[1],
        result.wrist_swing_axis[2],
        result.work_member_rack_axis[0],
        result.work_member_rack_axis[1],
        result.work_member_rack_axis[2],
        result.column_rotation_rad,
        result.arm_vertical_normalized,
        result.arm_horizontal_normalized,
        result.wrist_rotation_rad,
        result.wrist_swing_rad,
        result.work_member_rack_normalized,
        result.automatic_program_mode_selected,
        result.historical_geometry_available,
        result.historical_dynamics_available,
    );
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_eight_consolidated_screens_admit_and_refuse() {
        let fdm = crump_fdm_step(280.0, 1.6e-3, 0.2e-3, 4.05e-9, 0.2e-3, 0.082e-6, 498.15, 298.15, 378.15);
        assert!(fdm.contains("\"pressure_drop_pa\":2887707.287459"));
        assert!(crump_fdm_step(280.0, 1.6e-3, 0.0, 4.05e-9, 0.2e-3, 0.082e-6, 498.15, 298.15, 378.15)
            .contains("\"code\":\"capillary-input-outside-domain\""));

        let edison = edison_radiative_step(110.0, 150.0, PI * 0.000_177_8 * 0.22, 0.8, 293.15);
        assert!(edison.contains("\"filament_temperature_k\""));
        assert!(edison_radiative_step(110.0, 150.0, 0.000_123, 1.2, 293.15)
            .contains("\"code\":\"invalid-emissivity\""));

        let tesla = tesla_transformer_step(925.0, 185_000.0 * 1_609.344, 50.0 * 1_609.344);
        assert!(tesla.starts_with("{\"ok\":"));
        assert!(tesla_transformer_step(0.0, 185_000.0 * 1_609.344, 50.0 * 1_609.344)
            .contains("\"code\":\"input-outside-domain\""));

        let daimler = daimler_marine_step(1, true);
        assert!(daimler.contains("\"ahead_coupling_engaged\":true"));
        assert!(daimler_marine_step(2, false).contains("\"code\":\"input-outside-domain\""));

        let davinci = davinci_topology_step(0.2, -0.3, 0.4, -0.1, 1.2, 0.25, true);
        assert!(davinci.contains("\"joint_dofs\":6"));
        assert!(davinci_topology_step(0.0, 0.0, 0.0, 0.0, 0.0, 1.2, true)
            .contains("\"code\":\"input-outside-domain\""));

        let kamen = kamen_cluster_step(2);
        assert!(kamen.contains("\"contact_mask\":[true,true,false]"));
        assert!(kamen_cluster_step(6).contains("\"code\":\"state-outside-domain\""));

        let salisbury = salisbury_hand_step(20.0, 15.0, 5.0, 10.0, 0.01, true);
        assert!(salisbury.contains("\"scalar_joint_coordinates\":9"));
        assert!(salisbury_hand_step(20.0, 15.0, -1.0, 10.0, 0.01, true)
            .contains("\"code\":\"input-outside-domain\""));

        let versatran = versatran_topology_step(0.2, 0.35, 0.65, -0.4, 0.3, 0.8, true);
        assert!(versatran.contains("\"scalar_channels\":6"));
        assert!(versatran_topology_step(0.0, 1.2, 0.0, 0.0, 0.0, 0.0, false)
            .contains("\"code\":\"input-outside-domain\""));
    }
}
