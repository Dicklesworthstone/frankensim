//! Browser and native boundary for Elisha Otis's US 31,128 safety elevator.
//!
//! Ships two surfaces:
//! - [`fs_system::mechanisms::hoist_arrest::OtisSafetySystem`] and [`OtisDynamicElevator`]: convergence-architecture
//!   5-component `fs_system::System` (`winding_drum`, `hoist_rope`,
//!   `leaf_spring_pawl`, `platform_rail`, `rack_pawl_contact`) where cutting
//!   the rope removes only the hoist-rope connection and pawl deployment,
//!   toothed-rack engagement, Claim 3 brake arrest/runaway, Claim 4 counterpoise
//!   work reduction, and heat dissipation emerge from real dynamics and
//!   `fs_system::Ledger` conservation (bead `frankensim-rc-1109-root-3gc12.13.1`).
//! - [`otis_topology_step`]: legacy source-bounded kinematic topology evaluator
//!   owned by `fs-mbd::otis`, retained intact for backward compatibility until
//!   the owner approves removal.


use core::fmt::Write as _;
use fs_mbd::otis::{OtisTopologyError, OtisTopologyParams, step_otis_topology};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;


use fs_system::mechanisms::hoist_arrest::{
    DEFAULT_SUBSTEP_S, OtisDynamicSnapshot, OtisElevatorCard, OtisSafetySystem,
};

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

fn snapshot_ok_json(snap: &OtisDynamicSnapshot) -> String {
    let mut out = String::with_capacity(1_792);
    let _ = write!(
        out,
        "{{\"ok\":{{\
         \"time_s\":{},\
         \"steps\":{},\
         \"platform_y_m\":{},\
         \"platform_position_normalized\":{},\
         \"counterpoise_position_normalized\":{},\
         \"platform_v_m_s\":{},\
         \"platform_accel_m_s2\":{},\
         \"drum_y_m\":{},\
         \"drum_v_m_s\":{},\
         \"drum_angle_rad\":{},\
         \"drum_motor_work_j\":{},\
         \"rope_tension_n\":{},\
         \"rope_intact\":{},\
         \"pawl_angle_rad\":{},\
         \"pawl_deployment_normalized\":{},\
         \"pawl_omega_rad_s\":{},\
         \"pawls_engaged_in_rack\":{},\
         \"engaged_tooth_y_m\":{},\
         \"rack_contact_force_n\":{},\
         \"peak_rack_force_n\":{},\
         \"peak_arrest_decel_m_s2\":{},\
         \"drop_distance_since_cut_m\":{},\
         \"time_to_pawl_engage_s\":{},\
         \"arrested_on_rack\":{},\
         \"ledger_energy_residual_j\":{},\
         \"ledger_entropy_generated_j_per_k\":{},\
         \"rack_heat_j\":{},\
         \"rail_heat_j\":{},\
         \"rope_heat_j\":{},\
         \"pawl_heat_j\":{},\
         \"drum_heat_j\":{}\
         }}}}",
        json_f64(snap.time_s),
        snap.steps,
        json_f64(snap.platform_y_m),
        json_f64(snap.platform_position_normalized),
        json_f64(snap.counterpoise_position_normalized),
        json_f64(snap.platform_v_m_s),
        json_f64(snap.platform_accel_m_s2),
        json_f64(snap.drum_y_m),
        json_f64(snap.drum_v_m_s),
        json_f64(snap.drum_angle_rad),
        json_f64(snap.drum_motor_work_j),
        json_f64(snap.rope_tension_n),
        snap.rope_intact,
        json_f64(snap.pawl_angle_rad),
        json_f64(snap.pawl_deployment_normalized),
        json_f64(snap.pawl_omega_rad_s),
        snap.pawls_engaged_in_rack,
        json_f64(snap.engaged_tooth_y_m),
        json_f64(snap.rack_contact_force_n),
        json_f64(snap.peak_rack_force_n),
        json_f64(snap.peak_arrest_decel_m_s2),
        json_f64(snap.drop_distance_since_cut_m),
        json_f64(snap.time_to_pawl_engage_s),
        snap.arrested_on_rack,
        json_f64(snap.ledger_energy_residual_j),
        json_f64(snap.ledger_entropy_generated_j_per_k),
        json_f64(snap.rack_heat_j),
        json_f64(snap.rail_heat_j),
        json_f64(snap.rope_heat_j),
        json_f64(snap.pawl_heat_j),
        json_f64(snap.drum_heat_j),
    );
    out
}

/// Stateful browser/native handle to the convergence-architecture Otis safety elevator.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct OtisDynamicElevator {
    inner: OtisSafetySystem,
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl OtisDynamicElevator {
    /// Construct a nominal 1861 freight-scale Otis safety elevator with all claims installed.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(constructor))]
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: OtisSafetySystem::new(OtisElevatorCard::nominal_1861_freight())
                .expect("nominal Otis card is valid"),
        }
    }

    /// Construct an Otis elevator with assembly edits matching US 31,128 claim counterfactuals.
    #[must_use]
    pub fn with_assembly(
        has_pawls: bool,
        has_leaf_spring: bool,
        has_brake_interlock: bool,
        has_counterpoise: bool,
    ) -> Self {
        let mut card = OtisElevatorCard::nominal_1861_freight();
        card.has_pawls = has_pawls;
        card.has_leaf_spring = has_leaf_spring;
        card.has_brake_interlock = has_brake_interlock;
        card.has_counterpoise = has_counterpoise;
        Self {
            inner: OtisSafetySystem::new(card).expect("assembly-edited Otis card is valid"),
        }
    }

    /// Set hoist drive command: `-1` lower, `0` stop, `1` raise.
    pub fn set_drive(&mut self, drive_command: i8) {
        self.inner.set_drive(drive_command);
    }

    /// Pull or release stop rope U.
    pub fn set_stop_rope(&mut self, pulled: bool) {
        self.inner.set_stop_rope(pulled);
    }

    /// Cut lifting rope G at the current simulation instant (no arrest is scripted).
    pub fn cut_rope(&mut self) {
        self.inner.cut_rope();
    }

    /// Advance the sealed `fs_system::System` by `duration_s` [s] and return JSON telemetry.
    #[must_use]
    pub fn step(&mut self, duration_s: f64) -> String {
        if !duration_s.is_finite() || duration_s <= 0.0 || duration_s > 2.0 {
            return refusal_json(
                "invalid-step",
                "duration_s must be finite and in (0, 2.0] seconds",
                "Pass a positive step duration <= 2.0 s",
            );
        }
        match self.inner.advance(duration_s, DEFAULT_SUBSTEP_S) {
            Ok(_) => snapshot_ok_json(&self.inner.snapshot()),
            Err(err) => refusal_json(
                "system-step-refusal",
                &err.to_string(),
                "Inspect elevator state or reduce step duration",
            ),
        }
    }

    /// Return the current telemetry and ledger JSON without advancing time.
    #[must_use]
    pub fn snapshot_json(&self) -> String {
        snapshot_ok_json(&self.inner.snapshot())
    }
}

impl Default for OtisDynamicElevator {
    fn default() -> Self {
        Self::new()
    }
}

/// Admit one source-order US 31,128 topology state (legacy kinematic illustration surface).
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn otis_topology_step(
    platform_position_normalized: f64,
    drive_phase_rad: f64,
    drive_command: i8,
    rope_g_intact: bool,
    stop_rope_pulled: bool,
    claim_1_hook_lock_enabled: bool,
    claim_3_brake_interlock_enabled: bool,
    claim_4_counterpoise_enabled: bool,
) -> String {
    let result = match step_otis_topology(OtisTopologyParams {
        platform_position_normalized,
        drive_phase_rad,
        drive_command,
        rope_g_intact,
        stop_rope_pulled,
        claim_1_hook_lock_enabled,
        claim_3_brake_interlock_enabled,
        claim_4_counterpoise_enabled,
    }) {
        Ok(result) => result,
        Err(OtisTopologyError::InvalidInput) => {
            return refusal_json(
                "input-outside-domain",
                "platform position must be in [0,1], phase finite, and drive command -1, 0, or 1",
                "Clamp platform travel, use a finite phase, and choose a declared drive command",
            );
        }
        Err(OtisTopologyError::Multibody(_)) => {
            return refusal_json(
                "multibody-refusal",
                "the generic revolute/prismatic joint owner refused the composition",
                "Inspect the fs-mbd Otis topology contract",
            );
        }
    };

    let mut output = String::with_capacity(2_000);
    let _ = write!(
        output,
        "{{\"ok\":{{\
         \"scalar_joint_coordinates\":{},\
         \"independent_drive_dofs\":{},\
         \"platform_axis\":[{},{},{}],\
         \"safety_bar_axis\":[{},{},{}],\
         \"safety_lever_axis\":[{},{},{}],\
         \"winding_drum_axis\":[{},{},{}],\
         \"shipper_axis\":[{},{},{}],\
         \"brake_axis\":[{},{},{}],\
         \"counterpoise_axis\":[{},{},{}],\
         \"platform_position_normalized\":{},\
         \"counterpoise_position_normalized\":{},\
         \"drive_phase_rad\":{},\
         \"requested_drive_direction\":{},\
         \"platform_motion_direction\":{},\
         \"shipper_position_normalized\":{},\
         \"straight_belt_o_working\":{},\
         \"cross_belt_p_working\":{},\
         \"both_belts_idle\":{},\
         \"brake_z_engaged\":{},\
         \"stop_rope_geometry_active\":{},\
         \"lower_limit_stop_active\":{},\
         \"rope_g_taut\":{},\
         \"safety_bar_release_normalized\":{},\
         \"safety_lever_rotation_normalized\":{},\
         \"pawls_f_engaged\":{},\
         \"claim_1_hook_lock_satisfied\":{},\
         \"free_fall_counterfactual\":{},\
         \"claim_3_stop_interlock_satisfied\":{},\
         \"claim_4_counterpoise_topology_satisfied\":{},\
         \"mechanism_mode\":\"{}\"\
         }}}}",
        result.scalar_joint_coordinates,
        result.independent_drive_dofs,
        result.platform_axis[0],
        result.platform_axis[1],
        result.platform_axis[2],
        result.safety_bar_axis[0],
        result.safety_bar_axis[1],
        result.safety_bar_axis[2],
        result.safety_lever_axis[0],
        result.safety_lever_axis[1],
        result.safety_lever_axis[2],
        result.winding_drum_axis[0],
        result.winding_drum_axis[1],
        result.winding_drum_axis[2],
        result.shipper_axis[0],
        result.shipper_axis[1],
        result.shipper_axis[2],
        result.brake_axis[0],
        result.brake_axis[1],
        result.brake_axis[2],
        result.counterpoise_axis[0],
        result.counterpoise_axis[1],
        result.counterpoise_axis[2],
        result.platform_position_normalized,
        result.counterpoise_position_normalized,
        result.drive_phase_rad,
        result.requested_drive_direction,
        result.platform_motion_direction,
        result.shipper_position_normalized,
        result.straight_belt_o_working,
        result.cross_belt_p_working,
        result.both_belts_idle,
        result.brake_z_engaged,
        result.stop_rope_geometry_active,
        result.lower_limit_stop_active,
        result.rope_g_taut,
        result.safety_bar_release_normalized,
        result.safety_lever_rotation_normalized,
        result.pawls_f_engaged,
        result.claim_1_hook_lock_satisfied,
        result.free_fall_counterfactual,
        result.claim_3_stop_interlock_satisfied,
        result.claim_4_counterpoise_topology_satisfied,
        result.mechanism_mode,
    );
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_the_complete_generic_joint_topology() {
        let output = otis_topology_step(0.55, 0.0, 1, true, false, true, true, true);
        assert!(output.contains("\"scalar_joint_coordinates\":12"));
        assert!(output.contains("\"platform_axis\":[0,1,0]"));
        assert!(output.contains("\"straight_belt_o_working\":true"));
        assert!(output.contains("\"mechanism_mode\":\"raise\""));
    }

    #[test]
    fn rope_failure_proves_the_hook_lock_and_counterfactual() {
        let caught = otis_topology_step(0.55, 0.0, 1, false, false, true, true, true);
        assert!(caught.contains("\"pawls_f_engaged\":true"));
        assert!(caught.contains("\"platform_motion_direction\":0"));

        let removed = otis_topology_step(0.55, 0.0, 1, false, false, false, true, true);
        assert!(removed.contains("\"free_fall_counterfactual\":true"));
        assert!(removed.contains("\"platform_motion_direction\":-1"));
    }

    #[test]
    fn invalid_travel_and_command_refuse() {
        let bad_travel = otis_topology_step(1.2, 0.0, 1, true, false, true, true, true);
        assert!(bad_travel.contains("\"code\":\"input-outside-domain\""));
        let bad_command = otis_topology_step(0.5, 0.0, 2, true, false, true, true, true);
        assert!(bad_command.contains("\"code\":\"input-outside-domain\""));
    }

    #[test]
    fn dynamic_wasm_handle_arrests_on_cut_rope_and_refuses_bad_step() {
        let mut elev = OtisDynamicElevator::new();
        let bad = elev.step(-0.1);
        assert!(bad.contains("\"code\":\"invalid-step\""));

        let hold = elev.step(0.02);
        assert!(hold.contains("\"pawls_engaged_in_rack\":false"));

        elev.cut_rope();
        let caught = elev.step(0.35);
        assert!(caught.contains("\"pawls_engaged_in_rack\":true"));
        assert!(caught.contains("\"arrested_on_rack\":true"));

        let mut free_fall = OtisDynamicElevator::with_assembly(false, true, true, true);
        free_fall.cut_rope();
        let fell = free_fall.step(0.35);
        assert!(fell.contains("\"pawls_engaged_in_rack\":false"));
        assert!(fell.contains("\"arrested_on_rack\":false"));
    }
}
