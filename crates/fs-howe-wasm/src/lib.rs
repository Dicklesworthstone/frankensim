//! Browser and native boundary for Elias Howe's US 4,750 lockstitch sewing machine.
//!
//! Ships two surfaces:
//! - [`system::HoweSewingSystem`] and [`HoweDynamicMachine`]:
//!   convergence-architecture 3-component `fs_system::System` composing
//!   main-shaft flywheel & belt drive, cloth-piercing needle & dynamic Claim 1
//!   lockstitch take-up, and wrought-iron shuttle K translating along prismatic
//!   trough I with `fs_system::Ledger` First- and Second-Law closure (bead
//!   `frankensim-rc-1109-root-3gc12.13.4`).
//! - [`howe_topology_step`]: legacy source-bounded kinematic topology surface
//!   owned by `fs-mbd::howe`, retained intact for backward compatibility.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use core::fmt::Write as _;
use fs_mbd::howe::{HoweTopologyError, HoweTopologyParams, step_howe_topology};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

pub mod system;

use system::{DEFAULT_SUBSTEP_S, HoweDynamicSnapshot, HoweMachineCard, HoweSewingSystem};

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

fn json_f64(value: f64) -> String {
    if value.is_finite() {
        format!("{value}")
    } else {
        "null".to_string()
    }
}

fn refusal_json(code: &str, message: &str, repair: &str) -> String {
    format!(
        "{{\"refusal\":{{\"code\":\"{}\",\"message\":\"{}\",\"repairs\":[\"{}\"]}}}}",
        escape_json(code),
        escape_json(message),
        escape_json(repair),
    )
}

fn dynamic_snapshot_json(snap: &HoweDynamicSnapshot) -> String {
    let mut out = String::with_capacity(1_024);
    let _ = write!(
        out,
        "{{\"ok\":{{\
         \"time_s\":{},\
         \"steps\":{},\
         \"crank_angle_rad\":{},\
         \"shaft_omega_rad_s\":{},\
         \"stitches_per_minute\":{},\
         \"shuttle_x_m\":{},\
         \"shuttle_v_m_s\":{},\
         \"peak_shuttle_speed_m_s\":{},\
         \"lockstitch_count\":{},\
         \"peak_takeup_torque_nm\":{},\
         \"drive_work_j\":{},\
         \"ledger_energy_residual_j\":{},\
         \"ledger_entropy_generated_j_per_k\":{},\
         \"shaft_heat_j\":{},\
         \"needle_cloth_heat_j\":{},\
         \"shuttle_trough_heat_j\":{}\
         }}}}",
        json_f64(snap.time_s),
        snap.steps,
        json_f64(snap.crank_angle_rad),
        json_f64(snap.shaft_omega_rad_s),
        json_f64(snap.stitches_per_minute),
        json_f64(snap.shuttle_x_m),
        json_f64(snap.shuttle_v_m_s),
        json_f64(snap.peak_shuttle_speed_m_s),
        snap.lockstitch_count,
        json_f64(snap.peak_takeup_torque_nm),
        json_f64(snap.drive_work_j),
        json_f64(snap.ledger_energy_residual_j),
        json_f64(snap.ledger_entropy_generated_j_per_k),
        json_f64(snap.shaft_heat_j),
        json_f64(snap.needle_cloth_heat_j),
        json_f64(snap.shuttle_trough_heat_j),
    );
    out
}

/// Stateful browser/native handle to the convergence-architecture Howe lockstitch machine.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct HoweDynamicMachine {
    inner: HoweSewingSystem,
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl HoweDynamicMachine {
    /// Construct a nominal 1846 benchtop Howe lockstitch sewing machine.
    #[cfg_attr(target_arch = "wasm32", wasm_bindgen(constructor))]
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: HoweSewingSystem::new(HoweMachineCard::nominal_1846_lockstitch())
                .expect("nominal Howe card is valid"),
        }
    }

    /// Construct with assembly edits for Claim 1 interlock and thread loading.
    #[must_use]
    pub fn with_assembly(has_claim_1_interlock: bool, thread_loaded: bool) -> Self {
        let mut card = HoweMachineCard::nominal_1846_lockstitch();
        card.has_claim_1_interlock = has_claim_1_interlock;
        card.thread_loaded = thread_loaded;
        Self {
            inner: HoweSewingSystem::new(card).expect("assembly-edited Howe card is valid"),
        }
    }

    /// Enable or disable treadle/handwheel drive (`false` = unpowered coast-down).
    pub fn set_drive_enabled(&mut self, enabled: bool) {
        self.inner.set_drive_enabled(enabled);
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
            Ok(_) => dynamic_snapshot_json(&self.inner.snapshot()),
            Err(err) => refusal_json(
                "system-step-refusal",
                &err.to_string(),
                "Inspect machine state or reduce step duration",
            ),
        }
    }

    /// Return the current telemetry and ledger JSON without advancing time.
    #[must_use]
    pub fn snapshot_json(&self) -> String {
        dynamic_snapshot_json(&self.inner.snapshot())
    }
}

impl Default for HoweDynamicMachine {
    fn default() -> Self {
        Self::new()
    }
}

/// Admit one source-order US 4,750 topology state.
///
/// `crank_angle_rad` is a finite prescribed coordinate and
/// `loop_slack_normalized` is a dimensionless display input in `[0, 1]`.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
#[must_use]
pub fn howe_topology_step(
    crank_angle_rad: f64,
    loop_slack_normalized: f64,
    claim_1_interlock_enabled: bool,
) -> String {
    let result = match step_howe_topology(HoweTopologyParams {
        crank_angle_rad,
        loop_slack_normalized,
        claim_1_interlock_enabled,
    }) {
        Ok(result) => result,
        Err(HoweTopologyError::InvalidInput) => {
            return refusal_json(
                "input-outside-domain",
                "main-shaft angle must be finite and normalized loop slack must be in [0, 1]",
                "Use a finite radian coordinate and clamp displayed loop slack to [0, 1]",
            );
        }
        Err(HoweTopologyError::Multibody(_)) => {
            return refusal_json(
                "multibody-refusal",
                "the generic revolute/prismatic joint owner refused the composition",
                "Inspect the fs-mbd Howe topology contract",
            );
        }
    };

    let mut output = String::with_capacity(1_500);
    let _ = write!(
        output,
        "{{\"ok\":{{\
         \"scalar_joint_coordinates\":{},\
         \"independent_drive_dofs\":{},\
         \"main_shaft_axis\":[{},{},{}],\
         \"needle_arm_axis\":[{},{},{}],\
         \"shuttle_axis\":[{},{},{}],\
         \"lifting_rod_axis\":[{},{},{}],\
         \"baster_feed_axis\":[{},{},{}],\
         \"crank_angle_rad\":{},\
         \"needle_penetration_normalized\":{},\
         \"needle_arm_angle_rad\":{},\
         \"needle_retracting\":{},\
         \"shuttle_travel_normalized\":{},\
         \"loop_open_fraction\":{},\
         \"loop_open\":{},\
         \"shuttle_passes_loop\":{},\
         \"shuttle_track_offset_normalized\":{},\
         \"picker_left_normalized\":{},\
         \"picker_right_normalized\":{},\
         \"lifting_rod_normalized\":{},\
         \"feed_advance_fraction\":{},\
         \"thread_clamp_engaged\":{},\
         \"claim_1_interlock_satisfied\":{},\
         \"cycle_phase\":\"{}\",\
         \"needle_eye_offset_in\":{},\
         \"baster_point_pitch_in\":{}\
         }}}}",
        result.scalar_joint_coordinates,
        result.independent_drive_dofs,
        result.main_shaft_axis[0],
        result.main_shaft_axis[1],
        result.main_shaft_axis[2],
        result.needle_arm_axis[0],
        result.needle_arm_axis[1],
        result.needle_arm_axis[2],
        result.shuttle_axis[0],
        result.shuttle_axis[1],
        result.shuttle_axis[2],
        result.lifting_rod_axis[0],
        result.lifting_rod_axis[1],
        result.lifting_rod_axis[2],
        result.baster_feed_axis[0],
        result.baster_feed_axis[1],
        result.baster_feed_axis[2],
        result.crank_angle_rad,
        result.needle_penetration_normalized,
        result.needle_arm_angle_rad,
        result.needle_retracting,
        result.shuttle_travel_normalized,
        result.loop_open_fraction,
        result.loop_open,
        result.shuttle_passes_loop,
        result.shuttle_track_offset_normalized,
        result.picker_left_normalized,
        result.picker_right_normalized,
        result.lifting_rod_normalized,
        result.feed_advance_fraction,
        result.thread_clamp_engaged,
        result.claim_1_interlock_satisfied,
        result.cycle_phase,
        result.needle_eye_offset_in,
        result.baster_point_pitch_in,
    );
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_generic_axes_and_source_order_pass_state() {
        let output = howe_topology_step(1.5 * core::f64::consts::PI, 0.65, true);
        assert!(output.contains("\"scalar_joint_coordinates\":7"));
        assert!(output.contains("\"independent_drive_dofs\":1"));
        assert!(output.contains("\"main_shaft_axis\":[0,0,1]"));
        assert!(output.contains("\"shuttle_axis\":[1,0,0]"));
        assert!(output.contains("\"shuttle_passes_loop\":true"));
        assert!(output.contains("\"cycle_phase\":\"shuttle-pass\""));
    }

    #[test]
    fn removed_claim_reports_guided_counterfactual_without_an_interlock() {
        let output = howe_topology_step(1.5 * core::f64::consts::PI, 0.65, false);
        assert!(output.contains("\"shuttle_passes_loop\":false"));
        assert!(output.contains("\"claim_1_interlock_satisfied\":false"));
        assert!(output.contains("\"shuttle_track_offset_normalized\":0.55"));
    }

    #[test]
    fn invalid_slack_refuses() {
        let refusal = howe_topology_step(0.0, 1.2, true);
        assert!(refusal.contains("\"code\":\"input-outside-domain\""));
        assert!(!refusal.contains("\"ok\""));
    }

    #[test]
    fn dynamic_howe_wasm_handle_sews_lockstitches_and_refuses_bad_steps() {
        let mut m = HoweDynamicMachine::new();
        assert!(m.step(-0.1).contains("\"code\":\"invalid-step\""));
        let out = m.step(1.5);
        assert!(out.contains("\"ok\":{"));
        assert!(out.contains("\"lockstitch_count\":"));

        let mut nc1 = HoweDynamicMachine::with_assembly(false, true);
        let out_nc1 = nc1.step(1.5);
        assert!(out_nc1.contains("\"lockstitch_count\":0"));
    }
}
