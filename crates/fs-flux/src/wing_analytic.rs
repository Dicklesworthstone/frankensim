//! Analytic transonic lifting-line wing aerodynamics and root-bending-moment
//! screening evaluator.
//!
//! Combines 3D lifting-line lift slope with sweep/compressibility corrections,
//! Oswald induced drag, form-factor profile drag, Korn drag-divergence Mach
//! with Lock fourth-power wave drag, half-wing root bending moment at the
//! elliptical lift centroid, and spar/skin/rib mass rollup.
//!
//! Consolidated from the legacy single-demo `fs-demo-physics-wasm` crate into
//! FrankenSim's generic `fs-flux` aerodynamics layer. Teaching/screening model
//! only; not a certified aeroelastic or CFD analysis.

use core::fmt::Write as _;

/// Kernel identifier for deterministic provenance envelopes.
pub const KERNEL_VERSION: &str = "fs-flux::wing_analytic 0.1.0";

/// Honest model classification per `AGENTS.md` Operating Rule 2.
pub const MODEL_CLASSIFICATION: &str = "closed-form illustration";

/// Typed refusal returned on invalid analytic wing inputs or non-finite results.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WingAnalyticRefusal {
    /// Stable machine-readable refusal code.
    pub code: &'static str,
    /// Human-readable diagnostic message.
    pub message: String,
    /// Ordered remediation hints.
    pub ranked_repairs: Vec<&'static str>,
}

fn escape_json_string(s: &str) -> String {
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

impl WingAnalyticRefusal {
    /// Render the refusal as a canonical JSON envelope.
    #[must_use]
    pub fn to_json(&self) -> String {
        let repairs: Vec<String> = self
            .ranked_repairs
            .iter()
            .map(|r| format!("\"{}\"", escape_json_string(r)))
            .collect();
        format!(
            "{{\"refusal\":{{\"code\":\"{}\",\"message\":\"{}\",\"ranked_repairs\":[{}]}}}}",
            self.code,
            escape_json_string(&self.message),
            repairs.join(",")
        )
    }
}

/// Airfoil family coefficient table indexed by `family_id` `0..=4`:
/// `0` NACA 4-digit, `1` NACA 5-digit high-lift, `2` supercritical SC(2),
/// `3` reflexed flying wing, `4` laminar-flow low-Re.
const FAMILY_COEFFS: [(f64, f64, f64, f64); 5] = [
    (1.0, 1.0, 0.0, 1.0),
    (1.22, 1.12, -0.03, 1.05),
    (1.15, 0.94, 0.08, 1.12),
    (0.88, 0.92, 0.02, 0.95),
    (1.05, 0.78, 0.04, 1.08),
];

/// Input design vector for the analytic transonic wing screening model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WingAnalyticInput {
    /// Wing aspect ratio `b² / S` (`> 0`).
    pub aspect_ratio: f64,
    /// Quarter-chord sweep angle `[deg]`.
    pub sweep_deg: f64,
    /// Thickness-to-chord ratio `t / c`.
    pub thickness_ratio: f64,
    /// Maximum camber fraction.
    pub max_camber: f64,
    /// Chordwise position of maximum camber.
    pub camber_position: f64,
    /// Tip-to-root chord taper ratio.
    pub taper_ratio: f64,
    /// Registered airfoil family identifier (`0..=4`).
    pub family_id: u32,
    /// Internal structural rib count.
    pub rib_count: f64,
    /// Cruise Mach number.
    pub cruise_mach: f64,
}

/// Output metrics from the analytic transonic wing screening model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WingAnalyticOutput {
    /// Lift coefficient `C_L`.
    pub lift_coeff_cl: f64,
    /// Total drag coefficient `C_D`.
    pub drag_coeff_cd: f64,
    /// Induced drag coefficient `C_Di`.
    pub induced_drag_cdi: f64,
    /// Profile drag coefficient `C_D0`.
    pub profile_drag_cd0: f64,
    /// Transonic Lock wave drag coefficient `C_Dw`.
    pub wave_drag_cdw: f64,
    /// Lift-to-drag ratio `L / D`.
    pub lift_to_drag_ratio: f64,
    /// Half-wing root bending moment `[kN·m]`.
    pub root_bending_moment_knm: f64,
    /// Estimated structural wing mass `[kg]`.
    pub wing_mass_kg: f64,
    /// Korn critical Mach number `M_crit`.
    pub critical_mach: f64,
    /// Quantized composite objective score.
    pub cost_score: f64,
}

/// Evaluate the analytic transonic lifting-line wing screening model.
///
/// # Errors
/// Returns [`WingAnalyticRefusal`] on non-finite inputs, non-positive aspect ratio,
/// unknown airfoil family id, or non-finite derived outputs.
pub fn evaluate_wing_analytic(
    input: WingAnalyticInput,
) -> Result<WingAnalyticOutput, WingAnalyticRefusal> {
    for (name, v) in [
        ("aspect_ratio", input.aspect_ratio),
        ("sweep_deg", input.sweep_deg),
        ("thickness_ratio", input.thickness_ratio),
        ("max_camber", input.max_camber),
        ("camber_position", input.camber_position),
        ("taper_ratio", input.taper_ratio),
        ("rib_count", input.rib_count),
        ("cruise_mach", input.cruise_mach),
    ] {
        if !v.is_finite() {
            return Err(WingAnalyticRefusal {
                code: "input-non-finite",
                message: format!("{name} must be finite, got {v}"),
                ranked_repairs: vec!["pass a finite number"],
            });
        }
    }
    if input.aspect_ratio <= 0.0 {
        return Err(WingAnalyticRefusal {
            code: "aspect-ratio-non-positive",
            message: format!("aspect_ratio must be > 0, got {}", input.aspect_ratio),
            ranked_repairs: vec!["use a positive aspect ratio (typical 6..16)"],
        });
    }
    let Some(&(cl_bonus, cd0_bonus, mcrit_bonus, structural_factor)) =
        FAMILY_COEFFS.get(input.family_id as usize)
    else {
        return Err(WingAnalyticRefusal {
            code: "family-id-out-of-range",
            message: format!(
                "family id {} has no registered airfoil family",
                input.family_id
            ),
            ranked_repairs: vec!["use ids 0..=4"],
        });
    };

    let sweep_rad = input.sweep_deg * core::f64::consts::PI / 180.0;
    let beta_mach = (1.0 - input.cruise_mach * input.cruise_mach)
        .max(0.05)
        .sqrt();
    let tan_sweep = sweep_rad.tan();
    let tan_beta_ratio = tan_sweep / beta_mach;
    let ar_beta_ratio = input.aspect_ratio * beta_mach / 0.95;
    let cl_alpha = (2.0 * core::f64::consts::PI * input.aspect_ratio)
        / (2.0
            + (4.0 + ar_beta_ratio * ar_beta_ratio * (1.0 + tan_beta_ratio * tan_beta_ratio))
                .sqrt());

    let angle_of_attack_rad = 3.5 * core::f64::consts::PI / 180.0;
    let camber_lift = input.max_camber * 7.5 * (1.0 + input.camber_position * 0.5);
    let lift_coeff_cl = (cl_alpha * angle_of_attack_rad + camber_lift) * cl_bonus;

    let optimal_taper = 0.45 * (-0.025 * input.sweep_deg).exp();
    let taper_delta = (input.taper_ratio - optimal_taper).abs();
    let oswald = (0.98 - 0.05 * (input.aspect_ratio / 10.0) - 0.15 * taper_delta).max(0.72);
    let induced_drag_cdi =
        lift_coeff_cl * lift_coeff_cl / (core::f64::consts::PI * oswald * input.aspect_ratio);

    let tc_sq = input.thickness_ratio * input.thickness_ratio;
    let form_factor = 1.0 + 2.0 * input.thickness_ratio + 60.0 * tc_sq * tc_sq;
    let cf_turbulent = 0.0032;
    let profile_drag_cd0 =
        (2.0 * cf_turbulent * form_factor + 0.002 * input.max_camber) * cd0_bonus;

    let cos_sweep = sweep_rad.cos();
    let korn_tech_factor = 0.87 + mcrit_bonus;
    let drag_divergence_mach = korn_tech_factor / cos_sweep
        - input.thickness_ratio / (cos_sweep * cos_sweep)
        - lift_coeff_cl / (10.0 * cos_sweep * cos_sweep * cos_sweep);
    let critical_mach = drag_divergence_mach - (0.1_f64 / 80.0).cbrt();

    let delta_mach = (input.cruise_mach - critical_mach).max(0.0);
    let dm2 = delta_mach * delta_mach;
    let wave_drag_cdw = if delta_mach > 0.0 {
        20.0 * dm2 * dm2
    } else {
        0.0
    };

    let drag_coeff_cd = profile_drag_cd0 + induced_drag_cdi + wave_drag_cdw;
    let lift_to_drag_ratio = lift_coeff_cl / drag_coeff_cd.max(1e-4);

    let wing_area_m2 = 28.0_f64;
    let half_span = (wing_area_m2 * input.aspect_ratio).sqrt() / 2.0;
    let root_chord =
        2.0 * wing_area_m2 / ((wing_area_m2 * input.aspect_ratio).sqrt() * (1.0 + input.taper_ratio));
    let velocity_ms = input.cruise_mach * 295.0;
    let dynamic_pressure = 0.5 * 0.38 * velocity_ms * velocity_ms;
    let total_lift_force_n = lift_coeff_cl * dynamic_pressure * wing_area_m2;
    let root_bending_moment_knm = (total_lift_force_n / 2.0) * (0.424 * half_span) / 1000.0;

    let root_thickness_m = root_chord * input.thickness_ratio;
    let spar_cap_area_m2 = root_bending_moment_knm * 1000.0 / (0.45 * 350e6 * root_thickness_m);
    let spar_mass_kg = spar_cap_area_m2 * half_span * 2.0 * 2700.0;
    let skin_mass_kg = wing_area_m2 * 0.003 * 2700.0 * (1.0 + 0.2 * input.sweep_deg / 30.0);
    let rib_mass_kg = input.rib_count * 2.8 * structural_factor;
    let wing_mass_kg = (spar_mass_kg + skin_mass_kg + rib_mass_kg).round();

    let cost_score = ((-lift_to_drag_ratio + (wing_mass_kg / 800.0) * 2.5) * 1e6).round() / 1e6;

    let out = WingAnalyticOutput {
        lift_coeff_cl: (lift_coeff_cl * 1000.0).round() / 1000.0,
        drag_coeff_cd: (drag_coeff_cd * 10000.0).round() / 10000.0,
        induced_drag_cdi: (induced_drag_cdi * 10000.0).round() / 10000.0,
        profile_drag_cd0: (profile_drag_cd0 * 10000.0).round() / 10000.0,
        wave_drag_cdw: (wave_drag_cdw * 10000.0).round() / 10000.0,
        lift_to_drag_ratio: (lift_to_drag_ratio * 100.0).round() / 100.0,
        root_bending_moment_knm: root_bending_moment_knm.round(),
        wing_mass_kg,
        critical_mach: (critical_mach * 100.0).round() / 100.0,
        cost_score,
    };

    for v in [
        out.lift_coeff_cl,
        out.drag_coeff_cd,
        out.lift_to_drag_ratio,
        out.root_bending_moment_knm,
        out.wing_mass_kg,
        out.critical_mach,
        out.cost_score,
    ] {
        if !v.is_finite() {
            return Err(WingAnalyticRefusal {
                code: "non-finite-result",
                message: "wing evaluation produced a non-finite value".to_string(),
                ranked_repairs: vec!["check the input ranges"],
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_input() -> WingAnalyticInput {
        WingAnalyticInput {
            aspect_ratio: 10.5,
            sweep_deg: 25.0,
            thickness_ratio: 0.12,
            max_camber: 0.035,
            camber_position: 0.4,
            taper_ratio: 0.55,
            family_id: 2,
            rib_count: 22.0,
            cruise_mach: 0.78,
        }
    }

    #[test]
    fn wing_defaults_and_sensitivities_are_physical() {
        let w = evaluate_wing_analytic(base_input()).expect("wing");
        assert!(w.lift_coeff_cl > 0.2 && w.lift_coeff_cl < 1.5);
        assert!(w.lift_to_drag_ratio > 5.0 && w.lift_to_drag_ratio < 40.0);
        assert!(w.wing_mass_kg > 100.0 && w.wing_mass_kg < 5000.0);
        assert!(w.critical_mach > 0.4 && w.critical_mach < 1.0);

        let unswept = evaluate_wing_analytic(WingAnalyticInput {
            sweep_deg: 0.0,
            family_id: 0,
            ..base_input()
        })
        .unwrap();
        let swept = evaluate_wing_analytic(WingAnalyticInput {
            sweep_deg: 35.0,
            family_id: 0,
            ..base_input()
        })
        .unwrap();
        assert!(swept.critical_mach > unswept.critical_mach);
        assert!(swept.wave_drag_cdw < unswept.wave_drag_cdw);

        let thick = evaluate_wing_analytic(WingAnalyticInput {
            thickness_ratio: 0.15,
            family_id: 0,
            ..base_input()
        })
        .unwrap();
        let thin = evaluate_wing_analytic(WingAnalyticInput {
            thickness_ratio: 0.09,
            family_id: 0,
            ..base_input()
        })
        .unwrap();
        assert!(thin.wave_drag_cdw < thick.wave_drag_cdw);
    }

    #[test]
    fn refuses_bad_family_and_non_positive_ar() {
        assert_eq!(
            evaluate_wing_analytic(WingAnalyticInput {
                family_id: 9,
                ..base_input()
            })
            .unwrap_err()
            .code,
            "family-id-out-of-range"
        );
        assert_eq!(
            evaluate_wing_analytic(WingAnalyticInput {
                aspect_ratio: 0.0,
                ..base_input()
            })
            .unwrap_err()
            .code,
            "aspect-ratio-non-positive"
        );
    }
}
