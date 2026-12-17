//! Analytic parabolic suspension-cable, beam-deck deflection, and Selberg
//! flutter screening model.
//!
//! Consolidated from the legacy single-demo `fs-demo-physics-wasm` crate into
//! FrankenSim's generic `fs-solid` structural mechanics crate. Closed-form
//! screening model only; not a certified aeroelastic or FEA structural design.

use core::fmt::Write as _;

/// Kernel identifier for deterministic provenance envelopes.
pub const KERNEL_VERSION: &str = "fs-solid::suspension_span 0.1.0";

/// Honest model classification per `AGENTS.md` Operating Rule 2.
pub const MODEL_CLASSIFICATION: &str = "closed-form illustration";

/// Typed refusal returned on invalid suspension-span inputs or non-finite outputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuspensionSpanRefusal {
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

impl SuspensionSpanRefusal {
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

/// Material table indexed by `material_id` `0..=3`:
/// `0` A36 steel, `1` A992 steel, `2` Ti-6Al-4V, `3` CFRP.
const MATERIALS: [(f64, f64, f64, f64); 4] = [
    (7850.0, 250.0, 200.0, 1.0),
    (7850.0, 345.0, 210.0, 1.3),
    (4430.0, 880.0, 114.0, 6.5),
    (1600.0, 1200.0, 230.0, 8.0),
];

/// Truss topology table indexed by `topology_id` `0..=4`:
/// `0` Warren, `1` Pratt, `2` Howe, `3` K-Truss, `4` Bowstring Arch.
const TOPOLOGIES: [(f64, f64, f64); 5] = [
    (1.0, 1.0, 1.0),
    (1.08, 1.05, 1.05),
    (1.02, 1.04, 1.08),
    (1.18, 1.14, 1.25),
    (1.28, 1.20, 0.85),
];

/// Input design vector for the analytic suspension-span model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SuspensionSpanInput {
    /// Main clear span `[m]` (`> 0`).
    pub span_m: f64,
    /// Parabolic main-cable sag `[m]`.
    pub sag_m: f64,
    /// Dimensionless deck stiffening index.
    pub deck_stiffness: f64,
    /// Truss topology identifier (`0..=4`).
    pub topology_id: u32,
    /// Structural material identifier (`0..=3`).
    pub material_id: u32,
    /// Number of vertical suspender pairs.
    pub suspender_count: f64,
    /// Tower height-to-span aspect ratio.
    pub tower_aspect: f64,
    /// Structural damping ratio factor.
    pub damping: f64,
    /// Point-load offset from midspan `[m]`.
    pub point_load_offset_m: f64,
}

/// Output structural & aeroelastic screening metrics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SuspensionSpanOutput {
    /// Total estimated structural mass `[metric tons]`.
    pub total_mass_tons: f64,
    /// Peak combined von Mises stress `[MPa]`.
    pub max_von_mises_stress_mpa: f64,
    /// Peak vertical deck deflection `[mm]`.
    pub max_deflection_mm: f64,
    /// Peak cable tension `[kN]`.
    pub cable_tension_kn: f64,
    /// Simplified Selberg critical flutter speed `[km/h]`.
    pub flutter_critical_speed_kmh: f64,
    /// Material yield limit `[MPa]`.
    pub yield_limit_mpa: f64,
    /// Whether stress and deflection stay within screening bounds.
    pub is_compliant: bool,
    /// Quantized composite objective score.
    pub cost_score: f64,
}

/// Evaluate the analytic parabolic suspension-cable and stiffened-deck model.
///
/// # Errors
/// Returns [`SuspensionSpanRefusal`] on non-finite inputs, non-positive span,
/// unknown material/topology id, or non-finite derived outputs.
pub fn evaluate_suspension_span(
    input: SuspensionSpanInput,
) -> Result<SuspensionSpanOutput, SuspensionSpanRefusal> {
    for (name, v) in [
        ("span_m", input.span_m),
        ("sag_m", input.sag_m),
        ("deck_stiffness", input.deck_stiffness),
        ("suspender_count", input.suspender_count),
        ("tower_aspect", input.tower_aspect),
        ("damping", input.damping),
        ("point_load_offset_m", input.point_load_offset_m),
    ] {
        if !v.is_finite() {
            return Err(SuspensionSpanRefusal {
                code: "input-non-finite",
                message: format!("{name} must be finite, got {v}"),
                ranked_repairs: vec!["pass a finite number"],
            });
        }
    }
    if input.span_m <= 0.0 {
        return Err(SuspensionSpanRefusal {
            code: "span-non-positive",
            message: format!("span_m must be > 0, got {}", input.span_m),
            ranked_repairs: vec!["use a positive span (typical 80..400 m)"],
        });
    }
    let Some(&(density, yield_mpa, e_gpa, cost_factor)) = MATERIALS.get(input.material_id as usize)
    else {
        return Err(SuspensionSpanRefusal {
            code: "material-id-out-of-range",
            message: format!(
                "material id {} has no registered material",
                input.material_id
            ),
            ranked_repairs: vec!["use ids 0..=3"],
        });
    };
    let Some(&(stiffness_factor, mass_factor, aero_drag)) =
        TOPOLOGIES.get(input.topology_id as usize)
    else {
        return Err(SuspensionSpanRefusal {
            code: "topology-id-out-of-range",
            message: format!(
                "topology id {} has no registered truss topology",
                input.topology_id
            ),
            ranked_repairs: vec!["use ids 0..=4"],
        });
    };

    let dead_load_per_meter =
        density * (0.08 + input.deck_stiffness * 0.15) * 9.81 * mass_factor / 1000.0;
    let live_load_kn = 400.0_f64;
    let total_linear_load = dead_load_per_meter + live_load_kn / input.span_m;

    let span_sq = input.span_m * input.span_m;
    let sag_span_ratio = input.sag_m / input.span_m;
    let horizontal_cable_tension_kn = total_linear_load * span_sq / (8.0 * input.sag_m.max(2.0));
    let max_cable_tension_kn =
        horizontal_cable_tension_kn * (1.0 + 16.0 * sag_span_ratio * sag_span_ratio).sqrt();

    let tower_height = input.span_m * input.tower_aspect;
    let ds = input.deck_stiffness;
    let effective_ei = e_gpa * 1e9 * (1.5 + ds * ds * ds * 12.0 * stiffness_factor);
    let max_deflection_mm = (5.0 * total_linear_load * 1000.0 * span_sq * span_sq)
        / (384.0 * effective_ei)
        * (1.0 / (1.0 + 8.0 * input.sag_m / input.span_m))
        * 1000.0;

    let cable_area_m2 = (input.suspender_count * 0.0012).max(0.005);
    let cable_stress_mpa = max_cable_tension_kn * 1000.0 / cable_area_m2 / 1e6;

    let load_pos_from_support =
        (input.span_m / 2.0 + input.point_load_offset_m).clamp(0.0, input.span_m);
    let deck_bending_moment =
        live_load_kn * load_pos_from_support * (input.span_m - load_pos_from_support)
            / input.span_m;
    let section_modulus = 0.08 + ds * 0.25;
    let deck_bending_stress_mpa = deck_bending_moment * 1000.0 / section_modulus / 1e6;

    let mass_per_length_kg = density * (0.08 + ds * 0.15) * mass_factor;
    let torsional_freq = (1.0 / (2.0 * core::f64::consts::PI))
        * ((effective_ei * 0.8) / (mass_per_length_kg * span_sq * span_sq)).sqrt();
    let half_deck_width_m = 10.0_f64;
    let omega_torsional = 2.0 * core::f64::consts::PI * torsional_freq;
    let mass_ratio = mass_per_length_kg
        / (1.225 * core::f64::consts::PI * half_deck_width_m * half_deck_width_m * aero_drag);
    let flutter_critical_speed_kmh = 3.7
        * omega_torsional
        * half_deck_width_m
        * mass_ratio.max(0.0).sqrt()
        * (1.0 + input.damping * 4.0)
        * 3.6;

    let direct_stress = deck_bending_stress_mpa + cable_stress_mpa * 0.35;
    let shear_stress = 15.0 * aero_drag;
    let max_von_mises_stress_mpa =
        (direct_stress * direct_stress + 3.0 * shear_stress * shear_stress)
            .sqrt()
            .round();

    let cable_mass_tons = cable_area_m2
        * input.span_m
        * (1.0 + (8.0 / 3.0) * sag_span_ratio * sag_span_ratio)
        * density
        * 2.0
        / 1000.0;
    let deck_mass_tons = input.span_m * (0.08 + ds * 0.15) * density * mass_factor / 1000.0;
    let suspender_mass_tons =
        input.suspender_count * (input.sag_m * 0.6) * 0.002 * density * 2.0 / 1000.0;
    let tower_mass_tons = tower_height * 0.8 * density * 4.0 / 1000.0;
    let total_mass_tons =
        ((cable_mass_tons + deck_mass_tons + suspender_mass_tons + tower_mass_tons) * 10.0).round()
            / 10.0;

    let is_compliant =
        max_von_mises_stress_mpa <= yield_mpa && max_deflection_mm <= input.span_m * 2.5;

    let stress_violation = (max_von_mises_stress_mpa - yield_mpa).max(0.0);
    let deflection_violation = (max_deflection_mm - input.span_m * 2.5).max(0.0);
    let cost_score = ((total_mass_tons * cost_factor
        + stress_violation * stress_violation * 8.0
        + deflection_violation * deflection_violation * 4.0)
        * 1e6)
        .round()
        / 1e6;

    let out = SuspensionSpanOutput {
        total_mass_tons,
        max_von_mises_stress_mpa,
        max_deflection_mm: (max_deflection_mm * 10.0).round() / 10.0,
        cable_tension_kn: max_cable_tension_kn.round(),
        flutter_critical_speed_kmh: flutter_critical_speed_kmh.round(),
        yield_limit_mpa: yield_mpa,
        is_compliant,
        cost_score,
    };

    for v in [
        out.total_mass_tons,
        out.max_von_mises_stress_mpa,
        out.max_deflection_mm,
        out.cable_tension_kn,
        out.flutter_critical_speed_kmh,
        out.cost_score,
    ] {
        if !v.is_finite() {
            return Err(SuspensionSpanRefusal {
                code: "non-finite-result",
                message: "suspension span evaluation produced a non-finite value".to_string(),
                ranked_repairs: vec!["check the input ranges"],
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_input() -> SuspensionSpanInput {
        SuspensionSpanInput {
            span_m: 180.0,
            sag_m: 22.0,
            deck_stiffness: 0.45,
            topology_id: 0,
            material_id: 0,
            suspender_count: 20.0,
            tower_aspect: 0.35,
            damping: 0.15,
            point_load_offset_m: 0.0,
        }
    }

    #[test]
    fn defaults_and_structural_sensitivities_hold() {
        let b = evaluate_suspension_span(base_input()).expect("span");
        assert!(b.max_deflection_mm > 10.0 && b.max_deflection_mm < 1000.0);
        assert!(b.total_mass_tons > 100.0 && b.total_mass_tons < 20000.0);
        assert!(b.flutter_critical_speed_kmh > 30.0 && b.flutter_critical_speed_kmh < 2000.0);
        assert!(b.is_compliant);

        let soft = evaluate_suspension_span(SuspensionSpanInput {
            deck_stiffness: 0.2,
            ..base_input()
        })
        .unwrap();
        let stiff = evaluate_suspension_span(SuspensionSpanInput {
            deck_stiffness: 0.9,
            ..base_input()
        })
        .unwrap();
        assert!(stiff.max_deflection_mm < soft.max_deflection_mm);

        let few = evaluate_suspension_span(SuspensionSpanInput {
            suspender_count: 8.0,
            ..base_input()
        })
        .unwrap();
        let many = evaluate_suspension_span(SuspensionSpanInput {
            suspender_count: 40.0,
            ..base_input()
        })
        .unwrap();
        assert!(few.max_von_mises_stress_mpa > many.max_von_mises_stress_mpa);

        let support = evaluate_suspension_span(SuspensionSpanInput {
            point_load_offset_m: 90.0,
            ..base_input()
        })
        .unwrap();
        assert!(support.max_von_mises_stress_mpa <= b.max_von_mises_stress_mpa);
    }

    #[test]
    fn refuses_bad_ids_and_non_positive_span() {
        assert_eq!(
            evaluate_suspension_span(SuspensionSpanInput {
                topology_id: 7,
                ..base_input()
            })
            .unwrap_err()
            .code,
            "topology-id-out-of-range"
        );
        assert_eq!(
            evaluate_suspension_span(SuspensionSpanInput {
                material_id: 9,
                ..base_input()
            })
            .unwrap_err()
            .code,
            "material-id-out-of-range"
        );
        assert_eq!(
            evaluate_suspension_span(SuspensionSpanInput {
                span_m: 0.0,
                ..base_input()
            })
            .unwrap_err()
            .code,
            "span-non-positive"
        );
    }
}
