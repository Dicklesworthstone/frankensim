//! The real CLI selects the shared transient SGS owner and publishes its
//! modeled momentum/thermal fields. These are workflow, not turbulence-DNS tests.

use super::{DUCT, J, f, run, scratch, unsteady_material_atmosphere};

const EXAMPLE: &str = include_str!("../../../../examples/cooling-cht/sgs-heated-obstacle.json");
const VREMAN: &str = include_str!("../../../../examples/cooling-cht/vreman-graded-obstacle.json");

#[test]
fn evolving_gas_sgs_uses_actual_molecular_transport_and_original_calorics() {
    let base = unsteady_material_atmosphere("mixture 300 100000 mole 2 He 0.4 N2 0.6", -9.81);
    for (index, model, caloric) in [
        (0, "smagorinsky", false),
        (1, "wale", true),
        (2, "vreman", false),
    ] {
        let mut scene = base.replace(
            "\"solver\":{",
            &format!(
                r#""solver":{{"sgs":{{
          "model":"{model}","coefficient":0.17,"filter_width_factor":1,
          "maximum_eddy_to_molecular":50,"usage":"exploration"}},"turbulent_prandtl":0.7,"#
            ),
        );
        if caloric {
            scene = scene.replace("\"solver\":{", r#""solver":{"energy_convection":"enthalpy-minmod","momentum_convection":"minmod","#);
            scene = scene.replacen(
                '{',
                r#"{"fluid_enthalpy":{
              "minimum_temperature_k":300,"maximum_temperature_k":310,"maximum_flux_defect_w":1e-9,
              "transient_controls":{"maximum_passes_per_step":80,"maximum_energy_solves":400,
                "temperature_tolerance_k":1e-9,"maximum_storage_defect_w":1e-9,
                "maximum_energy_closure_j":1e-8,"temperature_relaxation":1}},"#,
                1,
            );
        }
        let (code, result, error) =
            run(&scratch(&format!("material-gas-sgs-{index}.json"), &scene));
        assert_eq!(code, 0, "{error}");
        assert_eq!(
            result.str_field("solver"),
            Some("fv-simplec-unsteady-material-sgs")
        );
        let closure = result.path(&["flow", "sgs"]).unwrap();
        assert_eq!(
            closure.str_field("viscosity_ratio_basis"),
            Some("applied-local-molecular-viscosity")
        );
        assert_eq!(
            closure.str_field("thermal_capacity_basis"),
            Some(if caloric {
                "endpoint-source-cp"
            } else {
                "reference-cp"
            })
        );
        assert_eq!(f(closure, &["thermal_prandtl"]), 0.7);
        let eddy = f(closure, &["final_max_eddy_viscosity_m2_s"]);
        assert!(eddy > 0.0);
        let rho = f(&result, &["material_inputs", "fluid", "density_kg_m3"]);
        let mu_min = f(
            &result,
            &[
                "material_feedback",
                "fluid_applied",
                "minimum_dynamic_viscosity_pa_s",
            ],
        );
        let mu_max = f(
            &result,
            &[
                "material_feedback",
                "fluid_applied",
                "maximum_dynamic_viscosity_pa_s",
            ],
        );
        assert!(
            mu_max > mu_min,
            "the actual solve must exercise evolving viscosity"
        );
        let ratio = f(&result, &["flow", "max_eddy_viscosity_ratio"]);
        assert!(ratio >= eddy / (mu_max / rho) * (1.0 - 1e-12));
        assert!(ratio <= eddy / (mu_min / rho) * (1.0 + 1e-12));
        if caloric {
            let h = result
                .path(&["material_feedback", "fluid_enthalpy"])
                .unwrap();
            assert_eq!(h.str_field("advection"), Some("source-enthalpy-minmod"));
            assert_eq!(result.path(&["convection", "energy"]).and_then(J::as_str), Some("enthalpy-minmod"));
            assert_eq!(result.path(&["convection", "momentum"]).and_then(J::as_str), Some("minmod"));
            assert!(f(h, &["maximum_sgs_heat_flux_defect_w"]) <= f(h, &["flux_tolerance_w"]));
        }
        assert!(f(&result, &["transient", "worst_step_closure_j"]) < 1e-7);
    }
}

#[test]
fn evolving_material_zero_sgs_preserves_native_history_and_local_cap_refuses() {
    let base = unsteady_material_atmosphere("300 100000 0", -9.81);
    let (code, laminar, error) = run(&scratch("material-sgs-zero-base.json", &base));
    assert_eq!(code, 0, "{error}");
    let disabled = base.replace(
        "\"solver\":{",
        r#""solver":{"sgs":{
      "model":"smagorinsky","coefficient":0,"filter_width_factor":1,
      "maximum_eddy_to_molecular":0,"usage":"exploration"},"#,
    );
    let (code, zero, error) = run(&scratch("material-sgs-zero.json", &disabled));
    assert_eq!(code, 0, "{error}");
    assert_eq!(zero.get("transient"), laminar.get("transient"));
    assert_eq!(
        zero.get("material_feedback"),
        laminar.get("material_feedback")
    );
    for key in [
        "final_kinetic_energy_j",
        "final_mass_residual",
        "final_momentum_residual",
    ] {
        assert_eq!(zero.path(&["flow", key]), laminar.path(&["flow", key]));
    }
    assert_eq!(f(&zero, &["flow", "max_eddy_viscosity_ratio"]), 0.0);
    let capped = disabled.replace("\"coefficient\":0,", "\"coefficient\":0.17,");
    let (code, refused, error) = run(&scratch("material-sgs-local-cap.json", &capped));
    assert_ne!(code, 0);
    assert!(error.contains("eddy/molecular ratio"), "{error}");
    assert!(refused.get("material_feedback").is_none());
    assert!(refused.get("flow").is_none());
}

fn short_scene(name: &str, model: &str, coefficient: f64) -> String {
    EXAMPLE
        .replace("\"steps\": 40", "\"steps\": 2")
        .replace("\"model\": \"wale\"", &format!("\"model\": \"{model}\""))
        .replace(
            "\"coefficient\": 0.5",
            &format!("\"coefficient\": {coefficient}"),
        )
        .replace("sgs-fields.vtr", &format!("{name}.vtr"))
}

#[test]
fn declared_models_run_coupled_cooling_and_export_the_final_closure() {
    for (model, coefficient) in [("wale", 0.5), ("smagorinsky", 0.17), ("vreman", 0.07)] {
        let name = format!("sgs-{model}");
        let scene = short_scene(&name, model, coefficient);
        let (code, result, error) = run(&scratch(&format!("{name}.json"), &scene));
        assert_eq!(code, 0, "{error}");
        assert_eq!(result.str_field("solver"), Some("fv-simplec-unsteady-sgs"));
        assert_eq!(
            result.path(&["flow", "turbulence"]).and_then(J::as_str),
            Some(model)
        );
        let sgs = result.path(&["flow", "sgs"]).unwrap();
        assert_eq!(sgs.str_field("model"), Some(model));
        assert_eq!(sgs.str_field("usage"), Some("exploration"));
        assert_eq!(f(sgs, &["coefficient"]), coefficient);
        assert_eq!(f(sgs, &["maximum_eddy_to_molecular"]), 50.0);
        assert!((f(sgs, &["min_filter_width_m"]) - 0.002).abs() < 1e-15);
        assert!((f(sgs, &["max_filter_width_m"]) - 0.002).abs() < 1e-15);
        let maximum = f(&result, &["flow", "max_eddy_viscosity_ratio"]);
        let mean = f(sgs, &["final_volume_mean_eddy_viscosity_ratio"]);
        assert!(maximum > 0.0 && maximum <= 50.0, "{maximum}");
        assert!(mean > 0.0 && mean <= maximum, "mean={mean}, max={maximum}");
        let fluid = result.path(&["material_inputs", "fluid"]).unwrap();
        let expected_k = f(fluid, &["density_kg_m3"])
            * f(fluid, &["specific_heat_j_kg_k"])
            * f(sgs, &["final_max_eddy_viscosity_m2_s"])
            / f(sgs, &["thermal_prandtl"]);
        assert!(
            (f(sgs, &["final_max_turbulent_conductivity_w_m_k"]) / expected_k - 1.0).abs() < 1e-12
        );
        assert!(f(&result, &["transient", "worst_step_closure_j"]) < 1e-8);
        assert!(f(&result, &["max_solid_temperature_k"]) > 300.0);
        assert_eq!(result.get("probes").and_then(J::as_array).unwrap().len(), 2);
        let fields = std::fs::read_to_string(result.str_field("vtk").unwrap()).unwrap();
        for name in [
            "temperature_k",
            "velocity_m_s",
            "eddy_viscosity_m2_s",
            "turbulent_conductivity_w_m_k",
        ] {
            assert!(
                fields.contains(&format!("Name=\"{name}\"")),
                "missing {name}"
            );
        }
    }
}

#[test]
fn authored_heat_prandtl_reaches_the_solver_reports_and_heat_balance() {
    let scene = short_scene("sgs-prandtl-base", "smagorinsky", 0.17);
    let (code, base, error) = run(&scratch("sgs-prandtl-base.json", &scene));
    assert_eq!(code, 0, "{error}");
    let changed = scene
        .replace("\"turbulent_prandtl\": 0.9", "\"turbulent_prandtl\": 0.45")
        .replace("sgs-prandtl-base.vtr", "sgs-prandtl-changed.vtr");
    let (code, changed, error) = run(&scratch("sgs-prandtl-changed.json", &changed));
    assert_eq!(code, 0, "{error}");
    let base_sgs = base.path(&["flow", "sgs"]).unwrap();
    let changed_sgs = changed.path(&["flow", "sgs"]).unwrap();
    assert_eq!(f(changed_sgs, &["thermal_prandtl"]), 0.45);
    assert_eq!(
        f(base_sgs, &["final_max_eddy_viscosity_m2_s"]),
        f(changed_sgs, &["final_max_eddy_viscosity_m2_s"])
    );
    assert_eq!(
        f(changed_sgs, &["final_max_turbulent_conductivity_w_m_k"]),
        2.0 * f(base_sgs, &["final_max_turbulent_conductivity_w_m_k"])
    );
    assert_ne!(
        base.get("probes"),
        changed.get("probes"),
        "authored heat transport must reach the actual temperature field"
    );
    assert!(f(&changed, &["transient", "worst_step_closure_j"]) < 1e-8);
}

#[test]
fn invalid_or_unowned_turbulent_heat_controls_refuse() {
    let base = short_scene("sgs-prandtl-refusal", "wale", 0.5);
    for (i, value) in ["0.0", "-0.2", "null", "\"0.7\""].into_iter().enumerate() {
        let scene = base.replace(
            "\"turbulent_prandtl\": 0.9",
            &format!("\"turbulent_prandtl\": {value}"),
        );
        let (code, _, error) = run(&scratch(&format!("sgs-prandtl-refusal-{i}.json"), &scene));
        assert_ne!(code, 0);
        assert!(error.contains("turbulent_prandtl"), "{error}");
    }
    let unowned = DUCT.replace("\"solver\": {", "\"solver\": {\"turbulent_prandtl\": 0.7,");
    let (code, _, error) = run(&scratch("laminar-prandtl-refusal.json", &unowned));
    assert_ne!(code, 0);
    assert!(error.contains("requires solver.turbulence"), "{error}");
}

#[test]
fn vreman_graded_scene_reports_actual_directional_filter_widths() {
    let scene = VREMAN.replace("\"steps\": 40", "\"steps\": 2");
    let (code, result, error) = run(&scratch("vreman-graded.json", &scene));
    assert_eq!(code, 0, "{error}");
    let sgs = result.path(&["flow", "sgs"]).unwrap();
    assert_eq!(sgs.str_field("model"), Some("vreman"));
    assert_eq!(sgs.str_field("filter_width_definition"), Some("directional-cell-widths"));
    assert_eq!(f(sgs, &["coefficient"]), 0.07);
    for (key, expected) in [
        ("min_filter_width_by_axis_m", [0.002, 0.001, 0.002]),
        ("max_filter_width_by_axis_m", [0.004, 0.003, 0.002]),
    ] {
        let axes = sgs.get(key).and_then(J::as_array).unwrap();
        assert_eq!(axes.len(), 3);
        for (value, width) in axes.iter().zip(expected) {
            let actual = value.as_f64().unwrap();
            assert!((actual - width).abs() < 1e-14, "{key}: {actual} != {width}");
        }
    }
    assert!((f(sgs, &["min_filter_width_m"]) - 0.001).abs() < 1e-14);
    assert!((f(sgs, &["max_filter_width_m"]) - 0.004).abs() < 1e-14);
    assert!(f(sgs, &["final_max_eddy_viscosity_m2_s"]) > 0.0);
    assert!(f(&result, &["transient", "worst_step_closure_j"]) < 1e-8);
}

/// The text of `"name": {...}` in a scene.
fn clause<'a>(scene: &'a str, name: &str) -> &'a str {
    let start = scene.find(&format!("\"{name}\": {{")).unwrap();
    let mut depth = 0;
    let length = scene[start..]
        .find(|c: char| {
            depth += i32::from(c == '{') - i32::from(c == '}');
            c == '}' && depth == 0
        })
        .unwrap();
    &scene[start..=start + length]
}

#[test]
fn sgs_controls_refuse_incomplete_or_inconsistent_solver_ownership() {
    let base = short_scene("sgs-refusal", "wale", 0.5);
    for (i, (from, to, reason)) in [
        (
            &*format!("{},", clause(&base, "transient")),
            "",
            "solver.sgs requires transient.flow",
        ),
        (
            "\"flow\": \"unsteady\"",
            "\"flow\": \"frozen\"",
            "transient.scheme requires transient.flow",
        ),
        (
            "\"energy\": \"march\"",
            "\"energy\": \"steady-on-mean-flow\"",
            "velocity-temperature correlation",
        ),
        (
            "\"solver\": {",
            "\"solver\": {\"turbulence\": \"lvel\",",
            "cannot be combined",
        ),
        (
            "\"usage\": \"exploration\"",
            "\"usage\": \"acceptance-render\"",
            "AcceptanceRenderForbidden",
        ),
        (
            "\"model\": \"wale\"",
            "\"model\": \"unimplemented\"",
            "solver.sgs.model",
        ),
        (
            "\"coefficient\": 0.5",
            "\"coefficient\": -0.5",
            "InvalidCoefficient",
        ),
        (
            "\"filter_width_factor\": 1.0",
            "\"filter_width_factor\": 0.0",
            "InvalidFilterWidth",
        ),
        (
            "\"maximum_eddy_to_molecular\": 50.0",
            "\"maximum_eddy_to_molecular\": -1.0",
            "InvalidViscosityRatio",
        ),
        (
            "\"usage\": \"exploration\"",
            "\"use\": \"exploration\"",
            "unsupported solver.sgs field",
        ),
        (
            clause(&base, "sgs"),
            "\"sgs\": null",
            "solver.sgs must be an object",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let input = base.replace(from, to);
        assert_ne!(input, base, "fixture mutation {i}");
        let (code, result, error) = run(&scratch(&format!("sgs-refusal-{i}.json"), &input));
        assert_ne!(code, 0, "unexpected acceptance of {input}");
        assert_eq!(result.str_field("code"), Some("cooling-cht-input"));
        assert!(error.contains(reason), "{error}");
    }
    // A valid cap of zero is accepted as a control, then the actual nonzero
    // closure refuses at the cell where it exceeds that cap; it is not clipped.
    let capped = base.replace(
        "\"maximum_eddy_to_molecular\": 50.0",
        "\"maximum_eddy_to_molecular\": 0.0",
    );
    let (code, _, error) = run(&scratch("sgs-cap.json", &capped));
    assert_ne!(code, 0);
    assert!(error.contains("eddy/molecular ratio"), "{error}");
}

#[test]
fn explicit_zero_coefficient_keeps_the_existing_cli_trajectory() {
    let base = DUCT.replace(
        "\"conductivity_w_m_k\": 167.0}",
        "\"conductivity_w_m_k\": 167.0, \"volumetric_heat_capacity_j_m3_k\": 2.4e6}",
    ).replace(
        "\"solver\": {\"tolerance\": 1e-8}",
        "\"solver\": {\"tolerance\": 1e-8}, \"transient\": {\"flow\": \"unsteady\", \"time_step_s\": 0.01, \"steps\": 2}",
    );
    let disabled = base.replace(
        "\"solver\": {\"tolerance\": 1e-8}",
        "\"solver\": {\"tolerance\": 1e-8, \"sgs\": {\"model\": \"smagorinsky\", \"coefficient\": 0.0, \"filter_width_factor\": 1.0, \"maximum_eddy_to_molecular\": 0.0, \"usage\": \"exploration\"}}",
    );
    assert_ne!(base, disabled);
    let (code, laminar, error) = run(&scratch("sgs-zero-base.json", &base));
    assert_eq!(code, 0, "{error}");
    for model in ["smagorinsky", "vreman"] {
        let scene = disabled.replace("\"model\": \"smagorinsky\"", &format!("\"model\": \"{model}\""));
        let (code, zero, error) = run(&scratch(&format!("sgs-zero-{model}.json"), &scene));
        assert_eq!(code, 0, "{error}");
        assert_eq!(laminar.get("transient"), zero.get("transient"));
        assert_eq!(laminar.get("sources"), zero.get("sources"));
        for key in [
            "final_kinetic_energy_j",
            "final_mass_residual",
            "final_momentum_residual",
            "inflow_m3_s",
        ] {
            assert_eq!(laminar.path(&["flow", key]), zero.path(&["flow", key]));
        }
        assert_eq!(f(&zero, &["flow", "max_eddy_viscosity_ratio"]), 0.0);
    }
}
