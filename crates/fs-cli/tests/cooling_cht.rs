//! `frankensim cooling-cht`: the voxel conjugate heat-transfer workflow
//! through the real binary — forced and natural convection on small scenes,
//! energy closure, and structured refusals.

#[allow(dead_code)]
#[path = "../src/json_read.rs"]
mod json;

use json::JsonValue as J;
use std::path::PathBuf;
use std::process::Command;

#[path = "cooling_cht/sgs.rs"]
mod sgs;
#[path = "cooling_cht/endpoint.rs"]
mod endpoint;

/// Registers the one raw observation a compiled pack must retain. For these
/// fixtures it is the authored synthetic law itself, not a measurement.
fn authored_observation(claims: &mut fs_matdb::ClaimSet, source: &str) {
    claims
        .register_observation(fs_matdb::ObservationDataset {
            specimen: "authored synthetic fixture".into(),
            method: "analytic law, authored for tests".into(),
            artifact: fs_blake3::hash_bytes(source.as_bytes()),
            caveats: "not measured; test data only".into(),
            provenance: fs_matdb::Provenance {
                source: source.into(),
                license: "CC0 synthetic data".into(),
                artifact: None,
            },
        })
        .unwrap();
}

fn scratch(name: &str, scene: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("fs-cooling-cht-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    std::fs::write(&path, scene).unwrap();
    path
}

fn run(path: &PathBuf) -> (i32, J, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(["--json", "cooling-cht"])
        .arg(path)
        .output()
        .unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    let document = if stdout.trim().is_empty() {
        J::parse(stderr.trim()).unwrap()
    } else {
        J::parse(stdout.trim()).unwrap()
    };
    (output.status.code().unwrap(), document, stderr)
}

fn f(document: &J, path: &[&str]) -> f64 {
    document.path(path).and_then(J::as_f64).unwrap()
}

const DUCT: &str = r#"{
 "schema": "frankensim.cooling-cht.v1",
 "size_m": [0.012, 0.004, 0.004], "voxel_m": 0.001,
 "materials": [{"name": "aluminium", "conductivity_w_m_k": 167.0}],
 "solids": [{"material": "aluminium", "min_m": [0.004, 0.0, 0.0], "max_m": [0.008, 0.002, 0.004]}],
 "sources": [{"name": "chip", "power_w": 0.1, "min_m": [0.004, 0.0, 0.0], "max_m": [0.008, 0.001, 0.004]}],
 "faces": {
  "x-": {"type": "inlet", "velocity_m_s": [0.1, 0.0, 0.0], "temperature_k": 300.0},
  "x+": {"type": "opening", "ambient_k": 300.0}
 },
 "solver": {"tolerance": 1e-8}
}"#;

#[test]
fn convection_exponential_resolves_the_graded_boundary_layer_in_both_directions() {
    // Constant U, rho=Cp=k=1: T=300+100*expm1(U*x)/expm1(U).
    // Prescribe both velocity faces so both thermal endpoints are Dirichlet.
    let centres = [0.015, 0.115, 0.23, 0.38, 0.75];
    let probes = centres.iter().enumerate().map(|(i, x)| {
        format!(r#"{{"name":"p{i}","at_m":[{x},0.1,0.15]}}"#)
    }).collect::<Vec<_>>().join(",");
    for speed in [-2.0_f64, 2.0] {
        let input = format!(r#"{{
          "schema":"frankensim.cooling-cht.v1",
          "grid":{{"x":[{{"to_m":0.03,"voxel_m":0.03}},
            {{"to_m":0.20,"voxel_m":0.17}},{{"to_m":0.26,"voxel_m":0.06}},
            {{"to_m":0.50,"voxel_m":0.24}},{{"to_m":1,"voxel_m":0.5}}],
            "y":[{{"to_m":0.2,"voxel_m":0.2}}],"z":[{{"to_m":0.3,"voxel_m":0.3}}]}},
          "fluid":{{"density_kg_m3":1,"specific_heat_j_kg_k":1,
            "conductivity_w_m_k":1,"kinematic_viscosity_m2_s":1}},
          "faces":{{
            "x-":{{"type":"inlet","velocity_m_s":[{speed},0,0],"temperature_k":300}},
            "x+":{{"type":"inlet","velocity_m_s":[{speed},0,0],"temperature_k":400}},
            "y-":{{"type":"symmetry"}},"y+":{{"type":"symmetry"}},
            "z-":{{"type":"symmetry"}},"z+":{{"type":"symmetry"}}}},
          "probes":[{probes}],
          "solver":{{"tolerance":1e-11,"energy_convection":"exponential",
            "momentum_convection":"minmod"}}
        }}"#);
        let (code, fitted, error) = run(&scratch(&format!("convection-exponential-{speed}.json"), &input));
        assert_eq!(code, 0, "{error}");
        assert_eq!(fitted.path(&["convection", "energy"]).and_then(J::as_str), Some("exponential"));
        assert_eq!(fitted.path(&["convection", "momentum"]).and_then(J::as_str), Some("minmod"));
        let max_error = |result: &J| {
            result.get("probes").unwrap().as_array().unwrap().iter().zip(centres)
                .map(|(probe, x)| {
                    let expected = 300.0 + 100.0 * (speed * x).exp_m1() / speed.exp_m1();
                    (f(probe, &["temperature_k"]) - expected).abs()
                }).fold(0.0_f64, f64::max)
        };
        assert!(max_error(&fitted) < 2e-6, "{speed}: {}", max_error(&fitted));
        assert!(f(&fitted, &["energy", "balance_relative_residual"]) < 1e-9);
        let donor_input = input.replace("\"energy_convection\":\"exponential\"", "\"energy_convection\":\"upwind\"");
        let (code, donor, error) = run(&scratch(&format!("convection-upwind-{speed}.json"), &donor_input));
        assert_eq!(code, 0, "{error}");
        assert!(max_error(&donor) > 0.1, "the real energy operator must change");
    }
}

#[test]
fn native_convection_admits_limited_heat_without_a_source_caloric_field() {
    let input = DUCT.replace(
        "\"solver\": {", r#""solver": {"energy_convection":"enthalpy-minmod","#,
    );
    let (code, result, error) = run(&scratch("convection-native-minmod.json", &input));
    assert_eq!(code, 0, "{error}");
    assert_eq!(
        result.path(&["convection", "energy"]).and_then(J::as_str),
        Some("enthalpy-minmod"),
    );
    assert!(f(&result, &["energy", "balance_relative_residual"]) < 1e-7);
    assert!(f(&result, &["max_solid_temperature_k"]) > 300.0);
}

#[test]
fn convection_admission_refuses_malformed_or_cross_owner_choices() {
    for (i, fields) in [
        r#""energy_convection":"minmod""#,
        r#""energy_convection":"automatic""#,
        r#""energy_convection":null"#,
        r#""energy_convection":42"#,
        r#""momentum_convection":"enthalpy-minmod""#,
        r#""momentum_convection":true"#,
    ].iter().enumerate() {
        let input = DUCT.replace("\"solver\": {", &format!("\"solver\": {{{fields},"));
        let (code, refused, error) = run(&scratch(&format!("convection-refusal-{i}.json"), &input));
        assert_ne!(code, 0, "{fields}");
        assert_eq!(refused.str_field("code"), Some("cooling-cht-input"), "{error}");
        assert!(refused.get("flow").is_none());
        assert!(refused.get("energy").is_none());
    }
    let (code, default, error) = run(&scratch("convection-default.json", DUCT));
    assert_eq!(code, 0, "{error}");
    let explicit = DUCT.replace("\"solver\": {", r#""solver": {"energy_convection":"power-law","momentum_convection":"power-law","#);
    let (code, selected, error) = run(&scratch("convection-explicit-default.json", &explicit));
    assert_eq!(code, 0, "{error}");
    for field in ["convection", "flow", "energy", "sources", "max_solid_temperature_k"] {
        assert_eq!(default.get(field), selected.get(field), "{field}");
    }
}

#[test]
fn pressure_opening_scene_drives_the_native_flow_and_thermal_reservoirs() {
    // Pressure alone drives this planar channel: H=1, L=2, depth=1/4,
    // mu=1/4. Missing y faces remain no-slip adiabatic walls.
    let scene = r#"{
      "schema":"frankensim.cooling-cht.v1", "size_m":[2,1,0.25], "voxel_m":0.25,
      "fluid":{"density_kg_m3":1,"specific_heat_j_kg_k":2,
        "conductivity_w_m_k":0.01,"kinematic_viscosity_m2_s":0.25},
      "faces":{
        "x-":{"type":"opening","ambient_k":320,"pressure_pa":0.5},
        "x+":{"type":"opening","ambient_k":280,"pressure_pa":0.0},
        "z-":{"type":"symmetry"},"z+":{"type":"symmetry"}
      },
      "probes":[{"name":"fluid","at_m":[1,0.5,0.125]}],
      "solver":{"tolerance":1e-9}
    }"#;
    let variants = [
        ("pressure-forward.json", scene.to_string(), 1.0, 320.0),
        (
            "pressure-reverse.json",
            scene.replace("\"pressure_pa\":0.5", "\"pressure_pa\":-0.5"),
            -1.0,
            280.0,
        ),
        (
            "pressure-negative-gauge.json",
            scene
                .replace("\"pressure_pa\":0.5", "\"pressure_pa\":-0.5")
                .replace("\"pressure_pa\":0.0", "\"pressure_pa\":-1.0"),
            1.0,
            320.0,
        ),
        (
            "pressure-default-outlet.json",
            scene.replace(",\"pressure_pa\":0.0", ""),
            1.0,
            320.0,
        ),
    ];
    for (name, input, direction, temperature) in variants {
        let (code, result, stderr) = run(&scratch(name, &input));
        assert_eq!(code, 0, "{name}: {stderr}");
        let q = f(&result, &["flow", "outflow_m3_s"]);
        let exact_discrete = 0.5 * 0.25 / (12.0 * 0.25 * 2.0) * (1.0 + 2.0 / 16.0);
        assert!((q / exact_discrete - 1.0).abs() < 1e-7, "{name}: Q={q}");
        assert!((f(&result, &["flow", "inflow_m3_s"]) - q).abs() < 1e-12);
        let probe = &result.get("probes").and_then(J::as_array).unwrap()[0];
        let velocity = probe.get("velocity_m_s").and_then(J::as_array).unwrap()[0]
            .as_f64()
            .unwrap();
        assert!(velocity * direction > 0.0);
        assert!((f(probe, &["temperature_k"]) - temperature).abs() < 1e-6);
        assert!(f(&result, &["energy", "balance_relative_residual"]) < 1e-8);
    }
}

#[test]
fn pressure_opening_scene_rejects_malformed_pressure_instead_of_using_zero() {
    for (index, pressure) in ["null", "\"high\"", "1e999"].iter().enumerate() {
        let scene = DUCT.replace(
            "\"ambient_k\": 300.0}",
            &format!("\"ambient_k\":300.0,\"pressure_pa\":{pressure}}}"),
        );
        let (code, diagnostic, _) =
            run(&scratch(&format!("pressure-refusal-{index}.json"), &scene));
        assert_ne!(code, 0, "{pressure} must not become a zero-pressure outlet");
        assert_eq!(diagnostic.str_field("code"), Some("cooling-cht-input"));
    }
}

#[test]
fn atmosphere_data_drives_the_shared_flow_and_thermal_coefficients() {
    let solve = |name: &str, gas: &str| {
        let scene = DUCT.replacen(
            "{",
            &format!("{{\"fluid\":{{\"mode\":\"frozen\",\"gas\":\"{gas}\"}},"),
            1,
        );
        let (code, result, stderr) = run(&scratch(name, &scene));
        assert_eq!(code, 0, "{stderr}");
        assert!(f(&result, &["energy", "relative_residual"]) < 1e-6);
        result
    };
    let air = solve("gas-air.json", "mixture 300 100000 mole 2 N2 0.8 O2 0.2");
    let thin = solve("gas-thin.json", "mixture 300 50000 mole 2 N2 0.8 O2 0.2");
    let helium = solve("gas-helium.json", "mixture 300 100000 mole 1 He 1");
    let property = |result: &J, key| f(result, &["material_inputs", "fluid", key]);
    assert!(
        (property(&thin, "density_kg_m3") / property(&air, "density_kg_m3") - 0.5).abs() < 1e-12
    );
    assert!(
        (property(&thin, "kinematic_viscosity_m2_s") / property(&air, "kinematic_viscosity_m2_s")
            - 2.0)
            .abs()
            < 1e-12
    );
    assert!(property(&helium, "conductivity_w_m_k") > 4.0 * property(&air, "conductivity_w_m_k"));
    assert!(f(&thin, &["max_solid_temperature_k"]) > f(&air, &["max_solid_temperature_k"]));
    assert!(f(&helium, &["max_solid_temperature_k"]) < f(&air, &["max_solid_temperature_k"]));
    assert_eq!(
        air.path(&["material_inputs", "fluid", "source"])
            .unwrap()
            .str_field("mode"),
        Some("frozen")
    );
}

fn thermal_pack(k: f64, cp: f64) -> Vec<u8> {
    thermal_pack_with_frequency(k, cp, false)
}

fn thermal_pack_with_frequency(k: f64, cp: f64, frequency: bool) -> Vec<u8> {
    use fs_blake3::hash_bytes;
    use fs_evidence::ValidityDomain;
    use fs_matdb::{
        ClaimSet, InterpolationPolicy, MaterialStateId, NormalizedMaterialCardPack, NormalizedPack,
        PropertyClaim, PropertyKey, PropertyValue, Provenance, UncertaintyModel,
    };
    use fs_material::state_point::{
        DENSITY_PROPERTY, SPECIFIC_HEAT_CAPACITY_DIMS, SPECIFIC_HEAT_CAPACITY_PROPERTY,
        THERMAL_CONDUCTIVITY_DIMS, THERMAL_CONDUCTIVITY_PROPERTY,
    };
    use fs_qty::semantic::{FrequencyConvention, QuantityKind, SemanticType, ValueForm};
    // Typed as the scene types its `f` coordinate, so the query reaches the
    // static-coefficient refusal instead of an axis-meaning mismatch.
    let cyclic_frequency = fs_qty::QuantitySpec::semantic(SemanticType::new(
        QuantityKind::Frequency(FrequencyConvention::Cyclic),
        ValueForm::Static,
    ));
    let mut claims = ClaimSet::new();
    for (name, dims, value) in [
        (DENSITY_PROPERTY, fs_qty::Density::DIMS, 2.0),
        (
            SPECIFIC_HEAT_CAPACITY_PROPERTY,
            SPECIFIC_HEAT_CAPACITY_DIMS,
            cp,
        ),
        (THERMAL_CONDUCTIVITY_PROPERTY, THERMAL_CONDUCTIVITY_DIMS, k),
    ] {
        let validity = ValidityDomain::unconstrained().with("T", 290.0, 350.0);
        let validity = if frequency {
            validity.with_quantity("f", cyclic_frequency, 1.0, 100.0)
        } else {
            validity
        };
        claims
            .insert_claim(PropertyClaim {
                key: PropertyKey::new(name, dims),
                value: PropertyValue::Scalar { value, dims },
                validity,
                uncertainty: UncertaintyModel::Unstated,
                interpolation: InterpolationPolicy::ConstantWithinValidity,
                observations: vec![],
                provenance: Provenance {
                    source: "authored CHT thermal fixture".into(),
                    license: "CC0 synthetic data".into(),
                    artifact: None,
                },
            })
            .unwrap();
    }
    authored_observation(&mut claims, "authored CHT thermal fixture");
    let pack = NormalizedPack::new(
        "cht-thermal-fixture",
        "v1",
        hash_bytes(b"synthetic thermal source"),
        "CC0 synthetic data",
        claims,
        vec![],
        vec![],
    )
    .unwrap();
    NormalizedMaterialCardPack::new(
        MaterialStateId {
            chemistry: "synthetic".into(),
            phase: "solid".into(),
            process: "test fixture".into(),
            revision: 0,
        },
        pack,
    )
    .unwrap()
    .to_bytes()
}

const SOURCED_SOLID: &str = r#"{
 "schema":"frankensim.cooling-cht.v1", "size_m":[3,2,1], "voxel_m":1,
 "fluid":{"density_kg_m3":1,"specific_heat_j_kg_k":1,
   "conductivity_w_m_k":1e-12,"kinematic_viscosity_m2_s":0.001},
 "materials":[{"name":"body","source":{"mode":"frozen","pack":"PACK",
   "state":[{"name":"T","value":"300 K","kind":"legacy"}]}}],
 "solids":[{"material":"body","min_m":[0,0,0],"max_m":[3,1,1]}],
 "sources":[{"name":"heater","power_w":3,"min_m":[1,0,0],"max_m":[2,1,1]}],
 "faces":{"x-":{"type":"wall","temperature_k":300},"x+":{"type":"wall","temperature_k":300}},
 "transient":{"time_step_s":0.1,"steps":1,"initial_temperature_k":300},
 "solver":{"tolerance":1e-10}
}"#;

#[test]
fn canonical_solid_pack_changes_conduction_and_storage_without_solver_changes() {
    let solve = |name: &str, k: f64, cp: f64| {
        let scene = SOURCED_SOLID.replace("PACK", &format!("{name}.fsmcdpk"));
        let path = scratch(&format!("{name}.json"), &scene);
        std::fs::write(
            path.parent().unwrap().join(format!("{name}.fsmcdpk")),
            thermal_pack(k, cp),
        )
        .unwrap();
        // A declared transient owns every output since ae4e2f3f72, so the
        // steady conduction oracle runs on the same scene without its march.
        let march = r#""transient":{"time_step_s":0.1,"steps":1,"initial_temperature_k":300},"#;
        assert_eq!(scene.matches(march).count(), 1);
        let steady = scratch(&format!("{name}-steady.json"), &scene.replace(march, ""));
        let (code, result, stderr) = run(&steady);
        assert_eq!(code, 0, "{stderr}");
        assert!((f(&result, &["max_solid_temperature_k"]) - 300.0 - 2.25 / k).abs() < 1e-7);
        let (code, result, stderr) = run(&path);
        assert_eq!(code, 0, "{stderr}");
        assert!(f(&result, &["transient", "worst_step_closure_j"]) < 1e-8);
        result
    };
    let base = solve("source-base", 1.0, 10.0);
    let conducting = solve("source-conducting", 10.0, 10.0);
    let storing = solve("source-storing", 1.0, 100.0);
    assert!(f(&conducting, &["max_solid_temperature_k"]) < f(&base, &["max_solid_temperature_k"]));
    assert!(
        f(&storing, &["transient", "final_max_solid_temperature_k"])
            < f(&base, &["transient", "final_max_solid_temperature_k"])
    );
    let source = base
        .path(&["material_inputs", "solids"])
        .unwrap()
        .as_array()
        .unwrap();
    assert_eq!(source.len(), 1);
    assert!(source[0].str_field("material_state").is_some());
    assert!(source[0].str_field("pack_identity").is_some());
}

/// The card covers 290 to 350 K. A body that ends inside it says nothing; one
/// that ends outside names each held property, that range and its own ends.
/// 3 W into the middle of three cells leaves both ways through 1.5 cells of
/// conductivity `k`: the outer cells end 0.75 / k above the 300 K walls and the
/// middle one 2.25 / k.
#[test]
fn g0_a_frozen_card_says_when_the_body_left_its_range() {
    let steady = SOURCED_SOLID.replace(
        r#""transient":{"time_step_s":0.1,"steps":1,"initial_temperature_k":300},"#,
        "",
    );
    let solve = |name: &str, k: f64| {
        let path = scratch(
            &format!("{name}.json"),
            &steady.replace("PACK", &format!("{name}.fsmcdpk")),
        );
        let pack = path.with_file_name(format!("{name}.fsmcdpk"));
        std::fs::write(pack, thermal_pack(k, 10.0)).unwrap();
        let (code, result, stderr) = run(&path);
        assert_eq!(code, 0, "{stderr}");
        let text = Command::new(env!("CARGO_BIN_EXE_frankensim"))
            .arg("cooling-cht")
            .arg(&path)
            .output()
            .unwrap();
        (result, String::from_utf8(text.stdout).unwrap())
    };

    let (inside, text) = solve("range-inside", 1.0);
    assert!(inside.get("outside_card_range").is_none());
    assert!(!text.contains("outside_card_range"), "{text}");

    let (outside, text) = solve("range-outside", 0.02);
    let rows = outside.get("outside_card_range").unwrap();
    let rows = rows.as_array().unwrap();
    assert_eq!(rows.len(), 3, "density, heat capacity and conductivity");
    for row in rows {
        assert_eq!(row.str_field("material"), Some("body"));
        let pair = |key: &str| -> Vec<f64> {
            let ends = row.get(key).unwrap().as_array().unwrap();
            ends.iter().map(|end| end.as_f64().unwrap()).collect()
        };
        assert_eq!(pair("card_k"), [290.0, 350.0]);
        let reached = pair("reached_k");
        assert!((reached[0] - 337.5).abs() < 1e-5, "{reached:?}");
        assert!((reached[1] - 412.5).abs() < 1e-5, "{reached:?}");
    }
    let said = "thermal_conductivity: card covers 290 to 350 K, body ended at 337.50 to 412.50 K";
    assert!(text.contains(said), "{text}");
    // The stored report and evidence package repeat this field.
    assert!(outside.str_field("no_claim").unwrap().contains(said));
}

#[test]
fn material_sources_refuse_ambiguous_overrides_and_unsupported_reference_states() {
    let invalid_gases = [
        r#"{"gas":"300 100000 0"}"#,
        r#"{"mode":"frozen","gas":"mixture 300 100000 mole 1 He 1 trailing"}"#,
        r#"{"mode":"frozen","gas":"300 100000 0","density_kg_m3":1}"#,
        r#"{"mode":"frozen","gas":"thermochemical 300 100000 mole 1 arbitrary 1"}"#,
    ];
    for (i, fluid) in invalid_gases.iter().enumerate() {
        let scene = DUCT.replacen("{", &format!("{{\"fluid\":{fluid},"), 1);
        assert_ne!(run(&scratch(&format!("invalid-gas-{i}.json"), &scene)).0, 0);
    }
    let path = scratch(
        "invalid-solid-source.json",
        &SOURCED_SOLID
            .replace("PACK", "domain.fsmcdpk")
            .replace("300 K", "400 K"),
    );
    std::fs::write(
        path.parent().unwrap().join("domain.fsmcdpk"),
        thermal_pack(1.0, 10.0),
    )
    .unwrap();
    let (code, _, error) = run(&path);
    assert_ne!(code, 0);
    assert!(error.contains("only for T from 290 to 350"), "{error}");
    // NIST's cryogenic page of 304 stainless steel publishes no density.
    let shipped = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/assemblies/packs/stainless-304-nist-cryogenic.fsmcdpk");
    let no_density = SOURCED_SOLID.replace("PACK", "nist.fsmcdpk").replace(
        r#""name":"T","value":"300 K","kind":"legacy""#,
        r#""name":"temperature","value":"290 K","kind":"absolute-temperature""#,
    );
    let path = scratch("solid-without-density.json", &no_density);
    std::fs::copy(shipped, path.with_file_name("nist.fsmcdpk")).unwrap();
    let (code, _, error) = run(&path);
    assert_ne!(code, 0);
    let said = "the card `stainless-304-nist-cryogenic` has no density;";
    assert!(error.contains(said), "{error}");
    let override_scene = SOURCED_SOLID.replace("PACK", "domain.fsmcdpk").replace(
        r#""name":"body","source""#,
        r#""name":"body","conductivity_w_m_k":99,"source""#,
    );
    assert_ne!(
        run(&scratch("invalid-source-override.json", &override_scene)).0,
        0
    );
    let frequency_scene = SOURCED_SOLID.replace("PACK", "frequency.fsmcdpk").replace(
        r#""kind":"legacy"}]"#,
        r#""kind":"legacy"},{"name":"f","value":"10 Hz","kind":"cyclic-frequency"}]"#,
    );
    let frequency_path = scratch("invalid-frequency-source.json", &frequency_scene);
    std::fs::write(
        frequency_path.parent().unwrap().join("frequency.fsmcdpk"),
        thermal_pack_with_frequency(1.0, 10.0, true),
    )
    .unwrap();
    let (code, _, error) = run(&frequency_path);
    assert_ne!(code, 0);
    assert!(error.contains("static material coefficients"), "{error}");

    let unused_sources = DUCT.replacen(
        "{",
        r#"{"fluid":{"mode":"frozen",
        "gas":"300 100000 0","phase":"frozen-gas","sources":[{
          "species":"domain.fsmcdpk","nasa9":"domain.fsmcdpk","transport":"domain.fsmcdpk"}]},"#,
        1,
    );
    let (code, _, error) = run(&scratch("unused-gas-sources.json", &unused_sources));
    assert_ne!(code, 0);
    assert!(error.contains("require a thermochemical record"), "{error}");
}

#[test]
fn radiating_transient_settles_on_the_steady_radiating_solution() {
    // The duct scene with an emissive heatsink: the frozen-flow march
    // carries radiation through the inlet and opening, and a long march
    // settles on the steady radiating solve's temperature and radiated
    // power.
    let scene = DUCT
        .replace(
            r#""conductivity_w_m_k": 167.0}"#,
            r#""conductivity_w_m_k": 167.0, "volumetric_heat_capacity_j_m3_k": 2.4e6, "emissivity": 0.9}"#,
        )
        .replace(
            r#""solver": {"tolerance": 1e-8}"#,
            r#""solver": {"tolerance": 1e-8}, "transient": {"time_step_s": 2.0, "steps": 400}"#,
        );
    let steady_scene = scene.replace(
        r#", "transient": {"time_step_s": 2.0, "steps": 400}"#,
        "",
    );
    let (code, reference, stderr) = run(&scratch("rad-steady-reference.json", &steady_scene));
    assert_eq!(code, 0, "{stderr}");
    let (code, result, stderr) = run(&scratch("rad-warm.json", &scene));
    assert_eq!(code, 0, "{stderr}");
    let steady = f(&reference, &["max_solid_temperature_k"]);
    let steady_radiated = f(&reference, &["radiation", "radiated_w"]);
    assert_eq!(
        f(&result, &["max_solid_temperature_k"]),
        f(&result, &["transient", "final_max_solid_temperature_k"])
    );
    let last = f(&result, &["transient", "final_max_solid_temperature_k"]);
    assert!(
        (last - steady).abs() < 1e-3 * (steady - 300.0),
        "{last} vs steady {steady}"
    );
    let closure = f(&result, &["transient", "worst_step_closure_j"]);
    assert!(closure < 1e-6 * 0.2, "{closure}");
    let records = result
        .path(&["transient", "records"])
        .and_then(J::as_array)
        .unwrap();
    let radiated = records
        .last()
        .and_then(|r| r.path(&["radiated_w"]))
        .and_then(J::as_f64)
        .unwrap();
    assert_eq!(f(&result, &["radiation", "radiated_w"]), radiated);
    assert!(steady_radiated > 0.0, "{steady_radiated}");
    assert!(
        (radiated - steady_radiated).abs() < 1e-3 * steady_radiated,
        "{radiated} vs steady {steady_radiated}"
    );
}

mod evolving_materials {
    use super::*;
    use fs_evidence::ValidityDomain;
    use fs_matdb::{ClaimSet, InterpolationPolicy, MaterialStateId, NormalizedMaterialCardPack,
        NormalizedPack, PropertyClaim, PropertyKey, PropertyValue, Provenance, UncertaintyModel};
    use fs_material::liquid::{DYNAMIC_VISCOSITY_DIMS, DYNAMIC_VISCOSITY_PROPERTY};
    use fs_material::state_point::{DENSITY_PROPERTY, SPECIFIC_HEAT_CAPACITY_DIMS,
        SPECIFIC_HEAT_CAPACITY_PROPERTY, THERMAL_CONDUCTIVITY_DIMS, THERMAL_CONDUCTIVITY_PROPERTY};
    use fs_qty::semantic::{QuantityKind, SemanticType, ValueForm};
    use fs_qty::{Density, QuantitySpec, Temperature};

    fn quantity(kind: QuantityKind) -> QuantitySpec {
        QuantitySpec::semantic(SemanticType::new(kind, ValueForm::Static))
    }

    // Actual canonical pack bytes, decoded by the ordinary binary input path.
    // These deliberately synthetic laws test coupling, not a measured substance.
    fn pack(liquid: bool, slope: f64, upper: f64) -> Vec<u8> {
        pack_with_caloric(liquid, slope, upper, 1.0, 0.0)
    }

    fn pack_with_cp_slope(liquid: bool, slope: f64, upper: f64, cp_slope: f64) -> Vec<u8> {
        let capacity = if cp_slope == 0.0 {
            [2.0; 3]
        } else {
            [2.0 - 10.0 * cp_slope, 2.0, 2.0 + cp_slope * (upper - 300.0)]
        };
        pack_with_caloric_knots(liquid, slope, upper, 1.0, capacity)
    }

    fn pack_with_caloric(
        liquid: bool,
        slope: f64,
        upper: f64,
        reference_conductivity: f64,
        capacity_slope: f64,
    ) -> Vec<u8> {
        pack_with_caloric_knots(
            liquid,
            slope,
            upper,
            reference_conductivity,
            [2.0, 2.0, 2.0 + capacity_slope * (upper - 300.0)],
        )
    }

    fn pack_with_caloric_knots(
        liquid: bool,
        slope: f64,
        upper: f64,
        reference_conductivity: f64,
        capacity: [f64; 3],
    ) -> Vec<u8> {
        let mut properties = vec![
            (DENSITY_PROPERTY, Density::DIMS, if liquid {
                [1.01, 1.0, 1.0-0.001*(upper-300.0)]
            } else { [2.0; 3] }),
            (SPECIFIC_HEAT_CAPACITY_PROPERTY, SPECIFIC_HEAT_CAPACITY_DIMS, capacity),
            (THERMAL_CONDUCTIVITY_PROPERTY, THERMAL_CONDUCTIVITY_DIMS,
                [reference_conductivity, reference_conductivity,
                    reference_conductivity+slope*(upper-300.0)]),
        ];
        if liquid { properties.push((DYNAMIC_VISCOSITY_PROPERTY, DYNAMIC_VISCOSITY_DIMS, [1.0; 3])); }
        let mut claims = ClaimSet::new();
        for (name, dims, values) in properties {
            let response = if name == THERMAL_CONDUCTIVITY_PROPERTY {
                quantity(QuantityKind::ThermalConductivity)
            } else { QuantitySpec::dimensional(dims) };
            claims.insert_claim(PropertyClaim {
                key: PropertyKey::with_quantity(name, response),
                value: PropertyValue::Curve { abscissa: "T".into(), abscissa_dims: Temperature::DIMS,
                    knots: vec![(290.0, values[0]), (300.0, values[1]), (upper, values[2])], dims },
                validity: ValidityDomain::unconstrained()
                    .with_quantity("T", quantity(QuantityKind::AbsoluteTemperature), 290.0, upper)
                    .with_quantity("pressure", quantity(QuantityKind::Pressure), 100000.0, 100000.0),
                uncertainty: UncertaintyModel::Unstated,
                interpolation: InterpolationPolicy::LinearInside, observations: vec![],
                provenance: Provenance { source: "synthetic coupled CHT source law, not measurements".into(),
                    license: "CC0 synthetic data".into(), artifact: None },
            }).unwrap();
        }
        authored_observation(&mut claims, "synthetic coupled CHT source law, not measurements");
        let pack = NormalizedPack::new("evolving-cht-fixture", "v1",
            fs_blake3::hash_bytes(b"synthetic coupled CHT source law"), "CC0 synthetic data",
            claims, vec![], vec![]).unwrap();
        NormalizedMaterialCardPack::new(MaterialStateId {
            chemistry: "synthetic".into(), phase: if liquid { "liquid" } else { "solid" }.into(),
            process: "test fixture".into(), revision: 0,
        }, pack).unwrap().to_bytes()
    }

    const SCENE: &str = r#"{
 "schema":"frankensim.cooling-cht.v1", "size_m":[1,1,0.16666666666666666], "voxel_m":0.16666666666666666,
 "fluid":{"mode":"temperature-dependent","temperature_axis":"T","pack":"LIQUID","viscosity":"dynamic",
   "state":[{"name":"T","value":"300 K","kind":"absolute-temperature"},
            {"name":"pressure","value":"100 kPa","kind":"pressure"}]},
 "materials":[{"name":"wall","source":{"mode":"temperature-dependent","temperature_axis":"T","pack":"SOLID",
   "state":[{"name":"T","value":"300 K","kind":"absolute-temperature"},
            {"name":"pressure","value":"100 kPa","kind":"pressure"}]}}],
 "solids":[{"material":"wall","min_m":[0,0,0],"max_m":[0.16666666666666666,1,0.16666666666666666]}],
 "faces":{"x-":{"type":"wall","temperature_k":310},"x+":{"type":"wall","temperature_k":300},
          "z-":{"type":"symmetry"},"z+":{"type":"symmetry"}},
 "gravity_m_s2":[0,-9.81,0], "solver":{"tolerance":1e-10}
}"#;

    fn prepare(name: &str, slope: f64, solid_upper: f64) -> (PathBuf, String) {
        let liquid = format!("{name}-liquid.fsmcdpk");
        let solid = format!("{name}-solid.fsmcdpk");
        let scene = SCENE.replace("LIQUID", &liquid).replace("SOLID", &solid);
        let path = scratch(&format!("{name}.json"), &scene);
        let base = path.parent().unwrap();
        std::fs::write(base.join(liquid), pack(true, 0.0, 350.0)).unwrap();
        std::fs::write(base.join(solid), pack(false, slope, solid_upper)).unwrap();
        (path, scene)
    }

    const CALORIC_LIQUID: &str = r#"{"mode":"temperature-dependent","temperature_axis":"T",
      "pack":"PACK","viscosity":"dynamic","state":[
        {"name":"T","value":"300 K","kind":"absolute-temperature"},
        {"name":"pressure","value":"100 kPa","kind":"pressure"}]}"#;
    const CALORIC_GAS: &str = r#"{"mode":"temperature-dependent",
      "gas":"mixture 300 100000 mole 2 He 0.4 N2 0.6"}"#;
    const CALORIC_POLICY: &str = r#"{"minimum_temperature_k":300,"maximum_temperature_k":310,
      "maximum_flux_defect_w":1e-10,"maximum_interpolation_error_j_kg":1e-8}"#;

    fn caloric_channel(fluid: &str, policy: &str, reverse: bool) -> String {
        let (inlet, outlet, speed) = if reverse {
            ("x+", "x-", -0.1)
        } else {
            ("x-", "x+", 0.1)
        };
        format!(
            r#"{{
          "schema":"frankensim.cooling-cht.v1", "size_m":[1,1,1],"voxel_m":1,
          "fluid":{fluid},"fluid_enthalpy":{policy},
          "faces":{{
            "{inlet}":{{"type":"inlet","velocity_m_s":[{speed},0,0],"temperature_k":300}},
            "{outlet}":{{"type":"opening","ambient_k":300}},
            "y-":{{"type":"symmetry"}},"y+":{{"type":"wall","heat_flux_w_m2":11}},
            "z-":{{"type":"symmetry"}},"z+":{{"type":"symmetry"}}
          }},
          "probes":[{{"name":"fluid","at_m":[0.5,0.5,0.5]}}],
          "solver":{{"tolerance":1e-12}}
        }}"#
        )
    }

    #[test]
    fn convection_source_minmod_changes_the_graded_channel_without_changing_its_calorics() {
        let pack_name = "convection-source-minmod.fsmcdpk";
        let input = caloric_channel(
            &CALORIC_LIQUID.replace("PACK", pack_name), CALORIC_POLICY, false,
        ).replace(r#""size_m":[1,1,1],"voxel_m":1"#, r#""grid":{
            "x":[{"to_m":0.2,"voxel_m":0.1},{"to_m":0.4,"voxel_m":0.2},
                 {"to_m":0.65,"voxel_m":0.25},{"to_m":1,"voxel_m":0.35}],
            "y":[{"to_m":1,"voxel_m":1}],"z":[{"to_m":1,"voxel_m":1}]}"#);
        let bytes = pack_with_cp_slope(true, 0.0, 310.0, 0.01);
        let mut results = Vec::new();
        for (index, choice) in [None, Some("upwind"), Some("enthalpy-minmod")].into_iter().enumerate() {
            let scene = match choice {
                None => input.clone(),
                Some(choice) => input.replace("\"solver\":{",
                    &format!("\"solver\":{{\"energy_convection\":\"{choice}\",")),
            };
            let path = scratch(&format!("convection-source-{index}.json"), &scene);
            std::fs::write(path.with_file_name(pack_name), &bytes).unwrap();
            let (code, result, error) = run(&path);
            assert_eq!(code, 0, "{error}");
            let caloric = result.path(&["material_feedback", "fluid_enthalpy"]).unwrap();
            assert_eq!(caloric.str_field("advection"), Some(if index == 2 {
                "source-enthalpy-minmod"
            } else { "source-enthalpy-first-order-upwind" }));
            for defect in ["maximum_face_flux_defect_w", "maximum_cell_flux_defect_w"] {
                assert!(f(caloric, &[defect]) <= f(caloric, &["flux_tolerance_w"]));
            }
            assert!(f(&result, &["energy", "balance_relative_residual"]) < 1e-8);
            let advective = f(&result, &["energy", "advective_outflow_w"]);
            let boundary = f(&result, &["energy", "boundary_outflow_w"]);
            // Total boundary heat includes advection, inlet conduction and
            // the negative supplied wall heat; there is no volumetric source.
            assert!(advective > 0.0);
            assert!(boundary.abs() < 1e-6);
            results.push(result);
        }
        for field in ["convection", "flow", "energy", "probes", "material_feedback"] {
            assert_eq!(results[0].get(field), results[1].get(field), "{field}");
        }
        assert_eq!(results[1].get("material_inputs"), results[2].get("material_inputs"));
        let probe = |result: &J| f(&result.get("probes").unwrap().as_array().unwrap()[0], &["temperature_k"]);
        assert!((probe(&results[1]) - probe(&results[2])).abs() > 1e-5,
            "minmod must affect a nonuniform multi-cell heat field");
        for choice in ["power-law", "exponential"] {
            let scene = input.replace("\"solver\":{", &format!("\"solver\":{{\"energy_convection\":\"{choice}\","));
            let (code, refused, error) = run(&scratch(&format!("convection-caloric-refusal-{choice}.json"), &scene));
            assert_ne!(code, 0);
            assert_eq!(refused.str_field("code"), Some("cooling-cht-input"), "{error}");
            assert!(refused.get("material_feedback").is_none());
        }
    }

    #[test]
    fn source_enthalpy_liquid_changes_actual_heated_channel_in_both_directions() {
        let mut temperatures = Vec::new();
        let mut identities = Vec::new();
        for (index, cp_slope) in [0.0_f64, 0.01].into_iter().enumerate() {
            let bytes = pack_with_cp_slope(true, 0.0, 310.0, cp_slope);
            let source = NormalizedMaterialCardPack::from_bytes(&bytes).unwrap();
            let point = fs_matdb::QueryPoint::new()
                .with_quantity("T", quantity(QuantityKind::AbsoluteTemperature), 300.0)
                .unwrap()
                .with_quantity("pressure", quantity(QuantityKind::Pressure), 100000.0)
                .unwrap();
            let reference = fs_material::liquid::resolve_liquid_state(
                source.card(),
                &point,
                fs_material::state_point::MaterialPropertySelection::SingleClaimOnly,
            )
            .unwrap();
            let mut directions = Vec::new();
            for reverse in [false, true] {
                let name = format!("source-enthalpy-liquid-{index}-{reverse}");
                let pack_name = format!("{name}.fsmcdpk");
                let input = caloric_channel(
                    &CALORIC_LIQUID.replace("PACK", &pack_name),
                    CALORIC_POLICY,
                    reverse,
                );
                let path = scratch(&format!("{name}.json"), &input);
                let pack_path = path.with_file_name(&pack_name);
                std::fs::write(&pack_path, &bytes).unwrap();
                let (code, result, error) = run(&path);
                assert_eq!(code, 0, "{error}");
                assert_eq!(result.str_field("solver"), Some("fv-simplec-material"));
                assert_eq!(f(&result, &["fluid_cells"]), 1.0);
                let probe = &result.get("probes").unwrap().as_array().unwrap()[0];
                let temperature = f(probe, &["temperature_k"]);
                let velocity = probe.get("velocity_m_s").unwrap().as_array().unwrap()[0]
                    .as_f64()
                    .unwrap();
                assert!((velocity - if reverse { -0.1 } else { 0.1 }).abs() < 1e-10);
                assert!((f(&result, &["flow", "outflow_m3_s"]) - 0.1).abs() < 1e-12);
                // Native Inflow also conducts through the half-cell: G=2*k*A/dx=2.
                // Independent source integral: 11 = 2*dT + .1*(2*dT + s*dT^2/2).
                let a = 0.05 * cp_slope;
                let expected = 300.0 + 22.0 / (2.2 + (2.2_f64.powi(2) + 44.0 * a).sqrt());
                assert!(
                    (temperature - expected).abs() < 1e-7,
                    "{temperature} vs {expected}"
                );
                let delta = temperature - 300.0;
                let advected = 0.1 * (2.0 * delta + 0.5 * cp_slope * delta * delta);
                assert!((advected + 2.0 * delta - 11.0).abs() < 2e-7);
                assert!((f(&result, &["energy", "advective_outflow_w"]) - advected).abs() < 2e-8);
                assert!(f(&result, &["energy", "boundary_outflow_w"]).abs() < 2e-7);
                assert!(f(&result, &["energy", "balance_relative_residual"]) < 1e-8);
                let fluid = result.path(&["material_inputs", "fluid"]).unwrap();
                assert_eq!(f(fluid, &["density_kg_m3"]), 1.0);
                assert_eq!(f(fluid, &["specific_heat_j_kg_k"]), 2.0);
                assert_eq!(
                    fluid
                        .path(&["source", "pack_identity"])
                        .unwrap()
                        .as_str()
                        .unwrap(),
                    source.content_hash().to_hex()
                );
                assert_eq!(
                    fluid
                        .path(&["source", "material_state"])
                        .unwrap()
                        .as_str()
                        .unwrap(),
                    reference.material().identity().to_hex()
                );
                let caloric = result
                    .path(&["material_feedback", "fluid_enthalpy"])
                    .unwrap();
                assert_eq!(
                    caloric.str_field("advection"),
                    Some("source-enthalpy-first-order-upwind")
                );
                assert_eq!(f(caloric, &["reference_temperature_k"]), 300.0);
                assert_eq!(f(caloric, &["maximum_interpolation_error_j_kg"]), 1e-8);
                for defect in ["maximum_face_flux_defect_w", "maximum_cell_flux_defect_w"] {
                    assert!(f(caloric, &[defect]) <= f(caloric, &["flux_tolerance_w"]));
                }
                let identity = caloric.str_field("chart_identity").unwrap().to_owned();
                assert_eq!(identity.len(), 64);
                if !reverse {
                    identities.push(identity);
                }
                assert_eq!(std::fs::read_to_string(&path).unwrap(), input);
                assert_eq!(std::fs::read(&pack_path).unwrap(), bytes);
                directions.push(temperature);
            }
            assert!((directions[0] - directions[1]).abs() < 1e-9);
            temperatures.push(directions[0]);
        }
        assert!(temperatures[0] - temperatures[1] > 0.005);
        assert_ne!(identities[0], identities[1]);
    }

    #[test]
    fn g1_compact_source_cp_liquid_uses_two_original_knots_for_actual_channel_heat() {
        let name = "compact-source-cp-liquid.fsmcdpk";
        let bytes = pack_with_cp_slope(true, 0.0, 310.0, 0.01);
        let policy = CALORIC_POLICY.replace(",\"maximum_interpolation_error_j_kg\":1e-8", "");
        let input = caloric_channel(&CALORIC_LIQUID.replace("PACK", name), &policy, false);
        let path = scratch("compact-source-cp-liquid.json", &input);
        let pack_path = path.with_file_name(name);
        std::fs::write(&pack_path, &bytes).unwrap();
        let (code, result, error) = run(&path);
        assert_eq!(code, 0, "{error}");
        let caloric = result.path(&["material_feedback", "fluid_enthalpy"]).unwrap();
        assert_eq!(caloric.get("maximum_interpolation_error_j_kg"), Some(&J::Null));
        assert_eq!(f(caloric, &["chart_knots"]), 2.0);
        let probe = &result.get("probes").unwrap().as_array().unwrap()[0];
        let theta = f(probe, &["temperature_k"]) - 300.0;
        // Independent source integral and boundary half-cell conduction:
        // 11 W = 2*theta + .1*(2*theta + .005*theta^2).
        let expected = 22.0 / (2.2 + (2.2_f64.powi(2) + 0.022).sqrt());
        assert!((theta - expected).abs() < 1e-7);
        let advected = 0.1 * (2.0 * theta + 0.005 * theta * theta);
        assert!((f(&result, &["energy", "advective_outflow_w"]) - advected).abs() < 2e-8);
        assert!((2.0 * theta + advected - 11.0).abs() < 2e-7);
        let tight = input.replace("\"maximum_flux_defect_w\":1e-10",
            "\"maximum_interpolation_error_j_kg\":1e-16,\"maximum_flux_defect_w\":1e-10");
        let (code, refused, error) = run(&scratch("compact-source-cp-liquid-chord-limit.json", &tight));
        assert_ne!(code, 0);
        assert_eq!(refused.str_field("code"), Some("cooling-cht-input"));
        assert!(error.contains("knot budget"), "{error}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), input);
        assert_eq!(std::fs::read(&pack_path).unwrap(), bytes);
    }

    #[test]
    fn source_enthalpy_named_gas_keeps_its_pressure_composition_and_native_heat_balance() {
        let policy = CALORIC_POLICY.replace(",\"maximum_interpolation_error_j_kg\":1e-8", "");
        let input = caloric_channel(CALORIC_GAS, &policy, false);
        let path = scratch("source-enthalpy-named-gas.json", &input);
        let (code, result, error) = run(&path);
        assert_eq!(code, 0, "{error}");
        let fluid = result.path(&["material_inputs", "fluid"]).unwrap();
        let source = fluid.get("source").unwrap();
        assert_eq!(
            source.str_field("declaration"),
            Some("mixture 300 100000 mole 2 He 0.4 N2 0.6")
        );
        assert_eq!(f(source, &["pressure_pa"]), 100000.0);
        let endpoint = result
            .path(&["material_feedback", "fluid_endpoint"])
            .unwrap();
        let delta = f(endpoint, &["maximum_temperature_k"]) - 300.0;
        assert!(delta > 0.0 && delta < 5.0);
        let advected =
            f(fluid, &["density_kg_m3"]) * 0.1 * f(fluid, &["specific_heat_j_kg_k"]) * delta;
        let conduction = 2.0 * f(endpoint, &["maximum_conductivity_w_m_k"]) * delta;
        assert!((advected + conduction - 11.0).abs() < 2e-6);
        assert!((f(&result, &["energy", "advective_outflow_w"]) - advected).abs() < 2e-6);
        assert!(f(&result, &["energy", "boundary_outflow_w"]).abs() < 2e-6);
        let caloric = result
            .path(&["material_feedback", "fluid_enthalpy"])
            .unwrap();
        assert_eq!(
            caloric.get("maximum_interpolation_error_j_kg"),
            Some(&J::Null)
        );
        assert_eq!(caloric.get("chart_identity"), Some(&J::Null));
        for defect in ["maximum_face_flux_defect_w", "maximum_cell_flux_defect_w"] {
            assert!(f(caloric, &[defect]) <= f(caloric, &["flux_tolerance_w"]));
        }
        assert_eq!(std::fs::read_to_string(path).unwrap(), input);
    }

    #[test]
    fn source_enthalpy_requires_explicit_supported_sources_and_keeps_original_cp_bound() {
        let bytes = pack_with_cp_slope(true, 0.0, 310.0, 0.01);
        let path = scratch("source-enthalpy-refusal-base.json", "{}");
        let pack_path = path.with_file_name("source-enthalpy-refusal.fsmcdpk");
        std::fs::write(&pack_path, &bytes).unwrap();
        let liquid = CALORIC_LIQUID.replace("PACK", "source-enthalpy-refusal.fsmcdpk");
        let base = caloric_channel(&liquid, CALORIC_POLICY, false);
        let unsupported_cp = pack_with_cp_slope(true, 0.0, 310.0, 0.04);
        std::fs::write(
            path.with_file_name("source-enthalpy-excessive-cp.fsmcdpk"),
            &unsupported_cp,
        )
        .unwrap();
        let (paired_path, paired_scene) = prepare("source-enthalpy-paired", 0.02, 350.0);
        let paired_solid = pack_with_caloric(false, 0.02, 350.0, 1.0, 0.4);
        let paired_solid_path = paired_path.with_file_name("source-enthalpy-paired-solid.fsmcdpk");
        std::fs::write(&paired_solid_path, &paired_solid).unwrap();
        let policy = CALORIC_POLICY.replacen(
            '{',
            r#"{"transient_controls":{
          "maximum_passes_per_step":80,"maximum_energy_solves":200,
          "temperature_tolerance_k":1e-9,"maximum_storage_defect_w":1e-9,
          "maximum_energy_closure_j":1e-8,"temperature_relaxation":1},"#,
            1,
        );
        let paired = paired_scene.replace(
            "\"source\":{\"mode\":\"temperature-dependent\",",
            "\"source\":{\"mode\":\"temperature-dependent\",\"storage_temperature_range_k\":[290,350],",
        ).replacen('{', &format!(r#"{{"fluid_enthalpy":{policy},
          "transient":{{"flow":"unsteady","scheme":"backward-euler",
            "time_step_s":0.02,"steps":2,"initial_temperature_k":300,
            "inner_iterations":2000,"inner_tolerance":1e-9}},"#), 1);
        for (index, (input, reason)) in [
            (
                base.replace(
                    "\"minimum_temperature_k\":300",
                    "\"minimum_temperature_k\":301",
                ),
                "temperature span containing the fluid reference",
            ),
            (
                base.replace("\"maximum_interpolation_error_j_kg\":1e-8", "\"maximum_interpolation_error_j_kg\":0"),
                "positive liquid interpolation tolerance",
            ),
            (
                base.replace(
                    "\"maximum_flux_defect_w\":1e-10",
                    "\"guessed_cp\":2,\"maximum_flux_defect_w\":1e-10",
                ),
                "unsupported material-source field",
            ),
            (
                caloric_channel("\"dry-air-300k\"", CALORIC_POLICY, false),
                "requires a temperature-dependent fluid source",
            ),
            (
                caloric_channel(CALORIC_GAS, CALORIC_POLICY, false),
                "no interpolation-error field applies",
            ),
            (
                base.replace(
                    "\"maximum_temperature_k\":310",
                    "\"maximum_temperature_k\":300.1",
                ),
                "outside the declared fluid_enthalpy span",
            ),
            (
                base.replace(
                    "source-enthalpy-refusal.fsmcdpk",
                    "source-enthalpy-excessive-cp.fsmcdpk",
                )
                .replace(
                    "\"maximum_interpolation_error_j_kg\":1e-8",
                    "\"maximum_interpolation_error_j_kg\":1e-7",
                ),
                "Boussinesq specific heat relative departure",
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let path = scratch(&format!("source-enthalpy-refusal-{index}.json"), &input);
            let (code, result, error) = run(&path);
            assert_ne!(code, 0, "unexpected acceptance: {input}");
            assert_eq!(result.str_field("code"), Some("cooling-cht-input"));
            assert!(error.contains(reason), "{error}");
            assert!(result.get("material_feedback").is_none());
            assert_eq!(std::fs::read_to_string(path).unwrap(), input);
        }
        // The original caloric chart now shares the native heat step with
        // evolving solid conductivity and exact source-integral solid storage.
        let paired_path_run = scratch("source-enthalpy-paired-success.json", &paired);
        let (code, result, error) = run(&paired_path_run);
        assert_eq!(code, 0, "{error}");
        let feedback = result.get("material_feedback").unwrap();
        assert_eq!(feedback.str_field("solid_coupling"), Some("joint-implicit-endpoint"));
        assert_eq!(f(feedback, &["solid_endpoint", "cells"]), 6.0);
        assert_eq!(f(feedback, &["fluid_endpoint", "cells"]), 30.0);
        assert!(f(&result, &["flow", "final_kinetic_energy_j"]) > 0.0);
        assert!(f(&result, &["transient", "worst_step_closure_j"]) <= 1e-8);
        let caloric = feedback.get("fluid_enthalpy").unwrap();
        assert!(caloric.str_field("chart_identity").is_some());
        assert!(f(caloric, &["energy_solves"]) <= f(caloric, &["maximum_energy_solves"]));
        let solids = feedback.path(&["solid_storage", "records"]).and_then(J::as_array).unwrap();
        assert_eq!(solids.len(), 2);
        assert!(solids.iter().all(|r| f(r, &["storage_defect_j"]) <= 1e-8));
        assert_eq!(std::fs::read_to_string(&paired_path_run).unwrap(), paired);
        assert_eq!(std::fs::read(pack_path).unwrap(), bytes);
        assert_eq!(std::fs::read_to_string(paired_path).unwrap(), paired_scene);
        assert_eq!(std::fs::read(paired_solid_path).unwrap(), paired_solid);
    }

    #[test]
    fn source_enthalpy_unsteady_storage_closes_each_native_step() {
        let bytes = pack_with_cp_slope(true, 0.0, 310.0, 0.01);
        let fluid = CALORIC_LIQUID.replace("PACK", "source-enthalpy-unsteady.fsmcdpk");
        let policy = CALORIC_POLICY.replace(",\"maximum_interpolation_error_j_kg\":1e-8", "").replacen(
            '{',
            r#"{"transient_controls":{
          "maximum_passes_per_step":80,"maximum_energy_solves":200,
          "temperature_tolerance_k":1e-9,"maximum_storage_defect_w":1e-9,
          "maximum_energy_closure_j":1e-8,"temperature_relaxation":1},"#,
            1,
        );
        let input = format!(
            r#"{{
          "schema":"frankensim.cooling-cht.v1","size_m":[1,1,1],"voxel_m":1,
          "fluid":{fluid},"fluid_enthalpy":{policy},
          "faces":{{"y+":{{"type":"wall","heat_flux_w_m2":11}}}},
          "probes":[{{"name":"fluid","at_m":[0.5,0.5,0.5]}}],
          "transient":{{"flow":"unsteady","scheme":"backward-euler",
            "time_step_s":0.1,"steps":3,"initial_temperature_k":300,
            "inner_iterations":100,"inner_tolerance":1e-10}},
          "solver":{{"tolerance":1e-12}}
        }}"#
        );
        let path = scratch("source-enthalpy-unsteady.json", &input);
        let pack_path = path.with_file_name("source-enthalpy-unsteady.fsmcdpk");
        std::fs::write(&pack_path, &bytes).unwrap();
        let (code, result, error) = run(&path);
        assert_eq!(code, 0, "{error}");
        assert_eq!(
            result.str_field("solver"),
            Some("fv-simplec-unsteady-material")
        );
        assert_eq!(f(&result, &["fluid_cells"]), 1.0);
        assert_eq!(f(&result, &["flow", "steps"]), 3.0);
        assert_eq!(f(&result, &["flow", "inflow_m3_s"]), 0.0);
        assert_eq!(f(&result, &["flow", "outflow_m3_s"]), 0.0);
        assert_eq!(f(&result, &["flow", "final_kinetic_energy_j"]), 0.0);
        let transient = result.get("transient").unwrap();
        assert_eq!(transient.str_field("scheme"), Some("backward-euler"));
        assert_eq!(f(transient, &["steps"]), 3.0);
        assert!(f(transient, &["worst_step_closure_j"]) <= 1e-8);
        let records = transient.get("records").unwrap().as_array().unwrap();
        assert_eq!(records.len(), 3);
        let mut stored = 0.0;
        for (index, record) in records.iter().enumerate() {
            assert!((f(record, &["time_s"]) - 0.1 * (index + 1) as f64).abs() < 1e-14);
            // The unit-area wall supplies 11 W: this is boundary heat, not a
            // volumetric source. Every actual BE step must store exactly 1.1 J.
            assert_eq!(f(record, &["source_energy_j"]), 0.0);
            assert!((f(record, &["boundary_outflow_j"]) + 1.1).abs() < 1e-10);
            assert!((f(record, &["stored_energy_change_j"]) - 1.1).abs() < 1e-8);
            assert!(f(record, &["closure_j"]).abs() <= 1e-8);
            stored += f(record, &["stored_energy_change_j"]);
        }
        let probe = &result.get("probes").unwrap().as_array().unwrap()[0];
        let temperature = f(probe, &["temperature_k"]);
        let delta = temperature - 300.0;
        // Independently integrate source Cp=2+.01*(T-300), with rho0*V=1 kg.
        let physical_storage = 2.0 * delta + 0.005 * delta * delta;
        let expected = 300.0 + 6.6 / (2.0 + (4.0_f64 + 0.02 * 3.3).sqrt());
        assert!(
            (temperature - expected).abs() < 1e-7,
            "{temperature} vs {expected}"
        );
        assert!((physical_storage - 3.3).abs() < 1e-7);
        assert!((stored - physical_storage).abs() < 1e-7);
        assert!(
            physical_storage - 2.0 * delta > 0.01,
            "frozen Cp cannot store the supplied heat"
        );
        let caloric = result
            .path(&["material_feedback", "fluid_enthalpy"])
            .unwrap();
        assert_eq!(caloric.get("maximum_interpolation_error_j_kg"), Some(&J::Null));
        assert_eq!(f(caloric, &["chart_knots"]), 2.0);
        assert_eq!(
            caloric.str_field("storage"),
            Some("source-enthalpy-backward-euler")
        );
        assert_eq!(f(caloric, &["maximum_energy_solves"]), 200.0);
        let energy_solves = f(caloric, &["energy_solves"]);
        assert!(energy_solves > 3.0 && energy_solves <= f(caloric, &["maximum_energy_solves"]));
        assert!(f(caloric, &["maximum_storage_defect_w"]) <= f(caloric, &["storage_tolerance_w"]));
        for defect in ["maximum_face_flux_defect_w", "maximum_cell_flux_defect_w"] {
            assert!(f(caloric, &[defect]) <= f(caloric, &["flux_tolerance_w"]));
        }
        assert_eq!(std::fs::read_to_string(&path).unwrap(), input);
        assert_eq!(std::fs::read(&pack_path).unwrap(), bytes);

        let exhausted = input.replace(
            "\"maximum_energy_solves\":200",
            "\"maximum_energy_solves\":2",
        );
        let path = scratch("source-enthalpy-unsteady-budget.json", &exhausted);
        let (code, result, error) = run(&path);
        assert_ne!(code, 0);
        assert_eq!(result.str_field("code"), Some("cooling-cht-budget"));
        assert!(
            error.contains("whole-march budget must cover at least one energy solve per time step"),
            "{error}"
        );
        assert!(result.get("material_feedback").is_none());
        assert_eq!(std::fs::read_to_string(path).unwrap(), exhausted);
        assert_eq!(std::fs::read(pack_path).unwrap(), bytes);
    }


    #[test]
    fn exact_isobaric_cp_and_solid_storage_share_the_original_physical_heat_ledger() {
        // Two unit voxels exchange heat through their native interface.
        // rho_fluid=1, Cp_fluid=2+.04*dT; rho_solid=2, Cp_solid=2+.4*dT.
        // An inward 1 W/m2 wall flux supplies exactly 2 J in four half-second steps.
        let input = r#"{
          "schema":"frankensim.cooling-cht.v1","size_m":[2,1,1],"voxel_m":1,
          "fluid":{"mode":"temperature-dependent","temperature_axis":"T",
            "pack":"exact-paired-fluid.fsmcdpk","viscosity":"dynamic",
            "state":[{"name":"T","value":"300 K","kind":"absolute-temperature"},
              {"name":"pressure","value":"100 kPa","kind":"pressure"}]},
          "fluid_enthalpy":{"basis":"isobaric-cp","pressure_axis":"pressure",
            "minimum_temperature_k":290,"maximum_temperature_k":350,"maximum_flux_defect_w":1e-10,
            "transient_controls":{"maximum_passes_per_step":80,"maximum_energy_solves":200,
              "temperature_tolerance_k":1e-9,"maximum_storage_defect_w":1e-9,
              "maximum_energy_closure_j":1e-8,"temperature_relaxation":1}},
          "materials":[{"name":"body","source":{"mode":"temperature-dependent",
            "temperature_axis":"T","storage_temperature_range_k":[290,350],
            "pack":"exact-paired-solid.fsmcdpk",
            "state":[{"name":"T","value":"300 K","kind":"absolute-temperature"},
              {"name":"pressure","value":"100 kPa","kind":"pressure"}]}}],
          "solids":[{"material":"body","min_m":[0,0,0],"max_m":[1,1,1]}],
          "faces":{"x-":{"type":"wall","heat_flux_w_m2":1}},
          "probes":[{"name":"solid","at_m":[0.5,0.5,0.5]},
            {"name":"fluid","at_m":[1.5,0.5,0.5]}],
          "transient":{"flow":"unsteady","scheme":"bdf2","time_step_s":0.5,"steps":4,
            "initial_temperature_k":300,
            "solid_storage":{"temperature_tolerance_k":1e-9,"storage_tolerance_j":1e-9}}
        }"#;
        let path = scratch("exact-paired-storage.json", input);
        let fluid_path = path.with_file_name("exact-paired-fluid.fsmcdpk");
        let solid_path = path.with_file_name("exact-paired-solid.fsmcdpk");
        let fluid = pack_with_caloric(true, 0.0, 350.0, 1.0, 0.04);
        let solid = pack_with_caloric(false, 0.05, 350.0, 1.0, 0.4);
        std::fs::write(&fluid_path, &fluid).unwrap();
        std::fs::write(&solid_path, &solid).unwrap();
        let (code, result, error) = run(&path);
        assert_eq!(code, 0, "{error}");
        let probes = result.get("probes").and_then(J::as_array).unwrap();
        let solid_rise = f(&probes[0], &["temperature_k"]) - 300.0;
        let fluid_rise = f(&probes[1], &["temperature_k"]) - 300.0;
        assert!(solid_rise > fluid_rise && fluid_rise > 0.0);
        let solid_heat = 4.0 * solid_rise + 0.4 * solid_rise * solid_rise;
        let fluid_heat = 2.0 * fluid_rise + 0.02 * fluid_rise * fluid_rise;
        assert!((solid_heat + fluid_heat - 2.0).abs() < 1e-7);
        let histories = result.path(&["transient", "records"]).and_then(J::as_array).unwrap();
        assert_eq!(histories.len(), 4);
        for record in histories {
            assert_eq!(f(record, &["source_energy_j"]), 0.0);
            assert!((f(record, &["boundary_outflow_j"]) + 0.5).abs() < 1e-10);
            assert!((f(record, &["stored_energy_change_j"]) - 0.5).abs() < 1e-8);
            assert!(f(record, &["closure_j"]).abs() <= 1e-8);
        }
        let feedback = result.get("material_feedback").unwrap();
        let caloric = feedback.get("fluid_enthalpy").unwrap();
        assert_eq!(caloric.str_field("basis"), Some("isobaric-cp"));
        assert!(caloric.str_field("caloric_identity").is_some());
        assert_eq!(caloric.get("chart_identity"), Some(&J::Null));
        assert_eq!(caloric.get("maximum_interpolation_error_j_kg"), Some(&J::Null));
        assert_eq!(f(caloric, &["pressure_pa"]), 100000.0);
        assert!(f(caloric, &["energy_solves"]) <= 200.0);
        let solid_records = feedback.path(&["solid_storage", "records"]).and_then(J::as_array).unwrap();
        let reported_solid: f64 = solid_records.iter()
            .map(|r| f(r, &["solid_stored_energy_change_j"])).sum();
        assert!((reported_solid - solid_heat).abs() < 1e-8);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), input);
        assert_eq!(std::fs::read(&fluid_path).unwrap(), fluid);
        assert_eq!(std::fs::read(&solid_path).unwrap(), solid);

        // The combined path retains the existing whole-march solve budget.
        let exhausted = input.replace("\"maximum_energy_solves\":200", "\"maximum_energy_solves\":2");
        let (code, document, error) = run(&scratch("exact-paired-storage-budget.json", &exhausted));
        assert_ne!(code, 0, "{error}");
        assert_eq!(document.str_field("code"), Some("cooling-cht-budget"));
        assert!(document.get("material_feedback").is_none());
    }

    #[test]
    fn compact_junction_and_source_caloric_storage_share_one_physical_heat_ledger() {
        // Three unit voxels: original source solid / authored compact junction /
        // original source liquid. The compact voxel has no source-law material.
        let input = r#"{
          "schema":"frankensim.cooling-cht.v1","size_m":[3,1,1],"voxel_m":1,
          "fluid":{"mode":"temperature-dependent","temperature_axis":"T",
            "pack":"compact-caloric-fluid.fsmcdpk","viscosity":"dynamic",
            "state":[{"name":"T","value":"300 K","kind":"absolute-temperature"},
              {"name":"pressure","value":"100 kPa","kind":"pressure"}]},
          "fluid_enthalpy":{"basis":"isobaric-cp","pressure_axis":"pressure",
            "minimum_temperature_k":290,"maximum_temperature_k":350,"maximum_flux_defect_w":1e-10,
            "transient_controls":{"maximum_passes_per_step":80,"maximum_energy_solves":200,
              "temperature_tolerance_k":1e-9,"maximum_storage_defect_w":1e-9,
              "maximum_energy_closure_j":1e-8,"temperature_relaxation":1}},
          "materials":[{"name":"board","source":{"mode":"temperature-dependent",
            "temperature_axis":"T","storage_temperature_range_k":[290,350],
            "pack":"compact-caloric-solid.fsmcdpk",
            "state":[{"name":"T","value":"300 K","kind":"absolute-temperature"},
              {"name":"pressure","value":"100 kPa","kind":"pressure"}]}}],
          "solids":[{"material":"board","min_m":[0,0,0],"max_m":[1,1,1]}],
          "components":[{"name":"package","min_m":[1,0,0],"max_m":[2,1,1],
            "board_side":"x-","power_w":1,"heat_capacity_j_k":2,
            "junction_to_case_k_w":1,"junction_to_board_k_w":1}],
          "probes":[{"name":"solid","at_m":[0.5,0.5,0.5]},
            {"name":"junction","at_m":[1.5,0.5,0.5]},
            {"name":"fluid","at_m":[2.5,0.5,0.5]}],
          "transient":{"flow":"unsteady","scheme":"bdf2","time_step_s":0.5,"steps":4,
            "initial_temperature_k":300,
            "solid_storage":{"temperature_tolerance_k":1e-9,"storage_tolerance_j":1e-9}}
        }"#;
        let path = scratch("compact-caloric-storage.json", input);
        let fluid_path = path.with_file_name("compact-caloric-fluid.fsmcdpk");
        let solid_path = path.with_file_name("compact-caloric-solid.fsmcdpk");
        let fluid = pack_with_caloric(true, 0.0, 350.0, 1.0, 0.04);
        let solid = pack_with_caloric(false, 0.05, 350.0, 1.0, 0.4);
        std::fs::write(&fluid_path, &fluid).unwrap();
        std::fs::write(&solid_path, &solid).unwrap();
        let (code, result, error) = run(&path);
        assert_eq!(code, 0, "{error}");
        let probes = result.get("probes").and_then(J::as_array).unwrap();
        let solid_rise = f(&probes[0], &["temperature_k"]) - 300.0;
        let junction_rise = f(&probes[1], &["temperature_k"]) - 300.0;
        let fluid_rise = f(&probes[2], &["temperature_k"]) - 300.0;
        assert!(junction_rise > solid_rise && solid_rise > 0.0);
        assert!(junction_rise > fluid_rise && fluid_rise > 0.0);
        let solid_heat = 4.0 * solid_rise + 0.4 * solid_rise * solid_rise;
        let junction_heat = 2.0 * junction_rise;
        let fluid_heat = 2.0 * fluid_rise + 0.02 * fluid_rise * fluid_rise;
        assert!((solid_heat + junction_heat + fluid_heat - 2.0).abs() < 1e-7);
        let records = result.path(&["transient", "records"]).and_then(J::as_array).unwrap();
        assert_eq!(records.len(), 4);
        for record in records {
            assert!((f(record, &["source_energy_j"]) - 0.5).abs() < 1e-12);
            assert!((f(record, &["stored_energy_change_j"]) - 0.5).abs() < 1e-8);
            assert!(f(record, &["closure_j"]).abs() <= 1e-8);
        }
        let feedback = result.get("material_feedback").unwrap();
        assert_eq!(feedback.str_field("solid_coupling"), Some("joint-implicit-endpoint"));
        assert_eq!(f(feedback, &["solid_endpoint", "cells"]), 1.0);
        assert_eq!(f(feedback, &["fluid_endpoint", "cells"]), 1.0);
        assert_eq!(
            result.path(&["material_inputs", "solids"]).and_then(J::as_array).unwrap().len(), 1
        );
        let sources = feedback.path(&["solid_storage", "sources"]).and_then(J::as_array).unwrap();
        assert_eq!(sources.len(), 1);
        assert_eq!(f(&sources[0], &["index"]), 0.0);
        let solid_records = feedback.path(&["solid_storage", "records"]).and_then(J::as_array).unwrap();
        let reported_solid: f64 = solid_records.iter()
            .map(|record| f(record, &["solid_stored_energy_change_j"])).sum();
        assert!((reported_solid - solid_heat).abs() < 1e-8);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), input);
        assert_eq!(std::fs::read(&fluid_path).unwrap(), fluid);
        assert_eq!(std::fs::read(&solid_path).unwrap(), solid);
    }

    #[test]
    fn exact_isobaric_cp_uses_original_steady_sources_and_refuses_ambiguous_ingress() {
        let bytes = pack_with_cp_slope(true, 0.0, 310.0, 0.01);
        let liquid = CALORIC_LIQUID.replace("PACK", "exact-cp-steady.fsmcdpk");
        let policy = r#"{"basis":"isobaric-cp","pressure_axis":"pressure",
            "minimum_temperature_k":300,"maximum_temperature_k":310,"maximum_flux_defect_w":1e-10}"#;
        let input = caloric_channel(&liquid, policy, false);
        let path = scratch("exact-cp-steady.json", &input);
        let pack_path = path.with_file_name("exact-cp-steady.fsmcdpk");
        std::fs::write(&pack_path, &bytes).unwrap();
        let (code, result, error) = run(&path);
        assert_eq!(code, 0, "{error}");
        let caloric = result.path(&["material_feedback", "fluid_enthalpy"]).unwrap();
        assert_eq!(caloric.str_field("basis"), Some("isobaric-cp"));
        assert!(caloric.str_field("caloric_identity").is_some());
        for defect in ["maximum_face_flux_defect_w", "maximum_cell_flux_defect_w"] {
            assert!(f(caloric, &[defect]) <= f(caloric, &["flux_tolerance_w"]));
        }
        assert!(f(&result, &["energy", "balance_relative_residual"]) < 1e-8);
        for (index, rejected) in [
            input.replace(",\"pressure_axis\":\"pressure\"", ""),
            input.replace("\"kind\":\"pressure\"", "\"kind\":\"stress\""),
            input.replace("\"maximum_temperature_k\":310", "\"maximum_temperature_k\":320"),
            input.replace("\"maximum_flux_defect_w\":1e-10",
                "\"maximum_interpolation_error_j_kg\":1e-8,\"maximum_flux_defect_w\":1e-10"),
        ].into_iter().enumerate() {
            let (code, result, error) = run(&scratch(&format!("exact-cp-refusal-{index}.json"), &rejected));
            assert_ne!(code, 0, "{error}");
            assert!(result.get("material_feedback").is_none());
        }
        let gas_policy = policy.replace(",\"pressure_axis\":\"pressure\"", "");
        let gas = caloric_channel(CALORIC_GAS, &gas_policy, false);
        let (code, result, error) = run(&scratch("exact-cp-gas.json", &gas));
        assert_eq!(code, 0, "{error}");
        let caloric = result.path(&["material_feedback", "fluid_enthalpy"]).unwrap();
        assert_eq!(caloric.str_field("basis"), Some("isobaric-cp"));
        assert_eq!(f(caloric, &["pressure_pa"]), 100000.0);
        assert_eq!(std::fs::read(pack_path).unwrap(), bytes);
    }

    #[test]
    fn steady_material_radiation_closes_physical_power_with_both_caloric_modes() {
        for source_enthalpy in [false, true] {
            let name = format!("steady-material-radiation-{source_enthalpy}");
            let (path, original) = prepare(&name, 0.2, 350.0);
            let fluid_path = path.with_file_name(format!("{name}-liquid.fsmcdpk"));
            let solid_path = path.with_file_name(format!("{name}-solid.fsmcdpk"));
            let fluid_bytes = std::fs::read(&fluid_path).unwrap();
            let solid_bytes = std::fs::read(&solid_path).unwrap();
            // With no gravity or flow, this isolates the radiative heat path.
            // The native material tests separately exercise coupled buoyancy.
            let mut input = original
                .replace("\"gravity_m_s2\":[0,-9.81,0]", "\"gravity_m_s2\":[0,0,0]")
                .replace("\"x+\":{\"type\":\"wall\",\"temperature_k\":300}",
                    "\"x+\":{\"type\":\"opening\",\"ambient_k\":300}");
            if source_enthalpy {
                input = input.replacen('{', r#"{"fluid_enthalpy":{
                    "basis":"isobaric-cp","pressure_axis":"pressure",
                    "minimum_temperature_k":290,"maximum_temperature_k":350,
                    "maximum_flux_defect_w":1e-10},"#, 1);
            }
            std::fs::write(&path, &input).unwrap();
            let (code, dark, error) = run(&path);
            assert_eq!(code, 0, "{error}");
            assert_eq!(dark.path(&["material_feedback", "radiation"]), Some(&J::Null));

            let emitting = input
                .replace("\"name\":\"wall\",\"source\"", "\"name\":\"wall\",\"emissivity\":0.8,\"source\"")
                .replacen('{', r#"{"radiation":{"rays_per_face":64,"seed":9,"patch_size":1},"#, 1);
            assert_ne!(emitting, input);
            std::fs::write(&path, &emitting).unwrap();
            let (code, bright, error) = run(&path);
            assert_eq!(code, 0, "{error}");
            assert_eq!(bright.str_field("solver"), Some("fv-simplec-material"));
            assert!(f(&bright, &["max_solid_temperature_k"])
                < f(&dark, &["max_solid_temperature_k"]) - 0.01);
            let radiation = bright.path(&["material_feedback", "radiation"]).unwrap();
            let power = f(radiation, &["radiated_w"]);
            assert!(power > 0.0);
            assert_eq!(power, f(&bright, &["radiation", "radiated_w"]));
            assert!(f(radiation, &["exposed_faces"]) > 0.0);
            assert_eq!(f(radiation, &["exposed_faces"]),
                f(&bright, &["radiation", "exposed_faces"]));
            assert!(f(radiation, &["relative_power_defect"]) <= 1e-10);
            assert!(f(radiation, &["physical_energy_residual_w"]).abs() < 1e-7);
            // The original balance describes the solved tangent system;
            // adding its reported correction recovers physical radiation.
            assert!((f(&bright, &["energy", "sink_outflow_w"])
                + f(radiation, &["net_outflow_correction_w"]) - power).abs() < 1e-7);
            assert_eq!(bright.path(&["material_inputs", "fluid"]),
                dark.path(&["material_inputs", "fluid"]));
            if source_enthalpy {
                assert_eq!(bright.path(&["material_feedback", "fluid_enthalpy"])
                    .unwrap().str_field("basis"), Some("isobaric-cp"));
            }
            assert_eq!(std::fs::read_to_string(&path).unwrap(), emitting);
            assert_eq!(std::fs::read(&fluid_path).unwrap(), fluid_bytes);
            assert_eq!(std::fs::read(&solid_path).unwrap(), solid_bytes);
        }
    }

    #[test]
    fn temperature_dependent_solid_pack_changes_heat_and_actual_liquid_flow() {
        let mut results = Vec::new();
        for (name, slope) in [("evolving-low", 0.0), ("evolving-high", 1.0)] {
            let (path, original) = prepare(name, slope, 350.0);
            let (code, result, error) = run(&path);
            assert_eq!(code, 0, "{error}");
            assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
            assert_eq!(result.str_field("solver"), Some("fv-simplec-material"));
            let input = &result.path(&["material_inputs", "solids"]).unwrap().as_array().unwrap()[0];
            assert_eq!(input.str_field("mode"), Some("temperature-dependent"));
            // Identical reference conductivity: a frozen snapshot cannot pass.
            assert_eq!(input.f64_field("conductivity_w_m_k"), Some(1.0));
            assert!(f(&result, &["energy", "balance_relative_residual"]) < 1e-8);
            assert!(f(&result, &["energy", "boundary_outflow_w"]).abs() < 1e-8);
            assert!(f(&result, &["flow", "max_speed_m_s"]) > 1e-8);
            let feedback = result.get("material_feedback").unwrap();
            for (defect, tolerance) in [
                ("temperature_defect_k", "temperature_tolerance_k"),
                ("transport_relative_defect", "transport_relative_tolerance"),
                ("force_defect_n_m3", "force_tolerance_n_m3"),
            ] {
                assert!(f(feedback, &[defect]) <= f(feedback, &[tolerance]));
            }
            assert_eq!(f(feedback, &["fluid_endpoint", "cells"]), 30.0);
            assert_eq!(f(feedback, &["solid_endpoint", "cells"]), 6.0);
            assert!(f(feedback, &["solid_to_fluid_heat_w"]) > 0.0);
            let endpoint_k = f(feedback, &["solid_endpoint", "maximum_conductivity_w_m_k"]);
            let endpoint_t = f(feedback, &["solid_endpoint", "maximum_temperature_k"]);
            assert!((endpoint_k - (1.0+slope*(endpoint_t-300.0))).abs() < 1e-10);
            results.push(result);
        }
        let heat = |r: &J| f(r, &["material_feedback", "solid_to_fluid_heat_w"]);
        assert!(heat(&results[1]) > heat(&results[0]) * 1.01);
        let speed = |r: &J| f(r, &["flow", "max_speed_m_s"]);
        assert!((speed(&results[1])-speed(&results[0])).abs() > 1e-7);
        assert_ne!(results[0].path(&["material_feedback", "solid_endpoint", "states_identity"]),
            results[1].path(&["material_feedback", "solid_endpoint", "states_identity"]));
        assert_eq!(results[0].path(&["material_inputs", "fluid"]),
            results[1].path(&["material_inputs", "fluid"]));
    }

    #[test]
    fn unsteady_sourced_liquid_exchanges_heat_with_frozen_solid_storage() {
        let (_, scene) = prepare("unsteady-liquid-storage", 0.0, 350.0);
        let input = scene.replace(
            "\"source\":{\"mode\":\"temperature-dependent\",\"temperature_axis\":\"T\"",
            "\"source\":{\"mode\":\"frozen\"",
        ).replacen('{', r#"{"transient":{"flow":"unsteady","time_step_s":0.02,
            "steps":4,"initial_temperature_k":300,
            "inner_iterations":2000,"inner_tolerance":1e-9},"#, 1);
        let path = scratch("unsteady-liquid-storage.json", &input);
        let (code, result, error) = run(&path);
        assert_eq!(code, 0, "{error}");
        assert_eq!(result.str_field("solver"), Some("fv-simplec-unsteady-material"));
        assert!(f(&result, &["transient", "final_max_solid_temperature_k"]) > 300.0);
        assert!(f(&result, &["transient", "worst_step_closure_j"]) < 1e-7);
        assert!(f(&result, &["flow", "final_kinetic_energy_j"]) > 0.0);
        let feedback = result.get("material_feedback").unwrap();
        assert_eq!(f(feedback, &["fluid_endpoint", "cells"]), 30.0);
        assert!(f(feedback, &["fluid_endpoint", "maximum_temperature_k"]) > 300.0);
        let solid = &result.path(&["material_inputs", "solids"]).unwrap()
            .as_array().unwrap()[0];
        assert_eq!(solid.str_field("mode"), Some("frozen"));
        assert_eq!(f(solid, &["density_kg_m3"]) * f(solid, &["specific_heat_j_kg_k"]), 4.0);
        assert_eq!(std::fs::read_to_string(path).unwrap(), input);
    }

    #[test]
    fn evolving_solid_and_fluid_sgs_preserve_source_storage_and_export_local_cp_heat() {
        for caloric in [false, true] {
            let name = format!("material-solid-sgs-{caloric}");
            let (path, scene) = prepare(&name, 0.01, 350.0);
            // Source Cp is exactly 2 + 0.002 (T - 300) above the reference.
            // It must affect modeled heat diffusion only on the source-h(T) path.
            std::fs::write(
                path.with_file_name(format!("{name}-liquid.fsmcdpk")),
                pack_with_cp_slope(true, 0.0, 350.0, 0.002),
            )
            .unwrap();
            let mut input = scene.replace(
                "\"source\":{\"mode\":\"temperature-dependent\",",
                "\"source\":{\"mode\":\"temperature-dependent\",\"storage_temperature_range_k\":[290,350],",
            ).replace("\"solver\":{", r#""solver":{"turbulent_prandtl":0.7,"sgs":{
                "model":"smagorinsky","coefficient":0.17,"filter_width_factor":1,
                "maximum_eddy_to_molecular":50,"usage":"exploration"},"#)
             .replacen('{', &format!(r#"{{"output":{{"vtk":"{name}.vtr"}},
                "transient":{{"flow":"unsteady","time_step_s":0.02,"steps":4,
                "initial_temperature_k":300,"inner_iterations":2000,"inner_tolerance":1e-9}},"#), 1);
            if caloric {
                let policy = CALORIC_POLICY.replacen(
                    '{',
                    r#"{"transient_controls":{
                  "maximum_passes_per_step":80,"maximum_energy_solves":400,
                  "temperature_tolerance_k":1e-9,"maximum_storage_defect_w":1e-9,
                  "maximum_energy_closure_j":1e-8,"temperature_relaxation":1},"#,
                    1,
                );
                input = input.replacen('{', &format!(r#"{{"fluid_enthalpy":{policy},"#), 1);
            }
            std::fs::write(&path, &input).unwrap();
            let (code, result, error) = run(&path);
            assert_eq!(code, 0, "{error}");
            assert_eq!(
                result.str_field("solver"),
                Some("fv-simplec-unsteady-material-sgs")
            );
            let feedback = result.get("material_feedback").unwrap();
            assert_eq!(
                feedback
                    .path(&["solid_storage", "records"])
                    .and_then(J::as_array)
                    .unwrap()
                    .len(),
                4
            );
            assert!(f(&result, &["flow", "sgs", "final_max_eddy_viscosity_m2_s"]) > 0.0);
            assert!(f(&result, &["transient", "worst_step_closure_j"]) < 1e-7);
            let vtk = std::fs::read_to_string(result.str_field("vtk").unwrap()).unwrap();
            let field = |name: &str| -> Vec<f64> {
                vtk.split(&format!("Name=\"{name}\""))
                    .nth(1)
                    .unwrap()
                    .split('>')
                    .nth(1)
                    .unwrap()
                    .split('<')
                    .next()
                    .unwrap()
                    .split_whitespace()
                    .map(|x| x.parse().unwrap())
                    .collect()
            };
            let temperature = field("temperature_k");
            let eddy = field("eddy_viscosity_m2_s");
            let conductivity = field("turbulent_conductivity_w_m_k");
            let mut nonzero = 0;
            for ((t, nu), k) in temperature.iter().zip(&eddy).zip(&conductivity) {
                let cp = if caloric {
                    2.0 + 0.002 * (t - 300.0)
                } else {
                    2.0
                };
                assert!((k - cp * nu / 0.7).abs() <= 1e-10 * (1.0 + k.abs()));
                if *k > 0.0 {
                    nonzero += 1;
                }
            }
            assert!(nonzero > 0);
            let maximum = conductivity.into_iter().fold(0.0_f64, f64::max);
            assert!(
                (maximum
                    - f(
                        &result,
                        &["flow", "sgs", "final_max_turbulent_conductivity_w_m_k"]
                    ))
                .abs()
                    < 1e-10
            );
            assert_eq!(std::fs::read_to_string(path).unwrap(), input);
        }
    }

    #[test]
    fn unsteady_solid_storage_integrates_original_capacity_instead_of_freezing_cp() {
        // One nearly insulated unit-volume solid, rho_ref=2 kg/m3, heated by
        // 1 W for 2 s. Its sourced Cp is 2 + slope*(T-300), so the independent
        // energy integral is 4*dT + slope*dT^2 = 2 J. The adjacent fluid's
        // conductivity is 1e-12 W/(m K); its exchange is below 1e-10 J here.
        for (index, capacity_slope) in [0.0, 0.4].into_iter().enumerate() {
            let liquid = format!("integrated-storage-{index}-liquid.fsmcdpk");
            let solid = format!("integrated-storage-{index}-solid.fsmcdpk");
            let input = format!(r#"{{
              "schema":"frankensim.cooling-cht.v1","size_m":[2,1,1],"voxel_m":1,
              "fluid":{{"mode":"temperature-dependent","temperature_axis":"T",
                "pack":"{liquid}","viscosity":"dynamic",
                "state":[{{"name":"T","value":"300 K","kind":"absolute-temperature"}},
                  {{"name":"pressure","value":"100 kPa","kind":"pressure"}}]}},
              "materials":[{{"name":"body","source":{{"mode":"temperature-dependent",
                "temperature_axis":"T","storage_temperature_range_k":[290,350],
                "pack":"{solid}",
                "state":[{{"name":"T","value":"300 K","kind":"absolute-temperature"}},
                  {{"name":"pressure","value":"100 kPa","kind":"pressure"}}]}}}}],
              "solids":[{{"material":"body","min_m":[0,0,0],"max_m":[1,1,1]}}],
              "sources":[{{"name":"heater","power_w":1,"min_m":[0,0,0],"max_m":[1,1,1]}}],
              "transient":{{"flow":"unsteady","time_step_s":0.5,"steps":4,
                "initial_temperature_k":300,
                "solid_storage":{{"temperature_tolerance_k":1e-10,
                  "conductivity_relative_tolerance":1e-10,"storage_tolerance_j":1e-10}}}}
            }}"#);
            let path = scratch(&format!("integrated-storage-{index}.json"), &input);
            let base = path.parent().unwrap();
            std::fs::write(base.join(liquid), pack_with_caloric(true, 0.0, 350.0, 1e-12, 0.0)).unwrap();
            std::fs::write(base.join(solid), pack_with_caloric(false, 0.0, 350.0, 1e-12, capacity_slope)).unwrap();
            let (code, result, error) = run(&path);
            assert_eq!(code, 0, "{error}");
            let rise = 4.0 / (4.0 + (16.0_f64 + 8.0 * capacity_slope).sqrt());
            let actual = f(&result, &["transient", "final_max_solid_temperature_k"]);
            assert!((actual - (300.0 + rise)).abs() < 1e-8, "{actual}, {rise}");
            assert!(f(&result, &["transient", "worst_step_closure_j"]) < 1e-8);
            let feedback = result.get("material_feedback").unwrap();
            assert_eq!(feedback.str_field("solid_coupling"), Some("implicit-endpoint"));
            assert_eq!(f(feedback, &["solid_endpoint", "cells"]), 1.0);
            let storage = feedback.get("solid_storage").unwrap();
            assert_eq!(storage.str_field("model"), Some("fixed-reference-mass-integral-cp"));
            let records = storage.get("records").unwrap().as_array().unwrap();
            assert_eq!(records.len(), 4);
            let heat: f64 = records.iter().map(|r| f(r, &["solid_stored_energy_change_j"])).sum();
            assert!((heat - 2.0).abs() < 1e-8, "{heat}");
            for record in records {
                assert!(f(record, &["storage_defect_j"]) <= 1e-10);
                assert!(f(record, &["temperature_defect_k"]) <= 1e-10);
            }
            assert_eq!(std::fs::read_to_string(path).unwrap(), input);
        }
    }

    #[test]
    fn evolving_solid_caloric_data_changes_heat_transfer_and_actual_buoyant_motion() {
        let mut answers = Vec::new();
        for (index, capacity_slope) in [0.0, 0.4].into_iter().enumerate() {
            let name = format!("unsteady-evolving-storage-{index}");
            let (path, scene) = prepare(&name, 0.02, 350.0);
            std::fs::write(path.parent().unwrap().join(format!("{name}-solid.fsmcdpk")),
                pack_with_caloric(false, 0.02, 350.0, 1.0, capacity_slope)).unwrap();
            let input = scene.replace("\"source\":{\"mode\":\"temperature-dependent\",",
                "\"source\":{\"mode\":\"temperature-dependent\",\"storage_temperature_range_k\":[290,350],")
                .replacen('{', r#"{"transient":{"flow":"unsteady","time_step_s":0.02,
                    "steps":4,"initial_temperature_k":300,
                    "inner_iterations":2000,"inner_tolerance":1e-9},"#, 1);
            std::fs::write(&path, &input).unwrap();
            let (code, result, error) = run(&path);
            assert_eq!(code, 0, "{error}");
            let original = &result.path(&["material_inputs", "solids"]).unwrap().as_array().unwrap()[0];
            assert_eq!(f(original, &["specific_heat_j_kg_k"]), 2.0);
            assert!(f(&result, &["flow", "final_kinetic_energy_j"]) > 0.0);
            assert!(f(&result, &["transient", "worst_step_closure_j"]) < 1e-7);
            assert_eq!(f(&result, &["material_feedback", "solid_endpoint", "cells"]), 6.0);
            assert_eq!(std::fs::read_to_string(path).unwrap(), input);
            answers.push(result);
        }
        assert!(f(&answers[1], &["transient", "final_max_solid_temperature_k"])
            < f(&answers[0], &["transient", "final_max_solid_temperature_k"]));
        assert_ne!(answers[0].path(&["flow", "final_kinetic_energy_j"]),
            answers[1].path(&["flow", "final_kinetic_energy_j"]));
        assert_eq!(answers[0].path(&["material_inputs", "fluid"]),
            answers[1].path(&["material_inputs", "fluid"]));
    }

    #[test]
    fn evolving_solid_storage_refuses_incomplete_sources_and_failed_endpoints_atomically() {
        let (path, scene) = prepare("unsteady-storage-refusals", 0.02, 350.0);
        std::fs::write(path.parent().unwrap().join("unsteady-storage-refusals-solid.fsmcdpk"),
            pack_with_caloric(false, 0.02, 350.0, 1.0, 0.4)).unwrap();
        let input = scene.replace("\"source\":{\"mode\":\"temperature-dependent\",",
            "\"source\":{\"mode\":\"temperature-dependent\",\"storage_temperature_range_k\":[290,350],")
            .replacen('{', r#"{"transient":{"flow":"unsteady","time_step_s":0.5,
                "steps":2,"initial_temperature_k":300,
                "inner_iterations":2000,"inner_tolerance":1e-9},"#, 1);
        for (index, refused) in [
            input.replace("\"storage_temperature_range_k\":[290,350],", ""),
            input.replace("[290,350]", "[301,350]"),
            input.replace("[290,350]", "[290,360]"),
            input.replace("[290,350]", "[290,300.01]"),
            input.replace("\"steps\":2", "\"steps\":2,\"solid_storage\":{\"maximum_iterations\":1}"),
            input.replace("\"steps\":2", "\"steps\":2,\"solid_storage\":{\"storage_tolerance_j\":0}"),
            input.replace("\"source\":{\"mode\":\"temperature-dependent\",\"storage_temperature_range_k\":[290,350],\"temperature_axis\":\"T\",",
                "\"source\":{\"mode\":\"frozen\",\"storage_temperature_range_k\":[290,350],"),
        ].into_iter().enumerate() {
            let candidate = scratch(&format!("unsteady-solid-storage-refusal-{index}.json"), &refused);
            let (code, result, error) = run(&candidate);
            assert_ne!(code, 0, "{index}: unexpectedly accepted {refused}");
            assert!(!error.is_empty());
            assert!(result.get("material_feedback").is_none());
            assert!(result.get("transient").is_none());
            assert_eq!(std::fs::read_to_string(candidate).unwrap(), refused);
        }
    }

    #[test]
    fn temperature_dependent_mode_refuses_conflicting_physics_and_unsupported_endpoints() {
        let (_, scene) = prepare("evolving-refusals", 1.0, 350.0);
        let insert = |field: &str| scene.replacen('{', &format!("{{{field},"), 1);
        for (index, (input, reason)) in [
            (insert("\"expansion_per_k\":0.001"), "density owns buoyancy"),
            (insert("\"reference_temperature_k\":301"), "conflicts with the original fluid"),
            (insert("\"transient\":{}"), "storage_temperature_range_k"),
            (scene.replace("\"tolerance\":1e-10", "\"tolerance\":1e-10,\"turbulence\":\"lvel\""), "requires laminar"),
            (scene.replacen("\"mode\":\"temperature-dependent\",\"temperature_axis\":\"T\"",
                "\"mode\":\"frozen\"", 1), "requires a source-backed fluid"),
            (scene.replace("\"source\":{\"mode\":\"temperature-dependent\",\"temperature_axis\":\"T\"",
                "\"source\":{\"mode\":\"frozen\""), "every solid material"),
            (scene.replace("\"temperature_axis\":\"T\"", "\"temperature_axis\":\"pressure\""), "absolute-temperature"),
        ].into_iter().enumerate() {
            let path = scratch(&format!("evolving-refusal-{index}.json"), &input);
            let (code, result, error) = run(&path);
            assert_ne!(code, 0, "unexpected acceptance: {input}");
            assert!(error.contains(reason), "{error}");
            assert!(result.get("material_feedback").is_none());
            assert_eq!(std::fs::read_to_string(path).unwrap(), input);
        }
        let gas = DUCT.replacen('{', r#"{"fluid":{"mode":"temperature-dependent","temperature_axis":"T","gas":"300 100000 0"},"#, 1);
        assert!(
            run(&scratch("evolving-gas-refusal.json", &gas))
                .2
                .contains("unsupported material-source field")
        );
        // Reference T=300 K is supported, but the actual warmed wall is not.
        let (path, original) = prepare("evolving-endpoint-refusal", 0.01, 301.0);
        let (code, result, error) = run(&path);
        assert_ne!(code, 0);
        assert!(error.contains("SolidMaterial"), "{error}");
        assert!(result.get("material_feedback").is_none());
        assert_eq!(std::fs::read_to_string(path).unwrap(), original);
    }
}

#[test]
fn temperature_dependent_atmosphere_drives_real_buoyant_flow_and_local_transport() {
    let scene = |gas: &str, gravity: f64| {
        format!(
            r#"{{
        "schema":"frankensim.cooling-cht.v1",
        "size_m":[0.01,0.01,0.0016666666666666668], "voxel_m":0.0016666666666666668,
        "fluid":{{"mode":"temperature-dependent","gas":"{gas}"}},
        "faces":{{"x-":{{"type":"wall","temperature_k":310}},
            "x+":{{"type":"wall","temperature_k":300}},
            "z-":{{"type":"symmetry"}},"z+":{{"type":"symmetry"}}}},
        "gravity_m_s2":[0,{gravity},0], "solver":{{"tolerance":1e-8}}
    }}"#
        )
    };
    let mut speeds = Vec::new();
    for (index, gas, gravity) in [
        (0, "300 100000 0", -9.81),
        (1, "mixture 300 100000 mole 1 He 1", -9.81),
        (2, "300 100000 0", 0.0),
    ] {
        let (code, result, error) = run(&scratch(
            &format!("evolving-atmosphere-{index}.json"),
            &scene(gas, gravity),
        ));
        assert_eq!(code, 0, "{error}");
        assert_eq!(result.str_field("solver"), Some("fv-simplec-material"));
        assert_eq!(
            result
                .path(&["material_inputs", "fluid", "source"])
                .unwrap()
                .str_field("mode"),
            Some("temperature-dependent")
        );
        let endpoint = result
            .path(&["material_feedback", "fluid_endpoint"])
            .unwrap();
        assert_eq!(endpoint.str_field("kind"), Some("gas"));
        let rho0 = f(&result, &["material_inputs", "fluid", "density_kg_m3"]);
        let hot = f(endpoint, &["maximum_temperature_k"]);
        assert!(hot > 300.0);
        assert!((f(endpoint, &["minimum_density_kg_m3"]) / rho0 - 300.0 / hot).abs() < 1e-12);
        assert!(
            f(endpoint, &["maximum_conductivity_w_m_k"])
                > f(endpoint, &["minimum_conductivity_w_m_k"])
        );
        assert!(f(&result, &["energy", "balance_relative_residual"]) < 1e-7);
        speeds.push(f(&result, &["flow", "max_speed_m_s"]));
    }
    assert!(speeds[0] > 1e-7 && speeds[1] > 1e-8);
    assert!((speeds[0] - speeds[1]).abs() > 1e-7);
    assert_eq!(speeds[2], 0.0);

    let excessive = scene("300 100000 0", -9.81).replace("310}", "360}");
    let (code, result, error) = run(&scratch("evolving-gas-density-refusal.json", &excessive));
    assert_ne!(code, 0);
    assert!(
        error.contains("Boussinesq density relative departure"),
        "{error}"
    );
    assert!(result.get("material_feedback").is_none());
}


fn unsteady_material_atmosphere(gas: &str, gravity: f64) -> String {
    format!(r#"{{
      "schema":"frankensim.cooling-cht.v1",
      "size_m":[0.01,0.01,0.0016666666666666668],
      "voxel_m":0.0016666666666666668,
      "fluid":{{"mode":"temperature-dependent","gas":"{gas}"}},
      "faces":{{
        "x-":{{"type":"wall","temperature_k":307}},
        "x+":{{"type":"wall","temperature_k":300}},
        "z-":{{"type":"symmetry"}},"z+":{{"type":"symmetry"}}
      }},
      "gravity_m_s2":[0,{gravity},0],
      "transient":{{"time_step_s":0.025,"steps":4,"flow":"unsteady",
        "scheme":"bdf2","initial_temperature_k":300,
        "inner_iterations":2000,"inner_tolerance":1e-9}},
      "solver":{{"tolerance":1e-9}}
    }}"#)
}

#[test]
fn evolving_atmosphere_advances_native_buoyancy_and_retains_both_source_epochs() {
    let mut kinetic = Vec::new();
    for (index, gas, gravity) in [
        (0, "300 100000 0.5", -9.81),
        (1, "mixture 300 100000 mole 1 He 1", -9.81),
        (2, "300 100000 0.5", 0.0),
    ] {
        let input = unsteady_material_atmosphere(gas, gravity);
        let path = scratch(&format!("unsteady-material-atmosphere-{index}.json"), &input);
        let (code, result, error) = run(&path);
        assert_eq!(code, 0, "{error}");
        assert_eq!(result.str_field("solver"), Some("fv-simplec-unsteady-material"));
        assert_eq!(f(&result, &["transient", "steps"]), 4.0);
        assert!(f(&result, &["transient", "worst_step_closure_j"]) < 1e-7);
        let feedback = result.get("material_feedback").unwrap();
        assert_eq!(feedback.str_field("coupling"), Some("explicit-first-order"));
        assert!((f(feedback, &["applied_time_s"]) - 0.075).abs() < 1e-14);
        assert!((f(feedback, &["endpoint_time_s"]) - 0.1).abs() < 1e-14);
        let applied = feedback.get("fluid_applied").unwrap();
        let endpoint = feedback.get("fluid_endpoint").unwrap();
        assert_eq!(f(endpoint, &["cells"]), 36.0);
        assert_ne!(applied.get("samples_identity"), endpoint.get("samples_identity"));
        let rho0 = f(&result, &["material_inputs", "fluid", "density_kg_m3"]);
        let hot = f(endpoint, &["maximum_temperature_k"]);
        assert!(hot > 300.0 && hot < 307.0);
        assert!((f(endpoint, &["minimum_density_kg_m3"]) / rho0 - 300.0 / hot).abs() < 1e-12);
        assert!(f(endpoint, &["maximum_conductivity_w_m_k"])
            > f(endpoint, &["minimum_conductivity_w_m_k"]));
        kinetic.push(f(&result, &["flow", "final_kinetic_energy_j"]));
        assert_eq!(std::fs::read_to_string(path).unwrap(), input);
    }
    assert!(kinetic[0] > 0.0 && kinetic[1] > 0.0);
    assert_ne!(kinetic[0], kinetic[1]);
    assert_eq!(kinetic[2], 0.0);
}

#[test]
fn unsteady_material_boundaries_refuse_without_publishing_a_partial_march() {
    let scene = unsteady_material_atmosphere("300 100000 0", -9.81);
    for (index, (input, reason)) in [
        (
            scene.replace("\"temperature_k\":307", "\"temperature_k\":360")
                .replace("\"time_step_s\":0.025", "\"time_step_s\":0.5"),
            "Boussinesq density relative departure",
        ),
        (
            scene.replace("\"initial_temperature_k\":300", "\"initial_temperature_k\":330"),
            "Boussinesq density relative departure",
        ),
        (
            scene
                .replace(",\"flow\":\"unsteady\"", "")
                .replace("\"scheme\":\"bdf2\",", "")
                .replace(
                    ",\n        \"inner_iterations\":2000,\"inner_tolerance\":1e-9",
                    "",
                ),
            "requires flow",
        ),
        (
            scene.replace("\"flow\":\"unsteady\"", "\"flow\":\"unsteady\",\"energy\":\"steady-on-mean-flow\""),
            "requires flow",
        ),
        (
            scene.replacen('{', "{\"expansion_per_k\":0.001,", 1),
            "density owns buoyancy",
        ),
        (
            scene.replacen('{', r#"{
                "materials":[{"name":"plate","conductivity_w_m_k":1,
                    "volumetric_heat_capacity_j_m3_k":1000,
                    "conductivity_table":[[300,1],[307,2]]}],
                "solids":[{"material":"plate","min_m":[0,0,0],
                    "max_m":[0.01,0.0016666666666666668,0.0016666666666666668]}],"#, 1),
            "fixed solid conductivity",
        ),
    ].into_iter().enumerate() {
        let path = scratch(&format!("unsteady-material-refusal-{index}.json"), &input);
        let (code, result, error) = run(&path);
        assert_ne!(code, 0, "{index}");
        assert!(error.contains(reason), "{index}: {error}");
        assert!(result.get("material_feedback").is_none());
        assert!(result.get("transient").is_none());
        assert_eq!(std::fs::read_to_string(path).unwrap(), input);
    }
}

const CORNER_PLATE: &str = r#"{
 "schema": "frankensim.cooling-cht.v1",
 "size_m": [0.008, 0.008, 0.004], "voxel_m": 0.002,
 "fluid": {"density_kg_m3": 1.0, "specific_heat_j_kg_k": 1000.0,
           "conductivity_w_m_k": 1e-12, "kinematic_viscosity_m2_s": 1e-5},
 "materials": [{"name": "plate", "conductivity_w_m_k": 10.0}],
 "solids": [{"material": "plate", "min_m": [0.0, 0.0, 0.0], "max_m": [0.008, 0.008, 0.002]}],
 "sources": [{"name": "corner", "power_w": 0.05, "min_m": [0.006, 0.006, 0.0], "max_m": [0.008, 0.008, 0.002]}],
 "faces": {"x-": {"type": "wall", "temperature_k": 300.0}},
 "grid_convergence": {"splits": [1, 2, 3]}
}"#;

#[test]
fn grid_convergence_reports_the_observed_order_and_band() {
    // A plate heated in the corner farthest from its cold edge (the air
    // above it insulating): pure conduction, so the three grids (4, 8 and
    // 12 cells across) converge monotonically at second order and the
    // fine answer carries a GCI band that contains the extrapolation
    // (measured: 303.4112, 303.4496, 303.4576 K; order 1.80; extrapolated
    // 303.4650 K; GCI 0.0093 K).
    let (code, result, stderr) = run(&scratch("convergence.json", CORNER_PLATE));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(
        result.str_field("schema"),
        Some("frankensim.cooling-cht.convergence.v1")
    );
    let levels = result.get("levels").and_then(J::as_array).unwrap();
    let cells: Vec<f64> = levels
        .iter()
        .map(|l| l.path(&["cells"]).and_then(J::as_f64).unwrap())
        .collect();
    assert_eq!(cells, [32.0, 256.0, 864.0]);
    let quantities = result.get("quantities").and_then(J::as_array).unwrap();
    let hottest = quantities
        .iter()
        .find(|q| q.str_field("name") == Some("max_solid_temperature_k"))
        .unwrap();
    let values: Vec<f64> = hottest
        .path(&["values"])
        .and_then(J::as_array)
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let order = f(hottest, &["observed_order"]);
    let extrapolated = f(hottest, &["extrapolated"]);
    let gci = f(hottest, &["gci"]);
    eprintln!("values {values:?} order {order} extrapolated {extrapolated} gci {gci}");
    assert_eq!(hottest.str_field("convergence"), Some("monotone"));
    assert!((order - 2.0).abs() < 0.3, "observed order {order}");
    assert!(
        (extrapolated - values[2]).abs() < gci,
        "{extrapolated} {gci}"
    );
    // The fine level's own result rides along, and is the third value.
    assert_eq!(
        f(&result, &["fine_result", "max_solid_temperature_k"]),
        values[2]
    );
    assert!(
        quantities
            .iter()
            .any(|q| q.str_field("name") == Some("source:corner"))
    );
    // Malformed splits and a study alongside refuse.
    for (name, scene) in [
        (
            "splits-order.json",
            CORNER_PLATE.replace("[1, 2, 3]", "[2, 1, 3]"),
        ),
        (
            "splits-count.json",
            CORNER_PLATE.replace("[1, 2, 3]", "[1, 2]"),
        ),
        (
            "with-study.json",
            CORNER_PLATE.replace(
                r#""grid_convergence""#,
                r#""study": {"parameters": [{"name": "p", "path": ["sources", 0, "power_w"], "values": [0.05]}], "objective": {"minimize": "max_solid_temperature_k"}}, "grid_convergence""#,
            ),
        ),
    ] {
        let (code, diagnostic, _) = run(&scratch(name, &scene));
        assert_eq!(code, 4, "{name}");
        assert!(diagnostic.str_field("message").is_some());
    }
}

#[test]
fn forced_convection_scene_closes_energy_through_the_binary() {
    let (code, result, stderr) = run(&scratch("duct.json", DUCT));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(result.str_field("status"), Some("completed"));
    assert_eq!(result.str_field("solver"), Some("fv-simplec"));
    // Adiabatic duct walls: every watt leaves through the open faces, almost
    // all by advection (a little diffuses back out of the Dirichlet inlet).
    let power = f(&result, &["energy", "source_w"]);
    assert!((power - 0.1).abs() < 1e-12);
    let leaving = f(&result, &["energy", "boundary_outflow_w"]);
    assert!(
        (leaving - power).abs() < 1e-9 * power,
        "{leaving} vs {power}"
    );
    let advected = f(&result, &["energy", "advective_outflow_w"]);
    assert!(
        advected > 0.999 * power && advected <= leaving,
        "{advected}"
    );
    assert!(f(&result, &["energy", "balance_relative_residual"]) < 1e-9);
    let (inflow, outflow) = (
        f(&result, &["flow", "inflow_m3_s"]),
        f(&result, &["flow", "outflow_m3_s"]),
    );
    assert!((inflow - 0.1 * 16e-6).abs() < 1e-15, "{inflow}");
    assert!((outflow - inflow).abs() < 1e-12 * inflow);
    let hottest = f(&result, &["max_solid_temperature_k"]);
    assert!(hottest > 300.0, "{hottest}");
    let sources = result.get("sources").and_then(J::as_array).unwrap();
    assert_eq!(sources[0].path(&["cells"]).and_then(J::as_f64), Some(16.0));
}

#[test]
fn natural_convection_scene_draws_air_through_its_openings() {
    let scene = r#"{
 "schema": "frankensim.cooling-cht.v1",
 "size_m": [0.004, 0.004, 0.016], "voxel_m": 0.001,
 "faces": {
  "x-": {"type": "wall", "temperature_k": 320.0},
  "z-": {"type": "opening", "ambient_k": 300.0},
  "z+": {"type": "opening", "ambient_k": 300.0}
 },
 "gravity_m_s2": [0.0, 0.0, -9.81],
 "solver": {"tolerance": 1e-7}
}"#;
    let (code, result, stderr) = run(&scratch("chimney.json", scene));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(result.str_field("solver"), Some("fv-simplec-boussinesq"));
    let outflow = f(&result, &["flow", "outflow_m3_s"]);
    assert!(outflow > 0.0, "a heated wall must draw air upward");
    assert!((f(&result, &["flow", "inflow_m3_s"]) - outflow).abs() < 1e-12 * outflow);
    assert!(f(&result, &["energy", "balance_relative_residual"]) < 1e-9);
    // The heated wall's heat leaves by advection through the top opening.
    assert!(f(&result, &["energy", "advective_outflow_w"]) > 0.0);
}

#[test]
fn graded_grid_refines_the_block_and_closes_energy() {
    // The duct on a graded grid (0.5 mm around the block and near the
    // floor, 1 mm elsewhere): it solves, reports the grid as graded,
    // carries the declared inflow, closes energy, and lands near the
    // uniform 1 mm answer.
    let graded = DUCT.replace(
        r#""size_m": [0.012, 0.004, 0.004], "voxel_m": 0.001,"#,
        r#""grid": {
  "x": [{"to_m": 0.003, "voxel_m": 0.001}, {"to_m": 0.009, "voxel_m": 0.0005}, {"to_m": 0.012, "voxel_m": 0.001}],
  "y": [{"to_m": 0.003, "voxel_m": 0.0005}, {"to_m": 0.004, "voxel_m": 0.001}],
  "z": [{"to_m": 0.004, "voxel_m": 0.001}]},"#,
    );
    assert_ne!(graded, DUCT);
    let (code, uniform, stderr) = run(&scratch("duct-uniform-ref.json", DUCT));
    assert_eq!(code, 0, "{stderr}");
    let (code, result, stderr) = run(&scratch("duct-graded.json", &graded));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(result.get("graded"), Some(&J::Bool(true)));
    assert_eq!(uniform.get("graded"), Some(&J::Bool(false)));
    assert!((f(&result, &["flow", "inflow_m3_s"]) - 0.1 * 16e-6).abs() < 1e-15);
    assert!(f(&result, &["energy", "balance_relative_residual"]) < 1e-9);
    assert!((f(&result, &["energy", "source_w"]) - 0.1).abs() < 1e-12);
    let (a, b) = (
        f(&uniform, &["max_solid_temperature_k"]),
        f(&result, &["max_solid_temperature_k"]),
    );
    assert!(
        (a - b).abs() < 0.25 * (a - 300.0),
        "uniform {a} vs graded {b}"
    );
    // The refine-box form: 1 mm coarse, 0.5 mm in the block's slabs
    // (x 3..9 mm, y 0..3 mm, all of z): 18 x 7 x 8 cells.
    let refined = DUCT.replace(
        r#""voxel_m": 0.001,"#,
        r#""grid": {"voxel_m": 0.001, "refine": [
   {"min_m": [0.003, 0.0, 0.0], "max_m": [0.009, 0.003, 0.004], "voxel_m": 0.0005}]},"#,
    );
    assert_ne!(refined, DUCT);
    let (code, result, stderr) = run(&scratch("duct-refined.json", &refined));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(result.path(&["cells"]).and_then(J::as_f64), Some(1008.0));
    assert!(f(&result, &["energy", "balance_relative_residual"]) < 1e-9);
    // Both spacing declarations at once refuse.
    let both = graded.replace(r#""grid": {"#, r#""voxel_m": 0.001, "grid": {"#);
    let (code, diagnostic, _) = run(&scratch("duct-both.json", &both));
    assert_eq!(code, 4, "{diagnostic:?}");
}

#[test]
fn probes_and_vtk_export_report_the_fields() {
    // A probe in the heated block and one in the inlet air, and the fields
    // written as a VTK rectilinear grid next to the scene.
    let scene = DUCT.replace(
        r#""solver": {"tolerance": 1e-8}"#,
        r#""solver": {"tolerance": 1e-8},
 "probes": [{"name": "chip", "at_m": [0.006, 0.0005, 0.002]},
            {"name": "inlet-air", "at_m": [0.0005, 0.003, 0.002]}],
 "output": {"vtk": "duct-fields.vtr"}"#,
    );
    assert_ne!(scene, DUCT);
    let path = scratch("duct-probes.json", &scene);
    let (code, result, stderr) = run(&path);
    assert_eq!(code, 0, "{stderr}");
    let probes = result.get("probes").and_then(J::as_array).unwrap();
    assert_eq!(probes.len(), 2);
    assert_eq!(probes[0].get("solid"), Some(&J::Bool(true)));
    assert_eq!(probes[1].get("solid"), Some(&J::Bool(false)));
    let chip = probes[0]
        .path(&["temperature_k"])
        .and_then(J::as_f64)
        .unwrap();
    let air = probes[1]
        .path(&["temperature_k"])
        .and_then(J::as_f64)
        .unwrap();
    assert!(chip > air && air >= 300.0 - 1e-9, "{chip} {air}");
    let inflow_speed = probes[1]
        .path(&["velocity_m_s"])
        .and_then(J::as_array)
        .unwrap()[0]
        .as_f64()
        .unwrap();
    assert!(inflow_speed > 0.0);
    let vtk = std::fs::read_to_string(path.with_file_name("duct-fields.vtr")).unwrap();
    assert!(vtk.contains("<RectilinearGrid WholeExtent=\"0 12 0 4 0 4\">"));
    for name in ["temperature_k", "velocity_m_s", "pressure_pa", "material"] {
        assert!(vtk.contains(&format!("Name=\"{name}\"")), "{name}");
    }
    // 192 cells of temperature after its header line.
    let block: Vec<&str> = vtk
        .split("Name=\"temperature_k\" format=\"ascii\">\n")
        .nth(1)
        .unwrap()
        .split("</DataArray>")
        .next()
        .unwrap()
        .lines()
        .collect();
    assert_eq!(block.len(), 192);
}

#[test]
fn falling_conductivity_table_runs_the_chip_hotter() {
    // An aluminium whose conductivity falls steeply with temperature runs
    // hotter than the constant-k part, and the energy still closes.
    let table = DUCT.replace(
        r#""conductivity_w_m_k": 167.0}"#,
        r#""conductivity_w_m_k": 167.0, "conductivity_table": [[300.0, 167.0], [400.0, 0.5]]}"#,
    );
    assert_ne!(table, DUCT);
    let (code, constant, stderr) = run(&scratch("duct-k-constant.json", DUCT));
    assert_eq!(code, 0, "{stderr}");
    let (code, varying, stderr) = run(&scratch("duct-k-table.json", &table));
    assert_eq!(code, 0, "{stderr}");
    let (a, b) = (
        f(&constant, &["max_solid_temperature_k"]),
        f(&varying, &["max_solid_temperature_k"]),
    );
    assert!(b > a, "constant {a} vs k(T) {b}");
    assert!(f(&varying, &["energy", "balance_relative_residual"]) < 1e-9);
}

#[test]
fn malformed_scenes_refuse_with_structured_codes() {
    let cases = [
        (DUCT.replace("cooling-cht.v1", "cooling-cht.v9"), "schema"),
        (
            DUCT.replace("[0.012, 0.004", "[0.0125, 0.004"),
            "whole number",
        ),
        (
            DUCT.replace("\"material\": \"aluminium\"", "\"material\": \"copper\""),
            "unknown material",
        ),
        (
            DUCT.replace(
                "\"min_m\": [0.004, 0.0, 0.0], \"max_m\": [0.008, 0.001",
                "\"min_m\": [0.0, 0.0, 0.0], \"max_m\": [0.001, 0.001",
            ),
            "covers no solid",
        ),
        (
            DUCT.replace("\"type\": \"opening\"", "\"type\": \"vent\""),
            "type must be",
        ),
        (
            DUCT.replace(
                "\"solver\": {\"tolerance\": 1e-8}",
                "\"solver\": {\"tolerance\": 1e-8, \"turbulence\": \"k-epsilon\"}",
            ),
            "solver.turbulence",
        ),
    ];
    for (index, (scene, needle)) in cases.iter().enumerate() {
        assert_ne!(
            scene.as_str(),
            DUCT,
            "case {index} did not mutate the scene"
        );
        let (code, diagnostic, _) = run(&scratch(&format!("bad-{index}.json"), scene));
        assert_eq!(code, 4, "case {index}");
        assert_eq!(diagnostic.str_field("code"), Some("cooling-cht-input"));
        let message = diagnostic.str_field("message").unwrap();
        assert!(message.contains(needle), "case {index}: {message}");
    }
}

/// A misspelt optional name used to change the answer without a word: without its `components` this board
/// stayed at the air's temperature. Each case is one wrong name, and the refusal says where it stands.
#[test]
fn a_name_that_is_not_read_is_refused_with_its_place() {
    let cases = [
        (
            COMPACT_TRANSIENT,
            "\"components\"",
            "\"component\"",
            "scene has a field \"component\"",
        ),
        (
            COMPACT_TRANSIENT,
            "\"name\": \"u1\"",
            "\"id\": \"u1\"",
            "components[0] has a field \"id\"",
        ),
        (
            COMPACT_TRANSIENT,
            "\"initial_temperature_k\"",
            "\"start_k\"",
            "transient has a field \"start_k\"",
        ),
        (
            COMPACT_TRANSIENT,
            "\"steps\": 1",
            "\"steps\": 1, \"inlet_schedule\": [[0, 1]]",
            "transient.inlet_schedule requires transient.flow",
        ),
        (
            DUCT,
            "\"faces\"",
            "\"sides\"",
            "scene has a field \"sides\"",
        ),
        (
            DUCT,
            "\"solids\": [{",
            "\"solids\": {\"a\": {",
            "solids must be an array",
        ),
        (
            DUCT,
            "167.0}]",
            "167.0, \"emisivity\": 0.9}]",
            "materials[0] has a field \"emisivity\"",
        ),
        (
            DUCT,
            "\"solids\": [{",
            "\"solids\": [{\"offset_m\": [0, 0, 0], ",
            "solids[0] has a field \"offset_m\"",
        ),
        (
            DUCT,
            "\"name\": \"chip\"",
            "\"label\": \"chip\"",
            "sources[0] has a field \"label\"",
        ),
        (
            DUCT,
            "300.0}\n",
            "300.0},\n  \"z-\": {\"type\": \"wall\", \"ambient_k\": 300.0}\n",
            "faces.z- has a field \"ambient_k\"",
        ),
        (
            DUCT,
            "\"tolerance\"",
            "\"tol\"",
            "solver has a field \"tol\"",
        ),
        (
            FIN_STUDY,
            "\"minimize\"",
            "\"minimise\"",
            "study.objective has a field \"minimise\"",
        ),
    ];
    for (i, (scene, right, wrong, said)) in cases.into_iter().enumerate() {
        let mut changed = scene.replacen(right, wrong, 1);
        if said.starts_with("solids must") {
            changed = changed.replacen("[0.008, 0.002, 0.004]}]", "[0.008, 0.002, 0.004]}}", 1);
        }
        assert_ne!(changed, scene, "case {i} did not change the scene");
        let (code, refused, _) = run(&scratch(&format!("strange-name-{i}.json"), &changed));
        let message = refused.str_field("message").unwrap_or_default();
        assert_eq!(code, 4, "case {i}: {message}");
        assert!(message.contains(said), "case {i}: {message}");
    }
}

#[test]
fn unrepresentable_wall_limits_are_refused_before_solving() {
    for limit in ["1e30", "1e-30"] {
        let scene = DUCT.replace(
            r#""solver":"#,
            &format!(r#""limits": {{"wall_seconds": {limit}}}, "solver":"#),
        );
        let (code, diagnostic, _) = run(&scratch(&format!("limit-{limit}.json"), &scene));
        assert_eq!(code, 4);
        assert!(
            diagnostic
                .str_field("message")
                .unwrap()
                .contains("limits.wall_seconds")
        );
    }
}

/// ASCII STL of the unit cube [0, 1]^3, outward-wound.
fn unit_cube_stl() -> String {
    let v = |i: usize| [(i & 1) as f64, ((i >> 1) & 1) as f64, ((i >> 2) & 1) as f64];
    // Two triangles per face, counter-clockwise seen from outside.
    let faces: [[usize; 4]; 6] = [
        [0, 2, 3, 1], // z = 0
        [4, 5, 7, 6], // z = 1
        [0, 1, 5, 4], // y = 0
        [2, 6, 7, 3], // y = 1
        [0, 4, 6, 2], // x = 0
        [1, 3, 7, 5], // x = 1
    ];
    let mut out = String::from("solid cube\n");
    for [a, b, c, d] in faces {
        for tri in [[a, b, c], [a, c, d]] {
            out.push_str(" facet normal 0 0 0\n  outer loop\n");
            for i in tri {
                let p = v(i);
                out.push_str(&format!("   vertex {} {} {}\n", p[0], p[1], p[2]));
            }
            out.push_str("  endloop\n endfacet\n");
        }
    }
    out.push_str("endsolid cube\n");
    out
}

#[test]
fn stl_solids_voxelize_by_winding_number_with_scale_and_offset() {
    // A 4 mm cube from a unit-cube STL (scale 0.004, offset 2 mm) in an
    // 8 mm box at 1 mm voxels occupies exactly 4^3 voxels; a heated cube in
    // still air with one cold wall conducts its power out through that wall.
    scratch("cube.stl", &unit_cube_stl());
    let scene = r#"{
 "schema": "frankensim.cooling-cht.v1",
 "size_m": [0.008, 0.008, 0.008], "voxel_m": 0.001,
 "materials": [{"name": "copper", "conductivity_w_m_k": 400.0}],
 "solids": [{"material": "copper", "stl": "cube.stl", "scale": 0.004, "offset_m": [0.002, 0.002, 0.002]}],
 "sources": [{"name": "die", "power_w": 0.01, "min_m": [0.0, 0.0, 0.0], "max_m": [0.008, 0.008, 0.008]}],
 "faces": {"z-": {"type": "wall", "temperature_k": 300.0}}
}"#;
    let (code, result, stderr) = run(&scratch("cube.json", scene));
    assert_eq!(code, 0, "{stderr}");
    let materials = result.get("materials").and_then(J::as_array).unwrap();
    assert_eq!(
        materials[0].path(&["cells"]).and_then(J::as_f64),
        Some(64.0)
    );
    let sources = result.get("sources").and_then(J::as_array).unwrap();
    assert_eq!(sources[0].path(&["cells"]).and_then(J::as_f64), Some(64.0));
    assert!(f(&result, &["energy", "balance_relative_residual"]) < 1e-9);
    // No flow anywhere: the power leaves through the cold wall.
    assert!((f(&result, &["energy", "boundary_outflow_w"]) - 0.01).abs() < 1e-11);
    assert!(f(&result, &["max_solid_temperature_k"]) > 300.0);
}

#[test]
fn fan_face_finds_its_operating_point_on_the_curve() {
    // The duct scene driven by a fan curve instead of a fixed velocity: the
    // reported operating point lies on the curve and the delivered flow is
    // the inflow.
    let scene = DUCT.replace(
        r#""x-": {"type": "inlet", "velocity_m_s": [0.1, 0.0, 0.0], "temperature_k": 300.0}"#,
        r#""x-": {"type": "fan", "curve": [[0.0, 0.05], [4e-6, 0.0]], "temperature_k": 300.0}"#,
    );
    assert_ne!(scene, DUCT);
    let (code, result, stderr) = run(&scratch("fan.json", &scene));
    assert_eq!(code, 0, "{stderr}");
    let q = f(&result, &["flow", "fan_flow_m3_s"]);
    let dp = f(&result, &["flow", "fan_pressure_pa"]);
    assert!(q > 0.0 && q < 4e-6, "{q}");
    // Linear curve: dp = 0.05 (1 - q / 4e-6).
    assert!((dp - 0.05 * (1.0 - q / 4e-6)).abs() < 1e-12, "{dp}");
    assert!(f(&result, &["flow", "fan_residual"]) < 1e-6);
    assert!((f(&result, &["flow", "inflow_m3_s"]) - q).abs() < 1e-12 * q);
    assert!(f(&result, &["energy", "balance_relative_residual"]) < 1e-9);
}

#[test]
fn lvel_turbulence_adds_eddy_viscosity_and_cools_the_chip() {
    // The duct at 4 m/s (local wall Reynolds numbers ~ 100; LVEL applies its
    // eddy viscosity wherever those are large, so this exercises the model's
    // plumbing, not a transition claim): the eddy viscosity is reported, the
    // energy still closes, and the added mixing cools the chip.
    let fast = DUCT.replace("[0.1, 0.0, 0.0]", "[4.0, 0.0, 0.0]");
    let lvel = fast.replace(
        "\"solver\": {\"tolerance\": 1e-8}",
        "\"solver\": {\"tolerance\": 1e-8, \"turbulence\": \"lvel\", \"turbulent_prandtl\": 0.6}",
    );
    assert_ne!(fast, DUCT);
    assert_ne!(lvel, fast);
    let (code, laminar, stderr) = run(&scratch("duct-laminar.json", &fast));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(
        laminar.path(&["flow", "turbulence"]).and_then(J::as_str),
        Some("laminar")
    );
    let (code, turbulent, stderr) = run(&scratch("duct-lvel.json", &lvel));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(
        turbulent.path(&["flow", "turbulence"]).and_then(J::as_str),
        Some("lvel")
    );
    let ratio = f(&turbulent, &["flow", "max_eddy_viscosity_ratio"]);
    assert_eq!(f(&turbulent, &["flow", "turbulent_prandtl"]), 0.6);
    assert!(ratio > 0.0, "{ratio}");
    assert!(f(&turbulent, &["energy", "balance_relative_residual"]) < 1e-9);
    let (cold, hot) = (
        f(&turbulent, &["max_solid_temperature_k"]),
        f(&laminar, &["max_solid_temperature_k"]),
    );
    assert!(cold < hot && cold > 300.0, "lvel {cold} vs laminar {hot}");
}

const FAN_CHANNEL: &str = r#"{
 "schema": "frankensim.cooling-cht.v1",
 "size_m": [0.024, 0.004, 0.004], "voxel_m": 0.001,
 "faces": {
  "x-": {"type": "opening", "ambient_k": 300.0},
  "x+": {"type": "opening", "ambient_k": 300.0},
  "y-": {"type": "symmetry"}, "y+": {"type": "symmetry"},
  "z-": {"type": "symmetry"}, "z+": {"type": "symmetry"}
 },
 "internal_fans": [{"name": "axial", "axis": "x", "at_m": 0.008, "direction": "+",
   "min_m": [0.0, 0.0, 0.0], "max_m": [0.0, 0.004, 0.004],
   "curve": [[0.0, 2.0], [1.6e-5, 0.0]]}],
 "resistances": [{"type": "grille", "axis": "x", "at_m": 0.016,
   "min_m": [0.0, 0.0, 0.0], "max_m": [0.0, 0.004, 0.004], "free_area_ratio": 0.5}],
 "solver": {"tolerance": 1e-9}
}"#;

#[test]
fn internal_fan_and_grille_set_the_channel_operating_point() {
    // Plug flow between two openings: the fan's rise equals the grille's
    // 1/2 rho K U^2 (K from Idelchik's 50 % perforated plate), so the
    // operating point solves a quadratic.
    let (code, result, stderr) = run(&scratch("fan-channel.json", FAN_CHANNEL));
    assert_eq!(code, 0, "{stderr}");
    let fans = result
        .path(&["flow", "internal_fans"])
        .and_then(J::as_array)
        .unwrap();
    assert_eq!(fans[0].str_field("name"), Some("axial"));
    let q = fans[0].path(&["flow_m3_s"]).and_then(J::as_f64).unwrap();
    let rise = fans[0]
        .path(&["pressure_rise_pa"])
        .and_then(J::as_f64)
        .unwrap();
    let (rho, area, p0, q_max) = (1.1614, 16e-6, 2.0, 1.6e-5);
    let k = (1.0 + 0.707 * 0.5f64.sqrt() - 0.5).powi(2) / 0.25;
    let (qa, qb) = (0.5 * rho * k / (area * area), p0 / q_max);
    let exact = (-qb + (qb * qb + 4.0 * qa * p0).sqrt()) / (2.0 * qa);
    assert!((q - exact).abs() < 1e-6 * exact, "{q} vs {exact}");
    assert!((rise - p0 * (1.0 - q / q_max)).abs() < 1e-9, "{rise}");
    assert!((f(&result, &["flow", "inflow_m3_s"]) - q).abs() < 1e-9 * q);
    // A fan plane between voxel faces refuses.
    let off = FAN_CHANNEL.replace("\"at_m\": 0.008", "\"at_m\": 0.0085");
    assert_ne!(off, FAN_CHANNEL);
    let (code, diagnostic, _) = run(&scratch("fan-off-grid.json", &off));
    assert_eq!(code, 4);
    assert!(
        diagnostic
            .str_field("message")
            .unwrap()
            .contains("voxel face"),
        "{diagnostic:?}"
    );
}

#[test]
fn two_resistor_component_on_a_board_reports_its_junction() {
    // A 4 x 1 x 4 mm package (board side y-) on an unheated aluminium strip
    // in the duct: heat leaves through both resistors, they add up to its
    // power, and the energy closes through the binary.
    let scene = DUCT
        .replace(
            r#""max_m": [0.008, 0.002, 0.004]}],"#,
            r#""max_m": [0.008, 0.001, 0.004]}],
 "components": [{"name": "u1", "min_m": [0.004, 0.001, 0.0], "max_m": [0.008, 0.002, 0.004],
   "board_side": "y-", "power_w": 0.05, "junction_to_case_k_w": 40.0, "junction_to_board_k_w": 15.0}],"#,
        )
        .replace(
            r#" "sources": [{"name": "chip", "power_w": 0.1, "min_m": [0.004, 0.0, 0.0], "max_m": [0.008, 0.001, 0.004]}],
"#,
            "",
        );
    assert_ne!(scene, DUCT);
    assert!(!scene.contains("\"chip\""));
    let (code, result, stderr) = run(&scratch("component.json", &scene));
    assert_eq!(code, 0, "{stderr}");
    let parts = result.get("components").and_then(J::as_array).unwrap();
    assert_eq!(parts[0].str_field("name"), Some("u1"));
    let tj = parts[0]
        .path(&["junction_temperature_k"])
        .and_then(J::as_f64)
        .unwrap();
    let case = parts[0].path(&["case_w"]).and_then(J::as_f64).unwrap();
    let board = parts[0].path(&["board_w"]).and_then(J::as_f64).unwrap();
    assert!((case + board - 0.05).abs() < 1e-9, "{case} + {board}");
    assert!(case > 0.0 && board > 0.0, "{case} {board}");
    assert!((f(&result, &["energy", "source_w"]) - 0.05).abs() < 1e-12);
    assert!(f(&result, &["energy", "balance_relative_residual"]) < 1e-9);
    // The collapsed package cells report the junction temperature.
    assert!(f(&result, &["max_solid_temperature_k"]) >= tj - 1e-9);
    assert!(tj > 300.0, "{tj}");
}

const COMPACT_TRANSIENT: &str = r#"{
 "schema": "frankensim.cooling-cht.v1",
 "size_m": [0.006, 0.003, 0.002], "voxel_m": 0.001,
 "materials": [{"name": "board", "conductivity_w_m_k": 200.0,
   "volumetric_heat_capacity_j_m3_k": 2400000.0}],
 "solids": [{"material": "board", "min_m": [0.0, 0.0, 0.0],
   "max_m": [0.006, 0.001, 0.002]}],
 "components": [{"name": "u1", "min_m": [0.002, 0.001, 0.0],
   "max_m": [0.004, 0.002, 0.002], "board_side": "y-", "power_w": 0.02,
   "junction_to_case_k_w": 40.0, "junction_to_board_k_w": 15.0,
   "heat_capacity_j_k": 0.5}],
 "faces": {
   "x-": {"type": "inlet", "velocity_m_s": [0.1, 0.0, 0.0], "temperature_k": 300.0},
   "x+": {"type": "opening", "ambient_k": 300.0}
 },
 "transient": {"time_step_s": 0.25, "steps": 1, "initial_temperature_k": 300.0},
 "solver": {"tolerance": 1e-8}
}"#;

#[test]
fn compact_junction_capacity_controls_the_cli_energy_march() {
    // The hidden compact material has no volumetric capacity. Only the
    // authored junction capacity owns storage in its occupied cells.
    let (code, light, stderr) = run(&scratch("compact-transient-light.json", COMPACT_TRANSIENT));
    assert_eq!(code, 0, "{stderr}");
    let heavy_scene = COMPACT_TRANSIENT.replace("\"heat_capacity_j_k\": 0.5", "\"heat_capacity_j_k\": 2.0");
    let (code, heavy, stderr) = run(&scratch("compact-transient-heavy.json", &heavy_scene));
    assert_eq!(code, 0, "{stderr}");
    let light_peak = f(&light, &["transient", "final_max_solid_temperature_k"]);
    let heavy_peak = f(&heavy, &["transient", "final_max_solid_temperature_k"]);
    assert!(light_peak > heavy_peak && heavy_peak > 300.0, "{light_peak} {heavy_peak}");
    // The junction cannot retain more than the complete 0.02 W * 0.25 s input.
    assert!(light_peak <= 300.0 + 0.02 * 0.25 / 0.5 + 1e-8);
    for (result, capacity) in [(&light, 0.5), (&heavy, 2.0)] {
        assert!(f(result, &["transient", "worst_step_closure_j"]) < 1e-8);
        let peak = f(result, &["transient", "final_max_solid_temperature_k"]);
        let components = result.get("components").and_then(J::as_array).unwrap();
        let junction = f(&components[0], &["junction_temperature_k"]);
        assert!((junction - peak).abs() < 1e-9);
        assert_eq!(f(result, &["max_solid_temperature_k"]), peak);
        let leaving = f(&components[0], &["case_w"]) + f(&components[0], &["board_w"]);
        let stored_w = capacity * (junction - 300.0) / 0.25;
        assert!((0.02 - leaving - stored_w).abs() < 1e-8);
    }
}

#[test]
fn compact_junction_capacity_is_required_and_positive_for_cli_marches() {
    let key = "\"heat_capacity_j_k\": 0.5";
    for (index, value) in ["0", "-2", "\"missing\""].into_iter().enumerate() {
        let scene = COMPACT_TRANSIENT.replace(key, &format!("\"heat_capacity_j_k\": {value}"));
        let (code, diagnostic, _) = run(&scratch(&format!("compact-capacity-{index}.json"), &scene));
        assert_eq!(code, 4, "{diagnostic:?}");
        assert_eq!(diagnostic.str_field("code"), Some("cooling-cht-input"));
        assert!(diagnostic.str_field("message").unwrap().contains("heat_capacity_j_k"));
    }
    let missing = COMPACT_TRANSIENT.replace(",\n   \"heat_capacity_j_k\": 0.5", "");
    assert_ne!(missing, COMPACT_TRANSIENT);
    let (code, diagnostic, _) = run(&scratch("compact-capacity-missing.json", &missing));
    assert_eq!(code, 4, "{diagnostic:?}");
    assert!(diagnostic.str_field("message").unwrap().contains(
        "requires heat_capacity_j_k or heat_capacity_table_j_k"
    ));
}

const COMPACT_TABLE_TRANSIENT: &str = r#"{
 "schema":"frankensim.cooling-cht.v1","size_m":[3,1,1],"voxel_m":1,
 "fluid":{"density_kg_m3":1,"specific_heat_j_kg_k":2,
   "conductivity_w_m_k":1,"kinematic_viscosity_m2_s":1},
 "materials":[{"name":"board","conductivity_w_m_k":1,
   "volumetric_heat_capacity_j_m3_k":4}],
 "solids":[{"material":"board","min_m":[0,0,0],"max_m":[1,1,1]}],
 "components":[{"name":"package","min_m":[1,0,0],"max_m":[2,1,1],
   "board_side":"x-","power_w":1,"junction_to_case_k_w":1,"junction_to_board_k_w":1,
   "heat_capacity_table_j_k":[[299,2],[300,2],[300.2,2.8],[301,6]]}],
 "probes":[{"name":"solid","at_m":[0.5,0.5,0.5]},
   {"name":"junction","at_m":[1.5,0.5,0.5]},
   {"name":"fluid","at_m":[2.5,0.5,0.5]}],
 "transient":{"flow":"unsteady","time_step_s":0.5,"steps":4,"initial_temperature_k":300},
 "solver":{"tolerance":1e-10}
}"#;

#[test]
fn compact_junction_capacity_table_integrates_temperature_dependent_storage() {
    // Cs=4, Cf=2 and Cj=2+4*(T-300) J/K. The sealed system receives 2 J.
    let (code, result, error) = run(&scratch("compact-capacity-table.json", COMPACT_TABLE_TRANSIENT));
    assert_eq!(code, 0, "{error}");
    let probes = result.get("probes").and_then(J::as_array).unwrap();
    let solid_rise = f(&probes[0], &["temperature_k"]) - 300.0;
    let junction_rise = f(&probes[1], &["temperature_k"]) - 300.0;
    let fluid_rise = f(&probes[2], &["temperature_k"]) - 300.0;
    assert!(junction_rise > solid_rise && solid_rise > 0.0);
    assert!(junction_rise > fluid_rise && fluid_rise > 0.0);
    assert!(junction_rise > 0.2, "the march must cross the interior capacity knot");
    let stored = 4.0 * solid_rise
        + 2.0 * junction_rise + 2.0 * junction_rise * junction_rise
        + 2.0 * fluid_rise;
    assert!((stored - 2.0).abs() < 1e-7, "{stored}");
    let records = result.path(&["transient", "records"]).and_then(J::as_array).unwrap();
    assert_eq!(records.len(), 4);
    for record in records {
        assert!((f(record, &["source_energy_j"]) - 0.5).abs() < 1e-12);
        assert!((f(record, &["stored_energy_change_j"]) - 0.5).abs() < 1e-8);
        assert!(f(record, &["closure_j"]).abs() < 1e-8);
    }
}

#[test]
fn compact_junction_capacity_tables_refuse_ambiguous_or_unsupported_data() {
    let declared = "[[299,2],[300,2],[300.2,2.8],[301,6]]";
    for (index, table) in [
        "[[300,2]]",
        "[[299,2],[299,3]]",
        "[[299,2],[301,0]]",
        "[[299,\"warm\"],[301,6]]",
        // Valid tables, but the physical march must stay within their support.
        "[[299,2],[300,2],[300.01,2.04]]",
        "[[301,2],[302,6]]",
    ].into_iter().enumerate() {
        let scene = COMPACT_TABLE_TRANSIENT.replace(declared, table);
        assert_ne!(scene, COMPACT_TABLE_TRANSIENT);
        let (code, diagnostic, error) = run(&scratch(
            &format!("compact-table-refusal-{index}.json"), &scene,
        ));
        assert_eq!(code, 4, "{diagnostic:?} {error}");
        if index < 4 {
            assert_eq!(diagnostic.str_field("code"), Some("cooling-cht-input"));
        } else {
            assert!(matches!(diagnostic.str_field("code"),
                Some("cooling-cht-input" | "cooling-cht-solve")));
        }
        assert!(diagnostic.get("transient").is_none());
    }
    let ambiguous = COMPACT_TABLE_TRANSIENT.replace(
        "\"heat_capacity_table_j_k\":",
        "\"heat_capacity_j_k\":2,\"heat_capacity_table_j_k\":",
    );
    let (code, diagnostic, _) = run(&scratch("compact-table-ambiguous.json", &ambiguous));
    assert_eq!(code, 4, "{diagnostic:?}");
    assert!(diagnostic.str_field("message").unwrap().contains("declare only one"));
}

#[test]
fn solid_capacity_tables_close_the_cli_heat_balance_with_compact_storage() {
    // The solid has Cvol=4+8*(T-300) J/(m3 K) and volume 1 m3.
    // Its original integral, the compact package's independent integral and
    // the fluid's constant storage must account for the same supplied 2 J.
    let table = COMPACT_TABLE_TRANSIENT.replace(
        "\"volumetric_heat_capacity_j_m3_k\":4",
        "\"volumetric_heat_capacity_table_j_m3_k\":[[299,4],[300,4],[300.05,4.4],[302,20]]",
    );
    for flow in ["frozen", "unsteady"] {
        let scene = table.replace("\"flow\":\"unsteady\"", &format!("\"flow\":\"{flow}\""));
        let (code, result, error) = run(&scratch(&format!("solid-capacity-{flow}.json"), &scene));
        assert_eq!(code, 0, "{error}");
        let probes = result.get("probes").and_then(J::as_array).unwrap();
        let solid = f(&probes[0], &["temperature_k"]) - 300.0;
        let junction = f(&probes[1], &["temperature_k"]) - 300.0;
        let fluid = f(&probes[2], &["temperature_k"]) - 300.0;
        assert!(solid > 0.05, "the solid must cross its interior capacity knot: {solid}");
        let stored = 4.0 * solid + 4.0 * solid * solid
            + 2.0 * junction + 2.0 * junction * junction + 2.0 * fluid;
        assert!((stored - 2.0).abs() < 1e-7, "{flow}: stored {stored} J");
        let records = result.path(&["transient", "records"]).and_then(J::as_array).unwrap();
        assert_eq!(records.len(), 4);
        for record in records {
            assert!((f(record, &["stored_energy_change_j"]) - 0.5).abs() < 1e-8);
            assert!(f(record, &["closure_j"]).abs() < 1e-8);
        }
        let reference = COMPACT_TABLE_TRANSIENT.replace(
            "\"flow\":\"unsteady\"", &format!("\"flow\":\"{flow}\""),
        );
        let (code, constant, error) = run(&scratch(
            &format!("solid-constant-capacity-{flow}.json"), &reference,
        ));
        assert_eq!(code, 0, "{error}");
        let constant_probes = constant.get("probes").and_then(J::as_array).unwrap();
        assert!(solid < f(&constant_probes[0], &["temperature_k"]) - 300.0,
            "growing heat capacity must change the accepted temperature");
    }
}

#[test]
fn solid_capacity_tables_reject_conflicting_sources_and_unsupported_states() {
    let key = "\"volumetric_heat_capacity_j_m3_k\":4";
    for (index, table) in [
        "[[300,4]]", "[[300,4],[300,8]]", "[[301,8],[300,4]]",
        "[[299,0],[301,4]]", "[[0,4],[301,8]]", "[[299,\"warm\"],[301,8]]",
        // The constructor admits these two curves, but the actual initial
        // state or heated endpoint is outside the authored support.
        "[[301,4],[302,8]]", "[[299,4],[300,4]]",
    ].into_iter().enumerate() {
        let scene = COMPACT_TABLE_TRANSIENT.replace(
            key, &format!("\"volumetric_heat_capacity_table_j_m3_k\":{table}"),
        );
        let (code, diagnostic, error) = run(&scratch(
            &format!("solid-capacity-refusal-{index}.json"), &scene,
        ));
        assert_eq!(code, 4, "{diagnostic:?} {error}");
        if index < 6 {
            assert_eq!(diagnostic.str_field("code"), Some("cooling-cht-input"));
        } else {
            assert!(matches!(diagnostic.str_field("code"),
                Some("cooling-cht-input" | "cooling-cht-solve")));
        }
        assert!(diagnostic.get("transient").is_none());
    }
    let table = "\"volumetric_heat_capacity_table_j_m3_k\":[[299,4],[302,20]]";
    let ambiguous = COMPACT_TABLE_TRANSIENT.replace(key, &format!("{key},{table}"));
    let (code, diagnostic, _) = run(&scratch("solid-capacity-ambiguous.json", &ambiguous));
    assert_eq!(code, 4, "{diagnostic:?}");
    assert!(diagnostic.str_field("message").unwrap().contains("declare only one"));

    let source = COMPACT_TABLE_TRANSIENT.replace(
        "\"conductivity_w_m_k\":1,\n   \"volumetric_heat_capacity_j_m3_k\":4",
        &format!("\"source\":{{\"mode\":\"frozen\",\"pack\":\"unused.fsmcdpk\",\"state\":[]}}, {table}"),
    );
    assert_ne!(source, COMPACT_TABLE_TRANSIENT);
    let (code, diagnostic, _) = run(&scratch("solid-capacity-source-conflict.json", &source));
    assert_eq!(code, 4, "{diagnostic:?}");
    assert!(diagnostic.str_field("message").unwrap().contains(
        "source-derived thermal coefficients cannot be overridden"
    ));
}

#[test]
fn sealed_box_radiates_from_the_block_to_its_walls() {
    // A heated block inside a sealed box whose 2 mm walls are an emissive
    // solid held at 300 K from outside: no opening, so only surface-to-
    // surface exchange can carry radiation, and it must cool the block.
    let scene = |emissivity: f64| {
        format!(
            r#"{{
 "schema": "frankensim.cooling-cht.v1",
 "size_m": [0.02, 0.02, 0.02], "voxel_m": 0.002,
 "materials": [
  {{"name": "wall", "conductivity_w_m_k": 200.0, "emissivity": 0.9}},
  {{"name": "block", "conductivity_w_m_k": 50.0, "emissivity": {emissivity}}}
 ],
 "solids": [
  {{"material": "wall", "min_m": [0.0, 0.0, 0.0], "max_m": [0.002, 0.02, 0.02]}},
  {{"material": "wall", "min_m": [0.018, 0.0, 0.0], "max_m": [0.02, 0.02, 0.02]}},
  {{"material": "wall", "min_m": [0.0, 0.0, 0.0], "max_m": [0.02, 0.002, 0.02]}},
  {{"material": "wall", "min_m": [0.0, 0.018, 0.0], "max_m": [0.02, 0.02, 0.02]}},
  {{"material": "wall", "min_m": [0.0, 0.0, 0.0], "max_m": [0.02, 0.02, 0.002]}},
  {{"material": "wall", "min_m": [0.0, 0.0, 0.018], "max_m": [0.02, 0.02, 0.02]}},
  {{"material": "block", "min_m": [0.008, 0.008, 0.008], "max_m": [0.012, 0.012, 0.012]}}
 ],
 "sources": [{{"name": "block", "power_w": 0.2, "min_m": [0.008, 0.008, 0.008], "max_m": [0.012, 0.012, 0.012]}}],
 "faces": {{
  "x-": {{"type": "wall", "temperature_k": 300.0}}, "x+": {{"type": "wall", "temperature_k": 300.0}},
  "y-": {{"type": "wall", "temperature_k": 300.0}}, "y+": {{"type": "wall", "temperature_k": 300.0}},
  "z-": {{"type": "wall", "temperature_k": 300.0}}, "z+": {{"type": "wall", "temperature_k": 300.0}}
 }},
 "radiation": {{"rays_per_face": 512}}
}}"#
        )
    };
    let (code, dark, stderr) = run(&scratch("sealed-dark.json", &scene(0.0)));
    assert_eq!(code, 0, "{stderr}");
    let (code, bright, stderr) = run(&scratch("sealed-bright.json", &scene(0.9)));
    assert_eq!(code, 0, "{stderr}");
    let (hot, cool) = (
        f(&dark, &["max_solid_temperature_k"]),
        f(&bright, &["max_solid_temperature_k"]),
    );
    assert!(cool < hot - 1.0, "radiating {cool} vs dark {hot}");
    // Sealed: nothing reaches surroundings; the walls take it all.
    assert!(f(&bright, &["radiation", "radiated_w"]).abs() < 1e-9);
    assert_eq!(
        bright.path(&["radiation", "surface_exchange"]),
        Some(&J::Bool(true))
    );
    assert!(f(&bright, &["energy", "balance_relative_residual"]) < 1e-9);
    assert!((f(&bright, &["energy", "boundary_outflow_w"]) - 0.2).abs() < 1e-6);
}

#[test]
fn unsteady_march_ramps_the_duct_flow_and_closes_every_step() {
    // The duct started from rest with its inlet ramped over 0.2 s: flow and
    // energy march together; each step's energy closes, the chip warms, and
    // the final inflow is the declared one.
    let scene = DUCT
        .replace(
            r#""conductivity_w_m_k": 167.0}"#,
            r#""conductivity_w_m_k": 167.0, "volumetric_heat_capacity_j_m3_k": 2.4e6}"#,
        )
        .replace(
            r#""solver": {"tolerance": 1e-8}"#,
            r#""solver": {"tolerance": 1e-8},
 "transient": {"time_step_s": 0.05, "steps": 12, "flow": "unsteady",
   "inner_tolerance": 1e-8, "inlet_schedule": [[0.0, 0.0], [0.2, 1.0]]}"#,
        );
    assert_ne!(scene, DUCT);
    let (code, result, stderr) = run(&scratch("unsteady-duct.json", &scene));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(result.str_field("solver"), Some("fv-simplec-unsteady"));
    assert_eq!(
        result.path(&["transient", "scheme"]).and_then(J::as_str),
        Some("bdf2")
    );
    assert!(f(&result, &["transient", "worst_step_closure_j"]) < 1e-9);
    let inflow = f(&result, &["flow", "inflow_m3_s"]);
    assert!((inflow - 0.1 * 16e-6).abs() < 1e-12, "{inflow}");
    assert!(f(&result, &["flow", "final_kinetic_energy_j"]) > 0.0);
    let peak = f(&result, &["transient", "peak_solid_temperature_k"]);
    assert!(peak > 300.0, "{peak}");
    let records = result
        .path(&["transient", "records"])
        .and_then(J::as_array)
        .unwrap();
    assert_eq!(records.len(), 12);
    // The kinetic energy grows with the ramp and then holds.
    let ke = |i: usize| {
        records[i]
            .path(&["kinetic_energy_j"])
            .and_then(J::as_f64)
            .unwrap()
    };
    assert!(ke(0) < ke(3) && (ke(11) - ke(10)).abs() < 1e-6 * ke(11));
}

#[test]
fn steady_energy_on_the_mean_flow_matches_a_settled_flow() {
    // A flow that settles: the time average over 1..2 s of the started duct
    // is its steady flow, so the steady energy on that mean flow must give
    // the steady scene's chip temperature.
    let (code, steady, stderr) = run(&scratch("duct-steady-ref.json", DUCT));
    assert_eq!(code, 0, "{stderr}");
    let scene = DUCT.replace(
        r#""solver": {"tolerance": 1e-8}"#,
        r#""solver": {"tolerance": 1e-8},
 "transient": {"time_step_s": 0.1, "steps": 20, "flow": "unsteady",
   "energy": "steady-on-mean-flow", "inner_tolerance": 1e-9}"#,
    );
    assert_ne!(scene, DUCT);
    let (code, mean, stderr) = run(&scratch("duct-mean-flow.json", &scene));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(
        mean.str_field("solver"),
        Some("fv-simplec-unsteady-mean-flow")
    );
    assert_eq!(
        mean.path(&["flow", "averaged_steps"]).and_then(J::as_f64),
        Some(10.0)
    );
    assert!(f(&mean, &["energy", "balance_relative_residual"]) < 1e-9);
    let (a, b) = (
        f(&steady, &["max_solid_temperature_k"]),
        f(&mean, &["max_solid_temperature_k"]),
    );
    assert!(
        (a - b).abs() < 1e-4 * (a - 300.0),
        "steady {a} vs mean-flow {b}"
    );
}

#[test]
fn unsteady_buoyant_column_starts_its_own_draft() {
    // The heated-wall chimney from rest: buoyancy starts the draft without
    // any inlet, and the march reports it.
    let scene = r#"{
 "schema": "frankensim.cooling-cht.v1",
 "size_m": [0.004, 0.004, 0.016], "voxel_m": 0.001,
 "faces": {
  "x-": {"type": "wall", "temperature_k": 320.0},
  "z-": {"type": "opening", "ambient_k": 300.0},
  "z+": {"type": "opening", "ambient_k": 300.0}
 },
 "gravity_m_s2": [0.0, 0.0, -9.81],
 "transient": {"time_step_s": 0.02, "steps": 10, "flow": "unsteady", "inner_tolerance": 1e-8}
}"#;
    let (code, result, stderr) = run(&scratch("unsteady-chimney.json", scene));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(
        result.str_field("solver"),
        Some("fv-simplec-unsteady-boussinesq")
    );
    assert!(f(&result, &["flow", "outflow_m3_s"]) > 0.0);
    assert!(f(&result, &["flow", "final_kinetic_energy_j"]) > 0.0);
    assert!(f(&result, &["transient", "worst_step_closure_j"]) < 1e-9);
}

const FIN_STUDY: &str = r#"{
 "schema": "frankensim.cooling-cht.v1",
 "size_m": [0.016, 0.008, 0.006], "voxel_m": 0.001,
 "materials": [{"name": "aluminium", "conductivity_w_m_k": 167.0}],
 "solids": [{"material": "aluminium", "heatsink": {
   "base_min_m": [0.003, 0.0, 0.0], "base_size_m": [0.01, 0.008, 0.001],
   "fin_count": 2, "fin_thickness_m": 0.001, "fin_height_m": 0.003, "fins_along": "x"}}],
 "sources": [{"name": "chip", "power_w": 0.2, "min_m": [0.006, 0.0, 0.0], "max_m": [0.01, 0.008, 0.001]}],
 "faces": {
  "x-": {"type": "inlet", "velocity_m_s": [0.5, 0.0, 0.0], "temperature_k": 300.0},
  "x+": {"type": "opening", "ambient_k": 300.0}
 },
 "solver": {"tolerance": 1e-7},
 "study": {
  "parameters": [{"name": "fins", "path": ["solids", 0, "heatsink", "fin_count"], "values": [2, 3, 5]}],
  "objective": {"minimize": "source:chip"}
 }
}"#;

#[test]
fn fin_count_study_ranks_variants_and_records_refusals() {
    // Three fin counts on a 1 mm grid: 2 and 3 fins solve (more area runs
    // cooler at a fixed inflow); 5 fins merge on this grid and refuse.
    let (code, result, stderr) = run(&scratch("fin-study.json", FIN_STUDY));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(
        result.str_field("schema"),
        Some("frankensim.cooling-cht.study.v1")
    );
    let evaluations = result.get("evaluations").and_then(J::as_array).unwrap();
    assert_eq!(evaluations.len(), 3);
    let objective = |i: usize| evaluations[i].path(&["objective"]).and_then(J::as_f64);
    let (two, three) = (objective(0).unwrap(), objective(1).unwrap());
    assert!(three < two && two > 300.0, "{two} {three}");
    assert_eq!(evaluations[2].str_field("status"), Some("refused"));
    assert!(
        evaluations[2]
            .str_field("message")
            .unwrap()
            .contains("fins merge"),
        "{:?}",
        evaluations[2]
    );
    assert_eq!(
        result.path(&["best", "index"]).and_then(J::as_f64),
        Some(1.0)
    );
    // One thread or several: the same report, bit for bit.
    let serial = FIN_STUDY.replace(
        r#""objective": {"minimize": "source:chip"}"#,
        r#""objective": {"minimize": "source:chip"}, "parallelism": 1"#,
    );
    let (code, one, stderr) = run(&scratch("fin-study-serial.json", &serial));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(one.path(&["threads"]).and_then(J::as_f64), Some(1.0));
    assert_eq!(one.get("evaluations"), result.get("evaluations"));
    // An unreachable constraint leaves no feasible variant.
    let constrained = FIN_STUDY.replace(
        r#""objective": {"minimize": "source:chip"}"#,
        r#""objective": {"minimize": "source:chip"},
  "constraints": [{"quantity": "inflow_m3_s", "min": 1.0}]"#,
    );
    assert_ne!(constrained, FIN_STUDY);
    let (code, result, stderr) = run(&scratch("fin-study-constrained.json", &constrained));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(result.get("best"), Some(&J::Null));
    // A path that does not exist refuses the study.
    let wrong = FIN_STUDY.replace(r#""heatsink", "fin_count""#, r#""heatsink", "fins""#);
    let (code, diagnostic, _) = run(&scratch("fin-study-wrong.json", &wrong));
    assert_eq!(code, 4, "{diagnostic:?}");
}

#[test]
fn a_study_and_a_grid_check_go_into_a_ledger_without_json() {
    let study = FIN_STUDY.replace("[2, 3, 5]", "[2, 5]");
    assert_ne!(study, FIN_STUDY);
    for (name, scene, line) in [
        ("study-ledger", study.as_str(), "\nbest=0 objective="),
        (
            "grids-ledger",
            CORNER_PLATE,
            "\nquantity=max_solid_temperature_k values=",
        ),
    ] {
        let path = scratch(&format!("{name}.json"), scene);
        let ledger = path.with_extension("db");
        let (code, stdout, stderr) = run_cli(&[
            "cooling-cht",
            path.to_str().unwrap(),
            "--ledger",
            ledger.to_str().unwrap(),
        ]);
        assert_eq!(code, 0, "{name}: {stderr}");
        for expected in ["status=completed\n", line, "\nrun=cht-", "\nchecker=pass"] {
            assert!(stdout.contains(expected), "{name}, {expected:?}: {stdout}");
        }
        assert!(ledger.exists(), "{name}");
    }
    // A design that runs out of time says so and names the limit.
    let hurried = study.replace(
        r#""solver":"#,
        r#""limits": {"wall_seconds": 0.000001}, "solver":"#,
    );
    let path = scratch("study-out-of-time.json", &hurried);
    let (code, stdout, stderr) = run_cli(&["cooling-cht", path.to_str().unwrap()]);
    assert_eq!(code, 0, "{stderr}");
    assert!(
        stdout.contains("time limit of 0.000001 s (`limits.wall_seconds`)"),
        "{stdout}"
    );
}

#[test]
fn orthotropic_board_and_interface_resistance_reach_the_solver() {
    // A die (k 150) on a laminate (k 30 in-plane, 0.3 through) with a
    // 2e-4 m^2K/W interface, cooled from below: the joint and the weak
    // through-board conduction both raise the die temperature, and the
    // contact can only make it hotter.
    let base = r#"{
 "schema": "frankensim.cooling-cht.v1",
 "size_m": [0.008, 0.008, 0.004], "voxel_m": 0.001,
 "materials": [
  {"name": "pcb", "conductivity_w_m_k": [30.0, 30.0, 0.3]},
  {"name": "die", "conductivity_w_m_k": 150.0}
 ],
 "solids": [
  {"material": "pcb", "min_m": [0.0, 0.0, 0.0], "max_m": [0.008, 0.008, 0.002]},
  {"material": "die", "min_m": [0.003, 0.003, 0.002], "max_m": [0.005, 0.005, 0.003]}
 ],
 CONTACTS
 "sources": [{"name": "die", "power_w": 0.05, "min_m": [0.003, 0.003, 0.002], "max_m": [0.005, 0.005, 0.003]}],
 "faces": {"z-": {"type": "wall", "temperature_k": 300.0}}
}"#;
    let solve = |contacts: &str, name: &str| {
        let (code, result, stderr) = run(&scratch(name, &base.replace("CONTACTS", contacts)));
        assert_eq!(code, 0, "{stderr}");
        assert!(f(&result, &["energy", "balance_relative_residual"]) < 1e-9);
        f(&result, &["max_solid_temperature_k"])
    };
    let bonded = solve("", "board-bonded.json");
    let joined = solve(
        r#""contacts": [{"between": ["die", "pcb"], "resistance_m2_k_w": 2e-4}],"#,
        "board-joint.json",
    );
    // All 0.05 W crossing the 4 mm^2 joint would add exactly
    // q'' R'' = 2.5 K; the still air around the die offers a parallel path
    // into the board surface, so the rise is bounded by that and measured
    // at 1.91 K.
    assert!(bonded > 302.0, "{bonded}");
    let rise = joined - bonded;
    assert!(rise > 1.5 && rise < 2.5, "{bonded} -> {joined}");
}


#[test]
fn frozen_transient_exports_the_accepted_field_and_scheduled_power() {
    let with_capacity = DUCT.replace(
        r#""conductivity_w_m_k": 167.0}"#,
        r#""conductivity_w_m_k": 167.0, "volumetric_heat_capacity_j_m3_k": 2.4e6}"#,
    );
    for scale in [0, 1] {
        let scene = with_capacity.replace(
            r#""solver": {"tolerance": 1e-8}"#,
            &format!(r#""solver": {{"tolerance": 1e-8}},
 "transient": {{"time_step_s": 0.1, "steps": 2, "power_schedule": [[0, {scale}]]}},
 "probes": [{{"name": "chip", "at_m": [0.006, 0.0005, 0.002]}}],
 "output": {{"vtk": "frozen-fields-{scale}.vtr"}}"#),
        );
        let path = scratch(&format!("frozen-fields-{scale}.json"), &scene);
        let (code, result, stderr) = run(&path);
        assert_eq!(code, 0, "{stderr}");
        let peak = f(&result, &["transient", "final_max_solid_temperature_k"]);
        assert_eq!(f(&result, &["max_solid_temperature_k"]), peak);
        let materials = result.get("materials").and_then(J::as_array).unwrap();
        let sources = result.get("sources").and_then(J::as_array).unwrap();
        let probes = result.get("probes").and_then(J::as_array).unwrap();
        assert_eq!(f(&materials[0], &["max_temperature_k"]), peak);
        assert_eq!(f(&sources[0], &["max_temperature_k"]), peak);
        assert_eq!(f(&sources[0], &["power_w"]), 0.1 * f64::from(scale));
        assert!((f(&result, &["energy", "source_w"]) - 0.1 * f64::from(scale)).abs() < 1e-12);
        let stored = f(&result, &["energy", "storage_rate_w"]);
        let leaving = f(&result, &["energy", "physical_outflow_w"]);
        assert!((0.1 * f64::from(scale) - stored - leaving).abs() < 1e-7);
        let vtk = std::fs::read_to_string(
            path.with_file_name(format!("frozen-fields-{scale}.vtr"))
        ).unwrap();
        let field: Vec<f64> = vtk
            .split("Name=\"temperature_k\" format=\"ascii\">\n").nth(1).unwrap()
            .split("</DataArray>").next().unwrap()
            .split_whitespace().map(|v| v.parse().unwrap()).collect();
        assert_eq!(field.len(), 192);
        let exported_peak = field.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!((exported_peak - peak).abs() < 1e-9);
        if scale == 0 {
            assert!(field.iter().all(|t| (t - 300.0).abs() < 1e-9));
            assert!((f(&probes[0], &["temperature_k"]) - 300.0).abs() < 1e-9);
        } else {
            assert!(peak > 300.0 && peak < 301.0, "{peak}");
            assert!(f(&probes[0], &["temperature_k"]) > 300.0);
        }
    }
}

#[test]
fn frozen_transient_heats_a_sealed_system_without_a_steady_solution() {
    // An insulated source has no steady thermal solution. The endpoint must
    // still account for all 2 J in solid, compact and fluid storage.
    let scene = COMPACT_TABLE_TRANSIENT.replace(
        r#""flow":"unsteady""#, r#""flow":"frozen""#,
    );
    let (code, result, stderr) = run(&scratch("sealed-frozen-storage.json", &scene));
    assert_eq!(code, 0, "{stderr}");
    let probes = result.get("probes").and_then(J::as_array).unwrap();
    let solid = f(&probes[0], &["temperature_k"]) - 300.0;
    let junction = f(&probes[1], &["temperature_k"]) - 300.0;
    let fluid = f(&probes[2], &["temperature_k"]) - 300.0;
    let stored = 4.0 * solid + 2.0 * junction + 2.0 * junction * junction + 2.0 * fluid;
    assert!((stored - 2.0).abs() < 1e-7, "{stored}");
    assert!((f(&result, &["energy", "storage_rate_w"]) - 1.0).abs() < 1e-8);
    assert!(f(&result, &["energy", "physical_outflow_w"]).abs() < 1e-9);
    assert!(f(&result, &["energy", "balance_relative_residual"]) < 1e-8);
    let components = result.get("components").and_then(J::as_array).unwrap();
    assert_eq!(f(&components[0], &["junction_temperature_k"]), 300.0 + junction);
}

#[test]
fn transient_march_warms_toward_the_steady_junction_and_closes_energy() {
    // The duct scene with heat capacities and a transient block: a long
    // march from the inlet temperature settles on the steady solution's
    // hottest solid voxel; with the schedule at zero nothing heats.
    let with_capacity = DUCT.replace(
        r#""conductivity_w_m_k": 167.0}"#,
        r#""conductivity_w_m_k": 167.0, "volumetric_heat_capacity_j_m3_k": 2.4e6}"#,
    );
    assert_ne!(with_capacity, DUCT);
    let scene = with_capacity.replace(
        r#""solver": {"tolerance": 1e-8}"#,
        r#""solver": {"tolerance": 1e-8}, "transient": {"time_step_s": 2.0, "steps": 400}"#,
    );
    let (code, reference, stderr) = run(&scratch("warm-steady-reference.json", &with_capacity));
    assert_eq!(code, 0, "{stderr}");
    let (code, result, stderr) = run(&scratch("warm.json", &scene));
    assert_eq!(code, 0, "{stderr}");
    let steady = f(&reference, &["max_solid_temperature_k"]);
    assert_eq!(
        f(&result, &["max_solid_temperature_k"]),
        f(&result, &["transient", "final_max_solid_temperature_k"])
    );
    let last = f(&result, &["transient", "final_max_solid_temperature_k"]);
    assert!(
        (last - steady).abs() < 1e-3 * (steady - 300.0),
        "{last} vs steady {steady}"
    );
    // Energy closure per step relative to the 0.2 J the die releases per
    // step (measured 4e-9 J: 2e-8 relative, the solver tolerance level).
    let closure = f(&result, &["transient", "worst_step_closure_j"]);
    assert!(closure < 1e-6 * 0.2, "{closure}");
    let records = result
        .path(&["transient", "records"])
        .and_then(J::as_array)
        .unwrap();
    let first = records[0]
        .path(&["max_solid_temperature_k"])
        .and_then(J::as_f64)
        .unwrap();
    assert!(first > 300.0 && first < last, "{first} {last}");
    // Power held off by the schedule: the body stays at the inlet temperature.
    let off = with_capacity.replace(
        r#""solver": {"tolerance": 1e-8}"#,
        r#""solver": {"tolerance": 1e-8}, "transient": {"time_step_s": 1.0, "steps": 5, "power_schedule": [[0.0, 0.0], [10.0, 0.0]]}"#,
    );
    let (code, result, stderr) = run(&scratch("off.json", &off));
    assert_eq!(code, 0, "{stderr}");
    let cold = f(&result, &["transient", "final_max_solid_temperature_k"]);
    assert!((cold - 300.0).abs() < 1e-9, "{cold}");
    // No heat capacity: refused, not guessed.
    let missing = DUCT.replace(
        r#""solver": {"tolerance": 1e-8}"#,
        r#""solver": {"tolerance": 1e-8}, "transient": {"time_step_s": 1.0, "steps": 5}"#,
    );
    let (code, diagnostic, _) = run(&scratch("nocap.json", &missing));
    assert_eq!(code, 4);
    assert!(
        diagnostic
            .str_field("message")
            .unwrap()
            .contains("heat capacity")
    );
}

#[test]
fn emissive_block_in_a_vented_column_runs_cooler_and_closes_with_radiation() {
    // A heated block in a column open at both ends, cooled by natural
    // convection: declaring an emissivity adds radiation to the
    // surroundings through the openings, which can only cool it, and the
    // radiated power is the energy balance's sink line.
    let scene = r#"{
 "schema": "frankensim.cooling-cht.v1",
 "size_m": [0.006, 0.006, 0.016], "voxel_m": 0.001,
 "materials": [{"name": "aluminium", "conductivity_w_m_k": 167.0, "emissivity": EPS}],
 "solids": [{"material": "aluminium", "min_m": [0.002, 0.002, 0.006], "max_m": [0.004, 0.004, 0.010]}],
 "sources": [{"name": "block", "power_w": 0.05, "min_m": [0.002, 0.002, 0.006], "max_m": [0.004, 0.004, 0.010]}],
 "faces": {
  "z-": {"type": "opening", "ambient_k": 300.0},
  "z+": {"type": "opening", "ambient_k": 300.0}
 },
 "gravity_m_s2": [0.0, 0.0, -9.81],
 "radiation": {"rays_per_face": 512},
 "solver": {"tolerance": 1e-7}
}"#;
    let solve = |eps: &str, name: &str| {
        let (code, result, stderr) = run(&scratch(name, &scene.replace("EPS", eps)));
        assert_eq!(code, 0, "{stderr}");
        assert!(f(&result, &["energy", "balance_relative_residual"]) < 1e-9);
        result
    };
    let dark = solve("0.0", "column-dark.json");
    let grey = solve("0.9", "column-grey.json");
    assert!(dark.get("radiation").is_none());
    let (t_dark, t_grey) = (
        f(&dark, &["max_solid_temperature_k"]),
        f(&grey, &["max_solid_temperature_k"]),
    );
    assert!(
        t_grey < t_dark - 0.1,
        "radiation must cool: {t_dark} -> {t_grey}"
    );
    let radiated = f(&grey, &["radiation", "radiated_w"]);
    let sink = f(&grey, &["energy", "sink_outflow_w"]);
    assert!(radiated > 0.0 && radiated < 0.05, "{radiated}");
    assert!(
        (radiated - sink).abs() < 1e-6 * 0.05,
        "{radiated} vs {sink}"
    );
    // Everything generated leaves by advection, conduction or radiation.
    let leaving = f(&grey, &["energy", "boundary_outflow_w"]) + sink;
    assert!((leaving - 0.05).abs() < 1e-9, "{leaving}");
    // The buoyant march from rest carries the same radiation: every step
    // closes with the radiated power inside its outflow.
    let marched = scene
        .replace(
            r#""emissivity": EPS}"#,
            r#""emissivity": 0.9, "volumetric_heat_capacity_j_m3_k": 2.4e6}"#,
        )
        .replace(
            r#""solver": {"tolerance": 1e-7}"#,
            r#""solver": {"tolerance": 1e-7}, "transient": {"time_step_s": 0.5, "steps": 4, "flow": "unsteady", "inner_tolerance": 1e-8}"#,
        );
    let (code, result, stderr) = run(&scratch("rad-unsteady.json", &marched));
    assert_eq!(code, 0, "{stderr}");
    assert!(f(&result, &["transient", "worst_step_closure_j"]) < 1e-9);
    let records = result
        .path(&["transient", "records"])
        .and_then(J::as_array)
        .unwrap();
    let radiated: Vec<f64> = records
        .iter()
        .map(|r| r.path(&["radiated_w"]).and_then(J::as_f64).unwrap())
        .collect();
    // The block warms from 300 K, so it radiates more every step.
    assert!(
        radiated[0] > 0.0 && radiated.windows(2).all(|w| w[1] > w[0]),
        "{radiated:?}"
    );
}

fn run_cli(args: &[&str]) -> (i32, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(args)
        .output()
        .unwrap();
    (
        output.status.code().unwrap(),
        String::from_utf8(output.stdout).unwrap(),
        String::from_utf8(output.stderr).unwrap(),
    )
}

#[test]
fn cooling_cht_ledger_records_replay_audit_lineage_package_and_tamper_rejection() {
    let dir = std::env::temp_dir().join(format!(
        "fs-cooling-cht-ledger-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Build a real material pack to prove causal lineage back to scene + pack.
    let pack_bytes = thermal_pack(200.0, 900.0);
    let pack_hash = fs_blake3::hash_bytes(&pack_bytes).to_hex();
    let pack_path = dir.join("al_fin.fsmcdpk");
    std::fs::write(&pack_path, &pack_bytes).unwrap();

    // Pires-Fonseca laminar flat-strip-fin geometry scaled to a fast coarse grid.
    let scene_json = r#"{
      "schema": "frankensim.cooling-cht.v1",
      "grid": {
        "x": [{"to_m": 0.090, "voxel_m": 0.015}],
        "y": [
          {"to_m": 0.00093, "voxel_m": 0.000465},
          {"to_m": 0.00136, "voxel_m": 0.00043}
        ],
        "z": [{"to_m": 0.0113, "voxel_m": 0.002825}]
      },
      "fluid": {
        "density_kg_m3": 1.204,
        "specific_heat_j_kg_k": 1007.0,
        "conductivity_w_m_k": 0.02514,
        "kinematic_viscosity_m2_s": 1.516e-5
      },
      "materials": [{
        "name": "aluminium",
        "source": {
          "mode": "frozen",
          "pack": "al_fin.fsmcdpk",
          "state": [{"name": "T", "value": "300 K", "kind": "legacy"}]
        }
      }],
      "solids": [
        {"material": "aluminium", "min_m": [0.0, 0.00093, 0.0], "max_m": [0.090, 0.00136, 0.0113]}
      ],
      "faces": {
        "x-": {"type": "inlet", "velocity_m_s": [3.90, 0.0, 0.0], "temperature_k": 291.15},
        "x+": {"type": "opening", "ambient_k": 291.15},
        "y-": {"type": "symmetry"},
        "y+": {"type": "symmetry"},
        "z-": {"type": "wall", "temperature_k": 313.15},
        "z+": {"type": "wall"}
      },
      "solver": {"tolerance": 1e-6, "energy_convection": "exponential", "momentum_convection": "minmod"}
    }"#;
    let scene_path = dir.join("pires_fin.json");
    std::fs::write(&scene_path, scene_json).unwrap();
    let scene_hash = fs_blake3::hash_bytes(scene_json.as_bytes()).to_hex();

    let l1 = dir.join("L1.db");
    let l2 = dir.join("L2.db");
    let (c1, out1, err1) = run_cli(&[
        "--json",
        "cooling-cht",
        scene_path.to_str().unwrap(),
        "--ledger",
        l1.to_str().unwrap(),
    ]);
    assert_eq!(c1, 0, "L1 failed: {err1}");
    let (c2, out2, err2) = run_cli(&[
        "--json",
        "cooling-cht",
        "--ledger",
        l2.to_str().unwrap(),
        scene_path.to_str().unwrap(),
    ]);
    assert_eq!(c2, 0, "L2 failed: {err2}");

    let d1 = J::parse(out1.trim()).unwrap();
    let d2 = J::parse(out2.trim()).unwrap();
    let run_id = d1.str_field("run").unwrap();
    let pkg_root_hex = d1.str_field("package_root").unwrap();
    let result_art = d1.str_field("result_artifact").unwrap();
    assert!(run_id.starts_with("cht-"), "{run_id}");
    assert_eq!(d2.str_field("run"), Some(run_id));
    assert_eq!(d2.str_field("package_root"), Some(pkg_root_hex));
    assert_eq!(d2.str_field("result_artifact"), Some(result_art));
    assert_eq!(d1.str_field("source_artifact"), Some(scene_hash.as_str()));
    assert_eq!(d1.str_field("checker"), Some("pass"));

    // 2. replay-audit across L1.db and L2.db must be clean despite wall-clock diffs.
    let (rc, rout, rerr) = run_cli(&[
        "--json",
        "replay-audit",
        l1.to_str().unwrap(),
        l2.to_str().unwrap(),
    ]);
    assert_eq!(rc, 0, "replay-audit failed: {rout} {rerr}");
    let rdoc = J::parse(rout.trim()).unwrap();
    assert_eq!(rdoc.str_field("status"), Some("clean"));
    assert_eq!(rdoc.get("clean"), Some(&J::Bool(true)));
    assert_eq!(rdoc.get("compared").and_then(J::as_f64), Some(1.0));

    // 3. lineage on the output result artifact must walk back to scene AND material pack.
    let (lc, lout, lerr) = run_cli(&["--json", "lineage", result_art, l1.to_str().unwrap()]);
    assert_eq!(lc, 0, "lineage failed: {lout} {lerr}");
    assert!(lout.contains(&scene_hash), "lineage missing scene hash: {lout}");
    assert!(lout.contains(&pack_hash), "lineage missing material pack hash: {lout}");

    // 4. package export + independent solver-free fs-checker + tamper negative controls.
    let (pc, pout, perr) = run_cli(&["--json", "package", run_id, l1.to_str().unwrap()]);
    assert_eq!(pc, 0, "package export failed: {pout} {perr}");
    let pdoc = J::parse(pout.trim()).unwrap();
    assert_eq!(pdoc.str_field("checker"), Some("pass"));
    assert_eq!(pdoc.str_field("merkle_root"), Some(pkg_root_hex));
    let pkg_path = pdoc.str_field("package").unwrap();
    let pkg_text = std::fs::read_to_string(pkg_path).unwrap();
    let expected_root = fs_blake3::ContentHash::from_hex(pkg_root_hex).unwrap();
    let ok_report = fs_checker::check_json(&pkg_text, Some(expected_root), None);
    assert!(ok_report.passed(), "independent fs-checker failed: {ok_report:?}");

    // Tamper (a): mutate one numeric QoI digit without updating expected_root.
    let mutated_qoi = pkg_text.replacen("cells=", "cells=9", 1);
    assert_ne!(mutated_qoi, pkg_text);
    let qoi_report = fs_checker::check_json(&mutated_qoi, Some(expected_root), None);
    assert!(!qoi_report.passed(), "tampered QoI must fail fs-checker");
    assert!(
        qoi_report
            .findings()
            .iter()
            .any(|f| f.kind == "content-address-mismatch" || f.kind == "parse-refused"),
        "unexpected tamper findings: {:?}",
        qoi_report.findings()
    );

    // Tamper (b): mutate evidence-color / no-claim text without updating expected_root.
    let mutated_color = pkg_text.replacen("Estimated", "Validated", 1);
    assert_ne!(mutated_color, pkg_text);
    let color_report = fs_checker::check_json(&mutated_color, Some(expected_root), None);
    assert!(!color_report.passed(), "tampered evidence color must fail fs-checker");
    assert!(
        color_report
            .findings()
            .iter()
            .any(|f| f.kind == "content-address-mismatch" || f.kind == "parse-refused"),
        "unexpected color tamper findings: {:?}",
        color_report.findings()
    );

    // 5. Refusal atomicity: invalid scene with --ledger bad.db must leave zero DB created.
    let bad_scene = dir.join("bad_scene.json");
    std::fs::write(&bad_scene, r#"{"schema":"frankensim.cooling-cht.v1","size_m":[-1,1,1]}"#).unwrap();
    let bad_db = dir.join("bad.db");
    let (bc, _, _) = run_cli(&[
        "--json",
        "cooling-cht",
        bad_scene.to_str().unwrap(),
        "--ledger",
        bad_db.to_str().unwrap(),
    ]);
    assert_ne!(bc, 0, "invalid scene must be refused");
    assert!(!bad_db.exists(), "refused run must not create bad.db");

    let _ = std::fs::remove_dir_all(&dir);
}
