use super::*;

fn configure(spec: &mut ProjectSpec, parameters: &[UniformParameter]) -> Result<()> {
    super::configure(spec, parameters, false)
}

fn coefficients(
    receipt: &J,
    spec: &ProjectSpec,
    parameters: &[UniformParameter],
    nominal: f64,
    region: &str,
) -> Result<Vec<f64>> {
    super::coefficients(receipt, spec, parameters, nominal, region, false)
        .map(|calibration| calibration.gradient)
}
use fs_project::{TransientEnthalpy, TransientPowerStep, TransientRegionPower, spec::dims};
use fs_qty::QtyAny;

fn base() -> ProjectSpec {
    fs_project::parse_sexpr_migrating(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../data/reference-project/cooling-transient.fsim"
    )))
    .unwrap()
    .decoded
    .spec
}

fn parameter(target: Target, entity: &str) -> UniformParameter {
    UniformParameter {
        name: format!("{target:?}"),
        entity: entity.into(),
        target,
        low: 1.0,
        high: 2.0,
    }
}

fn request(name: &str) -> OutputRequest {
    OutputRequest {
        name: name.into(),
        kind: "report".into(),
        region: None,
    }
}

fn receipt(enthalpy: bool, controls: &str) -> J {
    let schema = if enthalpy {
        "fs-cli-native-enthalpy-adjoint-v1"
    } else {
        "fs-cli-native-transient-adjoint-v1"
    };
    let time_schema = if enthalpy {
        "fs-cli-transient-enthalpy-v1"
    } else {
        "fs-cli-transient-conduction-v1"
    };
    J::parse(&format!(r#"{{"transient":{{"schema":"{time_schema}","status":"completed","qoi_time":"final","final_time_s":2,"fine_steps":8,"temporal_error":{{"qoi":"temperature-max","region":"solid","fine_final_k":301}},"adjoint":{{"schema":"{schema}","output":"temperature-final-adjoint","value_k":301,"time_s":2,"state_index":8,"max_reverse_steps":8,"maximum_dual_relative_residual":0.000000001{controls}}}}}}}"#)).unwrap()
}

const POWER: &str =
    r#", "regional_power":[{"region":"solid","dtemperature_duniform_added_watts_k_per_w":2.0}]"#;

#[test]
fn g0_initial_state_controls_use_the_original_storage_coordinate_and_region() {
    let capacity = base();
    let temperature = parameter(Target::InitialTemperature, "initial-state");
    let controls = r#", "dtemperature_duniform_initial_k_per_k":0.4"#;
    assert_eq!(
        coefficients(
            &receipt(false, controls),
            &capacity,
            std::slice::from_ref(&temperature),
            301.0,
            "solid"
        )
        .unwrap(),
        [0.4]
    );
    assert!(
        coefficients(
            &receipt(false, controls),
            &capacity,
            &[parameter(Target::InitialTemperature, "solid")],
            301.0,
            "solid"
        )
        .is_err()
    );
    assert!(
        coefficients(
            &receipt(false, ""),
            &capacity,
            &[temperature],
            301.0,
            "solid"
        )
        .is_err()
    );

    let mut enthalpy = fs_project::parse_sexpr_migrating(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../data/reference-project/cooling-enthalpy.fsim"
    )))
    .unwrap()
    .decoded
    .spec;
    enthalpy
        .cooling
        .as_mut()
        .unwrap()
        .conduction
        .as_mut()
        .unwrap()
        .transient
        .as_mut()
        .unwrap()
        .initial_temperature = fs_project::TransientInitialTemperature::FromRegionalEnthalpy;
    let initial = parameter(Target::InitialSpecificEnthalpy, "solid");
    let controls = r#", "regional_storage":[{"region":"solid","material_index":0,"reference_density_kg_m3":1,"dtemperature_dinitial_specific_enthalpy_k_kg_per_j":0.025}]"#;
    assert_eq!(
        coefficients(
            &receipt(true, controls),
            &enthalpy,
            std::slice::from_ref(&initial),
            301.0,
            "solid"
        )
        .unwrap(),
        [0.025]
    );
    for invalid in [
        controls.replace("\"region\":\"solid\"", "\"region\":\"other\""),
        controls.replace("\"material_index\":0", "\"material_index\":1"),
        controls.replace(
            "\"reference_density_kg_m3\":1",
            "\"reference_density_kg_m3\":2",
        ),
        controls.replace("0.025", "null"),
    ] {
        assert!(
            coefficients(
                &receipt(true, &invalid),
                &enthalpy,
                std::slice::from_ref(&initial),
                301.0,
                "solid"
            )
            .is_err()
        );
    }
    assert!(
        coefficients(
            &receipt(true, controls),
            &capacity,
            std::slice::from_ref(&initial),
            301.0,
            "solid"
        )
        .is_err()
    );
    enthalpy
        .cooling
        .as_mut()
        .unwrap()
        .conduction
        .as_mut()
        .unwrap()
        .transient
        .as_mut()
        .unwrap()
        .initial_temperature =
        fs_project::TransientInitialTemperature::Uniform(QtyAny::new(293.15, dims::TEMPERATURE));
    assert!(
        coefficients(
            &receipt(true, controls),
            &enthalpy,
            &[initial],
            301.0,
            "solid"
        )
        .is_err()
    );
}

#[test]
fn g0_calibration_requests_final_history_without_changing_physics_or_existing_intent() {
    for existing in [None, Some(FINAL), Some(FINAL_MATERIAL)] {
        let mut spec = base();
        if let Some(name) = existing {
            spec.outputs.as_mut().unwrap().push(request(name));
        }
        let mut expected = spec.clone();
        if existing.is_none() {
            expected.outputs.as_mut().unwrap().push(request(FINAL));
        }
        configure(&mut spec, &[parameter(Target::Power, "solid")]).unwrap();
        assert_eq!(spec, expected);
        configure(&mut spec, &[parameter(Target::Power, "solid")]).unwrap();
        assert_eq!(spec, expected, "recovery selects identical report bytes");
    }
    for names in [
        vec![PEAK],
        vec![PEAK_MATERIAL],
        vec![super::super::OUTPUT],
        vec!["temperature-volume-mean-adjoint"],
        vec![FINAL, FINAL],
        vec![FINAL, FINAL_MATERIAL],
    ] {
        let mut spec = base();
        spec.outputs
            .as_mut()
            .unwrap()
            .extend(names.into_iter().map(request));
        let before = spec.clone();
        assert!(configure(&mut spec, &[]).is_err());
        assert_eq!(
            spec, before,
            "a different objective is never silently replaced"
        );
    }
}

#[test]
fn g0_trajectory_coefficients_convert_delivered_power_and_log_htc_at_sampled_point() {
    let mut spec = base();
    spec.power.as_mut().unwrap()[0].duty = 0.37;
    let ThermalBoundaryCondition::Convection { coefficient, .. } = &mut spec
        .cooling
        .as_mut()
        .unwrap()
        .conduction
        .as_mut()
        .unwrap()
        .boundaries[0]
        .condition
    else {
        panic!("reference convection");
    };
    coefficient.value = 12.0;
    let controls = format!(
        r#"{POWER},"robin":[{{"region":"solid","dtemperature_dreference_k_per_k":0.6,"dtemperature_dlog_htc_k":-3}}]"#
    );
    let parameters = [
        parameter(Target::Power, "solid"),
        parameter(Target::ConvectionCoefficient, "solid"),
        parameter(Target::ConvectionTemperature, "solid"),
    ];
    assert_eq!(
        coefficients(
            &receipt(false, &controls),
            &spec,
            &parameters,
            301.0,
            "solid"
        )
        .unwrap(),
        [0.74, -0.25, 0.6]
    );
    let time = spec
        .cooling
        .as_mut()
        .unwrap()
        .conduction
        .as_mut()
        .unwrap()
        .transient
        .as_mut()
        .unwrap();
    time.power_schedules.push(TransientRegionPower {
        region: "solid".into(),
        source: "test workload".into(),
        steps: vec![TransientPowerStep {
            until: QtyAny::new(2.0, dims::TIME),
            watts: QtyAny::new(5.0, dims::POWER),
        }],
    });
    assert_eq!(
        coefficients(&receipt(false, ""), &spec, &parameters[..1], 301.0, "solid").unwrap(),
        [0.0],
        "scheduled watts replace the static coordinate entirely"
    );
}

#[test]
fn g0_history_controls_use_physical_reservoir_branch_bank_and_surface_identities() {
    let controls = r#", "convection":{"natural_reservoirs":[{"target":"natural-wall","dtemperature_dambient_temperature_k_per_k":0.3}],"air_inlets":[{"branch":"air-path","dtemperature_dinlet_temperature_k_per_k":0.4}],"fan_banks":[{"bank":"fans","status":"available","dtemperature_dspeed_ratio_k":-2}]},"radiation":{"surfaces":[{"name":"radiator","target":"different-geometric-target","dtemperature_dreservoir_temperature_k_per_k":0.2}]}"#;
    let parameters = [
        parameter(Target::NaturalConvectionAmbient, "natural-wall"),
        parameter(Target::AirInletTemperature, "air-path"),
        parameter(Target::FanSpeedRatio, "fans"),
        parameter(Target::RadiationReservoirTemperature, "radiator"),
    ];
    assert_eq!(
        coefficients(
            &receipt(false, controls),
            &base(),
            &parameters,
            301.0,
            "solid"
        )
        .unwrap(),
        [0.3, 0.4, -2.0, 0.2]
    );
    for bad in [
        controls.replace("available", "unsupported"),
        controls.replace("radiator", "another-surface"),
        controls.replace("air-path", "wrong-branch"),
        controls.replace("natural-wall", "wrong-target"),
    ] {
        assert!(coefficients(&receipt(false, &bad), &base(), &parameters, 301.0, "solid").is_err());
    }
    let duplicate = r#", "regional_power":[{"region":"solid","dtemperature_duniform_added_watts_k_per_w":2},{"region":"solid","dtemperature_duniform_added_watts_k_per_w":3}]"#;
    assert!(
        coefficients(
            &receipt(false, duplicate),
            &base(),
            &[parameter(Target::Power, "solid")],
            301.0,
            "solid"
        )
        .is_err()
    );
}

#[test]
fn g0_open_enclosure_history_control_uses_the_shared_bath_and_exact_selected_prefix() {
    let mut spec = base();
    let setup = spec.cooling.as_mut().unwrap().conduction.as_mut().unwrap();
    let source = fs_project::parse_sexpr_migrating(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../data/reference-project/cooling-enclosure.fsim"
    )))
    .unwrap()
    .decoded
    .spec;
    setup.enclosure_radiation = source
        .cooling
        .unwrap()
        .conduction
        .unwrap()
        .enclosure_radiation;
    let enclosure = setup.enclosure_radiation.as_mut().unwrap();
    enclosure.ambient_temperature = Some(QtyAny::new(285.0, dims::TEMPERATURE));
    enclosure.view_factors = vec![vec![0.0, 0.35], vec![0.35, 0.0]];
    enclosure.spatial_model = Some(fs_project::RadiationSpatialModel::Pointwise);
    setup.transient.as_mut().unwrap().enthalpy = Some(TransientEnthalpy {
        materials: Vec::new(),
        max_newton_iterations: 20,
        max_backtracks: 12,
    });
    let p = parameter(
        Target::RadiationReservoirTemperature,
        "enclosure-environment",
    );
    let controls = r#", "radiation":{"method":"complete-pointwise-p1-open-gray-diffuse-enthalpy-tangent","control_steps":8,"black_environment":{"temperature_k":285,"dtemperature_dambient_temperature_k_per_k":0.25},"surfaces":[{"name":"enclosure-environment","dtemperature_dreservoir_temperature_k_per_k":99}]}"#;
    assert_eq!(
        coefficients(
            &receipt(true, controls),
            &spec,
            std::slice::from_ref(&p),
            301.0,
            "solid"
        )
        .unwrap(),
        [0.25],
        "the bath cannot alias a same-named surface control"
    );
    for invalid in [
        controls.replace("\"control_steps\":8", "\"control_steps\":7"),
        controls.replace("\"temperature_k\":285", "\"temperature_k\":284"),
        controls.replace("open-gray", "closed-gray"),
        controls.replace("0.25", "null"),
    ] {
        assert!(
            coefficients(
                &receipt(true, &invalid),
                &spec,
                std::slice::from_ref(&p),
                301.0,
                "solid"
            )
            .is_err()
        );
    }
    spec.cooling
        .as_mut()
        .unwrap()
        .conduction
        .as_mut()
        .unwrap()
        .enclosure_radiation
        .as_mut()
        .unwrap()
        .ambient_temperature = None;
    assert!(coefficients(&receipt(true, controls), &spec, &[p], 301.0, "solid").is_err());
}

#[test]
fn g0_calibration_cannot_consume_another_time_grid_objective_or_storage_law() {
    let spec = base();
    let parameters = [parameter(Target::Power, "solid")];
    let good = receipt(false, POWER);
    // Keep mutations at the wire boundary used by retained calibration recovery.
    let source = format!(
        r#"{{"transient":{{"schema":"fs-cli-transient-conduction-v1","status":"completed","qoi_time":"final","final_time_s":2,"fine_steps":8,"temporal_error":{{"qoi":"temperature-max","region":"solid","fine_final_k":301}},"adjoint":{{"schema":"fs-cli-native-transient-adjoint-v1","output":"temperature-final-adjoint","value_k":301,"time_s":2,"state_index":8,"max_reverse_steps":8,"maximum_dual_relative_residual":0.000000001{POWER}}}}}}}"#
    );
    for bad in [
        source.replace(FINAL, PEAK),
        source.replace("\"time_s\":2", "\"time_s\":1"),
        source.replace("\"state_index\":8", "\"state_index\":7"),
        source.replace("\"value_k\":301", "\"value_k\":302"),
        source.replace("\"region\":\"solid\"", "\"region\":\"other\""),
        source.replace("0.000000001", "-1"),
        source.replace("\"fine_steps\":8", "\"fine_steps\":6"),
    ] {
        assert!(
            coefficients(&J::parse(&bad).unwrap(), &spec, &parameters, 301.0, "solid").is_err()
        );
    }
    assert!(coefficients(&good, &spec, &parameters, 300.0, "solid").is_err());
    assert!(coefficients(&receipt(true, POWER), &spec, &parameters, 301.0, "solid").is_err());
}

#[test]
fn g0_enthalpy_uses_its_own_producer_and_refuses_unprovided_coordinates() {
    let mut spec = base();
    spec.cooling
        .as_mut()
        .unwrap()
        .conduction
        .as_mut()
        .unwrap()
        .transient
        .as_mut()
        .unwrap()
        .enthalpy = Some(TransientEnthalpy {
        materials: Vec::new(),
        max_newton_iterations: 20,
        max_backtracks: 12,
    });
    assert_eq!(
        coefficients(
            &receipt(true, POWER),
            &spec,
            &[parameter(Target::Power, "solid")],
            301.0,
            "solid"
        )
        .unwrap(),
        [2.0]
    );
    for target in [
        Target::HeatFlux,
        Target::ContactPressure,
        Target::ContactThickness,
        Target::ContactGap,
        Target::ContactTorque,
    ] {
        let p = parameter(target, "solid");
        let before = spec.clone();
        assert!(configure(&mut spec, std::slice::from_ref(&p)).is_err());
        assert_eq!(spec, before);
        let constant = UniformParameter { high: p.low, ..p };
        assert_eq!(
            coefficients(&receipt(true, ""), &spec, &[constant], 301.0, "solid").unwrap(),
            [0.0]
        );
    }
}

#[test]
fn g0_reference_transient_study_binds_existing_native_inputs() {
    let study = fs_project::uncertainty::UncertaintyStudy::parse(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../data/reference-project/cooling-transient-uncertainty.fsim"
    )))
    .unwrap();
    let mut project = base();
    study.clone().bind(&project).unwrap();
    configure(&mut project, study.parameters()).unwrap();
    assert_eq!(project.outputs.unwrap().last().unwrap().name, FINAL);
}

#[test]
fn g0_bath_coefficients_bind_temperature_ownership_and_entire_history_for_both_storage_laws() {
    for enthalpy in [false, true] {
        let mut spec = base();
        let parameter = parameter(Target::FixedTemperature, "solid");
        assert!(
            configure(&mut spec, std::slice::from_ref(&parameter)).is_err(),
            "a convection reservoir is not a prescribed solid temperature"
        );
        let setup = spec.cooling.as_mut().unwrap().conduction.as_mut().unwrap();
        setup.boundaries[0].condition = ThermalBoundaryCondition::FixedTemperature {
            temperature: QtyAny::new(310.0, dims::TEMPERATURE),
        };
        if enthalpy {
            setup.transient.as_mut().unwrap().enthalpy = Some(TransientEnthalpy {
                materials: Vec::new(),
                max_newton_iterations: 20,
                max_backtracks: 12,
            });
        }
        configure(&mut spec, std::slice::from_ref(&parameter)).unwrap();
        let controls = r#", "prescribed_temperature":{"control_steps":8,"parameter_scope":"independent-uniform-bath-temperatures-held-throughout-selected-trajectory","boundaries":[{"target":"solid","temperature_k":310,"status":"available","mapped_vertices":3,"dtemperature_dprescribed_temperature_k_per_k":0.625}]}"#;
        assert_eq!(
            coefficients(
                &receipt(enthalpy, controls),
                &spec,
                std::slice::from_ref(&parameter),
                301.0,
                "solid"
            )
            .unwrap(),
            [0.625]
        );
        for changed in [
            controls.replace("\"control_steps\":8", "\"control_steps\":0"),
            controls.replace("held-throughout-selected-trajectory", "single-endpoint"),
            controls.replace("\"target\":\"solid\"", "\"target\":\"other\""),
            controls.replace("\"temperature_k\":310", "\"temperature_k\":309"),
            controls.replace(
                "\"status\":\"available\"",
                "\"status\":\"unsupported\",\"reason\":\"shared prescribed vertices\"",
            ),
            controls.replace(
                "dtemperature_dprescribed_temperature_k_per_k",
                "unrelated_same_unit_control",
            ),
            controls.replace("0.625", "null"),
        ] {
            assert!(
                coefficients(
                    &receipt(enthalpy, &changed),
                    &spec,
                    std::slice::from_ref(&parameter),
                    301.0,
                    "solid"
                )
                .is_err()
            );
        }
        assert!(
            coefficients(
                &receipt(enthalpy, ""),
                &spec,
                std::slice::from_ref(&parameter),
                301.0,
                "solid"
            )
            .is_err()
        );
        let duplicate = controls.replace(
        "\"boundaries\":[{",
        "\"boundaries\":[{\"target\":\"solid\",\"temperature_k\":310,\"status\":\"available\",\"dtemperature_dprescribed_temperature_k_per_k\":0.25},{",
    );
        assert!(
            coefficients(
                &receipt(enthalpy, &duplicate),
                &spec,
                std::slice::from_ref(&parameter),
                301.0,
                "solid"
            )
            .is_err()
        );
        let constant = UniformParameter {
            high: parameter.low,
            ..parameter
        };
        assert_eq!(
            coefficients(&receipt(enthalpy, ""), &spec, &[constant], 301.0, "solid").unwrap(),
            [0.0]
        );
    }
}

#[test]
fn g0_outward_flux_coefficients_bind_original_flux_and_complete_history_for_both_storage_laws() {
    for enthalpy in [false, true] {
        let mut spec = base();
        let parameter = parameter(Target::HeatFlux, "solid");
        assert!(
            configure(&mut spec, std::slice::from_ref(&parameter)).is_err(),
            "a Robin boundary cannot supply a prescribed Neumann control"
        );
        let setup = spec.cooling.as_mut().unwrap().conduction.as_mut().unwrap();
        setup.boundaries[0].condition = ThermalBoundaryCondition::HeatFlux {
            outward_flux: QtyAny::new(-2.5, dims::HEAT_FLUX),
        };
        if enthalpy {
            setup.transient.as_mut().unwrap().enthalpy = Some(TransientEnthalpy {
                materials: Vec::new(),
                max_newton_iterations: 20,
                max_backtracks: 12,
            });
        }
        configure(&mut spec, std::slice::from_ref(&parameter)).unwrap();
        let row =
            r#"{"target":"solid","flux_w_m2":-2.5,"dtemperature_doutward_flux_k_per_w_m2":-0.125}"#;
        let controls = format!(
            r#", "prescribed_heat_flux":{{"control_steps":8,"parameter_scope":"independent-uniform-outward-heat-fluxes-held-throughout-selected-trajectory","boundaries":[{row}]}}"#
        );
        assert_eq!(
            coefficients(
                &receipt(enthalpy, &controls),
                &spec,
                std::slice::from_ref(&parameter),
                301.0,
                "solid"
            )
            .unwrap(),
            [-0.125],
            "absolute outward-flux derivative retains its sign and timestep convention"
        );
        for changed in [
            controls.replace("\"control_steps\":8", "\"control_steps\":7"),
            controls.replace("held-throughout-selected-trajectory", "single-endpoint"),
            controls.replace("\"target\":\"solid\"", "\"target\":\"other\""),
            controls.replace("\"flux_w_m2\":-2.5", "\"flux_w_m2\":2.5"),
            controls.replace(
                "dtemperature_doutward_flux_k_per_w_m2",
                "unrelated_same_unit_control",
            ),
            controls.replace("-0.125", "null"),
            controls.replace(row, &format!("{row},{row}")),
        ] {
            assert!(
                coefficients(
                    &receipt(enthalpy, &changed),
                    &spec,
                    std::slice::from_ref(&parameter),
                    301.0,
                    "solid"
                )
                .is_err()
            );
        }
        assert!(
            coefficients(
                &receipt(enthalpy, ""),
                &spec,
                std::slice::from_ref(&parameter),
                301.0,
                "solid"
            )
            .is_err()
        );
        let constant = UniformParameter {
            high: parameter.low,
            ..parameter
        };
        assert_eq!(
            coefficients(&receipt(enthalpy, ""), &spec, &[constant], 301.0, "solid").unwrap(),
            [0.0]
        );
    }
}

#[test]
fn g0_enthalpy_convection_coefficients_bind_absolute_coordinates_and_complete_history() {
    let mut spec = base();
    let setup = spec.cooling.as_mut().unwrap().conduction.as_mut().unwrap();
    setup.boundaries[0].condition = ThermalBoundaryCondition::Convection {
        coefficient: QtyAny::new(12.0, dims::HEAT_TRANSFER_COEFFICIENT),
        reference_temperature: QtyAny::new(310.0, dims::TEMPERATURE),
    };
    setup.transient.as_mut().unwrap().enthalpy = Some(TransientEnthalpy {
        materials: Vec::new(),
        max_newton_iterations: 20,
        max_backtracks: 12,
    });
    let parameters = [
        parameter(Target::ConvectionCoefficient, "solid"),
        parameter(Target::ConvectionTemperature, "solid"),
    ];
    let original_physics = spec.cooling.clone();
    configure(&mut spec, &parameters).unwrap();
    assert_eq!(spec.cooling, original_physics);
    let row = r#"{"target":"solid","coefficient_w_m2_k":12,"reference_temperature_k":310,"dtemperature_dreference_temperature_k_per_k":0.625,"dtemperature_dcoefficient_k_per_w_m2_k":-0.25,"dtemperature_dlog_coefficient_k":-3}"#;
    let controls = format!(
        r#","prescribed_convection":{{"control_steps":8,"parameter_scope":"independent-original-reference-and-positive-coefficient-held-throughout-selected-trajectory","boundaries":[{row}]}}"#
    );
    assert_eq!(
        coefficients(
            &receipt(true, &controls),
            &spec,
            &parameters,
            301.0,
            "solid"
        )
        .unwrap(),
        [-0.25, 0.625],
        "absolute coefficient partial is not divided by h a second time"
    );
    for changed in [
        controls.replace("\"control_steps\":8", "\"control_steps\":7"),
        controls.replace("held-throughout-selected-trajectory", "single-endpoint"),
        controls.replace("\"target\":\"solid\"", "\"target\":\"other\""),
        controls.replace("\"coefficient_w_m2_k\":12", "\"coefficient_w_m2_k\":13"),
        controls.replace(
            "\"reference_temperature_k\":310",
            "\"reference_temperature_k\":309",
        ),
        controls.replace(
            "dtemperature_dcoefficient_k_per_w_m2_k",
            "unrelated_coefficient",
        ),
        controls.replace(
            "dtemperature_dreference_temperature_k_per_k",
            "unrelated_temperature",
        ),
        controls.replace("-0.25", "null"),
        controls.replace("0.625", "null"),
        controls.replace(row, &format!("{row},{row}")),
    ] {
        assert!(
            coefficients(&receipt(true, &changed), &spec, &parameters, 301.0, "solid").is_err()
        );
    }
    assert!(coefficients(&receipt(true, ""), &spec, &parameters, 301.0, "solid").is_err());
    let constants = parameters.map(|p| UniformParameter { high: p.low, ..p });
    assert_eq!(
        coefficients(&receipt(true, ""), &spec, &constants, 301.0, "solid").unwrap(),
        [0.0; 2]
    );
    let setup = spec.cooling.as_mut().unwrap().conduction.as_mut().unwrap();
    setup.boundaries[0].condition = ThermalBoundaryCondition::NaturalConvection {
        characteristic_length: QtyAny::new(0.1, dims::LENGTH),
        ambient_temperature: QtyAny::new(310.0, dims::TEMPERATURE),
        correlation: "convection.churchill-chu-vertical-plate".into(),
    };
    assert!(
        coefficients(
            &receipt(true, &controls),
            &spec,
            &[parameter(Target::ConvectionTemperature, "solid")],
            301.0,
            "solid"
        )
        .is_err(),
        "a dynamic natural reservoir is not an independently prescribed reference"
    );
}

#[test]
fn g0_peak_calibration_selects_only_the_peak_report_and_preserves_material_intent() {
    for existing in [None, Some(PEAK), Some(PEAK_MATERIAL)] {
        let mut spec = base();
        if let Some(name) = existing {
            spec.outputs.as_mut().unwrap().push(request(name));
        }
        let mut expected = spec.clone();
        if existing.is_none() {
            expected.outputs.as_mut().unwrap().push(request(PEAK));
        }
        super::configure(&mut spec, &[parameter(Target::Power, "solid")], true).unwrap();
        assert_eq!(
            spec, expected,
            "only the independent calibration report may change"
        );
        super::configure(&mut spec, &[parameter(Target::Power, "solid")], true).unwrap();
        assert_eq!(
            spec, expected,
            "recovery chooses the same peak child identity"
        );
    }
    for names in [
        vec![FINAL],
        vec![FINAL_MATERIAL],
        vec![PEAK, PEAK],
        vec![PEAK, PEAK_MATERIAL],
        vec![super::super::OUTPUT],
    ] {
        let mut spec = base();
        spec.outputs
            .as_mut()
            .unwrap()
            .extend(names.into_iter().map(request));
        let original = spec.clone();
        assert!(super::configure(&mut spec, &[], true).is_err());
        assert_eq!(
            spec, original,
            "another objective cannot be silently relabeled"
        );
    }
}

#[test]
fn g0_capacity_scale_converts_the_native_normalized_derivative_at_its_actual_scale() {
    let original = base();
    let mut sampled = original.clone();
    for row in &mut sampled
        .cooling
        .as_mut()
        .unwrap()
        .conduction
        .as_mut()
        .unwrap()
        .transient
        .as_mut()
        .unwrap()
        .capacities
    {
        row.volumetric_heat_capacity.value *= 1.5;
    }
    let parameters = [parameter(Target::ThermalCapacityScale, "thermal-storage")];
    let report = receipt(false, r#", "dtemperature_dcapacity_multiplier_k":-3"#);
    let evaluate = |spec: &ProjectSpec, coordinates: &[f64]| {
        super::coefficients_with_reference(
            &report,
            spec,
            &parameters,
            301.0,
            "solid",
            false,
            Some((&original, coordinates)),
        )
        .map(|value| value.gradient)
    };
    assert_eq!(evaluate(&sampled, &[1.5]).unwrap(), [-2.0]);
    assert!(evaluate(&sampled, &[]).is_err());
    assert!(evaluate(&sampled, &[0.0]).is_err());
    assert!(evaluate(&sampled, &[3.0]).is_err());
    assert!(
        coefficients(&report, &sampled, &parameters, 301.0, "solid").is_err(),
        "a normalized native derivative has no absolute scale without its original declarations"
    );
    let mut wrong = sampled.clone();
    wrong
        .cooling
        .as_mut()
        .unwrap()
        .conduction
        .as_mut()
        .unwrap()
        .transient
        .as_mut()
        .unwrap()
        .capacities[0]
        .source
        .push_str(" changed");
    assert!(evaluate(&wrong, &[1.5]).is_err());
    let mut wrong = sampled;
    wrong
        .cooling
        .as_mut()
        .unwrap()
        .conduction
        .as_mut()
        .unwrap()
        .transient
        .as_mut()
        .unwrap()
        .capacities[0]
        .volumetric_heat_capacity
        .value += 1.0;
    assert!(evaluate(&wrong, &[1.5]).is_err());
}

#[test]
fn g0_density_derivative_uses_the_original_enthalpy_region_and_actual_density() {
    let enthalpy = fs_project::parse_sexpr_migrating(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../data/reference-project/cooling-enthalpy.fsim"
    )))
    .unwrap()
    .decoded
    .spec;
    let density = parameter(Target::EnthalpyReferenceDensity, "solid");
    let controls = r#", "regional_storage":[{"region":"solid","material_index":0,"reference_density_kg_m3":1,"dtemperature_dreference_density_k_m3_per_kg":-0.25}]"#;
    assert_eq!(
        coefficients(
            &receipt(true, controls),
            &enthalpy,
            std::slice::from_ref(&density),
            301.0,
            "solid"
        )
        .unwrap(),
        [-0.25]
    );
    for invalid in [
        controls.replace("\"region\":\"solid\"", "\"region\":\"other\""),
        controls.replace("\"material_index\":0", "\"material_index\":1"),
        controls.replace(
            "\"reference_density_kg_m3\":1",
            "\"reference_density_kg_m3\":2",
        ),
        controls.replace("-0.25", "null"),
    ] {
        assert!(
            coefficients(
                &receipt(true, &invalid),
                &enthalpy,
                std::slice::from_ref(&density),
                301.0,
                "solid"
            )
            .is_err()
        );
    }
    assert!(
        coefficients(
            &receipt(true, controls),
            &base(),
            &[density],
            301.0,
            "solid"
        )
        .is_err()
    );
}

#[test]
fn g0_scheduled_references_bind_the_retained_coefficient_in_both_storage_models() {
    for enthalpy in [false, true] {
        let mut spec = base();
        let setup = spec.cooling.as_mut().unwrap().conduction.as_mut().unwrap();
        let ThermalBoundaryCondition::Convection {
            coefficient,
            reference_temperature,
        } = setup.boundaries[0].condition
        else {
            panic!("original prescribed Robin law");
        };
        let time = setup.transient.as_mut().unwrap();
        if enthalpy {
            time.enthalpy = Some(TransientEnthalpy {
                materials: Vec::new(),
                max_newton_iterations: 20,
                max_backtracks: 12,
            });
        }
        time.boundary_schedules = vec![fs_project::TransientBoundarySchedule {
            target: "solid".into(),
            kind: fs_project::TransientBoundaryTarget::ConvectionTemperature,
            source: "declared chamber cycle, held fixed during coefficient differentiation".into(),
            steps: [(0.5, 300.0), (2.0, 310.0)]
                .into_iter()
                .map(|(until, value)| fs_project::TransientBoundaryStep {
                    until: QtyAny::new(until, dims::TIME),
                    value: QtyAny::new(value, dims::TEMPERATURE),
                })
                .collect(),
        }];
        let controls = if enthalpy {
            format!(
                r#", "prescribed_convection":{{"control_steps":8,"parameter_scope":"independent-original-reference-and-positive-coefficient-held-throughout-selected-trajectory","boundaries":[{{"target":"solid","coefficient_w_m2_k":{},"reference_temperature_k":{},"reference_history_held_fixed":true,"dtemperature_dcoefficient_k_per_w_m2_k":-0.2,"dtemperature_dreference_temperature_k_per_k":0}}]}}"#,
                coefficient.value, reference_temperature.value
            )
        } else {
            format!(
                r#", "robin":[{{"region":"solid","reference_history_held_fixed":true,"dtemperature_dlog_htc_k":{},"dtemperature_dreference_k_per_k":0}}]"#,
                -0.2 * coefficient.value
            )
        };
        let coefficient = parameter(Target::ConvectionCoefficient, "solid");
        assert_eq!(
            coefficients(
                &receipt(enthalpy, &controls),
                &spec,
                std::slice::from_ref(&coefficient),
                301.0,
                "solid"
            )
            .unwrap(),
            [-0.2]
        );
        assert!(
            coefficients(
                &receipt(
                    enthalpy,
                    &controls.replace("\"reference_history_held_fixed\":true,", "")
                ),
                &spec,
                std::slice::from_ref(&coefficient),
                301.0,
                "solid"
            )
            .is_err(),
            "a frozen-reference derivative cannot stand in for the scheduled trajectory"
        );
        assert!(
            coefficients(
                &receipt(enthalpy, &controls),
                &spec,
                &[parameter(Target::ConvectionTemperature, "solid")],
                301.0,
                "solid"
            )
            .is_err(),
            "the authored history replaces the unused static reference coordinate"
        );
        spec.cooling
            .as_mut()
            .unwrap()
            .conduction
            .as_mut()
            .unwrap()
            .transient
            .as_mut()
            .unwrap()
            .boundary_schedules
            .clear();
        assert!(
            coefficients(
                &receipt(enthalpy, &controls),
                &spec,
                &[coefficient],
                301.0,
                "solid"
            )
            .is_err(),
            "a derivative with a held history must match the sampled physical declaration"
        );
    }
}
