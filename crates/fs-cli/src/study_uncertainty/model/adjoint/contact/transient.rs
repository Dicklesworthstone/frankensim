//! G0/G1/G3/G4/G5: manufactured joint inputs consume the same source chain
//! through both accepted capacity and total-enthalpy trajectories.
use super::*;
use fs_project::{
    ConductionTransient, TransientEnthalpy, TransientEnthalpyKnot, TransientInitialTemperature,
    TransientPowerStep, TransientRegionCapacity, TransientRegionEnthalpy, TransientRegionPower,
    spec::dims,
};
use fs_qty::QtyAny;

const FINAL_MATERIAL: &str = "temperature-final-material-adjoint";
const PEAK_MATERIAL: &str = "temperature-sampled-peak-material-adjoint";

fn fixture(enthalpy: bool) -> Fixture {
    let fixture = Fixture::new();
    let path = fixture.inputs.join("contact.fsim");
    let mut project = fs_project::parse_sexpr(&std::fs::read_to_string(&path).unwrap())
        .unwrap()
        .spec;
    let materials = project.materials.as_ref().unwrap();
    let setup = project
        .cooling
        .as_mut()
        .unwrap()
        .conduction
        .as_mut()
        .unwrap();
    let mut time = ConductionTransient {
        surface_capacities: Vec::new(),
        initial_temperature: TransientInitialTemperature::Uniform(QtyAny::new(
            293.15,
            dims::TEMPERATURE,
        )),
        horizon: QtyAny::new(2.0, dims::TIME),
        max_step: QtyAny::new(0.5, dims::TIME),
        max_steps: 12,
        energy_tolerance: QtyAny::new(1e-6, dims::ENERGY),
        capacities: setup
            .regions
            .iter()
            .map(|region| TransientRegionCapacity {
                region: region.region.clone(),
                volumetric_heat_capacity: QtyAny::new(5.0, dims::VOLUMETRIC_HEAT_CAPACITY),
                source: "synthetic contact-control storage".into(),
            })
            .collect(),
        enthalpy: None,
        boundary_schedules: Vec::new(),
        power_schedules: Vec::new(),
    };
    if enthalpy {
        time.capacities.clear();
        time.enthalpy = Some(TransientEnthalpy {
            max_newton_iterations: 32,
            max_backtracks: 24,
            materials: materials
                .iter()
                .map(|binding| TransientRegionEnthalpy {
                    region: binding.region.clone(),
                    material_card_identity: ContentHash::from_hex(&binding.card).unwrap(),
                    source: "synthetic sensible enthalpy for contact uncertainty".into(),
                    reference_density: QtyAny::new(1.0, dims::DENSITY),
                    initial_specific_enthalpy: QtyAny::new(0.0, dims::SPECIFIC_ENTHALPY),
                    knots: [(-250.0, 243.15), (500.0, 393.15)]
                        .into_iter()
                        .map(|(h, temperature)| TransientEnthalpyKnot {
                            specific_enthalpy: QtyAny::new(h, dims::SPECIFIC_ENTHALPY),
                            temperature: QtyAny::new(temperature, dims::TEMPERATURE),
                            liquid_mass_fraction: 0.0,
                        })
                        .collect(),
                    phase_conductivity: None,
                })
                .collect(),
        });
    }
    setup.transient = Some(time);
    project.solver.as_mut().unwrap().tolerance_rel = 1e-11;
    std::fs::write(path, fs_project::print_sexpr(&project).unwrap()).unwrap();
    fixture
}

fn controlled() -> String {
    SOURCE.replace(
        ":version 1",
        ":version 3 :mean-control (nominal-adjoint :max-solves 1)",
    )
}

fn peak_fixture(enthalpy: bool, initial_peak: bool) -> Fixture {
    let fixture = fixture(enthalpy);
    let path = fixture.inputs.join("contact.fsim");
    let mut project = fs_project::parse_sexpr(&std::fs::read_to_string(&path).unwrap())
        .unwrap()
        .spec;
    let time = project
        .cooling
        .as_mut()
        .unwrap()
        .conduction
        .as_mut()
        .unwrap()
        .transient
        .as_mut()
        .unwrap();
    if initial_peak {
        time.initial_temperature =
            TransientInitialTemperature::Uniform(QtyAny::new(330.0, dims::TEMPERATURE));
        if let Some(storage) = &mut time.enthalpy {
            // The shared fixture's sensible chart is h = 5 (T - 293.15).
            for material in &mut storage.materials {
                material.initial_specific_enthalpy.value = 5.0 * (330.0 - 293.15);
            }
        }
    } else {
        // A complete ordinary workload heats the joint, then lets it cool.
        // Its absolute watts override the sampled static power coordinate.
        time.power_schedules = vec![TransientRegionPower {
            region: "hot".into(),
            source: "synthetic interior-peak contact fixture".into(),
            steps: [(0.5, 40.0), (2.0, 0.0)]
                .into_iter()
                .map(|(until, watts)| TransientPowerStep {
                    until: QtyAny::new(until, dims::TIME),
                    watts: QtyAny::new(watts, dims::POWER),
                })
                .collect(),
        }];
    }
    std::fs::write(path, fs_project::print_sexpr(&project).unwrap()).unwrap();
    fixture
}

fn calibration_receipt(model: &Model, ledger: &Ledger, point: &[f64]) -> (Sample, J) {
    let gate = CancelGate::new_clock_free();
    let sample = model
        .sample_nominal_adjoint(ledger, &gate, point, TEST_WALL_TIME_S)
        .unwrap()
        .unwrap();
    let sealed = crate::solve::load_completed_run(ledger, &sample.run).unwrap();
    let hash = sealed
        .stages
        .iter()
        .find(|row| row.0 == "conduction")
        .and_then(|row| ContentHash::from_hex(&row.2))
        .unwrap();
    let bytes = ledger.get_artifact(&hash).unwrap().unwrap();
    let receipt = J::parse(std::str::from_utf8(&bytes).unwrap()).unwrap();
    (sample, receipt)
}

#[test]
fn g1_g3_contact_mean_controls_follow_capacity_and_enthalpy_trajectories() {
    for enthalpy in [false, true] {
        let f = fixture(enthalpy);
        let (raw, raw_path) = f.run(SOURCE, "raw-transient", crate::exit::SUCCESS);
        let (calibrated, path) = f.run(&controlled(), "controlled-transient", crate::exit::SUCCESS);
        let raw = Fixture::report(&raw, &raw_path);
        let calibrated = Fixture::report(&calibrated, &path);
        assert_eq!(calibrated.get("observations"), raw.get("observations"));
        assert_eq!(calibrated.get("statistics"), raw.get("statistics"));
        let control = calibrated.get("mean_control").unwrap();
        assert_eq!(control.f64_field("probe_solves_planned"), Some(1.0));
        assert_eq!(control.f64_field("probe_solves_completed"), Some(1.0));
        assert_eq!(control.f64_field("probe_solves_attempted"), Some(1.0));
        let gradient: Vec<_> = control
            .get("gradient")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect();
        assert!(gradient[0] < 0.0 && gradient[1] > 0.0);
        let model = Model::load(&f.inputs.join("controlled-transient.fsim")).unwrap();
        let view = model.nominal_view().unwrap();
        let outputs = view.bound.base().outputs.as_ref().unwrap();
        assert_eq!(
            outputs
                .iter()
                .filter(|output| output.name.ends_with("-adjoint"))
                .count(),
            1
        );
        assert!(outputs.iter().any(|output| output.name == FINAL_MATERIAL));
        assert!(
            model
                .bound
                .base()
                .outputs
                .as_ref()
                .unwrap()
                .iter()
                .all(|output| !output.name.ends_with("-adjoint"))
        );
        let ledger = Ledger::open(path.to_str().unwrap()).unwrap();
        let gate = CancelGate::new_clock_free();
        // The physical mean uses the 0.20 -> 0.10 source segment. The original
        // project deliberately uses a different segment at 1.5 MPa.
        for (direction, epsilon) in [([1.0, 0.0], 100.0), ([2000.0, 0.2], 0.02)] {
            let mean = [900000.0, 5.0];
            let lo: Vec<_> = mean
                .iter()
                .zip(direction)
                .map(|(m, d)| m - epsilon * d)
                .collect();
            let hi: Vec<_> = mean
                .iter()
                .zip(direction)
                .map(|(m, d)| m + epsilon * d)
                .collect();
            let low = model
                .sample(&ledger, &gate, &lo, TEST_WALL_TIME_S)
                .unwrap()
                .unwrap();
            let high = model
                .sample(&ledger, &gate, &hi, TEST_WALL_TIME_S)
                .unwrap()
                .unwrap();
            let expected = (high.value_k - low.value_k) / (2.0 * epsilon);
            let actual: f64 = gradient.iter().zip(direction).map(|(g, d)| g * d).sum();
            assert!(
                (actual - expected).abs() <= 5e-4 * expected.abs().max(1e-9),
                "enthalpy={enthalpy}, direction={direction:?}: adjoint={actual:e}, FD={expected:e}"
            );
        }
    }
}

#[test]
fn g4_g5_contact_history_calibration_resumes_and_preserves_source_slope_refusals() {
    let f = fixture(true);
    let source = controlled();
    let (full, full_path) = f.run(&source, "full-transient", crate::exit::SUCCESS);
    let expected = Fixture::report(&full, &full_path);
    let path = f.inputs.join("resume-transient.fsim");
    std::fs::write(&path, &source).unwrap();
    let ledger = f.root.join("resume-transient.db");
    let prefix = crate::study::study_path(&path, &ledger, Some("1"), crate::OutputMode::Json);
    assert_eq!(prefix.exit_code, crate::exit::BUDGET, "{}", prefix.stderr);
    let prefix = J::parse(&prefix.stdout).unwrap();
    let report = Fixture::report(&prefix, &ledger);
    assert!(
        report
            .get("observations")
            .unwrap()
            .as_array()
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        report
            .get("mean_control")
            .unwrap()
            .f64_field("probe_solves_completed"),
        Some(1.0)
    );
    let kink = source
        .replace("700000Pa", "1100000Pa")
        .replace("1100000Pa)", "1300000Pa)");
    let (failed, failed_path) = f.run(&kink, "kink-transient", crate::exit::REFUSED);
    let failed = Fixture::report(&failed, &failed_path);
    assert!(
        failed
            .get("observations")
            .unwrap()
            .as_array()
            .unwrap()
            .is_empty()
    );
    assert!(
        failed
            .str_field("failure")
            .unwrap()
            .contains("unequal-slope")
    );
    std::fs::rename(&f.inputs, f.root.join("retained-transient-inputs")).unwrap();
    let finished = crate::study::resume_path(
        prefix.str_field("run").unwrap(),
        &ledger,
        None,
        crate::OutputMode::Json,
    );
    assert_eq!(
        finished.exit_code,
        crate::exit::SUCCESS,
        "{}",
        finished.stderr
    );
    let resumed = Fixture::report(&J::parse(&finished.stdout).unwrap(), &ledger);
    assert_eq!(resumed.get("mean_control"), expected.get("mean_control"));
    assert_eq!(resumed.get("observations"), expected.get("observations"));
}

#[test]
fn g0_contact_history_rows_bind_the_complete_prefix_scale_units_and_owner() {
    for schema in [
        "fs-cli-native-transient-adjoint-v1",
        "fs-cli-native-enthalpy-adjoint-v1",
    ] {
        let row = r#"{"interface":"joint","interface_card":"card","mapped":false,"face_pairs":2,"reference_value":1,"log_reference_value":0,"dtemperature_dresistance_multiplier_k":0.4}"#;
        let source = format!(
            r#"{{"schema":"{schema}","output":"{FINAL_MATERIAL}","state_index":8,"material_controls":{{"control_steps":8,"units":"K","parameter_scope":"constant-through-selected-trajectory-independent-regional-effective-conductivity-and-named-matching-resistance-multipliers","contact_interfaces":[{row}]}}}}"#
        );
        assert_eq!(
            transient_coefficient(&J::parse(&source).unwrap(), "joint").unwrap(),
            0.4
        );
        for bad in [
            source.replace(FINAL_MATERIAL, "temperature-final-adjoint"),
            source.replace("\"control_steps\":8", "\"control_steps\":7"),
            source.replace("\"units\":\"K\"", "\"units\":\"1\""),
            source.replace("constant-through-selected-trajectory", "one-endpoint"),
            source.replace("\"joint\"", "\"another-joint\""),
            source.replace("\"reference_value\":1", "\"reference_value\":2"),
            source.replace("\"log_reference_value\":0", "\"log_reference_value\":1"),
            source.replace("\"mapped\":false", "\"mapped\":true"),
            source.replace("\"face_pairs\":2", "\"face_pairs\":0"),
            source.replace(row, &format!("{row},{row}")),
        ] {
            assert!(
                transient_coefficient(&J::parse(&bad).unwrap(), "joint").is_err(),
                "{bad}"
            );
        }
    }
}

#[test]
fn g1_g3_g5_mixed_contact_bath_flux_calibration_matches_physics_and_resumes() {
    for enthalpy in [false, true] {
        let f = fixture(enthalpy);
        let raw_source = SOURCE.replace(":high 6W)))", concat!(
            ":high 6W)\n",
            " (uniform :name \"bath\" :target fixed-temperature :entity \"cold\" :low 293.5K :high 294.5K)\n",
            " (uniform :name \"flux\" :target heat-flux :entity \"hot\" :low -0.1W/m^2 :high 0.3W/m^2)))",
        ));
        assert!(raw_source.contains(":target heat-flux"));
        let source = raw_source.replace(
            ":version 1",
            ":version 3 :mean-control (nominal-adjoint :max-solves 1)",
        );
        let (raw, raw_path) = f.run(&raw_source, "raw-mixed-boundary", crate::exit::SUCCESS);
        let (full, full_path) = f.run(&source, "mixed-boundary", crate::exit::SUCCESS);
        let raw = Fixture::report(&raw, &raw_path);
        let expected = Fixture::report(&full, &full_path);
        assert_eq!(expected.get("observations"), raw.get("observations"));
        assert_eq!(expected.get("statistics"), raw.get("statistics"));
        let control = expected.get("mean_control").unwrap();
        assert_eq!(control.f64_field("probe_solves_completed"), Some(1.0));
        let gradient: Vec<_> = control
            .get("gradient")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect();
        assert_eq!(gradient.len(), 4);
        assert!(
            gradient[2] > 0.0 && gradient[3] < 0.0,
            "warming the bath heats the body; outward flux removes heat"
        );
        let units: Vec<_> = control
            .get("parameter_units")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_str().unwrap())
            .collect();
        assert_eq!(units, ["Pa", "W", "K", "W/m^2"]);
        let model = Model::load(&f.inputs.join("mixed-boundary.fsim")).unwrap();
        let ledger = Ledger::open(full_path.to_str().unwrap()).unwrap();
        let gate = CancelGate::new_clock_free();
        for (coordinate, epsilon) in [(2, 0.002), (3, 0.0002)] {
            let mut lo = [900000.0, 5.0, 294.0, 0.1];
            let mut hi = lo;
            lo[coordinate] -= epsilon;
            hi[coordinate] += epsilon;
            let low = model
                .sample(&ledger, &gate, &lo, TEST_WALL_TIME_S)
                .unwrap()
                .unwrap();
            let high = model
                .sample(&ledger, &gate, &hi, TEST_WALL_TIME_S)
                .unwrap()
                .unwrap();
            let finite_difference = (high.value_k - low.value_k) / (2.0 * epsilon);
            assert!(
                (gradient[coordinate] - finite_difference).abs()
                    <= 5e-4 * finite_difference.abs().max(1e-8),
                "enthalpy={enthalpy}, coordinate={coordinate}: adjoint={} FD={finite_difference}",
                gradient[coordinate]
            );
        }
        if !enthalpy {
            // One common recovery path owns all four frozen coordinates. No
            // source file or replacement physical probe is needed on resume.
            let path = f.inputs.join("mixed-boundary-split.fsim");
            std::fs::write(&path, &source).unwrap();
            let split = f.root.join("mixed-boundary-split.db");
            let prefix =
                crate::study::study_path(&path, &split, Some("1"), crate::OutputMode::Json);
            assert_eq!(prefix.exit_code, crate::exit::BUDGET, "{}", prefix.stderr);
            let prefix = J::parse(&prefix.stdout).unwrap();
            let report = Fixture::report(&prefix, &split);
            assert!(
                report
                    .get("observations")
                    .unwrap()
                    .as_array()
                    .unwrap()
                    .is_empty()
            );
            std::fs::rename(&f.inputs, f.root.join("retained-mixed-boundary-inputs")).unwrap();
            let resumed = crate::study::resume_path(
                prefix.str_field("run").unwrap(),
                &split,
                None,
                crate::OutputMode::Json,
            );
            assert_eq!(
                resumed.exit_code,
                crate::exit::SUCCESS,
                "{}",
                resumed.stderr
            );
            let resumed = Fixture::report(&J::parse(&resumed.stdout).unwrap(), &split);
            assert_eq!(resumed.get("mean_control"), expected.get("mean_control"));
            assert_eq!(resumed.get("observations"), expected.get("observations"));
        }
    }
}

#[test]
fn g0_peak_contact_rows_admit_the_selected_prefix_including_initial_state() {
    for schema in [
        "fs-cli-native-transient-adjoint-v1",
        "fs-cli-native-enthalpy-adjoint-v1",
    ] {
        for (state, value) in [(0, 0.0), (3, 0.4)] {
            let source = format!(
                r#"{{"schema":"{schema}","output":"temperature-sampled-peak-material-adjoint","state_index":{state},"material_controls":{{"control_steps":{state},"units":"K","parameter_scope":"constant-through-selected-trajectory-independent-regional-effective-conductivity-and-named-matching-resistance-multipliers","contact_interfaces":[{{"interface":"joint","interface_card":"card","mapped":false,"face_pairs":2,"reference_value":1,"log_reference_value":0,"dtemperature_dresistance_multiplier_k":{value}}}]}}}}"#
            );
            assert_eq!(
                transient_coefficient(&J::parse(&source).unwrap(), "joint").unwrap(),
                value
            );
            if state == 0 {
                let nonzero = source.replace(
                    "\"dtemperature_dresistance_multiplier_k\":0",
                    "\"dtemperature_dresistance_multiplier_k\":1",
                );
                assert!(transient_coefficient(&J::parse(&nonzero).unwrap(), "joint").is_err());
                let final_state =
                    source.replace("temperature-sampled-peak-material-adjoint", FINAL_MATERIAL);
                assert!(transient_coefficient(&J::parse(&final_state).unwrap(), "joint").is_err());
            }
            for changed in [
                source.replace(
                    "temperature-sampled-peak-material-adjoint",
                    "temperature-sampled-peak-adjoint",
                ),
                source.replace(&format!("\"control_steps\":{state}"), "\"control_steps\":8"),
                source.replace(
                    &format!("\"state_index\":{state}"),
                    &format!("\"state_index\":{state}.0"),
                ),
            ] {
                assert!(transient_coefficient(&J::parse(&changed).unwrap(), "joint").is_err());
            }
        }
    }
}

#[test]
fn g1_g3_peak_contact_calibration_retains_the_original_sampled_card_chain_rule() {
    for enthalpy in [false, true] {
        let f = fixture(enthalpy);
        let raw_source = SOURCE.replace(":qoi \"temperature-max\"", ":qoi \"temperature-peak\"");
        assert!(raw_source.contains(":qoi \"temperature-peak\""));
        let source = raw_source.replace(
            ":version 1",
            ":version 3 :mean-control (nominal-adjoint :max-solves 1)",
        );
        let (raw, raw_path) = f.run(&raw_source, "raw-peak-contact", crate::exit::SUCCESS);
        let (result, path) = f.run(&source, "peak-contact", crate::exit::SUCCESS);
        let raw = Fixture::report(&raw, &raw_path);
        let report = Fixture::report(&result, &path);
        assert_eq!(report.get("observations"), raw.get("observations"));
        let control = report.get("mean_control").unwrap();
        let gradient = control.get("gradient").unwrap().as_array().unwrap()[0]
            .as_f64()
            .unwrap();
        assert!(
            gradient < 0.0,
            "greater pressure improves this original contact card"
        );
        let model = Model::load(&f.inputs.join("peak-contact.fsim")).unwrap();
        let view = model.nominal_view().unwrap();
        assert!(
            view.bound
                .base()
                .outputs
                .as_ref()
                .unwrap()
                .iter()
                .any(|row| row.name == "temperature-sampled-peak-material-adjoint")
        );
        let ledger = Ledger::open(path.to_str().unwrap()).unwrap();
        let gate = CancelGate::new_clock_free();
        let low = model
            .sample(&ledger, &gate, &[899900.0, 5.0], TEST_WALL_TIME_S)
            .unwrap()
            .unwrap();
        let high = model
            .sample(&ledger, &gate, &[900100.0, 5.0], TEST_WALL_TIME_S)
            .unwrap()
            .unwrap();
        let difference = (high.value_k - low.value_k) / 200.0;
        assert!(
            (gradient - difference).abs() <= 5e-4 * difference.abs().max(1e-9),
            "enthalpy={enthalpy}: peak contact coefficient {gradient:e}, forward FD {difference:e}"
        );
    }
}

#[test]
fn g1_g3_g5_contact_peak_calibration_uses_the_interior_prefix_and_resumes() {
    for enthalpy in [false, true] {
        let f = peak_fixture(enthalpy, false);
        let raw_source = SOURCE.replace("\"temperature-max\"", "\"temperature-peak\"");
        let source = raw_source.replace(
            ":version 1",
            ":version 3 :mean-control (nominal-adjoint :max-solves 1)",
        );
        let (raw, raw_path) = f.run(&raw_source, "raw-contact-peak", crate::exit::SUCCESS);
        let (full, full_path) = f.run(&source, "contact-peak", crate::exit::SUCCESS);
        let raw = Fixture::report(&raw, &raw_path);
        let expected = Fixture::report(&full, &full_path);
        assert_eq!(expected.get("observations"), raw.get("observations"));
        assert_eq!(expected.get("statistics"), raw.get("statistics"));
        let control = expected.get("mean_control").unwrap();
        assert_eq!(control.f64_field("probe_solves_completed"), Some(1.0));
        let gradient: Vec<_> = control
            .get("gradient")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect();
        assert!(gradient[0] < 0.0);
        assert_eq!(
            gradient[1], 0.0,
            "the declared workload overrides static power"
        );
        let model = Model::load(&f.inputs.join("contact-peak.fsim")).unwrap();
        let ledger = Ledger::open(full_path.to_str().unwrap()).unwrap();
        let (nominal, receipt) = calibration_receipt(&model, &ledger, &[900000.0, 5.0]);
        let time = receipt.get("transient").unwrap();
        let peak = time.get("sampled_peak").unwrap();
        let adjoint = time.get("adjoint").unwrap();
        let state = peak.f64_field("state").unwrap();
        let steps = time.f64_field("fine_steps").unwrap();
        assert!(
            state > 0.0 && state < steps,
            "the pulse must select an interior state"
        );
        assert!(
            nominal.value_k
                > time
                    .get("temporal_error")
                    .unwrap()
                    .f64_field("fine_final_k")
                    .unwrap()
                    + 1e-4
        );
        assert_eq!(adjoint.str_field("output"), Some(PEAK_MATERIAL));
        assert_eq!(adjoint.f64_field("state_index"), Some(state));
        assert_eq!(adjoint.f64_field("max_reverse_steps"), Some(steps));
        assert_eq!(
            adjoint
                .get("material_controls")
                .unwrap()
                .f64_field("control_steps"),
            Some(state)
        );
        assert_eq!(
            model
                .nominal_calibration(&ledger, &nominal)
                .unwrap()
                .gradient,
            gradient
        );
        let gate = CancelGate::new_clock_free();
        let low = model
            .sample(&ledger, &gate, &[899900.0, 5.0], TEST_WALL_TIME_S)
            .unwrap()
            .unwrap();
        let high = model
            .sample(&ledger, &gate, &[900100.0, 5.0], TEST_WALL_TIME_S)
            .unwrap()
            .unwrap();
        let finite_difference = (high.value_k - low.value_k) / 200.0;
        assert!(
            (gradient[0] - finite_difference).abs() <= 5e-4 * finite_difference.abs().max(1e-9),
            "enthalpy={enthalpy}: peak adjoint={} FD={finite_difference}",
            gradient[0]
        );
        if enthalpy {
            let kink = source
                .replace("700000Pa", "1100000Pa")
                .replace("1100000Pa)", "1300000Pa)");
            let (failed, failed_path) =
                f.run(&kink, "interior-contact-peak-knot", crate::exit::REFUSED);
            let failed = Fixture::report(&failed, &failed_path);
            assert!(
                failed
                    .get("observations")
                    .unwrap()
                    .as_array()
                    .unwrap()
                    .is_empty()
            );
            assert!(
                failed
                    .str_field("failure")
                    .unwrap()
                    .contains("unequal-slope")
            );
        }
        if !enthalpy {
            let path = f.inputs.join("contact-peak-split.fsim");
            std::fs::write(&path, &source).unwrap();
            let split = f.root.join("contact-peak-split.db");
            let prefix =
                crate::study::study_path(&path, &split, Some("1"), crate::OutputMode::Json);
            assert_eq!(prefix.exit_code, crate::exit::BUDGET, "{}", prefix.stderr);
            let prefix = J::parse(&prefix.stdout).unwrap();
            assert!(
                Fixture::report(&prefix, &split)
                    .get("observations")
                    .unwrap()
                    .as_array()
                    .unwrap()
                    .is_empty()
            );
            std::fs::rename(&f.inputs, f.root.join("retained-contact-peak-inputs")).unwrap();
            let resumed = crate::study::resume_path(
                prefix.str_field("run").unwrap(),
                &split,
                None,
                crate::OutputMode::Json,
            );
            assert_eq!(
                resumed.exit_code,
                crate::exit::SUCCESS,
                "{}",
                resumed.stderr
            );
            let resumed = Fixture::report(&J::parse(&resumed.stdout).unwrap(), &split);
            assert_eq!(resumed.get("mean_control"), expected.get("mean_control"));
            assert_eq!(resumed.get("observations"), expected.get("observations"));
            assert_eq!(resumed.get("statistics"), expected.get("statistics"));
        }
    }
}

#[test]
fn g1_g4_initial_contact_peak_has_zero_future_controls_with_valid_source_bindings() {
    for enthalpy in [false, true] {
        let f = peak_fixture(enthalpy, true);
        let source = controlled().replace("\"temperature-max\"", "\"temperature-peak\"");
        let (full, path) = f.run(&source, "initial-contact-peak", crate::exit::SUCCESS);
        let report = Fixture::report(&full, &path);
        let gradient: Vec<_> = report
            .get("mean_control")
            .unwrap()
            .get("gradient")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect();
        assert_eq!(gradient, [0.0, 0.0]);
        let model = Model::load(&f.inputs.join("initial-contact-peak.fsim")).unwrap();
        let ledger = Ledger::open(path.to_str().unwrap()).unwrap();
        let (nominal, receipt) = calibration_receipt(&model, &ledger, &[900000.0, 5.0]);
        assert!((nominal.value_k - 330.0).abs() < 1e-10);
        let time = receipt.get("transient").unwrap();
        let adjoint = time.get("adjoint").unwrap();
        assert_eq!(
            time.get("sampled_peak").unwrap().f64_field("state"),
            Some(0.0)
        );
        assert_eq!(adjoint.str_field("output"), Some(PEAK_MATERIAL));
        assert_eq!(adjoint.f64_field("state_index"), Some(0.0));
        assert_eq!(
            adjoint
                .get("material_controls")
                .unwrap()
                .f64_field("control_steps"),
            Some(0.0)
        );
        assert_eq!(
            transient_coefficient(adjoint, "cold-hot-joint").unwrap(),
            0.0
        );
        assert_eq!(
            model
                .nominal_calibration(&ledger, &nominal)
                .unwrap()
                .gradient,
            gradient
        );
        let mut nonzero = [1.0, 0.0];
        assert!(
            convert(&model, &nominal, adjoint, &mut nonzero).is_err(),
            "initial peak must not hide a nonzero composed coefficient"
        );
        let mut different_card = adjoint.clone();
        let J::Object(fields) = &mut different_card else {
            panic!("native adjoint object");
        };
        let J::Object(controls) = &mut fields
            .iter_mut()
            .find(|row| row.0 == "material_controls")
            .unwrap()
            .1
        else {
            panic!("native material controls");
        };
        let J::Array(rows) = &mut controls
            .iter_mut()
            .find(|row| row.0 == "contact_interfaces")
            .unwrap()
            .1
        else {
            panic!("native contact controls");
        };
        let J::Object(row) = rows
            .iter_mut()
            .find(|row| row.str_field("interface") == Some("cold-hot-joint"))
            .unwrap()
        else {
            panic!("native contact row");
        };
        row.iter_mut()
            .find(|field| field.0 == "interface_card")
            .unwrap()
            .1 = J::Str("different-source".into());
        assert!(
            convert(&model, &nominal, &different_card, &mut [0.0, 0.0]).is_err(),
            "zero influence must retain the sampled card identity"
        );
        {
            let kink = source
                .replace("700000Pa", "1100000Pa")
                .replace("1100000Pa)", "1300000Pa)");
            let (at_knot, knot_path) =
                f.run(&kink, "initial-contact-peak-knot", crate::exit::SUCCESS);
            let at_knot = Fixture::report(&at_knot, &knot_path);
            assert_eq!(
                at_knot.get("mean_control").unwrap().get("gradient"),
                report.get("mean_control").unwrap().get("gradient")
            );
            assert_eq!(
                at_knot
                    .get("observations")
                    .unwrap()
                    .as_array()
                    .unwrap()
                    .len(),
                4
            );
        }
    }
}
