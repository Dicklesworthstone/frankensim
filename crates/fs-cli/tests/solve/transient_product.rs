//! G1/G3 native project -> imported volume -> real time steps -> report.

use super::*;
use fs_project::{ConductionTransient, TransientRegionCapacity};

#[allow(dead_code)]
#[path = "../../src/json_read.rs"]
mod json;
use json::JsonValue as J;

pub(super) fn declaration(spec: &mut ProjectSpec, capacity: f64, horizon: f64) {
    let setup = spec.cooling.as_mut().unwrap().conduction.as_mut().unwrap();
    setup.transient = Some(ConductionTransient {
        surface_capacities: Vec::new(),
        initial_temperature: fs_project::TransientInitialTemperature::Uniform(
            QtyAny::new(293.15, fs_project::spec::dims::TEMPERATURE)),
        horizon: QtyAny::new(horizon, fs_project::spec::dims::TIME),
        max_step: QtyAny::new(0.5, fs_project::spec::dims::TIME),
        max_steps: 600,
        energy_tolerance: QtyAny::new(1e-6, fs_project::spec::dims::ENERGY),
        boundary_schedules: Vec::new(),
        power_schedules: Vec::new(),
        enthalpy: None,
        capacities: setup
            .regions
            .iter()
            .map(|row| TransientRegionCapacity {
                region: row.region.clone(),
                volumetric_heat_capacity: QtyAny::new(
                    capacity,
                    fs_project::spec::dims::VOLUMETRIC_HEAT_CAPACITY,
                ),
                source: "synthetic constant capacity for the G1 thermal-storage oracle".to_string(),
            })
            .collect(),
    });
    spec.solver.as_mut().unwrap().tolerance_rel = 1e-8;
    let envelope = spec.envelope.as_mut().unwrap();
    envelope.ambient_lo.value = 293.15;
    envelope.ambient_hi.value = 293.15;
}

fn n(row: &J, key: &str) -> f64 {
    row.f64_field(key).unwrap()
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual={actual}, expected={expected}, tolerance={tolerance}"
    );
}

#[test]
fn g1_native_transient_shipped_example_completes_with_retained_time_evidence() {
    let decoded = fs_project::parse_sexpr_migrating(include_str!(
        "../../../../data/reference-project/cooling-transient.fsim"
    ))
    .unwrap()
    .decoded;
    assert!(decoded.findings().is_empty(), "{:?}", decoded.findings());
    let ledger = Ledger::open(":memory:").unwrap();
    import_fixture(
        &ledger,
        &decoded.spec,
        include_bytes!("../../../../data/reference-project/plate.stl").to_vec(),
    );
    let (_, qoi, conduction, _) = run_conjugate_to_completion(&ledger, &decoded, &fixture_cards());
    let parsed = J::parse(&conduction).unwrap();
    let time = parsed.get("transient").unwrap();
    close(n(time, "total_steps"), 12.0, 0.0);
    close(n(time, "final_time_s"), 2.0, 0.0);
    assert!(receipt_number_field(&qoi, "value") > 293.15);
    assert_eq!(
        time.get("temporal_error").unwrap().str_field("status"),
        Some("estimated-order-one")
    );
}

#[test]
fn g1_native_transient_uniform_heating_respects_storage_time_and_capacity() {
    let mut runs = Vec::new();
    for (capacity, horizon) in [(1000.0, 2.0), (1000.0, 4.0), (2000.0, 4.0), (1000.0, 2.0)] {
        let bytes = tetra_stl();
        let mut spec = conduction_fixture_project(7, &bytes);
        declaration(&mut spec, capacity, horizon);
        spec.cooling
            .as_mut()
            .unwrap()
            .conduction
            .as_mut()
            .unwrap()
            .boundaries[0]
            .condition = ThermalBoundaryCondition::HeatFlux {
            outward_flux: QtyAny::new(0.0, fs_project::spec::dims::HEAT_FLUX),
        };
        let canonical = print_sexpr(&spec).unwrap();
        assert!(canonical.contains(":transient (transient"));
        let decoded = fs_project::parse_sexpr(&canonical).unwrap();
        assert!(decoded.findings().is_empty(), "{:?}", decoded.findings());
        let ledger = Ledger::open(":memory:").unwrap();
        import_fixture(&ledger, &spec, bytes);
        let (run, qoi, conduction, solution) =
            run_conjugate_to_completion(&ledger, &decoded, &fixture_cards());
        let receipt = J::parse(&conduction).unwrap();
        let transient = receipt
            .get("transient")
            .expect("native time evidence retained");
        assert_eq!(transient.str_field("status"), Some("completed"));
        close(n(transient, "final_time_s"), horizon, 0.0);
        close(
            n(transient, "total_steps"),
            3.0 * (horizon / 0.5).ceil(),
            0.0,
        );
        let expected = 293.15 + 5.0 * horizon / (capacity / 6.0);
        close(receipt_number_field(&qoi, "value"), expected, 2e-10);
        let peak = transient.get("sampled_peak").expect("forward peak retained");
        assert_eq!(peak.str_field("region"), Some("air"));
        close(n(peak, "value_k"), expected, 2e-10);
        close(n(peak, "time_s"), horizon, 0.0);
        close(n(peak, "state"), n(transient, "fine_steps"), 0.0);
        close(n(peak, "samples"), n(transient, "fine_steps") + 1.0, 0.0);
        assert_eq!(peak.get("includes_initial"), Some(&J::Bool(true)));
        assert_eq!(peak.get("continuous_time_bound"), Some(&J::Bool(false)));
        assert!(transient.get("adjoint").is_none());
        let field = J::parse(&solution).unwrap();
        for value in field.get("temperature").unwrap().as_array().unwrap() {
            close(value.as_f64().unwrap(), expected, 2e-10);
        }
        let energy = transient.get("energy").unwrap();
        close(n(energy, "stored_change_j"), 5.0 * horizon, 2e-7);
        close(n(energy, "integrated_net_input_j"), 5.0 * horizon, 2e-7);
        assert!(n(energy, "maximum_step_residual_j") <= 1e-6);
        let endpoint_energy = receipt.get("energy").unwrap();
        close(n(endpoint_energy, "storage_w"), 5.0, 2e-7);
        close(n(endpoint_energy, "closure_w"), 0.0, 2e-7);
        close(
            n(endpoint_energy, "source_w") + n(endpoint_energy, "dirichlet_in_w")
                - n(endpoint_energy, "neumann_out_w")
                - n(endpoint_energy, "robin_out_w")
                - n(endpoint_energy, "storage_w"),
            n(endpoint_energy, "closure_w"),
            2e-12,
        );
        let qoi_record = J::parse(&qoi).unwrap();
        let time_scope = qoi_record.get("thermal_time_scope").unwrap();
        assert_eq!(time_scope.str_field("kind"), Some("final"));
        close(n(time_scope, "time_s"), horizon, 0.0);
        let terms = qoi_record
            .get("budget")
            .unwrap()
            .as_array()
            .unwrap()[0]
            .get("terms")
            .unwrap()
            .as_array()
            .unwrap();
        for kind in ["discretization", "solver-algebraic", "roundoff"] {
            assert!(
                terms.iter().any(|term| term.str_field("kind") == Some(kind)
                    && term.str_field("state") == Some("no-data")),
                "steady or temporal-only evidence must not certify {kind}: {qoi}"
            );
        }
        let report_receipts = stage_receipt_hashes(&ledger, &run);
        let report = String::from_utf8(artifact_bytes(&ledger, &report_receipts[6])).unwrap();
        let html = String::from_utf8(artifact_bytes(
            &ledger,
            &receipt_str_field(&report, "report_html"),
        ))
        .unwrap();
        assert!(
            html.contains("backward") || html.contains("transient"),
            "{html}"
        );
        runs.push((run, qoi, conduction, solution));
    }
    assert_eq!(
        runs[0], runs[3],
        "same physical inputs reproduce run and retained bytes"
    );
    assert_ne!(runs[1].0, runs[2].0, "capacity is part of the run identity");
    close(
        receipt_number_field(&runs[0].1, "value"),
        receipt_number_field(&runs[2].1, "value"),
        2e-10,
    );
}

#[test]
fn g1_native_transient_robin_warming_reports_actual_nested_time_difference() {
    let bytes = tetra_stl();
    let mut spec = conduction_fixture_project(7, &bytes);
    declaration(&mut spec, 100.0, 2.0);
    let ledger = Ledger::open(":memory:").unwrap();
    import_fixture(&ledger, &spec, bytes.clone());
    let (_, qoi, conduction, _) =
        run_conjugate_to_completion(&ledger, &decode(&spec), &fixture_cards());
    let parsed = J::parse(&conduction).unwrap();
    let transient = parsed.get("transient").unwrap();
    let time = transient.get("temporal_error").unwrap();
    assert_eq!(time.str_field("status"), Some("estimated-order-one"));
    let difference = (n(time, "fine_final_k") - n(time, "coarse_final_k")).abs();
    assert!(
        difference > 1e-6,
        "the time comparison must resolve real truncation error"
    );
    close(n(time, "absolute_difference_k"), difference, 1e-13);
    close(n(time, "estimated_half_width_k"), 1.25 * difference, 1e-13);
    close(
        receipt_number_field(&qoi, "value"),
        n(time, "fine_final_k"),
        0.0,
    );
    let steady = spec.cooling.as_mut().unwrap().conduction.as_mut().unwrap();
    steady.transient = None;
    let ledger = Ledger::open(":memory:").unwrap();
    import_fixture(&ledger, &spec, bytes);
    let (_, steady_qoi, _, _) =
        run_conjugate_to_completion(&ledger, &decode(&spec), &fixture_cards());
    let final_transient = receipt_number_field(&qoi, "value");
    assert!(final_transient > 293.15);
    assert!(final_transient < receipt_number_field(&steady_qoi, "value"));
}

pub(super) fn driven_face_project(bytes: &[u8]) -> ProjectSpec {
    let mut spec = conduction_fixture_project(7, bytes);
    declaration(&mut spec, 15.0, 0.5);
    spec.power.as_mut().unwrap()[0].watts.value = 0.0;
    let binding = &mut spec.materials.as_mut().unwrap()[0];
    binding.temp_lo.value = 280.0;
    binding.temp_hi.value = 360.0;
    spec.envelope.as_mut().unwrap().ambient_lo.value = 300.0;
    spec.envelope.as_mut().unwrap().ambient_hi.value = 300.0;
    spec.assignments.as_mut().unwrap()[0].allow_overlap = true;
    spec.assembly.as_mut().unwrap().push(EntityDecl::Surface {
        parent: "enclosure".to_string(),
        name: "driven-face".to_string(),
        display: "Prescribed thermal reservoir".to_string(),
        expect_id: None,
    });
    spec.assignments.as_mut().unwrap().push(GeometryAssignment {
        artifact: "enclosure".to_string(),
        target: "driven-face".to_string(),
        length_unit: "m".to_string(),
        selector: MeshSelector::HalfSpace {
            normal: [1.0, 1.0, 1.0],
            offset: 1.0,
            side: HalfSpaceSide::AtLeast,
            tolerance: 0.0,
        },
        allow_overlap: true,
    });
    let setup = spec.cooling.as_mut().unwrap().conduction.as_mut().unwrap();
    setup.transient.as_mut().unwrap().initial_temperature =
        fs_project::TransientInitialTemperature::Uniform(
            QtyAny::new(300.0, fs_project::spec::dims::TEMPERATURE));
    setup.adiabatic_remainder = true;
    setup.boundaries = vec![ThermalBoundary {
        target: "driven-face".to_string(),
        condition: ThermalBoundaryCondition::FixedTemperature {
            temperature: QtyAny::new(330.0, fs_project::spec::dims::TEMPERATURE),
        },
    }];
    spec
}

pub(super) fn transient_conductivity_cards(kind: &str) -> CardPackSet {
    let (property, interpolation) = match kind {
        "nonlinear" | "constant-curve" => (
            fs_matdb::PropertyValue::Curve {
                abscissa: "T".to_string(),
                abscissa_dims: fs_project::spec::dims::TEMPERATURE,
                knots: if kind == "nonlinear" {
                    vec![(280.0, 1.6), (360.0, 3.2)]
                } else {
                    vec![(280.0, 2.0), (360.0, 2.0)]
                },
                dims: CONDUCTIVITY_DIMS,
            },
            fs_matdb::InterpolationPolicy::LinearInside,
        ),
        "constant-scalar" => (
            fs_matdb::PropertyValue::Scalar {
                value: 2.0,
                dims: CONDUCTIVITY_DIMS,
            },
            fs_matdb::InterpolationPolicy::ConstantWithinValidity,
        ),
        _ => panic!("unknown conductivity fixture"),
    };
    CardPackSet::admit(vec![raw_pack(
        CardPackKind::Material,
        "fixtures/transient-conductivity.fsmcdpk",
        material_pack_bytes_with_property("AA6061", kind, 280.0, 360.0, property, interpolation),
    )])
    .unwrap()
}

#[test]
fn g1_native_transient_nonlinear_driven_face_matches_the_discrete_physical_balance() {
    let mut fields = Vec::new();
    for kind in [
        "nonlinear",
        "constant-curve",
        "constant-scalar",
        "nonlinear",
    ] {
        let bytes = tetra_stl();
        let mut spec = driven_face_project(&bytes);
        let cards = transient_conductivity_cards(kind);
        rebind_to(&mut spec, &cards);
        let decoded = decode(&spec);
        assert!(decoded.findings().is_empty(), "{:?}", decoded.findings());
        let ledger = Ledger::open(":memory:").unwrap();
        import_fixture(&ledger, &spec, bytes);
        let (run, qoi, conduction, solution) =
            run_conjugate_to_completion(&ledger, &decoded, &cards);
        let field = J::parse(&solution).unwrap();
        let mut values: Vec<_> = field
            .get("temperature")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect();
        values.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(
            values.len(),
            4,
            "the analytic oracle requires the imported unit tetra"
        );

        // Unit tetra: each row-sum capacity is C=15/24=0.625 J/K.
        // Three driven vertices are 330 K. The remaining scalar equation is
        // C*(T-new - T-old) + dt*k((T-new+3*330)/4)/2*(T-new-330)=0.
        // This reference uses no production assembly, matrix or nonlinear solve.
        let mut expected = 300.0;
        for _ in 0..2 {
            let (mut low, mut high) = (expected, 330.0);
            for _ in 0..80 {
                let value = 0.5 * (low + high);
                let k = if kind == "nonlinear" {
                    0.02 * ((value + 3.0 * 330.0) / 4.0) - 4.0
                } else {
                    2.0
                };
                let residual = 0.625 * (value - expected) + 0.25 * 0.5 * k * (value - 330.0);
                if residual > 0.0 {
                    high = value;
                } else {
                    low = value;
                }
            }
            expected = 0.5 * (low + high);
        }
        close(values[0], expected, 2e-7);
        for &fixed in &values[1..] {
            close(fixed, 330.0, 0.0);
        }
        close(receipt_number_field(&qoi, "value"), 330.0, 0.0);
        let receipt = J::parse(&conduction).unwrap();
        let time = receipt.get("transient").unwrap();
        close(n(time, "total_steps"), 3.0, 0.0);
        let energy = time.get("energy").unwrap();
        close(
            n(energy, "stored_change_j"),
            0.625 * (expected - 300.0 + 90.0),
            2e-7,
        );
        assert!(n(energy, "maximum_step_residual_j") <= 1e-6);
        if kind == "nonlinear" {
            let controls = time.get("nonlinear").unwrap();
            assert_eq!(controls.str_field("method"), Some("newton-fgmres"));
            assert!(n(controls, "total_updates") > 3.0);
            let mut updates = 0.0;
            for grid in ["coarse", "fine"] {
                for step in time.get(grid).unwrap().as_array().unwrap() {
                    let nonlinear = step.get("nonlinear").unwrap();
                    assert!(n(nonlinear, "residual_j") <= n(nonlinear, "threshold_j"));
                    assert!(n(nonlinear, "updates") <= n(controls, "max_updates_per_step"));
                    assert!(
                        n(step, "krylov_iterations")
                            <= n(controls, "max_krylov_iterations_per_step")
                    );
                    updates += n(nonlinear, "updates");
                }
            }
            close(n(controls, "total_updates"), updates, 0.0);
            // The receipt does not publish each step's linear-solver label;
            // its nonlinear controls name the Newton-FGMRES method.
            assert_eq!(controls.str_field("method"), Some("newton-fgmres"));
        } else {
            assert!(matches!(time.get("nonlinear"), Some(J::Null)));
        }
        fields.push((run, conduction, solution, values));
    }
    assert_eq!(
        fields[0], fields[3],
        "nonlinear state and work replay exactly"
    );
    assert!(
        (fields[0].3[0] - fields[1].3[0]).abs() > 1.0,
        "freezing conductivity at the initial temperature changes the physical answer"
    );
    for (&curve, &scalar) in fields[1].3.iter().zip(&fields[2].3) {
        close(curve, scalar, 2e-10);
    }
}

#[test]
fn g0_native_transient_nonlinear_domain_failure_publishes_no_endpoint() {
    let bytes = tetra_stl();
    let mut spec = driven_face_project(&bytes);
    spec.power.as_mut().unwrap()[0].watts.value = 1e6;
    let cards = transient_conductivity_cards("nonlinear");
    rebind_to(&mut spec, &cards);
    let ledger = Ledger::open(":memory:").unwrap();
    import_fixture(&ledger, &spec, bytes);
    let error = run_solve(
        &ledger,
        &CancelGate::new_clock_free(),
        &mut benign_clock(),
        &decode(&spec),
        &cards,
        &mut Vec::new(),
    )
    .unwrap_err();
    assert_eq!(error.code, "cli-solve-conduction-transient", "{error:?}");
    assert_eq!(error.stage, Some("conduction"));
    assert_eq!(
        stage_receipt_hashes(&ledger, error.run.as_ref().unwrap()).len(),
        4
    );
}

#[test]
fn g0_native_transient_refuses_steady_only_combinations_before_a_field_is_published() {
    for variant in ["adaptive", "adjoint"] {
        let bytes = tetra_stl();
        let mut spec = conduction_fixture_project(7, &bytes);
        declaration(&mut spec, 1000.0, 2.0);
        if variant == "adaptive" {
            spec.solver.as_mut().unwrap().fidelity = "adaptive".to_string();
        }
        if variant == "adjoint" {
            spec.outputs.as_mut().unwrap().push(OutputRequest {
                name: "temperature-max-adjoint".to_string(),
                kind: "report".to_string(),
                region: None,
            });
        }
        let ledger = Ledger::open(":memory:").unwrap();
        import_fixture(&ledger, &spec, bytes);
        let error = run_solve(
            &ledger,
            &CancelGate::new_clock_free(),
            &mut benign_clock(),
            &decode(&spec),
            &fixture_cards(),
            &mut Vec::new(),
        )
        .unwrap_err();
        assert_eq!(
            error.code, "cli-solve-conduction-transient",
            "{variant}: {error:?}"
        );
        assert_eq!(error.stage, Some("conduction"));
        assert_eq!(
            stage_receipt_hashes(&ledger, error.run.as_ref().unwrap()).len(),
            4
        );
    }
}


#[test]
fn g1_g3_g5_native_transient_spatial_ladder_shares_time_work_and_retains_final_mesh() {
    let mut repeated = None;
    for allowance in [12, 24, 36, 36] {
        let bytes = tetra_stl();
        let mut spec = conduction_fixture_project(7, &bytes);
        declaration(&mut spec, 100.0, 2.0);
        spec.solver.as_mut().unwrap().fidelity = "ladder".into();
        spec.cooling.as_mut().unwrap().conduction.as_mut().unwrap()
            .transient.as_mut().unwrap().max_steps = allowance;
        let ledger = Ledger::open(":memory:").unwrap();
        import_fixture(&ledger, &spec, bytes);
        let (run, qoi, conduction, field) =
            run_conjugate_to_completion(&ledger, &decode(&spec), &fixture_cards());
        let receipt = J::parse(&conduction).unwrap();
        let ladder = receipt.get("ladder").unwrap();
        let rungs = ladder.get("rungs").unwrap().as_array().unwrap();
        assert_eq!(rungs.len(), (allowance / 12) as usize);
        for pair in rungs.windows(2) {
            close(n(&pair[1], "tets"), 8.0 * n(&pair[0], "tets"), 0.0);
            close(n(&pair[1], "h_m"), 0.5 * n(&pair[0], "h_m"), 1e-13);
        }
        close(n(receipt.get("mesh").unwrap(), "elements"),
            n(rungs.last().unwrap(), "tets"), 0.0);
        let time = receipt.get("transient").unwrap();
        close(n(time, "total_steps"), 12.0, 0.0);
        close(n(time, "final_time_s"), 2.0, 0.0);
        let combined = ladder.get("space_time").unwrap();
        close(n(combined, "forward_steps_completed"), allowance as f64, 0.0);
        close(n(combined, "max_forward_steps"), allowance as f64, 0.0);
        assert_eq!(combined.get("rungs").unwrap().as_array().unwrap().len(), rungs.len());
        assert_eq!(combined.get("final_temporal_half_width_k"),
            time.get("temporal_error").unwrap().get("estimated_half_width_k"));
        assert_eq!(ladder.str_field("stop"),
            Some(if allowance < 36 { "time-step-budget" } else { "complete" }));
        close(receipt_number_field(&qoi, "value"),
            n(time.get("temporal_error").unwrap(), "fine_final_k"), 0.0);
        let qoi_json = J::parse(&qoi).unwrap();
        let terms = qoi_json.get("budget").unwrap().as_array().unwrap()[0]
            .get("terms").unwrap().as_array().unwrap();
        let discretization = terms.iter()
            .find(|term| term.str_field("kind") == Some("discretization")).unwrap();
        if let Some(total) = combined.f64_field("estimated_half_width_k") {
            close(total, n(combined, "spatial_half_width_k")
                + n(combined, "final_temporal_half_width_k"), 0.0);
            assert_eq!(discretization.str_field("state"), Some("interval"));
            assert_eq!(discretization.get("derivation").unwrap().str_field("method"),
                Some("spatial-gci-plus-temporal-order-one"));
        } else {
            assert_eq!(discretization.str_field("state"), Some("no-data"),
                "partial or coincident convergence evidence cannot fill the full budget");
        }
        if allowance == 36 {
            let current = (run, qoi, conduction, field);
            if let Some(previous) = &repeated {
                assert_eq!(previous, &current, "same spatial/temporal work replays exactly");
            } else { repeated = Some(current); }
        }
    }
}


fn capacity_history_time(spec: &mut ProjectSpec) -> &mut ConductionTransient {
    spec.cooling.as_mut().unwrap().conduction.as_mut().unwrap()
        .transient.as_mut().unwrap()
}

fn capacity_history(
    spec: &mut ProjectSpec, kind: fs_project::TransientBoundaryTarget, values: &[(f64, f64)],
) {
    let target = spec.cooling.as_ref().unwrap().conduction.as_ref().unwrap()
        .boundaries[0].target.clone();
    capacity_history_time(spec).boundary_schedules = vec![fs_project::TransientBoundarySchedule {
        target, kind, source: "manufactured boundary cycle for native reverse verification".into(),
        steps: values.iter().map(|&(until, value)| fs_project::TransientBoundaryStep {
            until: QtyAny::new(until, fs_project::spec::dims::TIME),
            value: QtyAny::new(value, kind.dims()),
        }).collect(),
    }];
}

fn capacity_history_run(
    spec: &ProjectSpec, cards: &CardPackSet, output: Option<&str>,
) -> (J, Vec<f64>) {
    let mut spec = spec.clone();
    if let Some(name) = output {
        spec.outputs.as_mut().unwrap().push(OutputRequest {
            name: name.into(), kind: "report".into(), region: None,
        });
    }
    let decoded = decode(&spec);
    assert!(decoded.findings().is_empty(), "{:?}", decoded.findings());
    let ledger = Ledger::open(":memory:").unwrap();
    import_fixture(&ledger, &spec, tetra_stl());
    let (_, _, receipt, field) = run_conjugate_to_completion(&ledger, &decoded, cards);
    let field = J::parse(&field).unwrap().get("temperature").unwrap().as_array().unwrap()
        .iter().map(|value| value.as_f64().unwrap()).collect();
    (J::parse(&receipt).unwrap(), field)
}

fn capacity_history_gradient(receipt: &J) -> &J {
    receipt.get("transient").unwrap().get("adjoint").unwrap()
}

fn capacity_history_value(receipt: &J, field: &[f64], peak: bool) -> f64 {
    if peak {
        n(receipt.get("transient").unwrap().get("sampled_peak").unwrap(), "value_k")
    } else {
        field.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    }
}

#[test]
fn g1_capacity_boundary_history_reverse_retains_robin_and_power_controls_at_real_peaks() {
    for radiating in [false, true] {
        let mut spec = conduction_fixture_project(7, &tetra_stl());
        declaration(&mut spec, 60.0, 2.0);
        capacity_history_time(&mut spec).max_step.value = 0.35;
        spec.power.as_mut().unwrap()[0].watts.value = 2.0;
        spec.cooling.as_mut().unwrap().conduction.as_mut().unwrap().boundaries[0].condition =
            ThermalBoundaryCondition::Convection {
                coefficient: QtyAny::new(2.0, fs_project::spec::dims::HEAT_TRANSFER_COEFFICIENT),
                reference_temperature: QtyAny::new(293.15, fs_project::spec::dims::TEMPERATURE),
            };
        let cards = if radiating {
            let (cards, identity) = radiation_product::emissivity_cards(&fixture_cards(), 0.6);
            radiation_product::declare(&mut spec, &identity, "air", 293.15);
            cards
        } else { fixture_cards() };
        spec.solver.as_mut().unwrap().tolerance_rel = 1e-12;
        spec.envelope.as_mut().unwrap().ambient_lo.value = 280.0;
        spec.envelope.as_mut().unwrap().ambient_hi.value = 345.0;
        capacity_history(&mut spec, fs_project::TransientBoundaryTarget::ConvectionTemperature,
            &[(0.4, 340.0), (2.0, 285.0)]);
        let (plain, plain_field) = capacity_history_run(&spec, &cards, None);
        for peak in [false, true] {
            let output = if peak { "temperature-sampled-peak-adjoint" }
                else { "temperature-final-adjoint" };
            let (receipt, field) = capacity_history_run(&spec, &cards, Some(output));
            assert_eq!(field, plain_field, "reverse reconstruction cannot change accepted heat history");
            let gradient = capacity_history_gradient(&receipt);
            close(n(gradient, "value_k"), capacity_history_value(&plain, &plain_field, peak), 0.0);
            let robin = &gradient.get("robin").unwrap().as_array().unwrap()[0];
            close(n(robin, "dtemperature_dreference_k_per_k"), 0.0, 0.0);
            assert_eq!(robin.get("reference_history_held_fixed"), Some(&J::Bool(true)));
            if peak {
                assert!(n(gradient, "time_s") > 0.0 && n(gradient, "time_s") < 2.0);
                let selected = n(gradient, "state_index") as usize;
                for interval in &gradient.get("intervals").unwrap().as_array().unwrap()[selected..] {
                    for power in interval.get("regional_power").unwrap().as_array().unwrap() {
                        close(n(power, "dtemperature_ddelivered_watts_k_per_w"), 0.0, 0.0);
                    }
                }
            }
            for coordinate in ["power", "log-h"] {
                let epsilon: f64 = if coordinate == "power" { 1e-3 } else { 1e-4 };
                let mut plus = spec.clone();
                let mut minus = spec.clone();
                for (child, direction) in [(&mut plus, 1.0), (&mut minus, -1.0)] {
                    if coordinate == "power" {
                        child.power.as_mut().unwrap()[0].watts.value += direction * epsilon;
                    } else {
                        let ThermalBoundaryCondition::Convection { coefficient, .. } =
                            &mut child.cooling.as_mut().unwrap().conduction.as_mut().unwrap().boundaries[0].condition
                            else { panic!("original prescribed Robin owner"); };
                        coefficient.value *= (direction * epsilon).exp();
                    }
                }
                let (plus_receipt, plus_field) = capacity_history_run(&plus, &cards, None);
                let (minus_receipt, minus_field) = capacity_history_run(&minus, &cards, None);
                let expected = (capacity_history_value(&plus_receipt, &plus_field, peak)
                    - capacity_history_value(&minus_receipt, &minus_field, peak)) / (2.0 * epsilon);
                let actual = if coordinate == "power" {
                    n(&gradient.get("regional_power").unwrap().as_array().unwrap()[0],
                        "dtemperature_duniform_added_watts_k_per_w")
                } else { n(robin, "dtemperature_dlog_htc_k") };
                close(actual, expected, 5e-6 + 3e-4 * expected.abs());
            }
        }
    }
}

#[test]
fn g1_capacity_history_reverse_keeps_dynamic_prescribed_lifts_and_signed_flux_inputs() {
    // One unprescribed vertex keeps the original capacity owner in its
    // admitted domain. The source and initial state remain independent of
    // three prescribed vertices whose values switch during reconstruction.
    let mut spec = driven_face_project(&tetra_stl());
    capacity_history_time(&mut spec).horizon.value = 1.0;
    capacity_history_time(&mut spec).max_step.value = 0.6;
    capacity_history_time(&mut spec).initial_temperature =
        fs_project::TransientInitialTemperature::Uniform(
            QtyAny::new(345.0, fs_project::spec::dims::TEMPERATURE));
    spec.power.as_mut().unwrap()[0].watts.value = 1.5;
    let cards = transient_conductivity_cards("nonlinear");
    rebind_to(&mut spec, &cards);
    spec.solver.as_mut().unwrap().tolerance_rel = 1e-12;
    capacity_history(&mut spec, fs_project::TransientBoundaryTarget::FixedTemperature,
        &[(0.3, 310.0), (0.7, 300.0), (1.0, 305.0)]);
    let (receipt, field) = capacity_history_run(&spec, &cards, Some("temperature-final-adjoint"));
    let gradient = capacity_history_gradient(&receipt);
    assert!(n(gradient, "value_k") > 305.0 + 0.01,
        "the functional must select the evolving free vertex");
    let bath = &gradient.get("prescribed_temperature").unwrap()
        .get("boundaries").unwrap().as_array().unwrap()[0];
    assert_eq!(bath.get("boundary_history_held_fixed"), Some(&J::Bool(true)));
    close(n(bath, "dtemperature_dprescribed_temperature_k_per_k"), 0.0, 0.0);
    let epsilon = 1e-3;
    let mut plus = spec.clone();
    let mut minus = spec.clone();
    plus.power.as_mut().unwrap()[0].watts.value += epsilon;
    minus.power.as_mut().unwrap()[0].watts.value -= epsilon;
    let (plus_receipt, plus_field) = capacity_history_run(&plus, &cards, None);
    let (minus_receipt, minus_field) = capacity_history_run(&minus, &cards, None);
    let expected = (capacity_history_value(&plus_receipt, &plus_field, false)
        - capacity_history_value(&minus_receipt, &minus_field, false)) / (2.0 * epsilon);
    close(n(&gradient.get("regional_power").unwrap().as_array().unwrap()[0],
        "dtemperature_duniform_added_watts_k_per_w"), expected, 5e-6 + 3e-4 * expected.abs());
    assert_eq!(field, capacity_history_run(&spec, &cards, None).1);

    // Uniform delivered power adds the same temperature at every tetra vertex:
    // dT/dP = horizon / (capacity * volume) = 1/(60/6) K/W, independently of
    // the nonuniform, signed prescribed surface-flux history.
    let mut flux = conduction_fixture_project(7, &tetra_stl());
    declaration(&mut flux, 60.0, 1.0);
    flux.solver.as_mut().unwrap().tolerance_rel = 1e-12;
    flux.cooling.as_mut().unwrap().conduction.as_mut().unwrap().boundaries[0].condition =
        ThermalBoundaryCondition::HeatFlux {
            outward_flux: QtyAny::new(99.0, fs_project::spec::dims::HEAT_FLUX),
        };
    capacity_history(&mut flux, fs_project::TransientBoundaryTarget::HeatFlux,
        &[(0.3, 2.0), (0.6, -1.0), (1.0, 3.0)]);
    let (receipt, _) = capacity_history_run(&flux, &fixture_cards(), Some("temperature-final-adjoint"));
    let gradient = capacity_history_gradient(&receipt);
    assert!(gradient.get("prescribed_heat_flux").is_none(),
        "an unused static flux is not a history-amplitude control");
    close(n(&gradient.get("regional_power").unwrap().as_array().unwrap()[0],
        "dtemperature_duniform_added_watts_k_per_w"), 0.1, 2e-7);
}

fn coating(spec: &mut ProjectSpec, target: &str, capacity: f64) {
    capacity_history_time(spec).surface_capacities.push(fs_project::TransientSurfaceCapacity {
        target: target.into(),
        areal_heat_capacity: QtyAny::new(capacity, fs_project::spec::dims::AREAL_HEAT_CAPACITY),
        source: "synthetic bonded coating, additional to the original volume capacity".into(),
    });
}

#[test]
fn g1_native_coating_storage_changes_the_same_thermal_field_and_zero_is_an_exact_identity() {
    // Equal face areas and equal volume nodal weights keep uniform heating
    // exactly uniform: dT/dt = P / (C_volume V + C_surface A).
    let root3 = 3.0_f64.sqrt();
    let points = [
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
        [0.5, root3 / 2.0, 0.0], [0.5, root3 / 6.0, (2.0_f64 / 3.0).sqrt()],
    ];
    let mut mesh = String::from("solid enclosure\n");
    for [a, b, c] in [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]] {
        mesh.push_str(&facet(points[a], points[b], points[c]));
    }
    mesh.push_str("endsolid enclosure\n");
    let bytes = mesh.into_bytes();
    let volume = 2.0_f64.sqrt() / 12.0;
    let area = root3;
    let mut fields = Vec::new();
    for areal in [None, Some(0.0), Some(25.0), Some(50.0)] {
        let mut spec = conduction_fixture_project(7, &bytes);
        declaration(&mut spec, 100.0, 2.0);
        spec.solver.as_mut().unwrap().tolerance_rel = 1e-12;
        spec.cooling.as_mut().unwrap().conduction.as_mut().unwrap().boundaries[0].condition =
            ThermalBoundaryCondition::HeatFlux {
                outward_flux: QtyAny::new(0.0, fs_project::spec::dims::HEAT_FLUX),
            };
        if let Some(capacity) = areal { coating(&mut spec, "air", capacity); }
        let ledger = Ledger::open(":memory:").unwrap();
        import_fixture(&ledger, &spec, bytes.clone());
        let (_, qoi, conduction, solution) =
            run_conjugate_to_completion(&ledger, &decode(&spec), &fixture_cards());
        let expected = 293.15 + 10.0 / (100.0 * volume + areal.unwrap_or(0.0) * area);
        close(receipt_number_field(&qoi, "value"), expected, 2e-9);
        let field = J::parse(&solution).unwrap();
        let temperatures = field.get("temperature").unwrap().as_array().unwrap();
        for value in temperatures { close(value.as_f64().unwrap(), expected, 2e-9); }
        fields.push(temperatures.to_vec());
        let parsed = J::parse(&conduction).unwrap();
        let time = parsed.get("transient").unwrap();
        let energy = time.get("energy").unwrap();
        close(n(energy, "stored_change_j"), 10.0, 2e-7);
        close(n(energy, "integrated_net_input_j"), 10.0, 2e-7);
        assert!(n(energy, "maximum_step_residual_j") <= 1e-6);
        if let Some(capacity) = areal {
            let storage = time.get("surface_storage").unwrap();
            close(n(storage, "total_capacity_j_k"), capacity * area, 2e-12);
            let row = &storage.get("surfaces").unwrap().as_array().unwrap()[0];
            close(n(row, "area_m2"), area, 2e-13);
            close(n(row, "boundary_faces"), 4.0, 0.0);
            assert_eq!(row.str_field("target"), Some("air"));
        } else {
            assert!(time.get("surface_storage").is_none());
        }
    }
    assert_eq!(fields[0], fields[1], "zero storage preserves the original capacity operator");
    assert_ne!(fields[1], fields[2], "the coating changes the physical solve, not only its report");
}

#[test]
fn g1_native_coating_on_prescribed_nodes_retains_its_reservoir_storage_reaction() {
    let bytes = tetra_stl();
    let mut values = Vec::new();
    for areal in [None, Some(6.0)] {
        let mut spec = driven_face_project(&bytes);
        if let Some(capacity) = areal { coating(&mut spec, "driven-face", capacity); }
        let ledger = Ledger::open(":memory:").unwrap();
        import_fixture(&ledger, &spec, bytes.clone());
        let (_, _, conduction, solution) =
            run_conjugate_to_completion(&ledger, &decode(&spec), &fixture_cards());
        let parsed = J::parse(&conduction).unwrap();
        let energy = parsed.get("transient").unwrap().get("energy").unwrap();
        values.push((J::parse(&solution).unwrap().get("temperature").unwrap().clone(),
            n(energy, "stored_change_j"), n(energy, "integrated_net_input_j")));
        assert!(n(energy, "maximum_step_residual_j") <= 1e-6);
    }
    assert_eq!(values[0].0, values[1].0,
        "storage only on prescribed nodes cannot alter the original free-node response");
    let added_j = 6.0 * (3.0_f64.sqrt() / 2.0) * (330.0 - 300.0);
    close(values[1].1 - values[0].1, added_j, 2e-7);
    close(values[1].2 - values[0].2, added_j, 2e-7);
}

#[test]
fn g1_native_coating_trajectory_adjoints_keep_bulk_capacity_controls_physical() {
    for radiating in [false, true] {
        let mut spec = conduction_fixture_project(7, &tetra_stl());
        declaration(&mut spec, 60.0, 2.0);
        capacity_history_time(&mut spec).max_step.value = 0.35;
        spec.power.as_mut().unwrap()[0].watts.value = 2.0;
        spec.cooling.as_mut().unwrap().conduction.as_mut().unwrap().boundaries[0].condition =
            ThermalBoundaryCondition::Convection {
                coefficient: QtyAny::new(2.0, fs_project::spec::dims::HEAT_TRANSFER_COEFFICIENT),
                reference_temperature: QtyAny::new(293.15, fs_project::spec::dims::TEMPERATURE),
            };
        let cards = if radiating {
            let (cards, identity) = radiation_product::emissivity_cards(&fixture_cards(), 0.6);
            radiation_product::declare(&mut spec, &identity, "air", 293.15);
            cards
        } else { fixture_cards() };
        spec.solver.as_mut().unwrap().tolerance_rel = 1e-12;
        spec.envelope.as_mut().unwrap().ambient_lo.value = 280.0;
        spec.envelope.as_mut().unwrap().ambient_hi.value = 345.0;
        capacity_history(&mut spec, fs_project::TransientBoundaryTarget::ConvectionTemperature,
            &[(0.4, 340.0), (2.0, 285.0)]);
        coating(&mut spec, "air", 20.0);

        let (plain, plain_field) = capacity_history_run(&spec, &cards, None);
        let mut derivatives = Vec::new();
        for peak in [false, true] {
            let output = if peak { "temperature-sampled-peak-adjoint" }
                else { "temperature-final-adjoint" };
            let (receipt, field) = capacity_history_run(&spec, &cards, Some(output));
            assert_eq!(field, plain_field, "the coated forward trajectory must remain unchanged");
            let gradient = capacity_history_gradient(&receipt);
            close(n(gradient, "value_k"), capacity_history_value(&plain, &plain_field, peak), 0.0);
            if peak {
                assert!(n(gradient, "time_s") > 0.0 && n(gradient, "time_s") < 2.0);
                let selected = n(gradient, "state_index") as usize;
                for interval in &gradient.get("intervals").unwrap().as_array().unwrap()[selected..] {
                    for power in interval.get("regional_power").unwrap().as_array().unwrap() {
                        close(n(power, "dtemperature_ddelivered_watts_k_per_w"), 0.0, 0.0);
                    }
                }
            }
            derivatives.push((peak, receipt));
        }

        // Reuse each pair of real perturbed trajectories for both objectives.
        // Coating capacity never changes in any of these controls.
        for coordinate in ["volume-capacity", "power", "initial-temperature"] {
            let epsilon = if coordinate == "volume-capacity" { 1e-4 } else { 1e-3 };
            let mut plus = spec.clone();
            let mut minus = spec.clone();
            for (child, direction) in [(&mut plus, 1.0), (&mut minus, -1.0)] {
                match coordinate {
                    "volume-capacity" => {
                        for row in &mut capacity_history_time(child).capacities {
                            row.volumetric_heat_capacity.value *= 1.0 + direction * epsilon;
                        }
                    }
                    "power" => child.power.as_mut().unwrap()[0].watts.value += direction * epsilon,
                    "initial-temperature" => {
                        let fs_project::TransientInitialTemperature::Uniform(temperature) =
                            &mut capacity_history_time(child).initial_temperature
                            else { panic!("explicit original initial state"); };
                        temperature.value += direction * epsilon;
                    }
                    _ => unreachable!(),
                }
            }
            let (plus_receipt, plus_field) = capacity_history_run(&plus, &cards, None);
            let (minus_receipt, minus_field) = capacity_history_run(&minus, &cards, None);
            for &(peak, ref receipt) in &derivatives {
                let gradient = capacity_history_gradient(receipt);
                let expected = (capacity_history_value(&plus_receipt, &plus_field, peak)
                    - capacity_history_value(&minus_receipt, &minus_field, peak)) / (2.0 * epsilon);
                let actual = match coordinate {
                    "volume-capacity" => n(gradient, "dtemperature_dcapacity_multiplier_k"),
                    "power" => n(&gradient.get("regional_power").unwrap().as_array().unwrap()[0],
                        "dtemperature_duniform_added_watts_k_per_w"),
                    "initial-temperature" => n(gradient, "dtemperature_duniform_initial_k_per_k"),
                    _ => unreachable!(),
                };
                close(actual, expected, 5e-6 + 3e-4 * expected.abs());
                if coordinate == "volume-capacity" && peak {
                    assert!(actual.abs() > 1e-4, "bulk storage has a nonzero physical influence");
                }
            }
        }
    }
}
