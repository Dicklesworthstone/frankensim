//! G1/G3/G5 native enclosure exchange: real import, material cards, fields and report.
use super::*;
use fs_project::{ConductionEnclosure, EnclosureRadiatingSurface, EnclosureViewFactorEvidence};

fn enclosure_project(card: &str) -> ProjectSpec {
    let mut spec = conduction_fixture_project(7, &tetra_stl());
    spec.assignments.as_mut().unwrap()[0].allow_overlap = true;
    for (name, normal) in [("wall-x", [1.0, 0.0, 0.0]), ("wall-z", [0.0, 0.0, 1.0])] {
        spec.assembly.as_mut().unwrap().push(EntityDecl::Surface {
            parent: "enclosure".into(),
            name: name.into(),
            display: "Manufactured radiating patch".into(),
            expect_id: None,
        });
        spec.assignments.as_mut().unwrap().push(GeometryAssignment {
            artifact: "enclosure".into(),
            target: name.into(),
            length_unit: "m".into(),
            selector: MeshSelector::HalfSpace {
                normal,
                offset: 0.0,
                side: HalfSpaceSide::AtMost,
                tolerance: 0.0,
            },
            allow_overlap: true,
        });
    }
    let setup = spec.cooling.as_mut().unwrap().conduction.as_mut().unwrap();
    setup.boundaries = [("wall-x", 290.0), ("wall-z", 310.0)]
        .into_iter()
        .map(|(name, reference)| ThermalBoundary {
            target: name.into(),
            condition: ThermalBoundaryCondition::Convection {
                coefficient: QtyAny::new(10.0, fs_project::spec::dims::HEAT_TRANSFER_COEFFICIENT),
                reference_temperature: QtyAny::new(reference, fs_project::spec::dims::TEMPERATURE),
            },
        })
        .collect();
    setup.adiabatic_remainder = true;
    setup.enclosure_radiation = Some(ConductionEnclosure {
        emissivity_response: None,
        spatial_model: None,
        ambient_temperature: None,
        surfaces: ["wall-x", "wall-z"]
            .into_iter()
            .enumerate()
            .map(|(i, target)| EnclosureRadiatingSurface {
                name: format!("radiator-{i}"),
                target: target.into(),
                card: card.into(),
                claim: None,
                query_temperature: QtyAny::new(300.0, fs_project::spec::dims::TEMPERATURE),
            })
            .collect(),
        view_factors: vec![vec![0.0, 1.0], vec![1.0, 0.0]],
        // This is an exact algebraic exchange oracle. The test does not claim
        // that two tetrahedral faces form an actual opaque geometric enclosure.
        evidence: EnclosureViewFactorEvidence::Analytic {
            geometry: "manufactured-equal-area-two-patch-closure; not finite-geometry view factors"
                .into(),
        },
        closure_tolerance: 1e-12,
        reciprocity_relative_tolerance: 1e-12,
        max_iterations: 128,
        temperature_tolerance: QtyAny::new(1e-9, fs_project::spec::dims::TEMPERATURE),
        heat_tolerance: QtyAny::new(1e-6, fs_project::spec::dims::POWER),
        relaxation: 0.5,
    });
    spec.solver.as_mut().unwrap().tolerance_rel = 1e-10;
    spec.envelope.as_mut().unwrap().ambient_lo.value = 300.0;
    spec.envelope.as_mut().unwrap().ambient_hi.value = 300.0;
    spec
}

fn run_enclosure(spec: &ProjectSpec, cards: &CardPackSet) -> (J, J, String) {
    let source = print_sexpr(spec).unwrap();
    assert!(source.contains(":enclosure-radiation (enclosure-radiation"));
    let decoded = fs_project::parse_sexpr(&source).unwrap();
    assert!(decoded.findings().is_empty(), "{:?}", decoded.findings());
    let ledger = Ledger::open(":memory:").unwrap();
    import_fixture(&ledger, spec, tetra_stl());
    let (run, qoi, receipt, field) = run_conjugate_to_completion(&ledger, &decoded, cards);
    let hashes = stage_receipt_hashes(&ledger, &run);
    let report = String::from_utf8(artifact_bytes(&ledger, &hashes[6])).unwrap();
    let html = String::from_utf8(artifact_bytes(
        &ledger,
        &receipt_str_field(&report, "report_html"),
    ))
    .unwrap();
    let qoi = J::parse(&qoi).unwrap();
    assert!(qoi.path(&["model_form_sensitivity", "radiation"]).is_some());
    (J::parse(&receipt).unwrap(), J::parse(&field).unwrap(), html)
}

fn check_enclosure(receipt: &J, epsilon: f64) -> f64 {
    let radiation = receipt.get("radiation").unwrap();
    assert_eq!(
        radiation.str_field("model"),
        Some("closed-gray-diffuse-enclosure")
    );
    let surfaces = radiation.get("surfaces").unwrap().as_array().unwrap();
    assert_eq!(surfaces.len(), 2);
    assert_eq!(surfaces[0].str_field("name"), Some("radiator-0"));
    assert_eq!(surfaces[0].str_field("target"), Some("wall-x"));
    near(n(&surfaces[0], "area_m2"), 0.5, 1e-12);
    near(n(&surfaces[1], "area_m2"), 0.5, 1e-12);
    let a = n(&surfaces[0], "mean_temperature_k");
    let b = n(&surfaces[1], "mean_temperature_k");
    // Independent two-gray-surface formula, with stable fourth-power difference.
    let expected = SIGMA * 0.5 * (a - b) * (a + b) * (a * a + b * b) / (2.0 / epsilon - 1.0);
    assert!(
        expected.abs() > 1e-5,
        "the fixture must exercise mutual exchange"
    );
    near(n(&surfaces[0], "nonlinear_heat_w"), expected, 1e-6);
    near(n(&surfaces[1], "nonlinear_heat_w"), -expected, 1e-6);
    near(n(radiation, "radiative_out_w"), 0.0, 1e-6);
    near(n(radiation, "convective_out_w"), 5.0, 1e-5);
    near(n(radiation, "decomposition_residual_w"), 0.0, 1e-6);
    assert!(n(radiation, "max_heat_mismatch_w") <= 1e-6);
    assert!(n(radiation, "nonlinear_residual_w") <= n(radiation, "nonlinear_residual_threshold_w"));
    assert!(n(radiation, "solid_solves") > n(radiation, "surface_iterations"));
    expected.abs()
}

#[test]
fn g1_g3_native_enclosure_preserves_reflected_exchange_and_original_convection() {
    let mut transfer = Vec::new();
    for epsilon in [0.2, 0.85] {
        let (cards, card) = emissivity_cards(&fixture_cards(), epsilon);
        let spec = enclosure_project(&card);
        let (receipt, _, html) = run_enclosure(&spec, &cards);
        transfer.push(check_enclosure(&receipt, epsilon));
        assert!(html.contains("closed-gray-diffuse-enclosure"), "{html}");
        // A frozen enclosure load must not trigger a linear goal correction.
        let control = receipt.get("solver_control").unwrap();
        assert_ne!(control.str_field("mode"), Some("physical-goal-correction"));
    }
    assert!(
        transfer[1] > transfer[0],
        "the physical emissivity card must change exchange"
    );
}

#[test]
fn g1_open_native_cavity_preserves_reflection_and_external_bath_heat_in_both_directions() {
    let epsilon = 0.7;
    let view = 0.35;
    let (cards, card) = emissivity_cards(&fixture_cards(), epsilon);
    for ambient in [280.0_f64, 340.0] {
        let mut spec = enclosure_project(&card);
        let declaration = spec.cooling.as_mut().unwrap().conduction.as_mut().unwrap()
            .enclosure_radiation.as_mut().unwrap();
        declaration.ambient_temperature = Some(QtyAny::new(ambient, fs_project::spec::dims::TEMPERATURE));
        declaration.view_factors = vec![vec![0.0, view], vec![view, 0.0]];
        let (receipt, _, html) = run_enclosure(&spec, &cards);
        let radiation = receipt.get("radiation").unwrap();
        assert_eq!(radiation.str_field("model"), Some("open-gray-diffuse-enclosure"));
        let surfaces = radiation.get("surfaces").unwrap().as_array().unwrap();
        assert_eq!(surfaces.len(), 2, "the bath is not a third solid surface");
        let emission = surfaces.iter().map(|surface| {
            let t = n(surface, "mean_temperature_k");
            SIGMA * (t - ambient) * (t + ambient) * (t*t + ambient*ambient)
        }).collect::<Vec<_>>();
        let reflected = (1.0 - epsilon) * view;
        let delta_j = [
            epsilon * (emission[0] + reflected * emission[1]) / (1.0 - reflected*reflected),
            epsilon * (emission[1] + reflected * emission[0]) / (1.0 - reflected*reflected),
        ];
        let heat = [0.5 * (delta_j[0] - view*delta_j[1]), 0.5 * (delta_j[1] - view*delta_j[0])];
        for i in 0..2 {
            near(n(&surfaces[i], "nonlinear_heat_w"), heat[i], 1e-6);
            near(n(&surfaces[i], "ambient_view_factor"), 1.0 - view, 1e-14);
        }
        let bath_absorbs = 0.5 * (1.0 - view) * (delta_j[0] + delta_j[1]);
        assert!(bath_absorbs.abs() > 0.1);
        assert_eq!(bath_absorbs > 0.0, ambient < 300.0);
        near(n(radiation, "ambient_absorbed_w"), bath_absorbs, 1e-6);
        near(n(radiation, "nonlinear_radiative_out_w"), heat.iter().sum(), 1e-6);
        near(n(radiation, "enclosure_energy_closure_w"), 0.0, 1e-6);
        near(n(radiation, "convective_out_w") + n(radiation, "radiative_out_w"), 5.0, 1e-5);
        near(n(radiation, "decomposition_residual_w"), 0.0, 1e-6);
        assert!(html.contains("open-gray-diffuse-enclosure"));
    }
}

#[test]
fn g3_g5_native_enclosure_rebinds_refined_traces_and_replays_exact_fields() {
    let (cards, card) = emissivity_cards(&fixture_cards(), 0.7);
    let mut spec = enclosure_project(&card);
    spec.solver.as_mut().unwrap().fidelity = "ladder".into();
    let (a, field_a, _) = run_enclosure(&spec, &cards);
    let (b, field_b, _) = run_enclosure(&spec, &cards);
    assert_eq!(a, b);
    assert_eq!(field_a, field_b);
    check_enclosure(&a, 0.7);
    let rungs = a.path(&["ladder", "rungs"]).unwrap().as_array().unwrap();
    assert!(
        rungs.len() >= 2,
        "the test must exercise actual spatial refinement"
    );
    assert!(n(rungs.last().unwrap(), "tets") > n(&rungs[0], "tets"));
}

#[test]
fn g1_native_enclosure_adaptive_preserves_reflection_and_measures_discretization() {
    let epsilon = 0.7;
    let (cards, card) = emissivity_cards(&fixture_cards(), epsilon);
    let mut spec = enclosure_project(&card);
    spec.solver.as_mut().unwrap().fidelity = "adaptive".into();
    spec.solver.as_mut().unwrap().tolerance_rel = 1e-8;
    spec.budgets.as_mut().unwrap().accuracy_rel = 0.2;
    let declaration = spec.cooling.as_mut().unwrap().conduction.as_mut().unwrap()
        .enclosure_radiation.as_mut().unwrap();
    declaration.temperature_tolerance.value = 1e-11;
    declaration.heat_tolerance.value = 1e-10;
    let decoded = fs_project::parse_sexpr(&print_sexpr(&spec).unwrap()).unwrap();
    assert!(decoded.findings().is_empty(), "{:?}", decoded.findings());
    let ledger = Ledger::open(":memory:").unwrap();
    import_fixture(&ledger, &spec, tetra_stl());
    let (_, qoi, receipt, field) = run_conjugate_to_completion(&ledger, &decoded, &cards);
    let (qoi, receipt, field) = (J::parse(&qoi).unwrap(), J::parse(&receipt).unwrap(), J::parse(&field).unwrap());
    check_enclosure(&receipt, epsilon);
    assert!(receipt.get("temperature_contact").is_none());
    assert_eq!(receipt.get("conjugate"), Some(&J::Null));
    assert_eq!(receipt.get("solver_control"), Some(&J::Null));
    let adaptive = receipt.get("adaptive").unwrap();
    assert_eq!(adaptive.str_field("status"), Some("observed-tolerance-met"));
    assert!(n(adaptive, "solved_meshes") > 1.0);
    assert_eq!(adaptive.get("continuum_error_bound"), Some(&J::Bool(false)));
    let history = adaptive.get("history").unwrap().as_array().unwrap();
    assert!(!history.is_empty());
    for row in history {
        let balance = row.get("algebraic_balance").unwrap();
        assert_eq!(balance.str_field("comparison_model"), Some("enclosure-full-transpose"));
        for key in ["radiation_feedback", "enclosure_feedback"] {
            assert_eq!(balance.get(key), Some(&J::Bool(true)));
        }
        for key in ["open_enclosure", "air_reference_feedback"] {
            assert_eq!(balance.get(key), Some(&J::Bool(false)));
        }
        assert_eq!(row.get("coupled_adjoint"), Some(&J::Null));
        assert_eq!(n(row, "probe_tets"), 8.0 * n(row, "tets"));
        assert_eq!(n(row, "interface_pairs"), 0.0);
        assert!(n(row, "absolute_contribution_sum_k") > 0.0);
        let measured = n(row, "measured_change_k");
        near(n(row, "signed_linear_change_k") + n(row, "linearization_remainder_k")
            + n(row, "maximum_remainder_k"), measured, 1e-9);
        assert!(n(row, "estimated_change_k") + 1e-12 >= measured.abs());
        assert!(n(row, "dual_residual") <= 1e-9);
    }
    let last = history.last().unwrap();
    let goal = &qoi.get("qoi").unwrap().as_array().unwrap()[0];
    let selected = n(goal, "witness_vertex") as usize;
    assert_eq!(n(goal, "value"), field.get("temperature").unwrap().as_array().unwrap()[selected].as_f64().unwrap());
    near(n(goal, "value"), n(last, "t_max_k"), 1e-9);
    assert_eq!(goal.str_field("color"), Some("estimated"));
    let term = qoi.get("budget").unwrap().as_array().unwrap()[0].get("terms").unwrap()
        .as_array().unwrap().iter().find(|term| term.str_field("kind") == Some("discretization")).unwrap();
    assert_eq!(qoi.str_field("authority"), Some("estimated-candidate"));
    assert_eq!(term.str_field("state"), Some("interval"));
    assert_eq!(term.get("derivation").unwrap().str_field("method"), Some("adaptive-enrichment-order-one"));
    let half_width = 2.0 * n(last, "estimated_change_k").abs().max(n(last, "measured_change_k").abs());
    assert_eq!(n(term, "upper_kelvin").to_bits(), half_width.to_bits());
}

#[test]
fn g1_native_open_enclosure_adjoint_differentiates_each_original_emissivity_card() {
    let (cards, card) = emissivity_cards(&fixture_cards(), 0.7);
    let mut spec = enclosure_project(&card);
    let declaration = spec.cooling.as_mut().unwrap().conduction.as_mut().unwrap()
        .enclosure_radiation.as_mut().unwrap();
    declaration.ambient_temperature = Some(QtyAny::new(280.0, fs_project::spec::dims::TEMPERATURE));
    declaration.view_factors = vec![vec![0.0, 0.35], vec![0.35, 0.0]];
    declaration.temperature_tolerance.value = 1e-11;
    declaration.heat_tolerance.value = 1e-10;
    let (forward, original_field, _) = run_enclosure(&spec, &cards);
    let mut requested = spec.clone();
    requested.outputs.as_mut().unwrap().push(fs_project::spec::OutputRequest {
        name: "temperature-max-adjoint".into(), kind: "report".into(), region: None,
    });
    let (receipt, actual_field, html) = run_enclosure(&requested, &cards);
    assert_eq!(actual_field.get("temperature"), original_field.get("temperature"));
    assert_eq!(receipt.get("energy"), forward.get("energy"));
    assert!(html.contains("open-gray-diffuse-enclosure"));
    let gradient = receipt.get("nominal_adjoint").unwrap();
    let vertex = n(gradient, "selected_vertex") as usize;
    let controls: Vec<_> = gradient.get("parameters").unwrap().as_array().unwrap().iter()
        .filter(|row| row.str_field("target") == Some("radiation-emissivity")).collect();
    assert_eq!(controls.len(), 2, "shared source identity must not merge independent surfaces");
    for (surface, control) in controls.iter().enumerate() {
        let probe = |epsilon| {
            let (changed_cards, changed_card) = emissivity_cards(&cards, epsilon);
            let mut changed = spec.clone();
            changed.cooling.as_mut().unwrap().conduction.as_mut().unwrap()
                .enclosure_radiation.as_mut().unwrap().surfaces[surface].card = changed_card;
            let (_, field, _) = run_enclosure(&changed, &changed_cards);
            field.get("temperature").unwrap().as_array().unwrap()[vertex].as_f64().unwrap()
        };
        let difference = (probe(0.7001)-probe(0.6999))/0.0002;
        let actual = n(control, "derivative");
        assert!(actual.abs() > 1e-6);
        assert!((actual-difference).abs() < 2e-4*difference.abs().max(1e-4),
            "surface {surface}: source-card derivative {actual:e} versus complete physical change {difference:e}");
    }
}

#[test]
fn g0_native_enclosure_refuses_unsupported_bounds_and_bad_mesh_reciprocity() {
    let (cards, card) = emissivity_cards(&fixture_cards(), 0.85);
    for kind in ["mean-bound", "pointwise-adaptive", "unequal-area"] {
        let mut spec = enclosure_project(&card);
        match kind {
            "mean-bound" => spec.outputs.as_mut().unwrap().push(OutputRequest {
                name: "temperature-volume-mean-bound".into(),
                kind: "report".into(),
                region: None,
            }),
            "pointwise-adaptive" => {
                spec.solver.as_mut().unwrap().fidelity = "adaptive".into();
                spec.cooling.as_mut().unwrap().conduction.as_mut().unwrap()
                    .enclosure_radiation.as_mut().unwrap().spatial_model =
                    Some(fs_project::RadiationSpatialModel::Pointwise);
            }
            _ => {
                // The sloping tetrahedral face has area sqrt(3)/2, so an
                // equal-area F12=F21=1 declaration must fail at mesh binding.
                spec.assignments
                    .as_mut()
                    .unwrap()
                    .iter_mut()
                    .find(|row| row.target == "wall-z")
                    .unwrap()
                    .selector = MeshSelector::HalfSpace {
                    normal: [1.0, 1.0, 1.0],
                    offset: 1.0,
                    side: HalfSpaceSide::AtLeast,
                    tolerance: 0.0,
                };
            }
        }
        let ledger = Ledger::open(":memory:").unwrap();
        import_fixture(&ledger, &spec, tetra_stl());
        let error = run_solve(
            &ledger,
            &CancelGate::new_clock_free(),
            &mut benign_clock(),
            &decode(&spec),
            &cards,
            &mut Vec::new(),
        )
        .unwrap_err();
        match kind {
            "mean-bound" => {
                // The output's own admission refuses radiation before any
                // enclosure work; a build without the verifier refuses it by name.
                let code = if cfg!(feature = "thermal-verification") {
                    "cli-solve-mean-bound"
                } else {
                    "cli-solve-mean-bound-feature"
                };
                assert_eq!(error.code, code, "{kind}: {error:?}");
            }
            "pointwise-adaptive" => {
                assert_eq!(
                    error.code,
                    "cli-solve-conduction-pointwise-radiation",
                    "{kind}: {error:?}"
                );
                assert!(error.what.contains("pointwise"), "{kind}: {error:?}");
            }
            _ => {
                assert!(
                    error.what.contains("enclosure") || error.what.contains("reciprocity"),
                    "{kind}: {error:?}"
                );
            }
        }
    }
}
