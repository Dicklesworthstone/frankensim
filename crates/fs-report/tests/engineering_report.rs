//! Tests for deterministic HTML engineering report and JSON twin.
//!
//! Bead: `frankensim-extreal-program-f85xj.6.9`

use fs_evidence::Color;
use fs_ladder::{ConvergenceEvaluator, ConvergencePlan, MeshRung};
use fs_report::engineering_report::TimedReadings;
use fs_report::{
    BudgetAttributionItem, EngineeringReport, MaterialReportItem, NextActionItem, NoClaimItem,
    QoiReportItem, ReportProvenance,
};
use fs_uq::{ParameterUncertainty, PropagationMethod, UqPlan, UqPropagator};

#[test]
fn test_engineering_report_html_rendering() {
    let mut report = EngineeringReport::new("run_cooling_001", "Dual-Sided Cold Plate Simulation");

    // Add QoI
    report = report.with_qoi(QoiReportItem {
        name: "junction_maximum".to_string(),
        description: "Maximum junction temperature across silicon dies".to_string(),
        nominal_value: 342.15,
        unit: "K".to_string(),
        color: Color::Verified {
            lo: 341.0,
            hi: 343.3,
        },
        discretization_error: 0.25,
        parameter_uncertainty: 0.85,
        surrogate_error: 0.0,
        total_uncertainty_budget: 1.10,
        source_root: "qoi://cooling/thermal_qoi/junction_maximum".to_string(),
    });

    // Convergence
    let conv_plan = ConvergencePlan::new("junction_maximum", 2.0)
        .with_rung(MeshRung::new(
            0,
            "mesh_coarse",
            0.04,
            "m",
            1000,
            "junction_maximum",
            350.0,
            "K",
        ))
        .with_rung(MeshRung::new(
            1,
            "mesh_medium",
            0.02,
            "m",
            8000,
            "junction_maximum",
            342.5,
            "K",
        ))
        .with_rung(MeshRung::new(
            2,
            "mesh_fine",
            0.01,
            "m",
            64000,
            "junction_maximum",
            340.625,
            "K",
        ));
    let conv_res = ConvergenceEvaluator::evaluate(&conv_plan);
    report = report.with_convergence(conv_res);

    // Uncertainty
    let uq_plan = UqPlan::new("junction_maximum", PropagationMethod::MonteCarlo, 200)
        .with_parameter(ParameterUncertainty::gaussian(
            "ambient_temp",
            300.0,
            5.0,
            "K",
        ))
        .with_compliance_threshold(355.0);
    let uq_res = UqPropagator::run(&uq_plan, |p| p[0] + 42.15);
    report = report.with_uncertainty(uq_res);

    // Material
    report.materials.push(MaterialReportItem {
        region_name: "cold_plate_base".to_string(),
        material_card_id: "mat_al6061_t6".to_string(),
        thermal_conductivity: "167.0 W/(m·K)".to_string(),
        specific_heat: "896.0 J/(kg·K)".to_string(),
        density: "2700.0 kg/m^3".to_string(),
        other_values: Vec::new(),
        source_pack: "frankensim-materials-2026.1".to_string(),
    });

    // No-claims
    report.no_claims.push(NoClaimItem {
        component: "radiation_coupling".to_string(),
        status: "Unmodeled".to_string(),
        statement:
            "Surface-to-surface radiative heat transfer is neglected (<1% contribution at <400K)."
                .to_string(),
    });

    report.replay_command = "frankensim solve --project cooling --seed 0x0517".to_string();

    let html = report.render_html();
    assert!(html.contains("<!DOCTYPE html>"));
    assert!(html.contains("Dual-Sided Cold Plate Simulation"));
    assert!(html.contains("junction_maximum"));
    assert!(html.contains("342.15"));
    assert!(html.contains("Verified"));
    assert!(html.contains("mat_al6061_t6"));
    assert!(html.contains("radiation_coupling"));
    assert!(html.contains("frankensim solve"));

    let json = report.render_json();
    assert!(json.contains("\"schema\": \"frankensim.report.engineering.v1\""));
    assert!(json.contains("\"name\": \"junction_maximum\""));
    assert!(json.contains("\"value\": 342.150000"));
}

#[test]
fn a_joint_is_shown_with_its_step_and_a_report_without_one_does_not_mention_joints() {
    let without = EngineeringReport::new("run", "two bodies");
    assert!(!without.render_json().contains("joint"));
    assert!(!without.render_html().to_lowercase().contains("joint"));
    let with = without.with_joint(fs_report::JointReportItem {
        name: "pad <1>".to_string(),
        mean_step_k: -10.0,
        heat_w: -0.12,
        area_m2: 1.2e-3,
        at_the_end: false,
    });
    let json = with.render_json();
    assert!(
        json.contains(
            "{\"name\": \"pad <1>\", \"mean_step_k\": -10.0, \"heat_a_to_b_w\": -0.12, \"area_m2\": 0.0012, \"at_the_end\": false}"
        ),
        "{json}"
    );
    let html = with.render_html();
    assert!(
        html.contains("<strong>pad &lt;1&gt;</strong></td><td>10.0000 K</td><td>0.1200 W</td><td>12.0000 cm²</td>"),
        "{html}"
    );
}

#[test]
fn test_engineering_report_determinism() {
    let mut r1 = EngineeringReport::new("run_001", "Deterministic Test");
    r1 = r1.with_qoi(QoiReportItem {
        name: "qoi_test".to_string(),
        description: "Test QoI".to_string(),
        nominal_value: 100.0,
        unit: "W".to_string(),
        color: Color::Verified {
            lo: 99.0,
            hi: 101.0,
        },
        discretization_error: 0.1,
        parameter_uncertainty: 0.2,
        surrogate_error: 0.0,
        total_uncertainty_budget: 0.3,
        source_root: "qoi://test/1".to_string(),
    });

    let r2 = r1.clone();

    assert_eq!(
        r1.render_html(),
        r2.render_html(),
        "HTML renders bit-identically"
    );
    assert_eq!(
        r1.render_json(),
        r2.render_json(),
        "JSON renders bit-identically"
    );
    assert_eq!(r1.content_hash(), r2.content_hash(), "Content hashes match");
}

#[test]
fn histories_keep_single_sample_extremes_and_actual_times() {
    let mut report = EngineeringReport::new("run", "part");
    assert!(!report.render_json().contains("over_time"));
    assert!(!report.render_html().contains("Over time"));
    let times: Vec<_> = (0..=5000).map(f64::from).collect();
    let mut values = vec![300.0; times.len()];
    values[1001] = 444.0;
    values[1002] = 200.0;
    values[1200] = 444.0;
    report
        .over_time
        .push(TimedReadings::from_samples("<tip>", "thermocouple", "K", &times, &values).unwrap());
    let clock = [0.0, 0.25, 1.0];
    let series =
        |values: &[f64]| TimedReadings::from_samples("x", "field-quantity", "m", &clock, values);
    report.over_time.push(series(&[0.0, 1.0, 0.0]).unwrap());
    report.over_time.push(series(&[2.0; 3]).unwrap());
    let html = report.render_html();
    assert!(html.contains("&lt;tip&gt;") && !html.contains("<tip>"));
    assert_eq!(html.matches("<svg").count(), 2);
    let points: Vec<_> = html
        .split(" points=\"")
        .skip(1)
        .map(|s| s.split('"').next().unwrap())
        .collect();
    assert!(points[0].split_whitespace().count() <= 4 * 512);
    assert!(points[0].contains("102.502,0.000 102.605,128.000"));
    assert!(points[1].contains("128.000,0.000"));
    let json = report.render_json();
    assert!(json.contains(
        "\"maximum\": {\"index\": 1001, \"time_s\": 1001.000000, \"value\": 444.000000}"
    ));
    assert!(json.contains(
        "\"minimum\": {\"index\": 1002, \"time_s\": 1002.000000, \"value\": 200.000000}"
    ));
    assert!(series(&[0.0, f64::NAN, 0.0]).is_none());
    assert!(series(&[1.0]).is_none());
}

#[test]
fn test_engineering_report_escaping() {
    let mut r = EngineeringReport::new("run_\"inj\"\x01", "<script>alert('xss')</script>")
        .with_provenance(ReportProvenance {
            code_version: "1.0<img src=x>\"v\"".to_string(),
            constellation_lock: "lock&<script>".to_string(),
            machine_fingerprint: "cpu=\"arm64\"<tag>".to_string(),
            units_system: "SI & <K>".to_string(),
            rng_seed: 7,
            wall_budget_s: 30,
            mem_budget_bytes: 64 * 1024 * 1024,
        });
    r.no_claims.push(NoClaimItem {
        component: "<b>bold</b>".to_string(),
        status: "Unmodeled & Risky".to_string(),
        statement: "\"Quotes\" & <tags>".to_string(),
    });

    let html = r.render_html();
    assert!(
        !html.contains("<script>"),
        "script tags in title or provenance must be escaped"
    );
    assert!(!html.contains("<img src=x>"), "provenance HTML injection must be escaped");
    assert!(html.contains("&lt;script&gt;alert(&#39;xss&#39;)&lt;/script&gt;"));
    assert!(html.contains("1.0&lt;img src=x&gt;&quot;v&quot;"));
    assert!(html.contains("lock&amp;&lt;script&gt;"));
    assert!(html.contains("SI &amp; &lt;K&gt;"));
    assert!(html.contains("&lt;b&gt;bold&lt;/b&gt;"));

    let json = r.render_json();
    assert!(json.contains("\"run_id\": \"run_\\\"inj\\\"\\u0001\""), "{json}");
    assert!(json.contains("\"code_version\": \"1.0<img src=x>\\\"v\\\"\""), "{json}");
    assert!(json.contains("\"machine_fingerprint\": \"cpu=\\\"arm64\\\"<tag>\""), "{json}");
}

#[test]
fn test_engineering_report_attribution_and_voi_next_actions() {
    let r = EngineeringReport::new("run_voi", "VOI Wired Report")
        .with_budget_attribution(BudgetAttributionItem {
            group: "boundary-conditions".to_string(),
            state: "known".to_string(),
            half_width: Some(0.5),
            share_of_known: Some(1.0),
            reason: String::new(),
        })
        .with_budget_attribution(BudgetAttributionItem {
            group: "model-form".to_string(),
            state: "unknown".to_string(),
            half_width: None,
            share_of_known: None,
            reason: "radiation unmodeled".to_string(),
        })
        .with_next_action(NextActionItem {
            unknown: "model-form".to_string(),
            required_magnitude: 4.25,
            unit: "K".to_string(),
            suggested_action: "RepresentationEscalation".to_string(),
            reason: "radiation unmodeled".to_string(),
        });
    let html = r.render_html();
    assert!(html.contains("2c. Uncertainty Attribution &amp; Recommended Next Actions (VOI)"));
    assert!(html.contains("boundary-conditions") && html.contains("100.0%"));
    assert!(html.contains("RepresentationEscalation") && html.contains("4.2500"));

    let json = r.render_json();
    assert!(json.contains("\"budget_attribution\": ["), "{json}");
    assert!(json.contains("\"group\": \"boundary-conditions\""), "{json}");
    assert!(json.contains("\"next_actions\": ["), "{json}");
    assert!(json.contains("\"suggested_action\": \"RepresentationEscalation\""), "{json}");
    assert_eq!(r.content_hash(), r.clone().content_hash());
}

#[test]
fn g0_uq_report_preserves_refusals_and_empirical_authority() {
    let plan = UqPlan::new("constant", PropagationMethod::MonteCarlo, 2)
        .with_parameter(ParameterUncertainty::gaussian("a", 0.0, 1.0, "1"))
        .with_compliance_threshold(3.0);
    let result = UqPropagator::run(&plan, |_| 2.0);
    let report = EngineeringReport::new("uq-complete", "UQ").with_uncertainty(result);
    let html = report.render_html();
    assert!(html.contains("Empirical compliance frequency"));
    assert!(html.contains("Observed range") && html.contains("Estimated"));
    assert!(!html.contains("Probability of Compliance"));
    let json = report.render_json();
    assert!(json.contains("\"mean\": 2,") && json.contains("\"p_compliance\": 1,"));
    assert!(!json.contains("Some(") && !json.contains("None"));
    // Retain the actual rendered twin for an independent JSON-reader check.
    println!("uq-report-json-begin\n{json}\nuq-report-json-end");

    let mut unsupported = plan;
    unsupported.method = PropagationMethod::QuasiMonteCarlo;
    let mut result = UqPropagator::run(&unsupported, |_| panic!("unsupported model call"));
    result.rejection_reason = Some("missing <joint> & \"measure\"\nrequest declaration".into());
    let report = EngineeringReport::new("uq-refused", "UQ").with_uncertainty(result);
    let html = report.render_html();
    assert!(html.contains("refused") && html.contains("missing &lt;joint&gt; &amp;"));
    assert!(!html.contains("Empirical compliance frequency"));
    assert!(!html.contains("Sample statistics:"));
    let json = report.render_json();
    assert!(json.contains("\"mean\": null") && json.contains("\"p_compliance\": null"));
    assert!(json.contains("\"observed_range\": null"));
    assert!(!json.contains("Some(") && !json.contains("None"));
    println!("uq-report-json-begin\n{json}\nuq-report-json-end");
}

#[test]
fn g0_evidence_scalar_no_naked_scalars_and_no_plus_minus_no_data() {
    use fs_report::{
        BudgetTermItem, DominantBudgetTerm, EvidenceScalar, LabNotebook, NakedScalarError,
        RequirementReportItem, ScalarVerdict,
    };

    // 1. Compact inline rendering across Verified, Validated, and Estimated + Measured/Unmeasured/ExactZero.
    let measured = EvidenceScalar::try_new(
        "T_max",
        356.2,
        "K",
        Color::Estimated {
            estimator: "conduction".into(),
            dispersion: 4.1,
        },
        DominantBudgetTerm::Measured {
            kind: "discretization".into(),
            half_width: 4.1,
        },
        ScalarVerdict::Indeterminate,
        "run:abc123",
    )
    .expect("valid measured scalar");
    let inline_m = measured.render_compact_inline();
    assert!(inline_m.contains("356.2000 ± 4.1000 K (discretization) [Estimated] verdict=INDETERMINATE budget=run:abc123"), "{inline_m}");

    let unmeasured = EvidenceScalar::try_new(
        "T_junction",
        345.0,
        "K",
        Color::Estimated {
            estimator: "conduction".into(),
            dispersion: f64::NAN,
        },
        DominantBudgetTerm::Unmeasured {
            missing_terms: vec!["model-form".into(), "interface".into()],
            known_half_width: Some(0.5),
        },
        ScalarVerdict::Indeterminate,
        "run:def456",
    )
    .expect("valid unmeasured scalar");
    let inline_u = unmeasured.render_compact_inline();
    assert!(inline_u.contains("NO-DATA: model-form, interface") && inline_u.contains("±0.5000"), "{inline_u}");
    assert!(!inline_u.contains("±NO-DATA"));

    let exact_v = EvidenceScalar::try_new(
        "mass_defect",
        0.0,
        "kg",
        Color::Verified { lo: 0.0, hi: 0.0 },
        DominantBudgetTerm::ExactZero,
        ScalarVerdict::Pass,
        "proof:conservation",
    )
    .expect("verified exact zero");
    assert!(exact_v.render_compact_inline().contains("[Verified] verdict=PASS"));

    // 2. Hostile EvidenceScalar refusals (blank unit/ref, NaN nominal, unverified ExactZero).
    assert!(matches!(
        EvidenceScalar::try_new(
            "x",
            1.0,
            "  ",
            Color::Verified { lo: 1.0, hi: 1.0 },
            DominantBudgetTerm::ExactZero,
            ScalarVerdict::Pass,
            "ref"
        ),
        Err(NakedScalarError::BlankField { field: "unit" })
    ));
    assert!(matches!(
        EvidenceScalar::try_new(
            "x",
            f64::NAN,
            "K",
            Color::Verified { lo: 0.0, hi: 0.0 },
            DominantBudgetTerm::ExactZero,
            ScalarVerdict::Pass,
            "ref"
        ),
        Err(NakedScalarError::InvalidNumeric { field: "nominal" })
    ));
    assert!(matches!(
        EvidenceScalar::try_new(
            "x",
            1.0,
            "K",
            Color::Estimated {
                estimator: "e".into(),
                dispersion: 0.0
            },
            DominantBudgetTerm::ExactZero,
            ScalarVerdict::Pass,
            "ref"
        ),
        Err(NakedScalarError::UnverifiedExactZero)
    ));

    // 3. LabNotebook::evidenced_metric passes audit; legacy naked metric fails audit.
    let mut clean_nb = LabNotebook::new("Clean Study", 7, "0.1.0");
    clean_nb.evidenced_metric(measured.clone());
    assert!(clean_nb.audit_no_naked_scalars().is_ok());
    assert!(clean_nb.render_markdown().contains("[Estimated] verdict=INDETERMINATE"));

    let mut naked_nb = LabNotebook::new("Naked Study", 7, "0.1.0");
    naked_nb.metric("T_max", 356.2, "K");
    let violations = naked_nb
        .audit_no_naked_scalars()
        .expect_err("legacy naked metric must fail audit");
    assert_eq!(violations.len(), 1);
    assert_eq!(violations[0].code, "naked-lab-metric");

    // 4. EngineeringReport eliminates `±NO-DATA`, shows Verdict + NO-DATA count, and audits cleanly.
    let report = EngineeringReport::new("run_honest", "Cooling")
        .with_qoi(QoiReportItem {
            name: "T_max".into(),
            description: "peak temp".into(),
            nominal_value: 350.0,
            unit: "K".into(),
            color: Color::Estimated {
                estimator: "solve".into(),
                dispersion: f64::NAN,
            },
            discretization_error: 0.25,
            parameter_uncertainty: f64::NAN,
            surrogate_error: f64::NAN,
            total_uncertainty_budget: f64::NAN,
            source_root: "sha:qoi-1".into(),
        })
        .with_requirement(RequirementReportItem {
            id: "req-1".into(),
            qoi: "T_max".into(),
            region: "die".into(),
            effective_limit: 373.15,
            required_margin: 10.0,
            nominal_margin: 23.15,
            unit: "K".into(),
            outcome: "indeterminate".into(),
            unmeasured_terms: vec!["model-form".into()],
            decision_headroom: Some(12.9),
        })
        .with_budget_term(BudgetTermItem {
            qoi: "T_max".into(),
            kind: "model-form".into(),
            state: "no-data".into(),
            value: None,
            reason: "radiation unmodeled".into(),
            owner: "fs-conduction".into(),
        });
    assert!(report.audit_no_naked_scalars().is_ok());
    let html = report.render_html();
    assert!(!html.contains("±NO-DATA"), "HTML must never render ±NO-DATA: {html}");
    assert!(html.contains("<code>INDETERMINATE</code>"), "HTML QoI table must include verdict");
    assert!(html.contains("NO-DATA (1 unmeasured)"), "HTML total budget must surface unmeasured count");
    let decides = "would have to exceed 12.9000 K combined to make this requirement fail; below that it passes";
    assert!(html.contains(decides), "{html}");

    let json = report.render_json();
    assert!(json.contains("\"verdict\": \"INDETERMINATE\""), "{json}");
    assert!(json.contains("\"compact_summary\":"), "{json}");
    assert!(json.contains("NO-DATA: model-form"), "{json}");

    // 5. Hostile EngineeringReport mutants fail no-naked-scalar audit.
    let mut bad_zero = EngineeringReport::new("run_hostile", "Hostile").with_qoi(QoiReportItem {
        name: "T_max".into(),
        description: "fake zero budget".into(),
        nominal_value: 350.0,
        unit: "K".into(),
        color: Color::Estimated {
            estimator: "solve".into(),
            dispersion: 0.0,
        },
        discretization_error: 0.0,
        parameter_uncertainty: 0.0,
        surrogate_error: 0.0,
        total_uncertainty_budget: 0.0,
        source_root: "sha:qoi-bad".into(),
    });
    let errs = bad_zero
        .audit_no_naked_scalars()
        .expect_err("Estimated zero budget without NO-DATA must fail");
    assert!(errs.iter().any(|v| v.code == "estimated-zero-budget"));

    bad_zero.qois[0].unit = " ".into();
    bad_zero.qois[0].source_root = String::new();
    let errs2 = bad_zero.audit_no_naked_scalars().unwrap_err();
    assert!(errs2.iter().any(|v| v.code == "blank-unit"));
    assert!(errs2.iter().any(|v| v.code == "blank-source-root"));
}

#[test]
fn known_budget_counts_each_source_once_across_requirements_and_surfaces_ties() {
    use fs_report::{BudgetTermItem, DominantBudgetTerm, RequirementReportItem, ScalarVerdict};

    let q = QoiReportItem {
        name: "T".into(),
        description: "peak".into(),
        nominal_value: 302.0,
        unit: "K".into(),
        color: Color::Estimated {
            estimator: "thermal".into(),
            dispersion: f64::NAN,
        },
        discretization_error: f64::NAN,
        parameter_uncertainty: 0.125,
        surrogate_error: f64::NAN,
        total_uncertainty_budget: f64::NAN,
        source_root: "run:peak".into(),
    };
    let term = |kind: &str, value: Option<f64>| BudgetTermItem {
        qoi: q.name.clone(),
        kind: kind.into(),
        state: if value.is_some() {
            "interval"
        } else {
            "no-data"
        }
        .into(),
        value,
        reason: "thermal estimate".into(),
        owner: "thermal".into(),
    };
    let mut report = EngineeringReport::new("cooling", "fan").with_qoi(q.clone());
    for (id, outcome) in [("first", "pass"), ("second", "indeterminate")] {
        report = report
            .with_requirement(RequirementReportItem {
                id: id.into(),
                qoi: q.name.clone(),
                region: "base".into(),
                effective_limit: 352.0,
                required_margin: 5.0,
                nominal_margin: 50.0,
                unit: "K".into(),
                outcome: outcome.into(),
                unmeasured_terms: vec!["discretization".into()],
                decision_headroom: Some(23.875),
            })
            .with_budget_term(term("parameters", Some(0.125)))
            .with_budget_term(term("boundary-conditions", Some(20.0)))
            .with_budget_term(term("model-form", Some(1.0)))
            .with_budget_term(term("discretization", None));
    }
    let mut other = term("geometry", Some(500.0));
    other.qoi = "another probe".into();
    report = report.with_budget_term(other);
    let scalars = report.evidence_scalars().unwrap();
    assert_eq!(scalars[0].verdict(), ScalarVerdict::Indeterminate);
    assert_eq!(
        scalars[0].dominant_term(),
        &DominantBudgetTerm::Unmeasured {
            missing_terms: vec!["discretization".into()],
            known_half_width: Some((20.125_f64.next_up() + 1.0).next_up()),
        }
    );
    let json = report.render_json();
    assert!(
        json.contains(
            "±21.1250 known, largest known boundary-conditions + NO-DATA: discretization"
        )
    );
    assert!(json.contains("\"total_budget\": null, \"known_half_width\": 21.125"));
    let html = report.render_html();
    assert!(html.contains("±21.1250 known + NO-DATA (1 unmeasured)"));
    assert!(html.contains("Largest known boundary-conditions"));

    report.requirements.clear();
    report.budget_terms = vec![
        term("model-form", Some(20.0)),
        term("boundary-conditions", Some(20.0)),
        term("parameters", Some(0.125)),
    ];
    let total = (40.0_f64.next_up() + 0.125).next_up();
    report.qois[0].total_uncertainty_budget = total;
    assert_eq!(
        report.evidence_scalars().unwrap()[0].dominant_term(),
        &DominantBudgetTerm::Measured {
            kind: "model-form, boundary-conditions".into(),
            half_width: total,
        }
    );

    report.qois[0].total_uncertainty_budget = f64::NAN;
    report.budget_terms = vec![term("discretization", None)];
    assert!(report.render_json().contains("\"known_half_width\": null"));
    report
        .budget_terms
        .push(term("solver-algebraic", Some(0.0)));
    assert!(
        report
            .render_json()
            .contains("±0.0000 known + NO-DATA: discretization")
    );
    report.budget_terms.clear();
    report.qois[0].color = Color::Verified {
        lo: 302.0,
        hi: 302.0,
    };
    report.qois[0].total_uncertainty_budget = 0.0;
    assert_eq!(
        report.evidence_scalars().unwrap()[0].dominant_term(),
        &DominantBudgetTerm::ExactZero
    );
}

#[test]
fn g0_defaults_applied_section_renders_empty_and_escaped_receipts() {
    use fs_report::DefaultAppliedItem;

    // Nothing recorded: the page says so, and does not vouch for the stated values.
    let clean = EngineeringReport::new("run_strict_clean", "Strict Cooling");
    let clean_html = clean.render_html();
    let clean_json = clean.render_json();
    assert!(clean_html.contains("2d. Defaults Applied (No-Silent-Defaults Receipt)"));
    assert!(clean_html.contains("No filled-in default was recorded for this run."));
    assert!(clean_html.contains("does not check whether the stated values were measured or assumed."));
    assert!(!clean_html.contains("validation-grade"));
    assert!(clean_json.contains("\"defaults_applied\": []"), "{clean_json}");

    // Lenient run with receipted default: renders escaped table row and JSON entry.
    let lenient = EngineeringReport::new("run_lenient", "Lenient Cooling").with_default_applied(
        DefaultAppliedItem {
            field: "power.dissipation[chip<0>].duty".into(),
            value: "1.0".into(),
            rationale: "continuous \"full-load\" <conservative> assumption".into(),
        },
    );
    let lenient_html = lenient.render_html();
    let lenient_json = lenient.render_json();
    assert!(!lenient_html.contains("chip<0>"), "HTML must escape default field");
    assert!(lenient_html.contains("power.dissipation[chip&lt;0&gt;].duty"));
    assert!(lenient_html.contains("&lt;conservative&gt;"));
    assert!(!lenient_html.contains("No filled-in default was recorded"));
    assert!(lenient_json.contains("\"defaults_applied\": ["));
    assert!(lenient_json.contains("\"field\": \"power.dissipation[chip<0>].duty\""));
    assert!(lenient_json.contains("continuous \\\"full-load\\\" <conservative> assumption"));
}

#[test]
fn g0_requirement_outcomes_satisfied_violated_and_unrecognized_verdicts() {
    use fs_report::{RequirementReportItem, ScalarVerdict};

    let qoi = || QoiReportItem {
        name: "T_max".into(),
        description: "heatsink peak temperature".into(),
        nominal_value: 309.05,
        unit: "K".into(),
        color: Color::Estimated {
            estimator: "thermal".into(),
            dispersion: 1.5,
        },
        discretization_error: 0.5,
        parameter_uncertainty: 1.0,
        surrogate_error: 0.0,
        total_uncertainty_budget: 1.5,
        source_root: "run:heatsink".into(),
    };
    let req = |id: &str, outcome: &str| RequirementReportItem {
        id: id.into(),
        qoi: "T_max".into(),
        region: "die".into(),
        effective_limit: 348.15,
        required_margin: 0.0,
        nominal_margin: 39.1,
        unit: "K".into(),
        outcome: outcome.into(),
        unmeasured_terms: Vec::new(),
        decision_headroom: None,
    };

    // 0. A nominal value 18.53 K beyond the limit, 5 K to spare and 9.06 K of measured errors: the answer
    // stays "fails" until the unmeasured errors reach 14.47 K. Cooling stores the rest of the margin with
    // its sign, an assembly run the size of the distance. Both read the same.
    let open = |margin: f64, spare: f64, headroom: f64| {
        let mut item = req("req-temp", "indeterminate");
        (item.nominal_margin, item.required_margin) = (margin, spare);
        item.unmeasured_terms = vec!["boundary-conditions".into()];
        item.decision_headroom = Some(headroom);
        let report = EngineeringReport::new("run", "Block").with_qoi(qoi());
        report.with_requirement(item).render_html()
    };
    let no = "would have to exceed 14.4700 K combined to make this requirement pass; below that it fails";
    for html in [open(-18.53, 5.0, -32.59), open(-23.53, 0.0, 14.47)] {
        assert!(html.contains(no), "{html}");
        assert!(!html.contains("below that it passes"), "{html}");
    }
    // The measured errors alone are larger than what is left: no amount is named.
    for html in [
        open(6.0, 5.0, -8.06),
        open(3.0, 5.0, -11.06),
        open(-1.0, 0.0, 0.0),
    ] {
        assert!(
            html.contains("the measured terms alone reach across the limit"),
            "{html}"
        );
        assert!(!html.contains("would have to exceed"), "{html}");
    }

    // 1. Cooling-solver `satisfied` maps to PASS in HTML results table and JSON.
    let kept = EngineeringReport::new("run_3w", "Heatsink 3W")
        .with_qoi(qoi())
        .with_requirement(req("req-temp", "satisfied"));
    assert!(kept.audit_no_naked_scalars().is_ok());
    assert_eq!(kept.evidence_scalars().unwrap()[0].verdict(), ScalarVerdict::Pass);
    let kept_html = kept.render_html();
    let kept_json = kept.render_json();
    assert!(kept_html.contains("<code>PASS</code>"), "{kept_html}");
    assert!(!kept_html.contains("<code>UNASSESSED</code>"), "{kept_html}");
    assert!(kept_json.contains("\"verdict\": \"PASS\""), "{kept_json}");
    assert!(kept_json.contains("verdict=PASS"), "{kept_json}");
    // Reader sees Quantities of Interest results before Provenance table.
    let qoi_pos = kept_html.find("Quantities of Interest").unwrap();
    let prov_pos = kept_html.find("Provenance &amp; The Five Explicits").unwrap();
    assert!(qoi_pos < prov_pos, "results table should appear before provenance");

    // 2. Cooling-solver `violated` maps to FAIL in HTML results table and JSON.
    let mut hot_qoi = qoi();
    hot_qoi.nominal_value = 372.62;
    let broken = EngineeringReport::new("run_15w", "Heatsink 15W")
        .with_qoi(hot_qoi.clone())
        .with_requirement(req("req-temp", "violated"));
    assert!(broken.audit_no_naked_scalars().is_ok());
    assert_eq!(broken.evidence_scalars().unwrap()[0].verdict(), ScalarVerdict::Fail);
    let broken_html = broken.render_html();
    let broken_json = broken.render_json();
    assert!(broken_html.contains("<code>FAIL</code>"), "{broken_html}");
    assert!(!broken_html.contains("<code>UNASSESSED</code>"), "{broken_html}");
    assert!(broken_json.contains("\"verdict\": \"FAIL\""), "{broken_json}");
    assert!(broken_json.contains("verdict=FAIL"), "{broken_json}");

    // 3. A `violated` requirement must never be hidden behind a `pass` requirement on the same QoI.
    let mixed = EngineeringReport::new("run_mixed", "Heatsink Mixed")
        .with_qoi(hot_qoi)
        .with_requirement(req("req-a", "pass"))
        .with_requirement(req("req-b", "violated"));
    assert_eq!(mixed.evidence_scalars().unwrap()[0].verdict(), ScalarVerdict::Fail);
    assert!(mixed.render_json().contains("\"verdict\": \"FAIL\""));

    // The decision card's word for "nobody assessed it" is not an unknown word.
    assert_eq!(
        ScalarVerdict::try_from_outcome(fs_report::DecisionOutcome::NotAssessed.as_engine_str()),
        Ok(ScalarVerdict::Unassessed)
    );

    // 4. An unrecognized stored outcome must never silently read as UNASSESSED.
    assert_eq!(
        ScalarVerdict::try_from_outcome("deferred-check"),
        Err("deferred-check".to_string())
    );
    assert_eq!(ScalarVerdict::from_outcome("deferred-check"), ScalarVerdict::Refused);
    let unknown = EngineeringReport::new("run_unknown", "Heatsink Unknown")
        .with_qoi(qoi())
        .with_requirement(req("req-pass", "pass"))
        .with_requirement(req("req-weird", "deferred-check"));
    assert_eq!(unknown.evidence_scalars().unwrap()[0].verdict(), ScalarVerdict::Refused);
    let unknown_html = unknown.render_html();
    let unknown_json = unknown.render_json();
    assert!(unknown_html.contains("<code>REFUSED</code>"), "{unknown_html}");
    assert!(unknown_html.contains("deferred-check"), "{unknown_html}");
    assert!(!unknown_html.contains("<code>UNASSESSED</code>"), "{unknown_html}");
    assert!(unknown_json.contains("\"verdict\": \"REFUSED\""), "{unknown_json}");
    let errs = unknown
        .audit_no_naked_scalars()
        .expect_err("unrecognized stored outcome must fail audit");
    assert!(
        errs.iter()
            .any(|v| v.code == "unrecognized-requirement-outcome" && v.detail.contains("deferred-check")),
        "expected unrecognized-requirement-outcome violation, got {errs:?}"
    );
}
