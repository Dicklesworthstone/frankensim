//! Tests for deterministic HTML engineering report and JSON twin.
//!
//! Bead: `frankensim-extreal-program-f85xj.6.9`

use fs_evidence::Color;
use fs_ladder::{ConvergenceEvaluator, ConvergencePlan, MeshRung};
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
fn g0_defaults_applied_section_renders_empty_and_escaped_receipts() {
    use fs_report::DefaultAppliedItem;

    // Strict validation-grade run: empty defaults section renders explicit zero-defaults notice.
    let clean = EngineeringReport::new("run_strict_clean", "Strict Cooling");
    let clean_html = clean.render_html();
    let clean_json = clean.render_json();
    assert!(clean_html.contains("2d. Defaults Applied (No-Silent-Defaults Receipt)"));
    assert!(clean_html.contains("None — zero defaults applied (strict validation-grade declaration)."));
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
    assert!(!lenient_html.contains("zero defaults applied"));
    assert!(lenient_json.contains("\"defaults_applied\": ["));
    assert!(lenient_json.contains("\"field\": \"power.dissipation[chip<0>].duty\""));
    assert!(lenient_json.contains("continuous \\\"full-load\\\" <conservative> assumption"));
}
