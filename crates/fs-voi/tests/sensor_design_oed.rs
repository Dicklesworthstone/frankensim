//! Conformance, metamorphic, boundary, cancellation, and calibration tests for
//! `fs_voi::sensor_design` (bead `frankensim-extreal-program-f85xj.12.7`).

use fs_evidence::ColorRank;
use fs_voi::sensor_design::{
    CalibrationVerdict, CrossCandidateCorrelation, DecisionAlternative, DecisionProblem,
    EvsiMethod, ExperimentCandidate, ExperimentKind, FeasibilitySpec, InfeasibilityReason,
    OptimalityStatus, RealizedExperimentOutcome, SearchStrategy, SensorDesignConfig,
    SensorDesignError, SensorDesignRecommendation, StopReason, evaluate_calibration_outcome,
    optimize_sensor_design, optimize_sensor_design_controlled,
};

fn thermal_ab_problem() -> DecisionProblem {
    // Latent parameters:
    //   theta[0] = TIM thermal contact resistance perturbation (sigma = 1.0)
    //   theta[1] = Ambient enclosure temperature offset (sigma = 2.5 — huge variance,
    //              shifts both cooling designs identically -> ZERO decision relevance!)
    DecisionProblem {
        state_dim: 2,
        prior_cov: vec![
            1.0, 0.0, // var(theta_0) = 1.0
            0.0, 6.25, // var(theta_1) = 2.5^2 = 6.25
        ],
        alternatives: vec![
            DecisionAlternative {
                id: "heatsink_copper".to_owned(),
                baseline_mean: 85.0, // K rise
                sensitivity: vec![4.0, 1.0],
            },
            DecisionAlternative {
                id: "heatsink_vapor_chamber".to_owned(),
                baseline_mean: 86.2, // K rise (close runner-up, lower sensitivity to TIM)
                sensitivity: vec![0.5, 1.0],
            },
        ],
        objective_unit: "K".to_owned(),
        cost_unit: "USD".to_owned(),
        value_per_objective_unit: 500.0, // $500 per K of expected peak-T regret avoided
    }
}

fn tc_at_a(id: &str, install: f64, operate: f64, noise_var: f64) -> ExperimentCandidate {
    ExperimentCandidate {
        id: id.to_owned(),
        kind: ExperimentKind::SensorPlacement {
            location_label: "TIM joint A".to_owned(),
            coordinates_m: [0.012, 0.008, 0.001],
        },
        observation_rows: vec![vec![1.0, 0.0]],
        noise_cov: vec![noise_var],
        installation_cost: install,
        operating_cost: operate,
        constraints: FeasibilitySpec::default(),
    }
}

fn tc_at_b(id: &str, install: f64, operate: f64, noise_var: f64) -> ExperimentCandidate {
    ExperimentCandidate {
        id: id.to_owned(),
        kind: ExperimentKind::SensorPlacement {
            location_label: "Housing wall B (ambient-dominated)".to_owned(),
            coordinates_m: [0.095, 0.045, 0.020],
        },
        // Mostly observes ambient offset theta[1] (huge estimator variance, irrelevant to A vs B!)
        observation_rows: vec![vec![0.05, 1.0]],
        noise_cov: vec![noise_var],
        installation_cost: install,
        operating_cost: operate,
        constraints: FeasibilitySpec::default(),
    }
}

#[test]
fn thermocouple_a_vs_b_selects_decision_informative_location_and_unifies_action_menu() {
    let problem = thermal_ab_problem();
    let candidates = vec![
        tc_at_a("tc_location_a", 120.0, 30.0, 0.16), // $150, observes TIM directly
        tc_at_b("tc_location_b", 25.0, 5.0, 0.09),   // $30, observes ambient (cheap, huge std drop, low decision value)
        ExperimentCandidate {
            id: "tim_bench_characterization".to_owned(),
            kind: ExperimentKind::MaterialCharacterization {
                material_property: "TIM_bondline_R".to_owned(),
            },
            observation_rows: vec![vec![1.0, 0.0]],
            noise_cov: vec![0.04], // much cleaner than TC A, but expensive
            installation_cost: 600.0,
            operating_cost: 150.0, // $750 total
            constraints: FeasibilitySpec::default(),
        },
        ExperimentCandidate {
            id: "mesh_refine_interface".to_owned(),
            kind: ExperimentKind::MeshRefinement {
                target_region: "tim_contact_patch".to_owned(),
            },
            observation_rows: vec![vec![0.45, 0.0]],
            noise_cov: vec![0.25],
            installation_cost: 40.0,
            operating_cost: 20.0,
            constraints: FeasibilitySpec::default(),
        },
    ];
    let config = SensorDesignConfig {
        budget_cap: 1000.0,
        max_sensors: 1,
        search_strategy: SearchStrategy::SingleBest,
        ..SensorDesignConfig::default()
    };

    let receipt = optimize_sensor_design(&problem, &candidates, &[], &config).expect("valid design");
    assert_eq!(receipt.authority_color.rank(), ColorRank::Estimated);
    assert_eq!(receipt.optimality_status, OptimalityStatus::CompleteSingleCandidateMenu);
    assert_eq!(receipt.prior.best_alternative, "heatsink_copper");
    assert_eq!(receipt.prior.runner_up_alternative, "heatsink_vapor_chamber");
    assert_eq!(receipt.prior.prior_evpi_method, EvsiMethod::ExactKnowledgeGradient);
    assert!(receipt.prior.prior_evpi > 0.5, "prior EVPI should be material");

    // Extract single-candidate evaluations to verify estimator-vs-decision distinction!
    let eval_a = receipt
        .candidate_reports
        .iter()
        .find(|r| r.candidate_id == "tc_location_a")
        .and_then(|r| match &r.disposition {
            fs_voi::sensor_design::CandidateDisposition::Evaluated(e) => Some(e),
            _ => None,
        })
        .expect("tc_location_a evaluated");
    let eval_b = receipt
        .candidate_reports
        .iter()
        .find(|r| r.candidate_id == "tc_location_b")
        .and_then(|r| match &r.disposition {
            fs_voi::sensor_design::CandidateDisposition::Evaluated(e) => Some(e),
            _ => None,
        })
        .expect("tc_location_b evaluated");

    assert_eq!(eval_a.method, EvsiMethod::ExactKnowledgeGradient);
    assert_eq!(eval_b.method, EvsiMethod::ExactKnowledgeGradient);
    // Decision-vs-estimator proof: TC B reduces raw estimator variance MORE than TC A
    // (because ambient variance is 6.25), yet TC A has >10x higher decision EVSI!
    assert!(
        eval_b.mean_posterior_std_reduction > eval_a.mean_posterior_std_reduction,
        "TC B reduces generic estimator std more ({:.4} vs {:.4})",
        eval_b.mean_posterior_std_reduction,
        eval_a.mean_posterior_std_reduction
    );
    assert!(
        eval_a.evsi > 10.0 * eval_b.evsi,
        "TC A must dominate TC B on decision EVSI ({:.4} vs {:.4})",
        eval_a.evsi,
        eval_b.evsi
    );

    // TC A wins on net decision value (higher net value than expensive TIM test, TC B, and mesh refine).
    match &receipt.recommendation {
        SensorDesignRecommendation::Select(sel) => {
            assert_eq!(sel.candidate_ids, vec!["tc_location_a".to_owned()]);
            assert!(sel.net_value > 0.0);
            assert!(sel.evsi <= receipt.prior.prior_evpi + 1e-12);
            println!(
                "SENSOR_DESIGN_OED_OK winner={} evsi={:.6}K gross=${:.2} cost=${:.2} net=${:.2} prior_evpi={:.6}K digest={}",
                sel.candidate_ids.join("+"),
                sel.evsi,
                sel.gross_value,
                sel.total_cost,
                sel.net_value,
                receipt.prior.prior_evpi,
                &receipt.receipt_digest_hex[..12]
            );
        }
        other => panic!("expected Select(tc_location_a), got {other:?}"),
    }
}

#[test]
fn null_stop_fires_for_robust_decision_dominant_cost_and_no_feasible_candidates() {
    // 1. Robust decision: huge separation -> prior EVPI ~ 0 <= threshold -> immediate STOP.
    let mut robust_problem = thermal_ab_problem();
    robust_problem.alternatives[1].baseline_mean = 140.0;
    let cands = vec![tc_at_a("tc_a", 50.0, 10.0, 0.1)];
    let cfg = SensorDesignConfig {
        stop_evpi_threshold: 1e-4,
        ..SensorDesignConfig::default()
    };
    let r_robust = optimize_sensor_design(&robust_problem, &cands, &[], &cfg).expect("robust ok");
    assert_eq!(r_robust.evals_consumed, 0);
    assert_eq!(r_robust.optimality_status, OptimalityStatus::StoppedBeforeSearch);
    assert!(matches!(
        r_robust.recommendation,
        SensorDesignRecommendation::Stop {
            reason: StopReason::DecisionAlreadyRobust { .. }
        }
    ));

    // 2. Dominant cost: sensor costs $50,000 >> gross decision value -> honest STOP.
    let problem = thermal_ab_problem();
    let expensive = vec![tc_at_a("tc_gold_plated", 40_000.0, 10_000.0, 0.01)];
    let cfg_exp = SensorDesignConfig {
        budget_cap: 100_000.0,
        ..SensorDesignConfig::default()
    };
    let r_exp = optimize_sensor_design(&problem, &expensive, &[], &cfg_exp).expect("dominant cost ok");
    assert!(matches!(
        r_exp.recommendation,
        SensorDesignRecommendation::Stop {
            reason: StopReason::NoPositiveNetValue { .. }
        }
    ));

    // 3. Empty candidate menu -> STOP(NoFeasibleCandidates).
    let r_empty = optimize_sensor_design(&problem, &[], &[], &cfg_exp).expect("empty ok");
    assert!(matches!(
        r_empty.recommendation,
        SensorDesignRecommendation::Stop {
            reason: StopReason::NoFeasibleCandidates
        }
    ));

    // 4. All candidates inaccessible -> STOP(NoFeasibleCandidates) with exact reason.
    let mut inaccessible = tc_at_a("tc_buried", 50.0, 10.0, 0.1);
    inaccessible.constraints.accessible = false;
    let r_inacc = optimize_sensor_design(&problem, &[inaccessible], &[], &cfg_exp).expect("inacc ok");
    assert!(matches!(
        r_inacc.recommendation,
        SensorDesignRecommendation::Stop {
            reason: StopReason::NoFeasibleCandidates
        }
    ));
    assert_eq!(r_inacc.candidate_reports.len(), 1);
    assert!(matches!(
        &r_inacc.candidate_reports[0].disposition,
        fs_voi::sensor_design::CandidateDisposition::Infeasible { reasons }
            if reasons.contains(&InfeasibilityReason::InaccessibleRegion)
    ));
}

#[test]
fn correlated_observations_prevent_double_counting_and_refuse_non_spd_triples() {
    let problem = thermal_ab_problem();
    let candidates = vec![
        tc_at_a("tc_a1", 10.0, 0.0, 0.5),
        tc_at_a("tc_a2", 10.0, 0.0, 0.5),
    ];
    let cfg = SensorDesignConfig {
        budget_cap: 100.0,
        max_sensors: 2,
        search_strategy: SearchStrategy::Exhaustive,
        ..SensorDesignConfig::default()
    };

    // Independent pair (rho = 0): two sensors reduce noise variance by 2x, still sub-additive!
    let r_ind = optimize_sensor_design(&problem, &candidates, &[], &cfg).expect("ind ok");
    let single_evsi = match &r_ind.candidate_reports[0].disposition {
        fs_voi::sensor_design::CandidateDisposition::Evaluated(e) => e.evsi,
        _ => panic!("expected evaluated"),
    };
    let pair_ind_evsi = match &r_ind.recommendation {
        SensorDesignRecommendation::Select(s) => {
            assert_eq!(s.candidate_ids, vec!["tc_a1".to_owned(), "tc_a2".to_owned()]);
            assert!(!s.has_cross_correlation);
            s.evsi
        }
        other => panic!("expected Select pair, got {other:?}"),
    };
    assert!(pair_ind_evsi > single_evsi);
    assert!(
        pair_ind_evsi < 1.5 * single_evsi,
        "independent second sensor must show diminishing returns, never 2x double-counting"
    );

    // Strongly correlated pair (rho = 0.99): second sensor carries almost zero new info!
    let corr = vec![CrossCandidateCorrelation {
        candidate_a: "tc_a1".to_owned(),
        channel_a: 0,
        candidate_b: "tc_a2".to_owned(),
        channel_b: 0,
        correlation: 0.99,
    }];
    let r_corr = optimize_sensor_design(&problem, &candidates, &corr, &cfg).expect("corr ok");
    // Because cost of second sensor ($10) exceeds its near-zero marginal EVSI under rho=0.99,
    // the optimizer MUST prefer the single sensor `tc_a1` over the correlated pair!
    match &r_corr.recommendation {
        SensorDesignRecommendation::Select(s) => {
            assert_eq!(
                s.candidate_ids,
                vec!["tc_a1".to_owned()],
                "highly correlated redundant sensor must not be double-counted into winning!"
            );
        }
        other => panic!("expected Select(tc_a1), got {other:?}"),
    }

    // Hostile non-SPD 3-way negative correlation triple (pairwise |rho|=0.8, det < 0) -> refused!
    let three = vec![
        tc_at_a("s1", 5.0, 0.0, 0.5),
        tc_at_a("s2", 5.0, 0.0, 0.5),
        tc_at_a("s3", 5.0, 0.0, 0.5),
    ];
    let bad_triple = vec![
        CrossCandidateCorrelation {
            candidate_a: "s1".to_owned(),
            channel_a: 0,
            candidate_b: "s2".to_owned(),
            channel_b: 0,
            correlation: -0.8,
        },
        CrossCandidateCorrelation {
            candidate_a: "s2".to_owned(),
            channel_a: 0,
            candidate_b: "s3".to_owned(),
            channel_b: 0,
            correlation: -0.8,
        },
        CrossCandidateCorrelation {
            candidate_a: "s1".to_owned(),
            channel_a: 0,
            candidate_b: "s3".to_owned(),
            channel_b: 0,
            correlation: -0.8,
        },
    ];
    let cfg3 = SensorDesignConfig {
        budget_cap: 100.0,
        max_sensors: 3,
        search_strategy: SearchStrategy::Exhaustive,
        ..SensorDesignConfig::default()
    };
    let err = optimize_sensor_design(&problem, &three, &bad_triple, &cfg3)
        .expect_err("non-SPD 3-way correlation must be refused");
    assert!(matches!(err, SensorDesignError::NonSpdNoiseCovariance { .. }));
}

#[test]
fn constraints_indistinguishable_ties_and_zero_cost_work_deterministically() {
    let problem = thermal_ab_problem();

    // Two identical sensors sharing mounting slot "boss_1" + one high-wiring + one high-power + one zero-cost.
    let mut s_b = tc_at_a("tc_sym_b", 100.0, 0.0, 0.25);
    s_b.constraints.mounting_slot = Some("boss_1".to_owned());
    let mut s_a = tc_at_a("tc_sym_a", 100.0, 0.0, 0.25);
    s_a.constraints.mounting_slot = Some("boss_1".to_owned());
    let mut s_wiring = tc_at_a("tc_over_wiring", 10.0, 0.0, 0.05);
    s_wiring.constraints.wiring_cost = 500.0;
    let mut s_power = tc_at_a("tc_over_power", 10.0, 0.0, 0.05);
    s_power.constraints.power_w = 50.0;

    let cfg = SensorDesignConfig {
        budget_cap: 500.0,
        max_sensors: 2,
        max_wiring_cost: Some(100.0),
        max_power_w: Some(10.0),
        indistinguishability_tol: 1e-6,
        search_strategy: SearchStrategy::Exhaustive,
        ..SensorDesignConfig::default()
    };

    let receipt =
        optimize_sensor_design(&problem, &[s_b, s_a, s_wiring, s_power], &[], &cfg).expect("ok");

    // Mounting slot "boss_1" prevents combining tc_sym_a + tc_sym_b;
    // wiring & power caps exclude tc_over_wiring and tc_over_power!
    match &receipt.recommendation {
        SensorDesignRecommendation::Select(sel) => {
            assert_eq!(sel.candidate_ids, vec!["tc_sym_a".to_owned()]);
        }
        other => panic!("expected tc_sym_a, got {other:?}"),
    }
    assert_eq!(receipt.indistinguishable_alternatives.len(), 1);
    assert_eq!(
        receipt.indistinguishable_alternatives[0].candidate_ids,
        vec!["tc_sym_b".to_owned()]
    );
    assert_eq!(receipt.indistinguishable_alternatives[0].net_value_gap, 0.0);

    // Zero-cost informative candidate yields +inf value_per_cost without NaN.
    let free = tc_at_a("tc_free", 0.0, 0.0, 0.25);
    let r_free = optimize_sensor_design(&problem, &[free], &[], &cfg).expect("free ok");
    match &r_free.recommendation {
        SensorDesignRecommendation::Select(sel) => {
            assert_eq!(sel.total_cost, 0.0);
            assert!(sel.value_per_cost.is_infinite() && sel.value_per_cost.is_sign_positive());
        }
        other => panic!("expected free select, got {other:?}"),
    }
}

#[test]
fn exhaustive_dominates_or_matches_greedy_on_three_alternative_multirank_problem() {
    // 3 alternatives, 3 latent parameters -> multi-rank (rank = 2) decision surface!
    let problem = DecisionProblem {
        state_dim: 3,
        prior_cov: vec![
            1.2, 0.2, 0.0, //
            0.2, 1.0, 0.1, //
            0.0, 0.1, 0.8,
        ],
        alternatives: vec![
            DecisionAlternative {
                id: "design_alpha".to_owned(),
                baseline_mean: 50.0,
                sensitivity: vec![3.0, 0.5, 0.0],
            },
            DecisionAlternative {
                id: "design_beta".to_owned(),
                baseline_mean: 50.6,
                sensitivity: vec![0.4, 2.8, 0.3],
            },
            DecisionAlternative {
                id: "design_gamma".to_owned(),
                baseline_mean: 50.9,
                sensitivity: vec![0.2, 0.4, 3.1],
            },
        ],
        objective_unit: "K".to_owned(),
        cost_unit: "USD".to_owned(),
        value_per_objective_unit: 400.0,
    };

    let cands = vec![
        ExperimentCandidate {
            id: "s_x".to_owned(),
            kind: ExperimentKind::SensorPlacement {
                location_label: "X".to_owned(),
                coordinates_m: [0.01, 0.0, 0.0],
            },
            observation_rows: vec![vec![1.0, 0.0, 0.0]],
            noise_cov: vec![0.2],
            installation_cost: 60.0,
            operating_cost: 10.0,
            constraints: FeasibilitySpec::default(),
        },
        ExperimentCandidate {
            id: "s_y".to_owned(),
            kind: ExperimentKind::SensorPlacement {
                location_label: "Y".to_owned(),
                coordinates_m: [0.0, 0.01, 0.0],
            },
            observation_rows: vec![vec![0.0, 1.0, 0.0]],
            noise_cov: vec![0.2],
            installation_cost: 60.0,
            operating_cost: 10.0,
            constraints: FeasibilitySpec::default(),
        },
        ExperimentCandidate {
            id: "s_z".to_owned(),
            kind: ExperimentKind::SensorPlacement {
                location_label: "Z".to_owned(),
                coordinates_m: [0.0, 0.0, 0.01],
            },
            observation_rows: vec![vec![0.0, 0.0, 1.0]],
            noise_cov: vec![0.2],
            installation_cost: 60.0,
            operating_cost: 10.0,
            constraints: FeasibilitySpec::default(),
        },
        ExperimentCandidate {
            id: "s_xy".to_owned(),
            kind: ExperimentKind::BenchTest {
                fixture_name: "dual_axis_probe".to_owned(),
            },
            observation_rows: vec![vec![0.8, 0.6, 0.0]],
            noise_cov: vec![0.25],
            installation_cost: 55.0,
            operating_cost: 10.0,
            constraints: FeasibilitySpec::default(),
        },
    ];

    let cfg_exh = SensorDesignConfig {
        budget_cap: 200.0,
        max_sensors: 2,
        search_strategy: SearchStrategy::Exhaustive,
        evsi_mc_pairs: 1024,
        seed: 42,
        ..SensorDesignConfig::default()
    };
    let cfg_grd = SensorDesignConfig {
        search_strategy: SearchStrategy::GreedyMarginal,
        ..cfg_exh.clone()
    };

    let r_exh = optimize_sensor_design(&problem, &cands, &[], &cfg_exh).expect("exhaustive ok");
    let r_grd = optimize_sensor_design(&problem, &cands, &[], &cfg_grd).expect("greedy ok");

    assert_eq!(r_exh.optimality_status, OptimalityStatus::ExhaustiveOverAdmittedMenu);
    assert_eq!(r_grd.optimality_status, OptimalityStatus::BudgetedGreedyHeuristic);
    // 4 singletons + C(4,2)=6 pairs = 10 evaluations.
    assert_eq!(r_exh.evals_consumed, 10);

    let net_exh = match &r_exh.recommendation {
        SensorDesignRecommendation::Select(s) => {
            assert!(matches!(
                s.method,
                EvsiMethod::DeterministicAntitheticMc { active_rank: 2, .. }
                    | EvsiMethod::ExactKnowledgeGradient
            ));
            s.net_value
        }
        other => panic!("expected Select, got {other:?}"),
    };
    let net_grd = match &r_grd.recommendation {
        SensorDesignRecommendation::Select(s) => s.net_value,
        other => panic!("expected Select, got {other:?}"),
    };
    assert!(
        net_exh + 1e-12 >= net_grd,
        "exhaustive ({net_exh}) must be >= greedy ({net_grd})"
    );
}

#[test]
fn metamorphic_permutation_unit_scaling_and_dominated_insertion() {
    let problem = thermal_ab_problem();
    let cands = vec![
        tc_at_a("tc_a", 120.0, 30.0, 0.16),
        tc_at_b("tc_b", 25.0, 5.0, 0.09),
        tc_at_a("tc_a_noisy", 100.0, 20.0, 1.5),
    ];
    let cfg = SensorDesignConfig {
        budget_cap: 500.0,
        max_sensors: 2,
        search_strategy: SearchStrategy::Exhaustive,
        ..SensorDesignConfig::default()
    };

    let r1 = optimize_sensor_design(&problem, &cands, &[], &cfg).expect("r1 ok");

    // 1. Permutation invariance (both alternatives AND candidates reversed): BIT-FOR-BIT identical!
    let mut perm_prob = problem.clone();
    perm_prob.alternatives.reverse();
    let mut perm_cands = cands.clone();
    perm_cands.reverse();
    let r_perm = optimize_sensor_design(&perm_prob, &perm_cands, &[], &cfg).expect("perm ok");
    assert_eq!(r1.receipt_digest_hex, r_perm.receipt_digest_hex);
    assert_eq!(r1.trace_digest_hex, r_perm.trace_digest_hex);
    assert_eq!(r1.recommendation, r_perm.recommendation);

    // 2. Unit conversion equivariance:
    //    - Scale latent parameters by 1e-6 (e.g. m^2 K/W -> micro-units: Sigma -> 1e-12 Sigma,
    //      G -> 1e6 G, H -> 1e6 H) to also prove scale-equivariant Cholesky at 1e-12 variance!
    //    - Scale objective K -> mK (1e3x), value_per_objective_unit -> 1e-3x.
    let p_scale = 1e-6_f64;
    let obj_scale = 1e3_f64;
    let scaled_prob = DecisionProblem {
        state_dim: problem.state_dim,
        prior_cov: problem
            .prior_cov
            .iter()
            .map(|&v| v * p_scale * p_scale)
            .collect(),
        alternatives: problem
            .alternatives
            .iter()
            .map(|a| DecisionAlternative {
                id: a.id.clone(),
                baseline_mean: a.baseline_mean * obj_scale,
                sensitivity: a
                    .sensitivity
                    .iter()
                    .map(|&g| g * obj_scale / p_scale)
                    .collect(),
            })
            .collect(),
        objective_unit: "mK".to_owned(),
        cost_unit: problem.cost_unit.clone(),
        value_per_objective_unit: problem.value_per_objective_unit / obj_scale,
    };
    let scaled_cands: Vec<ExperimentCandidate> = cands
        .iter()
        .map(|c| {
            let mut sc = c.clone();
            sc.observation_rows = c
                .observation_rows
                .iter()
                .map(|row| row.iter().map(|&h| h / p_scale).collect())
                .collect();
            sc
        })
        .collect();
    let r_scaled =
        optimize_sensor_design(&scaled_prob, &scaled_cands, &[], &cfg).expect("scaled ok");
    match (&r1.recommendation, &r_scaled.recommendation) {
        (SensorDesignRecommendation::Select(s1), SensorDesignRecommendation::Select(s2)) => {
            assert_eq!(s1.candidate_ids, s2.candidate_ids);
            assert!(
                (s1.net_value - s2.net_value).abs() <= 1e-9 * s1.net_value.abs().max(1.0),
                "unit conversion must preserve net_value: {} vs {}",
                s1.net_value,
                s2.net_value
            );
            assert!(
                (s1.gross_value - s2.gross_value).abs() <= 1e-9 * s1.gross_value.abs().max(1.0)
            );
        }
        other => panic!("expected matching Select, got {other:?}"),
    }

    // 3. Dominated-candidate insertion: strictly more expensive & noisier copy never changes winner!
    let mut with_dom = cands.clone();
    with_dom.push(tc_at_a("tc_a_dominated", 300.0, 50.0, 4.0));
    let r_dom = optimize_sensor_design(&problem, &with_dom, &[], &cfg).expect("dom ok");
    match (&r1.recommendation, &r_dom.recommendation) {
        (SensorDesignRecommendation::Select(s1), SensorDesignRecommendation::Select(s2)) => {
            assert_eq!(s1.candidate_ids, s2.candidate_ids);
            assert_eq!(s1.net_value, s2.net_value);
        }
        other => panic!("expected identical winner after dominated insertion, got {other:?}"),
    }
}

#[test]
fn budget_cancellation_and_bounded_log_pressure_retain_incumbent_and_terminal_record() {
    let problem = thermal_ab_problem();
    let cands = vec![
        tc_at_a("s1", 50.0, 0.0, 0.2),
        tc_at_a("s2", 60.0, 0.0, 0.3),
        tc_at_b("s3", 20.0, 0.0, 0.1),
        tc_at_a("s4", 40.0, 0.0, 0.15),
    ];

    // 1. Hard max_evals = 2 halts cleanly and retains best incumbent from first 2 evals.
    let cfg_cap = SensorDesignConfig {
        budget_cap: 500.0,
        max_sensors: 2,
        max_evals: 2,
        search_strategy: SearchStrategy::Exhaustive,
        ..SensorDesignConfig::default()
    };
    let r_cap = optimize_sensor_design(&problem, &cands, &[], &cfg_cap).expect("cap ok");
    assert_eq!(r_cap.evals_consumed, 2);
    assert_eq!(
        r_cap.optimality_status,
        OptimalityStatus::BudgetExhaustedRetainingIncumbent
    );
    assert!(matches!(
        r_cap.recommendation,
        SensorDesignRecommendation::Select(_)
    ));

    // 2. Cooperative cancellation stops mid-search while retaining evaluated incumbent!
    let mut checks = 0usize;
    let cfg_full = SensorDesignConfig {
        budget_cap: 500.0,
        max_sensors: 2,
        max_evals: 100,
        search_strategy: SearchStrategy::Exhaustive,
        ..SensorDesignConfig::default()
    };
    let r_cancel = optimize_sensor_design_controlled(&problem, &cands, &[], &cfg_full, || {
        checks += 1;
        checks <= 30 // allow prior + first couple of evaluations, then cancel
    })
    .expect("cancel retains incumbent");
    assert_eq!(
        r_cancel.optimality_status,
        OptimalityStatus::InterruptedRetainingIncumbent
    );
    assert!(r_cancel.evals_consumed >= 1 && r_cancel.evals_consumed < 10);
    assert!(matches!(
        r_cancel.recommendation,
        SensorDesignRecommendation::Select(_)
    ));

    // 3. Log pressure: max_log_records = 3 keeps run_start + 1 eval + run_terminal,
    //    NEVER truncating run_terminal, and preserves bit-for-bit identical trace_digest_hex!
    let r_unbounded = optimize_sensor_design(&problem, &cands, &[], &cfg_full).expect("full ok");
    let cfg_tight_log = SensorDesignConfig {
        max_log_records: 3,
        ..cfg_full
    };
    let r_tight = optimize_sensor_design(&problem, &cands, &[], &cfg_tight_log).expect("tight ok");
    assert_eq!(r_tight.jsonl_log.len(), 3);
    assert!(r_tight.jsonl_log[0].contains("\"event\":\"run_start\""));
    assert!(r_tight.jsonl_log[2].contains("\"event\":\"run_terminal\""));
    assert!(r_tight.omitted_log_records > 0);
    assert_eq!(
        r_unbounded.trace_digest_hex, r_tight.trace_digest_hex,
        "content-bound trace digest must hash complete trace regardless of inline log cap!"
    );
}

#[test]
fn calibration_tracking_and_hostile_input_refusals() {
    let problem = thermal_ab_problem();
    let cands = vec![tc_at_a("tc_a", 120.0, 30.0, 0.16)];
    let cfg = SensorDesignConfig {
        budget_cap: 500.0,
        ..SensorDesignConfig::default()
    };
    let receipt = optimize_sensor_design(&problem, &cands, &[], &cfg).expect("ok");
    let selected = match &receipt.recommendation {
        SensorDesignRecommendation::Select(s) => s,
        other => panic!("expected Select, got {other:?}"),
    };

    // Well-calibrated realized rig outcome.
    let cal_good = evaluate_calibration_outcome(
        selected,
        &RealizedExperimentOutcome {
            executed_candidate_ids: vec!["tc_a".to_owned()],
            realized_boundary_std_reduction: selected.boundary_std_reduction * 0.96,
            realized_rms_innovation_zscore: 1.05,
            decision_flipped: false,
            realized_objective_gain: Some(1.1),
        },
    )
    .expect("cal good");
    assert_eq!(cal_good.verdict, CalibrationVerdict::WellCalibrated);
    assert_eq!(cal_good.authority_color.rank(), ColorRank::Estimated);

    // Overconfident planner (large innovation surprise z = 4.2 > 3.0).
    let cal_over = evaluate_calibration_outcome(
        selected,
        &RealizedExperimentOutcome {
            executed_candidate_ids: vec!["tc_a".to_owned()],
            realized_boundary_std_reduction: selected.boundary_std_reduction * 0.95,
            realized_rms_innovation_zscore: 4.2,
            decision_flipped: true,
            realized_objective_gain: None,
        },
    )
    .expect("cal over");
    assert_eq!(cal_over.verdict, CalibrationVerdict::Overconfident);

    // Conservative planner (realized reduction > 1.25x predicted).
    let cal_cons = evaluate_calibration_outcome(
        selected,
        &RealizedExperimentOutcome {
            executed_candidate_ids: vec!["tc_a".to_owned()],
            realized_boundary_std_reduction: selected.boundary_std_reduction * 1.4,
            realized_rms_innovation_zscore: 0.9,
            decision_flipped: false,
            realized_objective_gain: None,
        },
    )
    .expect("cal cons");
    assert_eq!(cal_cons.verdict, CalibrationVerdict::Conservative);

    // Mismatched candidate IDs refused.
    assert!(evaluate_calibration_outcome(
        selected,
        &RealizedExperimentOutcome {
            executed_candidate_ids: vec!["wrong_sensor".to_owned()],
            realized_boundary_std_reduction: 1.0,
            realized_rms_innovation_zscore: 1.0,
            decision_flipped: false,
            realized_objective_gain: None,
        }
    )
    .is_err());

    // Hostile problem/candidate refusals.
    let mut bad_asym = problem.clone();
    bad_asym.prior_cov = vec![1.0, 0.5, 0.0, 1.0];
    assert!(matches!(
        optimize_sensor_design(&bad_asym, &cands, &[], &cfg),
        Err(SensorDesignError::InvalidPriorCovariance { .. })
    ));

    let mut bad_neg_eig = problem.clone();
    bad_neg_eig.prior_cov = vec![1.0, 2.0, 2.0, 1.0];
    assert!(matches!(
        optimize_sensor_design(&bad_neg_eig, &cands, &[], &cfg),
        Err(SensorDesignError::InvalidPriorCovariance { .. })
    ));

    let bad_zero_noise = vec![tc_at_a("s_zero", 10.0, 0.0, 0.0)];
    assert!(matches!(
        optimize_sensor_design(&problem, &bad_zero_noise, &[], &cfg),
        Err(SensorDesignError::NonSpdNoiseCovariance { .. })
    ));

    let bad_neg_cost = vec![tc_at_a("s_neg", -5.0, 0.0, 0.2)];
    assert!(matches!(
        optimize_sensor_design(&problem, &bad_neg_cost, &[], &cfg),
        Err(SensorDesignError::InvalidNumber { .. })
    ));

    let dup_cands = vec![tc_at_a("dup", 10.0, 0.0, 0.2), tc_at_a("dup", 20.0, 0.0, 0.3)];
    assert!(matches!(
        optimize_sensor_design(&problem, &dup_cands, &[], &cfg),
        Err(SensorDesignError::InvalidIdentifier { .. })
    ));

    let bad_corr = vec![CrossCandidateCorrelation {
        candidate_a: "tc_a".to_owned(),
        channel_a: 0,
        candidate_b: "tc_b".to_owned(),
        channel_b: 0,
        correlation: 1.0,
    }];
    let pair = vec![tc_at_a("tc_a", 10.0, 0.0, 0.2), tc_at_b("tc_b", 10.0, 0.0, 0.2)];
    assert!(matches!(
        optimize_sensor_design(&problem, &pair, &bad_corr, &cfg),
        Err(SensorDesignError::InvalidCorrelation { .. })
    ));
}
