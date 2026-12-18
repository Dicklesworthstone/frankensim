//! Gauntlet G0–G5 verification for rare-event structural reliability, FORM/SORM
//! baselines, Au–Beck adaptive subset simulation, multi-mode attribution,
//! PO-24 physical population-evidence gating, and RUL maintenance policy
//! (`frankensim-ext-uq-reliability-upgrades-pwui`).

use fs_evidence::Color;
use fs_exec::CancelGate;
use fs_math::det;
use fs_uq::reliability::{
    FormConfig, MaintenanceAction, MaintenanceCostModel, MarginalDistribution, PopulationEvidence,
    RandomVariableSpec, ReliabilityError, ReliabilitySpace, SubsetSimulationConfig, SystemTopology,
    evaluate_rul_and_maintenance_policy, run_form, run_sorm, run_subset_simulation,
    standard_normal_cdf,
};

fn measured_evidence() -> PopulationEvidence {
    PopulationEvidence::MeasuredPopulation {
        source_id: "lot-2026-q4-tensile-cert-n120".to_string(),
        sample_count: 120,
        goodness_of_fit_p_value: 0.42,
    }
}

fn assumed_evidence() -> PopulationEvidence {
    PopulationEvidence::AssumedPrior {
        rationale: "handbook preliminary design estimate before coupon campaign".to_string(),
    }
}

/// G0/G1: Exact closed-form FORM verification on:
/// (a) Correlated Normal resistance-minus-load `G = R - S` (proving correlation
///     changes `P_f` by >10x vs naive independence);
/// (b) Multiplicative Lognormal `G = R / S - 1` (exact in standard-normal space).
#[test]
fn g0_g1_form_exact_linear_and_correlated_lognormal_oracles() {
    let gate = CancelGate::new();

    // (a) Correlated R ~ N(100, 10^2), S ~ N(60, 8^2), rho = +0.6.
    // Exact variance of R - S: 100 + 64 - 2*0.6*10*8 = 68 => std = sqrt(68) = 8.24621125
    // Exact beta = 40 / sqrt(68) = 4.850712500726659
    let vars_norm = vec![
        RandomVariableSpec {
            name: "resistance".to_string(),
            unit: "MPa".to_string(),
            marginal: MarginalDistribution::Normal {
                mean: 100.0,
                std_dev: 10.0,
            },
        },
        RandomVariableSpec {
            name: "load_stress".to_string(),
            unit: "MPa".to_string(),
            marginal: MarginalDistribution::Normal {
                mean: 60.0,
                std_dev: 8.0,
            },
        },
    ];
    let corr = [1.0, 0.6, 0.6, 1.0];
    let space_corr =
        ReliabilitySpace::new(vars_norm.clone(), Some(&corr), measured_evidence()).expect("space");
    let space_indep =
        ReliabilitySpace::new(vars_norm, None, assumed_evidence()).expect("indep space");

    let rep_corr = run_form(
        &space_corr,
        |x| Ok(x[0] - x[1]),
        FormConfig::default(),
        &gate,
    )
    .expect("correlated FORM");
    let rep_indep = run_form(
        &space_indep,
        |x| Ok(x[0] - x[1]),
        FormConfig::default(),
        &gate,
    )
    .expect("independent FORM");

    let exact_beta_corr = 40.0 / det::sqrt(100.0 + 64.0 - 2.0 * 0.6 * 10.0 * 8.0);
    let exact_pf_corr = standard_normal_cdf(-exact_beta_corr);
    let exact_beta_indep = 40.0 / det::sqrt(100.0 + 64.0);
    let exact_pf_indep = standard_normal_cdf(-exact_beta_indep);

    assert!(
        (rep_corr.beta_hl - exact_beta_corr).abs() < 1.0e-8,
        "correlated FORM beta {} != exact {}",
        rep_corr.beta_hl,
        exact_beta_corr
    );
    assert!(
        (rep_corr.pf_form - exact_pf_corr).abs() / exact_pf_corr < 1.0e-7,
        "correlated FORM Pf {:.6e} != exact {:.6e}",
        rep_corr.pf_form,
        exact_pf_corr
    );
    assert!((rep_indep.beta_hl - exact_beta_indep).abs() < 1.0e-8);
    assert!(
        (rep_indep.pf_form - exact_pf_indep).abs() / exact_pf_indep < 1.0e-7,
        "independent FORM Pf {:.6e} != exact {:.6e}",
        rep_indep.pf_form,
        exact_pf_indep
    );
    assert!(
        rep_indep.pf_form > 10.0 * rep_corr.pf_form,
        "ignoring positive correlation rho=0.6 must mispredict Pf by >10x (indep={:.3e} vs corr={:.3e})",
        rep_indep.pf_form,
        rep_corr.pf_form
    );
    let share_sum: f64 = rep_corr.importance_shares.iter().sum();
    assert!((share_sum - 1.0).abs() < 1.0e-12);
    assert!(matches!(rep_corr.color, Color::Estimated { .. }));
    assert!(rep_corr.population_qualified);
    assert!(!rep_indep.population_qualified);
    assert!((rep_corr.mpp_x[0] - rep_corr.mpp_x[1]).abs() < 1.0e-6);

    // (b) Lognormal ratio G = R / S - 1 => ln(R) - ln(S) <= 0 (exact normal in u-space!).
    let r_ln = MarginalDistribution::lognormal_from_mean_std(250.0, 25.0).expect("R ln");
    let s_ln = MarginalDistribution::lognormal_from_mean_std(120.0, 20.0).expect("S ln");
    let (mu_r, sig_r) = match r_ln {
        MarginalDistribution::Lognormal { log_mean, log_std } => (log_mean, log_std),
        _ => unreachable!(),
    };
    let (mu_s, sig_s) = match s_ln {
        MarginalDistribution::Lognormal { log_mean, log_std } => (log_mean, log_std),
        _ => unreachable!(),
    };
    let exact_beta_ln = (mu_r - mu_s) / det::sqrt(sig_r * sig_r + sig_s * sig_s);
    let exact_pf_ln = standard_normal_cdf(-exact_beta_ln);
    let space_ln = ReliabilitySpace::new(
        vec![
            RandomVariableSpec {
                name: "R".to_string(),
                unit: "kN".to_string(),
                marginal: r_ln,
            },
            RandomVariableSpec {
                name: "S".to_string(),
                unit: "kN".to_string(),
                marginal: s_ln,
            },
        ],
        None,
        measured_evidence(),
    )
    .expect("ln space");

    let rep_ln = run_form(
        &space_ln,
        |x| Ok(x[0] / x[1] - 1.0),
        FormConfig::default(),
        &gate,
    )
    .expect("lognormal FORM");
    assert!(
        (rep_ln.beta_hl - exact_beta_ln).abs() < 1.0e-6,
        "lognormal FORM beta {} != exact {}",
        rep_ln.beta_hl,
        exact_beta_ln
    );
    assert!((rep_ln.pf_form - exact_pf_ln).abs() / exact_pf_ln < 1.0e-5);
    assert!(rep_ln.importance_shares[1] > rep_ln.importance_shares[0]);
}

/// G1: SORM exact principal curvature extraction and Breitung / Hohenbichler–Rackwitz
/// corrections on convex and concave parabolic limit states, plus curvature-breakdown refusal.
#[test]
fn g1_sorm_quadratic_curvature_and_breakdown_refusal() {
    let gate = CancelGate::new();
    let std_vars = |n: usize| -> Vec<RandomVariableSpec> {
        (0..n)
            .map(|i| RandomVariableSpec {
                name: format!("u{i}"),
                unit: "1".to_string(),
                marginal: MarginalDistribution::Normal {
                    mean: 0.0,
                    std_dev: 1.0,
                },
            })
            .collect()
    };
    let space3 = ReliabilitySpace::new(std_vars(3), None, measured_evidence()).expect("space3");

    // Convex safe domain (`kappa1 = 0.20, kappa2 = 0.35 > 0` => failure set curves AWAY from origin,
    // so true Pf < FORM Pf!).
    let beta0 = 3.2;
    let k1 = 0.20;
    let k2 = 0.35;
    let sorm_pos = run_sorm(
        &space3,
        |u| Ok(beta0 - u[2] + 0.5 * k1 * u[0] * u[0] + 0.5 * k2 * u[1] * u[1]),
        FormConfig::default(),
        1.0e-4,
        &gate,
    )
    .expect("positive curvature SORM");

    assert!((sorm_pos.form.beta_hl - beta0).abs() < 1.0e-7);
    assert_eq!(sorm_pos.principal_curvatures.len(), 2);
    assert!(
        (sorm_pos.principal_curvatures[0] - k1).abs() < 1.0e-5
            && (sorm_pos.principal_curvatures[1] - k2).abs() < 1.0e-5,
        "extracted principal curvatures {:?} != [{k1}, {k2}]",
        sorm_pos.principal_curvatures
    );
    let expected_breitung =
        sorm_pos.form.pf_form / det::sqrt((1.0 + beta0 * k1) * (1.0 + beta0 * k2));
    assert!((sorm_pos.pf_breitung - expected_breitung).abs() / expected_breitung < 1.0e-6);
    assert!(sorm_pos.pf_breitung < sorm_pos.form.pf_form);
    assert!(sorm_pos.pf_hohenbichler_rackwitz < sorm_pos.pf_breitung);

    // Concave safe domain (`kappa = -0.10 < 0` => failure set curves TOWARD origin, Pf > FORM Pf!).
    let space2 = ReliabilitySpace::new(std_vars(2), None, measured_evidence()).expect("space2");
    let sorm_neg = run_sorm(
        &space2,
        |u| Ok(3.0 - u[1] - 0.5 * 0.10 * u[0] * u[0]),
        FormConfig::default(),
        1.0e-4,
        &gate,
    )
    .expect("negative curvature SORM");
    assert!((sorm_neg.principal_curvatures[0] - (-0.10)).abs() < 1.0e-5);
    assert!(sorm_neg.pf_breitung > sorm_neg.form.pf_form);
    assert!(sorm_neg.pf_hohenbichler_rackwitz > sorm_neg.pf_breitung);

    // Curvature breakdown (`kappa = -0.45` with `beta = 3.0` => `1 + beta * kappa = -0.35 <= 0`) must refuse!
    let err_break = run_sorm(
        &space2,
        |u| Ok(3.0 - u[1] - 0.5 * 0.45 * u[0] * u[0]),
        FormConfig::default(),
        1.0e-4,
        &gate,
    )
    .expect_err("SORM curvature breakdown must refuse");
    assert!(matches!(
        err_break,
        ReliabilityError::SormCurvatureBreakdown { .. }
    ));
}

/// G1/G2: Adaptive Subset Simulation (Au & Beck 2001) on:
/// (a) High-dimensional (d=10) extreme rare event `beta = 4.5` (`Pf_exact = 3.398e-6`);
/// (b) Multi-mode Series system attribution (`buckling` vs `yielding`);
/// (c) Parallel redundant 2-mode system (where single-MPP FORM breaks down).
#[test]
fn g1_g2_subset_simulation_rare_event_and_multimode_attribution() {
    let gate = CancelGate::new();

    // (a) 10-D hyperplane G(u) = beta - sum(u_i) / sqrt(10), beta = 4.5 => Pf = Phi(-4.5) = 3.3977e-6.
    let d = 10usize;
    let vars10: Vec<RandomVariableSpec> = (0..d)
        .map(|i| RandomVariableSpec {
            name: format!("x{i}"),
            unit: "1".to_string(),
            marginal: MarginalDistribution::Normal {
                mean: 0.0,
                std_dev: 1.0,
            },
        })
        .collect();
    let space10 = ReliabilitySpace::new(vars10, None, measured_evidence()).expect("space10");
    let inv_sqrt_d = 1.0 / det::sqrt(d as f64);
    let beta_rare = 4.5;
    let pf_exact = standard_normal_cdf(-beta_rare);

    let sub = run_subset_simulation(
        &space10,
        &["combined_overload"],
        SystemTopology::Series,
        |u| {
            let proj: f64 = u.iter().sum::<f64>() * inv_sqrt_d;
            Ok(vec![beta_rare - proj])
        },
        SubsetSimulationConfig {
            samples_per_level: 1_500,
            level_probability: 0.1,
            max_levels: 10,
            proposal_half_width: 1.0,
            seed: 0x2026_4501,
            max_total_evaluations: 50_000,
        },
        &gate,
    )
    .expect("rare-event subset simulation");

    assert!(sub.reached_failure_region);
    assert!(sub.levels.len() >= 5, "should traverse >=5 adaptive levels for Pf~3e-6");
    assert!(
        sub.total_evaluations < 15_000,
        "subset simulation should resolve Pf~3e-6 in <15k evals (got {})",
        sub.total_evaluations
    );
    let ratio = sub.pf_estimate / pf_exact;
    assert!(
        ratio > 0.35 && ratio < 2.8,
        "10-D rare-event Pf estimate {:.4e} should track exact {:.4e} (ratio={ratio:.3}, CI=[{:.3e},{:.3e}])",
        sub.pf_estimate,
        pf_exact,
        sub.pf_ci95_lo,
        sub.pf_ci95_hi
    );
    assert!(sub.cov_uncorrelated_levels > 0.0 && sub.cov_correlated_upper >= sub.cov_uncorrelated_levels);
    assert!(sub.levels[1].correlation_factor_gamma >= 0.0);
    assert!(matches!(sub.color, Color::Estimated { .. }));
    assert!(sub.population_qualified);

    // (b) Multi-mode Series system: buckling (beta=2.4, Pf=8.2e-3) vs yielding (beta=3.1, Pf=9.7e-4).
    let vars2 = vec![
        RandomVariableSpec {
            name: "buckling_load".to_string(),
            unit: "1".to_string(),
            marginal: MarginalDistribution::Normal {
                mean: 0.0,
                std_dev: 1.0,
            },
        },
        RandomVariableSpec {
            name: "yield_load".to_string(),
            unit: "1".to_string(),
            marginal: MarginalDistribution::Normal {
                mean: 0.0,
                std_dev: 1.0,
            },
        },
    ];
    let space2 = ReliabilitySpace::new(vars2, None, measured_evidence()).expect("space2");
    let series_rep = run_subset_simulation(
        &space2,
        &["buckling", "yielding"],
        SystemTopology::Series,
        |u| Ok(vec![2.4 - u[0], 3.1 - u[1]]),
        SubsetSimulationConfig {
            samples_per_level: 1_000,
            level_probability: 0.1,
            max_levels: 6,
            proposal_half_width: 1.0,
            seed: 0x5E21_E501,
            max_total_evaluations: 20_000,
        },
        &gate,
    )
    .expect("series system subset");

    let pf_b = standard_normal_cdf(-2.4);
    let pf_y = standard_normal_cdf(-3.1);
    let pf_series_exact = 1.0 - (1.0 - pf_b) * (1.0 - pf_y);
    assert!(
        (series_rep.pf_estimate - pf_series_exact).abs() / pf_series_exact < 0.30,
        "series Pf {:.4e} vs exact {:.4e}",
        series_rep.pf_estimate,
        pf_series_exact
    );
    let attr_b = &series_rep.mode_attribution[0];
    let attr_y = &series_rep.mode_attribution[1];
    assert_eq!(attr_b.mode_name, "buckling");
    assert_eq!(attr_y.mode_name, "yielding");
    assert!(
        attr_b.dominant_mode_share > 0.75 && attr_y.dominant_mode_share > 0.02,
        "buckling should dominate (>75%) while yielding remains visible (>2%): b={:.3}, y={:.3}",
        attr_b.dominant_mode_share,
        attr_y.dominant_mode_share
    );
    assert!((attr_b.dominant_mode_share + attr_y.dominant_mode_share - 1.0).abs() < 1.0e-12);
    assert!(attr_b.conditional_mean_u[0] > 2.2);

    // (c) Parallel redundant 2-mode system: fails only if BOTH u[0] >= 2.0 AND u[1] >= 2.0
    // Exact Pf = Phi(-2.0)^2 = (0.02275013)^2 = 5.1757e-4.
    let parallel_rep = run_subset_simulation(
        &space2,
        &["bar_a", "bar_b"],
        SystemTopology::Parallel,
        |u| Ok(vec![2.0 - u[0], 2.0 - u[1]]),
        SubsetSimulationConfig {
            samples_per_level: 1_500,
            level_probability: 0.1,
            max_levels: 8,
            proposal_half_width: 1.0,
            seed: 0x9A2A_11E1,
            max_total_evaluations: 30_000,
        },
        &gate,
    )
    .expect("parallel system subset");
    let pf_par_exact = standard_normal_cdf(-2.0) * standard_normal_cdf(-2.0);
    let par_ratio = parallel_rep.pf_estimate / pf_par_exact;
    assert!(
        par_ratio > 0.5 && par_ratio < 1.8,
        "parallel redundant Pf {:.4e} vs exact {:.4e} (ratio={par_ratio:.3})",
        parallel_rep.pf_estimate,
        pf_par_exact
    );
    // In a parallel system, EVERY failed sample failed BOTH bars!
    assert!((parallel_rep.mode_attribution[0].marginal_failure_share - 1.0).abs() < 1.0e-12);
    assert!((parallel_rep.mode_attribution[1].marginal_failure_share - 1.0).abs() < 1.0e-12);
}

/// G2/G3: RUL quantile distribution, sequential Continue/Inspect/Repair/Retire
/// maintenance policy, hard safety-constraint gate, and PO-24 population gate.
#[test]
fn g2_g3_rul_maintenance_policy_and_po24_population_gate() {
    // Construct a deterministic 200-trajectory RUL ensemble [hours]:
    // 10 trajectories <= 100h (Pf = 5%), remaining spread across 120..2000h.
    let mut rul_samples = Vec::with_capacity(200);
    for i in 0..10 {
        rul_samples.push(20.0 + (i as f64) * 8.0);
    }
    for i in 0..190 {
        rul_samples.push(120.0 + (i as f64) * 10.0);
    }

    // Regime 1: Intermediate risk (Pf=5%), high failure consequence ($200k), cheap NDT inspection ($1k),
    // repair ($12k), retire ($60k), strong detection (p_d=0.95, p_fa=0.02) => Inspect strictly wins!
    let costs_inspect = MaintenanceCostModel {
        horizon: 100.0,
        inspection_cost: 1_000.0,
        repair_cost: 12_000.0,
        retirement_cost: 60_000.0,
        failure_consequence_cost: 200_000.0,
        max_acceptable_failure_prob: 0.15,
        inspection_detection_prob: 0.95,
        inspection_false_alarm_prob: 0.02,
    };
    let rec_insp =
        evaluate_rul_and_maintenance_policy(&rul_samples, "hours", costs_inspect, &measured_evidence())
            .expect("inspect regime");
    assert_eq!(rec_insp.recommended_action, MaintenanceAction::Inspect);
    assert!(rec_insp.value_of_inspection > 5_000.0);
    assert!(!rec_insp.safety_gate_triggered);
    assert!(rec_insp.population_qualified);
    assert!(matches!(rec_insp.color, Color::Estimated { .. }));
    assert!((rec_insp.horizon_pf_point - 0.05).abs() < 1.0e-12);
    assert!(rec_insp.horizon_pf_ci95_lo < 0.05 && rec_insp.horizon_pf_ci95_hi > 0.05);
    assert!(
        rec_insp.rul.min <= rec_insp.rul.p05
            && rec_insp.rul.p05 <= rec_insp.rul.p10
            && rec_insp.rul.p10 <= rec_insp.rul.p25
            && rec_insp.rul.p25 <= rec_insp.rul.p50
            && rec_insp.rul.p50 <= rec_insp.rul.p75
            && rec_insp.rul.p75 <= rec_insp.rul.p90
            && rec_insp.rul.p90 <= rec_insp.rul.max
    );

    // Regime 2: Tight safety constraint (`max_acceptable_failure_prob = 0.001`) forces Repair
    // even when `Continue` or `Inspect` would otherwise have lower expected monetary cost!
    let costs_safety_veto = MaintenanceCostModel {
        horizon: 100.0,
        inspection_cost: 5_000.0,
        repair_cost: 15_000.0,
        retirement_cost: 60_000.0,
        failure_consequence_cost: 50_000.0, // Continue = $2.5k < Repair = $15k
        max_acceptable_failure_prob: 0.001, // Safety vetoes Continue (pf_hi~0.09) AND Inspect (pf_hi*0.05~0.0045 > 0.001)
        inspection_detection_prob: 0.95,
        inspection_false_alarm_prob: 0.01,
    };
    let rec_safe = evaluate_rul_and_maintenance_policy(
        &rul_samples,
        "hours",
        costs_safety_veto,
        &assumed_evidence(),
    )
    .expect("safety veto regime");
    assert_eq!(rec_safe.recommended_action, MaintenanceAction::Repair);
    assert!(rec_safe.safety_gate_triggered);
    assert!(
        !rec_safe.population_qualified,
        "AssumedPrior must never produce population_qualified=true (PO-24)"
    );

    // Regime 3: Repair more expensive than Retire -> recommends Retire!
    let costs_retire = MaintenanceCostModel {
        repair_cost: 80_000.0,
        retirement_cost: 40_000.0,
        ..costs_safety_veto
    };
    let rec_ret = evaluate_rul_and_maintenance_policy(
        &rul_samples,
        "hours",
        costs_retire,
        &measured_evidence(),
    )
    .expect("retire regime");
    assert_eq!(rec_ret.recommended_action, MaintenanceAction::Retire);

    // PO-24 refusal: MeasuredPopulation with < 20 specimens MUST refuse!
    let bad_ev = PopulationEvidence::MeasuredPopulation {
        source_id: "tiny-lot-n5".to_string(),
        sample_count: 5,
        goodness_of_fit_p_value: 0.5,
    };
    let err_po24 =
        evaluate_rul_and_maintenance_policy(&rul_samples, "hours", costs_inspect, &bad_ev)
            .expect_err("n<20 MeasuredPopulation must refuse");
    assert!(matches!(
        err_po24,
        ReliabilityError::PopulationEvidenceRequired(_)
    ));
}

/// G4 & G5: Hostile input refusals, non-Gaussian marginals (Uniform/Gumbel/Weibull),
/// cooperative cancellation, and strict bitwise determinism across repeated runs.
#[test]
fn g4_g5_hostile_refusals_cancellation_and_bitwise_determinism() {
    // 1. Non-SPD correlation matrix must refuse cleanly.
    let v2 = vec![
        RandomVariableSpec {
            name: "a".to_string(),
            unit: "m".to_string(),
            marginal: MarginalDistribution::Uniform { lo: 1.0, hi: 2.0 },
        },
        RandomVariableSpec {
            name: "b".to_string(),
            unit: "m".to_string(),
            marginal: MarginalDistribution::GumbelMax {
                location: 10.0,
                scale: 2.0,
            },
        },
        RandomVariableSpec {
            name: "c".to_string(),
            unit: "m".to_string(),
            marginal: MarginalDistribution::WeibullMin {
                scale: 5.0,
                shape: 2.5,
            },
        },
    ];
    let non_spd = [1.0, 0.9, 0.9, 0.9, 1.0, -0.9, 0.9, -0.9, 1.0];
    assert!(matches!(
        ReliabilitySpace::new(v2.clone(), Some(&non_spd), measured_evidence()),
        Err(ReliabilityError::CorrelationNotSpd(_))
    ));

    // 2. Non-Gaussian isoprobabilistic round-trip x -> u -> x accuracy.
    let valid_corr = [1.0, 0.3, 0.0, 0.3, 1.0, -0.2, 0.0, -0.2, 1.0];
    let space =
        ReliabilitySpace::new(v2, Some(&valid_corr), measured_evidence()).expect("non-gauss space");
    let u0 = [0.4, -1.1, 0.8];
    let x0 = space.u_to_x(&u0).expect("u_to_x");
    let u1 = space.x_to_u(&x0).expect("x_to_u");
    for i in 0..3 {
        assert!(
            (u0[i] - u1[i]).abs() < 1.0e-7,
            "isoprobabilistic round-trip failed on dim {i}: {} vs {}",
            u0[i],
            u1[i]
        );
    }

    // 3. Cancellation refusal on FORM and Subset Simulation.
    let cancelled_gate = CancelGate::new();
    cancelled_gate.request();
    assert_eq!(
        run_form(&space, |x| Ok(15.0 - x[1]), FormConfig::default(), &cancelled_gate),
        Err(ReliabilityError::Cancelled)
    );
    assert_eq!(
        run_subset_simulation(
            &space,
            &["m1"],
            SystemTopology::Series,
            |x| Ok(vec![15.0 - x[1]]),
            SubsetSimulationConfig::default(),
            &cancelled_gate,
        ),
        Err(ReliabilityError::Cancelled)
    );

    // 4. NaN limit-state value refuses cleanly.
    let ok_gate = CancelGate::new();
    assert!(matches!(
        run_form(&space, |_| Ok(f64::NAN), FormConfig::default(), &ok_gate),
        Err(ReliabilityError::NonFinite(_))
    ));

    // 5. Tight evaluation budget refuses cleanly.
    let err_budget = run_subset_simulation(
        &space,
        &["m1"],
        SystemTopology::Series,
        |x| Ok(vec![20.0 - x[1] - x[2]]),
        SubsetSimulationConfig {
            samples_per_level: 100,
            level_probability: 0.1,
            max_levels: 5,
            proposal_half_width: 1.0,
            seed: 42,
            max_total_evaluations: 50,
        },
        &ok_gate,
    )
    .expect_err("tight evaluation budget must refuse");
    assert!(matches!(err_budget, ReliabilityError::BudgetExceeded(_)));

    // 6. Strict bitwise determinism across two independent subset simulation runs.
    let cfg = SubsetSimulationConfig {
        samples_per_level: 400,
        level_probability: 0.1,
        max_levels: 6,
        proposal_half_width: 1.0,
        seed: 0xDEAD_BEEF,
        max_total_evaluations: 10_000,
    };
    let r_a = run_subset_simulation(
        &space,
        &["peak_wind", "fatigue"],
        SystemTopology::Series,
        |x| Ok(vec![18.0 - x[1], x[2] - 0.8 * x[0]]),
        cfg,
        &ok_gate,
    )
    .expect("run A");
    let r_b = run_subset_simulation(
        &space,
        &["peak_wind", "fatigue"],
        SystemTopology::Series,
        |x| Ok(vec![18.0 - x[1], x[2] - 0.8 * x[0]]),
        cfg,
        &ok_gate,
    )
    .expect("run B");
    assert_eq!(r_a.pf_estimate.to_bits(), r_b.pf_estimate.to_bits());
    assert_eq!(
        r_a.cov_uncorrelated_levels.to_bits(),
        r_b.cov_uncorrelated_levels.to_bits()
    );
    assert_eq!(r_a.receipt_digest, r_b.receipt_digest);
}
