//! Optimizer tests on made-up analytical and piecewise-kinked test functions
//! (`fs-dfo` + `fs-robust`, cleaned under `frankensim-rc-1109-root-3gc12.29.22`).
//!
//! IMPORTANT: This file tests the optimizers (`cmaes`, `moo::nsga2`,
//! `dro::wasserstein_worst_case`, `verify_adjoint_gradient`,
//! `RobustDesignStudyReceipt`, `build_colored_design_atlas`,
//! `admit_posterior_twin_update`) on **made-up mathematical test functions**
//! defined inside this test. No field solver, mechanism, or machine model is
//! executed here. The four real machine design studies (gear efficiency,
//! cogging, engine with knock, Geneva) remain open on
//! `frankensim-ext-e7-design-studies-uoib`, which must NOT close on this test.

#![forbid(unsafe_code)]

use core::f64::consts::PI;
use fs_dfo::design_studies::{
    DESIGN_STUDY_NO_CLAIM, DesignStudyError, RobustDesignStudyInput, RobustDesignStudyReceipt,
    SensitivityLane, admit_posterior_twin_update, build_colored_design_atlas,
    verify_adjoint_gradient,
};
use fs_dfo::moo::{NsgaParams, nsga2};
use fs_dfo::{CmaParams, cmaes};
use fs_rand::StreamKey;
use fs_robust::{Color, ColorRank, empirical_cvar};

// =============================================================================
// Synthetic Test Function 1: Smooth 3-D Trigonometric/Quadratic Test Function
// u = [x0 in [0.60, 0.90], x1 in [0.05, 1.35], x2 in [0.85, 1.80]]
// =============================================================================

#[derive(Clone, Copy)]
struct SmoothNoise {
    scale: f64,
    dx0: f64,
    dx1: f64,
    dx2: f64,
}

fn sample_smooth_ensemble(seed: u64, tile: u32, n: usize) -> Vec<SmoothNoise> {
    let mut s = StreamKey {
        seed,
        kernel: 0xE701,
        tile,
    }
    .stream();
    (0..n)
        .map(|_| SmoothNoise {
            scale: (1.0 + 0.025 * s.next_normal()).clamp(0.85, 1.15),
            dx0: 0.008 * s.next_normal(),
            dx1: 0.03 * s.next_normal(),
            dx2: 0.04 * s.next_normal(),
        })
        .collect()
}

/// Made-up smooth harmonic/quadratic test objective for projected-gradient + CVaR/DRO testing.
fn smooth_harmonic_sample(x: &[f64], xi: SmoothNoise) -> f64 {
    let a = x[0] + xi.dx0;
    let b = x[1] + xi.dx1;
    let c = (x[2] + xi.dx2).max(0.4);
    let h1 = (6.0 * PI * a).sin() * (PI * b).cos();
    let h2 = 0.35 * (12.0 * PI * a).sin() * (2.0 * PI * b).cos();
    let w_sq = (xi.scale / c).powi(2);
    let harmonic = w_sq * (1.8 * h1 * h1 + 0.9 * h2 * h2 + 0.08 * (a - 0.78).powi(2));
    let reg = 0.12 * (c - 1.25).powi(2);
    harmonic + reg
}

/// Mean of the smooth made-up test objective over an ensemble.
fn smooth_mean_objective(x: &[f64], ensemble: &[SmoothNoise]) -> f64 {
    ensemble
        .iter()
        .map(|&xi| smooth_harmonic_sample(x, xi))
        .sum::<f64>()
        / ensemble.len() as f64
}

/// Exact analytic gradient of `smooth_mean_objective` w.r.t. `x`.
fn smooth_mean_analytic_grad(x: &[f64], ensemble: &[SmoothNoise]) -> Vec<f64> {
    let mut g = [0.0_f64; 3];
    for &xi in ensemble {
        let a = x[0] + xi.dx0;
        let b = x[1] + xi.dx1;
        let c = (x[2] + xi.dx2).max(0.4);

        let s6 = (6.0 * PI * a).sin();
        let c6 = (6.0 * PI * a).cos();
        let s12 = (12.0 * PI * a).sin();
        let c12 = (12.0 * PI * a).cos();
        let cs1 = (PI * b).cos();
        let ss1 = (PI * b).sin();
        let cs2 = (2.0 * PI * b).cos();
        let ss2 = (2.0 * PI * b).sin();

        let h1 = s6 * cs1;
        let h2 = 0.35 * s12 * cs2;
        let dh1_da = 6.0 * PI * c6 * cs1;
        let dh2_da = 0.35 * 12.0 * PI * c12 * cs2;
        let dh1_db = -PI * s6 * ss1;
        let dh2_db = -0.35 * 2.0 * PI * s12 * ss2;

        let w_sq = (xi.scale / c).powi(2);
        let dw_sq_dc = -2.0 * w_sq / c;
        let inner = 1.8 * h1 * h1 + 0.9 * h2 * h2 + 0.08 * (a - 0.78).powi(2);

        g[0] += w_sq * (3.6 * h1 * dh1_da + 1.8 * h2 * dh2_da + 0.16 * (a - 0.78));
        g[1] += w_sq * (3.6 * h1 * dh1_db + 1.8 * h2 * dh2_db);
        g[2] += dw_sq_dc * inner + 0.24 * (c - 1.25);
    }
    let inv_n = 1.0 / ensemble.len() as f64;
    vec![g[0] * inv_n, g[1] * inv_n, g[2] * inv_n]
}

/// Made-up constraint scalar function (chance constraint: `>= 18.0`).
fn smooth_constraint_fn(x: &[f64], xi: SmoothNoise) -> f64 {
    let a = (x[0] + xi.dx0).clamp(0.4, 0.98);
    let b = x[1] + xi.dx1;
    let c = (x[2] + xi.dx2).max(0.4);
    let sinc = {
        let z = 0.18 * b;
        if z.abs() < 1e-12 { 1.0 } else { z.sin() / z }
    };
    36.0 * xi.scale * (0.5 * PI * a).sin() * sinc / c.powf(0.45)
}

/// Secondary made-up test objective for NSGA-II bi-objective Pareto-atlas testing.
fn smooth_secondary_fn(x: &[f64], ensemble: &[SmoothNoise]) -> f64 {
    ensemble
        .iter()
        .map(|&xi| {
            let a = x[0] + xi.dx0;
            let b = x[1] + xi.dx1;
            let c = (x[2] + xi.dx2).max(0.4);
            let primary = smooth_constraint_fn(x, xi).max(1.0);
            let t1 = 120.0 * (25.0 / primary).powi(2);
            let t2 = 18.0 * a * (xi.scale / c).powi(2) * (1.0 + 0.15 * b * b);
            t1 + t2
        })
        .sum::<f64>()
        / ensemble.len() as f64
}

fn project_smooth_box(x: &mut [f64]) {
    x[0] = x[0].clamp(0.60, 0.90);
    x[1] = x[1].clamp(0.05, 1.35);
    x[2] = x[2].clamp(0.85, 1.80);
}

// =============================================================================
// Synthetic Test Function 2: Nonsmooth Piecewise-Kinked Test Function for CMA-ES
// =============================================================================

#[derive(Clone, Copy)]
struct KinkedNoise {
    e1: f64,
    e2: f64,
    c: f64,
}

fn sample_kinked_ensemble(seed: u64, tile: u32, n: usize) -> Vec<KinkedNoise> {
    let mut s = StreamKey {
        seed,
        kernel: 0xE702,
        tile,
    }
    .stream();
    (0..n)
        .map(|_| KinkedNoise {
            e1: 8.0 * s.next_normal(),
            e2: 3.0 * s.next_normal(),
            c: (0.12 + 0.025 * s.next_normal()).clamp(0.05, 0.25),
        })
        .collect()
}

/// Made-up piecewise-kinked test function (`max(0, ...)` and `|...|`) for derivative-free CMA-ES testing.
fn piecewise_kinked_cost(x: &[f64], xi: KinkedNoise) -> f64 {
    let p0 = x[0].clamp(0.08, 0.35);
    let p1 = x[1].clamp(2.0, 120.0);
    let p2 = x[2].clamp(0.4, 1.8);

    let eff = p1 + xi.e2 + 0.45 * xi.e1;
    let k_lo = (2.0 - eff).max(0.0);
    let k_mid = (16.0 - eff).max(0.0);
    let k_hi = (eff - 22.0).max(0.0);
    let pen_hi = 0.08 * p2 * p2 * k_hi;
    let pen_lo = 0.35 * xi.c * k_mid * k_mid + 40.0 * k_lo * k_lo;
    let kink = 14.0 * (p0 - 0.18).abs() * p2 + 2.2 * (p2 - 0.95).powi(2);
    let box_pen =
        50.0 * ((x[0] - p0).powi(2) + ((x[1] - p1) / 20.0).powi(2) + (x[2] - p2).powi(2));
    0.4 + pen_hi + pen_lo + kink + box_pen
}

fn piecewise_kinked_feasible(x: &[f64], xi: KinkedNoise) -> bool {
    let eff = x[1] + xi.e2 + 0.45 * xi.e1;
    eff > 0.0 && eff < 65.0
}

fn run_synthetic_optimizer_benchmarks() -> (
    RobustDesignStudyReceipt,
    RobustDesignStudyReceipt,
    fs_dfo::design_studies::DesignAtlas,
    fs_dfo::design_studies::PosteriorTwinUpdate,
) {
    // 1. Smooth made-up test function (projected gradient + FD verification + NSGA-II atlas)
    let train_s = sample_smooth_ensemble(2026_0701, 0, 96);
    let oos_s = sample_smooth_ensemble(2026_0701, 1, 200);
    let x0_s = vec![0.71, 0.25, 1.05];

    let g_base = smooth_mean_analytic_grad(&x0_s, &train_s);
    let grad_rep = verify_adjoint_gradient(
        "synthetic_smooth_harmonic_fn",
        true,
        &x0_s,
        &g_base,
        1e-6,
        1e-6,
        |p| smooth_mean_objective(p, &train_s),
        &mut || false,
    )
    .expect("analytic gradient of made-up smooth function must match central FD");
    assert!(grad_rep.max_rel_error < 1e-7);

    let mut x_opt_s = x0_s.clone();
    let mut evals_s = 0usize;
    let mut step_len = 0.04;
    for _ in 0..45 {
        let g = smooth_mean_analytic_grad(&x_opt_s, &train_s);
        let f_curr = smooth_mean_objective(&x_opt_s, &train_s);
        evals_s += 1;
        let mut cand = vec![
            x_opt_s[0] - step_len * 0.06 * g[0],
            x_opt_s[1] - step_len * 0.12 * g[1],
            x_opt_s[2] - step_len * 0.25 * g[2],
        ];
        project_smooth_box(&mut cand);
        let f_cand = smooth_mean_objective(&cand, &train_s);
        if f_cand < f_curr {
            x_opt_s = cand;
        } else {
            step_len *= 0.5;
        }
    }

    let base_train_s: Vec<f64> = train_s
        .iter()
        .map(|&xi| smooth_harmonic_sample(&x0_s, xi))
        .collect();
    let opt_train_s: Vec<f64> = train_s
        .iter()
        .map(|&xi| smooth_harmonic_sample(&x_opt_s, xi))
        .collect();
    let base_oos_s: Vec<f64> = oos_s
        .iter()
        .map(|&xi| smooth_harmonic_sample(&x0_s, xi))
        .collect();
    let opt_oos_s: Vec<f64> = oos_s
        .iter()
        .map(|&xi| smooth_harmonic_sample(&x_opt_s, xi))
        .collect();
    let oos_feas_s = oos_s
        .iter()
        .filter(|&&xi| smooth_constraint_fn(&x_opt_s, xi) >= 18.0)
        .count();

    let colors_s = vec![
        Color::Verified { lo: 0.0, hi: 2.0 },
        Color::Estimated {
            estimator: "synthetic-smooth-ensemble-v1".into(),
            dispersion: 0.04,
        },
    ];
    let smooth_receipt = RobustDesignStudyReceipt::admit(
        RobustDesignStudyInput {
            study_id: "synthetic_smooth_harmonic_fn".into(),
            objective_unit: "1".into(),
            constraint_unit: "1".into(),
            objective_is_smooth: true,
            sensitivity_lane: SensitivityLane::AdjointVerified {
                max_fd_rel_error: grad_rep.max_rel_error,
                fd_step: grad_rep.fd_step,
            },
            cvar_alpha: 0.90,
            dro_radius: 0.05,
            eval_budget: 60,
            evals_used: evals_s,
            seed: 2026_0701,
            baseline_design: x0_s,
            optimized_design: x_opt_s,
            baseline_samples: base_train_s,
            optimized_samples: opt_train_s,
            oos_baseline_samples: base_oos_s,
            oos_optimized_samples: opt_oos_s,
            oos_feasible_count: oos_feas_s,
            required_coverage: 0.85,
            coverage_delta: 0.05,
            input_colors: colors_s.clone(),
        },
        &mut || false,
    )
    .expect("smooth synthetic optimizer test must admit");
    assert_eq!(smooth_receipt.headline_rank, ColorRank::Estimated);
    assert!(
        smooth_receipt.oos_optimized_cvar < 0.60 * smooth_receipt.oos_baseline_cvar,
        "synthetic smooth OOS CVaR must drop by >40%: base={:.4} opt={:.4}",
        smooth_receipt.oos_baseline_cvar,
        smooth_receipt.oos_optimized_cvar
    );
    assert!(smooth_receipt.optimized_dro < smooth_receipt.baseline_dro);

    let nsga_pop = nsga2(
        &mut |u: &[f64]| {
            let x = [
                0.60 + 0.30 * u[0],
                0.05 + 1.30 * u[1],
                0.85 + 0.95 * u[2],
            ];
            let samples: Vec<f64> = train_s
                .iter()
                .map(|&xi| smooth_harmonic_sample(&x, xi))
                .collect();
            let f1 = empirical_cvar(&samples, 0.90).expect("cvar").cvar();
            let f2 = smooth_secondary_fn(&x, &train_s);
            vec![f1, f2]
        },
        3,
        (0.0, 1.0),
        &NsgaParams {
            pop: 16,
            generations: 10,
            eta_c: 15.0,
            eta_m: 20.0,
            p_mut: 0.33,
            seed: 2026_0702,
        },
    );
    let elite_colors: Vec<Vec<Color>> = vec![colors_s; nsga_pop.len()];
    let atlas = build_colored_design_atlas(
        "synthetic_smooth_harmonic_fn",
        &nsga_pop,
        &elite_colors,
        &[4.0, 400.0],
        &mut || false,
    )
    .expect("colored Pareto atlas must build");
    assert!(
        atlas.hypervolume_value > 100.0,
        "Pareto atlas hypervolume must be substantial: {}",
        atlas.hypervolume_value
    );

    // 2. Nonsmooth piecewise-kinked made-up test function via production CMA-ES
    let train_k = sample_kinked_ensemble(2026_0703, 0, 64);
    let oos_k = sample_kinked_ensemble(2026_0703, 1, 200);
    let x0_k = vec![0.25, 48.0, 1.30];

    let decode_k = |u: &[f64]| -> Vec<f64> {
        vec![
            0.10 + 0.18 * u[0],
            10.0 + 60.0 * u[1],
            0.65 + 0.70 * u[2],
        ]
    };
    let u0 = vec![
        (x0_k[0] - 0.10) / 0.18,
        (x0_k[1] - 10.0) / 60.0,
        (x0_k[2] - 0.65) / 0.70,
    ];
    let cma_rep = cmaes(
        &mut |u: &[f64]| {
            let x = decode_k(u);
            let samples: Vec<f64> = train_k
                .iter()
                .map(|&xi| piecewise_kinked_cost(&x, xi))
                .collect();
            empirical_cvar(&samples, 0.90).expect("cvar").cvar()
        },
        &u0,
        &CmaParams {
            lambda: 8,
            sigma0: 0.22,
            max_evals: 160,
            f_target: 0.0,
            eigen_interval: 1,
        },
        2026_0704,
    );
    let x_opt_k = decode_k(&cma_rep.x_best);
    let base_train_k: Vec<f64> = train_k
        .iter()
        .map(|&xi| piecewise_kinked_cost(&x0_k, xi))
        .collect();
    let opt_train_k: Vec<f64> = train_k
        .iter()
        .map(|&xi| piecewise_kinked_cost(&x_opt_k, xi))
        .collect();
    let base_oos_k: Vec<f64> = oos_k
        .iter()
        .map(|&xi| piecewise_kinked_cost(&x0_k, xi))
        .collect();
    let opt_oos_k: Vec<f64> = oos_k
        .iter()
        .map(|&xi| piecewise_kinked_cost(&x_opt_k, xi))
        .collect();
    let oos_feas_k = oos_k
        .iter()
        .filter(|&&xi| piecewise_kinked_feasible(&x_opt_k, xi))
        .count();

    let kinked_receipt = RobustDesignStudyReceipt::admit(
        RobustDesignStudyInput {
            study_id: "synthetic_piecewise_kinked_fn".into(),
            objective_unit: "1".into(),
            constraint_unit: "1".into(),
            objective_is_smooth: false,
            sensitivity_lane: SensitivityLane::DerivativeFree {
                method: "cmaes".into(),
            },
            cvar_alpha: 0.90,
            dro_radius: 0.15,
            eval_budget: 200,
            evals_used: cma_rep.evals,
            seed: 2026_0704,
            baseline_design: x0_k,
            optimized_design: x_opt_k,
            baseline_samples: base_train_k,
            optimized_samples: opt_train_k,
            oos_baseline_samples: base_oos_k,
            oos_optimized_samples: opt_oos_k,
            oos_feasible_count: oos_feas_k,
            required_coverage: 0.85,
            coverage_delta: 0.05,
            input_colors: vec![Color::Estimated {
                estimator: "synthetic-kinked-cmaes-v1".into(),
                dispersion: 0.06,
            }],
        },
        &mut || false,
    )
    .expect("nonsmooth synthetic CMA-ES test must admit");
    assert!(
        kinked_receipt.oos_optimized_cvar < 0.55 * kinked_receipt.oos_baseline_cvar,
        "synthetic kinked OOS CVaR must drop substantially: base={:.4} opt={:.4}",
        kinked_receipt.oos_baseline_cvar,
        kinked_receipt.oos_optimized_cvar
    );
    assert!(kinked_receipt.optimized_dro < kinked_receipt.baseline_dro);

    // 3. Synthetic conjugate-Gaussian posterior update check (closed-form formula check)
    let synth_samples = [
        1.214, 1.219, 1.212, 1.217, 1.215, 1.218, 1.213, 1.216, 1.215, 1.217, 1.214, 1.216,
    ];
    let posterior = admit_posterior_twin_update(
        "synthetic_scalar_parameter",
        "1",
        1.200,
        0.030,
        ColorRank::Estimated,
        &synth_samples,
        0.008,
        ColorRank::Validated,
        ColorRank::Estimated,
        &mut || false,
    )
    .expect("evidence-monotone conjugate Gaussian update must admit");
    let tau_p = 1.0 / (0.030_f64 * 0.030);
    let tau_d = 12.0 / (0.008_f64 * 0.008);
    let expected_std = (1.0 / (tau_p + tau_d)).sqrt();
    let expected_mean = (tau_p * 1.200 + tau_d * posterior.observation_mean) / (tau_p + tau_d);
    assert!((posterior.posterior_std - expected_std).abs() < 1e-14);
    assert!((posterior.posterior_mean - expected_mean).abs() < 1e-14);
    assert!(posterior.posterior_std < posterior.prior_std);
    assert!(posterior.kl_divergence_nats > 0.0);

    (smooth_receipt, kinked_receipt, atlas, posterior)
}

#[test]
fn e7_design_studies_end_to_end_gate() {
    let (smooth_a, kinked_a, atlas_a, post_a) = run_synthetic_optimizer_benchmarks();
    let (smooth_b, kinked_b, atlas_b, post_b) = run_synthetic_optimizer_benchmarks();

    // Bitwise deterministic replay across independent runs
    assert_eq!(smooth_a, smooth_b);
    assert_eq!(kinked_a, kinked_b);
    assert_eq!(atlas_a, atlas_b);
    assert_eq!(post_a, post_b);
    assert_eq!(smooth_a.no_claim, DESIGN_STUDY_NO_CLAIM);
    assert_eq!(kinked_a.no_claim, DESIGN_STUDY_NO_CLAIM);

    // Exact canonical binary round-trip for both receipts
    let enc_s = smooth_a.to_canonical_bytes();
    let dec_s = RobustDesignStudyReceipt::from_canonical_bytes(&enc_s).expect("smooth round-trip");
    assert_eq!(smooth_a, dec_s);
    let enc_k = kinked_a.to_canonical_bytes();
    let dec_k = RobustDesignStudyReceipt::from_canonical_bytes(&enc_k).expect("kinked round-trip");
    assert_eq!(kinked_a, dec_k);

    // =========================================================================
    // Hostile Negative Twin: 7/7 Stable Typed Refusals
    // =========================================================================
    let train_s = sample_smooth_ensemble(2026_0701, 0, 32);
    let x0_s = vec![0.71, 0.25, 1.05];

    // (1) Claiming smooth adjoint on nonsmooth objective refuses fail-closed
    assert!(matches!(
        verify_adjoint_gradient(
            "synthetic_piecewise_kinked_fn",
            false,
            &[0.18, 16.0, 1.0],
            &[0.0, 0.0, 0.0],
            1e-6,
            1e-5,
            |_| 1.0,
            &mut || false,
        ),
        Err(DesignStudyError::NonsmoothAdjointClaimRefused { .. })
    ));

    // (2) Corrupted analytic gradient fails independent FD gate
    let mut bad_grad = smooth_mean_analytic_grad(&x0_s, &train_s);
    bad_grad[0] += 0.25;
    assert!(matches!(
        verify_adjoint_gradient(
            "synthetic_smooth_harmonic_fn",
            true,
            &x0_s,
            &bad_grad,
            1e-6,
            1e-6,
            |p| smooth_mean_objective(p, &train_s),
            &mut || false,
        ),
        Err(DesignStudyError::GradientVerificationFailed { .. })
    ));

    // (3) Uncolored objective refuses
    let make_hostile_input = || RobustDesignStudyInput {
        study_id: "hostile_synthetic_fn".into(),
        objective_unit: "1".into(),
        constraint_unit: "1".into(),
        objective_is_smooth: false,
        sensitivity_lane: SensitivityLane::DerivativeFree {
            method: "cmaes".into(),
        },
        cvar_alpha: 0.90,
        dro_radius: 0.05,
        eval_budget: 50,
        evals_used: 20,
        seed: 7,
        baseline_design: vec![1.0],
        optimized_design: vec![0.5],
        baseline_samples: vec![10.0; 64],
        optimized_samples: vec![5.0; 64],
        oos_baseline_samples: vec![10.0; 128],
        oos_optimized_samples: vec![5.0; 128],
        oos_feasible_count: 128,
        required_coverage: 0.85,
        coverage_delta: 0.05,
        input_colors: vec![Color::Verified { lo: 0.0, hi: 10.0 }],
    };
    let mut uncolored = make_hostile_input();
    uncolored.input_colors.clear();
    assert!(matches!(
        RobustDesignStudyReceipt::admit(uncolored, &mut || false),
        Err(DesignStudyError::UncoloredObjectiveRefused { .. })
    ));

    // (4) Non-improving candidate refuses
    let mut no_imp = make_hostile_input();
    no_imp.optimized_samples = vec![12.0; 64];
    assert!(matches!(
        RobustDesignStudyReceipt::admit(no_imp, &mut || false),
        Err(DesignStudyError::NoRobustImprovementRefused { .. })
    ));

    // (5) Violated chance constraint refuses via Hoeffding LCB
    let mut bad_cc = make_hostile_input();
    bad_cc.oos_feasible_count = 90;
    assert!(matches!(
        RobustDesignStudyReceipt::admit(bad_cc, &mut || false),
        Err(DesignStudyError::ChanceConstraintViolated { .. })
    ));

    // (6) Evidence laundering in conjugate Gaussian update refuses
    assert!(matches!(
        admit_posterior_twin_update(
            "synthetic_scalar_parameter",
            "1",
            1.200,
            0.030,
            ColorRank::Estimated,
            &[1.215, 1.216, 1.214],
            0.008,
            ColorRank::Validated,
            ColorRank::Verified,
            &mut || false,
        ),
        Err(DesignStudyError::EvidenceMonotonicityViolated { .. })
    ));

    // (7) Cooperative cancellation and tampered bytes both refuse fail-closed
    assert_eq!(
        RobustDesignStudyReceipt::admit(make_hostile_input(), &mut || true),
        Err(DesignStudyError::Cancelled)
    );
    let mut tampered = enc_s.clone();
    tampered[20] ^= 0x55;
    assert!(matches!(
        RobustDesignStudyReceipt::from_canonical_bytes(&tampered),
        Err(DesignStudyError::CorruptEncoding(_))
    ));

    let ds = smooth_a.study_digest.as_bytes();
    let dk = kinked_a.study_digest.as_bytes();
    println!(
        "E7_DESIGN_STUDIES_OK synthetic_smooth_cvar_drop={:.3} smooth_fd_err={:.3e} atlas_hv={:.1} synthetic_kinked_cvar_drop={:.3} conjugate_std_ratio={:.3} real_machine_studies=NO-DATA hostile_refusals=7/7 digest={:02x}{:02x}{:02x}{:02x}",
        1.0 - smooth_a.oos_optimized_cvar / smooth_a.oos_baseline_cvar,
        match smooth_a.sensitivity_lane {
            SensitivityLane::AdjointVerified {
                max_fd_rel_error, ..
            } => max_fd_rel_error,
            SensitivityLane::DerivativeFree { .. } => f64::NAN,
        },
        atlas_a.hypervolume_value,
        1.0 - kinked_a.oos_optimized_cvar / kinked_a.oos_baseline_cvar,
        post_a.posterior_std / post_a.prior_std,
        ds[0] ^ dk[0],
        ds[1] ^ dk[1],
        ds[2] ^ dk[2],
        ds[3] ^ dk[3],
    );
}
