//! Canonical Phase E7 release gate (`e7.uq_reliability`) for bead
//! `frankensim-ext-uq-reliability-upgrades-pwui`, exercising the landed
//! production UQ, rare-event, dependence, sensitivity, and anytime-valid
//! reliability owners in `fs-uq`:
//!
//! 1. **Rare-Event Importance Sampling (`ImportanceExecution`):**
//!    - 5-sigma standard-normal tail (`p = 2.8665157e-7`) resolved within 15%
//!      with ESS > 500, exact likelihood-weight reconstruction (`< 1e-13`),
//!      `Color::Estimated` authority honesty, plus correlated 2-D joint-Gaussian
//!      (`rho = 0.6`) rare-event limit state matching the same analytic tail.
//! 2. **Correlated Dependence & Empirical Marginals (`GaussianCopulaExecution`):**
//!    - `EmpiricalMarginal` + correlated Gaussian copula (`rho = 0.85`)
//!      demonstrating significant positive rank correlation and tail-sum
//!      variance amplification vs naive independence (`rho = 0.0`).
//! 3. **Anytime-Valid Bernoulli Compliance & Checkpoint/Restore (`UqExecution`):**
//!    - Exact match against `fs_eproc::bernoulli::BernoulliMixtureCs`,
//!      zero-failure nonzero uncertainty (`lo < 1.0`), bit-exact checkpoint and
//!      resumption equivalence, and `RefusedExecution` invalidation on failed or
//!      non-finite samples.
//! 4. **Global Sobol Sensitivity (`SobolExecution`):**
//!    - Recovers analytical variance shares for additive (`x0 + 2*x1` ->
//!      `[0.2, 0.8, 0.0]`) and pure interaction (`x0 * x1` -> first-order `0`,
//!      total-order `1`) fixtures.
//! 5. **Audited Multilevel Monte Carlo (`MlmcExecution`):**
//!    - Backward-Euler cooling ODE refinement ladder with exact telescoping
//!      mean & variance reconstruction matching the analytical expectation.
//! 6. **Bitwise BLAKE3 Replay & 7/7 Hostile Typed Refusals:**
//!    - `InvalidAlpha` (0.0, 1.0, NaN), `InvalidHalfWidth` (negative, NaN),
//!      `MissingThreshold`, `RefusedExecution`, invalid `EmpiricalMarginal`,
//!      plus cooperative cancellation on `ImportanceExecution` and `MlmcExecution`.

use fs_blake3::{ContentHash, hash_bytes};
use fs_eproc::bernoulli::BernoulliMixtureCs;
use fs_evidence::Color;
use fs_uq::{
    CorrelationModel, EmpiricalMarginal, GaussianCopulaExecution, INVERSE_ECDF_RULE_ID,
    ImportanceConfig, ImportanceExecution, MlmcExecution, ParameterUncertainty, PropagationMethod,
    SobolExecution, UqComplianceError, UqExecution, UqPlan, UqStatus,
};

fn cooling_backward_euler(level: usize, parameters: &[f64]) -> Result<f64, &'static str> {
    let steps = 1usize << level;
    let factor = 1.0 + parameters[0] / steps as f64;
    let mut temperature = 1.0;
    for _ in 0..steps {
        temperature /= factor;
    }
    Ok(temperature)
}

fn pearson_corr(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for (&x, &y) in xs.iter().zip(ys) {
        let a = x - mx;
        let b = y - my;
        num += a * b;
        dx2 += a * a;
        dy2 += b * b;
    }
    num / (dx2 * dy2).sqrt()
}

#[derive(Debug)]
struct UqGateMetrics {
    is_5sigma_rel_err: f64,
    is_corr_rel_err: f64,
    is_ess: f64,
    copula_corr: f64,
    indep_corr: f64,
    copula_var_ratio: f64,
    anytime_lo: f64,
    sobol_add_err: f64,
    sobol_int_err: f64,
    mlmc_z_score: f64,
    digest: [u8; 32],
}

fn run_uq_reliability_pipeline() -> UqGateMetrics {
    let mut payload = Vec::<u8>::with_capacity(4096);
    let mut push_f64 = |v: f64| {
        assert!(v.is_finite(), "non-finite UQ metric: {v}");
        payload.extend_from_slice(&v.to_le_bytes());
    };

    // =========================================================================
    // 1. 5-Sigma Rare-Event Importance Sampling (1-D + Correlated 2-D)
    // =========================================================================
    let exact_5sigma = 2.866_515_718_791_933e-7;
    let mut is_plan = UqPlan::new("limit_state_1d", PropagationMethod::MonteCarlo, 8192)
        .with_parameter(ParameterUncertainty::gaussian("load", 0.0, 1.0, "N"))
        .with_correlation(CorrelationModel::Independent)
        .with_compliance_threshold(5.0);
    is_plan.seed = 83;
    let mut is_run = ImportanceExecution::new(
        &is_plan,
        ImportanceConfig {
            germ_shift: vec![5.0],
            defensive_fraction: 0.1,
        },
    )
    .expect("valid 1-D importance config");
    let is_report = is_run.advance(usize::MAX, || false, |x| Ok::<_, &str>(x[0]));
    assert_eq!(is_report.status, UqStatus::Complete);
    assert!(matches!(is_report.evidence_color, Color::Estimated { .. }));
    let is_est = is_report.estimate.expect("importance estimate");
    let is_5sigma_rel_err = (is_est.failure_probability / exact_5sigma - 1.0).abs();
    let is_ess = is_est.failure_effective_samples.expect("ESS");
    assert!(
        is_5sigma_rel_err < 0.15 && is_ess > 500.0,
        "5-sigma IS failed: rel_err={is_5sigma_rel_err:.4}, ess={is_ess:.1}"
    );
    // Independent likelihood-weight reconstruction from raw paid observations (< 1e-13).
    let is_obs = is_run.observations();
    assert_eq!(is_obs.len(), 8192);
    let recon_w_mean =
        is_obs.iter().map(|o| o.likelihood_weight).sum::<f64>() / is_obs.len() as f64;
    let recon_fail_sum: f64 = is_obs
        .iter()
        .filter(|o| o.failed)
        .map(|o| o.likelihood_weight)
        .sum();
    let recon_fail_sq: f64 = is_obs
        .iter()
        .filter(|o| o.failed)
        .map(|o| o.likelihood_weight * o.likelihood_weight)
        .sum();
    let recon_p = recon_fail_sum / is_obs.len() as f64;
    let recon_ess = (recon_fail_sum * recon_fail_sum) / recon_fail_sq;
    assert!(
        (is_est.failure_probability - recon_p).abs() / recon_p.max(1e-30) < 1e-13
            && (is_ess - recon_ess).abs() / recon_ess < 1e-13
            && (is_est.mean_likelihood_weight - recon_w_mean).abs() / recon_w_mean.max(1e-30)
                < 1e-13
            && (recon_w_mean - 1.0).abs() < 0.05,
        "IS observation likelihood-weight reconstruction mismatch: p={recon_p:.6e} vs {:.6e}, w_mean={recon_w_mean:.4}",
        is_est.failure_probability
    );
    push_f64(is_est.failure_probability);
    push_f64(is_ess);

    // Correlated 2-D joint-Gaussian rare event (rho = 0.6)
    let rho = 0.6_f64;
    let denom = (2.0 + 2.0 * rho).sqrt();
    let mut corr_plan = UqPlan::new("limit_state_2d", PropagationMethod::MonteCarlo, 8192)
        .with_parameter(ParameterUncertainty::gaussian("load", 100.0, 3.0, "N"))
        .with_parameter(ParameterUncertainty::gaussian("modulus", 20.0, 2.0, "Pa"))
        .with_correlation(CorrelationModel::JointGaussian {
            matrix: vec![vec![1.0, rho], vec![rho, 1.0]],
        })
        .with_compliance_threshold(5.0);
    corr_plan.seed = 83;
    let mut corr_run = ImportanceExecution::new(
        &corr_plan,
        ImportanceConfig {
            germ_shift: vec![
                5.0 * (1.0 + rho) / denom,
                5.0 * (1.0 - rho * rho).sqrt() / denom,
            ],
            defensive_fraction: 0.1,
        },
    )
    .expect("valid correlated 2-D importance config");
    let corr_report = corr_run.advance(usize::MAX, || false, |x| {
        let a = (x[0] - 100.0) / 3.0;
        let b = (x[1] - 20.0) / 2.0;
        Ok::<_, &str>((a + b) / denom)
    });
    assert_eq!(corr_report.status, UqStatus::Complete);
    let corr_est = corr_report.estimate.expect("correlated IS estimate");
    let is_corr_rel_err = (corr_est.failure_probability / exact_5sigma - 1.0).abs();
    assert!(
        is_corr_rel_err < 0.15,
        "correlated 2-D 5-sigma IS failed: rel_err={is_corr_rel_err:.4}"
    );
    push_f64(corr_est.failure_probability);

    // =========================================================================
    // 2. Correlated Empirical Copula vs Naive Independence
    // =========================================================================
    let sample_values: Vec<f64> = (0..64).map(|i| -3.0 + 6.0 * (i as f64) / 63.0).collect();
    let emp_a = EmpiricalMarginal::new(sample_values.clone(), INVERSE_ECDF_RULE_ID)
        .expect("valid empirical marginal A");
    let emp_b = EmpiricalMarginal::new(sample_values, INVERSE_ECDF_RULE_ID)
        .expect("valid empirical marginal B");
    let mut cop_plan = UqPlan::new("sum_stack", PropagationMethod::MonteCarlo, 4096)
        .with_correlation(CorrelationModel::Independent)
        .with_parameter(ParameterUncertainty::empirical("a", emp_a, "mm"))
        .with_parameter(ParameterUncertainty::empirical("b", emp_b, "mm"))
        .with_compliance_threshold(10.0);
    cop_plan.seed = 41;

    let sample_copula = |r: f64| -> (Vec<f64>, Vec<f64>, f64) {
        let mut xs = Vec::with_capacity(4096);
        let mut ys = Vec::with_capacity(4096);
        let mat = vec![vec![1.0, r], vec![r, 1.0]];
        let report = GaussianCopulaExecution::new(&cop_plan, &mat)
            .expect("valid copula execution")
            .advance(4096, || false, |v| {
                xs.push(v[0]);
                ys.push(v[1]);
                Ok::<_, &str>(v[0] + v[1])
            });
        assert_eq!(report.status, UqStatus::Complete);
        let sd = report.std_dev.expect("copula std_dev");
        let var_sum = sd * sd;
        (xs, ys, var_sum)
    };
    let (cx, cy, var_corr) = sample_copula(0.85);
    let (ix, iy, var_indep) = sample_copula(0.0);
    let copula_corr = pearson_corr(&cx, &cy);
    let indep_corr = pearson_corr(&ix, &iy);
    let copula_var_ratio = var_corr / var_indep;
    assert!(
        copula_corr > 0.75 && indep_corr.abs() < 0.08 && copula_var_ratio > 1.65,
        "correlated copula must separate from independence: corr={copula_corr:.3}, indep={indep_corr:.3}, var_ratio={copula_var_ratio:.3}"
    );
    push_f64(copula_corr);
    push_f64(copula_var_ratio);

    // =========================================================================
    // 3. Anytime-Valid Bernoulli Compliance + Bitwise Checkpoint/Restore
    // =========================================================================
    let mut comp_plan = UqPlan::new("anytime_qoi", PropagationMethod::MonteCarlo, 1024)
        .with_correlation(CorrelationModel::Independent)
        .with_parameter(ParameterUncertainty::uniform("u", 0.0, 1.0, "1"))
        .with_compliance_threshold(0.5);
    comp_plan.seed = 19;
    let model_hash = ContentHash([0x5a; 32]);

    let mut exec_part = UqExecution::new(&comp_plan).expect("valid UqExecution");
    exec_part.advance(256, || false, |x| Ok::<_, &str>(x[0]));
    let ckpt = exec_part.checkpoint(model_hash).expect("checkpoint");
    let mut restored = UqExecution::restore(&comp_plan, model_hash, &ckpt).expect("restore");
    restored.advance(1024, || false, |x| Ok::<_, &str>(x[0]));

    let mut exec_full = UqExecution::new(&comp_plan).expect("valid full UqExecution");
    exec_full.advance(1024, || false, |x| Ok::<_, &str>(x[0]));

    let obs_restored = restored
        .assess_bernoulli_compliance(0.05, 0.0)
        .expect("valid restored compliance")
        .expect("nonempty compliance");
    let obs_full = exec_full
        .assess_bernoulli_compliance(0.05, 0.0)
        .expect("valid full compliance")
        .expect("nonempty compliance");
    assert_eq!(
        obs_restored, obs_full,
        "checkpoint-restored anytime compliance must match uninterrupted execution bitwise"
    );

    // Independent reconstruction via fs_eproc::bernoulli::BernoulliMixtureCs
    let mut cs = BernoulliMixtureCs::new(0.05).expect("valid alpha");
    for &val in exec_full.observations() {
        cs.observe(val <= 0.5).expect("valid bernoulli obs");
    }
    let cs_iv = cs.interval().expect("interval").expect("nonempty");
    assert_eq!(
        (obs_full.mean, obs_full.lo, obs_full.hi, obs_full.n),
        (cs_iv.mean, cs_iv.lo, cs_iv.hi, cs_iv.n)
    );
    assert!(
        obs_full.lo <= 0.5 && 0.5 <= obs_full.hi,
        "95% anytime-valid CS [{}, {}] must cover true p=0.5",
        obs_full.lo,
        obs_full.hi
    );

    // Zero-failure honesty check: 0 failures out of 1024 still retains nonzero lower uncertainty
    let mut zero_fail = UqExecution::new(&comp_plan).expect("zero-fail UqExecution");
    zero_fail.advance(1024, || false, |_| Ok::<_, &str>(0.5));
    let zf_cs = zero_fail
        .assess_bernoulli_compliance(0.05, 0.0)
        .expect("zf cs")
        .expect("nonempty");
    assert_eq!(zf_cs.mean, 1.0);
    assert!(zf_cs.lo > 0.99 && zf_cs.lo < 1.0);
    push_f64(obs_full.lo);
    push_f64(obs_full.hi);
    push_f64(zf_cs.lo);

    // =========================================================================
    // 4. Global Sobol Sensitivity (Additive + Pure Interaction)
    // =========================================================================
    let rows = 8192;
    let dims = 3;
    let mut sob_plan = UqPlan::new("sobol_qoi", PropagationMethod::MonteCarlo, rows * (dims + 2))
        .with_correlation(CorrelationModel::Independent);
    sob_plan.seed = 81231;
    for i in 0..dims {
        sob_plan = sob_plan.with_parameter(ParameterUncertainty::uniform(
            &format!("x{i}"),
            -1.0,
            1.0,
            "1",
        ));
    }
    let add_rep = SobolExecution::new(&sob_plan)
        .expect("sobol additive")
        .advance(usize::MAX, || false, |x| Ok::<_, &str>(x[0] + 2.0 * x[1]));
    let add_est = add_rep.estimate.expect("additive sobol");
    let sobol_add_err = add_est
        .effects
        .iter()
        .zip([0.2_f64, 0.8, 0.0])
        .map(|(e, want)| (e.first_order - want).abs().max((e.total_order - want).abs()))
        .fold(0.0_f64, f64::max);
    assert!(
        sobol_add_err < 0.05 && add_est.effects[2].total_order == 0.0,
        "Sobol additive variance shares failed: max_err={sobol_add_err:.4}"
    );

    let int_rep = SobolExecution::new(&sob_plan)
        .expect("sobol interaction")
        .advance(usize::MAX, || false, |x| Ok::<_, &str>(x[0] * x[1]));
    let int_eff = int_rep.estimate.expect("interaction sobol").effects;
    let sobol_int_err = int_eff[0]
        .first_order
        .abs()
        .max(int_eff[1].first_order.abs())
        .max((int_eff[0].total_order - 1.0).abs())
        .max((int_eff[1].total_order - 1.0).abs());
    assert!(
        sobol_int_err < 0.05 && int_eff[2].total_order == 0.0,
        "Sobol pure-interaction shares failed: max_err={sobol_int_err:.4}"
    );
    push_f64(add_est.effects[0].first_order);
    push_f64(add_est.effects[1].first_order);
    push_f64(int_eff[0].total_order);

    // =========================================================================
    // 5. Audited Multilevel Monte Carlo (Backward-Euler Cooling Ladder)
    // =========================================================================
    let alloc = [2048, 512, 128, 64];
    let mlmc_calls = alloc[0] + 2 * alloc[1..].iter().sum::<usize>();
    let mut mlmc_plan = UqPlan::new(
        "cooling_ratio",
        PropagationMethod::MultilevelMonteCarlo,
        mlmc_calls,
    )
    .with_parameter(ParameterUncertainty::uniform("k", 1.0, 2.0, "1/s"));
    mlmc_plan.seed = 83;
    let mut mlmc = MlmcExecution::new(&mlmc_plan, &alloc).expect("valid MLMC");
    let mlmc_rep = mlmc.advance(usize::MAX, || false, cooling_backward_euler);
    assert_eq!(mlmc_rep.status, UqStatus::Complete);
    assert!(!mlmc_rep.pending_pair);
    assert!(matches!(mlmc_rep.evidence_color, Color::Estimated { .. }));
    let mlmc_est = mlmc_rep.estimate.expect("MLMC estimate");
    let expected_fine_mean =
        8.0 / 7.0 * ((1.0_f64 + 1.0 / 8.0).powi(-7) - (1.0_f64 + 2.0 / 8.0).powi(-7));
    let mlmc_se = mlmc_est.standard_error.expect("MLMC SE");
    // Independent exact telescoping mean & variance reconstruction from raw level corrections.
    let mut tele_mean = 0.0_f64;
    let mut tele_var = 0.0_f64;
    for lvl in 0..alloc.len() {
        let corr = mlmc.corrections(lvl).expect("level corrections");
        assert_eq!(corr.len(), alloc[lvl]);
        let n = corr.len() as f64;
        let mean_l = corr.iter().sum::<f64>() / n;
        let var_l = corr.iter().map(|&x| (x - mean_l) * (x - mean_l)).sum::<f64>() / (n - 1.0);
        tele_mean += mean_l;
        tele_var += var_l / n;
    }
    assert!(
        (mlmc_est.mean - tele_mean).abs() / tele_mean.abs().max(1e-30) < 1e-14
            && (mlmc_se - tele_var.sqrt()).abs() / mlmc_se.max(1e-30) < 1e-13,
        "MLMC telescoping reconstruction failed: mean={} vs {tele_mean}, se={mlmc_se} vs {}",
        mlmc_est.mean,
        tele_var.sqrt()
    );
    let mlmc_z_score = (mlmc_est.mean - expected_fine_mean).abs() / mlmc_se;
    assert!(
        mlmc_z_score < 5.0,
        "MLMC telescoping mean deviated from exact fine expectation: z={mlmc_z_score:.2}"
    );
    push_f64(mlmc_est.mean);
    push_f64(mlmc_se);

    let digest = hash_bytes(&payload).0;
    UqGateMetrics {
        is_5sigma_rel_err,
        is_corr_rel_err,
        is_ess,
        copula_corr,
        indep_corr,
        copula_var_ratio,
        anytime_lo: obs_full.lo,
        sobol_add_err,
        sobol_int_err,
        mlmc_z_score,
        digest,
    }
}

#[test]
fn e7_uq_reliability_end_to_end_gate() {
    let run1 = run_uq_reliability_pipeline();
    let run2 = run_uq_reliability_pipeline();
    assert_eq!(
        run1.digest, run2.digest,
        "independent UQ reliability pipeline replay must be bitwise identical"
    );

    // =========================================================================
    // Hostile Negative Twin: 7/7 Stable Typed Refusals & Cancellation
    // =========================================================================
    let plan = UqPlan::new("qoi", PropagationMethod::MonteCarlo, 64)
        .with_correlation(CorrelationModel::Independent)
        .with_parameter(ParameterUncertainty::uniform("u", 0.0, 1.0, "1"))
        .with_compliance_threshold(0.5);

    // 1. Invalid alpha (0.0 / 1.0 / NaN) refuses without mutating execution
    let exec = UqExecution::new(&plan).expect("valid exec");
    assert_eq!(
        exec.assess_bernoulli_compliance(0.0, 0.1),
        Err(UqComplianceError::InvalidAlpha)
    );
    assert_eq!(
        exec.assess_bernoulli_compliance(1.0, 0.1),
        Err(UqComplianceError::InvalidAlpha)
    );
    assert_eq!(
        exec.assess_bernoulli_compliance(f64::NAN, 0.1),
        Err(UqComplianceError::InvalidAlpha)
    );

    // 2. Invalid negative / NaN half-width refuses
    assert_eq!(
        exec.assess_bernoulli_compliance(0.05, -0.1),
        Err(UqComplianceError::InvalidHalfWidth)
    );
    assert_eq!(
        exec.assess_bernoulli_compliance(0.05, f64::NAN),
        Err(UqComplianceError::InvalidHalfWidth)
    );

    // 3. Missing compliance threshold refuses
    let mut no_thresh = plan.clone();
    no_thresh.compliance_threshold = None;
    let exec_no_thresh = UqExecution::new(&no_thresh).expect("valid exec");
    assert_eq!(
        exec_no_thresh.assess_bernoulli_compliance(0.05, 0.1),
        Err(UqComplianceError::MissingThreshold)
    );

    // 4. Non-finite sample invalidates prefix inference with RefusedExecution
    let mut poisoned = UqExecution::new(&plan).expect("valid exec");
    poisoned.advance(8, || false, |_| Ok::<_, &str>(0.25));
    assert_eq!(
        poisoned.advance(1, || false, |_| Ok::<_, &str>(f64::NAN)).status,
        UqStatus::Refused
    );
    assert_eq!(
        poisoned.assess_bernoulli_compliance(0.05, 0.1),
        Err(UqComplianceError::RefusedExecution)
    );

    // 5. Empty or non-finite EmpiricalMarginal refuses
    assert!(
        EmpiricalMarginal::new(vec![], INVERSE_ECDF_RULE_ID).is_err(),
        "empty empirical sample set must refuse"
    );
    assert!(
        EmpiricalMarginal::new(vec![1.0, f64::NAN], INVERSE_ECDF_RULE_ID).is_err(),
        "non-finite empirical sample must refuse"
    );

    // 6. Cooperative cancellation on ImportanceExecution pauses with zero paid calls
    let mut is_cancel_plan = UqPlan::new("cancel_is", PropagationMethod::MonteCarlo, 64)
        .with_parameter(ParameterUncertainty::gaussian("z", 0.0, 1.0, "1"))
        .with_correlation(CorrelationModel::Independent)
        .with_compliance_threshold(3.0);
    is_cancel_plan.seed = 7;
    let mut is_cancel = ImportanceExecution::new(
        &is_cancel_plan,
        ImportanceConfig {
            germ_shift: vec![3.0],
            defensive_fraction: 0.1,
        },
    )
    .expect("valid IS plan");
    let is_c_rep = is_cancel.advance(usize::MAX, || true, |x| Ok::<_, &str>(x[0]));
    assert_eq!(is_c_rep.status, UqStatus::Cancelled);
    assert_eq!(is_c_rep.evaluations_attempted, 0);

    // 7. Cooperative cancellation on MlmcExecution pauses with zero paid calls and no estimate
    let mlmc_cancel_plan = UqPlan::new(
        "cancel_mlmc",
        PropagationMethod::MultilevelMonteCarlo,
        4 + 2 * 4,
    )
    .with_parameter(ParameterUncertainty::uniform("k", 1.0, 2.0, "1/s"));
    let mut mlmc_cancel = MlmcExecution::new(&mlmc_cancel_plan, &[4, 4]).expect("valid MLMC");
    let mlmc_c_rep = mlmc_cancel.advance(usize::MAX, || true, cooling_backward_euler);
    assert_eq!(mlmc_c_rep.status, UqStatus::Cancelled);
    assert_eq!(mlmc_c_rep.model_calls_evaluated, 0);
    assert!(mlmc_c_rep.estimate.is_none());

    println!(
        "E7_UQ_RELIABILITY_OK is_5sig_err={:.4} is_corr_err={:.4} is_ess={:.1} cop_r={:.3} indep_r={:.3} var_ratio={:.3} cs_lo={:.4} sobol_add_err={:.4} sobol_int_err={:.4} mlmc_z={:.2} hostile_refusals=7/7 digest={:02x}{:02x}{:02x}{:02x}",
        run1.is_5sigma_rel_err,
        run1.is_corr_rel_err,
        run1.is_ess,
        run1.copula_corr,
        run1.indep_corr,
        run1.copula_var_ratio,
        run1.anytime_lo,
        run1.sobol_add_err,
        run1.sobol_int_err,
        run1.mlmc_z_score,
        run1.digest[0],
        run1.digest[1],
        run1.digest[2],
        run1.digest[3],
    );
}
