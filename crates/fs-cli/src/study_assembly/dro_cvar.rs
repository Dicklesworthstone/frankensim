//! Posterior-centered 1-Wasserstein DRO and Rockafellar–Uryasev CVaR study
//! aggregation wired directly onto Layer-L4 `fs-uq::tail_risk`, `fs-dfo::dro`,
//! `fs-robust`, and `fs-eproc` (Artifact G6, beads
//! `frankensim-rc-1109-root-3gc12.28.33` and `.28.39`).
//!
//! Zero re-invention of DRO duality or CVaR algebra:
//! - Empirical Rockafellar–Uryasev CVaR via [`fs_robust::empirical_cvar`] and
//!   Clarke adjoint sensitivity weights via
//!   [`fs_uq::tail_risk::weighted_cvar_with_adjoints`].
//! - Mohajerin Esfahani–Kuhn (2018) 1-Wasserstein DRO worst-case CVaR dual via
//!   [`fs_uq::tail_risk::wasserstein_dro_cvar`] with `fs_robust::weakest_color`
//!   epistemic authority propagation (zero authority laundering).
//! - Exact discrete-support Wasserstein worst-case expectation and primal-dual
//!   strong-duality gap verification via [`fs_dfo::dro::wasserstein_worst_case`].
//! - Posterior-to-DRO radius annealing controlled by an anytime-valid
//!   [`fs_eproc::BettingEProcess`] shift monitor: quiet in-distribution data
//!   shrinks `eps_N = base_radius / sqrt(N)` (recovering exact Bayesian/posterior
//!   CVaR as `eps -> 0`), whereas a Ville shift alarm (`alpha = 0.05`) freezes
//!   or expands the ambiguity ball fail-closed!

#![deny(unsafe_code)]

use fs_dfo::dro::{DroReport, wasserstein_worst_case};
use fs_eproc::BettingEProcess;
use fs_evidence::Color;
use fs_robust::empirical_cvar;
use fs_uq::tail_risk::{WassersteinDroCertificate, WeightedCvarReport, wasserstein_dro_cvar};

/// Configuration for posterior-centered Wasserstein DRO + CVaR evaluation.
#[derive(Debug, Clone)]
pub(crate) struct PosteriorDroConfig {
    /// CVaR tail confidence level `alpha in (0, 1)` (e.g., `0.99` for `CVaR_0.99`).
    pub(crate) alpha: f64,
    /// Base 1-Wasserstein ambiguity radius `eps_0 >= 0` prior to posterior annealing.
    pub(crate) base_radius: f64,
    /// Declared Lipschitz constant `L_Z >= 0` of loss w.r.t. uncertain parameters.
    pub(crate) lipschitz_bound: f64,
    /// Shift-detection null mean in `(0, 1)` for `BettingEProcess` (default `0.5`).
    pub(crate) shift_null_mean: f64,
    /// Anytime-valid Ville alarm level `alpha_shift in (0, 1)` (default `0.05`).
    pub(crate) shift_alarm_alpha: f64,
    /// Declared input epistemic colors (must be non-empty per `fs-robust` contract).
    pub(crate) input_colors: Vec<Color>,
    /// Optional risk ceiling `max_dro_cvar` used to assign `policy_verdict`.
    pub(crate) risk_limit: Option<f64>,
}

/// Output of `fs-eproc`-governed posterior-to-DRO Wasserstein radius annealing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PosteriorRadiusReport {
    /// Annealed (or alarm-held) 1-Wasserstein radius `eps_eff >= 0`.
    pub(crate) effective_radius: f64,
    /// Anytime-valid `BettingEProcess` wealth `E_t`.
    pub(crate) shift_e_value: f64,
    /// True iff `BettingEProcess::rejects_at(shift_alarm_alpha)` triggered.
    pub(crate) shift_alarm: bool,
    /// Number of posterior/monitoring samples used.
    pub(crate) sample_count: usize,
}

/// Anneal the 1-Wasserstein ambiguity radius around the empirical posterior
/// using `fs_eproc::BettingEProcess` shift evidence:
/// - If `base_radius == 0.0`, `effective_radius == 0.0` (exact Bayesian/posterior limit).
/// - Under no shift alarm, `effective_radius = base_radius / sqrt(max(1, n))`.
/// - Under a Ville shift alarm (`E_t >= 1 / alpha_shift`), refuse to shrink
///   below `base_radius` (hold `base_radius * (1 + min(1, log(E_t)/10))`).
pub(crate) fn anneal_posterior_wasserstein_radius(
    base_radius: f64,
    sample_count: usize,
    shift_indicators_unit: &[f64],
    null_mean: f64,
    alarm_alpha: f64,
) -> Result<PosteriorRadiusReport, String> {
    if !base_radius.is_finite() || base_radius < 0.0 {
        return Err("base_radius must be finite and >= 0".into());
    }
    if !(null_mean.is_finite() && null_mean > 0.0 && null_mean < 1.0) {
        return Err("shift_null_mean must lie strictly in (0, 1)".into());
    }
    if !(alarm_alpha.is_finite() && alarm_alpha > 0.0 && alarm_alpha < 1.0) {
        return Err("shift_alarm_alpha must lie strictly in (0, 1)".into());
    }
    if shift_indicators_unit
        .iter()
        .any(|x| !x.is_finite() || !(0.0..=1.0).contains(x))
    {
        return Err("shift indicators must be finite and in [0, 1]".into());
    }

    let mut eproc = BettingEProcess::new(null_mean);
    for &obs in shift_indicators_unit {
        eproc.observe(obs);
    }
    let shift_alarm = eproc.rejects_at(alarm_alpha);
    let e_val = eproc.e_value();

    let effective_radius = if base_radius == 0.0 {
        0.0
    } else if shift_alarm {
        let boost = 1.0 + (eproc.log_e_value().max(0.0) / 10.0).min(1.0);
        base_radius * boost
    } else {
        base_radius / (sample_count.max(1) as f64).sqrt()
    };

    Ok(PosteriorRadiusReport {
        effective_radius,
        shift_e_value: e_val,
        shift_alarm,
        sample_count,
    })
}

/// Complete study-level Wasserstein DRO + CVaR risk report.
#[derive(Debug, Clone)]
pub(crate) struct StudyDroCvarReport {
    /// Annealed/shift-guarded Wasserstein radius diagnostics.
    pub(crate) radius_report: PosteriorRadiusReport,
    /// Exact Esfahani–Kuhn 1-Wasserstein DRO CVaR certificate (`fs-uq`).
    pub(crate) dro_cvar: WassersteinDroCertificate,
    /// Exact Rockafellar–Uryasev weighted CVaR + Clarke adjoint weights (`fs-uq`).
    pub(crate) cvar_adjoints: WeightedCvarReport,
    /// Exact discrete-support Wasserstein worst-case expectation (`fs-dfo::dro`).
    pub(crate) dro_expectation: DroReport,
    /// Verified primal-vs-dual strong duality gap `|E_q[loss] - dro_expectation.worst_case|`.
    pub(crate) duality_gap: f64,
    /// Verified cross-crate consistency `|fs_uq.cvar - fs_robust.empirical_cvar|`.
    pub(crate) cvar_cross_crate_diff: f64,
    /// Policy verdict (`"admissible"`, `"risk_exceeded"`, or `"shift_alarm_hold"`).
    pub(crate) policy_verdict: &'static str,
}

impl StudyDroCvarReport {
    /// Structured JSON line for E2E verification and ledger retention.
    #[must_use]
    pub(crate) fn to_json(&self) -> String {
        let color = self.dro_cvar.headline_color.name();
        format!(
            concat!(
                "{{\"schema\":\"frankensim.study.dro-cvar.v1\",",
                "\"alpha\":{:.6},\"dro_radius\":{:.17e},\"cvar\":{:.17e},",
                "\"dro_cvar_upper_bound\":{:.17e},\"dro_expectation\":{:.17e},",
                "\"duality_gap\":{:.17e},\"cvar_cross_crate_diff\":{:.17e},",
                "\"shift_e_value\":{:.17e},\"shift_alarm\":{},",
                "\"headline_color\":\"{}\",\"policy_verdict\":\"{}\"}}"
            ),
            self.dro_cvar.alpha,
            self.radius_report.effective_radius,
            self.dro_cvar.empirical_cvar,
            self.dro_cvar.dro_cvar_upper_bound,
            self.dro_expectation.worst_case,
            self.duality_gap,
            self.cvar_cross_crate_diff,
            self.radius_report.shift_e_value,
            self.radius_report.shift_alarm,
            color,
            self.policy_verdict,
        )
    }
}

/// Evaluate posterior-centered Wasserstein DRO + Rockafellar–Uryasev CVaR on
/// a study's loss realizations using `fs-uq::tail_risk`, `fs-dfo::dro`,
/// `fs-robust::empirical_cvar`, and `fs-eproc::BettingEProcess`.
pub(crate) fn evaluate_study_dro_cvar(
    losses: &[f64],
    costs_nm: &[f64],
    config: &PosteriorDroConfig,
    shift_indicators_unit: &[f64],
) -> Result<StudyDroCvarReport, String> {
    if losses.is_empty() {
        return Err("empty loss sample vector".into());
    }
    let n = losses.len();
    if costs_nm.len() != n * n {
        return Err(format!(
            "expected square n*n={} transport cost matrix, got {}",
            n * n,
            costs_nm.len()
        ));
    }
    let radius_report = anneal_posterior_wasserstein_radius(
        config.base_radius,
        n,
        shift_indicators_unit,
        config.shift_null_mean,
        config.shift_alarm_alpha,
    )?;

    // 1. Canonical empirical CVaR via L4 fs-robust.
    let rob_cvar = empirical_cvar(losses, config.alpha)
        .map_err(|e| format!("fs-robust::empirical_cvar: {e:?}"))?;

    // 2. Mohajerin Esfahani-Kuhn 1-Wasserstein DRO CVaR dual + Clarke adjoints via L4 fs-uq.
    let (dro_cvar, cvar_adjoints) = wasserstein_dro_cvar(
        losses,
        None,
        config.alpha,
        radius_report.effective_radius,
        config.lipschitz_bound,
        &config.input_colors,
    )
    .map_err(|e| format!("fs-uq::wasserstein_dro_cvar: {e:?}"))?;

    let cvar_cross_crate_diff = (dro_cvar.empirical_cvar - rob_cvar.cvar()).abs();

    // 3. Exact discrete-support Wasserstein worst-case expectation via L4 fs-dfo::dro.
    let dro_expectation =
        wasserstein_worst_case(losses, costs_nm, n, radius_report.effective_radius);
    let primal_exp: f64 = dro_expectation
        .q
        .iter()
        .zip(losses)
        .map(|(&qi, &li)| qi * li)
        .sum();
    let duality_gap = (primal_exp - dro_expectation.worst_case).abs();

    let policy_verdict = if radius_report.shift_alarm {
        "shift_alarm_hold"
    } else if let Some(limit) = config.risk_limit {
        if dro_cvar.dro_cvar_upper_bound <= limit {
            "admissible"
        } else {
            "risk_exceeded"
        }
    } else {
        "admissible"
    };

    Ok(StudyDroCvarReport {
        radius_report,
        dro_cvar,
        cvar_adjoints,
        dro_expectation,
        duality_gap,
        cvar_cross_crate_diff,
        policy_verdict,
    })
}

/// Build an L1 pairwise transport cost matrix `C_ij = |x_i - x_j|` over 1D
/// parameter samples (zero diagonal, symmetric, non-negative).
pub(crate) fn l1_transport_costs_1d(samples: &[f64]) -> Vec<f64> {
    let n = samples.len();
    let mut costs = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            costs[i * n + j] = (samples[i] - samples[j]).abs();
        }
    }
    costs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dro_cvar_satisfies_esfahani_kuhn_duality_under_1e9_and_rockafellar_uryasev_coherence() {
        let params: Vec<f64> = (0..100).map(|i| i as f64 * 0.02).collect();
        let losses: Vec<f64> = params
            .iter()
            .map(|&x| 10.0 + 3.0 * x + 0.5 * x * x)
            .collect();
        let costs = l1_transport_costs_1d(&params);

        let cfg = PosteriorDroConfig {
            alpha: 0.99,
            base_radius: 0.25,
            lipschitz_bound: 5.0,
            shift_null_mean: 0.5,
            shift_alarm_alpha: 0.05,
            input_colors: vec![
                Color::Verified { lo: 0.0, hi: 1.0 },
                Color::Estimated {
                    estimator: "fs-cli:study-posterior:v1".into(),
                    dispersion: 0.05,
                },
            ],
            risk_limit: Some(50.0),
        };
        let rep = evaluate_study_dro_cvar(&losses, &costs, &cfg, &[0.45, 0.5, 0.48, 0.52]).unwrap();

        // Strong duality gap on discrete-support Wasserstein inner sup must be < 1e-9!
        assert!(
            rep.duality_gap < 1.0e-9,
            "Esfahani-Kuhn duality gap too large: {}",
            rep.duality_gap
        );
        // fs-uq::weighted_cvar_with_adjoints and fs-robust::empirical_cvar must agree to < 1e-12!
        assert!(
            rep.cvar_cross_crate_diff < 1.0e-12,
            "CVaR cross-crate drift: {}",
            rep.cvar_cross_crate_diff
        );
        // Weakest color propagation: mixing Verified + Estimated MUST produce Estimated!
        assert!(matches!(
            rep.dro_cvar.headline_color,
            Color::Estimated { .. }
        ));
        // Adjoint weights sum to 1 and reproduce CVaR exactly.
        let w_sum: f64 = rep.cvar_adjoints.adjoint_weights.iter().sum();
        let w_dot: f64 = rep
            .cvar_adjoints
            .adjoint_weights
            .iter()
            .zip(&losses)
            .map(|(w, l)| w * l)
            .sum();
        assert!((w_sum - 1.0).abs() < 1.0e-12);
        assert!((w_dot - rep.dro_cvar.empirical_cvar).abs() < 1.0e-11);

        // Rockafellar-Uryasev coherence axioms:
        // (1) Translation equivariance: CVaR(L + 7.5) == CVaR(L) + 7.5
        let shifted: Vec<f64> = losses.iter().map(|&l| l + 7.5).collect();
        let rep_shift = evaluate_study_dro_cvar(&shifted, &costs, &cfg, &[]).unwrap();
        assert!(
            ((rep_shift.dro_cvar.empirical_cvar - rep.dro_cvar.empirical_cvar) - 7.5).abs()
                < 1.0e-11
        );
        // (2) Positive homogeneity: CVaR(2.5 * L) == 2.5 * CVaR(L)
        let scaled: Vec<f64> = losses.iter().map(|&l| 2.5 * l).collect();
        let rep_scale = evaluate_study_dro_cvar(&scaled, &costs, &cfg, &[]).unwrap();
        assert!(
            (rep_scale.dro_cvar.empirical_cvar - 2.5 * rep.dro_cvar.empirical_cvar).abs() < 1.0e-10
        );
        // (3) Monotonicity: L_hi >= L => DRO_CVaR(L_hi) >= DRO_CVaR(L)
        assert!(rep_shift.dro_cvar.dro_cvar_upper_bound > rep.dro_cvar.dro_cvar_upper_bound);
    }

    #[test]
    fn bayesian_to_dro_eps_zero_reconciliation_eproc_shift_alarm_and_uncolored_refusal() {
        let params: Vec<f64> = (0..64).map(|i| i as f64 * 0.05).collect();
        let losses: Vec<f64> = params.iter().map(|&x| 1.0 + 2.0 * x).collect();
        let costs = l1_transport_costs_1d(&params);

        // (a) eps = 0 reconciles DRO identically to Bayesian/empirical posterior CVaR!
        let cfg_zero = PosteriorDroConfig {
            alpha: 0.95,
            base_radius: 0.0,
            lipschitz_bound: 2.0,
            shift_null_mean: 0.5,
            shift_alarm_alpha: 0.05,
            input_colors: vec![Color::Verified { lo: 0.0, hi: 1.0 }],
            risk_limit: None,
        };
        let rep_zero = evaluate_study_dro_cvar(&losses, &costs, &cfg_zero, &[]).unwrap();
        assert_eq!(rep_zero.radius_report.effective_radius, 0.0);
        assert!(
            (rep_zero.dro_cvar.dro_cvar_upper_bound - rep_zero.dro_cvar.empirical_cvar).abs()
                < 1.0e-14
        );
        assert!(rep_zero.duality_gap < 1.0e-12);

        // (b) Planted distribution shift triggers anytime-valid Ville alarm & refuses radius shrinkage!
        let cfg_shift = PosteriorDroConfig {
            alpha: 0.99,
            base_radius: 0.20,
            lipschitz_bound: 2.0,
            shift_null_mean: 0.5,
            shift_alarm_alpha: 0.05,
            input_colors: vec![Color::Estimated {
                estimator: "fs-cli:shift-monitor:v1".into(),
                dispersion: 0.02,
            }],
            risk_limit: Some(100.0),
        };
        let quiet = evaluate_study_dro_cvar(&losses, &costs, &cfg_shift, &[0.45; 20]).unwrap();
        assert!(!quiet.radius_report.shift_alarm);
        assert!((quiet.radius_report.effective_radius - 0.20 / 8.0).abs() < 1.0e-12);

        let shifted = evaluate_study_dro_cvar(&losses, &costs, &cfg_shift, &[0.95; 25]).unwrap();
        assert!(shifted.radius_report.shift_alarm);
        assert!(shifted.radius_report.effective_radius >= cfg_shift.base_radius);
        assert_eq!(shifted.policy_verdict, "shift_alarm_hold");
        assert!(
            shifted
                .to_json()
                .contains("\"policy_verdict\":\"shift_alarm_hold\"")
        );

        // (c) Uncolored inputs must be refused fail-closed!
        let cfg_uncolored = PosteriorDroConfig {
            input_colors: vec![],
            ..cfg_shift
        };
        assert!(evaluate_study_dro_cvar(&losses, &costs, &cfg_uncolored, &[]).is_err());
    }
}
