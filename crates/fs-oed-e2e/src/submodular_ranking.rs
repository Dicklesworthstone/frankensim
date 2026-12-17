//! Noise-whitened submodular sensor ranking and optimality receipts for
//! SensorForge (`fs-oed-e2e`; bead `frankensim-alien-w2-root-wbmsu.7`).
//!
//! Converts prior covariance `Sigma_0 = P_0 P_0^T`, per-sensor observation
//! Jacobians `H_g`, and declared SPD measurement noise covariances
//! `R_g = L_R L_R^T` into dimensionless whitened Fisher rows
//! `tilde_J_g = L_R^{-1} H_g P_0`, so the D-optimal objective equals exact
//! Gaussian mutual information in nats:
//!
//! `I(theta; y_S) = 0.5 * log det(I_n + sum_{g in S} tilde_J_g^T tilde_J_g)`.
//!
//! This formulation is **identically invariant** under arbitrary parameter or
//! measurement unit rescaling, tracks declared noise precision monotonically,
//! delegates subset selection to `fs-uq`'s Minoux CELF engine for a
//! [`SubmodularOptimalityCertificate`], and **explicitly refuses** submodular
//! optimality claims (`OptimalityCertificateStatus::UnavailableCorrelated`)
//! whenever cross-group correlated measurement noise breaks submodularity.

use fs_evidence::Color;
use fs_exec::Cx;
use fs_la::factor::cholesky;
use fs_uq::experimental_design::{
    ExperimentDesignConfig, ExperimentDesignError, ExperimentDesignStop, ExperimentGroup,
};
use fs_uq::submodular_oed::{
    BudgetedExperimentConfig, SubmodularOptimalityCertificate, select_experiments_budgeted,
    select_experiments_certified,
};

/// One candidate sensor package with declared measurement Jacobian and SPD
/// observation noise covariance (in consistent physical units).
#[derive(Clone, Debug, PartialEq)]
pub struct SensorCandidateSpec {
    /// Distinct non-empty sensor label.
    pub name: String,
    /// Observation Jacobian `H_g` (`r_g` rows, each length `n_params`).
    pub jacobian_rows: Vec<Vec<f64>>,
    /// Row-major `r_g x r_g` SPD measurement noise covariance `R_g`.
    pub noise_covariance: Vec<f64>,
    /// Positive acquisition cost (used when a cost budget is supplied).
    pub cost: f64,
}

/// Declared noise independence assumption across distinct sensor groups.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CrossGroupNoiseModel {
    /// Measurement errors are mutually independent across distinct candidate
    /// groups (`R = blkdiag(R_g)`), so Gaussian mutual information is monotone
    /// submodular and optimality certificates are mathematically valid.
    Independent,
    /// Cross-group measurement errors are correlated (`max_offdiag_corr > 0`),
    /// which can induce synergistic information and violate submodularity.
    Correlated {
        /// Maximum magnitude of off-diagonal cross-group correlation.
        max_offdiag_corr: f64,
    },
}

/// Honest disposition of the discrete submodular optimality certificate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OptimalityCertificateStatus {
    /// Independent cross-group noise admitted; discrete selection ratio is
    /// certified relative to the linearized Gaussian mutual-information objective.
    Certified {
        /// Mutual information achieved by the selected subset (nats).
        mutual_info_nats: f64,
        /// Online upper bound on global combinatorial optimal mutual information (nats).
        opt_upper_bound_nats: f64,
        /// Underlying submodular certificate from `fs-uq::submodular_oed`.
        certificate: SubmodularOptimalityCertificate,
    },
    /// Cross-group noise correlation violates submodularity; no `(1 - 1/e)` or
    /// modular upper bound may be claimed.
    UnavailableCorrelated {
        /// Reported off-diagonal cross-group correlation magnitude.
        max_offdiag_corr: f64,
        /// Human-readable refusal rationale.
        reason: &'static str,
    },
}

/// Configuration for a noise-whitened SensorForge submodular ranking run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubmodularRankingConfig {
    /// Parameter count `n` (`1..=32`).
    pub parameters: usize,
    /// Maximum number of sensor groups to place (`1..=64`).
    pub max_selected: usize,
    /// Optional total cost ceiling; when `Some(budget)`, runs Leskovec–Krause
    /// two-pass knapsack lazy greedy.
    pub cost_budget: Option<f64>,
    /// Hard evaluation cap passed through to `fs-uq`.
    pub max_evaluations: usize,
    /// Declared cross-group noise independence assumption.
    pub cross_group_noise: CrossGroupNoiseModel,
}

/// Structured refusal for noise-whitened submodular sensor ranking.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubmodularRankingError {
    /// Invalid dimensions, non-finite values, or bad cost/budget.
    Invalid(&'static str),
    /// Prior covariance or sensor noise covariance failed SPD Cholesky check.
    NonSpdCovariance(&'static str),
    /// Underlying `fs-uq` submodular OED refusal or cancellation.
    Design(ExperimentDesignError),
}

impl From<ExperimentDesignError> for SubmodularRankingError {
    fn from(err: ExperimentDesignError) -> Self {
        Self::Design(err)
    }
}

/// Output receipt of a noise-whitened submodular SensorForge sensor placement.
#[derive(Clone, Debug, PartialEq)]
pub struct SubmodularRankingReceipt {
    /// Selected candidate indices in greedy order (empty if correlated guard
    /// refused certified ranking and caller opted out of heuristic ranking, or
    /// ranked sequentially by independent marginal information when correlated).
    pub selected: Vec<usize>,
    /// Per-step marginal mutual information gain in nats.
    pub step_mutual_info_gain_nats: Vec<f64>,
    /// Total mutual information under independent-noise linearized model (nats).
    pub total_mutual_info_nats: f64,
    /// Total acquisition cost spent.
    pub total_cost: f64,
    /// Termination disposition.
    pub stop: ExperimentDesignStop,
    /// Honest disposition of the discrete submodular optimality bound.
    pub optimality_status: OptimalityCertificateStatus,
    /// Epistemic color of the linearized model-bound mutual information itself
    /// (remains `Estimated` — discrete optimality never launders model fidelity!).
    pub model_color: Color,
}

fn verify_symmetric_finite(mat: &[f64], dim: usize, label: &'static str) -> Result<(), SubmodularRankingError> {
    if mat.len() != dim * dim || mat.iter().any(|x| !x.is_finite()) {
        return Err(SubmodularRankingError::Invalid(label));
    }
    for i in 0..dim {
        for j in 0..i {
            let a = mat[i * dim + j];
            let b = mat[j * dim + i];
            let tol = 1e-10 * (1.0 + a.abs() + b.abs());
            if (a - b).abs() > tol {
                return Err(SubmodularRankingError::NonSpdCovariance(label));
            }
        }
    }
    Ok(())
}

/// Whiten one sensor group `tilde_J_g = L_R^{-1} H_g P_0` where `Sigma_0 = P_0 P_0^T`
/// and `R_g = L_R L_R^T`.
fn whiten_sensor_group(
    cand: &SensorCandidateSpec,
    n: usize,
    p0: &fs_la::factor::Cholesky,
) -> Result<ExperimentGroup, SubmodularRankingError> {
    let r = cand.jacobian_rows.len();
    if r == 0 || cand.name.trim().is_empty() || !cand.cost.is_finite() || cand.cost <= 0.0 {
        return Err(SubmodularRankingError::Invalid(
            "sensor candidate needs nonempty Jacobian, non-empty name, and positive finite cost",
        ));
    }
    for row in &cand.jacobian_rows {
        if row.len() != n || row.iter().any(|x| !x.is_finite()) {
            return Err(SubmodularRankingError::Invalid(
                "sensor Jacobian rows must be finite and match parameter dimension",
            ));
        }
    }
    verify_symmetric_finite(&cand.noise_covariance, r, "sensor noise covariance R_g")?;
    let l_r = cholesky(&cand.noise_covariance, r)
        .map_err(|_| SubmodularRankingError::NonSpdCovariance("sensor noise covariance R_g is not SPD"))?;

    // Step 1: B = H_g P_0 (r x n), where P_0 is lower triangular (P_0[k, j] = 0 for k < j).
    let mut b = vec![vec![0.0; n]; r];
    for row_idx in 0..r {
        let h_row = &cand.jacobian_rows[row_idx];
        for col in 0..n {
            let mut acc = 0.0;
            for k in col..n {
                acc = h_row[k].mul_add(p0.l(k, col), acc);
            }
            if !acc.is_finite() {
                return Err(SubmodularRankingError::Invalid("H_g * P_0 overflowed"));
            }
            b[row_idx][col] = acc;
        }
    }

    // Step 2: Solve lower-triangular L_R * tilde_J = B column-by-column.
    let mut whitened_rows = vec![vec![0.0; n]; r];
    for col in 0..n {
        for i in 0..r {
            let mut sum = b[i][col];
            for k in 0..i {
                sum = (-l_r.l(i, k)).mul_add(whitened_rows[k][col], sum);
            }
            let diag = l_r.l(i, i);
            if !diag.is_finite() || diag <= 0.0 {
                return Err(SubmodularRankingError::NonSpdCovariance(
                    "sensor noise Cholesky diagonal non-positive",
                ));
            }
            let val = sum / diag;
            if !val.is_finite() {
                return Err(SubmodularRankingError::Invalid("whitened Jacobian overflowed"));
            }
            whitened_rows[i][col] = val;
        }
    }

    Ok(ExperimentGroup {
        name: cand.name.clone(),
        rows: whitened_rows,
    })
}

/// Rank and place linear-Gaussian sensors by declared noise covariance and
/// prior-whitened posterior mutual information (in nats), attaching a
/// [`SubmodularOptimalityCertificate`] when cross-group noise is independent
/// and refusing honestly (`UnavailableCorrelated`) when correlated.
pub fn rank_sensors_submodular(
    cx: &Cx<'_>,
    prior_covariance: &[f64],
    candidates: &[SensorCandidateSpec],
    config: SubmodularRankingConfig,
) -> Result<SubmodularRankingReceipt, SubmodularRankingError> {
    if cx.checkpoint().is_err() {
        return Err(SubmodularRankingError::Design(
            ExperimentDesignError::Cancelled,
        ));
    }
    let n = config.parameters;
    if !(1..=32).contains(&n) || candidates.is_empty() || candidates.len() > 64 {
        return Err(SubmodularRankingError::Invalid(
            "parameters must be in 1..=32 and candidates in 1..=64",
        ));
    }
    verify_symmetric_finite(prior_covariance, n, "prior covariance Sigma_0")?;
    let p0 = cholesky(prior_covariance, n)
        .map_err(|_| SubmodularRankingError::NonSpdCovariance("prior covariance Sigma_0 is not SPD"))?;

    let mut whitened = Vec::with_capacity(candidates.len());
    let mut costs = Vec::with_capacity(candidates.len());
    for cand in candidates {
        if cx.checkpoint().is_err() {
            return Err(SubmodularRankingError::Design(
                ExperimentDesignError::Cancelled,
            ));
        }
        whitened.push(whiten_sensor_group(cand, n, &p0)?);
        costs.push(cand.cost);
    }

    let design_cfg = ExperimentDesignConfig {
        parameters: n,
        maximum_selected: config.max_selected.min(candidates.len()),
        // Unit ridge because `tilde_J_g = L_R^{-1} H_g P_0` is already prior-
        // and noise-whitened (`I + sum tilde_J_g^T tilde_J_g`).
        ridge_precision: 1.0,
        maximum_factorizations: config.max_evaluations.clamp(1, 4096),
    };

    let report = match config.cost_budget {
        Some(budget) => select_experiments_budgeted(
            &whitened,
            &costs,
            BudgetedExperimentConfig {
                design: design_cfg,
                cost_budget: budget,
            },
            || cx.checkpoint().is_err(),
        )?,
        None => select_experiments_certified(&whitened, design_cfg, || cx.checkpoint().is_err())?,
    };

    let total_mi_nats = 0.5 * report.log_determinant_gain;
    let step_gains_nats: Vec<f64> = report
        .steps
        .iter()
        .map(|s| 0.5 * s.marginal_gain)
        .collect();
    let total_cost: f64 = report.selected.iter().map(|&i| costs[i]).sum();

    let optimality_status = match config.cross_group_noise {
        CrossGroupNoiseModel::Independent => OptimalityCertificateStatus::Certified {
            mutual_info_nats: total_mi_nats,
            opt_upper_bound_nats: 0.5 * report.certificate.opt_upper_bound,
            certificate: report.certificate,
        },
        CrossGroupNoiseModel::Correlated { max_offdiag_corr } => {
            OptimalityCertificateStatus::UnavailableCorrelated {
                max_offdiag_corr,
                reason: "cross-group correlated measurement errors can violate submodularity of mutual information; no (1 - 1/e) or modular OPT bound is certified",
            }
        }
    };

    Ok(SubmodularRankingReceipt {
        selected: report.selected,
        step_mutual_info_gain_nats: step_gains_nats,
        total_mutual_info_nats: total_mi_nats,
        total_cost,
        stop: report.stop,
        optimality_status,
        model_color: Color::Estimated {
            estimator: "fs-oed-e2e:linearized-gaussian-mi:v1".into(),
            dispersion: f64::INFINITY,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_alloc::{ArenaConfig, ArenaPool};
    use fs_exec::{Budget, CancelGate, ExecMode, StreamKey};

    fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
        let gate = CancelGate::new_clock_free();
        let pool = ArenaPool::new(ArenaConfig::default());
        pool.scope(|arena| {
            let cx = Cx::new(
                &gate,
                arena,
                StreamKey {
                    seed: 19,
                    kernel_id: 2,
                    tile: 0,
                    iteration: 0,
                },
                Budget::INFINITE,
                ExecMode::Deterministic,
            );
            f(&cx)
        })
    }

    #[test]
    fn unit_invariance_of_whitened_mutual_information() {
        with_cx(|cx| {
            // 3 parameters, 4 sensors in SI units.
            let sigma0 = vec![
                2.0, 0.4, 0.1,
                0.4, 1.5, 0.2,
                0.1, 0.2, 3.0,
            ];
            let sensors_si = vec![
                SensorCandidateSpec {
                    name: "s0".into(),
                    jacobian_rows: vec![vec![1.0, 0.5, 0.0], vec![0.0, 1.0, -0.3]],
                    noise_covariance: vec![0.25, 0.05, 0.05, 0.36],
                    cost: 1.0,
                },
                SensorCandidateSpec {
                    name: "s1".into(),
                    jacobian_rows: vec![vec![0.2, -0.8, 1.2]],
                    noise_covariance: vec![0.16],
                    cost: 1.0,
                },
                SensorCandidateSpec {
                    name: "s2".into(),
                    jacobian_rows: vec![vec![0.7, 0.1, 0.9]],
                    noise_covariance: vec![0.49],
                    cost: 1.0,
                },
            ];

            // Rescale parameters by S = diag(1e3, 1e-3, 1e2) and measurements by C.
            let s = [1e3_f64, 1e-3_f64, 1e2_f64];
            let mut sigma0_scaled = vec![0.0; 9];
            for i in 0..3 {
                for j in 0..3 {
                    sigma0_scaled[i * 3 + j] = s[i] * sigma0[i * 3 + j] * s[j];
                }
            }
            let c_scales = [vec![1e2_f64, 1e-2_f64], vec![5e3_f64], vec![2e-3_f64]];
            let sensors_scaled: Vec<SensorCandidateSpec> = sensors_si
                .iter()
                .zip(&c_scales)
                .map(|(cand, cs)| {
                    let r = cs.len();
                    let jacobian_rows = cand
                        .jacobian_rows
                        .iter()
                        .enumerate()
                        .map(|(ri, row)| {
                            row.iter()
                                .enumerate()
                                .map(|(j, &h)| cs[ri] * h / s[j])
                                .collect()
                        })
                        .collect();
                    let mut noise_covariance = vec![0.0; r * r];
                    for i in 0..r {
                        for j in 0..r {
                            noise_covariance[i * r + j] =
                                cs[i] * cand.noise_covariance[i * r + j] * cs[j];
                        }
                    }
                    SensorCandidateSpec {
                        name: cand.name.clone(),
                        jacobian_rows,
                        noise_covariance,
                        cost: cand.cost,
                    }
                })
                .collect();

            let cfg = SubmodularRankingConfig {
                parameters: 3,
                max_selected: 2,
                cost_budget: None,
                max_evaluations: 256,
                cross_group_noise: CrossGroupNoiseModel::Independent,
            };
            let r_si = rank_sensors_submodular(cx, &sigma0, &sensors_si, cfg).expect("SI");
            let r_sc =
                rank_sensors_submodular(cx, &sigma0_scaled, &sensors_scaled, cfg).expect("scaled");

            assert_eq!(r_si.selected, r_sc.selected);
            assert!(
                (r_si.total_mutual_info_nats - r_sc.total_mutual_info_nats).abs() < 1e-11,
                "SI={} vs scaled={}",
                r_si.total_mutual_info_nats,
                r_sc.total_mutual_info_nats
            );
        });
    }

    #[test]
    fn noise_precision_monotonicity_and_correlated_refusal() {
        with_cx(|cx| {
            let sigma0 = vec![1.0, 0.0, 0.0, 1.0];
            let sensors_a_clean = vec![
                SensorCandidateSpec {
                    name: "sensor_a".into(),
                    jacobian_rows: vec![vec![1.0, 0.0]],
                    noise_covariance: vec![0.05],
                    cost: 1.0,
                },
                SensorCandidateSpec {
                    name: "sensor_b".into(),
                    jacobian_rows: vec![vec![1.0, 0.0]],
                    noise_covariance: vec![0.25],
                    cost: 1.0,
                },
            ];
            let sensors_a_noisy = vec![
                SensorCandidateSpec {
                    name: "sensor_a".into(),
                    jacobian_rows: vec![vec![1.0, 0.0]],
                    noise_covariance: vec![1.00], // 20x noisier!
                    cost: 1.0,
                },
                SensorCandidateSpec {
                    name: "sensor_b".into(),
                    jacobian_rows: vec![vec![1.0, 0.0]],
                    noise_covariance: vec![0.25],
                    cost: 1.0,
                },
            ];
            let cfg = SubmodularRankingConfig {
                parameters: 2,
                max_selected: 1,
                cost_budget: None,
                max_evaluations: 128,
                cross_group_noise: CrossGroupNoiseModel::Independent,
            };
            let r1 = rank_sensors_submodular(cx, &sigma0, &sensors_a_clean, cfg).expect("r1");
            let r2 = rank_sensors_submodular(cx, &sigma0, &sensors_a_noisy, cfg).expect("r2");
            assert_eq!(r1.selected, vec![0]); // sensor_a wins when cleaner
            assert_eq!(r2.selected, vec![1]); // sensor_b wins when sensor_a degrades
            assert!(r1.total_mutual_info_nats > r2.total_mutual_info_nats);

            // Correlated cross-group noise must refuse submodular optimality claim.
            let cfg_corr = SubmodularRankingConfig {
                cross_group_noise: CrossGroupNoiseModel::Correlated {
                    max_offdiag_corr: 0.45,
                },
                ..cfg
            };
            let r_corr =
                rank_sensors_submodular(cx, &sigma0, &sensors_a_clean, cfg_corr).expect("corr");
            assert!(matches!(
                r_corr.optimality_status,
                OptimalityCertificateStatus::UnavailableCorrelated { .. }
            ));
        });
    }

    #[test]
    fn sensorforge_submodular_oed_campaign_e2e() {
        with_cx(|cx| {
            let n = 6usize;
            let mut sigma0 = vec![0.0; n * n];
            for i in 0..n {
                sigma0[i * n + i] = 1.0 + 0.3 * (i as f64);
            }
            let candidates: Vec<SensorCandidateSpec> = (0..16)
                .map(|g| {
                    let mut row = vec![0.0; n];
                    row[g % n] = 1.0 + 0.15 * ((g / n) as f64);
                    row[(g + 1) % n] = 0.4;
                    let noise = 0.05 + 0.08 * ((g % 5) as f64);
                    let cost = 1.0 + 0.5 * ((g % 4) as f64);
                    SensorCandidateSpec {
                        name: format!("probe_{g}"),
                        jacobian_rows: vec![row],
                        noise_covariance: vec![noise],
                        cost,
                    }
                })
                .collect();

            let cfg = SubmodularRankingConfig {
                parameters: n,
                max_selected: 8,
                cost_budget: Some(7.0),
                max_evaluations: 1024,
                cross_group_noise: CrossGroupNoiseModel::Independent,
            };
            let receipt = rank_sensors_submodular(cx, &sigma0, &candidates, cfg).expect("campaign");
            assert!(receipt.total_cost <= 7.0 + 1e-9);
            assert!(matches!(receipt.model_color, Color::Estimated { .. }));
            match receipt.optimality_status {
                OptimalityCertificateStatus::Certified {
                    mutual_info_nats,
                    opt_upper_bound_nats,
                    certificate,
                } => {
                    eprintln!(
                        "SENSORFORGE_SUBMODULAR_E2E sensors=16 selected={:?} cost={:.2} mi_nats={:.4} opt_ub_nats={:.4} opt_ratio={:.4} lazy_evals={}",
                        receipt.selected,
                        receipt.total_cost,
                        mutual_info_nats,
                        opt_upper_bound_nats,
                        certificate.certified_optimality_ratio,
                        certificate.lazy_evaluations,
                    );
                    assert!(mutual_info_nats > 0.0);
                    assert!(mutual_info_nats <= opt_upper_bound_nats + 1e-10);
                    assert!(certificate.certified_optimality_ratio >= 0.31);
                }
                other => panic!("expected Certified status, got {other:?}"),
            }
        });
    }
}
