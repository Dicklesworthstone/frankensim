//! Certified tail-risk, 1-Wasserstein DRO worst-case CVaR, and fail-closed
//! Peaks-Over-Threshold GPD extreme-value reporting over completed fixed-count
//! `cooling-network-uq` Monte Carlo observations.
//!
//! Pure post-completion reduction over the identical observed physical QoI
//! values (`execution.observations()`): never alters random draws, stopping,
//! checkpoints, or raw distribution fields.
use super::*;
use fs_evidence::Color;
use fs_uq::tail_risk::{
    GpdTailDisposition, TailRiskError, gpd_tail_certificate, wasserstein_dro_cvar,
    weighted_cvar_with_adjoints,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct DroSettings {
    pub(super) radius: f64,
    pub(super) lipschitz: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Settings {
    pub(super) alpha: f64,
    pub(super) dro: Option<DroSettings>,
    pub(super) gpd_tail_confidence: Option<f64>,
}

impl Settings {
    /// Parse `--tail-risk ALPHA[,DRO_RADIUS,DRO_LIPSCHITZ[,GPD_TAIL_CONFIDENCE]]`.
    pub(super) fn parse(value: &OsString) -> Result<Self> {
        let text = value
            .to_str()
            .filter(|s| !s.is_empty() && s.len() <= 256)
            .ok_or_else(|| {
                bad("--tail-risk requires UTF-8 ALPHA[,DRO_RADIUS,DRO_LIPSCHITZ[,GPD_TAIL_CONFIDENCE]]")
            })?;
        let parts: Vec<&str> = text.split(',').collect();
        if !matches!(parts.len(), 1 | 3 | 4) {
            return Err(bad(
                "--tail-risk accepts 1 value (ALPHA), 3 values (ALPHA,DRO_RADIUS,DRO_LIPSCHITZ), or 4 values (ALPHA,DRO_RADIUS,DRO_LIPSCHITZ,GPD_TAIL_CONFIDENCE)",
            ));
        }
        let alpha = parse_open_unit(parts[0], "tail-risk alpha")?;
        let dro = if parts.len() >= 3 {
            let radius = parse_nonnegative(parts[1], "tail-risk DRO radius")?;
            let lipschitz = parse_nonnegative(parts[2], "tail-risk DRO Lipschitz bound")?;
            Some(DroSettings { radius, lipschitz })
        } else {
            None
        };
        let gpd_tail_confidence = if parts.len() == 4 {
            Some(parse_open_unit(parts[3], "tail-risk GPD tail confidence")?)
        } else {
            None
        };
        Ok(Self {
            alpha,
            dro,
            gpd_tail_confidence,
        })
    }

    /// Compute and attach `"tail_risk"` onto a completed fixed-count MC result JSON.
    pub(super) fn attach(
        &self,
        raw_output: String,
        observations: &[f64],
        declared_threshold_k: Option<f64>,
    ) -> Result<String> {
        if observations.is_empty() {
            return Err(model_failure(
                "completed UQ run has no observations for tail-risk evaluation",
            ));
        }
        let cvar =
            weighted_cvar_with_adjoints(observations, None, self.alpha).map_err(tail_risk_error)?;
        let max_weight = cvar.adjoint_weights.iter().copied().fold(0.0_f64, f64::max);
        let weight_sum: f64 = cvar.adjoint_weights.iter().copied().sum();

        let dro_json = if let Some(dro) = self.dro {
            let input_colors = [Color::Estimated {
                estimator: "fs-cli:cooling-network-uq:mc:v1".into(),
                dispersion: f64::INFINITY,
            }];
            let (cert, _) = wasserstein_dro_cvar(
                observations,
                None,
                self.alpha,
                dro.radius,
                dro.lipschitz,
                &input_colors,
            )
            .map_err(tail_risk_error)?;
            let inflation = cert.dro_cvar_upper_bound - cert.empirical_cvar;
            format!(
                "{{\"radius\":{},\"lipschitz_bound_k_per_unit\":{},\"inflation_k\":{},\"dro_cvar_upper_bound_k\":{},\"headline_color\":{}}}",
                number_json(cert.wasserstein_radius)?,
                number_json(cert.lipschitz_bound)?,
                number_json(inflation)?,
                number_json(cert.dro_cvar_upper_bound)?,
                quote(cert.headline_color.name()),
            )
        } else {
            "null".into()
        };

        let gpd_json = if let Some(q_tail) = self.gpd_tail_confidence {
            let dro = self.dro.unwrap_or(DroSettings {
                radius: 0.0,
                lipschitz: 0.0,
            });
            let threshold = declared_threshold_k.unwrap_or(cvar.var);
            let gpd =
                gpd_tail_certificate(observations, threshold, q_tail, dro.radius, dro.lipschitz)
                    .map_err(tail_risk_error)?;
            match gpd.disposition {
                GpdTailDisposition::Fitted {
                    threshold,
                    scale_sigma,
                    shape_xi,
                    exceedances,
                    estimated_quantile,
                    estimated_cvar,
                } => format!(
                    "{{\"disposition\":\"fitted\",\"tail_confidence\":{},\"threshold_k\":{},\"exceedances\":{},\"scale_sigma\":{},\"shape_xi\":{},\"estimated_quantile_k\":{},\"estimated_cvar_k\":{},\"headline_color\":{}}}",
                    number_json(gpd.tail_confidence)?,
                    number_json(threshold)?,
                    exceedances,
                    number_json(scale_sigma)?,
                    number_json(shape_xi)?,
                    number_json(estimated_quantile)?,
                    number_json(estimated_cvar)?,
                    quote(gpd.color.name()),
                ),
                GpdTailDisposition::EmpiricalMaxPlusWasserstein {
                    reason,
                    empirical_max,
                    conservative_upper,
                } => format!(
                    "{{\"disposition\":\"empirical-max-plus-wasserstein\",\"tail_confidence\":{},\"threshold_k\":{},\"reason\":{},\"empirical_max_k\":{},\"conservative_upper_k\":{},\"headline_color\":{}}}",
                    number_json(gpd.tail_confidence)?,
                    number_json(threshold)?,
                    quote(reason),
                    number_json(empirical_max)?,
                    number_json(conservative_upper)?,
                    quote(gpd.color.name()),
                ),
            }
        } else {
            "null".into()
        };

        let block = format!(
            "{{\"method\":\"rockafellar-uryasev-cvar-wasserstein-dro-pot-gpd\",\"authority\":\"estimated-empirical-tail-risk\",\"alpha\":{},\"sample_count\":{},\"empirical_var_k\":{},\"empirical_cvar_k\":{},\"active_tail_count\":{},\"max_subgradient_weight\":{},\"subgradient_weight_sum\":{},\"wasserstein_dro\":{},\"pot_gpd\":{},\"scope\":\"exact finite-sample Rockafellar-Uryasev VaR/CVaR over completed Monte Carlo observations; 1-Wasserstein DRO upper bound holds only over distributions within the declared W1 ball under the caller-supplied Lipschitz bound; POT-GPD extrapolation is always Estimated and fails closed to empirical max plus Wasserstein fallback when exceedances < 20 or shape xi >= 0.5; not physical safety certification\"}}",
            number_json(cvar.alpha)?,
            observations.len(),
            number_json(cvar.var)?,
            number_json(cvar.cvar)?,
            cvar.active_tail_count,
            number_json(max_weight)?,
            number_json(weight_sum)?,
            dro_json,
            gpd_json,
        );
        let prefix = raw_output
            .strip_suffix("}\n")
            .ok_or_else(|| model_failure("unexpected complete UQ result framing"))?;
        Ok(format!("{prefix},\"tail_risk\":{block}}}\n"))
    }
}

pub(super) fn validate_options(options: &Options) -> Result<()> {
    if options.tail_risk.is_some()
        && (options.compliance.is_some()
            || options.design.is_some()
            || options.qmc_replicates.is_some()
            || options.sobol_sensitivity
            || options.shapley_sensitivity
            || options.polynomial.is_some()
            || options.importance.is_some())
    {
        return Err(bad(
            "--tail-risk requires fixed-count Monte Carlo (serial, --workers, --checkpoint/--resume, or --mean-control adjoint); sequential stopping, candidate selection, QMC, sensitivity, PCE and importance modes are incompatible",
        ));
    }
    Ok(())
}

fn parse_open_unit(text: &str, name: &str) -> Result<f64> {
    let v = text
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0 && *v < 1.0)
        .ok_or_else(|| bad(format!("{name} must be finite and strictly inside (0,1)")))?;
    Ok(v)
}

fn parse_nonnegative(text: &str, name: &str) -> Result<f64> {
    let v = text
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .ok_or_else(|| bad(format!("{name} must be finite and >= 0")))?;
    Ok(v)
}

fn tail_risk_error(error: TailRiskError) -> Failure {
    model_failure(format!("tail-risk evaluation refused: {error:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(values: &[&str]) -> Vec<OsString> {
        values.iter().map(OsString::from).collect()
    }

    #[test]
    fn tail_risk_flag_parsing_and_compatibility_refusals() {
        let s1 = Settings::parse(&OsString::from("0.9")).unwrap();
        assert_eq!(s1.alpha, 0.9);
        assert!(s1.dro.is_none());
        assert!(s1.gpd_tail_confidence.is_none());

        let s3 = Settings::parse(&OsString::from("0.9,0.25,4.0")).unwrap();
        assert_eq!(
            s3.dro,
            Some(DroSettings {
                radius: 0.25,
                lipschitz: 4.0
            })
        );
        assert!(s3.gpd_tail_confidence.is_none());

        let s4 = Settings::parse(&OsString::from("0.9,0.25,4.0,0.99")).unwrap();
        assert_eq!(s4.gpd_tail_confidence, Some(0.99));

        for bad_spec in [
            "",
            "0.0",
            "1.0",
            "NaN",
            "0.9,0.2",
            "0.9,-0.1,1.0",
            "0.9,0.1,-1.0",
            "0.9,0.1,1.0,1.0",
            "0.9,0.1,1.0,0.99,0.5",
        ] {
            assert!(
                Settings::parse(&OsString::from(bad_spec)).is_err(),
                "accepted {bad_spec}"
            );
        }

        // Compatible with fixed-count MC, workers, checkpoint/resume, and mean-control.
        assert!(Options::parse(&args(&["--tail-risk", "0.9", "--workers", "4"])).is_ok());
        assert!(
            Options::parse(&args(&["--tail-risk", "0.9", "--mean-control", "adjoint"])).is_ok()
        );
        assert!(Options::parse(&args(&["--tail-risk", "0.9", "--checkpoint", "a.bin"])).is_ok());

        // Incompatible with adaptive stopping / non-MC modes.
        for bad_combo in [
            vec!["--tail-risk", "0.9", "--qmc-replicates", "4"],
            vec!["--tail-risk", "0.9", "--sensitivity", "sobol"],
            vec!["--tail-risk", "0.9", "--pce", "2,8"],
            vec!["--tail-risk", "0.9", "--importance", "0.2,0.5"],
            vec![
                "--tail-risk",
                "0.9",
                "--compliance-probability",
                "0.95",
                "--confidence-alpha",
                "0.05",
                "--min-decision-samples",
                "10",
            ],
        ] {
            assert!(
                Options::parse(&args(&bad_combo)).is_err(),
                "accepted {bad_combo:?}"
            );
        }
    }

    #[test]
    fn tail_risk_attachment_emits_exact_cvar_dro_and_gpd_with_fail_closed_fallback() {
        let base_json =
            "{\"schema\":\"frankensim.cooling-network-uq.result.v1\",\"mean_k\":320.0}\n"
                .to_string();
        let small_obs = [
            310.0, 312.0, 315.0, 318.0, 320.0, 322.0, 325.0, 330.0, 335.0, 340.0,
        ];
        let settings = Settings::parse(&OsString::from("0.8,0.5,2.0,0.99")).unwrap();
        let attached = settings
            .attach(base_json.clone(), &small_obs, Some(325.0))
            .unwrap();
        let parsed = J::parse(&attached).unwrap();
        assert_eq!(parsed.f64_field("mean_k"), Some(320.0));
        let tr = parsed.get("tail_risk").unwrap();
        // Top 20% of 10 uniform samples: {335, 340} -> VaR_0.8 = 330, CVaR_0.8 = 337.5
        assert!((tr.f64_field("empirical_cvar_k").unwrap() - 337.5).abs() < 1e-12);
        assert!((tr.f64_field("subgradient_weight_sum").unwrap() - 1.0).abs() < 1e-12);
        // DRO inflation = (0.5 * 2.0) / (1 - 0.8) = 5.0 -> 342.5
        let dro = tr.get("wasserstein_dro").unwrap();
        assert!((dro.f64_field("inflation_k").unwrap() - 5.0).abs() < 1e-12);
        assert!((dro.f64_field("dro_cvar_upper_bound_k").unwrap() - 342.5).abs() < 1e-12);
        assert_eq!(dro.str_field("headline_color"), Some("estimated"));
        // Only 3 exceedances above 325 (< 20): GPD must fail closed!
        let gpd = tr.get("pot_gpd").unwrap();
        assert_eq!(
            gpd.str_field("disposition"),
            Some("empirical-max-plus-wasserstein")
        );
        assert_eq!(gpd.f64_field("empirical_max_k"), Some(340.0));

        // Large exponential-like tail (N = 200) exceeds MIN_GPD_EXCEEDANCES = 20 and fits cleanly.
        let large_obs: Vec<f64> = (1..=200)
            .map(|k| {
                let u = (k as f64 - 0.5) / 200.0;
                300.0 - 10.0 * fs_math::det::ln(1.0 - u)
            })
            .collect();
        let fit_settings = Settings::parse(&OsString::from("0.8,0.1,1.0,0.99")).unwrap();
        let fitted = fit_settings.attach(base_json, &large_obs, None).unwrap();
        let parsed_fit = J::parse(&fitted).unwrap();
        let gpd_fit = parsed_fit.get("tail_risk").unwrap().get("pot_gpd").unwrap();
        assert_eq!(gpd_fit.str_field("disposition"), Some("fitted"));
        assert!(gpd_fit.f64_field("exceedances").unwrap() >= 20.0);
        assert!(
            gpd_fit.f64_field("estimated_cvar_k").unwrap()
                >= gpd_fit.f64_field("estimated_quantile_k").unwrap()
        );
    }
}
