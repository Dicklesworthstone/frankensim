use super::*;
use child::{EvaluationError, evaluate_sample, evaluate_sample_for};
use compliance::Policy;
use model::{Config, DesignControl, DesignGrid, Qoi};
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[path = "checkpoint.rs"]
mod checkpoint;
#[path = "compliance.rs"]
mod compliance;
mod design;
mod importance;
mod mean_control;
mod parallel;
mod polynomial;
mod qmc;
mod sensitivity;
mod shapley;
mod tail_risk;

#[derive(Debug, Default)]
pub(super) struct Options {
    checkpoint: Option<PathBuf>,
    resume: Option<PathBuf>,
    max_new_samples: Option<usize>,
    compliance: Option<Policy>,
    design: Option<DesignGrid>,
    qmc_replicates: Option<usize>,
    workers: Option<usize>,
    sobol_sensitivity: bool,
    shapley_sensitivity: bool,
    adjoint_mean_control: bool,
    polynomial: Option<polynomial::Settings>,
    importance: Option<importance::Settings>,
    tail_risk: Option<tail_risk::Settings>,
}

impl Options {
    pub(super) fn parse(args: &[OsString]) -> Result<Self> {
        let mut options = Self::default();
        let mut probability = None;
        let mut alpha = None;
        let mut minimum = None;
        let mut index = 0;
        while index < args.len() {
            let flag = &args[index];
            let value = args
                .get(index + 1)
                .ok_or_else(|| bad("each UQ execution option requires a value"))?;
            if flag == "--workers" && options.workers.is_none() {
                let workers = count_option(value, "--workers")?;
                if !(1..=64).contains(&workers) {
                    return Err(bad("--workers must be in 1..=64"));
                }
                options.workers = Some(workers);
            } else if flag == "--importance" && options.importance.is_none() {
                options.importance = Some(importance::Settings::parse(value)?);
            } else if flag == "--importance-pilot" && options.importance.is_none() {
                options.importance = Some(importance::Settings::parse_pilot(value)?);
            } else if flag == "--tail-risk" && options.tail_risk.is_none() {
                options.tail_risk = Some(tail_risk::Settings::parse(value)?);
            } else if flag == "--pce" && options.polynomial.is_none() {
                options.polynomial = Some(polynomial::Settings::parse(value)?);
            } else if flag == "--pce-mean" && options.polynomial.is_none() {
                options.polynomial = Some(polynomial::Settings::parse_mean(value)?);
            } else if flag == "--mean-control" && !options.adjoint_mean_control {
                if value != "adjoint" {
                    return Err(bad("--mean-control supports only adjoint"));
                }
                options.adjoint_mean_control = true;
            } else if flag == "--qmc-replicates" && options.qmc_replicates.is_none() {
                let count = count_option(value, "--qmc-replicates")?;
                if !(2..=256).contains(&count) {
                    return Err(bad("--qmc-replicates must be in 2..=256"));
                }
                options.qmc_replicates = Some(count);
            } else if flag == "--sensitivity"
                && !options.sobol_sensitivity
                && !options.shapley_sensitivity
            {
                if value == "sobol" {
                    options.sobol_sensitivity = true;
                } else if value == "shapley" {
                    options.shapley_sensitivity = true;
                } else {
                    return Err(bad("--sensitivity supports sobol or shapley"));
                }
            } else if flag == "--checkpoint" && options.checkpoint.is_none() {
                options.checkpoint = Some(PathBuf::from(value.as_os_str()));
            } else if flag == "--resume" && options.resume.is_none() {
                options.resume = Some(PathBuf::from(value.as_os_str()));
            } else if flag == "--max-new-samples" && options.max_new_samples.is_none() {
                options.max_new_samples = Some(count_option(value, "--max-new-samples")?);
            } else if flag == "--compliance-probability" && probability.is_none() {
                probability = Some(float_option(value, "--compliance-probability")?);
            } else if flag == "--confidence-alpha" && alpha.is_none() {
                alpha = Some(float_option(value, "--confidence-alpha")?);
            } else if flag == "--min-decision-samples" && minimum.is_none() {
                minimum = Some(count_option(value, "--min-decision-samples")?);
            } else if (flag == "--fan-speed-candidates" || flag == "--power-candidates")
                && options.design.is_none()
            {
                let control = if flag == "--fan-speed-candidates" {
                    DesignControl::FanSpeed
                } else {
                    DesignControl::WorkloadPower
                };
                options.design = Some(DesignGrid::parse(
                    control,
                    value
                        .to_str()
                        .ok_or_else(|| bad("design candidate list must be UTF-8"))?,
                )?);
            } else {
                return Err(bad(format!(
                    "unknown or duplicate UQ option {}",
                    flag.to_string_lossy()
                )));
            }
            index += 2;
        }
        options.compliance = match (probability, alpha, minimum) {
            (None, None, None) => None,
            (Some(probability), Some(alpha), Some(minimum)) => {
                Some(Policy::new(probability, alpha, minimum)?)
            }
            _ => {
                return Err(bad(
                    "sequential compliance requires --compliance-probability, --confidence-alpha and --min-decision-samples together",
                ));
            }
        };
        if options.design.is_some() && options.compliance.is_none() {
            return Err(bad(
                "candidate selection requires --compliance-probability, --confidence-alpha and --min-decision-samples",
            ));
        }
        if options.max_new_samples.is_some() && options.checkpoint.is_none() {
            return Err(bad(
                "--max-new-samples requires --checkpoint so the unfinished prefix is retained",
            ));
        }
        if options.qmc_replicates.is_some()
            && (options.compliance.is_some() || options.design.is_some())
        {
            return Err(bad(
                "QMC requires a fixed sample layout without sequential compliance or candidate-selection flags",
            ));
        }
        if (options.sobol_sensitivity || options.shapley_sensitivity)
            && (options.qmc_replicates.is_some()
                || options.compliance.is_some()
                || options.design.is_some()
                || options.polynomial.is_some())
        {
            return Err(bad(
                "sensitivity requires a fixed design without QMC, polynomial, sequential compliance or candidate-selection flags",
            ));
        }
        if options.adjoint_mean_control
            && (options.compliance.is_some()
                || options.design.is_some()
                || options.qmc_replicates.is_some()
                || options.sobol_sensitivity
                || options.shapley_sensitivity)
        {
            return Err(bad(
                "adjoint mean control requires a fixed-count Monte Carlo plan; no sequential decisions, QMC, sensitivity or candidate selection",
            ));
        }
        polynomial::validate_options(&options)?;
        importance::validate_options(&options)?;
        parallel::validate_options(&options)?;
        tail_risk::validate_options(&options)?;
        Ok(options)
    }

    fn checkpoint_binding(&self, config: &Config) -> Result<String> {
        let parameters = config.render_parameters()?;
        // A raw run cannot silently acquire or lose its frozen-control mode.
        // Keep every original non-control checkpoint binding byte unchanged.
        if self.adjoint_mean_control {
            return Ok(format!("frozen-adjoint-mean-v1\n{parameters}"));
        }
        // The library plan binds the observable, while the file adapter binds
        // the complete base schedule. Preserve the fixed-count binding here.
        Ok(self.compliance.map_or_else(
            || parameters.clone(),
            |policy| policy.checkpoint_binding(&parameters),
        ))
    }
}

fn count_option(value: &OsString, flag: &str) -> Result<usize> {
    let value = value
        .to_str()
        .and_then(|text| {
            (!text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()))
                .then(|| text.parse::<usize>().ok())
                .flatten()
        })
        .ok_or_else(|| bad(format!("{flag} must be a nonnegative decimal integer")))?;
    if value > MAX_PRODUCT_SAMPLES {
        return Err(bad(format!("{flag} exceeds {MAX_PRODUCT_SAMPLES}")));
    }
    Ok(value)
}

fn float_option(value: &OsString, flag: &str) -> Result<f64> {
    value
        .to_str()
        .and_then(|text| text.parse::<f64>().ok())
        .filter(|value| value.is_finite())
        .ok_or_else(|| bad(format!("{flag} must be a finite number")))
}

pub(super) struct ExecutionOutput {
    pub(super) stdout: String,
    pub(super) exit_code: u8,
}

// Preserve the original two-argument caller and its no-partial-output behavior.
pub(super) fn execute(worker: &Path, base_text: &str, uq_text: &str) -> Result<String> {
    execute_with_options(worker, base_text, uq_text, &Options::default())
        .map(|output| output.stdout)
}

pub(super) fn execute_with_options(
    worker: &Path,
    base_text: &str,
    uq_text: &str,
    options: &Options,
) -> Result<ExecutionOutput> {
    let base = J::parse(base_text).map_err(|error| bad(format!("invalid base JSON: {error}")))?;
    let config = Config::parse(uq_text, &base)?;
    if let Some(workers) = options.workers {
        return parallel::execute(worker, base_text, &base, &config, options, workers);
    }
    if let Some(settings) = &options.importance {
        return importance::execute(worker, base_text, &base, &config, options, settings);
    }
    if let Some(settings) = options.polynomial {
        return polynomial::execute(worker, &base, &config, settings);
    }
    if options.sobol_sensitivity {
        return sensitivity::execute(worker, base_text, &base, &config, options);
    }
    if options.shapley_sensitivity {
        return shapley::execute(worker, base_text, &base, &config, options);
    }
    if let Some(replicates) = options.qmc_replicates {
        return qmc::execute(worker, base_text, &base, &config, options, replicates);
    }
    if let Some(grid) = &options.design {
        return design::execute(worker, base_text, &base, &config, options, grid);
    }
    let plan = config.plan();
    if let Some(policy) = options.compliance {
        policy.validate_plan(&plan)?;
    }
    let mut execution = UqExecution::new(&plan).map_err(bad)?;
    if options.adjoint_mean_control {
        mean_control::validate(&base, &config)?;
    }
    let mut mean_control = None;
    let identity = if options.checkpoint.is_some() || options.resume.is_some() {
        Some(checkpoint::model_identity(
            worker,
            base_text,
            &options.checkpoint_binding(&config)?,
        )?)
    } else {
        None
    };
    if let Some(path) = &options.resume {
        if options.adjoint_mean_control {
            let (restored, frozen) = checkpoint::restore_controlled(
                path,
                &plan,
                identity.expect("resume requested identity"),
            )?;
            execution = restored;
            mean_control = Some(frozen);
        } else {
            execution =
                checkpoint::restore(path, &plan, identity.expect("resume requested identity"))?;
        }
    }
    // Restore/admit BEFORE reserving output. Existing paths, including the
    // resume source itself, are never overwritten by this invocation.
    let output = options
        .checkpoint
        .as_deref()
        .map(checkpoint::Output::reserve)
        .transpose()?;
    // The initial nominal forward/adjoint shares this invocation's ORIGINAL
    // evaluation-time allowance. A restored control never launches that solve.
    let control_deadline = options
        .adjoint_mean_control
        .then(|| Instant::now() + Duration::from_secs_f64(config.wall_seconds));
    if let Some(deadline) = control_deadline {
        if mean_control.is_none() {
            mean_control = Some(mean_control::prepare(
                worker, &base, &config, &execution, deadline,
            )?);
        }
    }
    // Retain the paid nominal even at ordinal zero, before any random sample.
    // A persistence failure exits here, never after starting more physics.
    if let Some(output) = &output {
        output.save_mc(
            &execution,
            identity.expect("output requested identity"),
            mean_control.as_ref(),
        )?;
    }
    let initial_count = execution.observations().len();
    let allowance = options
        .max_new_samples
        .unwrap_or(config.samples)
        .min(config.samples - initial_count);
    let mut assessment = options
        .compliance
        .map(|policy| policy.assess(&execution))
        .transpose()?;
    // This is a fresh evaluation-time allowance per invocation. It does not
    // reset the immutable lifetime sample budget retained in the checkpoint.
    let deadline = control_deadline
        .unwrap_or_else(|| Instant::now() + Duration::from_secs_f64(config.wall_seconds));
    for _ in 0..allowance {
        // A checkpoint already at its stopping ordinal must not launch another
        // child or alter the accepted prefix when resumed.
        if assessment.as_ref().is_some_and(|value| value.reached()) {
            break;
        }
        let report = execution.advance_interruptible(
            1,
            || Instant::now() >= deadline,
            |values| {
                let request = config.sample_request(&base, values)?;
                // One observation is one COMPLETED model evaluation. A transient
                // may contain many accepted steps, but contributes only its peak.
                let evaluated = match config.qoi {
                    Qoi::Steady => evaluate_sample(worker, &request, deadline),
                    qoi => evaluate_sample_for(worker, &request, deadline, qoi),
                };
                match evaluated {
                    Ok(value) => Ok(Some(value)),
                    Err(EvaluationError::Budget) => Ok(None),
                    Err(EvaluationError::Child(message)) => Err(model_failure(message)),
                }
            },
        );
        if report.status == UqStatus::Refused {
            let refusal = Failure {
                code: "cooling-network-uq-refused",
                message: report
                    .rejection_reason
                    .clone()
                    .unwrap_or_else(|| "model evaluation refused".into()),
            };
            if let Some(output) = &output {
                output
                    .invalidate(&refusal.to_string())
                    .map_err(|mut error| {
                        error
                            .message
                            .push_str(&format!("; original failure: {refusal}"));
                        error
                    })?;
            }
            return Err(refusal);
        }
        if let Some(output) = &output {
            output.save_mc(
                &execution,
                identity.expect("output requested identity"),
                mean_control.as_ref(),
            )?;
        }
        assessment = options
            .compliance
            .map(|policy| policy.assess(&execution))
            .transpose()?;
        if matches!(report.status, UqStatus::Complete | UqStatus::Cancelled) {
            break;
        }
    }
    let report = execution.report();
    if let (Some(policy), Some(assessment)) = (options.compliance, assessment) {
        let termination = if assessment.reached() {
            "probability-target"
        } else if report.status == UqStatus::Complete {
            "sample-budget"
        } else if report.status == UqStatus::Cancelled {
            "wall-time-budget"
        } else {
            "sample-chunk"
        };
        let stdout = policy.render(
            &config,
            objective_kind(&base)?,
            &execution,
            &assessment,
            termination,
            options.checkpoint.as_deref(),
        )?;
        // A below-target decision is a successful statistical computation,
        // NOT an engineering approval. An unresolved target never exits zero,
        // even after every planned sample was evaluated.
        let exit_code = if assessment.reached() {
            exit::SUCCESS
        } else {
            exit::BUDGET
        };
        return Ok(ExecutionOutput { stdout, exit_code });
    }
    if report.status == UqStatus::Complete {
        let mut stdout = render_result(&config, &base, &report)?;
        if let Some(control) = &mean_control {
            stdout = control.attach(stdout, &execution, deadline)?;
        }
        if let Some(settings) = &options.tail_risk {
            stdout = settings.attach(stdout, execution.observations(), config.threshold_k)?;
        }
        return Ok(ExecutionOutput {
            stdout,
            exit_code: exit::SUCCESS,
        });
    }
    if mean_control.is_some() && options.checkpoint.is_none() {
        return Err(budget(format!(
            "adjoint mean control exhausted its shared wall allowance after {} samples and one retained nominal forward/adjoint; no partial estimate published; use --checkpoint to retain the frozen control and completed samples",
            report.samples_evaluated
        )));
    }
    let Some(path) = &options.checkpoint else {
        return Err(budget(format!(
            "UQ wall-time budget exhausted after {} model evaluations; no partial distribution published; use --checkpoint to retain completed samples",
            report.samples_evaluated
        )));
    };
    let termination = if report.status == UqStatus::Cancelled {
        "wall-time-budget"
    } else {
        "sample-chunk"
    };
    let observable = match config.qoi {
        Qoi::Steady => String::new(),
        qoi => format!(",\"qoi\":{}", qoi.render(objective_kind(&base)?)),
    };
    let control_work = if mean_control.is_some() {
        let nominal_this_run = usize::from(options.resume.is_none());
        format!(
            ",\"mean_control_state\":\"frozen-adjoint-retained\",\"control_restored\":{},\"nominal_forward_adjoint_evaluations\":1,\"nominal_forward_adjoint_evaluations_this_run\":{},\"total_model_evaluations\":{},\"total_model_evaluations_this_run\":{}",
            options.resume.is_some(),
            nominal_this_run,
            report.samples_evaluated + 1,
            report.samples_evaluated - initial_count + nominal_this_run
        )
    } else {
        String::new()
    };
    let stdout = format!(
        "{{\"schema\":\"frankensim.cooling-network-uq.progress.v1\",\"status\":\"budget-truncated\",\"termination\":{},\"samples_planned\":{},\"samples_evaluated\":{},\"samples_evaluated_this_run\":{},\"next_sample_ordinal\":{},\"checkpoint\":{}{}{},\"no_claim\":\"retained prefix only; no completed distribution or compliance decision; resume with the same base request, UQ plan and executable on the same deterministic runtime profile\"}}\n",
        quote(termination),
        config.samples,
        report.samples_evaluated,
        report.samples_evaluated - initial_count,
        report.samples_evaluated,
        quote(&path.to_string_lossy()),
        observable,
        control_work,
    );
    Ok(ExecutionOutput {
        stdout,
        exit_code: exit::BUDGET,
    })
}

fn objective_kind(base: &J) -> Result<&'static str> {
    let objective = field(base, "objective")?;
    Ok(if objective.get("mean_wall_region").is_some() {
        "mean_wall_region"
    } else if objective.get("max_wall_region").is_some() {
        "max_wall_region"
    } else if objective.get("max_solid_temperature").is_some() {
        "max_solid_temperature"
    } else {
        "max_vertices"
    })
}

fn render_result(config: &Config, base: &J, result: &fs_uq::UqResult) -> Result<String> {
    let percentiles = match result.percentiles {
        Some(values) => format!(
            "[{},{},{}]",
            number_json(values[0])?,
            number_json(values[1])?,
            number_json(values[2])?
        ),
        None => "null".into(),
    };
    let bounds = if result.mean.is_some() {
        format!(
            "[{},{}]",
            number_json(result.interval_bounds[0])?,
            number_json(result.interval_bounds[1])?
        )
    } else {
        "null".into()
    };
    Ok(format!(
        "{{\"schema\":{},\"authority\":\"estimated-empirical-monte-carlo\",\"status\":{},\"qoi\":{},\"seed\":{},\"samples_planned\":{},\"samples_evaluated\":{},\"mean_k\":{},\"std_dev_k\":{},\"percentiles_p05_p50_p95_k\":{},\"empirical_bounds_k\":{},\"temperature_limit_k\":{},\"empirical_probability_of_compliance\":{},\"sampling_standard_error_k\":{},\"correlation\":{},\"parameters\":[{}],\"no_claim\":{}}}\n",
        quote(RESULT_SCHEMA),
        quote(result.status.label()),
        config.qoi.render(objective_kind(base)?),
        quote(&config.seed.to_string()),
        config.samples,
        result.samples_evaluated,
        optional_number(result.mean)?,
        optional_number(result.std_dev)?,
        percentiles,
        bounds,
        optional_number(config.threshold_k)?,
        optional_number(result.probability_of_compliance)?,
        number_json(result.sampling_error)?,
        quote(config.correlation_label),
        config.render_parameters()?,
        quote(config.qoi.no_claim()),
    ))
}

#[cfg(test)]
mod options_tests {
    use super::*;

    fn args(values: &[&str]) -> Vec<OsString> {
        values.iter().map(OsString::from).collect()
    }

    #[test]
    fn options_require_recoverable_chunks_and_reject_ambiguous_flags() {
        assert!(
            Options::parse(&args(&["--checkpoint", "a.bin", "--max-new-samples", "0"])).is_ok()
        );
        assert!(
            Options::parse(&args(&[
                "--resume",
                "a.bin",
                "--checkpoint",
                "b.bin",
                "--max-new-samples",
                "3"
            ]))
            .is_ok()
        );
        for values in [
            vec!["--max-new-samples", "3"],
            vec!["--checkpoint"],
            vec!["--unknown", "a.bin"],
            vec!["--checkpoint", "a.bin", "--checkpoint", "b.bin"],
            vec!["--checkpoint", "a.bin", "--max-new-samples", "-1"],
            vec!["--checkpoint", "a.bin", "--max-new-samples", "10001"],
        ] {
            assert!(
                Options::parse(&args(&values)).is_err(),
                "accepted {values:?}"
            );
        }
    }

    #[test]
    fn sequential_options_are_an_explicit_all_or_nothing_policy() {
        let complete = [
            "--compliance-probability",
            "0.95",
            "--confidence-alpha",
            "0.05",
            "--min-decision-samples",
            "32",
        ];
        let options = Options::parse(&args(&complete)).unwrap();
        assert_eq!(
            options.compliance,
            Some(Policy::new(0.95, 0.05, 32).unwrap())
        );
        for values in [
            vec!["--compliance-probability", "0.95"],
            vec!["--confidence-alpha", "0.05", "--min-decision-samples", "32"],
            vec![
                "--compliance-probability",
                "NaN",
                "--confidence-alpha",
                "0.05",
                "--min-decision-samples",
                "32",
            ],
            vec![
                "--compliance-probability",
                "0.95",
                "--confidence-alpha",
                "1",
                "--min-decision-samples",
                "32",
            ],
            vec![
                "--compliance-probability",
                "0.95",
                "--confidence-alpha",
                "0.05",
                "--min-decision-samples",
                "1",
            ],
        ] {
            assert!(
                Options::parse(&args(&values)).is_err(),
                "accepted {values:?}"
            );
        }
        let mut duplicate = args(&complete);
        duplicate.extend(args(&["--confidence-alpha", "0.01"]));
        assert!(Options::parse(&duplicate).is_err());
    }

    #[test]
    fn mean_control_requires_explicit_fixed_count_semantics() {
        assert!(
            Options::parse(&args(&["--mean-control", "adjoint"]))
                .unwrap()
                .adjoint_mean_control
        );
        for extra in [
            vec!["--mean-control", "adjoint"],
            vec!["--qmc-replicates", "2"],
            vec!["--sensitivity", "sobol"],
            vec![
                "--compliance-probability",
                "0.9",
                "--confidence-alpha",
                "0.05",
                "--min-decision-samples",
                "8",
            ],
        ] {
            let mut values = args(&["--mean-control", "adjoint"]);
            values.extend(args(&extra));
            assert!(
                Options::parse(&values).is_err(),
                "accepted conflicting control options"
            );
        }
        for extra in [
            vec!["--checkpoint", "prefix.bin", "--max-new-samples", "0"],
            vec!["--resume", "prefix.bin"],
            vec![
                "--resume",
                "prefix.bin",
                "--checkpoint",
                "next.bin",
                "--max-new-samples",
                "3",
            ],
        ] {
            let mut values = args(&["--mean-control", "adjoint"]);
            values.extend(args(&extra));
            assert!(Options::parse(&values).unwrap().adjoint_mean_control);
        }
        assert!(
            Options::parse(&args(&[
                "--mean-control",
                "adjoint",
                "--max-new-samples",
                "3"
            ]))
            .is_err()
        );
        assert!(Options::parse(&args(&["--mean-control", "fit-after-sampling"])).is_err());
        assert!(Options::parse(&args(&["--mean-control"])).is_err());
    }

    #[test]
    fn candidate_controls_are_exclusive_and_require_family_confidence() {
        assert!(Options::parse(&args(&["--fan-speed-candidates", "0.5,1,1.5"])).is_err());
        let mut complete = args(&[
            "--power-candidates",
            "0,1,2",
            "--compliance-probability",
            "0.5",
            "--confidence-alpha",
            "0.05",
            "--min-decision-samples",
            "32",
        ]);
        assert!(Options::parse(&complete).unwrap().design.is_some());
        complete.extend(args(&["--fan-speed-candidates", "0.5,1"]));
        assert!(Options::parse(&complete).is_err());
    }
}
