//! Native project uncertainty: every observation is a completed ordinary
//! geometry-import/solve/QoI pipeline. The statistical executor owns sampling
//! and recovery; this adapter binds its observations to retained child runs.

use std::fmt::{self, Write as _};
use std::io::Read as _;
use std::path::Path;
use std::time::Instant;

use fs_blake3::{ContentHash, hash_bytes};
use fs_exec::CancelGate;
use fs_ledger::{EdgeRole, FiveExplicits, Ledger, LedgerError, OpOutcome};
use fs_package::{Claim, EvidencePackage, Provenance};
use fs_uq::{
    CorrelationModel, ParameterUncertainty, PropagationMethod, UqExecution, UqPlan, UqStatus,
};

use super::{
    STUDY_OP_END_T, STUDY_OP_START_T, STUDY_RUN_RECEIPT_SCHEMA, record_study_wall_s,
    resolve_study_wall_s, retained_study_receipts,
};
use crate::json_read::JsonValue as J;
use crate::{CommandOutput, Diagnostic, OutputMode, exit, push_json_string, refusal};

#[path = "study_uncertainty/compliance.rs"]
mod compliance;
#[path = "study_uncertainty/execution.rs"]
mod execution;
#[path = "study_uncertainty/found.rs"]
mod found;
#[path = "study_uncertainty/legacy.rs"]
mod legacy;
#[path = "study_uncertainty/lhs.rs"]
mod lhs;
#[path = "study_uncertainty/model.rs"]
mod model;
#[path = "study_uncertainty/qmc.rs"]
mod qmc;
#[path = "study_uncertainty/sensitivity.rs"]
mod sensitivity;
#[path = "study_uncertainty/system.rs"]
pub(super) mod system;
use execution::Execution;
use found::Found;
use model::{Model, Sample};
pub(crate) use model::{PreparedStudy, StudyPins, read_input_snapshot};
#[path = "study_uncertainty/design.rs"]
mod design;
#[path = "study_uncertainty/mean_control.rs"]
mod mean_control;

const DRIVER: &str = "native-cooling-uncertainty-v1";
const RECEIPT_KIND: &str = "study-run-receipt";
const REPORT_SCHEMA: &str = "frankensim.cli.native-uncertainty-result.v1";
const MAX_ARTIFACT_BYTES: u64 = 16 * 1024 * 1024;
const FIXED_SCOPE: &str = "Fixed-count means, spread, quantiles and pass fractions are descriptive estimates, not confidence intervals or optional-stopping decisions. Child engineering uncertainty budgets and verdicts remain unchanged. No continuum, physical-model, experimental-validation or safety-signoff claim; source/card tolerances are not probability distributions. Interrupted or refused samples are never replaced, clipped or skipped.";

fn input_law(model: &Model) -> &'static str {
    if model.bound.study().latent_correlation().is_some() {
        "uniform input laws joined by the declared Gaussian copula (latent-normal correlation, not physical Pearson correlation)"
    } else {
        "independent uniform input laws"
    }
}

fn fixed_scope(model: &Model) -> String {
    let inputs = if model.bound.study().latent_correlation().is_some() {
        "explicit uniform marginals joined by the declared Gaussian copula (latent-normal correlation, not physical Pearson correlation)"
    } else {
        "explicitly independent uniform inputs"
    };
    format!(
        "Empirical propagation through the declared native numerical cooling model with {inputs}. {FIXED_SCOPE}"
    )
}

fn dependence_field(model: &Model) -> String {
    let study = model.bound.study();
    let Some(matrix) = study.latent_correlation() else {
        return String::new();
    };
    let order = study
        .parameters()
        .iter()
        .map(|parameter| quoted(&parameter.name))
        .collect::<Vec<_>>()
        .join(",");
    let rows = matrix
        .iter()
        .map(|row| {
            format!(
                "[{}]",
                row.iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    format!(
        ",\"dependence\":{{\"model\":\"gaussian-copula\",\"matrix_coordinates\":\"latent-standard-normal\",\"parameter_order\":[{order}],\"latent_correlation\":[{rows}],\"physical_marginals\":\"declared-uniform\"}}"
    )
}

type Result<T> = std::result::Result<T, Failure>;
#[derive(Debug)]
struct Failure {
    code: &'static str,
    message: String,
    exit: u8,
}
impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}
impl From<LedgerError> for Failure {
    fn from(error: LedgerError) -> Self {
        fail("cli-uncertainty-ledger", error.to_string())
    }
}
fn fail(code: &'static str, message: impl Into<String>) -> Failure {
    Failure {
        code,
        message: message.into(),
        exit: exit::REFUSED,
    }
}
fn quoted(value: &str) -> String {
    let mut text = String::new();
    push_json_string(&mut text, value);
    text
}
fn optional(value: Option<f64>) -> String {
    value.map_or_else(|| "null".into(), |v| v.to_string())
}
fn output_error(command: &'static str, mode: OutputMode, e: Failure) -> CommandOutput {
    refusal(
        mode,
        e.exit,
        &Diagnostic::new(
            command,
            e.code,
            e.message,
            "check the named study input or retained run. Each sample must complete an ordinary solve",
        ),
        None,
    )
}
fn artifact(ledger: &Ledger, hash: ContentHash, kind: &str, cap: u64) -> Result<Vec<u8>> {
    let info = ledger
        .artifact_info(&hash)?
        .ok_or_else(|| fail("cli-uncertainty-artifact", "missing retained artifact"))?;
    if info.kind != kind {
        return Err(fail(
            "cli-uncertainty-artifact",
            format!("expected {kind}, found {}", info.kind),
        ));
    }
    let bytes = ledger
        .get_artifact_bounded(&hash, cap)?
        .ok_or_else(|| fail("cli-uncertainty-artifact", "missing retained bytes"))?;
    if hash_bytes(&bytes) != hash {
        return Err(fail(
            "cli-uncertainty-artifact",
            "retained content hash differs",
        ));
    }
    Ok(bytes)
}
fn parse(bytes: &[u8]) -> Result<J> {
    let text =
        std::str::from_utf8(bytes).map_err(|e| fail("cli-uncertainty-receipt", e.to_string()))?;
    J::parse(text).map_err(|e| fail("cli-uncertainty-receipt", e.to_string()))
}
fn integer(value: &J, key: &str) -> Result<usize> {
    value
        .get(key)
        .and_then(J::number_raw)
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| fail("cli-uncertainty-receipt", format!("invalid {key}")))
}
fn hash_field(value: &J, key: &str) -> Result<ContentHash> {
    value
        .str_field(key)
        .and_then(ContentHash::from_hex)
        .ok_or_else(|| fail("cli-uncertainty-receipt", format!("missing {key} hash")))
}
fn linked(ledger: &Ledger, value: &J, key: &str, kind: &str) -> Result<Vec<u8>> {
    artifact(ledger, hash_field(value, key)?, kind, MAX_ARTIFACT_BYTES)
}
fn budget(text: Option<&str>) -> Result<Option<usize>> {
    text.map(|text| {
        text.parse::<usize>()
            .ok()
            .filter(|n| *n <= fs_project::uncertainty::MAX_SAMPLES)
            .ok_or_else(|| {
                fail(
                    "cli-uncertainty-budget",
                    "--budget must be an additional sample count in 0..=256",
                )
            })
    })
    .transpose()
}
fn plan(model: &Model) -> UqPlan {
    let study = model.bound.study();
    let method = if study.qmc().is_some() {
        PropagationMethod::QuasiMonteCarlo
    } else {
        PropagationMethod::MonteCarlo
    };
    let mut plan = UqPlan::new(study.qoi(), method, study.samples())
        // This is the marginal plan. An explicit copula is supplied separately
        // to its statistical owner, never disguised as uniform Pearson data.
        // LHS dispatch likewise transfers these marginals into its own LhsPlan.
        .with_correlation(CorrelationModel::Independent)
        .with_compliance_threshold(model.bound.threshold_k());
    plan.seed = study.seed();
    for p in study.parameters() {
        plan = plan.with_parameter(ParameterUncertainty::uniform(
            &p.name,
            p.low,
            p.high,
            p.target.unit(),
        ));
    }
    plan
}
fn rows_json(rows: &[Sample]) -> String {
    let mut text = String::from("[");
    for (ordinal, row) in rows.iter().enumerate() {
        if ordinal > 0 {
            text.push(',');
        }
        let parameters = row
            .parameters
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let _ = write!(
            text,
            "{{\"ordinal\":{ordinal},\"parameters\":[{parameters}],\"run\":{},\"project_hash\":{},\"qoi_receipt\":{},\"value_k\":{}}}",
            quoted(&row.run),
            quoted(&row.project_hash),
            quoted(&row.qoi_receipt.to_hex()),
            row.value_k
        );
    }
    text.push(']');
    text
}
fn read_rows(bytes: &[u8]) -> Result<Vec<Sample>> {
    let value = parse(bytes)?;
    read_rows_value(&value)
}
fn read_rows_value(value: &J) -> Result<Vec<Sample>> {
    let rows = value
        .as_array()
        .filter(|r| r.len() <= fs_project::uncertainty::MAX_SAMPLES)
        .ok_or_else(|| {
            fail(
                "cli-uncertainty-observations",
                "expected a bounded observation array",
            )
        })?;
    rows.iter()
        .enumerate()
        .map(|(ordinal, row)| {
            if integer(row, "ordinal")? != ordinal {
                return Err(fail(
                    "cli-uncertainty-observations",
                    "sample ordinals are not contiguous",
                ));
            }
            let parameters = row
                .get("parameters")
                .and_then(J::as_array)
                .filter(|p| p.len() <= 32)
                .ok_or_else(|| fail("cli-uncertainty-observations", "invalid sample parameters"))?
                .iter()
                .map(|p| {
                    p.as_f64().filter(|v| v.is_finite()).ok_or_else(|| {
                        fail("cli-uncertainty-observations", "nonfinite sample parameter")
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(Sample {
                parameters,
                run: row
                    .str_field("run")
                    .ok_or_else(|| fail("cli-uncertainty-observations", "missing child run"))?
                    .into(),
                project_hash: row
                    .str_field("project_hash")
                    .ok_or_else(|| {
                        fail("cli-uncertainty-observations", "missing child project hash")
                    })?
                    .into(),
                qoi_receipt: hash_field(row, "qoi_receipt")?,
                value_k: row
                    .f64_field("value_k")
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| fail("cli-uncertainty-observations", "nonfinite sample QoI"))?,
            })
        })
        .collect()
}

struct Outcome {
    pointer: String,
    receipt: String,
    status: String,
    authority: &'static str,
}
fn render((out, found): (Outcome, Option<Found>), mode: OutputMode) -> CommandOutput {
    let exit_code = match out.status.as_str() {
        "completed" | "decision-reached" => exit::SUCCESS,
        "refused" => exit::REFUSED,
        "cancelled" => exit::CANCELLED,
        _ => exit::BUDGET,
    };
    let stdout = match mode {
        OutputMode::Json => format!(
            "{{\"command\":\"study\",\"status\":{},\"run_id\":{},\"run\":{},\"receipt\":{}{}}}\n",
            quoted(&out.status),
            quoted(&out.pointer),
            quoted(&out.pointer),
            out.receipt,
            found.as_ref().map_or_else(String::new, Found::json)
        ),
        OutputMode::Text => format!(
            "command=study\nstatus={}\nrun={}\nauthority={}\n{}",
            out.status,
            out.pointer,
            out.authority,
            found.as_ref().map_or_else(String::new, Found::text)
        ),
    };
    CommandOutput {
        exit_code,
        stdout,
        stderr: String::new(),
    }
}
fn op_ir(driver: &str, id: ContentHash, n: usize) -> String {
    format!(
        "{{\"driver\":{driver:?},\"model\":{},\"samples_completed\":{n}}}",
        quoted(&id.to_hex())
    )
}

#[allow(clippy::too_many_arguments)]
fn persist(
    model: &Model,
    ledger: &Ledger,
    execution: &Execution,
    rows: &[Sample],
    calibration: Option<&mean_control::Calibration>,
    status: &str,
    termination: &str,
    used_wall: f64,
    predecessor: Option<ContentHash>,
) -> Result<Outcome> {
    let n = rows.len();
    if n != execution.observations().len()
        || rows
            .iter()
            .zip(execution.observations())
            .any(|(r, v)| r.value_k.to_bits() != v.to_bits())
    {
        return Err(fail(
            "cli-uncertainty-observations",
            "retained child runs disagree with statistical observations",
        ));
    }
    if calibration.is_some() != model.bound.study().mean_control().is_some()
        || (n > 0 && calibration.is_some_and(|c| !c.ready()))
    {
        return Err(fail(
            "cli-uncertainty-mean-control",
            "samples require the declared frozen calibration",
        ));
    }
    let assessment = calibration
        .map(|c| c.assessment(execution))
        .transpose()?
        .flatten();
    let control_field = calibration.map_or_else(String::new, |c| {
        format!(",\"mean_control\":{}", c.report(model, assessment.as_ref()))
    });
    let control_html = assessment
        .as_ref()
        .map_or_else(String::new, mean_control::Assessment::html);
    let control_state = calibration.map(|c| c.snapshot(model));
    let control_budget = model
        .bound
        .study()
        .mean_control()
        .map_or_else(String::new, |policy| {
            format!(
                ",\"calibration_max_solves\":{},\"calibration_attempted\":{}",
                policy.max_solves,
                calibration.map_or(0, |c| c.attempted)
            )
        });
    let id = model.identity();
    let report = execution.monte_carlo().map(UqExecution::report);
    let qmc_report = execution.qmc_report();
    let lhs_report = execution.lhs_report();
    let sensitivity_report = execution.sensitivity_report();
    let compliance = execution.compliance(model)?;
    let mut scope = if sensitivity_report.is_some() {
        sensitivity::SCOPE.to_string()
    } else if compliance.is_some() {
        compliance::scope(model)
    } else if qmc_report.is_some() {
        qmc::scope(model)
    } else if lhs_report.is_some() {
        lhs::scope(model)
    } else {
        fixed_scope(model)
    };
    let observation = if model.bound.study().uses_sampled_peak() {
        scope.push_str(" The temperature event uses the selected region's maximum over every accepted fine-grid state and the original initial state. It is a sampled numerical peak, not a continuous-time temperature bound; the final-field error budget does not bound this peak.");
        "fine-grid-sampled-peak-including-initial"
    } else {
        "native-final-state"
    };
    let compliance_field = compliance.as_ref().map_or_else(String::new, |assessment| {
        format!(",\"compliance\":{}", assessment.json())
    });
    let qmc_field = qmc_report.as_ref().map_or_else(String::new, |report| {
        format!(",\"qmc\":{}", qmc::json(report))
    });
    let lhs_field = lhs_report.as_ref().map_or_else(String::new, |report| {
        format!(",\"lhs\":{}", lhs::json(report, lhs::layout(model)))
    });
    let sensitivity_field = sensitivity_report
        .as_ref()
        .map(|report| {
            sensitivity::json(report, model.bound.study().parameters())
                .map(|json| format!(",\"sensitivity\":{json}"))
        })
        .transpose()?
        .unwrap_or_default();
    let method = if sensitivity_report.is_some() {
        "sobol-sensitivity"
    } else if qmc_report.is_some() {
        "quasi-monte-carlo"
    } else if lhs_report.is_some() {
        "latin-hypercube"
    } else {
        "monte-carlo"
    };
    let correlation = if model.bound.study().latent_correlation().is_some() {
        "gaussian-copula"
    } else {
        "independent"
    };
    let dependence_field = dependence_field(model);
    let samples = rows_json(rows);
    let statistics = if let Some(report) = report
        .as_ref()
        .filter(|_| status == "completed" && compliance.is_none())
    {
        let quantiles = report.percentiles.map_or_else(
            || "null".into(),
            |v| format!("[{},{},{}]", v[0], v[1], v[2]),
        );
        format!(
            "{{\"mean_k\":{},\"std_dev_k\":{},\"sampling_standard_error_k\":{},\"empirical_probability_of_compliance\":{},\"empirical_range_k\":[{},{}],\"quantiles_p05_p50_p95_k\":{quantiles}}}",
            optional(report.mean),
            optional(report.std_dev),
            optional(report.std_dev.map(|_| report.sampling_error)),
            optional(report.probability_of_compliance),
            report.interval_bounds[0],
            report.interval_bounds[1]
        )
    } else {
        "null".into()
    };
    let failure = calibration
        .and_then(|c| c.failure.clone())
        .or_else(|| execution.rejection_reason())
        .as_deref()
        .map_or_else(|| "null".into(), quoted);
    let summary = format!(
        "{{\"schema\":{REPORT_SCHEMA:?},\"driver\":{DRIVER:?},\"study_id\":{},\"status\":{},\"termination\":{},\"qoi\":{},\"temperature_observation\":{observation:?},\"unit\":\"K\",\"authority\":\"Estimated\",\"method\":{method:?},\"correlation\":{correlation:?},\"seed\":{},\"samples_evaluated\":{n},\"samples_planned\":{},\"evaluations_attempted\":{},\"temperature_limit_k\":{},\"observations\":{samples},\"statistics\":{statistics},\"failure\":{failure}{compliance_field}{qmc_field}{lhs_field}{sensitivity_field}{dependence_field}{control_field},\"no_claim\":{}}}",
        quoted(&id.to_hex()),
        quoted(status),
        quoted(termination),
        quoted(model.bound.study().qoi()),
        quoted(&model.bound.study().seed().to_string()),
        model.bound.study().samples(),
        execution.evaluations_attempted(),
        model.bound.threshold_k(),
        quoted(&scope)
    );
    let mut table = String::new();
    for (i, row) in rows.iter().enumerate() {
        let _ = write!(
            table,
            "<tr><td>{}</td><td>{}</td><td><code>{}</code></td></tr>",
            i + 1,
            row.value_k,
            row.run
        );
    }
    let compliance_html = compliance
        .as_ref()
        .map_or_else(String::new, |assessment| assessment.html());
    let statistics_html = if let Some(report) = &sensitivity_report {
        sensitivity::html(report)
    } else if let Some(report) = &qmc_report {
        qmc::html(report)
    } else if let Some(report) = &lhs_report {
        lhs::html(report, lhs::layout(model))
    } else {
        let complete = report.as_ref().filter(|_| status == "completed");
        format!(
            "<p>Mean: {} K; sample standard deviation: {} K; empirical pass fraction: {}.</p>",
            complete.map_or_else(|| "unavailable".into(), |report| optional(report.mean)),
            complete.map_or_else(|| "unavailable".into(), |report| optional(report.std_dev)),
            complete.map_or_else(
                || "unavailable".into(),
                |report| optional(report.probability_of_compliance)
            )
        )
    };
    let html = format!(
        "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\"><title>Native cooling uncertainty</title><body><h1>Native cooling uncertainty</h1><p>Status: {status}; {n}/{} completed samples. Estimated.</p><p>Temperature observation: {observation}.</p>{statistics_html}{compliance_html}{control_html}<p>{scope}</p><table><tr><th>Sample</th><th>Observed maximum temperature (K)</th><th>Retained solve</th></tr>{table}</table></body></html>",
        model.bound.study().samples()
    );
    let mut package = EvidencePackage::new(Provenance::new(
        format!("fs-cli/{}+{DRIVER}", env!("CARGO_PKG_VERSION")),
        id.to_hex(),
    ));
    if status == "completed" {
        if let Some(report) = &report {
            package = package.with_claim(Claim::estimated("cooling.uncertainty.sample-mean",
                format!("{} K across {n} completed native solves; descriptive Monte Carlo standard error {} K. Result {}. {scope}",
                    optional(report.mean), report.sampling_error, hash_bytes(summary.as_bytes()).to_hex()),
                "fixed-count-native-monte-carlo-descriptive-standard-error", report.sampling_error));
        } else if let Some(claim) = qmc_report
            .as_ref()
            .and_then(|report| qmc::claim(report, hash_bytes(summary.as_bytes()), &scope))
        {
            package = package.with_claim(claim);
        } else if let Some(claim) = lhs_report.as_ref().and_then(|report| {
            lhs::claim(
                report,
                lhs::layout(model),
                hash_bytes(summary.as_bytes()),
                &scope,
            )
        }) {
            package = package.with_claim(claim);
        }
    }
    if let Some(claim) = compliance
        .as_ref()
        .and_then(|assessment| assessment.claim(hash_bytes(summary.as_bytes())))
    {
        package = package.with_claim(claim);
    }
    if status == "completed"
        && let Some(claim) = assessment
            .as_ref()
            .and_then(|a| a.claim(hash_bytes(summary.as_bytes())))
    {
        package = package.with_claim(claim);
    }
    let package = package
        .to_json()
        .map_err(|e| fail("cli-uncertainty-package", e.to_string()))?;
    let checkpoint = if status == "refused" {
        None
    } else {
        Some(execution.checkpoint(id)?)
    };
    let seed = model.bound.study().seed().to_le_bytes();
    let versions = format!(
        "{{\"driver\":{DRIVER:?},\"solve_driver\":{}}}",
        crate::SOLVE_DRIVER_VERSION
    );
    let budgets = format!(
        "{{\"samples\":{},\"wall_s\":{}{control_budget}}}",
        model.bound.study().samples(),
        model.bound.study().wall_seconds()
    );
    ledger.begin_write()?;
    let result = (|| {
        let op = ledger.begin_op(Some(id.as_bytes()), &op_ir(DRIVER, id, n), &FiveExplicits {
            seed: &seed, versions: &versions, budget: &budgets,
            capability: "{\"ops\":[\"native-project-uncertainty\"],\"physical_ops\":\"inherited-from-retained-base-project\"}",
        }, STUDY_OP_START_T)?;
        let model_hash = model.retain(ledger, op)?;
        if model_hash != id {
            return Err(fail(
                "cli-uncertainty-model",
                "retained model identity differs",
            ));
        }
        if let Some(previous) = predecessor {
            ledger.link(op, &previous, EdgeRole::In)?;
        }
        let mut child_receipts = std::collections::BTreeSet::new();
        for row in rows
            .iter()
            .chain(calibration.into_iter().flat_map(|c| c.probes.iter()))
        {
            if child_receipts.insert(row.qoi_receipt) {
                ledger.link(op, &row.qoi_receipt, EdgeRole::In)?;
            }
        }
        let mut refs = String::new();
        if let Some(bytes) = &control_state {
            let a = ledger.put_artifact(mean_control::KIND, bytes.as_bytes(), None)?;
            ledger.link(op, &a.hash, EdgeRole::Out)?;
            let _ = write!(refs, ",\"mean_control_state\":{}", quoted(&a.hash.to_hex()));
        }
        for (key, kind, bytes) in [
            (
                "observations",
                "native-uncertainty-observations",
                samples.as_bytes(),
            ),
            ("report_json", "study-report-json", summary.as_bytes()),
            ("report_html", "study-report-html", html.as_bytes()),
            ("package", "study-package", package.as_bytes()),
        ] {
            let a = ledger.put_artifact(kind, bytes, None)?;
            ledger.link(op, &a.hash, EdgeRole::Out)?;
            let _ = write!(refs, ",{key:?}:{}", quoted(&a.hash.to_hex()));
        }
        let checkpoint_hash = if let Some(bytes) = checkpoint {
            let a = ledger.put_artifact("native-uncertainty-checkpoint", &bytes, None)?;
            ledger.link(op, &a.hash, EdgeRole::Out)?;
            quoted(&a.hash.to_hex())
        } else {
            "null".into()
        };
        let receipt = format!(
            "{{\"schema\":{STUDY_RUN_RECEIPT_SCHEMA:?},\"driver\":{DRIVER:?},\"study_id\":{},\"model\":{},\"status\":{},\"termination\":{},\"samples_completed\":{n},\"samples_planned\":{},\"failure\":{failure},\"checkpoint\":{checkpoint_hash},\"predecessor\":{}{refs}}}",
            quoted(&id.to_hex()),
            quoted(&id.to_hex()),
            quoted(status),
            quoted(termination),
            model.bound.study().samples(),
            predecessor.map_or_else(|| "null".into(), |h| quoted(&h.to_hex()))
        );
        let hash = hash_bytes(receipt.as_bytes());
        let held = ledger.artifact_output_seal(&hash)?.is_some();
        if !held {
            let a = ledger.put_artifact(RECEIPT_KIND, receipt.as_bytes(), None)?;
            ledger.link(op, &a.hash, EdgeRole::Out)?;
            ledger.seal_artifact_output(&a.hash, op)?;
            record_study_wall_s(ledger, op, used_wall)?;
            ledger.finish_op(op, OpOutcome::Ok, None, STUDY_OP_END_T)?;
        }
        let out = Outcome {
            pointer: format!("study-{}", hash.to_hex()),
            receipt,
            status: status.into(),
            authority: "estimated-native-model-sampling",
        };
        Ok((out, held))
    })();
    match result {
        // An earlier start of this study stored the same step in this ledger.
        Ok((out, true)) => {
            ledger.rollback()?;
            load(ledger, &out.pointer)?;
            Ok(out)
        }
        Ok((out, false)) => match ledger.commit() {
            Ok(()) => Ok(out),
            Err(e) => {
                ledger.rollback()?;
                Err(e.into())
            }
        },
        Err(e) => {
            ledger.rollback()?;
            Err(e)
        }
    }
}

/// Wall time charged to the study up to this step. A step held from an earlier
/// start keeps the time it took then, so starting again does not reset the
/// study's budget.
fn charged_wall_s(ledger: &Ledger, out: &Outcome) -> Result<f64> {
    let step = load(ledger, &out.pointer)?;
    resolve_study_wall_s(ledger, &step.hash, &step.value)
        .map_err(|msg| fail("cli-uncertainty-run", msg))
}

struct Loaded {
    hash: ContentHash,
    value: J,
    bytes: Vec<u8>,
}
fn load(ledger: &Ledger, pointer: &str) -> Result<Loaded> {
    let hash = pointer
        .strip_prefix("study-")
        .and_then(ContentHash::from_hex)
        .ok_or_else(|| {
            fail(
                "cli-uncertainty-run",
                "expected study- followed by a receipt hash",
            )
        })?;
    let bytes = artifact(ledger, hash, RECEIPT_KIND, MAX_ARTIFACT_BYTES)?;
    let value = parse(&bytes)?;
    if design::is_driver(value.str_field("driver")) {
        return design::validate_loaded(ledger, hash, value, bytes);
    }
    let is_system = value.str_field("driver") == Some(system::DRIVER);
    if value.str_field("schema") != Some(STUDY_RUN_RECEIPT_SCHEMA)
        || (!is_system && value.str_field("driver") != Some(DRIVER))
    {
        return Err(fail(
            "cli-uncertainty-run",
            "unsupported native uncertainty receipt",
        ));
    }
    let id = hash_field(&value, "study_id")?;
    let n = integer(&value, "samples_completed")?;
    let op_id = ledger
        .artifact_output_seal(&hash)?
        .ok_or_else(|| fail("cli-uncertainty-run", "unsealed study receipt"))?;
    let op = ledger
        .op(op_id)?
        .ok_or_else(|| fail("cli-uncertainty-run", "missing study producer"))?;
    let (driver, limit, model_kind) = if is_system {
        (system::DRIVER, system::MAX_CALLS, system::MODEL)
    } else {
        (
            DRIVER,
            fs_project::uncertainty::MAX_SAMPLES,
            model::MANIFEST_KIND,
        )
    };
    if hash_field(&value, "model")? != id
        || n > limit
        || op.session.as_deref() != Some(id.as_bytes().as_slice())
        || op.ir != op_ir(driver, id, n)
        || op.outcome.as_deref() != Some("ok")
        || !ledger.edge_exists(op_id, &hash, EdgeRole::Out)?
    {
        return Err(fail(
            "cli-uncertainty-run",
            "receipt differs from its completed producing operation",
        ));
    }
    for (key, kind, role) in [
        ("model", model_kind, EdgeRole::In),
        (
            "observations",
            "native-uncertainty-observations",
            EdgeRole::Out,
        ),
        ("report_json", "study-report-json", EdgeRole::Out),
        ("report_html", "study-report-html", EdgeRole::Out),
        ("package", "study-package", EdgeRole::Out),
    ] {
        // A system report contains the complete vectors for every accepted row.
        if is_system && key == "observations" {
            continue;
        }
        let h = hash_field(&value, key)?;
        if !ledger.edge_exists(op_id, &h, role)? {
            return Err(fail(
                "cli-uncertainty-run",
                format!("missing {key} lineage"),
            ));
        }
        artifact(ledger, h, kind, MAX_ARTIFACT_BYTES)?;
    }
    if value.get("mean_control_state").is_some() {
        let h = hash_field(&value, "mean_control_state")?;
        if !ledger.edge_exists(op_id, &h, EdgeRole::Out)? {
            return Err(fail("cli-uncertainty-run", "missing mean-control lineage"));
        }
        artifact(ledger, h, mean_control::KIND, MAX_ARTIFACT_BYTES)?;
    }
    if !is_system && value.str_field("status") != Some("refused") {
        let h = hash_field(&value, "checkpoint")?;
        if !ledger.edge_exists(op_id, &h, EdgeRole::Out)? {
            return Err(fail("cli-uncertainty-run", "missing checkpoint lineage"));
        }
        artifact(
            ledger,
            h,
            "native-uncertainty-checkpoint",
            MAX_ARTIFACT_BYTES,
        )?;
    }
    Ok(Loaded { hash, value, bytes })
}

fn find_completed_run(id: ContentHash, driver: &str, ledger: &Ledger) -> Result<Option<Outcome>> {
    for hash in retained_study_receipts(ledger, id, RECEIPT_KIND)? {
        let pointer = format!("study-{}", hash.to_hex());
        if let Ok(loaded) = load(ledger, &pointer)
            && resolve_study_wall_s(ledger, &loaded.hash, &loaded.value).is_ok()
            && loaded.value.str_field("driver") == Some(driver)
            && hash_field(&loaded.value, "study_id")? == id
            && let Some(status @ ("completed" | "decision-reached")) =
                loaded.value.str_field("status")
        {
            return Ok(Some(Outcome {
                pointer,
                receipt: String::from_utf8(loaded.bytes)
                    .map_err(|e| fail("cli-uncertainty-run", e.to_string()))?,
                status: status.into(),
                authority: "estimated-native-model-sampling",
            }));
        }
    }
    Ok(None)
}

fn drive(
    model: &Model,
    ledger: &Ledger,
    cap: Option<usize>,
    gate: &CancelGate,
    started: Instant,
    prior: Option<&Loaded>,
) -> Result<Outcome> {
    if prior.is_none()
        && cap.is_none()
        && !gate.is_requested()
        && !ledger.in_transaction()
        && let Some(retained) = find_completed_run(model.identity(), DRIVER, ledger)?
    {
        return Ok(retained);
    }
    // Calibration is deterministic and kept out of the sampling stream. On
    // recovery each probe and the original coefficients are verified first.
    let mut calibration = mean_control::Calibration::recover(model, ledger, prior)?;
    let (mut execution, mut rows, mut used_before) = if let Some(old) = prior {
        if hash_field(&old.value, "model")? != model.identity() {
            return Err(fail("cli-uncertainty-resume", "retained model changed"));
        }
        let checkpoint = linked(
            ledger,
            &old.value,
            "checkpoint",
            "native-uncertainty-checkpoint",
        )?;
        let execution = Execution::restore(model, &checkpoint)?;
        let rows = read_rows(&linked(
            ledger,
            &old.value,
            "observations",
            "native-uncertainty-observations",
        )?)?;
        if rows.len() != execution.observations().len()
            || rows.len() != integer(&old.value, "samples_completed")?
        {
            return Err(fail(
                "cli-uncertainty-resume",
                "checkpoint and child-run counts differ",
            ));
        }
        // Replay only the cheap sampler, checking each actual child against its
        // exact addressed parameters; the physical prefix is never re-solved.
        let mut sampler = Execution::new(model)?;
        for row in &rows {
            model.verify_sample(ledger, row)?;
            sampler.advance(
                1,
                || false,
                |parameters| {
                    if parameters
                        .iter()
                        .map(|v| v.to_bits())
                        .ne(row.parameters.iter().map(|v| v.to_bits()))
                    {
                        Err("retained parameters differ from the seeded sample ordinal")
                    } else {
                        Ok(row.value_k)
                    }
                },
            );
            if sampler.status() == UqStatus::Refused {
                return Err(fail(
                    "cli-uncertainty-resume",
                    sampler.rejection_reason().unwrap_or_default(),
                ));
            }
        }
        if rows
            .iter()
            .zip(execution.observations())
            .any(|(r, v)| r.value_k.to_bits() != v.to_bits())
        {
            return Err(fail(
                "cli-uncertainty-resume",
                "checkpoint values differ from child QoIs",
            ));
        }
        let used = resolve_study_wall_s(ledger, &old.hash, &old.value)
            .map_err(|msg| fail("cli-uncertainty-resume", msg))?;
        if used >= model.bound.study().wall_seconds() {
            return Err(Failure {
                code: "cli-uncertainty-resume-budget",
                message: format!(
                    "retained wall consumption already exhausts the study budget; retained checkpoint: study-{}",
                    old.hash.to_hex()
                ),
                exit: exit::BUDGET,
            });
        }
        (execution, rows, used)
    } else {
        (Execution::new(model)?, Vec::new(), 0.0)
    };
    // Version 3's invocation allowance counts both calibration and random
    // evaluations. Versions 1/2 keep their original sample-only meaning.
    let start_count = rows.len() + calibration.as_ref().map_or(0, |c| c.probes.len());
    let mut predecessor = prior.map(|old| old.hash);
    let mut interrupted = false;
    loop {
        let used = used_before + started.elapsed().as_secs_f64();
        let execution_status = execution.status();
        let compliance = execution.compliance(model)?;
        let completed = rows.len() + calibration.as_ref().map_or(0, |c| c.probes.len());
        let (status, termination) = if calibration.as_ref().is_some_and(|c| c.failure.is_some()) {
            ("refused", "calibration-refused")
        } else if execution_status == UqStatus::Refused {
            ("refused", "child-refused")
        } else if compliance
            .as_ref()
            .is_some_and(|assessment| assessment.resolved())
        {
            ("decision-reached", "probability-target")
        } else if execution_status == UqStatus::Complete {
            if compliance.is_some() {
                ("budget-exhausted", "lifetime-sample-budget")
            } else if model.bound.study().sobol_sensitivity() {
                ("completed", "fixed-sensitivity-design")
            } else {
                ("completed", "fixed-sample-count")
            }
        } else if used >= model.bound.study().wall_seconds() {
            ("budget-exhausted", "wall-budget")
        } else if gate.is_requested() {
            ("cancelled", "cancelled")
        } else if interrupted {
            ("budget-exhausted", "child-budget")
        } else if cap.is_some_and(|cap| completed - start_count >= cap) {
            (
                "budget-exhausted",
                if calibration.is_some() {
                    "invocation-evaluation-budget"
                } else {
                    "invocation-sample-budget"
                },
            )
        } else if calibration.as_ref().is_some_and(|c| c.pending(model)) {
            ("running", "calibrating")
        } else {
            ("running", "sampling")
        };
        let out = persist(
            model,
            ledger,
            &execution,
            &rows,
            calibration.as_ref(),
            status,
            termination,
            used,
            predecessor,
        )?;
        if status != "running" {
            return Ok(out);
        }
        predecessor = ContentHash::from_hex(out.pointer.trim_start_matches("study-"));
        used_before =
            used_before.max(charged_wall_s(ledger, &out)? - started.elapsed().as_secs_f64());
        let remaining =
            (model.bound.study().wall_seconds() - used_before - started.elapsed().as_secs_f64())
                .max(0.0);
        if let Some(c) = calibration.as_mut().filter(|c| c.pending(model)) {
            let point = c.next(model)?;
            match c.sample(model, ledger, gate, &point, remaining) {
                Ok(Some(sample)) => c.accept(model, ledger, sample)?,
                Ok(None) => interrupted = true,
                Err(error) => c.reject(&error),
            }
            continue;
        }
        let mut accepted = None;
        execution.advance_interruptible(
            1,
            || gate.is_requested(),
            |parameters| {
                let sample = model.sample(ledger, gate, parameters, remaining)?;
                let value = sample.as_ref().map(|s| s.value_k);
                accepted = sample;
                Ok::<_, Failure>(value)
            },
        );
        if let Some(sample) = accepted {
            rows.push(sample);
        } else {
            interrupted = true;
        }
    }
}

pub(crate) fn looks_like(path: &Path) -> bool {
    let mut text = String::new();
    if std::fs::File::open(path)
        .and_then(|f| {
            f.take(fs_project::uncertainty::MAX_SOURCE_BYTES as u64 + 1)
                .read_to_string(&mut text)
        })
        .is_err()
    {
        return false;
    }
    // This is only routing. The full typed parser owns all admission.
    let routing = text
        .lines()
        .map(|line| line.split(';').next().unwrap_or(""))
        .collect::<String>();
    let routing = routing.trim_start();
    routing.starts_with("(fsim-uncertainty-study")
        || routing.starts_with("(fsim-native-design-study")
}
pub(crate) fn owns_run(pointer: &str, path: &Path) -> bool {
    if legacy::owns(pointer) {
        return true;
    }
    if !path.is_file() {
        return false;
    }
    let Some(hash) = pointer
        .strip_prefix("study-")
        .and_then(ContentHash::from_hex)
    else {
        return false;
    };
    let Some(path) = path.to_str() else {
        return false;
    };
    let Ok(ledger) = Ledger::open(path) else {
        return false;
    };
    artifact(&ledger, hash, RECEIPT_KIND, MAX_ARTIFACT_BYTES)
        .and_then(|bytes| parse(&bytes))
        .is_ok_and(|value| {
            value.str_field("driver") == Some(DRIVER)
                || value.str_field("driver") == Some(system::DRIVER)
                || design::is_driver(value.str_field("driver"))
        })
}
pub(crate) fn study_path(
    path: &Path,
    ledger_path: &Path,
    override_text: Option<&str>,
    mode: OutputMode,
) -> CommandOutput {
    let result = (|| -> Result<_> {
        let cap = budget(override_text)?;
        let model = Model::load(path)?;
        // Admit the entire joint law, including numerical PSD, before opening
        // a ledger. The bounded sampler is reconstructed when driving the run.
        if model.bound.study().design().is_none() {
            Execution::new(&model)?;
        }
        let ledger = Ledger::open(
            ledger_path
                .to_str()
                .ok_or_else(|| fail("cli-uncertainty-ledger", "ledger path is not UTF-8"))?,
        )?;
        let gate = CancelGate::new_clock_free();
        let started = Instant::now();
        let out = if model.bound.study().design().is_some() {
            design::drive(&model, &ledger, cap, &gate, started, None)
        } else {
            drive(&model, &ledger, cap, &gate, started, None)
        }?;
        let found = Found::read(&ledger, ledger_path, &out.pointer, &out.receipt);
        Ok((out, found))
    })();
    match result {
        Ok(out) => render(out, mode),
        Err(e) => output_error("study", mode, e),
    }
}
pub(crate) fn resume_path(
    pointer: &str,
    path: &Path,
    override_text: Option<&str>,
    mode: OutputMode,
) -> CommandOutput {
    if legacy::owns(pointer) {
        return legacy::resume(mode);
    }
    let result = (|| -> Result<_> {
        if !path.is_file() {
            return Err(fail(
                "cli-uncertainty-ledger",
                "resume requires an existing ledger",
            ));
        }
        let ledger = Ledger::open(
            path.to_str()
                .ok_or_else(|| fail("cli-uncertainty-ledger", "ledger path is not UTF-8"))?,
        )?;
        let started = Instant::now();
        let old = load(&ledger, pointer)?;
        let is_system = old.value.str_field("driver") == Some(system::DRIVER);
        let cap = if is_system {
            Some(system::allowance(override_text)?)
        } else {
            budget(override_text)?
        };
        let status = old
            .value
            .str_field("status")
            .ok_or_else(|| fail("cli-uncertainty-run", "missing status"))?;
        if matches!(status, "completed" | "refused" | "decision-reached")
            || (is_system
                && (cap == Some(0) || old.value.str_field("termination") == Some("wall-budget")))
            || (status == "budget-exhausted"
                && matches!(
                    old.value.str_field("termination"),
                    Some("lifetime-sample-budget" | "lifetime-evaluation-budget")
                ))
        {
            let out = Outcome {
                pointer: pointer.into(),
                receipt: String::from_utf8(old.bytes)
                    .map_err(|e| fail("cli-uncertainty-run", e.to_string()))?,
                status: status.into(),
                authority: if design::is_driver(old.value.str_field("driver")) {
                    "estimated-native-design"
                } else {
                    "estimated-native-model-sampling"
                },
            };
            let found = Found::read(&ledger, path, &out.pointer, &out.receipt);
            return Ok((out, found));
        }
        if is_system {
            let out = system::resume(&ledger, &old, cap.unwrap_or(system::MAX_CALLS), started)?;
            let found = Found::read(&ledger, path, &out.pointer, &out.receipt);
            return Ok((out, found));
        }
        let model = Model::restore(&ledger, hash_field(&old.value, "model")?)?;
        let gate = CancelGate::new_clock_free();
        let out = if model.bound.study().design().is_some() {
            design::drive(&model, &ledger, cap, &gate, started, Some(&old))
        } else {
            drive(&model, &ledger, cap, &gate, started, Some(&old))
        }?;
        let found = Found::read(&ledger, path, &out.pointer, &out.receipt);
        Ok((out, found))
    })();
    match result {
        Ok(out) => render(out, mode),
        Err(e) => output_error("study", mode, e),
    }
}
pub(crate) fn export(
    command: &'static str,
    pointer: &str,
    path: Option<&Path>,
    mode: OutputMode,
) -> CommandOutput {
    if legacy::owns(pointer) {
        return legacy::export(command, pointer, path, mode);
    }
    let result = (|| {
        let path = path.filter(|p| p.is_file()).ok_or_else(|| {
            fail(
                "cli-uncertainty-ledger",
                "export requires an existing ledger",
            )
        })?;
        let ledger = Ledger::open(
            path.to_str()
                .ok_or_else(|| fail("cli-uncertainty-ledger", "ledger path is not UTF-8"))?,
        )?;
        let old = load(&ledger, pointer)?;
        let mut fields = if command == "package" {
            vec![("package", "study-package", "fspkg")]
        } else {
            vec![
                ("report_json", "study-report-json", "json"),
                ("report_html", "study-report-html", "html"),
            ]
        };
        if command != "package"
            && design::is_driver(old.value.str_field("driver"))
            && old.value.str_field("selected_project").is_some()
        {
            fields.push(("selected_project", "solve-project-source", "fsim"));
        }
        let mut paths = String::new();
        let mut text_paths = String::new();
        for &(key, kind, extension) in &fields {
            let bytes = linked(&ledger, &old.value, key, kind)?;
            if key == "package" {
                let package = EvidencePackage::from_json(
                    std::str::from_utf8(&bytes)
                        .map_err(|e| fail("cli-uncertainty-package", e.to_string()))?,
                )
                .map_err(|e| fail("cli-uncertainty-package", e.to_string()))?;
                if !fs_checker::check(&package).passed() {
                    return Err(fail(
                        "cli-uncertainty-package",
                        "retained package failed its structural check",
                    ));
                }
            }
            let dest = path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(format!("{pointer}.{extension}"));
            crate::report::write_retained(&dest, &bytes)
                .map_err(|e| fail("cli-uncertainty-export", e))?;
            let _ = write!(paths, ",{key:?}:{}", quoted(&dest.to_string_lossy()));
            let _ = writeln!(
                text_paths,
                "{key}={}",
                crate::escape_text(&dest.to_string_lossy())
            );
        }
        let status = old.value.str_field("status").unwrap_or("unknown");
        Ok(CommandOutput {
            exit_code: exit::SUCCESS,
            stderr: String::new(),
            stdout: match mode {
                OutputMode::Json => format!(
                    "{{\"command\":{command:?},\"status\":\"ok\",\"run\":{},\"study_status\":{},\"authority\":\"projection-of-retained-estimates\",\"verification\":\"sealed-evidence\"{paths}}}\n",
                    quoted(pointer),
                    quoted(status)
                ),
                OutputMode::Text => format!(
                    "command={command}\nstatus=ok\nrun={pointer}\nstudy_status={status}\n{text_paths}"
                ),
            },
        })
    })();
    match result {
        Ok(out) => out,
        Err(e) => output_error(command, mode, e),
    }
}
