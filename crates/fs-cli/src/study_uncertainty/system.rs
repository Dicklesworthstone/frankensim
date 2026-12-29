//! Independent uniform inputs on a steady system scene. The first probe
//! drives fs-uq's design. Other probes consume the same rows without solving
//! again. An interrupted run retains its input snapshot and complete rows.
use super::*;
use crate::cht_command::study::{Step, json_text, parse_path, target};
use crate::system_command::{SECTION_SCHEMA, fields, study_section};
use fs_uq::{LhsExecution, LhsPlan, SobolExecution};

pub(super) const DRIVER: &str = "system-section-study-v1";
pub(super) const MODEL: &str = "system-study-input";
pub(super) const MAX_CALLS: usize = 16_384;
const SCHEMA: &str = "frankensim.system-study.v1";
const SCOPE: &str = "Estimated for independent uniform inputs on this steady mesh. Standard errors describe sampling variability. They do not bound discretization or material error.";

fn invalid(why: impl Into<String>) -> Failure {
    fail("cli-system-study", why)
}

fn count(j: &J, key: &str) -> Result<usize> {
    j.get(key)
        .and_then(J::number_raw)
        .and_then(|n| n.parse().ok())
        .filter(|n| (1..=MAX_CALLS).contains(n))
        .ok_or_else(|| invalid(format!("{key} needs an integer in 1..={MAX_CALLS}")))
}

fn label<'a>(value: Option<&'a J>, at: &str) -> Result<&'a str> {
    value
        .and_then(J::as_str)
        .filter(|s| !s.trim().is_empty() && s.len() <= 160 && !s.chars().any(char::is_control))
        .ok_or_else(|| invalid(format!("expected a nonempty name or unit at {at}")))
}

pub(super) fn allowance(text: Option<&str>) -> Result<usize> {
    text.map_or(Ok(MAX_CALLS), |s| {
        s.parse().ok().filter(|n| *n <= MAX_CALLS).ok_or_else(|| {
            invalid(format!(
                "--budget must be an additional solve count in 0..={MAX_CALLS}"
            ))
        })
    })
}

struct Design {
    scene: J,
    probes: Vec<String>,
    paths: Vec<Vec<Step>>,
    plan: UqPlan,
    method: String,
    replicates: usize,
    wall_s: f64,
}

impl Design {
    fn admit(spec: &J, mut scene: J) -> Result<Self> {
        fields(
            spec,
            &[
                "schema",
                "scene",
                "method",
                "seed",
                "samples",
                "replicates",
                "wall_s",
                "inputs",
                "probes",
            ],
            "study",
        )
        .map_err(invalid)?;
        if spec.str_field("schema") != Some(SCHEMA) {
            return Err(invalid("wrong system study schema"));
        }
        if scene.str_field("schema") != Some(SECTION_SCHEMA) {
            return Err(invalid(format!("expected a steady {SECTION_SCHEMA} scene")));
        }
        let wall_s = spec
            .f64_field("wall_s")
            .filter(|t| t.is_finite() && *t > 0.0)
            .ok_or_else(|| invalid("wall_s must be positive and finite"))?;
        let seed = spec
            .get("seed")
            .and_then(J::number_raw)
            .and_then(|s| s.parse::<u64>().ok())
            .ok_or_else(|| invalid("seed must be an unsigned 64-bit integer"))?;
        let mut probes = Vec::new();
        for v in spec
            .get("probes")
            .and_then(J::as_array)
            .filter(|p| (1..=8).contains(&p.len()))
            .ok_or_else(|| invalid("list 1..=8 result probes"))?
        {
            let name = label(Some(v), "probes")?.to_owned();
            if probes.contains(&name) {
                return Err(invalid(format!("duplicate probe {name}")));
            }
            probes.push(name);
        }
        let inputs = spec
            .get("inputs")
            .and_then(J::as_array)
            .filter(|p| (1..=16).contains(&p.len()))
            .ok_or_else(|| invalid("list 1..=16 numeric scene inputs"))?;
        let method = spec.str_field("method").unwrap_or("");
        let samples = count(spec, "samples")?;
        let replicates = match method {
            "random" if spec.get("replicates").is_none() => 1,
            "random" => return Err(invalid("omit replicates for random sampling")),
            "latin-hypercube" | "sobol" => count(spec, "replicates")?,
            _ => return Err(invalid("method must be random, latin-hypercube or sobol")),
        };
        let width = if method == "sobol" {
            inputs.len() + 2
        } else {
            1
        };
        if samples < 2
            || (method != "random" && !(2..=64).contains(&replicates))
            || samples * width > MAX_CALLS / replicates
        {
            return Err(invalid(format!(
                "use at least two samples, 2..=64 replicates for Latin or Sobol designs, and at most {MAX_CALLS} solves"
            )));
        }
        let mut plan = UqPlan::new(
            probes[0].as_str(),
            PropagationMethod::MonteCarlo,
            samples * width,
        )
        .with_correlation(CorrelationModel::Independent);
        plan.seed = seed;
        let mut paths = Vec::new();
        for (i, input) in inputs.iter().enumerate() {
            let at = format!("inputs[{i}]");
            fields(input, &["name", "path", "unit", "uniform"], &at).map_err(invalid)?;
            let name = label(input.get("name"), &at)?;
            let unit = label(input.get("unit"), &format!("{at}.unit"))?;
            let path = parse_path(input, &at).map_err(invalid)?;
            if paths.contains(&path) || plan.parameters.iter().any(|p| p.name == name) {
                return Err(invalid(format!("{at}: duplicate name or scene path")));
            }
            if matches!(path.first(), Some(Step::Key(key)) if key == "budget") {
                return Err(invalid(format!("{at}: the scene budget is fixed")));
            }
            let cell = target(&mut scene, &path)
                .ok_or_else(|| invalid(format!("{at}: path does not exist in the scene")))?;
            if cell.as_f64().is_none() {
                return Err(invalid(format!("{at}: path must select a number")));
            }
            let [lo, hi] = input
                .get("uniform")
                .and_then(J::as_array)
                .unwrap_or_default()
            else {
                return Err(invalid(format!("{at}.uniform requires [low, high]")));
            };
            let (Some(lo), Some(hi)) = (lo.as_f64(), hi.as_f64()) else {
                return Err(invalid(format!("{at}.uniform bounds must be numbers")));
            };
            if !(lo < hi && (hi - lo).is_finite()) {
                return Err(invalid(format!(
                    "{at}.uniform needs two increasing finite endpoints"
                )));
            }
            plan = plan.with_parameter(ParameterUncertainty::uniform(name, lo, hi, unit));
            paths.push(path);
        }
        Ok(Self {
            scene,
            probes,
            paths,
            plan,
            method: method.into(),
            replicates,
            wall_s,
        })
    }

    fn blocks(&self) -> usize {
        if self.method == "sobol" {
            self.replicates
        } else {
            1
        }
    }

    fn total(&self) -> usize {
        self.plan.budget_max_samples * self.replicates
    }

    fn sampler(&self, block: usize) -> Result<Execution> {
        let mut p = self.plan.clone();
        p.seed = p.seed.wrapping_add(block as u64);
        match self.method.as_str() {
            "sobol" => SobolExecution::new(&p).map(Execution::SobolSensitivity),
            "latin-hypercube" => LhsExecution::new(&LhsPlan {
                target_qoi: p.target_qoi,
                parameters: p.parameters,
                correlation: p.correlation,
                replicates: self.replicates,
                samples_per_replicate: p.budget_max_samples,
                seed: p.seed,
                compliance_threshold: None,
            })
            .map(Execution::LatinHypercube),
            _ => UqExecution::new(&p).map(Execution::MonteCarlo),
        }
        .map_err(invalid)
    }

    fn solve(&mut self, parameters: &[f64], end: Instant) -> std::result::Result<Vec<f64>, String> {
        for (path, &value) in self.paths.iter().zip(parameters) {
            *target(&mut self.scene, path).ok_or("missing input after admission")? = J::Number {
                value,
                raw: format!("{value:?}"),
            };
        }
        study_section(&self.scene, &self.probes, false, end)
    }
}

struct Row {
    inputs: Vec<f64>,
    values: Vec<f64>,
}

fn read_rows(report: &J, design: &Design) -> Result<Vec<Row>> {
    let raw = report
        .get("samples")
        .and_then(J::as_array)
        .filter(|r| r.len() <= design.total())
        .ok_or_else(|| invalid("invalid retained samples"))?;
    raw.iter()
        .map(|r| {
            let vector = |key: &str, n: usize| -> Result<Vec<f64>> {
                r.get(key)
                    .and_then(J::as_array)
                    .filter(|v| v.len() == n)
                    .ok_or_else(|| invalid(format!("bad retained {key}")))?
                    .iter()
                    .map(|v| {
                        v.as_f64()
                            .filter(|x| x.is_finite())
                            .ok_or_else(|| invalid("nonfinite retained observation"))
                    })
                    .collect()
            };
            Ok(Row {
                inputs: vector("inputs", design.paths.len())?,
                values: vector("values", design.probes.len())?,
            })
        })
        .collect()
}

// Descriptive error of the mean across independent complete designs.
// Sobol hybrids within a design are correlated and never counted as replicates.
fn across(values: &[f64]) -> Result<(f64, f64)> {
    let n = values.len() as f64;
    let mean = values.iter().map(|x| x / n).sum::<f64>();
    let se = (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n * (n - 1.0))).sqrt();
    if mean.is_finite() && se.is_finite() {
        Ok((mean, se))
    } else {
        Err(invalid("unrepresentable replicate statistics"))
    }
}

fn sobol_summary(
    probe: &str,
    runs: &[fs_uq::SobolEstimate],
    lines: &mut Vec<String>,
) -> Result<String> {
    let mut effects = Vec::new();
    let mut largest: Option<(&str, f64, f64)> = None;
    for (i, effect) in runs[0].effects.iter().enumerate() {
        let (first, first_se) = across(
            &runs
                .iter()
                .map(|r| r.effects[i].first_order)
                .collect::<Vec<_>>(),
        )?;
        let (total, total_se) = across(
            &runs
                .iter()
                .map(|r| r.effects[i].total_order)
                .collect::<Vec<_>>(),
        )?;
        effects.push(format!(
            r#"{{"input":{},"first_order":{first},"total_order":{total},"first_order_se":{first_se},"total_order_se":{total_se}}}"#,
            quoted(&effect.parameter)
        ));
        if largest.is_none_or(|(_, best, _)| total > best) {
            largest = Some((&effect.parameter, total, total_se));
        }
    }
    if let Some((name, total, se)) = largest {
        lines.push(format!(
            "{probe} has its largest estimated total effect from {name} ({total:.4}, standard error {se:.4})."
        ));
    }
    Ok(format!(
        r#"{{"probe":{},"effects":[{}]}}"#,
        quoted(probe),
        effects.join(",")
    ))
}

struct Evaluation {
    rows: Vec<Row>,
    failure: Option<String>,
    statistics: Vec<String>,
    lines: Vec<String>,
}

impl Evaluation {
    fn run(&mut self, design: &mut Design, additional: usize, end: Instant) -> Result<()> {
        let prior = self.rows.len();
        let total = design.total();
        let cap = prior.saturating_add(additional).min(total);
        let block_len = total / design.blocks();
        for q in 0..design.probes.len() {
            let name = design.probes[q].clone();
            let mut estimates = Vec::new();
            for block in 0..design.blocks() {
                let start = block * block_len;
                if start >= cap {
                    return Ok(());
                }
                let mut cursor = start;
                let mut exec = design.sampler(block)?;
                let mut mismatch = false;
                exec.advance_interruptible(
                    (cap - start).min(block_len),
                    || Instant::now() >= end,
                    |x| -> std::result::Result<Option<f64>, String> {
                        if let Some(row) = self.rows.get(cursor) {
                            if !row
                                .inputs
                                .iter()
                                .map(|v| v.to_bits())
                                .eq(x.iter().map(|v| v.to_bits()))
                            {
                                mismatch = true;
                                return Err("retained inputs disagree with sampling plan".into());
                            }
                        } else {
                            if q != 0 {
                                return Err("missing probe row".into());
                            }
                            match design.solve(x, end) {
                                Ok(values) => self.rows.push(Row {
                                    inputs: x.to_vec(),
                                    values,
                                }),
                                Err(_) if Instant::now() >= end => return Ok(None),
                                Err(why) => {
                                    return Err(format!(
                                        "sample {cursor} with inputs {x:?} refused: {why}"
                                    ));
                                }
                            }
                        }
                        let value = self.rows[cursor].values[q];
                        cursor += 1;
                        Ok(Some(value))
                    },
                );
                if mismatch {
                    return Err(invalid("retained inputs disagree with sampling plan"));
                }
                match exec.status() {
                    UqStatus::Refused => {
                        self.failure = Some(
                            exec.rejection_reason()
                                .unwrap_or_else(|| format!("sample {cursor} refused")),
                        );
                        return Ok(());
                    }
                    UqStatus::BudgetTruncated | UqStatus::Cancelled => return Ok(()),
                    UqStatus::Complete => {}
                }
                if let Some(report) = exec.sensitivity_report() {
                    if let Some(estimate) = report.estimate {
                        estimates.push(estimate);
                    }
                } else {
                    let (mean, se) = if let Some(mc) = exec.monte_carlo() {
                        let r = mc.report();
                        (r.mean, r.std_dev.map(|_| r.sampling_error))
                    } else {
                        let e = exec.lhs_report().and_then(|r| r.estimate);
                        (e.as_ref().map(|x| x.mean), e.and_then(|x| x.standard_error))
                    };
                    if [mean, se].into_iter().flatten().any(|x| !x.is_finite()) {
                        return Err(invalid("unrepresentable sample statistics"));
                    }
                    let min = exec
                        .observations()
                        .iter()
                        .copied()
                        .fold(f64::INFINITY, f64::min);
                    let max = exec
                        .observations()
                        .iter()
                        .copied()
                        .fold(f64::NEG_INFINITY, f64::max);
                    self.statistics.push(format!(
                        r#"{{"probe":{},"mean":{},"standard_error":{},"min":{min},"max":{max}}}"#,
                        quoted(&name),
                        optional(mean),
                        optional(se)
                    ));
                    self.lines.push(format!(
                        "{name} ranged from {min:.6} to {max:.6} over {total} solves."
                    ));
                }
            }
            if design.method == "sobol" {
                if estimates.len() == design.replicates {
                    self.statistics
                        .push(sobol_summary(&name, &estimates, &mut self.lines)?);
                } else {
                    self.lines.push(format!(
                        "{name} has no defined Sobol estimate in at least one replicate."
                    ));
                    self.statistics
                        .push(format!(r#"{{"probe":{},"effects":null}}"#, quoted(&name)));
                }
            }
        }
        Ok(())
    }
}

// Only the design and the accepted rows have to cross a pause. Replaying the
// counter-based design checks every input bit before the first new solve.

fn report(
    spec: &J,
    design: &Design,
    result: &Evaluation,
    status: &str,
    termination: &str,
) -> Result<String> {
    let n = result.rows.len();
    let samples = result
        .rows
        .iter()
        .map(|r| format!(r#"{{"inputs":{:?},"values":{:?}}}"#, r.inputs, r.values))
        .collect::<Vec<_>>()
        .join(",");
    let failure = result
        .failure
        .as_deref()
        .map_or_else(|| "null".to_owned(), quoted);
    let complete = status == "completed";
    let statistics = if complete {
        format!("[{}]", result.statistics.join(","))
    } else {
        "null".into()
    };
    let summary = if complete {
        result.lines.join("\n")
    } else {
        String::new()
    };
    let field = |k: &str| {
        spec.get(k)
            .ok_or_else(|| invalid(format!("missing field {k}")))
    };
    Ok(format!(
        r#"{{"schema":"frankensim.system-study.result.v1","driver":"{DRIVER}","status":"{status}","termination":"{termination}","method":"{}","seed":{},"replicates":{},"samples_per_replicate":{},"inputs":{},"probes":{},"samples_evaluated":{n},"samples_planned":{},"samples":[{samples}],"statistics":{statistics},"summary":{},"failure":{failure},"scope":{}}}"#,
        design.method,
        design.plan.seed,
        design.replicates,
        integer(spec, "samples")?,
        json_text(field("inputs")?),
        json_text(field("probes")?),
        design.total(),
        quoted(&summary),
        quoted(SCOPE)
    ))
}

fn persist(
    ledger: &Ledger,
    snapshot: &str,
    predecessor: Option<ContentHash>,
    design: &Design,
    report: &str,
    elapsed: f64,
) -> Result<Outcome> {
    let id = hash_bytes(snapshot.as_bytes());
    let data = parse(report.as_bytes())?;
    let n = integer(&data, "samples_evaluated")?;
    let status = data
        .str_field("status")
        .ok_or_else(|| invalid("missing study status"))?;
    let text = data
        .str_field("failure")
        .or_else(|| data.str_field("summary"))
        .unwrap_or("");
    let escape = |s: &str| {
        s.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    };
    let html = format!(
        "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\"><title>System study</title><style>body{{max-width:72rem;margin:2rem auto;padding:0 1rem;font:1rem/1.6 system-ui}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}</style><body><h1>System study</h1><p>{status} · {n} of {} solves</p><pre>{}</pre><p>{SCOPE}</p><details><summary>Estimates and individual samples</summary><pre>{}</pre></details></body></html>",
        design.total(),
        escape(text),
        escape(report)
    );
    let report_hash = hash_bytes(report.as_bytes()).to_hex();
    let mut package = EvidencePackage::new(Provenance::new(
        format!("fs-cli/{}+{DRIVER}", env!("CARGO_PKG_VERSION")),
        id.to_hex(),
    ));
    if let Some(statistics) = data.get("statistics").and_then(J::as_array) {
        for (i, stat) in statistics.iter().enumerate() {
            let probe = &design.probes[i];
            if let (Some(mean), Some(se)) =
                (stat.f64_field("mean"), stat.f64_field("standard_error"))
            {
                package = package.with_claim(Claim::estimated(
                    format!("system.mean.{i}"),
                    format!(
                        "Mean of {probe} is {mean} over {n} solves. Report {report_hash}. {SCOPE}"
                    ),
                    format!("{}-descriptive-standard-error", design.method),
                    se,
                ));
            }
            if let Some(effects) = stat.get("effects").and_then(J::as_array) {
                for (j, effect) in effects.iter().enumerate() {
                    if let (Some(total), Some(se)) = (
                        effect.f64_field("total_order"),
                        effect.f64_field("total_order_se"),
                    ) {
                        let parameter = &design.plan.parameters[j].name;
                        package = package.with_claim(Claim::estimated(
                            format!("system.total-order.{i}.{j}"),
                            format!("Total effect of {parameter} on {probe} is {total}. Report {report_hash}. {SCOPE}"),
                            "jansen-between-replicate-standard-error",
                            se,
                        ));
                    }
                }
            }
        }
    }
    let package = package.to_json().map_err(|e| invalid(e.to_string()))?;
    let receipt = format!(
        r#"{{"schema":"{STUDY_RUN_RECEIPT_SCHEMA}","driver":"{DRIVER}","study_id":"{0}","model":"{0}","status":"{status}","termination":{6},"samples_completed":{n},"samples_planned":{1},"predecessor":{2},"report_json":"{3}","report_html":"{4}","package":"{5}"}}"#,
        id.to_hex(),
        design.total(),
        predecessor.map_or_else(|| "null".to_owned(), |h| quoted(&h.to_hex())),
        report_hash,
        hash_bytes(html.as_bytes()).to_hex(),
        hash_bytes(package.as_bytes()).to_hex(),
        quoted(
            data.str_field("termination")
                .ok_or_else(|| invalid("missing termination"))?
        )
    );
    let hash = hash_bytes(receipt.as_bytes());
    let pointer = format!("study-{}", hash.to_hex());
    let seed = design.plan.seed.to_le_bytes();
    let versions = format!(
        r#"{{"driver":"{DRIVER}","solver":{}}}"#,
        crate::SOLVE_DRIVER_VERSION
    );
    let budget = format!(
        r#"{{"wall_s":{},"samples":{}}}"#,
        design.wall_s,
        design.total()
    );
    ledger.begin_write()?;
    let stored = (|| -> Result<()> {
        if ledger.artifact_output_seal(&hash)?.is_some() {
            load(ledger, &pointer)?;
            return Ok(());
        }
        let op_id = ledger.begin_op(
            Some(id.as_bytes()),
            &op_ir(DRIVER, id, n),
            &FiveExplicits {
                seed: &seed,
                versions: &versions,
                budget: &budget,
                capability: r#"{"ops":["system.plane-section","uq"],"units":"SI"}"#,
            },
            STUDY_OP_START_T,
        )?;
        if let Some(h) = predecessor {
            ledger.link(op_id, &h, EdgeRole::In)?;
        }
        for (kind, bytes, role) in [
            (MODEL, snapshot, EdgeRole::In),
            ("study-report-json", report, EdgeRole::Out),
            ("study-report-html", &html, EdgeRole::Out),
            ("study-package", &package, EdgeRole::Out),
            (RECEIPT_KIND, &receipt, EdgeRole::Out),
        ] {
            if bytes.len() as u64 > MAX_ARTIFACT_BYTES {
                return Err(invalid(format!("{kind} exceeds the retained study bound")));
            }
            let asset = ledger.put_artifact(kind, bytes.as_bytes(), None)?;
            ledger.link(op_id, &asset.hash, role)?;
        }
        ledger.seal_artifact_output(&hash, op_id)?;
        record_study_wall_s(ledger, op_id, elapsed)?;
        ledger.finish_op(op_id, OpOutcome::Ok, None, STUDY_OP_END_T)?;
        Ok(())
    })();
    if let Err(e) = stored.and_then(|()| ledger.commit().map_err(Failure::from)) {
        ledger.rollback()?;
        return Err(e);
    }
    Ok(Outcome {
        pointer,
        receipt,
        status: status.into(),
        authority: "estimated-native-model-sampling",
    })
}

fn drive(
    ledger: &Ledger,
    snapshot: &str,
    spec: &J,
    mut design: Design,
    cap: usize,
    started: Instant,
    old: Option<&Loaded>,
) -> Result<Outcome> {
    let (rows, used) = if let Some(step) = old {
        let prior = parse(&linked(
            ledger,
            &step.value,
            "report_json",
            "study-report-json",
        )?)?;
        let rows = read_rows(&prior, &design)?;
        if prior.str_field("driver") != Some(DRIVER)
            || prior.str_field("status") != Some("budget-exhausted")
            || rows.len() != integer(&step.value, "samples_completed")?
            || design.total() != integer(&step.value, "samples_planned")?
        {
            return Err(invalid("retained study does not match its design"));
        }
        (
            rows,
            resolve_study_wall_s(ledger, &step.hash, &step.value).map_err(invalid)?,
        )
    } else {
        (Vec::new(), 0.0)
    };
    let end =
        crate::voi_settle::deadline(started, design.wall_s - used).map_err(|e| invalid(e.what))?;
    let mut result = Evaluation {
        rows,
        failure: None,
        statistics: Vec::new(),
        lines: Vec::new(),
    };
    result.run(&mut design, cap, end)?;
    let (status, termination) = if result.failure.is_some() {
        ("refused", "sample-refused")
    } else if result.rows.len() == design.total() && result.statistics.len() == design.probes.len()
    {
        ("completed", "design-complete")
    } else if Instant::now() >= end {
        ("budget-exhausted", "wall-budget")
    } else {
        ("budget-exhausted", "invocation-budget")
    };
    let report = report(spec, &design, &result, status, termination)?;
    persist(
        ledger,
        snapshot,
        old.map(|o| o.hash),
        &design,
        &report,
        used + started.elapsed().as_secs_f64(),
    )
}

pub(super) fn resume(
    ledger: &Ledger,
    old: &Loaded,
    cap: usize,
    started: Instant,
) -> Result<Outcome> {
    let bytes = linked(ledger, &old.value, "model", MODEL)?;
    let snapshot =
        std::str::from_utf8(&bytes).map_err(|_| invalid("invalid system study snapshot"))?;
    let data = parse(&bytes)?;
    if data.str_field("driver") != Some(DRIVER)
        || integer(&data, "solver")? != crate::SOLVE_DRIVER_VERSION as usize
    {
        return Err(invalid(
            "solver changed since the retained study. Start the study again",
        ));
    }
    let spec = data
        .get("study")
        .ok_or_else(|| invalid("missing retained study"))?;
    let scene = data
        .get("scene")
        .ok_or_else(|| invalid("missing retained scene"))?;
    let design = Design::admit(spec, scene.clone())?;
    drive(ledger, snapshot, spec, design, cap, started, Some(old))
}

/// Dispatch only this schema. Other study formats keep their own readers.
pub(crate) fn try_start(
    path: &Path,
    ledger_path: &Path,
    override_text: Option<&str>,
    mode: OutputMode,
) -> Option<CommandOutput> {
    let bytes = read_input_snapshot(path, 64 * 1024).ok()?;
    if bytes.iter().find(|b| !b.is_ascii_whitespace()) != Some(&b'{') {
        return None;
    }
    let spec = parse(&bytes).ok()?;
    if spec.str_field("schema") != Some(SCHEMA) {
        return None;
    }
    let result = (|| -> Result<_> {
        let cap = allowance(override_text)?;
        let name = Path::new(label(spec.get("scene"), "scene")?);
        if name.is_absolute() {
            return Err(invalid("scene must be relative to the study file"));
        }
        let scene_path = path.parent().unwrap_or(Path::new(".")).join(name);
        let raw = read_input_snapshot(&scene_path, crate::system_command::MAX_SCENE_BYTES)
            .map_err(invalid)?;
        let scene = J::parse(std::str::from_utf8(&raw).map_err(|_| invalid("scene is not UTF-8"))?)
            .map_err(|e| invalid(e.to_string()))?;
        let snapshot = format!(
            r#"{{"driver":"{DRIVER}","solver":{},"study":{},"scene":{}}}"#,
            crate::SOLVE_DRIVER_VERSION,
            json_text(&spec),
            json_text(&scene)
        );
        let design = Design::admit(&spec, scene)?;
        design.sampler(0)?;
        // Reject an invalid scene or measurement before creating a ledger, even at budget zero.
        let started = Instant::now();
        let end =
            crate::voi_settle::deadline(started, design.wall_s).map_err(|e| invalid(e.what))?;
        study_section(&design.scene, &design.probes, true, end).map_err(invalid)?;
        let ledger = Ledger::open(
            ledger_path
                .to_str()
                .ok_or_else(|| invalid("ledger path is not UTF-8"))?,
        )?;
        let out = if override_text.is_none()
            && let Some(hit) = find_completed_run(hash_bytes(snapshot.as_bytes()), DRIVER, &ledger)?
        {
            hit
        } else {
            drive(&ledger, &snapshot, &spec, design, cap, started, None)?
        };
        let found = Found::read(&ledger, ledger_path, &out.pointer, &out.receipt);
        Ok((out, found))
    })();
    Some(match result {
        Ok(out) => render(out, mode),
        Err(e) => output_error("study", mode, e),
    })
}
