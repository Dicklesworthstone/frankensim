//! Executable normalized thermal studies. The numerical producer owns accepted
//! iterates; this membrane admits intent, meters work and retains real results.
//! Export/checker integrity does not turn an estimated PDE result into a bound.

use std::fmt::Write as _;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

use fs_blake3::{ContentHash, hash_bytes, hash_domain};
use fs_exec::CancelGate;
use fs_ledger::{EdgeRole, FiveExplicits, Ledger, LedgerError, OpOutcome};
use fs_marquee::study::{
    PlateWithHoles, StudyAdvance, StudyConfig, StudyRunner, TemperatureMap, ThermalSource,
};
use fs_package::{Claim, EvidencePackage, Provenance};
use fs_project::study::{StudySpec, parse_study_strict, print_study_sexpr};
use fs_session::{CapabilityToken, Charge, Enforcement, Governor, SessionId};

use super::{
    STUDY_OP_END_T, STUDY_OP_START_T, record_study_wall_s, resolve_study_wall_s,
    retained_study_receipts,
};
use crate::cli_output::figure;
use crate::json_read::JsonValue;
use crate::{
    CommandOutput, Diagnostic, MAX_PROJECT_BYTES, OutputMode, exit, push_json_string, refusal,
};

pub const STUDY_RUN_RECEIPT_SCHEMA: &str = "frankensim.cli.study-run-receipt.v1";
const RECEIPT_KIND: &str = "study-run-receipt";
const MAX_ARTIFACT_BYTES: u64 = 16 * 1024 * 1024;
const DRIVER: &str = "normalized-thermal-study-v1";
const NO_CLAIM: &str = "Normalized scalar Poisson compliance; fixed centers and circular hole radii. Estimated DWR and algebraic terms, no guaranteed error bound, elasticity, free-boundary topology, KKT or optimality claim. Memory is an admission estimate, not measured peak RSS. Cancellation and wall budgets are checked at numerical phase boundaries, not inside individual assembly, linear-solve or DWR kernels. The checker proves package structure only.";

type Result<T> = std::result::Result<T, Failure>;
#[derive(Debug)]
struct Failure {
    code: &'static str,
    message: String,
    exit: u8,
}
impl From<LedgerError> for Failure {
    fn from(e: LedgerError) -> Self {
        fail("cli-study-ledger", e.to_string())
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
const UNKNOWN_RUN: &str = "cli-study-unknown-run";
fn failure_output(command: &'static str, mode: OutputMode, e: Failure) -> CommandOutput {
    refusal(
        mode,
        e.exit,
        &Diagnostic::new(
            command,
            e.code,
            e.message,
            if e.code == UNKNOWN_RUN {
                "pass the study's id together with the ledger file that it was run in"
            } else {
                "inspect the named declaration or ledger failure; use examples/marquee/thermal-2d.fsim for the supported study"
            },
        ),
        None,
    )
}

struct Admitted {
    spec: StudySpec,
    source: String,
    id: ContentHash,
    config: StudyConfig,
    initial: StudyRunner,
    wall_s: f64,
    memory_bytes: u64,
}
fn admit(source: &str, json: bool) -> Result<Admitted> {
    let spec = parse_study_strict(source, json).map_err(|e| fail(e.code, e.detail))?;
    if let Some(v) = spec.validate().first() {
        return Err(fail(v.code, &v.what));
    }
    if spec.versions.as_ref().expect("validated versions").schema != fs_project::STUDY_FSIM_VERSION
    {
        return Err(fail(
            "cli-study-version",
            "versions.schema must match the admitted study syntax version",
        ));
    }
    let physics = spec.physics.as_ref().expect("validated physics");
    let domain = spec.domain.as_ref().expect("validated domain");
    let scenario = spec.scenario.as_ref().expect("validated scenario");
    let objective = spec.objective.as_ref().expect("validated objective");
    let opt = spec.optimizer.as_ref().expect("validated optimizer");
    let budgets = spec.budgets.as_ref().expect("validated budgets");
    if physics.physics_type != "thermal-poisson-2d-normalized" {
        return Err(fail(
            "cli-study-physics-unavailable",
            "only thermal-poisson-2d-normalized is implemented; elasticity/topology remains q61wp.16",
        ));
    }
    let heat = match (scenario.load_region.as_str(), scenario.affine_source) {
        ("domain-unit-source", None) => ThermalSource::UNIT,
        ("domain-affine-source", Some([constant, x_slope, y_slope])) => ThermalSource {
            constant,
            x_slope,
            y_slope,
        },
        _ => {
            return Err(fail(
                "cli-study-model",
                "declare domain-unit-source or domain-affine-source with three heat coefficients",
            ));
        }
    };
    if domain.domain_type != "sdf-plate-with-holes"
        || domain.bounds != ([0.0, 0.0], [1.0, 1.0])
        || scenario.fixed_boundary != "all-boundaries-zero"
        || objective.objective_type != "compliance"
        || objective.sense != "minimize"
        || objective.unit != "1"
        || spec.units.as_ref().expect("units").storage != "normalized"
        || opt.optimizer_type != "projected-gradient"
    {
        return Err(fail(
            "cli-study-model",
            "declare the normalized unit plate, zero temperature on all boundaries, dimensionless compliance and projected-gradient optimizer",
        ));
    }
    let caps = spec.capabilities.as_ref().expect("capabilities");
    if caps.len() != 3
        || ![
            "optimization.thermal-radii",
            "geometry.sdf",
            "physics.cutfem",
        ]
        .iter()
        .all(|cap| caps.iter().any(|c| c == cap))
    {
        return Err(fail(
            "cli-study-capability",
            "required capabilities are optimization.thermal-radii, geometry.sdf and physics.cutfem",
        ));
    }
    let metadata = spec.metadata.as_ref().expect("metadata");
    if metadata.decision_gate != fs_project::DecisionGate::ScopingEstimate
        || metadata.consequence != fs_project::ConsequenceClass::Advisory
    {
        return Err(fail(
            "cli-study-decision",
            "this estimated study supports advisory scoping only",
        ));
    }
    let wall = budgets
        .wall_time
        .as_ref()
        .ok_or_else(|| fail("cli-study-budget", "wall time must be explicit"))?;
    let memory_bytes = budgets
        .memory_bytes
        .ok_or_else(|| fail("cli-study-budget", "memory must be explicit"))?;
    let max_iterations = budgets
        .max_iterations
        .ok_or_else(|| fail("cli-study-budget", "max-iterations must be explicit"))?;
    if !wall.value.is_finite()
        || wall.value <= 0.0
        || wall.dims != fs_qty::Dims([0, 0, 1, 0, 0, 0])
        || max_iterations == 0
        || max_iterations > 256
        || opt.steps > 256
        || domain.initial_holes.len() > 32
        || physics.mesh_level > 5
        || memory_bytes < 128 * 1024 * 1024
    {
        return Err(fail(
            "cli-study-budget",
            "supported envelope: positive wall seconds, 128 MiB memory admission, at most 256 iterations, 32 holes and mesh level 5",
        ));
    }
    let config = StudyConfig {
        level: physics.mesh_level,
        steps: opt.steps,
        step_size: opt.step_size,
        area_target: spec
            .constraints
            .as_ref()
            .expect("constraints")
            .volume_fraction,
        r_min: opt.r_min,
        r_max: opt.r_max,
    };
    let canonical = print_study_sexpr(&spec);
    let identity = format!(
        "{DRIVER}\n{}\n{canonical}",
        hash_bytes(include_bytes!("../../../constellation.lock")).to_hex()
    );
    let id = hash_domain(
        "org.frankensim.cli.normalized-thermal-study.v1",
        identity.as_bytes(),
    );
    let wall_s = wall.value;
    // Admission includes the actual projection, so no invalid layout creates a ledger.
    let mut initial = StudyRunner::new_with_source(design(&spec), config.clone(), heat)
        .map_err(|e| fail("cli-study-geometry", e.to_string()))?;
    initial
        .enable_temperature_map()
        .map_err(|e| fail("cli-study-model", e.to_string()))?;
    Ok(Admitted {
        spec,
        source: canonical,
        id,
        config,
        initial,
        wall_s,
        memory_bytes,
    })
}
fn design(spec: &StudySpec) -> PlateWithHoles {
    let holes = &spec.domain.as_ref().expect("admitted domain").initial_holes;
    PlateWithHoles {
        centers: holes.iter().map(|h| h.center).collect(),
        radii: holes.iter().map(|h| h.radius).collect(),
    }
}
fn budget(value: Option<&str>) -> Result<Option<usize>> {
    value
        .map(|v| {
            v.parse::<usize>()
                .ok()
                .filter(|n| *n > 0 && *n <= 256)
                .ok_or_else(|| {
                    fail(
                        "cli-study-budget-override",
                        "--budget must be an integer in 1..=256",
                    )
                })
        })
        .transpose()
}
fn ir(id: ContentHash, ordinal: usize) -> String {
    format!(
        "{{\"driver\":{DRIVER:?},\"study_id\":\"{}\",\"ordinal\":{ordinal},\"units\":\"1\"}}",
        id.to_hex()
    )
}

#[derive(Debug)]
struct Outcome {
    pointer: String,
    receipt: String,
    status: &'static str,
}

/// The objective at the start and at the end of a run, read back from the steps that it stored.
#[derive(Debug)]
struct Found {
    first: f64,
    last: f64,
    /// The estimated error of `last`: the DWR estimate and the algebraic one.
    error: f64,
    steps: usize,
    /// How many of the steps moved the shape. The search rejects a step that does not lower the objective.
    accepted: usize,
    ledger: String,
}

impl Found {
    /// `None` for a run that stopped before its first step.
    fn read(ledger: &Ledger, path: &Path, receipt: &str) -> Option<Self> {
        let receipt = JsonValue::parse(receipt).ok()?;
        let steps = linked(ledger, &receipt, "iterations", "study-iterations").ok()?;
        let steps = JsonValue::parse(std::str::from_utf8(&steps).ok()?).ok()?;
        let steps = steps.get("iterations")?.as_array()?;
        let last = steps.last()?;
        Some(Self {
            first: steps.first()?.f64_field("compliance")?,
            last: last.f64_field("accepted_compliance")?,
            error: last.f64_field("accepted_dwr_estimate")?.abs()
                + last.f64_field("accepted_cert_algebraic")?.abs(),
            steps: steps.len(),
            accepted: steps
                .iter()
                .filter(|step| step.f64_field("accepted_step").is_some_and(|s| s > 0.0))
                .count(),
            ledger: path.display().to_string(),
        })
    }

    fn text(&self, run: &str) -> String {
        if self.accepted == 0 {
            return format!(
                "result\n  compliance (normalized, no unit): {}, with an estimated error of {}\n  no better shape was found in {} steps, so this is the shape that the search started from\n  the shape: frankensim report {run} {}\n",
                figure(self.last),
                figure(self.error),
                self.steps,
                self.ledger
            );
        }
        let change = (self.last - self.first).abs();
        format!(
            "result\n  compliance (normalized, no unit): {} at the start, {} after {} steps\n  the change is {}, {} than the estimated error of the last value, {}\n  the shape: frankensim report {run} {}\n",
            figure(self.first),
            figure(self.last),
            self.steps,
            figure(change),
            if change < self.error {
                "smaller"
            } else {
                "not smaller"
            },
            figure(self.error),
            self.ledger
        )
    }

    fn json(&self) -> String {
        format!(
            ",\"objective\":{{\"name\":\"compliance\",\"unit\":\"1\",\"first\":{:?},\"last\":{:?},\"estimated_error\":{:?},\"steps\":{},\"accepted_steps\":{}}}",
            self.first, self.last, self.error, self.steps, self.accepted
        )
    }
}

fn render_output((out, found): (Outcome, Option<Found>), mode: OutputMode) -> CommandOutput {
    let exit_code = match out.status {
        "completed" => exit::SUCCESS,
        "cancelled" => exit::CANCELLED,
        _ => exit::BUDGET,
    };
    let stdout = match mode {
        OutputMode::Json => format!(
            "{{\"command\":\"study\",\"status\":{0:?},\"run_id\":{1:?},\"run\":{1:?},\"receipt\":{2}{3}}}\n",
            out.status,
            out.pointer,
            out.receipt,
            found.as_ref().map_or_else(String::new, Found::json)
        ),
        OutputMode::Text => format!(
            "command=study\nstatus={}\nrun={}\nauthority=estimated\n{}",
            out.status,
            out.pointer,
            found
                .as_ref()
                .map_or_else(String::new, |found| found.text(&out.pointer))
        ),
    };
    CommandOutput {
        exit_code,
        stdout,
        stderr: String::new(),
    }
}

/// Own the same admitted physical model used by the ordinary study command.
pub(super) struct PreparedStudy(Admitted);

impl PreparedStudy {
    pub(super) fn parse(source: &str) -> std::result::Result<Self, String> {
        admit(source, false)
            .map(Self)
            .map_err(|error| format!("{}: {}", error.code, error.message))
    }

    pub(super) fn source(&self) -> &str {
        &self.0.source
    }

    pub(super) fn budget_limits(&self) -> (f64, u64) {
        (self.0.wall_s, self.0.memory_bytes)
    }

    pub(super) fn seed(&self) -> u64 {
        self.0.spec.seeds.as_ref().expect("admitted seed").root
    }

    pub(super) fn check_budget(&self, text: Option<&str>) -> std::result::Result<(), String> {
        budget(text)
            .map(|_| ())
            .map_err(|error| format!("{}: {}", error.code, error.message))
    }

    pub(super) fn run(
        &self,
        ledger_path: &Path,
        override_text: Option<&str>,
        mode: OutputMode,
    ) -> CommandOutput {
        match budget(override_text).and_then(|cap| start(&self.0, ledger_path, cap)) {
            Ok(out) => render_output(out, mode),
            Err(error) => failure_output("study", mode, error),
        }
    }
}

fn start(
    admitted: &Admitted,
    ledger_path: &Path,
    cap: Option<usize>,
) -> Result<(Outcome, Option<Found>)> {
    let ledger = Ledger::open(
        ledger_path
            .to_str()
            .ok_or_else(|| fail("cli-study-ledger-path", "ledger path is not UTF-8"))?,
    )?;
    let start = Instant::now();
    let out = drive(
        admitted,
        &ledger,
        cap,
        &CancelGate::new(),
        &|| start.elapsed().as_secs_f64(),
        None,
    )?;
    let found = Found::read(&ledger, ledger_path, &out.receipt);
    Ok((out, found))
}

pub(crate) fn study_path(
    path: &Path,
    ledger_path: &Path,
    override_text: Option<&str>,
    mode: OutputMode,
) -> CommandOutput {
    let result = (|| {
        let cap = budget(override_text)?;
        let json = match path.extension().and_then(|s| s.to_str()) {
            Some("fsim") => false,
            Some("json") => true,
            _ => {
                return Err(fail(
                    "cli-study-format",
                    "study inputs require .fsim or .json",
                ));
            }
        };
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .and_then(|f| f.take(MAX_PROJECT_BYTES + 1).read_to_end(&mut bytes))
            .map_err(|e| Failure {
                code: "cli-study-read",
                message: e.to_string(),
                exit: exit::INPUT,
            })?;
        if bytes.len() as u64 > MAX_PROJECT_BYTES {
            return Err(Failure {
                code: "cli-study-size",
                message: "study exceeds 16 MiB".into(),
                exit: exit::INPUT,
            });
        }
        let text = std::str::from_utf8(&bytes).map_err(|e| Failure {
            code: "cli-study-utf8",
            message: e.to_string(),
            exit: exit::INPUT,
        })?;
        let admitted = admit(text, json)?;
        start(&admitted, ledger_path, cap)
    })();
    match result {
        Ok(out) => render_output(out, mode),
        Err(e) => failure_output("study", mode, e),
    }
}

fn find_completed_run(a: &Admitted, ledger: &Ledger) -> Result<Option<Outcome>> {
    for hash in retained_study_receipts(ledger, a.id, RECEIPT_KIND)? {
        let pointer = format!("study-{}", hash.to_hex());
        if let Ok(loaded) = load(ledger, &pointer)
            && resolve_study_wall_s(ledger, &loaded.hash, &loaded.value).is_ok()
            && loaded.value.str_field("status") == Some("completed")
            && integer(&loaded.value, "iterations_completed").ok() == Some(a.config.steps)
        {
            return Ok(Some(Outcome {
                pointer,
                receipt: loaded.bytes,
                status: "completed",
            }));
        }
    }
    Ok(None)
}

fn drive(
    a: &Admitted,
    ledger: &Ledger,
    cap: Option<usize>,
    gate: &CancelGate,
    clock: &dyn Fn() -> f64,
    prior: Option<&Loaded>,
) -> Result<Outcome> {
    if gate.is_requested() {
        return Err(Failure {
            code: "cli-study-cancelled",
            message: "cancelled before publication".into(),
            exit: exit::CANCELLED,
        });
    }
    if ledger.in_transaction() {
        return Err(fail(
            "cli-study-transaction",
            "study requires its own ledger transaction",
        ));
    }
    if prior.is_none()
        && cap.is_none()
        && let Some(retained) = find_completed_run(a, ledger)?
    {
        return Ok(retained);
    }
    let mut runner = a.initial.clone();
    let mut used_wall = 0.0;
    let mut last_observed_clock = 0.0;
    let mut predecessor = None;
    if let Some(old) = prior {
        if old.value.str_field("study_id") != Some(a.id.to_hex().as_str()) {
            return Err(fail(
                "cli-study-resume-identity",
                "retained study identity changed",
            ));
        }
        let count = integer(&old.value, "iterations_completed")?;
        if count > a.config.steps {
            return Err(fail(
                "cli-study-resume-identity",
                "retained iteration count exceeds requested steps",
            ));
        }
        used_wall = resolve_study_wall_s(ledger, &old.hash, &old.value)
            .map_err(|msg| fail("cli-study-resume-budget", msg))?;
        let checkpoint = format!("study-{}", old.hash.to_hex());
        if used_wall >= a.wall_s {
            return Err(Failure {
                code: "cli-study-resume-budget",
                message: format!(
                    "retained wall consumption already exhausts the study budget; no publication; retained checkpoint: {checkpoint}"
                ),
                exit: exit::BUDGET,
            });
        }
        for _ in 0..count {
            let mut stopped = None;
            runner
                .advance_controlled(|| {
                    if gate.is_requested() {
                        stopped = Some(Failure {
                            code: "cli-study-cancelled",
                            message: format!("cancelled while replaying retained prefix; no publication; retained checkpoint: {checkpoint}"),
                            exit: exit::CANCELLED,
                        });
                        return false;
                    }
                    let now = clock();
                    if !now.is_finite() || now < last_observed_clock {
                        stopped = Some(fail(
                            "cli-study-clock",
                            format!("replay clock must be finite and monotonic; retained checkpoint: {checkpoint}"),
                        ));
                        return false;
                    }
                    last_observed_clock = now;
                    if gate.is_requested() {
                        stopped = Some(Failure {
                            code: "cli-study-cancelled",
                            message: format!("cancelled while replaying retained prefix; no publication; retained checkpoint: {checkpoint}"),
                            exit: exit::CANCELLED,
                        });
                        return false;
                    }
                    if now >= a.wall_s - used_wall {
                        stopped = Some(Failure {
                            code: "cli-study-resume-budget",
                            message: format!("wall budget exhausted during prefix replay; retained checkpoint: {checkpoint}"),
                            exit: exit::BUDGET,
                        });
                        return false;
                    }
                    true
                })
                .map_err(|e| fail("cli-study-replay", format!("{e}; retained checkpoint: {checkpoint}")))?;
            if let Some(e) = stopped {
                return Err(e);
            }
        }
        if old.value.str_field("trace_hash") != Some(runner.report().trace_hash.as_str()) {
            return Err(fail(
                "cli-study-replay",
                "replayed prefix does not reproduce the retained trace",
            ));
        }
        predecessor = Some(old.hash);
    }
    let governor = Governor::new();
    let mut session_bytes = [0; 8];
    session_bytes.copy_from_slice(&a.id.as_bytes()[..8]);
    let session = SessionId(u64::from_le_bytes(session_bytes));
    let token = CapabilityToken {
        session,
        ops: vec!["optimization.thermal-radii".into()],
        core_s: a.wall_s,
        mem_bytes: a.memory_bytes,
        wall_s: a.wall_s,
        cores: 1,
        ledger_scope: a.id.to_hex(),
    };
    let open = governor
        .session_open_id(session, "study-open")
        .map_err(|e| fail("cli-study-session", e.to_string()))?;
    governor
        .open_session_declared(open, token)
        .map_err(|e| fail("cli-study-session", e.to_string()))?;
    let charge = |ordinal: usize, seconds: f64| -> Result<bool> {
        let key = governor
            .meter_report_id(session, &format!("study-meter-{ordinal}"))
            .map_err(|e| fail("cli-study-session", e.to_string()))?;
        let receipt = governor
            .charge(
                key,
                Charge {
                    core_s: seconds,
                    wall_s: seconds,
                    mem_peak_bytes: 0,
                },
            )
            .map_err(|e| fail("cli-study-session", e.to_string()))?;
        Ok(!matches!(receipt.enforcement(), Enforcement::Ok))
    };
    let start_count = runner.iterations().len();
    let limit = a
        .spec
        .budgets
        .as_ref()
        .and_then(|b| b.max_iterations)
        .expect("admitted budget")
        .min(a.config.steps);
    let mut previous_clock = 0.0;
    // A phase can be interrupted without completing an iteration. Meter IDs
    // therefore identify observations, not iteration numbers.
    let mut meter_ordinal = 0usize;
    let mut exhausted = charge(meter_ordinal, used_wall)?;
    let mut poll = || -> Result<(f64, Option<&'static str>)> {
        let now = clock();
        if !now.is_finite() || now < last_observed_clock {
            return Err(fail(
                "cli-study-clock",
                "study clock must be finite and monotonic",
            ));
        }
        last_observed_clock = now;
        let delta = now - previous_clock;
        previous_clock = now;
        let next_wall = used_wall + delta;
        if !next_wall.is_finite() {
            return Err(fail(
                "cli-study-clock",
                "accumulated wall charge overflowed",
            ));
        }
        used_wall = next_wall;
        meter_ordinal += 1;
        exhausted |= charge(meter_ordinal, delta)?;
        let stop = if gate.is_requested() {
            Some("cancelled")
        } else if exhausted || used_wall >= a.wall_s {
            Some("budget-exhausted")
        } else {
            None
        };
        Ok((used_wall, stop))
    };
    loop {
        let (wall_s, stop) = poll()?;
        let n = runner.iterations().len();
        let status = if let Some(reason) = stop {
            reason
        } else if n == a.config.steps {
            "completed"
        } else if n >= limit || cap.is_some_and(|c| n - start_count >= c) {
            "budget-exhausted"
        } else {
            "running"
        };
        let out = persist(a, ledger, &runner, status, wall_s, predecessor)?;
        predecessor = ContentHash::from_hex(out.pointer.trim_start_matches("study-"));
        if status != "running" {
            return Ok(out);
        }
        let mut stopped = None;
        let mut polling_failure = None;
        let advanced = runner
            .advance_controlled(|| match poll() {
                Ok((_, None)) => true,
                Ok((wall, Some(reason))) => {
                    stopped = Some((wall, reason));
                    false
                }
                Err(e) => {
                    polling_failure = Some(e);
                    false
                }
            })
            .map_err(|e| {
                fail(
                    "cli-study-solve",
                    format!("{e}; last durable checkpoint: {}", out.pointer),
                )
            })?;
        if let Some(mut e) = polling_failure {
            let _ = write!(e.message, "; last durable checkpoint: {}", out.pointer);
            return Err(e);
        }
        if advanced == StudyAdvance::Interrupted {
            let (wall, reason) = stopped.ok_or_else(|| {
                fail(
                    "cli-study-control",
                    "interrupted study has no terminal reason",
                )
            })?;
            // The runner retained its previous accepted state. Publish that
            // state with the real terminal reason and charge, not a partial step.
            return persist(a, ledger, &runner, reason, wall, predecessor);
        }
    }
}

/// Both projections use the same accepted samples. The first maximum in
/// bottom-up raster order wins ties. No interpolation across holes.
fn temperature_view(field: Option<&TemperatureMap>) -> (String, String) {
    let Some(field) = field else {
        return ("null".into(), String::new());
    };
    let n = field.side;
    let mut peak = None;
    let mut low = f64::INFINITY;
    let mut values = String::new();
    for (i, sample) in field.samples.iter().enumerate() {
        if i > 0 {
            values.push(',');
        }
        if let Some(v) = *sample {
            low = low.min(v);
            if peak.is_none_or(|(_, old)| v > old) {
                peak = Some((i as u32, v));
            }
            let _ = write!(values, "{v:.17e}");
        } else {
            values.push_str("null");
        }
    }
    let json = |maximum: &str| {
        format!(
            "{{\"side\":{n},\"units\":\"normalized\",\"sampling\":\"cell-centers\",\"order\":\"row-major-y-up\",\"samples\":[{values}],\"sampled_max\":{maximum}}}"
        )
    };
    let Some((index, high)) = peak else {
        return (
            json("null"),
            "<p>No sample center lies in the plate material.</p>".into(),
        );
    };
    let side = f64::from(n);
    let x = (f64::from(index % n) + 0.5) / side;
    let y = (f64::from(index / n) + 0.5) / side;
    let maximum = format!("{{\"x\":{x},\"y\":{y},\"value\":{high:.17e}}}");
    let colors = [
        "#440154", "#482878", "#3e4989", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6ece58",
        "#b5de2b", "#fde725",
    ];
    let mut cells = String::new();
    for (i, sample) in field.samples.iter().enumerate() {
        let Some(v) = *sample else { continue };
        let col = i as u32 % n;
        let row = i as u32 / n;
        let fraction = if high > low {
            (v - low) / (high - low)
        } else {
            0.0
        };
        let color = colors[((fraction * colors.len() as f64) as usize).min(colors.len() - 1)];
        let _ = write!(
            cells,
            "<rect x=\"{col}\" y=\"{}\" width=\"1\" height=\"1\" fill=\"{color}\"><title>x = {}, y = {}, u = {v:.8e}</title></rect>",
            n - 1 - row,
            (f64::from(col) + 0.5) / side,
            (f64::from(row) + 0.5) / side,
        );
    }
    let html = format!(
        "<figure style=\"width:min(100%,320px);margin:0\"><svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {n} {n}\" width=\"100%\" role=\"img\" aria-label=\"Normalized temperature on the accepted plate\" shape-rendering=\"crispEdges\"><rect width=\"{n}\" height=\"{n}\" fill=\"white\"/>{cells}</svg>\
         <figcaption><div style=\"height:.75rem;background:linear-gradient(to right,{})\"></div>\
         <div style=\"display:flex;justify-content:space-between\"><span>{low:.5e}</span><span>{high:.5e}</span></div>\
         Normalized temperature at {n} × {n} cell centers. White marks cooling holes. The highest sample is {high:.5e} at ({x}, {y}). The continuous peak may differ.</figcaption></figure>",
        colors.join(",")
    );
    (json(&maximum), html)
}

fn persist(
    a: &Admitted,
    ledger: &Ledger,
    runner: &StudyRunner,
    status: &'static str,
    wall_s: f64,
    predecessor: Option<ContentHash>,
) -> Result<Outcome> {
    let report = runner.report();
    let n = report.iterations.len();
    let mut rows = format!(
        "{{\"schema\":\"thermal-study-iterations-v1\",\"study_id\":\"{}\",\"iterations\":[",
        a.id.to_hex()
    );
    for (index, row) in report.iterations.iter().enumerate() {
        if index > 0 {
            rows.push(',');
        }
        rows.push_str(row.jsonl_row().trim());
    }
    rows.push_str("]}");
    let design_json = format!(
        "{{\"model\":\"unit-plate-circular-holes\",\"centers\":{:?},\"radii\":{:?},\"area\":{:.17e}}}",
        report.design.centers,
        report.design.radii,
        report.design.area()
    );
    let mut package = EvidencePackage::new(Provenance::new(
        format!("fs-cli/{}+{DRIVER}", env!("CARGO_PKG_VERSION")),
        hash_bytes(include_bytes!("../../../constellation.lock")).to_hex(),
    ));
    let final_compliance = report.iterations.last().map_or("null".to_string(), |r| {
        format!("{:.17e}", r.accepted_compliance)
    });
    if let Some(last) = report.iterations.last() {
        package = package.with_claim(Claim::estimated("thermal.accepted-compliance",
            format!("Accepted normalized compliance {} after {} transitions; source {}; trace {}; status {}. {}", final_compliance, n, a.id.to_hex(), report.trace_hash, status, NO_CLAIM),
            "fs-marquee/dwr-plus-algebraic", last.accepted_cert_dwr + last.accepted_cert_algebraic));
    }
    let package_json = package
        .to_json()
        .map_err(|e| fail("cli-study-package", e.to_string()))?;
    let checked = fs_checker::check(&package);
    if !checked.passed() {
        return Err(fail(
            "cli-study-package",
            format!(
                "checker refused the produced package: {:?}",
                checked.findings()
            ),
        ));
    }
    let affine = a
        .spec
        .scenario
        .as_ref()
        .expect("admitted scenario")
        .affine_source;
    let heat_json = affine.map_or_else(String::new, |v| format!("\"affine_source\":{v:?},"));
    let (field_json, field_html) = temperature_view(runner.temperature_map());
    let summary = format!(
        "{{\"study_id\":\"{}\",\"status\":{status:?},\"iterations_completed\":{n},\"target_iterations\":{},{heat_json}\"temperature_field\":{field_json},\"final_compliance\":{final_compliance},\"final_area\":{:.17e},\"trace_hash\":\"{}\",\"authority\":\"Estimated\",\"no_claim\":{}}}",
        a.id.to_hex(),
        a.config.steps,
        report.design.area(),
        report.trace_hash,
        quoted(NO_CLAIM)
    );
    let mut table = String::new();
    let mut points = String::new();
    let mut holes = String::new();
    for (center, radius) in report.design.centers.iter().zip(&report.design.radii) {
        let _ = write!(
            holes,
            "<circle cx=\"{}\" cy=\"{}\" r=\"{}\" fill=\"white\"/>",
            center[0],
            1.0 - center[1],
            radius
        );
    }
    let heat_html = affine.map_or_else(String::new, |[c, a, b]| {
        format!("<p>Normalized heat source f(x,y) = {c} + ({a})x + ({b})y.</p>")
    });
    let geometry_svg = format!(
        "{heat_html}<div style=\"display:flex;flex-wrap:wrap;gap:1rem;align-items:start\"><figure style=\"width:min(100%,320px);margin:0\"><svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 1 1\" width=\"100%\" role=\"img\" aria-label=\"Final accepted cooling-hole geometry\"><rect width=\"1\" height=\"1\" fill=\"#2563eb\"/>{holes}</svg><figcaption>Accepted geometry in normalized coordinates. White circles are cooling holes.</figcaption></figure>{field_html}</div>"
    );
    let scale = report
        .iterations
        .first()
        .map_or(1.0, |r| r.compliance.abs().max(f64::MIN_POSITIVE));
    for (i, r) in report.iterations.iter().enumerate() {
        let _ = writeln!(
            table,
            "<tr><td>{}</td><td>{:.8e}</td><td>{:.5e}</td><td>{:.5e}</td><td>{}</td><td>Estimated</td></tr>",
            i + 1,
            r.accepted_compliance,
            r.accepted_cert_dwr,
            r.accepted_cert_algebraic,
            r.backtracks
        );
        let _ = write!(
            points,
            "{},{} ",
            20.0 + 560.0 * i as f64 / n.max(1) as f64,
            180.0 - 160.0 * r.accepted_compliance / scale
        );
    }
    let html = format!(
        "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\"><title>Thermal radius study</title><body><h1>Normalized thermal radius study</h1><p>Status: {status}. {n}/{} iterations. Estimated.</p><p>{NO_CLAIM}</p><p>Accepted compliance: {final_compliance}; material area: {:.8}; target: {:.8}.</p>{geometry_svg}<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 600 200\" role=\"img\" aria-label=\"Accepted normalized compliance by iteration\"><polyline fill=\"none\" stroke=\"#2563eb\" points=\"{points}\"/></svg><table><tr><th>Iteration</th><th>Accepted compliance</th><th>DWR estimate</th><th>Algebraic estimate</th><th>Backtracks</th><th>Authority</th></tr>{table}</table><p>Trace: {}</p></body></html>",
        a.config.steps,
        report.design.area(),
        a.config.area_target,
        report.trace_hash
    );
    let versions = format!(
        "{{\"driver\":{DRIVER:?},\"crate\":{:?},\"constellation_lock\":\"{}\"}}",
        env!("CARGO_PKG_VERSION"),
        hash_bytes(include_bytes!("../../../constellation.lock")).to_hex()
    );
    let budget_json = format!(
        "{{\"wall_s\":{},\"memory_bytes\":{},\"max_iterations\":{}}}",
        a.wall_s,
        a.memory_bytes,
        a.spec
            .budgets
            .as_ref()
            .and_then(|b| b.max_iterations)
            .expect("budget")
    );
    let seed = a.spec.seeds.as_ref().expect("seed").root.to_le_bytes();
    ledger.begin_write()?;
    let result = (|| -> Result<(Outcome, bool)> {
        let op = ledger.begin_op(Some(a.id.as_bytes()), &ir(a.id, n), &FiveExplicits { seed: &seed, versions: &versions, budget: &budget_json, capability: "{\"ops\":[\"optimization.thermal-radii\",\"geometry.sdf\",\"physics.cutfem\"]}" }, STUDY_OP_START_T)?;
        if let Some(previous) = predecessor {
            ledger.link(op, &previous, EdgeRole::In)?;
        }
        let source = ledger.put_artifact("study-source", a.source.as_bytes(), None)?;
        ledger.link(op, &source.hash, EdgeRole::In)?;
        let mut refs = String::new();
        for (name, kind, bytes) in [
            ("iterations", "study-iterations", rows.as_bytes()),
            ("design", "study-design", design_json.as_bytes()),
            ("report_html", "study-report-html", html.as_bytes()),
            ("report_json", "study-report-json", summary.as_bytes()),
            ("package", "study-package", package_json.as_bytes()),
        ] {
            let artifact = ledger.put_artifact(kind, bytes, None)?;
            ledger.link(op, &artifact.hash, EdgeRole::Out)?;
            let _ = write!(refs, ",{name:?}:\"{}\"", artifact.hash.to_hex());
        }
        let receipt = format!(
            "{{\"schema\":{STUDY_RUN_RECEIPT_SCHEMA:?},\"study_id\":\"{}\",\"status\":{status:?},\"source\":\"{}\",\"iterations_completed\":{n},\"target_iterations\":{},\"trace_hash\":\"{}\",\"predecessor\":{},\"stages\":[\"study-admit\",{},\"study-report\",\"study-package\"]{refs}}}",
            a.id.to_hex(),
            source.hash.to_hex(),
            a.config.steps,
            report.trace_hash,
            predecessor.map_or("null".into(), |h| quoted(&h.to_hex())),
            if n == 0 {
                "\"study-optimize-not-started\""
            } else {
                "\"study-optimize\""
            }
        );
        let hash = hash_bytes(receipt.as_bytes());
        let held = ledger.artifact_output_seal(&hash)?.is_some();
        if !held {
            let artifact = ledger.put_artifact(RECEIPT_KIND, receipt.as_bytes(), None)?;
            ledger.link(op, &artifact.hash, EdgeRole::Out)?;
            ledger.seal_artifact_output(&artifact.hash, op)?;
            record_study_wall_s(ledger, op, wall_s)?;
            ledger.finish_op(op, OpOutcome::Ok, None, STUDY_OP_END_T)?;
        }
        let out = Outcome {
            pointer: format!("study-{}", hash.to_hex()),
            receipt,
            status,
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
        Ok((out, false)) => {
            if let Err(e) = ledger.commit() {
                return match ledger.rollback() {
                    Ok(()) => Err(e.into()),
                    Err(r) => Err(fail(
                        "cli-study-ledger",
                        format!("commit failed: {e}; rollback also failed: {r}"),
                    )),
                };
            }
            Ok(out)
        }
        Err(e) => {
            let rollback = ledger.rollback();
            match rollback {
                Ok(()) => Err(e),
                Err(r) => Err(fail(
                    "cli-study-ledger",
                    format!("{}; rollback also failed: {r}", e.message),
                )),
            }
        }
    }
}

struct Loaded {
    hash: ContentHash,
    value: JsonValue,
    bytes: String,
}
fn integer(value: &JsonValue, key: &str) -> Result<usize> {
    value
        .get(key)
        .and_then(JsonValue::number_raw)
        .and_then(|s| s.parse::<usize>().ok())
        .ok_or_else(|| fail("cli-study-receipt", format!("invalid {key}")))
}
fn artifact(ledger: &Ledger, hash: ContentHash, kind: &str) -> Result<Vec<u8>> {
    let info = ledger
        .artifact_info(&hash)?
        .ok_or_else(|| fail("cli-study-artifact", "missing study artifact"))?;
    if info.kind != kind {
        return Err(fail(
            "cli-study-artifact",
            format!("expected {kind}, found {}", info.kind),
        ));
    }
    ledger
        .get_artifact_bounded(&hash, MAX_ARTIFACT_BYTES)?
        .ok_or_else(|| fail("cli-study-artifact", "missing study bytes"))
}
fn linked(ledger: &Ledger, value: &JsonValue, key: &str, kind: &str) -> Result<Vec<u8>> {
    let hash = value
        .str_field(key)
        .and_then(ContentHash::from_hex)
        .ok_or_else(|| fail("cli-study-receipt", format!("missing {key} hash")))?;
    artifact(ledger, hash, kind)
}
fn load(ledger: &Ledger, pointer: &str) -> Result<Loaded> {
    let hash = pointer
        .strip_prefix("study-")
        .and_then(ContentHash::from_hex)
        .ok_or_else(|| {
            fail(
                "cli-study-run-id",
                "expected study- followed by a 64-digit receipt hash",
            )
        })?;
    // A study that no other kind claims comes here, also one that this ledger never held.
    if ledger.artifact_info(&hash)?.is_none() {
        return Err(fail(
            UNKNOWN_RUN,
            format!("no study `{pointer}` is in this ledger"),
        ));
    }
    let bytes = artifact(ledger, hash, RECEIPT_KIND)?;
    let text = std::str::from_utf8(&bytes).map_err(|e| fail("cli-study-receipt", e.to_string()))?;
    let value = JsonValue::parse(text).map_err(|e| fail("cli-study-receipt", e.to_string()))?;
    if value.str_field("schema") != Some(STUDY_RUN_RECEIPT_SCHEMA) {
        return Err(fail("cli-study-receipt", "unsupported study receipt"));
    }
    let study_id = value
        .str_field("study_id")
        .and_then(ContentHash::from_hex)
        .ok_or_else(|| fail("cli-study-receipt", "missing study identity"))?;
    let ordinal = integer(&value, "iterations_completed")?;
    let producer = ledger
        .artifact_output_seal(&hash)?
        .ok_or_else(|| fail("cli-study-receipt", "unsealed study receipt"))?;
    let op = ledger
        .op(producer)?
        .ok_or_else(|| fail("cli-study-receipt", "missing producing operation"))?;
    if op.session.as_deref() != Some(study_id.as_bytes().as_slice())
        || op.ir != ir(study_id, ordinal)
        || op.outcome.as_deref() != Some("ok")
        || !ledger.edge_exists(producer, &hash, EdgeRole::Out)?
    {
        return Err(fail(
            "cli-study-receipt",
            "receipt is not bound to the completed study operation",
        ));
    }
    for (key, kind, role) in [
        ("source", "study-source", EdgeRole::In),
        ("iterations", "study-iterations", EdgeRole::Out),
        ("design", "study-design", EdgeRole::Out),
        ("report_html", "study-report-html", EdgeRole::Out),
        ("report_json", "study-report-json", EdgeRole::Out),
        ("package", "study-package", EdgeRole::Out),
    ] {
        let h = value
            .str_field(key)
            .and_then(ContentHash::from_hex)
            .ok_or_else(|| fail("cli-study-receipt", format!("missing {key}")))?;
        if !ledger.edge_exists(producer, &h, role)? {
            return Err(fail("cli-study-receipt", format!("missing {key} lineage")));
        }
        artifact(ledger, h, kind)?;
    }
    Ok(Loaded {
        hash,
        value,
        bytes: text.to_string(),
    })
}

pub(crate) fn resume_path(
    pointer: &str,
    path: &Path,
    override_text: Option<&str>,
    mode: OutputMode,
) -> CommandOutput {
    let result = (|| -> Result<_> {
        let cap = budget(override_text)?;
        if !path.is_file() {
            return Err(fail(
                "cli-study-ledger-missing",
                "resume requires an existing ledger",
            ));
        }
        let ledger = Ledger::open(
            path.to_str()
                .ok_or_else(|| fail("cli-study-ledger-path", "ledger path is not UTF-8"))?,
        )?;
        let old = load(&ledger, pointer)?;
        let source = linked(&ledger, &old.value, "source", "study-source")?;
        let text =
            std::str::from_utf8(&source).map_err(|e| fail("cli-study-receipt", e.to_string()))?;
        let a = admit(text, false)?;
        let start = Instant::now();
        let out = drive(
            &a,
            &ledger,
            cap,
            &CancelGate::new(),
            &|| start.elapsed().as_secs_f64(),
            Some(&old),
        )?;
        let found = Found::read(&ledger, path, &out.receipt);
        Ok((out, found))
    })();
    match result {
        Ok(out) => render_output(out, mode),
        Err(e) => failure_output("study", mode, e),
    }
}

pub(crate) fn export(
    command: &'static str,
    pointer: &str,
    path: Option<&Path>,
    mode: OutputMode,
) -> CommandOutput {
    let result = (|| -> Result<String> {
        let path = path.filter(|p| p.is_file()).ok_or_else(|| {
            fail(
                "cli-study-ledger-missing",
                "study export requires an existing ledger operand",
            )
        })?;
        let ledger = Ledger::open(
            path.to_str()
                .ok_or_else(|| fail("cli-study-ledger-path", "ledger path is not UTF-8"))?,
        )?;
        let loaded = load(&ledger, pointer)?;
        let dir = path.parent().unwrap_or_else(|| Path::new("."));
        let mut paths = String::new();
        let fields: &[(&str, &str, &str)] = if command == "package" {
            &[("package", "study-package", "fspkg")]
        } else {
            &[
                ("report_html", "study-report-html", "html"),
                ("report_json", "study-report-json", "json"),
                ("source", "study-source", "fsim"),
                ("design", "study-design", "design.json"),
                ("iterations", "study-iterations", "iterations.json"),
            ]
        };
        for &(key, kind, extension) in fields {
            let bytes = linked(&ledger, &loaded.value, key, kind)?;
            if key == "package" {
                let text = std::str::from_utf8(&bytes)
                    .map_err(|e| fail("cli-study-package", e.to_string()))?;
                let package = EvidencePackage::from_json(text)
                    .map_err(|e| fail("cli-study-package", e.to_string()))?;
                if !fs_checker::check(&package).passed() {
                    return Err(fail(
                        "cli-study-package",
                        "retained package failed structural verification",
                    ));
                }
            }
            let dest = dir.join(format!("{pointer}.{extension}"));
            crate::report::write_retained(&dest, &bytes)
                .map_err(|e| fail("cli-study-export", e))?;
            let _ = write!(paths, ",{key:?}:{}", quoted(&dest.to_string_lossy()));
        }
        Ok(format!(
            "{{\"command\":{command:?},\"status\":\"ok\",\"run\":{pointer:?},\"study_status\":{},\"authority\":\"projection-of-retained-estimates\",\"verification\":\"sealed-evidence\"{}{paths}}}\n",
            quoted(loaded.value.str_field("status").unwrap_or("unknown")),
            if command == "package" {
                ",\"checker\":\"pass\",\"checker_authority\":\"structural-integrity-only\""
            } else {
                ""
            }
        ))
    })();
    match result {
        Ok(mut stdout) => {
            if matches!(mode, OutputMode::Text) {
                let value = JsonValue::parse(&stdout).expect("generated export JSON");
                stdout = format!(
                    "command={command}\nstatus=ok\nrun={pointer}\nauthority=projection-of-retained-estimates\n"
                );
                for field in [
                    "study_status",
                    "report_html",
                    "report_json",
                    "source",
                    "design",
                    "iterations",
                    "package",
                    "checker",
                    "checker_authority",
                ] {
                    if let Some(value) = value.str_field(field) {
                        let _ = writeln!(stdout, "{field}={}", crate::escape_text(value));
                    }
                }
            }
            CommandOutput {
                exit_code: exit::SUCCESS,
                stdout,
                stderr: String::new(),
            }
        }
        Err(e) => failure_output(command, mode, e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const FIXTURE: &str = include_str!("../../../examples/marquee/thermal-2d.fsim");
    fn short_source() -> String {
        FIXTURE
            .replace(":steps 8", ":steps 2")
            .replace(":mesh-level 4", ":mesh-level 3")
    }
    fn scratch() -> std::path::PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "fs-cli-study-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).expect("scratch directory");
        path
    }
    fn value(out: &CommandOutput) -> JsonValue {
        JsonValue::parse(&out.stdout)
            .unwrap_or_else(|e| panic!("{e}: {} / {}", out.stdout, out.stderr))
    }
    fn cli(args: &[&str]) -> CommandOutput {
        crate::run(args.iter().map(|s| s.to_string()))
    }

    #[test]
    fn g0_executable_study_refuses_lost_declarations_and_wrong_units() {
        let admitted = admit(FIXTURE, false).expect("complete thermal declaration");
        let json = fs_project::study::print_study_json(&admitted.spec);
        assert_eq!(admit(&json, true).expect("JSON study").id, admitted.id);
        for (from, to, code) in [
            (":schema 1", ":schema 2", "cli-study-version"),
            (
                ":unit \"1\"",
                ":unit \"J\"",
                "study-objective-dimension-mismatch",
            ),
            (
                ":bounds ((0 0) (1 1))",
                ":bounds ((0 0) (2 1))",
                "study-noncanonical-declaration",
            ),
            (
                ":memory 1073741824 B",
                ":memory -1 B",
                "study-noncanonical-declaration",
            ),
            (
                ":wall-time 600 s",
                ":wall-time 600 kg",
                "study-noncanonical-declaration",
            ),
            (
                ":storage \"normalized\"",
                ":storage \"SI\"",
                "cli-study-model",
            ),
        ] {
            let bad = FIXTURE.replace(from, to);
            let e = match admit(&bad, false) {
                Err(e) => e,
                Ok(_) => panic!("admitted {to}"),
            };
            assert_eq!(e.code, code, "{}", e.message);
        }
        let bad = FIXTURE.replace("(0.7 0.5)", "(0.31 0.5)");
        assert!(matches!(
            admit(&bad, false),
            Err(Failure {
                code: "cli-study-geometry",
                ..
            })
        ));
    }

    #[test]
    fn g5_affine_heat_replays_from_ledger_and_matches_native_runner() {
        let unit = short_source();
        let source = unit.replace(
            "\"domain-unit-source\"",
            "\"domain-affine-source\" :affine-source (1 0.5 -0.25)",
        );
        let a = admit(&source, false).unwrap();
        assert_ne!(a.id, admit(&unit, false).unwrap().id);
        let json = fs_project::study::print_study_json(&a.spec);
        assert_eq!(admit(&json, true).unwrap().id, a.id);
        let mut native = StudyRunner::new_with_source(
            design(&a.spec),
            a.config.clone(),
            ThermalSource {
                constant: 1.0,
                x_slope: 0.5,
                y_slope: -0.25,
            },
        )
        .unwrap();
        native.enable_temperature_map().unwrap();
        while native.advance().unwrap() {}
        let expected = native.report();

        let ledger = Ledger::open(":memory:").unwrap();
        let gate = CancelGate::new_clock_free();
        let first = drive(&a, &ledger, Some(1), &gate, &|| 0.0, None).unwrap();
        let saved = load(&ledger, &first.pointer).unwrap();
        let bytes = linked(&ledger, &saved.value, "source", "study-source").unwrap();
        let retained = admit(std::str::from_utf8(&bytes).unwrap(), false).unwrap();
        let last = drive(&retained, &ledger, None, &gate, &|| 0.0, Some(&saved)).unwrap();
        let done = load(&ledger, &last.pointer).unwrap();
        assert_eq!(
            done.value.str_field("trace_hash"),
            Some(expected.trace_hash.as_str())
        );
        let bytes = linked(&ledger, &done.value, "report_json", "study-report-json").unwrap();
        let report = JsonValue::parse(std::str::from_utf8(&bytes).unwrap()).unwrap();
        assert_eq!(
            report.f64_field("final_compliance"),
            Some(expected.iterations[1].accepted_compliance)
        );
        let coefficients = report.get("affine_source").unwrap().as_array().unwrap();
        assert_eq!(
            coefficients
                .iter()
                .map(JsonValue::as_f64)
                .collect::<Vec<_>>(),
            [Some(1.0), Some(0.5), Some(-0.25)]
        );
        let field = report.get("temperature_field").unwrap();
        assert_eq!(field.f64_field("side"), Some(8.0));
        let samples = field.get("samples").unwrap().as_array().unwrap();
        let expected = &native.temperature_map().unwrap().samples;
        assert_eq!(samples.len(), 64);
        assert!(samples.contains(&JsonValue::Null));
        for (sample, value) in samples.iter().zip(expected) {
            assert_eq!(sample.as_f64(), *value);
        }
        let high = expected.iter().flatten().copied().reduce(f64::max).unwrap();
        let index = expected.iter().position(|&v| v == Some(high)).unwrap();
        let peak = field.get("sampled_max").unwrap();
        assert_eq!(peak.f64_field("value"), Some(high));
        assert_eq!(peak.f64_field("x"), Some(((index % 8) as f64 + 0.5) / 8.0));
        assert_eq!(peak.f64_field("y"), Some(((index / 8) as f64 + 0.5) / 8.0));
    }

    #[test]
    fn g0_temperature_view_preserves_orientation_holes_and_first_maximum() {
        let (json, html) = temperature_view(Some(&TemperatureMap {
            side: 2,
            samples: vec![Some(1.0), None, Some(3.0), Some(3.0)],
        }));
        let field = JsonValue::parse(&json).unwrap();
        let peak = field.get("sampled_max").unwrap();
        assert_eq!(peak.f64_field("x"), Some(0.25));
        assert_eq!(peak.f64_field("y"), Some(0.75));
        assert!(html.contains("<rect x=\"0\" y=\"1\""));
        assert!(!html.contains("<rect x=\"1\" y=\"1\""));
        assert!(html.contains("x = 0.25, y = 0.75, u = 3.00000000e0"));
    }

    /// The shipped study improves in every step. The answer names the gain and compares it with the estimated error.
    #[test]
    fn a_study_that_improves_says_by_how_much() {
        let dir = scratch();
        let (source, db) = (dir.join("study.fsim"), dir.join("ledger.db"));
        std::fs::write(&source, FIXTURE).expect("fixture");
        let (source, db) = (source.to_str().unwrap(), db.to_str().unwrap());
        let done = cli(&["--json", "study", source, db]);
        assert_eq!(done.exit_code, exit::SUCCESS, "{}", done.stderr);
        let done = value(&done);
        let found = done.get("objective").unwrap();
        let number = |name: &str| found.f64_field(name).unwrap();
        let (before, after, error) = (number("first"), number("last"), number("estimated_error"));
        assert!(0.0 < after && after < before && error > 0.0);
        assert!(number("accepted_steps") > 0.0);
        let said = cli(&["study", source, db]);
        assert_eq!(said.exit_code, exit::SUCCESS, "{}", said.stderr);
        let (_, said) = said.stdout.split_once("\nresult\n").unwrap();
        assert!(said.contains(&format!(
            "{} at the start, {} after {} steps",
            figure(before),
            figure(after),
            number("steps")
        )));
        let compared = if before - after < error {
            " smaller than"
        } else {
            " not smaller than"
        };
        assert!(said.contains(compared), "{said}");
    }

    #[test]
    fn g3_cli_budget_resume_report_and_package_use_real_iterates() {
        let dir = scratch();
        let source = dir.join("study.fsim");
        let db = dir.join("ledger.db");
        std::fs::write(&source, short_source()).expect("fixture");
        let partial = cli(&[
            "--json",
            "study",
            source.to_str().unwrap(),
            db.to_str().unwrap(),
            "--budget",
            "1",
        ]);
        assert_eq!(partial.exit_code, exit::BUDGET, "{}", partial.stderr);
        let first = value(&partial);
        assert_eq!(
            first
                .path(&["receipt", "iterations_completed"])
                .and_then(JsonValue::as_f64),
            Some(1.0)
        );
        let pointer = first.str_field("run_id").unwrap();
        let resumed = cli(&["--json", "study", "--resume", pointer, db.to_str().unwrap()]);
        assert_eq!(resumed.exit_code, exit::SUCCESS, "{}", resumed.stderr);
        let last = value(&resumed);
        let pointer = last.str_field("run_id").unwrap();
        // On this coarse mesh no step lowers the objective. The answer says so instead of naming the start twice.
        let found = last.get("objective").unwrap();
        assert_eq!(found.f64_field("steps"), Some(2.0));
        assert_eq!(found.f64_field("accepted_steps"), Some(0.0));
        assert_eq!(found.f64_field("first"), found.f64_field("last"));
        let said = cli(&["study", source.to_str().unwrap(), db.to_str().unwrap()]);
        assert_eq!(said.exit_code, exit::SUCCESS, "{}", said.stderr);
        assert!(
            said.stdout.contains("no better shape was found in 2 steps")
                && !said.stdout.contains("at the start"),
            "{}",
            said.stdout
        );
        let report = cli(&["--json", "report", pointer, db.to_str().unwrap()]);
        assert_eq!(report.exit_code, exit::SUCCESS, "{}", report.stderr);
        let report_json = value(&report);
        let summary =
            std::fs::read_to_string(report_json.str_field("report_json").unwrap()).unwrap();
        let summary = JsonValue::parse(&summary).unwrap();
        assert!(summary.f64_field("final_compliance").unwrap() > 0.0);
        assert!((summary.f64_field("final_area").unwrap() - 0.853).abs() < 1e-12);
        let html_path = report_json.str_field("report_html").unwrap();
        let html = std::fs::read_to_string(html_path).unwrap();
        assert!(html.contains("<polyline") && html.contains("DWR estimate"));
        assert!(html.contains("Normalized temperature on the accepted plate"));
        assert_eq!(html.matches("<circle ").count(), 2);
        let retained_source = report_json.str_field("source").unwrap();
        assert_eq!(
            std::fs::read_to_string(retained_source).unwrap(),
            admit(&short_source(), false).unwrap().source
        );
        let read_export = |key| {
            let path = report_json.str_field(key).unwrap();
            JsonValue::parse(&std::fs::read_to_string(path).unwrap()).unwrap()
        };
        let geometry = read_export("design");
        assert_eq!(geometry.f64_field("area"), summary.f64_field("final_area"));
        assert_eq!(geometry.get("radii").unwrap().as_array().unwrap().len(), 2);
        let history = read_export("iterations");
        assert_eq!(history.str_field("study_id"), summary.str_field("study_id"));
        let rows = history.get("iterations").unwrap().as_array().unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(
            rows[1].f64_field("accepted_compliance"),
            summary.f64_field("final_compliance")
        );
        let exported = cli(&["--json", "package", pointer, db.to_str().unwrap()]);
        assert_eq!(exported.exit_code, exit::SUCCESS, "{}", exported.stderr);
        let exported_json = value(&exported);
        let bytes = std::fs::read_to_string(exported_json.str_field("package").unwrap()).unwrap();
        let package = EvidencePackage::from_json(&bytes).unwrap();
        assert!(fs_checker::check(&package).passed());
        assert_eq!(package.declared_claims_unverified().len(), 1);
        let full_db = dir.join("full.db");
        let full = cli(&[
            "--json",
            "study",
            retained_source,
            full_db.to_str().unwrap(),
        ]);
        assert_eq!(full.exit_code, exit::SUCCESS, "{}", full.stderr);
        assert_eq!(
            value(&full).path(&["receipt", "trace_hash"]),
            last.path(&["receipt", "trace_hash"])
        );
        let ledger = Ledger::open(db.to_str().unwrap()).unwrap();
        assert!(ledger.lint().unwrap().is_clean());
        std::fs::write(html_path, "user-owned conflicting bytes").unwrap();
        let conflict = cli(&["--json", "report", pointer, db.to_str().unwrap()]);
        assert_eq!(conflict.exit_code, exit::REFUSED);
        assert_eq!(
            std::fs::read_to_string(html_path).unwrap(),
            "user-owned conflicting bytes"
        );
    }

    #[test]
    fn g4_cancel_budget_and_failed_transaction_do_not_publish_success() {
        let a = admit(&short_source(), false).unwrap();
        let ledger = Ledger::open(":memory:").unwrap();
        let gate = CancelGate::new_clock_free();
        gate.request();
        assert_eq!(
            drive(&a, &ledger, None, &gate, &|| 0.0, None)
                .unwrap_err()
                .exit,
            exit::CANCELLED
        );
        assert_eq!(ledger.table_count("ops").unwrap(), 0);
        let gate = CancelGate::new_clock_free();
        let clock = || {
            // Initial checkpoint plus the first accepted transition: request
            // cancellation before any second-transition numerical work.
            if ledger.table_count("ops").unwrap() >= 2 {
                gate.request();
            }
            0.0
        };
        let cancelled = drive(&a, &ledger, None, &gate, &clock, None).unwrap();
        assert_eq!(cancelled.status, "cancelled");
        assert_eq!(
            integer(
                &load(&ledger, &cancelled.pointer).unwrap().value,
                "iterations_completed"
            )
            .unwrap(),
            1
        );
        let exhausted = drive(
            &a,
            &ledger,
            None,
            &CancelGate::new_clock_free(),
            &|| 601.0,
            None,
        )
        .unwrap();
        assert_eq!(exhausted.status, "budget-exhausted");
        let checkpoint = load(&ledger, &cancelled.pointer).unwrap();
        let before_replay = ledger.table_count("ops").unwrap();
        let e = drive(
            &a,
            &ledger,
            None,
            &CancelGate::new_clock_free(),
            &|| 601.0,
            Some(&checkpoint),
        )
        .unwrap_err();
        assert_eq!(e.code, "cli-study-resume-budget");
        assert_eq!(e.exit, exit::BUDGET);
        assert!(e.message.contains(&cancelled.pointer));
        assert_eq!(ledger.table_count("ops").unwrap(), before_replay);
        let before = ledger.table_count("ops").unwrap();
        ledger.begin().unwrap();
        let e = drive(
            &a,
            &ledger,
            None,
            &CancelGate::new_clock_free(),
            &|| 0.0,
            None,
        )
        .unwrap_err();
        assert_eq!(e.code, "cli-study-transaction");
        assert_eq!(ledger.table_count("ops").unwrap(), before);
        ledger.rollback().unwrap();
        let bad = scratch().join("missing-parent").join("ledger.db");
        let source = scratch().join("study.fsim");
        std::fs::write(&source, short_source()).unwrap();
        let refused = cli(&[
            "--json",
            "study",
            source.to_str().unwrap(),
            bad.to_str().unwrap(),
        ]);
        assert_ne!(refused.exit_code, exit::SUCCESS);
    }

    #[test]
    fn a_study_that_was_run_in_another_ledger_is_said_to_be_missing_from_this_one() {
        let ledger = scratch().join("other.db");
        let ledger = ledger.to_str().unwrap();
        drop(Ledger::open(ledger).unwrap());
        let run = format!("study-{}", "0".repeat(64));
        for words in [
            vec!["report", &run, ledger],
            vec!["package", &run, ledger],
            vec!["study", "--resume", &run, ledger],
        ] {
            let out = cli(&words);
            assert_eq!(out.exit_code, exit::REFUSED, "{words:?}");
            assert!(
                out.stderr.contains("cli-study-unknown-run"),
                "{}",
                out.stderr
            );
            assert!(out.stderr.contains(&run), "{}", out.stderr);
            assert!(out.stderr.contains("the ledger file"), "{}", out.stderr);
            assert!(!out.stderr.contains("thermal-2d"), "{}", out.stderr);
        }
    }

    #[test]
    fn g4_mid_step_deadline_retains_the_design_and_charges_work() {
        let a = admit(&short_source(), false).unwrap();
        let ledger = Ledger::open(":memory:").unwrap();
        let ticks = Cell::new(0);
        let clock = || {
            let n = ticks.get();
            ticks.set(n + 1);
            if n < 3 { 0.0 } else { a.wall_s }
        };
        let out = drive(
            &a,
            &ledger,
            None,
            &CancelGate::new_clock_free(),
            &clock,
            None,
        )
        .unwrap();
        assert_eq!(out.status, "budget-exhausted");
        assert_eq!(ticks.get(), 4, "deadline is checked after the state solve");
        let saved = load(&ledger, &out.pointer).unwrap();
        assert_eq!(integer(&saved.value, "iterations_completed").unwrap(), 0);
        assert!(saved.value.get("consumed_wall_s").is_none());
        assert_eq!(
            resolve_study_wall_s(&ledger, &saved.hash, &saved.value).unwrap(),
            a.wall_s
        );
        let exhausted_resume = drive(
            &a,
            &ledger,
            None,
            &CancelGate::new_clock_free(),
            &|| 0.0,
            Some(&saved),
        )
        .unwrap_err();
        assert_eq!(exhausted_resume.code, "cli-study-resume-budget");
        assert_eq!(exhausted_resume.exit, exit::BUDGET);
        let initial = StudyRunner::new(design(&a.spec), a.config.clone())
            .unwrap()
            .report();
        assert_eq!(
            saved.value.str_field("trace_hash"),
            Some(initial.trace_hash.as_str())
        );
        let bytes = linked(&ledger, &saved.value, "report_json", "study-report-json").unwrap();
        let summary = JsonValue::parse(std::str::from_utf8(&bytes).unwrap()).unwrap();
        assert_eq!(summary.get("temperature_field"), Some(&JsonValue::Null));
        let package = linked(&ledger, &saved.value, "package", "study-package").unwrap();
        let package = EvidencePackage::from_json(std::str::from_utf8(&package).unwrap()).unwrap();
        assert!(package.declared_claims_unverified().is_empty());
        assert_eq!(ledger.table_count("ops").unwrap(), 2);
    }

    #[test]
    fn g4_same_ledger_rerun_is_idempotent_and_missing_metric_refuses_resume() {
        let a = admit(&short_source(), false).unwrap();
        let ledger = Ledger::open(":memory:").unwrap();
        let gate = CancelGate::new_clock_free();
        let first = drive(&a, &ledger, None, &gate, &|| 0.25, None).unwrap();
        let ops_after = ledger.table_count("ops").unwrap();
        let second = drive(&a, &ledger, None, &gate, &|| 9.5, None).unwrap();
        assert_eq!(
            (second.pointer, second.receipt),
            (first.pointer.clone(), first.receipt)
        );
        assert_eq!(ledger.table_count("ops").unwrap(), ops_after);

        // Tamper: copy sealed op without `study.consumed_wall_s` metric -> resume refuses.
        let saved = load(&ledger, &first.pointer).unwrap();
        let prod_op = ledger.artifact_output_seal(&saved.hash).unwrap().unwrap();
        let row = ledger.op(prod_op).unwrap().unwrap();
        let tampered = Ledger::open(":memory:").unwrap();
        let op = tampered
            .begin_op(
                row.session.as_deref(),
                &row.ir,
                &FiveExplicits {
                    seed: &row.seed,
                    versions: &row.versions,
                    budget: &row.budget,
                    capability: &row.capability,
                },
                STUDY_OP_START_T,
            )
            .unwrap();
        let edges = ledger.op_artifact_edges_bounded(prod_op, 64).unwrap().edges;
        for edge in edges {
            let info = ledger.artifact_info(&edge.artifact).unwrap().unwrap();
            let bytes = ledger.get_artifact(&edge.artifact).unwrap().unwrap();
            tampered.put_artifact(&info.kind, &bytes, None).unwrap();
            tampered.link(op, &edge.artifact, edge.role).unwrap();
        }
        tampered.seal_artifact_output(&saved.hash, op).unwrap();
        tampered
            .finish_op(op, OpOutcome::Ok, None, STUDY_OP_END_T)
            .unwrap();
        let loaded = load(&tampered, &first.pointer).unwrap();
        let err = drive(&a, &tampered, None, &gate, &|| 0.0, Some(&loaded)).unwrap_err();
        assert_eq!(err.code, "cli-study-resume-budget");
        assert!(err.message.contains("lacks retained"), "{}", err.message);
    }

    #[test]
    fn g4_a_study_started_again_in_its_ledger_goes_on_from_the_steps_it_holds() {
        let a = admit(&short_source(), false).unwrap();
        let start = |ledger: &Ledger, cap| {
            let gate = CancelGate::new_clock_free();
            drive(&a, ledger, cap, &gate, &|| 0.0, None).unwrap()
        };
        let whole = Ledger::open(":memory:").unwrap();
        let complete = start(&whole, None);
        let ledger = Ledger::open(":memory:").unwrap();
        let first = start(&ledger, Some(1));
        assert_eq!(first.status, "budget-exhausted");
        let ops = ledger.table_count("ops").unwrap();
        let again = start(&ledger, Some(1));
        assert_eq!(
            (again.pointer, again.receipt, again.status),
            (first.pointer, first.receipt, first.status)
        );
        assert_eq!(ledger.table_count("ops").unwrap(), ops);
        let last = start(&ledger, None);
        assert_eq!(last.status, "completed");
        assert_eq!(
            (last.pointer, last.receipt),
            (complete.pointer, complete.receipt)
        );
    }

    #[test]
    fn g4_mid_step_invalid_clocks_refuse_without_publishing_a_transition() {
        for bad_time in [f64::NAN, f64::INFINITY, 0.5] {
            let a = admit(&short_source(), false).unwrap();
            let ledger = Ledger::open(":memory:").unwrap();
            let ticks = Cell::new(0);
            let clock = || {
                let n = ticks.get();
                ticks.set(n + 1);
                match n {
                    0 => 0.0,
                    1 => 1.0,
                    _ => bad_time,
                }
            };
            let e = drive(
                &a,
                &ledger,
                None,
                &CancelGate::new_clock_free(),
                &clock,
                None,
            )
            .unwrap_err();
            assert_eq!(e.code, "cli-study-clock");
            assert!(e.message.contains("last durable checkpoint: study-"));
            assert_eq!(ledger.table_count("ops").unwrap(), 1);
        }
    }

    #[test]
    fn g4_resume_deadline_interrupts_replay_before_publication() {
        let a = admit(&short_source(), false).unwrap();
        let ledger = Ledger::open(":memory:").unwrap();
        let partial = drive(
            &a,
            &ledger,
            Some(1),
            &CancelGate::new_clock_free(),
            &|| 0.0,
            None,
        )
        .unwrap();
        let checkpoint = load(&ledger, &partial.pointer).unwrap();
        let before = ledger.table_count("ops").unwrap();
        let ticks = Cell::new(0);
        let clock = || {
            let n = ticks.get();
            ticks.set(n + 1);
            if n == 0 { 0.0 } else { a.wall_s }
        };
        let e = drive(
            &a,
            &ledger,
            None,
            &CancelGate::new_clock_free(),
            &clock,
            Some(&checkpoint),
        )
        .unwrap_err();
        assert_eq!(e.code, "cli-study-resume-budget");
        assert_eq!(e.exit, exit::BUDGET);
        assert!(e.message.contains(&partial.pointer));
        assert_eq!(ticks.get(), 2);
        assert_eq!(ledger.table_count("ops").unwrap(), before);
    }
}
