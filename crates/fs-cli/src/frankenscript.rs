//! FrankenScript executor v0 (bead frankensim-rc-root-q61wp.38): run an
//! admitted `(study …)` program through the same numerical drivers the `.fsim`
//! verbs use. Cooling workflows preserve the direct sequence's run identity,
//! physical outputs and package identity. Program stage claims add ledger
//! operations, so import-verification receipt and report hashes can reflect
//! different ledger-local provenance.
//!
//! # Pipeline
//!
//! 1. Parse (`*.fs` s-expression or `*.fs.json` canonical JSON) and admit
//!    through `fs_ir::admission::admit`: unit, budget, capability and
//!    explicit-pillar errors refuse here, before anything executes.
//! 2. Re-recognize the LOWERED program (`Study::from_node` on the lowering
//!    receipt's canonical text) and bind every clause statically against
//!    [`EXECUTABLE_VERBS`]. An unbound verb, malformed argument, unreadable
//!    project, project-hash mismatch, or explicit that disagrees with the
//!    project refuses with structured diagnostics before any stage runs.
//! 3. Execute the bound steps in program order. Each step calls the CLI's own
//!    stage driver (`import`, `solve`, or the validate → solve → report →
//!    package `run` workflow); the first non-success step stops the program
//!    and its output is returned with the steps that completed.
//!
//! # Program shape
//!
//! ```text
//! (study "heatsink-fan-journey-a"
//!   (seed 0x7) (versions (constellation :lock "2026-07"))
//!   (budget (wall 60s) (mem 128MiB))
//!   (capability :cores 1 :mem 128MiB :wall 60s :ops (cooling.*))
//!   (let project (cooling.project "heatsink-fan.fsim" :hash "…"))
//!   (cooling.import project :sources ("heatsink.stl") :unit "m" :max-hole-edges 0)
//!   (cooling.run project :materials ("aa6061.fsmcdpk")))
//!
//! (study "marquee-bracket-2d-journey-b"
//!   (seed 0x539) (versions (constellation :lock "2026-07"))
//!   (budget (wall 300s) (mem 1024MiB))
//!   (capability :cores 1 :mem 1024MiB :wall 300s :ops (ascent.*))
//!   (ascent.optimize "bracket-2d.fsim" :hash "…"))
//! ```
//!
//! Paths resolve against the program file's directory. The study seed must
//! equal the project's `seeds.root`, and a declared `(wall …)` / `(mem …)`
//! budget must cover the project's solve-time and memory budgets: the program
//! cannot silently run under different explicits than it states.
//!
//! # No-claim boundaries
//!
//! v0 binds the cooling project pipeline (`cooling.project`, `cooling.import`,
//! `cooling.solve`, `cooling.run`), native uncertainty/sensitivity studies
//! (`cooling.study project :source "study.fsim" [:hash "…"] [:budget N]`), and
//! the canonical study driver on any `.fsim` study file (`study.run
//! "study.fsim" [:hash "…"] [:budget N]`, e.g. the 2-D marquee). Native study
//! assets resolve against the study source; its sampling seed is distinct from
//! the physical project seed, while `study.run` requires the program seed to
//! equal the study file's `seeds.root`. `ascent.optimize` executes the same
//! retained thermal, elasticity (including feature-gated SDF3), or assembly
//! design producer; general objective/lever graphs and `flux.*` remain unbound.
//! `assembly.run` retains its source and admitted cards. Import, solve and run
//! retain their projects, geometry and cards, so no executable stage reopens
//! its admitted inputs. Repeated stage sources share the first snapshot in
//! their producer cache; every clause rechecks its pin, seed and iteration
//! allowance. Assets referenced by different study models may be captured
//! separately during binding.
//!
//! `plan` and `run` use this same binder. Retained bytes share one quarter of
//! program memory, capped at 256 MiB; the full largest stage allowance is also
//! reserved alongside those bytes. This is conservative admission accounting,
//! not a peak-RSS bound or an atomic multi-file filesystem snapshot. Measured
//! producer wall time accumulates across stages and resumes; exhaustion stops
//! at stage boundaries, while each producer owns its internal numerical budget.
//! `--steps N` pauses after N newly committed stages. `--resume program-…`
//! requires the same program, input and executable identities and reuses sealed
//! results without rerunning completed effects. An unfinished stage claim
//! refuses automatic replay because its producer may already have published.
//! A stopped child study retains its own run ID for ordinary `study --resume`;
//! the program does not automatically adopt a separately resumed child result.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use fs_ir::admission::{AdmissionContext, ChartRequirement, RegimePolicy, Severity, admit};
use fs_ir::ast::{CountUnit, Node, NodeKind};
use fs_ir::study::Study;

#[path = "frankenscript/native_study.rs"]
mod native_study;

#[path = "frankenscript/stage_inputs.rs"]
mod stage_inputs;

#[path = "frankenscript/continuation.rs"]
mod continuation;

use crate::cards::CardPackKind;
use crate::{
    CommandOutput, DIAGNOSTIC_SCHEMA, Diagnostic, ImportCommand, ImportPolicy, MAX_PROJECT_BYTES,
    OutputMode, RESULT_SCHEMA, escape_text, exit, format_diagnostic, push_json_string,
};

/// Verbs with a stage binding, in catalog order.
pub const EXECUTABLE_VERBS: [&str; 9] = [
    "cooling.project",
    "cooling.import",
    "cooling.solve",
    "cooling.run",
    "cooling.study",
    "study.run",
    "assembly.run",
    "ascent.optimize",
    "geometry.convert",
];

const LENGTH: fs_qty::Dims = fs_qty::Dims([1, 0, 0, 0, 0, 0]);
const TIME: fs_qty::Dims = fs_qty::Dims([0, 0, 1, 0, 0, 0]);

/// Domain separator of the program identity hash.
const PROGRAM_DOMAIN: &str = "frankensim.frankenscript.program.v0";

/// Observed executable bytes for a journal or a sealed CLI run. This is
/// local provenance only. It does not attest to a source tree or signer.
pub(crate) fn executable_identity() -> Result<fs_blake3::ContentHash, String> {
    static IDENTITY: std::sync::OnceLock<Result<fs_blake3::ContentHash, String>> = std::sync::OnceLock::new();
    IDENTITY
        .get_or_init(|| {
            // Keep reading the running image after a replacement on disk.
            #[cfg(target_os = "linux")]
            let path = "/proc/self/exe";
            #[cfg(not(target_os = "linux"))]
            let path = std::env::current_exe().map_err(|e| e.to_string())?;
            let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
            let mut hash = fs_blake3::Blake3::new();
            let mut buffer = [0_u8; 64 * 1024];
            loop {
                let read = file.read(&mut buffer).map_err(|e| e.to_string())?;
                if read == 0 {
                    break;
                }
                hash.update(&buffer[..read]);
            }
            Ok(hash.finalize())
        })
        .clone()
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ProgramOptions {
    pub(crate) steps: Option<usize>,
    pub(crate) resume: Option<String>,
}

pub(crate) fn parse_options(arguments: &[String]) -> Result<ProgramOptions, Diagnostic> {
    let mut options = ProgramOptions::default();
    for pair in arguments.chunks(2) {
        match pair {
            [flag, value] if flag == "--steps" && options.steps.is_none() => {
                options.steps = value.parse().ok();
                if options.steps.is_some() {
                    continue;
                }
            }
            [flag, value]
                if flag == "--resume"
                    && options.resume.is_none()
                    && value
                        .strip_prefix("program-")
                        .and_then(fs_blake3::ContentHash::from_hex)
                        .is_some() =>
            {
                options.resume = Some(value.clone());
                continue;
            }
            _ => {}
        }
        return Err(Diagnostic::new(
            "run",
            "cli-run-program-options",
            "program options require one --steps <nonnegative integer> and/or --resume program-<hash>",
            "declare cards and analysis in program clauses; use --steps to stop at a committed stage boundary",
        ));
    }
    Ok(options)
}

/// True when `path` names a FrankenScript program (`*.fs` or `*.fs.json`).
pub(crate) fn is_program(path: &Path) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    name.ends_with(".fs") || name.ends_with(".fs.json")
}

/// One bound, not yet executed step.
#[derive(Debug)]
enum Step {
    Study(native_study::StudyStep),
    Import(stage_inputs::PreparedImport),
    Solve(stage_inputs::PreparedSolve),
    Run(stage_inputs::PreparedSolve),
    StudyFile(native_study::FileStudyStep),
    Optimize(native_study::FileStudyStep),
    AssemblyRun {
        path: PathBuf,
        bytes: Rc<Vec<u8>>,
        cards: Rc<crate::CardPackSet>,
        analysis: crate::AssemblyAnalysisMode,
        wall_seconds: f64,
        memory_bytes: u64,
    },
    GeometryConvert {
        from: String,
        to: String,
        radius_m: f64,
        abs_sd_error_m: f64,
        max_cost_s: f64,
        seed: u64,
    },
}

impl Step {
    const fn verb(&self) -> &'static str {
        match self {
            Self::Study(_) => "cooling.study",
            Self::Import(_) => "cooling.import",
            Self::Solve(_) => "cooling.solve",
            Self::Run(_) => "cooling.run",
            Self::StudyFile(_) => "study.run",
            Self::Optimize(_) => "ascent.optimize",
            Self::AssemblyRun { .. } => "assembly.run",
            Self::GeometryConvert { .. } => "geometry.convert",
        }
    }

    fn budget_limits(&self) -> (f64, u64) {
        match self {
            Self::Study(study) => study.budget_limits(),
            Self::StudyFile(study) | Self::Optimize(study) => study.budget_limits(),
            Self::Import(stage) => stage.budget_limits(),
            Self::Solve(stage) | Self::Run(stage) => stage.budget_limits(),
            Self::AssemblyRun {
                wall_seconds,
                memory_bytes,
                ..
            } => (*wall_seconds, *memory_bytes),
            Self::GeometryConvert { max_cost_s, .. } => {
                (*max_cost_s, fs_geom::DEFAULT_MAX_LINEAGE_BYTES as u64)
            }
        }
    }

    fn run(&self, ledger: &Path) -> CommandOutput {
        // Checkpoints retain one machine-readable result independent of how a
        // later invocation chooses to display the program summary.
        let mode = OutputMode::Json;
        match self {
            Self::Study(study) => study.run(ledger, mode),
            Self::Import(stage) => stage.run(mode),
            Self::Solve(stage) => stage.run(ledger, false, mode),
            Self::Run(stage) => stage.run(ledger, true, mode),
            Self::StudyFile(study) | Self::Optimize(study) => study.run(ledger, mode),
            Self::AssemblyRun {
                path,
                bytes,
                cards,
                analysis,
                ..
            } => crate::assembly_run::cli::run_assembly_prepared(
                path, bytes, ledger, cards, *analysis, mode,
            ),
            Self::GeometryConvert {
                from,
                to,
                radius_m,
                abs_sd_error_m,
                max_cost_s,
                seed,
            } => execute_geometry_convert(from, to, *radius_m, *abs_sd_error_m, *max_cost_s, *seed),
        }
    }
}

/// Canonical Rep Router & cost oracle attached to FrankenScript admission and
/// `geometry.convert` execution (bead `frankensim-epic-foundations-huq.10.1`).
struct ChartRef<'a>(&'a dyn fs_geom::Chart);

impl fs_geom::Chart for ChartRef<'_> {
    fn eval(&self, x: fs_geom::Point3, cx: &fs_exec::Cx<'_>) -> fs_geom::ChartSample {
        self.0.eval(x, cx)
    }
    fn support(&self) -> fs_geom::Aabb {
        self.0.support()
    }
    fn trace_step_claim(&self) -> fs_geom::TraceStepClaim {
        self.0.trace_step_claim()
    }
    fn name(&self) -> &'static str {
        self.0.name()
    }
    fn differentiability(&self) -> fs_geom::Differentiability {
        self.0.differentiability()
    }
}

/// Probe the real `fs_geom::Convert<SampledSdf>` converter on `chart` under
/// `budget` to derive `(certified, deterministic_cost_s, certified_err_hi, sdf)`
/// from an actual execution rather than typed constants.
///
/// Turns `certified` off (`false`) whenever the chart lacks a certified Lipschitz
/// bound or conversion fails to enclose error within `budget.abs_sd_error`.
pub(crate) fn probe_sampled_sdf_converter(
    chart: &dyn fs_geom::Chart,
    budget: fs_geom::ErrBudget,
) -> (bool, f64, f64, Option<fs_geom::SampledSdf>) {
    use fs_geom::Convert as _;
    let gate = fs_exec::CancelGate::new();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    let result = pool.scope(|arena| {
        let cx = fs_exec::Cx::new(
            &gate,
            arena,
            fs_exec::StreamKey {
                seed: 0x4745_4F4D,
                kernel_id: 0x5052_4F42,
                tile: 0,
                iteration: 0,
            },
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        );
        ChartRef(chart).convert(budget, &cx)
    });
    match result {
        Ok(certified) => {
            let evidence = certified.into_evidence();
            let err_hi = evidence.numerical.hi;
            let res = evidence.value.resolution() as f64;
            let work_cost_s = (res * res * res * 1.0e-7).max(1.0e-6);
            let ok = err_hi.is_finite() && err_hi >= 0.0 && err_hi <= budget.abs_sd_error;
            (ok, work_cost_s, err_hi, Some(evidence.value))
        }
        Err(_) => (false, 1.0, f64::INFINITY, None),
    }
}

/// Canonical Rep Router & cost oracle attached to FrankenScript admission and
/// `geometry.convert` execution (bead `frankensim-epic-foundations-huq.10.1`).
///
/// Converter certification, work-derived cost, and error bounds are populated by
/// running [`probe_sampled_sdf_converter`] once through `fs_geom::Convert<SampledSdf>`.
pub(crate) fn canonical_geometry_router() -> (fs_geom::Router, fs_geom::MemoryCostOracle) {
    static SPECS: std::sync::OnceLock<(fs_geom::ConverterSpec, fs_geom::ConverterSpec)> =
        std::sync::OnceLock::new();
    let (frep_spec, sdf_spec) = SPECS.get_or_init(|| {
        let probe_budget = fs_geom::ErrBudget { abs_sd_error: 0.05 };
        // Small radius keeps the startup self-check fast in debug builds while
        // exercising the exact `Convert<SampledSdf>` certified enclosure path.
        let sphere = fs_geom::fixtures::SphereChart {
            center: fs_geom::Point3::new(0.0, 0.0, 0.0),
            radius: 0.1,
        };
        let (frep_ok, frep_cost_s, _frep_err_hi, sdf_opt) =
            probe_sampled_sdf_converter(&sphere, probe_budget);
        let (sdf_ok, sdf_cost_s, _sdf_err_hi) = match sdf_opt {
            Some(ref sdf) => {
                let (ok, cost, err, _) = probe_sampled_sdf_converter(sdf, probe_budget);
                (ok, cost, err)
            }
            None => (false, 1.0, f64::INFINITY),
        };
        (
            fs_geom::ConverterSpec {
                from: "frep".to_string(),
                to: "sdf".to_string(),
                name: "frep->sdf/sampled-v1".to_string(),
                base_cost_s: frep_cost_s,
                // Declared error envelope matches the enforced `edge_budget.abs_sd_error`
                // verified on the probe conversion (`probe_err_hi <= probe_budget.abs_sd_error`).
                error: fs_geom::ErrorModel::AdditiveAbs(probe_budget.abs_sd_error),
                certified: frep_ok,
            },
            fs_geom::ConverterSpec {
                from: "sdf".to_string(),
                to: "sdf".to_string(),
                name: "sdf->sdf/resample-v1".to_string(),
                base_cost_s: sdf_cost_s,
                error: fs_geom::ErrorModel::AdditiveAbs(probe_budget.abs_sd_error),
                certified: sdf_ok,
            },
        )
    });
    let mut router = fs_geom::Router::new();
    let _ = router.register(frep_spec.clone());
    let _ = router.register(sdf_spec.clone());
    (router, fs_geom::MemoryCostOracle::new())
}

struct SampledSdfTransportRunner {
    budget: fs_geom::ErrBudget,
}

impl fs_geom::TransportEdgeRunner for SampledSdfTransportRunner {
    fn convert(
        &self,
        input: &fs_geom::ChartArtifact,
        cx: &fs_exec::Cx<'_>,
    ) -> Result<fs_geom::EdgeOutcome, String> {
        use fs_geom::Convert as _;
        let t0 = std::time::Instant::now();
        let chart = input
            .chart()
            .ok_or_else(|| "source ChartArtifact carries no live Chart handle".to_string())?;
        // Convert through the canonical `Convert<SampledSdf>` path on the exact
        // input chart geometry so provenance commits to content and policy.
        let certified = ChartRef(chart.as_ref())
            .convert(self.budget, cx)
            .map_err(|diag| diag.to_string())?;
        let measured_cost_s = t0.elapsed().as_secs_f64().max(1.0e-9);
        let evidence = certified.into_evidence();
        let policy_digest = evidence.provenance;
        let qoi = evidence.qoi;
        let lo = evidence.numerical.lo;
        let hi = evidence.numerical.hi;
        let sdf = evidence.value;
        let artifact = fs_geom::ChartArtifact::from_sampled_sdf(sdf);
        let scalar = fs_evidence::Evidence::enclosed(qoi, lo, hi, policy_digest)
            .certified()
            .map_err(|e| format!("failed to seal scalar conversion receipt: {e:?}"))?;
        fs_geom::EdgeOutcome::certified(scalar, measured_cost_s)
            .and_then(|outcome| outcome.with_artifact(artifact, policy_digest))
            .map_err(|e| e.to_string())
    }
}

fn canonical_sphere_frep_artifact(radius_m: f64) -> Result<fs_geom::ChartArtifact, String> {
    if !radius_m.is_finite() || radius_m <= 0.0 {
        return Err("geometry.convert :radius must be finite and positive".to_string());
    }
    let sphere = fs_geom::fixtures::SphereChart {
        center: fs_geom::Point3::new(0.0, 0.0, 0.0),
        radius: radius_m,
    };
    let mut bytes = Vec::with_capacity(64);
    let schema = "fs-geom/frep-sphere-artifact/v1";
    bytes.extend_from_slice(&(schema.len() as u64).to_le_bytes());
    bytes.extend_from_slice(schema.as_bytes());
    bytes.extend_from_slice(&(fs_geom::CANONICAL_GEOMETRY_UNITS_FRAME_V1.len() as u64).to_le_bytes());
    bytes.extend_from_slice(fs_geom::CANONICAL_GEOMETRY_UNITS_FRAME_V1.as_bytes());
    bytes.extend_from_slice(&radius_m.to_bits().to_le_bytes());
    fs_geom::ChartArtifact::new(
        "frep",
        schema,
        fs_geom::CANONICAL_GEOMETRY_UNITS_FRAME_V1,
        bytes,
        Some(Arc::new(sphere)),
    )
    .map_err(|e| e.to_string())
}

fn execute_geometry_convert(
    from: &str,
    to: &str,
    radius_m: f64,
    abs_sd_error_m: f64,
    max_cost_s: f64,
    seed: u64,
) -> CommandOutput {
    let (router, mut oracle) = canonical_geometry_router();
    let request = fs_geom::RouteRequest {
        from: from.to_string(),
        to: to.to_string(),
        scale: radius_m,
        max_abs_error: abs_sd_error_m,
        max_cost_s,
    };
    let plan = match router.plan(&request, &oracle) {
        Ok(plan) => plan,
        Err(refusal) => {
            let diag = Diagnostic::new(
                "run",
                "geometry-convert-route-refused",
                format!("{refusal}"),
                "relax :budget / :max-cost or select a registered certified representation route",
            );
            return CommandOutput {
                exit_code: exit::REFUSED,
                stdout: String::new(),
                stderr: format_diagnostic(OutputMode::Json, &diag),
            };
        }
    };
    let source = match canonical_sphere_frep_artifact(radius_m) {
        Ok(artifact) => artifact,
        Err(msg) => {
            let diag = Diagnostic::new(
                "run",
                "geometry-convert-source",
                msg,
                "supply a positive finite :radius length",
            );
            return CommandOutput {
                exit_code: exit::REFUSED,
                stdout: String::new(),
                stderr: format_diagnostic(OutputMode::Json, &diag),
            };
        }
    };
    let edge_budget = fs_geom::ErrBudget {
        abs_sd_error: abs_sd_error_m.min(0.05),
    };
    let runners: BTreeMap<String, Box<dyn fs_geom::TransportEdgeRunner>> = BTreeMap::from([
        (
            "frep->sdf/sampled-v1".to_string(),
            Box::new(SampledSdfTransportRunner {
                budget: edge_budget,
            }) as Box<dyn fs_geom::TransportEdgeRunner>,
        ),
        (
            "sdf->sdf/resample-v1".to_string(),
            Box::new(SampledSdfTransportRunner {
                budget: edge_budget,
            }) as Box<dyn fs_geom::TransportEdgeRunner>,
        ),
    ]);
    let gate = fs_exec::CancelGate::new();
    let pool = fs_alloc::ArenaPool::new(fs_alloc::ArenaConfig::default());
    let routed = pool.scope(|arena| {
        let cx = fs_exec::Cx::new(
            &gate,
            arena,
            fs_exec::StreamKey {
                seed,
                kernel_id: 0x4745_4F4D,
                tile: 0,
                iteration: 0,
            },
            fs_exec::Budget::INFINITE,
            fs_exec::ExecMode::Deterministic,
        );
        router.execute_transport(
            &plan,
            source,
            &runners,
            &mut oracle,
            fs_geom::LineageBudget::default(),
            &cx,
        )
    });
    match routed {
        Ok(value) => {
            if let Err(err) = value.verify() {
                let diag = Diagnostic::new(
                    "run",
                    "geometry-convert-verify",
                    err.to_string(),
                    "inspect conversion witness DAG closure before publishing",
                );
                return CommandOutput {
                    exit_code: exit::REFUSED,
                    stdout: String::new(),
                    stderr: format_diagnostic(OutputMode::Json, &diag),
                };
            }
            let decoded_res = fs_geom::SampledSdf::from_canonical_bytes(
                value.destination_artifact().canonical_bytes(),
            )
            .map(|s| s.resolution())
            .unwrap_or(0);
            let mut out = String::from("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            out.push_str(",\"command\":\"geometry.convert\",\"status\":\"completed\",\"from\":");
            push_json_string(&mut out, from);
            out.push_str(",\"to\":");
            push_json_string(&mut out, to);
            let src_hex = format!("{:016x}", value.source_artifact().content_digest().0);
            let dst_hex = format!("{:016x}", value.destination_artifact().content_digest().0);
            let root_hex = format!("{:016x}", value.witness_dag().root_id.0);
            out.push_str(",\"source_digest\":");
            push_json_string(&mut out, &src_hex);
            out.push_str(",\"destination_digest\":");
            push_json_string(&mut out, &dst_hex);
            out.push_str(",\"witness_root\":");
            push_json_string(&mut out, &root_hex);
            let _ = write!(
                out,
                ",\"artifact_bytes\":{},\"resolution\":{},\"composed_error_hi\":{:.12e},\"measured_cost_s\":{:.6}}}\n",
                value.destination_artifact().canonical_bytes().len(),
                decoded_res,
                value.chain().receipt().numerical.hi,
                value.chain().measured_cost_s()
            );
            CommandOutput {
                exit_code: exit::SUCCESS,
                stdout: out,
                stderr: String::new(),
            }
        }
        Err(err) => {
            let diag = Diagnostic::new(
                "run",
                "geometry-convert-execute",
                err.to_string(),
                "verify converter route, error budget, and lineage limits",
            );
            CommandOutput {
                exit_code: exit::REFUSED,
                stdout: String::new(),
                stderr: format_diagnostic(OutputMode::Json, &diag),
            }
        }
    }
}

fn collect_geometry_requirements(node: &Node) -> Vec<ChartRequirement> {
    let mut reqs = Vec::new();
    let Some(items) = node.items() else {
        return reqs;
    };
    for clause in items.iter().skip(2) {
        if clause.head() != Some("geometry.convert") {
            continue;
        }
        let Some(citems) = clause.items() else {
            continue;
        };
        let (mut from, mut to, mut radius, mut budget, mut max_cost) =
            (None, None, 1.0_f64, 0.05_f64, 10.0_f64);
        let mut idx = 1;
        while idx + 1 < citems.len() {
            if let NodeKind::Keyword(key) = &citems[idx].kind {
                let val = &citems[idx + 1];
                match key.as_str() {
                    "from" => from = string_of(val).map(str::to_string),
                    "to" => to = string_of(val).map(str::to_string),
                    "radius" => {
                        if let NodeKind::Qty { value, dims, .. } = val.kind
                            && dims == LENGTH
                        {
                            radius = value;
                        } else if let NodeKind::Float(v) = val.kind {
                            radius = v;
                        }
                    }
                    "budget" => {
                        if let NodeKind::Qty { value, dims, .. } = val.kind
                            && dims == LENGTH
                        {
                            budget = value;
                        } else if let NodeKind::Float(v) = val.kind {
                            budget = v;
                        }
                    }
                    "max-cost" => {
                        if let NodeKind::Qty { value, dims, .. } = val.kind
                            && dims == TIME
                        {
                            max_cost = value;
                        } else if let NodeKind::Float(v) = val.kind {
                            max_cost = v;
                        }
                    }
                    _ => {}
                }
                idx += 2;
            } else {
                idx += 1;
            }
        }
        if let (Some(from), Some(to)) = (from, to) {
            reqs.push(ChartRequirement {
                from,
                to,
                scale: radius,
                max_abs_error: budget,
                max_cost_s: max_cost,
            });
        }
    }
    reqs
}

/// A `cooling.project` binding.
#[derive(Debug, Clone)]
struct ProjectBinding {
    path: PathBuf,
    hash: String,
}

struct Refusals {
    mode: OutputMode,
    label: String,
    stderr: String,
    count: usize,
}

impl Refusals {
    fn push(&mut self, code: &str, message: impl Into<String>, fix: impl Into<String>) {
        let diagnostic =
            Diagnostic::new("run", code.to_string(), message, fix).with_subject(self.label.clone());
        self.stderr
            .push_str(&format_diagnostic(self.mode, &diagnostic));
        self.count += 1;
    }

    fn finish(self, exit_code: u8) -> CommandOutput {
        CommandOutput {
            exit_code,
            stdout: crate::format_result(
                self.mode,
                "run",
                "refused",
                &self.label,
                None,
                self.count,
            ),
            stderr: self.stderr,
        }
    }
}

/// Keyword arguments of a verb form after its positional operands.
fn keywords<'a>(
    items: &'a [Node],
    refusals: &mut Refusals,
    verb: &str,
) -> Option<(Vec<&'a Node>, Vec<(&'a str, &'a Node)>)> {
    let mut positional = Vec::new();
    let mut named = Vec::new();
    let mut index = 1;
    while index < items.len() {
        if let NodeKind::Keyword(key) = &items[index].kind {
            let Some(value) = items.get(index + 1) else {
                refusals.push(
                    "frankenscript-argument",
                    format!("`{verb}` keyword :{key} has no value"),
                    "supply a value after every keyword",
                );
                return None;
            };
            if named.iter().any(|(k, _)| *k == key.as_str()) {
                refusals.push(
                    "frankenscript-argument",
                    format!("`{verb}` repeats keyword :{key}"),
                    "state each keyword once",
                );
                return None;
            }
            named.push((key.as_str(), value));
            index += 2;
        } else {
            if !named.is_empty() {
                refusals.push(
                    "frankenscript-argument",
                    format!("`{verb}` has a positional operand after its keywords"),
                    "put positional operands before keywords",
                );
                return None;
            }
            positional.push(&items[index]);
            index += 1;
        }
    }
    Some((positional, named))
}

fn string_of(node: &Node) -> Option<&str> {
    match &node.kind {
        NodeKind::Str(s) => Some(s),
        _ => None,
    }
}

fn string_list(node: &Node) -> Option<Vec<&str>> {
    node.items()?.iter().map(string_of).collect()
}

/// The positive integer value of `node`.
fn count_of(node: &Node) -> Option<u64> {
    match node.kind {
        NodeKind::Int(v) => u64::try_from(v).ok(),
        NodeKind::Seed(v) => Some(v),
        _ => None,
    }
}

struct Binder<'p> {
    base: PathBuf,
    ledger: &'p Path,
    seed: Option<u64>,
    wall_seconds: Option<f64>,
    native_studies: native_study::SnapshotCache,
    snapshots: stage_inputs::Snapshots,
    projects: Vec<(String, ProjectBinding)>,
    studies: Vec<ProjectBinding>,
}

impl Binder<'_> {
    fn resolve(&self, relative: &str) -> PathBuf {
        let path = Path::new(relative);
        let resolved = if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.base.join(path)
        };
        // Canonicalizing here would reopen the path and change cache keys
        // after a rename. Normalize spelling without consulting the filesystem.
        resolved
            .components()
            .filter(|part| !matches!(part, std::path::Component::CurDir))
            .collect()
    }

    fn project_operand(
        &self,
        verb: &str,
        positional: &[&Node],
        refusals: &mut Refusals,
    ) -> Option<ProjectBinding> {
        let name = match positional {
            [only] => match &only.kind {
                NodeKind::Symbol(name) => name.as_str(),
                _ => "",
            },
            _ => "",
        };
        let found = self
            .projects
            .iter()
            .find(|(bound, _)| bound == name)
            .map(|(_, binding)| binding.clone());
        if found.is_none() {
            refusals.push(
                "frankenscript-unbound-project",
                format!("`{verb}` must name exactly one (let <name> (cooling.project …)) binding"),
                "bind the project with (let project (cooling.project \"p.fsim\")) and pass `project`",
            );
        }
        found
    }

    fn cards(
        &self,
        verb: &str,
        named: &[(&str, &Node)],
        refusals: &mut Refusals,
    ) -> Option<Vec<(CardPackKind, PathBuf)>> {
        let mut cards = Vec::new();
        for (key, value) in named {
            let kind = match *key {
                "materials" => CardPackKind::Material,
                "interfaces" => CardPackKind::Interface,
                other => {
                    refusals.push(
                        "frankenscript-argument",
                        format!("`{verb}` has no keyword :{other}"),
                        "use :materials (\"pack\" …) and :interfaces (\"pack\" …)",
                    );
                    return None;
                }
            };
            let Some(paths) = string_list(value) else {
                refusals.push(
                    "frankenscript-argument",
                    format!("`{verb}` :{key} must be a list of path strings"),
                    format!("write :{key} (\"a.fsmcdpk\" …)"),
                );
                return None;
            };
            cards.extend(paths.into_iter().map(|p| (kind, self.resolve(p))));
        }
        Some(cards)
    }

    /// `(study.run "study.fsim" [:budget <n>] [:hash "<blake3 of bytes>"])`:
    /// the canonical `frankensim study` driver on a study file whose root
    /// seed must equal the program's.
    fn bind_study(
        &mut self,
        verb: &str,
        positional: &[&Node],
        named: &[(&str, &Node)],
        refusals: &mut Refusals,
    ) -> Option<Step> {
        let path = match positional {
            [only] => string_of(only),
            _ => None,
        };
        let mut budget = None;
        let mut pin = None;
        for (key, value) in named {
            match (*key, &value.kind) {
                ("budget", NodeKind::Int(n)) if *n > 0 => budget = Some(n.to_string()),
                ("budget", NodeKind::Str(text)) => budget = Some(text.clone()),
                ("hash", NodeKind::Str(text)) => pin = Some(text.as_str()),
                _ => {
                    refusals.push(
                        "frankenscript-argument",
                        format!("`{verb}` keyword :{key} is not admitted here"),
                        format!("write ({verb} \"study.fsim\" [:budget <positive integer>] [:hash \"<study hash>\"]); general objective graphs are not executable"),
                    );
                    return None;
                }
            }
        }
        let Some(path) = path else {
            refusals.push(
                "frankenscript-argument",
                format!("`{verb}` takes one study path string"),
                format!("write ({verb} \"study.fsim\" [:hash \"...\"] [:budget N]); general objective graphs are not executable"),
            );
            return None;
        };
        let path = self.resolve(path);
        if path.extension().and_then(|e| e.to_str()) != Some("fsim") {
            refusals.push(
                "frankenscript-argument",
                format!(
                    "`{verb}` binds canonical .fsim studies only, not `{}`",
                    path.display()
                ),
                "run JSON studies with `frankensim study` directly",
            );
            return None;
        }
        let step = match self
            .native_studies
            .prepare_file(path.clone(), pin, self.seed, budget)
        {
            Ok(step) => step,
            Err((code, message)) => {
                refusals.push(code, format!("study `{}`: {message}", path.display()),
                    "provide a fully admitted self-contained study with the program's seed, reviewed source pin and valid iteration allowance");
                return None;
            }
        };
        if verb == "ascent.optimize"
            && let Err(message) = step.check_optimization()
        {
            refusals.push("frankenscript-optimization", message,
                "use ascent.optimize for a thermal, elasticity, or assembly design study; use study.run for uncertainty studies");
            return None;
        }
        self.studies.push(ProjectBinding {
            path,
            hash: step.source_hash().to_hex(),
        });
        Some(if verb == "ascent.optimize" {
            Step::Optimize(step)
        } else {
            Step::StudyFile(step)
        })
    }

    /// `(geometry.convert :from "frep" :to "sdf" :radius 0.5m :budget 0.05m [:max-cost 10s])`:
    /// plans and executes a real chart conversion through the canonical Rep Router
    /// (`Router::execute_transport`) with verified witness-DAG and artifact digests.
    fn bind_geometry_convert(
        &mut self,
        positional: &[&Node],
        named: &[(&str, &Node)],
        refusals: &mut Refusals,
    ) -> Option<Step> {
        if !positional.is_empty() {
            refusals.push(
                "frankenscript-argument",
                "`geometry.convert` takes keyword arguments only (:from, :to, :radius, :budget, [:max-cost])",
                "e.g. (geometry.convert :from \"frep\" :to \"sdf\" :radius 0.5m :budget 0.05m)",
            );
            return None;
        }
        let mut from = None;
        let mut to = None;
        let mut radius_m = None;
        let mut abs_sd_error_m = None;
        let mut max_cost_s = 10.0_f64;
        for (key, value) in named {
            match *key {
                "from" => from = string_of(value).map(str::to_string),
                "to" => to = string_of(value).map(str::to_string),
                "radius" => {
                    radius_m = match value.kind {
                        NodeKind::Qty { value, dims, .. } if dims == LENGTH => Some(value),
                        NodeKind::Float(v) => Some(v),
                        _ => None,
                    };
                }
                "budget" => {
                    abs_sd_error_m = match value.kind {
                        NodeKind::Qty { value, dims, .. } if dims == LENGTH => Some(value),
                        NodeKind::Float(v) => Some(v),
                        _ => None,
                    };
                }
                "max-cost" => {
                    max_cost_s = match value.kind {
                        NodeKind::Qty { value, dims, .. } if dims == TIME => value,
                        NodeKind::Float(v) => v,
                        _ => {
                            refusals.push(
                                "frankenscript-argument",
                                "`geometry.convert` :max-cost must be a time quantity",
                                "e.g. :max-cost 10s",
                            );
                            return None;
                        }
                    };
                }
                other => {
                    refusals.push(
                        "frankenscript-argument",
                        format!("`geometry.convert` has no keyword :{other}"),
                        "use :from, :to, :radius, :budget, and optional :max-cost",
                    );
                    return None;
                }
            }
        }
        let (Some(from), Some(to), Some(radius_m), Some(abs_sd_error_m)) =
            (from, to, radius_m, abs_sd_error_m)
        else {
            refusals.push(
                "frankenscript-argument",
                "`geometry.convert` requires :from, :to, :radius, and :budget",
                "e.g. (geometry.convert :from \"frep\" :to \"sdf\" :radius 0.5m :budget 0.05m)",
            );
            return None;
        };
        if !radius_m.is_finite()
            || radius_m <= 0.0
            || !abs_sd_error_m.is_finite()
            || abs_sd_error_m <= 0.0
            || !max_cost_s.is_finite()
            || max_cost_s <= 0.0
        {
            refusals.push(
                "frankenscript-argument",
                "`geometry.convert` :radius, :budget, and :max-cost must be finite and positive",
                "supply positive physical lengths and durations",
            );
            return None;
        }
        Some(Step::GeometryConvert {
            from,
            to,
            radius_m,
            abs_sd_error_m,
            max_cost_s,
            seed: self.seed.unwrap_or(0),
        })
    }

    /// `(assembly.run "device.fsim" [:materials (...)] [:interfaces (...)]
    /// [:analysis "transient"|"stationary"|"modal"|"harmonic"] [:hash "..."])`:
    /// runs any canonical assembly through the durable assembly stage driver.
    #[allow(clippy::too_many_lines)]
    fn bind_assembly(
        &mut self,
        positional: &[&Node],
        named: &[(&str, &Node)],
        refusals: &mut Refusals,
    ) -> Option<Step> {
        let raw_path = match positional {
            [only] => string_of(only),
            _ => None,
        };
        let mut cards = Vec::new();
        let mut analysis = crate::AssemblyAnalysisMode::Transient;
        let mut pin = None;
        for (key, value) in named {
            match *key {
                "materials" | "interfaces" => {
                    let kind = if *key == "materials" {
                        CardPackKind::Material
                    } else {
                        CardPackKind::Interface
                    };
                    let Some(paths) = string_list(value) else {
                        refusals.push(
                            "frankenscript-argument",
                            format!("`assembly.run` :{key} must be a list of path strings"),
                            format!("write :{key} (\"a.fsmcdpk\" …)"),
                        );
                        return None;
                    };
                    cards.extend(paths.into_iter().map(|p| (kind, self.resolve(p))));
                }
                "analysis" => {
                    let Some(name) = string_of(value) else {
                        refusals.push(
                            "frankenscript-argument",
                            "`assembly.run` :analysis must be a mode string",
                            "write :analysis \"transient\"|\"stationary\"|\"modal\"|\"harmonic\"",
                        );
                        return None;
                    };
                    let Some(parsed) = crate::AssemblyAnalysisMode::parse(name) else {
                        refusals.push(
                            "frankenscript-argument",
                            format!("`assembly.run` unknown :analysis `{name}`"),
                            "choose one of transient, stationary, modal, or harmonic",
                        );
                        return None;
                    };
                    analysis = parsed;
                }
                "hash" => {
                    let Some(h) = string_of(value) else {
                        refusals.push(
                            "frankenscript-argument",
                            "`assembly.run` :hash must be a string",
                            "write :hash \"<64-char canonical assembly hash>\"",
                        );
                        return None;
                    };
                    pin = Some(h);
                }
                other => {
                    refusals.push(
                        "frankenscript-argument",
                        format!("`assembly.run` keyword :{other} is not admitted here"),
                        "use :materials, :interfaces, :analysis, and :hash",
                    );
                    return None;
                }
            }
        }
        let Some(raw_path) = raw_path else {
            refusals.push(
                "frankenscript-argument",
                "`assembly.run` takes one assembly path string",
                "write (assembly.run \"device.fsim\")",
            );
            return None;
        };
        let path = self.resolve(raw_path);
        let bytes = match self
            .snapshots
            .bytes(&path, MAX_PROJECT_BYTES, refusals.mode)
        {
            Ok(b) => b,
            Err(out) => {
                refusals.stderr.push_str(&out.stderr);
                refusals.count += 1;
                return None;
            }
        };
        let header = match crate::assembly_run::cli::parse_assembly_header(&bytes) {
            Ok(h) => h,
            Err(msg) => {
                refusals.push(
                    "frankenscript-assembly",
                    format!("assembly `{}`: {msg}", path.display()),
                    "provide a canonical (assembly \"name\" …) .fsim or fs-ir JSON file",
                );
                return None;
            }
        };
        let hash = header.source_hash.to_hex();
        if let Some(pin) = pin
            && pin != hash
        {
            refusals.push(
                "frankenscript-assembly-hash",
                format!(
                    "assembly `{}` hashes to {hash}, not the pinned {pin}",
                    path.display()
                ),
                "re-pin :hash after reviewing the assembly change, or restore the pinned file",
            );
            return None;
        }
        if self.seed.is_some() && header.seed != self.seed {
            refusals.push(
                "frankenscript-explicit-seed",
                format!(
                    "the study seed {:?} differs from the assembly seed {:?}",
                    self.seed, header.seed
                ),
                "state the assembly's seed in (seed …) so the program records the seed it runs",
            );
            return None;
        }
        if let (Some(wall), Some(aw)) = (self.wall_seconds, header.wall_budget_s)
            && wall < aw
        {
            refusals.push(
                "frankenscript-explicit-budget",
                format!("the study wall budget {wall} s is below the assembly wall budget {aw} s"),
                "raise (budget (wall …)) to cover the assembly's wall budget",
            );
            return None;
        }
        if let (Some(mem), Some(am)) = (
            self.native_studies.declared_memory(),
            header.mem_budget_bytes,
        ) && mem < am
        {
            refusals.push(
                "frankenscript-explicit-budget",
                format!(
                    "the study memory budget {mem} B is below the assembly memory budget {am} B"
                ),
                "raise (budget (mem …)) to cover the assembly's memory budget",
            );
            return None;
        }
        self.studies.push(ProjectBinding {
            path: path.clone(),
            hash,
        });
        let cards = match self.snapshots.cards(&cards, refusals.mode) {
            Ok(cards) => cards,
            Err(output) => {
                refusals.stderr.push_str(&output.stderr);
                refusals.count += 1;
                return None;
            }
        };
        Some(Step::AssemblyRun {
            path,
            bytes,
            cards,
            analysis,
            wall_seconds: header.wall_budget_s.unwrap_or(0.0),
            memory_bytes: header.mem_budget_bytes.unwrap_or(0),
        })
    }

    #[allow(clippy::too_many_lines)] // one keyword grammar per verb
    fn bind(&mut self, clause: &Node, refusals: &mut Refusals) -> Option<Step> {
        let verb = clause.head().unwrap_or("");
        let items = clause.items().unwrap_or(&[]);
        if !EXECUTABLE_VERBS.contains(&verb) || verb == "cooling.project" {
            refusals.push(
                "frankenscript-not-executable",
                format!("not executable: verb `{verb}` has no stage binding"),
                format!(
                    "use one of the executable verbs ({}); `cooling.project` binds through (let …)",
                    EXECUTABLE_VERBS.join(", ")
                ),
            );
            return None;
        }
        let (positional, named) = keywords(items, refusals, verb)?;
        if matches!(verb, "study.run" | "ascent.optimize") {
            return self.bind_study(verb, &positional, &named, refusals);
        }
        if verb == "assembly.run" {
            return self.bind_assembly(&positional, &named, refusals);
        }
        if verb == "geometry.convert" {
            return self.bind_geometry_convert(&positional, &named, refusals);
        }
        let project = self.project_operand(verb, &positional, refusals)?;
        match verb {
            "cooling.study" => {
                native_study::bind(self, &project, &named, refusals).map(Step::Study)
            }
            "cooling.import" => {
                let mut sources = None;
                let mut unit = None;
                let mut max_hole_edges = None;
                let mut step_root = None;
                let mut target_h = None;
                for (key, value) in &named {
                    match *key {
                        "sources" => sources = string_list(value),
                        "unit" => unit = string_of(value),
                        "max-hole-edges" => {
                            max_hole_edges = count_of(value).and_then(|v| usize::try_from(v).ok());
                        }
                        "step-root" => step_root = count_of(value),
                        "target-h" => {
                            target_h = match value.kind {
                                NodeKind::Qty { value, dims, .. } if dims == LENGTH => Some(value),
                                NodeKind::Float(v) => Some(v),
                                _ => None,
                            };
                        }
                        other => {
                            refusals.push(
                                "frankenscript-argument",
                                format!("`cooling.import` has no keyword :{other}"),
                                "use :sources, :unit, and :max-hole-edges or :step-root with :target-h",
                            );
                            return None;
                        }
                    }
                }
                let (Some(sources), Some(unit)) = (sources, unit) else {
                    refusals.push(
                        "frankenscript-argument",
                        "`cooling.import` needs :sources (\"path\" …) and :unit \"<unit>\"",
                        "e.g. (cooling.import project :sources (\"part.stl\") :unit \"m\" :max-hole-edges 0)",
                    );
                    return None;
                };
                let policy = match (max_hole_edges, step_root, target_h) {
                    (Some(max_hole_edges), None, None) => ImportPolicy::Mesh { max_hole_edges },
                    (None, Some(root_id), Some(target_h)) => {
                        ImportPolicy::FacetedStep { root_id, target_h }
                    }
                    _ => {
                        refusals.push(
                            "frankenscript-argument",
                            "`cooling.import` needs exactly one policy: :max-hole-edges <n>, or \
                             :step-root <id> with :target-h <length>",
                            "declare the mesh hole policy or the faceted-STEP root and spacing",
                        );
                        return None;
                    }
                };
                let decoded = match self.snapshots.project(&project.path, refusals.mode) {
                    Ok(project) => project,
                    Err(output) => {
                        refusals.stderr.push_str(&output.stderr);
                        refusals.count += 1;
                        return None;
                    }
                };
                let command = ImportCommand {
                    project: project.path,
                    sources: sources.iter().map(|s| self.resolve(s)).collect(),
                    ledger: self.ledger.to_path_buf(),
                    unit: unit.to_string(),
                    policy,
                };
                match self.snapshots.import(command, decoded, refusals.mode) {
                    Ok(stage) => Some(Step::Import(stage)),
                    Err(output) => {
                        refusals.stderr.push_str(&output.stderr);
                        refusals.count += 1;
                        None
                    }
                }
            }
            _ => {
                let cards = self.cards(verb, &named, refusals)?;
                let stage = self
                    .snapshots
                    .project(&project.path, refusals.mode)
                    .and_then(|decoded| {
                        self.snapshots
                            .solve(project.path, decoded, &cards, refusals.mode)
                    });
                match stage {
                    Ok(stage) => Some(if verb == "cooling.solve" {
                        Step::Solve(stage)
                    } else {
                        Step::Run(stage)
                    }),
                    Err(output) => {
                        refusals.stderr.push_str(&output.stderr);
                        refusals.count += 1;
                        None
                    }
                }
            }
        }
    }
}

/// Seconds and bytes a `(budget …)` clause declares, when stated.
fn declared_budget(budget: &Node) -> (Option<f64>, Option<u64>) {
    let (mut wall, mut mem) = (None, None);
    for clause in budget.items().unwrap_or(&[]).iter().skip(1) {
        let value = clause.items().and_then(|items| items.get(1));
        match (clause.head(), value.map(|v| &v.kind)) {
            (Some("wall"), Some(NodeKind::Qty { value, dims, .. })) if *dims == TIME => {
                wall = Some(*value);
            }
            (Some("mem"), Some(NodeKind::Count { value, unit })) if *unit != CountUnit::Cores => {
                mem = value.integral_bytes(*unit);
            }
            _ => {}
        }
    }
    (wall, mem)
}

fn read_program(path: &Path, refusals: &mut Refusals) -> Option<String> {
    let mut source = String::new();
    let read = std::fs::metadata(path)
        .map_err(|e| e.to_string())
        .and_then(|metadata| {
            if metadata.is_file() && metadata.len() <= MAX_PROJECT_BYTES {
                Ok(())
            } else {
                Err(format!(
                    "not a regular file within {MAX_PROJECT_BYTES} bytes"
                ))
            }
        })
        .and_then(|()| std::fs::File::open(path).map_err(|e| e.to_string()))
        .and_then(|file| {
            file.take(MAX_PROJECT_BYTES.saturating_add(1))
                .read_to_string(&mut source)
                .map_err(|e| e.to_string())
        });
    match read {
        Ok(_) if source.len() as u64 <= MAX_PROJECT_BYTES => Some(source),
        Ok(_) => {
            refusals.push(
                "frankenscript-input",
                "program grew past the size cap while being read",
                "retry against a stable program file",
            );
            None
        }
        Err(error) => {
            refusals.push(
                "frankenscript-input",
                format!("cannot read program: {error}"),
                "provide a readable UTF-8 *.fs or *.fs.json program",
            );
            None
        }
    }
}

pub(crate) fn run_program_path(program: &Path, ledger: &Path, mode: OutputMode) -> CommandOutput {
    program_path(program, ledger, mode, &ProgramOptions::default(), false)
}

pub(crate) fn run_program_options(
    program: &Path,
    ledger: &Path,
    mode: OutputMode,
    options: &ProgramOptions,
) -> CommandOutput {
    program_path(program, ledger, mode, options, false)
}

pub(crate) fn plan_program_path(program: &Path, mode: OutputMode) -> CommandOutput {
    let mut output = program_path(
        program,
        Path::new(""),
        mode,
        &ProgramOptions::default(),
        true,
    );
    output.stdout = output
        .stdout
        .replace("\"command\":\"run\"", "\"command\":\"plan\"")
        .replace("command=run\n", "command=plan\n");
    output.stderr = output
        .stderr
        .replace("\"command\":\"run\"", "\"command\":\"plan\"");
    output
}

fn program_path(
    program: &Path,
    ledger: &Path,
    mode: OutputMode,
    options: &ProgramOptions,
    plan_only: bool,
) -> CommandOutput {
    let started = std::time::Instant::now();
    program_path_with_clock(program, ledger, mode, options, plan_only, &|| {
        started.elapsed().as_secs_f64()
    })
}

/// Planning and execution share the entire admission and snapshot-binding path.
#[allow(clippy::too_many_lines)]
fn program_path_with_clock(
    program: &Path,
    ledger: &Path,
    mode: OutputMode,
    options: &ProgramOptions,
    plan_only: bool,
    clock: &dyn Fn() -> f64,
) -> CommandOutput {
    let label = program.to_string_lossy().into_owned();
    let mut refusals = Refusals {
        mode,
        label: label.clone(),
        stderr: String::new(),
        count: 0,
    };
    let Some(source) = read_program(program, &mut refusals) else {
        return refusals.finish(exit::INPUT);
    };
    let json = label.ends_with(".fs.json");
    let parsed = if json {
        fs_ir::json::parse(&source)
    } else {
        fs_ir::sexpr::parse(&source)
    };
    let node = match parsed {
        Ok(node) => node,
        Err(error) => {
            refusals.push("frankenscript-parse", error.detail, error.hint);
            return refusals.finish(exit::INPUT);
        }
    };

    // 1. Admission: the only authority for units, budgets, chart routing and capabilities.
    let (router, oracle) = canonical_geometry_router();
    let chart_requirements = collect_geometry_requirements(&node);
    let context = AdmissionContext {
        router: Some((&router, &oracle)),
        cost_freshness: None,
        chart_requirements,
        cost_models: std::collections::BTreeMap::new(),
        capability: None,
        regime: None,
        regime_policy: RegimePolicy::Warn,
    };
    let report = admit(&node, &context);
    let mut warnings = String::new();
    for finding in &report.findings {
        let fix = finding
            .fixes
            .first()
            .map_or_else(String::new, |fix| fix.action.clone());
        let code = format!("admission-{}", finding.check);
        if finding.severity == Severity::Reject {
            refusals.push(&code, finding.what.clone(), fix);
        } else {
            match mode {
                OutputMode::Text => {
                    let _ = writeln!(
                        warnings,
                        "WARN {}: {}",
                        escape_text(&code),
                        escape_text(&finding.what)
                    );
                }
                OutputMode::Json => {
                    warnings.push_str("{\"schema\":");
                    push_json_string(&mut warnings, DIAGNOSTIC_SCHEMA);
                    warnings.push_str(",\"command\":\"run\",\"severity\":\"warn\",\"code\":");
                    push_json_string(&mut warnings, &code);
                    warnings.push_str(",\"message\":");
                    push_json_string(&mut warnings, &finding.what);
                    warnings.push_str(",\"fix\":");
                    push_json_string(&mut warnings, &fix);
                    warnings.push_str("}\n");
                }
            }
        }
    }
    if !report.admitted {
        if refusals.count == 0 {
            refusals.push(
                "admission-rejected",
                report.diagnosis(),
                "apply the ranked fixes above",
            );
        }
        return refusals.finish(exit::REFUSED);
    }
    let Some(lowered_text) = report.lowering.lowered_canonical() else {
        refusals.push(
            "admission-identity",
            "admission returned no lowered identity",
            "report this as an fs-ir defect",
        );
        return refusals.finish(exit::REFUSED);
    };
    let program_hash = fs_blake3::hash_domain(PROGRAM_DOMAIN, lowered_text.as_bytes()).to_hex();
    let lowered = match fs_ir::VersionedProgram::parse_sexpr(lowered_text) {
        Ok(program) => program,
        Err(error) => {
            refusals.push("admission-identity", error.detail, error.hint);
            return refusals.finish(exit::REFUSED);
        }
    };
    let study = match Study::from_node(lowered.program()) {
        Ok(study) => study,
        Err(error) => {
            refusals.push("frankenscript-study", error.detail, error.hint);
            return refusals.finish(exit::REFUSED);
        }
    };

    // 2. Static binding: nothing executes unless every clause binds.
    let input_budget =
        stage_inputs::InputBudget::new(study.budget.and_then(|budget| declared_budget(budget).1));
    if let Err(message) = input_budget.charge(source.len() as u64 + lowered_text.len() as u64) {
        refusals.push(
            "frankenscript-input-budget",
            message,
            "raise the program memory allowance to retain its source and lowered form",
        );
        return refusals.finish(exit::REFUSED);
    }
    let mut binder = Binder {
        base: program
            .parent()
            .map_or_else(PathBuf::new, Path::to_path_buf),
        ledger,
        seed: study.seed,
        wall_seconds: study.budget.and_then(|budget| declared_budget(budget).0),
        native_studies: native_study::SnapshotCache::with_budget(input_budget.clone()),
        snapshots: stage_inputs::Snapshots::new(input_budget.clone()),
        projects: Vec::new(),
        studies: Vec::new(),
    };
    for (name, value) in &study.lets {
        if value.head() != Some("cooling.project") {
            refusals.push(
                "frankenscript-not-executable",
                format!(
                    "not executable: (let {name} …) binds `{}`, which has no stage binding",
                    value.head().unwrap_or("a literal")
                ),
                "v0 executes (let <name> (cooling.project \"p.fsim\" [:hash \"…\"])) bindings only",
            );
            continue;
        }
        let items = value.items().unwrap_or(&[]);
        let Some((positional, named)) = keywords(items, &mut refusals, "cooling.project") else {
            continue;
        };
        let path = match positional.as_slice() {
            [only] => string_of(only),
            _ => None,
        };
        let pin = named
            .iter()
            .find(|(key, _)| *key == "hash")
            .and_then(|(_, v)| string_of(v));
        let (Some(path), true) = (
            path,
            named
                .iter()
                .all(|(key, value)| *key == "hash" && string_of(value).is_some()),
        ) else {
            refusals.push(
                "frankenscript-argument",
                format!(
                    "(let {name} (cooling.project …)) takes one path string and an optional :hash"
                ),
                "write (cooling.project \"p.fsim\" :hash \"<project hash>\")",
            );
            continue;
        };
        let path = binder.resolve(path);
        let decoded = match binder.snapshots.project(&path, mode) {
            Ok(decoded) => decoded,
            Err(output) => {
                refusals.stderr.push_str(&output.stderr);
                refusals.count += 1;
                continue;
            }
        };
        let hash = decoded.hash().to_hex();
        if let Some(pin) = pin
            && pin != hash
        {
            refusals.push(
                "frankenscript-project-hash",
                format!(
                    "project `{}` hashes to {hash}, not the pinned {pin}",
                    path.display()
                ),
                "re-pin :hash after reviewing the project change, or restore the pinned project",
            );
        }
        let project_seed = decoded.spec.seeds.as_ref().map(|seeds| seeds.root);
        if project_seed != study.seed {
            refusals.push(
                "frankenscript-explicit-seed",
                format!(
                    "the study seed {:?} differs from the project's seeds.root {project_seed:?}",
                    study.seed
                ),
                "state the project's root seed in (seed …) so the program records the seed it runs",
            );
        }
        if let (Some(budget), Some(project_budget)) = (study.budget, decoded.spec.budgets.as_ref())
        {
            let (wall, mem) = declared_budget(budget);
            if let Some(wall) = wall
                && wall < project_budget.solve_time.value
            {
                refusals.push(
                    "frankenscript-explicit-budget",
                    format!(
                        "the study wall budget {wall} s is below the project's solve-time {} s",
                        project_budget.solve_time.value
                    ),
                    "raise (budget (wall …)) to cover the project's declared solve time",
                );
            }
            if let Some(mem) = mem
                && mem < project_budget.memory_bytes
            {
                refusals.push(
                    "frankenscript-explicit-budget",
                    format!(
                        "the study memory budget {mem} B is below the project's {} B",
                        project_budget.memory_bytes
                    ),
                    "raise (budget (mem …)) to cover the project's declared memory",
                );
            }
        }
        binder
            .projects
            .push(((*name).to_string(), ProjectBinding { path, hash }));
    }
    let mut steps = Vec::new();
    for clause in &study.body {
        if let Some(step) = binder.bind(clause, &mut refusals) {
            steps.push(step);
        }
    }
    if steps.is_empty() && refusals.count == 0 {
        refusals.push(
            "frankenscript-empty",
            "the study has no executable step",
            "add a (cooling.run project …) clause",
        );
    }
    let peak_workspace = steps
        .iter()
        .map(|step| step.budget_limits().1)
        .max()
        .unwrap_or(0);
    let memory = input_budget.declared_memory().unwrap_or(0);
    if peak_workspace
        .checked_add(input_budget.used())
        .is_none_or(|need| need > memory)
    {
        refusals.push("frankenscript-program-memory",
            format!("the program retains {} input bytes and reserves {peak_workspace} bytes for its largest stage, exceeding {memory} bytes", input_budget.used()),
            "raise both program and capability memory to cover retained inputs plus the largest sequential stage allowance");
    }
    let wall_limit = binder.wall_seconds.unwrap_or(0.0);
    for step in &steps {
        if step.budget_limits().0 > wall_limit {
            refusals.push(
                "frankenscript-explicit-budget",
                format!(
                    "{} declares {} s, above the program's {wall_limit} s",
                    step.verb(),
                    step.budget_limits().0
                ),
                "declare a program wall allowance covering every stage's numerical budget",
            );
        }
    }
    let mut meter = match continuation::WallBudget::new(wall_limit) {
        Ok(meter) => meter,
        Err(message) => {
            refusals.push(
                "frankenscript-explicit-budget",
                message,
                "declare a positive finite (budget (wall ...))",
            );
            return refusals.finish(exit::REFUSED);
        }
    };
    if refusals.count > 0 {
        let mut output = refusals.finish(exit::REFUSED);
        output.stderr = format!("{warnings}{}", output.stderr);
        return output;
    }

    let mut identities = binder.snapshots.identities();
    identities.extend(
        binder
            .native_studies
            .identities()
            .into_iter()
            .map(|(path, hash)| (path, hash.to_hex())),
    );
    identities.sort();
    let mut plan = String::from("{\"schema\":\"frankensim.program-plan.v1\",\"program_hash\":");
    push_json_string(&mut plan, &program_hash);
    plan.push_str(",\"build\":");
    push_json_string(
        &mut plan,
        &crate::version_info::current_build_identity().build_hash,
    );
    plan.push_str(",\"inputs\":[");
    for (index, (path, hash)) in identities.iter().enumerate() {
        if index > 0 {
            plan.push(',');
        }
        plan.push_str("{\"path\":");
        push_json_string(&mut plan, &path.to_string_lossy());
        plan.push_str(",\"hash\":");
        push_json_string(&mut plan, hash);
        plan.push('}');
    }
    plan.push_str("],\"executable\":");
    match executable_identity() {
        Ok(identity) => push_json_string(&mut plan, &identity.to_hex()),
        Err(message) => {
            refusals.push("frankenscript-executable", message,
                "make the running executable readable so continuation binds its exact producer build");
            return refusals.finish(exit::REFUSED);
        }
    }
    let _ = write!(plan, ",\"peak_workspace_bytes\":{peak_workspace}}}");
    let run_id = continuation::Journal::run_id(&plan);
    let explicit = |node: Option<&Node>| {
        node.map_or_else(
            || "null".to_string(),
            |node| {
                fs_ir::json::print(node)
                    .expect("admitted explicit has a canonical JSON representation")
            },
        )
    };
    let journal = if plan_only {
        None
    } else {
        match continuation::Journal::open(
            ledger,
            &plan,
            options.resume.as_deref(),
            study.seed.unwrap_or(0),
            explicit(study.versions),
            explicit(study.budget),
            explicit(study.capability),
        ) {
            Ok(journal) => Some(journal),
            Err(message) => {
                refusals.push("frankenscript-continuation", message,
                    "resume the same program and inputs against their original ledger, or start a distinct run in a new ledger");
                return refusals.finish(exit::REFUSED);
            }
        }
    };

    // 3. Reuse committed results, then execute only the missing suffix.
    let mut stderr = warnings;
    let mut records = Vec::with_capacity(steps.len());
    let mut status = exit::SUCCESS;
    let mut executed = 0_usize;
    let mut reused = 0_usize;
    if let Some(journal) = journal.as_ref() {
        // Verify the complete retained prefix before authorizing new effects.
        let mut prefix = Vec::new();
        let mut missing = false;
        let mut terminal = false;
        for (index, step) in steps.iter().enumerate() {
            match journal.completed(index, step.verb()) {
                Ok(Some(retained)) if !missing && !terminal => {
                    if meter.restore(retained.consumed_wall_s).is_err() {
                        refusals.push(
                            "frankenscript-continuation",
                            "program wall accounting is not a monotone committed prefix",
                            "restore an intact continuation ledger",
                        );
                        return refusals.finish(exit::REFUSED);
                    }
                    terminal = retained.output.exit_code != exit::SUCCESS;
                    prefix.push(retained.output);
                }
                Ok(None) => missing = true,
                other => {
                    let message = match other {
                        Err(message) => message,
                        _ => "program checkpoints do not form one committed prefix".into(),
                    };
                    refusals.push("frankenscript-continuation", message,
                        "inspect the retained producer result; an unfinished stage cannot be automatically replayed");
                    return refusals.finish(exit::REFUSED);
                }
            }
        }
        reused = prefix.len();
        for (step, output) in steps.iter().zip(prefix) {
            stderr.push_str(&output.stderr);
            records.push((step.verb(), output.exit_code, output.stdout));
            status = output.exit_code;
        }
        if status == exit::SUCCESS {
            for (index, step) in steps.iter().enumerate().skip(reused) {
                if meter.exhausted() {
                    status = exit::BUDGET;
                    break;
                }
                if options.steps.is_some_and(|limit| executed >= limit) {
                    break;
                }
                let op = match journal.begin(index, step.verb()) {
                    Ok(op) => op,
                    Err(message) => {
                        refusals.push(
                            "frankenscript-continuation",
                            message,
                            "continue only one invocation of this program at a time",
                        );
                        status = exit::REFUSED;
                        break;
                    }
                };
                let started = clock();
                let output = step.run(ledger);
                let recorded = meter
                    .charge(clock() - started)
                    .and_then(|()| journal.finish(op, index, step.verb(), &output, meter.consumed));
                executed += 1;
                stderr.push_str(&output.stderr);
                records.push((step.verb(), output.exit_code, output.stdout));
                if let Err(message) = recorded {
                    refusals.push("frankenscript-continuation", message,
                        "inspect the producer's retained effects; do not replay an uncommitted program boundary");
                    status = exit::REFUSED;
                    break;
                }
                status = output.exit_code;
                if status != exit::SUCCESS {
                    break;
                }
                if meter.exhausted() {
                    status = exit::BUDGET;
                    break;
                }
            }
        }
    }
    if meter.exhausted() && status == exit::SUCCESS {
        status = exit::BUDGET;
    }
    if status == exit::BUDGET && meter.exhausted() {
        refusals.push("frankenscript-program-wall",
            format!("aggregate program wall consumption {} s reached its {wall_limit} s allowance", meter.consumed),
            "the lifetime program allowance is exhausted; completed stages remain retained and cannot be charged again");
    }
    stderr.push_str(&refusals.stderr);
    let completed = status == exit::SUCCESS && records.len() == steps.len();
    let status_name = if plan_only {
        "planned"
    } else if completed {
        "completed"
    } else if status == exit::SUCCESS {
        "paused"
    } else {
        "stopped"
    };
    let catalog = fs_ir::catalog::Catalog::builtin();
    let catalog_only: Vec<_> = catalog
        .entries()
        .iter()
        .filter(|entry| {
            matches!(entry.kind, fs_ir::catalog::OperatorKind::CoreOperator)
                && !EXECUTABLE_VERBS.contains(&entry.name)
        })
        .map(|entry| entry.name)
        .collect();
    let stdout = match mode {
        OutputMode::Json => {
            let mut out = String::from("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            out.push_str(",\"command\":\"run\",\"status\":");
            push_json_string(&mut out, status_name);
            out.push_str(",\"subject\":");
            push_json_string(&mut out, &label);
            out.push_str(",\"study\":");
            push_json_string(&mut out, study.name);
            out.push_str(",\"program_hash\":");
            push_json_string(&mut out, &program_hash);
            out.push_str(",\"run_id\":");
            push_json_string(&mut out, &run_id);
            let _ = write!(
                out,
                ",\"consumed_wall_s\":{:.17e},\"input_bytes\":{},\"peak_workspace_bytes\":{peak_workspace},\"steps_executed\":{executed},\"steps_reused\":{reused},\"stages\":[",
                meter.consumed,
                input_budget.used()
            );
            for (index, step) in steps.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                push_json_string(&mut out, step.verb());
            }
            out.push(']');
            out.push_str(",\"catalog_only_operators\":[");
            for (index, name) in catalog_only.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                push_json_string(&mut out, name);
            }
            out.push_str("],\"optimization_binding\":\"file-backed thermal, elasticity, or assembly design study\"");
            out.push_str(",\"projects\":[");
            for (index, (name, binding)) in binder.projects.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                out.push_str("{\"name\":");
                push_json_string(&mut out, name);
                out.push_str(",\"path\":");
                push_json_string(&mut out, &binding.path.to_string_lossy());
                out.push_str(",\"hash\":");
                push_json_string(&mut out, &binding.hash);
                out.push('}');
            }
            out.push_str("],\"studies\":[");
            for (index, binding) in binder.studies.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                out.push_str("{\"path\":");
                push_json_string(&mut out, &binding.path.to_string_lossy());
                out.push_str(",\"hash\":");
                push_json_string(&mut out, &binding.hash);
                out.push('}');
            }
            out.push_str("],\"steps\":[");
            for (index, (verb, code, result)) in records.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                out.push_str("{\"verb\":");
                push_json_string(&mut out, verb);
                let _ = write!(out, ",\"exit\":{code},\"result\":");
                let trimmed = result.trim();
                out.push_str(if trimmed.is_empty() { "null" } else { trimmed });
                out.push('}');
            }
            let _ = writeln!(out, "],\"steps_planned\":{}}}", steps.len());
            out
        }
        OutputMode::Text => {
            let mut out = format!(
                "status={status_name}\ncommand=run\nsubject={}\nstudy={}\nprogram_hash={program_hash}\nrun_id={run_id}\nconsumed_wall_s={:.17e}\ninput_bytes={}\npeak_workspace_bytes={peak_workspace}\nsteps_executed={executed}\nsteps_reused={reused}\n",
                escape_text(&label),
                escape_text(study.name),
                meter.consumed,
                input_budget.used(),
            );
            if plan_only {
                for (index, step) in steps.iter().enumerate() {
                    let _ = writeln!(out, "stage={} verb={}", index + 1, step.verb());
                }
                let _ = writeln!(out, "catalog_only_operators={}", catalog_only.join(","));
                out.push_str("optimization_binding=file-backed thermal, elasticity, or assembly design study\n");
            }
            for (name, binding) in &binder.projects {
                let _ = writeln!(
                    out,
                    "project={} path={} hash={}",
                    escape_text(name),
                    escape_text(&binding.path.to_string_lossy()),
                    binding.hash
                );
            }
            for binding in &binder.studies {
                let _ = writeln!(
                    out,
                    "study_file={} hash={}",
                    escape_text(&binding.path.to_string_lossy()),
                    binding.hash
                );
            }
            for (index, (verb, code, result)) in records.iter().enumerate() {
                let _ = writeln!(out, "step={} verb={verb} exit={code}", index + 1);
                for line in result.lines() {
                    let _ = writeln!(out, "  {line}");
                }
            }
            let _ = writeln!(out, "steps_planned={}", steps.len());
            out
        }
    };
    CommandOutput {
        exit_code: status,
        stdout,
        stderr,
    }
}

#[cfg(test)]
#[path = "frankenscript/study_file_tests.rs"]
mod study_file_tests;

#[cfg(test)]
#[path = "frankenscript/program_tests.rs"]
mod program_tests;
