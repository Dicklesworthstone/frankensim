//! Ledger-backed execution, reporting, evidence packaging and receipt-only
//! comparison for `frankensim.system.v0` composition-kernel scenes
//! (bead `frankensim-rc-1109-root-3gc12.11.7`).
//!
//! `frankensim run <scene.json> <ledger.db>` admits the scene before opening
//! the ledger, steps the sealed `fs_system::System` deterministically, seals
//! content-addressed artifacts (source, JSON result, HTML/JSON engineering
//! reports, a format-9 `EvidencePackage` checked by `fs_checker::check`, and a
//! bound `frankensim.cli.system-run-receipt.v1`), and exports the report and
//! package next to the ledger. `report`, `package` and `compare` operate on
//! `system-<hash>` run IDs directly from retained ledger artifacts without
//! replaying physics.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::{ContentHash, hash_bytes, hash_domain};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ledger::{EdgeRole, FiveExplicits, Ledger, OpOutcome};
use fs_package::{Claim, EvidencePackage, Provenance};

use crate::cli_output::figure;
use crate::json_read::JsonValue;
use crate::kept_run::{self, KeptRun};
use crate::report::write_retained;
use crate::system_command::SystemScene;
use crate::workflow_ledger::put_input;
use crate::{
    CommandOutput, Diagnostic, OutputMode, RESULT_SCHEMA, escape_text, exit, format_diagnostic,
    format_result, push_json_string,
};

/// Schema of the sealed ledger receipt for a composition-kernel run.
pub const SYSTEM_RUN_RECEIPT_SCHEMA: &str = "frankensim.cli.system-run-receipt.v1";
const SYSTEM_REPORT_JSON_SCHEMA: &str = "frankensim.cli.system-report.v1";
const SYSTEM_SCENE_SCHEMA_V0: &str = "frankensim.system.v0";
const SYSTEM_SCENE_SCHEMA_V1: &str = "frankensim.system.v1";
const DRIVER: &str = "fs-system";
const RECEIPT_KIND: &str = "system-run-receipt";
const SOURCE_KIND: &str = "system-scene-source";
const RESULT_KIND: &str = "system-result-json";
const REPORT_HTML_KIND: &str = "system-report-html";
const REPORT_JSON_KIND: &str = "system-report-json";
const PACKAGE_KIND: &str = "system-package";
const MAX_SCENE_BYTES: u64 = 1024 * 1024;
const MAX_ARTIFACT_BYTES: u64 = 64 * 1024 * 1024;
const COMPARE_NO_CLAIM: &str = "this comparison projects retained ledger receipts of two completed composition-kernel runs without replaying physics and adds no physical, numerical, or validation authority; differences compare two Estimated discrete runs";

/// Return `true` when `path` is a bounded regular `.json` file whose parsed
/// top-level `"schema"` field equals `"frankensim.system.v0"` or
/// `"frankensim.system.v1"`.
pub(crate) fn looks_like_scene(path: &Path) -> bool {
    if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
        return false;
    }
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() || meta.len() > MAX_SCENE_BYTES {
        return false;
    }
    let Ok(file) = std::fs::File::open(path) else {
        return false;
    };
    let mut text = String::new();
    if file
        .take(MAX_SCENE_BYTES.saturating_add(1))
        .read_to_string(&mut text)
        .is_err()
        || text.len() as u64 > MAX_SCENE_BYTES
    {
        return false;
    }
    JsonValue::parse(&text).ok().is_some_and(|value| {
        matches!(
            value.str_field("schema"),
            Some(SYSTEM_SCENE_SCHEMA_V0 | SYSTEM_SCENE_SCHEMA_V1)
        )
    })
}

struct Failure {
    exit_code: u8,
    code: &'static str,
    message: String,
    fix: &'static str,
}

impl Failure {
    fn new(
        exit_code: u8,
        code: &'static str,
        message: impl Into<String>,
        fix: &'static str,
    ) -> Self {
        Self {
            exit_code,
            code,
            message: message.into(),
            fix,
        }
    }
}

impl From<fs_ledger::LedgerError> for Failure {
    fn from(error: fs_ledger::LedgerError) -> Self {
        Self::new(
            exit::REFUSED,
            "cli-system-ledger",
            error.to_string(),
            "check ledger path permissions and integrity",
        )
    }
}

fn render_failure(
    command: &'static str,
    subject: &str,
    mode: OutputMode,
    f: Failure,
) -> CommandOutput {
    let diagnostic = Diagnostic::new(command, f.code, f.message, f.fix).with_subject(subject);
    CommandOutput {
        exit_code: f.exit_code,
        stdout: format_result(mode, command, "refused", subject, None, 1),
        stderr: format_diagnostic(mode, &diagnostic),
    }
}

fn op_ir(scene_hash: ContentHash) -> String {
    format!(
        "{{\"driver\":{DRIVER:?},\"op_hash\":\"{}\"}}",
        hash_domain(
            "org.frankensim.fs-cli.system-run-op.v1",
            scene_hash.as_bytes()
        )
        .to_hex()
    )
}

fn json_f64(value: f64) -> String {
    if value.is_finite() {
        format!("{value:.17e}")
    } else {
        "null".to_owned()
    }
}

fn json_opt_f64(value: Option<f64>) -> String {
    value.map_or_else(|| "null".to_owned(), json_f64)
}

fn html_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
    out
}

fn quote(s: &str) -> String {
    let mut out = String::new();
    push_json_string(&mut out, s);
    out
}

fn read_scene_bytes(path: &Path) -> Result<Vec<u8>, Failure> {
    let meta = std::fs::metadata(path).map_err(|error| {
        Failure::new(
            exit::INPUT,
            "cli-system-scene-read",
            format!("cannot inspect scene `{}`: {error}", path.display()),
            "supply a readable frankensim.system.v1 or frankensim.system.v0 JSON file",
        )
    })?;
    if !meta.is_file() || meta.len() > MAX_SCENE_BYTES {
        return Err(Failure::new(
            exit::INPUT,
            "cli-system-scene-size",
            format!(
                "scene `{}` must be a regular file within {MAX_SCENE_BYTES} bytes",
                path.display()
            ),
            "supply a regular scene file within the 1 MiB cap",
        ));
    }
    let file = std::fs::File::open(path).map_err(|error| {
        Failure::new(
            exit::INPUT,
            "cli-system-scene-read",
            format!("cannot open scene `{}`: {error}", path.display()),
            "supply a readable frankensim.system.v1 or frankensim.system.v0 JSON file",
        )
    })?;
    let mut bytes = Vec::new();
    file.take(MAX_SCENE_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| {
            Failure::new(
                exit::INPUT,
                "cli-system-scene-read",
                format!("cannot read scene `{}`: {error}", path.display()),
                "supply a readable UTF-8 scene file",
            )
        })?;
    if bytes.len() as u64 > MAX_SCENE_BYTES {
        return Err(Failure::new(
            exit::INPUT,
            "cli-system-scene-size",
            format!(
                "scene `{}` exceeded {MAX_SCENE_BYTES} bytes while reading",
                path.display()
            ),
            "retry against a stable file within the 1 MiB cap",
        ));
    }
    Ok(bytes)
}

fn build_report_json(scene: &SystemScene, scene_hash: ContentHash) -> String {
    let (blocks, loops) = scene.plan_shape();
    let loop_tears = scene.plan_loops();
    let ledger = scene.ledger();
    let states = scene.final_states();
    let no_claim = scene.no_claim();

    let mut out = String::new();
    let _ = write!(
        out,
        "{{\"schema\":{},\"driver\":{},\"scene_path\":{},\"scene_hash\":{},\"source_identity\":{},\"time_s\":{},\"duration_s\":{},\"step_s\":{},\"steps\":{},\"iterations\":{},\"shortenings\":{},\"element_count\":{},\"connection_count\":{},\"plan\":{{\"blocks\":{blocks},\"loops\":{loops},\"loop_tears\":[",
        quote(SYSTEM_REPORT_JSON_SCHEMA),
        quote(DRIVER),
        quote(&scene.source_path().to_string_lossy()),
        quote(&scene_hash.to_hex()),
        quote(&scene.source_identity_hex()),
        json_f64(scene.time_s()),
        json_f64(scene.duration_s()),
        json_f64(scene.step_s()),
        scene.steps(),
        scene.iterations(),
        scene.shortenings(),
        scene.element_count(),
        scene.connection_count(),
    );
    for (idx, (unknowns, kept)) in loop_tears.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{{\"unknowns\":{unknowns},\"kept\":{kept}}}");
    }
    let _ = write!(
        out,
        "]}},\"totals\":{{\"stored_change_j\":{},\"boundary_energy_in_j\":{},\"sink_heat_j\":{},\"numerical_loss_j\":{},\"connection_defect_j\":{},\"energy_residual_j\":{},\"entropy_generated_j_per_k\":{},\"mass_residual_kg\":{}}},\"elements\":[",
        json_f64(ledger.stored_change_j()),
        json_f64(ledger.boundary_energy_in_j()),
        json_f64(ledger.sink_heat_j()),
        json_f64(ledger.numerical_loss_j()),
        json_f64(ledger.connection_defect_j()),
        json_f64(ledger.energy_residual_j()),
        json_f64(ledger.entropy_generated_j_per_k()),
        json_opt_f64(ledger.mass_residual_kg()),
    );
    for (idx, (name, kind, values)) in states.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"name\":{},\"kind\":{},\"state\":{{",
            quote(name),
            quote(kind)
        );
        for (vidx, (field, value)) in values.iter().enumerate() {
            if vidx > 0 {
                out.push(',');
            }
            let _ = write!(out, "{}:{}", quote(field), json_f64(*value));
        }
        out.push_str("}}");
    }
    let _ = write!(
        out,
        "],\"authority\":\"Estimated\",\"no_claim\":{}}}\n",
        quote(&no_claim)
    );
    out
}

fn build_report_html(scene: &SystemScene, scene_hash: ContentHash) -> String {
    let (blocks, loops) = scene.plan_shape();
    let loop_tears = scene.plan_loops();
    let ledger = scene.ledger();
    let states = scene.final_states();
    let no_claim = scene.no_claim();

    let tears_desc = if loop_tears.is_empty() {
        "none (acyclic)".to_owned()
    } else {
        loop_tears
            .iter()
            .map(|(u, k)| format!("{u} unknowns ({k} dense)"))
            .collect::<Vec<_>>()
            .join(", ")
    };

    let mut elem_rows = String::new();
    for (name, kind, values) in &states {
        let coords = values
            .iter()
            .map(|(k, v)| format!("{} = {:.9e}", html_escape(k), v))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(
            elem_rows,
            "<tr><td>{}</td><td>{}</td><td>{coords}</td></tr>",
            html_escape(name),
            html_escape(kind)
        );
    }

    let mut ledger_rows = String::new();
    for account in &ledger.nodes {
        let _ = writeln!(
            ledger_rows,
            "<tr><td>{}</td><td>{:.6e}</td><td>{:.6e}</td><td>{:.6e}</td><td>{:.6e}</td><td>{:.3e}</td></tr>",
            html_escape(&account.name),
            account.port_energy_in_j.value(),
            account.stored_change_j.value(),
            account.dissipated_j.value(),
            account.entropy_generated_j_per_k.value(),
            account.balance_defect_j.value(),
        );
    }

    format!(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>FrankenSim System Report: {title}</title>\
         <style>body{{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;line-height:1.45}}\
         table{{border-collapse:collapse;width:100%;margin:1rem 0}}th,td{{border:1px solid #cbd5e1;padding:0.4rem 0.6rem;text-align:left}}\
         th{{background:#f1f5f9}}.meta{{color:#475569;font-size:0.9rem}}.noclaim{{background:#fff7ed;border-left:4px solid #ea580c;padding:0.75rem 1rem}}</style>\
         </head><body>\
         <h1>Composition-Kernel Engineering Report</h1>\
         <p class=\"meta\">Scene: <code>{title}</code> | Content hash: <code>{hash}</code> | Authority: <strong>Estimated</strong></p>\
         <p class=\"noclaim\"><strong>No claim:</strong> {nc}</p>\
         <h2>Execution &amp; Structural Plan</h2>\
         <ul>\
           <li>Simulated time: <code>{time:.9e} s</code> of <code>{dur:.9e} s</code> (max step <code>{dt:.6e} s</code>)</li>\
           <li>Steps: <code>{steps}</code> | Interface iterations: <code>{iters}</code> | Shortenings: <code>{short}</code></li>\
           <li>Graph: <code>{elems}</code> elements, <code>{conns}</code> connections | Plan: <code>{blocks}</code> block(s), <code>{loops}</code> loop(s); loop tears: {tears}</li>\
         </ul>\
         <h2>Conservation Totals</h2>\
         <table><tr><th>Stored change [J]</th><th>Boundary energy in [J]</th><th>Sink heat [J]</th><th>Numerical loss [J]</th><th>Connection defect [J]</th><th>First-law residual [J]</th><th>Entropy generated [J/K]</th></tr>\
         <tr><td>{stored:.6e}</td><td>{bin:.6e}</td><td>{sink:.6e}</td><td>{nloss:.6e}</td><td>{cdef:.3e}</td><td>{eres:.3e}</td><td>{ent:.6e}</td></tr></table>\
         <h2>Final Element States</h2>\
         <table><tr><th>Element</th><th>Kind</th><th>State (SI)</th></tr>{elem_rows}</table>\
         <h2>Component Ledger Accounts</h2>\
         <table><tr><th>Component</th><th>Port energy in [J]</th><th>Stored change [J]</th><th>Dissipated [J]</th><th>Entropy [J/K]</th><th>Balance defect [J]</th></tr>{ledger_rows}</table>\
         </body></html>\n",
        title = html_escape(&scene.source_path().to_string_lossy()),
        hash = scene_hash.to_hex(),
        nc = html_escape(&no_claim),
        time = scene.time_s(),
        dur = scene.duration_s(),
        dt = scene.step_s(),
        steps = scene.steps(),
        iters = scene.iterations(),
        short = scene.shortenings(),
        elems = scene.element_count(),
        conns = scene.connection_count(),
        tears = html_escape(&tears_desc),
        stored = ledger.stored_change_j(),
        bin = ledger.boundary_energy_in_j(),
        sink = ledger.sink_heat_j(),
        nloss = ledger.numerical_loss_j(),
        cdef = ledger.connection_defect_j(),
        eres = ledger.energy_residual_j(),
        ent = ledger.entropy_generated_j_per_k(),
    )
}

fn build_package(
    scene: &SystemScene,
    scene_hash: ContentHash,
) -> Result<(String, ContentHash), Failure> {
    let ledger = scene.ledger();
    let no_claim = scene.no_claim();
    let (blocks, loops) = scene.plan_shape();
    let mut package = EvidencePackage::new(Provenance::new(
        format!("fs-cli/{}+{DRIVER}", env!("CARGO_PKG_VERSION")),
        hash_bytes(include_bytes!("../../../constellation.lock")).to_hex(),
    ));
    package = package.with_claim(Claim::estimated(
        "system.conservation.first-law",
        format!(
            "Discrete first-law ledger over {} steps (t = {:.9e} s, plan {} blocks / {} loops, scene {}): stored_change = {:.9e} J, boundary_energy_in = {:.9e} J, sink_heat = {:.9e} J, numerical_loss = {:.9e} J, connection_defect = {:.3e} J, residual = {:.3e} J. {}",
            scene.steps(),
            scene.time_s(),
            blocks,
            loops,
            scene_hash.to_hex(),
            ledger.stored_change_j(),
            ledger.boundary_energy_in_j(),
            ledger.sink_heat_j(),
            ledger.numerical_loss_j(),
            ledger.connection_defect_j(),
            ledger.energy_residual_j(),
            no_claim,
        ),
        "fs-system/window-ledger-first-law",
        ledger.energy_residual_j().abs(),
    ));
    package = package.with_claim(Claim::estimated(
        "system.conservation.second-law",
        format!(
            "Discrete second-law ledger over {} steps (scene {}): entropy_generated = {:.9e} J/K. {}",
            scene.steps(),
            scene_hash.to_hex(),
            ledger.entropy_generated_j_per_k(),
            no_claim,
        ),
        "fs-system/window-ledger-second-law",
        f64::INFINITY,
    ));
    for (name, kind, values) in scene.final_states() {
        let coords = values
            .iter()
            .map(|(k, v)| format!("{k}={v:.9e}"))
            .collect::<Vec<_>>()
            .join(", ");
        package = package.with_claim(Claim::estimated(
            format!("system.state.{name}"),
            format!(
                "Element `{name}` ({kind}) at t = {:.9e} s: {coords}. Authority: Estimated discrete trajectory.",
                scene.time_s()
            ),
            "fs-system/accepted-state",
            f64::INFINITY,
        ));
    }
    let root = package.try_merkle_root().map_err(|error| {
        Failure::new(
            exit::REFUSED,
            "cli-system-package",
            format!("failed to seal evidence package: {error}"),
            "report the packaging defect",
        )
    })?;
    let json = package.to_json().map_err(|error| {
        Failure::new(
            exit::REFUSED,
            "cli-system-package",
            format!("failed to serialize evidence package: {error}"),
            "report the packaging defect",
        )
    })?;
    let roundtrip = EvidencePackage::from_json(&json).map_err(|error| {
        Failure::new(
            exit::REFUSED,
            "cli-system-package-check",
            format!("sealed package did not round-trip: {error}"),
            "report the packaging defect",
        )
    })?;
    let check = fs_checker::check(&roundtrip);
    if !check.passed() || check.merkle_root() != root {
        return Err(Failure::new(
            exit::REFUSED,
            "cli-system-package-check",
            "solver-free checker refused the produced evidence package",
            "report the packaging defect; a refused package is never sealed",
        ));
    }
    Ok((json, root))
}

struct SealedRun {
    run_id: String,
    scene_hash: ContentHash,
    package_root: ContentHash,
    report_html_path: PathBuf,
    report_json_path: PathBuf,
    package_path: PathBuf,
    blocks: usize,
    loops: usize,
    loop_tears: Vec<(usize, usize)>,
    steps: u64,
    iterations: u64,
    shortenings: u64,
    time_s: f64,
    energy_residual_j: f64,
    entropy_generated_j_per_k: f64,
    /// Every element as the run left it: name, kind and the values of the sealed report.
    states: ElementStates,
    samples: usize,
    between: Vec<Between>,
}

type ElementStates = Vec<(String, String, Vec<(String, f64)>)>;

/// The smallest and the largest sample of a value, each with its time [s].
struct Between {
    name: String,
    low: (f64, f64),
    high: (f64, f64),
}

/// The sampled values that went beyond both their first and their last sample, by more than a hundredth of their
/// range. The end state does not show that they did.
fn between(samples: &[(f64, Vec<(String, f64)>)]) -> Vec<Between> {
    let mut places: BTreeMap<&str, usize> = BTreeMap::new();
    let mut seen: Vec<([f64; 2], Between)> = Vec::new();
    for (time, values) in samples {
        for (name, value) in values {
            if !value.is_finite() {
                continue;
            }
            let sample = (*value, *time);
            let at = *places.entry(name.as_str()).or_insert(seen.len());
            if at == seen.len() {
                let first = Between {
                    name: name.clone(),
                    low: sample,
                    high: sample,
                };
                seen.push(([*value; 2], first));
            }
            let (ends, reached) = &mut seen[at];
            ends[1] = *value;
            if *value < reached.low.0 {
                reached.low = sample;
            }
            if *value > reached.high.0 {
                reached.high = sample;
            }
        }
    }
    seen.into_iter()
        .filter_map(|([first, last], reached)| {
            let (low, high) = (reached.low.0, reached.high.0);
            let beyond = (high - first.max(last)).max(first.min(last) - low);
            (beyond > 0.01 * (high - low)).then_some(reached)
        })
        .collect()
}

/// A value as the answer prints it.
fn reading(key: &str, value: f64) -> String {
    if key.ends_with("temperature_k") {
        format!("{value:.2}")
    } else {
        figure(value)
    }
}

/// What the samples of a scene add to its end state.
fn between_text(samples: usize, between: &[Between]) -> String {
    const LINES: usize = 16;
    if samples == 0 {
        return "  only the end is known; a scene that sets `sample_every` (`sample_every_s` in v0) shows more\n"
            .to_owned();
    }
    if between.is_empty() {
        return String::new();
    }
    let mut out =
        format!("  before that, in {samples} samples (a peak between two samples is not seen)\n");
    for value in between.iter().take(LINES) {
        let said = |(number, time): (f64, f64)| {
            format!("{} at {} s", reading(&value.name, number), figure(time))
        };
        let _ = writeln!(
            out,
            "  {} from {} to {}",
            escape_text(&value.name),
            said(value.low),
            said(value.high)
        );
    }
    if between.len() > LINES {
        let _ = writeln!(out, "  and {} more values", between.len() - LINES);
    }
    out
}

/// The same for the `system` command, which keeps no record.
pub(crate) fn before_the_end(samples: &[(f64, Vec<(String, f64)>)]) -> String {
    between_text(samples.len(), &between(samples))
}

/// The same for a program that reads the record.
fn between_json(between: &[Between]) -> String {
    let rows = between.iter().map(|value| {
        format!(
            "{{\"name\":{},\"low\":{},\"low_time_s\":{},\"high\":{},\"high_time_s\":{}}}",
            quote(&value.name),
            json_f64(value.low.0),
            json_f64(value.low.1),
            json_f64(value.high.0),
            json_f64(value.high.1)
        )
    });
    format!("[{}]", rows.collect::<Vec<_>>().join(","))
}

/// What a finished scene says last: how every element ended up, and what its samples hold that the end does not show.
/// A long list is cut, because the report has all of it.
fn states_text(sealed: &SealedRun, ledger: &Path) -> String {
    const ELEMENTS: usize = 16;
    const VALUES: usize = 8;
    let states = &sealed.states;
    let mut out = format!("result\n  after {} s\n", figure(sealed.time_s));
    for (name, kind, values) in states.iter().take(ELEMENTS) {
        let mut said = values
            .iter()
            .take(VALUES)
            .map(|(key, value)| {
                if value.is_finite() {
                    format!("{key} {}", reading(key, *value))
                } else {
                    format!("{key} not computed")
                }
            })
            .collect::<Vec<_>>();
        if values.len() > VALUES {
            said.push(format!("and {} more", values.len() - VALUES));
        }
        if said.is_empty() {
            said.push("keeps no state".to_owned());
        }
        let _ = writeln!(
            out,
            "  {} ({kind}): {}",
            escape_text(name),
            escape_text(&said.join(", "))
        );
    }
    if states.len() > ELEMENTS {
        let _ = writeln!(out, "  and {} more elements", states.len() - ELEMENTS);
    }
    out.push_str(&between_text(sealed.samples, &sealed.between));
    let _ = writeln!(
        out,
        "  all values: frankensim explain {} {}",
        sealed.run_id,
        escape_text(&ledger.to_string_lossy())
    );
    out
}

/// The same states for a program that reads the record, with every value.
fn states_json(states: &ElementStates) -> String {
    let elements = states.iter().map(|(name, kind, values)| {
        let state = values
            .iter()
            .map(|(key, value)| format!("{}:{}", quote(key), json_f64(*value)))
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "{{\"name\":{},\"kind\":{},\"state\":{{{state}}}}}",
            quote(name),
            quote(kind)
        )
    });
    format!("[{}]", elements.collect::<Vec<_>>().join(","))
}

fn execute_and_seal(scene_path: &Path, ledger_path: &Path) -> Result<SealedRun, Failure> {
    // 1. Admit scene BEFORE touching or creating the ledger.
    let source_bytes = read_scene_bytes(scene_path)?;
    let scene_hash = hash_bytes(&source_bytes);
    let mut scene = SystemScene::from_bytes(&source_bytes, scene_path).map_err(|error| {
        Failure::new(
            error.exit_code,
            error.code,
            error.message,
            "fix the scene schema, parameters or connections and retry",
        )
    })?;

    // 2. Step the sealed System deterministically under Cx.
    let gate = CancelGate::new();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let key = StreamKey {
            seed: 0,
            kernel_id: 0,
            tile: 0,
            iteration: 0,
        };
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        scene.run(&cx)
    })
    .map_err(|error| {
        Failure::new(
            error.exit_code,
            error.code,
            error.message,
            "inspect the solver or conservation refusal and adjust scene settings",
        )
    })?;

    // 3. Project reports and verified format-9 EvidencePackage.
    let result_json = scene.render_json();
    let report_json = build_report_json(&scene, scene_hash);
    let report_html = build_report_html(&scene, scene_hash);
    let (package_json, package_root) = build_package(&scene, scene_hash)?;
    let (blocks, loops) = scene.plan_shape();
    let loop_tears = scene.plan_loops();

    // 4. Open ledger and atomically seal artifacts + receipt.
    let ledger_str = ledger_path.to_str().ok_or_else(|| {
        Failure::new(
            exit::INPUT,
            "cli-system-ledger-path",
            "ledger path is not valid UTF-8",
            "provide a UTF-8 ledger path",
        )
    })?;
    let ledger = Ledger::open(ledger_str)?;
    let versions = format!(
        "{{\"driver\":{DRIVER:?},\"crate\":{:?},\"constellation_lock\":\"{}\"}}",
        env!("CARGO_PKG_VERSION"),
        hash_bytes(include_bytes!("../../../constellation.lock")).to_hex()
    );
    let budget_json = format!(
        "{{\"duration_s\":{},\"step_s\":{},\"max_elements\":2000}}",
        json_f64(scene.duration_s()),
        json_f64(scene.step_s()),
    );
    let mut tears_json = String::from("[");
    for (idx, (u, k)) in loop_tears.iter().enumerate() {
        if idx > 0 {
            tears_json.push(',');
        }
        let _ = write!(tears_json, "{{\"unknowns\":{u},\"kept\":{k}}}");
    }
    tears_json.push(']');

    let source_hash = hash_bytes(&source_bytes);
    let result_hash = hash_bytes(result_json.as_bytes());
    let html_hash = hash_bytes(report_html.as_bytes());
    let rjson_hash = hash_bytes(report_json.as_bytes());
    let pkg_hash = hash_bytes(package_json.as_bytes());
    let receipt = format!(
        "{{\"schema\":{},\"driver\":{},\"scene_hash\":{},\"source\":{},\"result_json\":{},\"report_html\":{},\"report_json\":{},\"package\":{},\"package_root\":{},\"plan\":{{\"blocks\":{blocks},\"loops\":{loops},\"loop_tears\":{tears_json}}},\"time_s\":{},\"duration_s\":{},\"steps\":{},\"iterations\":{},\"shortenings\":{},\"element_count\":{},\"connection_count\":{},\"stages\":[\"system-admit\",\"system-lower\",\"system-plan\",\"system-step\",\"system-report\",\"system-package\"],\"authority\":\"Estimated\",\"no_claim\":{}}}",
        quote(SYSTEM_RUN_RECEIPT_SCHEMA),
        quote(DRIVER),
        quote(&scene_hash.to_hex()),
        quote(&source_hash.to_hex()),
        quote(&result_hash.to_hex()),
        quote(&html_hash.to_hex()),
        quote(&rjson_hash.to_hex()),
        quote(&pkg_hash.to_hex()),
        quote(&package_root.to_hex()),
        json_f64(scene.time_s()),
        json_f64(scene.duration_s()),
        scene.steps(),
        scene.iterations(),
        scene.shortenings(),
        scene.element_count(),
        scene.connection_count(),
        quote(&scene.no_claim()),
    );
    let receipt_hash = hash_bytes(receipt.as_bytes());
    let existing_run_id = format!("system-{}", receipt_hash.to_hex());

    let run_id = if ledger.sealed_or_begin_write(&receipt_hash)? {
        // Deterministic replay into the same ledger: verify the sealed receipt
        // and all linked artifacts/edges are intact, and reuse the existing
        // sealed run without minting a duplicate producer op.
        let _loaded = load_system_run(&ledger, &existing_run_id)?;
        existing_run_id
    } else {
        let seed = 0u64.to_le_bytes();
        let op_hash = op_ir(scene_hash);
        let sealed = (|| -> Result<String, Failure> {
            let op = ledger.begin_op(
                Some(scene_hash.as_bytes()),
                &op_hash,
                &FiveExplicits {
                    seed: &seed,
                    versions: &versions,
                    budget: &budget_json,
                    capability: "{\"ops\":[\"system.admit\",\"system.lower\",\"system.plan\",\"system.step\",\"system.report\",\"system.package\"]}",
                },
                0,
            )?;
            let source_art = put_input(&ledger, SOURCE_KIND, &source_bytes)?;
            ledger.link(op, &source_art.hash, EdgeRole::In)?;
            let result_art = ledger.put_artifact(RESULT_KIND, result_json.as_bytes(), None)?;
            ledger.link(op, &result_art.hash, EdgeRole::Out)?;
            let html_art = ledger.put_artifact(REPORT_HTML_KIND, report_html.as_bytes(), None)?;
            ledger.link(op, &html_art.hash, EdgeRole::Out)?;
            let rjson_art = ledger.put_artifact(REPORT_JSON_KIND, report_json.as_bytes(), None)?;
            ledger.link(op, &rjson_art.hash, EdgeRole::Out)?;
            let pkg_art = ledger.put_artifact(PACKAGE_KIND, package_json.as_bytes(), None)?;
            ledger.link(op, &pkg_art.hash, EdgeRole::Out)?;
            let receipt_art = ledger.put_artifact(RECEIPT_KIND, receipt.as_bytes(), None)?;
            ledger.link(op, &receipt_art.hash, EdgeRole::Out)?;
            if ledger.artifact_output_seal(&receipt_art.hash)?.is_none() {
                ledger.seal_artifact_output(&receipt_art.hash, op)?;
            }
            ledger.finish_op(op, OpOutcome::Ok, None, 1)?;
            Ok(format!("system-{}", receipt_art.hash.to_hex()))
        })();
        match sealed {
            Ok(id) => {
                if let Err(error) = ledger.commit() {
                    let _ = ledger.rollback();
                    return Err(error.into());
                }
                id
            }
            Err(error) => {
                let _ = ledger.rollback();
                return Err(error);
            }
        }
    };

    // 5. Export retained HTML report, JSON twin and .fspkg next to ledger.
    let dir = ledger_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    let report_html_path = dir.join(format!("{run_id}.report.html"));
    let report_json_path = dir.join(format!("{run_id}.report.json"));
    let package_path = dir.join(format!("{run_id}.fspkg"));
    for (dest, bytes) in [
        (&report_html_path, report_html.as_bytes()),
        (&report_json_path, report_json.as_bytes()),
        (&package_path, package_json.as_bytes()),
    ] {
        write_retained(dest, bytes).map_err(|why| {
            Failure::new(
                exit::REFUSED,
                "cli-export-output-conflict",
                why,
                "move the conflicting file aside; exports never overwrite a differing artifact",
            )
        })?;
    }

    let kledger = scene.ledger();
    Ok(SealedRun {
        run_id,
        scene_hash,
        package_root,
        report_html_path,
        report_json_path,
        package_path,
        blocks,
        loops,
        loop_tears,
        steps: scene.steps(),
        iterations: scene.iterations(),
        shortenings: scene.shortenings(),
        time_s: scene.time_s(),
        energy_residual_j: kledger.energy_residual_j(),
        entropy_generated_j_per_k: kledger.entropy_generated_j_per_k(),
        states: scene.final_states(),
        samples: scene.samples().len(),
        between: between(scene.samples()),
    })
}

/// Execute `frankensim [--json] run <scene.json> <ledger.db>`.
pub(crate) fn run_scene_path(
    scene_path: &Path,
    ledger_path: &Path,
    mode: OutputMode,
) -> CommandOutput {
    let subject = scene_path.to_string_lossy();
    let sealed = match execute_and_seal(scene_path, ledger_path) {
        Ok(sealed) => sealed,
        Err(failure) => return render_failure("run", &subject, mode, failure),
    };
    let stdout = match mode {
        OutputMode::Json => {
            let mut tears = String::from("[");
            for (idx, (u, k)) in sealed.loop_tears.iter().enumerate() {
                if idx > 0 {
                    tears.push(',');
                }
                let _ = write!(tears, "{{\"unknowns\":{u},\"kept\":{k}}}");
            }
            tears.push(']');
            format!(
                "{{\"schema\":{},\"command\":\"run\",\"status\":\"completed\",\"driver\":{},\"subject\":{},\"run\":{},\"scene_hash\":{},\"stages_completed\":6,\"plan\":{{\"blocks\":{},\"loops\":{},\"loop_tears\":{tears}}},\"time_s\":{},\"steps\":{},\"iterations\":{},\"shortenings\":{},\"energy_residual_j\":{},\"entropy_generated_j_per_k\":{},\"report_html\":{},\"report_json\":{},\"package\":{},\"package_root\":{},\"checker\":\"pass\",\"authority\":\"Estimated\",\"elements\":{},\"samples\":{},\"between\":{}}}\n",
                quote(RESULT_SCHEMA),
                quote(DRIVER),
                quote(&subject),
                quote(&sealed.run_id),
                quote(&sealed.scene_hash.to_hex()),
                sealed.blocks,
                sealed.loops,
                json_f64(sealed.time_s),
                sealed.steps,
                sealed.iterations,
                sealed.shortenings,
                json_f64(sealed.energy_residual_j),
                json_f64(sealed.entropy_generated_j_per_k),
                quote(&sealed.report_html_path.to_string_lossy()),
                quote(&sealed.report_json_path.to_string_lossy()),
                quote(&sealed.package_path.to_string_lossy()),
                quote(&sealed.package_root.to_hex()),
                states_json(&sealed.states),
                sealed.samples,
                between_json(&sealed.between),
            )
        }
        OutputMode::Text => format!(
            "status=completed\ncommand=run\ndriver={DRIVER}\nsubject={}\nrun={}\nscene_hash={}\nstages_completed=6\nplan_blocks={}\nplan_loops={}\ntime_s={:.9e}\nsteps={}\niterations={}\nshortenings={}\nenergy_residual_j={:.3e}\nentropy_generated_j_per_k={:.6e}\nreport_html={}\nreport_json={}\npackage={}\npackage_root={}\nchecker=pass\nauthority=Estimated\n{}",
            escape_text(&subject),
            sealed.run_id,
            sealed.scene_hash.to_hex(),
            sealed.blocks,
            sealed.loops,
            sealed.time_s,
            sealed.steps,
            sealed.iterations,
            sealed.shortenings,
            sealed.energy_residual_j,
            sealed.entropy_generated_j_per_k,
            escape_text(&sealed.report_html_path.to_string_lossy()),
            escape_text(&sealed.report_json_path.to_string_lossy()),
            escape_text(&sealed.package_path.to_string_lossy()),
            sealed.package_root.to_hex(),
            states_text(&sealed, ledger_path),
        ),
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

struct LoadedSystemRun {
    receipt: JsonValue,
    report_html: Vec<u8>,
    report_json: Vec<u8>,
    package_json: Vec<u8>,
    package_root: String,
    scene_hash: String,
}

/// Read an artifact of a run. A result must carry its own label; an input may carry the label of the command that
/// stored it first (see [`put_input`]).
fn read_kind(
    ledger: &Ledger,
    hash: ContentHash,
    kind: &str,
    role: EdgeRole,
) -> Result<Vec<u8>, Failure> {
    let info = ledger.artifact_info(&hash)?.ok_or_else(|| {
        Failure::new(
            exit::REFUSED,
            "cli-system-artifact-missing",
            format!("missing {kind} artifact {}", hash.to_hex()),
            "regenerate the run in this ledger",
        )
    })?;
    if role == EdgeRole::Out && info.kind != kind {
        return Err(Failure::new(
            exit::REFUSED,
            "cli-system-artifact-kind",
            format!("expected artifact kind `{kind}`, found `{}`", info.kind),
            "regenerate the run; retained receipt points to a mismatched artifact",
        ));
    }
    ledger
        .get_artifact_bounded(&hash, MAX_ARTIFACT_BYTES)?
        .ok_or_else(|| {
            Failure::new(
                exit::REFUSED,
                "cli-system-artifact-missing",
                format!("missing bytes for {kind} artifact {}", hash.to_hex()),
                "regenerate the run in this ledger",
            )
        })
}

fn load_system_run(ledger: &Ledger, run_id: &str) -> Result<LoadedSystemRun, Failure> {
    let hash = run_id
        .strip_prefix("system-")
        .and_then(ContentHash::from_hex)
        .ok_or_else(|| {
            Failure::new(
                exit::INPUT,
                "cli-system-run-id",
                format!("`{run_id}` is not `system-` followed by a 64-digit receipt hash"),
                "pass the run id printed by `frankensim run <scene.json> <ledger.db>`",
            )
        })?;
    let receipt_bytes = read_kind(ledger, hash, RECEIPT_KIND, EdgeRole::Out)?;
    let receipt_text = std::str::from_utf8(&receipt_bytes).map_err(|error| {
        Failure::new(
            exit::REFUSED,
            "cli-system-receipt",
            format!("retained system receipt is not UTF-8: {error}"),
            "regenerate the run",
        )
    })?;
    let receipt = JsonValue::parse(receipt_text).map_err(|error| {
        Failure::new(
            exit::REFUSED,
            "cli-system-receipt",
            format!("retained system receipt does not parse: {error}"),
            "regenerate the run",
        )
    })?;
    if receipt.str_field("schema") != Some(SYSTEM_RUN_RECEIPT_SCHEMA) {
        return Err(Failure::new(
            exit::REFUSED,
            "cli-system-receipt",
            "unsupported system receipt schema",
            "regenerate the run with the current CLI",
        ));
    }
    let scene_hash_hex = receipt
        .str_field("scene_hash")
        .ok_or_else(|| {
            Failure::new(
                exit::REFUSED,
                "cli-system-receipt",
                "system receipt missing scene_hash",
                "regenerate the run",
            )
        })?
        .to_owned();
    let scene_hash = ContentHash::from_hex(&scene_hash_hex).ok_or_else(|| {
        Failure::new(
            exit::REFUSED,
            "cli-system-receipt",
            "system receipt has invalid scene_hash",
            "regenerate the run",
        )
    })?;
    let producer = ledger.artifact_output_seal(&hash)?.ok_or_else(|| {
        Failure::new(
            exit::REFUSED,
            "cli-system-receipt-unsealed",
            "system receipt has no sealed producing operation",
            "regenerate the run; exports refuse unsealed receipts",
        )
    })?;
    let op = ledger.op(producer)?.ok_or_else(|| {
        Failure::new(
            exit::REFUSED,
            "cli-system-receipt-unsealed",
            "producing operation for system receipt is missing",
            "regenerate the run",
        )
    })?;
    if op.session.as_deref() != Some(scene_hash.as_bytes().as_slice())
        || op.ir != op_ir(scene_hash)
        || op.outcome.as_deref() != Some("ok")
        || !ledger.edge_exists(producer, &hash, EdgeRole::Out)?
    {
        return Err(Failure::new(
            exit::REFUSED,
            "cli-system-receipt-binding",
            "system receipt is not bound to its sealed producing operation",
            "regenerate the run",
        ));
    }

    let mut load_linked = |key: &str, kind: &str, role: EdgeRole| -> Result<Vec<u8>, Failure> {
        let h = receipt
            .str_field(key)
            .and_then(ContentHash::from_hex)
            .ok_or_else(|| {
                Failure::new(
                    exit::REFUSED,
                    "cli-system-receipt",
                    format!("system receipt missing `{key}` hash"),
                    "regenerate the run",
                )
            })?;
        if !ledger.edge_exists(producer, &h, role)? {
            return Err(Failure::new(
                exit::REFUSED,
                "cli-system-receipt-binding",
                format!("system receipt `{key}` lacks ledger lineage edge"),
                "regenerate the run",
            ));
        }
        read_kind(ledger, h, kind, role)
    };
    let _source = load_linked("source", SOURCE_KIND, EdgeRole::In)?;
    let _result = load_linked("result_json", RESULT_KIND, EdgeRole::Out)?;
    let report_html = load_linked("report_html", REPORT_HTML_KIND, EdgeRole::Out)?;
    let report_json = load_linked("report_json", REPORT_JSON_KIND, EdgeRole::Out)?;
    let package_json = load_linked("package", PACKAGE_KIND, EdgeRole::Out)?;
    let package_root = receipt
        .str_field("package_root")
        .ok_or_else(|| {
            Failure::new(
                exit::REFUSED,
                "cli-system-receipt",
                "system receipt missing `package_root`",
                "regenerate the run",
            )
        })?
        .to_owned();

    Ok(LoadedSystemRun {
        receipt,
        report_html,
        report_json,
        package_json,
        package_root,
        scene_hash: scene_hash_hex,
    })
}

fn open_existing_ledger(ledger_path: Option<&Path>) -> Result<(Ledger, PathBuf), Failure> {
    let path = ledger_path.filter(|p| p.is_file()).ok_or_else(|| {
        Failure::new(
            exit::INPUT,
            "cli-system-ledger-missing",
            "export or compare of a system-* run requires an existing ledger file",
            "pass the ledger path that `frankensim run` wrote into",
        )
    })?;
    let path_str = path.to_str().ok_or_else(|| {
        Failure::new(
            exit::INPUT,
            "cli-system-ledger-path",
            "ledger path is not valid UTF-8",
            "provide a UTF-8 ledger path",
        )
    })?;
    let ledger = Ledger::open(path_str)?;
    let dir = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    Ok((ledger, dir))
}

/// Explain a finished scene from the report it kept.
pub(crate) fn explain(
    run_id: &str,
    ledger_path: Option<&Path>,
    level: Option<fs_report::ExplainLevel>,
    mode: OutputMode,
) -> CommandOutput {
    let result = (|| -> Result<KeptRun, Failure> {
        let (ledger, _) = open_existing_ledger(ledger_path)?;
        let loaded = load_system_run(&ledger, run_id)?;
        let report = String::from_utf8_lossy(&loaded.report_json).into_owned();
        let asked = JsonValue::parse(&report)
            .ok()
            .and_then(|report| Some(format!("frankensim run {}", report.str_field("scene_path")?)));
        let kept = |key: &str| loaded.receipt.str_field(key).unwrap_or_default().to_owned();
        Ok(KeptRun {
            verb: "system".to_owned(),
            asked,
            input: loaded.scene_hash.clone(),
            authority: kept("authority"),
            no_claim: kept("no_claim"),
            result: report,
        })
    })();
    match result {
        Ok(run) => kept_run::explain(run_id, &run, ledger_path.unwrap_or(Path::new("")), level, mode),
        Err(failure) => render_failure("explain", run_id, mode, failure),
    }
}

/// Export `report` or `package` for a `system-<hash>` run from retained ledger artifacts.
pub(crate) fn export(
    command: &'static str,
    run_id: &str,
    ledger_path: Option<&Path>,
    mode: OutputMode,
) -> CommandOutput {
    let result = (|| -> Result<CommandOutput, Failure> {
        let (ledger, dir) = open_existing_ledger(ledger_path)?;
        let loaded = load_system_run(&ledger, run_id)?;
        if command == "package" {
            let text = std::str::from_utf8(&loaded.package_json).map_err(|_| {
                Failure::new(
                    exit::REFUSED,
                    "cli-export-package-parse",
                    "retained system package is not UTF-8",
                    "regenerate the run",
                )
            })?;
            let package = EvidencePackage::from_json(text).map_err(|error| {
                Failure::new(
                    exit::REFUSED,
                    "cli-export-package-parse",
                    format!("retained system package does not parse: {error}"),
                    "regenerate the run",
                )
            })?;
            let check = fs_checker::check(&package);
            if !check.passed() {
                return Err(Failure::new(
                    exit::REFUSED,
                    "cli-export-package-check",
                    "solver-free checker refused the retained system package",
                    "regenerate the run",
                ));
            }
            let merkle_root = check.merkle_root().to_hex();
            if merkle_root != loaded.package_root {
                return Err(Failure::new(
                    exit::REFUSED,
                    "cli-export-package-check",
                    format!(
                        "receipt records package root {} but retained bytes hash to {merkle_root}",
                        loaded.package_root
                    ),
                    "regenerate the run",
                ));
            }
            let dest = dir.join(format!("{run_id}.fspkg"));
            write_retained(&dest, &loaded.package_json).map_err(|why| {
                Failure::new(
                    exit::REFUSED,
                    "cli-export-output-conflict",
                    why,
                    "move the existing file aside; exports never overwrite a differing artifact",
                )
            })?;
            let claim_count = package.declared_claims_unverified().len();
            let stdout = match mode {
                OutputMode::Json => format!(
                    "{{\"schema\":{},\"command\":\"package\",\"status\":\"ok\",\"subject\":{},\"run\":{},\"package\":{},\"merkle_root\":{},\"claim_count\":{claim_count},\"checker\":\"pass\",\"authority\":\"structural-integrity-only\"}}\n",
                    quote(RESULT_SCHEMA),
                    quote(run_id),
                    quote(run_id),
                    quote(&dest.to_string_lossy()),
                    quote(&merkle_root),
                ),
                OutputMode::Text => format!(
                    "status=ok\ncommand=package\nsubject={run_id}\nrun={run_id}\npackage={}\nmerkle_root={merkle_root}\nclaim_count={claim_count}\nchecker=pass\nauthority=structural-integrity-only\n",
                    escape_text(&dest.to_string_lossy()),
                ),
            };
            Ok(CommandOutput {
                exit_code: exit::SUCCESS,
                stdout,
                stderr: String::new(),
            })
        } else {
            let html_dest = dir.join(format!("{run_id}.report.html"));
            let json_dest = dir.join(format!("{run_id}.report.json"));
            for (dest, bytes) in [
                (&html_dest, loaded.report_html.as_slice()),
                (&json_dest, loaded.report_json.as_slice()),
            ] {
                write_retained(dest, bytes).map_err(|why| {
                    Failure::new(
                        exit::REFUSED,
                        "cli-export-output-conflict",
                        why,
                        "move the existing file aside; exports never overwrite a differing artifact",
                    )
                })?;
            }
            let content_hash = hash_bytes(&loaded.report_json).to_hex();
            let stdout = match mode {
                OutputMode::Json => format!(
                    "{{\"schema\":{},\"command\":\"report\",\"status\":\"ok\",\"subject\":{},\"run\":{},\"report_html\":{},\"report_json\":{},\"content_hash\":{},\"authority\":\"projection-of-retained-receipts\",\"verification\":\"sealed-evidence\"}}\n",
                    quote(RESULT_SCHEMA),
                    quote(run_id),
                    quote(run_id),
                    quote(&html_dest.to_string_lossy()),
                    quote(&json_dest.to_string_lossy()),
                    quote(&content_hash),
                ),
                OutputMode::Text => format!(
                    "status=ok\ncommand=report\nsubject={run_id}\nrun={run_id}\nreport_html={}\nreport_json={}\ncontent_hash={content_hash}\nauthority=projection-of-retained-receipts\nverification=sealed-evidence\n",
                    escape_text(&html_dest.to_string_lossy()),
                    escape_text(&json_dest.to_string_lossy()),
                ),
            };
            Ok(CommandOutput {
                exit_code: exit::SUCCESS,
                stdout,
                stderr: String::new(),
            })
        }
    })();
    match result {
        Ok(out) => out,
        Err(failure) => render_failure(command, run_id, mode, failure),
    }
}

fn extract_state_map(report_json: &JsonValue) -> Result<BTreeMap<String, f64>, Failure> {
    let elements = report_json
        .get("elements")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| {
            Failure::new(
                exit::REFUSED,
                "cli-compare-receipt-shape",
                "retained system report JSON missing `elements` array",
                "regenerate the run",
            )
        })?;
    let mut map = BTreeMap::new();
    for element in elements {
        let name = element.str_field("name").ok_or_else(|| {
            Failure::new(
                exit::REFUSED,
                "cli-compare-receipt-shape",
                "retained system report element missing `name`",
                "regenerate the run",
            )
        })?;
        let state = element
            .get("state")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| {
                Failure::new(
                    exit::REFUSED,
                    "cli-compare-receipt-shape",
                    format!("retained system report element `{name}` missing `state` object"),
                    "regenerate the run",
                )
            })?;
        for (field, val) in state {
            if let Some(num) = val.as_f64() {
                let key = format!("{name}.{field}");
                if map.insert(key.clone(), num).is_some() {
                    return Err(Failure::new(
                        exit::REFUSED,
                        "cli-compare-receipt-shape",
                        format!("duplicate state coordinate `{key}` in retained report"),
                        "regenerate the run",
                    ));
                }
            }
        }
    }
    Ok(map)
}

fn delta_pair(left: Option<f64>, right: Option<f64>) -> (Option<f64>, Option<f64>, &'static str) {
    match (left, right) {
        (None, Some(_)) => (None, None, "added"),
        (Some(_), None) => (None, None, "removed"),
        (None, None) => (None, None, "same"),
        (Some(l), Some(r)) => {
            let delta = r - l;
            let finite_delta = delta.is_finite().then_some(delta);
            let rel = if l != 0.0 && delta.is_finite() {
                let ratio = delta / l.abs();
                ratio.is_finite().then_some(ratio)
            } else {
                None
            };
            let class = if l == r { "same" } else { "changed" };
            (finite_delta, rel, class)
        }
    }
}

/// Compare two `system-<hash>` runs from retained ledger artifacts without replaying physics.
pub(crate) fn compare(
    left_run: &str,
    right_run: &str,
    ledger_path: Option<&Path>,
    mode: OutputMode,
) -> CommandOutput {
    let subject = format!("{left_run}..{right_run}");
    if !left_run.starts_with("system-") || !right_run.starts_with("system-") {
        return render_failure(
            "compare",
            &subject,
            mode,
            Failure::new(
                exit::REFUSED,
                "cli-compare-kind-mismatch",
                "both runs must be composition-kernel `system-*` runs to compare them together",
                "compare two `system-*` runs or two project solve runs",
            ),
        );
    }
    let result = (|| -> Result<CommandOutput, Failure> {
        let (ledger, _) = open_existing_ledger(ledger_path)?;
        let left = load_system_run(&ledger, left_run)?;
        let right = load_system_run(&ledger, right_run)?;
        let left_report_text = std::str::from_utf8(&left.report_json).map_err(|_| {
            Failure::new(
                exit::REFUSED,
                "cli-compare-receipt-shape",
                "left report JSON is not UTF-8",
                "regenerate the run",
            )
        })?;
        let right_report_text = std::str::from_utf8(&right.report_json).map_err(|_| {
            Failure::new(
                exit::REFUSED,
                "cli-compare-receipt-shape",
                "right report JSON is not UTF-8",
                "regenerate the run",
            )
        })?;
        let left_report = JsonValue::parse(left_report_text).map_err(|error| {
            Failure::new(
                exit::REFUSED,
                "cli-compare-receipt-shape",
                format!("left report JSON does not parse: {error}"),
                "regenerate the run",
            )
        })?;
        let right_report = JsonValue::parse(right_report_text).map_err(|error| {
            Failure::new(
                exit::REFUSED,
                "cli-compare-receipt-shape",
                format!("right report JSON does not parse: {error}"),
                "regenerate the run",
            )
        })?;
        let left_states = extract_state_map(&left_report)?;
        let right_states = extract_state_map(&right_report)?;

        let keys: BTreeSet<String> = left_states
            .keys()
            .chain(right_states.keys())
            .cloned()
            .collect();
        let mut state_rows = Vec::with_capacity(keys.len());
        let mut any_changed = left.scene_hash != right.scene_hash;
        for key in keys {
            let lv = left_states.get(&key).copied();
            let rv = right_states.get(&key).copied();
            let (delta, rel, class) = delta_pair(lv, rv);
            if class != "same" {
                any_changed = true;
            }
            state_rows.push((key, lv, rv, delta, rel, class));
        }

        let total_keys = [
            "stored_change_j",
            "boundary_energy_in_j",
            "sink_heat_j",
            "numerical_loss_j",
            "connection_defect_j",
            "energy_residual_j",
            "entropy_generated_j_per_k",
            "mass_residual_kg",
        ];
        let mut total_rows = Vec::with_capacity(total_keys.len());
        for key in total_keys {
            let lv = left_report
                .path(&["totals", key])
                .and_then(JsonValue::as_f64);
            let rv = right_report
                .path(&["totals", key])
                .and_then(JsonValue::as_f64);
            let (delta, rel, class) = delta_pair(lv, rv);
            if class != "same" {
                any_changed = true;
            }
            total_rows.push((key, lv, rv, delta, rel, class));
        }

        let steps_left = left.receipt.f64_field("steps").unwrap_or(0.0) as u64;
        let steps_right = right.receipt.f64_field("steps").unwrap_or(0.0) as u64;
        if steps_left != steps_right {
            any_changed = true;
        }
        let same_scene = left.scene_hash == right.scene_hash;

        let stdout = match mode {
            OutputMode::Json => {
                let mut out = String::new();
                let _ = write!(
                    out,
                    "{{\"schema\":{},\"command\":\"compare\",\"status\":\"ok\",\"driver\":{},\"subject\":{},\"left_run\":{},\"right_run\":{},\"scene_hash_left\":{},\"scene_hash_right\":{},\"same_scene\":{same_scene},\"changed\":{any_changed},\"steps_left\":{steps_left},\"steps_right\":{steps_right},\"totals\":[",
                    quote(RESULT_SCHEMA),
                    quote(DRIVER),
                    quote(&subject),
                    quote(left_run),
                    quote(right_run),
                    quote(&left.scene_hash),
                    quote(&right.scene_hash),
                );
                for (idx, (key, lv, rv, delta, rel, class)) in total_rows.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    let _ = write!(
                        out,
                        "{{\"name\":{},\"left\":{},\"right\":{},\"delta\":{},\"rel_delta\":{},\"classification\":{}}}",
                        quote(key),
                        json_opt_f64(*lv),
                        json_opt_f64(*rv),
                        json_opt_f64(*delta),
                        json_opt_f64(*rel),
                        quote(class),
                    );
                }
                out.push_str("],\"states\":[");
                for (idx, (key, lv, rv, delta, rel, class)) in state_rows.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    let _ = write!(
                        out,
                        "{{\"name\":{},\"left\":{},\"right\":{},\"delta\":{},\"rel_delta\":{},\"classification\":{}}}",
                        quote(key),
                        json_opt_f64(*lv),
                        json_opt_f64(*rv),
                        json_opt_f64(*delta),
                        json_opt_f64(*rel),
                        quote(class),
                    );
                }
                let _ = write!(
                    out,
                    "],\"authority\":\"projection-of-retained-receipts\",\"verification\":\"sealed-evidence\",\"no_claim\":{}}}\n",
                    quote(COMPARE_NO_CLAIM),
                );
                out
            }
            OutputMode::Text => {
                let mut out = format!(
                    "status=ok\ncommand=compare\ndriver={DRIVER}\nsubject={subject}\nleft_run={left_run}\nright_run={right_run}\nscene_hash_left={}\nscene_hash_right={}\nsame_scene={same_scene}\nchanged={any_changed}\nsteps_left={steps_left}\nsteps_right={steps_right}\n",
                    left.scene_hash, right.scene_hash
                );
                for (key, lv, rv, delta, _, class) in &total_rows {
                    let _ = writeln!(
                        out,
                        "total.{key}={} -> {} delta={} classification={class}",
                        json_opt_f64(*lv),
                        json_opt_f64(*rv),
                        json_opt_f64(*delta),
                    );
                }
                for (key, lv, rv, delta, _, class) in &state_rows {
                    let _ = writeln!(
                        out,
                        "state.{}={} -> {} delta={} classification={class}",
                        escape_text(key),
                        json_opt_f64(*lv),
                        json_opt_f64(*rv),
                        json_opt_f64(*delta),
                    );
                }
                let _ = writeln!(
                    out,
                    "authority=projection-of-retained-receipts\nverification=sealed-evidence\nno_claim={}",
                    escape_text(COMPARE_NO_CLAIM)
                );
                out
            }
        };
        Ok(CommandOutput {
            exit_code: exit::SUCCESS,
            stdout,
            stderr: String::new(),
        })
    })();
    match result {
        Ok(out) => out,
        Err(failure) => render_failure("compare", &subject, mode, failure),
    }
}
