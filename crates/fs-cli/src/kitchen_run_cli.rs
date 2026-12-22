//! Native CLI entry point for `frankensim [--json] kitchen-run <request.json> <out_dir> [--ledger <ledger.db>]`.
//!
//! Kept separate from [`crate::kitchen_run`] so `apps/kitchen-lab/engine-run` can compile
//! `kitchen_run.rs` directly for `wasm32-unknown-unknown` without pulling native-only
//! ledger sealing (`workflow_ledger`, `fs-package`), preflight budgets, or wall-clock
//! timing (`std::time::Instant::now`).

#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use fs_blake3::hash_bytes;
use fs_scenario::kitchen::{JsonValue, write_canonical_json};

use crate::kitchen_run::{
    KITCHEN_RUN_AUTHORITY, KITCHEN_RUN_REPORT_FILE, KITCHEN_RUN_REPORT_SCHEMA, read_bounded_utf8,
    screen_request_in,
};
use crate::{
    CommandOutput, Diagnostic, MAX_PROJECT_BYTES, OutputMode, RESULT_SCHEMA, escape_text, exit,
    push_json_string, refusal,
};

const EQUIPMENT_DIMENSIONS_TSV: &str =
    include_str!("../../../assets/kitchens/specs/equipment_dimensions.tsv");

const KITCHEN_RUN_USAGE: &str =
    "frankensim [--json] kitchen-run <request.json|request.fsim> <out_dir> [--ledger <ledger.db>] [--emit-fsim <out.fsim>]";
const KITCHEN_RUN_NO_CLAIM: &str = "PreOperationalDesignScreen/NoRegulatoryCertification; every quantity is an Estimated pre-operational design screen and not regulatory, code, or HACCP certification; staff motion, epoch conservation ledger, and cooking lethality are not run here";

fn parse_kitchen_run_args(
    args: &[OsString],
) -> Result<(&Path, &Path, Option<&Path>, Option<&Path>), String> {
    let mut positional: Vec<&Path> = Vec::with_capacity(2);
    let mut ledger_path: Option<&Path> = None;
    let mut emit_fsim_path: Option<&Path> = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--ledger" {
            if ledger_path.is_some() {
                return Err("`--ledger` may be stated at most once".to_owned());
            }
            let Some(val) = args.get(i + 1) else {
                return Err("`--ledger` requires a ledger file path".to_owned());
            };
            if val.to_str().is_some_and(|s| s.starts_with('-')) {
                return Err("`--ledger` requires a ledger file path".to_owned());
            }
            ledger_path = Some(Path::new(val));
            i += 2;
        } else if args[i] == "--emit-fsim" {
            if emit_fsim_path.is_some() {
                return Err("`--emit-fsim` may be stated at most once".to_owned());
            }
            let Some(val) = args.get(i + 1) else {
                return Err("`--emit-fsim` requires an output `.fsim` file path".to_owned());
            };
            if val.to_str().is_some_and(|s| s.starts_with('-')) {
                return Err("`--emit-fsim` requires an output `.fsim` file path".to_owned());
            }
            emit_fsim_path = Some(Path::new(val));
            i += 2;
        } else if args[i].to_str().is_some_and(|s| s.starts_with('-')) {
            return Err(format!("unexpected flag `{}`", args[i].to_string_lossy()));
        } else {
            positional.push(Path::new(&args[i]));
            i += 1;
        }
    }
    let [request_path, out_dir] = positional.as_slice() else {
        return Err(
            "arguments do not match `kitchen-run <request.json|request.fsim> <out_dir> [--ledger <ledger.db>] [--emit-fsim <out.fsim>]`"
                .to_owned(),
        );
    };
    Ok((*request_path, *out_dir, ledger_path, emit_fsim_path))
}

fn build_kitchen_claims(
    report: &JsonValue,
    request_hash: &str,
    report_blake3: &str,
) -> Vec<fs_package::Claim> {
    use fs_package::Claim;
    let (assembly_hash, metrics_count, flags_count, not_computed_count) = match report {
        JsonValue::Object(map) => {
            let ah = match map.get("assembly_hash") {
                Some(JsonValue::String(s)) => s.as_str(),
                _ => "unknown",
            };
            let mc = match map.get("metrics") {
                Some(JsonValue::Array(a)) => a.len(),
                _ => 0,
            };
            let fc = match map.get("flags") {
                Some(JsonValue::Array(a)) => a.len(),
                _ => 0,
            };
            let nc = match map.get("not_computed") {
                Some(JsonValue::Array(a)) => a.len(),
                _ => 0,
            };
            (ah, mc, fc, nc)
        }
        _ => ("unknown", 0, 0, 0),
    };
    vec![
        Claim::estimated(
            "kitchen-run.authority",
            format!(
                "Commercial kitchen screen ({KITCHEN_RUN_REPORT_SCHEMA}, authority={KITCHEN_RUN_AUTHORITY}, request={request_hash}, assembly={assembly_hash}, report_blake3={report_blake3}): {KITCHEN_RUN_NO_CLAIM}"
            ),
            "cli.kitchen-run/authority-screen",
            f64::INFINITY,
        ),
        Claim::estimated(
            "kitchen-run.screening-summary",
            format!(
                "Kitchen screening counts (assembly={assembly_hash}, report_blake3={report_blake3}): metrics={metrics_count}, flags={flags_count}, not_computed={not_computed_count}. Authority: {KITCHEN_RUN_AUTHORITY} (Estimated)."
            ),
            "cli.kitchen-run/screening-summary",
            f64::INFINITY,
        ),
    ]
}

/// Run the CLI `frankensim kitchen-run ...` subcommand.
#[must_use]
#[allow(clippy::too_many_lines)] // top-level CLI entry with optional ledger sealing
pub fn run(args: &[OsString], json: bool) -> CommandOutput {
    let mode = if json {
        OutputMode::Json
    } else {
        OutputMode::Text
    };
    let usage = |detail: &str| {
        let diag = Diagnostic::new(
            "kitchen-run",
            "cli-kitchen-run-usage",
            detail,
            KITCHEN_RUN_USAGE,
        );
        refusal(mode, exit::USAGE, &diag, None)
    };
    if args
        .iter()
        .any(|a| a == "--help" || a == "-h" || a == "help")
    {
        return CommandOutput {
            exit_code: exit::SUCCESS,
            stdout: format!(
                "Usage:\n  {KITCHEN_RUN_USAGE}\n\nScreens one kitchen described as data: layout, circuits, gas, hoods, walk-in doors and peak demand.\nPass --ledger <ledger.db> to record durable fs-ledger provenance and a sealed format-9 EvidencePackage.\n"
            ),
            stderr: String::new(),
        };
    }
    let (request_path, out_dir, ledger_path, emit_fsim_path) = match parse_kitchen_run_args(args) {
        Ok(parsed) => parsed,
        Err(detail) => return usage(&detail),
    };
    let mut text = match read_bounded_utf8(request_path) {
        Ok(text) => text,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-run",
                "cli-kitchen-run-input",
                e,
                "pass a readable UTF-8 JSON or lowered `.fsim` request",
            );
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };
    if request_path.extension().and_then(|e| e.to_str()) == Some("fsim")
        || text.trim_start().starts_with('(')
    {
        match crate::workflow_fsim_lowering::lift_fsim_to_json(&text) {
            Ok((schema, lifted))
                if schema == crate::workflow_fsim_lowering::KITCHEN_LOWERING_SCHEMA =>
            {
                text = lifted;
            }
            Ok((schema, _)) => {
                let diag = Diagnostic::new(
                    "kitchen-run",
                    "kitchen-run-fsim-schema",
                    format!(
                        "lowered .fsim carries schema `{schema}`, expected `{}`",
                        crate::workflow_fsim_lowering::KITCHEN_LOWERING_SCHEMA
                    ),
                    "pass a `.fsim` lowered from a frankensim.kitchen_run_request.v1 JSON request",
                );
                return refusal(mode, exit::REFUSED, &diag, None);
            }
            Err(err) => {
                let diag = Diagnostic::new(
                    "kitchen-run",
                    err.code,
                    err.message,
                    "pass an untampered `.fsim` lowered via `--emit-fsim`",
                );
                return refusal(mode, exit::REFUSED, &diag, None);
            }
        }
    }
    if let Some(emit_path) = emit_fsim_path {
        let lowered = match crate::workflow_fsim_lowering::lower_kitchen_run_json_to_fsim(&text) {
            Ok(fsim) => fsim,
            Err(err) => {
                let diag = Diagnostic::new(
                    "kitchen-run",
                    err.code,
                    err.message,
                    "fix the kitchen-run JSON request before lowering to `.fsim`",
                );
                return refusal(mode, exit::REFUSED, &diag, None);
            }
        };
        if let Err(why) = crate::report::write_retained(emit_path, lowered.as_bytes()) {
            let diag = Diagnostic::new(
                "kitchen-run",
                "kitchen-run-emit-fsim",
                why,
                "choose a new `--emit-fsim` path or remove the differing file",
            );
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    }
    let request_dir = request_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let preflight_pipe = crate::preflight_budget::pipeline_for_kitchen(
        "kitchen-run",
        (text.len() / 256).max(1),
        1,
        1,
    );
    let preflight_cfg = crate::preflight_budget::PreflightConfig::default();
    if let crate::preflight_budget::PreflightVerdict::Refused {
        refusal: pf_refusal,
        ..
    } = crate::preflight_budget::evaluate_preflight(&preflight_pipe, &preflight_cfg)
    {
        let diag = Diagnostic::new(
            "kitchen-run",
            "kitchen-run-budget",
            format!(
                "tropical pre-flight refused: {} ({})",
                pf_refusal.message, pf_refusal.code
            ),
            pf_refusal.fix,
        );
        return refusal(
            mode,
            exit::BUDGET,
            &diag,
            Some(("kitchen-run", "budget_exceeded", "request", None, 1)),
        );
    }
    let started = std::time::Instant::now();
    let report = match screen_request_in(&text, request_dir) {
        Ok(report) => report,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-run",
                "kitchen-run-refused",
                e,
                "fix the request; every fixture needs front_facing and the assembly must validate",
            );
            return refusal(
                mode,
                exit::REFUSED,
                &diag,
                Some(("kitchen-run", "refused", "request", None, 1)),
            );
        }
    };
    let wall_s = started.elapsed().as_secs_f64();
    let payload = match write_canonical_json(&report) {
        Ok(payload) => payload,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-run",
                "kitchen-run-encode",
                e.to_string(),
                "report a bug",
            );
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let out_file = out_dir.join(KITCHEN_RUN_REPORT_FILE);
    let part = out_dir.join(format!("{KITCHEN_RUN_REPORT_FILE}.part"));
    let written = fs::create_dir_all(out_dir)
        .and_then(|()| fs::write(&part, payload.as_bytes()))
        .and_then(|()| fs::rename(&part, &out_file));
    if let Err(e) = written {
        let diag = Diagnostic::new(
            "kitchen-run",
            "cli-kitchen-run-io",
            format!("cannot write `{}`: {e}", out_file.display()),
            "check output directory permissions",
        );
        return refusal(mode, exit::INPUT, &diag, None);
    }
    let digest = hash_bytes(payload.as_bytes()).to_string();
    let sealed = if let Some(lp) = ledger_path {
        let request_hash = hash_bytes(text.as_bytes()).to_hex();
        let claims = build_kitchen_claims(&report, &request_hash, &digest);
        let budget_json = format!(
            "{{\"max_request_bytes\":{MAX_PROJECT_BYTES},\"utility_demand_window_s\":900}}"
        );
        match crate::workflow_ledger::seal_run(crate::workflow_ledger::SealRequest {
            kind: crate::workflow_ledger::WorkflowKind::KitchenRun,
            ledger_path: lp,
            source_bytes: text.as_bytes(),
            extra_inputs: vec![crate::workflow_ledger::ExtraInput {
                kind: "kitchen-equipment-spec",
                bytes: EQUIPMENT_DIMENSIONS_TSV.as_bytes().to_vec(),
            }],
            deterministic_result_json: payload.as_bytes(),
            seed: 0,
            budget_json: &budget_json,
            authority: KITCHEN_RUN_AUTHORITY,
            evidence: "Estimated",
            no_claim: KITCHEN_RUN_NO_CLAIM,
            claims,
            wall_s,
        }) {
            Ok(sealed) => Some((lp, sealed)),
            Err(err) => {
                let diag = Diagnostic::new("kitchen-run", err.code, err.message, err.fix);
                return refusal(mode, err.exit_code, &diag, None);
            }
        }
    } else {
        None
    };
    let stdout = match mode {
        OutputMode::Json => {
            let mut s = String::with_capacity(payload.len() + 512);
            s.push_str("{\"schema\":");
            push_json_string(&mut s, RESULT_SCHEMA);
            s.push_str(",\"command\":\"kitchen-run\",\"status\":\"ok\",\"authority\":");
            push_json_string(&mut s, KITCHEN_RUN_AUTHORITY);
            s.push_str(",\"artifact_path\":");
            push_json_string(&mut s, &out_file.to_string_lossy());
            s.push_str(",\"report_blake3\":");
            push_json_string(&mut s, &digest);
            s.push_str(",\"report\":");
            s.push_str(&payload);
            if let Some((lp, ref sealed)) = sealed {
                s.push_str(",\"run\":");
                push_json_string(&mut s, &sealed.run_id);
                s.push_str(",\"ledger\":");
                push_json_string(&mut s, &lp.to_string_lossy());
                s.push_str(",\"source_artifact\":");
                push_json_string(&mut s, &sealed.source_hash.to_hex());
                s.push_str(",\"result_artifact\":");
                push_json_string(&mut s, &sealed.result_hash.to_hex());
                s.push_str(",\"package\":");
                push_json_string(&mut s, &sealed.package_path.to_string_lossy());
                s.push_str(",\"package_root\":");
                push_json_string(&mut s, &sealed.package_root.to_hex());
                s.push_str(",\"checker\":\"pass\"");
            }
            s.push_str("}\n");
            s
        }
        OutputMode::Text => {
            let mut s = format!(
                "status=ok\ncommand=kitchen-run\nauthority={KITCHEN_RUN_AUTHORITY}\nartifact={}\nreport_blake3={digest}\n",
                escape_text(&out_file.to_string_lossy())
            );
            if let Some((lp, ref sealed)) = sealed {
                let _ = write!(
                    s,
                    "run={}\nledger={}\nsource_artifact={}\nresult_artifact={}\npackage={}\npackage_root={}\nchecker=pass\n",
                    sealed.run_id,
                    escape_text(&lp.to_string_lossy()),
                    sealed.source_hash.to_hex(),
                    sealed.result_hash.to_hex(),
                    escape_text(&sealed.package_path.to_string_lossy()),
                    sealed.package_root.to_hex(),
                );
            }
            s
        }
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}
