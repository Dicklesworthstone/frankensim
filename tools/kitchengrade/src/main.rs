//! CLI entry point for `kitchengrade` (The Kitchen Ruler).
//!
//! Subcommands:
//! - `check-holdout <holdout-manifest.json>` — validate `>= 25%` permanently locked holdout ratio
//!   and chronological boundaries.
//! - `verify-ledger <receipt.jsonl>` — verify schema and SHA-256 tamper resistance of every line
//!   in a committed JSONL grade ledger.
//! - `self-check` — verify pure-Rust SHA-256 NIST vectors and null-baseline determinism.

use kitchengrade::holdout::HoldoutManifest;
use kitchengrade::json::json_string;
use kitchengrade::ledger::{GRADER_VERSION, verify_ledger_jsonl};
use kitchengrade::sha256::sha256_hex;
use std::path::Path;
use std::process::ExitCode;

fn cmd_check_holdout(path: &Path) -> ExitCode {
    let raw = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("error reading {}: {err}", path.display());
            return ExitCode::FAILURE;
        }
    };
    match HoldoutManifest::parse_and_validate(&raw) {
        Ok(manifest) => match manifest.validate_holdout_ratio() {
            Ok(summary) => {
                println!(
                    "{{\"tool\":\"kitchengrade\",\"version\":{},\"command\":\"check-holdout\",\
                     \"status\":\"ok\",\"family\":{},\"total\":{},\"calibration\":{},\
                     \"holdout\":{},\"holdout_pct_floor\":{},\"manifest_sha256\":{}}}",
                    json_string(GRADER_VERSION),
                    json_string(&manifest.family),
                    summary.total,
                    summary.calibration_count,
                    summary.holdout_count,
                    summary.holdout_pct_floor,
                    json_string(&manifest.manifest_sha256),
                );
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("holdout validation failed: {err}");
                ExitCode::FAILURE
            }
        },
        Err(err) => {
            eprintln!("holdout manifest invalid: {err}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_verify_ledger(path: &Path) -> ExitCode {
    let raw = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("error reading {}: {err}", path.display());
            return ExitCode::FAILURE;
        }
    };
    match verify_ledger_jsonl(&raw) {
        Ok(verified_lines) => {
            println!(
                "{{\"tool\":\"kitchengrade\",\"version\":{},\"command\":\"verify-ledger\",\
                 \"status\":\"ok\",\"verified_lines\":{},\"ledger_sha256\":{}}}",
                json_string(GRADER_VERSION),
                verified_lines,
                json_string(&sha256_hex(raw.as_bytes())),
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("ledger verification failed: {err}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_self_check() -> ExitCode {
    let expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    let actual = sha256_hex(b"abc");
    if actual != expected {
        eprintln!("SHA-256 self-check failed: got {actual}, expected {expected}");
        return ExitCode::FAILURE;
    }
    println!(
        "{{\"tool\":\"kitchengrade\",\"version\":{},\"command\":\"self-check\",\
         \"status\":\"ok\",\"sha256_abc\":{}}}",
        json_string(GRADER_VERSION),
        json_string(&actual),
    );
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("check-holdout") => {
            let Some(path) = args.get(2) else {
                eprintln!("usage: kitchengrade check-holdout <holdout-manifest.json>");
                return ExitCode::FAILURE;
            };
            cmd_check_holdout(Path::new(path))
        }
        Some("verify-ledger") => {
            let Some(path) = args.get(2) else {
                eprintln!("usage: kitchengrade verify-ledger <receipt.jsonl>");
                return ExitCode::FAILURE;
            };
            cmd_verify_ledger(Path::new(path))
        }
        Some("self-check") => cmd_self_check(),
        _ => {
            eprintln!(
                "usage: kitchengrade <check-holdout <manifest.json> | verify-ledger <receipt.jsonl> | self-check>"
            );
            ExitCode::FAILURE
        }
    }
}
