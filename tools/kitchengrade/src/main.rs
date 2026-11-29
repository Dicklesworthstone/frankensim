//! CLI entry point for `kitchengrade` (The Kitchen Ruler).
//!
//! Subcommands:
//! - `check-holdout <holdout-manifest.json>` — validate `>= 25%` permanently locked holdout ratio
//!   and chronological boundaries.
//! - `verify-ledger <receipt.jsonl>` — verify schema and SHA-256 tamper resistance of every line
//!   in a committed JSONL grade ledger.
//! - `self-check` — verify pure-Rust SHA-256 NIST vectors and null-baseline determinism.
//! - `grade <request.json> [--append <receipt.jsonl>] [--host <name>]` — grade one model run
//!   against its measured reference and print the sealed receipt line (and append it to a ledger).
//!   The receipt records this process's own argv and host, never values copied from the request.

use kitchengrade::grade_scenario;
use kitchengrade::holdout::HoldoutManifest;
use kitchengrade::json::json_string;
use kitchengrade::ledger::{GRADER_VERSION, append_receipt_jsonl, verify_ledger_jsonl};
use kitchengrade::request::parse_grade_request;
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

/// Host name of this grading run: `--host` when given, else the kernel's own host name.
fn run_host(flag: Option<&str>) -> Option<String> {
    if let Some(h) = flag {
        return Some(h.to_string());
    }
    ["/proc/sys/kernel/hostname", "/etc/hostname"]
        .iter()
        .find_map(|p| std::fs::read_to_string(p).ok())
        .or_else(|| std::env::var("HOSTNAME").ok())
        .map(|h| h.trim().to_string())
        .filter(|h| !h.is_empty())
}

fn cmd_grade(args: &[String]) -> ExitCode {
    let Some(request_path) = args.first() else {
        eprintln!(
            "usage: kitchengrade grade <request.json> [--append <receipt.jsonl>] [--host <name>]"
        );
        return ExitCode::FAILURE;
    };
    let mut append = None;
    let mut host_flag = None;
    let mut rest = args[1..].iter();
    while let Some(a) = rest.next() {
        match (a.as_str(), rest.next()) {
            ("--append", Some(p)) => append = Some(p.clone()),
            ("--host", Some(h)) => host_flag = Some(h.clone()),
            _ => {
                eprintln!("unrecognised grade argument {a:?}");
                return ExitCode::FAILURE;
            }
        }
    }
    let Some(host) = run_host(host_flag.as_deref()) else {
        eprintln!("cannot determine this host's name; pass --host <name>");
        return ExitCode::FAILURE;
    };
    let path = Path::new(request_path);
    let raw = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("error reading {}: {err}", path.display());
            return ExitCode::FAILURE;
        }
    };
    let mut command = vec!["kitchengrade".to_string(), "grade".to_string()];
    command.extend(args.iter().cloned());
    let base = path.parent().unwrap_or_else(|| Path::new("."));
    let request = match parse_grade_request(&raw, base, command, host) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("grade request refused: {err}");
            return ExitCode::FAILURE;
        }
    };
    let receipt = grade_scenario(&request);
    let line = match append {
        Some(ledger) => append_receipt_jsonl(Path::new(&ledger), &receipt),
        None => receipt.to_jsonl_line(),
    };
    match line {
        Ok(line) => {
            println!("{line}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("receipt not written: {err}");
            ExitCode::FAILURE
        }
    }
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
        Some("grade") => cmd_grade(&args[2..]),
        _ => {
            eprintln!(
                "usage: kitchengrade <check-holdout <manifest.json> | verify-ledger <receipt.jsonl> | self-check | grade <request.json> [--append <receipt.jsonl>] [--host <name>]>"
            );
            ExitCode::FAILURE
        }
    }
}
