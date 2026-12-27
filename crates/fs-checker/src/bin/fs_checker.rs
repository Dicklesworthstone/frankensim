//! Standalone solver-free CLI binary for verifying format-9 `EvidencePackage`
//! files out-of-process (`KM7.1` / Proposal 12 / Round-2 TRAP 4.2).
//!
//! This binary is intentionally unreferenced from `crates/fs-checker/src/lib.rs`
//! so the library crate remains free of standard-output prints and retains its
//! minimal solver-free dependency cone (`fs-package` -> `fs-blake3`,
//! `fs-crosswalk`, `fs-evidence`).

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs::File;
use std::io::Read as _;
use std::path::PathBuf;
use std::process::ExitCode;

use fs_checker::{
    CHECKER_PROTOCOL_VERSION, CHECKER_SUPPORTED_PACKAGE_FORMAT, CheckReport, ContentHash,
    IntegrityStatus, OriginStatus, SemanticStatus, SignatureStatus, Verdict,
};

const MAX_PACKAGE_BYTES: u64 = 64 * 1024 * 1024;
const CLI_SCHEMA: &str = "frankensim.checker.cli.v1";

const EXIT_PASS: u8 = 0;
const EXIT_USAGE: u8 = 2;
const EXIT_INPUT: u8 = 3;
const EXIT_FAIL: u8 = 4;

fn push_json_string(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn format_error(code: &str, message: &str, json: bool) -> String {
    if !json {
        return format!(
            "ERROR {code}: {}\nFIX: see `fs-checker --help`\n",
            plain(message)
        );
    }
    let mut out = String::from("{\"schema\":");
    push_json_string(&mut out, CLI_SCHEMA);
    let _ = write!(
        out,
        ",\"checker_protocol_version\":{CHECKER_PROTOCOL_VERSION},\"package_format\":{CHECKER_SUPPORTED_PACKAGE_FORMAT},\"verdict\":\"fail\",\"error_code\":"
    );
    push_json_string(&mut out, code);
    out.push_str(",\"error\":");
    push_json_string(&mut out, message);
    out.push_str("}\n");
    out
}

fn format_report_json(report: &CheckReport, path: &str) -> String {
    let verdict = match report.verdict() {
        Verdict::Pass => "pass",
        Verdict::Fail => "fail",
    };
    let integrity = match report.integrity_status() {
        IntegrityStatus::Verified => "verified",
        IntegrityStatus::Refused => "refused",
    };
    let semantic = match report.semantic_status() {
        SemanticStatus::NotProvided => "not-provided",
        SemanticStatus::Verified => "verified",
        SemanticStatus::Refused => "refused",
        SemanticStatus::NotRun => "not-run",
    };
    let origin = match report.origin_status() {
        OriginStatus::Authenticated => "authenticated",
        OriginStatus::Refused => "refused",
        OriginStatus::NotRun => "not-run",
    };
    let signature = match report.signature() {
        SignatureStatus::Unsigned => "unsigned",
        SignatureStatus::Unverified(_) => "unverified",
        SignatureStatus::Authenticated(_) => "authenticated",
        SignatureStatus::Refused { .. } => "refused",
    };
    let b = report.breakdown();

    let mut out = String::with_capacity(512);
    out.push_str("{\"breakdown\":{\"estimated\":");
    let _ = write!(
        out,
        "{},\"validated\":{},\"verified\":{},\"waived\":{}}},\"checker_protocol_version\":{CHECKER_PROTOCOL_VERSION},\"decision_hash\":",
        b.estimated, b.validated, b.verified, b.waived
    );
    push_json_string(&mut out, &report.decision_hash().to_hex());
    out.push_str(",\"findings\":[");
    for (idx, finding) in report.findings().iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"detail\":");
        push_json_string(&mut out, &finding.detail);
        out.push_str(",\"kind\":");
        push_json_string(&mut out, finding.kind);
        out.push('}');
    }
    out.push_str("],\"integrity_status\":");
    push_json_string(&mut out, integrity);
    out.push_str(",\"merkle_root\":");
    push_json_string(&mut out, &report.merkle_root().to_hex());
    out.push_str(",\"origin_status\":");
    push_json_string(&mut out, origin);
    let _ = write!(
        out,
        ",\"package_format\":{CHECKER_SUPPORTED_PACKAGE_FORMAT},\"path\":"
    );
    push_json_string(&mut out, path);
    out.push_str(",\"schema\":");
    push_json_string(&mut out, CLI_SCHEMA);
    out.push_str(",\"semantic_status\":");
    push_json_string(&mut out, semantic);
    out.push_str(",\"signature_status\":");
    push_json_string(&mut out, signature);
    out.push_str(",\"verdict\":");
    push_json_string(&mut out, verdict);
    out.push_str("}\n");
    out
}

/// Text without control characters: a name or a finding may come from a file that somebody else wrote.
fn plain(text: &str) -> String {
    text.chars()
        .map(|c| if c.is_control() { '\u{fffd}' } else { c })
        .collect()
}

/// The result for a person. A package that agrees with its own root may still have been written anew by somebody else, so a
/// check without the sender's root says so.
fn format_report_text(report: &CheckReport, path: &str, rooted: bool) -> String {
    let passed = report.passed();
    let mut out = format!("verdict={}\n", if passed { "pass" } else { "fail" });
    if !passed {
        for finding in report.findings() {
            let _ = writeln!(out, "  {}: {}", finding.kind, plain(&finding.detail));
        }
        out.push_str("  do not rely on this file; ask the sender for it again\n");
        return out;
    }
    let root = report.merkle_root().to_hex();
    let _ = writeln!(out, "merkle_root={root}");
    let b = report.breakdown();
    let claims: Vec<String> = [
        (b.verified, "verified"),
        (b.validated, "validated"),
        (b.estimated, "estimated"),
        (b.waived, "waived"),
    ]
    .into_iter()
    .filter(|(count, _)| *count > 0)
    .map(|(count, kind)| format!("{count} {kind}"))
    .collect();
    if !claims.is_empty() {
        let _ = writeln!(out, "  claims: {}", claims.join(", "));
    }
    if rooted {
        out.push_str("  this is the package with the root that you gave, unchanged\n");
    } else {
        let _ = writeln!(
            out,
            "  the file is whole, but whoever changes it can also write a new root into it\n  \
             to rule that out, get the `merkle_root` from the sender by another way and type:\n  \
             fs-checker {} --expected-root <the sender's root>",
            plain(path)
        );
    }
    out.push_str("  no solver ran here, so this does not show that the physics is right\n");
    out
}

fn read_bounded_utf8(path: &PathBuf) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("cannot open package file: {e}"))?;
    let mut buf = Vec::new();
    file.take(MAX_PACKAGE_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|e| format!("cannot read package file: {e}"))?;
    if buf.len() as u64 > MAX_PACKAGE_BYTES {
        return Err(format!(
            "package file exceeds {MAX_PACKAGE_BYTES}-byte verification cap"
        ));
    }
    String::from_utf8(buf).map_err(|e| format!("package file is not valid UTF-8: {e}"))
}

fn usage() -> &'static str {
    "Usage: fs-checker <package.fspkg|package.json> [--expected-root <64-hex>] [--json]\n\
     Checks a package of `frankensim package`. With the root that the sender names, it also shows that nobody wrote the\n\
     package anew. `--json` prints every field of the result.\n"
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{}", usage());
        return if args.is_empty() {
            ExitCode::from(EXIT_USAGE)
        } else {
            ExitCode::from(EXIT_PASS)
        };
    }

    let json = args.iter().any(|arg| arg == "--json");
    let mut package_path: Option<PathBuf> = None;
    let mut expected_root: Option<ContentHash> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                i += 1;
            }
            "--expected-root" => {
                if expected_root.is_some() {
                    eprint!(
                        "{}",
                        format_error("checker-usage", "duplicate --expected-root", json)
                    );
                    return ExitCode::from(EXIT_USAGE);
                }
                let Some(hex) = args.get(i + 1) else {
                    eprint!(
                        "{}",
                        format_error(
                            "checker-usage",
                            "--expected-root requires a 64-hex hash",
                            json,
                        )
                    );
                    return ExitCode::from(EXIT_USAGE);
                };
                let Some(parsed) = ContentHash::from_hex(hex) else {
                    eprint!(
                        "{}",
                        format_error(
                            "checker-invalid-root",
                            "--expected-root must be 64 hexadecimal characters",
                            json,
                        )
                    );
                    return ExitCode::from(EXIT_USAGE);
                };
                expected_root = Some(parsed);
                i += 2;
            }
            arg if arg.starts_with('-') => {
                eprint!(
                    "{}",
                    format_error("checker-usage", &format!("unknown flag `{arg}`"), json)
                );
                return ExitCode::from(EXIT_USAGE);
            }
            arg => {
                if package_path.is_some() {
                    eprint!(
                        "{}",
                        format_error(
                            "checker-usage",
                            "provide exactly one package file path",
                            json
                        )
                    );
                    return ExitCode::from(EXIT_USAGE);
                }
                package_path = Some(PathBuf::from(arg));
                i += 1;
            }
        }
    }

    let Some(path) = package_path else {
        eprint!(
            "{}",
            format_error("checker-usage", "missing package file path", json)
        );
        return ExitCode::from(EXIT_USAGE);
    };

    let text = match read_bounded_utf8(&path) {
        Ok(text) => text,
        Err(err) => {
            eprint!("{}", format_error("checker-input", &err, json));
            return ExitCode::from(EXIT_INPUT);
        }
    };

    let report = fs_checker::check_json(&text, expected_root, None);
    let shown = path.to_string_lossy();
    let rendered = if json {
        format_report_json(&report, &shown)
    } else {
        format_report_text(&report, &shown, expected_root.is_some())
    };
    print!("{rendered}");

    if report.passed() {
        ExitCode::from(EXIT_PASS)
    } else {
        ExitCode::from(EXIT_FAIL)
    }
}
