//! Thin CLI formatting seam for `--help-schema <module> [--json]`,
//! host-budget preflight checks, and structured [`fs_session::ActionableRefusal`]
//! receipts (bead `frankensim-physika-uplift-root-0vyf4.16`).

#![deny(unsafe_code)]

use crate::cli_output::{CommandOutput, DIAGNOSTIC_SCHEMA, Diagnostic, OutputMode, exit, format_diagnostic, push_json_string};
use fs_session::{ActionableRefusal, HostPreflight, builtin_schema_names, lookup_builtin_schema};
use std::ffi::OsString;
use std::fmt::Write as _;

const PREFLIGHT_USAGE: &str = "Usage: frankensim [--json] preflight [--memory-bytes <N> | --memory-mib <N>] [--threads <N>] [--wall-s <N>]\n\nCheck a resource request against both live host OS limits and RULE 1.1 caps\n(<= 16 GiB RAM, <= 8 threads, <= 3600 s wall time).\nDefaults when flags are omitted: --memory-mib 1 --threads 1 --wall-s 60.\n";

/// Render a structured [`ActionableRefusal`] to [`CommandOutput`] matching
/// FrankenSim's CLI channel contract (diagnostics on stderr, stdout empty).
#[must_use]
pub fn render_actionable_refusal(
    refusal: &ActionableRefusal,
    exit_code: u8,
    json: bool,
) -> CommandOutput {
    let stderr = if json {
        let mut line = refusal.to_json();
        line.push('\n');
        line
    } else {
        refusal.render_text()
    };
    CommandOutput {
        exit_code,
        stdout: String::new(),
        stderr,
    }
}

/// Execute `frankensim [--json] --help-schema [<module>]`.
///
/// Emits code-generated parameter units, bounds, defaults, and one copy-pasteable
/// minimal example for `<module>`, or lists available schema modules when omitted.
/// Unknown module names return `exit::USAGE` with a deterministic typo-suggesting
/// refusal receipt.
#[must_use]
pub fn run_help_schema(module: Option<&str>, json: bool) -> CommandOutput {
    let Some(name) = module else {
        let modules = builtin_schema_names();
        let stdout = if json {
            let mut out = String::from("{\"ok\":true,\"modules\":[");
            for (idx, m) in modules.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                push_json_string(&mut out, m);
            }
            out.push_str("]}\n");
            out
        } else {
            let mut out = String::from("Available schema modules:\n");
            for m in &modules {
                let _ = writeln!(out, "  {m}");
            }
            out
        };
        return CommandOutput {
            exit_code: exit::SUCCESS,
            stdout,
            stderr: String::new(),
        };
    };

    match lookup_builtin_schema(name) {
        Ok(schema) => {
            let stdout = if json {
                let mut line = schema.to_json();
                line.push('\n');
                line
            } else {
                schema.to_text()
            };
            CommandOutput {
                exit_code: exit::SUCCESS,
                stdout,
                stderr: String::new(),
            }
        }
        Err(refusal) => render_actionable_refusal(&refusal, exit::USAGE, json),
    }
}

/// Evaluate a host resource request against `preflight` and render either an
/// admission receipt on stdout (`exit::SUCCESS`) or an actionable refusal on
/// stderr (`exit::BUDGET`).
#[must_use]
pub fn run_preflight_check(
    requested_bytes: u64,
    requested_threads: u32,
    requested_wall_s: u64,
    preflight: &HostPreflight,
    json: bool,
) -> CommandOutput {
    match preflight.check_request(requested_bytes, requested_threads, requested_wall_s) {
        Ok(admission) => {
            let stdout = if json {
                let mut line = admission.to_json();
                line.push('\n');
                line
            } else {
                format!(
                    "status=admitted\nadmitted_bytes={}\nadmitted_threads={}\nadmitted_wall_s={}\neffective_max_host_bytes={}\neffective_max_threads={}\neffective_max_wall_s={}\n",
                    admission.admitted_bytes,
                    admission.admitted_threads,
                    admission.admitted_wall_s,
                    admission.effective_host_bytes,
                    admission.effective_threads,
                    admission.effective_wall_s,
                )
            };
            CommandOutput {
                exit_code: exit::SUCCESS,
                stdout,
                stderr: String::new(),
            }
        }
        Err(refusal) => render_actionable_refusal(&refusal, exit::BUDGET, json),
    }
}

/// CLI entrypoint for `frankensim [--json] preflight [...]`.
pub(crate) fn run_preflight_command(args: &[OsString], json: bool) -> CommandOutput {
    let mode = if json { OutputMode::Json } else { OutputMode::Text };
    let usage_err = |msg: String| {
        let diag = Diagnostic::new(
            "preflight",
            "cli-preflight-usage",
            msg,
            "pass `--memory-bytes <N>` or `--memory-mib <N>`, `--threads <N>`, `--wall-s <N>`, or `--help`",
        );
        CommandOutput {
            exit_code: exit::USAGE,
            stdout: String::new(),
            stderr: format_diagnostic(mode, &diag),
        }
    };

    let mut memory_bytes: Option<u64> = None;
    let mut memory_mib: Option<u64> = None;
    let mut threads: u32 = 1;
    let mut wall_s: u64 = 60;

    let mut i = 0usize;
    while i < args.len() {
        let Some(flag) = args[i].to_str() else {
            return usage_err("non-UTF-8 argument passed to `preflight`".into());
        };
        if flag == "--help" || flag == "-h" {
            let stdout = if json {
                let mut out = String::from("{\"schema\":");
                push_json_string(&mut out, DIAGNOSTIC_SCHEMA);
                out.push_str(",\"command\":\"preflight\",\"usage\":");
                push_json_string(&mut out, PREFLIGHT_USAGE);
                out.push_str("}\n");
                out
            } else {
                PREFLIGHT_USAGE.to_owned()
            };
            return CommandOutput {
                exit_code: exit::SUCCESS,
                stdout,
                stderr: String::new(),
            };
        }
        let next_str = |idx: usize, name: &str| -> Result<&str, CommandOutput> {
            args.get(idx)
                .and_then(|s| s.to_str())
                .ok_or_else(|| usage_err(format!("missing value for `{name}`")))
        };
        match flag {
            "--memory-bytes" => {
                let val = match next_str(i + 1, flag) {
                    Ok(v) => v,
                    Err(out) => return out,
                };
                match val.parse::<u64>() {
                    Ok(n) => memory_bytes = Some(n),
                    Err(_) => return usage_err(format!("invalid --memory-bytes value `{val}`")),
                }
                i += 2;
            }
            "--memory-mib" => {
                let val = match next_str(i + 1, flag) {
                    Ok(v) => v,
                    Err(out) => return out,
                };
                match val.parse::<u64>().ok().and_then(|m| m.checked_mul(1024 * 1024)) {
                    Some(n) => memory_mib = Some(n),
                    None => return usage_err(format!("invalid or overflowing --memory-mib value `{val}`")),
                }
                i += 2;
            }
            "--threads" => {
                let val = match next_str(i + 1, flag) {
                    Ok(v) => v,
                    Err(out) => return out,
                };
                match val.parse::<u32>() {
                    Ok(n) => threads = n,
                    Err(_) => return usage_err(format!("invalid --threads value `{val}`")),
                }
                i += 2;
            }
            "--wall-s" => {
                let val = match next_str(i + 1, flag) {
                    Ok(v) => v,
                    Err(out) => return out,
                };
                match val.parse::<u64>() {
                    Ok(n) => wall_s = n,
                    Err(_) => return usage_err(format!("invalid --wall-s value `{val}`")),
                }
                i += 2;
            }
            other => {
                return usage_err(format!("unknown `preflight` argument `{other}`"));
            }
        }
    }

    if memory_bytes.is_some() && memory_mib.is_some() {
        return usage_err("specify at most one of `--memory-bytes` or `--memory-mib`".into());
    }
    let requested_bytes = memory_bytes.or(memory_mib).unwrap_or(1024 * 1024);
    let preflight = HostPreflight::from_host();
    run_preflight_check(requested_bytes, threads, wall_s, &preflight, json)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run;
    use fs_session::{RULE_1_1_MAX_HOST_BYTES, RULE_1_1_MAX_THREADS};

    #[test]
    fn cli_help_schema_json_and_text_are_deterministic() {
        let a = run([
            "--help-schema".to_string(),
            "preflight".to_string(),
            "--json".to_string(),
        ]);
        let b = run([
            "--json".to_string(),
            "--help-schema".to_string(),
            "preflight".to_string(),
        ]);
        assert_eq!(a, b);
        assert_eq!(a.exit_code, exit::SUCCESS);
        assert!(a.stderr.is_empty());
        assert!(
            a.stdout
                .starts_with("{\"ok\":true,\"module\":\"preflight\"")
        );
        assert!(a.stdout.contains("\"units\":\"bytes\""));
        assert!(a.stdout.contains("\"minimal_example\":"));
        assert_eq!(a.stdout.lines().count(), 1);

        let list = run(["--help-schema".to_string(), "--json".to_string()]);
        assert_eq!(list.exit_code, exit::SUCCESS);
        assert_eq!(
            list.stdout,
            "{\"ok\":true,\"modules\":[\"governor\",\"preflight\",\"step-driver\"]}\n"
        );

        let text = run(["--help-schema".to_string(), "step-driver".to_string()]);
        assert_eq!(text.exit_code, exit::SUCCESS);
        assert!(text.stderr.is_empty());
        assert!(text.stdout.contains("MODULE: step-driver"));
        assert!(text.stdout.contains("initial_subdivisions"));
    }

    #[test]
    fn cli_help_schema_unknown_module_suggests_closest_key() {
        let out = run([
            "--help-schema".to_string(),
            "prefight".to_string(),
            "--json".to_string(),
        ]);
        assert_eq!(out.exit_code, exit::USAGE);
        assert!(out.stdout.is_empty());
        assert!(
            out.stderr
                .starts_with("{\"ok\":false,\"code\":\"help-schema.unknown_key\"")
        );
        assert!(out.stderr.contains("Did you mean 'preflight'?"));
        assert!(out.stderr.contains("\"estimate\":{\"bytes\":null}"));
        assert_eq!(out.stderr.lines().count(), 1);
    }

    #[test]
    fn cli_preflight_check_renders_rule_1_1_refusal_json() {
        let preflight = HostPreflight::with_probe(fs_session::OsLimitProbe::fallback());
        let bad_mem = run_preflight_check(RULE_1_1_MAX_HOST_BYTES + 1, 4, 60, &preflight, true);
        assert_eq!(bad_mem.exit_code, exit::BUDGET);
        assert!(bad_mem.stdout.is_empty());
        assert!(bad_mem.stderr.contains("\"ok\":false"));
        assert!(
            bad_mem
                .stderr
                .contains("preflight.rule_1_1_memory_exceeded")
        );
        assert!(
            bad_mem
                .stderr
                .contains(&(RULE_1_1_MAX_HOST_BYTES + 1).to_string())
        );

        let bad_threads = run_preflight_check(1024, RULE_1_1_MAX_THREADS + 1, 60, &preflight, true);
        assert_eq!(bad_threads.exit_code, exit::BUDGET);
        assert!(
            bad_threads
                .stderr
                .contains("preflight.rule_1_1_threads_exceeded")
        );

        let ok = run_preflight_check(1024, 2, 60, &preflight, true);
        assert_eq!(ok.exit_code, exit::SUCCESS);
        assert!(ok.stderr.is_empty());
        assert!(ok.stdout.starts_with("{\"ok\":true,\"admitted\":"));

        // Also smoke-test the real host probe with a minimal 1-thread request.
        let host_preflight = HostPreflight::from_host();
        let host_ok = run_preflight_check(1024, 1, 60, &host_preflight, true);
        assert_eq!(host_ok.exit_code, exit::SUCCESS);
        assert!(host_ok.stdout.starts_with("{\"ok\":true,\"admitted\":"));
    }

    #[test]
    fn cli_preflight_subcommand_admits_within_rule_1_1_and_refuses_violations() {
        let ok = run(vec![
            "--json".into(),
            "preflight".into(),
            "--memory-mib".into(),
            "64".into(),
            "--threads".into(),
            "2".into(),
            "--wall-s".into(),
            "120".into(),
        ]);
        assert_eq!(ok.exit_code, exit::SUCCESS, "stderr={}", ok.stderr);
        assert!(ok.stdout.contains("\"ok\":true"));
        assert!(ok.stdout.contains("\"bytes\":67108864,\"threads\":2,\"wall_s\":120"));

        let over_mem = run(vec![
            "--json".into(),
            "preflight".into(),
            "--memory-bytes".into(),
            (RULE_1_1_MAX_HOST_BYTES + 1).to_string(),
        ]);
        assert_eq!(over_mem.exit_code, exit::BUDGET);
        assert!(over_mem.stderr.contains("preflight.rule_1_1_memory_exceeded"));

        let over_threads = run(vec![
            "--json".into(),
            "preflight".into(),
            "--threads".into(),
            (RULE_1_1_MAX_THREADS + 1).to_string(),
        ]);
        assert_eq!(over_threads.exit_code, exit::BUDGET);
        assert!(over_threads.stderr.contains("preflight.rule_1_1_threads_exceeded"));

        let conflict = run(vec![
            "--json".into(),
            "preflight".into(),
            "--memory-bytes".into(),
            "1024".into(),
            "--memory-mib".into(),
            "1".into(),
        ]);
        assert_eq!(conflict.exit_code, exit::USAGE);

        let help_out = run(vec!["preflight".into(), "--help".into()]);
        assert_eq!(help_out.exit_code, exit::SUCCESS);
        assert!(help_out.stdout.contains("RULE 1.1"));
    }
}
