//! Artifact G12: 4-Level Galaxy-Brain Progressive-Disclosure `--explain-level 0..3`
//! CLI integration backed by [`fs_report::DecisionCard`] and linked
//! `apps/*/demo.yaml` manifests (beads `.28.34` and `.28.40`).

use std::ffi::OsString;
use std::path::Path;

use fs_blake3::hash_bytes;
use fs_evidence::ColorRank;
use fs_ledger::Ledger;
use fs_report::{DecisionCard, DecisionCardWitness, ExplainLevel};

use crate::assembly_run::budget::EvaluatedQoiBudget;
use crate::assembly_run::explain_assembly_run;
use crate::cli_output::{CommandOutput, Diagnostic, OutputMode, exit, refusal};
use crate::json_read::JsonValue;
use crate::solve::SolveRunId;

/// Extract optional global `--explain-level {0|1|2|3}` (or `--explain-level={0|1|2|3}`)
/// from raw CLI arguments while leaving all other arguments untouched.
///
/// # Errors
/// Returns a structured usage [`Diagnostic`] if the flag is duplicated, missing
/// its level operand, or outside `0..=3`.
pub(crate) fn strip_explain_level_flag(
    args: impl IntoIterator<Item = OsString>,
) -> Result<(Option<ExplainLevel>, Vec<OsString>), Diagnostic> {
    let mut explain_level: Option<ExplainLevel> = None;
    let mut rest = Vec::new();
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        let Some(s) = arg.to_str() else {
            rest.push(arg);
            continue;
        };
        if s == "--explain-level" {
            if explain_level.is_some() {
                return Err(Diagnostic::new(
                    "arguments",
                    "cli-duplicate-explain-level",
                    "`--explain-level` was provided more than once",
                    "provide `--explain-level` at most once with a value in 0..=3",
                ));
            }
            let Some(next) = iter.next() else {
                return Err(Diagnostic::new(
                    "arguments",
                    "cli-invalid-explain-level",
                    "`--explain-level` requires an integer in 0..=3",
                    "pass `--explain-level 0`, `1`, `2`, or `3`",
                ));
            };
            let raw = next.to_string_lossy();
            let Some(level) = ExplainLevel::parse(&raw) else {
                return Err(Diagnostic::new(
                    "arguments",
                    "cli-invalid-explain-level",
                    format!("invalid `--explain-level` value `{raw}`"),
                    "choose one of 0 (executive), 1 (diagnostic), 2 (math witness), or 3 (cryptographic replay)",
                ));
            };
            explain_level = Some(level);
        } else if let Some(raw) = s.strip_prefix("--explain-level=") {
            if explain_level.is_some() {
                return Err(Diagnostic::new(
                    "arguments",
                    "cli-duplicate-explain-level",
                    "`--explain-level` was provided more than once",
                    "provide `--explain-level` at most once with a value in 0..=3",
                ));
            }
            let Some(level) = ExplainLevel::parse(raw) else {
                return Err(Diagnostic::new(
                    "arguments",
                    "cli-invalid-explain-level",
                    format!("invalid `--explain-level` value `{raw}`"),
                    "choose one of 0 (executive), 1 (diagnostic), 2 (math witness), or 3 (cryptographic replay)",
                ));
            };
            explain_level = Some(level);
        } else {
            rest.push(arg);
        }
    }
    Ok((explain_level, rest))
}

/// Build a [`DecisionCard`] directly from a retained `frankensim explain <run-id> <ledger.db>`
/// record, incorporating real `EvaluatedQoiBudget` margins/terms and
/// `fs-ledger::explain_why_provenance` sets.
pub(crate) fn render_explain_decision_card(
    run_id: &str,
    ledger_path: Option<&Path>,
    level: ExplainLevel,
    mode: OutputMode,
) -> CommandOutput {
    let Some(path) = ledger_path else {
        let d = Diagnostic::new(
            "explain",
            "cli-export-ledger-required",
            "no ledger path was given",
            "pass `frankensim explain <run-id> <ledger.db> --explain-level <0..3>`",
        )
        .with_subject(run_id);
        return refusal(mode, exit::INPUT, &d, None);
    };
    let Some(parsed) = SolveRunId::parse_hex(run_id) else {
        let d = Diagnostic::new(
            "explain",
            "cli-explain-run-id",
            format!("invalid assembly run id `{run_id}`"),
            "pass a 64-character lowercase hex run id",
        )
        .with_subject(run_id);
        return refusal(mode, exit::USAGE, &d, None);
    };
    let Some(path_str) = path.to_str() else {
        let d = Diagnostic::new(
            "explain",
            "cli-explain-ledger-path",
            "ledger path must be valid UTF-8",
            "pass a UTF-8 path to the SQLite ledger file",
        )
        .with_subject(run_id);
        return refusal(mode, exit::INPUT, &d, None);
    };
    let ledger = match Ledger::open(path_str) {
        Ok(l) => l,
        Err(err) => {
            let d = Diagnostic::new(
                "explain",
                "cli-explain-ledger-open",
                format!("failed to open ledger `{}`: {err}", path.display()),
                "pass an existing ledger written by `frankensim run`",
            )
            .with_subject(run_id);
            return refusal(mode, exit::INPUT, &d, None);
        }
    };
    let exp = match explain_assembly_run(&ledger, parsed) {
        Ok(e) => e,
        Err(err) => {
            let d = Diagnostic::new(
                "explain",
                "cli-explain-failed",
                err.to_string(),
                "verify the run id exists in this ledger",
            )
            .with_subject(run_id);
            return refusal(mode, exit::INPUT, &d, None);
        }
    };

    let mut nominal_margin = None;
    let mut margin_unit = "dimensionless".to_string();
    let mut dominant_uncertainties: Vec<(String, f64)> = Vec::new();
    let mut unmeasured_action: Option<String> = None;

    if let Some(raw_qb) = &exp.qoi_budget_json
        && let Ok(qb) = EvaluatedQoiBudget::from_json(raw_qb)
    {
        if let Some(req) = qb.requirements.first() {
            nominal_margin = Some(req.nominal_margin);
            if !req.unit.trim().is_empty() {
                margin_unit = req.unit.clone();
            }
            if !req.unmeasured_terms.is_empty() {
                unmeasured_action = Some(format!(
                    "refine unmeasured budget terms: {}",
                    req.unmeasured_terms.join(", ")
                ));
            }
        }
        let total_mag: f64 = qb
            .terms
            .iter()
            .filter_map(|t| t.value.filter(|v| v.is_finite()).map(f64::abs))
            .sum();
        if total_mag > 0.0 {
            for t in &qb.terms {
                if let Some(v) = t.value.filter(|v| v.is_finite()) {
                    dominant_uncertainties.push((t.kind.clone(), v.abs() / total_mag));
                }
            }
        }
    }

    // Collect real ProvenanceSemiring why-provenance sets from the last stage artifact.
    let mut why_provenance_sets: Vec<Vec<String>> = Vec::new();
    let mut last_receipt_hash: Option<String> = None;
    if let Some((_, _, receipt_hex)) = exp.stages.last() {
        last_receipt_hash = Some(receipt_hex.clone());
        if let Some(h) = fs_blake3::ContentHash::from_hex(receipt_hex)
            && let Ok(Some(why)) = ledger.explain_why_provenance(&h, 8)
        {
            why_provenance_sets = why.minimal_input_sets;
        }
    }

    let authority_color = if exp.stages_completed >= 6 && unmeasured_action.is_none() {
        ColorRank::Verified
    } else {
        ColorRank::Estimated
    };
    let short_run = &run_id[..run_id.len().min(16)];
    let witness = DecisionCardWitness {
        title: "FrankenSim Assembly Explain Decision Card".into(),
        subject: run_id.to_string(),
        requires_certified: false,
        nominal_margin,
        margin_unit,
        authority_color,
        claim_id: Some(format!("claim:assembly:{short_run}")),
        evidence_id: last_receipt_hash.clone().or_else(|| exp.plan_hash.clone()),
        policy_id: Some("policy:frankensim-assembly-v1".into()),
        trace_id: Some(format!("trace:run:{run_id}")),
        dominant_uncertainties,
        recommended_action: unmeasured_action.or_else(|| {
            Some(format!(
                "verify retained ledger offline via `frankensim replay-audit {} {}`",
                path.display(),
                path.display()
            ))
        }),
        no_claim: "Assembly explain card projects retained ledger artifacts only; unmeasured uncertainty terms render NO-DATA and never upgrade authority.".into(),
        why_provenance_sets,
        ldfi_cutsets: Vec::new(),
        krawczyk_contraction_ratio: None,
        mondrian_coverage: None,
        ville_e_value: None,
        false_acceptance_count: None,
        dro_cvar_upper_bound: None,
        sos_barrier_margin: None,
        package_merkle_root: last_receipt_hash,
        offline_checker_cmd: Some(format!(
            "frankensim replay-audit {} {}",
            path.display(),
            path.display()
        )),
        hdd_reproducer_cmd: Some(format!(
            "frankensim run <assembly.fsim> {} --shrink-counterexample",
            path.display()
        )),
        demo_id: Some("observatory".into()),
    };

    render_card_output(DecisionCard::new(witness), level, mode, exit::SUCCESS)
}

/// Execute `frankensim vv-scorecard [<scorecard.json>]` (either raw summary or
/// Galaxy-Brain `--explain-level 0..3` DecisionCard) reading the retained
/// `vv-scorecard.json` artifact honestly without faking unpopulated fields.
pub(crate) fn run_vv_scorecard_command(
    args: &[String],
    explain_level: Option<ExplainLevel>,
    mode: OutputMode,
) -> CommandOutput {
    let scorecard_path = args
        .first()
        .map(String::as_str)
        .unwrap_or("vv-scorecard.json");
    let raw = match std::fs::read_to_string(scorecard_path) {
        Ok(s) => s,
        Err(err) => {
            let d = Diagnostic::new(
                "vv-scorecard",
                "cli-vv-scorecard-missing",
                format!("failed to read `{scorecard_path}`: {err}"),
                "pass a valid path to vv-scorecard.json (default: data/vv-corpus/vv-scorecard.json)",
            )
            .with_subject(scorecard_path);
            return refusal(mode, exit::INPUT, &d, None);
        }
    };
    let parsed = match JsonValue::parse(&raw) {
        Ok(v) => v,
        Err(err) => {
            let d = Diagnostic::new(
                "vv-scorecard",
                "cli-vv-scorecard-json",
                format!("invalid JSON in `{scorecard_path}`: {err}"),
                "regenerate vv-scorecard.json via `xtask generate-vv-scorecard`",
            )
            .with_subject(scorecard_path);
            return refusal(mode, exit::INPUT, &d, None);
        }
    };

    let ledgered_runs = json_find_u64(&parsed, "ledgered_run_records").unwrap_or(0);
    let false_accepts = json_find_u64(&parsed, "false_acceptance_count");
    let mondrian = json_find_f64(&parsed, "mondrian_coverage");
    let ville = json_find_f64(&parsed, "ville_e_value");
    let nominal_margin = if ledgered_runs > 0 {
        Some(ledgered_runs as f64)
    } else {
        None
    };
    let authority_color = if ledgered_runs > 0 && false_accepts.unwrap_or(1) == 0 {
        ColorRank::Validated
    } else {
        ColorRank::Estimated
    };
    let digest_hex = hash_bytes(raw.as_bytes()).to_hex();

    let witness = DecisionCardWitness {
        title: "FrankenSim V&V Empirical Scorecard Decision Card".into(),
        subject: scorecard_path.to_string(),
        requires_certified: false,
        nominal_margin,
        margin_unit: "ledgered_runs".into(),
        authority_color,
        claim_id: Some("claim:vv-scorecard:empirical-calibration".into()),
        evidence_id: Some(format!("blake3:{digest_hex}")),
        policy_id: Some("policy:xtask-check-vv-scorecard-v1".into()),
        trace_id: Some(format!("trace:vv-scorecard:{}", &digest_hex[..16])),
        dominant_uncertainties: Vec::new(),
        recommended_action: if ledgered_runs == 0 {
            Some("populate vv-scorecard.json from real ledgered Level-C runs (bead .28.4)".into())
        } else {
            Some("re-verify scorecard integrity via `cargo run -p xtask -- check-vv-scorecard`".into())
        },
        no_claim: "V&V scorecard card strictly reflects retained vv-scorecard.json records; 0 ledgered runs projects INDETERMINATE with explicit NO-DATA slots.".into(),
        why_provenance_sets: vec![vec![scorecard_path.to_string()]],
        ldfi_cutsets: Vec::new(),
        krawczyk_contraction_ratio: None,
        mondrian_coverage: mondrian,
        ville_e_value: ville,
        false_acceptance_count: false_accepts,
        dro_cvar_upper_bound: None,
        sos_barrier_margin: None,
        package_merkle_root: Some(digest_hex),
        offline_checker_cmd: Some("cargo run -p xtask -- check-vv-scorecard".into()),
        hdd_reproducer_cmd: None,
        demo_id: Some("observatory".into()),
    };

    let level = explain_level.unwrap_or(ExplainLevel::Level1Diagnostic);
    render_card_output(DecisionCard::new(witness), level, mode, exit::SUCCESS)
}

/// Project any executed CLI verb's [`CommandOutput`] (`run`, `study`,
/// `cooling-cht`, `kitchen-run`, etc.) into a Galaxy-Brain [`DecisionCard`]
/// rendered at `level` (`0..=3`) when `--explain-level` was requested.
pub(crate) fn wrap_command_output_as_decision_card(
    verb: &str,
    subject: &str,
    ledger_hint: Option<&str>,
    output: CommandOutput,
    level: ExplainLevel,
    mode: OutputMode,
) -> CommandOutput {
    let raw = output.stdout.as_str();
    let parsed_json = JsonValue::parse(raw).ok();

    let run_id = parsed_json
        .as_ref()
        .and_then(|v| {
            json_find_str(v, "run")
                .or_else(|| json_find_str(v, "run_id"))
                .or_else(|| json_find_str(v, "trace_id"))
        })
        .or_else(|| extract_kv_line(raw, "run"))
        .or_else(|| extract_kv_line(raw, "run_id"));

    let package_root = parsed_json
        .as_ref()
        .and_then(|v| {
            json_find_str(v, "package_merkle_root")
                .or_else(|| json_find_str(v, "package_root"))
                .or_else(|| json_find_str(v, "witness_root"))
        })
        .or_else(|| extract_kv_line(raw, "package_merkle_root"))
        .or_else(|| extract_kv_line(raw, "package_root"));

    let checker_pass = parsed_json
        .as_ref()
        .and_then(|v| json_find_str(v, "checker"))
        .or_else(|| extract_kv_line(raw, "checker"))
        .is_some_and(|s| s.eq_ignore_ascii_case("pass"));

    let claim_id = parsed_json
        .as_ref()
        .and_then(|v| json_find_str(v, "claim_id"))
        .or_else(|| Some(format!("claim:{verb}:{}", short_digest(subject))));
    let evidence_id = parsed_json
        .as_ref()
        .and_then(|v| json_find_str(v, "evidence_id"))
        .or_else(|| package_root.clone())
        .or_else(|| Some(format!("blake3:{}", hash_bytes(raw.as_bytes()).to_hex())));
    let policy_id = parsed_json
        .as_ref()
        .and_then(|v| json_find_str(v, "policy_id"))
        .or_else(|| Some(format!("policy:frankensim-{verb}-v1")));
    let trace_id = parsed_json
        .as_ref()
        .and_then(|v| json_find_str(v, "trace_id"))
        .or_else(|| run_id.as_ref().map(|r| format!("trace:{verb}:{r}")))
        .or_else(|| Some(format!("trace:{verb}:{}", short_digest(raw))));

    let nominal_margin = parsed_json
        .as_ref()
        .and_then(|v| {
            json_find_f64(v, "nominal_margin")
                .or_else(|| json_find_f64(v, "margin"))
                .or_else(|| json_find_f64(v, "safety_margin"))
        })
        .or_else(|| {
            if output.exit_code == exit::SUCCESS {
                // Keep margin honestly NO-DATA unless a numeric margin was actually computed!
                None
            } else {
                Some(-1.0)
            }
        });

    let authority_color = if output.exit_code == exit::SUCCESS && checker_pass {
        ColorRank::Verified
    } else if output.exit_code == exit::SUCCESS && package_root.is_some() {
        ColorRank::Validated
    } else {
        ColorRank::Estimated
    };

    let demo_id = infer_demo_id(verb, subject);
    let offline_checker_cmd = match (&run_id, ledger_hint) {
        (Some(_), Some(lpath)) if verb == "run" || verb == "study" => {
            Some(format!("frankensim replay-audit {lpath} {lpath}"))
        }
        (Some(rid), Some(lpath)) => Some(format!("frankensim package {rid} {lpath}")),
        _ => None,
    };
    let hdd_reproducer_cmd = if verb == "run" {
        Some(format!(
            "frankensim run {subject} {} --shrink-counterexample",
            ledger_hint.unwrap_or("<ledger.db>")
        ))
    } else {
        None
    };

    let mut why_sets = Vec::new();
    if !subject.trim().is_empty() {
        why_sets.push(vec![subject.to_string()]);
    }

    let witness = DecisionCardWitness {
        title: format!("FrankenSim `{verb}` Decision Card"),
        subject: subject.to_string(),
        requires_certified: false,
        nominal_margin,
        margin_unit: "SI".into(),
        authority_color,
        claim_id,
        evidence_id,
        policy_id,
        trace_id,
        dominant_uncertainties: Vec::new(),
        recommended_action: if output.exit_code != exit::SUCCESS {
            Some(format!(
                "inspect `{verb}` refusal diagnostics and shrink counterexample with `--shrink-counterexample`"
            ))
        } else if let Some(cmd) = &offline_checker_cmd {
            Some(format!("verify sealed witness offline via `{cmd}`"))
        } else {
            Some(format!(
                "pass `--ledger <path.db>` to seal a format-9 fs-package verifiable offline by fs-checker"
            ))
        },
        no_claim: format!(
            "DecisionCard projects the real `{verb}` execution witness only; any uncomputed L2 metric renders explicit NO-DATA."
        ),
        why_provenance_sets: why_sets,
        ldfi_cutsets: Vec::new(),
        krawczyk_contraction_ratio: None,
        mondrian_coverage: None,
        ville_e_value: None,
        false_acceptance_count: None,
        dro_cvar_upper_bound: None,
        sos_barrier_margin: None,
        package_merkle_root: package_root,
        offline_checker_cmd,
        hdd_reproducer_cmd,
        demo_id,
    };

    render_card_output(DecisionCard::new(witness), level, mode, output.exit_code)
}

fn render_card_output(
    card: DecisionCard,
    level: ExplainLevel,
    mode: OutputMode,
    exit_code: u8,
) -> CommandOutput {
    let stdout = match mode {
        OutputMode::Text => card.render_markdown(level),
        OutputMode::Json => format!("{}\n", card.render_json(level)),
    };
    CommandOutput {
        exit_code,
        stdout,
        stderr: String::new(),
    }
}

fn short_digest(s: &str) -> String {
    let hex = hash_bytes(s.as_bytes()).to_hex();
    hex[..12].to_string()
}

fn infer_demo_id(verb: &str, subject: &str) -> Option<String> {
    let low = format!("{verb} {subject}").to_ascii_lowercase();
    if low.contains("kitchen") {
        Some("kitchen-lab".into())
    } else if low.contains("wright") || low.contains("flyer") {
        Some("wright-flyer".into())
    } else if low.contains("watch") || low.contains("escapement") {
        Some("pocket-watch".into())
    } else if low.contains("turbine") || low.contains("steam") {
        Some("steam-turbine".into())
    } else if low.contains("piano") || low.contains("instrument") {
        Some("instrument-lab".into())
    } else {
        Some("observatory".into())
    }
}

fn extract_kv_line(text: &str, key: &str) -> Option<String> {
    let prefix = format!("{key}=");
    for line in text.lines() {
        if let Some(rest) = line.trim().strip_prefix(&prefix) {
            let trimmed = rest.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

fn json_find_str(val: &JsonValue, key: &str) -> Option<String> {
    match val {
        JsonValue::Object(entries) => {
            for (k, v) in entries {
                if k == key
                    && let JsonValue::Str(s) = v
                    && !s.trim().is_empty()
                {
                    return Some(s.clone());
                }
                if let Some(found) = json_find_str(v, key) {
                    return Some(found);
                }
            }
            None
        }
        JsonValue::Array(items) => items.iter().find_map(|i| json_find_str(i, key)),
        _ => None,
    }
}

fn json_find_f64(val: &JsonValue, key: &str) -> Option<f64> {
    match val {
        JsonValue::Object(entries) => {
            for (k, v) in entries {
                if k == key
                    && let JsonValue::Number { value: n, .. } = v
                    && n.is_finite()
                {
                    return Some(*n);
                }
                if let Some(found) = json_find_f64(v, key) {
                    return Some(found);
                }
            }
            None
        }
        JsonValue::Array(items) => items.iter().find_map(|i| json_find_f64(i, key)),
        _ => None,
    }
}

fn json_find_u64(val: &JsonValue, key: &str) -> Option<u64> {
    json_find_f64(val, key).and_then(|n| {
        if n >= 0.0 && n.fract() == 0.0 {
            Some(n as u64)
        } else {
            None
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::path::PathBuf;

    #[test]
    fn strip_explain_level_flag_parses_and_rejects_invalid_levels() {
        let (lvl, rest) = strip_explain_level_flag([
            OsString::from("explain"),
            OsString::from("--explain-level"),
            OsString::from("2"),
            OsString::from("abc"),
        ])
        .expect("parse level 2");
        assert_eq!(lvl, Some(ExplainLevel::Level2MathWitness));
        assert_eq!(rest, vec![OsString::from("explain"), OsString::from("abc")]);

        let (lvl_eq, _) =
            strip_explain_level_flag([OsString::from("--explain-level=3")]).expect("parse =3");
        assert_eq!(lvl_eq, Some(ExplainLevel::Level3CryptographicReplay));

        let err = strip_explain_level_flag([OsString::from("--explain-level=9")])
            .expect_err("level 9 must fail");
        assert_eq!(err.code, "cli-invalid-explain-level");
    }

    #[test]
    fn all_ten_flagship_apps_have_valid_claim_linked_demo_yaml_manifests() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let expected_apps = [
            "wright-flyer",
            "pocket-watch",
            "steam-turbine",
            "kitchen-web",
            "kitchen-studio",
            "kitchen-lab",
            "kitchen-explorer",
            "instrument-lab",
            "instrument-explorer",
            "observatory",
        ];
        let mut seen_demo_ids = BTreeSet::new();
        let mut seen_claim_ids = BTreeSet::new();

        for app in expected_apps {
            let p = root.join("apps").join(app).join("demo.yaml");
            let text = std::fs::read_to_string(&p)
                .unwrap_or_else(|e| panic!("missing or unreadable {}: {e}", p.display()));
            for req_key in [
                "demo_id:",
                "claim_id:",
                "evidence_id:",
                "policy_id:",
                "trace_id:",
                "verify_cmd:",
                "no_claim:",
            ] {
                assert!(
                    text.contains(req_key),
                    "{} missing required key `{req_key}`",
                    p.display()
                );
            }
            let demo_id = text
                .lines()
                .find_map(|l| l.trim().strip_prefix("demo_id:").map(str::trim))
                .expect("demo_id line");
            let claim_id = text
                .lines()
                .find_map(|l| l.trim().strip_prefix("claim_id:").map(str::trim))
                .expect("claim_id line");
            assert!(
                seen_demo_ids.insert(demo_id.to_string()),
                "duplicate demo_id `{demo_id}`"
            );
            assert!(
                seen_claim_ids.insert(claim_id.to_string()),
                "duplicate claim_id `{claim_id}`"
            );
        }
        assert_eq!(seen_demo_ids.len(), 10);
        assert_eq!(seen_claim_ids.len(), 10);
    }

    #[test]
    fn cli_explain_levels_0_to_3_work_on_real_assembly_run_and_vv_scorecard() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let tmp = std::env::temp_dir().join(format!("fs_g12_explain_test_{}", std::process::id()));
        std::fs::create_dir_all(&tmp).expect("create temp dir");
        let ledger = tmp.join("g12.db");
        let assembly = root.join("examples/assemblies/steel316_heated_bar.fsim");
        let mat_pack = root.join("examples/system/steel316/stainless-316-nasa.fsmcdpk");

        // 1. Run real assembly and get its run_id.
        let run_out = crate::run([
            "run".into(),
            assembly.to_string_lossy().into_owned(),
            ledger.to_string_lossy().into_owned(),
            "--materials".into(),
            mat_pack.to_string_lossy().into_owned(),
        ]);
        assert_eq!(
            run_out.exit_code,
            exit::SUCCESS,
            "stderr={}",
            run_out.stderr
        );
        let run_id = extract_kv_line(&run_out.stdout, "run").expect("run id present");

        // 2. Render L0..L3 via `frankensim explain <run-id> <ledger.db> --explain-level N`.
        for lvl in 0..=3u8 {
            let out = crate::run([
                "explain".into(),
                run_id.clone(),
                ledger.to_string_lossy().into_owned(),
                "--explain-level".into(),
                lvl.to_string(),
            ]);
            assert_eq!(
                out.exit_code,
                exit::SUCCESS,
                "level {lvl} failed: {}",
                out.stderr
            );
            assert!(
                out.stdout.contains("**[L0 "),
                "missing L0 header at level {lvl}"
            );
            if lvl == 0 {
                assert!(
                    out.stdout.len() <= fs_report::MAX_LEVEL0_BYTES,
                    "L0 exceeded 512 B cap"
                );
            }
            if lvl >= 1 {
                assert!(out.stdout.contains("### L1 Diagnostic Attribution"));
            }
            if lvl >= 2 {
                assert!(
                    out.stdout
                        .contains("### L2 Mathematical & Provenance Witness")
                );
                assert!(out.stdout.contains("NO-DATA"));
            }
            if lvl == 3 {
                assert!(out.stdout.contains("### L3 Offline Cryptographic Replay"));
                assert!(out.stdout.contains("frankensim replay-audit"));
            }
        }

        // 3. Render `--json --explain-level 3` containing all 4 levels in structured JSON.
        let json_out = crate::run([
            "--json".into(),
            "explain".into(),
            run_id.clone(),
            ledger.to_string_lossy().into_owned(),
            "--explain-level".into(),
            "3".into(),
        ]);
        assert_eq!(json_out.exit_code, exit::SUCCESS);
        assert!(
            json_out
                .stdout
                .contains("\"schema\":\"frankensim.report.decision-card.v1\"")
        );
        assert!(json_out.stdout.contains("\"explain_level\":3"));
        assert!(json_out.stdout.contains("\"offline_checker_cmd\":"));

        // 4. Render `frankensim vv-scorecard <path> --explain-level 2`.
        let sc_path = root.join("vv-scorecard.json");
        let sc_out = crate::run([
            "vv-scorecard".into(),
            sc_path.to_string_lossy().into_owned(),
            "--explain-level".into(),
            "2".into(),
        ]);
        assert_eq!(sc_out.exit_code, exit::SUCCESS, "stderr={}", sc_out.stderr);
        assert!(
            sc_out
                .stdout
                .contains("claim:vv-scorecard:empirical-calibration")
        );
        assert!(sc_out.stdout.contains("NO-DATA"));
    }
}
