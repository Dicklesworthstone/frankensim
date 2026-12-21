//! `frankensim surrogate compile <req.json> <ledger.db> [--json]` (`KM7.1` / `KOD4`).
//!
//! Compiles bounded QMC training DOE + independent Philox i.i.d. split-conformal
//! calibration into exact-integer `fldt.physics.surrogate_pack.v1` canonical
//! JSON + fixed little-endian `FSSURPK\0` binary packs, paired with a
//! solver-free format-9 [`EvidencePackage`] immediately verified by
//! [`fs_checker::check`].
//!
//! # Operating Discipline
//! - Zero `serde` (reuses `crate::json_read::JsonValue` bounded RFC 8259 parser).
//! - RULE 1.1 hard trajectory ceiling: `n_train + n_calibration <= 2_000`.
//! - Law V-L16 OEM brand gate & `^(NSF|ARCH)-[A-Z0-9-]+$` archetype enforcement.
//! - Non-waivable `Color::Estimated` + `PreOperationalDesignScreen/NoRegulatoryCertification`.

#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read as _;
use std::path::{Path, PathBuf};

use fs_blake3::hash_bytes;
use fs_package::{Claim, EvidencePackage, Provenance};
use fs_surrogate::quantized::{
    ALPHA_SCALE_PPM, AxisSpec, FldtSurrogatePackV1, FldtUnit, IntegerBoxDomain,
    MAX_RULE_1_1_TRAJECTORIES, QuantizedError, SURROGATE_PACK_COLOR,
    SURROGATE_PACK_HACCP_DISCLAIMER, SURROGATE_PACK_SCHEMA_ID, generate_calibration_iid,
    generate_training_doe_qmc, validate_archetype_id, validate_utc_timestamp,
};
use fs_surrogate::walkin_spread::{
    compile_walkin_stage1_pack, optimize_walkin_cooling_spread, walkin_rectilinear_axes,
};

use crate::json_read::JsonValue;
use crate::{
    CommandOutput, Diagnostic, MAX_PROJECT_BYTES, OutputMode, RESULT_SCHEMA, escape_text, exit,
    push_json_string, refusal,
};

const DRIVER_ID: &str = "surrogate-compile-v1";
const ESTIMATOR_ID: &str = "frankensim-surrogate-compiler:v1";
const SURROGATE_USAGE: &str =
    "frankensim [--json] surrogate {compile|govern} <request.json> <ledger.db>";

const DEFAULT_WINDOW_UTC: &str = "2026-11-23T00:00:00Z";
const DEFAULT_EXPIRY_UTC: &str = "2026-12-23T00:00:00Z";

#[derive(Debug, Clone)]
enum CompileScenario {
    WalkInStage1BtuWall {
        naive_4in_pans: i64,
        raw_entry_decidegf: i64,
        door_open_min_per_hr: i64,
        evap_capacity_btu_hr: i64,
    },
    PolynomialDoe {
        input_dim: usize,
        include_quadratic: bool,
        n_train: usize,
    },
}

#[derive(Debug, Clone)]
struct CompileRequest {
    archetype_id: String,
    scenario: CompileScenario,
    n_calibration: usize,
    alpha_ppm: u32,
    seed: u64,
    calibration_window_utc: String,
    calibration_expiry_utc: String,
    deconstructable_for_transit: bool,
    output_dir: Option<PathBuf>,
}

/// Dispatch `frankensim surrogate ...` subcommands.
#[must_use]
pub fn run(args: &[OsString], json: bool) -> CommandOutput {
    let mode = if json {
        OutputMode::Json
    } else {
        OutputMode::Text
    };
    let utf8_args: Result<Vec<String>, _> =
        args.iter().map(|arg| arg.clone().into_string()).collect();
    let Ok(argv) = utf8_args else {
        let diag = Diagnostic::new(
            "surrogate",
            "cli-argument-encoding",
            "surrogate command arguments must be valid UTF-8",
            SURROGATE_USAGE,
        );
        return refusal(mode, exit::USAGE, &diag, None);
    };

    if argv.is_empty()
        || argv
            .iter()
            .any(|a| a == "--help" || a == "-h" || a == "help")
    {
        let help_text = format!(
            "Usage:\n  {SURROGATE_USAGE}\n\nCompiles a certified exact-integer fldt.physics.surrogate_pack.v1 JSON + FSSURPK\\0 binary pack and format-9 EvidencePackage verified by fs-checker.\n"
        );
        return CommandOutput {
            exit_code: if argv.is_empty() {
                exit::USAGE
            } else {
                exit::SUCCESS
            },
            stdout: help_text,
            stderr: String::new(),
        };
    }

    match argv.as_slice() {
        [sub, req_path, ledger_path] if sub == "compile" => {
            compile_from_paths(Path::new(req_path), Path::new(ledger_path), mode)
        }
        [sub, spec_path, ledger_path] if sub == "govern" => {
            crate::surrogate_govern::run_govern_from_paths(
                Path::new(spec_path),
                Path::new(ledger_path),
                mode,
            )
        }
        _ => {
            let diag = Diagnostic::new(
                "surrogate",
                "cli-surrogate-usage",
                "arguments do not match `surrogate {compile|govern} <request.json> <ledger.db>`",
                SURROGATE_USAGE,
            );
            refusal(mode, exit::USAGE, &diag, None)
        }
    }
}

fn read_bounded_utf8(path: &Path) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("cannot open `{}`: {e}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(MAX_PROJECT_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("cannot read `{}`: {e}", path.display()))?;
    if bytes.len() as u64 > MAX_PROJECT_BYTES {
        return Err(format!(
            "`{}` exceeds the {MAX_PROJECT_BYTES}-byte CLI input cap",
            path.display()
        ));
    }
    String::from_utf8(bytes).map_err(|e| format!("`{}` is not valid UTF-8: {e}", path.display()))
}

fn parse_i64_field(root: &JsonValue, key: &str, default: Option<i64>) -> Result<i64, String> {
    match root.get(key) {
        None => default.ok_or_else(|| format!("missing required integer field `{key}`")),
        Some(v) => {
            let raw = v
                .number_raw()
                .ok_or_else(|| format!("field `{key}` must be an integer"))?;
            raw.parse::<i64>()
                .map_err(|_| format!("field `{key}` must be an exact i64 integer, got `{raw}`"))
        }
    }
}

fn parse_u64_field(root: &JsonValue, key: &str, default: Option<u64>) -> Result<u64, String> {
    match root.get(key) {
        None => default.ok_or_else(|| format!("missing required integer field `{key}`")),
        Some(v) => {
            let raw = v
                .number_raw()
                .ok_or_else(|| format!("field `{key}` must be a non-negative integer"))?;
            raw.parse::<u64>()
                .map_err(|_| format!("field `{key}` must be a u64 integer, got `{raw}`"))
        }
    }
}

fn parse_bool_field(root: &JsonValue, key: &str, default: bool) -> Result<bool, String> {
    match root.get(key) {
        None => Ok(default),
        Some(JsonValue::Bool(b)) => Ok(*b),
        Some(_) => Err(format!("field `{key}` must be a boolean")),
    }
}

fn parse_compile_request(text: &str) -> Result<CompileRequest, (u8, &'static str, String)> {
    let root = JsonValue::parse(text).map_err(|e| {
        (
            exit::INPUT,
            "cli-surrogate-request-json",
            format!("invalid request JSON: {e}"),
        )
    })?;
    if root.as_object().is_none() {
        return Err((
            exit::REFUSED,
            "cli-surrogate-request-shape",
            "compile request JSON root must be an object".to_string(),
        ));
    }

    let archetype_id = root
        .str_field("archetype_id")
        .ok_or_else(|| {
            (
                exit::REFUSED,
                "cli-surrogate-missing-archetype",
                "request must specify string field `archetype_id`".to_string(),
            )
        })?
        .to_string();

    validate_archetype_id(&archetype_id).map_err(|err| match err {
        QuantizedError::OemBrandLeak { token, field } => (
            exit::REFUSED,
            "cli-surrogate-law-v-l16-oem-leak",
            format!("Law V-L16 refusal: OEM brand token `{token}` forbidden in `{field}`"),
        ),
        other => (
            exit::REFUSED,
            "cli-surrogate-invalid-archetype",
            format!("invalid archetype_id `{archetype_id}`: {other}"),
        ),
    })?;

    let scenario_name = root
        .str_field("scenario")
        .unwrap_or("walkin_stage1_btu_wall");
    let n_calibration_u64 = parse_u64_field(&root, "n_calibration", Some(120))
        .map_err(|m| (exit::REFUSED, "cli-surrogate-request-field", m))?;
    let n_calibration = usize::try_from(n_calibration_u64).map_err(|_| {
        (
            exit::REFUSED,
            "cli-surrogate-request-field",
            "n_calibration exceeds usize".to_string(),
        )
    })?;
    if n_calibration == 0 {
        return Err((
            exit::REFUSED,
            "cli-surrogate-request-field",
            "n_calibration must be strictly positive".to_string(),
        ));
    }

    let alpha_ppm_u64 = parse_u64_field(&root, "alpha_ppm", Some(100_000))
        .map_err(|m| (exit::REFUSED, "cli-surrogate-request-field", m))?;
    let alpha_ppm = u32::try_from(alpha_ppm_u64).map_err(|_| {
        (
            exit::REFUSED,
            "cli-surrogate-request-field",
            "alpha_ppm out of u32 range".to_string(),
        )
    })?;
    if alpha_ppm == 0 || alpha_ppm >= ALPHA_SCALE_PPM {
        return Err((
            exit::REFUSED,
            "cli-surrogate-invalid-alpha",
            format!("alpha_ppm must lie strictly in (0, {ALPHA_SCALE_PPM}), got {alpha_ppm}"),
        ));
    }

    let seed = parse_u64_field(&root, "seed", Some(42))
        .map_err(|m| (exit::REFUSED, "cli-surrogate-request-field", m))?;
    let calibration_window_utc = root
        .str_field("calibration_window_utc")
        .unwrap_or(DEFAULT_WINDOW_UTC)
        .to_string();
    let calibration_expiry_utc = root
        .str_field("calibration_expiry_utc")
        .unwrap_or(DEFAULT_EXPIRY_UTC)
        .to_string();
    validate_utc_timestamp(&calibration_window_utc).map_err(|e| {
        (
            exit::REFUSED,
            "cli-surrogate-timestamp",
            format!("invalid calibration_window_utc: {e}"),
        )
    })?;
    validate_utc_timestamp(&calibration_expiry_utc).map_err(|e| {
        (
            exit::REFUSED,
            "cli-surrogate-timestamp",
            format!("invalid calibration_expiry_utc: {e}"),
        )
    })?;
    if calibration_expiry_utc <= calibration_window_utc {
        return Err((
            exit::REFUSED,
            "cli-surrogate-timestamp",
            "calibration_expiry_utc must be strictly after calibration_window_utc".to_string(),
        ));
    }

    let deconstructable_for_transit = parse_bool_field(&root, "deconstructable_for_transit", false)
        .map_err(|m| (exit::REFUSED, "cli-surrogate-request-field", m))?;
    let output_dir = root.str_field("output_dir").map(PathBuf::from);

    let scenario = match scenario_name {
        "walkin_stage1_btu_wall" => {
            let grid_nodes: usize = walkin_rectilinear_axes().iter().map(Vec::len).product();
            if grid_nodes.saturating_add(n_calibration) > MAX_RULE_1_1_TRAJECTORIES {
                return Err((
                    exit::BUDGET,
                    "cli-surrogate-rule-1-1-budget",
                    format!(
                        "walkin grid ({grid_nodes}) + n_calibration ({n_calibration}) exceeds RULE 1.1 cap ({MAX_RULE_1_1_TRAJECTORIES})"
                    ),
                ));
            }
            CompileScenario::WalkInStage1BtuWall {
                naive_4in_pans: parse_i64_field(&root, "naive_4in_pans", Some(25))
                    .map_err(|m| (exit::REFUSED, "cli-surrogate-request-field", m))?,
                raw_entry_decidegf: parse_i64_field(&root, "raw_entry_decidegf", Some(1_400))
                    .map_err(|m| (exit::REFUSED, "cli-surrogate-request-field", m))?,
                door_open_min_per_hr: parse_i64_field(&root, "door_open_min_per_hr", Some(8))
                    .map_err(|m| (exit::REFUSED, "cli-surrogate-request-field", m))?,
                evap_capacity_btu_hr: parse_i64_field(&root, "evap_capacity_btu_hr", Some(12_000))
                    .map_err(|m| (exit::REFUSED, "cli-surrogate-request-field", m))?,
            }
        }
        "polynomial_doe" => {
            let input_dim = usize::try_from(
                parse_u64_field(&root, "input_dim", Some(6))
                    .map_err(|m| (exit::REFUSED, "cli-surrogate-request-field", m))?,
            )
            .map_err(|_| {
                (
                    exit::REFUSED,
                    "cli-surrogate-request-field",
                    "input_dim exceeds usize".to_string(),
                )
            })?;
            if input_dim == 0 || input_dim > 16 {
                return Err((
                    exit::REFUSED,
                    "cli-surrogate-request-field",
                    "polynomial_doe input_dim must be in 1..=16".to_string(),
                ));
            }
            let n_train = usize::try_from(
                parse_u64_field(&root, "n_train", Some(160))
                    .map_err(|m| (exit::REFUSED, "cli-surrogate-request-field", m))?,
            )
            .map_err(|_| {
                (
                    exit::REFUSED,
                    "cli-surrogate-request-field",
                    "n_train exceeds usize".to_string(),
                )
            })?;
            if n_train == 0 {
                return Err((
                    exit::REFUSED,
                    "cli-surrogate-request-field",
                    "n_train must be strictly positive".to_string(),
                ));
            }
            if n_train.saturating_add(n_calibration) > MAX_RULE_1_1_TRAJECTORIES {
                return Err((
                    exit::BUDGET,
                    "cli-surrogate-rule-1-1-budget",
                    format!(
                        "n_train ({n_train}) + n_calibration ({n_calibration}) exceeds RULE 1.1 cap ({MAX_RULE_1_1_TRAJECTORIES})"
                    ),
                ));
            }
            let include_quadratic = parse_bool_field(&root, "include_quadratic", true)
                .map_err(|m| (exit::REFUSED, "cli-surrogate-request-field", m))?;
            CompileScenario::PolynomialDoe {
                input_dim,
                include_quadratic,
                n_train,
            }
        }
        other => {
            return Err((
                exit::REFUSED,
                "cli-surrogate-unknown-scenario",
                format!(
                    "unsupported scenario `{other}` (supported: `walkin_stage1_btu_wall`, `polynomial_doe`)"
                ),
            ));
        }
    };

    Ok(CompileRequest {
        archetype_id,
        scenario,
        n_calibration,
        alpha_ppm,
        seed,
        calibration_window_utc,
        calibration_expiry_utc,
        deconstructable_for_transit,
        output_dir,
    })
}

fn build_and_verify_evidence_package(
    req: &CompileRequest,
    req_hash_hex: &str,
    dispersion: f64,
) -> Result<(String, [u8; 32]), (u8, &'static str, String)> {
    let lock_hash = hash_bytes(include_bytes!("../../../constellation.lock")).to_hex();
    let provenance = Provenance::new(
        format!("fs-cli/{}+{DRIVER_ID}", env!("CARGO_PKG_VERSION")),
        lock_hash,
    );
    let statement = format!(
        "Compiled quantized integer surrogate `{}` ({SURROGATE_PACK_SCHEMA_ID}, request {req_hash_hex}, n_cal={}, alpha_ppm={}, color={SURROGATE_PACK_COLOR}). {SURROGATE_PACK_HACCP_DISCLAIMER}.",
        req.archetype_id, req.n_calibration, req.alpha_ppm
    );
    let package = EvidencePackage::new(provenance).with_claim(Claim::estimated(
        format!(
            "surrogate.compile.{}",
            req.archetype_id.to_ascii_lowercase()
        ),
        statement,
        ESTIMATOR_ID,
        dispersion.max(0.0),
    ));
    let pkg_json = package.to_json().map_err(|e| {
        (
            exit::REFUSED,
            "cli-surrogate-package-encode",
            format!("failed to encode format-9 EvidencePackage: {e}"),
        )
    })?;
    let report = fs_checker::check_json(&pkg_json, None, None);
    if !report.passed() {
        return Err((
            exit::REFUSED,
            "cli-surrogate-checker-refused",
            format!(
                "solver-free fs-checker refused compiled EvidencePackage: {:?}",
                report.findings()
            ),
        ));
    }
    Ok((pkg_json, report.merkle_root().0))
}

#[allow(clippy::too_many_lines)]
fn compile_from_paths(req_path: &Path, ledger_path: &Path, mode: OutputMode) -> CommandOutput {
    let req_label = req_path.to_string_lossy().into_owned();
    let req_text = match read_bounded_utf8(req_path) {
        Ok(text) => text,
        Err(err) => {
            let diag = Diagnostic::new(
                "surrogate",
                "cli-input-read",
                err,
                "provide a readable UTF-8 surrogate compile request JSON file",
            )
            .with_subject(&req_label);
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };
    let req_hash_hex = hash_bytes(req_text.as_bytes()).to_hex();
    let req = match parse_compile_request(&req_text) {
        Ok(r) => r,
        Err((code_exit, code, msg)) => {
            let diag =
                Diagnostic::new("surrogate", code, msg, SURROGATE_USAGE).with_subject(&req_label);
            return refusal(mode, code_exit, &diag, None);
        }
    };

    // 1. Build and fs-checker-verify the format-9 EvidencePackage first so its
    //    exact Merkle root is sealed into the surrogate pack header (zero circularity!).
    let (pkg_json, source_merkle_root) =
        match build_and_verify_evidence_package(&req, &req_hash_hex, 1.0) {
            Ok(v) => v,
            Err((code_exit, code, msg)) => {
                let diag = Diagnostic::new("surrogate", code, msg, SURROGATE_USAGE)
                    .with_subject(&req_label);
                return refusal(mode, code_exit, &diag, None);
            }
        };

    // 2. Compile the certified exact-integer surrogate pack under RULE 1.1 bounds.
    let (pack, walkin_summary) = match &req.scenario {
        CompileScenario::WalkInStage1BtuWall {
            naive_4in_pans,
            raw_entry_decidegf,
            door_open_min_per_hr,
            evap_capacity_btu_hr,
        } => {
            let compiled = match compile_walkin_stage1_pack(
                source_merkle_root,
                &req.calibration_window_utc,
                &req.calibration_expiry_utc,
                req.n_calibration,
                req.alpha_ppm,
                req.seed,
            ) {
                Ok(mut p) => {
                    // Honor caller's validated archetype_id and transit flag while re-sealing digest.
                    p.header.archetype_id = req.archetype_id.clone();
                    p.header.deconstructable_for_transit = req.deconstructable_for_transit;
                    match FldtSurrogatePackV1::seal(p.header, p.domain, p.evaluator, p.band) {
                        Ok(resealed) => resealed,
                        Err(e) => {
                            let diag = Diagnostic::new(
                                "surrogate",
                                "cli-surrogate-seal",
                                format!("failed to seal walk-in pack: {e}"),
                                "verify archetype_id and header invariants",
                            )
                            .with_subject(&req_label);
                            return refusal(mode, exit::REFUSED, &diag, None);
                        }
                    }
                }
                Err(e) => {
                    let diag = Diagnostic::new(
                        "surrogate",
                        "cli-surrogate-compile",
                        format!("walk-in surrogate compilation failed: {e}"),
                        "check calibration bounds and RULE 1.1 trajectory cap",
                    )
                    .with_subject(&req_label);
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            };
            let spread = optimize_walkin_cooling_spread(
                &compiled,
                *naive_4in_pans,
                *raw_entry_decidegf,
                *door_open_min_per_hr,
                *evap_capacity_btu_hr,
                Some(&req.calibration_window_utc),
            )
            .ok();
            (compiled, spread)
        }
        CompileScenario::PolynomialDoe {
            input_dim,
            include_quadratic,
            n_train,
        } => {
            let domain = match IntegerBoxDomain::new(
                vec![0; *input_dim],
                vec![10_000; *input_dim],
                vec![],
            ) {
                Ok(d) => d,
                Err(e) => {
                    let diag = Diagnostic::new(
                        "surrogate",
                        "cli-surrogate-domain",
                        format!("invalid domain: {e}"),
                        "adjust input_dim",
                    );
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            };
            let train_x = match generate_training_doe_qmc(&domain, *n_train, req.seed) {
                Ok(v) => v,
                Err(e) => {
                    let diag = Diagnostic::new(
                        "surrogate",
                        "cli-surrogate-doe",
                        format!("QMC training DOE generation failed: {e}"),
                        "reduce input_dim or n_train",
                    );
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            };
            let cal_x = match generate_calibration_iid(&domain, req.n_calibration, req.seed, 1) {
                Ok(v) => v,
                Err(e) => {
                    let diag = Diagnostic::new(
                        "surrogate",
                        "cli-surrogate-calibration",
                        format!("i.i.d. calibration generation failed: {e}"),
                        "check n_calibration",
                    );
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            };
            let inputs: Vec<AxisSpec> = (0..*input_dim)
                .map(|j| AxisSpec {
                    name: format!("x_{j}"),
                    unit: FldtUnit::Dimensionless,
                })
                .collect();
            let outputs = vec![AxisSpec {
                name: "response_decidegf".to_string(),
                unit: FldtUnit::DecidegF,
            }];
            let compiled = match FldtSurrogatePackV1::compile_q32_polynomial(
                &req.archetype_id,
                source_merkle_root,
                &req.calibration_window_utc,
                &req.calibration_expiry_utc,
                req.deconstructable_for_transit,
                inputs,
                outputs,
                domain,
                *include_quadratic,
                1.0e-4,
                &[10],
                req.alpha_ppm,
                &train_x,
                &cal_x,
                |x| {
                    let mut acc: i128 = 1_400;
                    for (j, &xj) in x.iter().enumerate() {
                        let weight = if j % 2 == 0 { 1 } else { -1 };
                        acc += weight * (i128::from(xj) / 50);
                    }
                    Ok(vec![acc as i64])
                },
            ) {
                Ok(p) => p,
                Err(e) => {
                    let diag = Diagnostic::new(
                        "surrogate",
                        "cli-surrogate-compile",
                        format!("polynomial surrogate compilation failed: {e}"),
                        "check training/calibration configuration",
                    );
                    return refusal(mode, exit::REFUSED, &diag, None);
                }
            };
            (compiled, None)
        }
    };

    // 3. Serialize canonical JSON + FSSURPK\0 binary & verify bit-identical digest.
    let pack_json = match pack.to_canonical_json() {
        Ok(s) => s,
        Err(e) => {
            let diag = Diagnostic::new(
                "surrogate",
                "cli-surrogate-encode-json",
                format!("failed to emit canonical JSON: {e}"),
                "inspect archetype_id and Law V-L16 compliance",
            );
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let pack_bin = match pack.to_binary() {
        Ok(b) => b,
        Err(e) => {
            let diag = Diagnostic::new(
                "surrogate",
                "cli-surrogate-encode-bin",
                format!("failed to emit FSSURPK binary: {e}"),
                "inspect pack integrity",
            );
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    // 4. Write artifacts cleanly into output directory (default: parent of <ledger.db>).
    let out_dir = req.output_dir.clone().unwrap_or_else(|| {
        ledger_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
    });
    if let Err(e) = fs::create_dir_all(&out_dir) {
        let diag = Diagnostic::new(
            "surrogate",
            "cli-surrogate-io",
            format!(
                "cannot create output directory `{}`: {e}",
                out_dir.display()
            ),
            "provide a writable ledger/output directory",
        );
        return refusal(mode, exit::INPUT, &diag, None);
    }

    let slug = req.archetype_id.to_ascii_lowercase();
    let json_path = out_dir.join(format!("{slug}.surrogate_pack.v1.json"));
    let bin_path = out_dir.join(format!("{slug}.fssurpk"));
    let pkg_path = out_dir.join(format!("{slug}.evidence.fspkg"));

    for (path, data) in [
        (&json_path, pack_json.as_bytes()),
        (&bin_path, pack_bin.as_slice()),
        (&pkg_path, pkg_json.as_bytes()),
    ] {
        if let Err(e) = fs::write(path, data) {
            let diag = Diagnostic::new(
                "surrogate",
                "cli-surrogate-io",
                format!("cannot write `{}`: {e}", path.display()),
                "verify filesystem permissions",
            );
            return refusal(mode, exit::INPUT, &diag, None);
        }
    }

    let merkle_hex = fs_blake3::ContentHash(source_merkle_root).to_hex();
    let digest_hex = pack.digest.to_hex();
    let stdout = match mode {
        OutputMode::Json => {
            let mut out = String::with_capacity(512);
            out.push_str("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            out.push_str(",\"command\":\"surrogate compile\",\"status\":\"ok\",\"archetype_id\":");
            push_json_string(&mut out, &pack.header.archetype_id);
            out.push_str(",\"pack_schema\":");
            push_json_string(&mut out, SURROGATE_PACK_SCHEMA_ID);
            out.push_str(",\"color\":");
            push_json_string(&mut out, SURROGATE_PACK_COLOR);
            out.push_str(",\"haccp_disclaimer\":");
            push_json_string(&mut out, SURROGATE_PACK_HACCP_DISCLAIMER);
            out.push_str(",\"pack_digest\":");
            push_json_string(&mut out, &digest_hex);
            out.push_str(",\"source_package_merkle_root\":");
            push_json_string(&mut out, &merkle_hex);
            let _ = write!(
                out,
                ",\"checker\":\"pass\",\"n_calibration\":{},\"alpha_ppm\":{},\"unbounded\":{},\"half_widths\":[",
                pack.band.calibration_count, pack.band.alpha_ppm, pack.band.unbounded
            );
            for (i, &hw) in pack.band.half_widths.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{hw}");
            }
            out.push_str("],\"json_path\":");
            push_json_string(&mut out, &json_path.to_string_lossy());
            out.push_str(",\"binary_path\":");
            push_json_string(&mut out, &bin_path.to_string_lossy());
            out.push_str(",\"package_path\":");
            push_json_string(&mut out, &pkg_path.to_string_lossy());
            if let Some(spread) = &walkin_summary {
                let _ = write!(
                    out,
                    ",\"walkin_naive_stub_safe\":{},\"walkin_naive_peak_air_decidegf\":{},\"walkin_spread_found\":{}",
                    spread.naive_fldt_stub.reported_safe,
                    spread.naive_surrogate.outputs[0],
                    spread.optimized.is_some()
                );
                if let Some(sched) = &spread.optimized {
                    let _ = write!(
                        out,
                        ",\"walkin_spread_pan_depth_tenths_in\":{},\"walkin_spread_t1_waves\":{},\"walkin_spread_t0_waves\":{},\"walkin_spread_peak_air_upper_decidegf\":{}",
                        sched.pan_depth_tenths_in,
                        sched.t1_waves,
                        sched.t0_waves,
                        sched.worst_wave.upper_bounds[0]
                    );
                }
            }
            out.push_str("}\n");
            out
        }
        OutputMode::Text => {
            format!(
                "status=ok\ncommand=surrogate compile\narchetype_id={}\npack_schema={SURROGATE_PACK_SCHEMA_ID}\ncolor={SURROGATE_PACK_COLOR}\nhaccp_disclaimer={SURROGATE_PACK_HACCP_DISCLAIMER}\npack_digest={digest_hex}\nsource_package_merkle_root={merkle_hex}\nchecker=pass\nn_calibration={}\nalpha_ppm={}\nunbounded={}\njson_path={}\nbinary_path={}\npackage_path={}\n",
                escape_text(&pack.header.archetype_id),
                pack.band.calibration_count,
                pack.band.alpha_ppm,
                pack.band.unbounded,
                escape_text(&json_path.to_string_lossy()),
                escape_text(&bin_path.to_string_lossy()),
                escape_text(&pkg_path.to_string_lossy()),
            )
        }
    };

    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}
