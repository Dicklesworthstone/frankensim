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
//!
//! `frankensim surrogate query <pack> <input>=<value> ...` answers from a compiled pack, with the pack's
//! error bars, the age of its calibration, and a mark when the kitchen's readings no longer agree with
//! the values it was compiled with ([`crate::surrogate_standing`]).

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
    MAX_RULE_1_1_TRAJECTORIES, QuantizedDecision, QuantizedError, SURROGATE_PACK_COLOR,
    SURROGATE_PACK_HACCP_DISCLAIMER, SURROGATE_PACK_SCHEMA_ID, generate_calibration_iid,
    generate_training_doe_qmc, validate_archetype_id,
};
use fs_surrogate::walkin_spread::{
    WalkInKitchen, WalkInPortion, WalkInSpreadReport, WalkInWaveAssessment, assess_walkin_wave,
    optimize_walkin_cooling_spread,
};

use crate::assimilate_command::parse_opt_str;
use crate::calibration::{CalibrationAge, pack_dates};
use crate::json_read::JsonValue;
use crate::kitchen_coldwatch::clock_s;
use crate::kitchen_opt_command::only;
use crate::surrogate_standing::{self, Measured};
use crate::{
    CommandOutput, Diagnostic, MAX_PROJECT_BYTES, OutputMode, RESULT_SCHEMA, escape_text, exit,
    push_json_string, refusal,
};

const DRIVER_ID: &str = "surrogate-compile-v1";
const ESTIMATOR_ID: &str = "frankensim-surrogate-compiler:v1";
const SURROGATE_USAGE: &str =
    "frankensim [--json] surrogate {compile|govern} <request.json> <ledger.db>";
const QUERY_USAGE: &str = "frankensim [--json] surrogate query <pack.json|pack.fssurpk> [--as-of <UTC>] <input>=<value> ... [pre_entry_elapsed_min=<minutes>]\n  For walk-in loads, pre_entry_elapsed_min records whole minutes of cooling before entry. It does not establish a threshold crossing.";

#[derive(Debug, Clone)]
enum CompileScenario {
    WalkInStage1BtuWall {
        kitchen: WalkInKitchen,
        /// Reported history of this load, separate from the five model inputs.
        pre_entry_elapsed_min: Option<u64>,
        /// What was assumed to turn the measured values into the room.
        note: Option<String>,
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
    age: CalibrationAge,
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
            "Usage:\n  {SURROGATE_USAGE}\n  {QUERY_USAGE}\n\nCompiles a certified exact-integer fldt.physics.surrogate_pack.v1 JSON + FSSURPK\\0 binary pack and format-9 EvidencePackage verified by fs-checker.\n\nA walk-in pack (`\"scenario\": \"walkin_stage1_btu_wall\"`) is compiled for the kitchen the request describes: `naive_4in_pans`, `raw_entry_decidegf`, `door_open_min_per_hr` and `evap_capacity_btu_hr`, the evaporator's rated capacity. Its error bars are drawn from that kitchen's questions. What `assimilate` or `kitchen-coldwatch` found goes under `measured`, each as {{\"value\": ..., \"std\": ...}}: `evaporator_capacity_fraction`, `walkin_ua_w_per_k`, `gasket_infiltration_cd`, `condenser_fouling_factor`. A larger std widens the error bars.\n\n`query` answers from a compiled pack, with its error bars and the age of its calibration. It refuses after the pack's expiry, and marks the answer when the last `assimilate` in the pack's folder disagrees with the values the pack was compiled with.\n"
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
        [sub, pack_path, inputs @ ..] if sub == "query" => {
            match query(Path::new(pack_path), inputs, mode) {
                Ok(stdout) => CommandOutput {
                    exit_code: exit::SUCCESS,
                    stdout,
                    stderr: String::new(),
                },
                Err((code_exit, code, msg)) => {
                    let diag = Diagnostic::new("surrogate", code, msg, QUERY_USAGE)
                        .with_subject(pack_path);
                    refusal(mode, code_exit, &diag, None)
                }
            }
        }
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
                "arguments do not match `surrogate {compile|govern} <request.json> <ledger.db>` or `surrogate query <pack> <input>=<value> ...`",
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

/// What every compile request may state, and what each scenario adds to it.
const ANY_SCENARIO: [&str; 10] = [
    "archetype_id",
    "scenario",
    "n_calibration",
    "alpha_ppm",
    "seed",
    "calibration_window_utc",
    "calibration_expiry_utc",
    "as_of_utc",
    "deconstructable_for_transit",
    "output_dir",
];
const WALK_IN: [&str; 6] = [
    "measured",
    "naive_4in_pans",
    "raw_entry_decidegf",
    "door_open_min_per_hr",
    "evap_capacity_btu_hr",
    "pre_entry_elapsed_min",
];
const POLYNOMIAL: [&str; 3] = ["input_dim", "n_train", "include_quadratic"];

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
    let field = |m: String| (exit::REFUSED, "cli-surrogate-request-field", m);
    let scenario_name = parse_opt_str(&root, "scenario")
        .map_err(field)?
        .unwrap_or("walkin_stage1_btu_wall");
    // An unknown scenario is refused by its name below.
    let own: Option<&[&str]> = match scenario_name {
        "walkin_stage1_btu_wall" => Some(&WALK_IN),
        "polynomial_doe" => Some(&POLYNOMIAL),
        _ => None,
    };
    if let Some(own) = own {
        only(
            &root,
            &[ANY_SCENARIO.as_slice(), own].concat(),
            "the request",
        )
        .map_err(field)?;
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
    let (calibration_window_utc, calibration_expiry_utc, age) =
        pack_dates(&root).map_err(|e| (exit::REFUSED, "cli-surrogate-timestamp", e))?;

    let deconstructable_for_transit = parse_bool_field(&root, "deconstructable_for_transit", false)
        .map_err(|m| (exit::REFUSED, "cli-surrogate-request-field", m))?;
    let output_dir = parse_opt_str(&root, "output_dir")
        .map_err(field)?
        .map(PathBuf::from);

    let scenario = match scenario_name {
        "walkin_stage1_btu_wall" => {
            let int = |key, default| {
                parse_i64_field(&root, key, Some(default))
                    .map_err(|m| (exit::REFUSED, "cli-surrogate-request-field", m))
            };
            let (room, room_std, note) = Measured::parse(&root)
                .and_then(|measured| measured.room())
                .map_err(|m| (exit::REFUSED, "cli-surrogate-measured", m))?;
            let kitchen = WalkInKitchen {
                pans_4in: int("naive_4in_pans", 25)?,
                entry_decidegf: int("raw_entry_decidegf", 1_400)?,
                door_open_min_per_hr: int("door_open_min_per_hr", 8)?,
                evap_capacity_btu_hr: int("evap_capacity_btu_hr", 12_000)?,
                room,
                room_std,
            };
            let axes = kitchen
                .axes()
                .map_err(|e| (exit::REFUSED, "cli-surrogate-kitchen", e.to_string()))?;
            let grid_nodes: usize = axes.iter().map(Vec::len).product();
            if grid_nodes.saturating_add(n_calibration) > MAX_RULE_1_1_TRAJECTORIES {
                return Err((
                    exit::BUDGET,
                    "cli-surrogate-rule-1-1-budget",
                    format!(
                        "walkin grid ({grid_nodes}) + n_calibration ({n_calibration}) exceeds RULE 1.1 cap ({MAX_RULE_1_1_TRAJECTORIES})"
                    ),
                ));
            }
            let pre_entry_elapsed_min = match root.get("pre_entry_elapsed_min") {
                None | Some(JsonValue::Null) => None,
                Some(_) => Some(
                    parse_u64_field(&root, "pre_entry_elapsed_min", None)
                        .map_err(|m| (exit::REFUSED, "cli-surrogate-request-field", m))?,
                ),
            };
            CompileScenario::WalkInStage1BtuWall {
                kitchen,
                pre_entry_elapsed_min,
                note,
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
        age,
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
        CompileScenario::WalkInStage1BtuWall { kitchen, .. } => {
            let compiled = match kitchen.compile_pack(
                &req.archetype_id,
                source_merkle_root,
                &req.calibration_window_utc,
                &req.calibration_expiry_utc,
                req.deconstructable_for_transit,
                req.n_calibration,
                req.alpha_ppm,
                req.seed,
            ) {
                Ok(p) => p,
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
            let spread = Some(
                optimize_walkin_cooling_spread(
                    &compiled,
                    kitchen.pans_4in,
                    kitchen.entry_decidegf,
                    kitchen.door_open_min_per_hr,
                    kitchen.evap_capacity_btu_hr,
                    Some(&req.age.as_of_utc()),
                )
                .map_err(|e| e.to_string()),
            );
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

    // The request stays with the pack: it says which values the pack was compiled with.
    let kept = surrogate_standing::keep_request(&out_dir, &slug, &req_text)
        .and_then(|path| Ok((path, surrogate_standing::out_of_date(&out_dir, &slug)?)));
    let (request_path, out_of_date) = match kept {
        Ok(kept) => kept,
        Err(e) => {
            let diag = Diagnostic::new(
                "surrogate",
                "cli-surrogate-io",
                e,
                "verify the files in the output directory",
            );
            return refusal(mode, exit::INPUT, &diag, None);
        }
    };
    let (note, elapsed) = match &req.scenario {
        CompileScenario::WalkInStage1BtuWall {
            note,
            pre_entry_elapsed_min,
            ..
        } => (note.as_deref(), *pre_entry_elapsed_min),
        CompileScenario::PolynomialDoe { .. } => (None, None),
    };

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
            req.age.push_json(&mut out);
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
            out.push_str(",\"request_path\":");
            push_json_string(&mut out, &request_path.to_string_lossy());
            out.push_str(",\"half_widths_cover\":");
            push_json_string(&mut out, HALF_WIDTHS_COVER);
            for (key, text) in [
                ("measured_note", note),
                ("out_of_date", out_of_date.as_deref()),
            ] {
                if let Some(text) = text {
                    let _ = write!(out, ",\"{key}\":");
                    push_json_string(&mut out, text);
                }
            }
            if let Some(Err(why)) = &walkin_summary {
                out.push_str(",\"walkin_refused\":");
                push_json_string(&mut out, why);
            }
            if let Some(Ok(spread)) = &walkin_summary {
                out.push_str(",\"walkin_scope\":");
                push_json_string(&mut out, WALKIN_SCOPE);
                out.push_str(",\"walkin_requested\":");
                push_wave(&mut out, &spread.naive_surrogate, elapsed);
                out.push_str(",\"walkin_candidate\":");
                match screened_portion(spread, out_of_date.is_some()) {
                    Ok(portion) => {
                        let _ = write!(
                            out,
                            "{{\"portions_by_volume\":{},\"total_physical_pans\":{},\"feasibility\":\"unverified\",\"wave\":",
                            portion.portions, portion.total_physical_pans,
                        );
                        push_wave(&mut out, &portion.wave, elapsed);
                        out.push('}');
                    }
                    Err(why) => {
                        out.push_str("null,\"walkin_candidate_reason\":");
                        push_json_string(&mut out, why);
                    }
                }
            }
            out.push_str("}\n");
            out
        }
        OutputMode::Text => {
            format!(
                "status=ok\ncommand=surrogate compile\narchetype_id={}\npack_schema={SURROGATE_PACK_SCHEMA_ID}\ncolor={SURROGATE_PACK_COLOR}\nhaccp_disclaimer={SURROGATE_PACK_HACCP_DISCLAIMER}\ncalibration={}\npack_digest={digest_hex}\nsource_package_merkle_root={merkle_hex}\nchecker=pass\nn_calibration={}\nalpha_ppm={}\nunbounded={}\nerror_bars={}\nerror_bars_cover={HALF_WIDTHS_COVER}\n{}json_path={}\nbinary_path={}\npackage_path={}\nrequest_path={}\n",
                escape_text(&pack.header.archetype_id),
                escape_text(&req.age.sentence()),
                pack.band.calibration_count,
                pack.band.alpha_ppm,
                pack.band.unbounded,
                error_bars(&pack),
                plain_findings(
                    walkin_summary.as_ref(),
                    note,
                    out_of_date.as_deref(),
                    elapsed
                ),
                escape_text(&json_path.to_string_lossy()),
                escape_text(&bin_path.to_string_lossy()),
                escape_text(&pkg_path.to_string_lossy()),
                escape_text(&request_path.to_string_lossy()),
            )
        }
    };

    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

/// What a pack's error bars are about.
const HALF_WIDTHS_COVER: &str = "error against the model for one random question over the calibration domain, including the spread of measured inputs. A missing interval carries no timing claim";
const WALKIN_SCOPE: &str = "Estimated for one isolated load. Only pan count and depth can change. Check available pans, space, elapsed cooling time before entry and room recovery. Calibration gives no coverage after selection or across loads. No schedule or safety verdict.";

fn screened_portion(
    report: &WalkInSpreadReport,
    out_of_date: bool,
) -> Result<&WalkInPortion, &'static str> {
    if out_of_date {
        return Err("withheld pending recalibration");
    }
    if report.naive_surrogate.query[2] < 1350 {
        return Err("the 135 F crossing before entry is unobserved");
    }
    report
        .candidate
        .as_ref()
        .ok_or("no tested portion met all model cutoffs")
}

fn push_wave(out: &mut String, wave: &WalkInWaveAssessment, elapsed: Option<u64>) {
    let [pans, depth, entry, door, capacity] = wave.query;
    let _ = write!(
        out,
        "{{\"query\":{{\"hot_pans_count\":{pans},\"pan_depth_tenths_in\":{depth},\"prechill_temp_decidegf\":{entry},\"door_open_min_per_hr\":{door},\"evap_capacity_btu_hr\":{capacity}}},\"peak_air_decidegf\":{},\"peak_air_upper_decidegf\":{},\"peak_load_btu_hr\":{},\"pre_entry_elapsed_min\":{}",
        wave.peak_air_decidegf,
        wave.peak_upper_decidegf(),
        wave.peak_load_btu_hr,
        elapsed.map_or_else(|| "null".into(), |m| m.to_string()),
    );
    for (i, stage) in wave.stages.iter().enumerate() {
        let _ = write!(
            out,
            ",\"stage{}\":{{\"status\":\"{}\",\"minutes\":",
            i + 1,
            stage.status()
        );
        if let Some(minutes) = stage.minutes() {
            let _ = write!(
                out,
                "{minutes},\"half_width_min\":{}",
                wave.half_widths[i + 1]
            );
        } else {
            out.push_str("null,\"half_width_min\":null");
        }
        out.push('}');
    }
    out.push('}');
}

fn wave_description(wave: &WalkInWaveAssessment, elapsed: Option<u64>) -> String {
    let [pans, depth, entry, door, capacity] = wave.query;
    let history = elapsed.map_or_else(|| "unknown".into(), |m| format!("{m} min reported"));
    let [first, second] = wave.stages.map(|stage| {
        stage
            .minutes()
            .map_or_else(|| stage.status().to_owned(), |m| format!("{m} min"))
    });
    format!(
        "{pans} pans at {:.1} in, entry {:.1} F, door open {door} min/h, {capacity} Btu/h. Time before entry {history}. Estimated peak {:.1} F, plus width {:.1} F. Stages 135 to 70 F {first}, 70 to 41 F {second}.",
        depth as f64 / 10.0,
        entry as f64 / 10.0,
        wave.peak_air_decidegf as f64 / 10.0,
        wave.half_widths[0] as f64 / 10.0
    )
}

/// `value` of an axis or an output, with its unit. Tenths of a degree are written as degrees.
fn in_unit(value: i64, spec: &AxisSpec) -> String {
    match spec.unit {
        FldtUnit::DecidegF => format!("{:.1} F", value as f64 / 10.0),
        FldtUnit::BtuPerHr => format!("{value} Btu/h"),
        _ if spec.name.ends_with("_min") => format!("{value} min"),
        FldtUnit::Count | FldtUnit::Dimensionless => value.to_string(),
        unit => format!("{value} {}", unit.as_str()),
    }
}

/// An output's name without its unit.
fn plain_name(spec: &AxisSpec) -> &str {
    ["_decidegf", "_btu_hr", "_min"]
        .into_iter()
        .find_map(|unit| spec.name.strip_suffix(unit))
        .unwrap_or(&spec.name)
}

fn error_bars(pack: &FldtSurrogatePackV1) -> String {
    let bars = pack.header.outputs.iter().zip(&pack.band.half_widths);
    bars.map(|(spec, &half)| format!("{} +-{}", plain_name(spec), in_unit(half, spec)))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The compile's findings for the text output, one line each.
fn plain_findings(
    walk_in: Option<&Result<WalkInSpreadReport, String>>,
    note: Option<&str>,
    out_of_date: Option<&str>,
    elapsed: Option<u64>,
) -> String {
    let mut out = String::new();
    if let Some(note) = note {
        let _ = writeln!(out, "measured_note={}", escape_text(note));
    }
    match walk_in {
        None => {}
        Some(Err(why)) => {
            let _ = writeln!(out, "walkin_refused={}", escape_text(why));
        }
        Some(Ok(report)) => {
            let _ = writeln!(
                out,
                "walkin_requested={}",
                wave_description(&report.naive_surrogate, elapsed)
            );
            let _ = match screened_portion(report, out_of_date.is_some()) {
                Err(why) => writeln!(out, "walkin_candidate={why}"),
                Ok(portion) => writeln!(
                    out,
                    "walkin_candidate={} {} pans total in {} portions by volume. Feasibility unverified.",
                    wave_description(&portion.wave, elapsed),
                    portion.total_physical_pans,
                    portion.portions,
                ),
            };
            let _ = writeln!(out, "walkin_scope={WALKIN_SCOPE}");
        }
    }
    if let Some(mark) = out_of_date {
        let _ = writeln!(out, "surrogate={mark}");
    }
    out
}

/// `surrogate query`: one answer of a compiled pack.
fn query(
    pack_path: &Path,
    args: &[String],
    mode: OutputMode,
) -> Result<String, (u8, &'static str, String)> {
    let usage = |m: String| (exit::USAGE, "cli-surrogate-query-input", m);
    let unreadable = |m: String| (exit::INPUT, "cli-surrogate-pack", m);
    let bytes = fs::read(pack_path)
        .map_err(|e| unreadable(format!("cannot read `{}`: {e}", pack_path.display())))?;
    let pack = match std::str::from_utf8(&bytes) {
        Ok(text) if text.trim_start().starts_with('{') => {
            FldtSurrogatePackV1::from_canonical_json(text)
        }
        _ => FldtSurrogatePackV1::from_binary(&bytes),
    }
    .map_err(|e| {
        unreadable(format!(
            "`{}` is not a surrogate pack: {e}",
            pack_path.display()
        ))
    })?;

    let (as_of, given) = match args {
        [flag, utc, rest @ ..] if flag == "--as-of" => (Some(utc.clone()), rest),
        _ => (None, args),
    };
    let mut x: Vec<Option<i64>> = vec![None; pack.header.inputs.len()];
    let takes = || {
        let inputs = pack.header.inputs.iter().zip(pack.domain.min());
        inputs
            .zip(pack.domain.max())
            .map(|((spec, lo), hi)| format!("{} ({lo} to {hi})", spec.name))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut elapsed = None;
    for arg in given {
        if pack.has_walkin_timing()
            && let Some(minutes) = arg.strip_prefix("pre_entry_elapsed_min=")
        {
            let value = minutes.parse::<u64>().map_err(|_| {
                usage("pre_entry_elapsed_min requires non-negative whole minutes".into())
            })?;
            if elapsed.replace(value).is_some() {
                return Err(usage("state pre_entry_elapsed_min once".into()));
            }
            continue;
        }
        let named = arg.split_once('=').and_then(|(name, value)| {
            let i = pack.header.inputs.iter().position(|s| s.name == name)?;
            Some((i, value.parse::<i64>().ok()?))
        });
        let Some((i, value)) = named else {
            return Err(usage(format!(
                "`{arg}` is not <input>=<whole number>; this pack takes {}",
                takes()
            )));
        };
        if x[i].replace(value).is_some() {
            return Err(usage(format!("state {} once", pack.header.inputs[i].name)));
        }
    }
    let Some(x) = x.into_iter().collect::<Option<Vec<i64>>>() else {
        return Err(usage(format!(
            "state every input; this pack takes {}",
            takes()
        )));
    };

    let header = &pack.header;
    let time = JsonValue::Object(
        as_of
            .into_iter()
            .map(|utc| ("as_of_utc".to_owned(), JsonValue::Str(utc)))
            .collect(),
    );
    let age = clock_s(&header.calibration_window_utc)
        .ok_or_else(|| "the pack's calibration date cannot be read".to_owned())
        .and_then(|measured| {
            CalibrationAge::of(&time, measured, Some(&header.calibration_expiry_utc))
        })
        .map_err(|m| (exit::REFUSED, "cli-surrogate-timestamp", m))?;
    if age.expired() {
        return Err((exit::REFUSED, "cli-surrogate-expired", age.sentence()));
    }
    let wave = if pack.has_walkin_timing() {
        let query = x
            .as_slice()
            .try_into()
            .map_err(|_| unreadable("a walk-in grid requires five inputs".into()))?;
        Some(
            assess_walkin_wave(&pack, query, Some(&age.as_of_utc()))
                .map_err(|e| (exit::REFUSED, "cli-surrogate-query", e.to_string()))?,
        )
    } else {
        None
    };
    let (outputs, half_widths) = if let Some(w) = &wave {
        (
            vec![
                Some(w.peak_air_decidegf),
                w.stages[0].minutes(),
                w.stages[1].minutes(),
                Some(w.peak_load_btu_hr),
            ],
            w.half_widths.to_vec(),
        )
    } else {
        let any = vec![i64::MAX; header.outputs.len()];
        let decision = pack
            .query_at_utc(&x, &any, Some(&age.as_of_utc()))
            .map_err(|e| (exit::REFUSED, "cli-surrogate-query", e.to_string()))?;
        match decision {
            QuantizedDecision::UseSurrogate {
                outputs,
                half_widths,
            } => (outputs.into_iter().map(Some).collect(), half_widths),
            QuantizedDecision::Escalate { reason } => {
                return Err((
                    exit::REFUSED,
                    "cli-surrogate-query",
                    format!("{reason}. This pack takes {}", takes()),
                ));
            }
        }
    };
    let partial = outputs.contains(&None);
    let folder = pack_path.parent().unwrap_or(Path::new(""));
    let slug = header.archetype_id.to_ascii_lowercase();
    let mark = surrogate_standing::out_of_date(folder, &slug).map_err(unreadable)?;

    let mut out = String::new();
    let answers = header.outputs.iter().zip(outputs).zip(half_widths);
    match mode {
        OutputMode::Json => {
            out.push_str("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            out.push_str(",\"command\":\"surrogate query\",\"status\":");
            push_json_string(
                &mut out,
                if mark.is_some() {
                    "out-of-date"
                } else if partial {
                    "partial"
                } else {
                    "ok"
                },
            );
            out.push_str(",\"archetype_id\":");
            push_json_string(&mut out, &header.archetype_id);
            out.push_str(",\"color\":");
            push_json_string(&mut out, SURROGATE_PACK_COLOR);
            age.push_json(&mut out);
            if let Some(wave) = &wave {
                out.push_str(",\"pack_digest\":");
                push_json_string(&mut out, &pack.digest.to_hex());
                out.push_str(",\"walkin_scope\":");
                push_json_string(&mut out, WALKIN_SCOPE);
                out.push_str(",\"walkin_wave\":");
                push_wave(&mut out, wave, elapsed);
            }
            if let Some(mark) = &mark {
                out.push_str(",\"out_of_date\":");
                push_json_string(&mut out, mark);
            }
            out.push_str(",\"answers\":[");
            for (i, ((spec, value), half)) in answers.enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str("{\"output\":");
                push_json_string(&mut out, &spec.name);
                if let Some(value) = value {
                    let _ = write!(out, ",\"value\":{value},\"half_width\":{half}}}");
                } else {
                    out.push_str(",\"value\":null,\"half_width\":null}");
                }
            }
            out.push_str("],\"half_widths_cover\":");
            push_json_string(&mut out, HALF_WIDTHS_COVER);
            out.push_str("}\n");
        }
        OutputMode::Text => {
            if let Some(mark) = &mark {
                let _ = writeln!(out, "This surrogate is {mark}\n");
            }
            for ((spec, value), half) in answers {
                let Some(value) = value else {
                    let _ = writeln!(out, "{} = unavailable", plain_name(spec));
                    continue;
                };
                let _ = writeln!(
                    out,
                    "{} = {} +- {}",
                    plain_name(spec),
                    in_unit(value, spec),
                    in_unit(half, spec)
                );
            }
            if let Some(wave) = &wave {
                let _ = writeln!(out, "{} {WALKIN_SCOPE}", wave_description(wave, elapsed));
            }
            let _ = writeln!(out, "calibration: {}", age.sentence());
            let _ = writeln!(out, "The +- is {HALF_WIDTHS_COVER}.");
        }
    }
    Ok(out)
}
