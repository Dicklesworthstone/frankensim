//! `frankensim kitchen-opt <cook-yield|walkin-v2|qsr-whatif> <request.json> <output_dir> [--json]` (`KM7.3`).
//!
//! Dispatches the three Wave-2/3 commercial kitchen physics optimizers and
//! `fldt-what-if` certified exact-integer surrogate pack compiler:
//! - `cook-yield`: Multi-stage combi-oven porous-moisture + shrinkage + USDA FSIS
//!   Appendix A + Arrhenius Maillard CVaR trajectory optimizer (`>= 30,000 ppm` lift).
//! - `walkin-v2`: Walk-In v2 (`KM2.3` evaporator frost UA decay, `+25%` condenser
//!   fouling, defrost collision avoidance, `95 F` air-cooled ice-machine derating)
//!   + Stage-1 ice-bath T-1/T-0 spread optimizer under CVaR robustness.
//! - `qsr-whatif`: a demonstration with built-in numbers ([`QSR_WHATIF_DEMONSTRATION`], on every output): a
//!   `fldt.physics.surrogate_pack.v1` of made-up quick-service curves
//!   + `FSSURPK\0` binary pack compiler + format-9 [`EvidencePackage`] verified by
//!   [`fs_checker::check`], emitting explicit `is_commitment = false` projections.
//!
//! # Operating Discipline
//! - `#![forbid(unsafe_code)]`, `#![warn(missing_docs)]`, zero `serde`.
//! - Non-waivable `PreOperationalDesignScreen/NoRegulatoryCertification` & `is_commitment: false`.
//! - Law V-L16 OEM brand gate (`validate_archetype_id` / `assert_oem_clean`).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read as _;
use std::path::Path;

use fs_blake3::hash_bytes;
use fs_package::{Claim, EvidencePackage, Provenance};
use fs_surrogate::kitchen_opt::{
    CombiProteinSpec, DefrostWindow, IceMachineSpec, QSR_WHATIF_ARCHETYPE_ID,
    QSR_WHATIF_DEMONSTRATION, QsrRushQuery, WalkInV2Config, compile_qsr_whatif_pack,
    evaluate_qsr_whatif, optimize_combi_cook_yield, optimize_walkin_v2_icebath,
};
use fs_surrogate::quantized::{
    ALPHA_SCALE_PPM, QuantizedError, SURROGATE_PACK_COLOR, SURROGATE_PACK_HACCP_DISCLAIMER,
    SURROGATE_PACK_SCHEMA_ID, validate_archetype_id,
};

use crate::json_read::JsonValue;
use crate::{
    CommandOutput, Diagnostic, MAX_PROJECT_BYTES, OutputMode, RESULT_SCHEMA, escape_text, exit,
    push_json_string, refusal,
};

const DRIVER_ID: &str = "kitchen-opt-v1";
const ESTIMATOR_ID: &str = "frankensim-kitchen-opt:v1";
const KITCHEN_OPT_USAGE: &str =
    "frankensim [--json] kitchen-opt <cook-yield|walkin-v2> <request.json> <results folder>";
/// The `model` label of the lumped three-node cook-yield path: a fast screen. `"model":
/// "porous"` runs [`crate::kitchen_cook_yield`] on the porous food model instead.
const LUMPED_MODEL: &str = "lumped-fast-screen";

/// Dispatch `frankensim kitchen-opt ...` subcommands.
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
            "kitchen-opt",
            "cli-argument-encoding",
            "kitchen-opt arguments must be valid UTF-8",
            KITCHEN_OPT_USAGE,
        );
        return refusal(mode, exit::USAGE, &diag, None);
    };

    if argv.is_empty()
        || argv
            .iter()
            .any(|a| a == "--help" || a == "-h" || a == "help")
    {
        let help_text = format!(
            "Usage:\n  {KITCHEN_OPT_USAGE}\n\nSubcommands:\n  cook-yield  Combi-oven cook-yield optimizer: the lumped fast screen, or with \"model\": \"porous\" the porous food model (least cost per batch meeting the lethality target)\n  walkin-v2   Walk-In v2 (frost/fouling/defrost) + 95 F ice-bath T-1/T-0 optimizer\n\n  qsr-whatif  {QSR_WHATIF_DEMONSTRATION} A pack of made-up quick-service curves\n"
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
        [sub, req_path, out_dir] if sub == "cook-yield" => {
            run_cook_yield(Path::new(req_path), Path::new(out_dir), mode)
        }
        [sub, req_path, out_dir] if sub == "walkin-v2" => {
            run_walkin_v2(Path::new(req_path), Path::new(out_dir), mode)
        }
        [sub, req_path, out_dir] if sub == "qsr-whatif" => {
            run_qsr_whatif(Path::new(req_path), Path::new(out_dir), mode)
        }
        _ => {
            let diag = Diagnostic::new(
                "kitchen-opt",
                "cli-kitchen-opt-usage",
                "arguments do not match `kitchen-opt <cook-yield|walkin-v2|qsr-whatif> <request.json> <output_dir>`",
                KITCHEN_OPT_USAGE,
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

/// Refuse a name that is not read at `place`: the run would take its own value for what was meant.
pub(crate) fn only(object: &JsonValue, names: &[&str], place: &str) -> Result<(), String> {
    let fields = object
        .as_object()
        .ok_or_else(|| format!("{place} must be an object"))?;
    match fields
        .iter()
        .find(|(name, _)| !names.contains(&name.as_str()))
    {
        Some((name, _)) => Err(format!(
            "`{name}` is not read in {place}; read there are {}",
            names.join(", ")
        )),
        None => Ok(()),
    }
}

/// The same for every object of the list `key`, when there is one.
pub(crate) fn only_in_list(object: &JsonValue, key: &str, names: &[&str]) -> Result<(), String> {
    let list = match object.get(key) {
        None | Some(JsonValue::Null) => return Ok(()),
        Some(list) => list
            .as_array()
            .ok_or_else(|| format!("`{key}` must be a list"))?,
    };
    list.iter()
        .enumerate()
        .try_for_each(|(i, item)| only(item, names, &format!("`{key}[{i}]`")))
}

/// The fields of a request that hold a word.
const WORDS: [&str; 3] = ["archetype_id", "model", "protein"];

fn only_in_request(
    root: &JsonValue,
    names: &[&str],
    subject: &str,
    mode: OutputMode,
) -> Result<(), CommandOutput> {
    let word = |name: &&&str| root.get(name).is_some() && root.str_field(name).is_none();
    only(root, names, "the request")
        .and_then(|()| match WORDS.iter().find(word) {
            Some(name) => Err(format!("field `{name}` must be a word in quotes")),
            None => Ok(()),
        })
        .map_err(|e| {
            let diag = Diagnostic::new(
                "kitchen-opt",
                "cli-kitchen-opt-field",
                e,
                "correct it or take it out; what a request leaves out takes this program's own value",
            )
            .with_subject(subject);
            refusal(mode, exit::REFUSED, &diag, None)
        })
}

/// The thickness [mm] in `product.size_mm`, the first of its sizes.
fn product_thickness(root: &JsonValue) -> Result<Option<f64>, String> {
    let Some(product) = root.get("product") else {
        return Ok(None);
    };
    only(product, &["size_mm"], "`product` of the lumped model")
        .map_err(|e| format!("{e}; `\"model\": \"porous\"` reads a whole product"))?;
    let first = product
        .get("size_mm")
        .and_then(JsonValue::as_array)
        .and_then(<[JsonValue]>::first)
        .and_then(JsonValue::number_raw)
        .and_then(|raw| raw.parse::<f64>().ok())
        .filter(|size| size.is_finite());
    first.map(Some).ok_or_else(|| {
        "`product.size_mm` must be a list of numbers, the thickness first".to_owned()
    })
}

fn parse_i64_opt(root: &JsonValue, key: &str, default: i64) -> Result<i64, String> {
    match root.get(key) {
        None => Ok(default),
        Some(v) => {
            let raw = v
                .number_raw()
                .ok_or_else(|| format!("field `{key}` must be an integer"))?;
            raw.parse::<i64>()
                .map_err(|_| format!("field `{key}` must be an i64 integer, got `{raw}`"))
        }
    }
}

fn parse_u64_opt(root: &JsonValue, key: &str, default: u64) -> Result<u64, String> {
    match root.get(key) {
        None => Ok(default),
        Some(v) => {
            let raw = v
                .number_raw()
                .ok_or_else(|| format!("field `{key}` must be an unsigned integer"))?;
            raw.parse::<u64>()
                .map_err(|_| format!("field `{key}` must be a u64 integer, got `{raw}`"))
        }
    }
}

fn parse_f64_opt(root: &JsonValue, key: &str, default: f64) -> Result<f64, String> {
    match root.get(key) {
        None => Ok(default),
        Some(v) => {
            let raw = v
                .number_raw()
                .ok_or_else(|| format!("field `{key}` must be a finite number"))?;
            let parsed = raw
                .parse::<f64>()
                .map_err(|_| format!("field `{key}` must be a finite number, got `{raw}`"))?;
            if !parsed.is_finite() {
                return Err(format!("field `{key}` must be finite"));
            }
            Ok(parsed)
        }
    }
}

fn parse_request_root(
    req_path: &Path,
    mode: OutputMode,
) -> Result<(JsonValue, String), CommandOutput> {
    let label = req_path.display().to_string();
    let text = match read_bounded_utf8(req_path) {
        Ok(t) => t,
        Err(msg) => {
            let diag = Diagnostic::new(
                "kitchen-opt",
                "cli-kitchen-opt-io",
                msg,
                "provide a readable UTF-8 request JSON file",
            )
            .with_subject(&label);
            return Err(refusal(mode, exit::INPUT, &diag, None));
        }
    };
    let root = match JsonValue::parse(&text) {
        Ok(v) if v.as_object().is_some() => v,
        Ok(_) => {
            let diag = Diagnostic::new(
                "kitchen-opt",
                "cli-kitchen-opt-shape",
                "request JSON root must be an object",
                "wrap request parameters in a JSON object",
            )
            .with_subject(&label);
            return Err(refusal(mode, exit::REFUSED, &diag, None));
        }
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-opt",
                "cli-kitchen-opt-json",
                format!("invalid request JSON: {e}"),
                "fix JSON syntax in request file",
            )
            .with_subject(&label);
            return Err(refusal(mode, exit::INPUT, &diag, None));
        }
    };
    Ok((root, label))
}

fn validate_archetype_cli(
    archetype_id: &str,
    subject: &str,
    mode: OutputMode,
) -> Result<(), CommandOutput> {
    validate_archetype_id(archetype_id).map_err(|err| {
        let (code, msg) = match err {
            QuantizedError::OemBrandLeak { token, field } => (
                "cli-kitchen-opt-law-v-l16-oem-leak",
                format!("Law V-L16 refusal: OEM brand token `{token}` forbidden in `{field}`"),
            ),
            other => (
                "cli-kitchen-opt-invalid-archetype",
                format!("invalid archetype_id `{archetype_id}`: {other}"),
            ),
        };
        let diag = Diagnostic::new(
            "kitchen-opt",
            code,
            msg,
            "use a Law V-L16 clean archetype matching ^(NSF|ARCH)-[A-Z0-9-]+$",
        )
        .with_subject(subject);
        refusal(mode, exit::REFUSED, &diag, None)
    })
}

fn run_cook_yield(req_path: &Path, out_dir: &Path, mode: OutputMode) -> CommandOutput {
    let (root, subject) = match parse_request_root(req_path, mode) {
        Ok(v) => v,
        Err(out) => return out,
    };
    match root.str_field("model") {
        Some("porous") => return crate::kitchen_cook_yield::run(req_path, out_dir, mode),
        None | Some(LUMPED_MODEL) => {}
        Some(other) => {
            let diag = Diagnostic::new(
                "kitchen-opt",
                "cli-kitchen-opt-unknown-model",
                format!("unknown cook-yield model `{other}`; expected `porous` or `{LUMPED_MODEL}`"),
                "set `model` to `porous` (the porous food model) or leave it out (the lumped fast screen)",
            )
            .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    }

    let names = [
        "model",
        "protein",
        "archetype_id",
        "thickness_mm",
        "half_thickness_m",
        "product",
        "raw_mass_kg",
        "area_m2",
        "raw_cost_cents_per_kg",
        "sell_price_cents_per_kg",
        "maillard_delta_e_min",
    ];
    if let Err(out) = only_in_request(&root, &names, &subject, mode) {
        return out;
    }

    let protein = root.str_field("protein").unwrap_or("chicken");
    let mut spec = match protein {
        "chicken" | "poultry" => CombiProteinSpec::chicken_breast_roast(),
        "beef" | "braise" => CombiProteinSpec::beef_roast_braise(),
        other => {
            let diag = Diagnostic::new(
                "kitchen-opt",
                "cli-kitchen-opt-unknown-protein",
                format!("unknown protein preset `{other}`; expected `chicken` or `beef`"),
                "set `protein` to `chicken` or `beef`",
            )
            .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    if let Some(arch) = root.str_field("archetype_id") {
        if let Err(out) = validate_archetype_cli(arch, &subject, mode) {
            return out;
        }
        spec.archetype_id = arch.to_string();
    }
    let default_half_thickness_m = spec.half_thickness_m;
    let default_raw_mass_kg = spec.raw_mass_kg;
    let thickness_mm_field = parse_f64_opt(&root, "thickness_mm", f64::NAN);
    let half_thickness_m_field = parse_f64_opt(&root, "half_thickness_m", f64::NAN);
    let product_thickness_mm = match product_thickness(&root) {
        Ok(size) => size,
        Err(e) => {
            let diag =
                Diagnostic::new("kitchen-opt", "cli-kitchen-opt-field", e, KITCHEN_OPT_USAGE)
                    .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let has_explicit_raw_mass = root.get("raw_mass_kg").is_some();

    match (
        parse_i64_opt(&root, "raw_cost_cents_per_kg", spec.raw_cost_cents_per_kg),
        parse_i64_opt(
            &root,
            "sell_price_cents_per_kg",
            spec.sell_price_cents_per_kg,
        ),
        parse_f64_opt(&root, "maillard_delta_e_min", spec.maillard_delta_e_min),
        thickness_mm_field,
        half_thickness_m_field,
        parse_f64_opt(&root, "raw_mass_kg", spec.raw_mass_kg),
        parse_f64_opt(&root, "area_m2", spec.area_m2),
    ) {
        (Ok(rc), Ok(sp), Ok(de), Ok(t_mm), Ok(ht_m), Ok(raw_kg), Ok(area_m2)) => {
            spec.raw_cost_cents_per_kg = rc;
            spec.sell_price_cents_per_kg = sp;
            spec.maillard_delta_e_min = de;
            spec.area_m2 = area_m2;
            if ht_m.is_finite() {
                spec.half_thickness_m = ht_m;
            } else if t_mm.is_finite() {
                spec.half_thickness_m = 0.5 * t_mm * 1e-3;
            } else if let Some(pt_mm) = product_thickness_mm {
                spec.half_thickness_m = 0.5 * pt_mm * 1e-3;
            }
            if has_explicit_raw_mass {
                spec.raw_mass_kg = raw_kg;
            } else if (spec.half_thickness_m - default_half_thickness_m).abs() > 1e-12 {
                // Keep slab face footprint fixed so thermal mass scales linearly with thickness.
                spec.raw_mass_kg =
                    (default_raw_mass_kg * (spec.half_thickness_m / default_half_thickness_m))
                        .max(0.10);
            }
        }
        (Err(e), _, _, _, _, _, _)
        | (_, Err(e), _, _, _, _, _)
        | (_, _, Err(e), _, _, _, _)
        | (_, _, _, Err(e), _, _, _)
        | (_, _, _, _, Err(e), _, _)
        | (_, _, _, _, _, Err(e), _)
        | (_, _, _, _, _, _, Err(e)) => {
            let diag =
                Diagnostic::new("kitchen-opt", "cli-kitchen-opt-field", e, KITCHEN_OPT_USAGE)
                    .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    }

    let report = match optimize_combi_cook_yield(&spec) {
        Ok(r) => r,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-opt",
                "cli-kitchen-opt-combi-failed",
                format!("combi cook-yield optimization refused: {e}"),
                "verify physical protein spec and USDA/Maillard targets",
            )
            .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    if let Err(e) = fs::create_dir_all(out_dir) {
        let diag = Diagnostic::new(
            "kitchen-opt",
            "cli-kitchen-opt-io",
            format!("cannot create `{}`: {e}", out_dir.display()),
            "provide a writable output directory",
        );
        return refusal(mode, exit::INPUT, &diag, None);
    }
    let slug = spec.archetype_id.to_ascii_lowercase();
    let report_path = out_dir.join(format!("{slug}.combi_yield_opt.v1.json"));
    let report_json = report.to_canonical_json();
    if let Err(e) = fs::write(&report_path, report_json.as_bytes()) {
        let diag = Diagnostic::new(
            "kitchen-opt",
            "cli-kitchen-opt-io",
            format!("cannot write `{}`: {e}", report_path.display()),
            "verify filesystem permissions",
        );
        return refusal(mode, exit::INPUT, &diag, None);
    }

    let stdout = match mode {
        OutputMode::Json => {
            let mut out = String::with_capacity(512);
            out.push_str("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            out.push_str(",\"command\":\"kitchen-opt cook-yield\",\"status\":\"ok\",\"model\":");
            push_json_string(&mut out, LUMPED_MODEL);
            out.push_str(",\"archetype_id\":");
            push_json_string(&mut out, &report.archetype_id);
            let _ = write!(
                out,
                ",\"is_commitment\":{},\"haccp_disclaimer\":",
                report.is_commitment()
            );
            push_json_string(&mut out, &report.haccp_disclaimer);
            let _ = write!(
                out,
                ",\"thickness_mm\":{:.2},\"baseline_cook_min\":{:.2},\"optimized_cook_min\":{:.2},\"baseline_yield_ppm\":{},\"optimized_yield_ppm\":{},\"cvar_optimized_yield_ppm\":{},\"yield_gain_ppm\":{},\"cogs_savings_bps\":{},\"gross_margin_lift_bps\":{},\"report_path\":",
                2.0 * spec.half_thickness_m * 1e3,
                report.baseline_cook_min(),
                report.optimized_cook_min(),
                report.baseline_cvar.nominal.cook_yield_ppm,
                report.optimized_cvar.nominal.cook_yield_ppm,
                report.optimized_cvar.cvar_cook_yield_ppm,
                report.yield_gain_ppm,
                report.cogs_savings_bps,
                report.gross_margin_lift_bps,
            );
            push_json_string(&mut out, &report_path.to_string_lossy());
            out.push_str("}\n");
            out
        }
        OutputMode::Text => format!(
            "status=ok\ncommand=kitchen-opt cook-yield\nmodel={LUMPED_MODEL}\narchetype_id={}\nis_commitment=false\nhaccp_disclaimer={}\nthickness_mm={:.2}\nbaseline_cook_min={:.2}\noptimized_cook_min={:.2}\nyield_gain_ppm={}\ncogs_savings_bps={}\ngross_margin_lift_bps={}\nreport_path={}\n",
            escape_text(&report.archetype_id),
            escape_text(&report.haccp_disclaimer),
            2.0 * spec.half_thickness_m * 1e3,
            report.baseline_cook_min(),
            report.optimized_cook_min(),
            report.yield_gain_ppm,
            report.cogs_savings_bps,
            report.gross_margin_lift_bps,
            escape_text(&report_path.to_string_lossy()),
        ),
    };

    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

#[allow(clippy::too_many_lines)]
fn run_walkin_v2(req_path: &Path, out_dir: &Path, mode: OutputMode) -> CommandOutput {
    let (root, subject) = match parse_request_root(req_path, mode) {
        Ok(v) => v,
        Err(out) => return out,
    };

    let names = [
        "archetype_id",
        "total_4in_pan_equivalents",
        "raw_entry_decidegf",
        "kitchen_ambient_decidegf",
        "supply_water_decidegf",
        "rated_evap_capacity_btu_hr",
        "condenser_fouling_frac",
        "rated_ice_lb_per_day",
        "min_required_ice_drop_decidegf",
        "defrost_start_mins",
    ];
    if let Err(out) = only_in_request(&root, &names, &subject, mode) {
        return out;
    }

    let mut cfg = WalkInV2Config::summer_95f_commissary();
    if let Some(arch) = root.str_field("archetype_id") {
        if let Err(out) = validate_archetype_cli(arch, &subject, mode) {
            return out;
        }
        cfg.archetype_id = arch.to_string();
    }

    let parsed = (
        parse_i64_opt(
            &root,
            "total_4in_pan_equivalents",
            cfg.total_4in_pan_equivalents,
        ),
        parse_i64_opt(&root, "raw_entry_decidegf", cfg.raw_entry_decidegf),
        parse_i64_opt(
            &root,
            "kitchen_ambient_decidegf",
            cfg.kitchen_ambient_decidegf,
        ),
        parse_i64_opt(&root, "supply_water_decidegf", cfg.supply_water_decidegf),
        parse_i64_opt(
            &root,
            "rated_evap_capacity_btu_hr",
            cfg.rated_evap_capacity_btu_hr,
        ),
        parse_f64_opt(&root, "condenser_fouling_frac", cfg.condenser_fouling_frac),
        parse_f64_opt(
            &root,
            "rated_ice_lb_per_day",
            cfg.ice_machine.rated_harvest_lb_per_day,
        ),
        parse_i64_opt(
            &root,
            "min_required_ice_drop_decidegf",
            cfg.min_required_ice_drop_decidegf,
        ),
    );
    match parsed {
        (Ok(pans), Ok(entry), Ok(amb), Ok(wat), Ok(cap), Ok(foul), Ok(ice_lb), Ok(min_drop)) => {
            cfg.total_4in_pan_equivalents = pans;
            cfg.raw_entry_decidegf = entry;
            cfg.kitchen_ambient_decidegf = amb;
            cfg.supply_water_decidegf = wat;
            cfg.rated_evap_capacity_btu_hr = cap;
            cfg.condenser_fouling_frac = foul;
            cfg.ice_machine = IceMachineSpec {
                rated_harvest_lb_per_day: ice_lb,
                ..cfg.ice_machine
            };
            cfg.min_required_ice_drop_decidegf = min_drop;
        }
        (Err(e), _, _, _, _, _, _, _)
        | (_, Err(e), _, _, _, _, _, _)
        | (_, _, Err(e), _, _, _, _, _)
        | (_, _, _, Err(e), _, _, _, _)
        | (_, _, _, _, Err(e), _, _, _)
        | (_, _, _, _, _, Err(e), _, _)
        | (_, _, _, _, _, _, Err(e), _)
        | (_, _, _, _, _, _, _, Err(e)) => {
            let diag =
                Diagnostic::new("kitchen-opt", "cli-kitchen-opt-field", e, KITCHEN_OPT_USAGE)
                    .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    }

    if let Some(defrost) = root.get("defrost_start_mins") {
        let Some(defrost_arr) = defrost.as_array() else {
            let diag = Diagnostic::new(
                "kitchen-opt",
                "cli-kitchen-opt-field",
                "defrost_start_mins must be a list of minutes",
                KITCHEN_OPT_USAGE,
            );
            return refusal(mode, exit::REFUSED, &diag, None);
        };
        let mut wins = Vec::with_capacity(defrost_arr.len());
        for item in defrost_arr {
            let Some(raw) = item.number_raw() else {
                let diag = Diagnostic::new(
                    "kitchen-opt",
                    "cli-kitchen-opt-field",
                    "defrost_start_mins entries must be integers",
                    KITCHEN_OPT_USAGE,
                );
                return refusal(mode, exit::REFUSED, &diag, None);
            };
            let Ok(start_min) = raw.parse::<i64>() else {
                let diag = Diagnostic::new(
                    "kitchen-opt",
                    "cli-kitchen-opt-field",
                    format!("invalid defrost start minute `{raw}`"),
                    KITCHEN_OPT_USAGE,
                );
                return refusal(mode, exit::REFUSED, &diag, None);
            };
            wins.push(DefrostWindow {
                start_min,
                duration_min: 20,
                heater_bleed_w: 220,
            });
        }
        cfg.defrost_windows = wins;
    }

    let report = match optimize_walkin_v2_icebath(&cfg) {
        Ok(r) => r,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-opt",
                "cli-kitchen-opt-walkin-failed",
                format!("walk-in v2 optimization refused: {e}"),
                "verify Walk-In v2 configuration bounds",
            )
            .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    if let Err(e) = fs::create_dir_all(out_dir) {
        let diag = Diagnostic::new(
            "kitchen-opt",
            "cli-kitchen-opt-io",
            format!("cannot create `{}`: {e}", out_dir.display()),
            "provide a writable output directory",
        );
        return refusal(mode, exit::INPUT, &diag, None);
    }
    let slug = cfg.archetype_id.to_ascii_lowercase();
    let report_path = out_dir.join(format!("{slug}.walkin_v2_opt.v1.json"));
    if let Err(e) = fs::write(&report_path, report.to_canonical_json().as_bytes()) {
        let diag = Diagnostic::new(
            "kitchen-opt",
            "cli-kitchen-opt-io",
            format!("cannot write `{}`: {e}", report_path.display()),
            "verify filesystem permissions",
        );
        return refusal(mode, exit::INPUT, &diag, None);
    }

    let feasible = report.optimized.is_some();
    let stdout = match mode {
        OutputMode::Json => {
            let mut out = String::with_capacity(512);
            out.push_str("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            out.push_str(
                ",\"command\":\"kitchen-opt walkin-v2\",\"status\":\"ok\",\"archetype_id\":",
            );
            push_json_string(&mut out, &report.archetype_id);
            let _ = write!(
                out,
                ",\"is_commitment\":{},\"haccp_disclaimer\":",
                report.is_commitment()
            );
            push_json_string(&mut out, &report.haccp_disclaimer);
            let _ = write!(
                out,
                ",\"feasible\":{},\"ice_harvest_drop_pct\":{:.2},\"usable_bath_ice_kg\":{:.2}",
                feasible,
                report.ice_budget.harvest_drop_fraction * 100.0,
                report.ice_budget.usable_bath_ice_kg,
            );
            if let Some((plan, eval)) = &report.optimized {
                let _ = write!(
                    out,
                    ",\"pan_depth_tenths_in\":{},\"t1_waves\":{},\"t0_waves\":{},\"opt_cvar_peak_air_decidegf\":{},\"opt_defrost_collisions\":{}",
                    plan.pan_depth_tenths_in,
                    plan.t1_waves,
                    plan.t0_waves,
                    eval.cvar_peak_box_air_decidegf,
                    eval.defrost_collisions,
                );
            }
            if let Some(reason) = &report.infeasibility_reason {
                out.push_str(",\"infeasibility_reason\":");
                push_json_string(&mut out, reason);
            }
            out.push_str(",\"report_path\":");
            push_json_string(&mut out, &report_path.to_string_lossy());
            out.push_str("}\n");
            out
        }
        OutputMode::Text => format!(
            "status=ok\ncommand=kitchen-opt walkin-v2\narchetype_id={}\nis_commitment=false\nhaccp_disclaimer={}\nfeasible={feasible}\nreport_path={}\n",
            escape_text(&report.archetype_id),
            escape_text(&report.haccp_disclaimer),
            escape_text(&report_path.to_string_lossy()),
        ),
    };

    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

#[allow(clippy::too_many_lines)]
fn run_qsr_whatif(req_path: &Path, out_dir: &Path, mode: OutputMode) -> CommandOutput {
    let (root, subject) = match parse_request_root(req_path, mode) {
        Ok(v) => v,
        Err(out) => return out,
    };

    let names = [
        "archetype_id",
        "calibration_window_utc",
        "calibration_expiry_utc",
        "as_of_utc",
        "n_calibration",
        "alpha_ppm",
        "seed",
        "rush_orders_per_hr",
        "frozen_fry_load_pct",
        "ambient_temp_decidegf",
        "uhc_hold_rh_pct",
        "conveyor_cut_box_dwell_s",
    ];
    if let Err(out) = only_in_request(&root, &names, &subject, mode) {
        return out;
    }

    let archetype_id = root
        .str_field("archetype_id")
        .unwrap_or(QSR_WHATIF_ARCHETYPE_ID)
        .to_string();
    if let Err(out) = validate_archetype_cli(&archetype_id, &subject, mode) {
        return out;
    }

    let (window_utc, expiry_utc, age) = match crate::calibration::pack_dates(&root) {
        Ok(dates) => dates,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-opt",
                "cli-kitchen-opt-window",
                e,
                KITCHEN_OPT_USAGE,
            )
            .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    let (n_cal, alpha_ppm, seed) = match (
        parse_u64_opt(&root, "n_calibration", 160),
        parse_u64_opt(&root, "alpha_ppm", 100_000),
        parse_u64_opt(&root, "seed", 73_001),
    ) {
        (Ok(n), Ok(a), Ok(s)) if n > 0 && a > 0 && a < u64::from(ALPHA_SCALE_PPM) => {
            (n as usize, a as u32, s)
        }
        (Ok(_), Ok(_), Ok(_)) => {
            let diag = Diagnostic::new(
                "kitchen-opt",
                "cli-kitchen-opt-field",
                "n_calibration must be > 0 and alpha_ppm must be in (0, 1_000_000)",
                KITCHEN_OPT_USAGE,
            );
            return refusal(mode, exit::REFUSED, &diag, None);
        }
        (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
            let diag =
                Diagnostic::new("kitchen-opt", "cli-kitchen-opt-field", e, KITCHEN_OPT_USAGE);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    // Build and fs-checker-verify the solver-free format-9 EvidencePackage backing the pack.
    let lock_hash = hash_bytes(include_bytes!("../../../constellation.lock")).to_hex();
    let provenance = Provenance::new(
        format!("fs-cli/{}+{DRIVER_ID}", env!("CARGO_PKG_VERSION")),
        lock_hash,
    );
    let statement = format!(
        "{QSR_WHATIF_DEMONSTRATION} Compiled QSR peak-rush & UHC quantized what-if pack `{archetype_id}` ({SURROGATE_PACK_SCHEMA_ID}, n_cal={n_cal}, alpha_ppm={alpha_ppm}, color={SURROGATE_PACK_COLOR}, is_commitment=false). {SURROGATE_PACK_HACCP_DISCLAIMER}."
    );
    let pkg = EvidencePackage::new(provenance).with_claim(Claim::estimated(
        format!(
            "kitchen_opt.qsr_whatif.{}",
            archetype_id.to_ascii_lowercase()
        ),
        statement,
        ESTIMATOR_ID,
        1.0,
    ));
    let pkg_json = match pkg.to_json() {
        Ok(j) => j,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-opt",
                "cli-kitchen-opt-package-encode",
                format!("failed to encode format-9 EvidencePackage: {e}"),
                "inspect package provenance",
            );
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let check_report = fs_checker::check_json(&pkg_json, None, None);
    if !check_report.passed() {
        let diag = Diagnostic::new(
            "kitchen-opt",
            "cli-kitchen-opt-checker-failed",
            format!(
                "fs-checker refused the format-9 EvidencePackage: {:?}",
                check_report.findings()
            ),
            "inspect package provenance",
        );
        return refusal(mode, exit::REFUSED, &diag, None);
    }
    let merkle_root = check_report.merkle_root().0;

    let pack = match compile_qsr_whatif_pack(
        &archetype_id,
        merkle_root,
        &window_utc,
        &expiry_utc,
        n_cal,
        alpha_ppm,
        seed,
    ) {
        Ok(p) => p,
        Err(e) => {
            let diag = Diagnostic::new(
                "kitchen-opt",
                "cli-kitchen-opt-compile-failed",
                format!("QSR what-if pack compilation failed: {e}"),
                "verify calibration count and RULE 1.1 trajectory cap",
            );
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    let sample_query = match (
        parse_i64_opt(&root, "rush_orders_per_hr", 130),
        parse_i64_opt(&root, "frozen_fry_load_pct", 80),
        parse_i64_opt(&root, "ambient_temp_decidegf", 920),
        parse_i64_opt(&root, "uhc_hold_rh_pct", 68),
        parse_i64_opt(&root, "conveyor_cut_box_dwell_s", 75),
    ) {
        (Ok(orders), Ok(frozen), Ok(amb), Ok(rh), Ok(dwell)) => QsrRushQuery {
            rush_orders_per_hr: orders,
            frozen_fry_load_pct: frozen,
            ambient_temp_decidegf: amb,
            uhc_hold_rh_pct: rh,
            conveyor_cut_box_dwell_s: dwell,
        },
        (Err(e), _, _, _, _)
        | (_, Err(e), _, _, _)
        | (_, _, Err(e), _, _)
        | (_, _, _, Err(e), _)
        | (_, _, _, _, Err(e)) => {
            let diag =
                Diagnostic::new("kitchen-opt", "cli-kitchen-opt-field", e, KITCHEN_OPT_USAGE)
                    .with_subject(&subject);
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };
    let tolerances = [25_i64, 25, 30, 12, 18, 18];
    let projection = evaluate_qsr_whatif(&pack, sample_query, &tolerances, Some(&age.as_of_utc()))
        .ok()
        .and_then(Result::ok);

    let (pack_json, pack_bin) = match (pack.to_canonical_json(), pack.to_binary()) {
        (Ok(j), Ok(b)) => (j, b),
        (Err(e), _) | (_, Err(e)) => {
            let diag = Diagnostic::new(
                "kitchen-opt",
                "cli-kitchen-opt-codec",
                format!("pack serialization failed: {e}"),
                "inspect Law V-L16 and header constraints",
            );
            return refusal(mode, exit::REFUSED, &diag, None);
        }
    };

    if let Err(e) = fs::create_dir_all(out_dir) {
        let diag = Diagnostic::new(
            "kitchen-opt",
            "cli-kitchen-opt-io",
            format!("cannot create `{}`: {e}", out_dir.display()),
            "provide a writable output directory",
        );
        return refusal(mode, exit::INPUT, &diag, None);
    }

    // The pack format has no field for the sentence, so the files' names carry it.
    let slug = format!("{}.demonstration", archetype_id.to_ascii_lowercase());
    let json_path = out_dir.join(format!("{slug}.surrogate_pack.v1.json"));
    let bin_path = out_dir.join(format!("{slug}.fssurpk"));
    let pkg_path = out_dir.join(format!("{slug}.evidence.fspkg"));
    let proj_path = out_dir.join(format!("{slug}.whatif_projection.v1.json"));

    for (path, bytes) in [
        (&json_path, pack_json.as_bytes()),
        (&bin_path, pack_bin.as_slice()),
        (&pkg_path, pkg_json.as_bytes()),
    ] {
        if let Err(e) = fs::write(path, bytes) {
            let diag = Diagnostic::new(
                "kitchen-opt",
                "cli-kitchen-opt-io",
                format!("cannot write `{}`: {e}", path.display()),
                "verify filesystem permissions",
            );
            return refusal(mode, exit::INPUT, &diag, None);
        }
    }
    if let Some(proj) = &projection
        && let Err(e) = fs::write(&proj_path, proj.to_canonical_json().as_bytes())
    {
        let diag = Diagnostic::new(
            "kitchen-opt",
            "cli-kitchen-opt-io",
            format!("cannot write `{}`: {e}", proj_path.display()),
            "verify filesystem permissions",
        );
        return refusal(mode, exit::INPUT, &diag, None);
    }

    let digest_hex = pack.digest.to_hex();
    let stdout = match mode {
        OutputMode::Json => {
            let mut out = String::with_capacity(512);
            out.push_str("{\"schema\":");
            push_json_string(&mut out, RESULT_SCHEMA);
            out.push_str(
                ",\"command\":\"kitchen-opt qsr-whatif\",\"status\":\"ok\",\"demonstration\":",
            );
            push_json_string(&mut out, QSR_WHATIF_DEMONSTRATION);
            out.push_str(",\"archetype_id\":");
            push_json_string(&mut out, &pack.header.archetype_id);
            out.push_str(",\"pack_schema\":");
            push_json_string(&mut out, SURROGATE_PACK_SCHEMA_ID);
            out.push_str(",\"color\":");
            push_json_string(&mut out, SURROGATE_PACK_COLOR);
            out.push_str(",\"is_commitment\":false,\"haccp_disclaimer\":");
            push_json_string(&mut out, SURROGATE_PACK_HACCP_DISCLAIMER);
            out.push_str(",\"pack_digest\":");
            push_json_string(&mut out, &digest_hex);
            age.push_json(&mut out);
            let _ = write!(
                out,
                ",\"checker\":\"pass\",\"n_calibration\":{},\"json_path\":",
                pack.band.calibration_count
            );
            push_json_string(&mut out, &json_path.to_string_lossy());
            out.push_str(",\"binary_path\":");
            push_json_string(&mut out, &bin_path.to_string_lossy());
            out.push_str(",\"package_path\":");
            push_json_string(&mut out, &pkg_path.to_string_lossy());
            out.push_str("}\n");
            out
        }
        OutputMode::Text => format!(
            "{QSR_WHATIF_DEMONSTRATION}\nstatus=ok\ncommand=kitchen-opt qsr-whatif\narchetype_id={}\npack_schema={SURROGATE_PACK_SCHEMA_ID}\ncolor={SURROGATE_PACK_COLOR}\nis_commitment=false\nhaccp_disclaimer={SURROGATE_PACK_HACCP_DISCLAIMER}\ncalibration={}\npack_digest={digest_hex}\nchecker=pass\njson_path={}\nbinary_path={}\n",
            escape_text(&pack.header.archetype_id),
            escape_text(&age.sentence()),
            escape_text(&json_path.to_string_lossy()),
            escape_text(&bin_path.to_string_lossy()),
        ),
    };

    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}
