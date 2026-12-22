//! `frankensim [--json] kitchen-uq <spec.json> <out_dir>`: how much a fryer's or a holding
//! cabinet's preheat and recovery times vary within the tolerances its owner states.
//!
//! The spec ([`KITCHEN_UQ_SPEC_SCHEMA`]) takes the appliance as `kitchen-run` and
//! `kitchen-checkup` do (`model`), so a block written for either works here:
//! - both kinds: `appliance_id`, `elevation_m`, `room_k`, `step_s`, `seed` and `model`;
//! - a fryer: `standard_load` (`food`, `mass_kg`, `t0_k`, `duration_s`), whose recovery is timed;
//! - a cabinet: `door_opening` (`at_s`, `open_s`), `horizon_s`, and the supply its element is
//!   rated for and runs on (`element_rated_v`, `supply_v`);
//! - `tolerance_sd`: one standard deviation of each input that varies, `0` for one that does not.
//!   A fryer states `thermostat_k`, `supply_v`, `load_mass_kg` and `load_t0_k`; a cabinet states
//!   `thermostat_k`, `supply_v` and `door_open_s`. All of them are required and no other is
//!   accepted: a tolerance left out or misspelt would make the band narrower than it is;
//! - optional `limits` (`preheat_s`, `recovery_s`): each result then says what share of the
//!   samples meets its limit;
//! - optional `model_allowance` (`source`, `half_width_s`): a bound on the model's own error, from
//!   a source other than the held-out grade. Without one the model's error is reported as unknown
//!   and no pass or fail is given.
//!
//! The report ([`KITCHEN_UQ_REPORT_SCHEMA`], in [`KITCHEN_UQ_FILE`]) gives each time at the stated
//! inputs and its 5th, 50th and 95th percentiles over [`KITCHEN_QMC_CONFIG`]'s 64 samples
//! ([`crate::kitchen_uq`]). The band covers the stated tolerances only.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use fs_airflow::opening::MoistAirState;
use fs_blake3::hash_bytes;
use fs_evidence::uncertainty::BudgetTotal;
use fs_scenario::kitchen::{
    JsonValue, barometric_pressure_pa, parse_canonical_json, write_canonical_json,
};

use crate::kitchen_appliance::{CabinetDay, DayAppliance, FoodLoad};
use crate::kitchen_food::FoodCard;
use crate::kitchen_ops::{parse_appliance, parse_food, refuse_fry_h, req, str_in, whole_in};
use crate::kitchen_run::{
    KITCHEN_RUN_AUTHORITY, field, num, num_in, obj_of, object, opt_num_in, read_bounded_utf8,
    strings, text,
};
use crate::kitchen_uq::{
    BandStatus, CabinetUncertaintyInput, ComplianceDecision, FryerUncertaintyInput,
    KITCHEN_QMC_CONFIG, KitchenUqOutput, ModelFormSource, UNGRADED_BASIS, cabinet_door_recovery_uq,
    fryer_preheat_and_recovery_uq,
};
use crate::{
    CommandOutput, Diagnostic, OutputMode, RESULT_SCHEMA, escape_text, exit, push_json_string,
    refusal,
};

/// Schema of the spec this command reads.
pub const KITCHEN_UQ_SPEC_SCHEMA: &str = "frankensim-kitchen-uq-spec-v1";
/// Schema of the report this command writes.
pub const KITCHEN_UQ_REPORT_SCHEMA: &str = "frankensim-kitchen-uq-report-v1";
/// The report's file name in the output directory.
pub const KITCHEN_UQ_FILE: &str = "kitchen_uq.json";

const KITCHEN_UQ_NO_CLAIM: &str = "the band covers the stated tolerances only, not the model's own error; every time is an ungraded design estimate";

/// Refuse a field this command does not read.
fn only(m: &BTreeMap<String, JsonValue>, allowed: &[&str], path: &str) -> Result<(), String> {
    match m.keys().find(|k| !allowed.contains(&k.as_str())) {
        Some(k) => Err(format!(
            "{path}.{k} is not read here (allowed: {})",
            allowed.join(", ")
        )),
        None => Ok(()),
    }
}

/// The spec's `limits`, as `(preheat_s, recovery_s)`.
fn parse_limits(spec: &BTreeMap<String, JsonValue>) -> Result<(Option<f64>, Option<f64>), String> {
    let Some(v) = field(spec, "limits") else {
        return Ok((None, None));
    };
    let p = "spec.limits";
    let m = obj_of(v, p)?;
    only(m, &["preheat_s", "recovery_s"], p)?;
    Ok((
        opt_num_in(m, "preheat_s", p, 1.0, 86_400.0)?,
        opt_num_in(m, "recovery_s", p, 0.1, 86_400.0)?,
    ))
}

/// The model-error term: the spec's `model_allowance`, or unknown, naming `mechanism`.
fn parse_model_form(
    spec: &BTreeMap<String, JsonValue>,
    mechanism: &str,
) -> Result<ModelFormSource, String> {
    let Some(v) = field(spec, "model_allowance") else {
        return Ok(ModelFormSource::NoCardEmpiricalConstant {
            mechanism: mechanism.to_owned(),
        });
    };
    let p = "spec.model_allowance";
    let m = obj_of(v, p)?;
    only(m, &["source", "half_width_s"], p)?;
    let source = str_in(m, "source", p)?.trim().to_owned();
    if source.is_empty() {
        return Err(format!("{p}.source must say where the bound comes from"));
    }
    Ok(ModelFormSource::IndependentlySourcedAllowance {
        source,
        half_width: num_in(m, "half_width_s", p, 0.0, 86_400.0)?,
    })
}

/// A stated input: its name, mean, standard deviation and unit.
type Stated = (&'static str, f64, f64, &'static str);

/// Run the bands a spec asks for; food cards are found by walking up from `card_dir`.
///
/// # Errors
/// A refusal naming the field at fault, or a sample the appliance model refuses.
pub fn kitchen_uq_report(spec_text: &str, card_dir: &Path) -> Result<JsonValue, String> {
    let spec = parse_canonical_json(spec_text).map_err(|e| format!("spec JSON: {e}"))?;
    let m = obj_of(&spec, "spec")?;
    if str_in(m, "schema", "spec")? != KITCHEN_UQ_SPEC_SCHEMA {
        return Err(format!("spec.schema must be {KITCHEN_UQ_SPEC_SCHEMA}"));
    }
    let appliance_id = str_in(m, "appliance_id", "spec")?;
    let elevation_m = num_in(m, "elevation_m", "spec", -500.0, 6_000.0)?;
    let p_pa = barometric_pressure_pa(elevation_m).map_err(|e| format!("spec.elevation_m: {e}"))?;
    let room_k = num_in(m, "room_k", "spec", 250.0, 330.0)?;
    let step_s = num_in(m, "step_s", "spec", 0.1, 60.0)?;
    let seed = whole_in(m, "seed", "spec", 0.0, 9_007_199_254_740_991.0)? as u64;
    let (preheat_limit_s, recovery_limit_s) = parse_limits(m)?;
    let tp = "spec.tolerance_sd";
    let tol = obj_of(req(m, "tolerance_sd", "spec")?, tp)?;
    let thermostat_offset_sd_k = num_in(tol, "thermostat_k", tp, 0.0, 30.0)?;
    let supply_v_sd = num_in(tol, "supply_v", tp, 0.0, 100.0)?;
    let common = [
        "schema",
        "appliance_id",
        "elevation_m",
        "room_k",
        "step_s",
        "seed",
        "model",
        "tolerance_sd",
        "limits",
        "model_allowance",
    ];

    let (kind, stated, results): (&str, Vec<Stated>, [KitchenUqOutput; 2]) = match parse_appliance(
        "spec.model",
        req(m, "model", "spec")?,
    )? {
        DayAppliance::Fryer(fryer) => {
            only(m, &[&common[..], &["standard_load"]].concat(), "spec")?;
            let tolerances = ["thermostat_k", "supply_v", "load_mass_kg", "load_t0_k"];
            only(tol, &tolerances, tp)?;
            let p = "spec.standard_load";
            let l = obj_of(req(m, "standard_load", "spec")?, p)?;
            refuse_fry_h(l, p)?;
            only(l, &["food", "mass_kg", "t0_k", "duration_s"], p)?;
            let mut cards: crate::json_read::SmallMap<String, FoodCard> =
                crate::json_read::SmallMap::new();
            let load = FoodLoad {
                at_s: 0.0,
                duration_s: num_in(l, "duration_s", p, 1.0, 3_600.0)?,
                basket: 0,
                food: parse_food(
                    req(l, "food", p)?,
                    &format!("{p}.food"),
                    &mut cards,
                    card_dir,
                )?,
                mass_kg: num_in(l, "mass_kg", p, 1.0e-3, 50.0)?,
                t0_k: num_in(l, "t0_k", p, 200.0, 370.0)?,
            };
            let load_mass_sd_kg = num_in(tol, "load_mass_kg", tp, 0.0, 10.0)?;
            let load_start_temp_sd_k = num_in(tol, "load_t0_k", tp, 0.0, 50.0)?;
            let stated = vec![
                ("thermostat_offset_k", 0.0, thermostat_offset_sd_k, "K"),
                ("supply_v", fryer.supply_v, supply_v_sd, "V"),
                ("load_mass_kg", load.mass_kg, load_mass_sd_kg, "kg"),
                ("load_t0_k", load.t0_k, load_start_temp_sd_k, "K"),
            ];
            let out = fryer_preheat_and_recovery_uq(&FryerUncertaintyInput {
                spec: fryer,
                room_k,
                p_pa,
                step_s,
                load,
                thermostat_offset_sd_k,
                supply_v_sd,
                load_mass_sd_kg,
                load_start_temp_sd_k,
                seed,
                model_form: parse_model_form(
                    m,
                    "the fryer's oil-side coefficient, computed from the food's own steam,",
                )?,
                preheat_limit_s,
                recovery_limit_s,
            })?;
            ("fryer", stated, [out.preheat_s, out.recovery_s])
        }
        DayAppliance::Cabinet {
            spec: cabinet,
            setpoint_k,
            rh_set,
            room_rh,
        } => {
            let own = ["door_opening", "horizon_s", "element_rated_v", "supply_v"];
            only(m, &[&common[..], &own].concat(), "spec")?;
            only(tol, &["thermostat_k", "supply_v", "door_open_s"], tp)?;
            let horizon_s = num_in(m, "horizon_s", "spec", 60.0, 86_400.0)?;
            let p = "spec.door_opening";
            let d = obj_of(req(m, "door_opening", "spec")?, p)?;
            only(d, &["at_s", "open_s"], p)?;
            let at_s = num_in(d, "at_s", p, 0.0, horizon_s)?;
            let open_s = num_in(d, "open_s", p, 1.0, 3_600.0)?;
            let supply_v = num_in(m, "supply_v", "spec", 51.0, 1_000.0)?;
            let door_open_sd_s = num_in(tol, "door_open_s", tp, 0.0, 600.0)?;
            let stated = vec![
                ("thermostat_offset_k", 0.0, thermostat_offset_sd_k, "K"),
                ("supply_v", supply_v, supply_v_sd, "V"),
                ("door_open_s", open_s, door_open_sd_s, "s"),
            ];
            let out = cabinet_door_recovery_uq(&CabinetUncertaintyInput {
                spec: cabinet,
                element_rated_v: num_in(m, "element_rated_v", "spec", 51.0, 1_000.0)?,
                supply_v,
                day: CabinetDay {
                    room: MoistAirState::new(room_k, room_rh),
                    p_pa,
                    horizon_s,
                    step_s,
                    setpoint_k,
                    openings: vec![(at_s, open_s)],
                    rh_set,
                },
                thermostat_offset_sd_k,
                supply_v_sd,
                door_open_sd_s,
                seed,
                model_form: parse_model_form(
                    m,
                    "the cabinet's door edge and fittings, fitted to one published idle and preheat,",
                )?,
                preheat_limit_s,
                recovery_limit_s,
            })?;
            ("cabinet", stated, [out.preheat_s, out.door_recovery_s])
        }
        _ => {
            return Err(
                "spec.model.kind must be fryer or cabinet: no other appliance has bands yet"
                    .to_owned(),
            );
        }
    };

    let limits = [preheat_limit_s, recovery_limit_s];
    Ok(object(vec![
        ("schema", text(KITCHEN_UQ_REPORT_SCHEMA)),
        ("authority", text(KITCHEN_RUN_AUTHORITY)),
        ("basis", text(UNGRADED_BASIS)),
        ("no_claim", text(KITCHEN_UQ_NO_CLAIM)),
        ("appliance_id", text(appliance_id)),
        ("appliance", text(kind)),
        (
            "spec_blake3",
            text(&hash_bytes(spec_text.as_bytes()).to_string()),
        ),
        ("seed", num(seed as f64)),
        (
            "samples",
            num((KITCHEN_QMC_CONFIG.replicates * KITCHEN_QMC_CONFIG.samples_per_replicate) as f64),
        ),
        (
            "inputs",
            JsonValue::Array(
                stated
                    .into_iter()
                    .map(|(name, mean, sd, unit)| {
                        object(vec![
                            ("name", text(name)),
                            ("mean", num(mean)),
                            ("sd", num(sd)),
                            ("unit", text(unit)),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "results",
            JsonValue::Array(
                results
                    .iter()
                    .zip(limits)
                    .map(|(out, limit)| result_json(out, limit))
                    .collect(),
            ),
        ),
    ]))
}

/// One time's band, its error budget and, with a limit, how it stands against it.
fn result_json(out: &KitchenUqOutput, limit: Option<f64>) -> JsonValue {
    let mut fields = vec![
        ("qoi", text(&out.qoi)),
        ("unit", text(&out.unit)),
        ("at_stated_inputs", num(out.point_value)),
    ];
    if let BandStatus::WithheldOffDomain { reason } = &out.status {
        fields.push(("band_withheld", text(reason)));
    }
    if let Some(b) = out.band {
        for (name, v) in [
            ("p05", b.p05),
            ("p50", b.p50),
            ("p95", b.p95),
            ("min", b.min),
            ("max", b.max),
        ] {
            fields.push((name, num(v)));
        }
    }
    fields.push((
        "error_budget",
        object(match &out.budget_total {
            BudgetTotal::Bounded {
                conservative_half_width,
            } => vec![("half_width", num(*conservative_half_width))],
            BudgetTotal::Unknown {
                known_conservative_half_width,
                unknown_terms,
            } => vec![
                ("known_half_width", num(*known_conservative_half_width)),
                (
                    "unknown_terms",
                    strings(unknown_terms.iter().map(|k| k.name())),
                ),
            ],
            BudgetTotal::Unbounded { reason } => vec![("unbounded", text(reason))],
        }),
    ));
    if let Some(limit) = limit {
        fields.push(("limit", num(limit)));
        if !out.observations.is_empty() {
            let within = out.observations.iter().filter(|t| **t <= limit).count();
            fields.push((
                "share_within_limit",
                num(within as f64 / out.observations.len() as f64),
            ));
        }
    }
    if let Some(decision) = out.decision {
        fields.push((
            "decision",
            text(match decision {
                ComplianceDecision::Pass => "pass",
                ComplianceDecision::Fail => "fail",
                ComplianceDecision::Undecided => "undecided",
                ComplianceDecision::Withheld => "withheld",
            }),
        ));
    }
    object(fields)
}

/// One `key=value` line per result for the text output.
fn text_lines(report: &JsonValue) -> String {
    let mut lines = String::new();
    let JsonValue::Object(top) = report else {
        return lines;
    };
    let Some(JsonValue::Array(results)) = top.get("results") else {
        return lines;
    };
    for result in results {
        let JsonValue::Object(r) = result else {
            continue;
        };
        if let Some(JsonValue::String(qoi)) = r.get("qoi") {
            let _ = write!(lines, "{}:", escape_text(qoi));
        }
        for key in [
            "at_stated_inputs",
            "p05",
            "p50",
            "p95",
            "limit",
            "share_within_limit",
        ] {
            if let Some(JsonValue::Number(v)) = r.get(key) {
                let _ = write!(lines, " {key}={v:.3}");
            }
        }
        if let Some(JsonValue::String(d)) = r.get("decision") {
            let _ = write!(lines, " decision={d}");
        }
        lines.push('\n');
    }
    lines
}

/// Run the CLI `frankensim kitchen-uq ...` subcommand.
#[must_use]
pub fn run(args: &[OsString], json: bool) -> CommandOutput {
    const USAGE: &str = "frankensim [--json] kitchen-uq <spec.json> <out_dir>";
    let mode = if json {
        OutputMode::Json
    } else {
        OutputMode::Text
    };
    if args
        .iter()
        .any(|a| a == "--help" || a == "-h" || a == "help")
    {
        return CommandOutput {
            exit_code: exit::SUCCESS,
            stdout: format!(
                "Usage:\n  {USAGE}\n\nRuns a fryer or a holding cabinet 64 times within its stated tolerances (thermostat, supply voltage, load or door opening) and writes the 5th to 95th percentile of its preheat and recovery times to {KITCHEN_UQ_FILE}.\n"
            ),
            stderr: String::new(),
        };
    }
    let refuse = |code, id, what: String, fix| {
        refusal(
            mode,
            code,
            &Diagnostic::new("kitchen-uq", id, what, fix),
            None,
        )
    };
    let [spec_path, out_dir] = args else {
        let what = "arguments do not match `kitchen-uq <spec.json> <out_dir>`";
        return refuse(exit::USAGE, "cli-kitchen-uq-usage", what.into(), USAGE);
    };
    let (spec_path, out_dir) = (Path::new(spec_path), Path::new(out_dir));
    let spec = match read_bounded_utf8(spec_path) {
        Ok(spec) => spec,
        Err(e) => {
            let fix = "pass a readable UTF-8 spec file";
            return refuse(exit::INPUT, "cli-kitchen-uq-input", e, fix);
        }
    };
    let card_dir = spec_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let report = match kitchen_uq_report(&spec, card_dir) {
        Ok(report) => report,
        Err(e) => {
            return refuse(
                exit::REFUSED,
                "kitchen-uq-refused",
                e,
                "fix the named field",
            );
        }
    };
    let payload = match write_canonical_json(&report) {
        Ok(payload) => payload,
        Err(e) => {
            return refuse(
                exit::REFUSED,
                "kitchen-uq-encode",
                e.to_string(),
                "report a bug",
            );
        }
    };
    let file = out_dir.join(KITCHEN_UQ_FILE);
    let part = out_dir.join(format!("{KITCHEN_UQ_FILE}.part"));
    if let Err(e) = fs::create_dir_all(out_dir)
        .and_then(|()| fs::write(&part, payload.as_bytes()))
        .and_then(|()| fs::rename(&part, &file))
    {
        let what = format!("cannot write into `{}`: {e}", out_dir.display());
        let fix = "check output directory permissions";
        return refuse(exit::INPUT, "cli-kitchen-uq-io", what, fix);
    }
    let digest = hash_bytes(payload.as_bytes()).to_string();
    let stdout = match mode {
        OutputMode::Json => {
            let mut s = String::with_capacity(payload.len() + 256);
            s.push_str("{\"schema\":");
            push_json_string(&mut s, RESULT_SCHEMA);
            s.push_str(",\"command\":\"kitchen-uq\",\"status\":\"ok\",\"authority\":");
            push_json_string(&mut s, KITCHEN_RUN_AUTHORITY);
            s.push_str(",\"artifact_path\":");
            push_json_string(&mut s, &file.to_string_lossy());
            s.push_str(",\"report_blake3\":");
            push_json_string(&mut s, &digest);
            s.push_str(",\"report\":");
            s.push_str(&payload);
            s.push_str("}\n");
            s
        }
        OutputMode::Text => format!(
            "status=ok\ncommand=kitchen-uq\nauthority={KITCHEN_RUN_AUTHORITY}\nartifact={}\nreport_blake3={digest}\n{}",
            escape_text(&file.to_string_lossy()),
            text_lines(&report)
        ),
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}
