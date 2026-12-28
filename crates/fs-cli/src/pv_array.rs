//! `frankensim pv-array <request.json>`: the DC voltages and currents of
//! photovoltaic strings and parallel groups (fs-phs `pv`, FE B-W2-PV.1).
//!
//! The request carries the module's datasheet with its source, its licence
//! and the box its data hold in, the groups, and the conditions to compute.
//! Every field is required except the ones that say "not stated"; an unknown
//! field is refused. A condition outside the card's box gives no number.
//!
//! The verb reports values. Which of them an inverter or a rule allows is
//! the caller's to decide.

use std::ffi::OsString;
use std::fmt::Write as _;

use fs_phs::pv::{
    PvColdVoltage, PvCondition, PvDatasheet, PvError, PvModule, PvPoint, PvQuantity, PvValidity,
};

use crate::cli_output::{
    CommandOutput, Diagnostic, OutputMode, exit, format_diagnostic, push_json_string,
};
use crate::json_read::JsonValue as Json;
use crate::rs205;

pub(crate) const USAGE: &str = "frankensim [--json] pv-array <request.json>";

const HELP: &str = "Request fields: schema (\"frankensim.pv-array.request.v1\"), card, groups, conditions, cold?.\n\
card {id, source, license, cells_in_series, reference {cell_temperature_k, irradiance_w_m2},\n\
  isc_a, voc_v, imp_a, vmp_v, alpha_isc_a_per_k, beta_voc_v_per_k,\n\
  beta_voc_half_width_v_per_k (a number, or null when the card states no spread),\n\
  band_gap_ev, band_gap_relative_per_k,\n\
  validity {cell_temperature_k [low, high], irradiance_w_m2 [low, high]}}: one module as its\n\
  datasheet states it. The single-diode circuit is fitted to these values; a card no physical\n\
  circuit gives is refused (pv.card_not_representable).\n\
groups [{id, modules_per_string, strings}]: like strings in parallel.\n\
conditions [{id, cell_temperature_k, irradiance_w_m2}]: each is computed as stated. Irradiance\n\
  enhancement is an irradiance above the reference, inside the card's box.\n\
cold {cell_temperature_k, irradiance_w_m2}: the open-circuit voltage there, beside the card's\n\
  straight temperature line and the band of its coefficient.\n\
Each quantity is {value, per_kelvin, per_w_m2}: its exact responses to cell temperature and\n\
irradiance. Modules are identical and uniformly lit: no mismatch, shading, bypass or blocking\n\
diode, soiling, ageing or spectral shift. A condition outside the card's box is refused\n\
(card_out_of_validity) with no number.\n\
Exit codes: 0 ok, 2 usage, 3 input, 4 refused.\n";

const REQUEST_SCHEMA: &str = "frankensim.pv-array.request.v1";
const NO_CLAIM: &str = "Identical, uniformly lit modules at one cell temperature: no mismatch, shading, bypass or blocking diode, soiling, ageing or spectral shift. The card's data are as stated. Which voltage or current is allowed is not judged here.";
const MAX_ITEMS: usize = 4096;

pub(crate) struct Failure {
    pub(crate) exit_code: u8,
    pub(crate) code: &'static str,
    pub(crate) message: String,
    /// The refusal's own fields, for the result record.
    detail: String,
}

fn input(message: impl Into<String>) -> Failure {
    Failure {
        exit_code: exit::INPUT,
        code: "pv.input",
        message: message.into(),
        detail: String::new(),
    }
}

/// An object whose members are all named in `allowed`.
fn object<'a>(value: Option<&'a Json>, at: &str, allowed: &[&str]) -> Result<&'a Json, Failure> {
    let value = value.ok_or_else(|| input(format!("{at} is required")))?;
    let members = value
        .as_object()
        .ok_or_else(|| input(format!("{at} must be an object")))?;
    match members
        .iter()
        .find(|(key, _)| !allowed.contains(&key.as_str()))
    {
        Some((key, _)) => Err(input(format!("{at} has an unknown field {key:?}"))),
        None => Ok(value),
    }
}

fn number(value: &Json, at: &str, key: &str) -> Result<f64, Failure> {
    value
        .f64_field(key)
        .filter(|x| x.is_finite())
        .ok_or_else(|| input(format!("{at}.{key} must be a finite number")))
}

fn text<'a>(value: &'a Json, at: &str, key: &str) -> Result<&'a str, Failure> {
    value
        .str_field(key)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| input(format!("{at}.{key} must be a non-empty string")))
}

fn count(value: &Json, at: &str, key: &str) -> Result<u32, Failure> {
    value
        .get(key)
        .and_then(Json::number_raw)
        .and_then(|raw| raw.parse::<u32>().ok())
        .filter(|n| (1..=1_000_000).contains(n))
        .ok_or_else(|| input(format!("{at}.{key} must be an integer from 1 to 1000000")))
}

fn range(value: &Json, at: &str, key: &str) -> Result<[f64; 2], Failure> {
    let bounds = value.get(key).and_then(Json::as_array).unwrap_or_default();
    match bounds {
        [lo, hi] => lo.as_f64().zip(hi.as_f64()).map(|(lo, hi)| [lo, hi]),
        _ => None,
    }
    .ok_or_else(|| input(format!("{at}.{key} must be [low, high]")))
}

fn condition(value: &Json, at: &str) -> Result<PvCondition, Failure> {
    Ok(PvCondition {
        cell_temperature_k: number(value, at, "cell_temperature_k")?,
        irradiance_w_m2: number(value, at, "irradiance_w_m2")?,
    })
}

/// A list of objects with distinct `id`s.
fn list<'a>(
    root: &'a Json,
    key: &str,
    allowed: &[&str],
) -> Result<Vec<(&'a str, &'a Json)>, Failure> {
    let items = root
        .get(key)
        .and_then(Json::as_array)
        .filter(|items| (1..=MAX_ITEMS).contains(&items.len()))
        .ok_or_else(|| input(format!("{key} must be a list of 1 to {MAX_ITEMS} entries")))?;
    let mut out: Vec<(&str, &Json)> = Vec::with_capacity(items.len());
    for (k, item) in items.iter().enumerate() {
        let at = format!("{key}[{k}]");
        let item = object(Some(item), &at, allowed)?;
        let id = text(item, &at, "id")?;
        if out.iter().any(|(other, _)| *other == id) {
            return Err(input(format!("{key} names {id:?} twice")));
        }
        out.push((id, item));
    }
    Ok(out)
}

struct Request<'a> {
    card: [&'a str; 3],
    sheet: PvDatasheet,
    groups: Vec<(&'a str, u32, u32)>,
    conditions: Vec<(&'a str, PvCondition)>,
    cold: Option<PvCondition>,
}

/// The card of `root`: its id, source and licence, and its data.
fn read_card(root: &Json) -> Result<([&str; 3], PvDatasheet), Failure> {
    const PLACE: [&str; 2] = ["cell_temperature_k", "irradiance_w_m2"];
    let card = object(
        root.get("card"),
        "card",
        &[
            "id",
            "source",
            "license",
            "cells_in_series",
            "reference",
            "isc_a",
            "voc_v",
            "imp_a",
            "vmp_v",
            "alpha_isc_a_per_k",
            "beta_voc_v_per_k",
            "beta_voc_half_width_v_per_k",
            "band_gap_ev",
            "band_gap_relative_per_k",
            "validity",
        ],
    )?;
    let validity = object(card.get("validity"), "card.validity", &PLACE)?;
    let sheet = PvDatasheet {
        cells_in_series: count(card, "card", "cells_in_series")?,
        reference: condition(
            object(card.get("reference"), "card.reference", &PLACE)?,
            "card.reference",
        )?,
        isc_a: number(card, "card", "isc_a")?,
        voc_v: number(card, "card", "voc_v")?,
        imp_a: number(card, "card", "imp_a")?,
        vmp_v: number(card, "card", "vmp_v")?,
        alpha_isc_a_per_k: number(card, "card", "alpha_isc_a_per_k")?,
        beta_voc_v_per_k: number(card, "card", "beta_voc_v_per_k")?,
        beta_voc_half_width_v_per_k: match card.get("beta_voc_half_width_v_per_k") {
            Some(Json::Null) => None,
            _ => Some(number(card, "card", "beta_voc_half_width_v_per_k")?),
        },
        band_gap_ev: number(card, "card", "band_gap_ev")?,
        band_gap_relative_per_k: number(card, "card", "band_gap_relative_per_k")?,
        validity: PvValidity {
            cell_temperature_k: range(validity, "card.validity", PLACE[0])?,
            irradiance_w_m2: range(validity, "card.validity", PLACE[1])?,
        },
    };
    Ok((
        [
            text(card, "card", "id")?,
            text(card, "card", "source")?,
            text(card, "card", "license")?,
        ],
        sheet,
    ))
}

fn read(root: &Json) -> Result<Request<'_>, Failure> {
    const PLACE: [&str; 2] = ["cell_temperature_k", "irradiance_w_m2"];
    object(
        Some(root),
        "the request",
        &["schema", "card", "groups", "conditions", "cold"],
    )?;
    if root.str_field("schema") != Some(REQUEST_SCHEMA) {
        return Err(input(format!("schema must be {REQUEST_SCHEMA:?}")));
    }
    let (card, sheet) = read_card(root)?;
    let groups = list(root, "groups", &["id", "modules_per_string", "strings"])?
        .into_iter()
        .map(|(id, group)| {
            let at = format!("group {id:?}");
            Ok((
                id,
                count(group, &at, "modules_per_string")?,
                count(group, &at, "strings")?,
            ))
        })
        .collect::<Result<_, Failure>>()?;
    let conditions = list(root, "conditions", &["id", PLACE[0], PLACE[1]])?
        .into_iter()
        .map(|(id, at)| Ok((id, condition(at, &format!("condition {id:?}"))?)))
        .collect::<Result<_, Failure>>()?;
    let cold = match root.get("cold") {
        None => None,
        cold => Some(condition(object(cold, "cold", &PLACE)?, "cold")?),
    };
    Ok(Request {
        card,
        sheet,
        groups,
        conditions,
        cold,
    })
}

fn quoted(value: &str) -> String {
    let mut out = String::new();
    push_json_string(&mut out, value);
    out
}

fn refuse(card: &str, at: Option<&str>, error: &PvError) -> Failure {
    let place = at.map_or_else(String::new, |at| format!(",\"condition\":{}", quoted(at)));
    let named = |extra: String| format!(",\"card\":{}{place}{extra}", quoted(card));
    let (code, detail) = match error {
        PvError::InvalidCard { property, .. } => (
            "pv.card_invalid",
            named(format!(",\"property\":{}", quoted(property))),
        ),
        PvError::NotRepresentable {
            nearest_beta_voc_v_per_k,
            ..
        } => (
            "pv.card_not_representable",
            named(format!(
                ",\"nearest_beta_voc_v_per_k\":{}",
                nearest_beta_voc_v_per_k.map_or_else(|| "null".into(), |b| format!("{b:?}"))
            )),
        ),
        PvError::OutOfValidity {
            property,
            value,
            validity: [lo, hi],
        } => (
            "card_out_of_validity",
            named(format!(
                ",\"property\":{},\"value\":{value:?},\"validity\":[{lo:?},{hi:?}],\"outcome\":\"unresolved(unsupported_model)\"",
                quoted(property)
            )),
        ),
    };
    Failure {
        exit_code: exit::REFUSED,
        code,
        message: format!(
            "card {card}{}: {error}",
            at.map_or_else(String::new, |at| format!(", {at}"))
        ),
        detail,
    }
}

fn quantity(q: PvQuantity) -> String {
    format!(
        "{{\"value\":{:?},\"per_kelvin\":{:?},\"per_w_m2\":{:?}}}",
        q.value, q.per_kelvin, q.per_w_m2
    )
}

fn point(p: &PvPoint) -> String {
    format!(
        "{{\"voc_v\":{},\"isc_a\":{},\"vmp_v\":{},\"imp_a\":{},\"pmp_w\":{}}}",
        quantity(p.voc_v),
        quantity(p.isc_a),
        quantity(p.vmp_v),
        quantity(p.imp_a),
        quantity(p.pmp_w)
    )
}

fn place(at: &PvCondition) -> String {
    format!(
        "\"cell_temperature_k\":{:?},\"irradiance_w_m2\":{:?}",
        at.cell_temperature_k, at.irradiance_w_m2
    )
}

struct Solved<'a> {
    request: Request<'a>,
    module: PvModule,
    points: Vec<PvPoint>,
    cold: Option<PvColdVoltage>,
}

fn solve(request: Request<'_>) -> Result<Solved<'_>, Failure> {
    let card = request.card[0];
    let module = PvModule::fit(&request.sheet).map_err(|e| refuse(card, None, &e))?;
    let points = request
        .conditions
        .iter()
        .map(|&(id, at)| module.point(&at).map_err(|e| refuse(card, Some(id), &e)))
        .collect::<Result<_, _>>()?;
    let cold = request
        .cold
        .map(|at| module.cold_voltage(&at))
        .transpose()
        .map_err(|e| refuse(card, Some("cold"), &e))?;
    Ok(Solved {
        request,
        module,
        points,
        cold,
    })
}

/// The largest DC power, in watts, of the array `{card, modules_per_string,
/// strings, cell_temperature_k, irradiance_w_m2}` at `at`, and its card's id,
/// source and licence.
pub(crate) fn group_power(value: Option<&Json>, at: &str) -> Result<(f64, [String; 3]), Failure> {
    let array = object(
        value,
        at,
        &[
            "card",
            "modules_per_string",
            "strings",
            "cell_temperature_k",
            "irradiance_w_m2",
        ],
    )?;
    let ([id, source, license], sheet) = read_card(array)?;
    let modules = count(array, at, "modules_per_string")?;
    let strings = count(array, at, "strings")?;
    let place = condition(array, at)?;
    let power = PvModule::fit(&sheet)
        .and_then(|module| module.point(&place))
        .map_err(|e| refuse(id, Some(at), &e))?
        .array(modules, strings)
        .pmp_w
        .value;
    Ok((power, [id, source, license].map(str::to_string)))
}

/// The cold open-circuit voltage of a string of `modules`.
fn cold_string(cold: &PvColdVoltage, modules: u32) -> String {
    let m = f64::from(modules);
    let q = cold.circuit;
    let band = cold.half_width_v.map_or_else(
        || "\"uncertainty_state\":\"unknown\"".to_string(),
        |w| {
            format!(
                "\"uncertainty_state\":\"card_coefficient_band\",\"half_width_v\":{:?}",
                m * w
            )
        },
    );
    format!(
        "{{\"voc_v\":{},\"linear_voc_v\":{:?},{band}}}",
        quantity(PvQuantity {
            value: m * q.value,
            per_kelvin: m * q.per_kelvin,
            per_w_m2: m * q.per_w_m2,
        }),
        m * cold.linear_v
    )
}

fn receipt(solved: &Solved<'_>, hash: &str) -> String {
    let Solved {
        request,
        module,
        points,
        cold,
    } = solved;
    let [id, source, license] = request.card.map(quoted);
    let p = module.parameters();
    let mut out = format!(
        "{{\"schema\":\"frankensim.pv-array.v1\",\"command\":\"pv-array\",\"status\":\"ok\",\"request_blake3\":\"{hash}\",\"card\":{{\"id\":{id},\"source\":{source},\"license\":{license}}},\"model\":{{\"kind\":\"single_diode_five_parameter\",\"fitted_to\":\"card_points_and_voc_coefficient\",\"a_v\":{:?},\"ideality\":{:?},\"photocurrent_a\":{:?},\"saturation_a\":{:?},\"series_ohm\":{:?},\"shunt_s\":{:?},\"beta_voc_v_per_k\":{:?}}},\"evidence\":{{\"color\":\"estimated\",\"uncertainty_state\":\"unknown\"}}",
        p.a_v,
        p.ideality,
        p.photocurrent_a,
        p.saturation_a,
        p.series_ohm,
        p.shunt_s,
        p.beta_voc_v_per_k
    );
    let _ = write!(out, ",\"groups\":[");
    for (k, (group, modules, strings)) in request.groups.iter().enumerate() {
        let comma = if k == 0 { "" } else { "," };
        let _ = write!(
            out,
            "{comma}{{\"id\":{},\"modules_per_string\":{modules},\"strings\":{strings},\"conditions\":[",
            quoted(group)
        );
        for (j, ((name, at), one)) in request.conditions.iter().zip(points).enumerate() {
            let comma = if j == 0 { "" } else { "," };
            let _ = write!(
                out,
                "{comma}{{\"id\":{},{},\"string\":{},\"group\":{}}}",
                quoted(name),
                place(at),
                point(&one.array(*modules, 1)),
                point(&one.array(*modules, *strings))
            );
        }
        // Over the conditions listed, which need not hold the extremes of
        // the box between them.
        let window = |of: fn(&PvPoint) -> f64| {
            points
                .iter()
                .map(of)
                .fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], v| {
                    [lo.min(v), hi.max(v)]
                })
        };
        let (m, s) = (f64::from(*modules), f64::from(*strings));
        let [vmp, voc] = [window(|p| p.vmp_v.value), window(|p| p.voc_v.value)];
        let isc = window(|p| p.isc_a.value);
        let _ = write!(
            out,
            "],\"over_listed_conditions\":{{\"vmp_v\":{:?},\"voc_v\":{:?},\"string_isc_a\":{:?},\"group_isc_a\":{:?}}}",
            vmp.map(|v| m * v),
            voc.map(|v| m * v),
            isc,
            isc.map(|i| s * i)
        );
        if let (Some(cold), Some(at)) = (cold, &request.cold) {
            let _ = write!(
                out,
                ",\"cold\":{{{},\"string\":{}}}",
                place(at),
                cold_string(cold, *modules)
            );
        }
        out.push('}');
    }
    let _ = writeln!(out, "],\"no_claim\":{}}}", quoted(NO_CLAIM));
    out
}

fn table(solved: &Solved<'_>) -> String {
    let mut out = format!("Card {}\n", solved.request.card[0].escape_debug());
    for (group, modules, strings) in &solved.request.groups {
        let _ = writeln!(
            out,
            "Group {}: {strings} strings of {modules} modules",
            group.escape_debug()
        );
        for ((name, at), one) in solved.request.conditions.iter().zip(&solved.points) {
            let p = one.array(*modules, *strings);
            let _ = writeln!(
                out,
                "  {} ({} K, {} W/m²): Voc {:.2} V, Vmp {:.2} V, Isc {:.2} A ({:.2} A a string), Imp {:.2} A",
                name.escape_debug(),
                at.cell_temperature_k,
                at.irradiance_w_m2,
                p.voc_v.value,
                p.vmp_v.value,
                p.isc_a.value,
                one.isc_a.value,
                p.imp_a.value
            );
        }
        if let (Some(cold), Some(at)) = (&solved.cold, &solved.request.cold) {
            let m = f64::from(*modules);
            let _ = writeln!(
                out,
                "  Cold ({} K, {} W/m²): Voc {:.2} V a string; the card's straight line gives {:.2} V{}",
                at.cell_temperature_k,
                at.irradiance_w_m2,
                m * cold.circuit.value,
                m * cold.linear_v,
                cold.half_width_v
                    .map_or_else(String::new, |w| format!(" ± {:.2} V", m * w))
            );
        }
    }
    let _ = writeln!(out, "{NO_CLAIM}");
    out
}

pub(crate) fn run(args: &[OsString], mode: OutputMode) -> CommandOutput {
    let ok = |stdout| CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    };
    if matches!(args, [help] if help == "--help" || help == "-h") {
        let help = format!("{USAGE}\n\n{HELP}");
        return ok(match mode {
            OutputMode::Text => help,
            OutputMode::Json => format!(
                "{{\"schema\":\"frankensim.pv-array.v1\",\"command\":\"pv-array\",\"status\":\"ok\",\"help\":{}}}\n",
                quoted(&help)
            ),
        });
    }
    let done = match args {
        [file] if !file.to_string_lossy().starts_with('-') => {
            rs205::read(file).map_err(input).and_then(|(root, hash)| {
                let solved = solve(read(&root)?)?;
                Ok(match mode {
                    OutputMode::Text => table(&solved),
                    OutputMode::Json => receipt(&solved, &hash.to_hex()),
                })
            })
        }
        _ => Err(Failure {
            exit_code: exit::USAGE,
            code: "pv.usage",
            message: "expected one request file".into(),
            detail: String::new(),
        }),
    };
    match done {
        Ok(stdout) => ok(stdout),
        Err(failure) => {
            let refused = failure.exit_code == exit::REFUSED && mode == OutputMode::Json;
            CommandOutput {
                exit_code: failure.exit_code,
                stdout: if refused {
                    format!(
                        "{{\"schema\":\"frankensim.pv-array.v1\",\"command\":\"pv-array\",\"status\":\"refused\",\"refusal\":{{\"code\":{}{}}}}}\n",
                        quoted(failure.code),
                        failure.detail
                    )
                } else {
                    String::new()
                },
                stderr: format_diagnostic(
                    mode,
                    &Diagnostic::new("pv-array", failure.code, failure.message, USAGE),
                ),
            }
        }
    }
}
