//! `frankensim machine-bearing`: one rolling-element bearing from a JSON spec at one operating
//! point, through `fs_machine::elements::evaluate_rolling_bearing`.
//!
//! The verb reports what that owner computes from physics: the Hertz load distribution over the
//! rolling elements (Newton equilibrium of the ring displacement against the applied loads), the
//! analytic tangent stiffness, and the kinematic defect orders with their frequencies at the given
//! speed. It also reports the ISO 281 basic rating life, which is an empirical standard formula,
//! with the owner's simplified equivalent-load rule stated next to it.
//!
//! The owner's defect-impulse amplitudes and its ring-compliance vector are scale heuristics, not
//! measured or derived quantities, so the verb does not print them.

use std::ffi::{OsStr, OsString};
use std::fmt::Write as _;
use std::fs::File;
use std::io::Read as _;

use fs_machine::elements::{
    RollingBearingEvaluation, RollingBearingKind, RollingBearingSpec, evaluate_rolling_bearing,
};
use fs_machine::{
    FailureModeCard, FailureModeValidityEnvelope, LengthUnit, MachineFrameSpec,
    OrderPhaseConvention,
};

use crate::cli_output::{
    CommandOutput, Diagnostic, MAX_PROJECT_BYTES, OutputMode, escape_text, exit, push_json_string,
    refusal,
};
use crate::json_read::JsonValue as Json;

pub(crate) const USAGE: &str = "frankensim [--json] machine-bearing <bearing.json> --radial-n <N> --axial-n <N> --speed-rpm <rpm> --temp-k <K>";

const SPEC_SCHEMA: &str = "frankensim.machine-bearing-spec.v1";
const SPEC_KEYS: &[&str] = &[
    "schema",
    "id",
    "kind",
    "num_elements",
    "pitch_diameter_m",
    "element_diameter_m",
    "contact_angle_rad",
    "diametral_clearance_m",
    "contact_stiffness_kn",
    "dynamic_load_rating_n",
    "failure_card",
];
const CARD_KEYS: &[&str] = &[
    "card_id",
    "mode_name",
    "citation",
    "temp_k",
    "speed_rpm",
    "load_n",
    "primary_limit",
    "empirical_only",
];
/// The owner's equivalent dynamic load, stated so the life number is not read as full ISO 281.
const EQUIVALENT_LOAD_RULE: &str = "P = F_r when F_a = 0, else max(F_r, 0.56 F_r + 1.45 F_a) (fixed X and Y, not the ISO 281 e/Y tables)";
const NO_CLAIM: &str = "quasi-static rigid-ring Hertz model at one operating point: no lubrication, \
     centrifugal or gyroscopic loads, no ring flexibility, no thermal clearance change; L10 is an \
     empirical rating, not a physical prediction";

fn exact_keys(object: &Json, allowed: &[&str], what: &str) -> Result<(), String> {
    let entries = object
        .as_object()
        .ok_or_else(|| format!("{what} must be a JSON object"))?;
    for (key, _) in entries {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("{what} has unknown field `{key}`"));
        }
    }
    Ok(())
}

fn number(object: &Json, key: &str) -> Result<f64, String> {
    object
        .get(key)
        .and_then(Json::as_f64)
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("`{key}` must be a finite number"))
}

fn text<'a>(object: &'a Json, key: &str) -> Result<&'a str, String> {
    object
        .get(key)
        .and_then(Json::as_str)
        .ok_or_else(|| format!("`{key}` must be a string"))
}

fn range(object: &Json, key: &str) -> Result<(f64, f64), String> {
    match object.get(key).and_then(Json::as_array) {
        Some([lo, hi]) => match (lo.as_f64(), hi.as_f64()) {
            (Some(lo), Some(hi)) if lo.is_finite() && hi.is_finite() => Ok((lo, hi)),
            _ => Err(format!("`{key}` must be two finite numbers [min, max]")),
        },
        _ => Err(format!("`{key}` must be two finite numbers [min, max]")),
    }
}

fn parse_spec(root: &Json) -> Result<RollingBearingSpec, String> {
    exact_keys(root, SPEC_KEYS, "bearing spec")?;
    if root.str_field("schema") != Some(SPEC_SCHEMA) {
        return Err(format!("`schema` must be \"{SPEC_SCHEMA}\""));
    }
    let kind = match text(root, "kind")? {
        "ball" => RollingBearingKind::BallPointContact,
        "roller" => RollingBearingKind::RollerLineContact,
        other => {
            return Err(format!(
                "`kind` must be \"ball\" or \"roller\", not \"{other}\""
            ));
        }
    };
    let elements = number(root, "num_elements")?;
    if elements.fract() != 0.0 || !(0.0..=f64::from(u16::MAX)).contains(&elements) {
        return Err("`num_elements` must be a non-negative integer".into());
    }
    let card = root
        .get("failure_card")
        .ok_or("`failure_card` is required: the owner checks the operating point against it")?;
    exact_keys(card, CARD_KEYS, "failure_card")?;
    let empirical_only = match card.get("empirical_only") {
        Some(Json::Bool(b)) => *b,
        _ => return Err("`failure_card.empirical_only` must be true or false".into()),
    };
    let id = text(root, "id")?.to_owned();
    Ok(RollingBearingSpec {
        frame: MachineFrameSpec {
            frame_id: id.clone(),
            length_unit: LengthUnit::Meters,
            right_handed: true,
        },
        id,
        kind,
        // Checked above: an integer in 0..=65535.
        num_elements: elements as usize,
        pitch_diameter_m: number(root, "pitch_diameter_m")?,
        element_diameter_m: number(root, "element_diameter_m")?,
        contact_angle_rad: number(root, "contact_angle_rad")?,
        diametral_clearance_m: number(root, "diametral_clearance_m")?,
        contact_stiffness_kn: number(root, "contact_stiffness_kn")?,
        dynamic_load_rating_n: number(root, "dynamic_load_rating_n")?,
        failure_card: FailureModeCard {
            card_id: text(card, "card_id")?.to_owned(),
            mode_name: text(card, "mode_name")?.to_owned(),
            citation: text(card, "citation")?.to_owned(),
            validity: FailureModeValidityEnvelope {
                temp_k_range: range(card, "temp_k")?,
                speed_rpm_range: range(card, "speed_rpm")?,
                load_n_range: range(card, "load_n")?,
            },
            primary_limit: number(card, "primary_limit")?,
            empirical_only,
        },
    })
}

fn read(file: &OsStr) -> Result<(Json, String), String> {
    let mut text = String::new();
    File::open(file)
        .and_then(|f| f.take(MAX_PROJECT_BYTES + 1).read_to_string(&mut text))
        .map_err(|e| e.to_string())?;
    if text.len() as u64 > MAX_PROJECT_BYTES {
        return Err("bearing spec exceeds the CLI byte limit".into());
    }
    let root = Json::parse(&text).map_err(|e| e.to_string())?;
    Ok((root, fs_blake3::hash_bytes(text.as_bytes()).to_hex()))
}

/// A finite `f64` as a JSON number that parses back to the same bits.
fn num(out: &mut String, v: f64) {
    if v.is_finite() {
        let _ = write!(out, "{v:?}");
    } else {
        out.push_str("null");
    }
}

/// One evaluated operating point, with what both renderers print.
struct Report<'a> {
    spec: &'a RollingBearingSpec,
    eval: &'a RollingBearingEvaluation,
    source_hex: &'a str,
    /// Radial load [N], axial load [N], inner-ring speed [rpm], temperature [K].
    point: [f64; 4],
    /// Defect shaft orders by wire name.
    orders: [(&'static str, f64); 4],
    l10_hours: Option<f64>,
    card_hex: String,
}

impl Report<'_> {
    fn shaft_hz(&self) -> f64 {
        self.point[2] / 60.0
    }
}

fn help(mode: OutputMode) -> CommandOutput {
    let help = format!(
        "{USAGE}\n\nEvaluate one rolling-element bearing ({SPEC_SCHEMA}: id, kind ball|roller, num_elements, pitch_diameter_m, element_diameter_m, contact_angle_rad, diametral_clearance_m, contact_stiffness_kn [N/m^p], dynamic_load_rating_n, failure_card {{card_id, mode_name, citation, temp_k [min,max], speed_rpm [min,max], load_n [min,max], primary_limit, empirical_only}}) at one radial and axial load, inner-ring speed and temperature. Reports the Hertz load distribution, tangent stiffness, defect orders and frequencies, and the ISO 281 L10 rating. The operating point must lie inside the failure card's envelope. No claim: {NO_CLAIM}."
    );
    let stdout = match mode {
        OutputMode::Text => help,
        OutputMode::Json => {
            let mut out = String::from(
                r#"{"schema":"frankensim.machine-bearing.v1","command":"machine-bearing","status":"ok","help":"#,
            );
            push_json_string(&mut out, &help);
            out.push_str("}\n");
            out
        }
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}

fn text_report(r: &Report<'_>) -> String {
    let (spec, eval) = (r.spec, r.eval);
    let [f_r, f_a, rpm, temp_k] = r.point;
    let mut out = format!(
        "Rolling bearing {} ({}, {} elements), source BLAKE3 {}\nOperating point: F_r {f_r} N, F_a {f_a} N, {rpm} rpm, {temp_k} K\nRing deflection: radial {:e} m, axial {:e} m (equilibrium residual {:e} N)\nPeak element load {} N on {} loaded elements\nTangent stiffness: K_rr {:e} N/m, K_ra {:e} N/m, K_aa {:e} N/m\nDefect orders (inner ring rotating, outer fixed):",
        escape_text(&spec.id),
        spec.kind.tag(),
        spec.num_elements,
        r.source_hex,
        eval.radial_deflection_m,
        eval.axial_deflection_m,
        eval.equilibrium_residual_n,
        eval.max_element_load_n,
        eval.loaded_element_count,
        eval.k_rr_n_per_m,
        eval.k_ra_n_per_m,
        eval.k_aa_n_per_m,
    );
    for (name, o) in r.orders {
        let _ = write!(
            out,
            " {} {o} ({} Hz)",
            name.to_uppercase(),
            o * r.shaft_hz()
        );
    }
    let _ = write!(
        out,
        "\nISO 281 L10 {} million revolutions",
        eval.iso281_l10_mrev
    );
    if let Some(h) = r.l10_hours {
        let _ = write!(out, " ({h} h)");
    }
    let _ = write!(
        out,
        "; equivalent load {EQUIVALENT_LOAD_RULE}; empirical, not physically validated\nCard {} provenance {}\nNo claim: {NO_CLAIM}\n",
        escape_text(&spec.failure_card.card_id),
        r.card_hex,
    );
    out
}

/// `"name":value` pairs, comma separated.
fn push_named(out: &mut String, pairs: impl IntoIterator<Item = (&'static str, f64)>) {
    for (i, (name, v)) in pairs.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"{name}\":");
        num(out, v);
    }
}

fn json_report(r: &Report<'_>) -> String {
    let (spec, eval) = (r.spec, r.eval);
    let mut out = String::from(
        r#"{"schema":"frankensim.machine-bearing.v1","command":"machine-bearing","status":"ok","bearing_id":"#,
    );
    push_json_string(&mut out, &spec.id);
    let _ = write!(
        out,
        ",\"kind\":\"{}\",\"num_elements\":{},\"source_blake3\":\"{}\",\"operating_point\":{{",
        spec.kind.tag(),
        spec.num_elements,
        r.source_hex
    );
    let [f_r, f_a, rpm, temp_k] = r.point;
    push_named(
        &mut out,
        [
            ("radial_load_n", f_r),
            ("axial_load_n", f_a),
            ("speed_rpm", rpm),
            ("temperature_k", temp_k),
        ],
    );
    out.push_str("},\"equilibrium\":{");
    push_named(
        &mut out,
        [
            ("radial_deflection_m", eval.radial_deflection_m),
            ("axial_deflection_m", eval.axial_deflection_m),
            ("residual_n", eval.equilibrium_residual_n),
            ("max_element_load_n", eval.max_element_load_n),
        ],
    );
    let _ = write!(
        out,
        ",\"loaded_elements\":{},\"element_loads_n\":[",
        eval.loaded_element_count
    );
    for (i, q) in eval.element_loads_n.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        num(&mut out, *q);
    }
    out.push_str("]},\"stiffness_n_per_m\":{");
    push_named(
        &mut out,
        [
            ("radial_radial", eval.k_rr_n_per_m),
            ("radial_axial", eval.k_ra_n_per_m),
            ("axial_axial", eval.k_aa_n_per_m),
        ],
    );
    out.push_str("},\"defect_orders\":{");
    push_named(&mut out, r.orders);
    out.push_str("},\"defect_frequencies_hz\":{");
    let hz = r.shaft_hz();
    push_named(&mut out, r.orders.map(|(name, o)| (name, o * hz)));
    out.push_str("},\"iso281\":{\"l10_million_revolutions\":");
    num(&mut out, eval.iso281_l10_mrev);
    out.push_str(",\"l10_hours\":");
    match r.l10_hours {
        Some(h) => num(&mut out, h),
        None => out.push_str("null"),
    }
    out.push_str(",\"equivalent_load_rule\":");
    push_json_string(&mut out, EQUIVALENT_LOAD_RULE);
    let _ = write!(
        out,
        ",\"empirical_only\":{},\"physically_validated\":{}}},\"failure_card\":{{\"card_id\":",
        spec.failure_card.empirical_only, eval.physically_validated_by_standard
    );
    push_json_string(&mut out, &spec.failure_card.card_id);
    let _ = write!(
        out,
        ",\"provenance_sha256\":\"{}\"}},\"receipt\":{{\"rung\":\"{}\",\"frame\":",
        r.card_hex,
        eval.receipt.rung.tag()
    );
    push_json_string(&mut out, &eval.receipt.frame_tag);
    let _ = write!(
        out,
        ",\"output_digest_sha256\":\"{}\"}},\"no_claim\":",
        eval.receipt.output_digest_hex
    );
    push_json_string(&mut out, NO_CLAIM);
    out.push_str("}\n");
    out
}

pub(crate) fn run(args: &[OsString], mode: OutputMode) -> CommandOutput {
    let fail = |exit_code, message: &str| {
        refusal(
            mode,
            exit_code,
            &Diagnostic::new("machine-bearing", "cli-machine-bearing", message, USAGE),
            None,
        )
    };
    if matches!(args, [help] if help == "--help" || help == "-h") {
        return help(mode);
    }
    let [
        file,
        r_flag,
        radial,
        a_flag,
        axial,
        s_flag,
        speed,
        t_flag,
        temp,
    ] = args
    else {
        return fail(exit::USAGE, USAGE);
    };
    if r_flag != "--radial-n"
        || a_flag != "--axial-n"
        || s_flag != "--speed-rpm"
        || t_flag != "--temp-k"
    {
        return fail(exit::USAGE, USAGE);
    }
    let value = |s: &OsString| s.to_str()?.parse::<f64>().ok().filter(|v| v.is_finite());
    let (Some(f_r), Some(f_a), Some(rpm), Some(temp_k)) =
        (value(radial), value(axial), value(speed), value(temp))
    else {
        return fail(
            exit::USAGE,
            "expected finite numbers for --radial-n, --axial-n, --speed-rpm and --temp-k",
        );
    };
    let (root, hash) = match read(file) {
        Ok(v) => v,
        Err(e) => return fail(exit::INPUT, &e),
    };
    let spec = match parse_spec(&root) {
        Ok(spec) => spec,
        Err(e) => return fail(exit::INPUT, &e),
    };
    let phase = OrderPhaseConvention::standard_ccw(spec.id.clone());
    let eval = match evaluate_rolling_bearing(&spec, f_r, f_a, rpm, temp_k, phase, &mut || false) {
        Ok(eval) => eval,
        Err(e) => return fail(exit::REFUSED, &e.to_string()),
    };
    let order = |label: &str| {
        eval.defect_excitation
            .components
            .iter()
            .find(|c| c.label == label)
            .map_or(f64::NAN, |c| c.shaft_order)
    };
    let report = Report {
        spec: &spec,
        eval: &eval,
        source_hex: &hash,
        point: [f_r, f_a, rpm, temp_k],
        orders: [
            ("ftf", order("FTF")),
            ("bpfo", order("BPFO")),
            ("bpfi", order("BPFI")),
            ("bsf", order("BSF")),
        ],
        l10_hours: (rpm > 0.0).then(|| eval.iso281_l10_mrev * 1.0e6 / (60.0 * rpm)),
        card_hex: eval.receipt.card_provenance_hex.clone().unwrap_or_default(),
    };
    let stdout = match mode {
        OutputMode::Text => text_report(&report),
        OutputMode::Json => json_report(&report),
    };
    CommandOutput {
        exit_code: exit::SUCCESS,
        stdout,
        stderr: String::new(),
    }
}
