//! ASTM F1704 hood capture grades, computed from the hood-line capture model.
//!
//! A hood test lab sets one appliance under an exhaust-only wall canopy, idles it, lowers the
//! exhaust until schlieren imaging shows the plume spilling past the front lip, then raises it in
//! fine increments until the plume is captured and contained (ASTM F1704), and measures the energy
//! balance at that rate: the appliance's input, the energy the exhaust carries away net of the
//! replacement air, and the heat gain to the space. The brand-free references under
//! `data/kitchens/references/astm-f1704/` carry those measurements from the EPRI TR-106493 series.
//! For each one, this test puts the same rig through `kitchen_vent::rig_capture` (the hood-line
//! model a `kitchen-run` hood goes through, with the plume over the heated cooking surface) driven
//! by the appliance's measured input, split into plume and radiant heat with no input that
//! depends on the exhaust rate (frankensim-jm0o9.1.8; the room's temperature is the same runs'
//! replacement air, which the exhaust rate does not set), and builds the `kitchengrade` grade
//! request: the measured capture-and-containment exhaust against the model's capture flow, the
//! 84 % plume-heat capture point (the one graded observable, as standard air), the hood's listed
//! and code rates for the null baselines, the rulers, the model's energy audit, and the rig's
//! computed numbers for the record.
//!
//! A reference with a committed request (`requests/<id>.request.json`) must match what the model
//! computes now, number for number (relative 1e-9). The committed receipts in
//! `data/kitchens/grades/<family>/receipt.jsonl` are `kitchengrade grade` runs over those request
//! files, so a model change that moves a prediction fails here until the request and its receipt
//! are made again. For every reference whose request is missing or stale the test prints the
//! request it would write, between `--- BEGIN` and `--- END` lines, and a stale one fails the test
//! once every reference has been rendered
//! (`cargo test -p fs-cli --test kitchen_f1704_grade -- --nocapture`).

mod kitchen_grade_pin;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use fs_cli::kitchen_appliance::{BTU_J, GasHob, INCH_M, SIGMA_W_M2_K4, f_to_k};
use fs_cli::kitchen_vent::{
    HoodRig, MEASURED_CC_OVER_CAPTURE_FLOW, RigCapture, STANDARD_AIR_KG_M3, VENT_FAMILY,
    capture_point_pct, rig_capture,
};
use fs_scenario::kitchen::{
    JsonValue, assert_wire_oem_clean, barometric_pressure_pa, parse_canonical_json,
};

/// KQ0 conservation ceiling used by every kitchen grade.
const KQ0_LIMIT: f64 = 1.0e-9;
/// One cfm in m3/s (exact: a cubic foot is 0.3048^3 m3).
const CFM_M3_S: f64 = 0.3048 * 0.3048 * 0.3048 / 60.0;
/// Strict ruler: a schlieren threshold found in fine increments. The reports step their exhaust
/// 25 to 50 scfm around thresholds of 975 to 1800 scfm (2.5% to 3%); 5% rounds that up.
const STRICT_FRACTION: f64 = 0.05;
/// Loose ruler: F1704's acceptance ceiling on a reported result's uncertainty (15% at 95%
/// confidence, stated for heat gain; the method states none for the threshold itself).
const LOOSE_FRACTION: f64 = 0.15;
/// The specific heat the plume law uses for air [J/(kg K)] (`fs-airflow` hood_plume's default).
const AIR_CP_J_KG_K: f64 = 1_005.0;

/// The heated cooking surface each graded appliance's plume rises from, as its report describes
/// it (frankensim-jm0o9.1.8): reference id, the description text it is read from (checked against
/// the reference's `appliance.kind`), width and depth [in], and the `kitchen-v1` surface card
/// whose `emissivity_seasoned_oxidized` the surface radiates with (steel plates: carbon steel;
/// the broiler's grate: bare cast iron).
const HEATED_SURFACES: [(&str, &str, f64, f64, &str); 3] = [
    (
        "f1704-electric-hot-top-22kw-idle",
        "steel plate 36 x 24 in",
        36.0,
        24.0,
        "cookware-carbon-steel",
    ),
    (
        "f1704-gas-hot-top-80k-idle",
        "steel plate 34 x 24 in",
        34.0,
        24.0,
        "cookware-carbon-steel",
    ),
    (
        "f1704-gas-underfired-broiler-96k-idle",
        "34 x 24 in cooking grate",
        34.0,
        24.0,
        "cookware-cast-iron-bare",
    ),
];
/// The pot diameter [m] the gas latent share is computed under. `GasHob` needs a vessel, but its
/// HHV/LHV ratio is the fuel's alone (pinned by the test).
const LATENT_PROBE_VESSEL_D_M: f64 = 0.3;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn kbtu_h_w(x: f64) -> f64 {
    x * 1_000.0 * BTU_J / 3_600.0
}

// ---------------------------------------------------------------------------------------------
// Reading the brand-free reference files
// ---------------------------------------------------------------------------------------------

fn at<'a>(v: &'a JsonValue, path: &str) -> &'a JsonValue {
    let mut cur = v;
    for key in path.split('.') {
        cur = match cur {
            JsonValue::Object(m) => m
                .get(key)
                .unwrap_or_else(|| panic!("reference lacks {path}")),
            _ => panic!("reference {path}: {key} is not inside an object"),
        };
    }
    cur
}

fn num(v: &JsonValue, path: &str) -> f64 {
    match at(v, path) {
        JsonValue::Number(x) => *x,
        other => panic!("reference {path} is not a number: {other:?}"),
    }
}

fn text<'a>(v: &'a JsonValue, path: &str) -> &'a str {
    match at(v, path) {
        JsonValue::String(s) => s,
        other => panic!("reference {path} is not a string: {other:?}"),
    }
}

fn opt_num(v: &JsonValue, key: &str) -> Option<f64> {
    match v {
        JsonValue::Object(m) => match m.get(key) {
            Some(JsonValue::Number(x)) => Some(*x),
            None | Some(JsonValue::Null) => None,
            Some(other) => panic!("{key} is not a number: {other:?}"),
        },
        _ => panic!("{key}: not inside an object"),
    }
}

fn mean(xs: impl Iterator<Item = f64>) -> f64 {
    let v: Vec<f64> = xs.collect();
    v.iter().sum::<f64>() / v.len() as f64
}

/// UTC seconds at 00:00 of an ISO `YYYY-MM-DD` date (days-from-civil, proleptic Gregorian).
fn utc_midnight_s(date: &str) -> i64 {
    let p: Vec<i64> = date
        .split('-')
        .map(|x| x.parse().expect("ISO date"))
        .collect();
    let (y, m, d) = (p[0] - i64::from(p[1] <= 2), p[1], p[2]);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    (era * 146_097 + doe - 719_468) * 86_400
}

/// One replicate at the capture-and-containment rate.
#[derive(Debug, Clone)]
struct Run {
    flow_scfm: f64,
    input_w: f64,
    exhaust_w: f64,
    heat_gain_w: f64,
    replacement_f: Option<f64>,
}

struct Reference {
    id: String,
    family: String,
    file: String,
    issued: String,
    runs: Vec<Run>,
    rig: HoodRig,
    room_source: String,
    listed_cfm: f64,
    code_cfm: f64,
    surface_f: f64,
    /// The heated cooking surface's area [m2].
    source_m2: f64,
    /// Mean measured appliance input over the runs [W] (HHV for gas).
    input_w: f64,
    /// The share of the input that leaves as the flue's latent heat (0 for electric).
    latent_share: f64,
    /// The heated surface's emissivity and the card it comes from.
    emissivity: f64,
    surface_card: String,
    /// Same-run calorimetry at the measured capture rate, kept as a diagnostic only.
    exhaust_net_w: f64,
    heat_gain_w: f64,
}

/// `emissivity_seasoned_oxidized` of a `kitchen-v1` cookware surface card.
fn card_emissivity(card: &str) -> f64 {
    let path = repo_root()
        .join("data/matdb/kitchen-v1/surfaces")
        .join(card)
        .join("constitutive.tsv");
    let raw = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let values: Vec<f64> = raw
        .lines()
        .map(|line| line.split('\t').collect::<Vec<_>>())
        .filter(|c| {
            c.len() >= 4
                && c[0] == "parameter"
                && c[1] == "surface"
                && c[2] == "emissivity_seasoned_oxidized"
        })
        .map(|c| c[3].parse().expect("emissivity is a number"))
        .collect();
    assert_eq!(
        values.len(),
        1,
        "{}: one seasoned emissivity",
        path.display()
    );
    assert!(values[0] > 0.0 && values[0] <= 1.0, "{card}: {}", values[0]);
    values[0]
}

/// The share of a gas appliance's HHV input that leaves as the flue's latent heat,
/// `1 - LHV/HHV`, from the conversion the F1521 gas grade uses (`GasHob`: natural gas as
/// methane, GRI-Mech 3.0 LHV, IF97 latent heat at 25 C).
fn gas_latent_share(input_hhv_w: f64, room_k: f64, p_pa: f64) -> f64 {
    let hob = GasHob::open_top(LATENT_PROBE_VESSEL_D_M, input_hhv_w, room_k, p_pa)
        .expect("open-top burner for the latent share");
    1.0 - 1.0 / hob.hhv_over_lhv
}

fn load_reference(path: &Path) -> Reference {
    let text_raw =
        fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_wire_oem_clean(&text_raw)
        .unwrap_or_else(|e| panic!("{} must stay brand-free: {e}", path.display()));
    let raw = parse_canonical_json(&text_raw).expect("reference is valid JSON");
    let file = path
        .file_name()
        .expect("file name")
        .to_string_lossy()
        .into_owned();
    reference_from(&raw, &file)
}

/// The runs at the capture-and-containment rate, and the room's temperature [F] with where it
/// came from.
fn runs_and_room(raw: &JsonValue, path: &Path) -> (Vec<Run>, f64, String) {
    let JsonValue::Array(items) = at(raw, "runs") else {
        panic!("reference runs is not an array");
    };
    let runs: Vec<Run> = items
        .iter()
        .map(|r| Run {
            flow_scfm: num(r, "flow_scfm"),
            input_w: kbtu_h_w(num(r, "appliance_kbtu_h")),
            exhaust_w: kbtu_h_w(num(r, "exhaust_net_kbtu_h")),
            heat_gain_w: kbtu_h_w(num(r, "heat_gain_kbtu_h")),
            replacement_f: opt_num(r, "replacement_air_f"),
        })
        .collect();
    assert!(!runs.is_empty(), "{}: no runs", path.display());
    let measured = num(raw, "reported.idle_capture_scfm");
    assert!(
        runs.iter().all(|r| r.flow_scfm == measured),
        "{}: every run must be at the capture-and-containment rate",
        path.display()
    );
    // The room: the runs' replacement-air temperature, else the lab's tempering band's middle.
    let (room_f, room_source) = if runs.iter().all(|r| r.replacement_f.is_some()) {
        (
            mean(runs.iter().filter_map(|r| r.replacement_f)),
            "mean replacement-air temperature of the runs".to_owned(),
        )
    } else {
        let JsonValue::Array(band) = at(raw, "site.supply_air_f") else {
            panic!("site.supply_air_f is not an array");
        };
        let band: Vec<f64> = band
            .iter()
            .map(|x| match x {
                JsonValue::Number(x) => *x,
                other => panic!("supply_air_f holds {other:?}"),
            })
            .collect();
        (
            0.5 * (band[0] + band[1]),
            "not tabulated: the middle of the lab's replacement-air tempering band".to_owned(),
        )
    };
    (runs, room_f, room_source)
}

fn reference_from(raw: &JsonValue, file: &str) -> Reference {
    let path = Path::new(file);
    assert_eq!(text(raw, "schema"), "frankensim-kitchen-reference-v1");
    assert_eq!(text(raw, "family"), VENT_FAMILY);
    let (runs, room_f, room_source) = runs_and_room(raw, path);
    let side_panels = match at(raw, "hood.side_panels") {
        JsonValue::Bool(b) => *b,
        other => panic!("hood.side_panels is not a boolean: {other:?}"),
    };
    assert!(
        !side_panels,
        "{}: the reports do not size their side panels; only open-ended canopies are graded",
        path.display()
    );
    let mm = |path_in: &str| num(raw, path_in) * INCH_M * 1_000.0;
    let elevation_m = num(raw, "site.elevation_m");
    let id = text(raw, "id").to_owned();
    let kind = text(raw, "appliance.kind");
    let &(_, described, source_w_in, source_d_in, card) = HEATED_SURFACES
        .iter()
        .find(|s| s.0 == id)
        .unwrap_or_else(|| panic!("{id}: no heated surface declared for this reference"));
    assert!(
        kind.contains(described),
        "{id}: the heated surface ({described}) must be the one the report describes: {kind}"
    );
    // A gas appliance is rated in Btu/h (HHV), an electric one in kW.
    let appliance = at(raw, "appliance");
    let gas = opt_num(appliance, "rated_input_btu_h").is_some();
    assert!(
        gas != opt_num(appliance, "rated_input_kw").is_some() && gas == kind.contains("gas "),
        "{id}: gas or electric? {kind}"
    );
    let room_k = f_to_k(room_f);
    let pressure_pa = barometric_pressure_pa(elevation_m).expect("ISA pressure");
    let surface_f = num(raw, "appliance.surface_f");
    // Plume and radiant heat from the appliance's own draw, which does not depend on the exhaust
    // rate (frankensim-jm0o9.1.8): the input less the gas flue's latent share, less the heated
    // surface's grey-body exchange with the room at the report's surface temperature, rises as
    // the plume; that radiation reaches the room. Body, side and counter losses count as plume
    // heat, and a broiler's burner radiants below the grate are not counted (its radiation is a
    // lower bound, its plume heat an upper bound).
    let input_w = mean(runs.iter().map(|r| r.input_w));
    let latent_share = if gas {
        gas_latent_share(input_w, room_k, pressure_pa)
    } else {
        0.0
    };
    let emissivity = card_emissivity(card);
    let source_m2 = source_w_in * source_d_in * INCH_M * INCH_M;
    let radiant_w =
        emissivity * SIGMA_W_M2_K4 * (f_to_k(surface_f).powi(4) - room_k.powi(4)) * source_m2;
    let plume_w = input_w * (1.0 - latent_share) - radiant_w;
    assert!(
        plume_w > 0.0,
        "{id}: the surface radiates more than the input: {radiant_w} W"
    );
    let rig = HoodRig {
        canopy_w_mm: mm("hood.w_in"),
        canopy_d_mm: mm("hood.d_in"),
        canopy_height_mm: mm("hood.lower_edge_in"),
        appliance_w_mm: mm("appliance.footprint_w_in"),
        appliance_d_mm: mm("appliance.footprint_d_in"),
        source_w_mm: source_w_in * INCH_M * 1_000.0,
        source_d_mm: source_d_in * INCH_M * 1_000.0,
        cook_height_mm: mm("appliance.cook_surface_in"),
        setback_mm: mm("appliance.setback_in"),
        side_panel_fraction: 0.0,
        crossdraft_m_s: num(raw, "site.crossdraft_m_s"),
        plume_w,
        radiant_w,
        room_k,
        pressure_pa,
    };
    Reference {
        id,
        family: text(raw, "family").to_owned(),
        file: file.to_owned(),
        issued: text(raw, "source.issued").to_owned(),
        exhaust_net_w: mean(runs.iter().map(|r| r.exhaust_w)),
        heat_gain_w: mean(runs.iter().map(|r| r.heat_gain_w)),
        runs,
        source_m2,
        input_w,
        latent_share,
        emissivity,
        surface_card: card.to_owned(),
        rig,
        room_source,
        listed_cfm: num(raw, "hood.listed_exhaust_cfm"),
        code_cfm: num(raw, "hood.code_exhaust_cfm"),
        surface_f,
    }
}

/// The same rig with its plume rising over the appliance footprint, as `kitchen-run`'s does
/// (fixtures carry footprints only): the product's own capture flow for this appliance.
fn footprint_rig(rig: &HoodRig) -> HoodRig {
    HoodRig {
        source_w_mm: rig.appliance_w_mm,
        source_d_mm: rig.appliance_d_mm,
        ..*rig
    }
}

// ---------------------------------------------------------------------------------------------
// The grade request
// ---------------------------------------------------------------------------------------------

/// Minimal ordered JSON writer: numbers use Rust's shortest round-trip form.
enum J {
    N(f64),
    S(String),
    B(bool),
    I(i64),
    Null,
    A(Vec<J>),
    O(Vec<(String, J)>),
}

fn o(fields: Vec<(&str, J)>) -> J {
    J::O(
        fields
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
    )
}

fn s(x: &str) -> J {
    J::S(x.to_string())
}

impl J {
    fn write(&self, out: &mut String, indent: usize) {
        let pad = |n: usize| "  ".repeat(n);
        match self {
            J::N(x) => {
                assert!(x.is_finite(), "non-finite number in grade request");
                out.push_str(&format!("{x:?}"));
            }
            J::I(x) => out.push_str(&x.to_string()),
            J::S(x) => {
                out.push('"');
                for c in x.chars() {
                    match c {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\n' => out.push_str("\\n"),
                        c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                        c => out.push(c),
                    }
                }
                out.push('"');
            }
            J::B(b) => out.push_str(if *b { "true" } else { "false" }),
            J::Null => out.push_str("null"),
            J::A(items) if items.iter().all(|i| matches!(i, J::N(_) | J::I(_))) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    item.write(out, indent);
                }
                out.push(']');
            }
            J::A(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push_str("[\n");
                for (i, item) in items.iter().enumerate() {
                    out.push_str(&pad(indent + 1));
                    item.write(out, indent + 1);
                    out.push_str(if i + 1 < items.len() { ",\n" } else { "\n" });
                }
                out.push_str(&pad(indent));
                out.push(']');
            }
            J::O(fields) if fields.is_empty() => out.push_str("{}"),
            J::O(fields) => {
                out.push_str("{\n");
                for (i, (k, v)) in fields.iter().enumerate() {
                    out.push_str(&format!("{}\"{k}\": ", pad(indent + 1)));
                    v.write(out, indent + 1);
                    out.push_str(if i + 1 < fields.len() { ",\n" } else { "\n" });
                }
                out.push_str(&pad(indent));
                out.push('}');
            }
        }
    }
}

fn computed(r: &Reference, cap: &RigCapture) -> Vec<(String, J)> {
    let rig = &r.rig;
    let measured_cfm = r.runs[0].flow_scfm;
    let rows: Vec<(&str, f64)> = vec![
        ("measured_capture_scfm", measured_cfm),
        (
            "predicted_capture_scfm",
            cap.required_standard_m3_s / CFM_M3_S,
        ),
        (
            "predicted_capture_ratio",
            cap.required_standard_m3_s / CFM_M3_S / measured_cfm,
        ),
        ("required_m3_s_at_plume_temperature", cap.required_m3_s),
        ("required_standard_m3_s", cap.required_standard_m3_s),
        ("standard_air_kg_m3", STANDARD_AIR_KG_M3),
        ("plume_mass_flow_kg_s", cap.plume_mass_flow_kg_s),
        ("plume_rise_k", cap.plume_rise_k),
        ("side_enclosure", cap.side_enclosure),
        ("overhang_mm", cap.overhang_mm),
        ("hydraulic_diameter_m", cap.hydraulic_diameter_m),
        ("rise_m", cap.rise_m),
        ("geometry_factor", cap.geometry_factor),
        ("crossdraft_factor", cap.crossdraft_factor),
        ("capture_point_efficiency", capture_point_pct() / 100.0),
        ("plume_w", rig.plume_w),
        ("radiant_w", rig.radiant_w),
        ("measured_input_w", r.input_w),
        ("latent_share", r.latent_share),
        ("heated_surface_m2", r.source_m2),
        ("heated_surface_emissivity", r.emissivity),
        ("footprint_capture_scfm", footprint_scfm(r)),
        (
            "measured_over_footprint_capture",
            measured_cfm / footprint_scfm(r),
        ),
        ("room_k", rig.room_k),
        ("site_pressure_pa", rig.pressure_pa),
    ];
    rows.into_iter()
        .map(|(k, v)| (k.to_owned(), J::N(v)))
        .collect()
}

/// The product's own capture flow for this appliance (plume over the footprint) [scfm].
fn footprint_scfm(r: &Reference) -> f64 {
    rig_capture(&footprint_rig(&r.rig))
        .unwrap_or_else(|e| panic!("{}: footprint rig: {e}", r.id))
        .required_standard_m3_s
        / CFM_M3_S
}

fn build_request(r: &Reference) -> (String, J) {
    let cap = rig_capture(&r.rig).unwrap_or_else(|e| panic!("{}: rig capture: {e}", r.id));
    let measured_cfm = r.runs[0].flow_scfm;
    let input_w = r.input_w;
    let rig = &r.rig;

    // The thermal-trajectory inputs describe the plume (room air heated by the plume heat to its
    // bulk temperature at the lip, over the heated surface); no trajectory is graded here.
    let physical_inputs = o(vec![
        ("is_heating", J::B(true)),
        ("initial_temp_k", J::N(rig.room_k)),
        ("ambient_or_setpoint_k", J::N(rig.room_k + cap.plume_rise_k)),
        ("rated_power_w", J::N(input_w)),
        ("static_efficiency", J::N(rig.plume_w / input_w)),
        ("mass_kg", J::N(cap.plume_mass_flow_kg_s)),
        ("specific_heat_j_per_kg_k", J::N(AIR_CP_J_KG_K)),
        (
            "const_h_w_per_m2_k",
            J::N(rig.plume_w / (r.source_m2 * cap.plume_rise_k)),
        ),
        ("surface_area_m2", J::N(r.source_m2)),
        ("fldt_carrier_phi", J::N(1.0)),
        ("fldt_decay_k_per_s", J::N(0.0)),
        ("fldt_base_duration_s", J::N(0.0)),
        ("fldt_slope_s_per_kg", J::N(0.0)),
        ("fldt_static_yield_loss_pct", J::N(0.0)),
        ("crew_count", J::I(0)),
        ("turns", J::I(0)),
        ("base_dock_out_min", J::N(0.0)),
        ("hood_listed_exhaust_m3_s", J::N(r.listed_cfm * CFM_M3_S)),
        ("hood_code_exhaust_m3_s", J::N(r.code_cfm * CFM_M3_S)),
    ]);
    let scalars = |m3_s: f64| o(vec![("capture_exhaust_m3_s", J::N(m3_s))]);
    let rulers = o(vec![(
        "capture_exhaust_cfm",
        o(vec![
            ("strict_bound", J::N(STRICT_FRACTION * measured_cfm)),
            ("loose_bound", J::N(LOOSE_FRACTION * measured_cfm)),
        ]),
    )]);
    let request = o(vec![
        ("schema", s("frankensim-kitchen-grade-request-v1")),
        ("family", s(&r.family)),
        ("scenario_id", s(&r.id)),
        (
            "scenario_timestamp_utc_s",
            J::I(utc_midnight_s(&format!("{}-01", r.issued))),
        ),
        ("qualification_tier", s("KQ1")),
        (
            "holdout_manifest",
            J::S(format!("../manifests/{}.json", r.family)),
        ),
        ("reference_path", J::S(format!("../{}", r.file))),
        ("calibration_used_ids", J::A(vec![])),
        ("physical_inputs", physical_inputs),
        (
            "reference",
            o(vec![("scalars", scalars(measured_cfm * CFM_M3_S))]),
        ),
        (
            "candidate",
            o(vec![("scalars", scalars(cap.required_standard_m3_s))]),
        ),
        (
            "conservation",
            o(vec![
                ("energy_residual_rel", J::N(cap.energy_residual_rel)),
                ("mass_residual_rel", J::N(0.0)),
                ("elemental_residual_rel", J::Null),
                ("kq0_limit", J::N(KQ0_LIMIT)),
            ]),
        ),
        ("rulers", rulers),
        (
            "render_git_sha",
            s("0000000000000000000000000000000000000000"),
        ),
        (
            "model",
            o(vec![
                ("component", s("fs_cli::kitchen_vent::rig_capture")),
                (
                    "assumptions",
                    J::A(vec![
                        s(
                            "Buoyant plume (Fire Safety Journal, 1984) over the heated cooking \
                           surface's hydraulic \
                           diameter (the plate or grate the report describes; kitchen-run uses \
                           the footprint, a larger plume flow), virtual origin 1.02 d_h below the \
                           cooking surface (non-flaming)",
                        ),
                        J::S(format!(
                            "model flow = plume volume flow at the canopy lip x the geometry \
                             factor 1/(1 + 0.25 side enclosure + 0.5 overhang/rise) x the \
                             cross-draft factor: the exhaust at which fs-airflow's smooth \
                             capture efficiency is 2^(-1/k) = {:.0} %, a plume-heat capture \
                             point, not a capture-and-containment criterion",
                            capture_point_pct()
                        )),
                        s(
                            "one appliance centred along the canopy, back closed by the wall; \
                           overhang = the least of the front set-back and the open end overhangs",
                        ),
                        s(
                            "plume heat = the measured appliance input (its own draw, not a \
                           function of the exhaust rate), less the gas flue's latent share \
                           1 - LHV/HHV (natural gas as methane: GRI-Mech 3.0 LHV, IF97 latent \
                           heat at 25 C), less the heated surface's grey-body radiation to the \
                           room at the report's surface temperature (kitchen-v1 surface card \
                           emissivity); radiant heat = that radiation. Body, side and counter \
                           losses count as plume heat; a broiler's burner radiants below the \
                           grate are not counted",
                        ),
                    ]),
                ),
                ("computed", J::O(computed(r, &cap))),
            ]),
        ),
        (
            "notes",
            J::A(vec![
                J::S(format!(
                    "Reference: the report's {} replicate energy-balance runs at the idle \
                     capture-and-containment rate, {measured_cfm} scfm. The one graded \
                     observable is that rate as standard air ({STANDARD_AIR_KG_M3:.6} kg/m3, \
                     0.075 lb/ft3): the model's capture flow at the plume's bulk temperature is \
                     turned into the same mass flow of standard air. The model is driven by the \
                     measured input of {input_w:.0} W, split without any measurement taken at \
                     that rate: latent share {:.4}, radiation {:.0} W (emissivity {} from the \
                     {} card), plume heat {:.0} W. The same runs' exhaust energy net of the \
                     replacement air ({:.0} W) and heat gain to the space ({:.0} W) depend on \
                     the capture rate and do not enter the model. The product's own flow, with \
                     the plume over the footprint, is {:.0} scfm.",
                    r.runs.len(),
                    r.latent_share,
                    rig.radiant_w,
                    r.emissivity,
                    r.surface_card,
                    rig.plume_w,
                    r.exhaust_net_w,
                    r.heat_gain_w,
                    footprint_scfm(r),
                )),
                J::S(format!(
                    "Rig: canopy {:.0} x {:.0} mm, lower edge {:.0} mm; footprint {:.0} x {:.0} \
                     mm, heated surface {:.0} x {:.0} mm, cooking surface at {:.0} mm, front \
                     {:.0} mm behind the lip; open ends; cross-draft {} m/s; room {:.2} K ({}); \
                     pressure {:.0} Pa (ISA at the site's elevation); surface {} F.",
                    rig.canopy_w_mm,
                    rig.canopy_d_mm,
                    rig.canopy_height_mm,
                    rig.appliance_w_mm,
                    rig.appliance_d_mm,
                    rig.source_w_mm,
                    rig.source_d_mm,
                    rig.cook_height_mm,
                    rig.setback_mm,
                    rig.crossdraft_m_s,
                    rig.room_k,
                    r.room_source,
                    rig.pressure_pa,
                    r.surface_f,
                )),
                J::S(format!(
                    "Rulers: strict = {:.0}% of the measured rate (the threshold is found in \
                     fine increments; the reports step 25 to 50 scfm around it); loose = {:.0}%, \
                     F1704's acceptance ceiling on a reported result's uncertainty.",
                    STRICT_FRACTION * 100.0,
                    LOOSE_FRACTION * 100.0
                )),
                J::S(format!(
                    "Nulls: the rates a designer reads off paper. static-nameplate runs the hood \
                     at its listed {} cfm, lumped-const-h at the mechanical code's {} cfm for \
                     this appliance, fldt-stub-v0 at the larger of the two.",
                    r.listed_cfm, r.code_cfm
                )),
                s(
                    "Thermal-trajectory physical inputs describe the plume (room air heated by \
                   the plume heat to its bulk temperature at the lip); no trajectory is graded, \
                   so they do not enter this grade. mass_residual_rel is 0: the plume law sets \
                   the mass flow and nothing else carries mass.",
                ),
            ]),
        ),
    ]);
    (r.id.clone(), request)
}

fn json_text(j: &J) -> String {
    let mut out = String::new();
    j.write(&mut out, 0);
    out.push('\n');
    out
}

/// Compare a generated request with the committed one, ignoring `render_git_sha`.
fn same(model: &J, committed: &JsonValue, path: &str, diffs: &mut Vec<String>) {
    match (model, committed) {
        (J::N(a), JsonValue::Number(b)) => {
            if (a - b).abs() > 1.0e-9 * a.abs().max(b.abs()).max(1.0e-300) {
                diffs.push(format!("{path}: model {a:?}, committed {b:?}"));
            }
        }
        (J::I(a), JsonValue::Number(b)) if *a as f64 == *b => {}
        (J::S(a), JsonValue::String(b)) if a == b => {}
        (J::B(a), JsonValue::Bool(b)) if a == b => {}
        (J::Null, JsonValue::Null) => {}
        (J::A(a), JsonValue::Array(b)) if a.len() == b.len() => {
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                same(x, y, &format!("{path}[{i}]"), diffs);
            }
        }
        (J::O(a), JsonValue::Object(b)) => {
            let keys: Vec<&String> = a.iter().map(|(k, _)| k).collect();
            for k in b.keys() {
                if !keys.contains(&k) {
                    diffs.push(format!("{path}.{k}: only in the committed request"));
                }
            }
            for (k, v) in a {
                if k == "render_git_sha" {
                    continue;
                }
                match b.get(k) {
                    Some(c) => same(v, c, &format!("{path}.{k}"), diffs),
                    None => diffs.push(format!("{path}.{k}: missing from the committed request")),
                }
            }
        }
        _ => diffs.push(format!("{path}: differs in kind or value")),
    }
}

#[test]
fn rig_capture_follows_the_plume_and_refuses_a_rig_that_does_not_fit() {
    let rig = HoodRig {
        canopy_w_mm: 1_524.0,
        canopy_d_mm: 1_219.2,
        canopy_height_mm: 1_981.2,
        appliance_w_mm: 914.4,
        appliance_d_mm: 971.55,
        source_w_mm: 914.4,
        source_d_mm: 609.6,
        cook_height_mm: 939.8,
        setback_mm: 152.4,
        side_panel_fraction: 0.0,
        crossdraft_m_s: 0.0,
        plume_w: 3_500.0,
        radiant_w: 2_700.0,
        room_k: 298.7,
        pressure_pa: 99_550.0,
    };
    let base = rig_capture(&rig).expect("rig");
    println!("rig base: {base:?}");
    // The plume rises over the heated surface: its hydraulic diameter, not the footprint's.
    let d_h = |w: f64, d: f64| 4.0 * w * d / (2.0 * (w + d)) / 1_000.0;
    assert!(
        (base.hydraulic_diameter_m - d_h(914.4, 609.6)).abs() < 1.0e-12,
        "{base:?}"
    );
    // A footprint-wide source (kitchen-run's plume) entrains more air before the lip, and the
    // footprint alone sets the overhang and the geometry factor.
    let footprint = rig_capture(&footprint_rig(&rig)).expect("footprint");
    assert!((footprint.hydraulic_diameter_m - d_h(914.4, 971.55)).abs() < 1.0e-12);
    assert!(
        footprint.required_m3_s > base.required_m3_s,
        "{footprint:?}"
    );
    assert_eq!(
        footprint.geometry_factor.to_bits(),
        base.geometry_factor.to_bits()
    );
    assert_eq!(footprint.overhang_mm.to_bits(), base.overhang_mm.to_bits());
    assert!(base.required_m3_s > 0.0 && base.required_standard_m3_s > 0.0);
    // Standard air is denser than the warm plume at the lip.
    assert!(base.required_standard_m3_s < base.required_m3_s);
    assert!(base.energy_residual_rel <= KQ0_LIMIT, "{base:?}");
    // Open ends: no side enclosure; overhang = the front set-back (the ends overhang more).
    assert!(base.side_enclosure.abs() < 1.0e-12, "{base:?}");
    assert!((base.overhang_mm - 152.4).abs() < 1.0e-9, "{base:?}");
    assert!((base.rise_m - 1.0414).abs() < 1.0e-9, "{base:?}");
    // More plume heat needs more exhaust; end panels and a cross-draft move it as the model says.
    let hotter = rig_capture(&HoodRig {
        plume_w: 7_000.0,
        ..rig
    })
    .expect("hotter");
    assert!(hotter.required_m3_s > base.required_m3_s);
    let panels = rig_capture(&HoodRig {
        side_panel_fraction: 1.0,
        ..rig
    })
    .expect("panels");
    assert!((panels.side_enclosure - 1.0).abs() < 1.0e-12, "{panels:?}");
    assert!(panels.required_m3_s < base.required_m3_s);
    let draft = rig_capture(&HoodRig {
        crossdraft_m_s: 0.3,
        ..rig
    })
    .expect("draft");
    assert!(draft.crossdraft_factor > 1.0 && draft.required_m3_s > base.required_m3_s);
    // Radiant heat does not rise in the plume.
    let radiant = rig_capture(&HoodRig {
        radiant_w: 9_000.0,
        ..rig
    })
    .expect("radiant");
    assert!((radiant.required_m3_s - base.required_m3_s).abs() < 1.0e-12);
    // Refusals.
    for (what, bad) in [
        (
            "wider than the canopy",
            HoodRig {
                appliance_w_mm: 2_000.0,
                ..rig
            },
        ),
        (
            "deeper than the set-back allows",
            HoodRig {
                appliance_d_mm: 1_100.0,
                ..rig
            },
        ),
        (
            "surface above the lip",
            HoodRig {
                cook_height_mm: 2_100.0,
                ..rig
            },
        ),
        (
            "negative heat",
            HoodRig {
                plume_w: -1.0,
                ..rig
            },
        ),
        (
            "a heated surface wider than the footprint",
            HoodRig {
                source_w_mm: 1_000.0,
                ..rig
            },
        ),
        (
            "no heated surface",
            HoodRig {
                source_d_mm: 0.0,
                ..rig
            },
        ),
    ] {
        let err = rig_capture(&bad).expect_err(what);
        println!("rig refuses {what}: {err}");
    }
}

/// Multiply every number stored under one of `keys`, at any depth, by `by`; the count scaled.
fn scale(v: &mut JsonValue, keys: &[&str], by: f64) -> usize {
    let mut n = 0;
    match v {
        JsonValue::Object(m) => {
            for (k, x) in m.iter_mut() {
                if let JsonValue::Number(y) = x
                    && keys.contains(&k.as_str())
                {
                    *y *= by;
                    n += 1;
                } else {
                    n += scale(x, keys, by);
                }
            }
        }
        JsonValue::Array(items) => {
            for x in items {
                n += scale(x, keys, by);
            }
        }
        _ => {}
    }
    n
}

/// frankensim-jm0o9.1.8's planted negative: the model's flow takes nothing that depends on the
/// exhaust rate. Scaling every field that does (the rate itself, the same runs' exhaust energy,
/// heat gain and exhaust temperature) leaves the prediction bit-identical, while scaling the
/// appliance's input moves it. The replacement air's temperature, recorded in the same runs,
/// does set the rig's room; it is not scaled here, since the exhaust rate does not set it. Also
/// pins that the gas latent share is the fuel's alone (the probe vessel does not move it).
#[test]
fn the_model_flow_takes_nothing_measured_at_the_capture_rate() {
    let dir = repo_root().join("data/kitchens/references/astm-f1704");
    let file = "f1704-gas-hot-top-80k-idle.json";
    let raw = parse_canonical_json(&fs::read_to_string(dir.join(file)).expect("reference"))
        .expect("reference JSON");
    let base = reference_from(&raw, file);
    let base_cap = rig_capture(&base.rig).expect("rig");
    let at_rate = [
        "flow_scfm",
        "idle_capture_scfm",
        "idle_capture_scfm_per_ft",
        "cooking_capture_scfm",
        "exhaust_net_kbtu_h",
        "heat_gain_kbtu_h",
        "heat_gain_at_capture_kbtu_h",
        "exhaust_air_f",
    ];
    let mut moved = raw.clone();
    let n = scale(&mut moved, &at_rate, 1.37);
    // Three runs of four, and four reported figures.
    assert_eq!(n, 3 * 4 + 4, "scaled {n} fields");
    let moved = reference_from(&moved, file);
    let moved_cap = rig_capture(&moved.rig).expect("moved rig");
    assert_eq!(moved.rig, base.rig);
    assert_eq!(
        moved_cap.required_standard_m3_s.to_bits(),
        base_cap.required_standard_m3_s.to_bits()
    );
    assert_ne!(moved.exhaust_net_w.to_bits(), base.exhaust_net_w.to_bits());
    // The control: the appliance's own input does move it.
    let mut hotter = raw;
    assert_eq!(scale(&mut hotter, &["appliance_kbtu_h"], 1.2), 3);
    let hotter = reference_from(&hotter, file);
    let hotter_cap = rig_capture(&hotter.rig).expect("hotter rig");
    assert!(hotter_cap.required_standard_m3_s > base_cap.required_standard_m3_s);
    // The latent share is the fuel's: another probe vessel gives the same bits.
    let p = base.rig.pressure_pa;
    let other = GasHob::open_top(0.2, base.input_w, base.rig.room_k, p).expect("hob");
    assert_eq!(
        (1.0 - 1.0 / other.hhv_over_lhv).to_bits(),
        base.latent_share.to_bits()
    );
    assert!(
        base.latent_share > 0.09 && base.latent_share < 0.11,
        "{}",
        base.latent_share
    );
    println!(
        "case=f1704-planted scaled_fields={n} by=1.37 predicted_scfm={:.3} unchanged=true \
         input_x1.2_scfm={:.3} latent_share={:.6}",
        base_cap.required_standard_m3_s / CFM_M3_S,
        hotter_cap.required_standard_m3_s / CFM_M3_S,
        base.latent_share
    );
}

#[test]
fn f1704_grade_requests_match_the_capture_model() {
    let dir = repo_root().join("data/kitchens/references/astm-f1704");
    let mut refs: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("references directory")
        .map(|e| e.expect("dir entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect();
    refs.sort();
    assert!(
        !refs.is_empty(),
        "no F1704 references under {}",
        dir.display()
    );
    // Request id -> whether the committed request matches the model.
    let mut graded: BTreeMap<String, bool> = BTreeMap::new();
    let mut stale = Vec::new();
    let mut product_ratios = Vec::new();
    for path in refs {
        let r = load_reference(&path);
        let (id, request) = build_request(&r);
        let rendered = json_text(&request);
        assert_wire_oem_clean(&rendered).expect("grade request must stay brand-free");
        let cap = rig_capture(&r.rig).expect("rig");
        let measured = r.runs[0].flow_scfm;
        let model_scfm = cap.required_standard_m3_s / CFM_M3_S;
        let product_scfm = footprint_scfm(&r);
        println!(
            "{id}: measured {measured} scfm, model {model_scfm:.1} scfm (plume {:.0} W, radiant \
             {:.0} W, room {:.2} K, overhang {:.1} mm, geometry factor {:.4})",
            r.rig.plume_w, r.rig.radiant_w, r.rig.room_k, cap.overhang_mm, cap.geometry_factor
        );
        println!(
            "case=f1704-rig rig={id} d_h_m={:.4} q_input_w={:.1} latent_share={:.5} \
             q_radiant_w={:.1} q_sensible_w={:.1} v84_scfm={model_scfm:.1} \
             measured_over_model={:.4} footprint_v84_scfm={product_scfm:.1} \
             measured_over_footprint={:.4} diag_exhaust_net_w={:.1} diag_heat_gain_w={:.1}",
            cap.hydraulic_diameter_m,
            r.input_w,
            r.latent_share,
            r.rig.radiant_w,
            r.rig.plume_w,
            measured / model_scfm,
            measured / product_scfm,
            r.exhaust_net_w,
            r.heat_gain_w
        );
        product_ratios.push(measured / product_scfm);
        let committed_path = dir.join("requests").join(format!("{id}.request.json"));
        let fresh = match kitchen_grade_pin::pin(&dir, &id, &rendered, |committed| {
            let mut diffs = Vec::new();
            same(&request, committed, "", &mut diffs);
            diffs
        }) {
            Ok(Some(diffs)) if diffs.is_empty() => true,
            Ok(Some(diffs)) => {
                stale.push(format!(
                    "{} no longer matches the model:\n{}",
                    committed_path.display(),
                    diffs.join("\n")
                ));
                false
            }
            Ok(None) => false,
            Err(e) => {
                stale.push(e);
                false
            }
        };
        if !fresh {
            println!("--- BEGIN {id}.request.json ---\n{rendered}--- END {id}.request.json ---");
        }
        graded.insert(id, fresh);
    }
    println!("F1704 requests: {graded:?}");
    // The capture flow's label quotes the measured / product-flow band; it must be these
    // appliances' band at one decimal.
    let round1 = |x: f64| (x * 10.0).round() / 10.0;
    let lo = product_ratios.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = product_ratios.iter().copied().fold(0.0, f64::max);
    println!("case=f1704-label-band lo={lo:.4} hi={hi:.4} label={MEASURED_CC_OVER_CAPTURE_FLOW:?}");
    assert_eq!(
        (round1(lo), round1(hi)),
        MEASURED_CC_OVER_CAPTURE_FLOW,
        "the capture flow's label must quote the graded appliances' band"
    );
    assert!(
        stale.is_empty(),
        "make these requests and their receipts again (the model's requests are printed above):\n{}",
        stale.join("\n\n")
    );
}

/// The pin test's comparison: a model request against a committed one, as `same` reports it.
fn compare(m: &J) -> impl FnOnce(&JsonValue) -> Vec<String> + '_ {
    move |committed| {
        let mut diffs = Vec::new();
        same(m, committed, "", &mut diffs);
        diffs
    }
}

/// The pin rule every grade test shares, on a scratch reference: a holdout whose request is not
/// committed fails, naming the file; a calibration scenario without one passes unpinned; a
/// committed request is compared, and a changed number is a difference.
#[test]
fn a_holdout_without_its_committed_request_fails_naming_the_file() {
    let reference = Path::new(env!("CARGO_TARGET_TMPDIR")).join("kitchen_grade_pin_reference");
    fs::create_dir_all(reference.join("manifests")).expect("scratch manifests directory");
    fs::create_dir_all(reference.join("requests")).expect("scratch requests directory");
    fs::write(
        reference.join("manifests").join("family.json"),
        "{\"schema\": \"frankensim-kitchen-holdout-manifest-v1\", \"scenarios\": [\
         {\"id\": \"cal\", \"partition\": \"calibration\"}, \
         {\"id\": \"held\", \"partition\": \"holdout\"}, \
         {\"id\": \"pinned\", \"partition\": \"holdout\"}]}",
    )
    .expect("scratch manifest");
    let model = o(vec![("x", J::N(1.5))]);
    let rendered = json_text(&model);
    fs::write(
        reference.join("requests").join("pinned.request.json"),
        &rendered,
    )
    .expect("scratch request");
    let missing = reference.join("requests").join("held.request.json");
    assert!(!missing.exists(), "nothing writes the held request");
    let err = kitchen_grade_pin::pin(&reference, "held", &rendered, compare(&model))
        .expect_err("a holdout without its committed request fails");
    println!("case=pin-missing-holdout error={err}");
    assert!(err.contains(&missing.display().to_string()), "{err}");
    assert_eq!(
        kitchen_grade_pin::pin(&reference, "cal", &rendered, compare(&model)),
        Ok(None)
    );
    assert_eq!(
        kitchen_grade_pin::pin(&reference, "pinned", &rendered, compare(&model)),
        Ok(Some(Vec::new()))
    );
    let moved = o(vec![("x", J::N(1.5 * (1.0 + 1.0e-6)))]);
    let diffs = kitchen_grade_pin::pin(&reference, "pinned", &json_text(&moved), compare(&moved))
        .expect("a committed request is read")
        .expect("and compared");
    assert_eq!(diffs.len(), 1, "{diffs:?}");
}
