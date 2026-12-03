//! End to end for the electrification planner (bead `frankensim-hzfis.8`): `frankensim
//! kitchen-whatif` on the commissary exemplar kitchen, whose 24 ft hot line has a twin gas fryer,
//! a 48 in gas griddle and two six-burner gas ranges beside three roll-in combis. The base request
//! runs a production month (the ranges on the appliance-day engine's gas hob, everything else on
//! typed duties) priced at a time-of-use tariff, with the operator's emission factors, an 800 A
//! 208 V three-phase service, the hot-line hood's ventilation on the committed two-season climate
//! file and the cooks' heat map.
//!
//! Two options:
//! - **All-electric hot line:** the ranges become induction ranges whose input comes from the
//!   committed ASTM F1521 records of a gas open-top burner and an induction hob (production
//!   capacity per input), the fryer and griddle electric counterparts typed by the operator; the
//!   hood is held to a medium-duty listing instead of a heavy-duty one.
//! - **Induction ranges only.**
//!
//! Each option logs one line per appliance swapped and one line per changed number of the
//! service, circuits, gas, bill, carbon, ventilation and heat sections (before, after, delta,
//! unit), then a summary line (input digests, flags gained and cleared, wall ms).

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use fs_blake3::hash_bytes;
use fs_cli::kitchen_run::KITCHEN_RUN_REQUEST_SCHEMA;
use fs_cli::kitchen_whatif::{KITCHEN_CHANGES_SCHEMA, KITCHEN_WHATIF_FILE};
use fs_scenario::kitchen::{JsonValue, parse_canonical_json, write_canonical_json};

const HOOD: &str = "hood-hotline-24ft";
const KETTLE_HOOD: &str = "hood-kettle-12ft";
const LB_KG: f64 = 0.453_592_37;
const INCH_M: f64 = 0.0254;
const BTU_H_W: f64 = 1_055.055_852_62 / 3_600.0;
const HOUR: f64 = 3_600.0;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read_json(rel: &str) -> JsonValue {
    let text = fs::read_to_string(root().join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
    parse_canonical_json(&text).unwrap_or_else(|e| panic!("parse {rel}: {e}"))
}

fn obj(v: &JsonValue) -> &BTreeMap<String, JsonValue> {
    match v {
        JsonValue::Object(m) => m,
        other => panic!("expected object, got {other:?}"),
    }
}

fn obj_mut(v: &mut JsonValue) -> &mut BTreeMap<String, JsonValue> {
    match v {
        JsonValue::Object(m) => m,
        other => panic!("expected object, got {other:?}"),
    }
}

fn arr(v: &JsonValue) -> &[JsonValue] {
    match v {
        JsonValue::Array(a) => a,
        other => panic!("expected array, got {other:?}"),
    }
}

fn at<'a>(v: &'a JsonValue, path: &[&str]) -> &'a JsonValue {
    path.iter().fold(v, |cur, key| {
        obj(cur)
            .get(*key)
            .unwrap_or_else(|| panic!("missing {key} in {path:?}"))
    })
}

fn num(v: &JsonValue) -> f64 {
    match v {
        JsonValue::Number(x) => *x,
        other => panic!("expected number, got {other:?}"),
    }
}

fn opt(v: &JsonValue) -> Option<f64> {
    match v {
        JsonValue::Number(x) => Some(*x),
        _ => None,
    }
}

fn st(v: &JsonValue) -> &str {
    match v {
        JsonValue::String(s) => s,
        other => panic!("expected string, got {other:?}"),
    }
}

fn s(v: &str) -> JsonValue {
    JsonValue::String(v.to_owned())
}

fn n(v: f64) -> JsonValue {
    JsonValue::Number(v)
}

fn o(pairs: &[(&str, JsonValue)]) -> JsonValue {
    JsonValue::Object(
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), v.clone()))
            .collect(),
    )
}

fn pairs(items: &[(f64, f64)]) -> JsonValue {
    JsonValue::Array(
        items
            .iter()
            .map(|(a, b)| JsonValue::Array(vec![n(*a), n(*b)]))
            .collect(),
    )
}

/// Fahrenheit to kelvin.
fn f_k(f: f64) -> f64 {
    (f - 32.0) / 1.8 + 273.15
}

fn facing_from_yaw(yaw: f64) -> &'static str {
    match (yaw / std::f64::consts::FRAC_PI_2).round().rem_euclid(4.0) as i64 {
        0 => "-y",
        1 => "+x",
        2 => "+y",
        _ => "-x",
    }
}

/// The commissary exemplar assembly with `front_facing` from its scene3d poses.
fn commissary() -> JsonValue {
    let name = "commissary_catering_3200";
    let mut assembly = read_json(&format!(
        "assets/kitchens/exemplars/{name}/{name}.fsim.json"
    ));
    let scene = read_json(&format!(
        "assets/kitchens/exemplars/{name}/{name}.scene3d.v1.json"
    ));
    let yaw: BTreeMap<String, f64> = arr(at(&scene, &["fixtures"]))
        .iter()
        .map(|f| {
            (
                st(at(f, &["fixture_id"])).to_owned(),
                num(at(f, &["pose", "yaw_rad"])),
            )
        })
        .collect();
    let JsonValue::Array(fixtures) = obj_mut(&mut assembly)
        .get_mut("fixtures")
        .expect("fixtures")
    else {
        panic!("fixtures array");
    };
    for f in fixtures {
        let id = st(at(f, &["fixture_id"])).to_owned();
        obj_mut(f).insert("front_facing".to_owned(), s(facing_from_yaw(yaw[&id])));
    }
    assembly
}

/// A day of 900 s fractions: zero, with each `(from_h, to_h, fraction)` span laid over it (later
/// spans win).
fn duty(spans: &[(f64, f64, f64)]) -> JsonValue {
    JsonValue::Array(
        (0..96)
            .map(|i| {
                let h = f64::from(i) * 0.25;
                n(spans
                    .iter()
                    .rev()
                    .find(|(a, b, _)| h >= *a && h < *b)
                    .map_or(0.0, |x| x.2))
            })
            .collect(),
    )
}

/// A 20 qt aluminum stock pot with 20 lb of water (the ASTM F1521 vessel).
fn stock_pot() -> JsonValue {
    o(&[
        ("water_kg", n(20.0 * LB_KG)),
        ("vessel_kg", n(6.4 * LB_KG)),
        ("vessel_cp_j_kg_k", n(0.22 * 4_186.8)),
        ("diameter_m", n(13.0 * INCH_M)),
        ("height_m", n(9.0 * INCH_M)),
        ("emissivity", n(0.07)),
    ])
}

/// Refrigeration runs every day; the production line only on production days.
fn cold_duty() -> Vec<(&'static str, JsonValue)> {
    vec![
        ("walkin-cooler-14x16", duty(&[(0.0, 24.0, 0.45)])),
        ("walkin-freezer-10x14", duty(&[(0.0, 24.0, 0.55)])),
        ("icemachine-comm-1", duty(&[(0.0, 24.0, 0.4)])),
    ]
}

fn production_duty() -> JsonValue {
    let mut fixtures = cold_duty();
    let combi = duty(&[(5.5, 15.0, 0.35), (6.0, 8.0, 0.7)]);
    fixtures.extend([
        ("blast-chiller-15pan", duty(&[(13.0, 18.0, 0.8)])),
        (
            "fryer-twin-1",
            duty(&[(6.5, 14.5, 0.35), (10.5, 12.5, 0.7)]),
        ),
        ("griddle-48-1", duty(&[(6.5, 14.0, 0.3), (7.0, 9.0, 0.6)])),
        ("combi-rollin-1", combi.clone()),
        ("combi-rollin-2", combi.clone()),
        ("combi-rollin-3", combi),
        ("kettle-40gal-1", duty(&[(6.0, 13.0, 0.4)])),
        ("tilt-skillet-40gal-1", duty(&[(6.0, 13.0, 0.35)])),
        ("holding-cab-1", duty(&[(9.0, 16.0, 0.5)])),
        ("holding-cab-2", duty(&[(9.0, 16.0, 0.5)])),
        ("holding-cab-3", duty(&[(9.0, 16.0, 0.5)])),
        ("slicer-prep-1", duty(&[(6.0, 10.0, 0.2)])),
        ("slicer-prep-2", duty(&[(6.0, 10.0, 0.2)])),
        ("processor-prep-1", duty(&[(6.0, 10.0, 0.2)])),
        ("processor-prep-2", duty(&[(6.0, 10.0, 0.2)])),
        ("scale-staging-1", duty(&[(6.0, 16.0, 1.0)])),
        ("scale-staging-2", duty(&[(6.0, 16.0, 1.0)])),
        ("dishwasher-conveyor-1", duty(&[(13.0, 17.0, 0.6)])),
        ("booster-36kw-comm", duty(&[(13.0, 17.0, 0.5)])),
    ]);
    o(&[("step_s", n(900.0)), ("fixtures", o(&fixtures))])
}

/// A range's day: on from `from_h` to `to_h`, full fire to the boil, then simmer at `simmer`
/// from `simmer_h`.
fn range_day(from_h: f64, to_h: f64, simmer_h: f64, simmer: f64) -> JsonValue {
    o(&[
        ("on", pairs(&[(from_h * HOUR, to_h * HOUR)])),
        ("settings", pairs(&[(0.0, 1.0), (simmer_h * HOUR, simmer)])),
    ])
}

fn schedule() -> JsonValue {
    let range = || {
        o(&[
            ("kind", s("gas_hob")),
            ("units", n(6.0)),
            // 61,500 W of connected firing over six burners; a 500 Btu/h standing pilot each.
            ("input_hhv_w", n(61_500.0 / 6.0)),
            ("pilot_hhv_w", n(500.0 * BTU_H_W)),
            ("pot", stock_pot()),
        ])
    };
    o(&[
        ("step_s", n(60.0)),
        ("room_k", n(297.15)),
        ("site_elevation_m", n(0.0)),
        (
            "models",
            o(&[("range-6b-1", range()), ("range-6b-2", range())]),
        ),
        (
            "day_types",
            o(&[
                (
                    "production",
                    o(&[
                        ("days_per_month", n(22.0)),
                        (
                            "appliances",
                            // To the boil in about twenty minutes, then a simmer near 3,000
                            // Btu/h a burner, which holds the pot below the boil all day.
                            o(&[
                                ("range-6b-1", range_day(6.0, 15.0, 6.4, 0.085)),
                                ("range-6b-2", range_day(7.0, 14.0, 7.4, 0.1)),
                            ]),
                        ),
                        ("typed_duty", production_duty()),
                    ]),
                ),
                (
                    "closed",
                    o(&[
                        ("days_per_month", n(8.0)),
                        (
                            "typed_duty",
                            o(&[("step_s", n(900.0)), ("fixtures", o(&cold_duty()))]),
                        ),
                    ]),
                ),
            ]),
        ),
    ])
}

fn tariff() -> JsonValue {
    o(&[
        ("currency", s("USD")),
        ("fixed_per_month", n(45.0)),
        ("energy_per_kwh", n(0.11)),
        (
            "tou",
            JsonValue::Array(vec![o(&[
                ("name", s("on-peak")),
                ("from_h", n(16.0)),
                ("to_h", n(21.0)),
                ("per_kwh", n(0.24)),
                ("day_types", JsonValue::Array(vec![s("production")])),
            ])]),
        ),
        ("demand_per_kw_month", n(18.5)),
        ("gas_per_therm", n(1.35)),
    ])
}

/// Plume and radiant fractions of each typed appliance's input (request inputs for the test).
fn heat_release() -> JsonValue {
    let f = |plume: f64, radiant: f64| {
        o(&[
            ("plume_fraction", n(plume)),
            ("radiant_fraction", n(radiant)),
        ])
    };
    o(&[
        ("fryer-twin-1", f(0.45, 0.10)),
        ("griddle-48-1", f(0.50, 0.20)),
        ("combi-rollin-1", f(0.20, 0.05)),
        ("combi-rollin-2", f(0.20, 0.05)),
        ("combi-rollin-3", f(0.20, 0.05)),
        ("kettle-40gal-1", f(0.15, 0.05)),
        ("tilt-skillet-40gal-1", f(0.30, 0.10)),
        ("holding-cab-1", f(0.55, 0.25)),
        ("holding-cab-2", f(0.55, 0.25)),
        ("holding-cab-3", f(0.55, 0.25)),
    ])
}

/// The hot line's code floor: the listed hood's rated exhaust for its duty class.
fn code_floor(cfm: f64, duty: &str) -> JsonValue {
    o(&[
        ("listed_cfm", n(cfm)),
        (
            "basis",
            s(&format!(
                "hood listing rated exhaust for {duty}-duty appliances (test input)"
            )),
        ),
    ])
}

const LINE: [&str; 7] = [
    "fryer-twin-1",
    "griddle-48-1",
    "range-6b-1",
    "range-6b-2",
    "combi-rollin-1",
    "combi-rollin-2",
    "combi-rollin-3",
];

fn ventilation(climate: &Path) -> JsonValue {
    o(&[
        (
            "hoods",
            o(&[(
                HOOD,
                o(&[
                    ("code_floor", code_floor(6_000.0, "heavy")),
                    // The line's gas and power drops are fixed: every appliance keeps its place.
                    (
                        "fixed",
                        JsonValue::Array(LINE.iter().map(|id| s(id)).collect()),
                    ),
                    ("panel_options", JsonValue::Array(vec![n(1.0)])),
                ]),
            )]),
        ),
        (
            "climate",
            o(&[("csv", s(climate.to_str().expect("utf-8 path")))]),
        ),
        (
            "tempering",
            o(&[
                (
                    "heating",
                    o(&[
                        ("setpoint_k", n(f_k(65.0))),
                        ("fuel", s("gas")),
                        ("efficiency", n(0.8)),
                    ]),
                ),
                (
                    "cooling",
                    o(&[
                        ("setpoint_k", n(f_k(75.0))),
                        ("max_rh", n(0.55)),
                        ("cop", n(3.2)),
                    ]),
                ),
            ]),
        ),
        (
            "fans",
            o(&[
                ("exhaust_static_pa", n(373.6)),
                ("exhaust_efficiency", n(0.5)),
                ("supply_static_pa", n(249.1)),
                ("supply_efficiency", n(0.55)),
            ]),
        ),
    ])
}

/// Standing positions [m]: a cook half a metre out from the fryer, griddle, ranges and combis,
/// and one at a prep table across the room.
fn heat() -> JsonValue {
    let at_line = |x: f64, y: f64| o(&[("x_m", n(x)), ("y_m", n(y)), ("air_speed_m_s", n(0.25))]);
    o(&[
        (
            "stations",
            o(&[
                ("fry", at_line(13.9, 6.12)),
                ("grill", at_line(13.9, 7.03)),
                ("range", at_line(13.85, 8.69)),
                ("combi", at_line(13.85, 11.18)),
                ("prep", o(&[("x_m", n(5.4)), ("y_m", n(11.2))])),
            ]),
        ),
        ("room_air_speed_m_s", n(0.15)),
        (
            "shift",
            o(&[
                ("from_h", n(5.5)),
                ("to_h", n(16.0)),
                // Eight cooks at ASHRAE's heavy-work gains (185 W sensible, 285 W latent each)
                // and about 1 W per square foot of lighting over the 297 m2 kitchen.
                ("people_sensible_w", n(1_480.0)),
                ("people_latent_w", n(2_280.0)),
                ("lighting_w", n(3_200.0)),
            ]),
        ),
        (
            "transfer_air",
            o(&[("air_k", n(f_k(75.0))), ("rh", n(0.5))]),
        ),
        (
            "thresholds",
            o(&[
                ("scope_k", n(f_k(82.0))),
                ("control_k", n(f_k(87.0))),
                ("radiant_control_k", n(f_k(82.0))),
                ("radiant_excess_k", n(5.0 / 1.8)),
                (
                    "basis",
                    s(
                        "California Title 8 section 3396, indoor heat illness prevention (request input)",
                    ),
                ),
            ]),
        ),
    ])
}

fn request(climate: &Path) -> String {
    let hood_op = || o(&[("crossdraft_m_s", n(0.25)), ("side_panel_fraction", n(0.0))]);
    let op = o(&[
        ("schedule", schedule()),
        ("tariff", tariff()),
        // The operator's factors: their utility's grid mix, and the EPA's 5.3 kg per therm.
        (
            "carbon",
            o(&[("kg_co2_per_kwh", n(0.37)), ("kg_co2_per_therm", n(5.3))]),
        ),
        // The building's 800 A, 208Y/120 V service; HVAC, lighting and the make-up-air and
        // exhaust fans are 90 kW of its calculated load.
        (
            "service",
            o(&[
                ("rating_a", n(800.0)),
                ("voltage_v", n(208.0)),
                ("phases", n(3.0)),
                ("other_demand_w", n(90_000.0)),
            ]),
        ),
        ("heat_release", heat_release()),
        ("hoods", o(&[(HOOD, hood_op()), (KETTLE_HOOD, hood_op())])),
        ("ventilation", ventilation(climate)),
        ("heat", heat()),
    ]);
    let req = o(&[
        ("schema", s(KITCHEN_RUN_REQUEST_SCHEMA)),
        ("assembly", commissary()),
        ("operation", op),
    ]);
    write_canonical_json(&req).expect("encode request")
}

const F1521_GAS: &str = "astm-f1521/f1521-gas-open-top-28k";
const F1521_INDUCTION: &str = "astm-f1521/f1521-induction-hob-2p6kw";

/// An induction range: each burner's input from the F1521 pair, a 3 K control band, and the
/// F1521 induction test's 20 qt stainless stock pot in place of the aluminum one.
fn induction_range() -> JsonValue {
    o(&[
        ("heating_source", s("InductionCoil")),
        ("archetype_id", s("NSF-RANGE-INDUCTION-6Z")),
        (
            "references",
            o(&[("gas", s(F1521_GAS)), ("electric", s(F1521_INDUCTION))]),
        ),
        ("band_k", n(3.0)),
        (
            "pot",
            o(&[
                ("water_kg", n(20.0 * LB_KG)),
                ("vessel_kg", n(8.46 * LB_KG)),
                ("vessel_cp_j_kg_k", n(0.11 * 4_186.8)),
                ("diameter_m", n(12.63 * INCH_M)),
                ("height_m", n(7.5 * INCH_M)),
                ("emissivity", n(0.17)),
            ]),
        ),
    ])
}

fn electrify(fixtures: &[(&str, JsonValue)]) -> JsonValue {
    o(&[
        ("op", s("electrify")),
        ("voltage_v", n(208.0)),
        ("phases", n(3.0)),
        ("fixtures", o(fixtures)),
    ])
}

fn changes() -> JsonValue {
    let typed = |archetype: &str, w: f64, plume: f64, radiant: f64| {
        o(&[
            ("heating_source", s("ElectricResistance")),
            ("archetype_id", s(archetype)),
            ("rated_power_w", n(w)),
            (
                "heat_release",
                o(&[
                    ("plume_fraction", n(plume)),
                    ("radiant_fraction", n(radiant)),
                ]),
            ),
        ])
    };
    let all = electrify(&[
        ("range-6b-1", induction_range()),
        ("range-6b-2", induction_range()),
        // Two 12 kW vats and a 19 kW griddle: the operator's chosen counterparts.
        (
            "fryer-twin-1",
            typed("NSF-FRYER-ELEC-TWIN-50LB", 24_000.0, 0.35, 0.10),
        ),
        (
            "griddle-48-1",
            typed("NSF-GRIDDLE-ELEC-48", 19_000.0, 0.40, 0.25),
        ),
    ]);
    let medium_duty = o(&[
        ("op", s("set_operation")),
        (
            "patch",
            o(&[(
                "ventilation",
                o(&[(
                    "hoods",
                    o(&[(HOOD, o(&[("code_floor", code_floor(4_800.0, "medium"))]))]),
                )]),
            )]),
        ),
    ]);
    let option =
        |name: &str, ops: Vec<JsonValue>| o(&[("name", s(name)), ("ops", JsonValue::Array(ops))]);
    o(&[
        ("schema", s(KITCHEN_CHANGES_SCHEMA)),
        ("objective", o(&[("metric", s("bill.month.total_cost"))])),
        (
            "options",
            JsonValue::Array(vec![
                option("All-electric hot line", vec![all, medium_duty]),
                option(
                    "Induction ranges only",
                    vec![electrify(&[
                        ("range-6b-1", induction_range()),
                        ("range-6b-2", induction_range()),
                    ])],
                ),
            ]),
        ),
    ])
}

fn frankensim(args: &[&OsStr]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .args(args)
        .output()
        .expect("run frankensim")
}

fn b3(text: &str) -> String {
    hash_bytes(text.as_bytes()).to_string()[..12].to_owned()
}

/// The analyses an electrification moves.
const LOGGED: [&str; 7] = [
    "service",
    "circuits",
    "gas_headers",
    "bill.month",
    "bill.carbon",
    "ventilation",
    "heat",
];

fn change<'a>(option: &'a JsonValue, path: &str) -> Option<&'a JsonValue> {
    arr(at(option, &["metric_changes"]))
        .iter()
        .find(|c| st(at(c, &["path"])) == path)
}

fn flags(option: &JsonValue, key: &str) -> Vec<String> {
    arr(at(option, &[key]))
        .iter()
        .map(|f| format!("{}:{}", st(at(f, &["code"])), st(at(f, &["subject"]))))
        .collect()
}

#[test]
#[allow(clippy::too_many_lines)]
fn electrifying_the_commissary_hot_line_moves_service_bill_hood_heat_and_carbon() {
    let climate = root().join("crates/fs-cli/tests/kitchen_vent/climate_two_season.csv");
    let text = request(&climate);
    let set_text = write_canonical_json(&changes()).expect("encode changes");
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("kitchen_electrify");
    fs::create_dir_all(&dir).expect("mkdir");
    let (req, set, out) = (
        dir.join("request.json"),
        dir.join("changes.json"),
        dir.join("out"),
    );
    fs::write(&req, &text).expect("write request");
    fs::write(&set, &set_text).expect("write changes");
    let started = Instant::now();
    let run = frankensim(&[
        OsStr::new("kitchen-whatif"),
        req.as_os_str(),
        set.as_os_str(),
        out.as_os_str(),
    ]);
    let wall_ms = started.elapsed().as_millis();
    assert!(
        run.status.success(),
        "{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let json = parse_canonical_json(
        &fs::read_to_string(out.join(KITCHEN_WHATIF_FILE)).expect("read whatif"),
    )
    .expect("parse whatif");
    let html = fs::read_to_string(out.join("report.html")).expect("read html");
    assert!(html.contains("<h3>Electrified</h3>"), "the swaps are shown");
    let mut by_name = BTreeMap::new();
    for option in arr(at(&json, &["options"])) {
        let name = st(at(option, &["name"])).to_owned();
        for row in arr(at(option, &["electrified"])) {
            println!(
                "case=commissary-electrify option={name:?} swap={} gas_input_w={} input_w={} \
                 circuit={} breaker_a={} model={} basis={:?}",
                st(at(row, &["fixture_id"])),
                num(at(row, &["gas_input_w"])),
                num(at(row, &["input_w"])),
                st(at(row, &["circuit", "circuit_id"])),
                num(at(row, &["circuit", "breaker_amps"])),
                match at(row, &["model"]) {
                    JsonValue::String(m) => m.as_str(),
                    _ => "none",
                },
                st(at(row, &["input_basis"])),
            );
        }
        for c in arr(at(option, &["metric_changes"])) {
            let path = st(at(c, &["path"]));
            if LOGGED.iter().any(|a| path.starts_with(a)) {
                println!(
                    "case=commissary-electrify option={name:?} path={path} before={:?} \
                     after={:?} delta={:?} unit={} direction={}",
                    opt(at(c, &["before"])),
                    opt(at(c, &["after"])),
                    opt(at(c, &["delta"])),
                    st(at(c, &["unit"])),
                    st(at(c, &["direction"])),
                );
            }
        }
        println!(
            "case=commissary-electrify option={name:?} input_b3={} changes_b3={} rank={} \
             flags_gained={:?} flags_cleared={:?} wall_ms={wall_ms}",
            b3(&text),
            b3(&set_text),
            num(at(option, &["rank"])),
            flags(option, "flags_gained"),
            flags(option, "flags_cleared"),
        );
        by_name.insert(name, option.clone());
    }

    let all = &by_name["All-electric hot line"];
    let rows = arr(at(all, &["electrified"]));
    let ids: Vec<&str> = rows.iter().map(|r| st(at(r, &["fixture_id"]))).collect();
    assert_eq!(
        ids,
        ["fryer-twin-1", "griddle-48-1", "range-6b-1", "range-6b-2"]
    );
    // Each range's induction counterpart has the burners' production capacity: 93.9 lb/h at
    // 29,296 Btu/h against 59.0 lb/h at 2.71 kW, half the input.
    let ratio = (93.9 / (29_296.0 * BTU_H_W)) / (59.0 / 2_710.0);
    for r in &rows[2..] {
        assert!((num(at(r, &["input_w"])) - (61_500.0 * ratio).round()).abs() < 0.5);
        let basis = st(at(r, &["input_basis"]));
        assert!(
            basis.contains("ASTM F1521-22")
                && basis.contains("501324020.02-R0")
                && basis.contains("501325013.12-R0"),
            "{basis}"
        );
        assert_eq!(st(at(r, &["model"])), "gas_hob to induction_hob");
        // About 30.9 kW at 208 V three-phase: 110 A.
        assert!((num(at(r, &["circuit", "breaker_amps"])) - 110.0).abs() < 1e-9);
    }
    for r in &rows[..2] {
        assert!(st(at(r, &["input_basis"])).starts_with("typed"));
    }
    // Service: the demand grows past the 800 A service.
    let demand = change(all, "service.demand_w").expect("service demand changed");
    assert!(opt(at(demand, &["delta"])).is_some_and(|d| d > 0.0));
    assert!(
        flags(all, "flags_gained").contains(&"SERVICE_CAPACITY_EXCEEDED:service".to_owned()),
        "{:?}",
        flags(all, "flags_gained")
    );
    // Gas eliminated: every gas appliance and pilot is gone.
    let gas = change(all, "bill.month.gas_therm").expect("gas changed");
    assert!(opt(at(gas, &["before"])).is_some_and(|b| b > 0.0));
    assert!(opt(at(gas, &["after"])).is_some_and(|a| a.abs() < 1e-9));
    let peak = change(all, "bill.month.peak_15min_kw").expect("peak changed");
    assert!(opt(at(peak, &["delta"])).is_some_and(|d| d > 0.0));
    assert!(
        change(all, "bill.month.total_cost").is_some(),
        "bill changed"
    );
    assert!(
        change(all, "bill.carbon.total_kg_per_month").is_some(),
        "carbon changed"
    );
    let moved = |prefix: &str| {
        arr(at(all, &["metric_changes"]))
            .iter()
            .filter(|c| st(at(c, &["path"])).starts_with(prefix))
            .count()
    };
    assert!(moved("ventilation") > 0, "the hood's exhaust and its cost");
    assert!(moved("heat[") > 0, "the cooks' heat");

    // Induction ranges only: gas remains for the fryer and griddle.
    let ranges = &by_name["Induction ranges only"];
    assert_eq!(arr(at(ranges, &["electrified"])).len(), 2);
    let gas = change(ranges, "bill.month.gas_therm").expect("gas changed");
    assert!(opt(at(gas, &["after"])).is_some_and(|a| a > 0.0));
}
