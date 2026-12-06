//! End to end for cooling and hot holding (bead `frankensim-hzfis.14`): `frankensim kitchen-run`
//! on the commissary exemplar with a catering day's `operation.cooling`. Marinara and cooked rice
//! come off the line at 165 F into open 2 in and 3 in hotel pans, a lidded pan, a half sheet pan
//! and a pan cooled with an ice wand (not modelled), and cool in the commissary's walk-in cooler
//! (its `operation.cold_rooms` room), a 20-pan blast chiller in soft chill, a 5-pan one in hard
//! chill and an ice bath, against FDA Food Code 3-501.14 (135 F to 70 F within 2 h, to 41 F
//! within 6 h). Batches load the walk-in with leftovers and overload the small chiller; each
//! product gets a procedure card; an ASTM F2140 cabinet and a passive carrier hold lidded pans.
//!
//! Each case logs one line per product, container and device (case id, input blake3 digest,
//! stage-1 and total minutes at the worst point, pass, air peak), one per batch and holding case,
//! and its wall ms, so a failure is diagnosable from the log alone.

use std::collections::BTreeMap;
use std::f64::consts::FRAC_PI_2;
use std::ffi::OsStr;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use fs_blake3::hash_bytes;
use fs_cli::kitchen_run::KITCHEN_RUN_REQUEST_SCHEMA;
use fs_scenario::kitchen::{JsonValue, parse_canonical_json, write_canonical_json};

const COOLER: &str = "wi-cooler-comm-14x16";
/// 135 F, 70 F, 41 F and 165 F [K].
const F135_K: f64 = 330.372;
const F70_K: f64 = 294.261;
const F41_K: f64 = 278.15;
const F165_K: f64 = 347.039;
const INCH_M: f64 = 0.0254;
const DEVICES: [&str; 4] = ["walk-in", "blast-20", "blast-5", "ice-bath"];
const PRODUCTS: [&str; 2] = ["marinara", "rice"];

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
        JsonValue::Number(n) => *n,
        other => panic!("expected number, got {other:?}"),
    }
}

/// Minutes, or `None` for a temperature never reached.
fn mins(v: &JsonValue) -> Option<f64> {
    match v {
        JsonValue::Null => None,
        other => Some(num(other)),
    }
}

fn st(v: &JsonValue) -> &str {
    match v {
        JsonValue::String(s) => s,
        other => panic!("expected string, got {other:?}"),
    }
}

fn truth(v: &JsonValue) -> bool {
    match v {
        JsonValue::Bool(b) => *b,
        other => panic!("expected bool, got {other:?}"),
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

fn list(xs: &[f64]) -> JsonValue {
    JsonValue::Array(xs.iter().map(|x| n(*x)).collect())
}

fn facing_from_yaw(yaw: f64) -> &'static str {
    match ((yaw / FRAC_PI_2).round() as i64).rem_euclid(4) {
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

/// Hourly door openings: `spans` of `(from_h, to_h, openings per hour)`, later spans win.
fn openings(spans: &[(usize, usize, f64)]) -> JsonValue {
    JsonValue::Array(
        (0..24)
            .map(|h| {
                n(spans
                    .iter()
                    .rev()
                    .find(|(a, b, _)| h >= *a && h < *b)
                    .map_or(0.0, |x| x.2))
            })
            .collect(),
    )
}

/// The commissary's walk-in cooler, unstocked, on its roof condenser.
fn cold_rooms() -> JsonValue {
    let cooler = o(&[
        ("structure_heat_capacity_j_k", n(250_000.0)),
        ("still_air_h_w_m2_k", n(5.0)),
        ("hold_limit_k", n(278.15)),
        (
            "openings_by_hour",
            openings(&[
                (5, 6, 6.0),
                (6, 11, 24.0),
                (11, 14, 14.0),
                (14, 17, 18.0),
                (17, 20, 10.0),
                (20, 22, 4.0),
            ]),
        ),
        ("strip_curtain_transmission", n(0.2)),
        ("gasket_leak_area_m2", n(0.0015)),
        (
            "refrigeration",
            o(&[
                ("condenser", s("outdoor")),
                ("thermostat_band_k", n(1.5)),
                ("evaporator_fan_w", n(150.0)),
                ("condenser_fan_w", n(250.0)),
                (
                    "defrost",
                    o(&[
                        ("starts_h", list(&[2.0, 8.0, 14.0, 20.0])),
                        ("minutes", n(30.0)),
                        ("heater_w", n(0.0)),
                        ("heat_to_box_fraction", n(0.0)),
                    ]),
                ),
                (
                    "cycle",
                    o(&[
                        ("refrigerant", s("R448A")),
                        ("t_evap_k", n(266.15)),
                        ("suction_superheat_k", n(6.0)),
                        ("subcooling_k", n(4.0)),
                        ("ua_cond_w_k", n(550.0)),
                        ("swept_volume_m3_s", n(2.0e-3)),
                        ("eta_isentropic", n(0.68)),
                        ("eta_motor", n(0.88)),
                        ("clearance_ratio", n(0.045)),
                        ("condenser_fouling", n(0.0)),
                        ("shell_loss_fraction", n(0.5)),
                    ]),
                ),
            ]),
        ),
        ("products", JsonValue::Array(Vec::new())),
    ]);
    let climate = root().join("crates/fs-cli/tests/kitchen_vent/climate_two_season.csv");
    o(&[
        ("step_s", n(300.0)),
        ("outage_start_h", n(18.0)),
        ("outage_horizon_h", n(12.0)),
        (
            "climate",
            o(&[("csv", s(climate.to_str().expect("utf-8 path")))]),
        ),
        ("rooms", o(&[(COOLER, cooler)])),
    ])
}

fn product(id: &str, card: &str) -> JsonValue {
    o(&[
        ("id", s(id)),
        ("card", s(card)),
        ("family", s("plant-tissue")),
        ("n_cells", n(12.0)),
        ("t0_k", n(F165_K)),
    ])
}

/// A full-size polished stainless hotel pan with `food_in` inches of food in a pan `pan_in`
/// deep, lidded with `lid` air changes per hour.
fn hotel(id: &str, food_in: f64, pan_in: f64, lid: Option<f64>, wand: bool) -> JsonValue {
    let mut f = vec![
        ("id", s(id)),
        ("footprint_m", list(&[0.30, 0.50])),
        ("pan_depth_m", n(pan_in * INCH_M)),
        ("food_depth_m", n(food_in * INCH_M)),
        ("emissivity", n(0.17)),
    ];
    if let Some(ach) = lid {
        f.push(("lid", o(&[("exchanges_per_h", n(ach))])));
    }
    if wand {
        f.push(("ice_wand", JsonValue::Bool(true)));
    }
    o(&f)
}

fn containers() -> JsonValue {
    JsonValue::Array(vec![
        hotel("open-2in", 2.0, 2.5, None, false),
        hotel("open-3in", 3.0, 4.0, None, false),
        hotel("lid-2in", 2.0, 4.0, Some(0.5), false),
        o(&[
            ("id", s("sheet-0.75in")),
            ("footprint_m", list(&[0.33, 0.457])),
            ("pan_depth_m", n(1.0 * INCH_M)),
            ("food_depth_m", n(0.75 * INCH_M)),
            ("emissivity", n(0.09)),
        ]),
        hotel("wand-4in", 4.0, 6.0, None, true),
    ])
}

/// A blast chiller holding `slides` 12 x 20 in hotel pans.
fn chiller(
    id: &str,
    model: &str,
    setpoint_k: f64,
    ua: f64,
    c: f64,
    speed: f64,
    slides: f64,
) -> JsonValue {
    o(&[
        ("id", s(id)),
        ("kind", s("blast_chiller")),
        (
            "coil",
            o(&[
                ("surface", s("lumped-cooling-coil-blast-chiller")),
                ("model", s(model)),
            ]),
        ),
        ("setpoint_k", n(setpoint_k)),
        ("band_k", n(1.0)),
        ("cabinet_ua_w_k", n(ua)),
        ("heat_capacity_j_k", n(c)),
        ("air_rh", n(0.85)),
        ("air_speed_m_s", n(speed)),
        ("pan_positions", n(slides)),
    ])
}

fn devices(walk_in: bool) -> JsonValue {
    let mut d = Vec::new();
    if walk_in {
        d.push(o(&[
            ("id", s("walk-in")),
            ("kind", s("walk_in")),
            ("room_id", s(COOLER)),
            ("air_speed_m_s", n(0.5)),
        ]));
    }
    // A 20-pan roll-in's rack takes 20 full sheet pans, 40 hotel pans; a five-pan reach-in five.
    d.push(chiller(
        "blast-20",
        "blast_chiller_20pan",
        271.15,
        8.0,
        250_000.0,
        3.0,
        40.0,
    ));
    d.push(chiller(
        "blast-5",
        "blast_chiller_5pan",
        253.15,
        3.0,
        60_000.0,
        4.0,
        5.0,
    ));
    d.push(o(&[
        ("id", s("ice-bath")),
        ("kind", s("ice_bath")),
        ("ice_kg", n(4.2)),
        ("water_kg", n(3.8)),
        (
            "insert_m",
            JsonValue::Array(vec![n(12.0 * INCH_M), n(20.0 * INCH_M), n(4.0 * INCH_M)]),
        ),
        ("insert_emissivity", n(0.2)),
        ("air_speed_m_s", n(0.2)),
    ]));
    JsonValue::Array(d)
}

fn load(product: &str, container: &str, pans: f64) -> JsonValue {
    o(&[
        ("product", s(product)),
        ("container", s(container)),
        ("pans", n(pans)),
    ])
}

/// The ASTM F2140 1250 W, 20 ft^3 cabinet's box (23 x 25.5 x 58.5 in inside, 32.75 in wide
/// outside, 22 and 20 gauge stainless, glass-fiber insulation) at 160 F, and a passive carrier
/// preheated to 140 F.
fn holding() -> JsonValue {
    let cabinet = o(&[
        ("interior_m", list(&[0.5842, 0.6477, 1.4859])),
        ("wall_m", n(0.122_08)),
        ("liner_m", n(0.000_792)),
        ("skin_m", n(0.000_953)),
        ("insulation_k_w_m_k", n(0.04)),
        ("insulation_rho_kg_m3", n(105.0)),
        ("insulation_cp_j_kg_k", n(720.0)),
        ("fittings_j_k_m3", n(20_000.0)),
        ("doors", n(1.0)),
        ("door_m", list(&[0.5842, 1.4859])),
        ("door_edge_w_m_k", n(0.3)),
        ("element_w", n(1_200.0)),
        ("differential_k", n(1.0)),
        ("skin_emissivity", n(0.17)),
        ("pan_water_kg", n(0.0)),
        ("humidity_w", n(0.0)),
        ("seal_air_kg_s", n(0.0)),
        ("hold_k", n(344.261)),
    ]);
    let opening = |at_h: f64, for_s: f64| o(&[("at_h", n(at_h)), ("for_s", n(for_s))]);
    o(&[
        ("min_k", n(F135_K)),
        ("step_s", n(60.0)),
        (
            "holders",
            JsonValue::Array(vec![
                o(&[
                    ("id", s("cabinet")),
                    ("kind", s("cabinet")),
                    ("cabinet", cabinet),
                    ("setpoint_k", n(344.261)),
                    ("preheat_h", n(3.0)),
                    (
                        "door_openings",
                        JsonValue::Array(vec![
                            opening(0.5, 20.0),
                            opening(1.5, 20.0),
                            opening(2.5, 30.0),
                        ]),
                    ),
                    ("air_speed_m_s", n(0.5)),
                ]),
                o(&[
                    ("id", s("carrier")),
                    ("kind", s("carrier")),
                    ("interior_m", list(&[0.33, 0.53, 0.21])),
                    ("wall_r_m2_k_w", n(0.8)),
                    ("heat_capacity_j_k", n(4_000.0)),
                    ("exchanges_per_h", n(0.5)),
                    ("t0_k", n(333.15)),
                    ("air_speed_m_s", n(0.0)),
                ]),
            ]),
        ),
        (
            "cases",
            JsonValue::Array(vec![
                o(&[
                    ("product", s("marinara")),
                    ("container", s("lid-2in")),
                    ("holder", s("cabinet")),
                    ("pans", n(1.0)),
                    ("hold_h", n(4.0)),
                ]),
                o(&[
                    ("product", s("marinara")),
                    ("container", s("lid-2in")),
                    ("holder", s("carrier")),
                    ("pans", n(1.0)),
                    ("hold_h", n(4.0)),
                ]),
            ]),
        ),
    ])
}

fn rule() -> JsonValue {
    o(&[
        ("start_k", n(F135_K)),
        ("stage1_k", n(F70_K)),
        ("stage1_h", n(2.0)),
        ("end_k", n(F41_K)),
        ("total_h", n(6.0)),
    ])
}

fn cooling(full: bool) -> JsonValue {
    let mut f = vec![
        ("step_s", n(60.0)),
        ("horizon_h", n(10.0)),
        ("start_h", n(14.0)),
        ("food_emissivity", n(0.95)),
        ("rule", rule()),
    ];
    if full {
        f.push((
            "products",
            JsonValue::Array(vec![
                product("marinara", "sauce-marinara-tomato"),
                product("rice", "rice-long-grain-cooked"),
            ]),
        ));
        f.push(("containers", containers()));
        f.push(("devices", devices(true)));
        f.push((
            "batches",
            JsonValue::Array(vec![
                o(&[
                    ("id", s("leftovers-walk-in")),
                    ("device", s("walk-in")),
                    (
                        "loads",
                        JsonValue::Array(vec![
                            load("marinara", "open-2in", 4.0),
                            load("rice", "open-3in", 2.0),
                        ]),
                    ),
                ]),
                o(&[
                    ("id", s("rush-small-chiller")),
                    ("device", s("blast-5")),
                    (
                        "loads",
                        JsonValue::Array(vec![load("marinara", "open-2in", 24.0)]),
                    ),
                ]),
            ]),
        ));
        f.push(("holding", holding()));
    } else {
        f.push((
            "products",
            JsonValue::Array(vec![product("marinara", "sauce-marinara-tomato")]),
        ));
        f.push((
            "containers",
            JsonValue::Array(vec![hotel("open-2in", 2.0, 2.5, None, false)]),
        ));
        f.push(("devices", devices(true)));
    }
    o(&f)
}

fn door() -> JsonValue {
    o(&[
        ("openings_per_hour", n(14.0)),
        ("open_seconds", n(12.0)),
        ("door_width_m", n(0.965)),
        ("door_height_m", n(2.3)),
        ("curtain_transmission", n(1.0)),
        ("interior_rh", n(0.85)),
    ])
}

fn schedule() -> JsonValue {
    o(&[
        ("step_s", n(60.0)),
        ("room_k", n(295.15)),
        ("site_elevation_m", n(0.0)),
        (
            "day_types",
            o(&[
                ("weekday", o(&[("days_per_month", n(22.0))])),
                ("weekend", o(&[("days_per_month", n(8.0))])),
            ]),
        ),
    ])
}

/// The commissary request with `cooling`; `cold` adds the walk-in cooler's room.
fn request(cooling: JsonValue, cold: bool) -> String {
    let mut op = vec![
        ("schedule", schedule()),
        ("walk_in_doors", o(&[(COOLER, door())])),
        ("cooling", cooling),
    ];
    if cold {
        op.push(("cold_rooms", cold_rooms()));
    }
    let req = o(&[
        ("schema", s(KITCHEN_RUN_REQUEST_SCHEMA)),
        ("assembly", commissary()),
        ("operation", o(&op)),
    ]);
    write_canonical_json(&req).expect("encode request")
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

/// Run `kitchen-run` on `text` in a scratch directory named `case`: the exit code, combined
/// output, the report text (on success) and wall time.
fn kitchen_run(case: &str, text: &str) -> (Option<i32>, String, Option<String>, u128) {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("kitchen_cooling_{case}"));
    fs::create_dir_all(&dir).expect("mkdir");
    let (req, out) = (dir.join("request.json"), dir.join("out"));
    fs::write(&req, text).expect("write request");
    let started = Instant::now();
    let run = frankensim(&[OsStr::new("kitchen-run"), req.as_os_str(), out.as_os_str()]);
    let wall_ms = started.elapsed().as_millis();
    let output = format!(
        "{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let report = (run.status.code() == Some(0))
        .then(|| fs::read_to_string(out.join("kitchen_run.json")).expect("read report"));
    (run.status.code(), output, report, wall_ms)
}

fn run_row<'a>(
    report: &'a JsonValue,
    product: &str,
    container: &str,
    device: &str,
) -> &'a JsonValue {
    arr(at(report, &["cooling", "runs"]))
        .iter()
        .find(|r| {
            st(at(r, &["product"])) == product
                && st(at(r, &["container"])) == container
                && st(at(r, &["device"])) == device
        })
        .unwrap_or_else(|| panic!("no run {product}|{container}|{device}"))
}

/// The worst point's stage-1 minutes, a stage never reached counting as forever.
fn stage1(row: &JsonValue) -> f64 {
    mins(at(row, &["worst", "stage1_min"])).unwrap_or(f64::INFINITY)
}

fn total(row: &JsonValue) -> f64 {
    mins(at(row, &["worst", "total_min"])).unwrap_or(f64::INFINITY)
}

fn fmt(m: Option<f64>) -> String {
    m.map_or_else(|| "never".to_owned(), |x| format!("{x:.1}"))
}

fn flags(report: &JsonValue, code: &str) -> Vec<String> {
    arr(at(report, &["flags"]))
        .iter()
        .filter(|f| st(at(f, &["code"])) == code)
        .map(|f| st(at(f, &["subject"])).to_owned())
        .collect()
}

#[test]
#[allow(clippy::too_many_lines)]
fn catering_day_pans_chillers_and_holders() {
    let text = request(cooling(true), true);
    let (code, output, report, wall_ms) = kitchen_run("catering", &text);
    assert_eq!(code, Some(0), "kitchen-run failed:\n{output}");
    let report = parse_canonical_json(&report.expect("report")).expect("parse report");
    let digest = b3(&text);
    let runs = arr(at(&report, &["cooling", "runs"]));
    for r in runs {
        eprintln!(
            "cooling case=catering digest={digest} run={}|{}|{} core_stage1_min={} \
             worst_stage1_min={} worst_total_min={} pass={} air_peak_k={:.2}",
            st(at(r, &["product"])),
            st(at(r, &["container"])),
            st(at(r, &["device"])),
            fmt(mins(at(r, &["core", "stage1_min"]))),
            fmt(mins(at(r, &["worst", "stage1_min"]))),
            fmt(mins(at(r, &["worst", "total_min"]))),
            truth(at(r, &["passes"])),
            num(at(r, &["air_peak_k"])),
        );
        // The grade-envelope label (frankensim-jm0o9.2.5): the 2013 pan-cooling study graded
        // uncovered marinara 3 in deep in a walk-in refrigerator, a walk-in freezer and an ice
        // bath standing in the refrigerator. Only marinara in an open pan 2 or 3 in deep in this
        // 3 C walk-in is inside an envelope (the refrigerator reference's), and it carries that
        // reference's verdict alone; the rice, the lidded pan, the 0.75 in sheet, the blast
        // chillers and the ice bath standing in 22 C kitchen air are outside every envelope.
        let label = st(at(r, &["basis"]));
        let inside = st(at(r, &["product"])) == "marinara"
            && st(at(r, &["device"])) == "walk-in"
            && matches!(st(at(r, &["container"])), "open-2in" | "open-3in");
        if inside {
            assert_eq!(label, "graded (fpt-2013-pan-cooling: failed-null-baseline)");
        } else {
            assert!(
                label.starts_with("ungraded (outside every graded envelope: "),
                "{label}"
            );
        }
        eprintln!("cooling case=grade-envelope inside={inside} basis={label}");
    }
    // A run outside names what missed: the food, the lid.
    let rice = run_row(&report, "rice", "open-3in", "walk-in");
    assert!(
        st(at(rice, &["basis"])).contains("food_card rice-long-grain-cooked is not"),
        "{}",
        st(at(rice, &["basis"]))
    );
    let lidded = run_row(&report, "marinara", "lid-2in", "walk-in");
    assert!(
        st(at(lidded, &["basis"])).contains("covered yes is not no"),
        "{}",
        st(at(lidded, &["basis"]))
    );
    for b in arr(at(&report, &["cooling", "batches"])) {
        eprintln!(
            "cooling case=catering digest={digest} batch={} device={} food_kg={:.1} \
             air_rise_k={:.2} pass={}",
            st(at(b, &["batch_id"])),
            st(at(b, &["device"])),
            num(at(b, &["food_kg"])),
            num(at(b, &["air_rise_k"])),
            truth(at(b, &["passes"])),
        );
    }
    let holds = arr(at(&report, &["cooling", "holding", "runs"]));
    for h in holds {
        eprintln!(
            "cooling case=catering digest={digest} hold={}|{}|{} core_above_min={} \
             worst_above_min={} holder_low_k={:.2} pass={}",
            st(at(h, &["product"])),
            st(at(h, &["container"])),
            st(at(h, &["holder"])),
            fmt(mins(at(h, &["core_above_min"]))),
            fmt(mins(at(h, &["worst_above_min"]))),
            num(at(h, &["holder_low_k"])),
            truth(at(h, &["passes"])),
        );
    }
    for c in arr(at(&report, &["cooling", "procedure_cards"])) {
        for line in arr(at(c, &["lines"])) {
            eprintln!("cooling case=catering card: {}", st(line));
        }
    }
    eprintln!("cooling case=catering digest={digest} wall_ms={wall_ms}");

    // Every product, modelled container and device ran: the ice wand is reported, not run.
    assert_eq!(runs.len(), PRODUCTS.len() * 4 * DEVICES.len());
    let not_computed: Vec<&str> = arr(at(&report, &["cooling", "not_computed"]))
        .iter()
        .map(st)
        .collect();
    assert!(
        not_computed.iter().any(|x| x.contains("wand-4in")),
        "{not_computed:?}"
    );
    for p in PRODUCTS {
        for d in DEVICES {
            // A deeper pan cools slower.
            let (two, three) = (
                run_row(&report, p, "open-2in", d),
                run_row(&report, p, "open-3in", d),
            );
            assert!(stage1(two) < stage1(three), "{p} {d}: 2 in vs 3 in");
            // Stage two can fail to finish in both (the ice bath's 4.2 kg of ice takes 1.4 MJ,
            // less than a full pan gives up on its way to 41 F); when the shallow pan finishes,
            // the deep one finishes later or never.
            let (t2, t3) = (total(two), total(three));
            assert!(
                t2 < t3 || (t2.is_infinite() && t3.is_infinite()),
                "{p} {d}: 2 in vs 3 in total"
            );
            // A lid slows cooling.
            let lid = run_row(&report, p, "lid-2in", d);
            assert!(stage1(two) < stage1(lid), "{p} {d}: open vs lidded");
        }
        // An ice bath beats the walk-in.
        assert!(
            stage1(run_row(&report, p, "open-2in", "ice-bath"))
                < stage1(run_row(&report, p, "open-2in", "walk-in")),
            "{p}: ice bath vs walk-in"
        );
    }
    // One pan in the small chiller passes; two dozen at once outrun its coil (rated like the
    // five-pan units it stands for: about 20 kg pulled down in 90 min), warm its air, fail, and
    // are flagged as more pans than its five slides hold.
    let alone = run_row(&report, "marinara", "open-2in", "blast-5");
    assert!(truth(at(alone, &["passes"])));
    let rush = arr(at(&report, &["cooling", "batches"]))
        .iter()
        .find(|b| st(at(b, &["batch_id"])) == "rush-small-chiller")
        .expect("rush batch");
    for l in arr(at(rush, &["loads"])) {
        println!(
            "case=catering rush load worst_stage1_min={} worst_total_min={}",
            fmt(mins(at(l, &["worst", "stage1_min"]))),
            fmt(mins(at(l, &["worst", "total_min"]))),
        );
    }
    assert!(!truth(at(rush, &["passes"])));
    assert!(num(at(rush, &["air_rise_k"])) > num(at(alone, &["air_rise_k"])) + 10.0);
    assert!(
        flags(&report, "COOLING_BATCH_FAILS_TWO_STAGE_RULE")
            .contains(&"rush-small-chiller".to_owned())
    );
    assert!(!truth(at(rush, &["fits"])));
    assert!(
        flags(&report, "COOLING_BATCH_OVER_CAPACITY").contains(&"rush-small-chiller".to_owned())
    );
    // The walk-in with a 3 in pan fails the rule and is flagged.
    assert!(
        flags(&report, "COOLING_FAILS_TWO_STAGE_RULE")
            .contains(&"marinara|open-3in|walk-in".to_owned())
    );
    // A card per product: its rule line, then one line per device.
    let cards = arr(at(&report, &["cooling", "procedure_cards"]));
    assert_eq!(cards.len(), PRODUCTS.len());
    for c in cards {
        assert_eq!(arr(at(c, &["lines"])).len(), 1 + DEVICES.len());
    }
    // Holding: the cabinet keeps a lidded pan above 135 F through its four hours; the carrier
    // cools faster than the cabinet.
    assert_eq!(holds.len(), 2);
    let cabinet = holds
        .iter()
        .find(|h| st(at(h, &["holder"])) == "cabinet")
        .expect("cabinet");
    assert!(truth(at(cabinet, &["passes"])));
    let carrier = holds
        .iter()
        .find(|h| st(at(h, &["holder"])) == "carrier")
        .expect("carrier");
    assert!(num(at(carrier, &["holder_low_k"])) < num(at(cabinet, &["holder_low_k"])));
    // The F2140 grades are lent only inside their envelopes (frankensim-jm0o9.2.5): a passive
    // carrier has no input, so it is ungraded, naming the miss. The 1250 W dry cabinet can only
    // sit inside the 1650 W cabinet's envelopes (the 2192 W unit's start at 1460 W); its
    // holding draw falls inside them too, so it takes that unit's two verdicts, in GRADED order.
    let (cabinet_basis, carrier_basis) = (st(at(cabinet, &["basis"])), st(at(carrier, &["basis"])));
    eprintln!("cooling case=holding-basis cabinet={cabinet_basis} carrier={carrier_basis}");
    assert!(
        carrier_basis.starts_with("ungraded (outside every graded envelope: ")
            && carrier_basis.contains("input_w"),
        "{carrier_basis}"
    );
    assert_eq!(
        cabinet_basis,
        "graded (astm-f2140-idle-energy-rate: verified-loose-only; astm-f2140-preheat: outside)"
    );
    // The registry carries the cooling numbers.
    let metrics = arr(at(&report, &["metrics"]));
    assert!(metrics.iter().any(
        |m| st(at(m, &["path"])) == "cooling.runs[marinara|open-2in|walk-in].worst.stage1_min"
    ));
    assert!(
        metrics
            .iter()
            .any(|m| st(at(m, &["path"])) == "cooling.batches[rush-small-chiller].air_rise_k")
    );
}

#[test]
fn cooling_is_deterministic_and_a_missing_room_is_not_computed() {
    // No operation.cold_rooms: the walk-in is reported, the other devices run.
    let text = request(cooling(false), false);
    let (code, output, first, wall_ms) = kitchen_run("repeat-a", &text);
    assert_eq!(code, Some(0), "kitchen-run failed:\n{output}");
    let (code, output, second, _) = kitchen_run("repeat-b", &text);
    assert_eq!(code, Some(0), "kitchen-run failed:\n{output}");
    let (first, second) = (first.expect("first"), second.expect("second"));
    eprintln!(
        "cooling case=repeat digest={} report_b3={} wall_ms={wall_ms}",
        b3(&text),
        b3(&first)
    );
    assert_eq!(first, second, "two runs of one request differ");
    let report = parse_canonical_json(&first).expect("parse report");
    assert_eq!(
        arr(at(&report, &["cooling", "runs"])).len(),
        DEVICES.len() - 1
    );
    assert!(
        arr(at(&report, &["cooling", "not_computed"]))
            .iter()
            .any(|x| st(x).starts_with("cooling.devices[walk-in]")),
    );
}

#[test]
fn malformed_cooling_requests_are_refused() {
    let mut lidless = cooling(false);
    let JsonValue::Object(m) = &mut lidless else {
        panic!("object");
    };
    m.insert(
        "containers".to_owned(),
        JsonValue::Array(vec![hotel("full", 2.5, 2.5, Some(0.5), false)]),
    );
    let mut inverted = cooling(false);
    let JsonValue::Object(m) = &mut inverted else {
        panic!("object");
    };
    m.insert(
        "rule".to_owned(),
        o(&[
            ("start_k", n(F135_K)),
            ("stage1_k", n(F41_K)),
            ("stage1_h", n(2.0)),
            ("end_k", n(F70_K)),
            ("total_h", n(6.0)),
        ]),
    );
    for (case, body, expect) in [
        ("lid-without-gap", lidless, "a lid needs"),
        ("inverted-rule", inverted, "start_k > stage1_k > end_k"),
    ] {
        let text = request(body, false);
        let (code, output, _, wall_ms) = kitchen_run(case, &text);
        eprintln!(
            "cooling case={case} digest={} exit={code:?} wall_ms={wall_ms}",
            b3(&text)
        );
        assert_ne!(code, Some(0), "{case} should be refused");
        assert!(output.contains(expect), "{case}: {output}");
    }
}
