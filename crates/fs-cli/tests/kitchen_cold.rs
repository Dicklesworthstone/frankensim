//! End to end for cold rooms (bead `frankensim-hzfis.9`): `frankensim kitchen-run` on the
//! commissary exemplar's walk-in cooler and walk-in freezer and its ice machine. The request
//! stocks the cooler with raw poultry, ground beef, cheddar, carrots and salmon and the freezer
//! with fries, patties, wings and shrimp; gives each room its hourly door openings, a strip
//! curtain option, a gasket leak, and a Peng-Robinson refrigeration cycle on a roof condenser;
//! gives the ice machine a remote condenser; and prices the days on a time-of-use tariff with
//! the committed synthetic two-season climate file `tests/kitchen_vent/climate_two_season.csv`.
//!
//! Each case logs one line per room (case id, input blake3 digest, hold minutes, kWh and cost a
//! day, curtain saving, summer capacity, flags, wall ms) so a failure is diagnosable from the
//! log alone.
//!
//! The cold-room watch (bead `frankensim-hzfis.10`): `frankensim kitchen-coldwatch` on the same
//! request's cooler, reading temperature logs simulated by `kitchen_coldwatch::synthetic_log` (a
//! model with product mass, an on/off thermostat, coil drip, random door openings, day-to-day
//! weather and a 0.1 F logger, unlike the watch's): a compressor losing 40 % of its capacity, a
//! clean month with dropped rows, blank cells and a clock set back an hour, a season with a
//! gasket failing on day 60, a log too short to learn from, and refusals. Each case logs one
//! line per day (envelope and capacity against the learned room, alarms) and its wall ms.

use std::collections::BTreeMap;
use std::f64::consts::FRAC_PI_2;
use std::ffi::OsStr;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use fs_blake3::hash_bytes;
use fs_cli::kitchen_coldwatch::{
    Faults, KITCHEN_COLDWATCH_REQUEST_SCHEMA, SyntheticRoom, synthetic_log,
};
use fs_cli::kitchen_run::KITCHEN_RUN_REQUEST_SCHEMA;
use fs_scenario::kitchen::{JsonValue, parse_canonical_json, write_canonical_json};

const COOLER: &str = "wi-cooler-comm-14x16";
const FREEZER: &str = "wi-freezer-comm-10x14";
const ICE: &str = "icemachine-comm-1";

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

/// A minute count, or `None` for a temperature that held through the horizon.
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

/// Yaw in the scene3d contract: 0 faces -y, +pi/2 faces +x, pi faces +y.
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

fn slab(thickness_m: f64, area_m2: f64) -> JsonValue {
    o(&[
        ("shape", s("slab")),
        ("thickness_m", n(thickness_m)),
        ("area_m2", n(area_m2)),
        ("both_faces", JsonValue::Bool(true)),
    ])
}

fn cylinder(radius_m: f64, length_m: f64) -> JsonValue {
    o(&[
        ("shape", s("cylinder")),
        ("radius_m", n(radius_m)),
        ("length_m", n(length_m)),
    ])
}

/// One product class: `packaging` is the packaging's resistance [m^2 K/W], `None` unpackaged.
fn product(
    class: &str,
    (card, family, geometry): (&str, &str, JsonValue),
    mass_kg: f64,
    value_per_kg: f64,
    packaging: Option<f64>,
) -> JsonValue {
    let mut fields = vec![
        ("class", s(class)),
        (
            "food",
            o(&[
                ("card", s(card)),
                ("family", s(family)),
                ("geometry", geometry),
                ("n_cells", n(6.0)),
            ]),
        ),
        ("mass_kg", n(mass_kg)),
        ("value_per_kg", n(value_per_kg)),
        ("packaged", JsonValue::Bool(packaging.is_some())),
    ];
    if let Some(r) = packaging {
        fields.push(("packaging_r_m2_k_w", n(r)));
    }
    o(&fields)
}

fn cooler_products() -> JsonValue {
    JsonValue::Array(vec![
        product(
            "raw poultry",
            ("chicken-breast-skinless", "muscle", slab(0.08, 0.03)),
            180.0,
            6.6,
            Some(0.2),
        ),
        product(
            "ground beef",
            ("beef-ground-80-20-patty", "muscle", cylinder(0.05, 0.4)),
            90.0,
            9.9,
            Some(0.01),
        ),
        product(
            "cheddar",
            ("cheese-cheddar-aged", "plant-tissue", slab(0.18, 0.1)),
            80.0,
            11.0,
            Some(0.01),
        ),
        product(
            "carrots",
            ("carrot-raw", "plant-tissue", cylinder(0.015, 0.18)),
            60.0,
            1.8,
            None,
        ),
        product(
            "salmon",
            ("salmon-atlantic-fillet", "muscle", slab(0.03, 0.04)),
            40.0,
            22.0,
            Some(0.01),
        ),
    ])
}

fn freezer_products() -> JsonValue {
    JsonValue::Array(vec![
        product(
            "fries",
            (
                "potato-fry-shoestring-frozen",
                "plant-tissue",
                slab(0.1, 0.12),
            ),
            200.0,
            2.6,
            Some(0.2),
        ),
        product(
            "patties",
            ("beef-ground-80-20-patty", "muscle", slab(0.08, 0.1)),
            150.0,
            9.0,
            Some(0.2),
        ),
        product(
            "wings",
            ("chicken-wing-whole", "muscle", slab(0.1, 0.12)),
            120.0,
            7.7,
            Some(0.2),
        ),
        product(
            "shrimp",
            ("shrimp-raw-peeled", "muscle", slab(0.05, 0.06)),
            45.0,
            19.8,
            Some(0.05),
        ),
    ])
}

/// A Peng-Robinson cycle on R-448A.
fn cycle(t_evap_k: f64, swept_m3_s: f64, eta_isentropic: f64) -> JsonValue {
    o(&[
        ("refrigerant", s("R448A")),
        ("t_evap_k", n(t_evap_k)),
        ("suction_superheat_k", n(6.0)),
        ("subcooling_k", n(4.0)),
        ("ua_cond_w_k", n(550.0)),
        ("swept_volume_m3_s", n(swept_m3_s)),
        ("eta_isentropic", n(eta_isentropic)),
        ("eta_motor", n(0.88)),
        ("clearance_ratio", n(0.045)),
        ("condenser_fouling", n(0.0)),
        ("shell_loss_fraction", n(0.5)),
    ])
}

fn rooms(products: bool) -> JsonValue {
    let stock = |p: JsonValue| {
        if products {
            p
        } else {
            JsonValue::Array(Vec::new())
        }
    };
    o(&[
        (
            COOLER,
            o(&[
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
                        ("cycle", cycle(266.15, 2.0e-3, 0.68)),
                    ]),
                ),
                ("products", stock(cooler_products())),
            ]),
        ),
        (
            FREEZER,
            o(&[
                ("structure_heat_capacity_j_k", n(170_000.0)),
                ("still_air_h_w_m2_k", n(5.0)),
                ("hold_limit_k", n(278.15)),
                (
                    "openings_by_hour",
                    openings(&[(6, 11, 8.0), (11, 14, 4.0), (14, 17, 6.0), (17, 20, 3.0)]),
                ),
                ("strip_curtain_transmission", n(0.2)),
                ("gasket_leak_area_m2", n(0.0015)),
                (
                    "refrigeration",
                    o(&[
                        ("condenser", s("outdoor")),
                        ("thermostat_band_k", n(1.5)),
                        ("evaporator_fan_w", n(180.0)),
                        ("condenser_fan_w", n(250.0)),
                        (
                            "defrost",
                            o(&[
                                ("starts_h", list(&[1.0, 7.0, 13.0, 19.0])),
                                ("minutes", n(25.0)),
                                ("heater_w", n(2_400.0)),
                                ("heat_to_box_fraction", n(0.4)),
                            ]),
                        ),
                        ("cycle", cycle(245.15, 5.5e-3, 0.65)),
                    ]),
                ),
                ("products", stock(freezer_products())),
            ]),
        ),
    ])
}

fn ice_machine() -> JsonValue {
    o(&[
        ("fixture_id", s(ICE)),
        (
            "cycle",
            o(&[
                ("refrigerant", s("R404A")),
                ("t_evap_k", n(258.15)),
                ("suction_superheat_k", n(6.0)),
                ("subcooling_k", n(4.0)),
                ("ua_cond_w_k", n(210.0)),
                ("swept_volume_m3_s", n(1.15e-3)),
                ("eta_isentropic", n(0.72)),
                ("eta_motor", n(0.88)),
                ("clearance_ratio", n(0.045)),
                ("condenser_fouling", n(0.0)),
            ]),
        ),
        ("t_ice_bin_k", n(268.15)),
        ("bin_capacity_kg", n(250.0)),
        ("condenser", s("outdoor")),
        ("rating_air_k", n(294.261)),
        ("rating_water_k", n(283.15)),
        ("summer_water_k", n(297.039)),
    ])
}

fn door(
    width_m: f64,
    openings_per_hour: f64,
    open_seconds: f64,
    curtain: f64,
    rh: f64,
) -> JsonValue {
    o(&[
        ("openings_per_hour", n(openings_per_hour)),
        ("open_seconds", n(open_seconds)),
        ("door_width_m", n(width_m)),
        ("door_height_m", n(2.3)),
        ("curtain_transmission", n(curtain)),
        ("interior_rh", n(rh)),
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
                ("day_types", JsonValue::Array(vec![s("weekday")])),
            ])]),
        ),
        ("demand_per_kw_month", n(18.5)),
        ("gas_per_therm", n(1.35)),
    ])
}

/// The commissary request. `cold` is the `operation.cold_rooms` block; `freezer_door` keeps or
/// drops the freezer's `walk_in_doors` entry; `priced` adds the tariff.
fn request(cold: JsonValue, freezer_door: bool, priced: bool) -> String {
    let mut doors = vec![(COOLER, door(0.965, 14.0, 12.0, 1.0, 0.85))];
    if freezer_door {
        doors.push((FREEZER, door(0.965, 5.0, 10.0, 0.25, 0.9)));
    }
    let mut op = vec![
        ("schedule", schedule()),
        ("walk_in_doors", o(&doors)),
        ("cold_rooms", cold),
    ];
    if priced {
        op.push(("tariff", tariff()));
    }
    let req = o(&[
        ("schema", s(KITCHEN_RUN_REQUEST_SCHEMA)),
        ("assembly", commissary()),
        ("operation", o(&op)),
    ]);
    write_canonical_json(&req).expect("encode request")
}

fn climate() -> JsonValue {
    let path = root().join("crates/fs-cli/tests/kitchen_vent/climate_two_season.csv");
    o(&[("csv", s(path.to_str().expect("utf-8 path")))])
}

fn cold(step_s: f64, horizon_h: f64, rooms: JsonValue, day_type: bool) -> JsonValue {
    let mut fields = vec![
        ("step_s", n(step_s)),
        ("outage_start_h", n(18.0)),
        ("outage_horizon_h", n(horizon_h)),
        ("climate", climate()),
        ("rooms", rooms),
    ];
    if day_type {
        fields.push(("day_type", s("weekday")));
    }
    o(&fields)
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
/// output, the report (on success) and wall time.
fn kitchen_run(case: &str, text: &str) -> (Option<i32>, String, Option<JsonValue>, u128) {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("kitchen_cold_{case}"));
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
    let report = (run.status.code() == Some(0)).then(|| {
        let body = fs::read_to_string(out.join("kitchen_run.json")).expect("read report");
        parse_canonical_json(&body).expect("parse report")
    });
    (run.status.code(), output, report, wall_ms)
}

fn room<'a>(report: &'a JsonValue, id: &str) -> &'a JsonValue {
    arr(at(report, &["cold_rooms", "rooms"]))
        .iter()
        .find(|r| st(at(r, &["room_id"])) == id)
        .unwrap_or_else(|| panic!("no cold room {id}"))
}

fn day<'a>(room: &'a JsonValue, variant: &str) -> &'a JsonValue {
    arr(at(room, &["door_discipline", "days"]))
        .iter()
        .find(|d| st(at(d, &["variant"])) == variant)
        .unwrap_or_else(|| panic!("no day {variant}"))
}

fn flags_of(report: &JsonValue, subject: &str) -> Vec<String> {
    arr(at(report, &["flags"]))
        .iter()
        .filter(|f| st(at(f, &["subject"])) == subject)
        .map(|f| st(at(f, &["code"])).to_owned())
        .collect()
}

fn fmt(m: Option<f64>) -> String {
    m.map_or_else(|| "held".to_owned(), |x| format!("{x:.1}"))
}

#[test]
#[allow(clippy::too_many_lines)]
fn commissary_walk_ins_hold_their_product_price_their_doors_and_meet_summer() {
    let mut cold_rooms = cold(300.0, 24.0, rooms(true), true);
    obj_mut(&mut cold_rooms).insert("ice_machine".to_owned(), ice_machine());
    let text = request(cold_rooms, true, true);
    let (code, output, report, wall_ms) = kitchen_run("commissary", &text);
    assert_eq!(code, Some(0), "kitchen-run failed:\n{output}");
    let report = report.expect("report");
    let digest = b3(&text);
    for id in [COOLER, FREEZER] {
        let r = room(&report, id);
        assert!(
            matches!(at(r, &["computed"]), JsonValue::Bool(true)),
            "{id} not computed"
        );
        assert!(st(at(r, &["basis"])).contains("Peng-Robinson"));
        let shut = at(r, &["outage", "door_shut"]);
        let planned = at(r, &["outage", "planned_openings"]);
        for scenario in [shut, planned] {
            let closure = num(at(scenario, &["energy_closure"]));
            assert!(closure < 1e-3, "{id}: outage energy closure {closure}");
        }
        // Openings only add heat: nothing crosses sooner with the door shut.
        let later = |a: Option<f64>, b: Option<f64>| match (a, b) {
            (Some(a), Some(b)) => a >= b - 1e-6,
            (None, _) => true,
            (Some(_), None) => false,
        };
        assert!(later(
            mins(at(shut, &["air_min"])),
            mins(at(planned, &["air_min"]))
        ));
        for (ps, pp) in arr(at(shut, &["products"]))
            .iter()
            .zip(arr(at(planned, &["products"])))
        {
            assert!(
                later(mins(at(ps, &["core_min"])), mins(at(pp, &["core_min"]))),
                "{id}"
            );
            // A load warms from outside in: its warmest point crosses no later than its core.
            let (warm, core) = (mins(at(pp, &["warmest_min"])), mins(at(pp, &["core_min"])));
            assert!(later(core, warm), "{id}: warmest after core");
        }
        let triage: Vec<(String, Option<f64>, f64)> = arr(at(r, &["outage", "triage"]))
            .iter()
            .map(|t| {
                (
                    st(at(t, &["class"])).to_owned(),
                    mins(at(t, &["core_min"])),
                    num(at(t, &["value"])),
                )
            })
            .collect();
        for w in triage.windows(2) {
            let key = |x: Option<f64>| x.unwrap_or(f64::INFINITY);
            let in_order = match key(w[0].1).total_cmp(&key(w[1].1)) {
                std::cmp::Ordering::Less => true,
                std::cmp::Ordering::Equal => w[0].2 >= w[1].2,
                std::cmp::Ordering::Greater => false,
            };
            assert!(in_order, "{id}: triage out of order {triage:?}");
        }
        let kwh = |v: &str| num(at(day(r, v), &["kwh"]));
        assert!(num(at(day(r, "doors_shut"), &["door_kwh"])).abs() < 1e-9);
        assert!(kwh("doors_shut") < kwh("with_strip_curtain"), "{id}");
        assert!(kwh("with_strip_curtain") < kwh("without_curtain"), "{id}");
        assert!(kwh("as_planned") < kwh("gasket_leak"), "{id}");
        let saved = num(at(r, &["door_discipline", "curtain_saved_per_year"]));
        assert!(saved > 0.0, "{id}: curtain saving {saved}");
        let summer = at(r, &["summer"]);
        let capacity = num(at(summer, &["capacity_w"]));
        assert!(capacity > 0.0 && num(at(summer, &["cop"])) > 0.0);
        let first = &triage[0];
        println!(
            "case=commissary room={id} inputs_blake3={digest} hold_air_min shut={} planned={} \
             first_to_move={}:{} value={:.0} kwh_per_day={:.2} cost_per_day={:.2} \
             door_kwh_per_day={:.2} curtain_saved_per_year={saved:.0} gasket_leak_per_year={:.0} \
             box_peak_k={:.2} summer_capacity_w={capacity:.0} vs_rated={:.2} hours_to_carry_day={:.1} \
             flags={:?} wall_ms={wall_ms}",
            fmt(mins(at(shut, &["air_min"]))),
            fmt(mins(at(planned, &["air_min"]))),
            first.0,
            fmt(first.1),
            first.2,
            kwh("as_planned"),
            num(at(day(r, "as_planned"), &["cost"])),
            num(at(day(r, "as_planned"), &["door_kwh"])),
            num(at(r, &["door_discipline", "gasket_leak_cost_per_year"])),
            num(at(day(r, "as_planned"), &["box_peak_k"])),
            num(at(summer, &["capacity_vs_rated"])),
            num(at(summer, &["hours_to_carry_day"])),
            flags_of(&report, id),
        );
        for (p, t) in arr(at(planned, &["products"]))
            .iter()
            .zip(arr(at(shut, &["products"])))
        {
            println!(
                "case=commissary room={id} class={} core_min planned={} shut={} warmest_min={}",
                st(at(p, &["class"])),
                fmt(mins(at(p, &["core_min"]))),
                fmt(mins(at(t, &["core_min"]))),
                fmt(mins(at(p, &["warmest_min"]))),
            );
        }
    }
    // The cooler's poultry and salmon cross 41 F within the day; a 37 F room has 4 F of margin.
    let cooler = room(&report, COOLER);
    assert!(mins(at(cooler, &["outage", "door_shut", "air_min"])).is_some());
    let ice = at(&report, &["cold_rooms", "ice_machine"]);
    let rated = num(at(ice, &["rating", "harvest_kg_per_day"]));
    let hot = num(at(ice, &["summer", "harvest_kg_per_day"]));
    let derating = num(at(ice, &["summer", "derating"]));
    println!(
        "case=commissary ice={ICE} inputs_blake3={digest} rating_kg_per_day={rated:.1} \
         ({:.0} lb) summer_kg_per_day={hot:.1} ({:.0} lb) derating={derating:.3} \
         summer_air_k={:.2} bin_fill_h={:.1}",
        num(at(ice, &["rating", "harvest_lb_per_day"])),
        num(at(ice, &["summer", "harvest_lb_per_day"])),
        num(at(ice, &["summer", "air_k"])),
        num(at(ice, &["summer", "bin_fill_h"])),
    );
    assert!(hot < rated && (0.0..1.0).contains(&derating));
    let metrics = arr(at(&report, &["metrics"]));
    assert!(metrics.iter().any(|m| {
        st(at(m, &["path"]))
            == format!("cold_rooms.rooms[{COOLER}].door_discipline[as_planned].kwh")
    }));
}

#[test]
fn missing_inputs_are_named_and_bad_ones_refused() {
    let blast = o(&[
        ("structure_heat_capacity_j_k", n(20_000.0)),
        ("still_air_h_w_m2_k", n(5.0)),
        ("hold_limit_k", n(278.15)),
        ("openings_by_hour", openings(&[(6, 18, 6.0)])),
        ("strip_curtain_transmission", n(1.0)),
        ("gasket_leak_area_m2", n(0.0005)),
        (
            "refrigeration",
            o(&[
                ("condenser", s("kitchen")),
                ("thermostat_band_k", n(1.5)),
                ("evaporator_fan_w", n(60.0)),
                ("condenser_fan_w", n(80.0)),
                (
                    "defrost",
                    o(&[
                        ("starts_h", list(&[3.0])),
                        ("minutes", n(20.0)),
                        ("heater_w", n(0.0)),
                        ("heat_to_box_fraction", n(0.0)),
                    ]),
                ),
                ("rated_cop", n(1.8)),
            ]),
        ),
        ("products", JsonValue::Array(Vec::new())),
    ]);
    let mut rs = rooms(false);
    obj_mut(&mut rs).insert("blast-chiller-15pan".to_owned(), blast);
    let text = request(cold(300.0, 1.0, rs, true), false, true);
    let (code, output, report, wall_ms) = kitchen_run("missing", &text);
    assert_eq!(code, Some(0), "kitchen-run failed:\n{output}");
    let report = report.expect("report");
    for (id, needs) in [
        (FREEZER, "operation.walk_in_doors.wi-freezer-comm-10x14"),
        ("blast-chiller-15pan", ".box"),
    ] {
        let r = room(&report, id);
        let reason = st(at(r, &["reason"]));
        assert!(
            matches!(at(r, &["computed"]), JsonValue::Bool(false)),
            "{id}"
        );
        assert!(reason.contains(needs), "{id}: {reason}");
        println!(
            "case=missing room={id} inputs_blake3={} computed=false reason={reason:?} \
             wall_ms={wall_ms}",
            b3(&text)
        );
    }
    let not_computed: Vec<&str> = arr(at(&report, &["cold_rooms", "not_computed"]))
        .iter()
        .map(st)
        .collect();
    assert!(
        not_computed
            .iter()
            .any(|x| x.contains("blast-chiller-15pan"))
    );
    for (case, text, needle) in [
        (
            "no-day-type",
            request(cold(300.0, 1.0, rooms(false), false), true, true),
            "day_type is required",
        ),
        (
            "step-too-long",
            request(cold(3_600.0, 1.0, rooms(true), true), true, true),
            "too long",
        ),
    ] {
        let (code, output, _, wall_ms) = kitchen_run(case, &text);
        assert_ne!(code, Some(0), "{case} should refuse");
        assert!(output.contains(needle), "{case}: {output}");
        println!(
            "case={case} inputs_blake3={} exit={code:?} flags=refused wall_ms={wall_ms}",
            b3(&text)
        );
    }
}

#[test]
fn frosting_requires_a_refrigerant_cycle_and_a_resolved_defrost_window() {
    let fixture =
        read_json("crates/fs-cli/tests/kitchen_wasm_parity/commissary_frost_3200.request.json");
    for (case, rated, needle) in [
        ("frost-rated", true, "needs a refrigeration cycle"),
        ("frost-grid", false, "aligned defrost windows"),
    ] {
        let mut input = fixture.clone();
        let mut r = &mut input;
        for key in ["operation", "cold_rooms", "rooms", FREEZER, "refrigeration"] {
            r = obj_mut(r).get_mut(key).expect("freezer refrigeration");
        }
        if rated {
            obj_mut(r).remove("cycle");
            obj_mut(r).insert("rated_cop".into(), n(2.0));
        } else {
            let d = obj_mut(r).get_mut("defrost").expect("defrost");
            obj_mut(d).insert("minutes".into(), n(25.5));
        }
        let (exit, output, _, _) =
            kitchen_run(case, &write_canonical_json(&input).expect("request"));
        assert_ne!(exit, Some(0));
        assert!(output.contains(needle), "{output}");
    }
}

#[test]
fn a_request_without_cold_rooms_has_no_cold_section() {
    let with = request(cold(300.0, 1.0, rooms(false), true), true, true);
    let mut without = parse_canonical_json(&with).expect("parse");
    obj_mut(
        obj_mut(&mut without)
            .get_mut("operation")
            .expect("operation"),
    )
    .remove("cold_rooms");
    let text = write_canonical_json(&without).expect("encode");
    let (code, output, report, wall_ms) = kitchen_run("without", &text);
    assert_eq!(code, Some(0), "kitchen-run failed:\n{output}");
    let report = report.expect("report");
    assert!(!obj(&report).contains_key("cold_rooms"));
    assert!(
        !arr(at(&report, &["metrics"]))
            .iter()
            .any(|m| st(at(m, &["path"])).starts_with("cold_rooms"))
    );
    println!(
        "case=without inputs_blake3={} cold_rooms=absent wall_ms={wall_ms}",
        b3(&text)
    );
}

// ---------------------------------------------------------------------------------------------
// Cold-room watch
// ---------------------------------------------------------------------------------------------

/// The watch block for `room`: the synthetic log's columns, `learn_days` days to learn.
fn watch_block(room: &str, learn_days: f64) -> JsonValue {
    o(&[
        ("room", s(room)),
        (
            "log",
            o(&[
                ("timestamp_column", s("time")),
                ("temperature_column", s("box_f")),
                ("unit", s("F")),
                ("door_column", s("door")),
                ("compressor_amps_column", s("amps")),
                ("compressor_on_amps", n(2.0)),
                ("outdoor_column", s("outdoor_f")),
            ]),
        ),
        ("learn_days", n(learn_days)),
        ("alarm_sigma", n(4.0)),
        ("alarm_days", n(3.0)),
        ("min_intervals_per_day", n(10.0)),
    ])
}

/// The commissary request priced on the tariff, as a watch request with `watch` (none when
/// `None`).
fn watch_request(watch: Option<JsonValue>) -> String {
    let text = request(cold(300.0, 1.0, rooms(false), true), true, true);
    let mut req = parse_canonical_json(&text).expect("parse");
    let m = obj_mut(&mut req);
    m.insert("schema".to_owned(), s(KITCHEN_COLDWATCH_REQUEST_SCHEMA));
    if let Some(w) = watch {
        m.insert("coldwatch".to_owned(), w);
    }
    write_canonical_json(&req).expect("encode request")
}

/// A synthetic log of the walk-in cooler from 2026-06-01 for `days` with `faults`.
fn cooler_log(days: u32, faults: &Faults) -> String {
    let room = SyntheticRoom::walk_in_cooler("2026-06-01T00:00:00Z", days);
    synthetic_log(&room, faults, 7).expect("synthetic log")
}

type Watched = (Option<i32>, String, Option<(JsonValue, String)>, u128);

/// Run `kitchen-coldwatch` on `text` and `log` in a scratch directory named `case`: the exit
/// code, combined output, the report and card (on success) and wall time.
fn coldwatch(case: &str, text: &str, log: &str) -> Watched {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("kitchen_coldwatch_{case}"));
    fs::create_dir_all(&dir).expect("mkdir");
    let (req, csv, out) = (
        dir.join("request.json"),
        dir.join("log.csv"),
        dir.join("out"),
    );
    fs::write(&req, text).expect("write request");
    fs::write(&csv, log).expect("write log");
    let started = Instant::now();
    let run = frankensim(&[
        OsStr::new("kitchen-coldwatch"),
        req.as_os_str(),
        csv.as_os_str(),
        out.as_os_str(),
    ]);
    let wall_ms = started.elapsed().as_millis();
    let output = format!(
        "{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let report = (run.status.code() == Some(0)).then(|| {
        let body = fs::read_to_string(out.join("kitchen_coldwatch.json")).expect("read report");
        let html = fs::read_to_string(out.join("report.html")).expect("read card");
        (parse_canonical_json(&body).expect("parse report"), html)
    });
    (run.status.code(), output, report, wall_ms)
}

fn opt(v: Option<&JsonValue>) -> String {
    match v {
        Some(JsonValue::Number(x)) => format!("{x:.3}"),
        _ => "-".to_owned(),
    }
}

/// Log one line per day and return the alarms as (parameter, since, change, fault).
fn days_and_alarms(case: &str, report: &JsonValue) -> Vec<(String, String, f64, bool)> {
    for d in arr(at(report, &["days"])) {
        let m = obj(d);
        let vs = |k: &str| opt(m.get(k).map(|p| at(p, &["vs_learned"])));
        let alarms: Vec<&str> = m
            .get("alarms")
            .map_or(Vec::new(), |a| arr(a).iter().map(st).collect());
        println!(
            "case={case} date={} readings={} envelope_ua_w_k={} intervals={} capacity_fraction={} \
             events={} learning={} envelope_vs_learned={} capacity_vs_learned={} alarms={alarms:?}",
            st(at(d, &["date"])),
            num(at(d, &["readings"])),
            opt(m.get("envelope_ua_w_k")),
            num(at(d, &["envelope_intervals"])),
            opt(m.get("capacity_fraction")),
            num(at(d, &["capacity_events"])),
            matches!(at(d, &["learning"]), JsonValue::Bool(true)),
            vs("envelope"),
            vs("capacity"),
        );
    }
    arr(at(report, &["alarms"]))
        .iter()
        .map(|a| {
            (
                st(at(a, &["parameter"])).to_owned(),
                st(at(a, &["since"])).to_owned(),
                num(at(a, &["change"])),
                matches!(at(a, &["fault"]), JsonValue::Bool(true)),
            )
        })
        .collect()
}

fn summary(case: &str, text: &str, report: &JsonValue, wall_ms: u128) {
    let log = at(report, &["log"]);
    let drift = obj(report).get("drift");
    let d = |k: &str| opt(drift.and_then(|d| obj(d).get(k)));
    println!(
        "case={case} inputs_blake3={} rows={} unreadable={} gaps={} clock_went_back={} \
         envelope_intervals={} capacity_events={} model_ua_w_k={:.2} learned_ua_w_k={} \
         learned_capacity={} extra_kwh_per_week={} extra_cost_per_week={} gap_cm2={} \
         planned_peak_k={} wall_ms={wall_ms}",
        b3(text),
        num(at(log, &["rows"])),
        num(at(log, &["unreadable_rows"])),
        num(at(log, &["gaps"])),
        num(at(log, &["clock_went_back"])),
        num(at(log, &["envelope_intervals"])),
        num(at(log, &["capacity_events"])),
        num(at(report, &["model", "envelope_ua_w_k"])),
        opt(obj(at(report, &["learned"])).get("envelope_ua_w_k")),
        opt(obj(at(report, &["learned"])).get("capacity_fraction")),
        d("extra_kwh_per_week"),
        d("extra_cost_per_week"),
        d("gasket_gap_equivalent_cm2"),
        d("planned_day_peak_k"),
    );
}

#[test]
fn coldwatch_names_a_failing_compressor_and_prices_it() {
    let faults = Faults {
        capacity: Some((10, 0.6)),
        ..Faults::default()
    };
    let text = watch_request(Some(watch_block(COOLER, 7.0)));
    let (code, output, report, wall_ms) = coldwatch("capacity", &text, &cooler_log(30, &faults));
    assert_eq!(code, Some(0), "kitchen-coldwatch failed:\n{output}");
    let (report, html) = report.expect("report");
    let alarms = days_and_alarms("capacity", &report);
    summary("capacity", &text, &report, wall_ms);
    assert_eq!(alarms.len(), 1, "{alarms:?}");
    let (what, since, change, fault) = &alarms[0];
    assert!(what == "capacity" && *fault && *change < -0.2, "{alarms:?}");
    assert!(
        ["2026-06-11", "2026-06-12", "2026-06-13"].contains(&since.as_str()),
        "capacity alarm since {since}"
    );
    // The log learns the envelope the truth has.
    let learned = num(at(&report, &["learned", "envelope_ua_w_k"]));
    assert!((learned / 13.27 - 1.0).abs() < 0.2, "learned UA {learned}");
    let drift = at(&report, &["drift"]);
    assert!(num(at(drift, &["capacity_vs_learned"])) < 0.8);
    assert!(num(at(drift, &["extra_kwh_per_week"])) > 0.0);
    assert!(num(at(drift, &["extra_cost_per_week"])) > 0.0);
    assert_eq!(st(at(drift, &["currency"])), "USD");
    assert!(html.contains("Capacity down") && html.contains("iced evaporator coil"));
    assert!(
        output.contains("alarm: capacity down") && output.contains("iced evaporator coil"),
        "{output}"
    );
}

#[test]
fn coldwatch_stays_quiet_on_a_clean_room_with_a_patchy_log() {
    let faults = Faults {
        drop_one_in: Some(10),
        blank_one_in: Some(50),
        clock_back_day: Some(15),
        ..Faults::default()
    };
    let text = watch_request(Some(watch_block(COOLER, 7.0)));
    let (code, output, report, wall_ms) = coldwatch("patchy", &text, &cooler_log(30, &faults));
    assert_eq!(code, Some(0), "kitchen-coldwatch failed:\n{output}");
    let (report, html) = report.expect("report");
    let alarms = days_and_alarms("patchy", &report);
    summary("patchy", &text, &report, wall_ms);
    assert!(alarms.is_empty(), "{alarms:?}");
    let log = at(&report, &["log"]);
    assert!(num(at(log, &["unreadable_rows"])) > 0.0 && num(at(log, &["gaps"])) > 0.0);
    assert!((num(at(log, &["clock_went_back"])) - 1.0).abs() < 1e-9);
    assert!(html.contains("No drift"));
}

#[test]
fn coldwatch_reads_a_season_and_finds_the_gasket_inside_its_budget() {
    let faults = Faults {
        envelope: Some((60, 1.5)),
        ..Faults::default()
    };
    let text = watch_request(Some(watch_block(COOLER, 7.0)));
    let (code, output, report, wall_ms) = coldwatch("season", &text, &cooler_log(90, &faults));
    assert_eq!(code, Some(0), "kitchen-coldwatch failed:\n{output}");
    let (report, html) = report.expect("report");
    let alarms = days_and_alarms("season", &report);
    summary("season", &text, &report, wall_ms);
    assert_eq!(alarms.len(), 1, "{alarms:?}");
    let (what, since, change, fault) = &alarms[0];
    assert!(what == "envelope" && *fault && *change > 0.2, "{alarms:?}");
    assert!(
        ["2026-07-31", "2026-08-01", "2026-08-02"].contains(&since.as_str()),
        "envelope alarm since {since}"
    );
    assert!(num(at(&report, &["drift", "gasket_gap_equivalent_cm2"])) > 0.0);
    assert!(html.contains("Heat leak up"));
    // A season of five-minute readings is a nightly job, not a batch one: under 30 s from a
    // release build. A debug build runs the room model ten to twenty times slower.
    let budget_ms = if cfg!(debug_assertions) {
        300_000
    } else {
        30_000
    };
    assert!(wall_ms < budget_ms, "wall {wall_ms} ms of {budget_ms} ms");
}

#[test]
fn coldwatch_says_what_it_still_needs_and_refuses_what_it_cannot_read() {
    let text = watch_request(Some(watch_block(COOLER, 7.0)));
    let (code, output, report, wall_ms) =
        coldwatch("short", &text, &cooler_log(4, &Faults::default()));
    assert_eq!(code, Some(0), "kitchen-coldwatch failed:\n{output}");
    let (report, html) = report.expect("report");
    let not_computed: Vec<&str> = arr(at(&report, &["not_computed"])).iter().map(st).collect();
    assert!(
        not_computed.iter().any(|x| x.contains("needs 7 days")),
        "{not_computed:?}"
    );
    assert!(matches!(at(&report, &["learned"]), JsonValue::Null));
    assert!(html.contains("Still learning") && html.contains("needs 7 days"));
    assert!(
        output.contains("0 alarm(s)") && output.contains("not computed: tracking: needs 7 days"),
        "{output}"
    );
    println!(
        "case=short inputs_blake3={} learned=null not_computed={not_computed:?} wall_ms={wall_ms}",
        b3(&text)
    );
    let mut no_column = watch_block(COOLER, 7.0);
    obj_mut(obj_mut(&mut no_column).get_mut("log").expect("log"))
        .insert("temperature_column".to_owned(), s("box_c"));
    let log = cooler_log(2, &Faults::default());
    for (case, text, needle) in [
        (
            "no-watch",
            watch_request(None),
            "request.coldwatch is required",
        ),
        (
            "no-room",
            watch_request(Some(watch_block("wi-cooler-other", 7.0))),
            "has no room wi-cooler-other",
        ),
        (
            "learn-days",
            watch_request(Some(watch_block(COOLER, 2.0))),
            "coldwatch.learn_days must be",
        ),
        (
            "no-column",
            watch_request(Some(no_column)),
            "no column \"box_c\"",
        ),
    ] {
        let (code, output, _, wall_ms) = coldwatch(case, &text, &log);
        assert_ne!(code, Some(0), "{case} should refuse");
        assert!(output.contains(needle), "{case}: {output}");
        println!(
            "case={case} inputs_blake3={} exit={code:?} flags=refused wall_ms={wall_ms}",
            b3(&text)
        );
    }
}
