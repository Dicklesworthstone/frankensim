//! End to end for fryer oil life (bead `frankensim-hzfis.12`): `frankensim kitchen-run` with an
//! `operation.oil` block on the mall exemplar kitchen, its gas twin fryer swapped for an electric
//! twin of two 17 kW 50-lb vats on its own 125 A three-phase circuit. Every fryer day is the
//! appliance-day engine's, frozen shoestring fries going into oil whose vat ages it at every
//! step's temperature.
//!
//! Two schedules:
//! - **Mall:** five weekdays (10:30-21:00, a basket every 6 minutes over lunch and dinner) and two
//!   heavier weekend days, topped up to the fill line at every close, unfiltered, with the setback
//!   advisor asked about a 250 F setback in idle gaps of 30 minutes or more. The kitchen-whatif
//!   then screens nightly filtering and topping up only half the shortfall.
//! - **Catering:** one vat, closed Monday and Tuesday, a light prep day and three evening events
//!   of back-to-back baskets, topped up and filtered every night.
//!
//! Each case logs one line (case id, input blake3 digest, headline numbers, flags, wall ms), one
//! line per day of the oil's life (TPM at open and close, uptake, fresh oil bought and its cost)
//! and one per setback alternative and what-if option.

use std::collections::BTreeMap;
use std::f64::consts::FRAC_PI_2;
use std::ffi::OsStr;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use fs_blake3::hash_bytes;
use fs_cli::kitchen_run::KITCHEN_RUN_REQUEST_SCHEMA;
use fs_multiphase::OilCardV1;
use fs_scenario::kitchen::{JsonValue, parse_canonical_json, write_canonical_json};

const FRYER: &str = "fryer-twin-1";
const INCH_M: f64 = 0.0254;
const HOUR: f64 = 3_600.0;
const FRESH_TPM_PCT: f64 = 4.0;
const DISCARD_TPM_PCT: f64 = 24.0;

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

fn opt_num(v: &JsonValue) -> Option<f64> {
    match v {
        JsonValue::Number(n) => Some(*n),
        JsonValue::Null => None,
        other => panic!("expected number or null, got {other:?}"),
    }
}

fn st(v: &JsonValue) -> &str {
    match v {
        JsonValue::String(s) => s,
        other => panic!("expected string, got {other:?}"),
    }
}

fn flag(v: &JsonValue) -> bool {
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

fn f_k(f: f64) -> f64 {
    (f - 32.0) / 1.8 + 273.15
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

/// The mall exemplar with `front_facing` from its scene3d poses and the twin fryer electric on a
/// 125 A three-phase 208 V circuit of its own (34 kW draws 94 A).
fn mall() -> JsonValue {
    let name = "mall_qsr_400";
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
    let a = obj_mut(&mut assembly);
    let Some(JsonValue::Array(circuits)) = a.get_mut("circuits") else {
        panic!("circuits array");
    };
    circuits.push(o(&[
        ("breaker_amps", n(125.0)),
        ("circuit_id", s("ckt-fryer-3ph-125a")),
        ("phases", n(3.0)),
        ("voltage_v", n(208.0)),
    ]));
    let Some(JsonValue::Array(fixtures)) = a.get_mut("fixtures") else {
        panic!("fixtures array");
    };
    for f in fixtures {
        let id = st(at(f, &["fixture_id"])).to_owned();
        let m = obj_mut(f);
        m.insert("front_facing".to_owned(), s(facing_from_yaw(yaw[&id])));
        if id == FRYER {
            m.insert("heating_source".to_owned(), s("ElectricResistance"));
            m.insert("gas_header_id".to_owned(), JsonValue::Null);
            m.insert("circuit_id".to_owned(), s("ckt-fryer-3ph-125a"));
            m.insert("rated_power_w".to_owned(), n(34_000.0));
        }
    }
    assembly
}

/// `units` electric 50-lb vats of 17 kW at 208 V, 14 x 18 in, at 350 F.
fn fryer_model(units: f64) -> JsonValue {
    o(&[
        ("kind", s("fryer")),
        ("units", n(units)),
        ("oil", s("canola-refined")),
        ("rated_w", n(17_000.0)),
        ("element_rated_v", n(208.0)),
        ("supply_v", n(208.0)),
        ("active_oil_kg", n(17.9)),
        ("coldzone_oil_kg", n(4.78)),
        ("vat_width_m", n(14.0 * INCH_M)),
        ("vat_depth_m", n(18.0 * INCH_M)),
        ("vat_height_m", n(7.5 * INCH_M)),
        ("setpoint_k", n(f_k(350.0))),
        ("frypot_sheet_m", n(0.0781 * INCH_M)),
        ("thermostat_differential_k", n(4.0 / 1.8)),
        ("sensor_tau_s", n(20.0)),
    ])
}

/// A 1.5 lb basket of frozen 1/4 in shoestring fries for three minutes, every `every_min` from
/// `from_h` to `to_h`, alternating baskets.
fn baskets(spans: &[(f64, f64, f64)]) -> JsonValue {
    let mut loads = Vec::new();
    for &(from_h, to_h, every_min) in spans {
        let mut t = from_h * HOUR;
        while t < to_h * HOUR - 1.0e-9 {
            loads.push(o(&[
                ("at_s", n(t)),
                ("duration_s", n(180.0)),
                ("basket", n((loads.len() % 2) as f64)),
                (
                    "food",
                    o(&[
                        ("card", s("potato-fry-shoestring-frozen")),
                        ("family", s("plant-tissue")),
                        (
                            "geometry",
                            o(&[
                                ("shape", s("cylinder")),
                                ("radius_m", n(0.125 * INCH_M)),
                                ("length_m", n(3.0 * INCH_M)),
                            ]),
                        ),
                        ("n_cells", n(6.0)),
                    ]),
                ),
                ("mass_kg", n(0.68)),
                ("t0_k", n(f_k(0.0))),
            ]));
            t += every_min * 60.0;
        }
    }
    JsonValue::Array(loads)
}

fn day_type(per_month: f64, on: (f64, f64), spans: &[(f64, f64, f64)]) -> JsonValue {
    o(&[
        ("days_per_month", n(per_month)),
        (
            "appliances",
            o(&[(
                FRYER,
                o(&[
                    (
                        "on",
                        JsonValue::Array(vec![JsonValue::Array(vec![
                            n(on.0 * HOUR),
                            n(on.1 * HOUR),
                        ])]),
                    ),
                    ("loads", baskets(spans)),
                ]),
            )]),
        ),
    ])
}

fn schedule(units: f64, day_types: &[(&str, JsonValue)]) -> JsonValue {
    o(&[
        ("step_s", n(3.0)),
        ("room_k", n(f_k(75.0))),
        ("site_elevation_m", n(30.0)),
        ("models", o(&[(FRYER, fryer_model(units))])),
        ("day_types", o(day_types)),
    ])
}

fn practice(top_off: f64, filter: Option<JsonValue>) -> JsonValue {
    let mut p = vec![
        ("fresh_tpm_pct", n(FRESH_TPM_PCT)),
        ("discard_tpm_pct", n(DISCARD_TPM_PCT)),
        ("top_off_fraction", n(top_off)),
    ];
    if let Some(f) = filter {
        p.push(("filter", f));
    }
    o(&p)
}

fn nightly_filter(removed: f64, lost_kg: f64) -> JsonValue {
    o(&[
        ("every_days", n(1.0)),
        ("polar_removed_fraction", n(removed)),
        ("oil_lost_kg", n(lost_kg)),
    ])
}

fn oil_block(week: &[&str], fryer: JsonValue) -> JsonValue {
    o(&[
        (
            "week",
            JsonValue::Array(week.iter().map(|d| s(d)).collect()),
        ),
        ("price", o(&[("currency", s("USD")), ("per_kg", n(2.65))])),
        ("fryers", o(&[(FRYER, fryer)])),
    ])
}

fn request(operation: &[(&str, JsonValue)]) -> String {
    let req = o(&[
        ("schema", s(KITCHEN_RUN_REQUEST_SCHEMA)),
        ("assembly", mall()),
        ("operation", o(operation)),
    ]);
    write_canonical_json(&req).expect("encode request")
}

fn mall_request() -> String {
    let weekday = day_type(21.7, (10.5, 21.0), &[(11.0, 13.0, 6.0), (17.0, 19.0, 6.0)]);
    let weekend = day_type(8.7, (10.5, 21.0), &[(11.0, 14.0, 5.0), (17.0, 20.0, 5.0)]);
    let week = [
        "weekday", "weekday", "weekday", "weekday", "weekday", "weekend", "weekend",
    ];
    request(&[
        (
            "schedule",
            schedule(2.0, &[("weekday", weekday), ("weekend", weekend)]),
        ),
        (
            "setback",
            o(&[
                ("min_gap_s", n(1_800.0)),
                (
                    "appliances",
                    o(&[(FRYER, o(&[("setback_k", n(f_k(250.0)))]))]),
                ),
            ]),
        ),
        ("oil", oil_block(&week, practice(1.0, None))),
    ])
}

fn catering_request() -> String {
    let prep = day_type(8.7, (9.0, 11.0), &[(9.5, 10.75, 10.0)]);
    let event = day_type(13.0, (16.0, 21.0), &[(17.5, 19.0, 3.0)]);
    let week = [
        "closed", "closed", "prep", "event", "event", "event", "prep",
    ];
    request(&[
        (
            "schedule",
            schedule(1.0, &[("event", event), ("prep", prep)]),
        ),
        (
            "oil",
            oil_block(&week, practice(1.0, Some(nightly_filter(0.08, 0.25)))),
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

fn scratch(case: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("kitchen_oil_{case}"));
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

/// Run `kitchen-run` on `text`: the report and wall time.
fn kitchen_run(case: &str, text: &str) -> (JsonValue, u128) {
    let dir = scratch(case);
    let (req, out) = (dir.join("request.json"), dir.join("out"));
    fs::write(&req, text).expect("write request");
    let started = Instant::now();
    let run = frankensim(&[OsStr::new("kitchen-run"), req.as_os_str(), out.as_os_str()]);
    let wall_ms = started.elapsed().as_millis();
    assert!(
        run.status.success(),
        "{case}: {}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let body = fs::read_to_string(out.join("kitchen_run.json")).expect("read report");
    (parse_canonical_json(&body).expect("parse report"), wall_ms)
}

/// Log the fryer's days and headline, and check what holds for any week: no service day at the
/// limit, a changed vat opening fresh, closed days untouched, and the money adding up.
fn check_fryer<'a>(case: &str, oil: &'a JsonValue) -> &'a JsonValue {
    assert_eq!(st(at(oil, &["basis"])), "ungraded");
    assert_eq!(st(at(oil, &["currency"])), "USD");
    let fryer = &arr(at(oil, &["fryers"]))[0];
    assert_eq!(st(at(fryer, &["fixture_id"])), FRYER);
    for d in arr(at(fryer, &["day_types"])) {
        let (gain, uptake) = (
            num(at(d, &["tpm_gain_pct"])),
            num(at(d, &["oil_uptake_kg"])),
        );
        println!(
            "case={case} day_type={} tpm_gain_pct={gain:.3} oil_uptake_kg={uptake:.3}",
            st(at(d, &["day_type"]))
        );
        assert!(gain > 0.2 && gain < 20.0, "{gain}");
        assert!(uptake > 0.0 && uptake < 10.0, "{uptake}");
        // frankensim-jm0o9.2.9: every day type here fries, so its steam adds free fatty acids.
        let ffa_gain = num(at(d, &["ffa_gain_pct"]));
        println!(
            "case={case} day_type={} ffa_gain_pct={ffa_gain:.5}",
            st(at(d, &["day_type"]))
        );
        assert!(ffa_gain > 0.0 && ffa_gain < 1.0, "{ffa_gain}");
    }
    let card = OilCardV1::canola_refined();
    let fresh_ffa_pct = 100.0 * card.ffa_fresh;
    let days = arr(at(fryer, &["days"]));
    for (i, d) in days.iter().enumerate() {
        let (open, close) = (
            num(at(d, &["open_tpm_pct"])),
            num(at(d, &["close_tpm_pct"])),
        );
        let (bought, cost) = (num(at(d, &["bought_kg"])), num(at(d, &["oil_cost"])));
        let changed = flag(at(d, &["changed"]));
        println!(
            "case={case} day={} day_type={} open_tpm_pct={open:.3} close_tpm_pct={close:.3} \
             uptake_kg={:.3} filtered={} bought_kg={bought:.3} oil_usd={cost:.2} changed={changed}",
            num(at(d, &["day"])),
            st(at(d, &["day_type"])),
            num(at(d, &["uptake_kg"])),
            flag(at(d, &["filtered"])),
        );
        assert!(close < DISCARD_TPM_PCT, "day {i} closes at {close} %");
        assert!(
            (cost - 2.65 * bought).abs() < 2.0e-3,
            "{cost} vs {bought} kg"
        );
        if st(at(d, &["day_type"])) == "closed" {
            assert!((close - open).abs() < 1.0e-9 && num(at(d, &["uptake_kg"])).abs() < 1.0e-12);
        }
        if let (true, Some(next)) = (changed, days.get(i + 1)) {
            assert!((num(at(next, &["open_tpm_pct"])) - FRESH_TPM_PCT).abs() < 1.0e-3);
            assert!((num(at(next, &["open_ffa_pct"])) - fresh_ffa_pct).abs() < 1.0e-5);
        }
        // Free fatty acids (frankensim-jm0o9.2.9): at or above fresh oil's, untouched on a closed
        // day, flagged exactly at the card's limit, and the close's smoke point is the card's at
        // the close's free fatty acids and TPM (to the report's rounding).
        let (open_ffa, close_ffa) = (
            num(at(d, &["open_ffa_pct"])),
            num(at(d, &["close_ffa_pct"])),
        );
        let smoke = num(at(d, &["close_smoke_point_k"]));
        let over = flag(at(d, &["ffa_over_limit"]));
        println!(
            "case={case} day={} open_ffa_pct={open_ffa:.5} close_ffa_pct={close_ffa:.5} \
             close_smoke_point_k={smoke:.3} ffa_over_limit={over}",
            num(at(d, &["day"])),
        );
        assert!(open_ffa >= fresh_ffa_pct - 1.0e-5 && close_ffa >= fresh_ffa_pct - 1.0e-5);
        if st(at(d, &["day_type"])) == "closed" {
            assert!((close_ffa - open_ffa).abs() < 1.0e-9);
        }
        assert_eq!(over, close_ffa >= 100.0 * card.ffa_discard_limit);
        let card_smoke = card.smoke_point_k(close_ffa / 100.0, close / 100.0);
        assert!(
            (smoke - card_smoke).abs() < 1.0e-2,
            "{smoke} vs {card_smoke}"
        );
    }
    let (kg, usd) = (
        num(at(fryer, &["oil_kg_per_month"])),
        num(at(fryer, &["oil_cost_per_month"])),
    );
    assert!((usd - 2.65 * kg).abs() < 2.0e-3 * usd.max(1.0));
    // Either the oil reaches a change, or top-offs and filtering hold it at a level below the
    // discard limit for the whole three-year horizon (fresh oil bought only to top off).
    match opt_num(at(fryer, &["first_life_days"])) {
        Some(life) => {
            assert!((1.0..=60.0).contains(&life), "{life}");
            assert!(matches!(
                at(fryer, &["never_changed_tpm_pct"]),
                JsonValue::Null
            ));
            println!(
                "case={case} first_life_days={life} tpm_at_change_pct={} reason={} \
                 mean_life_days={:?} changes_per_month={} oil_kg_per_month={kg:.2} \
                 oil_usd_per_month={usd:.2}",
                num(at(fryer, &["tpm_at_change_pct"])),
                st(at(fryer, &["change_reason"])),
                opt_num(at(fryer, &["mean_life_days"])),
                num(at(fryer, &["changes_per_month"])),
            );
        }
        None => {
            let held = num(at(fryer, &["never_changed_tpm_pct"]));
            assert!(held < DISCARD_TPM_PCT && held > FRESH_TPM_PCT, "{held}");
            assert!(num(at(fryer, &["changes_per_month"])).abs() < 1.0e-12);
            assert!(kg > 0.0, "top-offs still buy oil");
            println!(
                "case={case} never_changed_tpm_pct={held} changes_per_month=0 \
                 oil_kg_per_month={kg:.2} oil_usd_per_month={usd:.2}"
            );
        }
    }
    fryer
}

fn gain_on(row: &JsonValue, day_type: &str) -> f64 {
    arr(at(row, &["day_types"]))
        .iter()
        .find(|d| st(at(d, &["day_type"])) == day_type)
        .map(|d| num(at(d, &["tpm_gain_pct"])))
        .expect("day type")
}

#[test]
#[allow(clippy::too_many_lines)]
fn mall_twin_fryer_oil_life_and_what_setback_filtering_and_top_off_do() {
    let text = mall_request();
    let (report, wall_ms) = kitchen_run("mall", &text);
    let oil = at(&report, &["oil"]);
    let fryer = check_fryer("mall-oil", oil);
    assert!((num(at(fryer, &["units"])) - 2.0).abs() < 1.0e-12);
    // The bill counts both vats. The oil-life schedule follows one. Each published
    // mass is independently rounded to a gram.
    let days = arr(at(&report, &["bill", "day_types"]));
    assert_eq!(days.len(), 2);
    for day in days {
        let row = arr(at(day, &["appliances"]))
            .iter()
            .find(|a| st(at(a, &["fixture_id"])) == FRYER)
            .unwrap();
        let streams = at(row, &["fry_streams"]);
        assert_eq!(st(at(streams, &["basis"])), "ungraded");
        let vat = arr(at(fryer, &["day_types"]))
            .iter()
            .find(|v| at(v, &["day_type"]) == at(day, &["day_type"]))
            .unwrap();
        let taken = num(at(streams, &["oil_taken_kg"]));
        assert!((taken - 2.0 * num(at(vat, &["oil_uptake_kg"]))).abs() <= 0.0015);
    }
    // Nothing is filtered, and the vat is topped to the fill line every night.
    assert!(
        arr(at(fryer, &["days"]))
            .iter()
            .all(|d| !flag(at(d, &["filtered"])))
    );
    // The 250 F setback holds the oil cooler through the afternoon gap: it ages less on both
    // day types and lasts at least as long.
    let alts = arr(at(fryer, &["alternatives"]));
    for scenario in std::iter::once(fryer).chain(alts.iter()) {
        for day in arr(at(scenario, &["day_types"])) {
            let absorbed = num(at(day, &["oil_absorbed_kg"]));
            let film = num(at(day, &["oil_film_kg"]));
            let total = num(at(day, &["oil_uptake_kg"]));
            assert!(absorbed > 0.0 && film > 0.0);
            assert!((total - absorbed - film).abs() <= 0.0015);
        }
    }
    let setback = alts
        .iter()
        .find(|a| st(at(a, &["action"])) == "setback")
        .expect("setback offered");
    for alt in alts {
        let saved = num(at(alt, &["oil_cost_saved_per_month"]));
        println!(
            "case=mall-oil alternative={} weekday_gain_pct={:.3} weekend_gain_pct={:.3} \
             first_life_days={:?} oil_kg_per_month={:.2} oil_usd_saved_per_month={saved:.2}",
            st(at(alt, &["action"])),
            gain_on(alt, "weekday"),
            gain_on(alt, "weekend"),
            opt_num(at(alt, &["first_life_days"])),
            num(at(alt, &["oil_kg_per_month"])),
        );
        assert!(saved >= -1.0e-9, "{saved}");
    }
    for d in ["weekday", "weekend"] {
        assert!(gain_on(setback, d) < gain_on(fryer, d), "{d}");
    }
    assert!(
        opt_num(at(setback, &["first_life_days"])).expect("changed")
            >= opt_num(at(fryer, &["first_life_days"])).expect("changed")
    );
    // The section's numbers are in the registry for kitchen-whatif.
    let metrics: Vec<&str> = arr(at(&report, &["metrics"]))
        .iter()
        .map(|m| st(at(m, &["path"])))
        .collect();
    for p in [
        "oil.fryers[fryer-twin-1].oil_cost_per_month",
        "oil.fryers[fryer-twin-1].day_types[weekday].oil_absorbed_kg",
        "oil.fryers[fryer-twin-1].alternatives[setback].day_types[weekend].oil_film_kg",
        "oil.fryers[fryer-twin-1].first_life_days",
        "oil.fryers[fryer-twin-1].alternatives[setback].oil_cost_saved_per_month",
    ] {
        assert!(metrics.contains(&p), "{p}");
    }
    println!(
        "case=mall-oil inputs_blake3={} first_life_days={} oil_usd_per_month={:.2} \
         setback_usd_saved={:.2} wall_ms={wall_ms}",
        b3(&text),
        num(at(fryer, &["first_life_days"])),
        num(at(fryer, &["oil_cost_per_month"])),
        num(at(setback, &["oil_cost_saved_per_month"])),
    );

    // Nightly filtering and a half top-off through the what-if.
    let dir = scratch("mall_whatif");
    let (req_path, changes, out) = (
        dir.join("request.json"),
        dir.join("changes.json"),
        dir.join("out"),
    );
    fs::write(&req_path, &text).expect("write request");
    let option = |name: &str, fryer: JsonValue| {
        o(&[
            ("name", s(name)),
            (
                "ops",
                JsonValue::Array(vec![o(&[
                    ("op", s("set_operation")),
                    (
                        "patch",
                        o(&[("oil", o(&[("fryers", o(&[(FRYER, fryer)]))]))]),
                    ),
                ])]),
            ),
        ])
    };
    let set = o(&[
        ("schema", s("frankensim.kitchen_changes.v1")),
        (
            "objective",
            o(&[("metric", s("oil.fryers[fryer-twin-1].oil_cost_per_month"))]),
        ),
        (
            "options",
            JsonValue::Array(vec![
                option(
                    "Filter every night",
                    o(&[("filter", nightly_filter(0.1, 0.25))]),
                ),
                option(
                    "Top off half the shortfall",
                    o(&[("top_off_fraction", n(0.5))]),
                ),
            ]),
        ),
    ]);
    let set_text = write_canonical_json(&set).expect("encode changes");
    fs::write(&changes, &set_text).expect("write changes");
    let started = Instant::now();
    let run = frankensim(&[
        OsStr::new("kitchen-whatif"),
        req_path.as_os_str(),
        changes.as_os_str(),
        out.as_os_str(),
    ]);
    let wall_ms = started.elapsed().as_millis();
    assert!(
        run.status.success(),
        "{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    // The what-if's base is the same request run again: the oil section is deterministic.
    let base = parse_canonical_json(
        &fs::read_to_string(out.join("base.kitchen_run.json")).expect("read base"),
    )
    .expect("parse base");
    assert_eq!(at(&base, &["oil"]), oil, "deterministic");
    let json = parse_canonical_json(
        &fs::read_to_string(out.join("kitchen_whatif.json")).expect("read whatif"),
    )
    .expect("parse whatif");
    let mut delta = BTreeMap::new();
    for option in arr(at(&json, &["options"])) {
        let name = st(at(option, &["name"])).to_owned();
        let pick = |path: &str| {
            arr(at(option, &["metric_changes"]))
                .iter()
                .find(|c| st(at(c, &["path"])) == path)
                .map(|c| num(at(c, &["delta"])))
        };
        let life = pick("oil.fryers[fryer-twin-1].mean_life_days");
        let first = pick("oil.fryers[fryer-twin-1].first_life_days");
        let usd = pick("oil.fryers[fryer-twin-1].oil_cost_per_month");
        println!(
            "case=mall-oil-whatif option={name:?} mean_life_delta_days={life:?} \
             first_life_delta_days={first:?} oil_usd_per_month_delta={usd:?}"
        );
        delta.insert(name, (life, first));
    }
    let (life, _) = delta["Filter every night"];
    assert!(life.is_some_and(|d| d > 0.0), "filtering: {life:?}");
    let (life, first) = delta["Top off half the shortfall"];
    assert!(life.is_none_or(|d| d <= 0.0), "half top-off: {life:?}");
    assert!(first.is_none_or(|d| d <= 0.0), "half top-off: {first:?}");
    println!(
        "case=mall-oil-whatif inputs_blake3={} changes_blake3={} options=2 wall_ms={wall_ms}",
        b3(&text),
        b3(&set_text)
    );
}

#[test]
fn catering_week_with_closed_days_filters_every_night() {
    let text = catering_request();
    let (report, wall_ms) = kitchen_run("catering", &text);
    let oil = at(&report, &["oil"]);
    let fryer = check_fryer("catering-oil", oil);
    assert!((num(at(fryer, &["units"])) - 1.0).abs() < 1.0e-12);
    assert_eq!(
        arr(at(oil, &["week"])).iter().map(st).collect::<Vec<_>>(),
        [
            "closed", "closed", "prep", "event", "event", "event", "prep"
        ]
    );
    // Every operating day ends with the filter; closed days are not filtered.
    for d in arr(at(fryer, &["days"])) {
        assert_eq!(
            flag(at(d, &["filtered"])),
            st(at(d, &["day_type"])) != "closed"
        );
    }
    // An event's five hot hours age the oil more than a two-hour prep morning.
    assert!(gain_on(fryer, "event") > gain_on(fryer, "prep"));
    assert!(arr(at(fryer, &["alternatives"])).is_empty());
    println!(
        "case=catering-oil inputs_blake3={} first_life_days={:?} oil_usd_per_month={:.2} \
         wall_ms={wall_ms}",
        b3(&text),
        opt_num(at(fryer, &["first_life_days"])),
        num(at(fryer, &["oil_cost_per_month"])),
    );
}

#[test]
fn oil_without_a_fryer_model_or_with_a_bad_week_is_refused() {
    let base = catering_request();
    let mut req = parse_canonical_json(&base).expect("parse");
    let op = obj_mut(obj_mut(&mut req).get_mut("operation").expect("operation"));
    let oil = obj_mut(op.get_mut("oil").expect("oil"));
    oil.insert(
        "week".to_owned(),
        JsonValue::Array(vec![s("event"), s("holiday")]),
    );
    let dir = scratch("refused");
    let (path, out) = (dir.join("request.json"), dir.join("out"));
    fs::write(&path, write_canonical_json(&req).expect("encode")).expect("write");
    let run = frankensim(&[OsStr::new("kitchen-run"), path.as_os_str(), out.as_os_str()]);
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    println!(
        "case=oil-bad-week exit={:?} message={text:?}",
        run.status.code()
    );
    assert!(!run.status.success());
    assert!(text.contains("operation.oil.week[1]"), "{text}");
    // Oil without a schedule is refused by name.
    let op = obj_mut(obj_mut(&mut req).get_mut("operation").expect("operation"));
    op.remove("schedule");
    fs::write(&path, write_canonical_json(&req).expect("encode")).expect("write");
    let run = frankensim(&[OsStr::new("kitchen-run"), path.as_os_str(), out.as_os_str()]);
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    println!(
        "case=oil-no-schedule exit={:?} message={text:?}",
        run.status.code()
    );
    assert!(!run.status.success());
    assert!(
        text.contains("operation.oil needs operation.schedule"),
        "{text}"
    );
}
