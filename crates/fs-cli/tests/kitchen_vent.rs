//! End to end for the hood and make-up-air optimizer (beads `frankensim-hzfis.7.1` and `.7.2`):
//! `frankensim kitchen-run` on the mall exemplar kitchen, whose Type I wall canopy covers one cook
//! line butted together (twin gas fryer, 24 in gas griddle, six-pan combi with a microwave on
//! top, conveyor toaster). Every appliance runs a typed duty (a weekday and a heavier weekend),
//! split into plume and radiant heat by the request's `heat_release` fractions; the request gives
//! the hood listing's rated exhaust as the code floor, end-panel and canopy options, a demand
//! control listing minimum, the make-up-air plant, the fans, the bill's tariff, and the committed
//! synthetic two-season climate file `tests/kitchen_vent/climate_two_season.csv` (three January
//! and three July days).
//!
//! Each case logs one line (case id, input blake3 digests, headline numbers, flags, wall ms); the
//! mall case also logs one line per searched arrangement (order, panels, canopy, cfm) and one per
//! season (hours, cfm-h, $ per scenario).
//!
//! The station heat map (bead `frankensim-hzfis.11`) runs on the same request with an
//! `operation.heat` block: five standing positions (four along the line, one at the prep table),
//! a 09:00-21:30 shift, the dining room's transfer air and California's section 3396 thresholds.
//! It logs one line per station per day type at its peak hour, then screens three fixes through
//! `kitchen-whatif` (top shields on the fryer and griddle, closed end panels, cooler make-up air)
//! and logs each fix's effect on the heat metrics.

use std::collections::BTreeMap;
use std::f64::consts::FRAC_PI_2;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use fs_blake3::hash_bytes;
use fs_cli::kitchen_run::KITCHEN_RUN_REQUEST_SCHEMA;
use fs_scenario::kitchen::{JsonValue, parse_canonical_json, write_canonical_json};

const HOOD: &str = "hood-type1-1";
const LINE: [&str; 5] = [
    "fryer-twin-1",
    "griddle-24-1",
    "combi-6pan-1",
    "microwave-1",
    "toaster-1",
];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn climate_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/kitchen_vent/climate_two_season.csv")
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

/// Yaw in the scene3d contract: 0 faces -y, +pi/2 faces +x, pi faces +y.
fn facing_from_yaw(yaw: f64) -> &'static str {
    match ((yaw / FRAC_PI_2).round() as i64).rem_euclid(4) {
        0 => "-y",
        1 => "+x",
        2 => "+y",
        _ => "-x",
    }
}

/// The mall exemplar assembly with `front_facing` from its scene3d poses.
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

/// A day of 900 s fractions: `base`, with each `(from_h, to_h, fraction)` span laid over it
/// (later spans win), capped at 1: a busier day runs an appliance flat out, never past its
/// rating.
fn duty(spans: &[(f64, f64, f64)]) -> JsonValue {
    JsonValue::Array(
        (0..96)
            .map(|i| {
                let h = f64::from(i) * 0.25;
                let f = spans
                    .iter()
                    .rev()
                    .find(|(a, b, _)| h >= *a && h < *b)
                    .map_or(0.0, |x| x.2.min(1.0));
                n(f)
            })
            .collect(),
    )
}

/// The line's typed duties: open 9:30-21:00, lunch from `lunch.0` to `lunch.1` at `scale` of the
/// weekday peak, and a dinner bump.
fn line_duty(lunch: (f64, f64), scale: f64) -> JsonValue {
    let (a, b) = lunch;
    o(&[
        ("step_s", n(900.0)),
        (
            "fixtures",
            o(&[
                (
                    "fryer-twin-1",
                    duty(&[(9.5, 21.0, 0.3), (a, b, 0.75 * scale), (17.5, 19.0, 0.6)]),
                ),
                (
                    "griddle-24-1",
                    duty(&[(9.5, 21.0, 0.25), (a, b, 0.7 * scale), (17.5, 19.0, 0.55)]),
                ),
                ("combi-6pan-1", duty(&[(9.0, 21.0, 0.2), (10.5, 11.5, 0.6)])),
                (
                    "microwave-1",
                    duty(&[(10.0, 21.0, 0.1), (a, b, 0.3 * scale)]),
                ),
                (
                    "toaster-1",
                    duty(&[(10.0, 21.0, 0.45), (a, b, 0.85 * scale)]),
                ),
            ]),
        ),
    ])
}

fn schedule() -> JsonValue {
    o(&[
        ("step_s", n(60.0)),
        ("room_k", n(297.15)),
        ("site_elevation_m", n(0.0)),
        (
            "day_types",
            o(&[
                (
                    "weekday",
                    o(&[
                        ("days_per_month", n(22.0)),
                        ("typed_duty", line_duty((11.5, 13.5), 1.0)),
                    ]),
                ),
                (
                    "weekend",
                    o(&[
                        ("days_per_month", n(8.0)),
                        ("typed_duty", line_duty((12.0, 14.5), 1.25)),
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
                ("day_types", JsonValue::Array(vec![s("weekday")])),
            ])]),
        ),
        ("demand_per_kw_month", n(18.5)),
        ("gas_per_therm", n(1.35)),
    ])
}

/// Plume and radiant fractions of each line appliance's input (request inputs for the test).
fn heat_release() -> JsonValue {
    let f = |plume: f64, radiant: f64| {
        o(&[
            ("plume_fraction", n(plume)),
            ("radiant_fraction", n(radiant)),
        ])
    };
    o(&[
        ("fryer-twin-1", f(0.45, 0.10)),
        ("griddle-24-1", f(0.50, 0.20)),
        ("combi-6pan-1", f(0.20, 0.05)),
        ("microwave-1", f(0.30, 0.0)),
        ("toaster-1", f(0.60, 0.15)),
    ])
}

fn ventilation(climate: &Path) -> JsonValue {
    o(&[
        (
            "hoods",
            o(&[(
                HOOD,
                o(&[
                    (
                        "code_floor",
                        o(&[
                            ("listed_cfm", n(1_200.0)),
                            ("basis", s("hood listing rated exhaust (test input)")),
                        ]),
                    ),
                    ("panel_options", JsonValue::Array(vec![n(0.5), n(1.0)])),
                    (
                        "canopy_options",
                        JsonValue::Array(vec![o(&[("front_mm", n(152.4)), ("ends_mm", n(152.4))])]),
                    ),
                    ("dckv", o(&[("listing_min_cfm", n(600.0))])),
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
                        // 65 F, gas, 80 % efficient.
                        ("setpoint_k", n((65.0 - 32.0) / 1.8 + 273.15)),
                        ("fuel", s("gas")),
                        ("efficiency", n(0.8)),
                    ]),
                ),
                (
                    "cooling",
                    o(&[
                        // 75 F supply at no more than 55 % RH.
                        ("setpoint_k", n((75.0 - 32.0) / 1.8 + 273.15)),
                        ("max_rh", n(0.55)),
                        ("cop", n(3.2)),
                    ]),
                ),
            ]),
        ),
        (
            "fans",
            o(&[
                // 1.5 in w.c. exhaust, 1.0 in w.c. supply.
                ("exhaust_static_pa", n(373.6)),
                ("exhaust_efficiency", n(0.5)),
                ("supply_static_pa", n(249.1)),
                ("supply_efficiency", n(0.55)),
            ]),
        ),
    ])
}

fn request(climate: &Path, with_tariff: bool, heat: JsonValue) -> String {
    let mut op = vec![
        ("schedule", schedule()),
        ("heat_release", heat),
        (
            "hoods",
            o(&[(
                HOOD,
                o(&[("crossdraft_m_s", n(0.25)), ("side_panel_fraction", n(0.0))]),
            )]),
        ),
        ("ventilation", ventilation(climate)),
    ];
    if with_tariff {
        op.push(("tariff", tariff()));
    }
    let req = o(&[
        ("schema", s(KITCHEN_RUN_REQUEST_SCHEMA)),
        ("assembly", mall()),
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
/// output, the report (on success) and wall time.
fn kitchen_run(case: &str, text: &str) -> (Option<i32>, String, Option<JsonValue>, u128) {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("kitchen_vent_{case}"));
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

fn flags_of(report: &JsonValue) -> Vec<String> {
    arr(at(report, &["flags"]))
        .iter()
        .filter(|f| {
            st(at(f, &["code"])).contains("CAPTURE") || st(at(f, &["code"])).contains("HOOD")
        })
        .map(|f| format!("{}:{}", st(at(f, &["code"])), st(at(f, &["subject"]))))
        .collect()
}

fn rows_text(rows: &JsonValue) -> String {
    arr(rows)
        .iter()
        .map(|r| {
            arr(r)
                .iter()
                .map(|id| st(id).to_owned())
                .collect::<Vec<_>>()
                .join(">")
        })
        .collect::<Vec<_>>()
        .join(" / ")
}

#[test]
#[allow(clippy::too_many_lines)]
fn mall_hood_line_is_searched_and_its_make_up_air_priced_by_season() {
    let climate = climate_path();
    let csv = fs::read_to_string(&climate).expect("read climate");
    let text = request(&climate, true, heat_release());
    let (code, output, report, wall_ms) = kitchen_run("mall", &text);
    assert_eq!(code, Some(0), "{output}");
    let report = report.expect("report");
    let vent = at(&report, &["ventilation"]);
    let hood = arr(at(vent, &["hoods"]))
        .iter()
        .find(|h| st(at(h, &["hood_id"])) == HOOD)
        .expect("the Type I hood");
    assert_eq!(at(hood, &["computed"]), &JsonValue::Bool(true));

    // Every powered appliance under the hood is a heat source; the microwave rides on the combi.
    let sources: Vec<(&str, &str)> = arr(at(hood, &["sources"]))
        .iter()
        .map(|r| (st(at(r, &["fixture_id"])), st(at(r, &["under"]))))
        .collect();
    for id in LINE {
        assert!(sources.iter().any(|(f, _)| *f == id), "{id} in {sources:?}");
    }
    assert!(
        sources.contains(&("microwave-1", "combi-6pan-1")),
        "{sources:?}"
    );

    let current = at(hood, &["current"]);
    let best = at(hood, &["best"]);
    let (cur_cap, best_cap) = (
        num(at(current, &["capture_cfm"])),
        num(at(best, &["capture_cfm"])),
    );
    let floor = 1_200.0;
    // The current order with no panels and the installed canopy is one of the searched
    // arrangements, so the best can only match or beat it.
    assert!(
        best_cap <= cur_cap + 1.0e-6,
        "best {best_cap} vs current {cur_cap}"
    );
    for a in [current, best] {
        let rec = num(at(a, &["recommended_cfm"]));
        let cap = num(at(a, &["capture_cfm"]));
        assert!(
            rec + 1.0e-6 >= floor && rec + 1.0e-6 >= cap,
            "recommended {rec}"
        );
        assert!((rec - cap.max(floor)).abs() < 1.0e-3);
        let idle = num(at(a, &["idle_capture_cfm"]));
        assert!(idle > 0.0 && idle < cap, "idle {idle} vs design {cap}");
    }
    let arrangements = arr(at(hood, &["arrangements"]));
    assert!(!arrangements.is_empty() && arrangements.len() <= 5);
    let mut last = f64::NEG_INFINITY;
    for a in arrangements {
        let cap = num(at(a, &["capture_cfm"]));
        assert!(cap > last, "arrangements ranked by capture, distinct");
        last = cap;
        assert!(num(at(a, &["recommended_cfm"])) + 1.0e-6 >= floor);
        println!(
            "case=mall-arrangement rank={} order={} end_panels={} canopy_front_mm={} \
             canopy_ends_mm={} capture_cfm={:.1} recommended_cfm={:.1}",
            num(at(a, &["rank"])),
            rows_text(at(a, &["rows"])),
            num(at(a, &["end_panel_fraction"])),
            num(at(a, &["canopy_front_mm"])),
            num(at(a, &["canopy_ends_mm"])),
            cap,
            num(at(a, &["recommended_cfm"]))
        );
    }
    assert!((num(at(&arrangements[0], &["capture_cfm"])) - best_cap).abs() < 1.0e-6);

    // Demand control never drops below the idle capture or the listing minimum.
    let dckv = at(hood, &["dckv"]);
    let dckv_floor = num(at(dckv, &["floor_cfm"]));
    assert!(dckv_floor + 1.0e-6 >= num(at(dckv, &["idle_capture_cfm"])));
    assert!(dckv_floor + 1.0e-6 >= 600.0);
    assert!(num(at(dckv, &["least_running_cfm"])) + 1.0e-6 >= dckv_floor);

    // Seasons: January heats and never cools, July cools and never heats; every scenario's cost
    // is the sum of its parts, and demand control costs no more than the best fixed rate when its
    // floor is under the design rate.
    let annual = at(hood, &["annual"]);
    assert_eq!(num(at(annual, &["months_covered"])), 2.0);
    assert_eq!(num(at(annual, &["climate_days"])), 6.0);
    let hours: BTreeMap<&str, f64> = arr(at(annual, &["scenarios"]))
        .iter()
        .map(|r| {
            assert_eq!(
                at(r, &["total"]),
                &JsonValue::Null,
                "no annual total from two months"
            );
            (
                st(at(r, &["scenario"])),
                num(at(r, &["running_h_per_month"])),
            )
        })
        .collect();
    let months = arr(at(annual, &["months"]));
    assert_eq!(months.len(), 2);
    for m in months {
        let month = num(at(m, &["month"]));
        let rows: BTreeMap<&str, &JsonValue> = arr(at(m, &["scenarios"]))
            .iter()
            .map(|r| (st(at(r, &["scenario"])), r))
            .collect();
        assert_eq!(
            rows.keys().copied().collect::<Vec<_>>(),
            vec!["best", "best_dckv", "current", "installed"]
        );
        let money = |r: &JsonValue, k: &str| num(at(r, &[k]));
        for r in rows.values() {
            let parts = money(r, "heating") + money(r, "cooling") + money(r, "fans");
            // Four amounts each rounded to the cent.
            assert!((money(r, "total") - parts).abs() <= 0.021, "{r:?}");
            if month == 1.0 {
                assert!(
                    money(r, "heating") > 0.0 && money(r, "cooling") == 0.0,
                    "{r:?}"
                );
            } else {
                assert!(
                    money(r, "cooling") > 0.0 && money(r, "heating") == 0.0,
                    "{r:?}"
                );
            }
        }
        if dckv_floor <= num(at(best, &["recommended_cfm"])) {
            assert!(money(rows["best_dckv"], "total") <= money(rows["best"], "total") + 0.011);
            assert!(num(at(rows["best_dckv"], &["cfm_h"])) <= num(at(rows["best"], &["cfm_h"])));
        }
        let line: Vec<String> = ["installed", "current", "best", "best_dckv"]
            .iter()
            .map(|k| {
                format!(
                    "{k}_cfm_h={:.0} {k}_usd={:.2}",
                    num(at(rows[k], &["cfm_h"])),
                    money(rows[k], "total")
                )
            })
            .collect();
        println!(
            "case=mall-season month={month} climate_days={} hours={:.1} {}",
            num(at(m, &["climate_days"])),
            hours["best"],
            line.join(" ")
        );
    }

    // The new numbers are in the report's metrics array for kitchen-whatif to diff.
    let paths: Vec<&str> = arr(at(&report, &["metrics"]))
        .iter()
        .map(|m| st(at(m, &["path"])))
        .collect();
    for p in [
        "ventilation.hoods[hood-type1-1].best.recommended_cfm",
        "ventilation.hoods[hood-type1-1].current.capture_cfm",
        "ventilation.hoods[hood-type1-1].dckv.mean_running_cfm",
    ] {
        assert!(paths.contains(&p), "{p} not in metrics");
    }

    // The same request gives the same bytes.
    let (_, _, again, _) = kitchen_run("mall-again", &text);
    assert_eq!(
        write_canonical_json(&report).expect("encode"),
        write_canonical_json(&again.expect("report")).expect("encode"),
        "kitchen-run is deterministic"
    );
    println!(
        "case=mall inputs_blake3={}/{} current_capture_cfm={cur_cap:.1} best_capture_cfm={best_cap:.1} \
         best_order={} best_end_panels={} recommended_cfm={:.1} installed_cfm={} dckv_floor_cfm={:.1} \
         nodes={} kept_windows={}/{} flags={:?} wall_ms={wall_ms}",
        b3(&text),
        b3(&csv),
        rows_text(at(best, &["rows"])),
        num(at(best, &["end_panel_fraction"])),
        num(at(best, &["recommended_cfm"])),
        num(at(hood, &["installed_exhaust_cfm"])),
        dckv_floor,
        num(at(hood, &["search", "nodes"])),
        num(at(hood, &["search", "kept_windows"])),
        num(at(hood, &["search", "windows"])),
        flags_of(&report)
    );
}

/// G0/G3. At reference density the static curve is 600 - 200 Q, velocity pressure
/// is 0.6 Q², and the clean system needs 50.6 Q². The positive root is Q = 2.
#[test]
fn exhaust_fan_balances_power_and_prices_only_deliverable_flow() {
    // The two-season fixture intentionally refuses annual totals. Supply one mild day
    // per month to check the full annual comparison, including its what-if metrics.
    let climate = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("fan_year.csv");
    let mut csv = String::from("month,day,hour,dry_bulb_c,rh_percent\n");
    for month in 1..=12 {
        for hour in 0..24 {
            csv.push_str(&format!("{month},1,{hour},20,40\n"));
        }
    }
    fs::write(&climate, csv).expect("test year");
    let fixture = read_json("crates/fs-cli/tests/kitchen_wasm_parity/mall_fan_400.request.json");
    let base = at(
        &fixture,
        &["operation", "ventilation", "hoods", HOOD, "exhaust_fan"],
    );
    let run = |case, filter, exhaust_k, speed| {
        let mut fan = base.clone();
        let m = obj_mut(&mut fan);
        m.insert("filter_pa_s2_m6".into(), n(filter));
        m.insert("exhaust_k".into(), n(exhaust_k));
        m.insert("min_speed_ratio".into(), n(speed));
        let mut req =
            parse_canonical_json(&request(&climate, true, heat_release())).expect("request");
        let op = obj_mut(obj_mut(&mut req).get_mut("operation").expect("operation"));
        // Flat rate and no other fan, so full-speed dollars have a hand calculation.
        obj_mut(op.get_mut("tariff").expect("tariff"))
            .insert("tou".into(), JsonValue::Array(vec![]));
        let vent = obj_mut(op.get_mut("ventilation").expect("ventilation"));
        vent.remove("fans");
        let hoods = obj_mut(vent.get_mut("hoods").expect("hoods"));
        obj_mut(hoods.get_mut(HOOD).expect("hood")).insert("exhaust_fan".into(), fan);
        kitchen_run(case, &write_canonical_json(&req).expect("encode"))
    };
    let solve = |case, filter, exhaust_k, speed| {
        let (code, log, report, _) = run(case, filter, exhaust_k, speed);
        assert_eq!(code, Some(0), "{log}");
        let report = report.expect("report");
        let hood = &arr(at(&report, &["ventilation", "hoods"]))[0];
        let fan = at(hood, &["exhaust_fan"]);
        let value = |k| num(at(fan, &[k]));
        let q = value("volume_flow_m3_s");
        let mass = value("mass_flow_kg_s");
        let w = value("electrical_power_w");
        let pa = (40.6 + filter) * q * q * (mass / q) / 1.2;
        assert!((value("total_pressure_pa") - pa).abs() < 1e-6);
        assert!((w - pa * q / (0.7 * 0.9)).abs() < 1e-5);
        assert!((w - value("gas_heat_w") - value("rejected_heat_w")).abs() < 1e-8);
        assert!((value("rejected_heat_w") / w - (0.1 + 0.9 * 0.3 * 0.2)).abs() < 1e-10);
        let cfm = q * 297.15 / exhaust_k / 0.000_471_947_443;
        assert!((num(at(hood, &["installed_exhaust_cfm"])) - cfm).abs() < 0.001);
        let top = arr(at(&report, &["hoods"]))
            .iter()
            .find(|h| st(at(h, &["hood_id"])) == HOOD)
            .expect("same hood");
        assert!((num(at(top, &["exhaust_cfm"])) - cfm).abs() < 0.001);
        let rows = arr(at(hood, &["annual", "scenarios"]));
        assert_eq!(rows.len(), 4);
        let hours = 12.0 * num(at(&rows[0], &["running_h_per_month"]));
        assert!(hours > 0.0);
        assert!((num(at(&rows[0], &["fans"])) - w * hours * 0.11 / 1000.0).abs() < 0.01);
        let short = cfm < num(at(hood, &["current", "recommended_cfm"]));
        assert_eq!(
            flags_of(&report).contains(&format!("HOOD_FAN_BELOW_REQUIREMENT:{HOOD}")),
            short
        );
        let has_cost = arr(at(&report, &["metrics"])).iter().any(|m| {
            st(at(m, &["path"])) == "ventilation.hoods[hood-type1-1].annual[installed].total"
        });
        assert_eq!(has_cost, !short);
        if short || speed == 1.0 {
            for row in rows {
                assert_eq!(at(row, &["meets_design"]), &JsonValue::Bool(!short));
                assert!((num(at(row, &["delivered_cfm"])) - cfm).abs() < 0.001);
                assert_eq!(at(row, &["fans"]), at(&rows[0], &["fans"]));
            }
        }
        println!("case={case} exhaust_m3_s={q} room_cfm={cfm} mass_kg_s={mass} fan_w={w}");
        (q, mass, w)
    };
    let clean = solve("fan-clean", 10.0, 320.0, 1.0);
    let hot = solve("fan-hot", 10.0, 352.0, 0.2);
    let loaded = solve("fan-loaded", 8_000.0, 320.0, 0.2);
    assert!((clean.0 - 2.0).abs() < 1e-9 && loaded.0 < clean.0);
    assert!((hot.0 - clean.0).abs() < 1e-9);
    assert!((hot.1 * 1.1 / clean.1 - 1.0).abs() < 1e-8);
    assert!((hot.2 * 1.1 / clean.2 - 1.0).abs() < 1e-8);
    // Missing heat input blocks the capture claim, but not the independent fan balance.
    let mut partial = fixture.clone();
    let op = obj_mut(
        obj_mut(&mut partial)
            .get_mut("operation")
            .expect("operation"),
    );
    obj_mut(op.get_mut("heat_release").expect("heat")).remove("toaster-1");
    let mut v = op.get_mut("ventilation").expect("ventilation");
    for k in ["hoods", HOOD, "exhaust_fan"] {
        v = obj_mut(v).get_mut(k).expect("fan path");
    }
    obj_mut(v).insert("motor_in_airstream".into(), JsonValue::Bool(true));
    let (_, log, partial, _) =
        kitchen_run("fan-only", &write_canonical_json(&partial).expect("encode"));
    let partial = partial.unwrap_or_else(|| panic!("{log}"));
    let hood = &arr(at(&partial, &["ventilation", "hoods"]))[0];
    assert_eq!(at(hood, &["computed"]), &JsonValue::Bool(false));
    let fan = at(hood, &["exhaust_fan"]);
    assert!(!obj(fan).contains_key("current_shortfall_cfm"));
    let w = num(at(fan, &["electrical_power_w"]));
    assert!((w - clean.2).abs() < 1e-8);
    assert!((num(at(fan, &["gas_heat_w"])) / w - (1.0 - 0.9 * 0.3 * 0.2)).abs() < 1e-10);
    for (case, filter, why) in [
        ("fan-invalid", -1.0, "filter_pa_s2_m6"),
        ("fan-stall", 1.0e6, "NoOperatingPoint"),
    ] {
        let (code, log, _, _) = run(case, filter, 320.0, 0.2);
        assert_ne!(code, Some(0));
        assert!(log.contains("exhaust_fan") && log.contains(why), "{log}");
    }
}

#[test]
fn a_missing_input_is_named_and_a_climate_without_a_tariff_refuses() {
    let climate = climate_path();
    // No heat release for the toaster: the hood is not computed and the toaster is named.
    let mut heat = heat_release();
    obj_mut(&mut heat).remove("toaster-1");
    let text = request(&climate, true, heat);
    let (code, output, report, wall_ms) = kitchen_run("missing", &text);
    assert_eq!(code, Some(0), "{output}");
    let report = report.expect("report");
    let hood = &arr(at(&report, &["ventilation", "hoods"]))[0];
    assert_eq!(at(hood, &["computed"]), &JsonValue::Bool(false));
    let reason = st(at(hood, &["reason"]));
    assert!(
        reason.contains("toaster-1") && reason.contains("heat_release"),
        "{reason}"
    );
    let notes: Vec<&str> = arr(at(&report, &["ventilation", "not_computed"]))
        .iter()
        .map(st)
        .collect();
    assert!(notes.iter().any(|n| n.contains("toaster-1")), "{notes:?}");
    println!(
        "case=missing-heat-release inputs_blake3={} computed=false reason={reason:?} wall_ms={wall_ms}",
        b3(&text)
    );

    // A climate file prices energy, so it needs the tariff.
    let text = request(&climate, false, heat_release());
    let (code, output, _, wall_ms) = kitchen_run("no-tariff", &text);
    assert_ne!(code, Some(0), "{output}");
    assert!(output.contains("needs operation.tariff"), "{output}");
    println!(
        "case=climate-without-tariff inputs_blake3={} exit={code:?} flags=refused wall_ms={wall_ms}",
        b3(&text)
    );
}

/// Fahrenheit to kelvin.
fn f_k(f: f64) -> f64 {
    (f - 32.0) / 1.8 + 273.15
}

/// Standing positions [m]: a cook half a metre out from each line appliance's front (the hood's
/// 0.25 m/s cross-draft there), and the prep table a metre past the line's end.
fn stations() -> JsonValue {
    let at_line = |x: f64, y: f64| o(&[("x_m", n(x)), ("y_m", n(y)), ("air_speed_m_s", n(0.25))]);
    o(&[
        ("fry", at_line(1.2, 1.377)),
        ("grill", at_line(1.25, 1.905)),
        ("combi", at_line(1.2, 2.65)),
        ("toaster", at_line(1.2, 3.28)),
        ("prep", o(&[("x_m", n(1.2)), ("y_m", n(4.46))])),
    ])
}

/// `operation.heat` for the mall kitchen (request inputs for the test).
fn heat_block() -> JsonValue {
    o(&[
        ("stations", stations()),
        ("room_air_speed_m_s", n(0.15)),
        (
            "shift",
            o(&[
                ("from_h", n(9.0)),
                ("to_h", n(21.5)),
                // Four cooks at ASHRAE's heavy-work gains (185 W sensible, 285 W latent each) and
                // about 1 W per square foot of lighting over the 37 m2 kitchen.
                ("people_sensible_w", n(740.0)),
                ("people_latent_w", n(1_140.0)),
                ("lighting_w", n(400.0)),
            ]),
        ),
        // The dining room the 15 % transfer air comes from: 75 F at 50 % RH.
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

fn with_heat(text: &str, heat: JsonValue) -> String {
    let mut req = parse_canonical_json(text).expect("request");
    let op = obj_mut(&mut req).get_mut("operation").expect("operation");
    obj_mut(op).insert("heat".to_owned(), heat);
    write_canonical_json(&req).expect("encode request")
}

fn crossed(row: &JsonValue) -> Vec<String> {
    obj(row)
        .get("crossed")
        .map(|c| arr(c).iter().map(|x| st(x).to_owned()).collect())
        .unwrap_or_default()
}

#[test]
#[allow(clippy::too_many_lines)]
fn mall_line_heat_map_flags_the_hot_stations_and_the_what_if_shows_each_fix() {
    let climate = climate_path();
    let text = with_heat(&request(&climate, true, heat_release()), heat_block());
    let (code, output, report, wall_ms) = kitchen_run("heat", &text);
    assert_eq!(code, Some(0), "{output}");
    let report = report.expect("report");
    let heat = at(&report, &["heat"]);
    assert_eq!(st(at(heat, &["basis"])), "ungraded");
    // The make-up air is the plant on the climate file's hottest day (3 July, 35 C).
    let (month, day) = (
        num(at(heat, &["makeup_air", "month"])),
        num(at(heat, &["makeup_air", "day"])),
    );
    assert!(
        (month - 7.0).abs() < 0.5 && (day - 3.0).abs() < 0.5,
        "{month}-{day}"
    );
    let notes: Vec<&str> = arr(at(heat, &["not_computed"])).iter().map(st).collect();
    assert!(notes.iter().any(|s| s.contains("heatlamp-1")), "{notes:?}");
    let mut peaks = BTreeMap::new();
    for day in arr(at(heat, &["day_types"])) {
        let d = st(at(day, &["day_type"]));
        let hours = arr(at(day, &["room", "hours"]));
        let air = |h: usize| num(at(&hours[h], &["air_k"]));
        assert!(
            air(12) > air(4) + 3.0,
            "{d}: lunch {} vs night {}",
            air(12),
            air(4)
        );
        println!(
            "case=mall-heat-room day={d} air_04_k={:.3} air_12_k={:.3} peak_air_k={:.3} peak_rh={:.3} \
             peak_heat_w={:.1} supply_dry_kg_s={:.3}",
            air(4),
            air(12),
            num(at(day, &["room", "peak_air_k"])),
            num(at(day, &["room", "peak_rh"])),
            num(at(day, &["room", "peak_heat_w"])),
            num(at(day, &["room", "supply_dry_kg_s"]))
        );
        for station in arr(at(day, &["stations"])) {
            let id = st(at(station, &["station_id"]));
            let rows = arr(at(station, &["hours"]));
            // Before the line lights every station is the room.
            let (g4, a4) = (
                num(at(&rows[4], &["globe_k"])),
                num(at(&rows[4], &["air_k"])),
            );
            assert!(
                (g4 - a4).abs() <= 0.0015,
                "{d} {id}: globe {g4} vs air {a4}"
            );
            // Only staffed hours (09:00-21:30) are screened.
            for (h, row) in rows.iter().enumerate() {
                if !(9..22).contains(&h) {
                    assert!(obj(row).get("crossed").is_none(), "{d} {id} hour {h}");
                }
            }
            let p = at(station, &["peak"]);
            let hour = num(at(p, &["hour"]));
            println!(
                "case=mall-heat day={d} station={id} peak_hour={hour} air_k={:.3} globe_k={:.3} \
                 mrt_k={:.3} wbgt_k={:.3} heat_index_k={:.3} rh={:.3} crossed={:?} \
                 hours_in_scope={} hours_high_radiant={} hours_control={}",
                num(at(p, &["air_k"])),
                num(at(p, &["globe_k"])),
                num(at(p, &["mrt_k"])),
                num(at(p, &["wbgt_k"])),
                num(at(p, &["heat_index_k"])),
                num(at(p, &["rh"])),
                crossed(&rows[hour as usize]),
                num(at(station, &["hours_in_scope"])),
                num(at(station, &["hours_high_radiant"])),
                num(at(station, &["hours_control"]))
            );
            peaks.insert(
                (d.to_owned(), id.to_owned()),
                (num(at(p, &["globe_k"])), hour),
            );
        }
    }
    for d in ["weekday", "weekend"] {
        let (prep, _) = peaks[&(d.to_owned(), "prep".to_owned())];
        for id in ["fry", "grill"] {
            let (globe, hour) = peaks[&(d.to_owned(), id.to_owned())];
            assert!(globe > prep + 0.5, "{d} {id}: globe {globe} vs prep {prep}");
            assert!((11.0..=19.0).contains(&hour), "{d} {id}: peak at {hour}");
        }
    }
    let heat_flags: Vec<String> = arr(at(&report, &["flags"]))
        .iter()
        .filter(|f| {
            let c = st(at(f, &["code"]));
            c.contains("HEAT") || c.contains("RADIANT")
        })
        .map(|f| format!("{}:{}", st(at(f, &["code"])), st(at(f, &["subject"]))))
        .collect();
    println!(
        "case=mall-heat inputs_blake3={} stations=5 flags={heat_flags:?} wall_ms={wall_ms}",
        b3(&text)
    );
    let (_, _, again, _) = kitchen_run("heat-again", &text);
    assert_eq!(
        at(&again.expect("report"), &["heat"]),
        heat,
        "deterministic"
    );

    // Three fixes through the what-if: the diff carries each one's effect on the heat metrics.
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("kitchen_vent_heat_whatif");
    fs::create_dir_all(&dir).expect("mkdir");
    let (req_path, changes, out) = (
        dir.join("request.json"),
        dir.join("changes.json"),
        dir.join("out"),
    );
    fs::write(&req_path, &text).expect("write request");
    let option =
        |name: &str, op: JsonValue| o(&[("name", s(name)), ("ops", JsonValue::Array(vec![op]))]);
    let shield = || o(&[("top_transmittance", n(0.3))]);
    let set = o(&[
        ("schema", s("frankensim.kitchen_changes.v1")),
        (
            "objective",
            o(&[("metric", s("heat[weekday].stations[grill].peak.wbgt_k"))]),
        ),
        (
            "options",
            JsonValue::Array(vec![
                option(
                    "Shield the fryer and griddle tops",
                    o(&[
                        ("op", s("set_operation")),
                        (
                            "patch",
                            o(&[(
                                "heat",
                                o(&[(
                                    "shields",
                                    o(&[("fryer-twin-1", shield()), ("griddle-24-1", shield())]),
                                )]),
                            )]),
                        ),
                    ]),
                ),
                option(
                    "Close both end panels",
                    o(&[
                        ("op", s("set_hood")),
                        ("hood_id", s(HOOD)),
                        ("operation", o(&[("side_panel_fraction", n(1.0))])),
                    ]),
                ),
                option(
                    "Cool the make-up air to 68 F",
                    o(&[
                        ("op", s("set_operation")),
                        (
                            "patch",
                            o(&[(
                                "ventilation",
                                o(&[(
                                    "tempering",
                                    o(&[("cooling", o(&[("setpoint_k", n(f_k(68.0)))]))]),
                                )]),
                            )]),
                        ),
                    ]),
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
    let json = parse_canonical_json(
        &fs::read_to_string(out.join("kitchen_whatif.json")).expect("read whatif"),
    )
    .expect("parse whatif");
    let mut delta = BTreeMap::new();
    for option in arr(at(&json, &["options"])) {
        let name = st(at(option, &["name"])).to_owned();
        let changes: Vec<(String, f64)> = arr(at(option, &["metric_changes"]))
            .iter()
            .filter(|c| st(at(c, &["path"])).starts_with("heat["))
            .map(|c| (st(at(c, &["path"])).to_owned(), num(at(c, &["delta"]))))
            .collect();
        let pick = |path: &str| changes.iter().find(|(p, _)| p == path).map(|c| c.1);
        let grill = pick("heat[weekday].stations[grill].peak.globe_k");
        let room = pick("heat[weekday].room.peak_air_k");
        let cleared: Vec<String> = arr(at(option, &["flags_cleared"]))
            .iter()
            .map(|f| format!("{}:{}", st(at(f, &["code"])), st(at(f, &["subject"]))))
            .collect();
        println!(
            "case=mall-heat-whatif option={name:?} heat_metrics_changed={} grill_peak_globe_delta_k={grill:?} \
             room_peak_air_delta_k={room:?} flags_cleared={cleared:?}",
            changes.len()
        );
        delta.insert(name, (grill, room));
    }
    let (grill, room) = delta["Shield the fryer and griddle tops"];
    assert!(grill.is_some_and(|d| d < -0.1), "shield: {grill:?}");
    assert!(
        room.is_none(),
        "a shield moves no heat out of the room: {room:?}"
    );
    let (_, room) = delta["Cool the make-up air to 68 F"];
    assert!(
        room.is_some_and(|d| d < -0.5),
        "cooler make-up air: {room:?}"
    );
    println!(
        "case=mall-heat-whatif inputs_blake3={} changes_blake3={} options=3 wall_ms={wall_ms}",
        b3(&text),
        b3(&set_text)
    );
}
