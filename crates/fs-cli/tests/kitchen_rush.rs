//! End to end for `frankensim kitchen-rush` (bead `frankensim-hzfis.5.2`): a synthetic two-hour
//! lunch replayed through the mall exemplar kitchen along the committed menu routes in
//! `tests/kitchen_rush/menu_routes.json` (griddle burgers with time on the griddle after the cook
//! steps away, frozen shoestring fries to the F1361 30 % weight loss, chicken tenders to a 165 F
//! core). The mall's gas twin fryer is swapped for an electric twin of two 17 kW 50-lb vats, the
//! fryer the F1361 grades.
//!
//! The tickets are made here, so no POS data sits in the repo: 140 checks from 11:00 to 13:00,
//! one every 90 s, then 60 s, a 30 s peak from 12:00 to 12:30 and 60 s again, each with a
//! cheeseburger (two on every third), fries (two on every fourth), tenders on every fifth, a
//! fountain drink per guest and a shake on every seventh (both made at the counter, so ignored),
//! and on every tenth a side of fries rung in two minutes later.
//!
//! Each case logs one line (case id, input blake3 digests, headline numbers, flags, wall ms); the
//! lunch also logs one line per 15 minutes (tickets, p90, binding station, oil low point), and the
//! what-if (`frankensim-hzfis.5.3`: a second twin, higher-input vats, one more fry cook, replayed
//! on the same tickets by `kitchen-whatif --rush`) one line per option.

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use fs_blake3::hash_bytes;
use fs_cli::kitchen_run::KITCHEN_RUN_REQUEST_SCHEMA;
use fs_cli::kitchen_rush::{KITCHEN_RUSH_FILE, KITCHEN_RUSH_SCHEMA};
use fs_cli::kitchen_whatif::facings_from_scene3d;
use fs_scenario::kitchen::{JsonValue, parse_canonical_json, write_canonical_json};

const INCH_M: f64 = 0.0254;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn routes_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/kitchen_rush/menu_routes.json")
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

/// A number, or NaN for null (an unfinished ticket time).
fn num_or_nan(v: &JsonValue) -> f64 {
    match v {
        JsonValue::Null => f64::NAN,
        other => num(other),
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

fn o(pairs: Vec<(&str, JsonValue)>) -> JsonValue {
    JsonValue::Object(pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
}

fn encode(v: &JsonValue) -> String {
    write_canonical_json(v).expect("encode")
}

fn f_to_k(f: f64) -> f64 {
    (f - 32.0) / 1.8 + 273.15
}

/// The mall exemplar, faced as its scene3d places it, with its twin fryer electric (the rush
/// reads a fixture's id and heating source), an 11:00-13:00 lunch from a 10:30 switch-on, and an
/// 8-minute p90 target.
fn request_text() -> String {
    request_text_until(13.5)
}

/// The mall's lunch request with service ending at `end_h` hours (stations on at 10:30).
fn request_text_until(end_h: f64) -> String {
    let mut assembly = read_json("assets/kitchens/exemplars/mall_qsr_400/mall_qsr_400.fsim.json");
    facings_from_scene3d(
        &mut assembly,
        &read_json("assets/kitchens/exemplars/mall_qsr_400/mall_qsr_400.scene3d.v1.json"),
    )
    .expect("the mall's facings");
    let JsonValue::Object(a) = &mut assembly else {
        panic!("assembly object");
    };
    let Some(JsonValue::Array(fixtures)) = a.get_mut("fixtures") else {
        panic!("fixtures array");
    };
    let fryer = fixtures
        .iter_mut()
        .find(|f| st(at(f, &["fixture_id"])) == "fryer-twin-1")
        .expect("the mall's twin fryer");
    let JsonValue::Object(f) = fryer else {
        panic!("fixture object");
    };
    f.insert("heating_source".to_owned(), s("ElectricResistance"));
    f.insert("gas_header_id".to_owned(), JsonValue::Null);
    f.insert("rated_power_w".to_owned(), n(34_000.0));
    let rush = o(vec![
        ("room_k", n(f_to_k(75.0))),
        ("site_elevation_m", n(30.0)),
        ("stations_on_s", n(10.5 * 3_600.0)),
        ("end_s", n(end_h * 3_600.0)),
        ("p90_target_min", n(8.0)),
        (
            "cooks",
            o(vec![
                ("build", n(2.0)),
                ("expo", n(1.0)),
                ("fry", n(1.0)),
                ("grill", n(1.0)),
            ]),
        ),
        ("models", o(vec![("fryer-twin-1", twin_vats(17_000.0))])),
    ]);
    encode(&o(vec![
        ("schema", s(KITCHEN_RUN_REQUEST_SCHEMA)),
        ("assembly", assembly),
        ("operation", o(vec![("rush", rush)])),
    ]))
}

/// The model of an electric twin: two 50-lb vats of `rated_w` each.
fn twin_vats(rated_w: f64) -> JsonValue {
    o(vec![
        ("kind", s("fryer")),
        ("units", n(2.0)),
        ("oil", s("canola-refined")),
        ("rated_w", n(rated_w)),
        ("element_rated_v", n(208.0)),
        ("supply_v", n(208.0)),
        ("active_oil_kg", n(17.9)),
        ("coldzone_oil_kg", n(4.78)),
        ("vat_width_m", n(14.0 * INCH_M)),
        ("vat_depth_m", n(18.0 * INCH_M)),
        ("vat_height_m", n(7.5 * INCH_M)),
        ("setpoint_k", n(f_to_k(350.0))),
        ("frypot_sheet_m", n(0.0781 * INCH_M)),
        ("thermostat_differential_k", n(4.0 / 1.8)),
        ("sensor_tau_s", n(20.0)),
    ])
}

fn stamp(t: u32) -> String {
    format!(
        "2026-11-20T{:02}:{:02}:{:02}",
        t / 3_600,
        t / 60 % 60,
        t % 60
    )
}

/// The lunch's POS export and its number of checks.
fn tickets_csv() -> (String, usize) {
    let mut csv = String::from("Check,Opened,Item,Qty,Guests\n");
    let (mut t, mut i) = (11 * 3_600u32, 0u32);
    while t < 13 * 3_600 {
        let gap = if t < 11 * 3_600 + 1_800 {
            90
        } else if t < 12 * 3_600 || t >= 12 * 3_600 + 1_800 {
            60
        } else {
            30
        };
        let (check, guests, now) = (format!("A{}", 1_001 + i), 1 + i % 3, stamp(t));
        let mut row = |item: &str, qty: u32, at: &str| {
            csv.push_str(&format!("{check},{at},{item},{qty},{guests}\n"));
        };
        row("Cheeseburger", 1 + u32::from(i % 3 == 0), &now);
        row("Fries", 1 + u32::from(i % 4 == 1), &now);
        if i % 5 == 2 {
            row("Chicken Tenders", 1, &now);
        }
        row("\"Fountain Drink, 21 oz\"", guests, &now);
        if i % 7 == 3 {
            row("Shake", 1, &now);
        }
        if i % 10 == 9 {
            row("Fries", 1, &stamp(t + 120));
        }
        t += gap;
        i += 1;
    }
    (csv, i as usize)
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

#[test]
#[allow(clippy::too_many_lines)]
fn cli_replays_a_two_hour_mall_lunch() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("kitchen_rush_cli");
    fs::create_dir_all(&dir).expect("mkdir");
    let (req, tickets, out) = (
        dir.join("request.json"),
        dir.join("tickets.csv"),
        dir.join("out"),
    );
    let (request, (csv, checks)) = (request_text(), tickets_csv());
    fs::write(&req, &request).expect("write request");
    fs::write(&tickets, &csv).expect("write tickets");
    let routes = routes_path();
    let routes_text = fs::read_to_string(&routes).expect("read routes");
    let started = Instant::now();
    let run = frankensim(&[
        OsStr::new("kitchen-rush"),
        req.as_os_str(),
        tickets.as_os_str(),
        routes.as_os_str(),
        out.as_os_str(),
    ]);
    let wall_ms = started.elapsed().as_millis();
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert_eq!(
        run.status.code(),
        Some(0),
        "{stdout}{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(
        stdout.contains("status=ok") && stdout.contains("rush_blake3="),
        "{stdout}"
    );
    let report =
        parse_canonical_json(&fs::read_to_string(out.join(KITCHEN_RUSH_FILE)).expect("read"))
            .expect("report parses");
    assert_eq!(st(at(&report, &["schema"])), KITCHEN_RUSH_SCHEMA);
    assert_eq!(
        st(at(&report, &["authority"])),
        "PreOperationalDesignScreen/NoRegulatoryCertification"
    );
    assert_eq!(st(at(&report, &["evidence_color"])), "Estimated");
    assert_eq!(
        st(at(&report, &["inputs", "tickets_blake3"])),
        hash_bytes(csv.as_bytes()).to_string(),
        "the report names the export it read"
    );

    // Conservation: every check finishes in the half hour after the last, or is listed open.
    let t = at(&report, &["tickets"]);
    let (count, done, open) = (
        num(at(t, &["count"])),
        num(at(t, &["completed"])),
        num(at(t, &["unfinished"])),
    );
    assert_eq!(count as usize, checks);
    assert_eq!((done + open) as usize, checks);
    assert_eq!(arr(at(&report, &["unfinished"])).len(), open as usize);
    assert_eq!(open as usize, 0, "the lunch clears by 13:30");
    let service = at(&report, &["service"]);
    assert!(
        num(at(service, &["rows_out_of_order"])) > 0.0,
        "the late sides are out of order"
    );
    assert!(
        num(at(service, &["ignored_items", "Fountain Drink, 21 oz"])) > 0.0,
        "the quoted drink is read and set aside"
    );
    // A burger is 25 s on the griddle with the cook, 150 s without, 35 s built and 10 s at the
    // pass, so no check can take less than 3.67 min.
    let (p50, p90, max) = (
        num(at(t, &["p50_min"])),
        num(at(t, &["p90_min"])),
        num(at(t, &["max_min"])),
    );
    assert!(
        p50 >= 220.0 / 60.0 && p50 <= p90 && p90 <= max,
        "{p50} {p90} {max}"
    );

    // The fryer: two vats of two baskets, oil pulled below the thermostat band by the drops.
    let stations = arr(at(&report, &["stations"]));
    let fryer = stations
        .iter()
        .find(|x| st(at(x, &["station"])) == "fryer-twin-1")
        .expect("fryer row");
    assert_eq!(st(at(fryer, &["kind"])), "fryer");
    assert_eq!(num(at(fryer, &["vats"])) as usize, 2);
    assert_eq!(num(at(fryer, &["baskets"])) as usize, 4);
    let setpoint_k = f_to_k(350.0);
    let oil_low_k = num(at(fryer, &["oil_low_k"]));
    assert!(oil_low_k < setpoint_k - 2.0, "oil low {oil_low_k} K");
    let traces = arr(at(fryer, &["oil_trace", "vats_k"]));
    assert_eq!(traces.len(), 2);
    for v in traces {
        let k: Vec<f64> = arr(v).iter().map(num).collect();
        assert!(k.len() > 150, "a sample a minute from 10:31 past 13:00");
        assert!(
            k[0] < setpoint_k - 20.0,
            "a minute after switch-on the vat is still heating"
        );
        // The thermostat reads the oil through a 20 s probe lag, so a full-power preheat climbing
        // about 0.3 K/s runs past the band by several kelvin before the elements switch off.
        let top = k.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            top < setpoint_k + 10.0,
            "the thermostat holds the oil, top {top} K"
        );
    }
    let mean_cook = num(at(fryer, &["mean_cook_s"]));
    assert!(
        (60.0..600.0).contains(&mean_cook),
        "a basket of fries or tenders cooks for minutes, {mean_cook} s"
    );

    // Per 15 minutes of arrivals: eight rows, every check in one, the peak slower than the start.
    let intervals = arr(at(&report, &["intervals"]));
    assert_eq!(intervals.len(), 8);
    let total: f64 = intervals.iter().map(|r| num(at(r, &["tickets"]))).sum();
    assert_eq!(total as usize, checks);
    for r in intervals {
        let lows: Vec<String> = obj(at(r, &["oil_low"]))
            .iter()
            .map(|(k, v)| format!("{k}={:.1}F", num(at(v, &["f"]))))
            .collect();
        println!(
            "interval={} tickets={} p50_min={} p90_min={} max_min={} binding={} binding_wait_min={} oil_low={}",
            st(at(r, &["start"])),
            num(at(r, &["tickets"])),
            num_or_nan(at(r, &["p50_min"])),
            num_or_nan(at(r, &["p90_min"])),
            num_or_nan(at(r, &["max_min"])),
            match at(r, &["binding_station"]) {
                JsonValue::Null => "none",
                v => st(v),
            },
            num(at(r, &["binding_wait_min"])),
            lows.join(",")
        );
        let (a, b, c) = (
            num(at(r, &["p50_min"])),
            num(at(r, &["p90_min"])),
            num(at(r, &["max_min"])),
        );
        assert!(a <= b && b <= c, "{a} {b} {c}");
    }
    let p90_at = |start: &str| {
        intervals
            .iter()
            .find(|r| st(at(r, &["start"])) == start)
            .map(|r| num(at(r, &["p90_min"])))
            .expect("interval")
    };
    assert!(
        p90_at("12:15") > p90_at("11:00"),
        "the 30-second peak queues: p90 {} min at 12:15 against {} min at 11:00",
        p90_at("12:15"),
        p90_at("11:00")
    );

    // The service and the passing trial include every guest once, through final completion.
    let guests: usize = (0..checks).map(|i| 1 + i % 3).sum();
    let check_rates = |row: &JsonValue| {
        let hours = num(at(row, &["elapsed_s"])) / 3_600.0;
        for (field, total) in [
            ("completed_tickets_per_hour", checks),
            ("completed_covers_per_hour", guests),
        ] {
            assert!((num(at(row, &[field])) * hours - total as f64).abs() < 0.002);
        }
    };
    check_rates(t);
    let a = at(&report, &["achievable"]);
    let status = st(at(a, &["status"]));
    assert!(
        [
            "bracketed",
            "met_at_eight_times_the_rate",
            "missed_at_an_eighth_of_the_rate"
        ]
        .contains(&status)
    );
    if status == "bracketed" {
        check_rates(a);
        assert!(num(at(a, &["completed_covers_per_hour"])) < num(at(a, &["covers_per_hour"])));
        assert!(num(at(a, &["tickets_per_hour"])) < num(at(a, &["tickets_per_hour_missed"])));
        assert!(num(at(a, &["covers_per_hour"])) > num(at(a, &["tickets_per_hour"])));
    }
    assert!(
        arr(at(&report, &["not_computed"])).is_empty(),
        "a target and a covers column leave nothing out"
    );
    let cooks: Vec<String> = arr(at(&report, &["cooks"]))
        .iter()
        .map(|c| {
            format!(
                "{}={:.2}",
                st(at(c, &["group"])),
                num(at(c, &["utilization"]))
            )
        })
        .collect();
    println!(
        "case=mall-lunch inputs_blake3={}/{}/{} checks={checks} p50_min={p50} p90_min={p90} \
         max_min={max} fryer_oil_low_f={:.1} fryer_mean_cook_s={mean_cook} fryer_basis=\"{}\" \
         cooks={} achievable={status} tickets_per_hour={} covers_per_hour={} runs={} \
         flags=unfinished:{open} wall_ms={wall_ms}",
        b3(&request),
        b3(&csv),
        b3(&routes_text),
        (oil_low_k - 273.15) * 1.8 + 32.0,
        st(at(fryer, &["basis"])),
        cooks.join(","),
        num_or_nan(at(a, &["tickets_per_hour"])),
        num_or_nan(at(a, &["covers_per_hour"])),
        num(at(a, &["runs"])),
    );
}

/// The bead's budget case: a four-hour service of 1,000 checks, one every 14.4 s from 10:30 (when
/// the stations switch on) to 14:30, each a cheeseburger and fries with tenders on every fifth.
/// That is more than the mall's line can cook, so checks are still open at the horizon; every
/// one is accounted for either way. The wall time is logged against the bead's "runs in
/// seconds"; a debug build on a shared worker is no place to assert it.
#[test]
fn cli_replays_a_thousand_checks_over_four_hours() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("kitchen_rush_budget");
    fs::create_dir_all(&dir).expect("mkdir");
    let (req, tickets, out) = (
        dir.join("request.json"),
        dir.join("tickets.csv"),
        dir.join("out"),
    );
    let request = request_text_until(14.5);
    let mut csv = String::from("Check,Opened,Item,Qty,Guests\n");
    for i in 0..1_000u32 {
        let (check, at) = (
            format!("B{}", 1_001 + i),
            stamp(10 * 3_600 + 1_800 + i * 72 / 5),
        );
        csv.push_str(&format!("{check},{at},Cheeseburger,1,1\n"));
        csv.push_str(&format!("{check},{at},Fries,1,1\n"));
        if i % 5 == 4 {
            csv.push_str(&format!("{check},{at},Chicken Tenders,1,1\n"));
        }
    }
    fs::write(&req, &request).expect("write request");
    fs::write(&tickets, &csv).expect("write tickets");
    let started = Instant::now();
    let run = frankensim(&[
        OsStr::new("kitchen-rush"),
        req.as_os_str(),
        tickets.as_os_str(),
        routes_path().as_os_str(),
        out.as_os_str(),
    ]);
    let wall_ms = started.elapsed().as_millis();
    assert_eq!(
        run.status.code(),
        Some(0),
        "{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let report =
        parse_canonical_json(&fs::read_to_string(out.join(KITCHEN_RUSH_FILE)).expect("read"))
            .expect("report parses");
    let t = at(&report, &["tickets"]);
    let (count, done, open) = (
        num(at(t, &["count"])),
        num(at(t, &["completed"])),
        num(at(t, &["unfinished"])),
    );
    assert_eq!(count as usize, 1_000);
    assert_eq!(
        (done + open) as usize,
        1_000,
        "every check completes or is listed open"
    );
    assert_eq!(arr(at(&report, &["unfinished"])).len(), open as usize);
    let intervals = arr(at(&report, &["intervals"]));
    assert_eq!(intervals.len(), 16, "four hours of 15-minute rows");
    let total: f64 = intervals.iter().map(|r| num(at(r, &["tickets"]))).sum();
    assert_eq!(total as usize, 1_000);
    println!(
        "case=budget-1000-checks-4h inputs_blake3={}/{} completed={done} unfinished={open} \
         p90_min={} achievable={} runs={} wall_ms={wall_ms}",
        b3(&request),
        b3(&csv),
        num_or_nan(at(t, &["p90_min"])),
        st(at(&report, &["achievable", "status"])),
        num(at(&report, &["achievable", "runs"])),
    );
}

#[test]
fn cli_refuses_a_malformed_row_by_its_number() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("kitchen_rush_cli_refusal");
    fs::create_dir_all(&dir).expect("mkdir");
    let (req, tickets) = (dir.join("request.json"), dir.join("tickets.csv"));
    let request = request_text();
    fs::write(&req, &request).expect("write request");
    let csv = "Check,Opened,Item,Qty,Guests\n\
               A1,2026-11-20T11:00:00,Cheeseburger,1,2\n\
               A1,2026-11-20T11:00:00,Fries,1,2\n\
               A2,2026-11-20T11:01:00,Cheeseburger,two,1\n";
    fs::write(&tickets, csv).expect("write tickets");
    let started = Instant::now();
    let run = frankensim(&[
        OsStr::new("--json"),
        OsStr::new("kitchen-rush"),
        req.as_os_str(),
        tickets.as_os_str(),
        routes_path().as_os_str(),
        dir.join("out").as_os_str(),
    ]);
    let stderr = String::from_utf8_lossy(&run.stderr);
    println!(
        "case=malformed-row inputs_blake3={}/{} exit={:?} flags=refused wall_ms={} stderr={}",
        b3(&request),
        b3(csv),
        run.status.code(),
        started.elapsed().as_millis(),
        stderr.trim()
    );
    assert_eq!(run.status.code(), Some(4));
    assert!(
        stderr.contains("tickets.csv row 4") && stderr.contains("quantity"),
        "{stderr}"
    );
    assert!(!dir.join("out").join(KITCHEN_RUSH_FILE).exists());
}

/// A second electric twin like the first, at the far end of the hood's cook line.
fn second_twin(request: &str) -> JsonValue {
    let req = parse_canonical_json(request).expect("request");
    let mut twin = arr(at(&req, &["assembly", "fixtures"]))
        .iter()
        .find(|f| st(at(f, &["fixture_id"])) == "fryer-twin-1")
        .expect("the twin")
        .clone();
    let JsonValue::Object(f) = &mut twin else {
        panic!("fixture object");
    };
    f.insert("fixture_id".to_owned(), s("fryer-twin-2"));
    f.insert("y_mm".to_owned(), n(3_480.0));
    twin
}

fn read_report(path: &std::path::Path) -> JsonValue {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    parse_canonical_json(&text).expect("report parses")
}

/// `frankensim-hzfis.5.3`: three changes to the lunch kitchen replayed through the rush on the
/// same tickets by `kitchen-whatif --rush`, ranked by the p90 ticket time.
#[test]
#[allow(clippy::too_many_lines)]
fn cli_ranks_three_lunch_options_by_p90() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("kitchen_rush_whatif");
    fs::create_dir_all(&dir).expect("mkdir");
    let (req, tickets, changes, out, direct) = (
        dir.join("request.json"),
        dir.join("tickets.csv"),
        dir.join("changes.json"),
        dir.join("out"),
        dir.join("direct"),
    );
    let (request, (csv, _)) = (request_text(), tickets_csv());
    let op = |name: &str, fields: Vec<(&str, JsonValue)>| {
        let mut pairs = vec![("op", s(name))];
        pairs.extend(fields);
        o(pairs)
    };
    let on_rush = |patch: JsonValue| op("set_operation", vec![("patch", o(vec![("rush", patch)]))]);
    let bank = JsonValue::Array(vec![s("fryer-twin-1"), s("fryer-twin-2")]);
    let options = vec![
        (
            "A second twin fryer",
            vec![
                op("add_fixture", vec![("fixture", second_twin(&request))]),
                on_rush(o(vec![(
                    "models",
                    o(vec![("fryer-twin-2", twin_vats(17_000.0))]),
                )])),
                op(
                    "set_routes",
                    vec![(
                        "patch",
                        o(vec![(
                            "stations",
                            o(vec![("fryer-twin-1", o(vec![("fixtures", bank)]))]),
                        )]),
                    )],
                ),
            ],
        ),
        (
            "Higher-input vats (21 kW)",
            vec![
                op(
                    "swap_fixture",
                    vec![
                        ("fixture_id", s("fryer-twin-1")),
                        ("fixture", o(vec![("rated_power_w", n(42_000.0))])),
                    ],
                ),
                on_rush(o(vec![(
                    "models",
                    o(vec![("fryer-twin-1", o(vec![("rated_w", n(21_000.0))]))]),
                )])),
            ],
        ),
        (
            "One more fry cook",
            vec![on_rush(o(vec![("cooks", o(vec![("fry", n(2.0))]))]))],
        ),
    ];
    let changes_text = encode(&o(vec![
        ("schema", s("frankensim.kitchen_changes.v1")),
        ("objective", o(vec![("metric", s("rush.tickets.p90_min"))])),
        (
            "options",
            JsonValue::Array(
                options
                    .into_iter()
                    .map(|(name, ops)| o(vec![("name", s(name)), ("ops", JsonValue::Array(ops))]))
                    .collect(),
            ),
        ),
    ]));
    fs::write(&req, &request).expect("write request");
    fs::write(&tickets, &csv).expect("write tickets");
    fs::write(&changes, &changes_text).expect("write changes");
    let routes = routes_path();
    let started = Instant::now();
    let run = frankensim(&[
        OsStr::new("kitchen-whatif"),
        OsStr::new("--rush"),
        tickets.as_os_str(),
        routes.as_os_str(),
        req.as_os_str(),
        changes.as_os_str(),
        out.as_os_str(),
    ]);
    let wall_ms = started.elapsed().as_millis();
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert_eq!(
        run.status.code(),
        Some(0),
        "{stdout}{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let json = read_report(&out.join("kitchen_whatif.json"));
    let base = read_report(&out.join("base.kitchen_run.json"));
    let base_p90 = num(at(&base, &["rush", "tickets", "p90_min"]));
    let base_covers = num_or_nan(at(&base, &["rush", "achievable", "covers_per_hour"]));
    // The rush inside the what-if is kitchen-rush's own replay, byte for byte.
    let alone = frankensim(&[
        OsStr::new("kitchen-rush"),
        req.as_os_str(),
        tickets.as_os_str(),
        routes.as_os_str(),
        direct.as_os_str(),
    ]);
    assert_eq!(alone.status.code(), Some(0));
    assert_eq!(
        encode(at(&base, &["rush"])),
        encode(&read_report(&direct.join(KITCHEN_RUSH_FILE))),
        "the base's rush section is kitchen-rush's report"
    );
    let rows = arr(at(&json, &["options"]));
    assert_eq!(rows.len(), 3);
    // Ranked by the p90 after the change, lower first, ties by name, not computed last.
    let mut by_p90: Vec<(f64, &str)> = rows
        .iter()
        .map(|r| {
            (
                num_or_nan(at(r, &["objective", "after"])),
                st(at(r, &["name"])),
            )
        })
        .collect();
    by_p90.sort_by(|a, b| match (a.0.is_nan(), b.0.is_nan()) {
        (false, false) => a.0.total_cmp(&b.0).then(a.1.cmp(b.1)),
        (true, true) => a.1.cmp(b.1),
        (false, true) => std::cmp::Ordering::Less,
        (true, false) => std::cmp::Ordering::Greater,
    });
    let ranking: Vec<&str> = arr(at(&json, &["ranking"])).iter().map(st).collect();
    assert_eq!(ranking, by_p90.iter().map(|x| x.1).collect::<Vec<_>>());
    for (i, r) in rows.iter().enumerate() {
        let name = st(at(r, &["name"]));
        let report = read_report(&out.join(st(at(r, &["report_file"]))));
        let before = num(at(r, &["objective", "before"]));
        let after = num_or_nan(at(r, &["objective", "after"]));
        assert_eq!(before.to_bits(), base_p90.to_bits(), "{name}: base p90");
        assert_eq!(
            after.to_bits(),
            num_or_nan(at(&report, &["rush", "tickets", "p90_min"])).to_bits(),
            "{name}: the objective is the option's own rush p90"
        );
        let covers = num_or_nan(at(&report, &["rush", "achievable", "covers_per_hour"]));
        let rush_changes: Vec<&str> = arr(at(r, &["metric_changes"]))
            .iter()
            .map(|c| st(at(c, &["path"])))
            .filter(|p| p.starts_with("rush."))
            .collect();
        let gained: Vec<String> = arr(at(r, &["flags_gained"]))
            .iter()
            .map(|f| format!("{}:{}", st(at(f, &["code"])), st(at(f, &["subject"]))))
            .collect();
        let peak = arr(at(&report, &["rush", "intervals"]))
            .iter()
            .find(|row| st(at(row, &["start"])) == "12:15")
            .map_or("none", |row| match at(row, &["binding_station"]) {
                JsonValue::String(x) => x.as_str(),
                _ => "none",
            });
        println!(
            "case=whatif-rush option={name:?} rank={} inputs_blake3={}/{}/{} p90_min={before}->{after} \
             covers_per_hour={base_covers}->{covers} binding_12_15={peak} rush_metrics_changed={} \
             flags_gained={gained:?} wall_ms={wall_ms}",
            num(at(r, &["rank"])),
            b3(&request),
            b3(&csv),
            b3(&changes_text),
            rush_changes.len()
        );
        // A basket drop takes no hands time and this menu's fry steps hold no cook, so a second
        // fry cook changes nothing: the fryers, not the cooks, set the fry station's pace.
        if name == "One more fry cook" {
            assert!(
                rush_changes.is_empty(),
                "{name}: the rush changed {rush_changes:?}"
            );
        } else {
            assert!(!rush_changes.is_empty(), "{name}: the rush changed");
        }
        // Each option adds fry capacity and nothing else the rush sees.
        assert!(
            after <= before,
            "{name}: p90 {after} min against {before} min"
        );
        let routes_file = out.join(format!("option-{:02}.menu_routes.json", i + 1));
        assert_eq!(
            routes_file.exists(),
            name == "A second twin fryer",
            "{name}: only a set_routes option writes its routes"
        );
    }
    println!(
        "case=whatif-rush-ranking ranking={ranking:?} base_p90_min={base_p90} \
         base_covers_per_hour={base_covers} wall_ms={wall_ms}"
    );
}
