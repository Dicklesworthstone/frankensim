//! `frankensim kitchen-run` (`frankensim-2scha`): the five exemplar kitchens
//! screened from their data files, with facings taken from each exemplar's
//! `scene3d.v1.json` fixture yaw, plus planted negatives.

use std::collections::BTreeMap;
use std::f64::consts::FRAC_PI_2;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use fs_cli::kitchen_run::{KITCHEN_RUN_REQUEST_SCHEMA, screen_request};
use fs_scenario::kitchen::{JsonValue, parse_canonical_json, write_canonical_json};

const EXEMPLARS: [&str; 5] = [
    "mall_qsr_400",
    "freestanding_qsr_1450",
    "fast_casual_1100",
    "fine_dining_950",
    "commissary_catering_3200",
];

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

fn names(v: &JsonValue) -> Vec<String> {
    arr(v)
        .iter()
        .map(|x| match x {
            JsonValue::String(t) => t.clone(),
            other => panic!("expected string, got {other:?}"),
        })
        .collect()
}

/// Yaw in the scene3d contract: 0 faces -y, +pi/2 faces +x, pi faces +y.
fn facing_from_yaw(yaw: f64) -> &'static str {
    let quarter = (yaw / FRAC_PI_2).round();
    assert!(
        (yaw - quarter * FRAC_PI_2).abs() < 1.0e-6,
        "non-cardinal yaw {yaw}"
    );
    match (quarter as i64).rem_euclid(4) {
        0 => "-y",
        1 => "+x",
        2 => "+y",
        _ => "-x",
    }
}

/// The exemplar assembly with `front_facing` set from its scene3d poses.
fn exemplar(name: &str) -> JsonValue {
    let mut assembly = read_json(&format!(
        "assets/kitchens/exemplars/{name}/{name}.fsim.json"
    ));
    let scene = read_json(&format!(
        "assets/kitchens/exemplars/{name}/{name}.scene3d.v1.json"
    ));
    let yaw: BTreeMap<String, f64> = arr(at(&scene, &["fixtures"]))
        .iter()
        .map(|f| match at(f, &["fixture_id"]) {
            JsonValue::String(id) => (id.clone(), num(at(f, &["pose", "yaw_rad"]))),
            other => panic!("fixture_id {other:?}"),
        })
        .collect();
    let JsonValue::Array(fixtures) = obj_mut(&mut assembly)
        .get_mut("fixtures")
        .expect("fixtures")
    else {
        panic!("fixtures array");
    };
    for f in fixtures {
        let id = match at(f, &["fixture_id"]) {
            JsonValue::String(id) => id.clone(),
            other => panic!("fixture_id {other:?}"),
        };
        let facing = facing_from_yaw(yaw[&id]);
        obj_mut(f).insert("front_facing".to_owned(), s(facing));
    }
    assembly
}

fn fixture_mut<'a>(assembly: &'a mut JsonValue, id: &str) -> &'a mut BTreeMap<String, JsonValue> {
    let JsonValue::Array(fixtures) = obj_mut(assembly).get_mut("fixtures").expect("fixtures")
    else {
        panic!("fixtures array");
    };
    fixtures
        .iter_mut()
        .map(obj_mut)
        .find(|f| f.get("fixture_id") == Some(&s(id)))
        .unwrap_or_else(|| panic!("no fixture {id}"))
}

fn request(assembly: JsonValue, operation: Option<JsonValue>) -> String {
    let mut pairs = vec![
        ("schema", s(KITCHEN_RUN_REQUEST_SCHEMA)),
        ("assembly", assembly),
    ];
    if let Some(op) = operation {
        pairs.push(("operation", op));
    }
    write_canonical_json(&o(&pairs)).expect("encode request")
}

fn screen(assembly: JsonValue, operation: Option<JsonValue>) -> JsonValue {
    screen_request(&request(assembly, operation)).unwrap_or_else(|e| panic!("screen refused: {e}"))
}

fn row<'a>(rows: &'a JsonValue, key: &str, id: &str) -> &'a JsonValue {
    arr(rows)
        .iter()
        .find(|r| at(r, &[key]) == &s(id))
        .unwrap_or_else(|| panic!("no row {key}={id}"))
}

/// Heat release and hood operation for every heated appliance under every hood.
fn full_hood_operation(assembly: &JsonValue, report: &JsonValue, crossdraft: f64) -> JsonValue {
    let mut heat = Vec::new();
    let mut hoods = Vec::new();
    for hood in arr(at(report, &["hoods"])) {
        let JsonValue::String(hood_id) = at(hood, &["hood_id"]) else {
            panic!()
        };
        hoods.push((
            hood_id.clone(),
            o(&[
                ("crossdraft_m_s", n(crossdraft)),
                ("side_panel_fraction", n(0.0)),
            ]),
        ));
        for id in names(at(hood, &["appliances_under"])) {
            heat.push((
                id,
                o(&[("plume_fraction", n(0.35)), ("radiant_fraction", n(0.25))]),
            ));
        }
    }
    let _ = assembly;
    let to_obj = |v: Vec<(String, JsonValue)>| JsonValue::Object(v.into_iter().collect());
    o(&[("heat_release", to_obj(heat)), ("hoods", to_obj(hoods))])
}

#[test]
fn all_five_exemplars_screen_once_facings_are_supplied() {
    for name in EXEMPLARS {
        let assembly = exemplar(name);
        let report = screen(assembly.clone(), None);
        eprintln!("{name}: {}", write_canonical_json(&report).expect("encode"));
        assert_eq!(at(&report, &["schema"]), &s("frankensim.kitchen_run.v1"));
        assert_eq!(
            at(&report, &["authority"]),
            &s("PreOperationalDesignScreen/NoRegulatoryCertification")
        );
        assert_eq!(at(&report, &["is_commitment"]), &JsonValue::Bool(false));
        assert_eq!(
            at(&report, &["assembly_id"]),
            at(&assembly, &["assembly_id"])
        );
        assert_eq!(
            arr(at(&report, &["circuits"])).len(),
            arr(at(&assembly, &["circuits"])).len(),
            "{name}"
        );
        assert_eq!(
            arr(at(&report, &["hoods"])).len(),
            arr(at(&assembly, &["hoods"])).len(),
            "{name}"
        );
        assert_eq!(
            arr(at(&report, &["walk_ins"])).len(),
            arr(at(&assembly, &["walk_ins"])).len(),
            "{name}"
        );
        assert!(
            names(at(&report, &["layout", "outside_room"])).is_empty(),
            "{name}: fixtures outside the room"
        );
        assert_eq!(
            at(&report, &["demand", "basis"]),
            &s("connected_load_ceiling")
        );
        // Without an operating profile, capture and door infiltration are named as not computed.
        let not_computed = names(at(&report, &["not_computed"]));
        assert!(
            not_computed.iter().any(|t| t.starts_with("hood_capture[")),
            "{name}"
        );
        // Supplying heat release and hood operation for every hood computes every capture.
        let op = full_hood_operation(&assembly, &report, 0.25);
        let with_capture = screen(assembly, Some(op));
        for hood in arr(at(&with_capture, &["hoods"])) {
            if names(at(hood, &["appliances_under"])).is_empty() {
                continue;
            }
            let capture = at(hood, &["capture"]);
            let heated = obj(capture).get("computed") == Some(&JsonValue::Bool(true));
            if heated {
                let eff = num(at(capture, &["capture_efficiency"]));
                assert!(eff > 0.0 && eff <= 1.0, "{name}: capture efficiency {eff}");
                let plume = num(at(capture, &["plume_convective_w"]));
                let split = num(at(capture, &["captured_convective_w"]))
                    + num(at(capture, &["spilled_convective_w"]));
                assert!(
                    (plume - split).abs() <= 1.0e-2 * plume.max(1.0),
                    "{name}: captured+spilled {split} != plume {plume}"
                );
            }
        }
    }
}

#[test]
fn mall_cookline_aisle_is_measured_from_the_fixtures() {
    // Combi front edge at x=776 (faces +x); undercounter front edge at x=1778 (faces -x).
    let report = screen(
        exemplar("mall_qsr_400"),
        Some(o(&[("min_aisle_mm", n(1_067.0))])),
    );
    let aisle = arr(at(&report, &["layout", "aisles"]))
        .iter()
        .find(|a| names(at(a, &["between"])) == ["combi-6pan-1", "undercounter-1"])
        .expect("aisle between combi and undercounter");
    assert_eq!(num(at(aisle, &["clear_mm"])), 1_002.0);
    assert_eq!(at(aisle, &["below_min_aisle"]), &JsonValue::Bool(true));
    // The microwave sits on the combi: it is neither an overlap nor an aisle edge.
    assert!(
        names(at(&report, &["layout", "resting_on_other_fixture"]))
            .contains(&"microwave-1".to_owned())
    );
    assert!(
        arr(at(&report, &["layout", "partial_overlaps"]))
            .iter()
            .all(|ov| !names(at(ov, &["fixtures"])).contains(&"microwave-1".to_owned()))
    );
}

#[test]
fn missing_front_facing_is_refused() {
    let mut assembly = exemplar("mall_qsr_400");
    fixture_mut(&mut assembly, "griddle-24-1").remove("front_facing");
    let err = screen_request(&request(assembly, None)).expect_err("must refuse");
    assert!(
        err.contains("front_facing") && err.contains("griddle-24-1"),
        "{err}"
    );
}

#[test]
fn brand_and_model_names_are_accepted() {
    // Law V-L16 was lifted by the owner (2026-11-28); the old list also
    // refused the plain words "true" and "star".
    let mut assembly = exemplar("mall_qsr_400");
    obj_mut(&mut assembly).insert("assembly_id".to_owned(), s("vulcan-true-star-line"));
    let report = screen_request(&request(assembly, None)).expect("brand names are allowed");
    assert_eq!(at(&report, &["assembly_id"]), &s("vulcan-true-star-line"));
}

#[test]
fn fryer_moved_out_from_under_the_hood_is_flagged_unhooded() {
    let baseline = screen(exemplar("mall_qsr_400"), None);
    assert!(names(at(&baseline, &["type1_appliances_without_type1_hood"])).is_empty());
    let hood = row(at(&baseline, &["hoods"]), "hood_id", "hood-type1-1");
    // The combi needs a Type I hood by the equipment table's exhaust port, not by its name.
    assert!(names(at(hood, &["type1_appliances_under"])).contains(&"combi-6pan-1".to_owned()));
    let mut assembly = exemplar("mall_qsr_400");
    fixture_mut(&mut assembly, "fryer-twin-1").insert("y_mm".to_owned(), n(6_000.0));
    let moved = screen(assembly, None);
    assert_eq!(
        names(at(&moved, &["type1_appliances_without_type1_hood"])),
        ["fryer-twin-1"]
    );
}

#[test]
fn overloaded_circuit_is_reported_not_refused() {
    let base = screen(exemplar("mall_qsr_400"), None);
    let ok = row(at(&base, &["circuits"]), "circuit_id", "ckt-hot-1ph-50a");
    assert_eq!(at(ok, &["over_continuous_limit"]), &JsonValue::Bool(false));
    let mut assembly = exemplar("mall_qsr_400");
    fixture_mut(&mut assembly, "microwave-1").insert("rated_power_w".to_owned(), n(6_000.0));
    let report = screen(assembly, None);
    let hot = row(at(&report, &["circuits"]), "circuit_id", "ckt-hot-1ph-50a");
    // 6000 W + 2700 W on 208 V x 50 A single phase: limit 0.8 * 208 * 50 = 8320 W.
    assert_eq!(num(at(hot, &["connected_w"])), 8_700.0);
    assert_eq!(num(at(hot, &["continuous_limit_w"])), 8_320.0);
    assert_eq!(at(hot, &["over_continuous_limit"]), &JsonValue::Bool(true));
    let findings = names(at(&report, &["utility_limit_findings"]));
    assert!(
        findings
            .iter()
            .any(|f| f.starts_with("NEC_CONTINUOUS_LOAD_EXCEEDED")),
        "{findings:?}"
    );
}

/// A gas appliance that stands on no gas line is missing from every line's load. The report names it.
#[test]
fn a_gas_appliance_without_a_gas_line_is_reported() {
    let load = |report: &JsonValue| {
        arr(at(report, &["gas_headers"]))
            .iter()
            .map(|h| num(at(h, &["connected_firing_w"])))
            .sum::<f64>()
    };
    let shipped = screen(exemplar("mall_qsr_400"), None);
    assert!(!obj(&shipped).contains_key("gas_fixtures_without_header"));
    let mut kitchen = exemplar("mall_qsr_400");
    let fryer = fixture_mut(&mut kitchen, "fryer-twin-1");
    let rating = num(&fryer["rated_power_w"]);
    fryer.remove("gas_header_id").expect("the fryer's gas line");
    let report = screen(kitchen, None);
    assert_eq!(
        names(at(&report, &["gas_fixtures_without_header"])),
        ["fryer-twin-1"]
    );
    assert!((load(&shipped) - load(&report) - rating).abs() < 1e-6 && rating > 0.0);
    let flags = arr(at(&report, &["flags"]));
    assert!(
        flags
            .iter()
            .any(|f| at(f, &["code"]) == &s("GAS_FIXTURE_WITHOUT_HEADER")
                && at(f, &["subject"]) == &s("fryer-twin-1"))
    );
}

#[test]
fn a_fixture_rating_cannot_be_charged_to_the_other_utility() {
    for (id, wrong, supply, right) in [
        (
            "fryer-twin-1",
            "circuit_id",
            "ckt-hot-1ph-50a",
            "gas_header_id",
        ),
        ("microwave-1", "gas_header_id", "gas-ng-1in", "circuit_id"),
    ] {
        for keep_original in [true, false] {
            let mut kitchen = exemplar("mall_qsr_400");
            let appliance = fixture_mut(&mut kitchen, id);
            appliance.insert(wrong.to_owned(), s(supply));
            if !keep_original {
                appliance.remove(right);
            }
            let error = screen_request(&request(kitchen, None)).unwrap_err();
            assert!(error.contains(id) && error.contains(wrong), "{error}");
        }
    }
}

/// A name that no command reads is refused, wherever it stands: a misspelt one would change the answer in silence.
#[test]
fn a_name_that_nobody_reads_is_refused_with_its_place() {
    let says = |kitchen: JsonValue, operation: Option<JsonValue>, expected: &[&str]| {
        let refused = screen_request(&request(kitchen, operation)).expect_err("a strange name");
        for part in expected {
            assert!(refused.contains(part), "{refused:?} does not say {part:?}");
        }
    };
    let mut kitchen = exemplar("mall_qsr_400");
    let fryer = fixture_mut(&mut kitchen, "fryer-twin-1");
    let line = fryer.remove("gas_header_id").expect("the fryer's gas line");
    fryer.insert("gas_header".to_owned(), line);
    says(
        kitchen,
        None,
        &["assembly.fixtures[", "\"gas_header\"", "gas_header_id"],
    );
    let mut kitchen = exemplar("mall_qsr_400");
    fixture_mut(&mut kitchen, "fryer-twin-1").insert("gas_header".to_string(), JsonValue::Null);
    says(
        kitchen,
        None,
        &["assembly.fixtures[", "\"gas_header\"", "gas_header_id"],
    );
    let mut kitchen = exemplar("mall_qsr_400");
    obj_mut(obj_mut(&mut kitchen).get_mut("ambient").expect("ambient"))
        .insert("humidity".to_owned(), n(0.5));
    says(
        kitchen,
        None,
        &["assembly.ambient", "\"humidity\"", "rh_amb"],
    );
    says(
        exemplar("mall_qsr_400"),
        Some(o(&[("min_isle_mm", n(1_500.0))])),
        &["operation has a field \"min_isle_mm\"", "min_aisle_mm"],
    );
}

#[test]
fn strip_curtain_lowers_walk_in_door_infiltration() {
    let assembly = exemplar("freestanding_qsr_1450");
    let walkins: Vec<String> = arr(at(&assembly, &["walk_ins"]))
        .iter()
        .map(|w| match at(w, &["walkin_id"]) {
            JsonValue::String(id) => id.clone(),
            other => panic!("{other:?}"),
        })
        .collect();
    let door = |curtain: f64| {
        let doors: BTreeMap<String, JsonValue> = walkins
            .iter()
            .map(|id| {
                (
                    id.clone(),
                    o(&[
                        ("openings_per_hour", n(30.0)),
                        ("open_seconds", n(12.0)),
                        ("door_width_m", n(0.9)),
                        ("door_height_m", n(2.0)),
                        ("curtain_transmission", n(curtain)),
                        ("interior_rh", n(0.85)),
                    ]),
                )
            })
            .collect();
        screen(
            assembly.clone(),
            Some(o(&[("walk_in_doors", JsonValue::Object(doors))])),
        )
    };
    let (open, curtained) = (door(1.0), door(0.15));
    for id in &walkins {
        let a = num(at(
            row(at(&open, &["walk_ins"]), "walkin_id", id),
            &["average_infiltration_w"],
        ));
        let b = num(at(
            row(at(&curtained, &["walk_ins"]), "walkin_id", id),
            &["average_infiltration_w"],
        ));
        assert!(a > 0.0, "{id}: open-door infiltration {a}");
        assert!(b < a, "{id}: curtain {b} W not below open {a} W");
    }
}

#[test]
fn stronger_crossdraft_does_not_improve_capture() {
    let assembly = exemplar("mall_qsr_400");
    let base = screen(assembly.clone(), None);
    let calm = screen(
        assembly.clone(),
        Some(full_hood_operation(&assembly, &base, 0.1)),
    );
    let drafty = screen(
        assembly.clone(),
        Some(full_hood_operation(&assembly, &base, 1.0)),
    );
    let eff = |r: &JsonValue| {
        num(at(
            row(at(r, &["hoods"]), "hood_id", "hood-type1-1"),
            &["capture", "capture_efficiency"],
        ))
    };
    assert!(
        eff(&drafty) <= eff(&calm),
        "crossdraft raised capture: {} > {}",
        eff(&drafty),
        eff(&calm)
    );
}

#[test]
fn rolling_15min_peak_matches_the_duty_schedule() {
    // Combi (10.8 kW) on for 480 s, then off for 1320 s: peak 900 s average = 10.8 * 480 / 900.
    let schedule: Vec<JsonValue> = (0..30).map(|k| n(if k < 8 { 1.0 } else { 0.0 })).collect();
    let op = o(&[(
        "duty_profile",
        o(&[
            ("step_s", n(60.0)),
            (
                "fixtures",
                o(&[("combi-6pan-1", JsonValue::Array(schedule))]),
            ),
        ]),
    )]);
    let report = screen(exemplar("mall_qsr_400"), Some(op));
    assert_eq!(at(&report, &["demand", "basis"]), &s("duty_profile"));
    assert!((num(at(&report, &["demand", "peak_15min_kw"])) - 5.76).abs() < 1.0e-3);
    assert!((num(at(&report, &["demand", "energy_kwh"])) - 1.44).abs() < 1.0e-3);
}

fn combi_duty_profile() -> JsonValue {
    o(&[(
        "duty_profile",
        o(&[
            ("step_s", n(600.0)),
            (
                "fixtures",
                o(&[("combi-6pan-1", JsonValue::Array(vec![n(1.0), n(0.5)]))]),
            ),
        ]),
    )])
}

#[test]
fn rolling_peak_between_duty_samples_is_reported() {
    // At t=900 s the 10.8 kW combi has run for 600 s at full power
    // and 300 s at half power. Both sampled endpoint averages are 7.2 kW.
    let report = screen(exemplar("mall_qsr_400"), Some(combi_duty_profile()));
    assert!((num(at(&report, &["demand", "peak_15min_kw"])) - 9.0).abs() < 1.0e-3);
    assert!((num(at(&report, &["demand", "energy_kwh"])) - 2.7).abs() < 1.0e-3);
}

#[test]
fn cli_writes_the_report_file() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("kitchen_run_cli_{}", std::process::id()));
    let req = dir.join("request.json");
    fs::create_dir_all(&dir).expect("mkdir");
    // G1: 10.8 kW for ten minutes, then half power for ten. The peak
    // fifteen-minute window ends between samples.
    fs::write(
        &req,
        request(exemplar("mall_qsr_400"), Some(combi_duty_profile())),
    )
    .expect("write request");
    let out = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .arg("--json")
        .arg("kitchen-run")
        .arg(&req)
        .arg(dir.join("out"))
        .output()
        .expect("run frankensim");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let written = fs::read_to_string(dir.join("out/kitchen_run.json")).expect("report file");
    let report = parse_canonical_json(&written).expect("report json");
    assert_eq!(at(&report, &["assembly_id"]), &s("mall_qsr_400"));
    assert_eq!(at(&report, &["demand", "basis"]), &s("duty_profile"));
    assert!((num(at(&report, &["demand", "peak_15min_kw"])) - 9.0).abs() < 1.0e-3);
    assert!((num(at(&report, &["demand", "energy_kwh"])) - 2.7).abs() < 1.0e-3);
    let receipt = parse_canonical_json(std::str::from_utf8(&out.stdout).unwrap()).unwrap();
    assert_eq!(at(&receipt, &["command"]), &s("kitchen-run"));
    assert_eq!(at(&receipt, &["report"]), &report);
    assert_eq!(
        at(&receipt, &["report_blake3"]),
        &s(&fs_blake3::hash_bytes(written.as_bytes()).to_string())
    );
}

/// The invented pizza-delivery kitchen: two gas conveyor ovens under one
/// Type I hood, two make lines facing them, a walk-in cooler.
/// A limit no appliance day fits into: the screens that need no day are reported exactly as a
/// finished run reports them, under another schema, with exit 6 and nothing in the ledger.
#[test]
fn a_run_stopped_by_its_time_limit_reports_what_needs_no_operating_month() {
    let request = root()
        .join("crates/fs-cli/tests/kitchen_wasm_parity/commissary_induction_3200.request.json");
    let dir = std::env::temp_dir().join(format!("fs-kitchen-run-limit-{}", std::process::id()));
    let ledger = dir.join("kitchen.db");
    let run = |rest: &[&std::ffi::OsStr], out: &str| {
        std::process::Command::new(env!("CARGO_BIN_EXE_frankensim"))
            .arg("kitchen-run")
            .arg(&request)
            .arg(dir.join(out))
            .args(rest)
            .output()
            .expect("run frankensim")
    };
    std::fs::create_dir_all(&dir).expect("folder");
    let os = std::ffi::OsStr::new;
    let stopped = run(
        &[
            os("--time-limit"),
            os("0.000001"),
            os("--ledger"),
            ledger.as_os_str(),
        ],
        "stopped",
    );
    let (stdout, stderr) = (
        String::from_utf8_lossy(&stopped.stdout),
        String::from_utf8_lossy(&stopped.stderr),
    );
    println!("{stdout}{stderr}");
    assert_eq!(stopped.status.code(), Some(6));
    assert!(stdout.starts_with("status=partial\n"));
    assert!(stderr.contains(
        "Stopped: the time limit was reached before the operating month was computed: \
         0 appliance days were run"
    ));
    assert!(!ledger.exists(), "an unfinished run is not recorded");

    let finished = run(&[os("--time-limit"), os("3000")], "finished");
    assert_eq!(finished.status.code(), Some(0));
    let read = |out: &str| {
        let text = std::fs::read_to_string(dir.join(out).join("kitchen_run.json")).expect("report");
        parse_canonical_json(&text).expect("json")
    };
    let (part, whole) = (read("stopped"), read("finished"));
    assert_eq!(
        at(&part, &["schema"]),
        &s("frankensim.kitchen_run.partial.v1")
    );
    assert_eq!(
        names(at(&part, &["not_run"])),
        ["schedule", "tariff", "carbon"]
    );
    assert!(!obj(&part).contains_key("bill") && obj(&whole).contains_key("bill"));
    for key in [
        "layout",
        "circuits",
        "service",
        "gas_headers",
        "hoods",
        "walk_ins",
    ] {
        assert_eq!(at(&part, &[key]), at(&whole, &[key]), "{key}");
    }
}

/// How long the kitchen commands take on three sizes of kitchen, and whether the first estimate
/// holds, on the machine this runs on. Optimized builds only:
/// `cargo test --release -p fs-cli --test kitchen_run -- --ignored --nocapture three_sizes`.
#[test]
#[ignore = "a measurement of this machine, for an optimized build"]
fn how_long_three_sizes_of_kitchen_take() {
    let fixtures = root().join("crates/fs-cli/tests/kitchen_wasm_parity");
    let dir = std::env::temp_dir().join(format!("fs-kitchen-timing-{}", std::process::id()));
    for (size, kitchen) in [
        ("small", "fast_casual_1100"),
        ("middle", "commissary_induction_3200"),
        ("large", "commissary_cabinet_3200"),
        ("large", "commissary_griddle_3200"),
    ] {
        for verb in ["kitchen-run", "kitchen-whatif"] {
            let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_frankensim"));
            command
                .arg(verb)
                .arg(fixtures.join(format!("{kitchen}.request.json")));
            if verb == "kitchen-whatif" {
                command.arg(fixtures.join(format!("{kitchen}.changes.json")));
            }
            let errors = dir.join(format!("{kitchen}.{verb}.stderr"));
            std::fs::create_dir_all(&dir).expect("folder");
            let started = std::time::Instant::now();
            let mut child = command
                .arg(dir.join(format!("{kitchen}.{verb}")))
                .stdout(std::process::Stdio::null())
                .stderr(std::fs::File::create(&errors).expect("log"))
                .spawn()
                .expect("run frankensim");
            // Linux keeps a process's own high-water mark; elsewhere the memory is not reported.
            let mut peak = String::from("not measured");
            let status = loop {
                let now = std::fs::read_to_string(format!("/proc/{}/status", child.id()));
                if let Some(line) = now
                    .iter()
                    .flat_map(|t| t.lines())
                    .find_map(|l| l.strip_prefix("VmHWM:"))
                {
                    peak = line.trim().to_owned();
                }
                if let Some(status) = child.try_wait().expect("wait") {
                    break status;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            };
            let took = started.elapsed().as_secs_f64();
            assert!(status.success(), "{kitchen} {verb}: {status}");
            let said = std::fs::read_to_string(&errors).expect("log");
            println!("{size} {kitchen} {verb}: {took:.2} s, peak {peak}\n{said}");
            if let Some(words) = said.lines().find_map(|l| l.strip_prefix("About ")) {
                let mut words = words.split_whitespace();
                let n: f64 = words.next().and_then(|n| n.parse().ok()).expect("a number");
                let estimate = if words.next() == Some("min") {
                    60.0 * n
                } else {
                    n
                };
                assert!(
                    (0.5..=2.0).contains(&(estimate / took)),
                    "{estimate} {took}"
                );
            }
        }
    }
}

fn pizza_kitchen() -> JsonValue {
    read_json("data/kitchens/scenarios/pizza_delivery_720/pizza_delivery_720.fsim.json")
}

#[test]
fn pizza_kitchen_conveyor_ovens_screen_under_their_hood() {
    let report = screen(pizza_kitchen(), None);
    assert!(names(at(&report, &["layout", "outside_room"])).is_empty());
    assert!(
        arr(at(&report, &["layout", "partial_overlaps"])).is_empty(),
        "{:?}",
        at(&report, &["layout", "partial_overlaps"])
    );
    // NSF-CONVEYOR-OVEN-PIZZA needs a Type I hood by its equipment-table exhaust port.
    let hood = row(at(&report, &["hoods"]), "hood_id", "hood-type1-ovens");
    let under = names(at(hood, &["type1_appliances_under"]));
    assert!(
        under.contains(&"oven-conveyor-1".to_owned())
            && under.contains(&"oven-conveyor-2".to_owned()),
        "{under:?}"
    );
    assert!(names(at(&report, &["type1_appliances_without_type1_hood"])).is_empty());
    // Two ovens at 120,000 BTU/h (34.8 kW) each on a 100 kW header.
    let gas = row(
        at(&report, &["gas_headers"]),
        "header_id",
        "gas-ng-2in-main",
    );
    assert_eq!(num(at(gas, &["connected_firing_w"])), 69_600.0);
    assert_eq!(at(gas, &["over_capacity"]), &JsonValue::Bool(false));
    // The make-line operators stand between the make lines and the oven fronts.
    let aisle = arr(at(&report, &["layout", "aisles"]))
        .iter()
        .find(|a| names(at(a, &["between"])) == ["makeline-1", "oven-conveyor-1"])
        .expect("aisle between make line and oven");
    assert_eq!(num(at(aisle, &["clear_mm"])), 1_071.0);
}

#[test]
fn adding_a_third_conveyor_oven_overloads_the_gas_header_and_lands_outside_the_hood() {
    let mut assembly = pizza_kitchen();
    let mut third = fixture_mut(&mut assembly, "oven-conveyor-2").clone();
    third.insert("fixture_id".to_owned(), s("oven-conveyor-3"));
    third.insert("x_mm".to_owned(), n(4_562.0));
    let JsonValue::Array(fixtures) = obj_mut(&mut assembly)
        .get_mut("fixtures")
        .expect("fixtures")
    else {
        panic!("fixtures array");
    };
    fixtures.push(JsonValue::Object(third));
    let report = screen(assembly, None);
    let gas = row(
        at(&report, &["gas_headers"]),
        "header_id",
        "gas-ng-2in-main",
    );
    assert_eq!(num(at(gas, &["connected_firing_w"])), 104_400.0);
    assert_eq!(at(gas, &["over_capacity"]), &JsonValue::Bool(true));
    assert_eq!(
        names(at(&report, &["type1_appliances_without_type1_hood"])),
        ["oven-conveyor-3"]
    );
}

#[test]
fn kitchen_run_ledger_preserves_v1_schema_passes_replay_audit_lineage_package_and_tamper_checks() {
    let dir = std::env::temp_dir().join(format!("fs-kitchen-run-ledger-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let assembly = exemplar("mall_qsr_400");
    let request = o(&[
        ("schema", s(KITCHEN_RUN_REQUEST_SCHEMA)),
        ("assembly", assembly),
    ]);
    let request_text = write_canonical_json(&request).unwrap();
    let request_path = dir.join("request.json");
    fs::write(&request_path, &request_text).unwrap();
    let request_hash = fs_blake3::hash_bytes(request_text.as_bytes()).to_hex();

    let out_base = dir.join("out_base");
    let out_k1 = dir.join("out_k1");
    let out_k2 = dir.join("out_k2");
    let k1_db = dir.join("K1.db");
    let k2_db = dir.join("K2.db");

    let run_bin = |args: &[&str]| -> (i32, String, String) {
        let output = Command::new(env!("CARGO_BIN_EXE_frankensim"))
            .args(args)
            .output()
            .unwrap();
        (
            output.status.code().unwrap(),
            String::from_utf8(output.stdout).unwrap(),
            String::from_utf8(output.stderr).unwrap(),
        )
    };

    // Baseline without --ledger (FLDT compatibility reference).
    let (cb, stdout_b, err_b) = run_bin(&[
        "--json",
        "kitchen-run",
        request_path.to_str().unwrap(),
        out_base.to_str().unwrap(),
    ]);
    assert_eq!(cb, 0, "baseline failed: {err_b}");
    let doc_b = parse_canonical_json(stdout_b.trim()).unwrap();

    // Two independent ledgered runs K1 and K2 (flags in both positions).
    let (c1, stdout_1, err_1) = run_bin(&[
        "--json",
        "kitchen-run",
        request_path.to_str().unwrap(),
        out_k1.to_str().unwrap(),
        "--ledger",
        k1_db.to_str().unwrap(),
    ]);
    assert_eq!(c1, 0, "K1 failed: {err_1}");
    let (c2, stdout_2, err_2) = run_bin(&[
        "--json",
        "kitchen-run",
        "--ledger",
        k2_db.to_str().unwrap(),
        request_path.to_str().unwrap(),
        out_k2.to_str().unwrap(),
    ]);
    assert_eq!(c2, 0, "K2 failed: {err_2}");

    let doc_1 = parse_canonical_json(stdout_1.trim()).unwrap();
    let doc_2 = parse_canonical_json(stdout_2.trim()).unwrap();

    // 100% frankensim.kitchen_run.v1 schema & byte parity with baseline.
    assert_eq!(at(&doc_1, &["schema"]), at(&doc_b, &["schema"]));
    assert_eq!(at(&doc_1, &["command"]), &s("kitchen-run"));
    assert_eq!(at(&doc_1, &["status"]), &s("ok"));
    assert_eq!(
        at(&doc_1, &["authority"]),
        &s("PreOperationalDesignScreen/NoRegulatoryCertification")
    );
    assert_eq!(at(&doc_1, &["report_blake3"]), at(&doc_b, &["report_blake3"]));
    assert_eq!(at(&doc_1, &["report"]), at(&doc_b, &["report"]));
    assert_eq!(
        at(&doc_1, &["report", "schema"]),
        &s("frankensim.kitchen_run.v1")
    );
    assert_eq!(
        fs::read(out_base.join("kitchen_run.json")).unwrap(),
        fs::read(out_k1.join("kitchen_run.json")).unwrap()
    );

    let JsonValue::String(run_id) = at(&doc_1, &["run"]) else {
        panic!("missing run id");
    };
    let JsonValue::String(pkg_root_hex) = at(&doc_1, &["package_root"]) else {
        panic!("missing package_root");
    };
    let JsonValue::String(result_art) = at(&doc_1, &["result_artifact"]) else {
        panic!("missing result_artifact");
    };
    assert!(run_id.starts_with("kitchen-"), "{run_id}");
    assert_eq!(at(&doc_2, &["run"]), &s(run_id));
    assert_eq!(at(&doc_2, &["package_root"]), &s(pkg_root_hex));
    assert_eq!(at(&doc_1, &["checker"]), &s("pass"));

    // replay-audit across K1.db and K2.db must be clean.
    let (rc, rout, rerr) = run_bin(&[
        "--json",
        "replay-audit",
        k1_db.to_str().unwrap(),
        k2_db.to_str().unwrap(),
    ]);
    assert_eq!(rc, 0, "replay-audit failed: {rout} {rerr}");
    let rdoc = parse_canonical_json(rout.trim()).unwrap();
    assert_eq!(at(&rdoc, &["status"]), &s("clean"));
    assert_eq!(at(&rdoc, &["clean"]), &JsonValue::Bool(true));

    // lineage walks back to request source + equipment spec table.
    let (lc, lout, lerr) = run_bin(&["--json", "lineage", result_art, k1_db.to_str().unwrap()]);
    assert_eq!(lc, 0, "lineage failed: {lout} {lerr}");
    assert!(lout.contains(&request_hash), "lineage missing request hash: {lout}");
    assert!(
        lout.contains("kitchen-equipment-spec"),
        "lineage missing equipment spec input: {lout}"
    );

    // package export + independent fs-checker + tamper negative controls.
    let (pc, pout, perr) = run_bin(&["--json", "package", run_id, k1_db.to_str().unwrap()]);
    assert_eq!(pc, 0, "package export failed: {pout} {perr}");
    let pdoc = parse_canonical_json(pout.trim()).unwrap();
    assert_eq!(at(&pdoc, &["checker"]), &s("pass"));
    assert_eq!(at(&pdoc, &["merkle_root"]), &s(pkg_root_hex));
    let JsonValue::String(pkg_path) = at(&pdoc, &["package"]) else {
        panic!("missing package path");
    };
    let pkg_text = fs::read_to_string(pkg_path).unwrap();
    assert!(
        pkg_text.contains("PreOperationalDesignScreen/NoRegulatoryCertification"),
        "package missing non-waivable HACCP no-claim"
    );
    let expected_root = fs_blake3::ContentHash::from_hex(pkg_root_hex).unwrap();
    let ok_report = fs_checker::check_json(&pkg_text, Some(expected_root), None);
    assert!(ok_report.passed(), "independent fs-checker failed: {ok_report:?}");

    // Tamper (a): mutate one numeric count digit without updating expected_root.
    let mutated_num = pkg_text.replacen("metrics=", "metrics=9", 1);
    assert_ne!(mutated_num, pkg_text);
    let num_report = fs_checker::check_json(&mutated_num, Some(expected_root), None);
    assert!(!num_report.passed(), "tampered metric count must fail fs-checker");

    // Tamper (b): mutate no-claim/authority text without updating expected_root.
    let mutated_auth = pkg_text.replacen("NoRegulatoryCertification", "CertifiedByVendor", 1);
    assert_ne!(mutated_auth, pkg_text);
    let auth_report = fs_checker::check_json(&mutated_auth, Some(expected_root), None);
    assert!(!auth_report.passed(), "tampered authority/no-claim must fail fs-checker");

    // Refusal atomicity: invalid request with --ledger bad.db must not create bad.db.
    let bad_req = dir.join("bad_request.json");
    fs::write(&bad_req, r#"{"schema":"frankensim.kitchen_run_request.v1","assembly":{}}"#).unwrap();
    let bad_out = dir.join("bad_out");
    let bad_db = dir.join("bad.db");
    let (bc, _, _) = run_bin(&[
        "--json",
        "kitchen-run",
        bad_req.to_str().unwrap(),
        bad_out.to_str().unwrap(),
        "--ledger",
        bad_db.to_str().unwrap(),
    ]);
    assert_ne!(bc, 0, "invalid kitchen request must be refused");
    assert!(!bad_db.exists(), "refused kitchen-run must not create bad.db");

    let _ = fs::remove_dir_all(&dir);
}
