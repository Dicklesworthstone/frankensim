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
