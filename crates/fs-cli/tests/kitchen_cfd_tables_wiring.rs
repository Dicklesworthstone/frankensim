//! End-to-end integration tests wiring the compiled-in offline CFD tables
//! (`frankensim-jm0o9.4.3`) into `kitchen_run`, `kitchen_cooling`, and `kitchen_cold`.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use fs_cli::kitchen_cfd_tables::{
    BLAST_CHILLER_SHELF_SPEED_TABLE, CFD_TABLES_BASIS, MUA_CROSSDRAFT_TABLE,
    WALKIN_DOOR_DURATION_TABLE, WALKIN_STRIP_CURTAIN_TABLE, blast_chiller_shelf_speed,
    mua_crossdraft_speed, walkin_door_duration_factor, walkin_strip_curtain_transmission,
};
use fs_cli::kitchen_run::screen_request;
use fs_scenario::kitchen::{JsonValue, parse_canonical_json, write_canonical_json};

fn exemplar_request(name: &str) -> JsonValue {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/kitchen_wasm_parity")
        .join(format!("{name}.request.json"));
    let raw = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    parse_canonical_json(&raw).expect("parse exemplar request")
}

fn obj_mut<'a>(v: &'a mut JsonValue, path: &[&str]) -> &'a mut BTreeMap<String, JsonValue> {
    let mut cur = v;
    for k in path {
        let JsonValue::Object(m) = cur else {
            panic!("expected object at {k}");
        };
        cur = m.get_mut(*k).unwrap_or_else(|| panic!("missing key {k}"));
    }
    match cur {
        JsonValue::Object(m) => m,
        _ => panic!("expected object at {path:?}"),
    }
}

fn obj(pairs: &[(&str, JsonValue)]) -> JsonValue {
    let mut m = BTreeMap::new();
    for (k, v) in pairs {
        m.insert((*k).to_owned(), v.clone());
    }
    JsonValue::Object(m)
}

fn get<'a>(v: &'a JsonValue, k: &str) -> &'a JsonValue {
    let JsonValue::Object(m) = v else {
        panic!("expected object for key {k}");
    };
    m.get(k).unwrap_or_else(|| panic!("missing key {k}"))
}

fn as_f64(v: &JsonValue) -> f64 {
    match v {
        JsonValue::Number(x) => *x,
        other => panic!("expected number, got {other:?}"),
    }
}

fn as_str(v: &JsonValue) -> &str {
    match v {
        JsonValue::String(s) => s.as_str(),
        other => panic!("expected string, got {other:?}"),
    }
}

#[test]
fn compiled_cfd_tables_lookup_interpolation_and_refusals() {
    assert_eq!(BLAST_CHILLER_SHELF_SPEED_TABLE.len(), 4);
    assert_eq!(MUA_CROSSDRAFT_TABLE.len(), 4);
    assert_eq!(WALKIN_DOOR_DURATION_TABLE.len(), 8);
    assert_eq!(WALKIN_STRIP_CURTAIN_TABLE.len(), 4);

    assert_eq!(blast_chiller_shelf_speed("empty").unwrap(), 1.5132);
    assert_eq!(blast_chiller_shelf_speed("full_load_65mm").unwrap(), 1.1660);
    assert_eq!(
        blast_chiller_shelf_speed("full_load_100mm").unwrap(),
        1.5322
    );
    assert!(blast_chiller_shelf_speed("bogus").is_err());

    assert_eq!(mua_crossdraft_speed("perforated_far").unwrap(), 0.1268);
    assert_eq!(mua_crossdraft_speed("slot_close").unwrap(), 0.2462);
    assert!(mua_crossdraft_speed("bogus").is_err());

    assert_eq!(walkin_strip_curtain_transmission("bare").unwrap(), 1.0);
    assert_eq!(
        walkin_strip_curtain_transmission("standard_overlap").unwrap(),
        0.2342
    );
    assert_eq!(
        walkin_strip_curtain_transmission("heavy_overlap").unwrap(),
        0.1756
    );
    assert!(walkin_strip_curtain_transmission("bogus").is_err());

    // Piecewise-linear duration closure: zero at 0s, linear ramp 0..2s, exact knots, clamp >= 60s.
    assert_eq!(walkin_door_duration_factor(0.0), 0.0);
    assert!((walkin_door_duration_factor(1.0) - 0.5 * 0.6459).abs() < 1e-12);
    assert_eq!(walkin_door_duration_factor(5.0), 0.8167);
    assert!((walkin_door_duration_factor(12.5) - 0.5 * (0.7743 + 0.6675)).abs() < 1e-12);
    assert_eq!(walkin_door_duration_factor(90.0), 0.3163);
}

#[test]
fn kitchen_run_wires_mua_diffuser_and_walkin_cfd_tables_ungraded() {
    // 1. MUA diffuser cross-draft table on mall_fan_400's Type I hood.
    let mall = exemplar_request("mall_fan_400");
    let mall_base_report =
        screen_request(&write_canonical_json(&mall).expect("mall json")).expect("mall base");
    let hood_id = "hood-type1-1";

    let mut far_req = mall.clone();
    {
        let h = obj_mut(&mut far_req, &["operation", "hoods", hood_id]);
        h.remove("crossdraft_m_s");
        h.insert(
            "mua_diffuser_profile".to_owned(),
            JsonValue::String("perforated_far".to_owned()),
        );
    }
    let far_report =
        screen_request(&write_canonical_json(&far_req).expect("far json")).expect("far report");

    let mut close_req = mall.clone();
    {
        let h = obj_mut(&mut close_req, &["operation", "hoods", hood_id]);
        h.remove("crossdraft_m_s");
        h.insert(
            "mua_diffuser_profile".to_owned(),
            JsonValue::String("slot_close".to_owned()),
        );
    }
    let close_report = screen_request(&write_canonical_json(&close_req).expect("close json"))
        .expect("close report");

    let find_hood = |report: &JsonValue| -> JsonValue {
        let JsonValue::Array(hoods) = get(report, "hoods") else {
            panic!("expected hoods array");
        };
        hoods
            .iter()
            .find(|h| as_str(get(h, "hood_id")) == hood_id)
            .expect("hood row")
            .clone()
    };
    let far_cap = get(&find_hood(&far_report), "capture").clone();
    let close_cap = get(&find_hood(&close_report), "capture").clone();
    assert_eq!(
        as_str(get(&far_cap, "mua_diffuser_profile")),
        "perforated_far"
    );
    assert_eq!(as_f64(get(&far_cap, "crossdraft_m_s")), 0.1268);
    assert_eq!(as_str(get(&far_cap, "basis")), CFD_TABLES_BASIS);
    assert_eq!(
        as_str(get(&close_cap, "mua_diffuser_profile")),
        "slot_close"
    );
    assert_eq!(as_f64(get(&close_cap, "crossdraft_m_s")), 0.2462);
    assert_eq!(as_str(get(&close_cap, "basis")), CFD_TABLES_BASIS);
    assert!(
        as_f64(get(&close_cap, "capture_ratio")) < as_f64(get(&far_cap, "capture_ratio")),
        "slot_close cross-draft must reduce hood capture ratio below perforated_far"
    );

    // Refusal when both explicit crossdraft_m_s and mua_diffuser_profile are given.
    let mut conflict = mall.clone();
    obj_mut(&mut conflict, &["operation", "hoods", hood_id]).insert(
        "mua_diffuser_profile".to_owned(),
        JsonValue::String("perforated_far".to_owned()),
    );
    let err = screen_request(&write_canonical_json(&conflict).expect("conflict json"))
        .expect_err("must refuse both crossdraft_m_s and mua_diffuser_profile");
    assert!(err.contains("not both"), "unexpected error: {err}");

    // Existing request without mua_diffuser_profile stays untouched (zero new keys).
    let base_cap = get(&find_hood(&mall_base_report), "capture").clone();
    let JsonValue::Object(base_cap_map) = base_cap else {
        panic!("expected hood capture map");
    };
    assert!(!base_cap_map.contains_key("mua_diffuser_profile"));

    // 2. Walk-in door strip_curtain_profile + cfd_duration_closure on commissary walk-in.
    let comm = exemplar_request("commissary_catering_3200");
    let walkin_id = {
        let JsonValue::Array(wis) = get(get(&comm, "assembly"), "walk_ins") else {
            panic!("expected assembly.walk_ins array");
        };
        as_str(get(&wis[0], "walkin_id")).to_owned()
    };

    let mut cfd_door_req = comm.clone();
    obj_mut(&mut cfd_door_req, &["operation"]).insert(
        "walk_in_doors".to_owned(),
        obj(&[(
            &walkin_id,
            obj(&[
                ("openings_per_hour", JsonValue::Number(12.0)),
                ("open_seconds", JsonValue::Number(15.0)),
                ("door_width_m", JsonValue::Number(1.0)),
                ("door_height_m", JsonValue::Number(2.0)),
                (
                    "strip_curtain_profile",
                    JsonValue::String("standard_overlap".to_owned()),
                ),
                ("cfd_duration_closure", JsonValue::Bool(true)),
                ("interior_rh", JsonValue::Number(0.85)),
            ]),
        )]),
    );
    let cfd_door_report = screen_request(&write_canonical_json(&cfd_door_req).expect("door json"))
        .expect("door report");

    let mut steady_bare_req = comm.clone();
    obj_mut(&mut steady_bare_req, &["operation"]).insert(
        "walk_in_doors".to_owned(),
        obj(&[(
            &walkin_id,
            obj(&[
                ("openings_per_hour", JsonValue::Number(12.0)),
                ("open_seconds", JsonValue::Number(15.0)),
                ("door_width_m", JsonValue::Number(1.0)),
                ("door_height_m", JsonValue::Number(2.0)),
                ("curtain_transmission", JsonValue::Number(1.0)),
                ("interior_rh", JsonValue::Number(0.85)),
            ]),
        )]),
    );
    let steady_bare_report =
        screen_request(&write_canonical_json(&steady_bare_req).expect("bare json"))
            .expect("bare report");

    let find_walkin = |report: &JsonValue| -> JsonValue {
        let JsonValue::Array(rows) = get(report, "walk_ins") else {
            panic!("expected walk_ins array");
        };
        rows.iter()
            .find(|r| as_str(get(r, "walkin_id")) == walkin_id)
            .expect("walkin row")
            .clone()
    };
    let cfd_row = find_walkin(&cfd_door_report);
    let bare_row = find_walkin(&steady_bare_report);
    assert_eq!(
        as_str(get(&cfd_row, "strip_curtain_profile")),
        "standard_overlap"
    );
    assert_eq!(as_f64(get(&cfd_row, "curtain_transmission")), 0.2342);
    assert!((as_f64(get(&cfd_row, "doorway_duration_factor")) - 0.668).abs() <= 0.001);
    assert_eq!(as_str(get(&cfd_row, "basis")), CFD_TABLES_BASIS);
    let ratio =
        as_f64(get(&cfd_row, "door_open_load_w")) / as_f64(get(&bare_row, "door_open_load_w"));
    let expected_ratio = 0.2342 * 0.6675;
    assert!(
        (ratio - expected_ratio).abs() < 0.002,
        "CFD door load ratio {ratio:.5} must match curtain * duration factor {expected_ratio:.5}"
    );
}

#[test]
fn blast_chiller_cfd_rack_profile_wires_into_kitchen_cooling_ungraded() {
    let s = |x: &str| JsonValue::String(x.to_owned());
    let n = JsonValue::Number;

    let mut req = exemplar_request("commissary_catering_3200");
    let cooling = obj(&[
        ("step_s", n(60.0)),
        ("horizon_h", n(8.0)),
        ("start_h", n(14.0)),
        ("food_emissivity", n(0.95)),
        (
            "rule",
            obj(&[
                ("start_k", n(330.372)),
                ("stage1_k", n(294.261)),
                ("stage1_h", n(2.0)),
                ("end_k", n(278.15)),
                ("total_h", n(6.0)),
            ]),
        ),
        (
            "products",
            JsonValue::Array(vec![obj(&[
                ("id", s("marinara")),
                ("card", s("sauce-marinara-tomato")),
                ("family", s("plant-tissue")),
                ("n_cells", n(10.0)),
                ("t0_k", n(347.039)),
            ])]),
        ),
        (
            "containers",
            JsonValue::Array(vec![obj(&[
                ("id", s("open-2in")),
                ("footprint_m", JsonValue::Array(vec![n(0.30), n(0.50)])),
                ("pan_depth_m", n(0.0635)),
                ("food_depth_m", n(0.0508)),
                ("emissivity", n(0.17)),
            ])]),
        ),
        (
            "devices",
            JsonValue::Array(vec![
                obj(&[
                    ("id", s("blast-65")),
                    ("kind", s("blast_chiller")),
                    (
                        "coil",
                        obj(&[
                            ("surface", s("lumped-cooling-coil-blast-chiller")),
                            ("model", s("blast_chiller_5pan")),
                        ]),
                    ),
                    ("setpoint_k", n(263.15)),
                    ("band_k", n(1.0)),
                    ("cabinet_ua_w_k", n(3.0)),
                    ("heat_capacity_j_k", n(60_000.0)),
                    ("air_rh", n(0.85)),
                    ("cfd_rack_profile", s("full_load_65mm")),
                    ("pan_positions", n(5.0)),
                ]),
                obj(&[
                    ("id", s("blast-100")),
                    ("kind", s("blast_chiller")),
                    (
                        "coil",
                        obj(&[
                            ("surface", s("lumped-cooling-coil-blast-chiller")),
                            ("model", s("blast_chiller_5pan")),
                        ]),
                    ),
                    ("setpoint_k", n(263.15)),
                    ("band_k", n(1.0)),
                    ("cabinet_ua_w_k", n(3.0)),
                    ("heat_capacity_j_k", n(60_000.0)),
                    ("air_rh", n(0.85)),
                    ("cfd_rack_profile", s("full_load_100mm")),
                    ("pan_positions", n(5.0)),
                ]),
            ]),
        ),
        ("batches", JsonValue::Array(vec![])),
    ]);
    obj_mut(&mut req, &["operation"]).insert("cooling".to_owned(), cooling);

    let report =
        screen_request(&write_canonical_json(&req).expect("cooling json")).expect("cooling report");
    let JsonValue::Array(runs) = get(get(&report, "cooling"), "runs") else {
        panic!("expected cooling.runs array");
    };
    let row_65 = runs
        .iter()
        .find(|r| as_str(get(r, "device")) == "blast-65")
        .expect("blast-65 row");
    let row_100 = runs
        .iter()
        .find(|r| as_str(get(r, "device")) == "blast-100")
        .expect("blast-100 row");

    assert_eq!(as_str(get(row_65, "cfd_rack_profile")), "full_load_65mm");
    assert_eq!(as_f64(get(row_65, "air_speed_m_s")), 1.1660);
    assert_eq!(as_str(get(row_65, "basis")), CFD_TABLES_BASIS);

    assert_eq!(as_str(get(row_100, "cfd_rack_profile")), "full_load_100mm");
    assert_eq!(as_f64(get(row_100, "air_speed_m_s")), 1.5322);
    assert_eq!(as_str(get(row_100, "basis")), CFD_TABLES_BASIS);

    let min_65 = as_f64(get(get(row_65, "worst"), "total_min"));
    let min_100 = as_f64(get(get(row_100, "worst"), "total_min"));
    assert!(
        min_100 < min_65,
        "higher CFD shelf air speed must cool faster: 100mm={min_100:.2} min vs 65mm={min_65:.2} min",
    );

    // Refusal when cfd_rack_profile is placed on a non-blast-chiller device.
    let mut bad = req.clone();
    let JsonValue::Array(devs) = obj_mut(&mut bad, &["operation", "cooling"])
        .get_mut("devices")
        .expect("devices")
    else {
        panic!("expected devices array");
    };
    devs[0] = obj(&[
        ("id", s("held")),
        ("kind", s("held_air")),
        ("air_k", n(277.15)),
        ("air_rh", n(0.85)),
        ("cfd_rack_profile", s("empty")),
    ]);
    let err = screen_request(&write_canonical_json(&bad).expect("bad json"))
        .expect_err("must refuse cfd_rack_profile on non-blast-chiller");
    assert!(err.contains("blast_chiller"), "unexpected error: {err}");
}
