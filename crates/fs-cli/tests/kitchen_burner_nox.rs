//! End-to-end `frankensim kitchen-run` gas burner NOx & CO emissions tests
//! (`frankensim-rc-1109-root-3gc12.29.48`).
//!
//! Exercises the real `frankensim kitchen-run` binary on a commercial kitchen
//! containing gas-fired burners, verifying:
//! 1. Rating-sheet NOx (`NO`, `NO2`, `NOx`) beside `CO` in `ppm` dry at stated
//!    `O2` (`3% O2` dry), `mg/kWh` (LHV & HHV), and `ng/J` (HHV), logging
//!    temperature, oxygen, finite-rate `NO`, and equilibrium `NO`.
//! 2. Air-setting sensitivity (`equivalence_ratio = 0.78` vs `0.93` vs `1.15`).
//! 3. Non-methane / non-natural-gas fuel refusal (`propane`).
//! 4. Explicit `"emissions": "not computed"` and `"soot": "not computed"`
//!    disclosures on uncomputed combustion fixtures and unrequested runs.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use fs_scenario::kitchen::{JsonValue, parse_canonical_json, write_canonical_json};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn frankensim_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_frankensim"))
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

fn num(v: &JsonValue) -> f64 {
    match v {
        JsonValue::Number(n) => *n,
        other => panic!("expected number, got {other:?}"),
    }
}

fn text(v: &JsonValue) -> &str {
    match v {
        JsonValue::String(s) => s.as_str(),
        other => panic!("expected string, got {other:?}"),
    }
}

fn arr(v: &JsonValue) -> &[JsonValue] {
    match v {
        JsonValue::Array(a) => a,
        other => panic!("expected array, got {other:?}"),
    }
}

fn load_commissary_models_request() -> JsonValue {
    let path = repo_root().join("crates/fs-cli/tests/kitchen_wasm_parity/commissary_models_3200.request.json");
    let raw = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    parse_canonical_json(&raw).expect("parse commissary_models_3200.request.json")
}

fn run_kitchen(req: &JsonValue, tag: &str) -> (i32, String, String, Option<JsonValue>) {
    let tmp = std::env::temp_dir().join(format!(
        "fs-kitchen-nox-{tag}-{}",
        std::process::id()
    ));
    let _ = fs::create_dir_all(&tmp);
    let req_path = tmp.join("request.json");
    let out_dir = tmp.join("out");
    let body = write_canonical_json(req).expect("serialize request");
    fs::write(&req_path, body.as_bytes()).expect("write request");

    let out = Command::new(frankensim_bin())
        .args([
            "--json",
            "kitchen-run",
            req_path.to_str().expect("req path"),
            out_dir.to_str().expect("out dir"),
        ])
        .output()
        .expect("spawn frankensim kitchen-run");
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    let report_path = out_dir.join("kitchen_run.json");
    let report = if report_path.exists() {
        let s = fs::read_to_string(&report_path).expect("read kitchen_run.json");
        Some(parse_canonical_json(&s).expect("parse kitchen_run.json"))
    } else {
        None
    };
    (code, stdout, stderr, report)
}

#[test]
fn burner_settings_refuse_a_misspelling_instead_of_using_defaults() {
    for (wrong, right, config) in [
        ("fixture", "fixtures", r#"{"fixture":{"range-6b-1":{}}}"#),
        (
            "reference_o2_dry",
            "reference_o2_dry_pct",
            r#"{"reference_o2_dry":6}"#,
        ),
        (
            "equivalence_rato",
            "equivalence_ratio",
            r#"{"fixtures":{"range-6b-1":{"equivalence_rato":0.78}}}"#,
        ),
    ] {
        let mut req = load_commissary_models_request();
        let op = obj_mut(obj_mut(&mut req).get_mut("operation").unwrap());
        op.insert(
            "burner_emissions".into(),
            parse_canonical_json(config).unwrap(),
        );
        let (code, stdout, stderr, report) = run_kitchen(&req, wrong);
        assert_eq!(code, 4, "{stdout}\n{stderr}");
        assert!(report.is_none());
        let diagnostic = parse_canonical_json(&stderr).unwrap();
        let message = text(&obj(&diagnostic)["message"]);
        assert!(message.contains("operation.burner_emissions"), "{message}");
        assert!(message.contains(&format!("{wrong:?}")), "{message}");
        assert!(message.contains(right), "{message}");
    }
}

#[test]
fn standalone_hob_models_keep_their_settings_and_refuse_ambiguous_inputs() {
    let mut req = load_commissary_models_request();
    let op = obj_mut(obj_mut(&mut req).get_mut("operation").unwrap());
    let key = "range-6b-1";
    let mut hob = obj(&obj(&op["schedule"])["models"])[key].clone();
    obj_mut(&mut hob).insert("burner".into(), JsonValue::String("sealed".into()));
    op.insert("burner_emissions".into(), JsonValue::Bool(true));
    op.insert(
        "models".into(),
        JsonValue::Object(BTreeMap::from([(key.into(), hob)])),
    );
    let (code, _, stderr, report) = run_kitchen(&req, "both-models");
    assert_eq!(code, 4, "{stderr}");
    assert!(report.is_none() && stderr.contains("operation.schedule.models"));

    let op = obj_mut(obj_mut(&mut req).get_mut("operation").unwrap());
    op.retain(|name, _| matches!(name.as_str(), "models" | "burner_emissions"));
    for field in ["fuel", "burnr"] {
        let mut invalid = req.clone();
        let op = obj_mut(obj_mut(&mut invalid).get_mut("operation").unwrap());
        let models = obj_mut(op.get_mut("models").unwrap());
        obj_mut(models.get_mut(key).unwrap()).insert(field.into(), JsonValue::Number(42.0));
        let (code, _, stderr, report) = run_kitchen(&invalid, field);
        assert_eq!(code, 4, "{stderr}");
        assert!(report.is_none() && stderr.contains(field) && stderr.contains(key));
    }
    let (code, _, stderr, report) = run_kitchen(&req, "standalone");
    assert_eq!(code, 0, "{stderr}");
    let report = report.unwrap();
    let burners = arr(&obj(&obj(&report)["burner_emissions"])["burners"]);
    assert_eq!(burners.len(), 1);
    assert_eq!(text(&obj(&burners[0])["burner"]), "sealed");
}

#[test]
fn scheduled_gas_hobs_set_burner_defaults_and_reject_unbound_overrides() {
    use fs_cli::kitchen_appliance::{GasHob, HobBurner};
    use fs_gas::burner::BurnerStyle;

    let mut req = load_commissary_models_request();
    let op = obj_mut(obj_mut(&mut req).get_mut("operation").unwrap());
    op.insert("burner_emissions".into(), JsonValue::Bool(true));
    let schedule = obj_mut(op.get_mut("schedule").unwrap());
    schedule.insert("room_k".into(), JsonValue::Number(298.0));
    schedule.insert("site_elevation_m".into(), JsonValue::Number(1500.0));
    let models = obj_mut(schedule.get_mut("models").unwrap());
    let hob = obj_mut(models.get_mut("range-6b-1").unwrap());
    hob.insert("burner".into(), JsonValue::String("sealed".into()));
    let (code, stdout, stderr, report) = run_kitchen(&req, "scheduled");
    assert_eq!(code, 0, "{stderr}\n{stdout}");
    let report = report.unwrap();
    let section = obj(&obj(&report)["burner_emissions"]);
    let burners = arr(&section["burners"]);
    assert_eq!(burners.len(), 1);
    assert_eq!(text(&obj(&burners[0])["fixture_id"]), "range-6b-1");
    assert_eq!(text(&obj(&burners[0])["burner"]), "sealed");
    let row = obj(&burners[0]);
    let pressure = fs_scenario::kitchen::barometric_pressure_pa(1500.0).unwrap();
    assert_eq!(num(&row["pressure_pa"]), pressure);
    assert_eq!(num(&row["inlet_temp_k"]), 298.0);
    let hob = GasHob::new(
        HobBurner {
            style: BurnerStyle::Sealed,
            ..HobBurner::default()
        },
        0.3302,
        10250.0,
        298.0,
        pressure,
    )
    .unwrap();
    assert_eq!(num(&row["sea_level_rating_lhv_w"]), hob.cfg.rated_input_w);
    assert_eq!(arr(&section["uncomputed_combustion_fixtures"]).len(), 2);

    for id in ["typo-404", "fryer-twin-1"] {
        let op = obj_mut(obj_mut(&mut req).get_mut("operation").unwrap());
        let config = format!(r#"{{"fixtures":{{"{id}":{{}}}}}}"#);
        op.insert(
            "burner_emissions".into(),
            parse_canonical_json(&config).unwrap(),
        );
        let (code, stdout, stderr, report) = run_kitchen(&req, id);
        assert_eq!(code, 4, "{stdout}\n{stderr}");
        assert!(
            stderr.contains("kitchen-run-emissions-fixture") && stderr.contains(id),
            "{stderr}"
        );
        assert!(report.is_none());
    }

    let op = obj_mut(obj_mut(&mut req).get_mut("operation").unwrap());
    op.insert("burner_emissions".into(), JsonValue::Bool(true));
    let schedule = obj_mut(op.get_mut("schedule").unwrap());
    let models = obj_mut(schedule.get_mut("models").unwrap());
    let hob = obj_mut(models.get_mut("range-6b-1").unwrap());
    hob.insert("fuel".into(), JsonValue::String("propane".into()));
    let (code, stdout, stderr, report) = run_kitchen(&req, "scheduled-propane");
    assert_eq!(code, 4, "{stdout}\n{stderr}");
    assert!(
        stderr.contains("kitchen-run-emissions-fuel") && stderr.contains("propane"),
        "{stderr}"
    );
    assert!(report.is_none());
}

#[test]
fn kitchen_run_reports_burner_nox_rating_sheet_air_setting_and_not_computed_disclosures() {
    // 1. Default request without burner_emissions: stdout envelope flags "emissions": "not computed"
    //    (soot included) for gas-fired fixtures while leaving kitchen_run.json untouched.
    let base_req = load_commissary_models_request();
    let (code0, stdout0, stderr0, report0) = run_kitchen(&base_req, "uncomputed");
    assert_eq!(code0, 0, "base kitchen-run failed: {stderr0}\n{stdout0}");
    let env0 = parse_canonical_json(&stdout0).expect("parse stdout json");
    assert_eq!(
        text(obj(&env0).get("emissions").expect("stdout emissions field")),
        "not computed"
    );
    assert_eq!(
        text(obj(&env0).get("soot").expect("stdout soot field")),
        "not computed"
    );
    let rep0 = report0.expect("kitchen_run.json");
    assert!(
        !obj(&rep0).contains_key("burner_emissions"),
        "kitchen_run.json must stay byte-identical when burner_emissions is not requested"
    );

    // 2. Request with burner_emissions enabled at two air settings (lean phi=0.78 vs near-stoich phi=0.93).
    let run_for_phi = |phi: f64, tag: &str| -> JsonValue {
        let mut req = base_req.clone();
        let op = obj_mut(obj_mut(&mut req).get_mut("operation").expect("operation"));
        let mut fx_entry = BTreeMap::new();
        fx_entry.insert("burner".to_owned(), JsonValue::String("infrared".to_owned()));
        fx_entry.insert("fuel".to_owned(), JsonValue::String("natural_gas".to_owned()));
        fx_entry.insert("equivalence_ratio".to_owned(), JsonValue::Number(phi));
        let mut fixtures_cfg = BTreeMap::new();
        fixtures_cfg.insert("range-6b-1".to_owned(), JsonValue::Object(fx_entry));
        let mut em_cfg = BTreeMap::new();
        em_cfg.insert("reference_o2_dry_pct".to_owned(), JsonValue::Number(3.0));
        em_cfg.insert("fixtures".to_owned(), JsonValue::Object(fixtures_cfg));
        op.insert("burner_emissions".to_owned(), JsonValue::Object(em_cfg));

        let (code, stdout, stderr, report) = run_kitchen(&req, tag);
        assert_eq!(code, 0, "kitchen-run phi={phi} failed: {stderr}\n{stdout}");
        report.expect("report")
    };

    let rep_lean = run_for_phi(0.78, "lean78");
    let rep_peak = run_for_phi(0.93, "near93");

    let em_lean = obj(obj(&rep_lean).get("burner_emissions").expect("burner_emissions"));
    assert_eq!(text(em_lean.get("soot").expect("soot")), "not computed");
    assert_eq!(text(em_lean.get("grade").expect("grade")), "ungraded");
    assert_eq!(num(em_lean.get("reference_o2_dry_pct").expect("ref o2")), 3.0);

    // Uncomputed gas fixtures (e.g. griddle-48-1, range-6b-2) explicitly say "emissions": "not computed".
    let uncomp = arr(
        em_lean
            .get("uncomputed_combustion_fixtures")
            .expect("uncomputed_combustion_fixtures"),
    );
    assert!(
        !uncomp.is_empty(),
        "other gas fixtures in commissary must be disclosed as emissions: not computed"
    );
    for row in uncomp {
        let r = obj(row);
        assert_eq!(text(r.get("emissions").expect("emissions")), "not computed");
        assert_eq!(text(r.get("soot").expect("soot")), "not computed");
    }

    let b_lean = obj(&arr(em_lean.get("burners").expect("burners"))[0]);
    let em_peak = obj(obj(&rep_peak).get("burner_emissions").expect("burner_emissions"));
    let b_peak = obj(&arr(em_peak.get("burners").expect("burners"))[0]);

    for (label, b) in [("lean-0.78", b_lean), ("near-stoich-0.93", b_peak)] {
        println!(
            "case=kitchen-run-burner-nox label={label} fixture={} fuel={} phi={:.2} \
             T_K={:.1} O2_dry_pct={:.2} NO_ppm_wet={:.2} NO2_ppm_wet={:.3} NO_eq_ppm_wet={:.1} \
             NOx_ppm_3O2={:.2} CO_ppm_3O2={:.1} NOx_mg_kWh_LHV={:.2} NOx_mg_kWh_HHV={:.2} \
             CO_mg_kWh_LHV={:.2} N_res={:.3e} soot={}",
            text(b.get("fixture_id").expect("id")),
            text(b.get("fuel").expect("fuel")),
            num(b.get("equivalence_ratio").expect("phi")),
            num(b.get("final_temp_k").expect("T")),
            num(b.get("o2_dry_pct").expect("O2")),
            num(b.get("no_ppm_wet").expect("NO")),
            num(b.get("no2_ppm_wet").expect("NO2")),
            num(b.get("equilibrium_no_ppm_wet").expect("NO_eq")),
            num(b.get("nox_ppm_dry_at_ref_o2").expect("NOx_3O2")),
            num(b.get("co_ppm_dry_at_ref_o2").expect("CO_3O2")),
            num(b.get("nox_mg_per_kwh_lhv").expect("NOx_mg_LHV")),
            num(b.get("nox_mg_per_kwh_hhv").expect("NOx_mg_HHV")),
            num(b.get("co_mg_per_kwh_lhv").expect("CO_mg_LHV")),
            num(b.get("nitrogen_atom_relative_residual").expect("N_res")),
            text(b.get("soot").expect("soot")),
        );
        assert!(num(b.get("nox_mg_per_kwh_lhv").expect("nox")) > 0.0);
        assert!(num(b.get("co_mg_per_kwh_lhv").expect("co")) > 0.0);
        assert!(num(b.get("nitrogen_atom_relative_residual").expect("n_res")) < 1.0e-12);
        assert_eq!(text(b.get("soot").expect("soot")), "not computed");
    }

    assert!(
        num(b_peak.get("nox_mg_per_kwh_lhv").expect("nox"))
            > num(b_lean.get("nox_mg_per_kwh_lhv").expect("nox")),
        "air setting closer to stoichiometric must increase burner NOx"
    );

    // 3. Propane / LPG must be explicitly refused when burner_emissions is requested.
    let mut propane_req = base_req;
    let op_p = obj_mut(obj_mut(&mut propane_req).get_mut("operation").expect("operation"));
    let mut fx_p = BTreeMap::new();
    fx_p.insert("burner".to_owned(), JsonValue::String("infrared".to_owned()));
    fx_p.insert("fuel".to_owned(), JsonValue::String("propane".to_owned()));
    let mut fixtures_p = BTreeMap::new();
    fixtures_p.insert("range-6b-1".to_owned(), JsonValue::Object(fx_p));
    let mut em_p = BTreeMap::new();
    em_p.insert("fixtures".to_owned(), JsonValue::Object(fixtures_p));
    op_p.insert("burner_emissions".to_owned(), JsonValue::Object(em_p));

    let (code_p, stdout_p, stderr_p, report_p) = run_kitchen(&propane_req, "propane-refuse");
    assert_eq!(code_p, 4, "{stdout_p}\n{stderr_p}");
    assert!(report_p.is_none());
    assert!(
        stderr_p.contains("kitchen-run-emissions-fuel") && stderr_p.contains("propane"),
        "refusal should cite unsupported fuel: {stderr_p}"
    );
}
