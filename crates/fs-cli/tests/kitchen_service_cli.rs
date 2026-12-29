//! CLI acceptance suite for `frankensim [--json] kitchen-service <request.json> <wiring.json> <out_dir>`
//! (bead `frankensim-jm0o9.4.6`) on the 3,200 sq ft commissary (`commissary_models_3200`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use fs_cli::kitchen_run::KITCHEN_RUN_REPORT_FILE;
use fs_cli::kitchen_service::{
    KITCHEN_SERVICE_FILE, KITCHEN_SERVICE_REPORT_SCHEMA, KITCHEN_SERVICE_REQUEST_FILE,
    KITCHEN_SERVICE_WIRING_SCHEMA,
};
use fs_math::c64::C64;
use fs_scenario::kitchen::{JsonValue, parse_canonical_json, write_canonical_json};

const SQRT_3: f64 = 1.732_050_807_568_877_2;

fn commissary_request_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/kitchen_wasm_parity/commissary_models_3200.request.json")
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

fn z(r: f64, x: f64) -> JsonValue {
    o(&[("r", n(r)), ("x", n(x))])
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
        JsonValue::Number(x) => *x,
        other => panic!("expected number, got {other:?}"),
    }
}

fn st(v: &JsonValue) -> &str {
    match v {
        JsonValue::String(t) => t.as_str(),
        other => panic!("expected string, got {other:?}"),
    }
}

fn circuit_row<'a>(report: &'a JsonValue, circuit_id: &str) -> &'a JsonValue {
    arr(at(report, &["circuits"]))
        .iter()
        .find(|c| st(at(c, &["circuit_id"])) == circuit_id)
        .unwrap_or_else(|| panic!("missing circuit {circuit_id} in report"))
}

fn panel_row<'a>(report: &'a JsonValue, panel_id: &str) -> &'a JsonValue {
    arr(at(report, &["panels"]))
        .iter()
        .find(|p| st(at(p, &["panel_id"])) == panel_id)
        .unwrap_or_else(|| panic!("missing panel {panel_id} in report"))
}

/// Realistic two-panel commercial wiring for `commissary_models_3200`:
/// - `panel-480v` (480Y/277 V, 60 Hz): 3 roll-in combis + conveyor dishwasher
/// - `panel-208v` (208Y/120 V, 60 Hz): booster, braise/kettle, blast chiller, twin electric
///   fryer (34 kW), walk-in/ice refrigeration (1-ph L-L), 3 holding cabinets & prep (1-ph L-N).
fn commissary_wiring(
    source_z_480: C64,
    feeder_z_480: C64,
    neutral_z_480: C64,
    branch_z_480: C64,
    source_z_208: C64,
    feeder_z_208: C64,
    neutral_z_208: C64,
    fryer_branch_z: C64,
    other_208_branch_z: C64,
    branch_z_120: C64,
) -> JsonValue {
    let ckt = |id: &str, conn: &str, bz: C64| {
        o(&[
            ("circuit_id", s(id)),
            ("connection", s(conn)),
            ("branch_z_ohm", z(bz.re, bz.im)),
        ])
    };
    let panel_480 = o(&[
        ("panel_id", s("panel-480v")),
        ("frequency_hz", n(60.0)),
        ("rotation", s("abc")),
        ("source_v_ll_v", n(480.0)),
        ("source_z_ohm", z(source_z_480.re, source_z_480.im)),
        ("feeder_z_ohm", z(feeder_z_480.re, feeder_z_480.im)),
        ("neutral_z_ohm", z(neutral_z_480.re, neutral_z_480.im)),
        (
            "circuits",
            JsonValue::Array(vec![
                ckt("ckt-combi-1-480v-3ph-60a", "3ph-delta", branch_z_480),
                ckt("ckt-combi-2-480v-3ph-60a", "3ph-delta", branch_z_480),
                ckt("ckt-combi-3-480v-3ph-60a", "3ph-delta", branch_z_480),
                ckt("ckt-conveyor-480v-3ph-50a", "3ph-delta", branch_z_480),
            ]),
        ),
    ]);
    let panel_208 = o(&[
        ("panel_id", s("panel-208v")),
        ("frequency_hz", n(60.0)),
        ("rotation", s("abc")),
        ("source_v_ll_v", n(208.0)),
        ("source_z_ohm", z(source_z_208.re, source_z_208.im)),
        ("feeder_z_ohm", z(feeder_z_208.re, feeder_z_208.im)),
        ("neutral_z_ohm", z(neutral_z_208.re, neutral_z_208.im)),
        (
            "circuits",
            JsonValue::Array(vec![
                ckt("ckt-booster-208v-3ph-150a", "3ph-delta", other_208_branch_z),
                ckt(
                    "ckt-braise-kettle-208v-3ph-150a",
                    "3ph-delta",
                    other_208_branch_z,
                ),
                ckt("ckt-blast-208v-3ph-30a", "3ph-delta", other_208_branch_z),
                ckt("ckt-fryer-3ph-125a", "3ph-delta", fryer_branch_z),
                ckt("ckt-cold-208v-1ph-60a", "ll-ab", other_208_branch_z),
                ckt("ckt-holding-120v-1ph-30a-1", "ln-a", branch_z_120),
                ckt("ckt-holding-120v-1ph-30a-2", "ln-b", branch_z_120),
                ckt("ckt-holding-120v-1ph-30a-3", "ln-c", branch_z_120),
                ckt("ckt-prep-120v-1ph-40a", "ln-a", branch_z_120),
            ]),
        ),
    ]);
    o(&[
        ("schema", s(KITCHEN_SERVICE_WIRING_SCHEMA)),
        ("panels", JsonValue::Array(vec![panel_480, panel_208])),
    ])
}

fn default_commissary_wiring() -> (JsonValue, C64, C64, C64) {
    let source_z_208 = C64::new(0.006, 0.014);
    let feeder_z_208 = C64::new(0.012, 0.008);
    let fryer_branch_z = C64::new(0.022, 0.006);
    let wiring = commissary_wiring(
        C64::new(0.012, 0.032),
        C64::new(0.018, 0.010),
        C64::new(0.018, 0.010),
        C64::new(0.025, 0.008),
        source_z_208,
        feeder_z_208,
        C64::new(0.014, 0.008),
        fryer_branch_z,
        C64::new(0.018, 0.005),
        C64::new(0.040, 0.006),
    );
    (wiring, source_z_208, feeder_z_208, fryer_branch_z)
}

fn run_kitchen_service(request: &Path, wiring: &Path, out: &Path) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .arg("--json")
        .arg("kitchen-service")
        .args([request, wiring, out])
        .output()
        .expect("run frankensim kitchen-service")
}

fn run_kitchen_run(request: &Path, out: &Path) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .arg("--json")
        .arg("kitchen-run")
        .args([request, out])
        .output()
        .expect("run frankensim kitchen-run")
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "frankensim-kitchen-service-{tag}-{}",
        std::process::id()
    ));
    if dir.exists() {
        fs::remove_dir_all(&dir).expect("clean temp dir");
    }
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Collect every dotted path where two canonical JSON trees differ.
fn diff_json_paths(a: &JsonValue, b: &JsonValue, prefix: &str, out: &mut Vec<String>) {
    match (a, b) {
        (JsonValue::Object(ma), JsonValue::Object(mb)) => {
            for (k, va) in ma {
                let p = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                match mb.get(k) {
                    Some(vb) => diff_json_paths(va, vb, &p, out),
                    None => out.push(p),
                }
            }
            for k in mb.keys() {
                if !ma.contains_key(k) {
                    let p = if prefix.is_empty() {
                        k.clone()
                    } else {
                        format!("{prefix}.{k}")
                    };
                    out.push(p);
                }
            }
        }
        (JsonValue::Array(aa), JsonValue::Array(ab)) => {
            if aa.len() != ab.len() {
                out.push(prefix.to_owned());
                return;
            }
            for (i, (va, vb)) in aa.iter().zip(ab.iter()).enumerate() {
                diff_json_paths(va, vb, &format!("{prefix}[{i}]"), out);
            }
        }
        (JsonValue::Number(xa), JsonValue::Number(xb)) => {
            if xa.to_bits() != xb.to_bits() {
                out.push(prefix.to_owned());
            }
        }
        _ if a != b => out.push(prefix.to_owned()),
        _ => {}
    }
}

fn fryer_preheat_kwh_sum(kitchen_run_report: &JsonValue) -> f64 {
    let mut sum = 0.0;
    let mut found = 0usize;
    for day in arr(at(kitchen_run_report, &["bill", "day_types"])) {
        for app in arr(at(day, &["appliances"])) {
            if st(at(app, &["fixture_id"])) == "fryer-twin-1" {
                sum += num(at(app, &["preheat_kwh"]));
                found += 1;
            }
        }
    }
    assert!(found > 0, "expected fryer-twin-1 rows in bill.day_types");
    sum
}

#[test]
fn commissary_kitchen_service_voltage_divider_sag_diff_and_kitchen_run_e2e() {
    let dir = temp_dir("e2e");
    let req_path = commissary_request_path();
    let (wiring_json, source_z_208, feeder_z_208, fryer_branch_z) = default_commissary_wiring();
    let wiring_path = dir.join("wiring.json");
    fs::write(
        &wiring_path,
        write_canonical_json(&wiring_json).expect("encode wiring"),
    )
    .expect("write wiring");

    let out_dir = dir.join("service_out");
    let output = run_kitchen_service(&req_path, &wiring_path, &out_dir);
    assert_eq!(
        output.status.code(),
        Some(0),
        "kitchen-service failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let service_bytes = fs::read(out_dir.join(KITCHEN_SERVICE_FILE)).expect("read service report");
    let updated_bytes =
        fs::read(out_dir.join(KITCHEN_SERVICE_REQUEST_FILE)).expect("read updated request");
    let service = parse_canonical_json(std::str::from_utf8(&service_bytes).expect("utf8"))
        .expect("parse service");
    let updated_req = parse_canonical_json(std::str::from_utf8(&updated_bytes).expect("utf8"))
        .expect("parse updated request");
    let original_req =
        parse_canonical_json(&fs::read_to_string(&req_path).expect("read original request"))
            .expect("parse original request");

    assert_eq!(st(at(&service, &["schema"])), KITCHEN_SERVICE_REPORT_SCHEMA);
    assert_eq!(st(at(&service, &["basis"])), "ungraded");

    // 1. Fryer circuit alone matches exact analytical voltage divider:
    //    V_alone = 208 * R / |R + Z|, R = 208^2 / 34000 ohm, Z = Z_source + Z_feeder + Z_branch.
    let fryer = circuit_row(&service, "ckt-fryer-3ph-125a");
    let r_fryer = (208.0 * 208.0) / 34_000.0;
    let z_total = source_z_208 + feeder_z_208 + fryer_branch_z;
    let expected_alone_v = 208.0 * r_fryer / (C64::from_re(r_fryer) + z_total).abs();
    let actual_alone_v = num(at(fryer, &["voltage_alone_v"]));
    let actual_all_on_v = num(at(fryer, &["voltage_all_on_v"]));
    assert!(
        (actual_alone_v - expected_alone_v).abs() < 1.0e-3,
        "fryer alone voltage {actual_alone_v:.6} V vs analytical divider {expected_alone_v:.6} V \
         (diff {:.6} mV)",
        (actual_alone_v - expected_alone_v).abs() * 1.0e3
    );

    // Every three-phase circuit is strictly lower with everything on than alone.
    let mut three_phase_checked = 0usize;
    for c in arr(at(&service, &["circuits"])) {
        if (num(at(c, &["phases"])) - 3.0).abs() < 1.0e-9 {
            let cid = st(at(c, &["circuit_id"]));
            let v_all = num(at(c, &["voltage_all_on_v"]));
            let v_alone = num(at(c, &["voltage_alone_v"]));
            assert!(
                v_all < v_alone,
                "3-phase circuit {cid} should sag further with everything on: all_on={v_all:.4} V \
                 vs alone={v_alone:.4} V"
            );
            three_phase_checked += 1;
        }
    }
    assert_eq!(
        three_phase_checked, 8,
        "commissary_models_3200 has 8 three-phase circuits (4 on 480 V + 4 on 208 V)"
    );

    // Verify panel unbalance & fault currents are populated and physically sane.
    let p208 = panel_row(&service, "panel-208v");
    assert!(num(at(p208, &["unbalance", "negative_sequence_ratio"])) > 0.0);
    let z_f208 = source_z_208 + feeder_z_208;
    let expected_fault_3ph = (208.0 / SQRT_3) / z_f208.abs();
    let actual_fault_3ph = num(at(p208, &["fault_currents_a", "bolted_three_phase_a"]));
    assert!(
        (actual_fault_3ph - expected_fault_3ph).abs() / expected_fault_3ph < 1.0e-6,
        "208 V 3-phase fault {actual_fault_3ph:.2} A vs {expected_fault_3ph:.2} A"
    );

    // Verify compressor circuits use constant-power ZIP [0, 0, 1].
    let blast = circuit_row(&service, "ckt-blast-208v-3ph-30a");
    let blast_zip: Vec<f64> = arr(at(blast, &["zip_p"])).iter().map(num).collect();
    assert_eq!(blast_zip, vec![0.0, 0.0, 1.0]);

    // 2. Written request differs from original in fryer's supply_v ONLY.
    let mut diffs = Vec::new();
    diff_json_paths(&original_req, &updated_req, "", &mut diffs);
    assert_eq!(
        diffs,
        vec!["operation.schedule.models.fryer-twin-1.supply_v".to_owned()],
        "written request must differ in fryer-twin-1's supply_v only"
    );
    let updated_supply_v = num(at(
        &updated_req,
        &[
            "operation",
            "schedule",
            "models",
            "fryer-twin-1",
            "supply_v",
        ],
    ));
    assert_eq!(updated_supply_v.to_bits(), actual_all_on_v.to_bits());
    assert!(
        updated_supply_v < 208.0,
        "sagged fryer terminal voltage {updated_supply_v:.3} V must be below 208 V"
    );

    // Determinism: running twice produces byte-identical outputs.
    let out_dir_2 = dir.join("service_out_2");
    let out2 = run_kitchen_service(&req_path, &wiring_path, &out_dir_2);
    assert_eq!(out2.status.code(), Some(0));
    assert_eq!(
        service_bytes,
        fs::read(out_dir_2.join(KITCHEN_SERVICE_FILE)).expect("read service 2")
    );
    assert_eq!(
        updated_bytes,
        fs::read(out_dir_2.join(KITCHEN_SERVICE_REQUEST_FILE)).expect("read req 2")
    );

    // 5. Through the binary: kitchen-run accepts the written request and fryer preheat energy goes up.
    let run_nominal_dir = dir.join("run_nominal");
    let run_sagged_dir = dir.join("run_sagged");
    let res_nom = run_kitchen_run(&req_path, &run_nominal_dir);
    assert_eq!(
        res_nom.status.code(),
        Some(0),
        "nominal kitchen-run failed: {}",
        String::from_utf8_lossy(&res_nom.stderr)
    );
    let res_sag = run_kitchen_run(&out_dir.join(KITCHEN_SERVICE_REQUEST_FILE), &run_sagged_dir);
    assert_eq!(
        res_sag.status.code(),
        Some(0),
        "sagged kitchen-run failed: {}",
        String::from_utf8_lossy(&res_sag.stderr)
    );
    let rep_nom = parse_canonical_json(
        &fs::read_to_string(run_nominal_dir.join(KITCHEN_RUN_REPORT_FILE)).expect("nominal report"),
    )
    .expect("parse nominal");
    let rep_sag = parse_canonical_json(
        &fs::read_to_string(run_sagged_dir.join(KITCHEN_RUN_REPORT_FILE)).expect("sagged report"),
    )
    .expect("parse sagged");
    let preheat_nom = fryer_preheat_kwh_sum(&rep_nom);
    let preheat_sag = fryer_preheat_kwh_sum(&rep_sag);
    eprintln!(
        "case=kitchen-service-commissary fryer_alone_v={actual_alone_v:.4} \
         expected_divider_v={expected_alone_v:.4} fryer_all_on_v={actual_all_on_v:.4} \
         preheat_kwh_nom={preheat_nom:.3} preheat_kwh_sag={preheat_sag:.3}"
    );
    assert!(
        preheat_sag > preheat_nom,
        "lower supply voltage ({actual_all_on_v:.3} V vs 208 V) must lengthen preheat and raise \
         preheat energy: sagged={preheat_sag:.4} kWh vs nominal={preheat_nom:.4} kWh"
    );
}

/// Without `--json` the command says what it wrote: the circuit that loses most comes first, and
/// the fryer's voltage and the short-circuit current are those of the report.
#[test]
fn text_mode_says_the_voltages_that_the_report_holds() {
    let dir = temp_dir("words");
    let wiring_path = dir.join("wiring.json");
    fs::write(
        &wiring_path,
        write_canonical_json(&default_commissary_wiring().0).expect("encode wiring"),
    )
    .expect("write wiring");
    let out_dir = dir.join("out");
    let output = Command::new(env!("CARGO_BIN_EXE_frankensim"))
        .arg("kitchen-service")
        .args([&commissary_request_path(), &wiring_path, &out_dir])
        .output()
        .expect("run frankensim kitchen-service");
    let said = String::from_utf8(output.stdout).expect("utf8");
    assert_eq!(output.status.code(), Some(0), "{said}");
    let written = fs::read(out_dir.join(KITCHEN_SERVICE_FILE)).expect("read service report");
    let report = parse_canonical_json(std::str::from_utf8(&written).expect("utf8"))
        .expect("parse service report");

    let circuits = arr(at(&report, &["circuits"]));
    let loss = |row: &JsonValue| num(at(row, &["voltage_drop_all_on_pct"]));
    let worst = circuits
        .iter()
        .max_by(|a, b| loss(a).total_cmp(&loss(b)))
        .expect("a circuit");
    let listed: Vec<&str> = said
        .lines()
        .filter(|line| line.starts_with("    `"))
        .collect();
    assert_eq!(listed.len(), 8, "{said}");
    assert!(
        listed[0].contains(&format!("`{}`", st(at(worst, &["circuit_id"])))),
        "{said}"
    );
    assert!(
        said.contains(&format!("    and {} more, none", circuits.len() - 8)),
        "{said}"
    );
    let fryer = circuit_row(&report, "ckt-fryer-3ph-125a");
    let volts = format!("{:.1}", num(at(fryer, &["voltage_all_on_v"])));
    let volts = volts.trim_end_matches(".0");
    for line in [
        format!(
            "    `ckt-fryer-3ph-125a` (fryer-twin-1): {volts} V of 208 V, {:.1} % less; ",
            loss(fryer)
        ),
        format!(
            "  `fryer-twin-1` gets {volts} V instead of 208 V in {KITCHEN_SERVICE_REQUEST_FILE}\n"
        ),
        format!(
            "  panel `panel-208v`: a bolted short circuit carries {:.0} A between three phases, ",
            num(at(
                panel_row(&report, "panel-208v"),
                &["fault_currents_a", "bolted_three_phase_a"]
            ))
        ),
    ] {
        assert!(said.contains(&line), "missing {line:?} in\n{said}");
    }

    // The files are those of the JSON form of the command.
    let json_dir = dir.join("json");
    let json = run_kitchen_service(&commissary_request_path(), &wiring_path, &json_dir);
    assert_eq!(json.status.code(), Some(0));
    assert_eq!(
        written,
        fs::read(json_dir.join(KITCHEN_SERVICE_FILE)).expect("read service report")
    );
}

#[test]
fn wires_without_impedance_leave_every_circuit_at_source_voltage_within_2_mv() {
    let dir = temp_dir("zero-wire-z");
    let req_path = commissary_request_path();
    let stiff_source = C64::new(1.0e-6, 0.0);
    let zero = C64::ZERO;
    let wiring = commissary_wiring(
        stiff_source,
        zero,
        zero,
        zero,
        stiff_source,
        zero,
        zero,
        zero,
        zero,
        zero,
    );
    let wiring_path = dir.join("wiring_zero.json");
    fs::write(
        &wiring_path,
        write_canonical_json(&wiring).expect("encode zero wiring"),
    )
    .expect("write zero wiring");

    let out_dir = dir.join("out");
    let out = run_kitchen_service(&req_path, &wiring_path, &out_dir);
    assert_eq!(
        out.status.code(),
        Some(0),
        "zero-wire kitchen-service failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let service = parse_canonical_json(
        &fs::read_to_string(out_dir.join(KITCHEN_SERVICE_FILE)).expect("read service"),
    )
    .expect("parse service");
    for c in arr(at(&service, &["circuits"])) {
        let cid = st(at(c, &["circuit_id"]));
        let source_v = num(at(c, &["source_v"]));
        let v_all = num(at(c, &["voltage_all_on_v"]));
        let v_alone = num(at(c, &["voltage_alone_v"]));
        assert!(
            (v_all - source_v).abs() < 2.0e-3,
            "circuit {cid} all-on voltage {v_all:.6} V differs from source {source_v:.6} V by \
             {:.3} mV (> 2 mV)",
            (v_all - source_v).abs() * 1.0e3
        );
        assert!(
            (v_alone - source_v).abs() < 2.0e-3,
            "circuit {cid} alone voltage {v_alone:.6} V differs from source {source_v:.6} V by \
             {:.3} mV (> 2 mV)",
            (v_alone - source_v).abs() * 1.0e3
        );
    }
}

#[test]
fn missing_extra_and_contradicting_circuits_are_refused_by_name() {
    let dir = temp_dir("refusals");
    let req_path = commissary_request_path();
    let (base_wiring, _, _, _) = default_commissary_wiring();

    let assert_refused = |tag: &str, wiring: &JsonValue, must_name: &str| {
        let wp = dir.join(format!("{tag}.json"));
        fs::write(&wp, write_canonical_json(wiring).expect("encode")).expect("write");
        let out_dir = dir.join(format!("out_{tag}"));
        let out = run_kitchen_service(&req_path, &wp, &out_dir);
        assert_ne!(
            out.status.code(),
            Some(0),
            "{tag}: expected refusal, got success"
        );
        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            combined.contains(must_name),
            "{tag}: refusal did not name {must_name:?}:\n{combined}"
        );
        assert!(
            !out_dir.join(KITCHEN_SERVICE_FILE).exists(),
            "{tag}: refused run must not write kitchen_service.json"
        );
    };

    // 1. Missing circuit (`ckt-blast-208v-3ph-30a` dropped from panel-208v).
    let mut missing = base_wiring.clone();
    if let JsonValue::Object(root) = &mut missing
        && let Some(JsonValue::Array(panels)) = root.get_mut("panels")
        && let JsonValue::Object(p208) = &mut panels[1]
        && let Some(JsonValue::Array(ckts)) = p208.get_mut("circuits")
    {
        ckts.retain(|c| st(at(c, &["circuit_id"])) != "ckt-blast-208v-3ph-30a");
    }
    assert_refused("missing", &missing, "ckt-blast-208v-3ph-30a");

    // 2. Extra circuit not in the request (`ckt-ghost-208v-3ph-40a`).
    let mut extra = base_wiring.clone();
    if let JsonValue::Object(root) = &mut extra
        && let Some(JsonValue::Array(panels)) = root.get_mut("panels")
        && let JsonValue::Object(p208) = &mut panels[1]
        && let Some(JsonValue::Array(ckts)) = p208.get_mut("circuits")
    {
        ckts.push(o(&[
            ("circuit_id", s("ckt-ghost-208v-3ph-40a")),
            ("connection", s("3ph-delta")),
            ("branch_z_ohm", z(0.01, 0.005)),
        ]));
    }
    assert_refused("extra", &extra, "ckt-ghost-208v-3ph-40a");

    // 3. Connection contradicting phase count (`ckt-fryer-3ph-125a` declared single-phase ll-ab).
    let mut bad_phase = base_wiring.clone();
    if let JsonValue::Object(root) = &mut bad_phase
        && let Some(JsonValue::Array(panels)) = root.get_mut("panels")
        && let JsonValue::Object(p208) = &mut panels[1]
        && let Some(JsonValue::Array(ckts)) = p208.get_mut("circuits")
    {
        for c in ckts.iter_mut() {
            if st(at(c, &["circuit_id"])) == "ckt-fryer-3ph-125a"
                && let JsonValue::Object(cm) = c
            {
                cm.insert("connection".to_owned(), s("ll-ab"));
            }
        }
    }
    assert_refused("bad-phase", &bad_phase, "ckt-fryer-3ph-125a");

    // 4. Connection contradicting nominal voltage (`ckt-holding-120v-1ph-30a-1` declared ll-ab on 208 V panel).
    let mut bad_voltage = base_wiring.clone();
    if let JsonValue::Object(root) = &mut bad_voltage
        && let Some(JsonValue::Array(panels)) = root.get_mut("panels")
        && let JsonValue::Object(p208) = &mut panels[1]
        && let Some(JsonValue::Array(ckts)) = p208.get_mut("circuits")
    {
        for c in ckts.iter_mut() {
            if st(at(c, &["circuit_id"])) == "ckt-holding-120v-1ph-30a-1"
                && let JsonValue::Object(cm) = c
            {
                cm.insert("connection".to_owned(), s("ll-ab"));
            }
        }
    }
    assert_refused("bad-voltage", &bad_voltage, "ckt-holding-120v-1ph-30a-1");
}
