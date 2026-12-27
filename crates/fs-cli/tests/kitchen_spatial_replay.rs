//! E2E L6 spatial-contact replay & `KM4.2` thermal-infiltration verification
//! (`KM6.4`):
//! - Verifies exact agreement between `fs-mbd::kitchen_flow::evaluate_door_infiltration`
//!   and `fs-airflow::opening::solve_gosney_olama_infiltration` across walk-in cooler,
//!   walk-in freezer, and combi-oven doors.
//! - Verifies `frankensim --json kitchen-spatial run <req.json> <out_dir>` E2E
//!   on a 1,500 sq ft MRKT-like catering hub (5 cooks, 3 speed racks, walk-in +
//!   2 combis + range line, 3-hour surge), checking bit-identical
//!   `fldt.catering.sim_replay.v1` SHA-256 across 2 runs, coupled door-open BTU
//!   increase under 36" congestion vs 48" baseline, Pass-P9 zero-SVG/HTML numeric
//!   contour JSON, `fs-evidence::Color::Estimated` ergonomics, and Law V-L16 /
//!   zero-PII planted-negative refusals.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use fs_airflow::opening::{DoorwaySpec, MoistAirState, solve_gosney_olama_infiltration};
use fs_cli::exit;
use fs_evidence::{Color, validate_color_payload};
use fs_mbd::kitchen_flow::{
    ApplianceDoorSpec, CONGESTION_CONTOUR_SCHEMA_ID, DoorGeometry, DoorKind,
    ERGONOMIC_ESTIMATOR_DISPERSION, ERGONOMIC_ESTIMATOR_ID, ERGONOMIC_EVIDENCE_COLOR,
    ERGONOMIC_NO_CLAIM, GOSNEY_OLAMA_CD, SIM_REPLAY_SCHEMA_ID, Vec2, assert_replay_json_clean,
    evaluate_door_infiltration, find_pii_or_video_bytes_leak, find_raw_markup_leak,
    parse_canonical_json, sha256_hex,
};
use fs_scenario::kitchen::barometric_pressure_pa;

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "frankensim_km64_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn door_infiltration_matches_km4_2_fs_airflow_gosney_olama_to_machine_precision() {
    let baro_pa = barometric_pressure_pa(1609.0).expect("Denver elevation ISA pressure");
    let amb_t = 300.15;
    let amb_rh = 0.50;

    let cases = [
        (
            "walkin-cooler",
            DoorKind::WalkInDoor,
            0.91,
            2.03,
            275.37,
            0.85,
            0.55,
            0.85,
        ),
        (
            "walkin-freezer",
            DoorKind::WalkInDoor,
            0.91,
            2.03,
            255.37,
            0.85,
            1.0,
            1.0,
        ),
        (
            "combi-oven",
            DoorKind::CombiDoor,
            0.62,
            1.05,
            477.59,
            0.005,
            1.0,
            1.0,
        ),
    ];

    for (id, kind, w, h, t_enc, rh_enc, curtain, u) in cases {
        let door = ApplianceDoorSpec {
            door_id: id.to_string(),
            fixture_id: "fixture-1".to_string(),
            kind,
            geometry: DoorGeometry {
                hinge: Vec2::new(1.0, 1.0),
                leaf_width_m: w,
                leaf_thickness_m: 0.05,
                opening_height_m: h,
                closed_angle_rad: 0.0,
                swing_sign: 1.0,
                max_swing_rad: core::f64::consts::FRAC_PI_2,
                sliding: false,
            },
            enclosure_temp_k: t_enc,
            enclosure_rh: rh_enc,
            discharge_coefficient: GOSNEY_OLAMA_CD,
            curtain_transmission: curtain,
            open_slew_rate_per_s: 0.8,
            close_slew_rate_per_s: 0.7,
        };
        let mbd_sol = evaluate_door_infiltration(&door, u, amb_t, amb_rh, baro_pa);
        let airflow_spec = DoorwaySpec::gosney_olama(w, h)
            .with_open_fraction(u)
            .with_curtain_transmission(curtain)
            .with_discharge_coefficient(GOSNEY_OLAMA_CD)
            .with_barometric_pressure_pa(baro_pa);
        let airflow_sol = solve_gosney_olama_infiltration(
            airflow_spec,
            MoistAirState::new(amb_t, amb_rh),
            MoistAirState::new(t_enc, rh_enc),
        )
        .expect("KM4.2 Gosney-Olama solve");

        let expected_penalty =
            airflow_sol.total_infiltration_power_w.abs() + airflow_sol.frost_fusion_power_w;
        let rel_err =
            (mbd_sol.penalty_power_w - expected_penalty).abs() / expected_penalty.max(1.0);
        assert!(
            rel_err < 1.0e-11,
            "{id}: fs-mbd ({:.4} W) vs fs-airflow ({:.4} W) rel_err={rel_err:.3e}",
            mbd_sol.penalty_power_w,
            expected_penalty
        );
    }

    let color = Color::Estimated {
        estimator: ERGONOMIC_ESTIMATOR_ID.to_string(),
        dispersion: ERGONOMIC_ESTIMATOR_DISPERSION,
    };
    validate_color_payload(&color).expect("ergonomic Color::Estimated valid");
}

#[test]
fn cli_kitchen_spatial_mrkt_replay_determinism_btu_coupling_and_planted_negatives() {
    let dir = unique_temp_dir("mrkt_e2e");
    let req_48 = dir.join("mrkt_48in.json");
    let req_36 = dir.join("mrkt_36in.json");
    let out_48 = dir.join("out_48");
    let out_36_a = dir.join("out_36_a");
    let out_36_b = dir.join("out_36_b");

    fs::write(
        &req_48,
        r#"{"scenario_id":"mrkt-hub-48in-v1","preset":"mrkt_1500sqft_3hr","aisle_width_m":1.35,"elevation_m":180.0,"replay_sample_interval_s":5.0,"max_duration_s":10800.0}"#,
    )
    .expect("write 48in req");
    fs::write(
        &req_36,
        r#"{"scenario_id":"mrkt-hub-36in-v1","preset":"mrkt_1500sqft_3hr","aisle_width_m":0.9144,"elevation_m":180.0,"replay_sample_interval_s":5.0,"max_duration_s":10800.0}"#,
    )
    .expect("write 36in req");

    let res_48 = fs_cli::run([
        "--json".to_string(),
        "kitchen-spatial".to_string(),
        "run".to_string(),
        req_48.to_string_lossy().into_owned(),
        out_48.to_string_lossy().into_owned(),
    ]);
    assert_eq!(
        res_48.exit_code,
        exit::SUCCESS,
        "48in CLI run failed: stderr={}",
        res_48.stderr
    );
    assert!(res_48.stdout.contains("\"status\":\"ok\""));
    assert!(res_48.stdout.contains(ERGONOMIC_EVIDENCE_COLOR));
    assert!(res_48.stdout.contains(ERGONOMIC_NO_CLAIM));

    let res_36_a = fs_cli::run([
        "--json".to_string(),
        "kitchen-spatial".to_string(),
        "run".to_string(),
        req_36.to_string_lossy().into_owned(),
        out_36_a.to_string_lossy().into_owned(),
    ]);
    let res_36_b = fs_cli::run([
        "--json".to_string(),
        "kitchen-spatial".to_string(),
        "run".to_string(),
        req_36.to_string_lossy().into_owned(),
        out_36_b.to_string_lossy().into_owned(),
    ]);
    assert_eq!(
        res_36_a.exit_code,
        exit::SUCCESS,
        "stderr={}",
        res_36_a.stderr
    );
    assert_eq!(
        res_36_b.exit_code,
        exit::SUCCESS,
        "stderr={}",
        res_36_b.stderr
    );

    let replay_48 = fs::read_to_string(out_48.join("mrkt-hub-48in-v1.sim_replay.v1.json"))
        .expect("read replay 48");
    let replay_a = fs::read_to_string(out_36_a.join("mrkt-hub-36in-v1.sim_replay.v1.json"))
        .expect("read replay A");
    let replay_b = fs::read_to_string(out_36_b.join("mrkt-hub-36in-v1.sim_replay.v1.json"))
        .expect("read replay B");
    assert_eq!(replay_a, replay_b);
    let sha_a = sha256_hex(replay_a.as_bytes());
    let sha_b = sha256_hex(replay_b.as_bytes());
    assert_eq!(sha_a, sha_b);
    assert!(res_36_a.stdout.contains(&sha_a));
    assert!(replay_a.contains(SIM_REPLAY_SCHEMA_ID));
    assert_eq!(find_pii_or_video_bytes_leak(&replay_a), None);

    let parsed_48 = parse_canonical_json(&replay_48).expect("48in replay canonical parse");
    let parsed = parse_canonical_json(&replay_a).expect("36in replay canonical parse");
    assert_replay_json_clean(&parsed_48).expect("48in replay Law V-L16 & PII clean");
    assert_replay_json_clean(&parsed).expect("36in replay Law V-L16 & PII clean");

    // Verify coupled door-open thermal BTU increase under 36" congestion vs 48" baseline
    // directly from the emitted canonical replay JSON metrics!
    let extract_btu_x10 = |dom: &fs_mbd::kitchen_flow::ReplayJsonValue| -> i64 {
        let fs_mbd::kitchen_flow::ReplayJsonValue::Object(root) = dom else {
            panic!("replay root must be JSON object");
        };
        let Some(fs_mbd::kitchen_flow::ReplayJsonValue::Object(metrics)) = root.get("metrics")
        else {
            panic!("replay must carry metrics object");
        };
        let Some(fs_mbd::kitchen_flow::ReplayJsonValue::Int(v)) =
            metrics.get("total_infiltration_btu_x10")
        else {
            panic!("metrics must carry total_infiltration_btu_x10");
        };
        *v
    };
    assert!(
        extract_btu_x10(&parsed) > extract_btu_x10(&parsed_48),
        "36in MRKT infiltration BTU ({}) must exceed 48in baseline ({})",
        extract_btu_x10(&parsed),
        extract_btu_x10(&parsed_48)
    );

    let contour = fs::read_to_string(out_36_a.join("mrkt-hub-36in-v1.congestion_contour.v1.json"))
        .expect("read contour JSON");
    assert!(contour.contains(CONGESTION_CONTOUR_SCHEMA_ID));
    assert_eq!(find_raw_markup_leak(&contour), None);

    // Planted negatives: PII/video-bytes refusal. (The Law V-L16 brand-name
    // refusal was removed: the owner lifted V-L16 on 2026-11-28.)
    let pii_req = dir.join("pii_leak.json");
    fs::write(
        &pii_req,
        r#"{"scenario_id":"clean-1","employee_name":"Jane Doe","preset":"tight_aisle"}"#,
    )
    .expect("write pii req");
    let pii_out = fs_cli::run([
        "--json".to_string(),
        "kitchen-spatial".to_string(),
        "run".to_string(),
        pii_req.to_string_lossy().into_owned(),
        dir.join("out_pii").to_string_lossy().into_owned(),
    ]);
    assert_eq!(pii_out.exit_code, exit::REFUSED);
    assert!(
        pii_out
            .stderr
            .contains("cli-kitchen-spatial-pii-or-bytes-refused")
    );
}

/// One kitchen file, its crew included, answers both `kitchen-run` and `kitchen-spatial`.
#[test]
fn one_kitchen_file_goes_through_both_commands() {
    let shipped =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/kitchen_spatial/morning_prep.json");
    let dir = unique_temp_dir("own_kitchen");
    let run = |words: &[&str], file: &std::path::Path, out: &str| {
        let mut line: Vec<String> = words.iter().map(|&word| word.to_owned()).collect();
        line.push(file.to_string_lossy().into_owned());
        line.push(dir.join(out).to_string_lossy().into_owned());
        fs_cli::run(line)
    };

    let bill = run(&["kitchen-run"], &shipped, "bill");
    assert_eq!(bill.exit_code, exit::SUCCESS, "{}", bill.stderr);

    let crew = run(&["kitchen-spatial", "run"], &shipped, "crew");
    assert_eq!(crew.exit_code, exit::SUCCESS, "{}", crew.stderr);
    println!("{}", crew.stdout);
    assert!(
        crew.stdout
            .contains("as planned: 4 people, 122 of 122 jobs done"),
        "{}",
        crew.stdout
    );
    assert!(crew.stdout.contains("one more prep: 5 people"));
    assert!(crew.stdout.contains("walkin-cooler-fc has room for 1"));
    let read = |name: &str| fs::read_to_string(dir.join("crew").join(name)).expect(name);
    let map = read("crew_map.svg");
    assert!(map.starts_with("<svg") && map.contains("walkin-cooler-fc"));
    let report = read("crew_report.json");
    assert!(report.contains("in_the_way_at") && report.contains("clear_mm"));

    // A place this kitchen does not have is refused, and the places it has are listed.
    let text = fs::read_to_string(&shipped).expect("the shipped kitchen");
    let wrong = dir.join("wrong.json");
    fs::write(
        &wrong,
        text.replacen(r#""at": "sink-3comp-fc""#, r#""at": "sink""#, 1),
    )
    .expect("write the wrong kitchen");
    let refused = run(&["kitchen-spatial", "run"], &wrong, "wrong");
    assert_eq!(refused.exit_code, exit::REFUSED, "{}", refused.stdout);
    assert!(
        refused.stderr.contains("\"sink\"") && refused.stderr.contains("sink-3comp-fc"),
        "{}",
        refused.stderr
    );
}
