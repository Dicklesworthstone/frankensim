//! E2E CLI test for `frankensim surrogate compile <req.json> <ledger.db> --json`
//! (`KM7.1` / `KOD4`):
//! - Compiles the Wave-1 Walk-In Stage-1 BTU Wall pack (`fldt.physics.surrogate_pack.v1`
//!   canonical JSON + `FSSURPK\0` binary + format-9 `EvidencePackage`),
//! - Re-verifies the emitted format-9 `EvidencePackage` via solver-free `fs_checker::check_json`,
//! - Roundtrips both JSON & binary packs with bit-identical BLAKE3 digest,
//! - Benchmarks 1,000 pure-integer queries (`< 50 ms`),
//! - Verifies 25-pan Stage-1 BTU Wall excursion detection vs FLDT linear stub +
//!   conditional estimates for an isolated portion,
//! - Verifies planted-negative Law V-L16 OEM brand refusal and RULE 1.1
//!   trajectory-budget refusal.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use fs_checker::Verdict;
use fs_cli::exit;
use fs_scenario::kitchen::{JsonValue, parse_canonical_json};
use fs_surrogate::quantized::{
    FldtSurrogatePackV1, SURROGATE_PACK_BINARY_MAGIC, SURROGATE_PACK_COLOR,
    SURROGATE_PACK_HACCP_DISCLAIMER, generate_calibration_iid,
};
use fs_surrogate::walkin_spread::{
    FDA_BOX_AIR_MAX_DECIDEGF, assess_walkin_wave, optimize_walkin_cooling_spread,
};

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "frankensim_km71_{label}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn surrogate_compile_walkin_e2e_checker_roundtrip_speed_and_spread() {
    let dir = unique_temp_dir("walkin_e2e");
    let req_path = dir.join("walkin_req.json");
    let ledger_path = dir.join("kitchen.ledger.db");
    let req_json = r#"{
  "archetype_id": "ARCH-WALKIN-COOLER-STAGE1-V1",
  "scenario": "walkin_stage1_btu_wall",
  "n_calibration": 150,
  "alpha_ppm": 50000,
  "seed": 42,
  "calibration_window_utc": "2026-11-23T00:00:00Z",
  "calibration_expiry_utc": "2026-12-23T00:00:00Z",
  "as_of_utc": "2026-11-24T06:30:00Z",
  "deconstructable_for_transit": false,
  "naive_4in_pans": 25,
  "raw_entry_decidegf": 1400,
  "door_open_min_per_hr": 8,
  "evap_capacity_btu_hr": 12000
}"#;
    fs::write(&req_path, req_json).expect("write request");

    let output = fs_cli::run([
        "--json".to_string(),
        "surrogate".to_string(),
        "compile".to_string(),
        req_path.to_string_lossy().into_owned(),
        ledger_path.to_string_lossy().into_owned(),
    ]);
    assert_eq!(
        output.exit_code,
        exit::SUCCESS,
        "surrogate compile failed: stderr={}",
        output.stderr
    );
    assert!(output.stdout.contains("\"status\":\"ok\""));
    assert!(output.stdout.contains("\"checker\":\"pass\""));
    assert!(output.stdout.contains(SURROGATE_PACK_COLOR));
    assert!(output.stdout.contains(SURROGATE_PACK_HACCP_DISCLAIMER));
    assert!(output.stdout.contains("\"walkin_requested\":{"));
    assert!(
        output.stdout.contains("\"walkin_candidate\":{"),
        "{}",
        output.stdout
    );
    assert!(!output.stdout.contains("t1_waves"));

    let json_path = dir.join("arch-walkin-cooler-stage1-v1.surrogate_pack.v1.json");
    let bin_path = dir.join("arch-walkin-cooler-stage1-v1.fssurpk");
    let pkg_path = dir.join("arch-walkin-cooler-stage1-v1.evidence.fspkg");

    // 1. Solver-free fs-checker independently verifies the format-9 EvidencePackage!
    let pkg_text = fs::read_to_string(&pkg_path).expect("read .evidence.fspkg");
    let check_report = fs_checker::check_json(&pkg_text, None, None);
    assert_eq!(
        check_report.verdict(),
        Verdict::Pass,
        "fs-checker refused package: {:?}",
        check_report.findings()
    );
    assert!(check_report.passed());

    // 2. Canonical JSON & FSSURPK\0 binary roundtrip with bit-identical BLAKE3 digest
    //    and exact source_package_merkle_root linkage!
    let pack_json_text = fs::read_to_string(&json_path).expect("read json pack");
    let pack_bin_bytes = fs::read(&bin_path).expect("read binary pack");
    assert_eq!(&pack_bin_bytes[..8], &SURROGATE_PACK_BINARY_MAGIC);

    let from_json = FldtSurrogatePackV1::from_canonical_json(&pack_json_text).unwrap();
    let from_bin = FldtSurrogatePackV1::from_binary(&pack_bin_bytes).unwrap();
    assert_eq!(from_json, from_bin);
    assert_eq!(from_json.digest, from_bin.digest);
    assert_eq!(
        from_json.header.source_package_merkle_root,
        check_report.merkle_root().0
    );

    // 3. Benchmark 1,000 pure-integer queries (< 50 ms budget).
    let queries = generate_calibration_iid(&from_bin.domain, 1_000, 0xCAFE, 7).unwrap();
    let start = Instant::now();
    let mut acc: i128 = 0;
    for q in &queries {
        let y = from_bin
            .evaluator
            .evaluate_i64(&from_bin.domain, q)
            .unwrap();
        acc = acc.wrapping_add(i128::from(y[0]));
    }
    let elapsed_ms = start.elapsed().as_millis();
    assert!(acc > 0);
    assert!(
        elapsed_ms < 50,
        "1,000 pure-integer walk-in queries took {elapsed_ms} ms (>= 50 ms)"
    );

    // 4. Replay the full load and one smaller portion on the decoded pack.
    let report = optimize_walkin_cooling_spread(
        &from_bin,
        25,
        1_400,
        8,
        12_000,
        Some("2026-11-24T06:30:00Z"),
    )
    .unwrap();
    assert!(report.naive_fldt_stub.reported_safe);
    assert!(!report.naive_surrogate.within_screen());
    assert!(report.naive_surrogate.peak_air_decidegf > FDA_BOX_AIR_MAX_DECIDEGF);
    let wave = report.candidate.expect("a conditional portion").wave;
    assert!(wave.within_screen());
    assert_eq!(&wave.query[2..], &[1_400, 8, 12_000]);
}

#[test]
fn walkin_replay_uses_the_reported_inputs_and_marks_missing_times() {
    fn field<'a>(value: &'a JsonValue, name: &str) -> &'a JsonValue {
        let JsonValue::Object(map) = value else {
            panic!("expected {name} in {value:?}")
        };
        &map[name]
    }
    let dir = unique_temp_dir("walkin_replay");
    let req = dir.join("walkin.json");
    let ledger = dir.join("kitchen.ledger.db");
    fs::write(&req, r#"{
        "archetype_id":"ARCH-WALKIN-COOLER-STAGE1-V1","scenario":"walkin_stage1_btu_wall",
        "n_calibration":150,"alpha_ppm":50000,"seed":42,
        "calibration_window_utc":"2026-11-23T00:00:00Z","calibration_expiry_utc":"2026-12-23T00:00:00Z",
        "as_of_utc":"2026-11-24T06:30:00Z","deconstructable_for_transit":false,
        "naive_4in_pans":9,"raw_entry_decidegf":1400,"door_open_min_per_hr":15,"evap_capacity_btu_hr":9000,
        "pre_entry_elapsed_min":17
    }"#).unwrap();
    let result = fs_cli::run(
        [
            "--json",
            "surrogate",
            "compile",
            req.to_str().unwrap(),
            ledger.to_str().unwrap(),
        ]
        .map(str::to_owned),
    );
    assert_eq!(result.exit_code, exit::SUCCESS, "{}", result.stderr);
    let json = parse_canonical_json(&result.stdout).unwrap();
    let JsonValue::String(path) = field(&json, "binary_path") else {
        panic!("{}", result.stdout)
    };
    let pack = FldtSurrogatePackV1::from_binary(&fs::read(path).unwrap()).unwrap();
    let candidate = field(&json, "walkin_candidate");
    assert_eq!(
        field(candidate, "feasibility"),
        &JsonValue::String("unverified".into())
    );
    let JsonValue::String(as_of) = field(field(&json, "calibration"), "as_of_utc") else {
        panic!("{}", result.stdout)
    };
    assert_eq!(as_of, "2026-11-24T06:30:00Z");
    // Rebuild each invocation from its own report, including the calibration date.
    let replay = |scenario: &JsonValue, status: &str| {
        let mut args = ["--json", "surrogate", "query", path, "--as-of", as_of]
            .map(str::to_owned)
            .to_vec();
        let mut axes = [0; 5];
        for (i, input) in pack.header.inputs.iter().enumerate() {
            let JsonValue::Number(n) = field(field(scenario, "query"), &input.name) else {
                panic!("{scenario:?}")
            };
            axes[i] = *n as i64;
            args.push(format!("{}={n}", input.name));
        }
        let JsonValue::Number(elapsed) = field(scenario, "pre_entry_elapsed_min") else {
            panic!("{scenario:?}")
        };
        assert_eq!(*elapsed, 17.);
        args.push(format!("pre_entry_elapsed_min={elapsed}"));
        assert_eq!(&axes[2..], &[1400, 15, 9000], "{}", result.stdout);
        let wave = assess_walkin_wave(&pack, axes, Some(as_of)).unwrap();
        assert_eq!(
            field(scenario, "peak_air_upper_decidegf"),
            &JsonValue::Number(wave.peak_upper_decidegf() as f64),
            "{wave:?}"
        );
        let query = fs_cli::run(args.clone());
        assert_eq!(query.exit_code, exit::SUCCESS, "{args:?} {}", query.stderr);
        let answer = parse_canonical_json(&query.stdout).unwrap();
        for key in ["pack_digest", "walkin_scope", "calibration"] {
            assert_eq!(field(&answer, key), field(&json, key), "{args:?}");
        }
        assert_eq!(
            field(&answer, "walkin_wave"),
            scenario,
            "inputs {:?}, domain {:?}..{:?}, compile {}, query {}",
            pack.header.inputs,
            pack.domain.min(),
            pack.domain.max(),
            result.stdout,
            query.stdout
        );
        assert_eq!(field(&answer, "status"), &JsonValue::String(status.into()));
        (args, axes, answer)
    };
    let (mut proposed_args, proposed, observed) = replay(field(candidate, "wave"), "ok");
    let JsonValue::String(json_path) = field(&json, "json_path") else {
        panic!("{}", result.stdout)
    };
    proposed_args[3].clone_from(json_path);
    let reopened = fs_cli::run(proposed_args.clone());
    assert_eq!(reopened.exit_code, exit::SUCCESS, "{}", reopened.stderr);
    let reopened = parse_canonical_json(&reopened.stdout).unwrap();
    for key in ["pack_digest", "answers", "walkin_wave"] {
        assert_eq!(field(&reopened, key), field(&observed, key));
    }
    let (mut args, requested, partial) = replay(field(&json, "walkin_requested"), "partial");
    assert_eq!(requested, [9, 40, 1400, 15, 9000]);
    assert_ne!(requested, proposed);
    // A missed crossing must stay absent in both the typed and generic answers.
    let stage = field(field(&partial, "walkin_wave"), "stage2");
    assert_eq!(
        field(stage, "status"),
        &JsonValue::String("unfinished-at-8h".into())
    );
    assert_eq!(field(stage, "minutes"), &JsonValue::Null);
    assert_eq!(field(stage, "half_width_min"), &JsonValue::Null);
    let JsonValue::Array(answers) = field(&partial, "answers") else {
        panic!("{partial:?}")
    };
    assert_eq!(field(&answers[2], "value"), &JsonValue::Null);
    assert_eq!(field(&answers[2], "half_width"), &JsonValue::Null);
    let text = fs_cli::run(args.iter().skip(1).cloned());
    assert_eq!(text.exit_code, exit::SUCCESS, "{}", text.stderr);
    assert!(text.stdout.contains("Time before entry 17 min reported"));
    assert!(text.stdout.contains("unfinished-at-8h"));
    let mut duplicate = args.clone();
    duplicate.push("pre_entry_elapsed_min=0".into());
    assert_eq!(fs_cli::run(duplicate).exit_code, exit::USAGE);
    args[5] = "2026-12-24T00:00:00Z".into();
    let expired = fs_cli::run(args);
    assert_eq!(expired.exit_code, exit::REFUSED);
    assert!(!expired.stdout.contains("walkin_wave"));

    // A valid but imprecise grid must not fall back to an unrestricted
    // generic query, even for an observed load with no pre-entry record.
    let mut band = pack.band;
    band.half_widths[0] = 51;
    let broad = FldtSurrogatePackV1::seal(pack.header, pack.domain, pack.evaluator, band).unwrap();
    let broad_path = dir.join("broad.fssurpk");
    fs::write(&broad_path, broad.to_binary().unwrap()).unwrap();
    proposed_args[3] = broad_path.to_string_lossy().into_owned();
    proposed_args.pop();
    let refused = fs_cli::run(proposed_args);
    assert_eq!(refused.exit_code, exit::REFUSED, "{}", refused.stdout);
    assert!(refused.stderr.contains("exceeds decision tolerance"));
}

/// A misspelt name used to leave the built-in value standing: with `evap_capacity_btu_hrx` the pack was
/// compiled for 12,000 BTU/h instead of the stated 6,000, and recommended a portion that does not cool.
#[test]
fn surrogate_compile_names_a_field_it_does_not_read() {
    let dir = unique_temp_dir("unread_names");
    let right = r#"{
        "archetype_id":"ARCH-WALKIN-COOLER-STAGE1-V1","scenario":"walkin_stage1_btu_wall",
        "n_calibration":150,"alpha_ppm":50000,"seed":42,
        "calibration_window_utc":"2026-11-23T00:00:00Z","calibration_expiry_utc":"2026-12-23T00:00:00Z",
        "as_of_utc":"2026-11-24T06:30:00Z","deconstructable_for_transit":false,"output_dir":"out",
        "measured":{"walkin_ua_w_per_k":{"value":36.2,"std":1.1}},
        "naive_4in_pans":9,"raw_entry_decidegf":1500,"door_open_min_per_hr":20,
        "evap_capacity_btu_hr":6000,"pre_entry_elapsed_min":17
    }"#;
    let refused = |old: &str, new: &str, said: &str| {
        let text = right.replacen(old, new, 1);
        assert_ne!(text, right, "{old} is not in the request");
        let path = dir.join("request.json");
        fs::write(&path, text).expect("write request");
        let out = fs_cli::run([
            "--json".to_string(),
            "surrogate".to_string(),
            "compile".to_string(),
            path.to_string_lossy().into_owned(),
            dir.join("kitchen.ledger.db").to_string_lossy().into_owned(),
        ]);
        assert_eq!(out.exit_code, exit::REFUSED, "{new}: {}", out.stdout);
        assert!(out.stderr.contains(said), "{new}: {}", out.stderr);
    };
    for name in [
        "archetype_id",
        "scenario",
        "n_calibration",
        "alpha_ppm",
        "seed",
        "calibration_window_utc",
        "calibration_expiry_utc",
        "as_of_utc",
        "deconstructable_for_transit",
        "output_dir",
        "measured",
        "naive_4in_pans",
        "raw_entry_decidegf",
        "door_open_min_per_hr",
        "evap_capacity_btu_hr",
        "pre_entry_elapsed_min",
    ] {
        refused(
            &format!("\"{name}\""),
            &format!("\"{name}x\""),
            &format!("`{name}x` is not read in the request"),
        );
    }
    refused(
        "\"std\"",
        "\"stdev\"",
        "`stdev` is not read in `measured.walkin_ua_w_per_k`",
    );
    // Another scenario's field, and words that are no words.
    refused(
        "\"seed\":42",
        "\"seed\":42,\"n_train\":10",
        "`n_train` is not read in the request",
    );
    refused(
        "\"walkin_stage1_btu_wall\"",
        "1",
        "field `scenario` must be a string",
    );
    refused("\"out\"", "7", "field `output_dir` must be a string");
}

#[test]
fn surrogate_compile_refuses_rule_1_1_trajectory_cap() {
    let dir = unique_temp_dir("negatives");
    let ledger_path = dir.join("neg.ledger.db");

    // 1. (Law V-L16 brand refusal removed: the owner lifted V-L16 on 2026-11-28.)

    // 2. RULE 1.1 trajectory cap refusal (1,152 grid + 1,000 cal = 2,152 > 2,000).
    let huge_req = dir.join("huge_budget.json");
    fs::write(
        &huge_req,
        r#"{"archetype_id":"ARCH-WALKIN-COOLER-STAGE1-V1","scenario":"walkin_stage1_btu_wall","n_calibration":1000,"calibration_window_utc":"2026-11-23T00:00:00Z","calibration_expiry_utc":"2026-12-23T00:00:00Z","as_of_utc":"2026-11-24T00:00:00Z"}"#,
    )
    .expect("write huge req");
    let out_huge = fs_cli::run([
        "--json".to_string(),
        "surrogate".to_string(),
        "compile".to_string(),
        huge_req.to_string_lossy().into_owned(),
        ledger_path.to_string_lossy().into_owned(),
    ]);
    assert_eq!(out_huge.exit_code, exit::BUDGET);
    assert!(out_huge.stderr.contains("cli-surrogate-rule-1-1-budget"));

    // 3. A pack states when it stops answering; no date is made up for the operator.
    let undated = dir.join("undated.json");
    fs::write(
        &undated,
        r#"{"archetype_id":"ARCH-WALKIN-COOLER-STAGE1-V1","scenario":"walkin_stage1_btu_wall","calibration_window_utc":"2026-11-23T00:00:00Z"}"#,
    )
    .expect("write undated req");
    let out_undated = fs_cli::run([
        "--json".to_string(),
        "surrogate".to_string(),
        "compile".to_string(),
        undated.to_string_lossy().into_owned(),
        ledger_path.to_string_lossy().into_owned(),
    ]);
    assert_eq!(out_undated.exit_code, exit::REFUSED);
    assert!(out_undated.stderr.contains("cli-surrogate-timestamp"));
    assert!(out_undated.stderr.contains("calibration_expiry_utc"));
}
