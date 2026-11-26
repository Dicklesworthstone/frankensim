//! E2E CLI test for `frankensim surrogate compile <req.json> <ledger.db> --json`
//! (`KM7.1` / `KOD4`):
//! - Compiles the Wave-1 Walk-In Stage-1 BTU Wall pack (`fldt.physics.surrogate_pack.v1`
//!   canonical JSON + `FSSURPK\0` binary + format-9 `EvidencePackage`),
//! - Re-verifies the emitted format-9 `EvidencePackage` via solver-free `fs_checker::check_json`,
//! - Roundtrips both JSON & binary packs with bit-identical BLAKE3 digest,
//! - Benchmarks 1,000 pure-integer queries (`< 50 ms`),
//! - Verifies 25-pan Stage-1 BTU Wall excursion detection vs FLDT linear stub +
//!   T-1/T-0 spread mitigation (`< 41 F` + FDA 2-stage compliant),
//! - Verifies planted-negative Law V-L16 OEM brand refusal and RULE 1.1
//!   trajectory-budget refusal.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use fs_checker::Verdict;
use fs_cli::exit;
use fs_surrogate::quantized::{
    FldtSurrogatePackV1, SURROGATE_PACK_BINARY_MAGIC, SURROGATE_PACK_COLOR,
    SURROGATE_PACK_HACCP_DISCLAIMER, generate_calibration_iid,
};
use fs_surrogate::walkin_spread::{
    FDA_BOX_AIR_MAX_DECIDEGF, FDA_STAGE1_MAX_MIN, FDA_STAGE2_MAX_MIN,
    optimize_walkin_cooling_spread,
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
    assert!(output.stdout.contains("\"walkin_naive_stub_safe\":true"));
    assert!(output.stdout.contains("\"walkin_spread_found\":true"));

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

    // 4. Verify 25-pan BTU Wall catch & T-1/T-0 spread fix directly on the decoded binary pack!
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
    assert!(!report.naive_surrogate.conformal_fda_compliant);
    assert!(report.naive_surrogate.outputs[0] > FDA_BOX_AIR_MAX_DECIDEGF);
    let sched = report.optimized.expect("optimized T-1/T-0 schedule");
    assert!(sched.worst_wave.upper_bounds[0] <= FDA_BOX_AIR_MAX_DECIDEGF);
    assert!(sched.worst_wave.upper_bounds[1] <= FDA_STAGE1_MAX_MIN);
    assert!(sched.worst_wave.upper_bounds[2] <= FDA_STAGE2_MAX_MIN);
}

#[test]
fn surrogate_compile_refuses_oem_brand_leak_and_rule_1_1_trajectory_cap() {
    let dir = unique_temp_dir("negatives");
    let ledger_path = dir.join("neg.ledger.db");

    // 1. Law V-L16 OEM brand refusal.
    let oem_req = dir.join("oem_leak.json");
    fs::write(
        &oem_req,
        r#"{"archetype_id":"ARCH-KOLPAK-WALKIN-1","scenario":"walkin_stage1_btu_wall","n_calibration":30}"#,
    )
    .expect("write oem req");
    let out_oem = fs_cli::run([
        "--json".to_string(),
        "surrogate".to_string(),
        "compile".to_string(),
        oem_req.to_string_lossy().into_owned(),
        ledger_path.to_string_lossy().into_owned(),
    ]);
    assert_eq!(out_oem.exit_code, exit::REFUSED);
    assert!(out_oem.stderr.contains("cli-surrogate-law-v-l16-oem-leak"));

    // 2. RULE 1.1 trajectory cap refusal (1,152 grid + 1,000 cal = 2,152 > 2,000).
    let huge_req = dir.join("huge_budget.json");
    fs::write(
        &huge_req,
        r#"{"archetype_id":"ARCH-WALKIN-COOLER-STAGE1-V1","scenario":"walkin_stage1_btu_wall","n_calibration":1000}"#,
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
}
