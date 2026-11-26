//! CLI integration tests for `frankensim kitchen-opt <cook-yield|walkin-v2|qsr-whatif>` (`KM7.3`).
//!
//! Runs after applying `/tmp/km7_3_fs_cli_wiring.patch` in central verification.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_test_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!("fs_cli_kitchen_opt_{tag}_{nanos}"));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn cli_kitchen_opt_cook_yield_walkin_v2_and_qsr_whatif_end_to_end() {
    let dir = temp_test_dir("e2e");

    // 1. Cook-yield COGS optimizer (chicken)
    let cook_req = dir.join("cook_req.json");
    let cook_out = dir.join("cook_out");
    fs::write(
        &cook_req,
        r#"{"protein":"chicken","archetype_id":"ARCH-COMBI-POULTRY-ROAST-V1"}"#,
    )
    .expect("write cook request");
    let res = fs_cli::run([
        "--json".to_string(),
        "kitchen-opt".to_string(),
        "cook-yield".to_string(),
        cook_req.to_string_lossy().into_owned(),
        cook_out.to_string_lossy().into_owned(),
    ]);
    assert_eq!(res.exit_code, 0, "stderr={}", res.stderr);
    assert!(res.stdout.contains("\"is_commitment\":false"));
    assert!(
        res.stdout
            .contains("PreOperationalDesignScreen/NoRegulatoryCertification")
    );

    // 2. Walk-In v2 + 95 F ice-bath optimizer
    let walkin_req = dir.join("walkin_req.json");
    let walkin_out = dir.join("walkin_out");
    fs::write(
        &walkin_req,
        r#"{"archetype_id":"ARCH-WALKIN-V2-ICEBATH-V1","kitchen_ambient_decidegf":950}"#,
    )
    .expect("write walkin request");
    let res_w = fs_cli::run([
        "--json".to_string(),
        "kitchen-opt".to_string(),
        "walkin-v2".to_string(),
        walkin_req.to_string_lossy().into_owned(),
        walkin_out.to_string_lossy().into_owned(),
    ]);
    assert_eq!(res_w.exit_code, 0, "stderr={}", res_w.stderr);
    assert!(res_w.stdout.contains("\"feasible\":true"));
    assert!(res_w.stdout.contains("\"opt_defrost_collisions\":0"));

    // 3. QSR Peak-Rush & UHC fldt-what-if quantized pack compilation + fs-checker pass
    let qsr_req = dir.join("qsr_req.json");
    let qsr_out = dir.join("qsr_out");
    fs::write(
        &qsr_req,
        r#"{"archetype_id":"ARCH-QSR-LINE-WHATIF-V1","n_calibration":120,"alpha_ppm":100000,"seed":73001}"#,
    )
    .expect("write qsr request");
    let res_q = fs_cli::run([
        "--json".to_string(),
        "kitchen-opt".to_string(),
        "qsr-whatif".to_string(),
        qsr_req.to_string_lossy().into_owned(),
        qsr_out.to_string_lossy().into_owned(),
    ]);
    assert_eq!(res_q.exit_code, 0, "stderr={}", res_q.stderr);
    assert!(res_q.stdout.contains("\"checker\":\"pass\""));
    assert!(res_q.stdout.contains("\"is_commitment\":false"));
    assert!(qsr_out.join("arch-qsr-line-whatif-v1.fssurpk").is_file());

    // 4. Planted negative: OEM brand in archetype_id refused cleanly under Law V-L16
    let bad_req = dir.join("bad_oem_req.json");
    fs::write(&bad_req, r#"{"archetype_id":"ARCH-RATIONAL-ICOMBI-10"}"#).expect("write bad req");
    let res_bad = fs_cli::run([
        "--json".to_string(),
        "kitchen-opt".to_string(),
        "qsr-whatif".to_string(),
        bad_req.to_string_lossy().into_owned(),
        qsr_out.to_string_lossy().into_owned(),
    ]);
    assert_ne!(res_bad.exit_code, 0);
    assert!(
        res_bad
            .stderr
            .contains("cli-kitchen-opt-law-v-l16-oem-leak")
    );
}
