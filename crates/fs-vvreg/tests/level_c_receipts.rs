//! Conformance tests for Level-C validation receipts and the known-red
//! comparison registry (bead `frankensim-rc-1109-root-3gc12.14.3`).

use fs_vvreg::level_c_receipts::{
    KNOWN_RED_LOCATOR, LEVEL_C_RECEIPTS_LOCATOR, known_red_comparisons, level_c_receipts,
    parse_known_red_comparisons, parse_level_c_receipts, query_l4_receipt,
};
use std::path::Path;

#[test]
fn seeded_level_c_receipts_query_returns_all_three_passing_ladders() {
    let store = level_c_receipts();
    assert_eq!(store.len(), 3, "expected 3 committed Level-C receipts");

    for (dataset_id, capability_id, metric) in [
        (
            "pires-fonseca-2024-flat-strip-fins",
            "cli.cooling-cht",
            "average-nusselt-number",
        ),
        (
            "atkins-1964-al6061t6-vacuum-contact",
            "thermal.conduction-solve",
            "thermal-interface-resistance",
        ),
        (
            "olson-hazell-1977-stiffened-panel",
            "plates.modal-eigenvalue",
            "panel-mode-frequency",
        ),
    ] {
        let receipt = query_l4_receipt(dataset_id)
            .unwrap_or_else(|| panic!("missing passing receipt for {dataset_id}"));
        assert_eq!(receipt.capability_id, capability_id);
        assert_eq!(receipt.metric, metric);
        assert_eq!(receipt.verdict, "pass");
        assert!(
            receipt.ladder.len() >= 3,
            "{dataset_id} must carry a 3-rung ladder"
        );
        assert!(
            receipt.acceptance_envelope.observed_max_rel
                <= receipt.acceptance_envelope.max_allowed_rel
        );
        assert_eq!(receipt.plan_or_run_hash.len(), 64);
        assert_eq!(receipt.machine_fingerprint.binary_sha256.len(), 64);
    }

    assert!(query_l4_receipt("no-such-dataset").is_none());
    assert!(query_l4_receipt("martin-moyce-1952-square-column").is_none());
    assert!(query_l4_receipt("nunes-2023-micro-pin-fin").is_none());
    assert!(query_l4_receipt("markal-kul-2026-fin-distribution").is_none());
}

#[test]
fn level_c_receipt_parser_refuses_tampering_and_missing_ladders() {
    let raw = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(LEVEL_C_RECEIPTS_LOCATOR),
    )
    .expect("read committed receipts");
    let first = raw.lines().next().expect("at least one row");

    // 1. Tampering observed_max_rel above max_allowed_rel while keeping verdict=pass refuses.
    let over = first.replace(
        "\"observed_max_rel\": ",
        "\"observed_max_rel\": 9.99, \"_orig\": ",
    );
    assert!(parse_level_c_receipts(&over).is_err());

    // 1b. Tampering BOTH finest rung max_rel_err and observed_max_rel above max_allowed_rel refuses.
    let over_both = first.replace("0.008985", "0.99");
    assert_ne!(over_both, first);
    assert!(parse_level_c_receipts(&over_both).is_err());

    // 2. Unknown dataset id refuses.
    let unknown = first.replace(
        "atkins-1964-al6061t6-vacuum-contact",
        "fabricated-dataset-2099",
    );
    assert!(parse_level_c_receipts(&unknown).is_err());

    // 3. Non-Level-C dataset id (Level-A analytic) refuses.
    let wrong_level = first.replace(
        "atkins-1964-al6061t6-vacuum-contact",
        "fs-benchmark-cht-query-v1",
    );
    assert!(parse_level_c_receipts(&wrong_level).is_err());

    // 4. Short binary_sha256 refuses.
    let bad_hash = first.replace("\"binary_sha256\": \"", "\"binary_sha256\": \"deadbeef");
    assert!(parse_level_c_receipts(&bad_hash).is_err());

    // 5. Pires-Fonseca point-specific negative controls (bead 3gc12.17.6):
    //    Re=2000 error 0.12 exceeds point limit 0.101964 while below global max 0.144601.
    let pf_row = raw
        .lines()
        .find(|l| l.contains("pires-fonseca-2024-flat-strip-fins"))
        .expect("committed pires-fonseca row");
    assert!(parse_level_c_receipts(pf_row).is_ok());
    // An old numerical receipt may have no ledger. A partial or empty
    // association must never silently fall back to numerical-only admission.
    for partial in [r#""ledger_runs": [], "#, r#""package_root": "unrelated", "#] {
        let mixed = pf_row.replacen('{', &format!("{{{partial}"), 1);
        assert!(parse_level_c_receipts(&mixed).is_err());
    }

    let pf_re2000_fail = pf_row
        .replace("6.282864", "6.608")
        .replace("0.064892", "0.12")
        .replace("\"observed_max_rel\": 0.098133", "\"observed_max_rel\": 0.12")
        .replace("\"max_rel_err\": 0.098133", "\"max_rel_err\": 0.12");
    assert!(
        parse_level_c_receipts(&pf_re2000_fail).is_err(),
        "Re=2000 error 0.12 > 0.101964 must fail"
    );

    // Duplicate Re point refuses.
    assert!(parse_level_c_receipts(&pf_row.replace("\"re\": 2000.0", "\"re\": 1600.0")).is_err());
    // Tampered plan_or_run_hash digest refuses.
    assert!(
        parse_level_c_receipts(&pf_row.replace(
            "2e5cef9819ca267c83c21270b0337acd99eb600f4b6530661b47f9c38e218b19",
            &"0".repeat(64)
        ))
        .is_err()
    );
    // Over-claimed scope refuses.
    assert!(
        parse_level_c_receipts(
            &pf_row.replace("Re in [820, 2000]", "Re in [820, 2000] turbulent pressure")
        )
        .is_err()
    );
    // Unknown binary provenance refuses.
    assert!(
        parse_level_c_receipts(&pf_row.replace(
            "\"cpu_count\":",
            "\"binary_provenance\": \"prebuilt-unverified\", \"cpu_count\":"
        ))
        .is_err()
    );
    // Drift > 0.005 refuses.
    assert!(
        parse_level_c_receipts(
            &pf_row
                .replace("\"mean_nu_computed\": 5.234651", "\"mean_nu_computed\": 5.10")
                .replace("\"grid_convergence_rel\": 0.000249", "\"grid_convergence_rel\": 0.025481")
        )
        .is_err()
    );
    // Energy balance residual > 1e-10 refuses.
    assert!(parse_level_c_receipts(&pf_row.replace("8.198479447008919e-13", "1.0e-8")).is_err());
}

#[test]
fn known_red_comparisons_resolve_to_existing_files_with_owners() {
    let reg = known_red_comparisons();
    assert!(
        reg.len() >= 9,
        "expected >= 9 tracked known-red / diagnostic entries"
    );
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for entry in reg.iter() {
        assert!(!entry.owner.is_empty(), "{} missing owner", entry.id);
        assert!(!entry.reason.is_empty(), "{} missing reason", entry.id);
        assert!(
            root.join(&entry.file).is_file(),
            "{}: cited file {} does not exist",
            entry.id,
            entry.file
        );
    }

    // Required Level-C known-red datasets must be explicitly registered.
    for id in [
        "level-c-markal-kul-2026-micro-pin-fin",
        "level-c-nunes-2023-two-phase-boiling",
        "level-c-martin-moyce-1952-fine-lattice",
        "gt-s1-carcagno-70-percent-damping-gate",
    ] {
        assert!(
            reg.get(id).is_some(),
            "missing required known-red entry {id}"
        );
    }

    // Tampered unknown status refuses.
    let src = std::fs::read_to_string(root.join(KNOWN_RED_LOCATOR)).unwrap();
    let bad = src.replace("known-red-model-gap", "silently-ignored");
    assert!(parse_known_red_comparisons(&bad).is_err());
}
