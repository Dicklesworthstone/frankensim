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
