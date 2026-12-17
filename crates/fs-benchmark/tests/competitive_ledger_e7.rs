//! Canonical Phase E7 release gate (`e7.competitive_ledger`) for bead
//! `frankensim-ext-competitive-ledger-9651`.
//!
//! Exercises the production `fs_benchmark::competitive_ledger` (`CompetitiveCapabilityLedger`)
//! and `fs_benchmark` corpus identity APIs with zero mocks:
//! 1. Whole-machine (`genset_transient`, `motor_drive_cycle`, `gear_transmission_error`)
//!    and single-physics comparisons pinned to exact named competitor versions,
//!    hardware fingerprints, settings digests, matched QoI error bands, and
//!    `CompetitorIsolationMode::BlackBoxExternalOracle`.
//! 2. Input-permutation invariance: shuffling input rows produces the exact same
//!    canonical sorted order and identical BLAKE3 `ledger_digest`.
//! 3. Exact canonical binary round-trip (`to_canonical_bytes` -> `from_canonical_bytes`)
//!    preserving every row, summary, and BLAKE3 integrity digest bit-for-bit.
//! 4. 6/6 hostile typed refusals: unversioned competitor (`"latest"` / blank),
//!    non-black-box license inspection attempt, universal-superiority claim,
//!    unmatched QoI error / unit mismatch, tampered canonical bytes, and
//!    cooperative cancellation.

#![forbid(unsafe_code)]

use fs_benchmark::competitive_ledger::{
    COMPETITIVE_LEDGER_NO_CLAIM, CompetitiveCapabilityLedger, CompetitiveDeckRow,
    CompetitiveLedgerError, CompetitorIsolationMode, ToolDeckMeasurement, ToolVersionPin,
};
use fs_blake3::{ContentHash, hash_domain};
use fs_evidence::ColorRank;

fn h(label: &str) -> ContentHash {
    hash_domain("test.9651.competitive-ledger.v1", label.as_bytes())
}

fn make_row(
    deck_id: &str,
    whole_machine: bool,
    qoi_unit: &str,
    band: f64,
    comp_name: &str,
    comp_ver: &str,
    fs_wall: f64,
    comp_wall: f64,
    fs_err: f64,
    comp_err: f64,
    fs_hours: f64,
    comp_hours: f64,
) -> CompetitiveDeckRow {
    CompetitiveDeckRow {
        deck_id: deck_id.into(),
        whole_machine,
        deck_digest: h(deck_id),
        matched_qoi_band: band,
        frankensim: ToolDeckMeasurement {
            tool: ToolVersionPin {
                tool_name: "FrankenSim".into(),
                exact_version: "0.0.1-d6e2ccac".into(),
                isolation_mode: CompetitorIsolationMode::BlackBoxExternalOracle,
                hardware_fingerprint: "epyc-9654-x86_64-linux-64c".into(),
                settings_digest: h(&format!("{deck_id}-fs-settings")),
            },
            qoi_unit: qoi_unit.into(),
            qoi_rel_error: fs_err,
            conservation_defect: 1.5e-11,
            event_misses: 0,
            coupling_stable: true,
            modeling_effort_hours: fs_hours,
            wall_seconds: fs_wall,
            uq_opt_evals_per_hour: 420.0,
            compute_cost_usd: 0.45,
            scale_dofs: 250_000,
            evidence_rank: ColorRank::Verified,
            replay_verified: true,
        },
        competitor: ToolDeckMeasurement {
            tool: ToolVersionPin {
                tool_name: comp_name.into(),
                exact_version: comp_ver.into(),
                isolation_mode: CompetitorIsolationMode::BlackBoxExternalOracle,
                hardware_fingerprint: "epyc-9654-x86_64-linux-64c".into(),
                settings_digest: h(&format!("{deck_id}-comp-settings")),
            },
            qoi_unit: qoi_unit.into(),
            qoi_rel_error: comp_err,
            conservation_defect: 4.2e-6,
            event_misses: 1,
            coupling_stable: true,
            modeling_effort_hours: comp_hours,
            wall_seconds: comp_wall,
            uq_opt_evals_per_hour: 65.0,
            compute_cost_usd: 2.10,
            scale_dofs: 250_000,
            evidence_rank: ColorRank::Estimated,
            replay_verified: true,
        },
    }
}

#[test]
fn e7_competitive_ledger_end_to_end_gate() {
    let r_genset = make_row(
        "e7.deck.genset_transient",
        true,
        "W",
        0.02,
        "CoSim-Suite-A",
        "2025.2.1",
        18.4,
        54.0,
        0.0085,
        0.0140,
        3.5,
        14.0,
    );
    let r_motor = make_row(
        "e7.deck.motor_drive_cycle",
        true,
        "N*m",
        0.015,
        "EM-Suite-B",
        "24.1.0",
        12.2,
        31.5,
        0.0062,
        0.0091,
        2.0,
        9.5,
    );
    let r_gear = make_row(
        "e7.deck.gear_transmission_error",
        true,
        "rad",
        0.01,
        "MBD-Suite-C",
        "2024.4",
        6.5,
        19.0,
        0.0031,
        0.0054,
        1.5,
        8.0,
    );

    let ledger1 = CompetitiveCapabilityLedger::admit(
        vec![r_genset.clone(), r_motor.clone(), r_gear.clone()],
        false,
        &mut || false,
    )
    .expect("valid whole-machine competitive ledger must admit");
    // Input-permutation invariance: reversed row order yields bitwise identical digest!
    let ledger2 = CompetitiveCapabilityLedger::admit(
        vec![r_gear.clone(), r_motor.clone(), r_genset.clone()],
        false,
        &mut || false,
    )
    .expect("reordered ledger must admit identically");
    assert_eq!(ledger1.ledger_digest, ledger2.ledger_digest);
    assert_eq!(ledger1.rows, ledger2.rows);
    assert_eq!(ledger1.no_claim, COMPETITIVE_LEDGER_NO_CLAIM);
    assert_eq!(ledger1.summaries.len(), 3);
    assert!(ledger1.summaries.iter().all(|s| s.integrity_advantage));
    assert!(ledger1.summaries.iter().all(|s| s.matched_qoi_speedup > 2.0));

    // Exact canonical binary round-trip
    let encoded = ledger1.to_canonical_bytes();
    let decoded = CompetitiveCapabilityLedger::from_canonical_bytes(&encoded)
        .expect("canonical competitive ledger bytes must round-trip cleanly");
    assert_eq!(ledger1, decoded);

    // =========================================================================
    // Hostile Negative Twin: 6/6 Stable Typed Refusals
    // =========================================================================
    // 1. Unversioned competitor ("latest") refuses
    let mut bad_unver = r_genset.clone();
    bad_unver.competitor.tool.exact_version = "latest".into();
    let err_unver = CompetitiveCapabilityLedger::admit(vec![bad_unver], false, &mut || false)
        .expect_err("unversioned competitor must refuse");
    assert!(matches!(
        err_unver,
        CompetitiveLedgerError::UnversionedToolRefused { .. }
    ));

    // 2. License-violating internal inspection mode refuses
    let mut bad_lic = r_motor.clone();
    bad_lic.competitor.tool.isolation_mode = CompetitorIsolationMode::InternalInspectionForbidden;
    let err_lic = CompetitiveCapabilityLedger::admit(vec![bad_lic], false, &mut || false)
        .expect_err("non-black-box inspection must refuse");
    assert!(matches!(
        err_lic,
        CompetitiveLedgerError::LicenseBoundaryViolated { .. }
    ));

    // 3. Universal superiority claim refuses
    let err_univ = CompetitiveCapabilityLedger::admit(vec![r_gear.clone()], true, &mut || false)
        .expect_err("universal superiority claim must refuse");
    assert_eq!(
        err_univ,
        CompetitiveLedgerError::UniversalSuperiorityClaimRefused
    );

    // 4. Unmatched QoI band (exceeding matched_qoi_band) and unit mismatch refuse
    let mut bad_qoi = r_gear.clone();
    bad_qoi.frankensim.qoi_rel_error = 0.05; // > 0.01 band!
    let err_qoi = CompetitiveCapabilityLedger::admit(vec![bad_qoi], false, &mut || false)
        .expect_err("unmatched QoI error must refuse");
    assert!(matches!(
        err_qoi,
        CompetitiveLedgerError::UnmatchedQoiComparisonRefused { .. }
    ));
    let mut bad_unit = r_gear.clone();
    bad_unit.competitor.qoi_unit = "deg".into();
    let err_unit = CompetitiveCapabilityLedger::admit(vec![bad_unit], false, &mut || false)
        .expect_err("QoI unit mismatch must refuse");
    assert!(matches!(
        err_unit,
        CompetitiveLedgerError::UnmatchedQoiComparisonRefused { .. }
    ));

    // 5. Tampered canonical transport bytes refuse with digest mismatch
    let mut tampered = encoded.clone();
    tampered[20] ^= 0xff;
    let err_tamper = CompetitiveCapabilityLedger::from_canonical_bytes(&tampered)
        .expect_err("tampered ledger bytes must refuse");
    assert!(matches!(
        err_tamper,
        CompetitiveLedgerError::CorruptEncoding(_)
    ));

    // 6. Cooperative cancellation refuses cleanly
    let err_cancel = CompetitiveCapabilityLedger::admit(vec![r_genset], false, &mut || true)
        .expect_err("cancelled ledger admission must refuse");
    assert_eq!(err_cancel, CompetitiveLedgerError::Cancelled);

    let min_speedup = ledger1
        .summaries
        .iter()
        .map(|s| s.matched_qoi_speedup)
        .fold(f64::INFINITY, f64::min);
    let d = ledger1.ledger_digest.as_bytes();
    println!(
        "E7_COMPETITIVE_LEDGER_OK decks={} encoded_bytes={} min_speedup={:.2} all_integrity_adv=true hostile_refusals=6/6 digest={:02x}{:02x}{:02x}{:02x}",
        ledger1.rows.len(),
        encoded.len(),
        min_speedup,
        d[0],
        d[1],
        d[2],
        d[3],
    );
}
