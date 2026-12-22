//! Schema, canonical transport, permutation-invariance, and hostile-refusal
//! contract tests for `fs_benchmark::competitive_ledger`
//! (`CompetitiveCapabilityLedger`, cleaned under `frankensim-rc-1109-root-3gc12.29.22`).
//!
//! No invented commercial rivals (`CoSim-Suite-A`, `EM-Suite-B`, `MBD-Suite-C`)
//! or fabricated timings appear here (`rivals_measured = NO-DATA`). Real
//! black-box comparisons against external solvers (CalculiX, OpenFOAM, etc.)
//! are tracked separately in `frankensim-rc-1109-root-3gc12.29.9` and
//! `frankensim-ext-competitive-ledger-9651`.

#![forbid(unsafe_code)]

use fs_benchmark::competitive_ledger::{
    COMPETITIVE_LEDGER_NO_CLAIM, CompetitiveCapabilityLedger, CompetitiveDeckRow,
    CompetitiveLedgerError, CompetitorIsolationMode, ToolDeckMeasurement, ToolVersionPin,
};
use fs_blake3::{ContentHash, hash_domain};
use fs_evidence::ColorRank;

fn h(label: &str) -> ContentHash {
    hash_domain("test.9651.competitive-ledger-schema.v1", label.as_bytes())
}

fn schema_fixture_row(deck_id: &str, qoi_unit: &str) -> CompetitiveDeckRow {
    CompetitiveDeckRow {
        deck_id: deck_id.into(),
        whole_machine: false,
        deck_digest: h(deck_id),
        matched_qoi_band: 0.05,
        frankensim: ToolDeckMeasurement {
            tool: ToolVersionPin {
                tool_name: "schema-fixture-tool-a".into(),
                exact_version: "0.0.0-fixture".into(),
                isolation_mode: CompetitorIsolationMode::BlackBoxExternalOracle,
                hardware_fingerprint: "schema-fixture-host".into(),
                settings_digest: h(&format!("{deck_id}-a-settings")),
            },
            qoi_unit: qoi_unit.into(),
            qoi_rel_error: 0.01,
            conservation_defect: 1.0e-6,
            event_misses: 0,
            coupling_stable: true,
            modeling_effort_hours: 1.0,
            wall_seconds: 1.0,
            uq_opt_evals_per_hour: 10.0,
            compute_cost_usd: 0.10,
            scale_dofs: 1_000,
            evidence_rank: ColorRank::Estimated,
            replay_verified: true,
        },
        competitor: ToolDeckMeasurement {
            tool: ToolVersionPin {
                tool_name: "schema-fixture-tool-b".into(),
                exact_version: "0.0.0-fixture".into(),
                isolation_mode: CompetitorIsolationMode::BlackBoxExternalOracle,
                hardware_fingerprint: "schema-fixture-host".into(),
                settings_digest: h(&format!("{deck_id}-b-settings")),
            },
            qoi_unit: qoi_unit.into(),
            qoi_rel_error: 0.01,
            conservation_defect: 1.0e-6,
            event_misses: 0,
            coupling_stable: true,
            modeling_effort_hours: 1.0,
            wall_seconds: 1.0,
            uq_opt_evals_per_hour: 10.0,
            compute_cost_usd: 0.10,
            scale_dofs: 1_000,
            evidence_rank: ColorRank::Estimated,
            replay_verified: true,
        },
    }
}

#[test]
fn e7_competitive_ledger_end_to_end_gate() {
    // Pure schema/transport/refusal contract test on neutral synthetic fixtures.
    // Real rival measurements are NOT present here (see .29.9).
    let r_a = schema_fixture_row("schema.fixture.deck_a", "K");
    let r_b = schema_fixture_row("schema.fixture.deck_b", "m");

    let ledger1 =
        CompetitiveCapabilityLedger::admit(vec![r_a.clone(), r_b.clone()], false, &mut || false)
            .expect("valid schema fixture rows must admit");
    // Input-permutation invariance: reversed row order yields bitwise identical digest!
    let ledger2 =
        CompetitiveCapabilityLedger::admit(vec![r_b.clone(), r_a.clone()], false, &mut || false)
            .expect("reordered ledger must admit identically");
    assert_eq!(ledger1.ledger_digest, ledger2.ledger_digest);
    assert_eq!(ledger1.rows, ledger2.rows);
    assert_eq!(ledger1.no_claim, COMPETITIVE_LEDGER_NO_CLAIM);
    assert_eq!(ledger1.summaries.len(), 2);

    // Exact canonical binary round-trip
    let encoded = ledger1.to_canonical_bytes();
    let decoded = CompetitiveCapabilityLedger::from_canonical_bytes(&encoded)
        .expect("canonical competitive ledger bytes must round-trip cleanly");
    assert_eq!(ledger1, decoded);

    // =========================================================================
    // Hostile Negative Twin: 6/6 Stable Typed Refusals
    // =========================================================================
    // 1. Unversioned tool ("latest") refuses
    let mut bad_unver = r_a.clone();
    bad_unver.competitor.tool.exact_version = "latest".into();
    let err_unver = CompetitiveCapabilityLedger::admit(vec![bad_unver], false, &mut || false)
        .expect_err("unversioned competitor must refuse");
    assert!(matches!(
        err_unver,
        CompetitiveLedgerError::UnversionedToolRefused { .. }
    ));

    // 2. License-violating internal inspection mode refuses
    let mut bad_lic = r_b.clone();
    bad_lic.competitor.tool.isolation_mode = CompetitorIsolationMode::InternalInspectionForbidden;
    let err_lic = CompetitiveCapabilityLedger::admit(vec![bad_lic], false, &mut || false)
        .expect_err("non-black-box inspection must refuse");
    assert!(matches!(
        err_lic,
        CompetitiveLedgerError::LicenseBoundaryViolated { .. }
    ));

    // 3. Universal superiority claim refuses
    let err_univ = CompetitiveCapabilityLedger::admit(vec![r_b.clone()], true, &mut || false)
        .expect_err("universal superiority claim must refuse");
    assert_eq!(
        err_univ,
        CompetitiveLedgerError::UniversalSuperiorityClaimRefused
    );

    // 4. Unmatched QoI band (exceeding matched_qoi_band) and unit mismatch refuse
    let mut bad_qoi = r_b.clone();
    bad_qoi.frankensim.qoi_rel_error = 0.15; // > 0.05 band
    let err_qoi = CompetitiveCapabilityLedger::admit(vec![bad_qoi], false, &mut || false)
        .expect_err("unmatched QoI error must refuse");
    assert!(matches!(
        err_qoi,
        CompetitiveLedgerError::UnmatchedQoiComparisonRefused { .. }
    ));
    let mut bad_unit = r_b;
    bad_unit.competitor.qoi_unit = "mm".into();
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
    let err_cancel = CompetitiveCapabilityLedger::admit(vec![r_a], false, &mut || true)
        .expect_err("cancelled ledger admission must refuse");
    assert_eq!(err_cancel, CompetitiveLedgerError::Cancelled);

    let d = ledger1.ledger_digest.as_bytes();
    println!(
        "E7_COMPETITIVE_LEDGER_OK schema_fixtures={} encoded_bytes={} rivals_measured=NO-DATA hostile_refusals=6/6 digest={:02x}{:02x}{:02x}{:02x}",
        ledger1.rows.len(),
        encoded.len(),
        d[0],
        d[1],
        d[2],
        d[3],
    );
}
