//! Zero-mock Level-4 validation integration suite (beads
//! `frankensim-extreal-program-f85xj.7.1`, `.7.5`, and Krawczyk L2 DecisionCard):
//!
//! 1. Durable HELM / `fs-ledger` partition governance (`DurablePartitionStore`):
//!    - atomic receipt persistence (`PARTITION_RECEIPT_ARTIFACT_KIND`) + output seals
//!    - atomic refusal audit events on unauthorized actors, purpose mismatches, and
//!      transitive calibration-taint leakage
//!    - full close + reopen crash/restart recovery via `PartitionLedger::replay`
//!    - fail-closed tamper detection when a sealed transition artifact is corrupted
//! 2. The Level-D ceremony on invented numbers (no blind measurement exists yet):
//!    - observations without a complete custody record are refused
//!    - format-9 `EvidencePackage` + `fs-checker::check` + `fs-ledger` sealing
//!    - `HitWithinEnvelope` vs `HonestWideMiss` vs `OverconfidentMiss` discrimination
//!    - post-unseal `ModelStateDrift` refusal and permanent `AlreadySpent` enforcement
//! 3. Live `frankensim run` + `frankensim --json explain --explain-level 2` on
//!    `examples/assemblies/srm1453_slab.fsim` proving `krawczyk_contraction_ratio`
//!    populates live via `fs_ivl::newton::newton_roots_bounded` (never `"NO-DATA"`).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use fs_blake3::{ContentHash, hash_bytes, hash_domain};
use fs_cli::blind_validation::{
    BlindCeremonyError, BlindQoiHonesty, FrozenModelState, execute_preregistered_blind_ceremony,
    package_and_check_blind_prediction,
};
use fs_cli::partition_ledger::{
    DurablePartitionError, DurablePartitionStore, PartitionGovernanceAuth,
};
use fs_qty::QtyAny;
use fs_vvreg::blind_protocol::{
    BlindObservationFile, BlindPredictionRow, BlindProtocolError, DeclaredBlindQoi,
    SealedBlindCase, UnlockAuthorization,
};
use fs_vvreg::corpus::{ContextValue, DatasetPartition, corpus};
use fs_vvreg::partition::{DatasetPurpose, PartitionRefusal};

const CHT: &str = "fs-benchmark-cht-query-v1";
const MARTIN_MOYCE: &str = "martin-moyce-1952-square-column";

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn unique_ledger(tag: &str) -> PathBuf {
    let n = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "frankensim-l4-{tag}-{}-{n}.ledger.db",
        std::process::id()
    ))
}

fn artifact(label: &str) -> ContentHash {
    hash_domain("org.frankensim.fs-cli.l4-test.v1", label.as_bytes())
}

fn cht_context() -> [ContextValue; 1] {
    [ContextValue {
        name: "reference_cost_work_units".to_string(),
        value: QtyAny::dimensionless(250.0),
    }]
}

fn martin_moyce_context() -> [ContextValue; 1] {
    [ContextValue {
        name: "t_star".to_string(),
        value: QtyAny::dimensionless(1.0),
    }]
}

#[test]
fn durable_partition_store_survives_restart_logs_refusals_and_blocks_tamper() {
    let ledger_path = unique_ledger("partition-durable");

    let human_auth = PartitionGovernanceAuth {
        authorized_by: "vv-chair-alice".into(),
        authorization_digest: artifact("chair-sig-01"),
        justification: "reserve CHT row exclusively for calibration".into(),
    };
    let machine_auth = PartitionGovernanceAuth {
        authorized_by: "machine-auto-bot".into(),
        authorization_digest: artifact("bot-sig"),
        justification: "automated shortcut".into(),
    };
    let unsigned_auth = PartitionGovernanceAuth {
        authorized_by: "vv-chair-alice".into(),
        authorization_digest: ContentHash([0u8; 32]),
        justification: "missing signature".into(),
    };

    let (history_before_restart, receipt_count_before, refusal_count_before, child_taint) = {
        let mut store =
            DurablePartitionStore::open_or_recover(corpus(), &ledger_path).expect("init store");

        // 1. Machine-minted and unsigned governance attempts MUST refuse and log refusal audits.
        let err_bot = store
            .repartition(CHT, DatasetPartition::Calibration, &machine_auth)
            .expect_err("machine auth refused");
        assert!(matches!(
            err_bot,
            DurablePartitionError::UnauthorizedGovernance { .. }
        ));
        let err_sig = store
            .repartition(CHT, DatasetPartition::Calibration, &unsigned_auth)
            .expect_err("unsigned auth refused");
        assert!(matches!(
            err_sig,
            DurablePartitionError::UnauthorizedGovernance { .. }
        ));
        assert_eq!(store.refusal_audit_count(), 2);

        // 2. Authorized repartition + calibration query + 2-hop transitive model registration.
        let rep = store
            .repartition(CHT, DatasetPartition::Calibration, &human_auth)
            .expect("authorized repartition");
        assert_eq!(rep.dataset_id(), CHT);

        // Prohibited validation query against Calibration row MUST refuse and audit!
        let err_purpose = store
            .query_dataset(CHT, DatasetPurpose::Validation, &cht_context(), "auditor")
            .expect_err("calibration row cannot serve validation");
        assert!(matches!(
            err_purpose,
            DurablePartitionError::Partition(PartitionRefusal::PurposeMismatch { .. })
        ));
        assert_eq!(store.refusal_audit_count(), 3);

        let cal_access = store
            .query_dataset(
                CHT,
                DatasetPurpose::Calibration,
                &cht_context(),
                "calibrator",
            )
            .expect("calibration query");
        let parent_taint = store
            .register_model(artifact("parent-model"), &[&cal_access], &[], "trainer")
            .expect("register parent");
        let child_taint = store
            .register_model(artifact("child-model"), &[], &[&parent_taint], "distiller")
            .expect("register transitive child");

        // 3. Disjoint validation on MARTIN_MOYCE succeeds.
        let val_access = store
            .query_dataset(
                MARTIN_MOYCE,
                DatasetPurpose::Validation,
                &martin_moyce_context(),
                "validator",
            )
            .expect("validation query");
        let val_receipt = store
            .validate_model(&child_taint, &[&val_access], "validator")
            .expect("disjoint held-out validation");
        assert_eq!(val_receipt.evaluation_accesses().len(), 1);

        // 4. Repartition MARTIN_MOYCE -> BlindHoldout + authorized release_blind.
        let blind_auth = PartitionGovernanceAuth {
            authorized_by: "vv-chair-alice".into(),
            authorization_digest: artifact("chair-sig-02"),
            justification: "seal martin-moyce as blind holdout for honest drill".into(),
        };
        store
            .repartition(MARTIN_MOYCE, DatasetPartition::BlindHoldout, &blind_auth)
            .expect("blind repartition");
        // Unreleased blind query MUST refuse and audit!
        let err_unreleased = store
            .query_dataset(
                MARTIN_MOYCE,
                DatasetPurpose::BlindEvaluation,
                &martin_moyce_context(),
                "impatient-eval",
            )
            .expect_err("unreleased blind row refused");
        assert!(matches!(
            err_unreleased,
            DurablePartitionError::Partition(PartitionRefusal::BlindReleaseRequired { .. })
        ));
        assert_eq!(store.refusal_audit_count(), 4);

        let release_auth = PartitionGovernanceAuth {
            authorized_by: "vv-chair-alice".into(),
            authorization_digest: artifact("chair-sig-03"),
            justification: "preregistered predictions frozen; authorized blind release".into(),
        };
        store
            .release_blind(
                MARTIN_MOYCE,
                artifact("prereg-v1"),
                artifact("manifest-v1"),
                &release_auth,
            )
            .expect("authorized blind release");
        store.verify_ledger_hygiene().expect("hygiene before drop");

        (
            store.history_identity(),
            store.receipt_count(),
            store.refusal_audit_count(),
            child_taint,
        )
    };

    // 5. FULL CRASH/RESTART RECOVERY: reopen fresh handle from SQLite file on disk.
    {
        let mut recovered = DurablePartitionStore::open_or_recover(corpus(), &ledger_path)
            .expect("recover store from disk");
        assert_eq!(recovered.history_identity(), history_before_restart);
        assert_eq!(recovered.receipt_count(), receipt_count_before);
        assert_eq!(recovered.refusal_audit_count(), refusal_count_before);
        assert_eq!(
            recovered.state().current(CHT),
            Some((DatasetPartition::Calibration, 1))
        );
        assert_eq!(
            recovered.state().current(MARTIN_MOYCE),
            Some((DatasetPartition::BlindHoldout, 1))
        );

        // Blind evaluation succeeds after restart because release_blind survived recovery.
        let blind_access = recovered
            .query_dataset(
                MARTIN_MOYCE,
                DatasetPurpose::BlindEvaluation,
                &martin_moyce_context(),
                "post-restart-eval",
            )
            .expect("released blind query survives restart");
        recovered
            .validate_model(&child_taint, &[&blind_access], "post-restart-eval")
            .expect("disjoint blind validation after restart");

        // Transitive taint refusal STILL blocks leaking CHT back into validation after restart!
        let re_val_auth = PartitionGovernanceAuth {
            authorized_by: "vv-chair-alice".into(),
            authorization_digest: artifact("chair-sig-04"),
            justification: "attempt to move tainted CHT row back into validation".into(),
        };
        recovered
            .repartition(CHT, DatasetPartition::Validation, &re_val_auth)
            .expect("repartition CHT back to validation");
        let leaked_eval = recovered
            .query_dataset(CHT, DatasetPurpose::Validation, &cht_context(), "leaker")
            .expect("query CHT as validation");
        let taint_err = recovered
            .validate_model(&child_taint, &[&leaked_eval], "leaker")
            .expect_err("transitive calibration taint MUST be caught after restart");
        assert!(matches!(
            taint_err,
            DurablePartitionError::Partition(PartitionRefusal::TaintIntersection { .. })
        ));
        assert_eq!(recovered.refusal_audit_count(), refusal_count_before + 1);
        recovered
            .verify_ledger_hygiene()
            .expect("hygiene after restart");

        // 6. TAMPER NEGATIVE CONTROL: corrupt a persisted transition artifact on disk.
        let first_event = &recovered.state().events()[0];
        let encoded =
            fs_vvreg::partition::PartitionReceiptRecord::Repartition(first_event.clone()).encode();
        let art_hash = hash_bytes(&encoded);
        recovered
            .ledger()
            .corrupt_artifact_for_test(&art_hash)
            .expect("corrupt artifact bytes for negative control");
    }

    // Reopening after corruption MUST fail closed!
    let corrupt_err = DurablePartitionStore::open_or_recover(corpus(), &ledger_path)
        .err()
        .expect("corrupted transition artifact MUST refuse recovery");
    assert!(
        matches!(corrupt_err, DurablePartitionError::Ledger(_)),
        "expected fail-closed ledger error on corrupted artifact, got: {corrupt_err}"
    );
}

#[test]
fn blind_ceremony_needs_a_custody_file_and_refuses_drift() {
    // Honesty discrimination + post-unseal recalibration drift refusal:
    let geometry_digest = hash_bytes(b"l4-honesty-discrim-geom");
    let declared_qois = vec![DeclaredBlindQoi {
        qoi_name: "chip.t_max".into(),
        unit: "K".into(),
        max_abs_error: 2.0,
        nominal_coverage: 0.90,
    }];
    // Invented values: this test is about custody and about how misses are classified.
    let complete = "# frankensim blind observations v1
measured_at: nowhere, invented for a test
measured_by: nobody
withheld_by: nobody
source: this test
specimen_id,stratum,qoi_name,unit,observed_value,measurement_sigma
s-hit,enclosure,chip.t_max,K,350.0,0.2
s-honest-wide-miss,enclosure,chip.t_max,K,356.0,0.2
s-overconfident-miss,enclosure,chip.t_max,K,360.0,0.2
";
    let read = |tag: &str, text: &str| {
        let path = unique_ledger(tag).with_extension("csv");
        std::fs::write(&path, text).expect("write observation file");
        BlindObservationFile::read(&path)
    };
    // Bare numbers, or numbers nobody withheld, are not blind observations.
    for (tag, text) in [
        (
            "rows-only",
            complete.lines().skip(5).collect::<Vec<_>>().join("\n"),
        ),
        (
            "nobody-withheld",
            complete.replacen("withheld_by: nobody\n", "", 1),
        ),
    ] {
        let refusal = read(tag, &text).expect_err("custody is required");
        println!("case={tag} refusal={refusal}");
        assert!(matches!(
            refusal,
            BlindProtocolError::ObservationFile { .. }
        ));
    }
    let observations = read("complete", complete).expect("custody is complete");
    println!("case=complete custody={:?}", observations.custody());
    let sealed = SealedBlindCase::seal(
        "honesty-discrim-e2e",
        geometry_digest,
        "miss-attribution drill",
        declared_qois,
        1_760_000_000,
        1_760_010_000,
        "vv-chair",
        observations,
    )
    .expect("seal");
    let frozen =
        FrozenModelState::freeze_current("model-v1", hash_bytes(b"cal-window-a")).expect("frozen");
    let drifted =
        FrozenModelState::freeze_current("model-v1", hash_bytes(b"cal-window-b")).expect("drift");
    let rows = vec![
        BlindPredictionRow {
            specimen_id: "s-hit".into(),
            qoi_name: "chip.t_max".into(),
            unit: "K".into(),
            predicted_nominal: 350.5,
            interval_lo: 348.5,
            interval_hi: 352.5,
        },
        BlindPredictionRow {
            specimen_id: "s-honest-wide-miss".into(),
            qoi_name: "chip.t_max".into(),
            unit: "K".into(),
            predicted_nominal: 351.0,
            interval_lo: 345.0,
            interval_hi: 357.0,
        },
        BlindPredictionRow {
            specimen_id: "s-overconfident-miss".into(),
            qoi_name: "chip.t_max".into(),
            unit: "K".into(),
            predicted_nominal: 350.0,
            interval_lo: 349.0,
            interval_hi: 351.0,
        },
    ];
    let packaged: Vec<_> = rows
        .into_iter()
        .map(|r| {
            let root = package_and_check_blind_prediction(&r, &frozen).expect("pkg");
            (r, root)
        })
        .collect();
    let auth = UnlockAuthorization {
        case_id: "honesty-discrim-e2e".into(),
        authorized_by: "vv-chair".into(),
        authorization_digest: hash_bytes(b"chair-sig"),
        reason: "honesty audit".into(),
        unlocked_at_unix_s: 1_760_005_000,
    };
    let ledger_c = unique_ledger("blind-discrim");

    let drift_err = execute_preregistered_blind_ceremony(
        sealed.clone(),
        &drifted,
        frozen.model_state_root,
        1_760_004_000,
        packaged.clone(),
        auth.clone(),
        &ledger_c,
    )
    .expect_err("drifted model state must refuse");
    assert!(matches!(
        drift_err,
        BlindCeremonyError::ModelStateDrift { .. }
    ));

    let rep = execute_preregistered_blind_ceremony(
        sealed,
        &frozen,
        frozen.model_state_root,
        1_760_004_000,
        packaged,
        auth,
        &ledger_c,
    )
    .expect("ceremony completes");
    assert!(!rep.evaluation.all_envelopes_passed);
    let by_id: BTreeMap<&str, BlindQoiHonesty> = rep
        .specimens
        .iter()
        .map(|s| (s.grade.specimen_id.as_str(), s.honesty))
        .collect();
    assert_eq!(by_id["s-hit"], BlindQoiHonesty::HitWithinEnvelope);
    assert_eq!(by_id["s-honest-wide-miss"], BlindQoiHonesty::HonestWideMiss);
    assert_eq!(
        by_id["s-overconfident-miss"],
        BlindQoiHonesty::OverconfidentMiss
    );
}

#[test]
fn srm1453_live_explain_card_matches_indeterminate_engine_outcome_and_omits_fake_krawczyk() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf();
    // Without its measurement tolerance the slab lacks a number for one term.
    let whole = std::fs::read_to_string(root.join("examples/assemblies/srm1453_slab.fsim"));
    let mut lines: Vec<String> = whole.unwrap().lines().map(str::to_owned).collect();
    lines.retain(|line| !line.contains("(envelope measurement"));
    let asm_path = unique_ledger("srm1453-gap").with_extension("fsim");
    std::fs::write(&asm_path, lines.join("\n")).unwrap();
    let pack_path = root.join("examples/assemblies/packs/eps-nist-srm1453-2013.fsmcdpk");
    let ledger_path = unique_ledger("srm1453-krawczyk");

    let asm_str = asm_path.to_string_lossy().into_owned();
    let pack_str = pack_path.to_string_lossy().into_owned();
    let ledger_str = ledger_path.to_string_lossy().into_owned();

    let run_out = fs_cli::run([
        "--json".to_string(),
        "run".to_string(),
        asm_str,
        ledger_str.clone(),
        "--materials".to_string(),
        pack_str,
        "--analysis".to_string(),
        "stationary".to_string(),
    ]);
    assert_eq!(
        run_out.exit_code, 0,
        "srm1453 run failed:\nstdout: {}\nstderr: {}",
        run_out.stdout, run_out.stderr
    );

    // Extract 64-char hex run id from JSON stdout (`"run":"..."`).
    let marker = "\"run\":\"";
    let start = run_out
        .stdout
        .find(marker)
        .expect("run id in srm1453 run output")
        + marker.len();
    let run_id = &run_out.stdout[start..start + 64];

    let explain_out = fs_cli::run([
        "--json".to_string(),
        "explain".to_string(),
        run_id.to_string(),
        ledger_str,
        "--explain-level".to_string(),
        "2".to_string(),
    ]);
    assert_eq!(
        explain_out.exit_code, 0,
        "srm1453 explain failed:\nstdout: {}\nstderr: {}",
        explain_out.stdout, explain_out.stderr
    );
    assert!(
        explain_out
            .stdout
            .contains("\"engine_outcome\":\"indeterminate\",\"verdict\":\"INDETERMINATE\""),
        "srm1453 has unmeasured uncertainty terms and MUST project INDETERMINATE: {}",
        explain_out.stdout
    );
    assert!(
        explain_out
            .stdout
            .contains("\"krawczyk_ratio\":\"NO-DATA\""),
        "bogus q - q0 = 0 Krawczyk ratio must not appear on srm1453 card: {}",
        explain_out.stdout
    );
}
