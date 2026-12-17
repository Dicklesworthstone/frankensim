//! Horizon trigger C battery (bead `frankensim-epic-addendum-xpck.5.2`):
//! three-way join, Rule-4 circularity discount, expiry/capacity/liveness
//! boundaries, receipt-order invariance, monotonicity under evidence removal,
//! adversarial mutants, and cooperative cancellation/cap checks for Proposal C.

use fs_blake3::{ContentHash, hash_domain};
use fs_govern::horizon_explanation::OperatorMode;
use fs_govern::horizon_voi::{
    CapabilityLiveness, CheapSweepCapabilityReceipt, MAX_TRIGGER_C_INVENTORY_ENTRIES,
    MAX_TRIGGER_C_OPERATOR_RECEIPTS, MAX_TRIGGER_C_SWEEP_RECEIPTS, OperatorModeReceipt,
    ProposalCPremises, TRIGGER_C_SCHEMA_VERSION, TRIGGER_C_VOI_NO_CLAIM, TriggerCRefusal,
    TriggerCVerdict, UncertaintyInventoryEntry, VoiTriggerDisposition, evaluate_trigger_c,
    evaluate_trigger_c_with_cancel, mint_trigger_c_receipt, mint_trigger_c_receipt_with_cancel,
};

fn h(label: &str) -> ContentHash {
    hash_domain("frankensim.test.horizon-voi.v1", label.as_bytes())
}

fn zero_hash() -> ContentHash {
    ContentHash::from_bytes([0u8; 32])
}

fn live_inventory(id: &str, valid_until: u64) -> UncertaintyInventoryEntry {
    UncertaintyInventoryEntry {
        entry_id: id.into(),
        vertical_id: "electronics-cooling".into(),
        artifact_root: h(&format!("inv/{id}")),
        liveness: CapabilityLiveness::LiveProduction,
        complete: true,
        is_synthetic: false,
        valid_until_epoch_secs: valid_until,
    }
}

fn live_sweep(id: &str, capacity: u64, valid_until: u64) -> CheapSweepCapabilityReceipt {
    CheapSweepCapabilityReceipt {
        receipt_id: id.into(),
        vertical_id: "electronics-cooling".into(),
        artifact_root: h(&format!("sweep/{id}")),
        liveness: CapabilityLiveness::LiveProduction,
        measured_sweep_capacity: capacity,
        measured_wall_secs_per_sweep: 0.025,
        replay_verified: true,
        is_synthetic: false,
        valid_until_epoch_secs: valid_until,
    }
}

fn operator_receipt(
    id: &str,
    mode: OperatorMode,
    governed_transition: bool,
    valid_until: u64,
) -> OperatorModeReceipt {
    OperatorModeReceipt {
        receipt_id: id.into(),
        vertical_id: "electronics-cooling".into(),
        mode,
        governance_artifact_root: h(&format!("op/{id}")),
        governed_transition_recorded: governed_transition,
        valid_until_epoch_secs: valid_until,
    }
}

fn valid_agent_premises(observed_epoch_secs: u64) -> ProposalCPremises {
    ProposalCPremises {
        primary_vertical: "electronics-cooling".into(),
        observed_epoch_secs,
        uncertainty_inventory: vec![
            live_inventory("inv-thermal-conduction", 2_000),
            live_inventory("inv-airflow-convection", 2_000),
        ],
        cheap_sweep_receipts: vec![
            live_sweep("sweep-surrogate-p9", 500, 2_000),
            live_sweep("sweep-reduced-p2", 250, 2_000),
        ],
        operator_mode_receipts: vec![operator_receipt(
            "op-transition-01",
            OperatorMode::AgentOperator,
            true,
            2_000,
        )],
    }
}

#[test]
fn happy_three_way_join_activates_with_explicit_voi_no_claim() {
    let premises = valid_agent_premises(1_500);
    assert_eq!(evaluate_trigger_c(&premises), Ok(TriggerCVerdict::Activate));

    let receipt = mint_trigger_c_receipt(Some(&premises));
    assert_eq!(receipt.schema_version, TRIGGER_C_SCHEMA_VERSION);
    assert_eq!(receipt.proposal, "C");
    assert_eq!(receipt.disposition, VoiTriggerDisposition::Activate);
    assert_eq!(receipt.verdict, TriggerCVerdict::Activate);
    assert_eq!(receipt.operator_mode, Some(OperatorMode::AgentOperator));
    assert!(!receipt.circularity_discount_applied);
    assert_eq!(receipt.live_inventory_count, 2);
    assert_eq!(receipt.live_sweep_count, 2);
    assert_eq!(receipt.total_admitted_sweep_capacity, 750);
    assert!(!receipt.voi_scientific_authority_claimed);
    assert_eq!(receipt.no_claim, TRIGGER_C_VOI_NO_CLAIM);
}

#[test]
fn rule_4_human_driven_first_vertical_remains_circularity_discounted_and_deferred() {
    let mut premises = valid_agent_premises(1_500);
    premises.operator_mode_receipts = vec![operator_receipt(
        "op-human-01",
        OperatorMode::HumanDriven,
        false,
        2_000,
    )];

    assert_eq!(
        evaluate_trigger_c(&premises),
        Ok(TriggerCVerdict::Rule4HumanDrivenDefer)
    );
    let receipt = mint_trigger_c_receipt(Some(&premises));
    assert_eq!(receipt.disposition, VoiTriggerDisposition::Defer);
    assert_eq!(receipt.verdict, TriggerCVerdict::Rule4HumanDrivenDefer);
    assert_eq!(receipt.operator_mode, Some(OperatorMode::HumanDriven));
    assert!(receipt.circularity_discount_applied);
    assert!(!receipt.voi_scientific_authority_claimed);
}

#[test]
fn boundary_one_missing_prerequisite_emits_nodata() {
    let mut no_inv = valid_agent_premises(1_500);
    no_inv.uncertainty_inventory.clear();
    assert_eq!(evaluate_trigger_c(&no_inv), Ok(TriggerCVerdict::NoData));
    assert_eq!(
        mint_trigger_c_receipt(Some(&no_inv)).disposition,
        VoiTriggerDisposition::NoData
    );

    let mut no_sweep = valid_agent_premises(1_500);
    no_sweep.cheap_sweep_receipts.clear();
    assert_eq!(evaluate_trigger_c(&no_sweep), Ok(TriggerCVerdict::NoData));

    let mut no_op = valid_agent_premises(1_500);
    no_op.operator_mode_receipts.clear();
    assert_eq!(evaluate_trigger_c(&no_op), Ok(TriggerCVerdict::NoData));

    let none_receipt = mint_trigger_c_receipt(None);
    assert_eq!(none_receipt.disposition, VoiTriggerDisposition::NoData);
    assert_eq!(none_receipt.verdict, TriggerCVerdict::NoData);
}

#[test]
fn boundary_exact_validity_expiry_and_one_past_expiry() {
    // Exact validity boundary: observed == valid_until (2_000) is fresh -> Activate.
    let at_expiry = valid_agent_premises(2_000);
    assert_eq!(
        evaluate_trigger_c(&at_expiry),
        Ok(TriggerCVerdict::Activate)
    );

    // One second past expiry on any prerequisite -> DeferPrerequisiteUnmet.
    let mut stale_inv = valid_agent_premises(2_001);
    stale_inv.cheap_sweep_receipts[0].valid_until_epoch_secs = 3_000;
    stale_inv.cheap_sweep_receipts[1].valid_until_epoch_secs = 3_000;
    stale_inv.operator_mode_receipts[0].valid_until_epoch_secs = 3_000;
    assert_eq!(
        evaluate_trigger_c(&stale_inv),
        Ok(TriggerCVerdict::DeferPrerequisiteUnmet)
    );

    let mut stale_sweep = valid_agent_premises(2_001);
    stale_sweep.uncertainty_inventory[0].valid_until_epoch_secs = 3_000;
    stale_sweep.uncertainty_inventory[1].valid_until_epoch_secs = 3_000;
    stale_sweep.operator_mode_receipts[0].valid_until_epoch_secs = 3_000;
    assert_eq!(
        evaluate_trigger_c(&stale_sweep),
        Ok(TriggerCVerdict::DeferPrerequisiteUnmet)
    );

    let mut stale_op = valid_agent_premises(2_001);
    stale_op.uncertainty_inventory[0].valid_until_epoch_secs = 3_000;
    stale_op.uncertainty_inventory[1].valid_until_epoch_secs = 3_000;
    stale_op.cheap_sweep_receipts[0].valid_until_epoch_secs = 3_000;
    stale_op.cheap_sweep_receipts[1].valid_until_epoch_secs = 3_000;
    assert_eq!(
        evaluate_trigger_c(&stale_op),
        Ok(TriggerCVerdict::DeferPrerequisiteUnmet)
    );
}

#[test]
fn boundary_zero_sweep_capacity_unverified_replay_incomplete_and_closed_code_mutants() {
    // Mutant: equating closed code with live capability MUST NOT activate.
    let mut closed_inv = valid_agent_premises(1_500);
    closed_inv.uncertainty_inventory[1].liveness = CapabilityLiveness::ClosedCodeOnly;
    assert_eq!(
        evaluate_trigger_c(&closed_inv),
        Ok(TriggerCVerdict::DeferPrerequisiteUnmet)
    );

    let mut closed_sweep = valid_agent_premises(1_500);
    closed_sweep.cheap_sweep_receipts[0].liveness = CapabilityLiveness::ClosedCodeOnly;
    assert_eq!(
        evaluate_trigger_c(&closed_sweep),
        Ok(TriggerCVerdict::DeferPrerequisiteUnmet)
    );

    // Incomplete inventory entry defers.
    let mut incomplete_inv = valid_agent_premises(1_500);
    incomplete_inv.uncertainty_inventory[0].complete = false;
    assert_eq!(
        evaluate_trigger_c(&incomplete_inv),
        Ok(TriggerCVerdict::DeferPrerequisiteUnmet)
    );

    // Zero measured sweep capacity defers.
    let mut zero_cap = valid_agent_premises(1_500);
    zero_cap.cheap_sweep_receipts[0].measured_sweep_capacity = 0;
    assert_eq!(
        evaluate_trigger_c(&zero_cap),
        Ok(TriggerCVerdict::DeferPrerequisiteUnmet)
    );

    // Unverified replay defers.
    let mut unverified_replay = valid_agent_premises(1_500);
    unverified_replay.cheap_sweep_receipts[1].replay_verified = false;
    assert_eq!(
        evaluate_trigger_c(&unverified_replay),
        Ok(TriggerCVerdict::DeferPrerequisiteUnmet)
    );
}

#[test]
fn hostile_mixed_operator_modes_invented_state_corrupt_roots_and_synthetic_refuse() {
    // Mixed operator modes refuse fail-closed.
    let mut mixed = valid_agent_premises(1_500);
    mixed.operator_mode_receipts.push(operator_receipt(
        "op-human-conflict",
        OperatorMode::HumanDriven,
        false,
        2_000,
    ));
    assert_eq!(
        evaluate_trigger_c(&mixed),
        Err(TriggerCRefusal::MixedOperatorModes {
            vertical: "electronics-cooling".into(),
        })
    );
    assert_eq!(
        mint_trigger_c_receipt(Some(&mixed)).disposition,
        VoiTriggerDisposition::NoData
    );

    // Mutant: inventing AgentOperator without a governed transition record refuses.
    let mut invented_op = valid_agent_premises(1_500);
    invented_op.operator_mode_receipts[0].governed_transition_recorded = false;
    assert_eq!(
        evaluate_trigger_c(&invented_op),
        Err(TriggerCRefusal::UngovernedOperatorTransition {
            id: "op-transition-01".into(),
        })
    );

    // Corrupt zero root refuses.
    let mut corrupt = valid_agent_premises(1_500);
    corrupt.uncertainty_inventory[0].artifact_root = zero_hash();
    assert_eq!(
        evaluate_trigger_c(&corrupt),
        Err(TriggerCRefusal::CorruptRoot {
            what: "uncertainty_inventory",
            id: "inv-thermal-conduction".into(),
        })
    );

    // Synthetic evidence refuses.
    let mut synth = valid_agent_premises(1_500);
    synth.cheap_sweep_receipts[0].is_synthetic = true;
    assert_eq!(
        evaluate_trigger_c(&synth),
        Err(TriggerCRefusal::SyntheticEvidenceForbidden {
            what: "cheap_sweep_receipts",
            id: "sweep-surrogate-p9".into(),
        })
    );

    // Non-finite wall time refuses.
    let mut bad_wall = valid_agent_premises(1_500);
    bad_wall.cheap_sweep_receipts[0].measured_wall_secs_per_sweep = f64::NAN;
    assert!(matches!(
        evaluate_trigger_c(&bad_wall),
        Err(TriggerCRefusal::InvalidSweepWallTime { .. })
    ));

    // Vertical mismatch refuses.
    let mut wrong_v = valid_agent_premises(1_500);
    wrong_v.uncertainty_inventory[0].vertical_id = "other-vertical".into();
    assert!(matches!(
        evaluate_trigger_c(&wrong_v),
        Err(TriggerCRefusal::VerticalMismatch { .. })
    ));
}

#[test]
fn metamorphic_receipt_reordering_and_monotonicity_under_evidence_removal() {
    let base = valid_agent_premises(1_500);
    let base_receipt = mint_trigger_c_receipt(Some(&base));

    let mut reversed = base.clone();
    reversed.uncertainty_inventory.reverse();
    reversed.cheap_sweep_receipts.reverse();
    reversed.operator_mode_receipts.reverse();
    let rev_receipt = mint_trigger_c_receipt(Some(&reversed));

    assert_eq!(base_receipt.disposition, rev_receipt.disposition);
    assert_eq!(base_receipt.verdict, rev_receipt.verdict);
    assert_eq!(base_receipt.receipt_hash, rev_receipt.receipt_hash);

    // Monotonicity: removing any subset of receipts from a valid set never increases authority.
    let rank = |d: VoiTriggerDisposition| match d {
        VoiTriggerDisposition::NoData => 0u8,
        VoiTriggerDisposition::Defer => 1u8,
        VoiTriggerDisposition::Activate => 2u8,
    };
    let mut human_base = base.clone();
    human_base.operator_mode_receipts[0].mode = OperatorMode::HumanDriven;
    let human_rank = rank(mint_trigger_c_receipt(Some(&human_base)).disposition);
    for drop_inv in [false, true] {
        for drop_sweep in [false, true] {
            for drop_op in [false, true] {
                let mut sub = human_base.clone();
                if drop_inv {
                    sub.uncertainty_inventory.clear();
                }
                if drop_sweep {
                    sub.cheap_sweep_receipts.clear();
                }
                if drop_op {
                    sub.operator_mode_receipts.clear();
                }
                let sub_rank = rank(mint_trigger_c_receipt(Some(&sub)).disposition);
                assert!(
                    sub_rank <= human_rank,
                    "removing evidence must never strengthen disposition"
                );
            }
        }
    }
}

#[test]
fn bounded_caps_and_cooperative_cancellation_fail_closed() {
    let mut over_inv = valid_agent_premises(1_500);
    over_inv.uncertainty_inventory = (0..=MAX_TRIGGER_C_INVENTORY_ENTRIES)
        .map(|i| live_inventory(&format!("inv-{i:04}"), 2_000))
        .collect();
    assert_eq!(
        evaluate_trigger_c(&over_inv),
        Err(TriggerCRefusal::CapExceeded {
            what: "uncertainty_inventory",
            observed: MAX_TRIGGER_C_INVENTORY_ENTRIES + 1,
            cap: MAX_TRIGGER_C_INVENTORY_ENTRIES,
        })
    );

    let mut over_sweep = valid_agent_premises(1_500);
    over_sweep.cheap_sweep_receipts = (0..=MAX_TRIGGER_C_SWEEP_RECEIPTS)
        .map(|i| live_sweep(&format!("sw-{i:04}"), 10, 2_000))
        .collect();
    assert_eq!(
        evaluate_trigger_c(&over_sweep),
        Err(TriggerCRefusal::CapExceeded {
            what: "cheap_sweep_receipts",
            observed: MAX_TRIGGER_C_SWEEP_RECEIPTS + 1,
            cap: MAX_TRIGGER_C_SWEEP_RECEIPTS,
        })
    );

    let mut over_op = valid_agent_premises(1_500);
    over_op.operator_mode_receipts = (0..=MAX_TRIGGER_C_OPERATOR_RECEIPTS)
        .map(|i| {
            operator_receipt(
                &format!("op-{i:04}"),
                OperatorMode::AgentOperator,
                true,
                2_000,
            )
        })
        .collect();
    assert_eq!(
        evaluate_trigger_c(&over_op),
        Err(TriggerCRefusal::CapExceeded {
            what: "operator_mode_receipts",
            observed: MAX_TRIGGER_C_OPERATOR_RECEIPTS + 1,
            cap: MAX_TRIGGER_C_OPERATOR_RECEIPTS,
        })
    );

    // Cancellation at poll 2 fails closed with NoData.
    let base = valid_agent_premises(1_500);
    let mut polls = 0usize;
    assert_eq!(
        evaluate_trigger_c_with_cancel(&base, || {
            polls += 1;
            polls < 2
        }),
        Err(TriggerCRefusal::Cancelled)
    );
    let cancelled_receipt = mint_trigger_c_receipt_with_cancel(Some(&base), || false);
    assert_eq!(cancelled_receipt.disposition, VoiTriggerDisposition::NoData);
    assert!(!cancelled_receipt.voi_scientific_authority_claimed);
}
