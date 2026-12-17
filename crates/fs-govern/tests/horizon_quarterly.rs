//! Independent quarterly Horizon trigger adjudication battery (bead
//! `frankensim-epic-addendum-xpck.5.8`): exact-set 7-trigger join, all 8
//! closed dispositions, missing/duplicate/stale/conflicting/reordered/edge
//! tests, mutation kills for every field/dependency guard, artifact-only JSONL
//! replay + parser faults, cancellation, deadlines, and caps.

use fs_blake3::{ContentHash, hash_bytes};
use fs_govern::horizon_explanation::{ExplanationCase, OperatorMode, mint_trigger_b_receipt};
use fs_govern::horizon_goodhart::{
    EndpointStudy, EscalationStep, ProposalDPremises, StepStatus, mint_trigger_d_receipt,
};
use fs_govern::horizon_metrology::{
    MetrologyAgreement, Proposal11Premises, RegistrationUncertainty, ScannedPartSpecimen,
    mint_trigger_11_receipt,
};
use fs_govern::horizon_quarterly::{
    HorizonProposalId, QuarterlyAdjudicationRefusal, QuarterlyCheckMask, QuarterlyDisposition,
    QuarterlyLimits, QuarterlySnapshot, REQUIRED_HORIZON_TRIGGER_COUNT, TriggerReceiptPayload,
    adjudicate_quarterly_horizon, adjudicate_quarterly_horizon_with_controls,
    current_honest_quarterly_snapshot, verify_quarterly_jsonl_artifact,
};
use fs_govern::horizon_rb_coverage::{
    CertifiedRbModel, FrozenWedgeDenominator, ProposalAPremises, QueryServiceKind,
    WedgeQueryRecord, mint_trigger_a_receipt,
};
use fs_govern::horizon_splitting::{
    ErrorTerm, WorkloadBudget, WorkloadClass, population_disposition,
};
use fs_govern::horizon_symmetry::{WorkloadSymmetryAssessment, mint_trigger_13b_receipt};
use fs_govern::horizon_voi::{
    CapabilityLiveness, CheapSweepCapabilityReceipt, OperatorModeReceipt, ProposalCPremises,
    UncertaintyInventoryEntry, mint_trigger_c_receipt,
};

const NOW_EPOCH: u64 = 1_797_400_000;

fn h(label: &str) -> ContentHash {
    hash_bytes(label.as_bytes())
}

fn zero_hash() -> ContentHash {
    ContentHash::from_bytes([0u8; 32])
}

fn agent_all_activate_snapshot() -> QuarterlySnapshot {
    let mut snap = current_honest_quarterly_snapshot("2026-Q4", NOW_EPOCH);
    snap.governed_operator_mode = OperatorMode::AgentOperator;
    snap.operator_transition_governed = true;

    // Trigger 11: u_reg / delta_geom = 0.4 < 1.0
    let p11 = Proposal11Premises {
        agreement: Some(MetrologyAgreement {
            partner: "NIST-Partner".into(),
            agreement_ref: "AGR-2026-11".into(),
            license_terms: "retained-real-data".into(),
            raw_data_root_hex: h("raw-scan-11").to_hex(),
            is_synthetic: false,
        }),
        specimen: ScannedPartSpecimen {
            specimen_id: "part-01".into(),
            claim_class: "GD&T".into(),
            geometric_tolerance_m: 1.0e-4,
            coordinate_frame: "frame-A".into(),
        },
        registration: RegistrationUncertainty {
            method: "optical-icp".into(),
            coordinate_frame: "frame-A".into(),
            is_calibrated: true,
            calibration_valid: true,
            uncertainty_95_m: 4.0e-5,
        },
        point_sensor_fallback_active: true,
    };

    // Trigger C: live inventory + live cheap sweeps + governed AgentOperator
    let pc = ProposalCPremises {
        primary_vertical: "thermal-heatsink".into(),
        observed_epoch_secs: NOW_EPOCH,
        uncertainty_inventory: vec![UncertaintyInventoryEntry {
            entry_id: "inv-1".into(),
            vertical_id: "thermal-heatsink".into(),
            artifact_root: h("inv-root"),
            liveness: CapabilityLiveness::LiveProduction,
            complete: true,
            is_synthetic: false,
            valid_until_epoch_secs: NOW_EPOCH + 86_400,
        }],
        cheap_sweep_receipts: vec![CheapSweepCapabilityReceipt {
            receipt_id: "sweep-1".into(),
            vertical_id: "thermal-heatsink".into(),
            artifact_root: h("sweep-root"),
            liveness: CapabilityLiveness::LiveProduction,
            measured_sweep_capacity: 250,
            measured_wall_secs_per_sweep: 0.012,
            replay_verified: true,
            is_synthetic: false,
            valid_until_epoch_secs: NOW_EPOCH + 86_400,
        }],
        operator_mode_receipts: vec![OperatorModeReceipt {
            receipt_id: "op-1".into(),
            vertical_id: "thermal-heatsink".into(),
            mode: OperatorMode::AgentOperator,
            governance_artifact_root: h("op-root"),
            governed_transition_recorded: true,
            valid_until_epoch_secs: NOW_EPOCH + 86_400,
        }],
    };

    // Trigger A: exact 20% = 2 / 10 queries served by certified RB with zero leaks
    let rb_model = CertifiedRbModel {
        model_id: "rb-1".into(),
        model_root: h("rb-root"),
        independent_checker_root: h("rb-checker-root"),
        certified_bounds_verified: true,
        param_range_min: 0.0,
        param_range_max: 10.0,
        valid_until_epoch_secs: NOW_EPOCH + 86_400,
    };
    let mut query_records = Vec::new();
    for i in 0..10u64 {
        let (service_kind, rb_model_id) = if i < 2 {
            (QueryServiceKind::CertifiedRb, Some("rb-1".into()))
        } else {
            (QueryServiceKind::EstimatedCoarseView, None)
        };
        query_records.push(WedgeQueryRecord {
            query_id: format!("q-{i}"),
            observed_epoch_secs: NOW_EPOCH,
            query_param: 5.0,
            service_kind,
            rb_model_id,
            leak_alarm_triggered: false,
            reported_uncertainty: 1e-4,
        });
    }
    let pa = ProposalAPremises {
        denominator: FrozenWedgeDenominator {
            inclusion_rules_root: h("incl-root"),
            closed_beachhead_history_root: h("beachhead-root"),
            window_start_epoch_secs: NOW_EPOCH - 3_600,
            window_end_epoch_secs: NOW_EPOCH + 3_600,
            declared_denominator: 10,
            excluded_query_count: 0,
        },
        rb_models: vec![rb_model],
        query_records,
    };

    // Trigger 4: paying workload with splitting 0.55 > all others and >= 0.20
    let p4 = vec![WorkloadBudget {
        workload_id: "pay-1".into(),
        class: WorkloadClass::Paying,
        terms: vec![
            ErrorTerm::new("splitting", 0.55),
            ErrorTerm::new("discretization", 0.20),
            ErrorTerm::new("iteration", 0.15),
            ErrorTerm::new("model", 0.10),
        ],
        coupling_stable: true,
    }];

    // Trigger 13b: 20% (2/10 >= 15%) qualifying symmetry
    let mut p13b = Vec::new();
    for i in 0..10usize {
        p13b.push(WorkloadSymmetryAssessment {
            workload_id: format!("sym-{i}"),
            group_name: if i < 2 { "C4v".into() } else { "C1".into() },
            group_order: if i < 2 { 8 } else { 1 },
            asymmetry_residual: if i < 2 { 1e-6 } else { 0.5 },
            full_solve_falsifier_available: true,
        });
    }

    // Trigger B: 0% failure rate <= 10% in AgentOperator mode
    let pb = vec![ExplanationCase {
        case_id: "exp-1".into(),
        observed_qoi: 10.0,
        attributed_channels: vec![6.0, 4.0],
        tolerance: 1e-4,
        honesty_gate_passed: true,
        narrative_emitted: true,
    }];

    // Trigger D: all 4 escalation steps Available + p = 0.001 <= 0.05
    let pd = ProposalDPremises {
        step_statuses: [
            (EscalationStep::RungKPlus1, StepStatus::Available),
            (EscalationStep::CrossRepresentation, StepStatus::Available),
            (EscalationStep::DeltaPerturbation, StepStatus::Available),
            (EscalationStep::IndependentEstimator, StepStatus::Available),
        ],
        study: Some(EndpointStudy {
            preregistration_ref: "PREREG-2026-D".into(),
            endpoint_sample_count: 100,
            endpoint_catches: 25,
            random_sample_count: 100,
            random_catches: 5,
            p_value: 0.001,
        }),
    };

    for entry in &mut snap.entries {
        entry.payload = match entry.proposal {
            HorizonProposalId::Proposal11 => {
                TriggerReceiptPayload::Trigger11(mint_trigger_11_receipt(Some(&p11)))
            }
            HorizonProposalId::ProposalC => {
                TriggerReceiptPayload::TriggerC(mint_trigger_c_receipt(Some(&pc)))
            }
            HorizonProposalId::ProposalA => {
                TriggerReceiptPayload::TriggerA(mint_trigger_a_receipt(Some(&pa)))
            }
            HorizonProposalId::Proposal4 => {
                TriggerReceiptPayload::Trigger4(population_disposition(&p4))
            }
            HorizonProposalId::Proposal13b => {
                TriggerReceiptPayload::Trigger13b(mint_trigger_13b_receipt(Some(&p13b)))
            }
            HorizonProposalId::ProposalB => TriggerReceiptPayload::TriggerB(
                mint_trigger_b_receipt(OperatorMode::AgentOperator, Some(&pb)),
            ),
            HorizonProposalId::ProposalD => TriggerReceiptPayload::TriggerD(
                mint_trigger_d_receipt(OperatorMode::AgentOperator, Some(&pd)),
            ),
        };
    }

    snap
}

#[test]
fn honest_baseline_snapshot_emits_exact_seven_inert_decisions_and_replays_jsonl() {
    let snap = current_honest_quarterly_snapshot("2026-Q4", NOW_EPOCH);
    let cand = adjudicate_quarterly_horizon(&snap).expect("honest baseline passes");

    assert_eq!(cand.terminal_cardinality, REQUIRED_HORIZON_TRIGGER_COUNT);
    assert_eq!(cand.decisions.len(), REQUIRED_HORIZON_TRIGGER_COUNT);
    assert!(!cand.broad_horizon_activated);
    assert!(!cand.scientific_authority_minted);
    assert!(!cand.budget_moved);
    assert!(cand.closed_beads_provenance_only);

    assert_eq!(
        cand.disposition_for(HorizonProposalId::Proposal11),
        Some(QuarterlyDisposition::NoData)
    );
    assert_eq!(
        cand.disposition_for(HorizonProposalId::ProposalC),
        Some(QuarterlyDisposition::NoData)
    );
    assert_eq!(
        cand.disposition_for(HorizonProposalId::ProposalA),
        Some(QuarterlyDisposition::NoData)
    );
    assert_eq!(
        cand.disposition_for(HorizonProposalId::Proposal4),
        Some(QuarterlyDisposition::NoData)
    );
    assert_eq!(
        cand.disposition_for(HorizonProposalId::Proposal13b),
        Some(QuarterlyDisposition::NoData)
    );
    assert_eq!(
        cand.disposition_for(HorizonProposalId::ProposalB),
        Some(QuarterlyDisposition::Defer)
    );
    assert_eq!(
        cand.disposition_for(HorizonProposalId::ProposalD),
        Some(QuarterlyDisposition::Defer)
    );

    let jsonl = cand.to_bounded_jsonl(16_384).expect("bounded jsonl");
    let (count, replayed_hash) =
        verify_quarterly_jsonl_artifact(&jsonl, 16_384).expect("artifact-only replay passes");
    assert_eq!(count, REQUIRED_HORIZON_TRIGGER_COUNT);
    assert_eq!(replayed_hash, cand.adjudication_hash.to_hex());
}

#[test]
fn all_eight_dispositions_and_order_invariance_verified() {
    // 1. All-activate snapshot still stays strictly inert!
    let mut act_snap = agent_all_activate_snapshot();
    let cand_fwd = adjudicate_quarterly_horizon(&act_snap).expect("all-activate passes");
    for p in HorizonProposalId::ALL {
        assert_eq!(
            cand_fwd.disposition_for(p),
            Some(QuarterlyDisposition::Activate),
            "proposal {:?} should be Activate",
            p
        );
    }
    assert!(!cand_fwd.broad_horizon_activated);
    assert!(!cand_fwd.scientific_authority_minted);
    assert!(!cand_fwd.budget_moved);

    // 2. Metamorphic order-invariance: reversing entries gives byte-identical hash & JSONL
    act_snap.entries.reverse();
    let cand_rev = adjudicate_quarterly_horizon(&act_snap).expect("reversed snapshot passes");
    assert_eq!(cand_fwd.adjudication_hash, cand_rev.adjudication_hash);
    assert_eq!(cand_fwd.decisions, cand_rev.decisions);
    assert_eq!(
        cand_fwd.to_bounded_jsonl(16_384).expect("fwd jsonl"),
        cand_rev.to_bounded_jsonl(16_384).expect("rev jsonl")
    );

    // 3. Exercise InstrumentOnly (4), DetectionOnly (13b), ParkCertification (A),
    //    ReturnBudget (D), Kill (11), Defer (B), NoData (C).
    let mut mixed = agent_all_activate_snapshot();

    // Proposal 4 -> InstrumentOnly (splitting 0.15 < 0.20)
    let p4_inst = vec![WorkloadBudget {
        workload_id: "pay-low".into(),
        class: WorkloadClass::Paying,
        terms: vec![
            ErrorTerm::new("splitting", 0.15),
            ErrorTerm::new("discretization", 0.45),
            ErrorTerm::new("iteration", 0.20),
            ErrorTerm::new("model", 0.20),
        ],
        coupling_stable: true,
    }];
    // Proposal 13b -> DetectionOnly (1/10 = 10% < 15%)
    let mut p13b_low = Vec::new();
    for i in 0..10usize {
        p13b_low.push(WorkloadSymmetryAssessment {
            workload_id: format!("s-{i}"),
            group_name: if i == 0 { "C2".into() } else { "C1".into() },
            group_order: if i == 0 { 2 } else { 1 },
            asymmetry_residual: if i == 0 { 0.0 } else { 0.5 },
            full_solve_falsifier_available: true,
        });
    }
    // Proposal A -> ParkCertification (1/10 = 10% < 20%)
    let pa_low = ProposalAPremises {
        denominator: FrozenWedgeDenominator {
            inclusion_rules_root: h("incl-low"),
            closed_beachhead_history_root: h("bh-low"),
            window_start_epoch_secs: NOW_EPOCH - 60,
            window_end_epoch_secs: NOW_EPOCH + 60,
            declared_denominator: 10,
            excluded_query_count: 0,
        },
        rb_models: vec![CertifiedRbModel {
            model_id: "rb-1".into(),
            model_root: h("rb-root"),
            independent_checker_root: h("rb-checker-root"),
            certified_bounds_verified: true,
            param_range_min: 0.0,
            param_range_max: 10.0,
            valid_until_epoch_secs: NOW_EPOCH + 86_400,
        }],
        query_records: (0..10u64)
            .map(|i| WedgeQueryRecord {
                query_id: format!("ql-{i}"),
                observed_epoch_secs: NOW_EPOCH,
                query_param: 2.0,
                service_kind: if i == 0 {
                    QueryServiceKind::CertifiedRb
                } else {
                    QueryServiceKind::EstimatedCoarseView
                },
                rb_model_id: if i == 0 { Some("rb-1".into()) } else { None },
                leak_alarm_triggered: false,
                reported_uncertainty: 1e-4,
            })
            .collect(),
    };
    // Proposal D -> IndistinguishableDefer => ReturnBudget
    let pd_ret = ProposalDPremises {
        step_statuses: [
            (EscalationStep::RungKPlus1, StepStatus::Available),
            (EscalationStep::CrossRepresentation, StepStatus::Available),
            (EscalationStep::DeltaPerturbation, StepStatus::Available),
            (EscalationStep::IndependentEstimator, StepStatus::Available),
        ],
        study: Some(EndpointStudy {
            preregistration_ref: "PREREG-RET".into(),
            endpoint_sample_count: 100,
            endpoint_catches: 5,
            random_sample_count: 100,
            random_catches: 5,
            p_value: 0.50,
        }),
    };
    // Proposal B -> Defer (100% unreconciled failure rate > 10%, gate refused cleanly)
    let pb_defer = vec![ExplanationCase {
        case_id: "bad-1".into(),
        observed_qoi: 10.0,
        attributed_channels: vec![1.0],
        tolerance: 1e-4,
        honesty_gate_passed: false,
        narrative_emitted: false,
    }];

    for entry in &mut mixed.entries {
        match entry.proposal {
            HorizonProposalId::Proposal11 => {
                entry.payload = TriggerReceiptPayload::Trigger11(mint_trigger_11_receipt(None));
                entry.kill_criterion_tripped = true;
            }
            HorizonProposalId::ProposalC => {
                entry.payload = TriggerReceiptPayload::TriggerC(mint_trigger_c_receipt(None));
            }
            HorizonProposalId::ProposalA => {
                entry.payload =
                    TriggerReceiptPayload::TriggerA(mint_trigger_a_receipt(Some(&pa_low)));
            }
            HorizonProposalId::Proposal4 => {
                entry.payload = TriggerReceiptPayload::Trigger4(population_disposition(&p4_inst));
            }
            HorizonProposalId::Proposal13b => {
                entry.payload =
                    TriggerReceiptPayload::Trigger13b(mint_trigger_13b_receipt(Some(&p13b_low)));
            }
            HorizonProposalId::ProposalB => {
                entry.payload = TriggerReceiptPayload::TriggerB(mint_trigger_b_receipt(
                    OperatorMode::AgentOperator,
                    Some(&pb_defer),
                ));
            }
            HorizonProposalId::ProposalD => {
                entry.payload = TriggerReceiptPayload::TriggerD(mint_trigger_d_receipt(
                    OperatorMode::AgentOperator,
                    Some(&pd_ret),
                ));
            }
        }
    }

    let mixed_cand = adjudicate_quarterly_horizon(&mixed).expect("mixed snapshot passes");
    assert_eq!(
        mixed_cand.disposition_for(HorizonProposalId::Proposal11),
        Some(QuarterlyDisposition::Kill)
    );
    assert_eq!(
        mixed_cand.disposition_for(HorizonProposalId::ProposalC),
        Some(QuarterlyDisposition::NoData)
    );
    assert_eq!(
        mixed_cand.disposition_for(HorizonProposalId::ProposalA),
        Some(QuarterlyDisposition::ParkCertification)
    );
    assert_eq!(
        mixed_cand.disposition_for(HorizonProposalId::Proposal4),
        Some(QuarterlyDisposition::InstrumentOnly)
    );
    assert_eq!(
        mixed_cand.disposition_for(HorizonProposalId::Proposal13b),
        Some(QuarterlyDisposition::DetectionOnly)
    );
    assert_eq!(
        mixed_cand.disposition_for(HorizonProposalId::ProposalB),
        Some(QuarterlyDisposition::Defer)
    );
    assert_eq!(
        mixed_cand.disposition_for(HorizonProposalId::ProposalD),
        Some(QuarterlyDisposition::ReturnBudget)
    );
}

#[test]
fn missing_duplicate_stale_conflicting_and_forged_receipts_refuse() {
    // 1. Missing one trigger refuses
    let mut missing = current_honest_quarterly_snapshot("2026-Q4", NOW_EPOCH);
    missing.entries.pop();
    assert_eq!(
        adjudicate_quarterly_horizon(&missing),
        Err(QuarterlyAdjudicationRefusal::MissingTrigger {
            proposal: HorizonProposalId::ProposalD
        })
    );

    // 2. Duplicate trigger refuses
    let mut dup = current_honest_quarterly_snapshot("2026-Q4", NOW_EPOCH);
    let first = dup.entries[0].clone();
    dup.entries.push(first);
    assert_eq!(
        adjudicate_quarterly_horizon(&dup),
        Err(QuarterlyAdjudicationRefusal::DuplicateTrigger {
            proposal: HorizonProposalId::Proposal11
        })
    );

    // 3. Stale trigger receipt refuses (1 second past valid_until)
    let mut stale = current_honest_quarterly_snapshot("2026-Q4", NOW_EPOCH);
    stale.entries[2].valid_until_epoch_secs = NOW_EPOCH - 1;
    stale.entries[2].observed_epoch_secs = NOW_EPOCH - 10;
    assert!(matches!(
        adjudicate_quarterly_horizon(&stale),
        Err(QuarterlyAdjudicationRefusal::StaleTriggerReceipt {
            proposal: HorizonProposalId::ProposalA,
            ..
        })
    ));

    // 4. Conflicting operator mode between snapshot and Trigger B refuses
    let mut conflict = current_honest_quarterly_snapshot("2026-Q4", NOW_EPOCH);
    if let Some(entry_b) = conflict
        .entries
        .iter_mut()
        .find(|e| e.proposal == HorizonProposalId::ProposalB)
    {
        entry_b.payload = TriggerReceiptPayload::TriggerB(mint_trigger_b_receipt(
            OperatorMode::AgentOperator,
            None,
        ));
    }
    assert!(matches!(
        adjudicate_quarterly_horizon(&conflict),
        Err(QuarterlyAdjudicationRefusal::ConflictingOperatorMode {
            proposal: HorizonProposalId::ProposalB,
            ..
        })
    ));

    // 5. Forged Activate on Trigger 13b with prevalence < 0.15 refuses
    let mut forged = agent_all_activate_snapshot();
    if let Some(e13) = forged
        .entries
        .iter_mut()
        .find(|e| e.proposal == HorizonProposalId::Proposal13b)
    {
        if let TriggerReceiptPayload::Trigger13b(ref mut r) = e13.payload {
            r.prevalence = 0.1499;
        }
    }
    assert!(matches!(
        adjudicate_quarterly_horizon(&forged),
        Err(QuarterlyAdjudicationRefusal::PayloadInvariantViolation {
            proposal: HorizonProposalId::Proposal13b,
            ..
        })
    ));

    // 6. Ungoverned AgentOperator transition refuses
    let mut ungov = agent_all_activate_snapshot();
    ungov.operator_transition_governed = false;
    assert_eq!(
        adjudicate_quarterly_horizon(&ungov),
        Err(QuarterlyAdjudicationRefusal::UngovernedAgentOperatorMode)
    );
}

#[test]
fn mutation_tests_kill_every_trigger_field_and_dependency_guard() {
    let limits = QuarterlyLimits::default();

    // 1. Snapshot header guard (zero snapshot_root)
    let mut s = current_honest_quarterly_snapshot("2026-Q4", NOW_EPOCH);
    s.snapshot_root = zero_hash();
    assert!(adjudicate_quarterly_horizon(&s).is_err());
    let mut m = QuarterlyCheckMask::ALL;
    m.check_snapshot_header = false;
    assert!(
        adjudicate_quarterly_horizon_with_controls(&s, limits, NOW_EPOCH, m, &mut || true).is_ok()
    );

    // 2. Exact-seven-set guard (missing trigger)
    let mut s = current_honest_quarterly_snapshot("2026-Q4", NOW_EPOCH);
    s.entries.pop();
    assert!(adjudicate_quarterly_horizon(&s).is_err());
    let mut m = QuarterlyCheckMask::ALL;
    m.check_exact_seven_set = false;
    assert!(
        adjudicate_quarterly_horizon_with_controls(&s, limits, NOW_EPOCH, m, &mut || true).is_ok()
    );

    // 3. Child bead binding guard
    let mut s = current_honest_quarterly_snapshot("2026-Q4", NOW_EPOCH);
    s.entries[0].child_bead_id = "wrong-bead".into();
    assert!(adjudicate_quarterly_horizon(&s).is_err());
    let mut m = QuarterlyCheckMask::ALL;
    m.check_child_bead_binding = false;
    assert!(
        adjudicate_quarterly_horizon_with_controls(&s, limits, NOW_EPOCH, m, &mut || true).is_ok()
    );

    // 4. Source population guard
    let mut s = current_honest_quarterly_snapshot("2026-Q4", NOW_EPOCH);
    s.entries[0].source_population_id = "   ".into();
    assert!(adjudicate_quarterly_horizon(&s).is_err());
    let mut m = QuarterlyCheckMask::ALL;
    m.check_source_population = false;
    assert!(
        adjudicate_quarterly_horizon_with_controls(&s, limits, NOW_EPOCH, m, &mut || true).is_ok()
    );

    // 5. Validity interval guard
    let mut s = current_honest_quarterly_snapshot("2026-Q4", NOW_EPOCH);
    s.entries[0].valid_until_epoch_secs = NOW_EPOCH - 1;
    assert!(adjudicate_quarterly_horizon(&s).is_err());
    let mut m = QuarterlyCheckMask::ALL;
    m.check_validity_interval = false;
    assert!(
        adjudicate_quarterly_horizon_with_controls(&s, limits, NOW_EPOCH, m, &mut || true).is_ok()
    );

    // 6. Threshold & budget guard
    let mut s = current_honest_quarterly_snapshot("2026-Q4", NOW_EPOCH);
    s.entries[0].budget_ceiling_units = 0;
    assert!(adjudicate_quarterly_horizon(&s).is_err());
    let mut m = QuarterlyCheckMask::ALL;
    m.check_threshold_and_budget = false;
    assert!(
        adjudicate_quarterly_horizon_with_controls(&s, limits, NOW_EPOCH, m, &mut || true).is_ok()
    );

    // 7. Falsifier & fallback guard
    let mut s = current_honest_quarterly_snapshot("2026-Q4", NOW_EPOCH);
    s.entries[0].fallback_ref = "".into();
    assert!(adjudicate_quarterly_horizon(&s).is_err());
    let mut m = QuarterlyCheckMask::ALL;
    m.check_falsifier_and_fallback = false;
    assert!(
        adjudicate_quarterly_horizon_with_controls(&s, limits, NOW_EPOCH, m, &mut || true).is_ok()
    );

    // 8. Replay root guard
    let mut s = current_honest_quarterly_snapshot("2026-Q4", NOW_EPOCH);
    s.entries[0].replay_root = zero_hash();
    assert!(adjudicate_quarterly_horizon(&s).is_err());
    let mut m = QuarterlyCheckMask::ALL;
    m.check_replay_root = false;
    assert!(
        adjudicate_quarterly_horizon_with_controls(&s, limits, NOW_EPOCH, m, &mut || true).is_ok()
    );

    // 9. No-claim guard
    let mut s = current_honest_quarterly_snapshot("2026-Q4", NOW_EPOCH);
    s.entries[0].no_claim_statement = "".into();
    assert!(adjudicate_quarterly_horizon(&s).is_err());
    let mut m = QuarterlyCheckMask::ALL;
    m.check_no_claim = false;
    assert!(
        adjudicate_quarterly_horizon_with_controls(&s, limits, NOW_EPOCH, m, &mut || true).is_ok()
    );

    // 10. Operator-mode consistency guard
    let mut s = current_honest_quarterly_snapshot("2026-Q4", NOW_EPOCH);
    s.entries[5].payload =
        TriggerReceiptPayload::TriggerB(mint_trigger_b_receipt(OperatorMode::AgentOperator, None));
    assert!(adjudicate_quarterly_horizon(&s).is_err());
    let mut m = QuarterlyCheckMask::ALL;
    m.check_operator_mode_consistency = false;
    assert!(
        adjudicate_quarterly_horizon_with_controls(&s, limits, NOW_EPOCH, m, &mut || true).is_ok()
    );

    // 11. Payload invariants guard (forged Trigger 11 ratio = 1.0 on Activate)
    let mut s = agent_all_activate_snapshot();
    if let TriggerReceiptPayload::Trigger11(ref mut r) = s.entries[0].payload {
        r.uncertainty_ratio = 1.0;
    }
    assert!(adjudicate_quarterly_horizon(&s).is_err());
    let mut m = QuarterlyCheckMask::ALL;
    m.check_payload_invariants = false;
    assert!(
        adjudicate_quarterly_horizon_with_controls(&s, limits, NOW_EPOCH, m, &mut || true).is_ok()
    );
}

#[test]
fn cancellation_deadlines_caps_and_artifact_parser_faults_fail_closed() {
    let snap = current_honest_quarterly_snapshot("2026-Q4", NOW_EPOCH);

    // 1. Immediate cancellation
    let err = adjudicate_quarterly_horizon_with_controls(
        &snap,
        QuarterlyLimits::default(),
        NOW_EPOCH,
        QuarterlyCheckMask::ALL,
        &mut || false,
    )
    .expect_err("cancelled immediately");
    assert_eq!(
        err,
        QuarterlyAdjudicationRefusal::Cancelled { drained_entries: 0 }
    );

    // 2. Mid-join cancellation (allow preflight + 7 index checks + 3 adjudication steps, then cancel)
    let mut polls = 0usize;
    let err = adjudicate_quarterly_horizon_with_controls(
        &snap,
        QuarterlyLimits::default(),
        NOW_EPOCH,
        QuarterlyCheckMask::ALL,
        &mut || {
            polls += 1;
            polls <= 11
        },
    )
    .expect_err("cancelled mid-join");
    assert!(matches!(
        err,
        QuarterlyAdjudicationRefusal::Cancelled { drained_entries: 3 }
    ));

    // 3. Deadline exceeded
    let mut dead_limits = QuarterlyLimits::default();
    dead_limits.deadline_epoch_secs = NOW_EPOCH - 1;
    assert_eq!(
        adjudicate_quarterly_horizon_with_controls(
            &snap,
            dead_limits,
            NOW_EPOCH,
            QuarterlyCheckMask::ALL,
            &mut || true,
        ),
        Err(QuarterlyAdjudicationRefusal::DeadlineExceeded {
            now_epoch_secs: NOW_EPOCH,
            deadline_epoch_secs: NOW_EPOCH - 1,
        })
    );

    // 4. Tight JSONL byte cap refuses cleanly with zero partial authority
    let mut tiny_jsonl = QuarterlyLimits::default();
    tiny_jsonl.max_jsonl_bytes = 64;
    assert!(matches!(
        adjudicate_quarterly_horizon_with_controls(
            &snap,
            tiny_jsonl,
            NOW_EPOCH,
            QuarterlyCheckMask::ALL,
            &mut || true,
        ),
        Err(QuarterlyAdjudicationRefusal::CapExceeded {
            what: "jsonl_bytes",
            ..
        })
    ));

    // 5. Log line cap bounds audit_log strictly
    let mut tiny_log = QuarterlyLimits::default();
    tiny_log.max_log_lines = 2;
    let cand = adjudicate_quarterly_horizon_with_controls(
        &snap,
        tiny_log,
        NOW_EPOCH,
        QuarterlyCheckMask::ALL,
        &mut || true,
    )
    .expect("log cap truncates log cleanly without failing");
    assert_eq!(cand.audit_log.len(), 2);

    // 6. Artifact-only JSONL replay faults
    assert!(verify_quarterly_jsonl_artifact("", 4096).is_err());
    assert!(verify_quarterly_jsonl_artifact("not-json\n", 4096).is_err());
    let good_jsonl = cand.to_bounded_jsonl(16_384).expect("good jsonl");
    let tampered_broad = good_jsonl.replace(
        "\"broad_horizon_activated\":false",
        "\"broad_horizon_activated\":true",
    );
    assert!(verify_quarterly_jsonl_artifact(&tampered_broad, 16_384).is_err());
    let truncated_missing_summary: String =
        good_jsonl.lines().take(7).collect::<Vec<_>>().join("\n");
    assert!(verify_quarterly_jsonl_artifact(&truncated_missing_summary, 16_384).is_err());
}
