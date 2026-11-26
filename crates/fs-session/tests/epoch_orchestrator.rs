//! Behavioral, conservation, and planted-negative tests for the L6
//! `EpochOrchestrator` and Conservative Open-Boundary State-Transfer Operator
//! (KM6.2 / `frankensim-kdt-root-pgmp3.7.3`).

#![allow(clippy::float_cmp)]

use std::collections::BTreeMap;

use fs_session::{
    ConservationQuantity, EpochBoundaryTrigger, EpochError, EpochLedger, EpochOrchestrator,
    EpochOrigin, EpochPlan, EpochSpec, EpochSystemBridge, EpochTransferReceipt, EpochTransition,
    MemberStateSnapshot, SplitPiece, StateTransferOp, verify_transfer,
};

fn elements(entries: &[(&str, f64)]) -> BTreeMap<String, f64> {
    entries.iter().map(|&(k, v)| (k.to_owned(), v)).collect()
}

fn encode_member_words(mass_kg: f64, energy_j: f64, entropy_j_k: f64, tag: u64) -> Vec<u64> {
    vec![
        tag,
        mass_kg.to_bits(),
        energy_j.to_bits(),
        entropy_j_k.to_bits(),
    ]
}

fn make_snapshot(
    node_id: &str,
    mass_kg: f64,
    energy_j: f64,
    entropy_j_k: f64,
    elems: BTreeMap<String, f64>,
    tag: u64,
) -> MemberStateSnapshot {
    MemberStateSnapshot {
        node_id: node_id.to_owned(),
        schema_version: 1,
        words: encode_member_words(mass_kg, energy_j, entropy_j_k, tag),
        mass_kg,
        energy_j,
        entropy_j_k,
        elements_mol: elems,
    }
}

/// Deterministic mock physics bridge simulating thermal evolution inside static
/// sealed epochs and applying exact (or fault-injected) state-transfer ops.
struct KitchenShiftBridge {
    active: Vec<MemberStateSnapshot>,
    origin: EpochOrigin,
    /// Optional fault injection during `prepare_transfer` for planted negatives.
    fault: TransferFault,
    /// Count of committed next epochs to verify fail-closed atomicity.
    commits: u64,
}

#[derive(Debug, Clone, Copy, Default)]
enum TransferFault {
    #[default]
    None,
    PhantomMassOnRelocate(f64),
    SkipFractureDebitOnSplit,
    SkipFrictionHeatOnSplit,
    CarbonLeakOnMerge(f64),
    NegativeEntropyOnMerge(f64),
    DropChildOnSplit,
    AddExtraUndeclaredNode,
    BackwardClock,
}

impl KitchenShiftBridge {
    fn new(initial_active: Vec<MemberStateSnapshot>, fault: TransferFault) -> Self {
        Self {
            active: initial_active,
            origin: EpochOrigin::zero(),
            fault,
            commits: 0,
        }
    }
}

impl EpochSystemBridge for KitchenShiftBridge {
    fn seal_initial_epoch(
        &mut self,
        _spec: &EpochSpec,
        origin: EpochOrigin,
    ) -> Result<Vec<MemberStateSnapshot>, EpochError> {
        self.origin = origin;
        Ok(self.active.clone())
    }

    fn advance_epoch(
        &mut self,
        epoch_index: u64,
        trigger: &EpochBoundaryTrigger,
    ) -> Result<EpochOrigin, EpochError> {
        if matches!(self.fault, TransferFault::BackwardClock) {
            return Ok(EpochOrigin::from_time_s(
                (self.origin.time_s() - 1.0).max(0.0),
                self.origin.steps.saturating_sub(1),
            )?);
        }

        let (dt_s, steps) = match trigger {
            EpochBoundaryTrigger::AtTime { target_time_s } => {
                let dt = (*target_time_s - self.origin.time_s()).max(0.0);
                (dt, ((dt * 10.0).round() as u64).max(1))
            }
            EpochBoundaryTrigger::AfterDuration { duration_s } => {
                (*duration_s, ((*duration_s * 10.0).round() as u64).max(1))
            }
            EpochBoundaryTrigger::AfterSteps { step_count } => {
                (*step_count as f64 * 0.1, *step_count)
            }
            EpochBoundaryTrigger::GuardPredicate { max_time_s, .. } => {
                // Simulate guard firing deterministically at 75% of max_time_s.
                let dt = 0.75 * *max_time_s;
                (dt, ((dt * 10.0).round() as u64).max(1))
            }
        };

        // Simulate deterministic thermal heating/cooling inside the static epoch
        // (preserving mass and elements strictly; changing energy & entropy via
        // station heating/cooling, which is inside-epoch physics rather than
        // boundary transfer).
        for member in &mut self.active {
            let delta_e = match epoch_index {
                0 => 180.0 * dt_s, // range sear heats steak + butter
                1 => 95.0 * dt_s,  // oven finish
                2 => -15.0 * dt_s, // cutting board slight resting loss
                3 => 45.0 * dt_s,  // wine deglaze reduction on burner
                _ => -5.0 * dt_s,  // pass heat-lamp holding
            };
            let t_eff = 360.0_f64;
            member.energy_j += delta_e;
            // Realistic entropy change + small positive irreversible dissipation.
            member.entropy_j_k += delta_e / t_eff + 0.02 * dt_s.abs();
            member.words = encode_member_words(
                member.mass_kg,
                member.energy_j,
                member.entropy_j_k,
                epoch_index + 100,
            );
        }

        self.origin = self.origin.advance(dt_s, steps)?;
        Ok(self.origin)
    }

    fn export_active_members(&self) -> Result<Vec<MemberStateSnapshot>, EpochError> {
        Ok(self.active.clone())
    }

    fn prepare_transfer(
        &self,
        _next_spec: &EpochSpec,
        _origin: EpochOrigin,
        ops: &[StateTransferOp],
        exported_old: &[MemberStateSnapshot],
    ) -> Result<Vec<MemberStateSnapshot>, EpochError> {
        let old_by_id: BTreeMap<&str, &MemberStateSnapshot> = exported_old
            .iter()
            .map(|s| (s.node_id.as_str(), s))
            .collect();
        let mut next = Vec::new();

        for (op_idx, op) in ops.iter().enumerate() {
            match op {
                StateTransferOp::CarryForward { old_node, new_node } => {
                    let old = old_by_id.get(old_node.as_str()).ok_or_else(|| {
                        EpochError::UnknownOldNode {
                            node_id: old_node.clone(),
                        }
                    })?;
                    let mut carried = (*old).clone();
                    carried.node_id = new_node.clone();
                    next.push(carried);
                }
                StateTransferOp::Relocate {
                    old_node, new_node, ..
                } => {
                    let old = old_by_id.get(old_node.as_str()).ok_or_else(|| {
                        EpochError::UnknownOldNode {
                            node_id: old_node.clone(),
                        }
                    })?;
                    let mut moved = (*old).clone();
                    moved.node_id = new_node.clone();
                    if let TransferFault::PhantomMassOnRelocate(leak) = self.fault {
                        moved.mass_kg += leak;
                    }
                    next.push(moved);
                }
                StateTransferOp::Split {
                    parent_node,
                    children,
                    fracture_work_j,
                    friction_heat_j,
                    plastic_work_j,
                    plastic_thermal_fraction_beta,
                    ..
                } => {
                    let parent = old_by_id.get(parent_node.as_str()).ok_or_else(|| {
                        EpochError::UnknownOldNode {
                            node_id: parent_node.clone(),
                        }
                    })?;
                    // Physical Atkins thermal enthalpy deposit: Q_fric + beta * W_plast.
                    let q_thermal = match self.fault {
                        TransferFault::SkipFractureDebitOnSplit => {
                            // Buggy model: dumps ALL mechanical work (including G_c*dA
                            // and (1-beta)*W_plast) into thermal enthalpy!
                            *fracture_work_j + *friction_heat_j + *plastic_work_j
                        }
                        TransferFault::SkipFrictionHeatOnSplit => {
                            // Buggy model: forgets Q_fric + beta*W_plast heating!
                            0.0
                        }
                        _ => *friction_heat_j + *plastic_thermal_fraction_beta * *plastic_work_j,
                    };
                    // Irreversible cutting entropy generation >= Q_thermal / T_cut.
                    let cut_entropy_gen = q_thermal / 340.0;
                    let count = if matches!(self.fault, TransferFault::DropChildOnSplit) {
                        children.len().saturating_sub(1)
                    } else {
                        children.len()
                    };
                    for piece in &children[..count] {
                        let f = piece.mass_fraction;
                        let elems: BTreeMap<String, f64> = parent
                            .elements_mol
                            .iter()
                            .map(|(k, &v)| (k.clone(), v * f))
                            .collect();
                        let m = parent.mass_kg * f;
                        let e = (parent.energy_j + q_thermal) * f;
                        let s = (parent.entropy_j_k + cut_entropy_gen) * f;
                        next.push(make_snapshot(
                            &piece.child_node,
                            m,
                            e,
                            s,
                            elems,
                            1000 + op_idx as u64,
                        ));
                    }
                }
                StateTransferOp::Merge {
                    source_nodes,
                    target_node,
                } => {
                    let mut m = 0.0;
                    let mut e = 0.0;
                    let mut s = 0.0;
                    let mut elems: BTreeMap<String, f64> = BTreeMap::new();
                    for src_id in source_nodes {
                        let src = old_by_id.get(src_id.as_str()).ok_or_else(|| {
                            EpochError::UnknownOldNode {
                                node_id: src_id.clone(),
                            }
                        })?;
                        m += src.mass_kg;
                        e += src.energy_j;
                        s += src.entropy_j_k;
                        for (k, &v) in &src.elements_mol {
                            *elems.entry(k.clone()).or_insert(0.0) += v;
                        }
                    }
                    // Mixing produces positive entropy of mixing (+0.35 J/K).
                    s += 0.35;
                    match self.fault {
                        TransferFault::CarbonLeakOnMerge(delta_c) => {
                            *elems.entry("C".to_owned()).or_insert(0.0) += delta_c;
                        }
                        TransferFault::NegativeEntropyOnMerge(drop_s) => {
                            s -= 0.35 + drop_s;
                        }
                        _ => {}
                    }
                    next.push(make_snapshot(
                        target_node,
                        m,
                        e,
                        s,
                        elems,
                        2000 + op_idx as u64,
                    ));
                }
                StateTransferOp::AdmitBatch {
                    new_node,
                    initial_mass_kg,
                    initial_energy_j,
                    initial_entropy_j_k,
                    initial_elements,
                } => {
                    next.push(make_snapshot(
                        new_node,
                        *initial_mass_kg,
                        *initial_energy_j,
                        *initial_entropy_j_k,
                        initial_elements.clone(),
                        3000 + op_idx as u64,
                    ));
                }
                StateTransferOp::RetireServed { .. } => {}
            }
        }

        if matches!(self.fault, TransferFault::AddExtraUndeclaredNode) {
            next.push(make_snapshot(
                "ghost_pan",
                0.5,
                1000.0,
                1.0,
                elements(&[("Fe", 8.95)]),
                9999,
            ));
        }

        Ok(next)
    }

    fn commit_next_epoch(
        &mut self,
        _next_spec: &EpochSpec,
        origin: EpochOrigin,
        verified_new: &[MemberStateSnapshot],
        _receipt: &EpochTransferReceipt,
    ) -> Result<(), EpochError> {
        self.origin = origin;
        self.active = verified_new.to_vec();
        self.commits += 1;
        Ok(())
    }
}

/// Build the full 5-epoch commercial kitchen shift plan:
/// - Genesis (Epoch 0): Admit raw steak (0.35 kg) + butter (0.04 kg) -> Sear on Range
/// - Transition 0 -> 1: Relocate seared steak to Oven; CarryForward browned butter fond on Range
/// - Transition 1 -> 2: Split steak into 3 slices with Atkins cutting work (`G_c*dA`, `Q_fric`, `W_plast`, `beta`); CarryForward fond
/// - Transition 2 -> 3: AdmitBatch red wine deglaze (0.12 kg); Merge fond + wine into pan sauce; CarryForward 3 steak slices
/// - Transition 3 -> 4: Merge 3 steak slices + pan sauce into plated entree on Pass
/// - Transition 4 -> 5: RetireServed finished entree to dining room (0 active nodes remaining)
fn build_five_epoch_kitchen_shift(
    tip_radius_m: f64,
    critical_tip_radius_m: f64,
) -> (Vec<MemberStateSnapshot>, EpochPlan) {
    let raw_steak = make_snapshot(
        "steak_raw",
        0.35,
        112_000.0,
        340.0,
        elements(&[
            ("C", 4.20),
            ("H", 38.50),
            ("O", 14.80),
            ("N", 0.95),
            ("Na", 0.015),
            ("Cl", 0.015),
        ]),
        1,
    );
    let butter = make_snapshot(
        "butter_pat",
        0.04,
        14_500.0,
        42.0,
        elements(&[
            ("C", 1.95),
            ("H", 4.10),
            ("O", 0.48),
            ("Na", 0.008),
            ("Cl", 0.008),
        ]),
        2,
    );
    let wine_elems = elements(&[("C", 0.52), ("H", 13.10), ("O", 6.15)]);

    let plan = EpochPlan {
        initial_origin: EpochOrigin::zero(),
        initial_epoch: EpochSpec::new("epoch-0-range-sear")
            .with_station("steak_raw", "range-burner-1")
            .with_station("butter_pat", "range-burner-1"),
        transitions: vec![
            // Boundary 0 -> 1: Relocate steak to oven, keep butter fond in pan.
            EpochTransition {
                trigger: EpochBoundaryTrigger::AfterDuration { duration_s: 180.0 },
                ops: vec![
                    StateTransferOp::Relocate {
                        old_node: "steak_raw".to_owned(),
                        new_node: "steak_oven".to_owned(),
                        from_station: "range-burner-1".to_owned(),
                        to_station: "combi-oven-1".to_owned(),
                    },
                    StateTransferOp::CarryForward {
                        old_node: "butter_pat".to_owned(),
                        new_node: "pan_fond".to_owned(),
                    },
                ],
                next_epoch: EpochSpec::new("epoch-1-oven-finish")
                    .with_station("steak_oven", "combi-oven-1")
                    .with_station("pan_fond", "range-burner-1"),
            },
            // Boundary 1 -> 2: Slice steak on board with Atkins (2004) cutting work split.
            EpochTransition {
                trigger: EpochBoundaryTrigger::GuardPredicate {
                    label: "core_temp_54C".to_owned(),
                    max_time_s: 240.0,
                },
                ops: vec![
                    StateTransferOp::Split {
                        parent_node: "steak_oven".to_owned(),
                        children: vec![
                            SplitPiece {
                                child_node: "slice_1".to_owned(),
                                mass_fraction: 0.35,
                                new_surface_area_m2: 0.0032,
                            },
                            SplitPiece {
                                child_node: "slice_2".to_owned(),
                                mass_fraction: 0.40,
                                new_surface_area_m2: 0.0064,
                            },
                            SplitPiece {
                                child_node: "slice_3".to_owned(),
                                mass_fraction: 0.25,
                                new_surface_area_m2: 0.0032,
                            },
                        ],
                        fracture_work_j: 3.20,
                        friction_heat_j: 11.50,
                        plastic_work_j: 4.80,
                        plastic_thermal_fraction_beta: 0.85,
                        tip_radius_m,
                        critical_tip_radius_m,
                    },
                    StateTransferOp::CarryForward {
                        old_node: "pan_fond".to_owned(),
                        new_node: "pan_fond_hold".to_owned(),
                    },
                ],
                next_epoch: EpochSpec::new("epoch-2-slice-rest")
                    .with_station("slice_1", "cutting-board")
                    .with_station("slice_2", "cutting-board")
                    .with_station("slice_3", "cutting-board")
                    .with_station("pan_fond_hold", "range-burner-1"),
            },
            // Boundary 2 -> 3: Admit red wine for deglazing, carry forward slices & fond.
            EpochTransition {
                trigger: EpochBoundaryTrigger::AfterSteps { step_count: 60 },
                ops: vec![
                    StateTransferOp::CarryForward {
                        old_node: "slice_1".to_owned(),
                        new_node: "slice_1_warm".to_owned(),
                    },
                    StateTransferOp::CarryForward {
                        old_node: "slice_2".to_owned(),
                        new_node: "slice_2_warm".to_owned(),
                    },
                    StateTransferOp::CarryForward {
                        old_node: "slice_3".to_owned(),
                        new_node: "slice_3_warm".to_owned(),
                    },
                    StateTransferOp::CarryForward {
                        old_node: "pan_fond_hold".to_owned(),
                        new_node: "pan_fond_pre_deglaze".to_owned(),
                    },
                    StateTransferOp::AdmitBatch {
                        new_node: "wine_deglaze".to_owned(),
                        initial_mass_kg: 0.12,
                        initial_energy_j: 38_400.0,
                        initial_entropy_j_k: 128.0,
                        initial_elements: wine_elems,
                    },
                ],
                next_epoch: EpochSpec::new("epoch-3-deglaze-admit")
                    .with_station("wine_deglaze", "range-burner-1")
                    .with_station("pan_fond_pre_deglaze", "range-burner-1"),
            },
            // Boundary 3 -> 4: Merge fond + wine -> pan sauce, merge slices + sauce -> plated dish.
            EpochTransition {
                trigger: EpochBoundaryTrigger::AfterDuration { duration_s: 90.0 },
                ops: vec![
                    StateTransferOp::Merge {
                        source_nodes: vec![
                            "pan_fond_pre_deglaze".to_owned(),
                            "wine_deglaze".to_owned(),
                        ],
                        target_node: "pan_sauce".to_owned(),
                    },
                    StateTransferOp::Merge {
                        source_nodes: vec![
                            "slice_1_warm".to_owned(),
                            "slice_2_warm".to_owned(),
                            "slice_3_warm".to_owned(),
                        ],
                        target_node: "sliced_steak_portion".to_owned(),
                    },
                ],
                next_epoch: EpochSpec::new("epoch-4-pass-hold")
                    .with_station("pan_sauce", "pass-heat-lamp")
                    .with_station("sliced_steak_portion", "pass-heat-lamp"),
            },
        ],
        final_trigger: Some(EpochBoundaryTrigger::AfterDuration { duration_s: 45.0 }),
    };

    (vec![raw_steak, butter], plan)
}

#[test]
fn five_epoch_kitchen_shift_conserves_mass_energy_elements_entropy_and_replays_bit_identically() {
    let run_once = || -> EpochLedger {
        // Sharp blade: tip_radius = 1.5 um < rho_crit = 12.0 um (not crushing).
        let (initial_members, plan) = build_five_epoch_kitchen_shift(1.5e-6, 12.0e-6);
        let bridge = KitchenShiftBridge::new(initial_members, TransferFault::None);
        let mut orchestrator =
            EpochOrchestrator::new(bridge, plan.initial_origin).expect("orchestrator");
        orchestrator
            .run_plan(&plan)
            .expect("5-epoch shift succeeds");

        // Now perform final open-boundary retirement (Epoch 4 -> served dining room)
        // using the exported active members from the pass.
        let exported_pass = orchestrator
            .bridge()
            .export_active_members()
            .expect("export pass");
        assert_eq!(exported_pass.len(), 2);
        let retire_ops: Vec<StateTransferOp> = exported_pass
            .iter()
            .map(|m| StateTransferOp::RetireServed {
                old_node: m.node_id.clone(),
                retired_mass_kg: m.mass_kg,
                retired_energy_j: m.energy_j,
                retired_entropy_j_k: m.entropy_j_k,
                retired_elements: m.elements_mol.clone(),
            })
            .collect();
        let final_origin = orchestrator.ledger().current_origin;
        let retire_receipt = verify_transfer(
            5,
            final_origin,
            orchestrator.ledger().latest_receipt_hash(),
            &retire_ops,
            &exported_pass,
            &[],
        )
        .expect("retire served closes open boundary");

        // Total retired mass must equal initial steak (0.35) + butter (0.04) + wine (0.12) = 0.51 kg!
        assert!((retire_receipt.mass_retired_kg - 0.51).abs() <= 1.0e-12);
        assert!(retire_receipt.mass_defect_kg.abs() <= 1.0e-12);
        assert!(retire_receipt.energy_defect_j.abs() <= 1.0e-10);
        for (sym, &defect) in &retire_receipt.elemental_defects_mol {
            assert!(
                defect.abs() <= 1.0e-12,
                "retirement elemental defect for {sym}: {defect:e}"
            );
        }
        assert!(retire_receipt.transfer_entropy_generated_j_k >= -1.0e-12);

        orchestrator.ledger().clone()
    };

    let ledger_a = run_once();
    let ledger_b = run_once();

    // Bitwise replay determinism across independent runs.
    assert_eq!(ledger_a, ledger_b);
    assert_eq!(ledger_a.chain_root, ledger_b.chain_root);
    assert_eq!(ledger_a.epochs.len(), 5);
    assert_eq!(ledger_a.receipts.len(), 4);
    ledger_a
        .verify_chain(EpochOrigin::zero())
        .expect("Merkle chain verifies cleanly");

    // Verify exact Atkins (2004) cutting work accounting on boundary 1 -> 2.
    let split_receipt = &ledger_a.receipts[1];
    assert_eq!(split_receipt.cutting_splits.len(), 1);
    let cut = &split_receipt.cutting_splits[0];
    // W_mech = 3.20 + 11.50 + 4.80 = 19.50 J
    // Q_thermal = 11.50 + 0.85 * 4.80 = 15.58 J
    // E_nonthermal = 3.20 + 0.15 * 4.80 = 3.92 J
    assert!((cut.total_mechanical_work_j - 19.50).abs() <= 1.0e-14);
    assert!((cut.thermal_enthalpy_deposit_j - 15.58).abs() <= 1.0e-14);
    assert!((cut.nonthermal_energy_debit_j - 3.92).abs() <= 1.0e-14);
    assert!(!cut.blunt_crushing_regime);
    assert!(!split_receipt.any_blunt_crushing_regime());

    // Global ledger bounds across all boundaries.
    assert!(ledger_a.max_abs_mass_defect_kg <= 1.0e-12);
    assert!(ledger_a.max_abs_energy_defect_j <= 1.0e-10);
    assert!(ledger_a.max_abs_elemental_defect_mol <= 1.0e-12);
    assert!(ledger_a.total_transfer_entropy_generated_j_k > 0.0);
    // Wall clock: 180 + 0.75*240 (=180) + 6.0 + 90 + 45 = 501.0 s.
    assert!((ledger_a.current_origin.time_s() - 501.0).abs() <= 1.0e-12);
}

#[test]
fn blunt_blade_triggers_atkins_crushing_regime_flag_in_receipt() {
    // Blunt blade: tip_radius = 28 um > rho_crit = 12 um -> crushing regime flagged!
    let (initial_members, plan) = build_five_epoch_kitchen_shift(28.0e-6, 12.0e-6);
    let bridge = KitchenShiftBridge::new(initial_members, TransferFault::None);
    let mut orchestrator =
        EpochOrchestrator::new(bridge, plan.initial_origin).expect("orchestrator");
    let ledger = orchestrator.run_plan(&plan).expect("blunt shift succeeds");

    let split_receipt = &ledger.receipts[1];
    assert!(split_receipt.any_blunt_crushing_regime());
    assert!(split_receipt.cutting_splits[0].blunt_crushing_regime);
}

#[test]
fn planted_negative_phantom_mass_on_relocate_fails_closed_without_committing() {
    let (initial_members, plan) = build_five_epoch_kitchen_shift(1.5e-6, 12.0e-6);
    let bridge = KitchenShiftBridge::new(
        initial_members,
        TransferFault::PhantomMassOnRelocate(1.0e-6),
    );
    let mut orchestrator =
        EpochOrchestrator::new(bridge, plan.initial_origin).expect("orchestrator");
    let err = orchestrator
        .run_plan(&plan)
        .expect_err("phantom mass on Relocate must fail closed");
    assert!(
        matches!(
            err,
            EpochError::ConservationViolation {
                epoch_index: 0,
                quantity: ConservationQuantity::Mass,
                ..
            }
        ),
        "unexpected error: {err}"
    );
    // Fail-closed atomicity: bridge never committed epoch 1 and ledger stayed empty!
    assert_eq!(orchestrator.bridge().commits, 0);
    assert!(orchestrator.ledger().receipts.is_empty());
}

#[test]
fn planted_negative_missing_fracture_debit_or_friction_heat_on_split_fails_closed() {
    // Case 1: missing G_c*dA + (1-beta)*W_plast non-thermal debit during Split.
    let (initial_members, plan) = build_five_epoch_kitchen_shift(1.5e-6, 12.0e-6);
    let bridge = KitchenShiftBridge::new(initial_members, TransferFault::SkipFractureDebitOnSplit);
    let mut orchestrator =
        EpochOrchestrator::new(bridge, plan.initial_origin).expect("orchestrator");
    let err = orchestrator
        .run_plan(&plan)
        .expect_err("missing G_c*dA debit must fail closed");
    assert!(
        matches!(
            err,
            EpochError::ConservationViolation {
                epoch_index: 1,
                quantity: ConservationQuantity::Energy,
                defect,
                ..
            } if (defect - 3.92).abs() <= 1.0e-10
        ),
        "unexpected error: {err}"
    );
    assert_eq!(orchestrator.bridge().commits, 1);

    // Case 2: missing Q_fric + beta*W_plast thermal deposit during Split.
    let (initial_members_2, plan_2) = build_five_epoch_kitchen_shift(1.5e-6, 12.0e-6);
    let bridge_2 =
        KitchenShiftBridge::new(initial_members_2, TransferFault::SkipFrictionHeatOnSplit);
    let mut orchestrator_2 =
        EpochOrchestrator::new(bridge_2, plan_2.initial_origin).expect("orchestrator");
    let err_2 = orchestrator_2
        .run_plan(&plan_2)
        .expect_err("missing friction heating deposit must fail closed");
    assert!(
        matches!(
            err_2,
            EpochError::ConservationViolation {
                epoch_index: 1,
                quantity: ConservationQuantity::Energy,
                defect,
                ..
            } if (defect + 15.58).abs() <= 1.0e-10
        ),
        "unexpected error: {err_2}"
    );
}

#[test]
fn planted_negative_elemental_imbalance_and_negative_entropy_on_merge_fail_closed() {
    // Elemental imbalance on Merge (+1e-4 mol C created out of thin air).
    let (initial_members, plan) = build_five_epoch_kitchen_shift(1.5e-6, 12.0e-6);
    let bridge = KitchenShiftBridge::new(initial_members, TransferFault::CarbonLeakOnMerge(1.0e-4));
    let mut orchestrator =
        EpochOrchestrator::new(bridge, plan.initial_origin).expect("orchestrator");
    let err = orchestrator
        .run_plan(&plan)
        .expect_err("elemental leak on Merge must fail closed");
    assert!(
        matches!(
            err,
            EpochError::ConservationViolation {
                epoch_index: 3,
                quantity: ConservationQuantity::Element { ref symbol },
                ..
            } if symbol == "C"
        ),
        "unexpected error: {err}"
    );

    // Second Law violation on Merge (Delta S < 0).
    let (initial_members_2, plan_2) = build_five_epoch_kitchen_shift(1.5e-6, 12.0e-6);
    let bridge_2 = KitchenShiftBridge::new(
        initial_members_2,
        TransferFault::NegativeEntropyOnMerge(0.05),
    );
    let mut orchestrator_2 =
        EpochOrchestrator::new(bridge_2, plan_2.initial_origin).expect("orchestrator");
    let err_2 = orchestrator_2
        .run_plan(&plan_2)
        .expect_err("negative entropy jump on Merge must fail closed");
    assert!(
        matches!(
            err_2,
            EpochError::ConservationViolation {
                epoch_index: 3,
                quantity: ConservationQuantity::Entropy,
                defect,
                ..
            } if defect < 0.0
        ),
        "unexpected error: {err_2}"
    );
}

#[test]
fn planted_negative_structural_node_errors_nan_inputs_and_non_monotonic_origin_fail_closed() {
    // 1. Missing child snapshot from bridge during Split.
    let (m1, p1) = build_five_epoch_kitchen_shift(1.5e-6, 12.0e-6);
    let mut o1 = EpochOrchestrator::new(
        KitchenShiftBridge::new(m1, TransferFault::DropChildOnSplit),
        p1.initial_origin,
    )
    .expect("o1");
    assert!(matches!(
        o1.run_plan(&p1),
        Err(EpochError::MissingNewNode { ref node_id }) if node_id == "slice_3"
    ));

    // 2. Undeclared extra node returned by bridge.
    let (m2, p2) = build_five_epoch_kitchen_shift(1.5e-6, 12.0e-6);
    let mut o2 = EpochOrchestrator::new(
        KitchenShiftBridge::new(m2, TransferFault::AddExtraUndeclaredNode),
        p2.initial_origin,
    )
    .expect("o2");
    assert!(matches!(
        o2.run_plan(&p2),
        Err(EpochError::UnexpectedNewNode { ref node_id }) if node_id == "ghost_pan"
    ));

    // 3. Backward clock returned by bridge.
    let (m3, mut p3) = build_five_epoch_kitchen_shift(1.5e-6, 12.0e-6);
    p3.initial_origin = EpochOrigin::from_time_s(10.0, 5).expect("origin");
    let mut o3 = EpochOrchestrator::new(
        KitchenShiftBridge::new(m3, TransferFault::BackwardClock),
        p3.initial_origin,
    )
    .expect("o3");
    assert!(matches!(
        o3.run_plan(&p3),
        Err(EpochError::NonMonotonicOrigin { .. })
    ));

    // 4. Dangling old node, duplicate old node, duplicate new node, NaN inputs via direct verify_transfer.
    let a = make_snapshot("a", 1.0, 100.0, 1.0, elements(&[("H", 2.0)]), 1);
    let b = make_snapshot("b", 1.0, 100.0, 1.0, elements(&[("H", 2.0)]), 2);
    let a_next = make_snapshot("a_next", 1.0, 100.0, 1.0, elements(&[("H", 2.0)]), 3);
    let zero_hash = fs_blake3::ContentHash([0_u8; 32]);

    // Dangling node `b`.
    let err_dangling = verify_transfer(
        0,
        EpochOrigin::zero(),
        zero_hash,
        &[StateTransferOp::CarryForward {
            old_node: "a".to_owned(),
            new_node: "a_next".to_owned(),
        }],
        &[a.clone(), b.clone()],
        &[a_next.clone()],
    )
    .expect_err("dangling old node must fail");
    assert!(matches!(
        err_dangling,
        EpochError::DanglingOldNode { ref node_id } if node_id == "b"
    ));

    // Duplicate consumption of `a`.
    let err_dup_old = verify_transfer(
        0,
        EpochOrigin::zero(),
        zero_hash,
        &[
            StateTransferOp::CarryForward {
                old_node: "a".to_owned(),
                new_node: "a_next".to_owned(),
            },
            StateTransferOp::CarryForward {
                old_node: "a".to_owned(),
                new_node: "b_next".to_owned(),
            },
        ],
        &[a.clone()],
        &[
            a_next.clone(),
            make_snapshot("b_next", 1.0, 100.0, 1.0, elements(&[("H", 2.0)]), 4),
        ],
    )
    .expect_err("duplicate old node must fail");
    assert!(matches!(
        err_dup_old,
        EpochError::DuplicateOldNode { ref node_id } if node_id == "a"
    ));

    // Duplicate target `a_next`.
    let err_dup_new = verify_transfer(
        0,
        EpochOrigin::zero(),
        zero_hash,
        &[
            StateTransferOp::CarryForward {
                old_node: "a".to_owned(),
                new_node: "a_next".to_owned(),
            },
            StateTransferOp::CarryForward {
                old_node: "b".to_owned(),
                new_node: "a_next".to_owned(),
            },
        ],
        &[a.clone(), b],
        &[a_next.clone()],
    )
    .expect_err("duplicate new node must fail");
    assert!(matches!(
        err_dup_new,
        EpochError::DuplicateNewNode { ref node_id } if node_id == "a_next"
    ));

    // NaN mass in snapshot fails closed.
    let mut bad_nan = a;
    bad_nan.mass_kg = f64::NAN;
    let err_nan = verify_transfer(
        0,
        EpochOrigin::zero(),
        zero_hash,
        &[StateTransferOp::CarryForward {
            old_node: "a".to_owned(),
            new_node: "a_next".to_owned(),
        }],
        &[bad_nan],
        &[a_next],
    )
    .expect_err("NaN mass must fail closed");
    assert!(matches!(err_nan, EpochError::InvalidInput { .. }));

    // Tampering with a recorded receipt breaks `verify_chain`.
    let (m4, p4) = build_five_epoch_kitchen_shift(1.5e-6, 12.0e-6);
    let mut o4 = EpochOrchestrator::new(
        KitchenShiftBridge::new(m4, TransferFault::None),
        p4.initial_origin,
    )
    .expect("o4");
    let clean_ledger = o4.run_plan(&p4).expect("clean run").clone();
    let mut tampered = clean_ledger.clone();
    tampered.receipts[1].cutting_nonthermal_debit_j += 0.01;
    assert!(matches!(
        tampered.verify_chain(EpochOrigin::zero()),
        Err(EpochError::ChainIntegrity { index: 1, .. })
    ));

    // Tampering with successor epoch entry digest breaks `verify_chain`.
    let mut tampered_entry = clean_ledger;
    tampered_entry.epochs[2].entry_state_digest = zero_hash;
    assert!(matches!(
        tampered_entry.verify_chain(EpochOrigin::zero()),
        Err(EpochError::ChainIntegrity { index: 2, .. })
    ));

    // Inflating retired_entropy_j_k on RetireServed to mask entropy loss must fail closed.
    let dish = make_snapshot("dish", 0.5, 50_000.0, 150.0, elements(&[("C", 1.0)]), 7);
    let err_retire_s = verify_transfer(
        0,
        EpochOrigin::zero(),
        zero_hash,
        &[StateTransferOp::RetireServed {
            old_node: "dish".to_owned(),
            retired_mass_kg: 0.5,
            retired_energy_j: 50_000.0,
            retired_entropy_j_k: 165.0, // overstated by +15 J/K!
            retired_elements: elements(&[("C", 1.0)]),
        }],
        &[dish],
        &[],
    )
    .expect_err("inflated retired_entropy_j_k must fail closed");
    assert!(matches!(
        err_retire_s,
        EpochError::ConservationViolation {
            quantity: ConservationQuantity::Entropy,
            ..
        }
    ));
}
