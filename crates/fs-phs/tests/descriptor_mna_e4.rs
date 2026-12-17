//! E4 descriptor MNA with structural index, PO-12 distributional impulse honesty,
//! certified diode/switch commutation, regularized Dirac pHS fallback, and ModeLedger replay
//! (`frankensim-ext-circuit-descriptor-mna-htfy`, `e4.descriptor_mna`).

use core::f64::consts::TAU;

use fs_math::det;
use fs_phs::circuit::descriptor_mna::{
    DaeStructuralIndex, DescriptorMnaError, ImpulsePolicy, IncidenceMatrix, MnaBranch,
    MnaBranchKind, MnaCircuitSpec, MnaState, ModeLedger, RegularizedSwitchParams, TransitionKind,
    advance_hybrid_diode_step, analyze_structural_index, analytic_series_rlc_step_response,
    export_regularized_dirac_phs, project_switch_transition, step_mna_implicit_midpoint,
    verify_consistent_initial_state,
};

fn build_series_rlc_spec(v_s: f64, r_ohm: f64, l_h: f64, c_f: f64) -> MnaCircuitSpec {
    // Nodes: 0 = GND, 1 = V_s+, 2 = after R, 3 = between L and C.
    MnaCircuitSpec {
        num_nodes: 4,
        branches: vec![
            MnaBranch {
                id: 0,
                pos_node: 1,
                neg_node: 0,
                kind: MnaBranchKind::VoltageSource { voltage_v: v_s },
            },
            MnaBranch {
                id: 1,
                pos_node: 1,
                neg_node: 2,
                kind: MnaBranchKind::Resistor { ohms: r_ohm },
            },
            MnaBranch {
                id: 2,
                pos_node: 2,
                neg_node: 3,
                kind: MnaBranchKind::Inductor { henries: l_h },
            },
            MnaBranch {
                id: 3,
                pos_node: 3,
                neg_node: 0,
                kind: MnaBranchKind::Capacitor { farads: c_f },
            },
        ],
        switch_count: 0,
    }
}

fn build_two_cap_switch_spec(c1: f64, c2: f64) -> MnaCircuitSpec {
    // Node 0 = GND, Node 1 = top of C1, Node 2 = top of C2; IdealSwitch 0 connects Node 1 to Node 2.
    MnaCircuitSpec {
        num_nodes: 3,
        branches: vec![
            MnaBranch {
                id: 0,
                pos_node: 1,
                neg_node: 0,
                kind: MnaBranchKind::Capacitor { farads: c1 },
            },
            MnaBranch {
                id: 1,
                pos_node: 2,
                neg_node: 0,
                kind: MnaBranchKind::Capacitor { farads: c2 },
            },
            MnaBranch {
                id: 2,
                pos_node: 1,
                neg_node: 2,
                kind: MnaBranchKind::IdealSwitch { switch_id: 0 },
            },
        ],
        switch_count: 1,
    }
}

fn build_two_inductor_cutset_spec(l1: f64, l2: f64) -> MnaCircuitSpec {
    // Node 0 = GND, Node 1 = midpoint between L1 and L2;
    // L1: 0 -> 1, L2: 1 -> 0, IdealSwitch 0 shunts Node 1 -> 0 (when closed, L1 & L2 are independent;
    // when switch 0 OPENS, Node 1 becomes a pure LI-cutset forcing i_L1 == i_L2!).
    MnaCircuitSpec {
        num_nodes: 2,
        branches: vec![
            MnaBranch {
                id: 0,
                pos_node: 0,
                neg_node: 1,
                kind: MnaBranchKind::Inductor { henries: l1 },
            },
            MnaBranch {
                id: 1,
                pos_node: 1,
                neg_node: 0,
                kind: MnaBranchKind::Inductor { henries: l2 },
            },
            MnaBranch {
                id: 2,
                pos_node: 1,
                neg_node: 0,
                kind: MnaBranchKind::IdealSwitch { switch_id: 0 },
            },
        ],
        switch_count: 1,
    }
}

#[test]
fn g0_kcl_kvl_tellegen_exactness_and_structural_index_refusals() {
    let spec = build_series_rlc_spec(24.0, 10.0, 1.0e-2, 1.0e-5);
    let inc = IncidenceMatrix::from_spec(&spec).unwrap();
    assert_eq!(inc.non_ground_nodes(), 3);
    assert_eq!(inc.branches(), 4);

    let idx = analyze_structural_index(&spec, &[]).unwrap();
    assert_eq!(idx.index, DaeStructuralIndex::Index1RegularDae);
    assert_eq!(idx.v_and_closed_sw_loops, 0);
    assert_eq!(idx.capacitor_v_loops, 0);
    assert_eq!(idx.inductor_i_cutsets, 0);
    assert_eq!(idx.mna_structural_rank, idx.mna_matrix_dim);

    let state = MnaState {
        v_c: vec![0.0],
        i_l: vec![0.0],
        switch_closed: vec![],
    };
    let step = step_mna_implicit_midpoint(&spec, &state, 1.0e-4, &mut || false).unwrap();
    assert!(step.tellegen.passive_orientation_declared);
    assert!(step.tellegen.kcl_linf_a < 1.0e-13, "KCL residual: {:e}", step.tellegen.kcl_linf_a);
    assert!(step.tellegen.kvl_linf_v < 1.0e-13, "KVL residual: {:e}", step.tellegen.kvl_linf_v);
    assert!(
        step.tellegen.tellegen_power_sum_w.abs() < 1.0e-13,
        "Tellegen v^T i defect: {:e}",
        step.tellegen.tellegen_power_sum_w
    );

    // Index-2 classification: two-cap closed switch -> cap_v_loops == 1; two-inductor open switch -> ind_i_cutsets == 1:
    let cap_idx = analyze_structural_index(&build_two_cap_switch_spec(20.0e-6, 30.0e-6), &[true]).unwrap();
    assert_eq!(
        cap_idx.index,
        DaeStructuralIndex::Index2Constrained {
            cap_v_loops: 1,
            ind_i_cutsets: 0
        }
    );
    let ind_idx = analyze_structural_index(&build_two_inductor_cutset_spec(2.0e-3, 3.0e-3), &[false]).unwrap();
    assert_eq!(
        ind_idx.index,
        DaeStructuralIndex::Index2Constrained {
            cap_v_loops: 0,
            ind_i_cutsets: 1
        }
    );

    // Singular topology 1: shorted parallel voltage sources (10 V vs 12 V) refused!
    let bad_v_loop = MnaCircuitSpec {
        num_nodes: 2,
        branches: vec![
            MnaBranch { id: 0, pos_node: 1, neg_node: 0, kind: MnaBranchKind::VoltageSource { voltage_v: 10.0 } },
            MnaBranch { id: 1, pos_node: 1, neg_node: 0, kind: MnaBranchKind::VoltageSource { voltage_v: 12.0 } },
        ],
        switch_count: 0,
    };
    let bad_idx = analyze_structural_index(&bad_v_loop, &[]).unwrap();
    assert_eq!(bad_idx.index, DaeStructuralIndex::SingularOrInconsistent);
    assert_eq!(bad_idx.v_and_closed_sw_loops, 1);
    assert!(matches!(
        step_mna_implicit_midpoint(
            &bad_v_loop,
            &MnaState { v_c: vec![], i_l: vec![], switch_closed: vec![] },
            1.0e-4,
            &mut || false,
        ),
        Err(DescriptorMnaError::SingularOrInconsistentTopology { .. })
    ));

    // Singular topology 2: open current-source cutset refused!
    let bad_i_cut = MnaCircuitSpec {
        num_nodes: 3,
        branches: vec![
            MnaBranch { id: 0, pos_node: 1, neg_node: 0, kind: MnaBranchKind::Resistor { ohms: 10.0 } },
            MnaBranch { id: 1, pos_node: 1, neg_node: 2, kind: MnaBranchKind::CurrentSource { current_a: 2.0 } },
        ],
        switch_count: 0,
    };
    let i_cut_idx = analyze_structural_index(&bad_i_cut, &[]).unwrap();
    assert_eq!(i_cut_idx.index, DaeStructuralIndex::SingularOrInconsistent);
    assert_eq!(i_cut_idx.open_i_source_cutsets, 1);

    // Inconsistent initial conditions: 12 V source across capacitor initialized to 5 V refused!
    let v_across_c = MnaCircuitSpec {
        num_nodes: 2,
        branches: vec![
            MnaBranch { id: 0, pos_node: 1, neg_node: 0, kind: MnaBranchKind::VoltageSource { voltage_v: 12.0 } },
            MnaBranch { id: 1, pos_node: 1, neg_node: 0, kind: MnaBranchKind::Capacitor { farads: 1.0e-6 } },
        ],
        switch_count: 0,
    };
    assert!(matches!(
        verify_consistent_initial_state(
            &v_across_c,
            &MnaState { v_c: vec![5.0], i_l: vec![], switch_closed: vec![] },
            1.0e-12,
        ),
        Err(DescriptorMnaError::InconsistentInitialConditions { residual, .. }) if (residual - 7.0).abs() < 1.0e-12
    ));
}

#[test]
fn g1_series_rlc_second_order_convergence_energy_closure_and_unit_rescaling() {
    let (v_s, r_ohm, l_h, c_f) = (24.0, 10.0, 1.0e-2, 1.0e-5);
    let spec = build_series_rlc_spec(v_s, r_ohm, l_h, c_f);
    let t_end = 2.0e-3;
    let (vc_exact, il_exact) = analytic_series_rlc_step_response(v_s, r_ohm, l_h, c_f, t_end);

    let mut errs = Vec::new();
    let mut max_ebal = 0.0_f64;
    for &steps in &[40usize, 80, 160] {
        let dt = t_end / (steps as f64);
        let mut st = MnaState {
            v_c: vec![0.0],
            i_l: vec![0.0],
            switch_closed: vec![],
        };
        for _ in 0..steps {
            let rec = step_mna_implicit_midpoint(&spec, &st, dt, &mut || false).unwrap();
            max_ebal = max_ebal.max(rec.energy_balance_defect_j.abs());
            assert!(rec.tellegen.tellegen_power_sum_w.abs() < 1.0e-12);
            st = rec.next_state;
        }
        let dv = st.v_c[0] - vc_exact;
        let di = st.i_l[0] - il_exact;
        let err = det::sqrt(dv * dv + di * di);
        errs.push(err);
    }
    let order1 = (errs[0] / errs[1]).log2();
    let order2 = (errs[1] / errs[2]).log2();
    assert!(
        (order1 - 2.0).abs() < 0.15 && (order2 - 2.0).abs() < 0.15,
        "series RLC implicit-midpoint must converge at order 2: orders=({order1:.3}, {order2:.3}), errs={errs:?}"
    );
    assert!(max_ebal < 1.0e-13, "RLC First-Law defect too large: {max_ebal:e}");

    // G3 unit-rescaling invariance (volts vs millivolts: 1e-3 scale):
    let spec_mv = build_series_rlc_spec(v_s * 1.0e-3, r_ohm, l_h, c_f);
    let rec_v = step_mna_implicit_midpoint(
        &spec,
        &MnaState { v_c: vec![0.0], i_l: vec![0.0], switch_closed: vec![] },
        1.0e-4,
        &mut || false,
    )
    .unwrap();
    let rec_mv = step_mna_implicit_midpoint(
        &spec_mv,
        &MnaState { v_c: vec![0.0], i_l: vec![0.0], switch_closed: vec![] },
        1.0e-4,
        &mut || false,
    )
    .unwrap();
    assert!((rec_mv.next_state.v_c[0] - 1.0e-3 * rec_v.next_state.v_c[0]).abs() < 1.0e-15);
    assert!((rec_mv.next_state.i_l[0] - 1.0e-3 * rec_v.next_state.i_l[0]).abs() < 1.0e-15);
    assert!((rec_mv.dissipated_j - 1.0e-6 * rec_v.dissipated_j).abs() < 1.0e-18);
}

#[test]
fn g1_po12_inconsistent_switch_distributional_impulse_vs_naive_and_regularized_dirac_limit() {
    // 1. Two-capacitor switch closure: C1 = 20 uF at 100 V, C2 = 30 uF at 0 V.
    let c1 = 20.0e-6;
    let c2 = 30.0e-6;
    let spec_c = build_two_cap_switch_spec(c1, c2);
    let rcpt = project_switch_transition(
        &spec_c,
        &[true],
        &[100.0, 0.0],
        &[],
        ImpulsePolicy::AdmitDistributionalWithReceipt,
        &mut || false,
    )
    .unwrap();
    assert_eq!(rcpt.kind, TransitionKind::DistributionalImpulse);
    // Naive continuity assumption (100 V, 0 V) violates post-switch KVL by 100 V!
    assert!((rcpt.naive_continuous_residual - 100.0).abs() < 1.0e-12);
    assert!(rcpt.post_switch_constraint_residual < 1.0e-13);

    // Exact post-switch voltage V+ = (C1*100 + C2*0)/(C1+C2) = 40.0 V; exact energy defect = -0.06 J!
    let v_plus_exact = (c1 * 100.0) / (c1 + c2);
    let defect_exact = -0.5 * (c1 * c2 / (c1 + c2)) * 100.0 * 100.0;
    let q_before = c1 * 100.0;
    let q_after = c1 * rcpt.post_v_c[0] + c2 * rcpt.post_v_c[1];
    assert!((rcpt.post_v_c[0] - v_plus_exact).abs() < 1.0e-12);
    assert!((rcpt.post_v_c[1] - v_plus_exact).abs() < 1.0e-12);
    assert!((q_after - q_before).abs() < 1.0e-15, "total cutset charge must be conserved");
    assert!(
        (rcpt.energy_defect_j - defect_exact).abs() < 1.0e-14,
        "impulse energy defect mismatch: got {}, expected {defect_exact}",
        rcpt.energy_defect_j
    );

    // ImpulsePolicy::RefuseImpulse strictly refuses the inconsistent closure:
    assert!(matches!(
        project_switch_transition(&spec_c, &[true], &[100.0, 0.0], &[], ImpulsePolicy::RefuseImpulse, &mut || false),
        Err(DescriptorMnaError::ImpulseRefused { energy_defect_j, .. })
            if (energy_defect_j - defect_exact).abs() < 1.0e-14
    ));

    // Production fallback + Dirac port-Hamiltonian export: with declared R_on = 1.0 Ohm,
    // fs_phs::circuit::CircuitDae dissipates the EXACT SAME 0.06 J smoothly into R_on
    // and converges to the EXACT SAME V+ = 40.0 V!
    let reg = RegularizedSwitchParams { r_on_ohm: 1.0, r_off_ohm: 1.0e9 };
    let (dae, ports) = export_regularized_dirac_phs(&spec_c, &[true], reg).unwrap();
    let mut x0 = vec![0.0; dae.system.state_dim()];
    x0[dae.charge_index[0]] = c1 * 100.0;
    x0[dae.charge_index[1]] = 0.0;
    let mut x = dae.consistent_initial_state(&x0, &ports).unwrap();
    let tau_rc = reg.r_on_ohm * (c1 * c2) / (c1 + c2); // 12 us
    let dt = tau_rc / 20.0;
    let mut total_r_diss = 0.0_f64;
    for _ in 0..400 {
        let (rec, audit) = dae.step_audited(&x, &ports, dt).unwrap();
        assert!(audit < 1.0e-10);
        total_r_diss += rec.dissipated;
        x = rec.x;
    }
    let v1_reg = x[dae.charge_index[0]] / c1;
    let v2_reg = x[dae.charge_index[1]] / c2;
    assert!((v1_reg - v_plus_exact).abs() < 1.0e-6 && (v2_reg - v_plus_exact).abs() < 1.0e-6);
    assert!(
        (total_r_diss - (-defect_exact)).abs() < 1.0e-6,
        "regularized R_on dissipation ({total_r_diss:.8}) must equal distributional |energy_defect| ({:.8})",
        -defect_exact
    );

    // 2. Dual inductive cutset opening: L1 = 2 mH at 10 A, L2 = 3 mH at 0 A -> I+ = 4.0 A, defect = -0.06 J!
    let (l1, l2) = (2.0e-3, 3.0e-3);
    let spec_l = build_two_inductor_cutset_spec(l1, l2);
    let rcpt_l = project_switch_transition(
        &spec_l,
        &[false],
        &[],
        &[10.0, 0.0],
        ImpulsePolicy::AdmitDistributionalWithReceipt,
        &mut || false,
    )
    .unwrap();
    assert_eq!(rcpt_l.kind, TransitionKind::DistributionalImpulse);
    let i_plus_exact = (l1 * 10.0) / (l1 + l2);
    let l_defect_exact = -0.5 * (l1 * l2 / (l1 + l2)) * 10.0 * 10.0;
    assert!((rcpt_l.post_i_l[0] - i_plus_exact).abs() < 1.0e-12);
    assert!((rcpt_l.post_i_l[1] - i_plus_exact).abs() < 1.0e-12);
    assert!((rcpt_l.energy_defect_j - l_defect_exact).abs() < 1.0e-14);

    // 3. Impulse-free consistent closure (both capacitors already at 50 V): zero impulse & zero defect!
    let rcpt_free = project_switch_transition(
        &spec_c,
        &[true],
        &[50.0, 50.0],
        &[],
        ImpulsePolicy::RefuseImpulse,
        &mut || false,
    )
    .unwrap();
    assert_eq!(rcpt_free.kind, TransitionKind::ImpulseFreeContinuous);
    assert_eq!(rcpt_free.energy_defect_j, 0.0);
}

#[test]
fn g1_hybrid_diode_rectifier_certified_commutation_mode_ledger_and_zeno_refusal() {
    // Half-wave AC rectifier with series source resistance R_s = 1 Ohm, IdealDiode, R_load = 20 Ohm, C = 100 uF:
    // Node 0 = GND, Node 1 = V_ac+, Node 2 = after R_s (diode anode), Node 3 = load/cap (diode cathode).
    let base_rect = |t_s: f64| -> Result<MnaCircuitSpec, DescriptorMnaError> {
        let v_ac = 20.0 * det::sin(TAU * 50.0 * t_s);
        Ok(MnaCircuitSpec {
            num_nodes: 4,
            branches: vec![
                MnaBranch { id: 0, pos_node: 1, neg_node: 0, kind: MnaBranchKind::VoltageSource { voltage_v: v_ac } },
                MnaBranch { id: 1, pos_node: 1, neg_node: 2, kind: MnaBranchKind::Resistor { ohms: 1.0 } },
                MnaBranch { id: 2, pos_node: 2, neg_node: 3, kind: MnaBranchKind::IdealDiode { switch_id: 0 } },
                MnaBranch { id: 3, pos_node: 3, neg_node: 0, kind: MnaBranchKind::Resistor { ohms: 20.0 } },
                MnaBranch { id: 4, pos_node: 3, neg_node: 0, kind: MnaBranchKind::Capacitor { farads: 100.0e-6 } },
            ],
            switch_count: 1,
        })
    };

    let run_rectifier = || -> (MnaState, ModeLedger, f64) {
        let mut st = MnaState {
            v_c: vec![5.0], // pre-charged cap so diode starts BLOCKING then turns ON then turns OFF!
            i_l: vec![],
            switch_closed: vec![false],
        };
        let mut ledger = ModeLedger::default();
        let dt = 2.5e-4; // 80 steps = 20 ms (1 full 50 Hz cycle)
        let mut max_ebal = 0.0_f64;
        for step_idx in 0..80 {
            let rec = advance_hybrid_diode_step(
                base_rect,
                &st,
                (step_idx as f64) * dt,
                dt,
                step_idx,
                ImpulsePolicy::AdmitDistributionalWithReceipt,
                &mut ledger,
                &mut || false,
            )
            .unwrap();
            max_ebal = max_ebal.max(rec.energy_balance_defect_j.abs());
            st = rec.next_state;
        }
        (st, ledger, max_ebal)
    };

    let (st1, led1, ebal1) = run_rectifier();
    let (st2, led2, _) = run_rectifier();
    // Must observe BOTH turn-on (false -> true) and turn-off (true -> false) certified events!
    assert!(
        led1.events.len() >= 2,
        "expected >= 2 diode commutations over 1 AC cycle, got {}",
        led1.events.len()
    );
    assert!(led1.events.iter().any(|e| !e.mode_before[0] && e.mode_after[0]));
    assert!(led1.events.iter().any(|e| e.mode_before[0] && !e.mode_after[0]));
    for ev in &led1.events {
        assert!(ev.event_time_certified);
        // PO-12 honesty: event-time certificate NEVER claims post-switch well-posedness by itself!
        assert!(!ev.event_time_certifies_post_switch_well_posedness);
        assert!(ev.event_time_bracket_s < 1.0e-12);
        assert_eq!(ev.impulse_receipt.kind, TransitionKind::ImpulseFreeContinuous);
    }
    assert!(ebal1 < 1.0e-11, "rectifier First-Law defect: {ebal1:e}");
    // Bit-exact deterministic ModeLedger & final state replay:
    assert_eq!(st1.v_c[0].to_bits(), st2.v_c[0].to_bits());
    assert_eq!(led1, led2);

    // Zeno / chatter adversarial fixture: an adversarial alternating voltage drive that flips sign
    // on every commutation (2 spec evaluations per zero-time commutation: spec_start + spec_evt)
    // triggers MAX_COMMUTATIONS_PER_STEP cleanly without mutating the ledger!
    let mut chatter_flip = 0usize;
    let zeno_spec = move |_t_s: f64| -> Result<MnaCircuitSpec, DescriptorMnaError> {
        let phase = (chatter_flip / 2) % 2;
        chatter_flip += 1;
        let v_chatter = if phase == 0 { 10.0 } else { -10.0 };
        Ok(MnaCircuitSpec {
            num_nodes: 3,
            branches: vec![
                MnaBranch { id: 0, pos_node: 1, neg_node: 0, kind: MnaBranchKind::VoltageSource { voltage_v: v_chatter } },
                MnaBranch { id: 1, pos_node: 1, neg_node: 2, kind: MnaBranchKind::IdealDiode { switch_id: 0 } },
                MnaBranch { id: 2, pos_node: 2, neg_node: 0, kind: MnaBranchKind::Resistor { ohms: 10.0 } },
            ],
            switch_count: 1,
        })
    };
    let mut zeno_ledger = ModeLedger::default();
    let zeno_res = advance_hybrid_diode_step(
        zeno_spec,
        &MnaState { v_c: vec![], i_l: vec![], switch_closed: vec![false] },
        0.0,
        1.0e-3,
        0,
        ImpulsePolicy::AdmitDistributionalWithReceipt,
        &mut zeno_ledger,
        &mut || false,
    );
    assert!(
        matches!(zeno_res, Err(DescriptorMnaError::ZenoOrChatterDetected { .. })),
        "excessive commutations within one step must trigger ZenoOrChatterDetected: got {zeno_res:?}"
    );
    assert!(
        zeno_ledger.events.is_empty(),
        "failed Zeno step must not leak partial events into ModeLedger"
    );

    // Physical high-frequency Zeno/chatter fixture (incommensurate 25.37 kHz cosine avoids
    // Nyquist aliasing at 0, dt/2, dt while producing >50 crossings in 1 ms > MAX_COMMUTATIONS_PER_STEP=32):
    let hf_spec = |t_s: f64| -> Result<MnaCircuitSpec, DescriptorMnaError> {
        let v_hf = 10.0 * det::cos(TAU * 25_370.0 * t_s);
        Ok(MnaCircuitSpec {
            num_nodes: 3,
            branches: vec![
                MnaBranch { id: 0, pos_node: 1, neg_node: 0, kind: MnaBranchKind::VoltageSource { voltage_v: v_hf } },
                MnaBranch { id: 1, pos_node: 1, neg_node: 2, kind: MnaBranchKind::IdealDiode { switch_id: 0 } },
                MnaBranch { id: 2, pos_node: 2, neg_node: 0, kind: MnaBranchKind::Resistor { ohms: 10.0 } },
            ],
            switch_count: 1,
        })
    };
    let mut hf_ledger = ModeLedger::default();
    let hf_res = advance_hybrid_diode_step(
        hf_spec,
        &MnaState { v_c: vec![], i_l: vec![], switch_closed: vec![false] },
        0.0,
        1.0e-3,
        0,
        ImpulsePolicy::AdmitDistributionalWithReceipt,
        &mut hf_ledger,
        &mut || false,
    );
    assert!(
        matches!(hf_res, Err(DescriptorMnaError::ZenoOrChatterDetected { .. })),
        "50 physical crossings in one step must trigger ZenoOrChatterDetected: got {hf_res:?}"
    );
    assert!(hf_ledger.events.is_empty());
}

#[test]
fn pass1_regressions_exact_second_half_crossing_stiff_lu_and_atomic_ledger() {
    // 1. Exact linear-ramp diode turn-on in the SECOND half of the step (t* = 0.73 * dt > t_mid):
    //    Previously missed completely (no end_probe) AND bisected to 2x t* (midpoint-guard bug)!
    let dt = 1.0e-3;
    let t_star_expected = 0.73 * dt;
    let ramp_spec = move |t_s: f64| -> Result<MnaCircuitSpec, DescriptorMnaError> {
        let v_ramp = 10.0 * (t_s / dt - 0.73);
        Ok(MnaCircuitSpec {
            num_nodes: 3,
            branches: vec![
                MnaBranch { id: 0, pos_node: 1, neg_node: 0, kind: MnaBranchKind::VoltageSource { voltage_v: v_ramp } },
                MnaBranch { id: 1, pos_node: 1, neg_node: 2, kind: MnaBranchKind::IdealDiode { switch_id: 0 } },
                MnaBranch { id: 2, pos_node: 2, neg_node: 0, kind: MnaBranchKind::Resistor { ohms: 10.0 } },
            ],
            switch_count: 1,
        })
    };
    let mut ramp_ledger = ModeLedger::default();
    let rec = advance_hybrid_diode_step(
        ramp_spec,
        &MnaState { v_c: vec![], i_l: vec![], switch_closed: vec![false] },
        0.0,
        dt,
        0,
        ImpulsePolicy::AdmitDistributionalWithReceipt,
        &mut ramp_ledger,
        &mut || false,
    )
    .unwrap();
    assert_eq!(ramp_ledger.events.len(), 1, "expected exactly 1 second-half turn-on event");
    let ev = &ramp_ledger.events[0];
    assert!(ev.event_time_certified);
    assert_eq!(ev.mode_before, vec![false]);
    assert_eq!(ev.mode_after, vec![true]);
    assert_eq!(rec.next_state.switch_closed, vec![true]);
    assert!(
        (ev.event_time_s - t_star_expected).abs() < 1.0e-11,
        "certified diode event time {:.12e} must match exact t*={t_star_expected:.12e}",
        ev.event_time_s
    );

    // 2. Stiff mixed-unit MNA circuit (2*C/dt = 2e14 mixed with dimensionless +/-1 voltage source row):
    //    Row-equilibrated scaled partial pivoting must solve cleanly without false singularity!
    let stiff_rc = MnaCircuitSpec {
        num_nodes: 3,
        branches: vec![
            MnaBranch { id: 0, pos_node: 1, neg_node: 0, kind: MnaBranchKind::VoltageSource { voltage_v: 12.0 } },
            MnaBranch { id: 1, pos_node: 1, neg_node: 2, kind: MnaBranchKind::Resistor { ohms: 1.0 } },
            MnaBranch { id: 2, pos_node: 2, neg_node: 0, kind: MnaBranchKind::Capacitor { farads: 1.0 } },
        ],
        switch_count: 0,
    };
    let stiff_step = step_mna_implicit_midpoint(
        &stiff_rc,
        &MnaState { v_c: vec![0.0], i_l: vec![], switch_closed: vec![] },
        1.0e-14,
        &mut || false,
    )
    .expect("row-equilibrated LU must solve stiff 2*C/dt=2e14 mixed-unit MNA cleanly");
    assert!(stiff_step.tellegen.tellegen_power_sum_w.abs() < 1.0e-10);
    assert!(stiff_step.energy_balance_defect_j.abs() < 1.0e-11);

    // 3. Cancellation mid-bisection must leave ModeLedger completely untouched (atomic per step):
    let mut cancel_ledger = ModeLedger::default();
    let mut polls = 0usize;
    let cancel_res = advance_hybrid_diode_step(
        ramp_spec,
        &MnaState { v_c: vec![], i_l: vec![], switch_closed: vec![false] },
        0.0,
        dt,
        0,
        ImpulsePolicy::AdmitDistributionalWithReceipt,
        &mut cancel_ledger,
        &mut || {
            polls += 1;
            polls >= 5
        },
    );
    assert_eq!(cancel_res, Err(DescriptorMnaError::Cancelled));
    assert!(cancel_ledger.events.is_empty());

    // 4. Pass-1 regression: dynamic capacitive circuit commuting early in a step (forcing adaptive
    //    multi-subwindow stepping after commutation) MUST keep First-Law energy_after_j current
    //    and exact across every sub-window (even at large t_start_s = 1000.0 s)!
    let cap_diode_spec = |t_s: f64| -> Result<MnaCircuitSpec, DescriptorMnaError> {
        let local_t = t_s - 1_000.0;
        let v_src = 20.0 * (local_t / 1.0e-3 - 0.05); // turns ON at local_t = 0.05 ms (early!)
        Ok(MnaCircuitSpec {
            num_nodes: 4,
            branches: vec![
                MnaBranch { id: 0, pos_node: 1, neg_node: 0, kind: MnaBranchKind::VoltageSource { voltage_v: v_src } },
                MnaBranch { id: 1, pos_node: 1, neg_node: 2, kind: MnaBranchKind::Resistor { ohms: 2.0 } },
                MnaBranch { id: 2, pos_node: 2, neg_node: 3, kind: MnaBranchKind::IdealDiode { switch_id: 0 } },
                MnaBranch { id: 3, pos_node: 3, neg_node: 0, kind: MnaBranchKind::Capacitor { farads: 50.0e-6 } },
                MnaBranch { id: 4, pos_node: 3, neg_node: 0, kind: MnaBranchKind::Resistor { ohms: 20.0 } },
            ],
            switch_count: 1,
        })
    };
    let mut cap_ledger = ModeLedger::default();
    let cap_rec = advance_hybrid_diode_step(
        cap_diode_spec,
        &MnaState { v_c: vec![0.0], i_l: vec![], switch_closed: vec![false] },
        1_000.0,
        1.0e-3,
        0,
        ImpulsePolicy::AdmitDistributionalWithReceipt,
        &mut cap_ledger,
        &mut || false,
    )
    .unwrap();
    assert_eq!(cap_ledger.events.len(), 1);
    let e_end_expected = 0.5 * 50.0e-6 * cap_rec.next_state.v_c[0] * cap_rec.next_state.v_c[0];
    assert!(
        (cap_rec.energy_after_j - e_end_expected).abs() < 1.0e-12,
        "multi-subwindow energy_after_j ({:.12e}) must match final stored cap energy ({e_end_expected:.12e})",
        cap_rec.energy_after_j
    );
    assert!(
        cap_rec.energy_balance_defect_j.abs() < 1.0e-11,
        "multi-subwindow First-Law defect too large: {:e}",
        cap_rec.energy_balance_defect_j
    );
}

#[test]
fn e4_descriptor_mna_end_to_end_gate() {
    // Positive journey: RLC G1 + PO-12 two-capacitor distributional impulse + regularized Dirac pHS
    // convergence + diode rectifier certified ModeLedger replay + 3/3 hostile twin refusals!
    let spec_rlc = build_series_rlc_spec(24.0, 10.0, 1.0e-2, 1.0e-5);
    let rlc_step = step_mna_implicit_midpoint(
        &spec_rlc,
        &MnaState { v_c: vec![0.0], i_l: vec![0.0], switch_closed: vec![] },
        5.0e-5,
        &mut || false,
    )
    .unwrap();
    assert!(rlc_step.tellegen.tellegen_power_sum_w.abs() < 1.0e-13);
    assert!(rlc_step.energy_balance_defect_j.abs() < 1.0e-13);

    let spec_c = build_two_cap_switch_spec(20.0e-6, 30.0e-6);
    let imp = project_switch_transition(
        &spec_c,
        &[true],
        &[100.0, 0.0],
        &[],
        ImpulsePolicy::AdmitDistributionalWithReceipt,
        &mut || false,
    )
    .unwrap();
    assert_eq!(imp.kind, TransitionKind::DistributionalImpulse);
    assert!((imp.post_v_c[0] - 40.0).abs() < 1.0e-12);
    assert!((imp.energy_defect_j + 0.06).abs() < 1.0e-14);

    // Deterministic replay check on impulse projection + RLC step:
    let imp2 = project_switch_transition(
        &spec_c,
        &[true],
        &[100.0, 0.0],
        &[],
        ImpulsePolicy::AdmitDistributionalWithReceipt,
        &mut || false,
    )
    .unwrap();
    let replay_exact = imp.post_v_c[0].to_bits() == imp2.post_v_c[0].to_bits()
        && imp.energy_defect_j.to_bits() == imp2.energy_defect_j.to_bits();
    assert!(replay_exact);

    // 3/3 hostile twin refusals:
    // H1: Shorted unequal voltage sources refused!
    let bad_v = MnaCircuitSpec {
        num_nodes: 2,
        branches: vec![
            MnaBranch { id: 0, pos_node: 1, neg_node: 0, kind: MnaBranchKind::VoltageSource { voltage_v: 5.0 } },
            MnaBranch { id: 1, pos_node: 1, neg_node: 0, kind: MnaBranchKind::VoltageSource { voltage_v: 12.0 } },
        ],
        switch_count: 0,
    };
    let h1 = matches!(
        project_switch_transition(&bad_v, &[], &[], &[], ImpulsePolicy::AdmitDistributionalWithReceipt, &mut || false),
        Err(DescriptorMnaError::SingularOrInconsistentTopology { .. })
    );
    // H2: ImpulsePolicy::RefuseImpulse refuses inconsistent switch closure!
    let h2 = matches!(
        project_switch_transition(&spec_c, &[true], &[100.0, 0.0], &[], ImpulsePolicy::RefuseImpulse, &mut || false),
        Err(DescriptorMnaError::ImpulseRefused { .. })
    );
    // H3: Inconsistent initial capacitor voltage across ideal voltage source refused!
    let v_cap = MnaCircuitSpec {
        num_nodes: 2,
        branches: vec![
            MnaBranch { id: 0, pos_node: 1, neg_node: 0, kind: MnaBranchKind::VoltageSource { voltage_v: 12.0 } },
            MnaBranch { id: 1, pos_node: 1, neg_node: 0, kind: MnaBranchKind::Capacitor { farads: 1.0e-6 } },
        ],
        switch_count: 0,
    };
    let h3 = matches!(
        verify_consistent_initial_state(&v_cap, &MnaState { v_c: vec![3.0], i_l: vec![], switch_closed: vec![] }, 1.0e-12),
        Err(DescriptorMnaError::InconsistentInitialConditions { .. })
    );
    assert!(h1 && h2 && h3);

    println!(
        "E4_DESCRIPTOR_MNA_OK case=e4.descriptor_mna seed=0 v_plus={:.4} impulse_defect_j={:.6} tellegen_w={:.3e} replay_exact={replay_exact} hostile_refused=3/3",
        imp.post_v_c[0], imp.energy_defect_j, rlc_step.tellegen.tellegen_power_sum_w
    );
}
