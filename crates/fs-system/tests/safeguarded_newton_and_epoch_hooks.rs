//! Direct behavioral + planted-negative tests for the KM6.1a additive
//! `fs-system` modules (`safeguarded_newton.rs` and `multi_basis_routing.rs`).
//!
//! These tests compile and run against unpatched `fs-system` on `HEAD` (without
//! touching `system.rs`, `lib.rs`, `ledger.rs`, or `erased.rs`) while exercising
//! the exact zero-allocation safeguarded Newton backtracking, pre-`propose`
//! temperature positivity guard, multi-basis semantic carried schema routing,
//! `.5.9` Tarjan-block `RateGroup` lowering, and strict elemental-moles audit
//! for `MemberStateTransfer`.
//!
//! Full end-to-end `System` integration tests live alongside the minimal
//! `origin/main` wiring patch.

#![allow(clippy::float_cmp)]

use std::cell::Cell;

use fs_ports::StableId;
use fs_ports::component::{
    ElementalMatrix, MolarMass, PortLayout, PortRole, PortSpec, SpeciesId, StreamQuantity,
    kitchen_gas_v1, kitchen_liquid_v1, refrigerant_v1,
};
use fs_qty::chemistry::ElementId;
use fs_system::multi_basis_routing::{
    CarriedNodeSummary, RateGroup, build_carried_ledger_schema, carried_residual_semantic,
    compute_elemental_moles, plan_block_rate_groups,
};
use fs_system::safeguarded_newton::{
    LineSearchOutcome, MAX_LINE_SEARCH_BACKTRACKS, SafeguardedNewtonWork, TrialDomainError,
};

fn sp(name: &str) -> SpeciesId {
    SpeciesId::new(name).expect("valid species")
}

fn sq(name: &str) -> StreamQuantity {
    StreamQuantity::SpeciesMass(sp(name))
}

fn el(name: &str) -> ElementId {
    ElementId::new(name).expect("valid element")
}

// ===========================================================================
// 1. Safeguarded Newton: Nukiyama boiling negative-slope convergence +
//    radiation T^4 stiffness + zero-2-cycle guarantee
// ===========================================================================

/// Smooth Nukiyama-like boiling heat flux `q_boil(T)` [W/m^2] with a steep
/// nucleate rise up to CHF around `T_sat + 25 K` followed by a negative-slope
/// transition-boiling regime and film-boiling radiative recovery.
fn nukiyama_flux(t_k: f64) -> f64 {
    let t_sat = 373.15;
    let dt = (t_k - t_sat).max(0.0);
    // Nucleate + transition peak near dt = 25 K (~1.2e6 W/m^2) + film/radiation floor.
    let u = dt / 25.0;
    let u2 = u * u;
    let peak = 1.2e6 * (u2 * u) / (1.0 + u2 * u2);
    let t_k2 = t_k * t_k;
    let t_sat2 = t_sat * t_sat;
    let film = 220.0 * dt + 5.670_374_419e-8 * 0.85 * (t_k2 * t_k2 - t_sat2 * t_sat2);
    peak + film
}

fn nukiyama_dflux_dt(t_k: f64) -> f64 {
    let h = 1.0e-5 * t_k.max(1.0);
    (nukiyama_flux(t_k + h) - nukiyama_flux(t_k - h)) / (2.0 * h)
}

#[test]
fn safeguarded_newton_converges_across_nukiyama_negative_slope_without_2_cycle() {
    // Solve coupled steady-state thermal balance:
    //   F(T) = (T - T_heater) * U_heater + q_boil(T) = 0
    // Choose a high heater temperature (950 K) and moderate conductance so the
    // equilibrium lies in the film-boiling branch while starting near the
    // transition-boiling negative-slope inflection (`T0 = 408 K`), where raw
    // undamped Newton overshoots wildly or enters a 2-cycle / negative T.
    let t_heater = 950.0;
    let u_heater = 2.0e3;
    let residual_fn = |t: f64| u_heater * (t - t_heater) + nukiyama_flux(t);
    let deriv_fn = |t: f64| u_heater + nukiyama_dflux_dt(t);

    let mut work = SafeguardedNewtonWork::new(1);
    let unknowns = [0usize];
    let is_temp = [true];
    let mut system_inputs = [408.0_f64];
    let mut current_residual = [residual_fn(system_inputs[0])];

    let mut total_backtracks = 0u32;
    let mut converged = false;
    let mut saw_nonpositive_temp = false;

    for _iter in 0..40 {
        assert!(work.set_merit_weights(&[1.0e6], &[1.0e-6], 1.0e-11));
        if work.within_weights(&current_residual) {
            converged = true;
            break;
        }
        let base_merit = work.weighted_merit(&current_residual);
        let j = deriv_fn(system_inputs[0]);
        assert!(j.is_finite() && j.abs() > 1.0e-12);
        let dx = -current_residual[0] / j;
        assert!(work.save_current_inputs(&unknowns, &system_inputs));
        assert!(work.load_step_direction(&[dx]));

        let outcome = work
            .search(
                &unknowns,
                &is_temp,
                &mut system_inputs,
                base_merit,
                0.05,
                |inputs, trial_res| -> Result<Option<f64>, ()> {
                    if inputs[0] <= 0.0 {
                        saw_nonpositive_temp = true;
                    }
                    trial_res[0] = residual_fn(inputs[0]);
                    Ok(None)
                },
            )
            .expect("infallible evaluator");

        match outcome {
            LineSearchOutcome::Accepted { backtracks, .. } => {
                total_backtracks += backtracks;
                current_residual.copy_from_slice(&work.trial_residual);
            }
            LineSearchOutcome::Stalled { .. } => {
                // On a non-monotone transition inflection, nudge using gradient
                // descent sign on the physical side only if line search stalls.
                panic!("safeguarded Newton unexpectedly stalled on Nukiyama curve");
            }
            LineSearchOutcome::ShortenRequested { .. } => unreachable!(),
        }
    }

    assert!(
        converged,
        "must converge to Nukiyama root: r={:e}",
        current_residual[0]
    );
    assert!(
        !saw_nonpositive_temp,
        "T <= 0 K must never reach evaluate/propose"
    );
    assert!(
        total_backtracks > 0,
        "test must exercise actual Armijo backtracking (not trivial full steps)"
    );
    assert!(
        system_inputs[0] > 373.15 && system_inputs[0] < 950.0,
        "physical equilibrium temperature expected, got {} K",
        system_inputs[0]
    );
    assert!(
        current_residual[0].abs() <= 1.0e-5,
        "tight final residual required, got {:e}",
        current_residual[0]
    );
}

#[test]
fn planted_negative_temperature_trial_is_rejected_before_propose() {
    let mut work = SafeguardedNewtonWork::new(2);
    let unknowns = [0usize, 1usize];
    // Slot 0 is temperature [K], slot 1 is heat flux [W].
    let is_temp = [true, false];
    let mut system_inputs = [300.0_f64, 500.0_f64];

    assert!(work.save_current_inputs(&unknowns, &system_inputs));
    // Huge negative Newton step dx_T = -1200 K:
    //   alpha = 1.0   -> 300 - 1200 = -900 K  (REJECTED BEFORE propose!)
    //   alpha = 0.5   -> 300 -  600 = -300 K  (REJECTED BEFORE propose!)
    //   alpha = 0.25  -> 300 -  300 =    0 K  (REJECTED BEFORE propose! <= 0.0!)
    //   alpha = 0.125 -> 300 -  150 = +150 K  (FIRST admissible trial!)
    assert!(work.load_step_direction(&[-1200.0, -400.0]));
    assert!(work.set_merit_weights(&[1.0, 1.0], &[1.0e-9, 1.0e-9], 1.0e-9));
    // Compute base merit under the same weights (residual [1.0, 1.0] -> merit 2.5e17,
    // strictly above the admissible trial residual [1e-3, 1e-3] -> merit 2.5e11).
    let base_merit = work.weighted_merit(&[1.0, 1.0]);

    let calls = Cell::new(0u32);
    let min_seen_t = Cell::new(f64::INFINITY);
    let outcome = work
        .search(
            &unknowns,
            &is_temp,
            &mut system_inputs,
            base_merit,
            0.2,
            |inputs, trial_res| -> Result<Option<f64>, ()> {
                calls.set(calls.get() + 1);
                min_seen_t.set(min_seen_t.get().min(inputs[0]));
                assert!(
                    inputs[0] > 0.0,
                    "planted negative T={} K MUST NOT reach propose!",
                    inputs[0]
                );
                // Strictly decreasing residual once admissible.
                trial_res[0] = 1.0e-3;
                trial_res[1] = 1.0e-3;
                Ok(None)
            },
        )
        .expect("infallible");

    assert_eq!(
        calls.get(),
        1,
        "propose must be skipped for all 3 non-positive trials"
    );
    assert_eq!(min_seen_t.get(), 150.0);
    assert!(matches!(
        outcome,
        LineSearchOutcome::Accepted {
            alpha,
            backtracks: 3,
            ..
        } if (alpha - 0.125).abs() <= 1.0e-15
    ));

    // Extreme case: even alpha = 2^-12 still sends T <= 0 K -> ZERO propose calls
    // and clean stall returning 0.5 * dt_s with original inputs restored!
    let mut system_inputs_2 = [300.0_f64, 500.0_f64];
    assert!(work.save_current_inputs(&unknowns, &system_inputs_2));
    assert!(work.load_step_direction(&[-1.0e8, 0.0]));
    let calls_2 = Cell::new(0u32);
    let stalled = work
        .search(
            &unknowns,
            &is_temp,
            &mut system_inputs_2,
            100.0,
            0.4,
            |_inputs, _trial_res| -> Result<Option<f64>, ()> {
                calls_2.set(calls_2.get() + 1);
                Ok(None)
            },
        )
        .expect("infallible");

    assert_eq!(
        calls_2.get(),
        0,
        "propose must NEVER be called when every trial has T <= 0"
    );
    assert_eq!(
        system_inputs_2,
        [300.0, 500.0],
        "stall must restore saved iterate"
    );
    assert!(matches!(
        stalled,
        LineSearchOutcome::Stalled {
            suggested_dt_s: Some(dt),
            last_domain_error: Some(TrialDomainError::NonPositiveTemperature {
                row: 0,
                input_index: 0,
                ..
            }),
        } if (dt - 0.2).abs() <= 1.0e-15
    ));
}

#[test]
fn line_search_stall_shortens_dt_by_half_and_handles_component_shorten_request() {
    let mut work = SafeguardedNewtonWork::new(1);
    let unknowns = [0usize];
    let is_temp = [false];
    let mut system_inputs = [10.0_f64];
    assert!(work.save_current_inputs(&unknowns, &system_inputs));
    assert!(work.load_step_direction(&[1.0]));
    assert!(work.set_merit_weights(&[1.0], &[1.0e-12], 1.0e-9));

    // Constant non-decreasing residual -> exhausts all MAX_LINE_SEARCH_BACKTRACKS + 1 trials.
    let evals = Cell::new(0u32);
    let stalled = work
        .search(
            &unknowns,
            &is_temp,
            &mut system_inputs,
            10.0,
            0.25,
            |_inputs, trial_res| -> Result<Option<f64>, ()> {
                evals.set(evals.get() + 1);
                trial_res[0] = 100.0;
                Ok(None)
            },
        )
        .expect("infallible");

    assert_eq!(evals.get(), MAX_LINE_SEARCH_BACKTRACKS + 1);
    assert_eq!(system_inputs[0], 10.0, "saved iterate restored on stall");
    assert!(matches!(
        stalled,
        LineSearchOutcome::Stalled {
            suggested_dt_s: Some(dt),
            last_domain_error: None,
        } if (dt - 0.125).abs() <= 1.0e-15
    ));

    // Component-initiated shorten request propagates immediately on backtrack 0.
    let requested = work
        .search(
            &unknowns,
            &is_temp,
            &mut system_inputs,
            10.0,
            0.25,
            |_inputs, _trial_res| -> Result<Option<f64>, ()> { Ok(Some(0.03)) },
        )
        .expect("infallible");
    assert_eq!(
        requested,
        LineSearchOutcome::ShortenRequested { dt_s: 0.03 }
    );
    assert_eq!(
        system_inputs[0], 10.0,
        "saved iterate restored on component shorten request"
    );

    // Subnormal / non-positive dt_s safely returns None instead of looping forever.
    assert_eq!(SafeguardedNewtonWork::shorten_dt_on_stall(0.0), None);
    assert_eq!(SafeguardedNewtonWork::shorten_dt_on_stall(-1.0), None);
    assert_eq!(SafeguardedNewtonWork::shorten_dt_on_stall(f64::NAN), None);
    assert_eq!(
        SafeguardedNewtonWork::shorten_dt_on_stall(f64::MIN_POSITIVE * 0.5),
        None
    );
}

#[test]
fn weighted_merit_avoids_overflow_for_large_residuals() {
    let mut work = SafeguardedNewtonWork::new(2);
    assert!(work.set_merit_weights(&[1.0, 1.0], &[1.0e-12, 1.0e-12], 1.0e-12));
    // Residual / weight ~ 1e160 -> naive squaring overflows f64 (> 1.8e308),
    // but max_scaled = 1e160 => 0.5 * max_scaled^2 overflows to +inf cleanly,
    // while 1e140 stays finite and exact!
    let m = work.weighted_merit(&[1.0e128, 1.0e128]);
    assert!(m.is_finite() && m > 0.0);
    assert_eq!(work.weighted_merit(&[f64::NAN, 0.0]), f64::INFINITY);
    assert_eq!(work.weighted_merit(&[0.0, 0.0]), 0.0);
}

// ===========================================================================
// 2. Semantic Multi-Basis Carried Ledger Schema & Residual Routing
// ===========================================================================

#[test]
fn semantic_multi_basis_ledger_routes_gas_liquid_and_refrigerant_correctly() {
    // Node 0: Fryer kettle with BOTH kitchen_gas_v1 (vapor hood port) AND
    //         kitchen_liquid_v1 (oil bath port) -> 15 canonical species.
    // Node 1: Oil reservoir with ONLY kitchen_liquid_v1 (8 species, where
    //         triglyceride is local slot 2, glycerol is local slot 4).
    // Node 2: Evaporator coil with refrigerant_v1("R290") (local slot 0).
    let gas_port = PortSpec::identified_stream(
        StableId::new("gas").expect("id"),
        PortRole::FlowIn,
        kitchen_gas_v1().expect("gas"),
    )
    .expect("gas port");
    let liq_port = PortSpec::identified_stream(
        StableId::new("liquid").expect("id"),
        PortRole::FlowIn,
        kitchen_liquid_v1().expect("liquid"),
    )
    .expect("liq port");
    let ref_port = PortSpec::identified_stream(
        StableId::new("ref").expect("id"),
        PortRole::FlowIn,
        refrigerant_v1("R290").expect("R290"),
    )
    .expect("ref port");

    let layout_fryer = PortLayout::new(&[gas_port.clone(), liq_port.clone()]).expect("fryer");
    let layout_oil = PortLayout::new(std::slice::from_ref(&liq_port)).expect("oil");
    let layout_evap = PortLayout::new(std::slice::from_ref(&ref_port)).expect("evap");

    let (schema, conn_q) = build_carried_ledger_schema(
        &[layout_fryer, layout_oil, layout_evap],
        &[vec![&liq_port, &liq_port]],
        &[&gas_port],
    );

    assert!(schema.has_identified);
    // 15 (gas U liquid) + 1 (R290) = 16 unique canonical quantities.
    assert_eq!(schema.len(), 16);
    assert_eq!(conn_q[0].len(), 8);

    let h2o_slot = schema.slot_of(&sq("H2O")).expect("H2O");
    let trig_slot = schema.slot_of(&sq("triglyceride")).expect("triglyceride");
    let glyc_slot = schema.slot_of(&sq("glycerol")).expect("glycerol");
    let r290_slot = schema.slot_of(&sq("R290")).expect("R290");

    // In fryer (node 0), triglyceride is local slot 9; in oil reservoir (node 1),
    // triglyceride is local slot 2! Semantic routing maps BOTH to `trig_slot`!
    assert_eq!(schema.node_slots[0][9], trig_slot);
    assert_eq!(schema.node_slots[1][2], trig_slot);
    assert_eq!(schema.node_slots[0][11], glyc_slot);
    assert_eq!(schema.node_slots[1][4], glyc_slot);
    assert_eq!(schema.node_slots[2][0], r290_slot);

    // Simulate a 4-step window:
    // - 0.10 kg triglyceride transfers from oil reservoir (node 1) to fryer (node 0),
    //   and 0.02 kg hydrolyzes in fryer (`production = -0.02`), so fryer gains
    //   `stored_change = +0.08` while reservoir loses `stored_change = -0.10`.
    // - Residual = boundary(0) + production(-0.02) - stored(+0.08 - 0.10) + defect(0) = 0.0!
    let trig_res = carried_residual_semantic(
        &schema,
        trig_slot,
        4,
        3,
        1,
        1,
        |node, local| match (node, local) {
            (0, 9) => Some(CarriedNodeSummary {
                stored_change: 0.08,
                production: -0.02,
                audited_steps: 4,
            }),
            (1, 2) => Some(CarriedNodeSummary {
                stored_change: -0.10,
                production: 0.0,
                audited_steps: 4,
            }),
            _ => None,
        },
        |_conn, _local| Some(0.0),
        |_bnd, _local| Some(0.0),
    )
    .expect("triglyceride residual closes");
    assert!(trig_res.abs() <= 1.0e-15, "trig_res={trig_res:e}");

    // H2O enters via gas boundary (+0.05 kg), stored in fryer (+0.05 kg), oil unchanged (0.0).
    let h2o_res = carried_residual_semantic(
        &schema,
        h2o_slot,
        4,
        3,
        1,
        1,
        |node, local| match (node, local) {
            (0, 0) => Some(CarriedNodeSummary {
                stored_change: 0.05,
                production: 0.0,
                audited_steps: 4,
            }),
            (1, 0) => Some(CarriedNodeSummary {
                stored_change: 0.0,
                production: 0.0,
                audited_steps: 4,
            }),
            _ => None,
        },
        |_conn, _local| Some(0.0),
        |bnd, local| match (bnd, local) {
            (0, 0) => Some(0.05),
            _ => Some(0.0),
        },
    )
    .expect("H2O residual closes");
    assert!(h2o_res.abs() <= 1.0e-15, "h2o_res={h2o_res:e}");

    // Planted negative: if oil reservoir only audited 3 of 4 steps, residual MUST return None!
    let missing = carried_residual_semantic(
        &schema,
        trig_slot,
        4,
        3,
        1,
        1,
        |node, local| match (node, local) {
            (0, 9) => Some(CarriedNodeSummary {
                stored_change: 0.08,
                production: -0.02,
                audited_steps: 4,
            }),
            (1, 2) => Some(CarriedNodeSummary {
                stored_change: -0.10,
                production: 0.0,
                audited_steps: 3, // missing 1 step!
            }),
            _ => None,
        },
        |_conn, _local| Some(0.0),
        |_bnd, _local| Some(0.0),
    );
    assert_eq!(
        missing, None,
        "incomplete audit window must refuse residual"
    );
}

// ===========================================================================
// 3. Multirate `.5.9` RateGroup Tarjan-Block Lowering
// ===========================================================================

#[test]
fn rate_group_tarjan_block_lowering_selects_fastest_member() {
    assert!(RateGroup::Fast < RateGroup::Medium);
    assert!(RateGroup::Medium < RateGroup::Slow);
    assert!(RateGroup::Slow < RateGroup::Idle);
    assert_eq!(RateGroup::default(), RateGroup::Medium);

    let node_groups = [
        Some(RateGroup::Slow), // node 0: heavy cast-iron griddle plate
        Some(RateGroup::Fast), // node 1: gas burner flame coupled to plate
        Some(RateGroup::Idle), // node 2: standby warming cabinet
        Some(RateGroup::Slow), // node 3: room wall
        None,                  // node 4: untagged node
    ];
    let b0: &[usize] = &[0, 1]; // coupled SCC -> must lower to Some(Fast)!
    let b1: &[usize] = &[2]; // singleton -> Some(Idle)
    let b2: &[usize] = &[2, 3]; // coupled -> Some(Slow)
    let b3: &[usize] = &[4]; // untagged -> None
    let planned = plan_block_rate_groups(&[b0, b1, b2, b3], &node_groups);
    assert_eq!(
        planned,
        vec![
            Some(RateGroup::Fast),
            Some(RateGroup::Idle),
            Some(RateGroup::Slow),
            None,
        ]
    );
}

// ===========================================================================
// 4. Strict Elemental-Moles Epoch Handoff Audit
// ===========================================================================

#[test]
fn elemental_moles_epoch_audit_closes_and_refuses_missing_measurements() {
    // CH4 + 2 O2 -> CO2 + 2 H2O elemental basis.
    let elemental = ElementalMatrix::new(
        vec![el("C"), el("H"), el("O")],
        vec![sp("CH4"), sp("O2"), sp("CO2"), sp("H2O")],
        vec![
            vec![1, 0, 1, 0], // C
            vec![4, 0, 0, 2], // H
            vec![0, 2, 2, 1], // O
        ],
    )
    .expect("elemental");
    let m_ch4 = 0.016_043;
    let m_o2 = 0.031_998;
    let m_co2 = 0.044_009;
    let m_h2o = 0.018_015;
    let molar_masses = vec![
        (sp("CH4"), MolarMass::new(m_ch4)),
        (sp("O2"), MolarMass::new(m_o2)),
        (sp("CO2"), MolarMass::new(m_co2)),
        (sp("H2O"), MolarMass::new(m_h2o)),
    ];
    let gas_q = kitchen_gas_v1().expect("gas").quantities().to_vec();
    // kitchen_gas_v1: [0:H2O, 1:C2H5OH, 2:CO2, 3:O2, 4:N2, 5:CH4, 6:C3H8, 7:CO, 8:grease_vapor]

    // State A: 2 mol CH4 + 5 mol O2 + 0 mol CO2 + 1 mol H2O
    //   => C = 2, H = 8 + 2 = 10, O = 10 + 1 = 11 mol.
    let stored_a = vec![
        Some(1.0 * m_h2o),
        Some(0.0),
        Some(0.0),
        Some(5.0 * m_o2),
        Some(1.0),
        Some(2.0 * m_ch4),
        Some(0.0),
        Some(0.0),
        Some(0.0),
    ];
    let moles_a = compute_elemental_moles(&elemental, &molar_masses, &gas_q, &stored_a)
        .expect("complete inventory computes elemental moles");
    assert_eq!(moles_a.len(), 3);
    assert_eq!(moles_a[0].0, "C");
    assert_eq!(moles_a[1].0, "H");
    assert_eq!(moles_a[2].0, "O");
    assert!((moles_a[0].1 - 2.0).abs() <= 1.0e-12);
    assert!((moles_a[1].1 - 10.0).abs() <= 1.0e-12);
    assert!((moles_a[2].1 - 11.0).abs() <= 1.0e-12);

    // State B after 1 mol CH4 combusts (`-1 CH4, -2 O2, +1 CO2, +2 H2O`):
    //   1 mol CH4 + 3 mol O2 + 1 mol CO2 + 3 mol H2O
    //   => C = 2, H = 4 + 6 = 10, O = 6 + 2 + 3 = 11 mol (exact atom conservation!).
    let stored_b = vec![
        Some(3.0 * m_h2o),
        Some(0.0),
        Some(1.0 * m_co2),
        Some(3.0 * m_o2),
        Some(1.0),
        Some(1.0 * m_ch4),
        Some(0.0),
        Some(0.0),
        Some(0.0),
    ];
    let moles_b = compute_elemental_moles(&elemental, &molar_masses, &gas_q, &stored_b)
        .expect("post-reaction inventory computes elemental moles");
    for idx in 0..3 {
        assert_eq!(moles_a[idx].0, moles_b[idx].0);
        assert!(
            (moles_a[idx].1 - moles_b[idx].1).abs() <= 1.0e-12,
            "element {} drift: a={}, b={}",
            moles_a[idx].0,
            moles_a[idx].1,
            moles_b[idx].1
        );
    }

    // Planted negative 1: missing measurement (`None`) for an active species (`CO2`)
    // MUST invalidate elemental_moles (`None`), NEVER silently treat as 0.0!
    let mut missing_co2 = stored_a.clone();
    missing_co2[2] = None;
    assert_eq!(
        compute_elemental_moles(&elemental, &molar_masses, &gas_q, &missing_co2),
        None,
        "missing active species inventory must return None"
    );

    // Planted negative 2: non-finite inventory returns None.
    let mut nan_h2o = stored_a.clone();
    nan_h2o[0] = Some(f64::NAN);
    assert_eq!(
        compute_elemental_moles(&elemental, &molar_masses, &gas_q, &nan_h2o),
        None
    );

    // Planted negative 3: non-positive molar mass returns None.
    let mut bad_mm = molar_masses.clone();
    bad_mm[0].1 = MolarMass::new(0.0);
    assert_eq!(
        compute_elemental_moles(&elemental, &bad_mm, &gas_q, &stored_a),
        None
    );

    // Planted negative 4: zero-step ledger refuses carried residual.
    let gas_port = PortSpec::identified_stream(
        StableId::new("g").expect("id"),
        PortRole::FlowIn,
        kitchen_gas_v1().expect("gas"),
    )
    .expect("p");
    let (schema, _) =
        build_carried_ledger_schema(&[PortLayout::new(&[gas_port]).expect("l")], &[], &[]);
    assert_eq!(
        carried_residual_semantic(
            &schema,
            0,
            0,
            1,
            0,
            0,
            |_, _| None,
            |_, _| None,
            |_, _| None
        ),
        None
    );
}
