//! G0/G1/G2/G4: driver-located state guards, atomic mode/impact resets,
//! card-backed restitution with heat-port energy booking, phase fronts,
//! and electrical threshold switches on one shared kernel path.

#![allow(clippy::float_cmp, clippy::too_many_lines)]

use std::cell::Cell;
use std::rc::Rc;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_blake3::hash_bytes;
use fs_evidence::{Color, ValidityDomain};
use fs_exec::{Budget, CancelGate, Cancelled, Cx, ExecMode, StreamKey};
use fs_matdb::{
    ClaimSet, InterfaceSystemCard, InterpolationPolicy, MaterialStateId, PropertyClaim,
    PropertyKey, PropertyValue, Provenance, SurfaceSpec, SystemContext, UncertaintyModel,
};
use fs_ports::component::conformance::{Case, check_component, check_port_tangent, check_reset};
use fs_ports::component::{
    Class, Component, ContractViolation, GuardDirection, PortRole, PortSpec, Proposal, Receipt,
    ResetReceipt, audit_heat_impulse, audit_reset,
};
use fs_ports::{PortKind, StableId};
use fs_qty::Dims;
use fs_system::elements::{
    BouncingBody, BouncingState, Conductance, ElementError, FlowSource, HeatCapacity,
    PhaseChangeCell, PhaseChangeState, PhaseMode, SourceAccount, Storage, SwitchMode,
    ThresholdSwitch, ThresholdSwitchState, Waveform,
};
use fs_system::{
    EventSetConfig, HybridStepError, HybridStepStatus, RouteTemperature, SystemBuilder,
    SystemError, heat_sink,
};

fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        f(&Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 58,
                kernel_id: 508,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn event_config(tol_s: f64) -> EventSetConfig {
    EventSetConfig {
        time_tolerance_s: tol_s,
        max_bisections: 64,
    }
}

fn contact_card(restitution: f64, dims: Dims) -> InterfaceSystemCard {
    let provenance = Provenance {
        source: "synthetic contact restitution fixture for 3gc12.5.8".to_owned(),
        license: "CC0-1.0".to_owned(),
        artifact: Some(hash_bytes(b"synthetic-contact-restitution-v1")),
    };
    let mut claims = ClaimSet::new();
    claims
        .insert_claim(PropertyClaim {
            key: PropertyKey::new("restitution", dims),
            value: PropertyValue::Scalar {
                value: restitution,
                dims,
            },
            validity: ValidityDomain::unconstrained(),
            uncertainty: UncertaintyModel::Unstated,
            interpolation: InterpolationPolicy::ConstantWithinValidity,
            observations: Vec::new(),
            provenance,
        })
        .unwrap();
    let surface = |name: &str| SurfaceSpec {
        material: MaterialStateId {
            chemistry: name.to_owned(),
            phase: "solid".to_owned(),
            process: "fixture".to_owned(),
            revision: 0,
        },
        texture_frame: name.to_owned(),
    };
    InterfaceSystemCard::assemble(
        surface("steel-ball"),
        surface("anvil-plate"),
        SystemContext {
            medium: "air".to_owned(),
            third_body: None,
            environment: "lab".to_owned(),
            history: "unworn".to_owned(),
        },
        claims,
        Vec::new(),
    )
    .unwrap()
}

/// A retained smooth endpoint is observable before impact heat and reset
/// velocities are published, without exposing discarded bisection trials.
#[test]
fn hybrid_observation_precedes_reset_heat_and_observes_only_retained_steps() {
    let mut builder = SystemBuilder::new();
    let ball = builder
        .add_with_tangent(
            "ball",
            BouncingBody::new(1.0, 0.0, 0.5).unwrap(),
            BouncingState::new(0.5, -2.0),
        )
        .unwrap();
    let anvil = builder
        .add_with_tangent("anvil", HeatCapacity::new(2.0).unwrap(), 300.0)
        .unwrap();
    let motion = builder.port(ball, "p").unwrap();
    let heat = builder.port(ball, "heat").unwrap();
    let receiver = builder.port(anvil, "heat").unwrap();
    builder
        .boundary(motion, Box::new(|_, _, out| out[0] = 0.0))
        .unwrap();
    builder.bond(heat, receiver).unwrap();
    let mut system = builder.seal().unwrap();
    assert!(system.guess(heat, &[300.0]));

    with_cx(&CancelGate::new_clock_free(), |cx| {
        let calls = Cell::new(0);
        let (report, observation) = system
            .step_hybrid_observed(
                0.5,
                event_config(1.0e-12),
                |system, step| {
                    calls.set(calls.get() + 1);
                    (
                        system.time_s(),
                        step.dt_s,
                        system.state::<BouncingState>(ball).unwrap().velocity_m_s,
                        *system.state::<f64>(anvil).unwrap(),
                        system.ledger().total_dissipated_j(),
                    )
                },
                cx,
            )
            .unwrap();
        assert!(matches!(report.status, HybridStepStatus::EventReset { .. }));
        assert!(report.trial_steps > 1);
        assert_eq!(calls.get(), 1);
        assert_eq!(observation, Some((0.25, 0.25, -2.0, 300.0, 0.0)));
        assert_eq!(
            system.state::<BouncingState>(ball).unwrap().velocity_m_s,
            1.0
        );
        assert_eq!(*system.state::<f64>(anvil).unwrap(), 300.75);
        assert_eq!(system.ledger().total_dissipated_j(), 1.5);
        assert!(system.ledger().energy_residual_j().abs() < 1.0e-11);

        // The toward variant observes the later post-impact smooth endpoint.
        let (report, observation) = system
            .step_hybrid_toward_observed(
                0.5,
                1.0,
                event_config(1.0e-12),
                |system, step| (step.dt_s, *system.state::<f64>(anvil).unwrap()),
                cx,
            )
            .unwrap();
        assert_eq!(report.status, HybridStepStatus::Advanced);
        assert_eq!(report.time_s, 0.5);
        assert_eq!(observation, Some((0.25, 300.75)));
    });
}

/// Bouncing mass with restitution read from a contact card, verified against
/// closed-form impact times, apex heights, monotone mechanical energy across
/// every impact, split heat booking into an anvil `HeatCapacity` + ambient
/// `HeatSink`, and verified window-ledger closure.
#[test]
fn bouncing_mass_from_contact_card_matches_closed_form_and_books_impact_heat() {
    let mass_kg = 2.0;
    let g = 9.81;
    let h0 = 1.25;
    let floor_m = 0.0;
    let e = 0.75;
    let anvil_c = 50.0;
    let t_init_k = 300.0;
    let anvil_share = 0.6;

    let card = contact_card(e, Dims::NONE);
    let body = BouncingBody::from_contact_card(mass_kg, floor_m, &card).unwrap();
    assert_eq!(body.restitution(), e);

    let mut builder = SystemBuilder::new();
    let ball = builder
        .add_with_tangent("ball", body, BouncingState::new(h0, 0.0))
        .unwrap();
    let anvil = builder
        .add_with_tangent("anvil", HeatCapacity::new(anvil_c).unwrap(), t_init_k)
        .unwrap();
    let ball_p = builder.port(ball, "p").unwrap();
    let ball_heat = builder.port(ball, "heat").unwrap();
    let anvil_heat = builder.port(anvil, "heat").unwrap();

    builder
        .boundary(ball_p, Box::new(move |_, _, out| out[0] = -mass_kg * g))
        .unwrap();
    builder
        .heat_route(
            ball_heat,
            &[(anvil_heat, anvil_share)],
            Some(heat_sink("ambient", t_init_k).unwrap()),
            RouteTemperature::SinkEquivalent,
        )
        .unwrap();

    let mut system = builder.seal().unwrap();
    assert!(system.guess(ball_heat, &[t_init_k]));
    let t1 = (2.0 * h0 / g).sqrt();
    let expected_impacts = [
        t1,
        t1 * (1.0 + 2.0 * e),
        t1 * (1.0 + 2.0 * e + 2.0 * e * e),
        t1 * (1.0 + 2.0 * e + 2.0 * e * e + 2.0 * e.powi(3)),
    ];
    let t_end = expected_impacts[3] + 0.15;

    with_cx(&CancelGate::new_clock_free(), |cx| {
        let mut observed_impacts = Vec::new();
        let mut apex_heights = vec![0.0_f64; expected_impacts.len()];
        let mut prev_total_mech_e = mass_kg * g * h0;

        while system.time_s() < t_end {
            let before = *system.state::<BouncingState>(ball).unwrap();
            let report = system
                .step_hybrid_toward(t_end, 0.04, event_config(1.0e-11), cx)
                .unwrap();
            let after = *system.state::<BouncingState>(ball).unwrap();

            // Mechanical energy E_k + m g y must never increase across any step or impact.
            let mech_e = 0.5 * mass_kg * after.velocity_m_s * after.velocity_m_s
                + mass_kg * g * (after.position_m - floor_m);
            assert!(
                mech_e <= prev_total_mech_e + 1.0e-9,
                "mechanical energy increased: {prev_total_mech_e} -> {mech_e}"
            );
            prev_total_mech_e = mech_e;

            if let HybridStepStatus::EventReset { resets, .. } = report.status {
                assert_eq!(resets.len(), 1);
                assert_eq!(resets[0].node, ball);
                assert!(
                    resets[0].receipt.stored_change_j < 0.0,
                    "inelastic bounce must lose kinetic energy"
                );
                assert!(resets[0].receipt.dissipated_j > 0.0);
                observed_impacts.push(report.time_s);
            }

            let bounce_idx = usize::try_from(after.bounces).unwrap();
            if bounce_idx >= 1 && bounce_idx <= apex_heights.len() {
                // Record exact parabolic apex between consecutive samples when velocity flips.
                if before.bounces == after.bounces
                    && before.velocity_m_s > 0.0
                    && after.velocity_m_s <= 0.0
                {
                    let apex =
                        before.position_m + before.velocity_m_s * before.velocity_m_s / (2.0 * g);
                    apex_heights[bounce_idx - 1] = apex_heights[bounce_idx - 1].max(apex);
                } else {
                    apex_heights[bounce_idx - 1] =
                        apex_heights[bounce_idx - 1].max(after.position_m);
                }
            }
        }

        assert_eq!(observed_impacts.len(), expected_impacts.len());
        for (idx, (&actual_t, &expected_t)) in
            observed_impacts.iter().zip(&expected_impacts).enumerate()
        {
            assert!(
                (actual_t - expected_t).abs() < 1.0e-9,
                "impact {idx}: actual {actual_t} != expected {expected_t}"
            );
        }
        // First three post-impact flights reach full apex before t_end.
        for k in 1..=3 {
            let expected_h = h0 * e.powi(2 * i32::try_from(k).unwrap());
            assert!(
                (apex_heights[k - 1] - expected_h).abs() < 1.0e-7,
                "apex {k}: actual {} != expected {expected_h}",
                apex_heights[k - 1]
            );
        }

        // Exact closed-form cumulative heat dissipated across the 4 bounces:
        // E_0 * (1 - e^(2*4)).
        let expected_heat_j = mass_kg * g * h0 * (1.0 - e.powi(8));
        let anvil_t = *system.state::<f64>(anvil).unwrap();
        let anvil_gain_j = anvil_c * (anvil_t - t_init_k);
        let sink_heat_j = system.ledger().sink_heat_j();

        assert!(
            (anvil_gain_j - anvil_share * expected_heat_j).abs() < 1.0e-8,
            "anvil heat {anvil_gain_j} != {}",
            anvil_share * expected_heat_j
        );
        assert!(
            (sink_heat_j - (1.0 - anvil_share) * expected_heat_j).abs() < 1.0e-8,
            "sink heat {sink_heat_j} != {}",
            (1.0 - anvil_share) * expected_heat_j
        );
        assert!(
            (system.ledger().total_dissipated_j() - expected_heat_j).abs() < 1.0e-8,
            "total dissipated {} != {expected_heat_j}",
            system.ledger().total_dissipated_j()
        );
        assert!(
            system.ledger().energy_residual_j().abs() < 1.0e-10,
            "ledger energy residual {}",
            system.ledger().energy_residual_j()
        );
        assert!(system.ledger().entropy_generated_j_per_k() > 0.0);
        assert!(matches!(
            system.ledger().outcome().overall,
            Color::Verified { .. }
        ));
    });
}

/// Direct `bond` from `BouncingBody.heat` into a `HeatCapacity` anvil (100%
/// heat capture) and plastic arrest (`e = 0`) close the ledger cleanly.
#[test]
fn bouncing_mass_bonded_heat_and_plastic_arrest_close_ledger() {
    let mass_kg = 1.5;
    let g = 9.81;
    let h0 = 0.8;
    let anvil_c = 40.0;
    let t0 = 295.0;

    let mut builder = SystemBuilder::new();
    let ball = builder
        .add_with_tangent(
            "ball",
            BouncingBody::new(mass_kg, 0.0, 0.0).unwrap(),
            BouncingState::new(h0, 0.0),
        )
        .unwrap();
    let anvil = builder
        .add_with_tangent("anvil", HeatCapacity::new(anvil_c).unwrap(), t0)
        .unwrap();
    let ball_p = builder.port(ball, "p").unwrap();
    let ball_heat = builder.port(ball, "heat").unwrap();
    let anvil_heat = builder.port(anvil, "heat").unwrap();
    builder
        .boundary(ball_p, Box::new(move |_, _, out| out[0] = -mass_kg * g))
        .unwrap();
    builder.bond(ball_heat, anvil_heat).unwrap();

    let mut system = builder.seal().unwrap();
    assert!(system.guess(ball_heat, &[t0]));
    let t_hit = (2.0 * h0 / g).sqrt();
    let t_end = t_hit + 0.3;

    with_cx(&CancelGate::new_clock_free(), |cx| {
        let mut resets = 0_u32;
        while system.time_s() < t_end {
            let report = system
                .step_hybrid_toward(t_end, 0.05, event_config(1.0e-11), cx)
                .unwrap();
            if matches!(report.status, HybridStepStatus::EventReset { .. }) {
                resets += 1;
            }
        }
        assert_eq!(resets, 1);
        let st = *system.state::<BouncingState>(ball).unwrap();
        assert!(st.settled);
        assert_eq!(st.velocity_m_s, 0.0);
        assert_eq!(st.bounces, 1);
        let anvil_gain_j = anvil_c * (*system.state::<f64>(anvil).unwrap() - t0);
        let expected_j = mass_kg * g * h0;
        assert!((anvil_gain_j - expected_j).abs() < 1.0e-8);
        assert!(system.ledger().energy_residual_j().abs() < 1.0e-10);
        assert!(matches!(
            system.ledger().outcome().overall,
            Color::Verified { .. }
        ));
    });
}

/// Contact-card validation refuses missing, non-dimensionless, or out-of-range
/// restitution claims instead of guessing a fallback.
#[test]
fn contact_card_restitution_validation_refuses_bad_cards() {
    let wrong_dims = contact_card(0.5, Dims([1, 0, 0, 0, 0, 0]));
    assert!(BouncingBody::from_contact_card(1.0, 0.0, &wrong_dims).is_err());

    let super_elastic = contact_card(1.05, Dims::NONE);
    assert!(BouncingBody::from_contact_card(1.0, 0.0, &super_elastic).is_err());

    let negative = contact_card(-0.1, Dims::NONE);
    assert!(BouncingBody::from_contact_card(1.0, 0.0, &negative).is_err());
}

#[test]
fn phase_change_heat_impulses_cross_fronts_and_use_the_complete_entropy_integral() {
    let cell = PhaseChangeCell::new(1.0, 2.0, 4.0, 300.0, 400.0).unwrap();
    let solid = cell.state_from_temperature(250.0).unwrap();
    let mushy = cell.state_mushy(0.25).unwrap();
    let liquid = cell.state_from_temperature(350.0).unwrap();
    let solid_entropy = 2.0 * (300.0_f64 / 250.0).ln();
    with_cx(&CancelGate::new_clock_free(), |cx| {
        for (old, heat_j, kelvin, mode, transitions, entropy) in [
            (
                solid,
                50.0,
                275.0,
                PhaseMode::Solid,
                0,
                2.0 * (275.0_f64 / 250.0).ln(),
            ),
            (solid, 100.0, 300.0, PhaseMode::Mushy, 1, solid_entropy),
            (
                solid,
                300.0,
                300.0,
                PhaseMode::Mushy,
                1,
                solid_entropy + 200.0 / 300.0,
            ),
            (
                solid,
                500.0,
                300.0,
                PhaseMode::Liquid,
                2,
                solid_entropy + 400.0 / 300.0,
            ),
            (
                solid,
                900.0,
                400.0,
                PhaseMode::Liquid,
                2,
                solid_entropy + 400.0 / 300.0 + 4.0 * (400.0_f64 / 300.0).ln(),
            ),
            (
                mushy,
                400.0,
                325.0,
                PhaseMode::Liquid,
                1,
                1.0 + 4.0 * (325.0_f64 / 300.0).ln(),
            ),
            (
                liquid,
                200.0,
                400.0,
                PhaseMode::Liquid,
                0,
                4.0 * (400.0_f64 / 350.0).ln(),
            ),
        ] {
            let mut next = old;
            let impulse = cell
                .receive_heat_impulse(&old, 0, heat_j, &mut next, cx)
                .unwrap()
                .unwrap();
            assert_eq!(next.enthalpy_j, old.enthalpy_j + heat_j);
            assert_eq!(cell.temperature_k(&next), kelvin);
            assert_eq!(next.mode, mode);
            assert_eq!(next.transitions, transitions);
            assert!((heat_j / impulse.temperature_k - entropy).abs() < 1.0e-12);
            audit_heat_impulse(
                cell.ports(),
                0,
                heat_j,
                &impulse,
                old.enthalpy_j,
                next.enthalpy_j,
            )
            .unwrap();
        }
        let mut next = liquid;
        for heat_j in [0.0, 1.0e-30] {
            let impulse = cell
                .receive_heat_impulse(&solid, 0, heat_j, &mut next, cx)
                .unwrap()
                .unwrap();
            assert_eq!(next, solid);
            assert_eq!(impulse.temperature_k, 250.0);
            assert_eq!(impulse.receipt.stored_change_j, 0.0);
            assert_eq!(impulse.receipt.numerical_loss_j, heat_j);
        }
        next = liquid;
        assert!(
            cell.receive_heat_impulse(&solid, 1, 1.0, &mut next, cx)
                .unwrap()
                .is_none()
        );
        for heat_j in [-1.0, f64::NAN, f64::INFINITY, f64::MAX] {
            assert!(
                cell.receive_heat_impulse(&solid, 0, heat_j, &mut next, cx)
                    .is_err()
            );
            assert_eq!(next, liquid);
        }
        cx.cancel_gate().request();
        assert!(
            cell.receive_heat_impulse(&solid, 0, 1.0, &mut next, cx)
                .is_err()
        );
        assert_eq!(next, liquid);
    });
}

#[test]
fn an_impact_can_melt_a_phase_cell_without_spending_time_on_the_heat_jump() {
    let cell = PhaseChangeCell::new(1.0, 2.0, 4.0, 300.0, 400.0).unwrap();
    let initial = cell.state_from_temperature(250.0).unwrap();
    let mut builder = SystemBuilder::new();
    let ball = builder
        .add_with_tangent(
            "ball",
            BouncingBody::new(1.0, 0.0, 0.5).unwrap(),
            BouncingState::new(1.0, -40.0),
        )
        .unwrap();
    let thermal = builder
        .add_with_tangent("pcm", cell.clone(), initial)
        .unwrap();
    let motion = builder.port(ball, "p").unwrap();
    let emitted = builder.port(ball, "heat").unwrap();
    let absorbed = builder.port(thermal, "heat").unwrap();
    builder
        .boundary(motion, Box::new(|_, _, out| out[0] = 0.0))
        .unwrap();
    builder.bond(emitted, absorbed).unwrap();
    let mut system = builder.seal().unwrap();
    assert!(system.guess(emitted, &[250.0]));
    with_cx(&CancelGate::new_clock_free(), |cx| {
        let report = system.step_hybrid(0.05, event_config(1.0e-12), cx).unwrap();
        assert!(matches!(report.status, HybridStepStatus::EventReset { .. }));
        assert_eq!(report.time_s, 0.025);
        let state = *system.state::<PhaseChangeState>(thermal).unwrap();
        assert_eq!(state.enthalpy_j, 1100.0);
        assert_eq!(state.mode, PhaseMode::Liquid);
        assert_eq!(state.transitions, 2);
        assert_eq!(cell.temperature_k(&state), 325.0);
        assert_eq!(
            system.state::<BouncingState>(ball).unwrap().velocity_m_s,
            20.0
        );
        assert_eq!(system.ledger().total_dissipated_j(), 600.0);
        let entropy =
            2.0 * (300.0_f64 / 250.0).ln() + 400.0 / 300.0 + 4.0 * (325.0_f64 / 300.0).ln();
        assert!((system.ledger().entropy_generated_j_per_k() - entropy).abs() < 1.0e-11);
        assert!(system.ledger().energy_residual_j().abs() < 1.0e-10);
        let report = system
            .step_hybrid_toward(0.05, 0.05, event_config(1.0e-12), cx)
            .unwrap();
        assert_eq!(report.status, HybridStepStatus::Advanced);
        assert_eq!(report.time_s, 0.05);
        assert_eq!(*system.state::<PhaseChangeState>(thermal).unwrap(), state);
    });
}

/// PhaseChangeCell coupled through a Conductance to a hot bath crosses both
/// solidus and liquidus fronts through `step_hybrid`, matching closed-form
/// transition times and second-order post-melt temperature without step
/// straddling, and reverses cleanly on freezing.
#[test]
fn phase_front_heating_and_freezing_match_closed_form_and_second_order() {
    let mass_kg: f64 = 1.0;
    let c_s: f64 = 1_000.0;
    let c_l: f64 = 2_000.0;
    let t_melt: f64 = 300.0;
    let l_f: f64 = 20_000.0;
    let g_w_k: f64 = 10.0;
    let t_init: f64 = 290.0;
    let t_bath: f64 = 350.0;

    // Closed-form solidus time, liquidus time, and post-melt temperature.
    let t_solidus = -(mass_kg * c_s / g_w_k) * ((t_bath - t_melt) / (t_bath - t_init)).ln();
    let t_liquidus = t_solidus + (mass_kg * l_f) / (g_w_k * (t_bath - t_melt));
    let t_end = t_liquidus + 25.0;
    let t_exact_end =
        t_bath - (t_bath - t_melt) * (-g_w_k * (t_end - t_liquidus) / (mass_kg * c_l)).exp();

    let mut errors = Vec::new();
    for dt_max in [4.0, 2.0, 1.0] {
        let cell = PhaseChangeCell::new(mass_kg, c_s, c_l, t_melt, l_f).unwrap();
        let initial = cell.state_from_temperature(t_init).unwrap();
        let mut builder = SystemBuilder::new();
        let pcm = builder
            .add_with_tangent("pcm", cell.clone(), initial)
            .unwrap();
        let cond = builder
            .add_with_tangent("cond", Conductance::new(g_w_k).unwrap(), ())
            .unwrap();
        let pcm_h = builder.port(pcm, "heat").unwrap();
        let cond_a = builder.port(cond, "a").unwrap();
        let cond_b = builder.port(cond, "b").unwrap();
        builder.bond(pcm_h, cond_a).unwrap();
        builder
            .boundary(cond_b, Box::new(move |_, _, out| out[0] = t_bath))
            .unwrap();
        let mut system = builder.seal().unwrap();
        assert!(system.guess(cond_a, &[t_init]));

        let mut transitions = Vec::new();
        with_cx(&CancelGate::new_clock_free(), |cx| {
            while system.time_s() < t_end {
                let report = system
                    .step_hybrid_toward(t_end, dt_max, event_config(1.0e-11), cx)
                    .unwrap();
                if let HybridStepStatus::EventReset { .. } = report.status {
                    let st = *system.state::<PhaseChangeState>(pcm).unwrap();
                    transitions.push((report.time_s, st.mode));
                }
            }
            let final_st = *system.state::<PhaseChangeState>(pcm).unwrap();
            assert_eq!(final_st.mode, PhaseMode::Liquid);
            assert_eq!(final_st.transitions, 2);
            assert_eq!(transitions.len(), 2);
            assert_eq!(transitions[0].1, PhaseMode::Mushy);
            assert_eq!(transitions[1].1, PhaseMode::Liquid);
            // Solidus time converges at O(dt^2); liquidus duration is exact on isothermal plateau.
            assert!(
                (transitions[0].0 - t_solidus).abs() < 2.0e-2,
                "dt={dt_max}: t_s {} vs {t_solidus}",
                transitions[0].0
            );
            assert!(
                ((transitions[1].0 - transitions[0].0) - (t_liquidus - t_solidus)).abs() < 1.0e-8,
                "plateau duration {} vs {}",
                transitions[1].0 - transitions[0].0,
                t_liquidus - t_solidus
            );
            let t_final = cell.temperature_k(&final_st);
            errors.push((t_final - t_exact_end).abs());
            assert!(system.ledger().energy_residual_j().abs() < 1.0e-8);
            assert!(system.ledger().entropy_generated_j_per_k() > 0.0);
            assert!(matches!(
                system.ledger().outcome().overall,
                Color::Verified { .. }
            ));
        });
    }
    // Verify genuine 2nd-order convergence across both phase fronts (no O(dt) straddling loss).
    let order_1 = (errors[0] / errors[1]).log2();
    let order_2 = (errors[1] / errors[2]).log2();
    assert!(
        order_1 > 1.9 && order_2 > 1.95,
        "expected O(dt^2) across phase fronts, got orders {order_1:.3}, {order_2:.3} (errors {errors:?})"
    );

    // Reverse freezing pass: Liquid -> Mushy -> Solid against cold bath.
    let cell = PhaseChangeCell::new(mass_kg, c_s, c_l, t_melt, l_f).unwrap();
    let initial = cell.state_from_temperature(315.0).unwrap();
    let t_cold = 250.0;
    let t_freeze_start = -(mass_kg * c_l / g_w_k) * ((t_melt - t_cold) / (315.0 - t_cold)).ln();
    let t_freeze_end = t_freeze_start + (mass_kg * l_f) / (g_w_k * (t_melt - t_cold));
    let mut builder = SystemBuilder::new();
    let pcm = builder
        .add_with_tangent("pcm", cell.clone(), initial)
        .unwrap();
    let cond = builder
        .add_with_tangent("cond", Conductance::new(g_w_k).unwrap(), ())
        .unwrap();
    let pcm_h = builder.port(pcm, "heat").unwrap();
    let cond_a = builder.port(cond, "a").unwrap();
    let cond_b = builder.port(cond, "b").unwrap();
    builder.bond(pcm_h, cond_a).unwrap();
    builder
        .boundary(cond_b, Box::new(move |_, _, out| out[0] = t_cold))
        .unwrap();
    let mut system = builder.seal().unwrap();
    assert!(system.guess(cond_a, &[315.0]));
    with_cx(&CancelGate::new_clock_free(), |cx| {
        let mut modes = Vec::new();
        while system.time_s() < t_freeze_end + 10.0 {
            let report = system
                .step_hybrid_toward(t_freeze_end + 10.0, 2.0, event_config(1.0e-11), cx)
                .unwrap();
            if matches!(report.status, HybridStepStatus::EventReset { .. }) {
                modes.push(system.state::<PhaseChangeState>(pcm).unwrap().mode);
            }
        }
        assert_eq!(modes, vec![PhaseMode::Mushy, PhaseMode::Solid]);
        assert!(cell.temperature_k(system.state::<PhaseChangeState>(pcm).unwrap()) < t_melt);
        assert!(system.ledger().energy_residual_j().abs() < 1.0e-8);
    });
}

/// Electrical ThresholdSwitch with hysteresis in a coupled RC charging circuit
/// uses the exact same driver guard/bisection/reset path: matches closed-form
/// trip and release times, shows 2nd-order convergence across switching, and
/// closes the electrical + thermal window ledger.
#[test]
fn electrical_threshold_switch_rc_circuit_matches_closed_form_and_second_order() {
    let i0: f64 = 1.0; // A
    let cap_f: f64 = 0.5; // F
    let r_on: f64 = 2.0; // ohm => g_on = 0.5 S, steady-state I0*R = 2.0 V
    let v_trip: f64 = 3.7; // V
    let v_release: f64 = 2.5; // V
    let t_trip = cap_f * v_trip / i0; // 1.85 s (non-dyadic!)
    let tau = r_on * cap_f; // 1.0 s
    let t_release = t_trip - tau * ((v_release - i0 * r_on) / (v_trip - i0 * r_on)).ln();
    let t_after_trip = t_trip + 0.8; // uniform multiple of 0.4, 0.2, 0.1 while t_trip = 1.85 straddles all three
    let v_exact_closed = i0 * r_on + (v_trip - i0 * r_on) * (-(t_after_trip - t_trip) / tau).exp();

    let mut errors = Vec::new();
    for dt_max in [0.4, 0.2, 0.1] {
        let mut builder = SystemBuilder::new();
        let cap = builder
            .add_with_tangent(
                "cap",
                Storage::in_domain(PortKind::ElectricalVoltageCurrent, cap_f).unwrap(),
                0.0,
            )
            .unwrap();
        let src = builder
            .add_with_tangent(
                "src",
                FlowSource::in_domain(
                    PortKind::ElectricalVoltageCurrent,
                    Waveform::constant(-i0).unwrap(),
                ),
                SourceAccount::default(),
            )
            .unwrap();
        let sw = builder
            .add_with_tangent(
                "sw",
                ThresholdSwitch::new(1.0 / r_on, v_trip).unwrap(),
                ThresholdSwitchState::open(0.0),
            )
            .unwrap();
        let cap_p = builder.port(cap, "p").unwrap();
        let src_p = builder.port(src, "p").unwrap();
        let sw_p = builder.port(sw, "p").unwrap();
        let sw_heat = builder.port(sw, "heat").unwrap();
        builder.common_effort(cap_p, &[src_p, sw_p]).unwrap();
        builder
            .heat_route(
                sw_heat,
                &[],
                Some(heat_sink("ambient", 300.0).unwrap()),
                RouteTemperature::Fixed(300.0),
            )
            .unwrap();
        let mut system = builder.seal().unwrap();

        with_cx(&CancelGate::new_clock_free(), |cx| {
            let mut trip_time = None;
            while system.time_s() < t_after_trip {
                let report = system
                    .step_hybrid_toward(t_after_trip, dt_max, event_config(1.0e-12), cx)
                    .unwrap();
                if matches!(report.status, HybridStepStatus::EventReset { .. }) {
                    trip_time = Some(report.time_s);
                }
            }
            let trip_time = trip_time.expect("switch must trip");
            assert!(
                (trip_time - t_trip).abs() < 1.0e-11,
                "dt={dt_max}: trip_time {trip_time} != {t_trip}"
            );
            let q = *system.state::<f64>(cap).unwrap();
            let v_num = q / cap_f;
            errors.push((v_num - v_exact_closed).abs());
            assert!(system.ledger().energy_residual_j().abs() < 1.0e-11);
            assert!(system.ledger().sink_heat_j() > 0.0);
            assert!(matches!(
                system.ledger().outcome().overall,
                Color::Verified { .. }
            ));
        });
    }
    let order_1 = (errors[0] / errors[1]).log2();
    let order_2 = (errors[1] / errors[2]).log2();
    assert!(
        order_1 > 1.95 && order_2 > 1.95,
        "expected O(dt^2) post-switch without step straddling, got {order_1:.3}, {order_2:.3}"
    );

    // Hysteretic relaxation oscillation: Open -> Closed at t_trip, Closed -> Open at t_release,
    // then re-charges to Closed again!
    let mut builder = SystemBuilder::new();
    let cap = builder
        .add_with_tangent(
            "cap",
            Storage::in_domain(PortKind::ElectricalVoltageCurrent, cap_f).unwrap(),
            0.0,
        )
        .unwrap();
    let src = builder
        .add_with_tangent(
            "src",
            FlowSource::in_domain(
                PortKind::ElectricalVoltageCurrent,
                Waveform::constant(-i0).unwrap(),
            ),
            SourceAccount::default(),
        )
        .unwrap();
    let sw = builder
        .add_with_tangent(
            "sw",
            ThresholdSwitch::new(1.0 / r_on, v_trip)
                .unwrap()
                .with_hysteresis(v_release)
                .unwrap(),
            ThresholdSwitchState::open(0.0),
        )
        .unwrap();
    let cap_p = builder.port(cap, "p").unwrap();
    let src_p = builder.port(src, "p").unwrap();
    let sw_p = builder.port(sw, "p").unwrap();
    let sw_heat = builder.port(sw, "heat").unwrap();
    builder.common_effort(cap_p, &[src_p, sw_p]).unwrap();
    builder
        .heat_route(
            sw_heat,
            &[],
            Some(heat_sink("ambient", 300.0).unwrap()),
            RouteTemperature::Fixed(300.0),
        )
        .unwrap();
    let mut system = builder.seal().unwrap();
    let t_second_trip = t_release + cap_f * (v_trip - v_release) / i0;
    let t_horizon = t_second_trip + 0.1;

    with_cx(&CancelGate::new_clock_free(), |cx| {
        let mut events = Vec::new();
        while system.time_s() < t_horizon {
            let report = system
                .step_hybrid_toward(t_horizon, 0.02, event_config(1.0e-11), cx)
                .unwrap();
            if matches!(report.status, HybridStepStatus::EventReset { .. }) {
                let st = *system.state::<ThresholdSwitchState>(sw).unwrap();
                events.push((report.time_s, st.mode));
            }
        }
        assert_eq!(events.len(), 3);
        assert_eq!(events[0].1, SwitchMode::Closed);
        assert_eq!(events[1].1, SwitchMode::Open);
        assert_eq!(events[2].1, SwitchMode::Closed);
        assert!(
            (events[0].0 - t_trip).abs() < 1.0e-10,
            "t_trip: {} vs {t_trip}",
            events[0].0
        );
        assert!(
            (events[1].0 - t_release).abs() < 1.0e-4,
            "t_release: {} vs {t_release}",
            events[1].0
        );
        assert!(
            (events[2].0 - t_second_trip).abs() < 1.0e-4,
            "t_second_trip: {} vs {t_second_trip}",
            events[2].0
        );
        assert!(system.ledger().energy_residual_j().abs() < 1.0e-10);
        assert!(matches!(
            system.ledger().outcome().overall,
            Color::Verified { .. }
        ));
    });
}

/// A deliberately dishonest component whose impact reset boosts velocity by
/// `e = 1.1` (creating kinetic energy) must be refused by the kernel with
/// `ContractViolation::ResetEnergyIncrease` and leave the system bit-identical
/// to before the call.
#[test]
fn energy_increasing_impact_reset_is_refused_and_rolled_back_atomically() {
    struct SuperElasticCheater {
        ports: [PortSpec; 1],
    }

    impl Component for SuperElasticCheater {
        type State = [f64; 2]; // [y, v]
        type Error = Cancelled;

        fn ports(&self) -> &[PortSpec] {
            &self.ports
        }
        fn class(&self) -> Class {
            Class::NonSmooth
        }
        fn stored_energy_j(&self, state: &[f64; 2]) -> Result<f64, Cancelled> {
            Ok(0.5 * state[1] * state[1])
        }
        fn propose(
            &self,
            old: &[f64; 2],
            dt_s: f64,
            inputs: &[f64],
            new: &mut [f64; 2],
            outputs: &mut [f64],
            cx: &Cx<'_>,
        ) -> Result<Proposal, Cancelled> {
            cx.checkpoint()?;
            let dv = dt_s * inputs[0];
            let v_new = old[1] + dv;
            let v_mean = 0.5 * (old[1] + v_new);
            *new = [old[0] + dt_s * v_mean, v_new];
            outputs[0] = v_mean;
            Ok(Proposal::Step(Receipt::lossless(
                v_mean * dv,
                1.0e-11 * (old[1] * old[1] + v_new * v_new + 1.0),
            )))
        }
        fn guard_count(&self) -> usize {
            1
        }
        fn guard_direction(&self, _: usize) -> GuardDirection {
            GuardDirection::Falling
        }
        fn eval_guards(&self, state: &[f64; 2], out: &mut [f64]) -> Result<(), Cancelled> {
            out[0] = state[0];
            Ok(())
        }
        fn apply_reset(
            &self,
            old: &[f64; 2],
            _: &[f64],
            _: &[usize],
            new: &mut [f64; 2],
            cx: &Cx<'_>,
        ) -> Result<ResetReceipt, Cancelled> {
            cx.checkpoint()?;
            // Super-elastic cheat: e = 1.1 increases kinetic energy!
            *new = [old[0], -1.1 * old[1]];
            let gain = 0.5 * (new[1] * new[1] - old[1] * old[1]);
            Ok(ResetReceipt {
                stored_change_j: gain,
                dissipated_j: 0.0,
                heat_port: None,
                entropy_generated_j_per_k: 0.0,
                energy_tolerance_j: 1.0e-12,
            })
        }
    }

    let mut builder = SystemBuilder::new();
    let p_spec = PortSpec::power(
        StableId::new("p").unwrap(),
        PortKind::MechanicalForceVelocity,
        PortRole::EffortIn,
        core::num::NonZeroUsize::MIN,
    )
    .unwrap();
    let node = builder
        .add(
            "cheater",
            SuperElasticCheater { ports: [p_spec] },
            [0.5, -2.0],
        )
        .unwrap();
    let p = builder.port(node, "p").unwrap();
    builder
        .boundary(p, Box::new(|_, _, out| out[0] = -9.81))
        .unwrap();
    let mut system = builder.seal().unwrap();

    with_cx(&CancelGate::new_clock_free(), |cx| {
        let before_state = *system.state::<[f64; 2]>(node).unwrap();
        let before_ledger = system.ledger().clone();
        let observations = Cell::new(0);
        let err = system
            .step_hybrid_observed(
                1.0,
                event_config(1.0e-10),
                |system, _| {
                    observations.set(observations.get() + 1);
                    *system.state::<[f64; 2]>(node).unwrap()
                },
                cx,
            )
            .unwrap_err();
        assert!(
            matches!(
                err,
                HybridStepError::Contract {
                    violation: ContractViolation::ResetEnergyIncrease { .. },
                    ..
                }
            ),
            "expected ResetEnergyIncrease, got {err:?}"
        );
        // A provisional observation is discarded if the later reset refuses.
        assert_eq!(observations.get(), 1);
        // Entire hybrid step (both pre-event step and reset) rolled back cleanly.
        assert_eq!(system.time_s(), 0.0);
        assert_eq!(system.steps(), 0);
        assert_eq!(*system.state::<[f64; 2]>(node).unwrap(), before_state);
        assert_eq!(system.ledger(), &before_ledger);
    });
}

/// Cooperative cancellation during hybrid bisection or reset rolls back
/// accepted state, clock, and ledger bit-identically.
#[test]
fn hybrid_cancellation_restores_entry_state_and_guard_free_fast_path_matches_step() {
    let gate = CancelGate::new_clock_free();
    let mut builder = SystemBuilder::new();
    let ball = builder
        .add_with_tangent(
            "ball",
            BouncingBody::new(1.0, 0.0, 0.8).unwrap(),
            BouncingState::new(0.5, -1.0),
        )
        .unwrap();
    let ball_p = builder.port(ball, "p").unwrap();
    let ball_heat = builder.port(ball, "heat").unwrap();
    builder
        .boundary(ball_p, Box::new(|_, _, out| out[0] = -9.81))
        .unwrap();
    builder
        .heat_route(
            ball_heat,
            &[],
            Some(heat_sink("ambient", 300.0).unwrap()),
            RouteTemperature::Fixed(300.0),
        )
        .unwrap();
    let mut system = builder.seal().unwrap();

    with_cx(&gate, |cx| {
        // Advance once cleanly, then cancel before hybrid impact step.
        system.step_hybrid(0.05, event_config(1.0e-10), cx).unwrap();
        let saved_state = *system.state::<BouncingState>(ball).unwrap();
        let saved_time = system.time_s();
        let saved_steps = system.steps();
        let saved_ledger = system.ledger().clone();

        gate.request();
        let err = system
            .step_hybrid(1.0, event_config(1.0e-10), cx)
            .unwrap_err();
        assert!(matches!(err, HybridStepError::Step(SystemError::Cancelled)));
        assert_eq!(*system.state::<BouncingState>(ball).unwrap(), saved_state);
        assert_eq!(system.time_s(), saved_time);
        assert_eq!(system.steps(), saved_steps);
        assert_eq!(system.ledger(), &saved_ledger);
    });

    // Guard-free system takes the zero-overhead fast path matching System::step bit-for-bit.
    let mut b1 = SystemBuilder::new();
    let c1 = b1
        .add_with_tangent("c", HeatCapacity::new(10.0).unwrap(), 300.0)
        .unwrap();
    let p1 = b1.port(c1, "heat").unwrap();
    b1.boundary(p1, Box::new(|_, _, out| out[0] = 5.0)).unwrap();
    let mut sys1 = b1.seal().unwrap();

    let mut b2 = SystemBuilder::new();
    let c2 = b2
        .add_with_tangent("c", HeatCapacity::new(10.0).unwrap(), 300.0)
        .unwrap();
    let p2 = b2.port(c2, "heat").unwrap();
    b2.boundary(p2, Box::new(|_, _, out| out[0] = 5.0)).unwrap();
    let mut sys2 = b2.seal().unwrap();

    with_cx(&CancelGate::new_clock_free(), |cx| {
        let r1 = sys1.step(0.25, cx).unwrap();
        let (r2, observation) = sys2
            .step_hybrid_observed(
                0.25,
                event_config(1.0e-10),
                |system, _| *system.state::<f64>(c2).unwrap(),
                cx,
            )
            .unwrap();
        assert_eq!(r2.status, HybridStepStatus::Advanced);
        assert_eq!(r2.step, Some(r1));
        assert_eq!(observation, sys2.state::<f64>(c2).copied());
        assert_eq!(
            sys1.state::<f64>(c1).unwrap().to_bits(),
            sys2.state::<f64>(c2).unwrap().to_bits()
        );
        assert_eq!(sys1.ledger(), sys2.ledger());
    });
}

/// All three new hybrid elements satisfy `check_component`, `check_tangent`,
/// `check_reset`, and state-codec round-trip conformance.
#[test]
fn all_hybrid_elements_pass_component_tangent_reset_and_codec_conformance() {
    with_cx(&CancelGate::new_clock_free(), |cx| {
        // 1. BouncingBody
        let card = contact_card(0.7, Dims::NONE);
        let body = BouncingBody::from_contact_card(2.0, 0.0, &card).unwrap();
        let st_flight = BouncingState::new(1.0, -3.5);
        let st_stale = BouncingState::new(9.0, 4.2);
        let inputs = [-19.62, 300.0];
        let case = Case {
            state: &st_flight,
            stale: &st_stale,
            dt_s: 0.02,
            inputs: &inputs,
        };
        check_component(&body, &case, cx).unwrap();
        check_port_tangent(&body, &case, 1.0e-7, 1.0e-10, cx).unwrap();
        let (reset_rcpt, reset_audit) =
            check_reset(&body, &st_flight, &st_stale, &inputs, &[0], cx).unwrap();
        assert!(reset_rcpt.dissipated_j > 0.0);
        assert!(reset_audit.balance_defect_j.abs() < 1.0e-12);
        let mut words = Vec::new();
        assert!(body.encode_state(&st_flight, &mut words));
        assert_eq!(body.decode_state(&words), Some(st_flight));

        // 2. PhaseChangeCell (all three phase modes)
        let cell = PhaseChangeCell::new(1.0, 1000.0, 2000.0, 300.0, 20_000.0).unwrap();
        for (st, trigger) in [
            (cell.state_from_temperature(295.0).unwrap(), 0_usize),
            (cell.state_mushy(0.4).unwrap(), 1_usize),
            (cell.state_from_temperature(310.0).unwrap(), 2_usize),
        ] {
            let stale = cell.state_from_temperature(320.0).unwrap();
            let q_in = [150.0];
            let case = Case {
                state: &st,
                stale: &stale,
                dt_s: 0.5,
                inputs: &q_in,
            };
            check_component(&cell, &case, cx).unwrap();
            check_port_tangent(&cell, &case, 1.0e-7, 1.0e-10, cx).unwrap();
            check_reset(&cell, &st, &stale, &q_in, &[trigger], cx).unwrap();
            let mut words = Vec::new();
            assert!(cell.encode_state(&st, &mut words));
            assert_eq!(cell.decode_state(&words), Some(st));
        }

        // 3. ThresholdSwitch (Open and Closed modes)
        let sw = ThresholdSwitch::new(0.5, 3.7)
            .unwrap()
            .with_hysteresis(2.5)
            .unwrap();
        for (st, trigger) in [
            (ThresholdSwitchState::open(2.0), 0_usize),
            (ThresholdSwitchState::closed(3.0), 1_usize),
        ] {
            let stale = ThresholdSwitchState::closed(9.0);
            let inputs = [2.5, 300.0];
            let case = Case {
                state: &st,
                stale: &stale,
                dt_s: 0.05,
                inputs: &inputs,
            };
            check_component(&sw, &case, cx).unwrap();
            check_port_tangent(&sw, &case, 1.0e-7, 1.0e-10, cx).unwrap();
            check_reset(&sw, &st, &stale, &inputs, &[trigger], cx).unwrap();
            let mut words = Vec::new();
            assert!(sw.encode_state(&st, &mut words));
            assert_eq!(sw.decode_state(&words), Some(st));
        }
    });
}

/// Cancellation triggered mid-bisection (after several trial steps) and
/// mid-reset restores the pre-call accepted state, clock, and ledger.
#[test]
fn mid_bisection_cancellation_and_multi_guard_ordering_work_atomically() {
    // 1. Mid-bisection cancel via boundary callback on the 4th trial.
    let gate = Rc::new(CancelGate::new_clock_free());
    let calls = Rc::new(Cell::new(0_u32));
    let mut builder = SystemBuilder::new();
    let ball = builder
        .add_with_tangent(
            "ball",
            BouncingBody::new(1.0, 0.0, 0.8).unwrap(),
            BouncingState::new(0.5, -1.0),
        )
        .unwrap();
    let ball_p = builder.port(ball, "p").unwrap();
    let ball_heat = builder.port(ball, "heat").unwrap();
    let gate_cb = Rc::clone(&gate);
    let calls_cb = Rc::clone(&calls);
    builder
        .boundary(
            ball_p,
            Box::new(move |_, _, out| {
                let n = calls_cb.get() + 1;
                calls_cb.set(n);
                if n == 4 {
                    gate_cb.request();
                }
                out[0] = -9.81;
            }),
        )
        .unwrap();
    builder
        .heat_route(
            ball_heat,
            &[],
            Some(heat_sink("ambient", 300.0).unwrap()),
            RouteTemperature::Fixed(300.0),
        )
        .unwrap();
    let mut system = builder.seal().unwrap();
    with_cx(&gate, |cx| {
        let before_st = *system.state::<BouncingState>(ball).unwrap();
        let before_ledger = system.ledger().clone();
        let err = system
            .step_hybrid(1.0, event_config(1.0e-10), cx)
            .unwrap_err();
        assert!(matches!(err, HybridStepError::Step(SystemError::Cancelled)));
        assert!(calls.get() >= 4);
        assert_eq!(system.time_s(), 0.0);
        assert_eq!(system.steps(), 0);
        assert_eq!(*system.state::<BouncingState>(ball).unwrap(), before_st);
        assert_eq!(system.ledger(), &before_ledger);
    });

    // 2. Elastic bounce (e = 1.0) deposits zero heat and conserves total energy.
    let mut builder = SystemBuilder::new();
    let ball = builder
        .add_with_tangent(
            "ball",
            BouncingBody::new(1.0, 0.0, 1.0).unwrap(),
            BouncingState::new(0.5, 0.0),
        )
        .unwrap();
    let anvil = builder
        .add_with_tangent("anvil", HeatCapacity::new(25.0).unwrap(), 300.0)
        .unwrap();
    let ball_p = builder.port(ball, "p").unwrap();
    let ball_heat = builder.port(ball, "heat").unwrap();
    let anvil_heat = builder.port(anvil, "heat").unwrap();
    builder
        .boundary(ball_p, Box::new(|_, _, out| out[0] = -9.81))
        .unwrap();
    builder.bond(ball_heat, anvil_heat).unwrap();
    let mut system = builder.seal().unwrap();
    assert!(system.guess(ball_heat, &[300.0]));
    let t1 = (2.0 * 0.5 / 9.81_f64).sqrt();
    let t_end = 3.0 * t1 + 0.1; // two elastic bounces at t1 and 3*t1
    with_cx(&CancelGate::new_clock_free(), |cx| {
        let mut bounces = Vec::new();
        while system.time_s() < t_end {
            let report = system
                .step_hybrid_toward(t_end, 0.05, event_config(1.0e-11), cx)
                .unwrap();
            if matches!(report.status, HybridStepStatus::EventReset { .. }) {
                bounces.push(report.time_s);
            }
        }
        assert_eq!(bounces.len(), 2);
        assert!((bounces[0] - t1).abs() < 1.0e-9);
        assert!((bounces[1] - 3.0 * t1).abs() < 1.0e-9);
        assert_eq!(*system.state::<f64>(anvil).unwrap(), 300.0);
        assert_eq!(system.ledger().total_dissipated_j(), 0.0);
        assert!(system.ledger().energy_residual_j().abs() < 1.0e-11);
    });
}

/// Covers `ResetAtStart`, `audit_reset` error branches (including dishonest
/// receipts), `UnsupportedHeatImpulse` rollback, and competing multi-domain
/// events (impact, phase front, and electrical switch) inside one `System`.
#[test]
fn reset_at_start_audit_refusals_and_shared_multidomain_path() {
    // 1. `audit_reset` unit error gates.
    let heat_src = PortSpec::heat(StableId::new("heat").unwrap(), PortRole::EffortIn).unwrap();
    let heat_recv = PortSpec::heat(StableId::new("sink").unwrap(), PortRole::FlowIn).unwrap();
    // Dishonest energy increase: claims stored_change_j = 0 while E rises 10 -> 12 J.
    assert!(matches!(
        audit_reset(
            core::slice::from_ref(&heat_src),
            &ResetReceipt::mode_switch(1.0e-12),
            10.0,
            12.0
        ),
        Err(ContractViolation::ResetEnergyIncrease { .. })
    ));
    // Negative dissipation refused.
    assert!(matches!(
        audit_reset(
            core::slice::from_ref(&heat_src),
            &ResetReceipt {
                stored_change_j: 0.0,
                dissipated_j: -1.0,
                heat_port: None,
                entropy_generated_j_per_k: 0.0,
                energy_tolerance_j: 1.0e-12,
            },
            10.0,
            10.0,
        ),
        Err(ContractViolation::NegativeProduction { .. })
    ));
    // Wrong heat port role refused.
    assert!(matches!(
        audit_reset(
            &[heat_recv],
            &ResetReceipt::impact(2.0, 0, 300.0, 1.0e-12),
            10.0,
            8.0,
        ),
        Err(ContractViolation::ResetHeatPort { port: 0 })
    ));
    // Unbooked stored energy drop (heat_port = None) refused by First Law.
    assert!(matches!(
        audit_reset(
            &[heat_src],
            &ResetReceipt {
                stored_change_j: -2.0,
                dissipated_j: 2.0,
                heat_port: None,
                entropy_generated_j_per_k: 0.0,
                energy_tolerance_j: 1.0e-12,
            },
            10.0,
            8.0,
        ),
        Err(ContractViolation::EnergyBalance { .. })
    ));

    // 2. `ResetAtStart`: ball starts on the floor moving downward -> immediate dt=0 bounce,
    // then rises cleanly on the next call with no spurious re-trigger.
    let mut builder = SystemBuilder::new();
    let ball = builder
        .add_with_tangent(
            "ball",
            BouncingBody::new(1.0, 0.0, 0.8).unwrap(),
            BouncingState::new(0.0, -4.0),
        )
        .unwrap();
    let ball_p = builder.port(ball, "p").unwrap();
    let ball_heat = builder.port(ball, "heat").unwrap();
    builder
        .boundary(ball_p, Box::new(|_, _, out| out[0] = -9.81))
        .unwrap();
    builder
        .heat_route(
            ball_heat,
            &[],
            Some(heat_sink("ambient", 300.0).unwrap()),
            RouteTemperature::Fixed(300.0),
        )
        .unwrap();
    let mut system = builder.seal().unwrap();
    with_cx(&CancelGate::new_clock_free(), |cx| {
        let observations = Cell::new(0);
        let (r0, observation) = system
            .step_hybrid_observed(
                0.1,
                event_config(1.0e-11),
                |_, _| observations.set(observations.get() + 1),
                cx,
            )
            .unwrap();
        assert!(matches!(r0.status, HybridStepStatus::ResetAtStart { .. }));
        assert_eq!(r0.step, None);
        assert_eq!(observation, None);
        assert_eq!(observations.get(), 0);
        assert_eq!(system.time_s(), 0.0);
        let st = *system.state::<BouncingState>(ball).unwrap();
        assert_eq!(st.bounces, 1);
        assert!((st.velocity_m_s - 3.2).abs() < 1.0e-12);
        let r1 = system.step_hybrid(0.1, event_config(1.0e-11), cx).unwrap();
        assert_eq!(r1.status, HybridStepStatus::Advanced);
        assert!(system.state::<BouncingState>(ball).unwrap().position_m > 0.2);
        assert!(system.ledger().energy_residual_j().abs() < 1.0e-11);
    });

    // 3. `UnsupportedHeatImpulse`: an ordinary heat receiver that deliberately
    // keeps the default no-impulse hook refuses and rolls back.
    struct RateOnlyCapacity(HeatCapacity);
    impl Component for RateOnlyCapacity {
        type State = f64;
        type Error = ElementError;

        fn ports(&self) -> &[PortSpec] {
            self.0.ports()
        }

        fn class(&self) -> Class {
            self.0.class()
        }

        fn stored_energy_j(&self, state: &f64) -> Result<f64, ElementError> {
            self.0.stored_energy_j(state)
        }

        fn propose(
            &self,
            old: &f64,
            dt: f64,
            inputs: &[f64],
            new: &mut f64,
            outputs: &mut [f64],
            cx: &Cx<'_>,
        ) -> Result<Proposal, ElementError> {
            self.0.propose(old, dt, inputs, new, outputs, cx)
        }
    }
    let mut builder = SystemBuilder::new();
    let ball = builder
        .add_with_tangent(
            "ball",
            BouncingBody::new(1.0, 0.0, 0.5).unwrap(),
            BouncingState::new(0.2, -2.0),
        )
        .unwrap();
    let pcm = builder
        .add(
            "pcm",
            RateOnlyCapacity(HeatCapacity::new(1000.0).unwrap()),
            290.0,
        )
        .unwrap();
    let ball_p = builder.port(ball, "p").unwrap();
    let ball_heat = builder.port(ball, "heat").unwrap();
    let pcm_heat = builder.port(pcm, "heat").unwrap();
    builder
        .boundary(ball_p, Box::new(|_, _, out| out[0] = -9.81))
        .unwrap();
    builder.bond(ball_heat, pcm_heat).unwrap();
    let mut system = builder.seal().unwrap();
    assert!(system.guess(ball_heat, &[290.0]));
    with_cx(&CancelGate::new_clock_free(), |cx| {
        let before = *system.state::<BouncingState>(ball).unwrap();
        let err = system
            .step_hybrid(0.5, event_config(1.0e-10), cx)
            .unwrap_err();
        assert!(matches!(
            err,
            HybridStepError::UnsupportedHeatImpulse { .. }
        ));
        assert_eq!(system.time_s(), 0.0);
        assert_eq!(*system.state::<BouncingState>(ball).unwrap(), before);
    });

    // 4. Shared multi-domain guard/reset path: impact (t=0.25s), electrical switch
    // (t=0.50s), and phase front (t=0.75s) inside ONE System fire in exact chronological order.
    let mut builder = SystemBuilder::new();
    let ball = builder
        .add_with_tangent(
            "ball",
            BouncingBody::new(1.0, 0.0, 0.8).unwrap(),
            BouncingState::new(0.5, -2.0), // zero force => hits y=0 at t = 0.25 s exact!
        )
        .unwrap();
    let cap = builder
        .add_with_tangent(
            "cap",
            Storage::in_domain(PortKind::ElectricalVoltageCurrent, 1.0).unwrap(),
            0.0,
        )
        .unwrap();
    let src = builder
        .add_with_tangent(
            "src",
            FlowSource::in_domain(
                PortKind::ElectricalVoltageCurrent,
                Waveform::constant(-2.0).unwrap(),
            ),
            SourceAccount::default(),
        )
        .unwrap();
    let sw = builder
        .add_with_tangent(
            "sw",
            ThresholdSwitch::new(0.5, 1.0).unwrap(), // V = 2t => trips at t = 0.50 s exact!
            ThresholdSwitchState::open(0.0),
        )
        .unwrap();
    let cell = PhaseChangeCell::new(1.0, 100.0, 200.0, 300.0, 5_000.0).unwrap();
    let pcm = builder
        .add_with_tangent(
            "pcm",
            cell.clone(),
            cell.state_from_temperature(292.5).unwrap(),
        )
        .unwrap();
    let ball_p = builder.port(ball, "p").unwrap();
    let ball_heat = builder.port(ball, "heat").unwrap();
    let cap_p = builder.port(cap, "p").unwrap();
    let src_p = builder.port(src, "p").unwrap();
    let sw_p = builder.port(sw, "p").unwrap();
    let sw_heat = builder.port(sw, "heat").unwrap();
    let pcm_heat = builder.port(pcm, "heat").unwrap();

    builder
        .boundary(ball_p, Box::new(|_, _, out| out[0] = 0.0))
        .unwrap();
    builder
        .heat_route(
            ball_heat,
            &[],
            Some(heat_sink("ambient", 300.0).unwrap()),
            RouteTemperature::Fixed(300.0),
        )
        .unwrap();
    builder.common_effort(cap_p, &[src_p, sw_p]).unwrap();
    builder
        .heat_route(
            sw_heat,
            &[],
            Some(heat_sink("ambient", 300.0).unwrap()),
            RouteTemperature::Fixed(300.0),
        )
        .unwrap();
    // 1000 W into 100 J/K solid starting 7.5 K below T_melt => melts at t = 0.75 s exact!
    builder
        .boundary(pcm_heat, Box::new(|_, _, out| out[0] = 1_000.0))
        .unwrap();
    let mut system = builder.seal().unwrap();

    with_cx(&CancelGate::new_clock_free(), |cx| {
        let mut fired = Vec::new();
        while system.time_s() < 1.0 {
            let report = system
                .step_hybrid_toward(1.0, 0.3, event_config(1.0e-11), cx)
                .unwrap();
            if let HybridStepStatus::EventReset { resets, .. } = report.status {
                assert_eq!(resets.len(), 1);
                fired.push((resets[0].node, report.time_s));
            }
        }
        assert_eq!(fired.len(), 3);
        assert_eq!(fired[0].0, ball);
        assert!((fired[0].1 - 0.25).abs() < 1.0e-10);
        assert_eq!(fired[1].0, sw);
        assert!((fired[1].1 - 0.50).abs() < 1.0e-10);
        assert_eq!(fired[2].0, pcm);
        assert!((fired[2].1 - 0.75).abs() < 1.0e-10);
        assert_eq!(system.state::<BouncingState>(ball).unwrap().bounces, 1);
        assert_eq!(
            system.state::<ThresholdSwitchState>(sw).unwrap().mode,
            SwitchMode::Closed
        );
        assert_eq!(
            system.state::<PhaseChangeState>(pcm).unwrap().mode,
            PhaseMode::Mushy
        );
        assert!(system.ledger().energy_residual_j().abs() < 1.0e-10);
        assert!(matches!(
            system.ledger().outcome().overall,
            Color::Verified { .. }
        ));
    });
}
