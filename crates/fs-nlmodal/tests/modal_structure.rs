//! fs-nlmodal's `ModalStructure` refuses a modal model whose modes carry an observer transfer: the
//! Component books its modes' work and heat only, so a model that also radiates to an observer
//! would lose that energy from the ledger. The same model without its transfers is admitted.
//! Below that: the structure's port-map tangent against its own proposals, its transpose, and the
//! end of its flows, told on signal outputs when asked.
//! Run with `cargo test -p fs-nlmodal --test modal_structure`.

// Exact float comparisons here assert bitwise agreement or exact zeros.
#![allow(clippy::float_cmp)]

use fs_math::c64::C64;
use fs_nlmodal::component::{
    ModalAcousticMode, ModalAcousticTimeBudget, ModalAcousticTimeModel, ModalStructure,
    ModalStructureRefusal,
};
use fs_ports::component::Component;

#[test]
fn a_model_with_an_observer_transfer_is_refused() {
    let budget = ModalAcousticTimeBudget::audible_reference();
    let mode = |hz: f64, transfer: C64| ModalAcousticMode {
        angular_frequency_rad_s: core::f64::consts::TAU * hz,
        damping_ratio: 1.0e-4,
        pressure_per_modal_velocity: transfer,
    };
    let model = ModalAcousticTimeModel::try_new(
        44_100,
        vec![mode(300.0, C64::ZERO), mode(900.0, C64::new(0.0, 1.0e-3))],
        budget,
    )
    .expect("model");
    assert_eq!(
        ModalStructure::new(model.clone(), Vec::new()).unwrap_err(),
        ModalStructureRefusal::ObserverTransfer { mode: 1 }
    );
    let silent =
        ModalStructure::new(model.without_pressure_transfers(), Vec::new()).expect("no transfer");
    assert_eq!((silent.modes(), silent.ports().len()), (2, 1));
}

// The end of a step and the port map's tangent (bead rc-1109 .12.5, commit 2).

use core::num::NonZeroUsize;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_nlmodal::component::{ModalAcousticState, ModalAttachment, ModalStepPrecision};
use fs_ports::component::conformance::{
    Case, ReversalAllowance, check_temporal_order, check_time_reversal,
};
use fs_ports::component::{EndOfStep, PortLayout, PortTangent, Proposal, audit_step};
use fs_ports::{PortKind, StableId};

const RATE_HZ: u32 = 48_000;
const KELVIN: f64 = 300.0;
/// Two rows of unequal weights on three modes: a bridge and a finger.
const BRIDGE: [f64; 3] = [0.9, -0.4, 0.3];
const FINGER: [f64; 3] = [0.5, 1.2, -0.8];
/// The efforts the tangent is taken at [N].
const EFFORTS: [f64; 2] = [0.3, -0.7];

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new_clock_free();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let key = StreamKey {
            seed: 1,
            kernel_id: 2,
            tile: 3,
            iteration: 4,
        };
        let cx = Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic);
        f(&cx)
    })
}

fn modal(omega: f64) -> ModalAcousticMode {
    ModalAcousticMode {
        angular_frequency_rad_s: omega,
        damping_ratio: 0.0,
        pressure_per_modal_velocity: C64::ZERO,
    }
}

/// A damped mode (2 % of critical at 200 Hz), an undamped one (700 Hz) and a free coordinate
/// damped at 3 /s, on the reference budget.
fn three_modes() -> ModalAcousticTimeModel {
    let tau = core::f64::consts::TAU;
    ModalAcousticTimeModel::try_new_with_damping_rates(
        RATE_HZ,
        vec![modal(tau * 200.0), modal(tau * 700.0), modal(0.0)],
        &[2.0 * 0.02 * tau * 200.0, 0.0, 3.0],
        ModalAcousticTimeBudget::audible_reference(),
    )
    .expect("three modes")
}

fn row(id: &str, weights: [f64; 3]) -> ModalAttachment {
    ModalAttachment {
        id: StableId::new(id).expect("id"),
        kind: PortKind::MechanicalForceVelocity,
        width: NonZeroUsize::MIN,
        weights: weights.to_vec(),
    }
}

fn two_rows(model: ModalAcousticTimeModel) -> ModalStructure {
    ModalStructure::new(model, vec![row("bridge", BRIDGE), row("finger", FINGER)])
        .expect("structure")
        .publishing_ends()
        .expect("ends")
}

fn moving() -> Vec<ModalAcousticState> {
    [(1.0e-6, 2.0e-3), (-3.0e-7, 1.0e-3), (2.0e-6, -4.0e-4)]
        .iter()
        .map(|&(q, v)| ModalAcousticState {
            displacement_m_sqrt_kg: q,
            velocity_m_sqrt_kg_per_s: v,
        })
        .collect()
}

fn durations() -> [f64; 3] {
    let full = 1.0 / f64::from(RATE_HZ);
    [full, 0.5 * full, 0.37 * full]
}

/// One proposal's outputs and candidate. A proposal the structure refuses or shortens is never
/// compared as a column: it fails the test here.
fn proposed(
    structure: &ModalStructure,
    old: &[ModalAcousticState],
    dt_s: f64,
    inputs: &[f64],
) -> (Vec<f64>, Vec<ModalAcousticState>) {
    let layout = PortLayout::new(structure.ports()).expect("layout");
    let mut outputs = vec![f64::NAN; layout.output_len()];
    let mut new = Vec::new();
    let answer =
        with_cx(|cx| structure.propose(&old.to_vec(), dt_s, inputs, &mut new, &mut outputs, cx));
    match answer {
        Ok(Proposal::Step(_)) => (outputs, new),
        other => panic!("a proposal at {inputs:?} was not taken: {other:?}"),
    }
}

fn jvp(
    structure: &ModalStructure,
    old: &[ModalAcousticState],
    dt_s: f64,
    inputs: &[f64],
    direction: &[f64],
) -> Vec<f64> {
    let layout = PortLayout::new(structure.ports()).expect("layout");
    let mut d_outputs = vec![f64::NAN; layout.output_len()];
    with_cx(|cx| structure.jvp(&old.to_vec(), dt_s, inputs, direction, &mut d_outputs, cx))
        .expect("jvp");
    d_outputs
}

fn unit(index: usize) -> Vec<f64> {
    let mut direction = vec![0.0; 3];
    direction[index] = 1.0;
    direction
}

#[test]
fn each_column_of_the_tangent_is_the_change_a_newton_makes_to_a_proposal() {
    let structure = two_rows(three_modes());
    let budget = ModalAcousticTimeBudget::audible_reference();
    let old = moving();
    let base = [EFFORTS[0], EFFORTS[1], KELVIN];
    let rows = [BRIDGE, FINGER];
    let mut heat_worst = 0.0_f64;
    for dt_s in durations() {
        let (at, reached) = proposed(&structure, &old, dt_s, &base);
        for column in 0..2 {
            let (mut up, mut down) = (base, base);
            up[column] += 1.0;
            down[column] -= 1.0;
            let ((above, high), (below, low)) = (
                proposed(&structure, &old, dt_s, &up),
                proposed(&structure, &old, dt_s, &down),
            );
            // The budgets these proposals keep clear of: every candidate's displacement under
            // 1e-5 of the 1.0 m sqrt(kg) allowed, its velocity under 1e-7 of 1e5 m sqrt(kg)/s,
            // and its energy under 1e-14 of 1e9 J.
            for candidate in [&reached, &high, &low] {
                for s in candidate {
                    assert!(
                        s.displacement_m_sqrt_kg.abs()
                            <= 1.0e-5 * budget.maximum_abs_displacement_m_sqrt_kg
                    );
                    assert!(
                        s.velocity_m_sqrt_kg_per_s.abs()
                            <= 1.0e-7 * budget.maximum_abs_velocity_m_sqrt_kg_per_s
                    );
                }
                let energy = structure.stored_energy_j(candidate).expect("energy");
                assert!(energy <= 1.0e-14 * budget.maximum_total_energy_j);
            }
            let tangent = jvp(&structure, &old, dt_s, &base, &unit(column));
            for r in 0..2 {
                // A mean flow is a sum of endpoint differences over dt, and rounds at the size of
                // the endpoints; an end flow rounds at the size of its terms.
                let mut mean_scale = 0.0_f64;
                let mut end_scale = 0.0_f64;
                for k in 0..3 {
                    for candidate in [&reached, &high] {
                        mean_scale += rows[r][k].abs()
                            * (candidate[k].displacement_m_sqrt_kg.abs()
                                + old[k].displacement_m_sqrt_kg.abs())
                            / dt_s;
                        end_scale += rows[r][k].abs() * candidate[k].velocity_m_sqrt_kg_per_s.abs();
                    }
                }
                let mean = above[r] - at[r];
                let end = above[3 + r] - at[3 + r];
                assert!(
                    (tangent[r] - mean).abs() <= 1.0e-12 * mean_scale,
                    "dt {dt_s:e}, mean row {r}, column {column}: {:e} against {mean:e}",
                    tangent[r]
                );
                assert!(
                    (tangent[3 + r] - end).abs() <= 1.0e-12 * end_scale,
                    "dt {dt_s:e}, end row {r}, column {column}: {:e} against {end:e}",
                    tangent[3 + r]
                );
            }
            // The heat row is quadratic in the efforts, so a central difference is its slope.
            let central = 0.5 * (above[2] - below[2]);
            let off = (tangent[2] - central).abs() / tangent[2].abs().max(central.abs());
            eprintln!(
                "heat column: dt {dt_s:e}, column {column}: tangent {:e}, central difference {central:e}, relative {off:e}",
                tangent[2]
            );
            heat_worst = heat_worst.max(off);
        }
    }
    eprintln!("heat column: worst relative difference {heat_worst:e}");
    // A regression guard of a measured value, not an accuracy claim. The step is exact for a held
    // force and a central difference is exact for a quadratic row, so the difference is roundoff.
    // The owner's frame bounds the roundoff of its heat, not of this row, which the structure
    // forms from terms the size of the work, so no bound is derived from the integrator.
    // Measured worst: 4.007e-11 (ts2, ca204c7b16, 2026-11-13; the 0.37-sample step, column 1).
    // The bound is twice that, rounded up to one digit.
    assert!(heat_worst <= 9.0e-11, "heat column off by {heat_worst:e}");
}

#[test]
fn the_transposed_tangent_is_the_transpose() {
    let structure = two_rows(three_modes());
    let old = moving();
    let base = [EFFORTS[0], EFFORTS[1], KELVIN];
    // A fixed sequence of directions and weights (a small linear congruential generator).
    let mut seed = 0x2545_f491_4f6c_dd1d_u64;
    let mut draw = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
    };
    for dt_s in durations() {
        for _ in 0..8 {
            let u: Vec<f64> = (0..3).map(|_| draw()).collect();
            let w: Vec<f64> = (0..5).map(|_| draw()).collect();
            let ju = jvp(&structure, &old, dt_s, &base, &u);
            let mut jtw = vec![f64::NAN; 3];
            with_cx(|cx| structure.vjp(&old, dt_s, &base, &w, &mut jtw, cx)).expect("vjp");
            let left: f64 = w.iter().zip(&ju).map(|(a, b)| a * b).sum();
            let right: f64 = jtw.iter().zip(&u).map(|(a, b)| a * b).sum();
            let size: f64 = w.iter().zip(&ju).map(|(a, b)| (a * b).abs()).sum::<f64>()
                + jtw.iter().zip(&u).map(|(a, b)| (a * b).abs()).sum::<f64>();
            assert!(
                (left - right).abs() <= 4.0 * 5.0 * f64::EPSILON * size,
                "dt {dt_s:e}: <w, J u> = {left:e}, <J^T w, u> = {right:e}"
            );
            assert_eq!(jtw[2], 0.0, "the temperature has no adjoint");
        }
    }
}

#[test]
fn the_temperature_moves_nothing_and_an_undamped_structure_has_no_heat_slope() {
    let structure = two_rows(three_modes());
    let old = moving();
    let base = [EFFORTS[0], EFFORTS[1], KELVIN];
    for dt_s in durations() {
        assert!(
            jvp(&structure, &old, dt_s, &base, &unit(2))
                .iter()
                .all(|d| *d == 0.0)
        );
    }
    let tau = core::f64::consts::TAU;
    let undamped = ModalAcousticTimeModel::try_new(
        RATE_HZ,
        vec![modal(tau * 200.0), modal(tau * 700.0), modal(tau * 1300.0)],
        ModalAcousticTimeBudget::audible_reference(),
    )
    .expect("undamped");
    let structure = two_rows(undamped);
    for dt_s in durations() {
        for column in 0..2 {
            assert_eq!(jvp(&structure, &old, dt_s, &base, &unit(column))[2], 0.0);
        }
    }
}

#[test]
fn a_structure_tells_the_end_of_its_flows_only_when_asked_and_then_to_the_bit() {
    let plain = ModalStructure::new(
        three_modes(),
        vec![row("bridge", BRIDGE), row("finger", FINGER)],
    )
    .expect("structure");
    assert_eq!(plain.ports().len(), 3);
    for port in 0..3 {
        assert_eq!(plain.end_of_step(port), EndOfStep::Untold);
    }
    let telling = plain.clone().publishing_ends().expect("ends");
    assert_eq!(telling.ports().len(), 5);
    assert_eq!(telling.ports()[3].id().as_str(), "bridge.end");
    assert_eq!(telling.ports()[4].id().as_str(), "finger.end");
    assert_eq!(telling.end_of_step(0), EndOfStep::Told(3));
    assert_eq!(telling.end_of_step(1), EndOfStep::Told(4));
    assert_eq!(
        telling.end_of_step(2),
        EndOfStep::Untold,
        "heat is not a line's flow"
    );
    assert_eq!(
        telling
            .clone()
            .publishing_ends()
            .expect("again")
            .ports()
            .len(),
        5,
        "asking twice adds them once"
    );

    let old = moving();
    let base = [EFFORTS[0], EFFORTS[1], KELVIN];
    for dt_s in durations() {
        let (outputs, new) = proposed(&telling, &old, dt_s, &base);
        let (plain_outputs, plain_new) = proposed(&plain, &old, dt_s, &base);
        assert_eq!(new, plain_new);
        assert_eq!(
            outputs[..3],
            plain_outputs[..],
            "telling the end changes nothing else"
        );
        for (r, weights) in [BRIDGE, FINGER].iter().enumerate() {
            let mut end = 0.0_f64;
            for k in 0..3 {
                end += weights[k] * new[k].velocity_m_sqrt_kg_per_s;
            }
            assert_eq!(outputs[3 + r].to_bits(), end.to_bits());
        }
    }

    let clash = ModalStructure::new(three_modes(), vec![row("a", BRIDGE), row("a.end", FINGER)])
        .expect("two rows");
    assert!(matches!(
        clash.publishing_ends(),
        Err(ModalStructureRefusal::Port(_))
    ));
}

// Snapshots: the state codec and the identity (bead rc-1109 .5.4, plan 35507).

fn identity(structure: &ModalStructure) -> Vec<u64> {
    let mut words = Vec::new();
    structure.identity_words(&mut words);
    words
}

/// The efforts on the two rows and the temperature: one proposal's inputs.
const INPUTS: [f64; 3] = [EFFORTS[0], EFFORTS[1], KELVIN];

/// Claims, declared before the first run. A structure writes its state as the mode count and two
/// words a mode, and reads the same state back, at rest and moving. It refuses no words, a word
/// short, a word over, another count, a value that is not finite and a value beyond the owner's
/// budget (a displacement of 2 where 1 is the limit, a velocity of 200 000 where 100 000 is), and
/// it writes no state the owner does not restore.
#[test]
fn the_state_codec_reads_what_it_wrote_and_refuses_what_the_owner_does_not_restore() {
    let structure = two_rows(three_modes());
    for state in [structure.at_rest(), moving()] {
        let mut words = Vec::new();
        assert!(structure.encode_state(&state, &mut words));
        assert_eq!(words.len(), 7);
        assert_eq!(structure.decode_state(&words), Some(state));
    }
    let mut words = Vec::new();
    assert!(structure.encode_state(&moving(), &mut words));
    let spoiled = |at: usize, word: u64| {
        let mut other = words.clone();
        other[at] = word;
        structure.decode_state(&other)
    };
    assert!(spoiled(0, 2).is_none(), "another count");
    for at in 1..7 {
        for value in [f64::NAN, f64::INFINITY] {
            assert!(spoiled(at, value.to_bits()).is_none(), "word {at}");
        }
    }
    assert!(spoiled(1, 2.0_f64.to_bits()).is_none(), "a displacement");
    assert!(spoiled(2, 2.0e5_f64.to_bits()).is_none(), "a velocity");
    assert!(structure.decode_state(&[]).is_none());
    assert!(structure.decode_state(&words[..6]).is_none());
    assert!(
        structure
            .decode_state(&[&words[..], &[0]].concat())
            .is_none()
    );

    let mut beyond = moving();
    beyond[0].displacement_m_sqrt_kg = 2.0;
    let mut unbounded = moving();
    unbounded[1].velocity_m_sqrt_kg_per_s = f64::NAN;
    for state in [beyond, unbounded, moving()[..2].to_vec()] {
        let mut none = Vec::new();
        assert!(!structure.encode_state(&state, &mut none) && none.is_empty());
    }
}

/// One proposal and one column of the tangent from a state.
type Stepped = ((Vec<f64>, Vec<ModalAcousticState>), Vec<f64>);

fn stepped(structure: &ModalStructure, state: &[ModalAcousticState]) -> Stepped {
    let dt_s = durations()[0];
    (
        proposed(structure, state, dt_s, &INPUTS),
        jvp(structure, state, dt_s, &INPUTS, &unit(1)),
    )
}

fn bits(stepped: &Stepped) -> Vec<u64> {
    let ((outputs, states), tangent) = stepped;
    let coordinates = states
        .iter()
        .flat_map(|mode| [mode.displacement_m_sqrt_kg, mode.velocity_m_sqrt_kg_per_s]);
    outputs
        .iter()
        .chain(tangent)
        .copied()
        .chain(coordinates)
        .map(f64::to_bits)
        .collect()
}

/// Claims, declared before the first run (the first condition of 35508). The states a model
/// holds when a structure is built on it are no part of the structure, and nor is what its
/// scratch last held. Three structures of one identity read the same words and then step to the
/// same bits, in the candidate, the outputs and a column of the tangent: one on a model at rest,
/// one on that model with other states restored, and one whose scratch a proposal and a tangent
/// from another state, at other efforts and another duration, have used.
#[test]
fn a_decoded_state_steps_alike_whatever_the_model_held_and_the_scratch_last_did() {
    let mut held = three_modes();
    held.restore_states(&moving()).expect("restored");
    assert_ne!(held.states(), three_modes().states());
    let (fresh, on_held, used) = (
        two_rows(three_modes()),
        two_rows(held),
        two_rows(three_modes()),
    );
    assert_eq!(identity(&fresh), identity(&on_held));
    assert_eq!(identity(&fresh), identity(&used));
    let elsewhere: Vec<_> = moving()
        .iter()
        .map(|mode| ModalAcousticState {
            displacement_m_sqrt_kg: 3.0 * mode.displacement_m_sqrt_kg,
            velocity_m_sqrt_kg_per_s: -2.0 * mode.velocity_m_sqrt_kg_per_s,
        })
        .collect();
    let other_inputs = [1.5, 0.2, 310.0];
    let _ = proposed(&used, &elsewhere, durations()[2], &other_inputs);
    let _ = jvp(&used, &elsewhere, durations()[1], &other_inputs, &unit(0));

    let mut words = Vec::new();
    assert!(fresh.encode_state(&moving(), &mut words));
    let reference = stepped(&fresh, &fresh.decode_state(&words).expect("its own words"));
    assert_ne!(reference.0.1, moving(), "the step moves the state");
    for structure in [&on_held, &used] {
        let state = structure.decode_state(&words).expect("the same words");
        assert_eq!(bits(&stepped(structure, &state)), bits(&reference));
    }
}

/// The three modes of [`three_modes`] at another clock, another first frequency, another rate of
/// the free coordinate or another budget.
fn model_of(
    rate_hz: u32,
    first_hz: f64,
    free_rate_per_s: f64,
    budget: ModalAcousticTimeBudget,
) -> ModalAcousticTimeModel {
    let tau = core::f64::consts::TAU;
    ModalAcousticTimeModel::try_new_with_damping_rates(
        rate_hz,
        vec![modal(tau * first_hz), modal(tau * 700.0), modal(0.0)],
        &[2.0 * 0.02 * tau * 200.0, 0.0, free_rate_per_s],
        budget,
    )
    .expect("model")
}

/// Claims, declared before the first run. A structure's identity is the same for one built
/// again. It differs for another clock, another mode frequency, another budget, and for another
/// damping rate on the same modes (the second condition of 35508: a free coordinate's diagnostic
/// ratio is the same at any rate, so the two models' modes are equal); for another weight, an
/// attachment fewer, the same rows and weights in one attachment of width two instead of two of
/// width one, and for ends that are not told.
#[test]
fn the_identity_follows_the_model_its_rates_and_the_attachments() {
    let reference = ModalAcousticTimeBudget::audible_reference();
    let rows = || vec![row("bridge", BRIDGE), row("finger", FINGER)];
    let told = |model: ModalAcousticTimeModel, attachments: Vec<ModalAttachment>| {
        let structure = ModalStructure::new(model, attachments).expect("structure");
        identity(&structure.publishing_ends().expect("ends"))
    };
    let unchanged = identity(&two_rows(three_modes()));
    assert_eq!(
        unchanged,
        told(model_of(RATE_HZ, 200.0, 3.0, reference), rows())
    );

    let other_rate = model_of(RATE_HZ, 200.0, 4.0, reference);
    assert_eq!(other_rate.modes(), three_modes().modes());
    assert_ne!(
        other_rate.damping_rate_per_s(2),
        three_modes().damping_rate_per_s(2)
    );
    let wider = ModalAcousticTimeBudget {
        maximum_total_energy_j: 2.0e9,
        ..reference
    };
    let pair = ModalAttachment {
        id: StableId::new("pair").expect("id"),
        kind: PortKind::MechanicalForceVelocity,
        width: NonZeroUsize::new(2).expect("two"),
        weights: [BRIDGE, FINGER].concat(),
    };
    let untold = ModalStructure::new(three_modes(), rows()).expect("structure");
    let identities = [
        unchanged,
        told(other_rate, rows()),
        told(model_of(96_000, 200.0, 3.0, reference), rows()),
        told(model_of(RATE_HZ, 201.0, 3.0, reference), rows()),
        told(model_of(RATE_HZ, 200.0, 3.0, wider), rows()),
        told(
            three_modes(),
            vec![row("bridge", [0.9, -0.4, 0.31]), row("finger", FINGER)],
        ),
        told(three_modes(), vec![row("bridge", BRIDGE)]),
        told(three_modes(), vec![pair]),
        identity(&untold),
    ];
    for (at, later) in identities.iter().enumerate() {
        for earlier in &identities[..at] {
            assert_ne!(later, earlier, "identity {at} is an earlier one");
        }
    }
}

#[test]
fn undamped_modal_structure_is_time_reversible() {
    let tau = core::f64::consts::TAU;
    let model = ModalAcousticTimeModel::try_new_with_damping_rates(
        RATE_HZ,
        vec![modal(tau * 200.0), modal(tau * 700.0), modal(0.0)],
        &[0.0, 0.0, 0.0],
        ModalAcousticTimeBudget::audible_reference(),
    )
    .expect("undamped model");
    let structure =
        ModalStructure::new(model, vec![row("bridge", BRIDGE), row("finger", FINGER)])
            .expect("structure");
    let start = moving();
    let stale = vec![
        ModalAcousticState {
            displacement_m_sqrt_kg: 1.0e-3,
            velocity_m_sqrt_kg_per_s: -1.0,
        };
        3
    ];
    let inputs = [EFFORTS[0], EFFORTS[1], KELVIN];
    let reverse = |modes: &Vec<ModalAcousticState>| {
        modes
            .iter()
            .map(|m| ModalAcousticState {
                displacement_m_sqrt_kg: m.displacement_m_sqrt_kg,
                velocity_m_sqrt_kg_per_s: -m.velocity_m_sqrt_kg_per_s,
            })
            .collect()
    };
    let observe = |modes: &Vec<ModalAcousticState>| {
        let mut out = Vec::with_capacity(modes.len() * 2);
        for m in modes {
            out.push(m.displacement_m_sqrt_kg);
            out.push(m.velocity_m_sqrt_kg_per_s);
        }
        out
    };
    let allowance = |_: &Vec<ModalAcousticState>,
                     _: &Vec<ModalAcousticState>,
                     _: &Vec<ModalAcousticState>| ReversalAllowance {
        outputs: vec![1.0e-12, 1.0e-12, 1.0e-14],
        observed: vec![1.0e-12; 6],
        energy_j: 1.0e-12,
    };
    for dt_s in durations() {
        let case = Case {
            state: &start,
            stale: &stale,
            dt_s,
            inputs: &inputs,
        };
        with_cx(|cx| check_time_reversal(&structure, &case, &reverse, &observe, &allowance, cx))
            .unwrap_or_else(|failure| panic!("dt {dt_s}: {failure}"));
    }
}

/// Closed-form temporal-order oracle for `ModalStructure` under smooth harmonic external forcing
/// `f(t) = F_0 sin(Omega t)` on a damped single-mode oscillator (`q'' + 2 zeta w0 q' + w0^2 q = f(t)`),
/// gated through `fs_ports::component::conformance::check_temporal_order` (`fs_mms::OrderGate`).
/// Midpoint-sampled forcing converges at order 2.0 and left-endpoint ZOH forcing at order 1.0;
/// both ladders are emitted as JSONL (bead rc-1109 .14.1).
#[test]
fn modal_structure_harmonic_forcing_passes_temporal_order_gate() {
    let tau = core::f64::consts::TAU;
    let omega0 = tau * 200.0;
    let zeta = 0.05;
    let gamma = zeta * omega0;
    let omega_d = omega0 * (1.0 - zeta * zeta).sqrt();
    let omega_drive = tau * 130.0;
    let f0 = 2.5;
    let q0 = 1.0e-5;
    let v0 = -3.0e-3;

    // Exact closed-form solution of q'' + 2 gamma q' + omega0^2 q = f0 sin(omega_drive t):
    // q_p(t) = ps sin(Omega t) + pc cos(Omega t), plus homogeneous transient matching (q0, v0).
    let denom = (omega0 * omega0 - omega_drive * omega_drive).powi(2)
        + (2.0 * gamma * omega_drive).powi(2);
    let ps = f0 * (omega0 * omega0 - omega_drive * omega_drive) / denom;
    let pc = -f0 * (2.0 * gamma * omega_drive) / denom;
    let a = q0 - pc;
    let b = (v0 - omega_drive * ps + gamma * a) / omega_d;
    let exact_state = |t: f64| -> (f64, f64) {
        let exp = (-gamma * t).exp();
        let cd = (omega_d * t).cos();
        let sd = (omega_d * t).sin();
        let cw = (omega_drive * t).cos();
        let sw = (omega_drive * t).sin();
        let q = exp * (a * cd + b * sd) + ps * sw + pc * cw;
        let v = exp * ((-gamma * a + omega_d * b) * cd + (-gamma * b - omega_d * a) * sd)
            + omega_drive * (ps * cw - pc * sw);
        (q, v)
    };

    let model = ModalAcousticTimeModel::try_new(
        RATE_HZ,
        vec![ModalAcousticMode {
            angular_frequency_rad_s: omega0,
            damping_ratio: zeta,
            pressure_per_modal_velocity: C64::ZERO,
        }],
        ModalAcousticTimeBudget::audible_reference(),
    )
    .expect("single damped mode");
    let attachment = ModalAttachment {
        id: StableId::new("drive").expect("id"),
        kind: PortKind::MechanicalForceVelocity,
        width: NonZeroUsize::MIN,
        weights: vec![1.0],
    };
    let structure = ModalStructure::new(model, vec![attachment]).expect("structure");
    let initial = vec![ModalAcousticState {
        displacement_m_sqrt_kg: q0,
        velocity_m_sqrt_kg_per_s: v0,
    }];
    let horizon_s = 0.01;
    let step_counts = [40, 80, 160, 320];

    let midpoint = with_cx(|cx| {
        check_temporal_order(
            &structure,
            "fs_nlmodal::ModalStructure::harmonic_midpoint",
            &initial,
            horizon_s,
            &step_counts,
            2.0,
            |t_s, dt_s, inputs| {
                inputs[0] = f0 * (omega_drive * (t_s + 0.5 * dt_s)).sin();
                inputs[1] = KELVIN;
            },
            |state, t_s| {
                let (qe, ve) = exact_state(t_s);
                let dq = state[0].displacement_m_sqrt_kg - qe;
                let dv = (state[0].velocity_m_sqrt_kg_per_s - ve) / omega0;
                dq.hypot(dv)
            },
            cx,
        )
    })
    .expect("midpoint-sampled harmonic forcing converges at order 2.0");
    assert!(
        (midpoint.verdict.fit.observed - 2.0).abs() <= 0.05,
        "unexpected midpoint order: {midpoint:?}"
    );
    let midpoint_jsonl = midpoint.verdict.json_line(true);
    assert!(midpoint_jsonl.contains("\"pass\":true"));
    println!("{midpoint_jsonl}");

    let zoh = with_cx(|cx| {
        check_temporal_order(
            &structure,
            "fs_nlmodal::ModalStructure::harmonic_zoh",
            &initial,
            horizon_s,
            &step_counts,
            1.0,
            |t_s, _dt_s, inputs| {
                inputs[0] = f0 * (omega_drive * t_s).sin();
                inputs[1] = KELVIN;
            },
            |state, t_s| {
                let (qe, ve) = exact_state(t_s);
                let dq = state[0].displacement_m_sqrt_kg - qe;
                let dv = (state[0].velocity_m_sqrt_kg_per_s - ve) / omega0;
                dq.hypot(dv)
            },
            cx,
        )
    })
    .expect("left-endpoint ZOH harmonic forcing converges at order 1.0");
    assert!(
        (zoh.verdict.fit.observed - 1.0).abs() <= 0.05,
        "unexpected ZOH order: {zoh:?}"
    );
    let zoh_jsonl = zoh.verdict.json_line(true);
    assert!(zoh_jsonl.contains("\"pass\":true"));
    println!("{zoh_jsonl}");
}

#[test]
#[allow(clippy::too_many_lines)]
fn declared_precision_f32_and_mixed_pass_component_contract_and_disclose_defect() {
    let tau = core::f64::consts::TAU;
    let modes: Vec<(f64, f64)> = (0_u32..9)
        .map(|k| {
            (
                tau * (160.0 + 310.0 * f64::from(k)),
                0.003 + 0.001 * f64::from(k),
            )
        })
        .collect();
    let w_bridge: Vec<f64> = (0_u32..9)
        .map(|k| 0.8 / (1.0 + 0.25 * f64::from(k)))
        .collect();
    let w_finger: Vec<f64> = (0..9)
        .map(|k| if k % 2 == 0 { 0.5 } else { -0.35 })
        .collect();
    let make = |prec| {
        let atts = vec![
            ModalAttachment {
                id: StableId::new("bridge").expect("id"),
                kind: PortKind::MechanicalForceVelocity,
                width: NonZeroUsize::MIN,
                weights: w_bridge.clone(),
            },
            ModalAttachment {
                id: StableId::new("finger").expect("id"),
                kind: PortKind::MechanicalForceVelocity,
                width: NonZeroUsize::MIN,
                weights: w_finger.clone(),
            },
        ];
        ModalStructure::from_modes(
            RATE_HZ,
            &modes,
            ModalAcousticTimeBudget::audible_reference(),
            atts,
        )
        .expect("structure")
        .publishing_ends()
        .expect("ends")
        .with_precision(prec)
    };
    let s64 = make(ModalStepPrecision::F64);
    let s32 = make(ModalStepPrecision::F32);
    let smix = make(ModalStepPrecision::MixedF32WithF64Accounts);
    assert_eq!(s64.precision(), ModalStepPrecision::F64);
    assert_eq!(s32.precision(), ModalStepPrecision::F32);
    assert_eq!(
        smix.precision(),
        ModalStepPrecision::MixedF32WithF64Accounts
    );
    assert_ne!(identity(&s64), identity(&s32));
    assert_ne!(identity(&s64), identity(&smix));
    assert_ne!(identity(&s32), identity(&smix));

    let dt = 1.0 / f64::from(RATE_HZ);
    let inputs = [2.5_f64, -1.25_f64, 293.15_f64];
    for structure in [&s64, &s32, &smix] {
        let mut state = structure.at_rest();
        let mut next = structure.at_rest();
        let mut out = vec![0.0; 5];
        with_cx(|cx| {
            for step in 0..120 {
                let drive = if step < 15 {
                    [inputs[0], inputs[1], inputs[2]]
                } else {
                    [0.0, 0.0, inputs[2]]
                };
                let Proposal::Step(receipt) = structure
                    .propose(&state, dt, &drive, &mut next, &mut out, cx)
                    .expect("propose")
                else {
                    panic!("unexpected shorten");
                };
                let layout = PortLayout::new(structure.ports()).expect("layout");
                let e0 = structure.stored_energy_j(&state).expect("e0");
                let e1 = structure.stored_energy_j(&next).expect("e1");
                audit_step(
                    structure.ports(),
                    &layout,
                    dt,
                    &drive,
                    &out,
                    &receipt,
                    e0,
                    e1,
                )
                .expect("audit_step");
                core::mem::swap(&mut state, &mut next);
            }
        });
    }

    // Compare end velocities and numerical loss across 120 samples.
    let run_trace = |structure: &ModalStructure| {
        let mut state = structure.at_rest();
        let mut next = structure.at_rest();
        let mut out = vec![0.0; 5];
        let mut vel = Vec::with_capacity(120);
        let mut loss_sum = 0.0_f64;
        with_cx(|cx| {
            for step in 0..120 {
                let drive = if step < 15 {
                    [inputs[0], inputs[1], inputs[2]]
                } else {
                    [0.0, 0.0, inputs[2]]
                };
                let Proposal::Step(receipt) = structure
                    .propose(&state, dt, &drive, &mut next, &mut out, cx)
                    .expect("propose")
                else {
                    panic!("unexpected shorten");
                };
                loss_sum += receipt.numerical_loss_j.abs();
                vel.push(out[3]);
                core::mem::swap(&mut state, &mut next);
            }
        });
        (vel, loss_sum)
    };
    let (v64, loss64) = run_trace(&s64);
    let (v32, loss32) = run_trace(&s32);
    let (vmix, lossmix) = run_trace(&smix);
    let peak = v64.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let max_diff_32 = v64
        .iter()
        .zip(&v32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let max_diff_mix = v64
        .iter()
        .zip(&vmix)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_diff_32 > 0.0 && max_diff_32 / peak < 5.0e-4);
    assert!(max_diff_mix > 0.0 && max_diff_mix / peak < 5.0e-4);
    assert!(loss64.is_finite() && loss32.is_finite() && lossmix.is_finite());
    assert!(loss64 < 1.0e-12);
}
