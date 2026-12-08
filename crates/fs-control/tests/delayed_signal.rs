//! The history channel on the composition kernel: conformance, exact tangents,
//! zero warm allocations, a delayed actuator command on a real inertia, sampled
//! sensor holds, capacity refusal and the durable state codec.

#![cfg(feature = "component")]
#![allow(clippy::float_cmp)]

use std::alloc::{GlobalAlloc, Layout, System as SystemAllocator};
use std::cell::Cell;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_control::ControlError;
use fs_control::component::{DelayedSignalComponent, DelayedSignalState};
use fs_control::history::{HistoryBuffer, HistoryChannelSpec, HistoryInterp};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ports::PortKind;
use fs_ports::component::conformance::{
    Case, check_component, check_port_tangent, check_zero_alloc_propose,
};
use fs_ports::component::{Component, PortTangent, Proposal};
use fs_system::elements::{ControlledSource, Mass, Motion, SourceAccount};
use fs_system::{NodeId, System, SystemBuilder};

struct Counting;
thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}
fn note() {
    if TRACK.get() {
        ALLOCS.set(ALLOCS.get() + 1);
    }
}
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        note();
        unsafe { SystemAllocator.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        note();
        unsafe { SystemAllocator.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { SystemAllocator.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        note();
        unsafe { SystemAllocator.realloc(p, l, n) }
    }
}
#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        f(&Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 23,
                kernel_id: 8,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

const H: f64 = 1.0e-3;

fn channel(
    dim: usize,
    capacity: usize,
    delay_s: f64,
    interval_s: f64,
    interp: HistoryInterp,
) -> HistoryChannelSpec {
    HistoryChannelSpec::new(dim, capacity, delay_s, interval_s, 0.0, interp).unwrap()
}

/// A component and its start state holding `initial` one step before t = 0.
fn start(
    spec: HistoryChannelSpec,
    initial: &[f64],
) -> (DelayedSignalComponent, DelayedSignalState) {
    let component = DelayedSignalComponent::new(spec).unwrap();
    let history = HistoryBuffer::new(spec, -H, initial).unwrap();
    let state = component.initial_state(0.0, history).unwrap();
    (component, state)
}

/// Accept `steps` proposals of `H` with inputs from `signal(k)`; return outputs.
fn run(
    component: &DelayedSignalComponent,
    state: &mut DelayedSignalState,
    steps: usize,
    signal: impl Fn(usize) -> Vec<f64>,
    cx: &Cx<'_>,
) -> Vec<Vec<f64>> {
    let dim = component.spec().dim();
    let mut next = state.clone();
    (0..steps)
        .map(|k| {
            let mut out = vec![f64::NAN; dim];
            let proposal = component
                .propose(state, H, &signal(k), &mut next, &mut out, cx)
                .unwrap();
            assert!(matches!(proposal, Proposal::Step(_)));
            std::mem::swap(state, &mut next);
            out
        })
        .collect()
}

fn ramp(k: usize) -> Vec<f64> {
    vec![0.5 * k as f64 - 1.0, 3.0 - 0.25 * (k * k) as f64]
}

#[test]
fn delayed_signal_passes_component_and_tangent_conformance() {
    let gate = CancelGate::new_clock_free();
    with_cx(&gate, |cx| {
        // The input's weight in the output: fixed for an every-step channel,
        // `None` for a 250 Hz sampled one whose weight follows its ticks.
        let cases = [
            (
                channel(2, 2, 0.0, 0.0, HistoryInterp::ZeroOrderHold),
                Some(1.0),
            ),
            (
                channel(2, 8, 2.5 * H, 0.0, HistoryInterp::Linear),
                Some(0.0),
            ),
            (
                channel(2, 8, 0.3 * H, 0.0, HistoryInterp::Linear),
                Some(0.7),
            ),
            (
                channel(2, 8, 3.0 * H, 0.0, HistoryInterp::CubicHermite),
                Some(0.0),
            ),
            (
                channel(2, 8, 0.0, 4.0 * H, HistoryInterp::ZeroOrderHold),
                None,
            ),
            (channel(2, 8, 0.6 * H, 4.0 * H, HistoryInterp::Linear), None),
        ];
        for (spec, feedthrough) in cases {
            let (component, initial) = start(spec, &[0.25, -0.5]);
            let mut state = initial.clone();
            for steps in 0..6 {
                if steps > 0 {
                    run(&component, &mut state, 1, ramp, cx);
                }
                let inputs = [1.75 - steps as f64, 0.5 * steps as f64];
                let case = Case {
                    state: &state,
                    stale: &initial,
                    dt_s: H,
                    inputs: &inputs,
                };
                check_component(&component, &case, cx).unwrap();
                check_port_tangent(&component, &case, 1e-7, 1e-9, cx).unwrap();
                let mut slope = [f64::NAN; 2];
                component
                    .jvp(&state, H, &inputs, &[1.0, -2.0], &mut slope, cx)
                    .unwrap();
                let mut bar = [f64::NAN; 2];
                component
                    .vjp(&state, H, &inputs, &[1.0, -2.0], &mut bar, cx)
                    .unwrap();
                assert_eq!(slope, bar, "a scalar weight is its own adjoint");
                assert_eq!(slope[1], -2.0 * slope[0]);
                let now = state.time_s();
                let newest = state.history().newest_time_s();
                let expected = feedthrough.unwrap_or_else(|| {
                    // Sampled: the input reaches the output only on tick
                    // steps, linearly between the last sample and this one.
                    if !state.history().is_due(now) {
                        0.0
                    } else if spec.delay_s() == 0.0 {
                        1.0
                    } else {
                        (now - spec.delay_s() - newest) / (now - newest)
                    }
                });
                assert!(
                    (slope[0] - expected).abs() <= 1e-12,
                    "step {steps}: {slope:?} vs {expected}"
                );
            }
        }
    });
}

#[test]
fn warm_proposals_and_tangents_allocate_nothing() {
    let gate = CancelGate::new_clock_free();
    with_cx(&gate, |cx| {
        let spec = channel(3, 16, 2.5 * H, 0.0, HistoryInterp::CubicHermite);
        let (component, mut state) = start(spec, &[0.0; 3]);
        run(&component, &mut state, 40, |k| vec![k as f64; 3], cx);
        let stale = state.clone();
        run(&component, &mut state, 3, |k| vec![1.0 - k as f64; 3], cx);
        let inputs = [0.5, -0.5, 2.0];
        let case = Case {
            state: &state,
            stale: &stale,
            dt_s: H,
            inputs: &inputs,
        };
        check_zero_alloc_propose(
            &component,
            &case,
            2,
            64,
            |work| {
                ALLOCS.set(0);
                TRACK.set(true);
                work();
                TRACK.set(false);
                ALLOCS.get()
            },
            cx,
        )
        .unwrap();
        // The accepted-state swap and the tangents are allocation free too.
        let mut next = stale.clone();
        let (mut out, mut slope) = ([0.0; 3], [0.0; 3]);
        ALLOCS.set(0);
        TRACK.set(true);
        for _ in 0..100 {
            component
                .propose(&state, H, &inputs, &mut next, &mut out, cx)
                .unwrap();
            std::mem::swap(&mut state, &mut next);
            component
                .jvp(&state, H, &inputs, &[1.0; 3], &mut slope, cx)
                .unwrap();
        }
        TRACK.set(false);
        assert_eq!(ALLOCS.get(), 0);
    });
}

/// Boundary command -> delay line -> ideal torque source -> rotor inertia.
fn delayed_drive(spec: HistoryChannelSpec, inertia: f64) -> (System, NodeId, NodeId) {
    let kind = PortKind::RotationalTorqueAngularVelocity;
    let mut builder = SystemBuilder::new();
    let rotor = builder
        .add_with_tangent(
            "rotor",
            Mass::in_domain(kind, inertia).unwrap(),
            Motion {
                position_m: 0.0,
                velocity_m_s: 0.0,
            },
        )
        .unwrap();
    let (component, state) = start(spec, &[0.0]);
    let delay = builder.add_with_tangent("bus", component, state).unwrap();
    let source = builder
        .add_with_tangent(
            "drive",
            ControlledSource::effort(kind),
            SourceAccount::default(),
        )
        .unwrap();
    builder
        .common_flow(
            builder.port(rotor, "p").unwrap(),
            &[builder.port(source, "p").unwrap()],
        )
        .unwrap();
    builder
        .signal(
            builder.port(delay, "output").unwrap(),
            builder.port(source, "command").unwrap(),
        )
        .unwrap();
    builder
        .boundary(
            builder.port(delay, "input").unwrap(),
            Box::new(|t0, _, values| values[0] = command(t0)),
        )
        .unwrap();
    (builder.seal().unwrap(), rotor, delay)
}

/// Torque command [N m], piecewise constant on each 1 ms step.
fn command(t: f64) -> f64 {
    let k = (t / H).round() as i64;
    match k {
        ..10 => 0.0,
        10..40 => 2.0,
        40..55 => -1.5,
        _ => 0.25 * ((k / 7) % 3) as f64,
    }
}

#[test]
fn a_bus_delay_on_a_real_inertia_matches_the_delayed_recurrence_and_replays_exactly() {
    // A 3 ms transport delay (whole steps, zero-order hold) between command
    // and an ideal torque source on a 2 kg m^2 rotor. The independent
    // recurrence applies command(t - 3 ms) over each step.
    let spec = channel(1, 6, 3.0 * H, 0.0, HistoryInterp::ZeroOrderHold);
    let gate = CancelGate::new_clock_free();
    with_cx(&gate, |cx| {
        let (mut system, rotor, delay) = delayed_drive(spec, 2.0);
        let (mut speed, mut angle) = (0.0_f64, 0.0_f64);
        let mut checkpoint = None;
        for n in 0..120_usize {
            if n == 50 {
                checkpoint = Some(system.checkpoint().unwrap());
            }
            let torque = if n < 3 {
                0.0
            } else {
                command((n - 3) as f64 * H)
            };
            let next = speed + H * torque / 2.0;
            angle += 0.5 * H * (speed + next);
            speed = next;
            system.step(H, cx).unwrap();
            let motion = system.state::<Motion>(rotor).unwrap();
            assert!((motion.velocity_m_s - speed).abs() <= 1e-12, "step {n}");
            assert!((motion.position_m - angle).abs() <= 1e-12, "step {n}");
            let state = system.state::<DelayedSignalState>(delay).unwrap();
            let newest = state
                .history()
                .sample(state.history().retained() - 1)
                .unwrap();
            assert_eq!(newest.1, &[command(n as f64 * H)], "step {n}");
            assert!((state.time_s() - (n + 1) as f64 * H).abs() <= 1e-15);
        }
        // Without the delay the same commands give a different trajectory.
        let undelayed = (0..120).fold(0.0, |v, n| v + H * command(n as f64 * H) / 2.0);
        assert!((undelayed - speed).abs() > 1e-4);

        // Checkpoint replay is bit-exact, including the in-flight commands.
        let expected_motion = *system.state::<Motion>(rotor).unwrap();
        let expected_delay = system.state::<DelayedSignalState>(delay).unwrap().clone();
        system.restore(checkpoint.as_ref().unwrap()).unwrap();
        for _ in 50..120 {
            system.step(H, cx).unwrap();
        }
        assert_eq!(*system.state::<Motion>(rotor).unwrap(), expected_motion);
        let replayed = system.state::<DelayedSignalState>(delay).unwrap();
        let component = DelayedSignalComponent::new(spec).unwrap();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        assert!(component.encode_state(replayed, &mut a));
        assert!(component.encode_state(&expected_delay, &mut b));
        assert_eq!(a, b);
    });
}

#[test]
fn a_sampled_sensor_holds_its_latest_tick_and_delays_between_ticks() {
    // 250 Hz sensor (4 ms) on 1 ms steps; with a 6 ms delay and linear
    // readout the output is the delayed sampled ramp.
    let gate = CancelGate::new_clock_free();
    with_cx(&gate, |cx| {
        let signal = |k: usize| vec![0.75 * k as f64 + 2.0];
        let held = channel(1, 4, 0.0, 4.0 * H, HistoryInterp::ZeroOrderHold);
        let (component, mut state) = start(held, &[-9.0]);
        let outputs = run(&component, &mut state, 41, signal, cx);
        for (k, out) in outputs.iter().enumerate() {
            assert_eq!(out[0], signal(k - k % 4)[0], "step {k}");
        }
        let delayed = channel(1, 6, 5.5 * H, 4.0 * H, HistoryInterp::Linear);
        let (component, mut state) = start(delayed, &[-9.0]);
        let outputs = run(&component, &mut state, 41, signal, cx);
        for (k, out) in outputs.iter().enumerate() {
            let query_steps = k as f64 - 5.5;
            let expected = if query_steps <= -1.0 {
                // Older than the pre-history sample at -1 ms: held.
                -9.0
            } else if query_steps < 0.0 {
                // Between the pre-history and the first tick at t = 0.
                -9.0 + (query_steps + 1.0) * (2.0 + 9.0)
            } else {
                // Linear between ticks reproduces the affine input exactly.
                0.75 * query_steps + 2.0
            };
            assert!(
                (out[0] - expected).abs() <= 1e-12,
                "step {k}: {out:?} vs {expected}"
            );
        }
        assert_eq!(state.history().last_tick_s(), 40.0 * H);
    });
}

#[test]
fn a_history_shorter_than_the_delay_and_bad_inputs_are_refused() {
    let gate = CancelGate::new_clock_free();
    with_cx(&gate, |cx| {
        // Five steps of delay need seven samples; four cannot hold them.
        let spec = channel(1, 4, 5.0 * H, 0.0, HistoryInterp::ZeroOrderHold);
        let (component, mut state) = start(spec, &[0.0]);
        run(&component, &mut state, 2, |k| vec![k as f64], cx);
        let mut next = state.clone();
        let mut out = [42.0];
        let refused = component.propose(&state, H, &[1.0], &mut next, &mut out, cx);
        assert!(matches!(refused, Err(ControlError::InvalidSample { .. })));
        assert_eq!(out, [42.0], "a refused proposal publishes no output");
        for (dt, inputs) in [
            (H, vec![f64::NAN]),
            (H, vec![]),
            (H, vec![1.0, 2.0]),
            (0.0, vec![1.0]),
            (f64::INFINITY, vec![1.0]),
        ] {
            assert!(
                component
                    .propose(&state, dt, &inputs, &mut next, &mut out, cx)
                    .is_err()
            );
            assert_eq!(out, [42.0]);
        }
        // A history from another channel, or with a sample after the clock.
        let other = channel(1, 5, 5.0 * H, 0.0, HistoryInterp::ZeroOrderHold);
        assert!(
            component
                .initial_state(0.0, HistoryBuffer::new(other, -H, &[0.0]).unwrap())
                .is_err()
        );
        assert!(
            component
                .initial_state(0.0, HistoryBuffer::new(spec, H, &[0.0]).unwrap())
                .is_err()
        );
        // Capacity one cannot represent any delay.
        let (one, initial) = start(channel(1, 1, H, 0.0, HistoryInterp::Linear), &[0.0]);
        let mut next = initial.clone();
        assert!(
            one.propose(&initial, H, &[1.0], &mut next, &mut out, cx)
                .is_err()
        );
    });
    // Cancellation is polled before any work.
    let gate = CancelGate::new_clock_free();
    gate.request();
    with_cx(&gate, |cx| {
        let (component, state) = start(channel(1, 4, 0.0, 0.0, HistoryInterp::Linear), &[0.0]);
        let mut next = state.clone();
        let mut out = [7.0];
        assert_eq!(
            component.propose(&state, H, &[1.0], &mut next, &mut out, cx),
            Err(ControlError::Cancelled)
        );
        assert_eq!(out, [7.0]);
    });
}

#[test]
fn the_state_codec_carries_in_flight_samples_bit_exactly() {
    let gate = CancelGate::new_clock_free();
    with_cx(&gate, |cx| {
        let spec =
            HistoryChannelSpec::new(2, 9, 2.5 * H, 2.0 * H, 0.5 * H, HistoryInterp::CubicHermite)
                .unwrap();
        let (component, mut state) = start(spec, &[1.0, -1.0]);
        run(&component, &mut state, 11, ramp, cx);
        let mut words = Vec::new();
        assert!(component.encode_state(&state, &mut words));
        assert_eq!(words.len(), 2 + spec.state_words());
        let decoded = component.decode_state(&words).unwrap();
        assert_eq!(decoded, state);
        let mut again = Vec::new();
        assert!(component.encode_state(&decoded, &mut again));
        assert_eq!(again, words);
        // The decoded state continues exactly like the original.
        let (mut original, mut restored) = (state, decoded);
        let a = run(&component, &mut original, 13, |k| ramp(k + 11), cx);
        let b = run(&component, &mut restored, 13, |k| ramp(k + 11), cx);
        let bits = |v: &Vec<Vec<f64>>| v.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a), bits(&b));
        // Corrupt images are refused.
        let mut short = words.clone();
        short.pop();
        assert!(component.decode_state(&short).is_none());
        let mut clock = words.clone();
        clock[0] = f64::NAN.to_bits();
        assert!(component.decode_state(&clock).is_none());
        let mut future = words.clone();
        future[0] = (-1.0_f64).to_bits(); // clock before the newest sample
        assert!(component.decode_state(&future).is_none());
        // Identity words name the channel; the charter names the codec.
        let mut identity = Vec::new();
        component.identity_words(&mut identity);
        let mut expected = Vec::new();
        spec.identity_words(&mut expected);
        assert_eq!(identity, expected);
        let charter = DelayedSignalComponent::STATE_CHARTER.unwrap();
        assert_eq!(charter.codec_version, 1);
        assert_eq!(charter.state_family, "delayed-signal-history");
    });
}
