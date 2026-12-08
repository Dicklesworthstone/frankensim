//! Delay, interpolation, sampling-phase, refusal, codec and allocation oracles
//! for the time-stamped history ring.

#![allow(clippy::float_cmp)]

use std::alloc::{GlobalAlloc, Layout, System as SystemAllocator};
use std::cell::Cell;

use fs_control::ControlError;
use fs_control::history::{
    HistoryBuffer, HistoryChannelSpec, HistoryInsert, HistoryInterp, HistoryPosition,
    TIME_RESOLUTION_ULPS, same_instant,
};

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

fn count_allocations(f: impl FnOnce()) -> usize {
    ALLOCS.set(0);
    TRACK.set(true);
    f();
    TRACK.set(false);
    ALLOCS.get()
}

const ZOH: HistoryInterp = HistoryInterp::ZeroOrderHold;
const LINEAR: HistoryInterp = HistoryInterp::Linear;
const CUBIC: HistoryInterp = HistoryInterp::CubicHermite;

fn spec(dim: usize, capacity: usize, delay_s: f64, interp: HistoryInterp) -> HistoryChannelSpec {
    HistoryChannelSpec::new(dim, capacity, delay_s, 0.0, 0.0, interp).unwrap()
}

fn sampled(interval_s: f64, phase_s: f64, capacity: usize) -> HistoryChannelSpec {
    HistoryChannelSpec::new(1, capacity, 0.0, interval_s, phase_s, ZOH).unwrap()
}

fn words(buffer: &HistoryBuffer) -> Vec<u64> {
    let mut words = Vec::new();
    buffer.encode_words(&mut words);
    words
}

fn retained_times(buffer: &HistoryBuffer) -> Vec<f64> {
    (0..buffer.retained())
        .map(|j| buffer.sample(j).unwrap().0)
        .collect()
}

/// A piecewise-constant two-channel command, constant on `[t_k, t_{k+1})`.
fn step_signal(k: i64) -> [f64; 2] {
    let level = (k.div_euclid(13) % 3) as f64;
    [
        level - 1.0,
        2.0 * level + 0.5 * (k.div_euclid(29) % 2) as f64,
    ]
}

#[test]
fn zero_order_hold_reproduces_delayed_step_functions_exactly() {
    // G0: y(t) = x(t - delay) bit-for-bit, for delays on and off the sample grid.
    let dt = 1.0 / 480.0;
    for (delay_steps, capacity) in [(7.0, 9), (2.5, 5), (0.0, 1)] {
        let delay = delay_steps * dt;
        let initial = [-3.0, 4.0];
        let mut buffer = HistoryBuffer::new(spec(2, capacity, delay, ZOH), -dt, &initial).unwrap();
        let mut out = [f64::NAN; 2];
        for k in 0..2000_i64 {
            let t = k as f64 * dt;
            buffer.insert(t, &step_signal(k)).unwrap();
            // The sample that x(t - delay) holds: k - ceil(delay_steps).
            let source = k - delay_steps.ceil() as i64;
            let expected = if source < 0 {
                initial
            } else {
                step_signal(source)
            };
            buffer.read_delayed(t, &mut out).unwrap();
            assert_eq!(out, expected, "step {k}, delay {delay_steps} steps");
            assert_eq!(buffer.held_at(t - delay).unwrap(), &expected);
            // Between sample instants the held value is the earlier sample.
            if k > 0 && delay > 0.0 {
                let between = t - 0.3 * dt;
                let held = k - 1 - (delay_steps - 0.7).ceil() as i64;
                let expected = if held < 0 { initial } else { step_signal(held) };
                buffer.read_delayed(between, &mut out).unwrap();
                assert_eq!(out, expected, "between steps at {k}");
            }
        }
        assert!(buffer.is_full());
    }
}

#[test]
fn linear_and_cubic_reproduce_affine_ramps_to_machine_precision() {
    // G1: irregular sample spacing; both modes are exact for affine signals
    // away from the cubic's zero-slope end segments.
    let times: Vec<f64> = (0..40)
        .map(|k| 0.01 * k as f64 + 0.003 * (0.7 * k as f64).sin())
        .collect();
    let ramp = |t: f64| [1.25 + 3.5 * t, -0.75 - 12.0 * t];
    for interp in [LINEAR, CUBIC] {
        let mut buffer =
            HistoryBuffer::new(spec(2, 40, 0.0, interp), times[0], &ramp(times[0])).unwrap();
        for &t in &times[1..] {
            assert_eq!(buffer.insert(t, &ramp(t)).unwrap(), HistoryInsert::Appended);
        }
        let mut out = [f64::NAN; 2];
        let first = if interp == CUBIC { 1 } else { 0 };
        let last = if interp == CUBIC {
            times.len() - 2
        } else {
            times.len() - 1
        };
        for segment in first..last {
            for fraction in [0.01, 0.2, 0.5, 0.77, 0.99] {
                let t = times[segment] + fraction * (times[segment + 1] - times[segment]);
                assert_eq!(
                    buffer.read_at(t, &mut out).unwrap(),
                    HistoryPosition::Within
                );
                let exact = ramp(t);
                for d in 0..2 {
                    let scale = 1.25_f64.max(0.75) + 12.0 * t.abs();
                    let error = (out[d] - exact[d]).abs();
                    assert!(
                        error <= 8.0 * f64::EPSILON * scale,
                        "{interp:?} t={t} d={d} error {error:e}"
                    );
                }
            }
        }
    }
}

#[test]
fn cubic_hermite_reproduces_quadratics_on_a_uniform_grid() {
    let h = 0.05;
    let quadratic = |t: f64| 0.3 - 1.7 * t + 2.25 * t * t;
    let mut buffer = HistoryBuffer::new(spec(1, 64, 0.0, CUBIC), 0.0, &[quadratic(0.0)]).unwrap();
    for k in 1..64 {
        let t = k as f64 * h;
        buffer.insert(t, &[quadratic(t)]).unwrap();
    }
    let mut out = [f64::NAN];
    for segment in 1..62 {
        for fraction in [0.125, 0.5, 0.875] {
            let t = (segment as f64 + fraction) * h;
            buffer.read_at(t, &mut out).unwrap();
            let error = (out[0] - quadratic(t)).abs();
            let scale = 0.3 + 1.7 * t + 2.25 * t * t;
            assert!(
                error <= 32.0 * f64::EPSILON * scale,
                "t={t} error {error:e}"
            );
        }
    }
}

fn max_interior_error(interp: HistoryInterp, h: f64) -> f64 {
    let signal = |t: f64| (1.3 * t + 0.2).sin();
    let n = (2.0 / h).round() as usize + 1;
    let mut buffer = HistoryBuffer::new(spec(1, n, 0.0, interp), 0.0, &[signal(0.0)]).unwrap();
    for k in 1..n {
        let t = k as f64 * h;
        buffer.insert(t, &[signal(t)]).unwrap();
    }
    let mut out = [f64::NAN];
    let mut worst = 0.0_f64;
    // Interior segments only: the cubic's end segments use zero slopes.
    for segment in 1..n - 2 {
        for fraction in [0.1, 0.25, 0.37, 0.5, 0.73, 0.9] {
            let t = (segment as f64 + fraction) * h;
            buffer.read_at(t, &mut out).unwrap();
            worst = worst.max((out[0] - signal(t)).abs());
        }
    }
    worst
}

#[test]
fn cubic_hermite_error_falls_at_third_order_on_smooth_sinusoids() {
    // G1: halving the spacing divides the Catmull-Rom error by 2^3 and the
    // linear error by 2^2. The ratios are measured, not assumed.
    let spacings = [0.1, 0.05, 0.025, 0.0125];
    for (interp, order) in [(CUBIC, 3.0), (LINEAR, 2.0)] {
        let errors: Vec<f64> = spacings
            .iter()
            .map(|&h| max_interior_error(interp, h))
            .collect();
        for pair in errors.windows(2) {
            let observed = (pair[0] / pair[1]).log2();
            assert!(
                (observed - order).abs() < 0.1,
                "{interp:?} order {observed} from {pair:?}"
            );
        }
    }
    let (cubic, linear) = (
        max_interior_error(CUBIC, 0.0125),
        max_interior_error(LINEAR, 0.0125),
    );
    assert!(
        cubic < 1e-7 && cubic * 100.0 < linear,
        "{cubic:e} vs {linear:e}"
    );
}

#[test]
fn cubic_end_segments_use_zero_slope() {
    // Two samples: Hermite with both slopes zero is the smoothstep.
    let mut buffer = HistoryBuffer::new(spec(1, 4, 0.0, CUBIC), 1.0, &[2.0]).unwrap();
    buffer.insert(3.0, &[6.0]).unwrap();
    let mut out = [f64::NAN];
    for alpha in [0.1, 0.25, 0.5, 0.9] {
        buffer.read_at(1.0 + 2.0 * alpha, &mut out).unwrap();
        let smoothstep = 2.0 + 4.0 * (3.0 * alpha * alpha - 2.0 * alpha * alpha * alpha);
        assert!((out[0] - smoothstep).abs() <= 16.0 * f64::EPSILON * 6.0);
    }
}

/// Run `steps` plant steps of `dt` and sample whenever a tick is due.
/// Returns the plant step index of every sample.
fn run_sampled(buffer: &mut HistoryBuffer, dt_denominator: f64, steps: i64) -> Vec<i64> {
    let mut taken = Vec::new();
    for k in 0..steps {
        let t = k as f64 / dt_denominator;
        if buffer.is_due(t) {
            assert_eq!(
                buffer.advance_tick(t).unwrap(),
                1,
                "one tick per step at {k}"
            );
            buffer.insert(t, &[k as f64]).unwrap();
            taken.push(k);
        } else {
            assert_eq!(buffer.advance_tick(t).unwrap(), 0);
        }
    }
    taken
}

#[test]
fn interval_sampling_phase_does_not_drift_over_100k_steps() {
    // 100 000 steps of 1/480 s: ticks at j / rate are taken at the first step
    // at or after them, step ceil(480 j / rate), and the phase stays on grid.
    const STEPS: i64 = 100_000;
    for rate in [30_i64, 50] {
        let interval = 1.0 / rate as f64;
        let mut buffer = HistoryBuffer::new(sampled(interval, 0.0, 8), 0.0, &[0.0]).unwrap();
        let taken = run_sampled(&mut buffer, 480.0, STEPS);
        // Exact mathematical count: ticks j with j / rate <= (STEPS - 1) / 480.
        let expected_count = ((STEPS - 1) * rate).div_euclid(480) + 1;
        assert_eq!(taken.len() as i64, expected_count, "{rate} Hz count");
        for (j, &k) in taken.iter().enumerate() {
            let first_step = (480 * j as i64 + rate - 1).div_euclid(rate);
            assert_eq!(k, first_step, "{rate} Hz tick {j} taken at the wrong step");
        }
        let last_tick = (expected_count - 1) as f64 / rate as f64;
        let drift = (buffer.last_tick_s() - last_tick).abs();
        // Far inside the 1e-11 s acceptance bound: the rounding of 1/rate itself.
        assert!(drift <= 1e-13, "{rate} Hz phase drift {drift:e} s");
        let next = buffer.next_tick_s().unwrap();
        assert!((next - expected_count as f64 / rate as f64).abs() <= 1e-13);
        // The newest retained sample is the last one taken, at its step time.
        let newest = *taken.last().unwrap();
        assert_eq!(buffer.newest_time_s(), newest as f64 / 480.0);
        assert_eq!(
            buffer.sample(buffer.retained() - 1).unwrap().1,
            &[newest as f64]
        );
    }
    // Control: snapping the phase to the plant clock (`time_prev = time`)
    // samples a 50 Hz channel every 10th step, losing 417 of 10 417 ticks.
    let mut previous = -1.0 / 50.0;
    let mut naive = 0;
    for k in 0..STEPS {
        let t = k as f64 / 480.0;
        if previous + 1.0 / 50.0 <= t {
            previous = t;
            naive += 1;
        }
    }
    assert_eq!(naive, 10_000);
}

#[test]
fn a_phase_offset_moves_the_first_tick_and_long_steps_coalesce() {
    let mut buffer = HistoryBuffer::new(sampled(0.01, 0.0025, 4), 0.0, &[0.0]).unwrap();
    assert_eq!(buffer.next_tick_s(), Some(0.0025));
    assert!(!buffer.is_due(0.002));
    assert!(buffer.is_due(0.0025));
    assert_eq!(buffer.advance_tick(0.0025).unwrap(), 1);
    // One long step spans ticks 0.0125, 0.0225 and 0.0325: one sample, latest tick.
    assert_eq!(buffer.advance_tick(0.0331).unwrap(), 3);
    assert!((buffer.last_tick_s() - 0.0325).abs() <= 1e-17);
    assert!(!buffer.is_due(0.0424));
    assert!(buffer.is_due(0.0425));
    // A zero-interval channel is always due and keeps its phase.
    let mut every = HistoryBuffer::new(spec(1, 2, 0.0, ZOH), 0.0, &[0.0]).unwrap();
    assert!(every.is_due(-5.0) && every.next_tick_s().is_none());
    assert_eq!(every.advance_tick(7.0).unwrap(), 1);
    assert!(!every.is_due(f64::NAN));
    assert!(every.advance_tick(f64::INFINITY).is_err());
    // Ticks below the time resolution at the query time are refused.
    let mut fine = HistoryBuffer::new(sampled(1e-14, 0.0, 2), 0.0, &[0.0]).unwrap();
    assert!(matches!(
        fine.advance_tick(1e3),
        Err(ControlError::NumericalRange { .. })
    ));
}

#[test]
fn capacity_one_keeps_only_the_newest_sample() {
    let mut buffer = HistoryBuffer::new(spec(1, 1, 0.5, LINEAR), 0.0, &[1.0]).unwrap();
    assert!(buffer.is_full());
    assert_eq!(buffer.insert(1.0, &[2.0]).unwrap(), HistoryInsert::Appended);
    assert_eq!(buffer.insert(2.0, &[3.0]).unwrap(), HistoryInsert::Appended);
    assert_eq!(
        buffer.insert(2.0, &[4.0]).unwrap(),
        HistoryInsert::Overwritten
    );
    assert_eq!(retained_times(&buffer), [2.0]);
    let before = words(&buffer);
    assert!(buffer.insert(1.5, &[9.0]).is_err());
    assert_eq!(words(&buffer), before);
    let mut out = [f64::NAN];
    for (t, position) in [
        (-10.0, HistoryPosition::BeforeOldest),
        (2.0, HistoryPosition::Within),
        (10.0, HistoryPosition::AfterNewest),
    ] {
        assert_eq!(buffer.read_at(t, &mut out).unwrap(), position);
        assert_eq!(out, [4.0]);
    }
    // The 0.5 s delay reads before the only sample: clamped and reported.
    assert_eq!(
        buffer.read_delayed(2.0, &mut out).unwrap(),
        HistoryPosition::BeforeOldest
    );
}

#[test]
fn reads_clamp_to_constant_values_outside_the_window_in_every_mode() {
    for interp in [ZOH, LINEAR, CUBIC] {
        let mut buffer = HistoryBuffer::new(spec(2, 4, 0.0, interp), 1.0, &[1.0, -1.0]).unwrap();
        buffer.insert(2.0, &[5.0, 3.0]).unwrap();
        buffer.insert(3.0, &[-2.0, 8.0]).unwrap();
        let mut out = [f64::NAN; 2];
        assert_eq!(
            buffer.read_at(0.25, &mut out).unwrap(),
            HistoryPosition::BeforeOldest
        );
        assert_eq!(out, [1.0, -1.0]);
        assert_eq!(
            buffer.read_at(1e9, &mut out).unwrap(),
            HistoryPosition::AfterNewest
        );
        assert_eq!(out, [-2.0, 8.0]);
        // Within resolution of a sample, that sample is returned exactly.
        let near = 2.0 * (1.0 + 0.25 * TIME_RESOLUTION_ULPS * f64::EPSILON);
        let far = 2.0 * (1.0 + 4.0 * TIME_RESOLUTION_ULPS * f64::EPSILON);
        assert!(same_instant(near, 2.0) && !same_instant(far, 2.0));
        assert_eq!(
            buffer.read_at(near, &mut out).unwrap(),
            HistoryPosition::Within
        );
        assert_eq!(out, [5.0, 3.0]);
        buffer.read_at(far, &mut out).unwrap();
        assert_eq!(out == [5.0, 3.0], interp == ZOH);
        assert_eq!(
            buffer.position_of(3.5).unwrap(),
            HistoryPosition::AfterNewest
        );
        assert!(buffer.read_at(f64::NAN, &mut out).is_err());
        assert!(buffer.read_at(1.0, &mut [0.0; 3]).is_err());
    }
}

#[test]
fn same_instant_inserts_overwrite_and_out_of_order_inserts_shift_or_refuse() {
    let mut buffer = HistoryBuffer::new(spec(1, 4, 0.0, LINEAR), 1.0, &[10.0]).unwrap();
    buffer.insert(3.0, &[30.0]).unwrap();
    // Not full: an earlier sample, and one between, shift into place.
    assert_eq!(
        buffer.insert(0.5, &[5.0]).unwrap(),
        HistoryInsert::Reordered
    );
    assert_eq!(
        buffer.insert(2.0, &[20.0]).unwrap(),
        HistoryInsert::Reordered
    );
    assert_eq!(retained_times(&buffer), [0.5, 1.0, 2.0, 3.0]);
    assert!(buffer.is_full());
    // Duplicate instants overwrite values and keep the stamp.
    let jittered = 2.0 * (1.0 - 2.0 * f64::EPSILON);
    assert_eq!(
        buffer.insert(jittered, &[21.0]).unwrap(),
        HistoryInsert::Overwritten
    );
    assert_eq!(buffer.sample(2).unwrap(), (2.0, &[21.0][..]));
    // Full: a sample between retained ones drops the oldest.
    assert_eq!(
        buffer.insert(1.5, &[15.0]).unwrap(),
        HistoryInsert::Reordered
    );
    assert_eq!(retained_times(&buffer), [1.0, 1.5, 2.0, 3.0]);
    // Full: a sample older than everything is refused and changes nothing.
    let before = words(&buffer);
    assert!(matches!(
        buffer.insert(0.75, &[7.5]),
        Err(ControlError::InvalidSample { .. })
    ));
    assert_eq!(words(&buffer), before);
    let mut out = [f64::NAN];
    buffer.read_at(1.75, &mut out).unwrap();
    assert_eq!(out, [18.0]);
    assert_eq!(
        (0..4)
            .map(|j| buffer.sample(j).unwrap().1[0])
            .collect::<Vec<_>>(),
        [10.0, 15.0, 21.0, 30.0]
    );
}

#[test]
fn non_finite_and_misshapen_samples_and_specs_are_refused() {
    let mut buffer = HistoryBuffer::new(spec(2, 3, 0.1, LINEAR), 0.0, &[0.0, 1.0]).unwrap();
    buffer.insert(0.5, &[1.0, 2.0]).unwrap();
    let before = words(&buffer);
    for (t, value) in [
        (1.0, vec![f64::NAN, 0.0]),
        (1.0, vec![0.0, f64::INFINITY]),
        (f64::NAN, vec![0.0, 0.0]),
        (f64::NEG_INFINITY, vec![0.0, 0.0]),
        (1.0, vec![0.0]),
        (1.0, vec![0.0, 0.0, 0.0]),
    ] {
        assert!(matches!(
            buffer.insert(t, &value),
            Err(ControlError::InvalidSample { .. })
        ));
        assert_eq!(
            words(&buffer),
            before,
            "refused {t} {value:?} changed the buffer"
        );
    }
    assert!(HistoryBuffer::new(spec(2, 3, 0.0, ZOH), 0.0, &[f64::NAN, 0.0]).is_err());
    assert!(HistoryBuffer::new(spec(2, 3, 0.0, ZOH), f64::INFINITY, &[0.0, 0.0]).is_err());
    let bad = |dim, capacity, delay, interval, phase| {
        HistoryChannelSpec::new(dim, capacity, delay, interval, phase, ZOH).is_err()
    };
    assert!(bad(0, 4, 0.0, 0.0, 0.0));
    assert!(bad(1, 0, 0.0, 0.0, 0.0));
    assert!(bad(1, 4, -1e-9, 0.0, 0.0));
    assert!(bad(1, 4, f64::NAN, 0.0, 0.0));
    assert!(bad(1, 4, 0.0, -0.01, 0.0));
    assert!(bad(1, 4, 0.0, f64::INFINITY, 0.0));
    assert!(bad(1, 4, 0.0, 0.01, f64::NAN));
    assert!(bad(1, usize::MAX, 0.0, 0.0, 0.0));
    assert!(bad(1 << 20, 1 << 20, 0.0, 0.0, 0.0));
}

#[test]
fn wraparound_over_ten_capacities_keeps_the_newest_samples_in_order() {
    for capacity in [1, 2, 5, 8] {
        let mut buffer =
            HistoryBuffer::new(spec(3, capacity, 0.0, LINEAR), 0.0, &[0.0; 3]).unwrap();
        let writes = 10 * capacity + 3;
        for k in 1..=writes {
            let t = 0.25 * k as f64;
            let value = [k as f64, -(k as f64), 0.5 * k as f64];
            assert_eq!(buffer.insert(t, &value).unwrap(), HistoryInsert::Appended);
        }
        assert_eq!(buffer.retained(), capacity);
        let mut out = [f64::NAN; 3];
        for j in 0..capacity {
            let k = writes - capacity + 1 + j;
            let (t, values) = buffer.sample(j).unwrap();
            assert_eq!(t, 0.25 * k as f64);
            assert_eq!(values, &[k as f64, -(k as f64), 0.5 * k as f64]);
            buffer.read_at(t, &mut out).unwrap();
            assert_eq!(out, [k as f64, -(k as f64), 0.5 * k as f64]);
        }
        if capacity > 1 {
            // Midpoints of the newest segments interpolate across the wrap.
            let t = 0.25 * (writes as f64 - 0.5);
            buffer.read_at(t, &mut out).unwrap();
            let mid = writes as f64 - 0.5;
            assert_eq!(out, [mid, -mid, 0.5 * mid]);
        }
    }
}

#[test]
fn readout_weights_match_reads_and_predict_an_insert() {
    let times = [0.0, 0.4, 0.9, 1.1, 1.8, 2.0];
    for interp in [ZOH, LINEAR, CUBIC] {
        let mut buffer = HistoryBuffer::new(spec(1, 5, 0.25, interp), times[0], &[1.0]).unwrap();
        for (k, &t) in times.iter().enumerate().skip(1) {
            // Predict the weight of a new sample in a delayed read, then insert it.
            let query = buffer.delayed_time(t).unwrap();
            let predicted = buffer.appended_weight(t, query, interp).unwrap();
            buffer.insert(t, &[(k * k) as f64 - 3.0]).unwrap();
            let (weights, _) = buffer.weights_at(query, interp).unwrap();
            assert_eq!(predicted, weights.weight_of(buffer.retained() - 1));
            for query in [-1.0, 0.1, 0.5, 0.95, 1.5, t, 7.0] {
                let mut out = [f64::NAN];
                buffer.interpolate(query, interp, &mut out).unwrap();
                let (weights, _) = buffer.weights_at(query, interp).unwrap();
                let total: f64 = weights.terms().map(|(_, w)| w).sum();
                let sum: f64 = weights
                    .terms()
                    .map(|(j, w)| w * buffer.sample(j).unwrap().1[0])
                    .sum();
                assert!(
                    (total - 1.0).abs() <= 1e-15,
                    "{interp:?} weights sum {total}"
                );
                assert!((sum - out[0]).abs() <= 1e-13, "{interp:?} at {query}");
            }
        }
        // A sample earlier than the newest is outside appended_weight's contract.
        assert!(buffer.appended_weight(1.0, 1.0, interp).is_err());
    }
}

#[test]
fn word_codec_round_trips_bit_exactly_and_refuses_corrupt_images() {
    let channel = HistoryChannelSpec::new(2, 5, 0.02, 0.01, 0.003, CUBIC).unwrap();
    let mut buffer = HistoryBuffer::new(channel, -0.01, &[0.5, -0.0]).unwrap();
    // Partially filled: unused slots must stay canonical zeros.
    for k in 0..3 {
        let t = 0.01 * k as f64 + 0.003;
        assert_eq!(buffer.advance_tick(t).unwrap(), 1);
        buffer.insert(t, &[k as f64, -(k as f64) * 0.1]).unwrap();
    }
    let image = words(&buffer);
    assert_eq!(image.len(), channel.state_words());
    let decoded = HistoryBuffer::decode_words(channel, &image).unwrap();
    assert_eq!(words(&decoded), image);
    assert_eq!(decoded, buffer);
    // A restored buffer continues exactly like the original.
    let mut copy = decoded;
    for k in 3..20 {
        let t = 0.01 * k as f64 + 0.003;
        for b in [&mut buffer, &mut copy] {
            assert_eq!(b.advance_tick(t).unwrap(), 1);
            b.insert(t, &[k as f64, 1.0 / k as f64]).unwrap();
        }
        let (mut a, mut b) = ([0.0; 2], [0.0; 2]);
        buffer.read_delayed(t, &mut a).unwrap();
        copy.read_delayed(t, &mut b).unwrap();
        assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
    }
    assert_eq!(words(&copy), words(&buffer));
    // Wrapped image round trip.
    let full = words(&buffer);
    assert_eq!(
        words(&HistoryBuffer::decode_words(channel, &full).unwrap()),
        full
    );

    let partial = image;
    let refuses = |mutate: &dyn Fn(&mut Vec<u64>)| {
        let mut corrupt = partial.clone();
        mutate(&mut corrupt);
        HistoryBuffer::decode_words(channel, &corrupt).is_err()
    };
    assert!(refuses(&|w| {
        w.pop();
    }));
    assert!(refuses(&|w| w.push(0)));
    assert!(refuses(&|w| w[0] = f64::NAN.to_bits()));
    assert!(refuses(&|w| w[1] = 1.0_f64.to_bits())); // unnormalized phase
    assert!(refuses(&|w| w[2] = 5)); // cursor == capacity
    assert!(refuses(&|w| w[3] = 0)); // no samples
    assert!(refuses(&|w| w[3] = 6)); // more than capacity
    // Swap two retained times: unordered.
    assert!(refuses(&|w| w.swap(4, 5)));
    // A retained value that is not finite.
    assert!(refuses(&|w| w[4 + 5] = f64::INFINITY.to_bits()));
    // A word in an unused slot.
    let empty_time = 4 + (partial[2] as usize + 1) % 5;
    assert!(refuses(&|w| w[empty_time] = 1.0_f64.to_bits()));
    // Identity words name every authored parameter.
    let mut identity = Vec::new();
    channel.identity_words(&mut identity);
    assert_eq!(
        identity,
        [
            2,
            5,
            0.02_f64.to_bits(),
            0.01_f64.to_bits(),
            0.003_f64.to_bits(),
            2
        ]
    );
    assert_eq!(HistoryInterp::from_code(2), Some(CUBIC));
    assert_eq!(HistoryInterp::from_code(3), None);
}

#[test]
fn warm_insert_reads_and_ticks_allocate_nothing() {
    // G5: every hot-path call after construction is allocation free.
    let channel = HistoryChannelSpec::new(3, 16, 0.0125, 1.0 / 200.0, 0.0, CUBIC).unwrap();
    let mut buffer = HistoryBuffer::new(channel, 0.0, &[0.0; 3]).unwrap();
    let mut scratch = HistoryBuffer::new(channel, 0.0, &[1.0; 3]).unwrap();
    let mut out = [0.0; 3];
    let mut sampled = 0;
    let allocations = count_allocations(|| {
        for k in 0..5000 {
            let t = k as f64 / 1000.0;
            if buffer.is_due(t) {
                sampled += buffer.advance_tick(t).unwrap();
                buffer.insert(t, &[t, -t, 2.0 * t]).unwrap();
            }
            for interp in [ZOH, LINEAR, CUBIC] {
                buffer.interpolate(t - 0.0031, interp, &mut out).unwrap();
            }
            buffer.read_delayed(t, &mut out).unwrap();
            let _ = buffer.held_at(t - 0.007).unwrap();
            let _ = buffer.weights_at(t - 0.0125, CUBIC).unwrap();
            let _ = buffer.appended_weight(t + 0.001, t - 0.01, CUBIC).unwrap();
            scratch.clone_from(&buffer);
        }
        // Out-of-order and overwrite paths of a full buffer.
        let newest = buffer.newest_time_s();
        buffer.insert(newest - 0.0025, &[1.0; 3]).unwrap();
        buffer.insert(newest, &[2.0; 3]).unwrap();
        scratch.clone_from(&buffer);
    });
    assert_eq!(allocations, 0);
    assert_eq!(sampled, 1000);
    assert_eq!(scratch, buffer);
    // The counter is live: a fresh buffer does allocate.
    assert!(count_allocations(|| drop(HistoryBuffer::new(channel, 0.0, &[0.0; 3]))) > 0);
}
