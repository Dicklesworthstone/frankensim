//! RMS-domain motor and regulator state equations (FE B-W2-ACNET-RMS.1).
//!
//! The reference numbers come from a separate calculation that solves the two
//! mesh equations of the motor's circuit directly, without the Thevenin form
//! the module uses, and integrates the falling speed by Simpson's rule.

// Tap times, limits and rest are exact, so they are compared exactly.
#![allow(clippy::float_cmp)]

use std::f64::consts::PI;

use fs_math::c64::C64;
use fs_phs::circuit::induction::{InductionMotor, InductionMotorParameters};
use fs_phs::harmonic::{HarmonicBudget, HarmonicModel};
use fs_phs::rms::{
    LoadTorque, RmsError, RmsMotor, TapControl, TapMove, TapState, alpha_beta_from_rms,
    peak_from_rms, rms_from_alpha_beta, rms_from_peak,
};
use fs_phs::{PortHamiltonian, QuadraticStorage};

const W: f64 = 2.0 * PI * 60.0;
/// Synchronous speed of the four-pole machine, in rad/s.
const WS: f64 = W / 2.0;
/// The rotor and its load, in kg m^2.
const INERTIA: f64 = 0.5;

fn phase_v() -> f64 {
    460.0 / 3.0_f64.sqrt()
}

fn parameters() -> InductionMotorParameters {
    InductionMotorParameters {
        stator_leakage_inductance_h: 1.106 / W,
        rotor_leakage_inductance_h: 0.464 / W,
        magnetizing_inductance_h: 26.3 / W,
        stator_resistance_ohm: 0.641,
        rotor_resistance_ohm: 0.332,
        pole_pairs: 2,
        rotor_inertia_kg_m2: 0.1,
        stator_inertia_kg_m2: 1.0,
        bearing_drag_nm_s_per_rad: 0.0,
    }
}

fn constant(torque: f64) -> LoadTorque {
    LoadTorque::new(vec![[0.0, torque], [WS, torque]]).unwrap()
}

fn motor(load: LoadTorque) -> RmsMotor {
    let model = InductionMotor::new(parameters()).unwrap();
    RmsMotor::reduce(&model, W, INERTIA - 0.1, load).unwrap()
}

fn near(actual: f64, expected: f64, relative: f64, what: &str) {
    println!(
        "{{\"suite\":\"fs-phs/rms\",\"case\":\"{what}\",\"actual\":{actual:e},\"expected\":{expected:e}}}"
    );
    assert!(
        (actual - expected).abs() <= relative * expected.abs().max(1e-300),
        "{what}: {actual:e} against {expected:e}"
    );
}

fn near_c(actual: C64, expected: C64, relative: f64, what: &str) {
    let gap = (actual - expected).abs() / expected.abs();
    println!("{{\"suite\":\"fs-phs/rms\",\"case\":\"{what}\",\"gap\":{gap:e}}}");
    assert!(gap <= relative, "{what}: {actual:?} against {expected:?}");
}

/// Classical fourth-order steps at a voltage that holds, until `end` or rest.
/// Returns the time and the speed, with the crossing found by a straight line.
fn drive(motor: &RmsMotor, mut speed: f64, volts: f64, dt: f64, end: f64) -> (f64, f64) {
    // A stage past rest sees the torques just above it, so the crossing is
    // smooth; a rotor that is at rest sees the load hold it.
    let rate = |w: f64| {
        let w = if w < 0.0 { f64::MIN_POSITIVE } else { w };
        motor.acceleration_rad_s2(w, volts).unwrap()
    };
    let mut time = 0.0;
    while time < end {
        let k1 = rate(speed);
        let k2 = rate(speed + 0.5 * dt * k1);
        let k3 = rate(speed + 0.5 * dt * k2);
        let k4 = rate(speed + dt * k3);
        let next = speed + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        if next <= 0.0 && speed > 0.0 {
            return (time + dt * speed / (speed - next), 0.0);
        }
        speed = next;
        time += dt;
    }
    (time, speed)
}

#[test]
fn the_circuit_matches_a_separate_solution() {
    let m = motor(constant(0.0));
    let v = C64::from_re(phase_v());
    let current = m.current(0.022, v);
    near_c(
        current,
        C64::new(15.720_415_257_191_81, -10.477_321_412_043_331),
        1e-12,
        "stator_current",
    );
    near(
        m.torque_nm(0.022, phase_v()),
        62.806_821_567_327_034,
        1e-12,
        "torque",
    );
    near(
        m.torque_nm(1.0, phase_v()),
        106.562_104_546_958_54,
        1e-12,
        "locked_rotor_torque",
    );
    near_c(
        m.impedance(1.0),
        C64::new(0.961_538_880_217_400_4, 1.565_931_957_414_144_6),
        1e-12,
        "locked_rotor_impedance",
    );
    let top = m.breakdown(phase_v());
    near(top.slip, 0.201_411_534_742_178, 1e-7, "breakdown_slip");
    near(
        top.torque_nm,
        230.801_713_220_243_67,
        1e-12,
        "breakdown_torque",
    );
    // At synchronous speed the rotor carries nothing and nothing divides by it.
    assert_eq!(m.torque_nm(0.0, phase_v()), 0.0);
    near_c(
        m.impedance(0.0),
        C64::new(0.641, 27.406),
        1e-14,
        "synchronous_impedance",
    );
}

/// The reduced motor against the flux model it came from: at a slip, the
/// phasor currents placed in the model's own axes must give its torque and its
/// phase current, and must satisfy its winding equations with every flux
/// turning at the supply (stator) and slip (rotor) frequency.
#[test]
fn the_reduction_satisfies_the_flux_models_own_equations() {
    let p = parameters();
    let model = InductionMotor::new(p).unwrap();
    let m = motor(constant(0.0));
    for (slip, angle) in [(0.022, 0.0), (0.2, 0.7), (1.0, -2.1), (-0.03, 1.3)] {
        let (sin, cos) = f64::sin_cos(angle);
        let v = C64::new(phase_v() * cos, phase_v() * sin);
        let stator = m.current(slip, v);
        // The rotor's current from the stator's, by the magnetizing branch.
        let air_gap = v - C64::new(p.stator_resistance_ohm, 1.106) * stator;
        let rotor = air_gap / C64::new(0.0, 26.3) - stator;
        let state = model
            .state(
                alpha_beta_from_rms(stator),
                alpha_beta_from_rms(rotor),
                0.0,
                [WS * (1.0 - slip), 0.0],
            )
            .unwrap();
        let point = model.operating_point(&state).unwrap();
        near(
            point.electromagnetic_torque_nm,
            m.torque_nm(slip, phase_v()),
            1e-11,
            "flux_model_torque",
        );
        near(
            point.stator_phase_current_a[0],
            2.0_f64.sqrt() * stator.re,
            1e-12,
            "flux_model_phase_current",
        );
        let flux = [
            rms_from_alpha_beta([state[0], state[1]]),
            rms_from_alpha_beta([state[2], state[3]]),
        ];
        let supply = stator.scale(p.stator_resistance_ohm) + C64::new(0.0, W) * flux[0];
        near_c(supply, v, 1e-12, "stator_voltage_equation");
        let resistive = rotor.scale(p.rotor_resistance_ohm);
        near_c(
            C64::new(0.0, slip * W) * flux[1],
            -resistive,
            1e-10,
            "shorted_rotor_equation",
        );
        // The planted faults: a second conjugation turns the torque round, and
        // peak values taken for RMS ones double it.
        let root_two = 2.0_f64.sqrt();
        for (s, r, factor) in [
            (stator.conj(), rotor.conj(), -1.0),
            (stator.scale(root_two), rotor.scale(root_two), 2.0),
        ] {
            let wrong = model
                .state(
                    alpha_beta_from_rms(s),
                    alpha_beta_from_rms(r),
                    0.0,
                    [0.0; 2],
                )
                .unwrap();
            let torque = model
                .operating_point(&wrong)
                .unwrap()
                .electromagnetic_torque_nm;
            near(
                torque,
                factor * m.torque_nm(slip, phase_v()),
                1e-11,
                "planted_phasor_fault",
            );
        }
    }
}

/// The locked rotor's phase, solved by the harmonic module in its own peak
/// `exp(-i w t)` phasors.
#[test]
fn the_phasor_adapter_round_trips_through_the_harmonic_module() {
    let p = parameters();
    let (ls, lr, lm) = (
        p.stator_leakage_inductance_h + p.magnetizing_inductance_h,
        p.rotor_leakage_inductance_h + p.magnetizing_inductance_h,
        p.magnetizing_inductance_h,
    );
    let det = ls * lr - lm * lm;
    let inverse = vec![lr / det, -lm / det, -lm / det, ls / det];
    let phase = PortHamiltonian::new(
        2,
        1,
        vec![0.0; 4],
        vec![p.stator_resistance_ohm, 0.0, 0.0, p.rotor_resistance_ohm],
        vec![1.0, 0.0],
        Box::new(QuadraticStorage::new(inverse, 2).unwrap()),
    )
    .unwrap();
    let budget = HarmonicBudget {
        max_dimension: 8,
        max_dense_bytes: 1_000_000,
        max_dense_work: 1_000_000,
        relative_residual_tolerance: 1e-12,
    };
    let model = HarmonicModel::from_ode(&phase, budget, || false).unwrap();
    let factor = model.factor(W, || false).unwrap();
    let v = C64::new(200.0, -170.0);
    let response = factor.response(&[peak_from_rms(v)], || false).unwrap();
    let expected = motor(constant(0.0)).current(1.0, v);
    let current = rms_from_peak(response.output[0]);
    near_c(current, expected, 1e-10, "locked_rotor_current");
    let gap = |c: C64| (c - expected).abs() / expected.abs();
    // Without the conjugation, or without the root of two, it is not close.
    assert!(gap(current.conj()) > 0.5);
    assert!(gap(response.output[0].conj()) > 0.4);
    near_c(rms_from_peak(peak_from_rms(v)), v, 1e-15, "peak_round_trip");
    near_c(
        rms_from_alpha_beta(alpha_beta_from_rms(v)),
        v,
        1e-15,
        "axes_round_trip",
    );
}

#[test]
fn the_running_speed_balances_the_torques() {
    let m = motor(constant(80.0));
    let speed = m.steady_speed_rad_s(phase_v()).unwrap().unwrap();
    near(
        m.slip(speed),
        0.028_871_766_193_211_863,
        1e-11,
        "steady_slip",
    );
    near(
        m.torque_nm(m.slip(speed), phase_v()),
        80.0,
        1e-11,
        "steady_torque",
    );
    // At its rating, 25 hp (18,650 W): the slip where the circuit converts
    // that power, solved in a separate program.
    let rated = motor(constant(102.943_999_725_963_37));
    let at = rated.steady_speed_rad_s(phase_v()).unwrap().unwrap();
    near(
        rated.slip(at),
        0.038_882_079_394_203_07,
        1e-11,
        "rated_slip",
    );
    near(102.943_999_725_963_37 * at, 18_650.0, 1e-11, "rated_power");
    // Speeds a little to either side come back to it.
    for start in [0.9 * WS, WS] {
        let (_, settled) = drive(&m, start, phase_v(), 1e-3, 5.0);
        near(settled, speed, 1e-9, "settled_speed");
    }
    // A fan and the bearing's drag: the balance holds with both.
    let mut p = parameters();
    p.bearing_drag_nm_s_per_rad = 0.02;
    let fan = (0..=40).map(|i| {
        let x = f64::from(i) / 40.0;
        [WS * x, 90.0 * x * x]
    });
    let fan = LoadTorque::new(fan.collect()).unwrap();
    let model = InductionMotor::new(p).unwrap();
    let m = RmsMotor::reduce(&model, W, INERTIA, fan.clone()).unwrap();
    let speed = m.steady_speed_rad_s(phase_v()).unwrap().unwrap();
    let load = fan.at(speed).unwrap() + 0.02 * speed;
    near(
        m.torque_nm(m.slip(speed), phase_v()),
        load,
        1e-10,
        "fan_balance",
    );
    // No load leaves it at synchronous speed.
    let free = motor(constant(0.0));
    assert_eq!(free.steady_speed_rad_s(phase_v()).unwrap(), Some(WS));
}

/// Between two points of the load the net torque can rise above zero and fall
/// back, so looking only at the points would miss the running speed.
#[test]
fn a_running_speed_inside_one_piece_of_the_load_is_found() {
    let volts = phase_v();
    let free = motor(constant(0.0));
    let top = free.breakdown(volts);
    // Above the motor at synchronous speed and at breakdown, below between.
    let low = WS * (1.0 - top.slip);
    let load = |w: f64| 60.0 + (1.02 * top.torque_nm - 60.0) * (WS - w) / (WS - low);
    let m = motor(LoadTorque::new(vec![[0.0, load(0.0)], [WS, load(WS)]]).unwrap());
    let net = |w: f64| m.acceleration_rad_s2(w, volts).unwrap();
    assert!(net(WS) < 0.0 && net(low) < 0.0);
    let speed = m.steady_speed_rad_s(volts).unwrap().unwrap();
    assert!(speed > low && speed < WS);
    near(
        m.torque_nm(m.slip(speed), volts),
        m.load_torque_nm(speed).unwrap(),
        1e-10,
        "inner_balance",
    );
    assert!(net(speed + 0.01) < 0.0 && net(speed - 0.01) > 0.0);
}

/// Started without load on a stiff supply, the slip obeys a closed form:
/// `t = (J w_s / k) (a (1 - s^2) / 2 + b (1 - s) + c ln(1 / s))`.
#[test]
fn an_unloaded_start_follows_its_closed_form() {
    let m = motor(constant(0.0));
    let target = WS * 0.95;
    // Time to the target by the separate quadrature.
    let expected = 0.565_302_104_871_514_6;
    let dt = 1e-4;
    let (time, speed) = drive(&m, 0.0, phase_v(), dt, expected);
    let rate = m.acceleration_rad_s2(speed, phase_v()).unwrap();
    near(
        time + (target - speed) / rate,
        expected,
        1e-6,
        "unloaded_start_time",
    );
}

#[test]
fn a_load_above_breakdown_stalls_the_motor() {
    let m = motor(constant(80.0));
    let running = m.steady_speed_rad_s(phase_v()).unwrap().unwrap();
    // Half the voltage makes a quarter of the torque: 57.7 N m at most.
    let dip = 0.5 * phase_v();
    assert!(m.breakdown(dip).torque_nm < 80.0);
    assert_eq!(m.steady_speed_rad_s(dip).unwrap(), None);
    let (time, speed) = drive(&m, running, dip, 1e-3, 10.0);
    assert_eq!(speed, 0.0);
    near(time, 2.589_445_713_925_113, 1e-5, "time_to_rest");
    // At rest it stays, and the network sees the locked rotor.
    assert_eq!(m.acceleration_rad_s2(0.0, dip).unwrap(), 0.0);
    assert_eq!(m.slip(speed), 1.0);
    let locked = m.current(m.slip(speed), C64::from_re(dip));
    near_c(
        locked,
        C64::from_re(dip) / C64::new(0.961_538_880_217_400_4, 1.565_931_957_414_144_6),
        1e-12,
        "stalled_current",
    );
    // The supply back at its full voltage turns it again: 106.6 N m at rest.
    let (_, back) = drive(&m, 0.0, phase_v(), 1e-3, 10.0);
    near(back, running, 1e-9, "reaccelerated_speed");
    // A load that needs more than that at rest keeps it stalled.
    let stuck = motor(constant(120.0));
    assert!(stuck.steady_speed_rad_s(phase_v()).unwrap().is_some());
    assert_eq!(drive(&stuck, 0.0, phase_v(), 1e-3, 1.0).1, 0.0);
    // And a load just inside breakdown does not stall it.
    let top = m.breakdown(phase_v()).torque_nm;
    let heavy = motor(constant(0.99 * top));
    let settled = heavy.steady_speed_rad_s(phase_v()).unwrap().unwrap();
    let (_, speed) = drive(&heavy, WS, phase_v(), 1e-3, 20.0);
    near(speed, settled, 1e-6, "just_inside_breakdown");
}

#[test]
fn data_that_describe_no_motor_are_refused() {
    let curve = |points: &[[f64; 2]]| LoadTorque::new(points.to_vec());
    for points in [
        &[[0.0, 1.0]][..],
        &[[1.0, 1.0], [2.0, 1.0]],
        &[[0.0, 1.0], [0.0, 2.0]],
        &[[0.0, 1.0], [5.0, -1.0]],
        &[[0.0, f64::NAN], [5.0, 1.0]],
    ] {
        assert!(
            matches!(curve(points), Err(RmsError::Invalid { .. })),
            "{points:?}"
        );
    }
    let model = InductionMotor::new(parameters()).unwrap();
    let short = curve(&[[0.0, 1.0], [0.9 * WS, 1.0]]).unwrap();
    assert!(RmsMotor::reduce(&model, W, 0.0, short).is_err());
    assert!(RmsMotor::reduce(&model, 0.0, 0.0, constant(1.0)).is_err());
    assert!(RmsMotor::reduce(&model, W, -1.0, constant(1.0)).is_err());
    let mut p = parameters();
    p.rotor_resistance_ohm = 0.0;
    let superconducting = InductionMotor::new(p).unwrap();
    assert!(RmsMotor::reduce(&superconducting, W, 0.0, constant(1.0)).is_err());
    let m = motor(constant(1.0));
    assert!(m.acceleration_rad_s2(WS, f64::NAN).is_err());
    let beyond = m.acceleration_rad_s2(1.01 * WS, phase_v());
    let Err(RmsError::OutOfDomain { value, range, .. }) = beyond else {
        panic!("{beyond:?}");
    };
    assert_eq!((value, range), (1.01 * WS, [0.0, WS]));
}

fn control() -> TapControl {
    TapControl {
        tap_min: -16,
        tap_max: 16,
        setpoint_v: 120.0,
        bandwidth_v: 2.0,
        delay_s: 30.0,
        repeat_delay_s: 5.0,
    }
}

#[test]
fn a_regulator_waits_out_its_delay_and_taps_once() {
    let mut state = TapState::new(control(), 0).unwrap();
    // One tap brings the voltage back into the band.
    let volts = |tap: i32| 118.5 * (1.0 + 0.00625 * f64::from(tap));
    let mut taps = Vec::new();
    let mut time = 0.0;
    while time < 120.0 {
        let step = state.advance(volts(state.tap()), 0.25).unwrap();
        time += step.elapsed_s;
        if let Some(moved) = step.moved {
            taps.push((time, moved));
        } else {
            assert_eq!(step.elapsed_s, 0.25);
        }
    }
    println!(
        "{{\"suite\":\"fs-phs/rms\",\"case\":\"tap_times\",\"count\":{}}}",
        taps.len()
    );
    assert_eq!(taps, [(30.0, TapMove::Raise)]);
    assert_eq!(state.tap(), 1);
    // One long step stops at the tap, not at its own end.
    let mut state = TapState::new(control(), 0).unwrap();
    assert_eq!(state.time_to_tap_s(118.5).unwrap(), Some(30.0));
    let step = state.advance(118.5, 100.0).unwrap();
    assert_eq!((step.elapsed_s, step.moved), (30.0, Some(TapMove::Raise)));
}

#[test]
fn a_short_or_reversed_excursion_starts_the_delay_again() {
    let mut state = TapState::new(control(), 0).unwrap();
    state.advance(118.0, 29.0).unwrap();
    assert_eq!(state.time_to_tap_s(118.0).unwrap(), Some(1.0));
    // Back in the band, whose edge belongs to it.
    assert_eq!(state.advance(119.0, 0.5).unwrap().moved, None);
    assert_eq!(state.time_to_tap_s(118.0).unwrap(), Some(30.0));
    state.advance(118.0, 29.0).unwrap();
    // The other side is a different excursion.
    assert_eq!(state.advance(122.0, 29.0).unwrap().moved, None);
    let step = state.advance(122.0, 29.0).unwrap();
    assert_eq!((step.elapsed_s, step.moved), (1.0, Some(TapMove::Lower)));
    assert_eq!(state.tap(), -1);
    // Still out on that side: the shorter delay applies to the next one.
    let step = state.advance(122.0, 29.0).unwrap();
    assert_eq!((step.elapsed_s, state.tap()), (5.0, -2));
}

#[test]
fn a_regulator_at_its_limit_stops() {
    let mut state = TapState::new(control(), 15).unwrap();
    assert_eq!(
        state.advance(100.0, 60.0).unwrap().moved,
        Some(TapMove::Raise)
    );
    assert_eq!(state.wanted(100.0), None);
    assert_eq!(state.time_to_tap_s(100.0).unwrap(), None);
    let step = state.advance(100.0, 600.0).unwrap();
    assert_eq!((step.elapsed_s, step.moved, state.tap()), (600.0, None, 16));
    // It still comes down.
    assert_eq!(state.wanted(130.0), Some(TapMove::Lower));
    let bad = |edit: fn(&mut TapControl)| {
        let mut c = control();
        edit(&mut c);
        TapState::new(c, 0).is_err()
    };
    assert!(bad(|c| c.delay_s = 0.0));
    assert!(bad(|c| c.bandwidth_v = f64::NAN));
    assert!(bad(|c| c.tap_min = 1));
    assert!(state.advance(f64::NAN, 1.0).is_err());
    assert!(state.advance(120.0, -1.0).is_err());
}
