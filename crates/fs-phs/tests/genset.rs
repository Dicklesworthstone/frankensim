//! fs-phs's generator set (FE bead B-W2-ACNET-RMS.2) on an isolated resistive
//! load. One JSONL verdict per case.
//! - No step: the state stays where it is, at the frequency the droop gives.
//! - A small step against the linearized closed form `e^(A t)`, with `A` derived
//!   by hand; the difference falls with the square of the step.
//! - The shaft and governor alone against the damped oscillation in closed form.
//! - A doubled load: the dips of voltage and frequency against numbers from a
//!   separate program, the recovery, and what inertia and droop change.
//! - A shunt machine's field runs out where a PMG machine's does not.
//! - The regulator's integral part slows to a stop just past either clamp, with
//!   no jump in its rate, and stays stopped further out.
//! - Each malformed control and each operating point out of reach.
//!
//! The integration is this file's own Runge-Kutta. No-claim boundary: synthetic
//! machines and a balanced load.

use std::f64::consts::TAU;

use fs_math::c64::C64;
use fs_phs::genset::{Genset, GensetState, Governor, VoltageRegulator, WINDUP_BAND};
use fs_phs::rms::RmsError;
use fs_phs::wound_field::{
    Excitation, SustainedCurrent, WoundFieldCard, WoundFieldMachine, WoundFieldState,
};

/// One JSONL verdict; the detail is written escaped.
fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-phs/genset\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn close(case: &str, got: f64, want: f64, relative: f64) {
    verdict(
        case,
        (got - want).abs() <= relative * want.abs(),
        &format!("got {got}, want {want} within {relative}"),
    );
}

const RATED_VA: f64 = 100e3;
const LINE_V: f64 = 480.0;
/// Ohms per unit.
const BASE: f64 = LINE_V * LINE_V / RATED_VA;
const POLE_PAIRS: f64 = 2.0;
const OMEGA: f64 = TAU * 60.0;
const T_FIELD: f64 = 0.1;
const T_D: f64 = 0.01;
const T_Q: f64 = 0.012;
const INERTIA: f64 = 1.5;
const GAIN: f64 = 8.0;
const INTEGRAL: f64 = 40.0;
const EXCITER_S: f64 = 0.05;
const CEILING_V: f64 = 1500.0;
const ENGINE_S: f64 = 0.15;
/// Seconds per step of the integration.
const STEP_S: f64 = 1e-4;

fn phase_v() -> f64 {
    LINE_V / 3f64.sqrt()
}

/// 5 % of the rated speed over 80 kW.
fn droop() -> f64 {
    let rated = OMEGA / POLE_PAIRS;
    0.05 * rated / (80e3 / rated)
}

fn regulator() -> VoltageRegulator {
    VoltageRegulator {
        set_phase_v: phase_v(),
        gain: GAIN,
        integral_per_s: INTEGRAL,
        exciter_time_s: EXCITER_S,
        ceiling_v: CEILING_V,
    }
}

fn governor() -> Governor {
    Governor {
        no_load_rad_s: 1.02 * OMEGA / POLE_PAIRS,
        droop_rad_s_per_nm: droop(),
        time_constant_s: ENGINE_S,
        max_torque_nm: 700.0,
    }
}

fn machine(excitation: Excitation, inertia_kg_m2: f64) -> WoundFieldMachine {
    WoundFieldMachine::new(WoundFieldCard {
        rated_va: RATED_VA,
        rated_line_v: LINE_V,
        angular_frequency_rad_s: OMEGA,
        pole_pairs: 2,
        xd_pu: 2.9,
        xd_transient_pu: 0.19,
        xd_subtransient_pu: 0.12,
        xq_pu: 1.7,
        xq_subtransient_pu: 0.15,
        td_transient_s: T_FIELD,
        td_subtransient_s: T_D,
        tq_subtransient_s: T_Q,
        inertia_kg_m2,
        excitation,
        sustained: (excitation != Excitation::Shunt).then_some(SustainedCurrent {
            current_pu: 3.0,
            duration_s: 10.0,
        }),
        dip_curve: None,
    })
    .expect("the datasheet is well formed")
}

fn set() -> Genset {
    Genset::new(machine(Excitation::Pmg, INERTIA), regulator(), governor())
        .expect("the controls are well formed")
}

/// The terminal voltage with `ohm` in each phase: the current at no voltage is
/// `I(0)`, and `V = ohm I(V)` is linear in the two parts of `V`.
fn terminals(set: &Genset, state: &GensetState, angle_rad: f64, ohm: f64) -> C64 {
    let current = |v: C64| set.machine().current(&state.rotor, angle_rad, v).scale(ohm);
    let free = current(C64::ZERO);
    // Columns of `1 - ohm dI/dV`.
    let [re, im] = [C64::new(1.0, 0.0), C64::new(0.0, 1.0)].map(|e| e - (current(e) - free));
    let det = re.re.mul_add(im.im, -(im.re * re.im));
    C64::new(
        free.re.mul_add(im.im, -(im.re * free.im)) / det,
        re.re.mul_add(free.im, -(re.im * free.re)) / det,
    )
}

fn list(s: &GensetState) -> [f64; 7] {
    [
        s.rotor.transient_d_a,
        s.rotor.subtransient_d_a,
        s.rotor.subtransient_q_a,
        s.field_v,
        s.reset_v,
        s.speed_rad_s,
        s.shaft_nm,
    ]
}

fn state(x: [f64; 7]) -> GensetState {
    GensetState {
        rotor: WoundFieldState {
            transient_d_a: x[0],
            subtransient_d_a: x[1],
            subtransient_q_a: x[2],
        },
        field_v: x[3],
        reset_v: x[4],
        speed_rad_s: x[5],
        shaft_nm: x[6],
    }
}

/// The set on `ohm` per phase after `steps` steps, `each` called after every
/// one with the time, the terminal voltage and the state.
fn run(
    set: &Genset,
    from: (GensetState, f64),
    ohm: f64,
    steps: u32,
    mut each: impl FnMut(f64, f64, &GensetState),
) -> GensetState {
    let (start, angle_rad) = from;
    let slope = |x: [f64; 7]| {
        let s = state(x);
        list(&set.rates(&s, angle_rad, terminals(set, &s, angle_rad, ohm)))
    };
    let along = |x: [f64; 7], k: [f64; 7], h: f64| -> [f64; 7] {
        std::array::from_fn(|i| h.mul_add(k[i], x[i]))
    };
    let mut x = list(&start);
    for n in 1..=steps {
        let k1 = slope(x);
        let k2 = slope(along(x, k1, 0.5 * STEP_S));
        let k3 = slope(along(x, k2, 0.5 * STEP_S));
        let k4 = slope(along(x, k3, STEP_S));
        x = std::array::from_fn(|i| {
            let mean = (k1[i] + 2.0 * (k2[i] + k3[i]) + k4[i]) / 6.0;
            STEP_S.mul_add(mean, x[i])
        });
        let s = state(x);
        each(
            f64::from(n) * STEP_S,
            terminals(set, &s, angle_rad, ohm).abs(),
            &s,
        );
    }
    state(x)
}

/// The steady state on `ohm` per phase.
fn steady(set: &Genset, ohm: f64) -> (GensetState, f64) {
    set.equilibrium(C64::from_re(phase_v() / ohm))
        .expect("the load is within reach")
}

#[test]
fn without_a_step_the_state_stays() {
    let set = set();
    let from = steady(&set, 6.0);
    let v = terminals(&set, &from.0, from.1, 6.0);
    close("rest/voltage", v.abs(), phase_v(), 1e-12);
    // 38.4 kW is 48 % of 80 kW: 1.02 less 0.024 of 60 Hz.
    close("rest/frequency", set.frequency_hz(&from.0), 59.76, 1e-12);
    let after = run(&set, from, 6.0, 20_000, |_, _, _| {});
    let moved = list(&from.0)
        .iter()
        .zip(list(&after))
        .map(|(a, b)| (a - b).abs() / a.abs())
        .fold(0.0, f64::max);
    verdict("rest/stays", moved < 1e-9, &format!("{moved} after 2 s"));
}

type Matrix = [[f64; 7]; 7];

fn product(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..7).map(|k| a[i][k] * b[k][j]).sum()))
}

/// `e^(a t)` by its series at `t / 2^20`, squared twenty times.
fn exponential(a: &Matrix, t: f64) -> Matrix {
    let small: Matrix = a.map(|row| row.map(|x| x * t / f64::from(1 << 20)));
    let one: Matrix = std::array::from_fn(|i| std::array::from_fn(|j| f64::from(u8::from(i == j))));
    let mut sum = one;
    let mut term = one;
    for n in 1..=6 {
        term = product(&term, &small).map(|row| row.map(|x| x / f64::from(n)));
        for (s, t) in sum.iter_mut().flatten().zip(term.iter().flatten()) {
            *s += t;
        }
    }
    for _ in 0..20 {
        sum = product(&sum, &sum);
    }
    sum
}

/// The set on `ohm` per phase linearized by hand at `at`, and the row that gives
/// the change of the terminal voltage.
fn linearized(at: &GensetState, ohm: f64) -> (Matrix, [f64; 7]) {
    let [xd, x1, x2, xq, xq2] = [2.9, 0.19, 0.12, 1.7, 0.15].map(|x| x * BASE);
    // V_d = R I_d and V_q = R I_q with the machine's I_d and I_q, solved for
    // V_d and V_q per unit of a' + a'' and of b''.
    let whole = 1.0 + ohm * ohm / (x2 * xq2);
    let vd = [ohm / whole, ohm * ohm / x2 / whole];
    let vq = [ohm * ohm / xq2 / whole, -ohm / whole];
    let rotor = [
        at.rotor.transient_d_a + at.rotor.subtransient_d_a,
        at.rotor.subtransient_q_a,
    ];
    let value = |row: [f64; 2]| row[0] * rotor[0] + row[1] * rotor[1];
    let (d, q) = (value(vd), value(vq));
    let size = d.hypot(q);
    let per = [0, 1].map(|k| (d * vd[k] + q * vq[k]) / size);
    let volts = [per[0], per[0], per[1], 0.0, 0.0, 0.0, 0.0];
    // The load's torque is 3 V^2 / R over the rated speed.
    let torque = 6.0 * size * POLE_PAIRS / (ohm * OMEGA);
    let (y, y1, y2) = (1.0 / xd, 1.0 / x1 - 1.0 / xd, 1.0 / x2 - 1.0 / x1);
    let yq = 1.0 / xq2 - 1.0 / xq;
    let mut a = [[0.0; 7]; 7];
    a[0] = [vq[0] * y1 - 1.0, vq[0] * y1, vq[1] * y1, y, 0.0, 0.0, 0.0].map(|x| x / T_FIELD);
    a[1] = [vq[0] * y2, vq[0] * y2 - 1.0, vq[1] * y2, 0.0, 0.0, 0.0, 0.0].map(|x| x / T_D);
    a[2] = [vd[0] * yq, vd[0] * yq, vd[1] * yq - 1.0, 0.0, 0.0, 0.0, 0.0].map(|x| x / T_Q);
    a[3] = volts.map(|x| -GAIN * x / EXCITER_S);
    a[3][3] = -1.0 / EXCITER_S;
    a[3][4] = 1.0 / EXCITER_S;
    a[4] = volts.map(|x| -INTEGRAL * x);
    a[5] = volts.map(|x| -torque * x / INERTIA);
    a[5][6] = 1.0 / INERTIA;
    a[6][5] = -1.0 / (droop() * ENGINE_S);
    a[6][6] = -1.0 / ENGINE_S;
    (a, volts)
}

/// The largest difference of voltage and of speed from the linear answer after
/// a step from 6 ohm to `6 (1 - share)`, and the largest changes themselves.
fn against_linear(share: f64) -> ([f64; 2], [f64; 2]) {
    let set = set();
    let ohm = 6.0 * (1.0 - share);
    let from = steady(&set, 6.0);
    // The rotor's angle to the frame is that of the start: the terminals turn.
    let end = steady(&set, ohm).0;
    let (a, volts) = linearized(&end, ohm);
    let start: [f64; 7] = std::array::from_fn(|i| list(&from.0)[i] - list(&end)[i]);
    let (mut off, mut change) = ([0.0_f64; 2], [0.0_f64; 2]);
    let mut next = 500;
    let mut count = 0;
    run(&set, from, ohm, 10_000, |t, v, s| {
        count += 1;
        if count < next {
            return;
        }
        next += 500;
        let e = exponential(&a, t);
        let x: [f64; 7] = std::array::from_fn(|i| (0..7).map(|k| e[i][k] * start[k]).sum());
        let linear_v = phase_v() + volts.iter().zip(x).map(|(p, x)| p * x).sum::<f64>();
        let linear_speed = end.speed_rad_s + x[5];
        off[0] = off[0].max((v - linear_v).abs());
        off[1] = off[1].max((s.speed_rad_s - linear_speed).abs());
        change[0] = change[0].max((linear_v - phase_v()).abs());
        change[1] = change[1].max((linear_speed - from.0.speed_rad_s).abs());
    });
    (off, change)
}

#[test]
fn a_small_step_follows_the_linearized_closed_form() {
    let (whole, change) = against_linear(2e-3);
    let (half, _) = against_linear(1e-3);
    for (k, name) in ["voltage", "speed"].iter().enumerate() {
        verdict(
            &format!("small-step/{name}"),
            whole[k] < 0.01 * change[k] && change[k] > 0.0,
            &format!("{} against a change of {}", whole[k], change[k]),
        );
        let ratio = whole[k] / half[k];
        verdict(
            &format!("small-step/{name}-order"),
            ratio > 3.5 && ratio < 4.5,
            &format!("half the step has 1/{ratio} of the difference"),
        );
    }
}

#[test]
fn the_shaft_and_governor_swing_as_a_damped_oscillation() {
    let set = set();
    let (rest, angle_rad) = steady(&set, 6.0);
    let mut pushed = rest;
    pushed.speed_rad_s += 2.0;
    // The load's torque does not depend on the speed, so it stays.
    let decay = 0.5 / ENGINE_S;
    let turn = (1.0 / (INERTIA * droop() * ENGINE_S) - decay * decay).sqrt();
    let mut worst = 0.0_f64;
    run(&set, (pushed, angle_rad), 6.0, 5_000, |t, _, s| {
        let (sin, cos) = (turn * t).sin_cos();
        let want = 2.0 * (-decay * t).exp() * (cos + decay / turn * sin);
        worst = worst.max((s.speed_rad_s - rest.speed_rad_s - want).abs());
    });
    verdict(
        "swing",
        worst < 1e-8,
        &format!("{worst} rad/s off at most, {turn} rad/s"),
    );
}

/// The lowest voltage and frequency after the load of `ohm` replaces 6 ohm, and
/// the state after 4 s.
fn dips(set: &Genset, ohm: f64) -> (f64, f64, GensetState) {
    let (mut volts, mut hertz) = (f64::INFINITY, f64::INFINITY);
    let end = run(set, steady(set, 6.0), ohm, 40_000, |_, v, s| {
        volts = volts.min(v / phase_v());
        hertz = hertz.min(set.frequency_hz(s));
    });
    (volts, hertz, end)
}

#[test]
fn a_doubled_load_dips_the_voltage_and_the_frequency_and_they_recover() {
    let base = set();
    let (volts, hertz, end) = dips(&base, 3.0);
    // From a separate program with the same equations and its own steps.
    close("doubled/voltage", volts, 0.880_158_983, 1e-7);
    close("doubled/frequency", hertz, 55.575_186_796, 1e-7);
    let settled = base.frequency_hz(&steady(&base, 3.0).0);
    close("doubled/droop", settled, 58.32, 1e-9);
    close("doubled/settles", base.frequency_hz(&end), settled, 2e-5);
    let v = terminals(&base, &end, steady(&base, 6.0).1, 3.0).abs();
    close("doubled/recovers", v, phase_v(), 1e-3);

    let heavy = Genset::new(
        machine(Excitation::Pmg, 2.0 * INERTIA),
        regulator(),
        governor(),
    );
    let (same, higher, _) = dips(&heavy.expect("well formed"), 3.0);
    verdict(
        "doubled/inertia",
        higher > hertz + 0.5 && (same - volts).abs() < 1e-12,
        &format!("{higher} Hz against {hertz} Hz"),
    );
    let stiff = Governor {
        droop_rad_s_per_nm: 0.5 * droop(),
        ..governor()
    };
    let stiff = Genset::new(machine(Excitation::Pmg, INERTIA), regulator(), stiff)
        .expect("the controls are well formed");
    let (_, _, end) = dips(&stiff, 3.0);
    // Half the droop: 1.02 less 0.024 of 60 Hz.
    close("doubled/half-droop", stiff.frequency_hz(&end), 59.76, 1e-4);
}

#[test]
fn a_shunt_machine_runs_out_of_field() {
    let left = |excitation| {
        let set = Genset::new(machine(excitation, INERTIA), regulator(), governor())
            .expect("the controls are well formed");
        let mut last = 0.0;
        let end = run(&set, steady(&set, 6.0), 1.0, 15_000, |_, v, _| {
            last = v / phase_v();
        });
        (last, end.field_v)
    };
    let (pmg, pmg_field) = left(Excitation::Pmg);
    let (shunt, shunt_field) = left(Excitation::Shunt);
    close("ceiling/pmg-field", pmg_field, CEILING_V, 1e-9);
    close("ceiling/pmg", pmg, 0.805_298_693, 1e-6);
    close("ceiling/shunt", shunt, 0.148_843_175, 1e-6);
    verdict(
        "ceiling/shunt-collapses",
        shunt < 0.2 * pmg && shunt_field < 0.2 * pmg_field,
        &format!("{shunt} against {pmg}"),
    );
}

#[test]
fn what_is_out_of_reach_or_malformed_is_refused() {
    let small = VoltageRegulator {
        ceiling_v: 390.0,
        ..regulator()
    };
    let weak = Governor {
        max_torque_nm: 200.0,
        ..governor()
    };
    let current = C64::from_re(phase_v() / 6.0);
    for (case, regulator, governor, asked) in [
        ("field", small, governor(), "field voltage (V)"),
        ("torque", regulator(), weak, "shaft torque (N m)"),
    ] {
        let set = Genset::new(machine(Excitation::Pmg, INERTIA), regulator, governor)
            .expect("the controls are well formed");
        let result = set.equilibrium(current);
        verdict(
            &format!("reach/{case}"),
            matches!(&result, Err(RmsError::OutOfDomain { quantity, .. }) if *quantity == asked),
            &format!("{result:?}"),
        );
    }
    let driven = set().equilibrium(-current);
    verdict(
        "reach/driven",
        matches!(driven, Err(RmsError::OutOfDomain { .. })),
        &format!("{driven:?}"),
    );
    let refused = |case: &str, regulator: VoltageRegulator, governor: Governor| {
        let result = Genset::new(machine(Excitation::Pmg, INERTIA), regulator, governor);
        verdict(
            &format!("malformed/{case}"),
            matches!(result, Err(RmsError::Invalid { .. })),
            &format!("{:?}", result.map(|_| ())),
        );
    };
    let (r, g) = (regulator(), governor());
    refused(
        "no-reset",
        VoltageRegulator {
            integral_per_s: 0.0,
            ..r
        },
        g,
    );
    refused("gain", VoltageRegulator { gain: -1.0, ..r }, g);
    refused(
        "lag",
        VoltageRegulator {
            exciter_time_s: f64::NAN,
            ..r
        },
        g,
    );
    refused(
        "droop",
        r,
        Governor {
            droop_rad_s_per_nm: 0.0,
            ..g
        },
    );
    refused(
        "engine",
        r,
        Governor {
            max_torque_nm: f64::INFINITY,
            ..g
        },
    );
}

#[test]
fn the_integral_part_slows_to_a_stop_past_either_clamp_without_a_jump() {
    let set = set();
    let (start, angle_rad) = steady(&set, 6.0);
    let r = *set.regulator();
    let band_v = WINDUP_BAND * r.ceiling_v;
    for (name, share) in [("high", 0.9), ("low", 1.1)] {
        // A tenth below the set voltage pushes the field up to its ceiling, a
        // tenth above pushes it down to zero.
        let v = C64::from_re(share * r.set_phase_v);
        let error_v = r.set_phase_v - v.abs();
        let clamp_v = if error_v > 0.0 {
            set.field_ceiling_v(v.abs())
        } else {
            0.0
        };
        // The rate of the integral part with the asked field `past_v` beyond the
        // clamp, in the direction the error pushes it.
        let rate = |past_v: f64| {
            let asked_v = past_v.mul_add(error_v.signum(), clamp_v);
            let state = GensetState {
                reset_v: (-r.gain).mul_add(error_v, asked_v),
                ..start
            };
            set.rates(&state, angle_rad, v).reset_v
        };
        let free = r.integral_per_s * error_v;
        close(&format!("windup/{name}/within"), rate(-band_v), free, 1e-9);
        close(&format!("windup/{name}/at-clamp"), rate(0.0), free, 1e-9);
        close(
            &format!("windup/{name}/half"),
            rate(0.5 * band_v),
            0.5 * free,
            1e-6,
        );
        let stopped = [1.01, 10.0, 1e3].map(|k| rate(k * band_v));
        verdict(
            &format!("windup/{name}/stopped"),
            stopped.iter().all(|x| *x == 0.0),
            &format!("{stopped:?} past the band"),
        );
        // A step of a millionth of the band moves the rate by about a millionth
        // of its free value, at the clamp and at the end of the band.
        for at in [0.0, band_v] {
            let step = 1e-6 * band_v;
            let jump = (rate(at + step) - rate(at - step)).abs();
            verdict(
                &format!("windup/{name}/continuous"),
                jump <= 3e-6 * free.abs(),
                &format!("{jump} at {at} V past the clamp, free rate {free}"),
            );
        }
    }
}
