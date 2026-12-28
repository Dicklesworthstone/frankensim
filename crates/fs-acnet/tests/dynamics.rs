//! fs-acnet's RMS dynamics (FE bead B-W2-ACNET-RMS.3). One JSONL verdict per
//! case.
//! - A motor on a stiff source against the closed-form time to each slip of its
//!   equivalent circuit, from standstill and from above synchronous speed.
//! - A motor in balance with its load stays; a disconnected one coasts down a
//!   straight line and starts again.
//! - A motor that starts on a generator set: the dips of voltage and frequency
//!   against numbers from a separate program, and the dip at a sensitive load.
//! - A load curve that ends below the running speed ends the run there.
//! - A load whose voltage falls below its declared minimum ends the run too.
//! - A step regulator's taps at the times its delays give.
//! - A network without a solution in the middle of a run is the solver's
//!   `NonConvergence` with its time, and no label.
//! - The same request gives the same report; each malformed request is refused.
//!
//! No-claim boundary: synthetic machines, balanced networks.

use std::f64::consts::TAU;

use fs_acnet::{
    AcNetError, Change, DelayedRegulator, DynamicEvent, DynamicGenerator, DynamicsControls,
    DynamicsEnd, DynamicsReport, Element, ElementKind, GeneratorCapability, InductionMotor,
    MotorShaft, NetworkSpec, NonlinearControls, PhasorConvention, RegulatedGenerator,
    RegulatorControl, RmsDynamics, StepRegulator, run_dynamics, solve,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;
use fs_phs::genset::{Genset, Governor, VoltageRegulator};
use fs_phs::rms::LoadTorque;
use fs_phs::wound_field::{Excitation, SustainedCurrent, WoundFieldCard, WoundFieldMachine};

/// One JSONL verdict; the detail is written escaped.
fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/dynamics\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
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

fn with_gate<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 16,
                kernel_id: 4137,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

fn run(spec: &NetworkSpec, study: &RmsDynamics) -> Result<DynamicsReport, AcNetError> {
    with_gate(&CancelGate::new(), |cx| run_dynamics(spec, study, cx))
}

const fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

const LINES: [&str; 3] = ["a", "b", "c"];
const LINE_V: f64 = 480.0;
/// Synchronous speed of two pole pairs at 60 Hz, in rad/s.
const SYNC: f64 = TAU * 30.0;
const INERTIA: f64 = 0.4;
const STATOR: C64 = c(0.4, 0.5);
const MAGNETIZING: C64 = c(0.0, 19.0);
const ROTOR: C64 = c(0.28, 0.8);

fn phase_v() -> f64 {
    LINE_V / 3f64.sqrt()
}

/// `volts` in phase `k` of the sequence a, b, c.
fn phasor(volts: f64, k: usize) -> C64 {
    let (sin, cos) = [0.0, -TAU / 3.0, TAU / 3.0][k].sin_cos();
    c(volts * cos, volts * sin)
}

fn motor(at: [&str; 3], slip: f64) -> Element {
    Element {
        id: "m".into(),
        kind: ElementKind::InductionMotor(InductionMotor {
            lines: at.map(String::from),
            stator_ohm: STATOR,
            magnetizing_ohm: MAGNETIZING,
            rotor_ohm: ROTOR,
            slip,
        }),
    }
}

fn z(id: String, a: &str, b: &str, z: C64) -> Element {
    Element {
        id,
        kind: ElementKind::Impedance {
            a: a.into(),
            b: b.into(),
            z,
        },
    }
}

fn spec(nodes: &[&str], elements: Vec<Element>) -> NetworkSpec {
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "n".into(),
        nodes: nodes.iter().map(|n| (*n).to_string()).collect(),
        elements,
    }
}

/// The motor on three ideal sources.
fn stiff(slip: f64) -> NetworkSpec {
    let mut elements: Vec<Element> = LINES
        .iter()
        .enumerate()
        .map(|(k, line)| Element {
            id: format!("v{line}"),
            kind: ElementKind::IdealSource {
                pos: (*line).into(),
                neg: "n".into(),
                emf: phasor(phase_v(), k),
            },
        })
        .collect();
    elements.push(motor(LINES, slip));
    spec(&["n", "a", "b", "c"], elements)
}

fn torque(points: &[[f64; 2]]) -> LoadTorque {
    LoadTorque::new(points.to_vec()).expect("the curve is well formed")
}

fn study(load: LoadTorque) -> RmsDynamics {
    RmsDynamics {
        motors: vec![MotorShaft {
            element: "m".into(),
            pole_pairs: 2,
            inertia_kg_m2: INERTIA,
            load,
        }],
        generator: None,
        regulators: Vec::new(),
        disconnected: Vec::new(),
        events: Vec::new(),
        watched: vec!["m".into()],
        state_of_charge: None,
        controls: DynamicsControls {
            horizon_s: 0.5,
            sample_s: 0.01,
            tolerance: 1e-9,
            emf_tol_v: 1e-9,
            max_solves: 200_000,
            solve: None,
        },
    }
}

/// `[k, a, b, c]` of the torque `k s / (a s^2 + b s + c)` at the phase voltage.
fn torque_terms() -> [f64; 4] {
    let ratio = MAGNETIZING / (STATOR + MAGNETIZING);
    let behind = ratio * STATOR;
    let (r, x) = (ROTOR.re, behind.im + ROTOR.im);
    [
        3.0 * ratio.norm_sq() * phase_v() * phase_v() * r / SYNC,
        behind.re * behind.re + x * x,
        2.0 * behind.re * r,
        r * r,
    ]
}

/// The time from slip `from` to `to` without a load: `J w dt = -ds / T(s)`.
fn time_to(from: f64, to: f64) -> f64 {
    let [k, a, b, c] = torque_terms();
    let whole = 0.5 * a * (from * from - to * to) + b * (from - to) + c * (from / to).ln();
    INERTIA * SYNC / k * whole
}

#[test]
fn a_motor_on_a_stiff_source_follows_the_closed_form() {
    let free = || torque(&[[0.0, 0.0], [400.0, 0.0]]);
    for (case, from, last) in [("start", 1.0, 0.02), ("overrun", -0.5, -0.02)] {
        let mut study = study(free());
        study.controls.horizon_s = time_to(from, last);
        study.controls.sample_s = 0.05 * study.controls.horizon_s;
        let r = run(&stiff(from), &study).expect("it runs");
        let worst = r
            .samples
            .iter()
            .map(|s| (time_to(from, s.motors[0].slip) - s.time_s).abs())
            .fold(0.0, f64::max);
        verdict(
            &format!("stiff/{case}"),
            worst < 1e-6 && r.samples.len() > 20 && r.end == DynamicsEnd::Horizon,
            &format!("{worst} s off at most over {} samples", r.samples.len()),
        );
        let slip = r.samples[r.samples.len() - 1].motors[0].slip;
        close(&format!("stiff/{case}-end"), slip, last, 1e-4);
        let [k, a, b, c] = torque_terms();
        let s = &r.samples[5].motors[0];
        let want = k * s.slip / ((a * s.slip + b) * s.slip + c);
        close(&format!("stiff/{case}-torque"), s.torque_nm, want, 1e-10);
    }
    // The source holds the terminals, so the start costs them nothing.
    let r = run(&stiff(1.0), &study(free())).expect("it runs");
    verdict(
        "stiff/no-dip",
        r.dips[0].dip.abs() < 1e-12,
        &format!("{:?}", r.dips[0]),
    );
}

#[test]
fn a_loaded_motor_stays_and_a_disconnected_one_coasts() {
    let [k, a, b, c] = torque_terms();
    let (slip, load) = (0.03, k * 0.03 / ((a * 0.03 + b) * 0.03 + c));
    let mut study = study(torque(&[[0.0, load], [400.0, load]]));
    let r = run(&stiff(slip), &study).expect("it runs");
    let speed = |s: usize| r.samples[s].motors[0].speed_rad_s;
    close(
        "rest/speed",
        speed(r.samples.len() - 1),
        SYNC * (1.0 - slip),
        1e-10,
    );

    let event = |time_s, on| {
        let element = "m".to_string();
        DynamicEvent {
            time_s,
            change: if on {
                Change::Connect { element }
            } else {
                Change::Disconnect { element }
            },
        }
    };
    study.events = vec![event(0.1, false), event(0.155, true)];
    let r = run(&stiff(slip), &study).expect("it runs");
    let at = |t: f64| {
        let same = r.samples.iter().filter(|s| (s.time_s - t).abs() < 1e-12);
        same.map(|s| s.motors[0]).collect::<Vec<_>>()
    };
    let (open, shut) = (at(0.1), at(0.155));
    verdict(
        "coast/both-sides",
        open.len() == 2 && open[0].connected && !open[1].connected && shut.len() == 2,
        &format!("{open:?} {shut:?}"),
    );
    let slower = SYNC * (1.0 - slip) - load / INERTIA * 0.055;
    close("coast/speed", shut[0].speed_rad_s, slower, 1e-9);
    verdict(
        "coast/no-torque",
        shut[0].torque_nm == 0.0 && shut[1].torque_nm > load,
        &format!("{} then {} N m", shut[0].torque_nm, shut[1].torque_nm),
    );
    let last = r.samples[r.samples.len() - 1].motors[0].slip;
    close("coast/back", last, slip, 1e-3);
}

#[test]
fn a_run_ends_where_the_load_curve_does() {
    let mut study = study(torque(&[[0.0, 0.0], [100.0, 0.0]]));
    study.controls.horizon_s = 2.0;
    let r = run(&stiff(1.0), &study).expect("it runs");
    let DynamicsEnd::LeftDomain {
        time_s,
        variable,
        element,
        value,
    } = &r.end
    else {
        panic!("{:?}", r.end);
    };
    verdict(
        "domain/what",
        *variable == "shaft speed (rad/s)" && element == "m" && *value > 100.0,
        &format!("{:?}", r.end),
    );
    close(
        "domain/when",
        *time_s,
        time_to(1.0, 1.0 - 100.0 / SYNC),
        1e-6,
    );
}

const SETTLED: [f64; 2] = [0.999_778_14, 59.442_832_5];

fn generator() -> DynamicGenerator {
    let rated = TAU * 60.0 / 2.0;
    let machine = WoundFieldMachine::new(WoundFieldCard {
        rated_va: 100e3,
        rated_line_v: LINE_V,
        angular_frequency_rad_s: TAU * 60.0,
        pole_pairs: 2,
        xd_pu: 2.9,
        xd_transient_pu: 0.19,
        xd_subtransient_pu: 0.12,
        xq_pu: 1.7,
        xq_subtransient_pu: 0.15,
        td_transient_s: 0.1,
        td_subtransient_s: 0.01,
        tq_subtransient_s: 0.012,
        inertia_kg_m2: 1.5,
        excitation: Excitation::Pmg,
        sustained: Some(SustainedCurrent {
            current_pu: 3.0,
            duration_s: 10.0,
        }),
        dip_curve: None,
    })
    .expect("the datasheet is well formed");
    let regulator = VoltageRegulator {
        set_phase_v: phase_v(),
        gain: 8.0,
        integral_per_s: 40.0,
        exciter_time_s: 0.05,
        ceiling_v: 1500.0,
    };
    let governor = Governor {
        no_load_rad_s: 1.02 * rated,
        droop_rad_s_per_nm: 0.05 * rated / (80e3 / rated),
        time_constant_s: 0.15,
        max_torque_nm: 700.0,
    };
    DynamicGenerator {
        generator: RegulatedGenerator {
            id: "g".into(),
            lines: LINES.map(String::from),
            neutral: "n".into(),
            set_line_v: LINE_V,
            rated_line_v: LINE_V,
            z2_ohm: c(0.01, 0.3),
            z0_ohm: c(0.02, 0.07),
            capability: Some(GeneratorCapability {
                apparent_va: 100e3,
                power_w: 80e3,
            }),
        },
        genset: Genset::new(machine, regulator, governor).expect("the controls are well formed"),
    }
}

/// The generator, a load on its terminals and the motor behind a feeder.
fn island(slip: f64) -> NetworkSpec {
    let built = generator().generator.elements().expect("it is well formed");
    let mut nodes = vec!["n", "a", "b", "c", "ma", "mb", "mc"];
    nodes.extend(built.star.as_deref());
    let mut elements = built.elements;
    for line in LINES {
        elements.push(z(format!("load-{line}"), line, "n", c(4.0, 3.0)));
        let end = format!("m{line}");
        elements.push(z(format!("feeder-{line}"), line, &end, c(0.05, 0.02)));
    }
    elements.push(motor(["ma", "mb", "mc"], slip));
    spec(&nodes, elements)
}

/// The motor starts after a tenth of a second against a fan's torque.
fn start_on_the_generator() -> RmsDynamics {
    let fan: Vec<[f64; 2]> = (0..=400)
        .map(|k| {
            let speed = 0.55 * f64::from(k);
            [speed, 60.0 * (speed / 200.0) * (speed / 200.0)]
        })
        .collect();
    let mut study = study(torque(&fan));
    study.generator = Some(generator());
    study.disconnected = vec!["m".into()];
    study.events = vec![DynamicEvent {
        time_s: 0.1,
        change: Change::Connect {
            element: "m".into(),
        },
    }];
    study.watched = vec!["load-b".into(), "m".into()];
    study.controls.horizon_s = 3.0;
    study.controls.tolerance = 1e-7;
    study.state_of_charge = Some(0.375);
    study
}

#[test]
fn a_motor_start_on_a_generator_dips_voltage_and_frequency() {
    let study = start_on_the_generator();
    let r = run(&island(1.0), &study).expect("it runs");
    let g = r.generator_dip.expect("a generator feeds it");
    // 36.9 kW on the droop from 61.2 Hz.
    close("generator/before-hz", g.before_hz, 59.817_6, 1e-9);
    close("generator/before-v", g.before_v, phase_v(), 1e-9);
    // From a separate program with the same equations and fixed steps.
    close(
        "generator/lowest-v",
        g.lowest_v / phase_v(),
        0.716_254_86,
        1e-5,
    );
    close("generator/lowest-hz", g.lowest_hz, 56.449_0, 1e-5);
    close("generator/lowest-v-at", g.lowest_v_at_s, 0.22, 1e-9);
    close("generator/lowest-hz-at", g.lowest_hz_at_s, 0.60, 1e-9);
    let first = r
        .samples
        .iter()
        .position(|s| s.motors[0].connected)
        .expect("it starts");
    let (off, on) = (&r.samples[first - 1], &r.samples[first]);
    verdict(
        "generator/both-sides",
        (off.time_s - 0.1).abs() < 1e-12 && (on.time_s - 0.1).abs() < 1e-12,
        &format!("{} and {}", off.time_s, on.time_s),
    );
    close(
        "generator/at-once-v",
        on.watched_v[0] / phase_v(),
        0.857_801_274,
        1e-7,
    );
    close(
        "generator/at-once-a",
        on.motors[0].current_a,
        161.432_567,
        1e-7,
    );
    close(
        "generator/at-once-nm",
        on.motors[0].torque_nm,
        107.243_929,
        1e-7,
    );
    let end = &r.samples[r.samples.len() - 1];
    let g = end.generator.expect("a generator feeds it");
    close("generator/end-v", g.voltage_v / phase_v(), SETTLED[0], 1e-5);
    close("generator/end-hz", g.frequency_hz, SETTLED[1], 1e-5);
    close(
        "generator/end-speed",
        end.motors[0].speed_rad_s,
        184.364_911,
        1e-5,
    );

    // The sensitive load sees the terminals' dip, the motor a deeper one.
    close("sensitive/dip", r.dips[0].dip, 1.0 - 0.716_254_86, 1e-4);
    close("sensitive/motor", 1.0 - r.dips[1].dip, 0.696_113_3, 1e-4);
    verdict(
        "charge/recorded",
        r.state_of_charge == Some(0.375),
        &format!("{:?}", r.state_of_charge),
    );

    let again = run(&island(1.0), &study).expect("it runs");
    verdict("again", again == r, "a second run gives the same report");

    let mut calm = study;
    calm.events.clear();
    calm.controls.horizon_s = 0.5;
    let r = run(&island(1.0), &calm).expect("it runs");
    let g = r.generator_dip.expect("a generator feeds it");
    verdict(
        "generator/calm",
        g.before_v - g.lowest_v < 1e-6 && g.before_hz - g.lowest_hz < 1e-6,
        &format!("{g:?}"),
    );
}

/// Two constant-power loads behind half an ohm; the second is not connected.
fn weak_bus() -> (NetworkSpec, RmsDynamics) {
    let load = |id: &str, watts: f64| Element {
        id: id.into(),
        kind: ElementKind::ZipLoad {
            a: "l".into(),
            b: "n".into(),
            v_ref_v: 240.0,
            s_ref_va: c(watts, 0.0),
            zip_p: [0.0, 0.0, 1.0],
            zip_q: [0.0, 0.0, 1.0],
            v_min_v: 150.0,
        },
    };
    // The most 240 V gives behind half an ohm is 28.8 kW.
    let source = Element {
        id: "s".into(),
        kind: ElementKind::TheveninSource {
            pos: "l".into(),
            neg: "n".into(),
            emf: c(240.0, 0.0),
            z: c(0.5, 0.0),
        },
    };
    let elements = vec![source, load("first", 1e4), load("more", 3e4)];
    let mut study = study(torque(&[[0.0, 0.0], [400.0, 0.0]]));
    study.motors.clear();
    study.watched = vec!["first".into()];
    study.disconnected = vec!["more".into()];
    study.controls.horizon_s = 0.1;
    study.controls.solve = Some(NonlinearControls {
        voltage_tol_v: 1e-9,
        power_tol_va: 1e-6,
        fixed_point_max_iterations: 200,
        anderson_depth: 4,
        newton_max_iterations: 30,
    });
    (spec(&["n", "l"], elements), study)
}

#[test]
fn a_load_below_its_minimum_voltage_ends_the_run() {
    let (spec, mut study) = weak_bus();
    study.events = vec![DynamicEvent {
        time_s: 0.045,
        change: Change::SourceVoltage {
            element: "s".into(),
            emf_v: c(170.0, 0.0),
        },
    }];
    let r = run(&spec, &study).expect("it reports where it left");
    let DynamicsEnd::LeftDomain {
        time_s,
        variable,
        element,
        value,
    } = &r.end
    else {
        panic!("{:?}", r.end);
    };
    // V^2 - 170 V + 5000 = 0, the upper root, below the declared 150 V.
    close("minimum/volts", *value, 85.0 + 2225.0_f64.sqrt(), 1e-8);
    verdict(
        "minimum/where",
        *variable == "load voltage (V)" && element == "first" && (time_s - 0.045).abs() < 1e-12,
        &format!("{:?}", r.end),
    );
    // The last sample is the one before the event.
    let last = &r.samples[r.samples.len() - 1];
    verdict(
        "minimum/last-sample",
        (last.time_s - time_s).abs() < 1e-12 && last.watched_v[0] > 216.0,
        &format!("{last:?}"),
    );
}

#[test]
fn a_network_without_a_solution_is_the_solvers_refusal() {
    let (spec, mut study) = weak_bus();
    let r = run(&spec, &study).expect("the first load is carried");
    // V^2 - 240 V + 5000 = 0, the upper root.
    let upper = 120.0 + (120.0_f64 * 120.0 - 5000.0).sqrt();
    close("unsolved/first", r.dips[0].before_v, upper, 1e-9);
    study.events = vec![DynamicEvent {
        time_s: 0.045,
        change: Change::Connect {
            element: "more".into(),
        },
    }];
    let refused = run(&spec, &study).expect_err("40 kW is more than there is");
    verdict(
        "unsolved/refused",
        matches!(&refused, AcNetError::DynamicsStopped { time_s, cause }
            if (time_s - 0.045).abs() < 1e-12
                && matches!(**cause, AcNetError::NonConvergence { .. })),
        &format!("{refused:?}"),
    );
    verdict(
        "unsolved/no-label",
        !refused.to_string().contains("collapse"),
        &refused.to_string(),
    );
}

#[test]
fn a_regulator_taps_after_its_delays() {
    let source = Element {
        id: "s".into(),
        kind: ElementKind::IdealSource {
            pos: "h".into(),
            neg: "n".into(),
            emf: c(240.0, 0.0),
        },
    };
    let regulator = Element {
        id: "r".into(),
        kind: ElementKind::StepRegulator(StepRegulator {
            source: "h".into(),
            load: "l".into(),
            common: "n".into(),
            ratio_per_step: 0.006_25,
            tap: 0,
            z_ohm: c(0.001, 0.0),
        }),
    };
    let spec = spec(
        &["n", "h", "l"],
        vec![source, regulator, z("load".into(), "l", "n", c(20.0, 0.0))],
    );
    let mut study = study(torque(&[[0.0, 0.0], [400.0, 0.0]]));
    study.motors.clear();
    study.watched = vec!["load".into()];
    study.regulators = vec![DelayedRegulator {
        control: RegulatorControl {
            element: "r".into(),
            tap_min: -16,
            tap_max: 16,
            setpoint_v: 240.0,
            bandwidth_v: 3.0,
            line_drop_ohm: C64::ZERO,
        },
        delay_s: 2.0,
        repeat_delay_s: 0.4,
    }];
    study.events = vec![DynamicEvent {
        time_s: 1.0,
        change: Change::SourceVoltage {
            element: "s".into(),
            emf_v: c(228.0, 0.0),
        },
    }];
    study.controls.horizon_s = 8.0;
    study.controls.sample_s = 0.25;
    let r = run(&spec, &study).expect("it runs");
    // 228 V needs 8 steps of 5/8 % to pass 238.5 V.
    let off = r
        .tap_changes
        .iter()
        .zip(1_i32..)
        .map(|(change, tap)| {
            assert_eq!(change.tap, tap);
            (change.time_s - (3.0 + 0.4 * f64::from(tap - 1))).abs()
        })
        .fold(0.0, f64::max);
    verdict(
        "taps/times",
        r.tap_changes.len() == 8 && off < 1e-9,
        &format!("{:?}", r.tap_changes),
    );
    let last = &r.samples[r.samples.len() - 1];
    close(
        "taps/voltage",
        last.watched_v[0],
        228.0 * 1.05 * 20.0 / 20.001,
        1e-9,
    );
    close("taps/dip", r.dips[0].lowest_v, 228.0 * 20.0 / 20.001, 1e-9);
    verdict("taps/last", last.taps == [8], &format!("{:?}", last.taps));
    // The network the report gives has the taps of its last sample.
    let steady = with_gate(&CancelGate::new(), |cx| solve(&r.end_network, cx)).expect("it solves");
    let volts = steady.node_voltages.iter().find(|n| n.node == "l");
    close(
        "taps/network",
        volts.expect("the node is there").voltage.abs(),
        last.watched_v[0],
        1e-12,
    );
}

#[test]
fn malformed_requests_are_refused() {
    type Edit = fn(&mut RmsDynamics);
    let connect = |study: &mut RmsDynamics, element: &str, time_s: f64| {
        study.events.push(DynamicEvent {
            time_s,
            change: Change::Connect {
                element: element.into(),
            },
        });
    };
    let edits: [(&str, Edit); 13] = [
        ("no-shaft", |s| s.motors.clear()),
        ("shaft-of-a-load", |s| s.motors[0].element = "load-a".into()),
        ("inertia", |s| s.motors[0].inertia_kg_m2 = 0.0),
        ("poles", |s| s.motors[0].pole_pairs = 0),
        ("tolerance", |s| s.controls.tolerance = 0.0),
        ("samples", |s| s.controls.sample_s = 1e-6),
        ("watched", |s| s.watched = vec!["nothing".into()]),
        ("unwatchable", |s| s.watched = vec!["g.a".into()]),
        ("out-twice", |s| s.disconnected.push("m".into())),
        ("own-elements", |s| s.disconnected.push("g.a".into())),
        ("charge", |s| s.state_of_charge = Some(1.5)),
        ("late", |s| s.events[0].time_s = 4.0),
        ("source", |s| {
            s.events[0].change = Change::SourceVoltage {
                element: "m".into(),
                emf_v: C64::ONE,
            };
        }),
    ];
    let refused = |case: &str, study: &RmsDynamics| {
        let result = run(&island(1.0), study).map(|r| r.end);
        verdict(
            &format!("malformed/{case}"),
            matches!(result, Err(AcNetError::BadDynamics { .. })),
            &format!("{result:?}"),
        );
    };
    for (case, edit) in edits {
        let mut study = start_on_the_generator();
        edit(&mut study);
        refused(case, &study);
    }
    let mut twice = start_on_the_generator();
    connect(&mut twice, "m", 0.2);
    refused("on-twice", &twice);
    let mut backwards = start_on_the_generator();
    backwards.disconnected.push("load-a".into());
    connect(&mut backwards, "load-a", 0.05);
    refused("order", &backwards);

    let mut other = start_on_the_generator();
    if let Some(g) = &mut other.generator {
        g.generator.set_line_v = 470.0;
    }
    let mut spec = island(1.0);
    let built = other.generator.as_ref().map(|g| g.generator.elements());
    let built = built.expect("there is one").expect("it is well formed");
    for element in built.elements {
        let own = spec.elements.iter_mut().find(|e| e.id == element.id);
        *own.expect("it has the same ids") = element;
    }
    let result = run(&spec, &other).map(|r| r.end);
    verdict(
        "malformed/two-set-voltages",
        matches!(result, Err(AcNetError::BadDynamics { .. })),
        &format!("{result:?}"),
    );

    let mut short = start_on_the_generator();
    short.controls.max_solves = 40;
    let result = run(&island(1.0), &short).map(|r| r.end);
    verdict(
        "budget",
        matches!(
            result,
            Err(AcNetError::DynamicsOutOfSolves { max_solves: 40 })
        ),
        &format!("{result:?}"),
    );
    let gate = CancelGate::new();
    gate.request();
    let spec = stiff(1.0);
    let study = study(torque(&[[0.0, 0.0], [400.0, 0.0]]));
    let result = with_gate(&gate, |cx| run_dynamics(&spec, &study, cx)).map(|r| r.end);
    verdict(
        "cancelled",
        matches!(result, Err(AcNetError::Cancelled)),
        &format!("{result:?}"),
    );
}
