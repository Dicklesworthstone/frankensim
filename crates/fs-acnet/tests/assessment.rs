//! fs-acnet's stability assessment (FE bead B-W2-ACNET-RMS.4). One JSONL verdict
//! per case. The slips and times come from a separate program with fixed steps.
//! - A motor on a weak source close to its largest torque: a short dip leaves it
//!   running, and a longer one of the same depth stalls it.
//! - One motor and load with two resting places: two starts, two answers.
//! - A run that ends too early does not settle.
//! - A motor on a generator set: the equilibrium of both, and the one after a load
//!   has gone.
//! - A tap that is still due, an event in the settled time, an equilibrium that
//!   nothing disturbs, and starts without one are refused.
//!
//! No-claim boundary: synthetic machines, balanced networks.

use std::f64::consts::TAU;

use fs_acnet::{
    AcNetError, Change, DelayedRegulator, DynamicEvent, DynamicGenerator, DynamicsControls,
    Element, ElementKind, GeneratorCapability, InductionMotor, InitialState, MotorShaft,
    NetworkSpec, PhasorConvention, RegulatedGenerator, RegulatorControl, RmsDynamics, STALLED,
    StabilityAssessment, StabilityControls, StabilityOutcome, StepRegulator, assess_stability,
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
        "{{\"suite\":\"fs-acnet/assessment\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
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

fn assess(
    spec: &NetworkSpec,
    study: &RmsDynamics,
    controls: &StabilityControls,
) -> Result<StabilityAssessment, AcNetError> {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 17,
                kernel_id: 4138,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        assess_stability(spec, study, controls, &cx)
    })
}

const fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

const LINES: [&str; 3] = ["a", "b", "c"];
/// Synchronous speed of two pole pairs at 60 Hz, in rad/s.
const SYNC: f64 = TAU * 30.0;

fn phase_v() -> f64 {
    480.0 / 3f64.sqrt()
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
            stator_ohm: c(0.4, 0.5),
            magnetizing_ohm: c(0.0, 19.0),
            rotor_ohm: c(0.28, 0.8),
            slip,
        }),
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

/// The motor behind 0.8 + j1.2 ohm of source impedance. It gives 141.45 N m at
/// most, at slip 0.107, and 38.3 N m at standstill.
fn weak(slip: f64) -> NetworkSpec {
    let mut elements: Vec<Element> = LINES
        .iter()
        .enumerate()
        .map(|(k, line)| Element {
            id: format!("v{line}"),
            kind: ElementKind::TheveninSource {
                pos: (*line).into(),
                neg: "n".into(),
                emf: phasor(phase_v(), k),
                z: c(0.8, 1.2),
            },
        })
        .collect();
    elements.push(motor(LINES, slip));
    spec(&["n", "a", "b", "c"], elements)
}

fn torque(points: &[[f64; 2]]) -> LoadTorque {
    LoadTorque::new(points.to_vec()).expect("the curve is well formed")
}

fn flat(nm: f64) -> LoadTorque {
    torque(&[[0.0, nm], [400.0, nm]])
}

/// The three source voltages at `share` of their own from `time_s`.
fn dip(time_s: f64, share: f64) -> impl Iterator<Item = DynamicEvent> {
    (0..3).map(move |k| DynamicEvent {
        time_s,
        change: Change::SourceVoltage {
            element: format!("v{}", LINES[k]),
            emf_v: phasor(share * phase_v(), k),
        },
    })
}

fn study(load: LoadTorque, horizon_s: f64) -> RmsDynamics {
    RmsDynamics {
        motors: vec![MotorShaft {
            element: "m".into(),
            pole_pairs: 2,
            inertia_kg_m2: 0.4,
            load,
        }],
        generator: None,
        regulators: Vec::new(),
        disconnected: Vec::new(),
        events: Vec::new(),
        watched: vec!["m".into()],
        state_of_charge: None,
        controls: DynamicsControls {
            horizon_s,
            sample_s: 0.005,
            tolerance: 1e-7,
            emf_tol_v: 1e-9,
            max_solves: 200_000,
            solve: None,
        },
    }
}

fn controls(initial: InitialState) -> StabilityControls {
    StabilityControls {
        initial,
        settled_over_s: 0.5,
        settled_within: 1e-4,
    }
}

fn settled(case: &str, a: &StabilityAssessment) -> f64 {
    let StabilityOutcome::Settles { to_equilibrium } = &a.outcome else {
        panic!("{case}: {:?}", a.outcome);
    };
    to_equilibrium.motors[0].slip
}

#[test]
fn a_dip_stalls_a_motor_near_its_largest_torque_when_it_lasts() {
    let equilibrium = controls(InitialState::Equilibrium);
    let mut study = study(flat(130.0), 3.0);
    study.events = dip(0.1, 0.9).chain(dip(0.4, 1.0)).collect();
    let a = assess(&weak(0.05), &study, &equilibrium).expect("it runs");
    close("short/start", a.slips[0], 0.065_530_109, 1e-6);
    close("short/back", settled("short", &a), 0.065_530_109, 1e-4);
    let deepest = (a.run.samples.iter())
        .map(|s| s.motors[0].slip)
        .fold(0.0, f64::max);
    verdict(
        "short/slowed",
        deepest > 0.08,
        &format!("slip {deepest} at most"),
    );

    study.events = dip(0.1, 0.9).chain(dip(0.6, 1.0)).collect();
    let a = assess(&weak(0.05), &study, &equilibrium).expect("it runs");
    let StabilityOutcome::LeavesDomain {
        variable,
        element,
        time_s,
        value,
    } = &a.outcome
    else {
        panic!("{:?}", a.outcome);
    };
    // Rest is at 1.9842 s, and a sample falls every 5 ms.
    verdict(
        "long/stall",
        *variable == STALLED && element == "m" && *value == 0.0 && (time_s - 1.985).abs() < 1e-9,
        &format!("{:?}", a.outcome),
    );
    // The voltage is back since 0.6 s, and the motor does not start again.
    let end = &a.run.samples[a.run.samples.len() - 1];
    verdict(
        "long/voltage-is-back",
        end.motors[0].connected && end.motors[0].torque_nm > 38.0 && end.time_s > 2.99,
        &format!("{:?}", end.motors[0]),
    );
}

#[test]
fn two_starts_settle_at_two_speeds() {
    // The load rises to 48 N m by 40 rad/s, more than the motor gives at a crawl.
    let study = study(torque(&[[0.0, 0.0], [40.0, 48.0], [400.0, 57.0]]), 8.0);
    for (case, from, to) in [
        ("running", 0.05, 0.016_029_471),
        ("crawling", 0.98, 0.791_687_742),
    ] {
        let a = assess(&weak(from), &study, &controls(InitialState::Carried)).expect("it runs");
        close(&format!("{case}/start"), a.slips[0], from, 1e-12);
        close(&format!("{case}/end"), settled(case, &a), to, 1e-5);
    }
    let mut short = study;
    short.controls.horizon_s = 0.6;
    let a = assess(&weak(0.98), &short, &controls(InitialState::Carried)).expect("it runs");
    let a_moving = matches!(&a.outcome, StabilityOutcome::DoesNotSettle { state_at_horizon }
        if (state_at_horizon.time_s - 0.6).abs() < 1e-12);
    verdict("short-horizon", a_moving, &format!("{:?}", a.outcome));
}

#[test]
fn an_equilibrium_that_is_none_is_refused() {
    let mut study = study(flat(150.0), 3.0);
    study.events = dip(0.1, 0.9).collect();
    let equilibrium = controls(InitialState::Equilibrium);
    let reason = |r: Result<StabilityAssessment, AcNetError>| match r {
        Err(AcNetError::EquilibriumNotFound { element, reason }) if element == "m" => reason,
        other => panic!("{:?}", other.map(|a| a.outcome)),
    };
    // 150 N m is more than the motor has.
    let none = reason(assess(&weak(0.05), &study, &equilibrium));
    study.motors[0].load = flat(60.0);
    let beyond = reason(assess(&weak(0.55), &study, &equilibrium));
    verdict(
        "none/and-beyond",
        none.starts_with("no slips") && beyond.contains("beyond its largest torque"),
        &format!("{none}; {beyond}"),
    );
    // The same load from a running motor's slip has one.
    let a = assess(&weak(0.05), &study, &equilibrium).expect("it runs");
    close("none/running", a.slips[0], 0.019_150_742, 1e-6);
}

fn on_a_generator(slip: f64) -> (NetworkSpec, RmsDynamics) {
    let rated = SYNC;
    let machine = WoundFieldMachine::new(WoundFieldCard {
        rated_va: 100e3,
        rated_line_v: 480.0,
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
    let genset = Genset::new(
        machine,
        VoltageRegulator {
            set_phase_v: phase_v(),
            gain: 8.0,
            integral_per_s: 40.0,
            exciter_time_s: 0.05,
            ceiling_v: 1500.0,
        },
        Governor {
            no_load_rad_s: 1.02 * rated,
            droop_rad_s_per_nm: 0.05 * rated / (80e3 / rated),
            time_constant_s: 0.15,
            max_torque_nm: 700.0,
        },
    )
    .expect("the controls are well formed");
    let generator = RegulatedGenerator {
        id: "g".into(),
        lines: LINES.map(String::from),
        neutral: "n".into(),
        set_line_v: 480.0,
        rated_line_v: 480.0,
        z2_ohm: c(0.01, 0.3),
        z0_ohm: c(0.02, 0.07),
        // The machine's derated rating, as in the droop and dynamics tests.
        capability: Some(GeneratorCapability {
            apparent_va: 100e3,
            power_w: 80e3,
        }),
    };
    let built = generator.elements().expect("it is well formed");
    let mut nodes = vec!["n", "a", "b", "c", "ma", "mb", "mc"];
    nodes.extend(built.star.as_deref());
    let mut elements = built.elements;
    for line in LINES {
        for (id, to, z) in [
            (format!("load-{line}"), "n".to_string(), c(4.0, 3.0)),
            (format!("feeder-{line}"), format!("m{line}"), c(0.05, 0.02)),
        ] {
            let a = line.to_string();
            elements.push(Element {
                id,
                kind: ElementKind::Impedance { a, b: to, z },
            });
        }
    }
    elements.push(motor(["ma", "mb", "mc"], slip));
    let fan = (0..=400).map(|k| {
        let speed = 0.55 * f64::from(k);
        [speed, 60.0 * (speed / 200.0) * (speed / 200.0)]
    });
    let mut study = study(torque(&fan.collect::<Vec<_>>()), 6.0);
    study.generator = Some(DynamicGenerator { generator, genset });
    study.controls.sample_s = 0.02;
    study.events = LINES
        .iter()
        .map(|line| DynamicEvent {
            time_s: 0.1,
            change: Change::Disconnect {
                element: format!("load-{line}"),
            },
        })
        .collect();
    (spec(&nodes, elements), study)
}

#[test]
fn a_motor_and_its_generator_find_their_equilibrium_together() {
    let (spec, study) = on_a_generator(0.03);
    let a = assess(&spec, &study, &controls(InitialState::Equilibrium)).expect("it runs");
    let (first, last) = (&a.run.samples[0], &a.run.samples[a.run.samples.len() - 1]);
    let hz = |s: &fs_acnet::DynamicsSample| s.generator.expect("it feeds the motor").frequency_hz;
    close("generator/start-slip", a.slips[0], 0.012_741_996, 1e-4);
    close("generator/start-hz", hz(first), 59.442_826_8, 1e-6);
    close(
        "generator/start-speed",
        first.motors[0].speed_rad_s,
        184.365_642,
        1e-6,
    );
    // Without the other load the engine runs faster on its droop.
    close(
        "generator/end-slip",
        settled("generator", &a),
        0.013_653_405_6,
        1e-3,
    );
    close("generator/end-hz", hz(last), 60.799_801, 1e-5);
    let v = last.generator.expect("it feeds the motor").voltage_v;
    close("generator/end-v", v, phase_v(), 1e-4);
}

#[test]
fn a_study_that_cannot_say_where_it_goes_is_refused() {
    let refused = |case: &str, spec: &NetworkSpec, study: &RmsDynamics, c: &StabilityControls| {
        let result = assess(spec, study, c).map(|a| a.outcome);
        verdict(
            case,
            matches!(result, Err(AcNetError::BadDynamics { .. })),
            &format!("{result:?}"),
        );
    };
    let carried = controls(InitialState::Carried);
    let mut study = study(flat(60.0), 1.0);
    refused(
        "refused/nothing-disturbs",
        &weak(0.05),
        &study,
        &controls(InitialState::Equilibrium),
    );
    study.events = dip(0.7, 0.9).collect();
    refused("refused/event-in-the-end", &weak(0.05), &study, &carried);
    study.events.clear();
    for (case, over, within) in [("time", 0.0, 1e-4), ("size", 0.5, f64::NAN)] {
        let c = StabilityControls {
            settled_over_s: over,
            settled_within: within,
            ..carried
        };
        refused(&format!("refused/{case}"), &weak(0.05), &study, &c);
    }

    // The voltage is out of the band, and its tap comes after the horizon.
    let mut spec = weak(0.05);
    spec.nodes.push("r".into());
    spec.elements.push(Element {
        id: "t".into(),
        kind: ElementKind::StepRegulator(StepRegulator {
            source: "a".into(),
            load: "r".into(),
            common: "n".into(),
            ratio_per_step: 0.006_25,
            tap: 0,
            z_ohm: c(0.001, 0.0),
        }),
    });
    spec.elements.push(Element {
        id: "lamp".into(),
        kind: ElementKind::Impedance {
            a: "r".into(),
            b: "n".into(),
            z: c(500.0, 0.0),
        },
    });
    study.regulators = vec![DelayedRegulator {
        control: RegulatorControl {
            element: "t".into(),
            tap_min: -16,
            tap_max: 16,
            setpoint_v: 300.0,
            bandwidth_v: 4.0,
            line_drop_ohm: C64::ZERO,
        },
        delay_s: 30.0,
        repeat_delay_s: 5.0,
    }];
    refused("refused/tap-still-due", &spec, &study, &carried);
}
