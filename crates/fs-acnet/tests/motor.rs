//! fs-acnet sequence-correct induction motor (FE B-W1-ACNET-04C). O1: the
//! per-phase circuit computed here, apart from the solver, for a 460 V
//! motor: the locked-rotor snapshot behind a line, running current, a
//! supply with a negative-sequence part, a supply turning backwards, and
//! one lost line. O0: the power absorbed is the stator, core and rotor
//! losses plus the converted power. Planted: the balanced equivalent of the
//! same motor hides the unbalanced current. Refusals of malformed motors
//! and of every fault study. One JSONL verdict per case.
//!
//! No-claim boundary: one constant-parameter circuit. Not evidence of a
//! real motor's parameters, slip or temperature rise.

use fs_acnet::{
    AcNetError, DrivingPoint, Element, ElementCurrents, ElementKind, FaultBranch, FaultPreparation,
    FaultRegime, InductionMotor, NetworkReport, NetworkSpec, PhasorConvention, Prefault, factor,
    prepare_fault, solve, x_over_r,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/motor\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0,
                kernel_id: 0x04c1,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

const fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

fn polar(mag: f64, deg: f64) -> C64 {
    let r = deg.to_radians();
    c(mag * r.cos(), mag * r.sin())
}

fn near(a: C64, b: C64, rel: f64) -> bool {
    (a - b).abs() <= rel * a.abs().max(b.abs())
}

fn el(id: &str, kind: ElementKind) -> Element {
    Element {
        id: id.to_string(),
        kind,
    }
}

const STATOR: C64 = c(0.641, 1.106);
const MAGNETIZING: C64 = c(0.0, 26.3);
const ROTOR: C64 = c(0.332, 0.464);
const SLIP: f64 = 0.022;

fn motor(slip: f64) -> InductionMotor {
    InductionMotor {
        lines: ["a", "b", "c"].map(String::from),
        stator_ohm: STATOR,
        magnetizing_ohm: MAGNETIZING,
        rotor_ohm: ROTOR,
        slip,
    }
}

/// The circuit of the module docs, written again here.
fn circuit(m: &InductionMotor, slip: f64) -> C64 {
    let rotor = c(m.rotor_ohm.re / slip, m.rotor_ohm.im);
    m.stator_ohm + C64::ONE / (C64::ONE / m.magnetizing_ohm + C64::ONE / rotor)
}

/// Sources `emf` to `gnd` behind `line` in each phase, and `m` on a, b, c.
/// A line in `open` is an open switch instead.
fn supplied(emf: [C64; 3], line: C64, open: Option<usize>, m: InductionMotor) -> NetworkSpec {
    let mut elements = vec![el("m", ElementKind::InductionMotor(m))];
    let mut nodes = vec!["gnd".to_string()];
    for (k, phase) in ["a", "b", "c"].iter().enumerate() {
        let (s, a) = (format!("s{phase}"), (*phase).to_string());
        nodes.extend([s.clone(), a.clone()]);
        elements.push(el(
            &format!("v{phase}"),
            ElementKind::IdealSource {
                pos: s.clone(),
                neg: "gnd".into(),
                emf: emf[k],
            },
        ));
        let kind = if open == Some(k) {
            ElementKind::Switch {
                a: s,
                b: a,
                closed: false,
            }
        } else {
            ElementKind::Impedance {
                a: s,
                b: a,
                z: line,
            }
        };
        elements.push(el(&format!("w{phase}"), kind));
    }
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes,
        elements,
    }
}

fn run(spec: &NetworkSpec) -> NetworkReport {
    with_cx(|cx| solve(spec, cx)).expect("a solution")
}

fn lines(report: &NetworkReport) -> [C64; 3] {
    let e = report.elements.iter().find(|e| e.id == "m").expect("m");
    match &e.currents {
        ElementCurrents::Computed(i) => [i[0], i[1], i[2]],
        ElementCurrents::Indeterminate(why) => panic!("{why:?}"),
    }
}

/// A set from its positive- and negative-sequence parts and a common part.
fn set(v1: C64, v2: C64, v0: C64) -> [C64; 3] {
    let (a, a2) = (polar(1.0, 120.0), polar(1.0, 240.0));
    [v0 + v1 + v2, v0 + v1 * a2 + v2 * a, v0 + v1 * a + v2 * a2]
}

const LINE: C64 = c(0.05, 0.03);

#[test]
fn a_locked_rotor_snapshot_and_running_current() {
    let v = c(460.0 / 3f64.sqrt(), 0.0);
    let zero = C64::ZERO;
    let locked = run(&supplied(set(v, zero, zero), LINE, None, motor(1.0)));
    let expect = v / (LINE + circuit(&motor(1.0), 1.0));
    let got = lines(&locked);
    let operation = motor(1.0).operation("m", &locked).expect("operation");
    let ok = (0..3).all(|k| near(got[k], set(expect, zero, zero)[k], 1e-12))
        && operation.converted_w == 0.0
        && near(operation.z_positive_ohm, operation.z_negative_ohm, 1e-15);
    verdict("locked_rotor", ok, &format!("{} A", got[0].abs()));

    // Computed apart from this code, with no line: 18.891948545 A at
    // -33.682609643 degrees.
    let running = run(&supplied(
        set(v, zero, zero),
        c(1e-9, 0.0),
        None,
        motor(SLIP),
    ));
    let i = lines(&running)[0];
    let ok = (i.abs() - 18.891_948_545).abs() < 1e-7
        && (i.im.atan2(i.re).to_degrees() + 33.682_609_643).abs() < 1e-7;
    verdict("running", ok, &format!("{} A", i.abs()));
}

#[test]
fn unbalance_draws_its_negative_sequence_current() {
    // 3 % negative sequence, and a common part no line current can follow.
    let (v1, v2) = (polar(265.6, 10.0), polar(0.03 * 265.6, 75.0));
    let m = motor(SLIP);
    let report = run(&supplied(set(v1, v2, c(11.0, -7.0)), LINE, None, m.clone()));
    let (z1, z2) = (circuit(&m, SLIP), circuit(&m, 2.0 - SLIP));
    let (i1, i2) = (v1 / (LINE + z1), v2 / (LINE + z2));
    let got = lines(&report);
    let op = m.operation("m", &report).expect("operation");
    let ok = (0..3).all(|k| near(got[k], set(i1, i2, C64::ZERO)[k], 1e-11))
        && near(op.currents.positive, i1, 1e-11)
        && near(op.currents.negative, i2, 1e-10)
        && op.currents.zero.abs() < 1e-9;
    let ratio = i2.abs() / i1.abs();
    verdict(
        "negative_sequence",
        ok,
        &format!("I2/I1 = {ratio} at 3 % V2"),
    );

    // Planted: the balanced equivalent of the same motor (its Z_1 in every
    // phase) carries only the voltage's own 3 %.
    let balanced = v2.abs() / (LINE + z1).abs() / i1.abs();
    let ok = ratio > 5.0 * balanced && (balanced - 0.03).abs() < 1e-12;
    verdict("balanced_equivalent_hides_it", ok, &format!("{balanced}"));

    // O0: where the power goes. No core loss in this magnetizing branch.
    let absorbed = report.elements.iter().find(|e| e.id == "m");
    let absorbed = absorbed.and_then(|e| e.power_absorbed).expect("power").re;
    let stator = 3.0 * STATOR.re * (i1.norm_sq() + i2.norm_sq());
    let out = stator + op.rotor_loss_positive_w + op.rotor_loss_negative_w + op.converted_w;
    let ok = (absorbed - out).abs() < 1e-9 * absorbed
        && op.rotor_loss_negative_w > 0.0
        && op.converted_w > 0.0;
    verdict(
        "power_balance",
        ok,
        &format!("{absorbed} W in, {out} W out"),
    );
}

#[test]
fn core_loss_closes_the_power_balance() {
    let mut m = motor(SLIP);
    m.magnetizing_ohm = c(1.5, 26.3);
    let v = polar(265.6, 0.0);
    let report = run(&supplied(
        set(v, C64::ZERO, C64::ZERO),
        LINE,
        None,
        m.clone(),
    ));
    let op = m.operation("m", &report).expect("operation");
    let i1 = op.currents.positive;
    let rotor = c(ROTOR.re / SLIP, ROTOR.im);
    let core = 3.0 * 1.5 * (i1 * rotor / (rotor + m.magnetizing_ohm)).norm_sq();
    let absorbed = report.elements.iter().find(|e| e.id == "m");
    let absorbed = absorbed.and_then(|e| e.power_absorbed).expect("power").re;
    let out = 3.0 * STATOR.re * i1.norm_sq() + core + op.rotor_loss_positive_w + op.converted_w;
    verdict(
        "core_loss",
        core > 0.0 && (absorbed - out).abs() < 1e-9 * absorbed,
        &format!("{core} W"),
    );
}

#[test]
fn a_lost_line_and_a_reversed_supply() {
    let v = c(265.6, 0.0);
    let m = motor(SLIP);
    let emf = set(v, C64::ZERO, C64::ZERO);
    // Line a open: V_bc across Z_1 + Z_2 and the two lines.
    let got = lines(&run(&supplied(emf, LINE, Some(0), m.clone())));
    let z = circuit(&m, SLIP) + circuit(&m, 2.0 - SLIP) + LINE.scale(2.0);
    let ib = (emf[1] - emf[2]) / z;
    let ok = got[0].abs() < 1e-9 && near(got[1], ib, 1e-11) && near(got[2], -ib, 1e-11);
    verdict("single_phasing", ok, &format!("{} A", ib.abs()));
    // A supply turning the other way is all negative sequence to the motor.
    let got = lines(&run(&supplied(
        [emf[0], emf[2], emf[1]],
        LINE,
        None,
        m.clone(),
    )));
    let i2 = v / (LINE + circuit(&m, 2.0 - SLIP));
    let ok = near(got[0], i2, 1e-11) && got[0].abs() > 5.0 * (v / circuit(&m, SLIP)).abs();
    verdict("reversed", ok, &format!("{} A", got[0].abs()));
}

#[test]
fn malformed_motors_and_fault_studies_are_refused() {
    type Edit = fn(&mut InductionMotor);
    let bad: [(&str, Edit); 8] = [
        ("slip_0", |m| m.slip = 0.0),
        ("slip_above_1", |m| m.slip = 1.01),
        ("slip_nan", |m| m.slip = f64::NAN),
        ("stator", |m| m.stator_ohm = c(-0.1, 1.0)),
        ("magnetizing", |m| m.magnetizing_ohm = c(1.0, 0.0)),
        ("rotor", |m| m.rotor_ohm = c(0.0, 0.4)),
        ("rotor_infinite", |m| m.rotor_ohm = c(f64::INFINITY, 0.4)),
        ("lines", |m| m.lines[1] = "a".into()),
    ];
    let emf = set(c(265.6, 0.0), C64::ZERO, C64::ZERO);
    for (case, edit) in bad {
        let mut m = motor(SLIP);
        edit(&mut m);
        let mut spec = supplied(emf, LINE, None, motor(SLIP));
        spec.elements[0].kind = ElementKind::InductionMotor(m);
        let e = with_cx(|cx| solve(&spec, cx)).expect_err("a refusal");
        let ok = matches!(&e, AcNetError::BadInductionMotor { element, .. } if element == "m");
        verdict(&format!("bad_{case}"), ok, &e.to_string());
    }

    // A running motor feeds a fault; its steady-state circuit would not.
    let spec = supplied(emf, LINE, None, motor(SLIP));
    let named = |e: &AcNetError| {
        matches!(e, AcNetError::Unsupported { element: Some(id), what }
            if id == "m" && what.contains("feeds a fault"))
    };
    let preparation = FaultPreparation {
        regime: FaultRegime::FirstCycle,
        prefault: Prefault::NoLoad,
        loads: vec![],
        motors: vec![],
        controls: vec![],
    };
    let branch = FaultBranch {
        id: "f".into(),
        from: "a".into(),
        to: "gnd".into(),
        z_ohm: C64::ZERO,
    };
    let at = DrivingPoint::ToReference("a".into());
    let undeclared = with_cx(|cx| prepare_fault(&spec, &preparation, cx));
    let ok = matches!(&undeclared, Err(AcNetError::MissingInput { element, input })
        if element == "m" && *input == "fault_representation");
    verdict(
        "undeclared_in_a_preparation",
        ok,
        &format!("{undeclared:?}"),
    );
    let refusals = with_cx(|cx| {
        [
            factor(&spec, cx).and_then(|n| n.fault(&[branch], cx).map(|_| ())),
            x_over_r(&spec, &at, cx).map(|_| ()),
        ]
    });
    let ok = refusals.iter().all(|r| r.as_ref().is_err_and(named));
    verdict("fault_studies", ok, &format!("{refusals:?}"));
}
