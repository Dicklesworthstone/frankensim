//! A three-phase induction motor in a prepared fault (`prepare_fault`; FE
//! B-W1-STUDY-03). O1, computed here apart from the solver: `E''` against the
//! voltage the running rotor's flux induces behind the motor's impedance, the
//! three-phase and the line-to-ground fault current at the motor's terminals
//! from sequence networks, and the driving-point X/R. O0: the prepared network
//! holds the prefault voltages and motor currents, on an unbalanced supply too,
//! and one-shot compensation equals the fault inserted directly. Planted: a
//! motor with a grounded star would feed the ground fault more. Refusals with
//! their typed errors. One JSONL verdict per case.
//!
//! No-claim boundary: the first cycle of one cage with constant parameters. The
//! EMFs do not decay here, and nothing is said of a real motor's impedance.

use fs_acnet::{
    AcNetError, DrivingPoint, Element, ElementCurrents, ElementKind, FaultBranch, FaultPreparation,
    FaultRegime, FaultRepresentation, InductionMotor, LoadFaultModel, LoadRepresentation,
    MotorFaultModel, NetworkReport, NetworkSpec, NonlinearControls, PhasorConvention, Prefault,
    PreparedFault, prepare_fault, solve, x_over_r,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/motor-fault\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0,
                kernel_id: 0x04cf,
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

fn near(a: C64, b: C64, rel: f64) -> bool {
    (a - b).abs() <= rel * a.abs().max(b.abs())
}

fn all_near(a: [C64; 3], b: [C64; 3], within: f64) -> bool {
    a.iter().zip(b).all(|(a, b)| (*a - b).abs() <= within)
}

/// The three phases of a positive- and a negative-sequence value.
fn set(v1: C64, v2: C64) -> [C64; 3] {
    let h = 3.0_f64.sqrt() / 2.0;
    let (a, a2) = (c(-0.5, h), c(-0.5, -h));
    [v1 + v2, v1 * a2 + v2 * a, v1 * a + v2 * a2]
}

const STATOR: C64 = c(0.641, 1.106);
const MAGNETIZING: C64 = c(0.0, 26.3);
const ROTOR: C64 = c(0.332, 0.464);
const SLIP: f64 = 0.022;
const LINE: C64 = c(0.05, 0.03);
const E: C64 = c(265.6, 0.0);

fn motor() -> InductionMotor {
    InductionMotor {
        lines: ["a", "b", "c"].map(String::from),
        stator_ohm: STATOR,
        magnetizing_ohm: MAGNETIZING,
        rotor_ohm: ROTOR,
        slip: SLIP,
    }
}

fn parallel(a: C64, b: C64) -> C64 {
    a * b / (a + b)
}

/// The impedance while the rotor flux holds, written again here.
fn held_flux() -> C64 {
    STATOR + parallel(MAGNETIZING, c(0.0, ROTOR.im))
}

/// Sources `emf` to `gnd` behind `LINE` on lines a, b and c, and the motor.
fn supplied(emf: [C64; 3]) -> NetworkSpec {
    let mut elements = vec![Element {
        id: "m".into(),
        kind: ElementKind::InductionMotor(motor()),
    }];
    for (phase, emf) in ["a", "b", "c"].iter().zip(emf) {
        elements.push(Element {
            id: format!("v{phase}"),
            kind: ElementKind::TheveninSource {
                pos: (*phase).to_string(),
                neg: "gnd".into(),
                emf,
                z: LINE,
            },
        });
    }
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: ["gnd", "a", "b", "c"].map(String::from).to_vec(),
        elements,
    }
}

/// Never read: no network here is nonlinear.
const CONTROLS: NonlinearControls = NonlinearControls {
    voltage_tol_v: 0.0,
    power_tol_va: 0.0,
    fixed_point_max_iterations: 0,
    anderson_depth: 0,
    newton_max_iterations: 0,
};

fn declared(prefault: Prefault, z: C64) -> FaultPreparation {
    FaultPreparation {
        regime: FaultRegime::FirstCycle,
        prefault,
        loads: vec![],
        motors: vec![MotorFaultModel {
            element: "m".into(),
            z_subtransient_ohm: z,
        }],
        controls: vec![],
    }
}

fn prepare(spec: &NetworkSpec, p: &FaultPreparation) -> Result<PreparedFault, AcNetError> {
    with_cx(|cx| prepare_fault(spec, p, cx))
}

fn voltages(r: &NetworkReport) -> [C64; 3] {
    ["a", "b", "c"].map(|n| {
        let found = r.node_voltages.iter().find(|v| v.node == n);
        found.expect("a line node").voltage
    })
}

/// The current into element `id` at terminal `k`.
fn into(r: &NetworkReport, id: &str, k: usize) -> C64 {
    let e = r.elements.iter().find(|e| e.id == id).expect("the element");
    match &e.currents {
        ElementCurrents::Computed(i) => i[k],
        ElementCurrents::Indeterminate(why) => panic!("{id}: {why:?}"),
    }
}

/// What the motor's three sources deliver out of its lines.
fn fed(r: &NetworkReport) -> [C64; 3] {
    ["m.a", "m.b", "m.c"].map(|id| -into(r, id, 0))
}

fn branches(lines: &[&str]) -> Vec<FaultBranch> {
    let branch = |line: &&str| FaultBranch {
        id: format!("f{line}"),
        from: (*line).to_string(),
        to: "gnd".into(),
        z_ohm: C64::ZERO,
    };
    lines.iter().map(branch).collect()
}

/// The faulted network, and the current into the fault at line a.
fn bolted(p: &PreparedFault, lines: &[&str]) -> (NetworkReport, C64) {
    let r = with_cx(|cx| p.factor(cx)?.fault(&branches(lines), cx)).expect("a fault");
    let ElementCurrents::Computed(i) = &r.branches[0].currents else {
        panic!("an indeterminate fault current");
    };
    let i = i[0];
    (r.network, i)
}

type Emfs = ([C64; 3], [C64; 3], [C64; 3], C64);

fn emfs(p: &PreparedFault) -> Emfs {
    let m = p.elements.iter().find(|e| e.element == "m");
    match &m.expect("the motor's record").representation {
        FaultRepresentation::SubtransientMotor {
            v_pre,
            i_pre,
            emf,
            z_ohm,
            star,
            sources,
        } => {
            assert_eq!(star, "m.star");
            assert_eq!(sources, &["m.a", "m.b", "m.c"]);
            (*v_pre, *i_pre, *emf, *z_ohm)
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_running_motor_feeds_a_three_phase_fault_from_its_rotor_flux() {
    let z = held_flux();
    verdict(
        "impedance",
        near(motor().fault_impedance_ohm(), z, 1e-14),
        &format!("{z:?}"),
    );

    // One phase of the running motor.
    let rotor = c(ROTOR.re / SLIP, ROTOR.im);
    let running = STATOR + parallel(MAGNETIZING, rotor);
    let i = E / (LINE + running);
    let v = E - LINE * i;
    // What the rotor's flux induces: the voltage on R_2 / s, seen through the
    // divider of the magnetizing branch and the rotor leakage.
    let i_rotor = i * MAGNETIZING / (MAGNETIZING + rotor);
    let flux = i_rotor.scale(ROTOR.re / SLIP);
    let internal = flux * MAGNETIZING / (MAGNETIZING + c(0.0, ROTOR.im));

    let spec = supplied(set(E, C64::ZERO));
    let p = prepare(&spec, &declared(Prefault::Solved(CONTROLS), z)).expect("a preparation");
    let (v_pre, i_pre, emf, z_ohm) = emfs(&p);
    verdict(
        "solved_prefault",
        all_near(v_pre, set(v, C64::ZERO), 1e-9)
            && all_near(i_pre, set(-i, C64::ZERO), 1e-9)
            && z_ohm == z,
        &format!("{v_pre:?} {i_pre:?}"),
    );
    verdict(
        "emf_is_the_rotor_flux",
        all_near(emf, set(internal, C64::ZERO), 1e-9),
        &format!("{emf:?} vs {internal:?}"),
    );
    let (network, total) = bolted(&p, &["a", "b", "c"]);
    verdict(
        "three_phase",
        near(total, E / LINE + internal / z, 1e-10)
            && all_near(fed(&network), set(internal / z, C64::ZERO), 1e-8),
        &format!("{total:?}"),
    );

    // From no load the EMF is the open voltage, which is larger.
    let p = prepare(&spec, &declared(Prefault::NoLoad, z)).expect("a preparation");
    let (v_pre, i_pre, emf, _) = emfs(&p);
    let (_, total) = bolted(&p, &["a", "b", "c"]);
    verdict(
        "no_load_prefault",
        all_near(emf, set(E, C64::ZERO), 1e-9)
            && v_pre == emf
            && i_pre == [C64::ZERO; 3]
            && near(total, E / LINE + E / z, 1e-10)
            && emf[0].abs() > internal.abs(),
        &format!("{total:?}"),
    );
}

#[test]
fn a_motor_feeds_a_ground_fault_no_zero_sequence_current() {
    let z = held_flux();
    let spec = supplied(set(E, C64::ZERO));
    let p = prepare(&spec, &declared(Prefault::NoLoad, z)).expect("a preparation");
    let (network, total) = bolted(&p, &["a"]);
    // Z_1 = Z_2 = line and motor in parallel; Z_0 is the line alone.
    let both = parallel(LINE, z);
    let expected = E.scale(3.0) / (both.scale(2.0) + LINE);
    let currents = fed(&network);
    let sum = currents[0] + currents[1] + currents[2];
    verdict(
        "line_to_ground",
        near(total, expected, 1e-10) && currents[0].abs() > 1.0 && sum.abs() < 1e-8,
        &format!("{total:?} vs {expected:?}; the motor's sum {sum:?}"),
    );
    // Planted: a grounded star would put the motor in the zero sequence too.
    let grounded = E / both;
    verdict(
        "grounded_star_differs",
        !near(total, grounded, 1e-3),
        &format!("{total:?} vs {grounded:?}"),
    );

    // The same fault inserted as an element.
    let mut faulted = p.network.clone();
    faulted.elements.push(Element {
        id: "fa".into(),
        kind: ElementKind::IdealConnection {
            a: "a".into(),
            b: "gnd".into(),
        },
    });
    let direct = with_cx(|cx| solve(&faulted, cx)).expect("a solution");
    verdict(
        "compensation_is_direct_insertion",
        near(into(&direct, "fa", 0), total, 1e-10) && all_near(fed(&direct), currents, 1e-7),
        &format!("{:?}", into(&direct, "fa", 0)),
    );

    // X/R at line a holds the motor: (Z_1 + Z_2 + Z_0) / 3.
    let at = DrivingPoint::ToReference("a".into());
    let seen = (both.scale(2.0) + LINE).scale(1.0 / 3.0);
    let xr = with_cx(|cx| x_over_r(&p.network, &at, cx)).expect("X/R");
    let ok = (xr.complex_thevenin).is_ok_and(|r| (r - seen.im / seen.re).abs() < 1e-10);
    verdict(
        "x_over_r",
        ok && (LINE.im / LINE.re - seen.im / seen.re).abs() > 1e-3,
        &format!("{:?} vs {}", xr.complex_thevenin, seen.im / seen.re),
    );
}

#[test]
fn an_unbalanced_prefault_state_is_held_until_the_fault() {
    let spec = supplied(set(E, c(6.0, -4.0)));
    let before = with_cx(|cx| solve(&spec, cx)).expect("a solution");
    // A stated impedance need not be the circuit's.
    for (case, z) in [("circuit", held_flux()), ("stated", c(0.2, 1.4))] {
        let p = prepare(&spec, &declared(Prefault::Solved(CONTROLS), z)).expect("a preparation");
        let after = with_cx(|cx| solve(&p.network, cx)).expect("a solution");
        let drawn = [0, 1, 2].map(|k| into(&before, "m", k));
        verdict(
            &format!("held/{case}"),
            all_near(voltages(&after), voltages(&before), 1e-9)
                && all_near(fed(&after).map(|i| -i), drawn, 1e-9),
            &format!("{:?}", voltages(&after)),
        );
    }
}

#[test]
fn an_omitted_motor_feeds_nothing_in_any_regime() {
    let spec = supplied(set(E, C64::ZERO));
    let mut p = declared(Prefault::NoLoad, held_flux());
    p.motors.clear();
    p.regime = FaultRegime::Steady;
    p.loads = vec![LoadFaultModel {
        element: "m".into(),
        representation: LoadRepresentation::Omitted,
    }];
    let prepared = prepare(&spec, &p).expect("a preparation");
    let (_, total) = bolted(&prepared, &["a", "b", "c"]);
    verdict(
        "omitted",
        near(total, E / LINE, 1e-12)
            && prepared.elements[0].representation == FaultRepresentation::Omitted
            && prepared.network.nodes == spec.nodes
            && prepared.network.elements.len() == 3,
        &format!("{total:?}"),
    );
}

#[test]
fn declarations_a_motor_does_not_take_are_refused() {
    type Edit = fn(&mut NetworkSpec, &mut FaultPreparation);
    fn load(p: &mut FaultPreparation, representation: LoadRepresentation) {
        p.loads.push(LoadFaultModel {
            element: "m".into(),
            representation,
        });
    }
    let bad: [(&str, &str, Edit); 6] = [
        ("constant_impedance", "feeds a fault", |_, p| {
            p.motors.clear();
            load(p, LoadRepresentation::ConstantImpedanceAtPrefault);
        }),
        ("kept", "feeds a fault", |_, p| {
            p.motors.clear();
            load(p, LoadRepresentation::Kept);
        }),
        ("twice", "more than once", |_, p| {
            load(p, LoadRepresentation::Omitted);
        }),
        ("zero_impedance", "nonzero", |_, p| {
            p.motors[0].z_subtransient_ohm = C64::ZERO;
        }),
        ("star_name", "already in use", |s, _| {
            s.nodes.push("m.star".into());
            s.elements.push(Element {
                id: "tie".into(),
                kind: ElementKind::Impedance {
                    a: "m.star".into(),
                    b: "gnd".into(),
                    z: C64::ONE,
                },
            });
        }),
        ("source_name", "already in use", |s, _| {
            s.elements[1].id = "m.a".into();
        }),
    ];
    for (case, needle, edit) in bad {
        let mut spec = supplied(set(E, C64::ZERO));
        let mut p = declared(Prefault::NoLoad, held_flux());
        edit(&mut spec, &mut p);
        let e = prepare(&spec, &p).expect_err("a refusal");
        let ok = matches!(&e, AcNetError::BadFaultPreparation { element, reason }
            if element == "m" && reason.contains(needle));
        verdict(case, ok, &e.to_string());
    }
    // A motor's contribution after the first cycle needs its decrement.
    let spec = supplied(set(E, C64::ZERO));
    let mut p = declared(Prefault::NoLoad, held_flux());
    p.regime = FaultRegime::Interrupting;
    let e = prepare(&spec, &p).expect_err("a refusal");
    let ok = matches!(&e, AcNetError::MissingInput { element, input }
        if element == "m" && *input == "decrement_data");
    verdict("later_regime", ok, &e.to_string());
}
