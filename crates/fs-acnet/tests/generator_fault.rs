//! fs-acnet's generator into a fault (FE bead B-W2-GEN.2). One JSONL verdict
//! per case.
//! - A bolted three-phase fault at the terminals against the classical
//!   decrement, at once, after a cycle, later and at last; behind a reactance
//!   against fs-phs's own state equation, integrated step by step.
//! - Line-to-line and line-to-neutral faults against the sequence formulas.
//! - What each excitation leaves: the datasheet's current for its time, the
//!   regulator's voltage at a far fault, and a shunt machine's collapse.
//! - A loaded machine and a motor that feeds the fault with it.
//! - Each refusal.
//!
//! No-claim boundary: the fundamental current of one generator. Nothing here
//! says what the DC offset, saturation or an exciter's lag add.

use fs_acnet::{
    AcNetError, Element, ElementKind, FaultBranch, FaultField, FaultPreparation, FaultRegime,
    GeneratorCapability, GeneratorFaultReport, GeneratorFaultStudy, InductionMotor, LoadFaultModel,
    LoadRepresentation, MotorFaultModel, NetworkSpec, NonlinearControls, PhasorConvention,
    Prefault, PreparedFault, RegulatedGenerator, SustainedBasis, VoltageHoldControls,
    generator_fault, hold_voltage, prepare_fault,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;
use fs_phs::wound_field::{
    Excitation, SustainedCurrent, WoundFieldCard, WoundFieldMachine, WoundFieldState,
};

/// One JSONL verdict; the detail is written escaped.
fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/generator_fault\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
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

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 13,
                kernel_id: 4134,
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

const LINE_V: f64 = 480.0;
const RATED_VA: f64 = 100e3;
/// Ohms per unit of the rating.
const BASE: f64 = LINE_V * LINE_V / RATED_VA;
const Z2: C64 = c(0.004 * BASE, 0.13 * BASE);
const Z0: C64 = c(0.01 * BASE, 0.03 * BASE);
/// `[X_d, X'_d, X''_d]` in ohms.
const X: [f64; 3] = [2.9 * BASE, 0.19 * BASE, 0.12 * BASE];
/// `[T'_d, T''_d]` in seconds.
const T: [f64; 2] = [0.1, 0.01];
const LINES: [&str; 3] = ["a", "b", "c"];

fn phase_v() -> f64 {
    LINE_V / 3f64.sqrt()
}

fn rated_a() -> f64 {
    RATED_VA / (3f64.sqrt() * LINE_V)
}

fn machine(excitation: Excitation) -> WoundFieldMachine {
    let sustained = SustainedCurrent {
        current_pu: 3.0,
        duration_s: 10.0,
    };
    WoundFieldMachine::new(WoundFieldCard {
        rated_va: RATED_VA,
        rated_line_v: LINE_V,
        angular_frequency_rad_s: std::f64::consts::TAU * 60.0,
        pole_pairs: 2,
        xd_pu: 2.9,
        xd_transient_pu: 0.19,
        xd_subtransient_pu: 0.12,
        xq_pu: 1.7,
        xq_subtransient_pu: 0.15,
        td_transient_s: T[0],
        td_subtransient_s: T[1],
        tq_subtransient_s: 0.012,
        inertia_kg_m2: 1.5,
        excitation,
        sustained: (excitation != Excitation::Shunt).then_some(sustained),
        dip_curve: None,
    })
    .expect("the datasheet is well formed")
}

fn generator() -> RegulatedGenerator {
    RegulatedGenerator {
        id: "g".into(),
        lines: LINES.map(String::from),
        neutral: "n".into(),
        set_line_v: LINE_V,
        rated_line_v: LINE_V,
        z2_ohm: Z2,
        z0_ohm: Z0,
        capability: Some(GeneratorCapability {
            apparent_va: RATED_VA,
            power_w: 80e3,
        }),
    }
}

fn z(id: &str, a: &str, b: &str, z: C64) -> Element {
    Element {
        id: id.into(),
        kind: ElementKind::Impedance {
            a: a.into(),
            b: b.into(),
            z,
        },
    }
}

/// The generator, its feeder of `feeder` ohms a phase to the nodes `far-*`, and
/// `more`.
fn net(feeder: C64, more: Vec<Element>) -> NetworkSpec {
    let built = generator()
        .elements()
        .expect("the generator is well formed");
    let mut elements = built.elements;
    elements.push(z("ground", "n", "gnd", C64::ONE));
    elements.extend(LINES.map(|l| z(&format!("feeder-{l}"), l, &format!("far-{l}"), feeder)));
    elements.extend(more);
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: ["gnd", "n", "a", "b", "c", "far-a", "far-b", "far-c"]
            .map(String::from)
            .into_iter()
            .chain(built.star)
            .collect(),
        elements,
    }
}

const SOLVE: NonlinearControls = NonlinearControls {
    voltage_tol_v: 1e-9,
    power_tol_va: 1e-6,
    fixed_point_max_iterations: 200,
    anderson_depth: 4,
    newton_max_iterations: 30,
};

/// `spec` with its generator at the set voltage.
fn held(spec: &NetworkSpec) -> NetworkSpec {
    let controls = VoltageHoldControls {
        voltage_tol_v: 1e-9,
        max_solves: 20,
        solve: None,
        shaft_loads: None,
    };
    let held = with_cx(|cx| hold_voltage(spec, &generator(), &controls, cx));
    held.expect("the generator carries it").network
}

fn prepared(
    spec: &NetworkSpec,
    regime: FaultRegime,
    loads: Vec<LoadFaultModel>,
    motors: Vec<MotorFaultModel>,
) -> PreparedFault {
    let preparation = FaultPreparation {
        regime,
        prefault: Prefault::Solved(SOLVE),
        loads,
        motors,
        controls: Vec::new(),
    };
    with_cx(|cx| prepare_fault(spec, &preparation, cx)).expect("it prepares")
}

fn bolted(id: &str, from: &str, to: &str) -> FaultBranch {
    FaultBranch {
        id: id.into(),
        from: from.into(),
        to: to.into(),
        z_ohm: C64::ZERO,
    }
}

/// A bolted three-phase fault at the nodes with the prefix `at`.
fn three_phase(at: &str) -> Vec<FaultBranch> {
    let [a, b, c] = LINES.map(|l| format!("{at}{l}"));
    vec![bolted("f-ab", &a, &b), bolted("f-bc", &b, &c)]
}

fn fault(
    prepared: &PreparedFault,
    excitation: Excitation,
    branches: Vec<FaultBranch>,
    field: FaultField,
) -> Result<GeneratorFaultReport, AcNetError> {
    let study = GeneratorFaultStudy {
        branches,
        field,
        voltage_tol_v: 1e-6,
    };
    with_cx(|cx| generator_fault(prepared, &generator(), &machine(excitation), &study, cx))
}

const EXCITED: FaultField = FaultField::Excited {
    shunt_ceiling_v: None,
};

/// The machine's current in line a, A.
fn line_a(r: &GeneratorFaultReport, time_s: f64) -> f64 {
    r.current("g.a", 0, time_s).expect("it is known").abs()
}

fn unloaded(feeder: C64, regime: FaultRegime) -> PreparedFault {
    prepared(&held(&net(feeder, vec![])), regime, vec![], vec![])
}

#[test]
fn a_bolted_fault_at_the_terminals_is_the_classical_decrement() {
    let before = unloaded(c(0.01, 0.01), FaultRegime::TimeDelayed);
    let r = fault(&before, Excitation::Pmg, three_phase(""), FaultField::Held)
        .expect("one linear network");
    let e = phase_v();
    let classical = |t: f64| {
        e / X[0]
            + (e / X[1] - e / X[0]) * (-t / T[0]).exp()
            + (e / X[2] - e / X[1]) * (-t / T[1]).exp()
    };
    // At once, after one cycle, after 0.1 s and at last.
    for (case, t, want) in [
        ("at-once", 0.0, 1_002.344_217_343_1),
        ("one-cycle", 1.0 / 60.0, 611.989_546_811_3),
        ("tenth", 0.1, 259.124_372_470_5),
        ("steady", 30.0, e / X[0]),
    ] {
        close(&format!("classical/{case}"), classical(t), want, 1e-9);
        close(&format!("terminal/{case}"), line_a(&r, t), want, 1e-9);
    }
    let decrement = r.decrement.as_ref().expect("a later regime has it");
    close("terminal/slow", decrement.rates_per_s[0], 1.0 / T[0], 1e-9);
    close("terminal/fast", decrement.rates_per_s[1], 1.0 / T[1], 1e-9);
    close(
        "terminal/transient",
        decrement.transient.current_a.positive.abs(),
        e / X[1],
        1e-9,
    );
    verdict(
        "terminal/record",
        r.regime == FaultRegime::TimeDelayed
            && decrement.basis == SustainedBasis::PrefaultField
            && decrement.lasts_s.is_none()
            && r.current("g.a", 0, -1e-9).is_none()
            && r.current("nothing", 0, 0.0).is_none(),
        &format!("{:?}", decrement.basis),
    );
}

#[test]
fn behind_a_reactance_the_current_follows_the_machines_state_equation() {
    let feeder = 0.2 * BASE;
    let before = unloaded(c(0.0, feeder), FaultRegime::Interrupting);
    let r = fault(
        &before,
        Excitation::Pmg,
        three_phase("far-"),
        FaultField::Held,
    )
    .expect("one linear network");
    // From no load the q axis carries nothing, and the terminal voltage is the
    // feeder's drop.
    let m = machine(Excitation::Pmg);
    let at = m
        .equilibrium(c(phase_v(), 0.0), C64::ZERO)
        .expect("no load is an operating point");
    let current =
        |x: &WoundFieldState| (x.transient_d_a + x.subtransient_d_a) / (1.0 + feeder / X[2]);
    let rates =
        |x: &WoundFieldState| m.rates(x, at.angle_rad, c(feeder * current(x), 0.0), at.field_v);
    let add = |x: &WoundFieldState, k: &WoundFieldState, h: f64| WoundFieldState {
        transient_d_a: x.transient_d_a + h * k.transient_d_a,
        subtransient_d_a: x.subtransient_d_a + h * k.subtransient_d_a,
        subtransient_q_a: x.subtransient_q_a + h * k.subtransient_q_a,
    };
    let (mut x, h) = (at.state, 1.0 / 60e3);
    for step in 0..=30_000_u32 {
        if [0, 1_000, 6_000, 30_000].contains(&step) {
            let t = f64::from(step) * h;
            close(&format!("feeder/{step}"), line_a(&r, t), current(&x), 1e-9);
        }
        let k1 = rates(&x);
        let k2 = rates(&add(&x, &k1, 0.5 * h));
        let k3 = rates(&add(&x, &k2, 0.5 * h));
        let k4 = rates(&add(&x, &k3, h));
        for (k, weight) in [(k1, 1.0), (k2, 2.0), (k3, 2.0), (k4, 1.0)] {
            x = add(&x, &k, weight * h / 6.0);
        }
    }
    // The planted mistake: the terminal fault's own time constants.
    let e = phase_v();
    let far = X.map(|x| e / (x + feeder));
    let wrong = far[0] + (far[1] - far[0]) * (-1.0_f64).exp();
    verdict(
        "feeder/not-the-terminal-constants",
        (line_a(&r, 0.1) - wrong).abs() > 0.1 * wrong,
        &format!("{} against {wrong}", line_a(&r, 0.1)),
    );
}

#[test]
fn unbalanced_faults_take_the_machines_own_sequences() {
    let before = unloaded(c(0.01, 0.01), FaultRegime::FirstCycle);
    let e = phase_v();
    let x2 = c(0.0, X[2]);
    for (case, branch, want) in [
        (
            "line-to-line",
            bolted("f", "a", "b"),
            3f64.sqrt() * e / (x2 + Z2).abs(),
        ),
        (
            "line-to-neutral",
            bolted("f", "a", "n"),
            3.0 * e / (x2 + Z2 + Z0).abs(),
        ),
    ] {
        let r = fault(&before, Excitation::Pmg, vec![branch], EXCITED).expect("one linear network");
        close(case, line_a(&r, 0.0), want, 1e-9);
        let in_fault = r.current("f", 0, 0.0).expect("the fault's own current");
        close(&format!("{case}/branch"), in_fault.abs(), want, 1e-9);
        // The first cycle says nothing about later.
        assert!(r.decrement.is_none() && r.current("f", 0, 0.02).is_none());
    }
    close(
        "line-to-line/number",
        3f64.sqrt() * e / (x2 + Z2).abs(),
        833.226_687_142,
        1e-9,
    );
}

#[test]
fn each_excitation_leaves_what_its_datasheet_says() {
    let sustained = |r: &GeneratorFaultReport| {
        let d = r.decrement.as_ref().expect("a later regime has it");
        let last = d.sustained.as_ref();
        (d.basis, last.map(|s| s.current_a.positive.abs()), d.lasts_s)
    };
    let near = unloaded(c(0.01, 0.01), FaultRegime::Steady);
    for excitation in [Excitation::Pmg, Excitation::Arep] {
        let r = fault(&near, excitation, three_phase(""), EXCITED).expect("it sustains");
        close("own-supply/first", line_a(&r, 0.0), phase_v() / X[2], 1e-9);
        close("own-supply/last", line_a(&r, 10.0), 3.0 * rated_a(), 1e-9);
        verdict(
            "own-supply/time",
            sustained(&r).0 == SustainedBasis::DatasheetCurrent
                && r.current("g.a", 0, 10.01).is_none(),
            "nothing is said past the datasheet's ten seconds",
        );
    }
    let r = fault(&near, Excitation::Shunt, three_phase(""), EXCITED).expect("it collapses");
    close("shunt/first", line_a(&r, 0.0), phase_v() / X[2], 1e-9);
    verdict(
        "shunt/collapse",
        sustained(&r) == (SustainedBasis::ShuntCollapse, None, None) && line_a(&r, 1.0) < 0.05,
        &format!("{} A after a second", line_a(&r, 1.0)),
    );

    // Farther away: the ceiling behind X_d, and the regulator's voltage.
    for (share, basis, want) in [
        (0.3, SustainedBasis::DatasheetCurrent, 327.014_800_908),
        (0.4, SustainedBasis::RegulatedVoltage, 300.703_265_203),
    ] {
        let far = unloaded(c(0.0, share * BASE), FaultRegime::Steady);
        let r = fault(&far, Excitation::Pmg, three_phase("far-"), EXCITED).expect("it sustains");
        let (found, current_a, _) = sustained(&r);
        assert_eq!(found, basis, "{share}");
        close("far/own-supply", current_a.expect("a current"), want, 1e-9);
    }
    // One terminal volt asks a shunt field for 3.9 V behind 1 per unit.
    let far = unloaded(c(0.0, BASE), FaultRegime::Steady);
    let shunt = |ceiling: Option<f64>| {
        let field = FaultField::Excited {
            shunt_ceiling_v: ceiling.map(|pu| pu * phase_v()),
        };
        fault(&far, Excitation::Shunt, three_phase("far-"), field)
    };
    verdict(
        "shunt/unstated",
        matches!(
            shunt(None),
            Err(AcNetError::MissingInput {
                input: "shunt_field_ceiling",
                ..
            })
        ),
        "a far fault needs the ceiling",
    );
    let weak = shunt(Some(3.8)).expect("it collapses");
    assert_eq!(sustained(&weak).0, SustainedBasis::ShuntCollapse);
    let strong = shunt(Some(4.0)).expect("it holds");
    let (basis, current_a, _) = sustained(&strong);
    assert_eq!(basis, SustainedBasis::RegulatedVoltage);
    close("shunt/held", current_a.expect("a current"), rated_a(), 1e-9);
}

fn motor() -> InductionMotor {
    InductionMotor {
        lines: LINES.map(|l| format!("far-{l}")),
        stator_ohm: c(0.407, 0.528),
        magnetizing_ohm: c(0.0, 19.1),
        rotor_ohm: c(0.283, 0.792),
        slip: 0.03,
    }
}

#[test]
fn a_loaded_machine_and_its_motor_feed_the_fault_from_where_they_were() {
    let running = Element {
        id: "m".into(),
        kind: ElementKind::InductionMotor(motor()),
    };
    let loads: Vec<Element> = LINES
        .iter()
        .map(|l| z(&format!("load-{l}"), &format!("far-{l}"), "n", c(9.0, 2.0)))
        .chain([running])
        .collect();
    let spec = held(&net(c(0.02, 0.01), loads));
    let model = MotorFaultModel {
        element: "m".into(),
        z_subtransient_ohm: motor().fault_impedance_ohm(),
    };
    let first = prepared(&spec, FaultRegime::FirstCycle, vec![], vec![model]);
    let r = fault(&first, Excitation::Pmg, three_phase("far-"), EXCITED).expect("one network");
    let (v, i) = (r.prefault_voltage_v, r.prefault_current_a);
    let s = &r.subtransient;
    verdict(
        "loaded/emf",
        i.abs() > 40.0 && (s.emf_v - (v + c(0.0, X[2]) * i)).abs() < 1e-9,
        &format!("{:?} from {v:?} and {i:?}", s.emf_v),
    );
    let behind = s.emf_v - c(0.0, X[2]) * s.current_a.positive;
    verdict(
        "loaded/law",
        (behind - s.voltage_v.positive).abs() < 1e-6,
        &format!("{behind:?} against {:?}", s.voltage_v.positive),
    );
    // The machine alone, by hand: the feeder is all there is beside it.
    let alone = s.emf_v.abs() / (c(0.02, 0.01) + c(0.0, X[2])).abs();
    close("loaded/machine", line_a(&r, 0.0), alone, 1e-9);
    // The motor's share does not pass the generator but adds to the fault.
    let omitted = LoadFaultModel {
        element: "m".into(),
        representation: LoadRepresentation::Omitted,
    };
    let later = prepared(&spec, FaultRegime::Interrupting, vec![omitted], vec![]);
    let without = fault(&later, Excitation::Pmg, three_phase("far-"), EXCITED).expect("it solves");
    close("loaded/later", line_a(&without, 0.0), alone, 1e-9);
    let branch = |r: &GeneratorFaultReport| r.current("f-ab", 0, 0.0).expect("known").abs();
    verdict(
        "loaded/motor",
        branch(&r) > 1.05 * branch(&without),
        &format!("{} against {} A", branch(&r), branch(&without)),
    );
}

#[test]
fn what_does_not_belong_together_is_refused() {
    let feeder = c(0.01, 0.01);
    let run = |before: &PreparedFault, field| {
        fault(before, Excitation::Shunt, three_phase(""), field).map(|_| ())
    };
    let good = unloaded(feeder, FaultRegime::Steady);
    assert!(run(&good, EXCITED).is_ok());
    let raw = prepared(&net(feeder, vec![]), FaultRegime::Steady, vec![], vec![]);
    let mut slow = good.clone();
    slow.network.frequency_hz = 50.0;
    let mut second = good.clone();
    second.network.elements.push(Element {
        id: "grid".into(),
        kind: ElementKind::TheveninSource {
            pos: "far-a".into(),
            neg: "n".into(),
            emf: c(phase_v(), 0.0),
            z: c(0.1, 0.0),
        },
    });
    let far = unloaded(c(0.0, BASE), FaultRegime::Steady);
    let ceiling = FaultField::Excited {
        shunt_ceiling_v: Some(0.0),
    };
    let zero = fault(&far, Excitation::Shunt, three_phase("far-"), ceiling).map(|_| ());
    for (case, result) in [
        ("not-held", run(&raw, EXCITED)),
        ("frequency", run(&slow, EXCITED)),
        ("second-source", run(&second, EXCITED)),
        ("no-ceiling", zero),
    ] {
        verdict(
            &format!("refused/{case}"),
            matches!(result, Err(AcNetError::BadGeneratorFault { .. })),
            &format!("{result:?}"),
        );
    }
    let mut lost = good;
    lost.network.elements.retain(|e| e.id != "g.b");
    let result = run(&lost, EXCITED);
    verdict(
        "refused/no-machine",
        matches!(result, Err(AcNetError::BadRegulatedGenerator { .. })),
        &format!("{result:?}"),
    );
}
