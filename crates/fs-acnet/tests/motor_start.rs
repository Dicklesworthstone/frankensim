//! fs-acnet's motors that start on a generator (FE bead B-W2-GEN.3). One JSONL
//! verdict per case.
//! - The dip against the closed form of an EMF behind a reactance, with a load
//!   that ran before and a feeder to the motor, behind `X'd` and `X''d`. The
//!   terminals held at their set voltage would give an eighth of it.
//! - A datasheet curve that is deeper governs, one that is not does not, and one
//!   that ends below the step is refused.
//! - A load of constant power, and a motor that runs at its load.
//! - Each malformed request.
//!
//! No-claim boundary: single steady states at standstill, on synthetic machines.

use std::f64::consts::TAU;

use fs_acnet::{
    AcNetError, Element, ElementKind, GeneratorCapability, InductionMotor, MotorStartReport,
    MotorStartStudy, NetworkSpec, NonlinearControls, PhasorConvention, RegulatedGenerator,
    ShaftLoad, ShaftLoadControls, StartBasis, StartReactance, VoltageHoldControls, start_motors,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;
use fs_phs::wound_field::{Excitation, WoundFieldCard, WoundFieldMachine};

/// One JSONL verdict; the detail is written escaped.
fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/motor-start\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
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
                seed: 15,
                kernel_id: 4136,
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

const LINES: [&str; 3] = ["a", "b", "c"];
const SET_V: f64 = 480.0;
const RATED_VA: f64 = 100e3;
/// The base impedance, 2.304 ohm, times 0.19 and 0.12.
const X1: f64 = 0.437_76;
const X2: f64 = 0.276_48;
const FEEDER: C64 = c(0.05, 0.02);
const LOAD: C64 = c(4.0, 3.0);

fn machine(dip_curve: Option<Vec<[f64; 2]>>) -> WoundFieldMachine {
    WoundFieldMachine::new(WoundFieldCard {
        rated_va: RATED_VA,
        rated_line_v: SET_V,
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
        excitation: Excitation::Shunt,
        sustained: None,
        dip_curve,
    })
    .expect("the datasheet is well formed")
}

fn generator() -> RegulatedGenerator {
    RegulatedGenerator {
        id: "g".into(),
        lines: LINES.map(String::from),
        neutral: "n".into(),
        set_line_v: SET_V,
        rated_line_v: SET_V,
        z2_ohm: c(0.01, 0.3),
        z0_ohm: c(0.02, 0.07),
        capability: Some(GeneratorCapability {
            apparent_va: RATED_VA,
            power_w: 80e3,
        }),
    }
}

fn motor(id: &str, at: [&str; 3], slip: f64) -> Element {
    Element {
        id: id.into(),
        kind: ElementKind::InductionMotor(InductionMotor {
            lines: at.map(String::from),
            stator_ohm: c(0.4, 0.5),
            magnetizing_ohm: c(0.0, 19.0),
            rotor_ohm: c(0.28, 0.8),
            slip,
        }),
    }
}

/// The motor at standstill, per phase.
fn standstill() -> C64 {
    let (m, r) = (c(0.0, 19.0), c(0.28, 0.8));
    c(0.4, 0.5) + m * r / (m + r)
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

/// The machine, a load on its terminals, and the motor `m` behind a feeder.
fn network(more: Vec<Element>) -> NetworkSpec {
    let built = generator().elements().expect("the machine is well formed");
    let mut nodes: Vec<String> = ["n", "a", "b", "c", "ma", "mb", "mc"]
        .map(String::from)
        .to_vec();
    nodes.extend(built.star);
    let mut elements = built.elements;
    for l in LINES {
        elements.push(z(format!("feeder-{l}"), l, &format!("m{l}"), FEEDER));
    }
    elements.push(motor("m", ["ma", "mb", "mc"], 1.0));
    elements.extend(more);
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "n".into(),
        nodes,
        elements,
    }
}

fn loads() -> Vec<Element> {
    LINES
        .iter()
        .map(|l| z(format!("load-{l}"), l, "n", LOAD))
        .collect()
}

fn study() -> MotorStartStudy {
    MotorStartStudy {
        starting: vec!["m".into()],
        watched: vec!["load-a".into()],
        reactance: StartReactance::Transient,
        hold: VoltageHoldControls {
            voltage_tol_v: 1e-9,
            max_solves: 20,
            solve: None,
            shaft_loads: None,
        },
    }
}

fn start(
    spec: &NetworkSpec,
    machine: &WoundFieldMachine,
    study: &MotorStartStudy,
) -> Result<MotorStartReport, AcNetError> {
    with_cx(|cx| start_motors(spec, &generator(), machine, study, cx))
}

#[test]
fn the_dip_is_that_of_the_emf_before_the_start_behind_the_reactance() {
    let spec = network(loads());
    let motor_z = standstill() + FEEDER;
    let mut dips = Vec::new();
    for (case, reactance, x) in [
        ("transient", StartReactance::Transient, X1),
        ("subtransient", StartReactance::Subtransient, X2),
    ] {
        let study = MotorStartStudy {
            reactance,
            ..study()
        };
        let r = start(&spec, &machine(None), &study).expect("it starts");
        // By hand: E = V (1 + jX Y) before, and the motor's branch joins Y.
        let j = c(0.0, x);
        let before = C64::ONE + j / LOAD;
        let during = before + j / motor_z;
        let kept = before / during;
        close(&format!("{case}/reactance"), r.reactance_ohm, x, 1e-12);
        close(
            &format!("{case}/emf"),
            r.emf_v.abs(),
            before.abs() * SET_V / 3f64.sqrt(),
            1e-10,
        );
        close(&format!("{case}/dip"), r.emf_dip, 1.0 - kept.abs(), 1e-9);
        let [at_motor, at_load] = r.dips.as_slice() else {
            panic!("two dips, got {:?}", r.dips);
        };
        let share = standstill() / motor_z;
        close(
            &format!("{case}/motor"),
            at_motor.dip,
            1.0 - (kept * share).abs(),
            1e-9,
        );
        close(&format!("{case}/load"), at_load.dip, r.emf_dip, 1e-9);
        // The regulated terminals would show only the feeder's drop.
        let held = 1.0 - share.abs();
        verdict(
            &format!("{case}/not-the-regulated-state"),
            r.basis == StartBasis::InternalEmf && at_motor.dip > 5.0 * held,
            &format!("{} against {held}", at_motor.dip),
        );
        dips.push(at_motor.dip);
        close(
            &format!("{case}/step"),
            r.step_va.abs(),
            SET_V * SET_V / standstill().abs(),
            1e-12,
        );
        verdict(
            &format!("{case}/solves"),
            r.solves <= 3 && r.curve_dip.is_none(),
            &format!("{} solves", r.solves),
        );
    }
    close("transient/number", dips[0], 0.229_255_123, 1e-8);
    close("subtransient/number", dips[1], 0.166_033_861, 1e-8);
}

#[test]
fn the_deeper_of_the_emf_and_the_datasheet_curve_governs() {
    let spec = network(loads());
    let step_va = SET_V * SET_V / standstill().abs();
    let deep = vec![[0.0, 0.0], [100e3, 0.2], [400e3, 0.8]];
    let r = start(&spec, &machine(Some(deep)), &study()).expect("it starts");
    let want = 0.6f64.mul_add((step_va - 100e3) / 300e3, 0.2);
    close(
        "deep/curve",
        r.curve_dip.expect("the curve reaches the step"),
        want,
        1e-12,
    );
    close(
        "deep/terminals",
        r.voltage_v.positive.abs() * 3f64.sqrt(),
        SET_V * (1.0 - want),
        1e-9,
    );
    verdict(
        "deep/basis",
        r.basis == StartBasis::DatasheetCurve && r.emf_dip < want,
        &format!("{:?}, {} against {want}", r.basis, r.emf_dip),
    );
    let share = (standstill() / (standstill() + FEEDER)).abs();
    close(
        "deep/motor",
        r.dips[0].dip,
        1.0 - (1.0 - want) * share,
        1e-9,
    );

    let shallow = vec![[0.0, 0.0], [400e3, 0.2]];
    let r = start(&spec, &machine(Some(shallow)), &study()).expect("it starts");
    verdict(
        "shallow/basis",
        r.basis == StartBasis::InternalEmf && r.curve_dip.is_some_and(|d| d < r.emf_dip),
        &format!("{:?}, {} against {:?}", r.basis, r.emf_dip, r.curve_dip),
    );

    let short = vec![[0.0, 0.0], [100e3, 0.2]];
    let result = start(&spec, &machine(Some(short)), &study());
    verdict(
        "short/refused",
        matches!(&result, Err(AcNetError::StepBeyondDipCurve { step_va: step, .. })
            if (step - step_va).abs() < 1e-6),
        &format!("{:?}", result.map(|r| r.basis)),
    );
}

#[test]
fn loads_of_constant_power_and_running_motors_keep_their_state() {
    let kva = LINES.iter().map(|l| Element {
        id: format!("pq-{l}"),
        kind: ElementKind::ZipLoad {
            a: (*l).into(),
            b: "n".into(),
            v_ref_v: 277.0,
            s_ref_va: c(5e3, 1e3),
            zip_p: [0.0, 0.0, 1.0],
            zip_q: [0.0, 0.0, 1.0],
            v_min_v: 150.0,
        },
    });
    let mut study = study();
    study.watched = vec!["pq-b".into()];
    study.hold.voltage_tol_v = 1e-7;
    study.hold.solve = Some(NonlinearControls {
        voltage_tol_v: 1e-10,
        power_tol_va: 1e-6,
        fixed_point_max_iterations: 500,
        anderson_depth: 4,
        newton_max_iterations: 30,
    });
    let spec = network(kva.collect());
    let r = start(&spec, &machine(None), &study).expect("it starts");
    // The balance by hand: the EMF less the drop of what the terminals carry.
    let (v, i) = (r.voltage_v.positive, r.current_a.positive);
    let off = (v + c(0.0, X1) * i - r.emf_v).abs();
    let starting = v / (standstill() + FEEDER);
    let load = (c(5e3, 1e3) / v).conj();
    verdict(
        "constant-power/balance",
        off <= 1e-7 && (i - starting - load).abs() < 1e-6,
        &format!("{off} V, {:?} A", i - starting - load),
    );
    verdict(
        "constant-power/deeper",
        r.dips[1].dip > 0.0 && r.dips[1].before_v > r.dips[1].during_v,
        &format!("{:?}", r.dips[1]),
    );

    let mut study = self::study();
    study.watched = vec!["fan".into()];
    study.hold.shaft_loads = Some(ShaftLoadControls {
        motors: vec![ShaftLoad {
            element: "fan".into(),
            converted_w: 10e3,
        }],
        power_tol_w: 1e-3,
        max_solves: 50,
        solve: None,
    });
    let spec = network(vec![motor("fan", LINES, 1.0)]);
    let r = start(&spec, &machine(None), &study).expect("it starts beside a fan");
    let slip_in = |spec: &NetworkSpec, id: &str| {
        spec.elements.iter().find_map(|e| match &e.kind {
            ElementKind::InductionMotor(m) if e.id == id => Some(m.slip),
            _ => None,
        })
    };
    let ran = slip_in(&r.before.network, "fan");
    verdict(
        "running-motor/slip",
        ran.is_some_and(|s| s < 0.05)
            && slip_in(&r.network, "fan") == ran
            && slip_in(&r.network, "m").is_some_and(|s| s >= 1.0),
        &format!("{ran:?}"),
    );
    verdict(
        "running-motor/dip",
        r.dips[1].dip > 0.1 && r.dips[1].dip < r.dips[0].dip,
        &format!("{:?}", r.dips),
    );
}

#[test]
fn a_start_that_is_not_one_is_refused() {
    let spec = network(loads());
    let good = machine(None);
    let named = |starting: &[&str], watched: &[&str]| MotorStartStudy {
        starting: starting.iter().map(ToString::to_string).collect(),
        watched: watched.iter().map(ToString::to_string).collect(),
        ..study()
    };
    for (case, study) in [
        ("nothing", named(&[], &[])),
        ("not-a-motor", named(&["load-a"], &[])),
        ("unknown", named(&["pump"], &[])),
        ("twice", named(&["m", "m"], &[])),
        ("watch-unknown", named(&["m"], &["attic"])),
        ("watch-a-source", named(&["m"], &["g.a"])),
    ] {
        let result = start(&spec, &good, &study);
        verdict(
            &format!("refused/{case}"),
            matches!(result, Err(AcNetError::BadMotorStart { .. })),
            &format!("{:?}", result.map(|r| r.basis)),
        );
    }
    let mut running = spec.clone();
    for e in &mut running.elements {
        if let ElementKind::InductionMotor(m) = &mut e.kind {
            m.slip = 0.02;
        }
    }
    let result = start(&running, &good, &study());
    verdict(
        "refused/running",
        matches!(result, Err(AcNetError::BadMotorStart { .. })),
        &format!("{:?}", result.map(|r| r.basis)),
    );
    // A second motor at standstill that the study does not name.
    let mut more = loads();
    more.push(motor("other", LINES, 1.0));
    let result = start(&network(more), &good, &study());
    verdict(
        "refused/unnamed-standstill",
        matches!(result, Err(AcNetError::BadInductionMotor { .. })),
        &format!("{:?}", result.map(|r| r.basis)),
    );
    let mut few = study();
    few.hold.max_solves = 2;
    let result = start(&spec, &good, &few);
    verdict(
        "refused/two-solves",
        matches!(
            result,
            Err(AcNetError::MotorStartNotSolved { max_solves: 2, .. })
        ),
        &format!("{:?}", result.map(|r| r.basis)),
    );
    let mut fast = spec;
    fast.frequency_hz = 50.0;
    let result = start(&fast, &good, &study());
    verdict(
        "refused/frequency",
        matches!(result, Err(AcNetError::BadMotorStart { .. })),
        &format!("{:?}", result.map(|r| r.basis)),
    );
}
