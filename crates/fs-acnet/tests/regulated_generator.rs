//! fs-acnet's three-phase generator with a voltage regulator (FE bead
//! B-W2-GEN.1). One JSONL verdict per case.
//! - A balanced load swept from a tenth of the derated power to just below it
//!   has the set voltage, in two solves, and just above it the limit is
//!   active. The same machine with the EMF of the first load left alone does
//!   not hold the voltage.
//! - Each of the two limits is active without the other.
//! - A line-to-neutral and a line-to-line load against the sequence networks
//!   solved by hand.
//! - Constant-power loads draw the current of the set voltage.
//! - A motor that states its power runs at the slip of an ideal source.
//! - A generator without its derated capability, one with another source
//!   beside it, a motor at standstill, and each malformed value are refused.
//!
//! No-claim boundary: one steady state of one machine. Nothing here says what
//! the machine does in a motor start, a dip or a fault.

use fs_acnet::{
    AcNetError, Element, ElementKind, GeneratorCapability, InductionMotor, MAX_VOLTAGE_HOLD_SOLVES,
    NetworkReport, NetworkSpec, NonlinearControls, PhasorConvention, RegulatedGenerator, ShaftLoad,
    ShaftLoadControls, VoltageHoldControls, VoltageHoldReport, carry_shaft_loads, hold_voltage,
    solve,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

/// One JSONL verdict; the detail is written escaped.
fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/regulated-generator\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn near(case: &str, got: C64, want: C64) {
    let error = (got - want).abs() / want.abs();
    verdict(
        case,
        error <= 1e-9,
        &format!("got {got:?}, want {want:?}, relative {error:e}"),
    );
}

fn close(case: &str, got: f64, want: f64, tolerance: f64) {
    verdict(
        case,
        (got - want).abs() <= tolerance,
        &format!("got {got}, want {want} within {tolerance}"),
    );
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 11,
                kernel_id: 4132,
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

const LINE_V: f64 = 208.0;
const Z2: C64 = c(0.004, 0.052);
const Z0: C64 = c(0.003, 0.015);
/// The derated site capability: 80 kVA and 64 kW.
const CAPABILITY: GeneratorCapability = GeneratorCapability {
    apparent_va: 80_000.0,
    power_w: 64_000.0,
};
const LINES: [&str; 3] = ["a", "b", "c"];

fn set() -> C64 {
    c(LINE_V / 3f64.sqrt(), 0.0)
}

/// The derated apparent power as a line current.
fn rated_a() -> f64 {
    CAPABILITY.apparent_va / (3f64.sqrt() * LINE_V)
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
        capability: Some(CAPABILITY),
    }
}

/// `from` and `more`, with the neutral grounded through one ohm: it is not the
/// reference node, and no current returns that way.
fn net(from: &RegulatedGenerator, more: Vec<Element>) -> NetworkSpec {
    let built = from.elements().expect("the generator is well formed");
    let nodes = ["gnd", "n", "a", "b", "c"].map(String::from);
    let mut elements = built.elements;
    elements.push(z("ground", "n", "gnd", C64::ONE));
    elements.extend(more);
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: nodes.into_iter().chain(built.star).collect(),
        elements,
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

/// Three like impedances from line to neutral that take `va` at the set
/// voltage, at the power factor `pf`, lagging.
fn balanced(va: f64, pf: f64) -> Vec<Element> {
    let ohm = c(pf, (1.0 - pf * pf).sqrt()).scale(LINE_V * LINE_V / va);
    LINES.map(|l| z(&format!("load-{l}"), l, "n", ohm)).to_vec()
}

fn controls() -> VoltageHoldControls {
    VoltageHoldControls {
        voltage_tol_v: 1e-9,
        max_solves: 20,
        solve: None,
        shaft_loads: None,
    }
}

fn hold(more: Vec<Element>, by: &VoltageHoldControls) -> Result<VoltageHoldReport, AcNetError> {
    let g = generator();
    with_cx(|cx| hold_voltage(&net(&g, more), &g, by, cx))
}

fn voltage(report: &NetworkReport, node: &str) -> C64 {
    let found = report.node_voltages.iter().find(|n| n.node == node);
    found.expect("the node is reported").voltage
}

/// `|V_ab|`, `|V_bc|`, `|V_ca|`.
fn line_voltages(report: &NetworkReport) -> [f64; 3] {
    let [a, b, c] = LINES.map(|l| voltage(report, l));
    [(a - b).abs(), (b - c).abs(), (c - a).abs()]
}

#[test]
fn the_set_voltage_is_held_across_a_load_sweep_until_the_limit() {
    let mut light = None;
    for share in [0.1, 0.25, 0.5, 0.75, 0.999] {
        let load = balanced(share * CAPABILITY.apparent_va, 0.8);
        let r = hold(load.clone(), &controls()).expect("the load is below the limit");
        for (pair, v) in ["ab", "bc", "ca"]
            .iter()
            .zip(line_voltages(r.steady_state.network()))
        {
            close(&format!("sweep/{share}/{pair}"), v, LINE_V, 1e-8);
        }
        verdict(
            &format!("sweep/{share}/solves"),
            r.solves <= 2,
            &format!("{} solves of a linear network", r.solves),
        );
        close(
            &format!("sweep/{share}/current"),
            r.load.line_current_a,
            share * rated_a(),
            1e-7,
        );
        close(
            &format!("sweep/{share}/power"),
            r.load.power_w,
            share * CAPABILITY.power_w,
            1e-5,
        );
        close(
            &format!("sweep/{share}/reactive"),
            r.reactive_var,
            share * 48_000.0,
            1e-5,
        );
        light.get_or_insert(r.network);
    }

    // Without the regulator: the EMF that holds a tenth of the load, at 0.999
    // of it.
    let mut fixed = light.expect("the sweep has a first load");
    let kept = fixed.elements.len() - 3;
    fixed.elements.truncate(kept);
    fixed
        .elements
        .extend(balanced(0.999 * CAPABILITY.apparent_va, 0.8));
    let r = with_cx(|cx| solve(&fixed, cx)).expect("the network solves");
    let v = line_voltages(&r)[0];
    verdict(
        "sweep/unregulated",
        v < 0.95 * LINE_V,
        &format!("{v} V behind a constant EMF"),
    );
}

#[test]
fn each_limit_is_active_by_itself() {
    let over = |va: f64, pf: f64| match hold(balanced(va, pf), &controls()) {
        Err(AcNetError::GeneratorLimitActive {
            element,
            load,
            capability,
        }) => {
            assert_eq!(element, "g");
            (load, capability)
        }
        other => panic!("{va} VA at {pf} is beyond the limit, got {other:?}"),
    };
    for (case, va, pf, by_current, by_power) in [
        ("both", 1.001 * CAPABILITY.apparent_va, 0.8, true, true),
        ("engine", 70_000.0, 1.0, false, true),
        ("alternator", 90_000.0, 0.3, true, false),
    ] {
        let (load, capability) = over(va, pf);
        close(
            &format!("limit/{case}/current"),
            load.line_current_a,
            va / (3f64.sqrt() * LINE_V),
            1e-7,
        );
        close(&format!("limit/{case}/power"), load.power_w, va * pf, 1e-5);
        close(
            &format!("limit/{case}/capability"),
            capability.line_current_a,
            rated_a(),
            1e-9,
        );
        verdict(
            &format!("limit/{case}/which"),
            (load.line_current_a > capability.line_current_a) == by_current
                && (load.power_w > capability.power_w) == by_power,
            &format!("{load:?} against {capability:?}"),
        );
    }
    let below = hold(balanced(60_000.0, 1.0), &controls());
    verdict("limit/below", below.is_ok(), &format!("{:?}", below.err()));
}

/// One load from line a to neutral. The three sequence currents are equal, so
/// `I_a = V_set / (Z + (Z2 + Z0) / 3)`. A constant EMF of the set voltage
/// behind `Z2` has a third of `Z2` more in its way.
#[test]
fn a_single_phase_load_sees_the_other_two_sequences() {
    let load = c(1.2, 0.4);
    let r = hold(vec![z("load", "a", "n", load)], &controls()).expect("a small load");
    let ia = set() / (load + (Z2 + Z0).scale(1.0 / 3.0));
    let third = ia.scale(1.0 / 3.0);
    near("line-neutral/i1", r.current_a.positive, third);
    near("line-neutral/i2", r.current_a.negative, third);
    near("line-neutral/i0", r.current_a.zero, third);
    near("line-neutral/v1", r.voltage_v.positive, set());
    near("line-neutral/v2", r.voltage_v.negative, -(Z2 * third));
    near("line-neutral/v0", r.voltage_v.zero, -(Z0 * third));
    close(
        "line-neutral/largest",
        r.load.line_current_a,
        ia.abs(),
        1e-7,
    );
    let network = r.steady_state.network();
    near(
        "line-neutral/terminal",
        voltage(network, "a") - voltage(network, "n"),
        load * ia,
    );
    let constant_emf = set() / (load + (Z2.scale(2.0) + Z0).scale(1.0 / 3.0));
    verdict(
        "line-neutral/not-a-constant-emf",
        (constant_emf - ia).abs() > 1e-3 * ia.abs(),
        &format!("{constant_emf:?} against {ia:?}"),
    );
}

/// One load from line b to line c: no zero sequence, `I_2 = -I_1` and
/// `V_1 - V_2 = Z I_1`, so `I_1 = V_set / (Z + Z2)`.
#[test]
fn a_line_to_line_load_has_no_zero_sequence() {
    let load = c(1.5, 0.5);
    let r = hold(vec![z("load", "b", "c", load)], &controls()).expect("a small load");
    let i1 = set() / (load + Z2);
    near("line-line/i1", r.current_a.positive, i1);
    near("line-line/i2", r.current_a.negative, -i1);
    near("line-line/v1", r.voltage_v.positive, set());
    near("line-line/v2", r.voltage_v.negative, Z2 * i1);
    verdict(
        "line-line/zero",
        r.current_a.zero.abs() < 1e-9 && r.voltage_v.zero.abs() < 1e-9,
        &format!("{:?} {:?}", r.current_a.zero, r.voltage_v.zero),
    );
}

/// Balanced constant-power loads at a held voltage draw `conj(S / V)`. Their
/// least voltage is 1 % below the set one: a search that began at an EMF of
/// the set voltage would meet it.
#[test]
fn constant_power_loads_draw_the_current_of_the_set_voltage() {
    let s = c(16_000.0, 10_000.0);
    let v_ref_v = set().re;
    let loads: Vec<Element> = LINES
        .iter()
        .map(|l| Element {
            id: format!("load-{l}"),
            kind: ElementKind::ZipLoad {
                a: (*l).into(),
                b: "n".into(),
                v_ref_v,
                s_ref_va: s,
                zip_p: [0.0, 0.0, 1.0],
                zip_q: [0.0, 0.0, 1.0],
                v_min_v: 0.99 * v_ref_v,
            },
        })
        .collect();
    let by = VoltageHoldControls {
        voltage_tol_v: 1e-7,
        max_solves: 30,
        solve: Some(NonlinearControls {
            voltage_tol_v: 1e-9,
            power_tol_va: 1e-6,
            fixed_point_max_iterations: 200,
            anderson_depth: 4,
            newton_max_iterations: 30,
        }),
        shaft_loads: None,
    };
    let r = hold(loads.clone(), &by).expect("the load is below the limit");
    let want = (s / set()).conj();
    let got = r.current_a.positive;
    close("constant-power/current", (got - want).abs(), 0.0, 1e-6);
    close("constant-power/power", r.load.power_w, 48_000.0, 1e-4);
    verdict(
        "constant-power/iterates",
        r.solves > 2,
        &format!("{} solves", r.solves),
    );

    let few = VoltageHoldControls {
        max_solves: 2,
        ..by
    };
    let refused = hold(loads, &few);
    verdict(
        "constant-power/too-few-solves",
        matches!(&refused, Err(AcNetError::GeneratorVoltageNotHeld { element, max_solves: 2 }) if element == "g"),
        &format!("{:?}", refused.err()),
    );
}

const LOAD_W: f64 = 3822.0;

fn motor(slip: f64) -> Element {
    Element {
        id: "m".into(),
        kind: ElementKind::InductionMotor(InductionMotor {
            lines: LINES.map(String::from),
            stator_ohm: c(0.407, 0.528),
            magnetizing_ohm: c(0.0, 19.1),
            rotor_ohm: c(0.283, 0.792),
            slip,
        }),
    }
}

/// On a balanced network the held terminals are three ideal sources, so a
/// motor carries its load at the slip it has on them.
#[test]
fn a_loaded_motor_runs_as_on_an_ideal_source() {
    let loads = ShaftLoadControls {
        motors: vec![ShaftLoad {
            element: "m".into(),
            converted_w: LOAD_W,
        }],
        power_tol_w: 1e-6,
        max_solves: 50,
        solve: None,
    };
    let by = VoltageHoldControls {
        shaft_loads: Some(loads.clone()),
        ..controls()
    };
    // The slip a loaded motor states is not used.
    let r = hold(vec![motor(1.0)], &by).expect("the motor carries its load");
    let h = 0.75_f64.sqrt();
    let turns = [C64::ONE, c(-0.5, -h), c(-0.5, h)];
    let mut ideal = NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: ["gnd", "a", "b", "c"].map(String::from).to_vec(),
        elements: vec![motor(1.0)],
    };
    for (line, turn) in LINES.iter().zip(turns) {
        ideal.elements.push(Element {
            id: format!("v{line}"),
            kind: ElementKind::IdealSource {
                pos: (*line).into(),
                neg: "gnd".into(),
                emf: set() * turn,
            },
        });
    }
    let want = with_cx(|cx| carry_shaft_loads(&ideal, &loads, cx)).expect("it carries its load");
    let carried = r.shaft_loads.as_ref().expect("the slips are reported");
    close(
        "motor/slip",
        carried.motors[0].slip,
        want.motors[0].slip,
        1e-9,
    );
    close(
        "motor/converted",
        carried.motors[0].converted_w,
        LOAD_W,
        1e-6,
    );
    let used = r.network.elements.iter().find_map(|e| match &e.kind {
        ElementKind::InductionMotor(m) => Some(m.slip),
        _ => None,
    });
    verdict(
        "motor/network",
        used == Some(carried.motors[0].slip),
        &format!("{used:?}"),
    );

    let running = hold(vec![motor(want.motors[0].slip)], &controls());
    verdict(
        "motor/stated",
        running.is_ok(),
        &format!("{:?}", running.err()),
    );
    for (case, slip) in [("standstill", 1.0), ("beyond-largest-power", 0.4)] {
        let refused = hold(vec![motor(slip)], &controls());
        verdict(
            &format!("motor/{case}"),
            matches!(&refused, Err(AcNetError::BadInductionMotor { element, reason })
                if element == "m" && reason.contains("starting or stalled")),
            &format!("{refused:?}"),
        );
    }
}

fn refusal(g: &RegulatedGenerator) -> AcNetError {
    match g.elements() {
        Err(e) => e,
        Ok(built) => panic!("{g:?} is not a generator, built {built:?}"),
    }
}

#[test]
fn a_generator_that_states_too_little_or_nonsense_is_refused() {
    let missing = refusal(&RegulatedGenerator {
        capability: None,
        ..generator()
    });
    verdict(
        "refused/no-capability",
        missing
            == AcNetError::MissingInput {
                element: "g".into(),
                input: "derated_capability",
            },
        &missing.to_string(),
    );
    let capability = |apparent_va, power_w| RegulatedGenerator {
        capability: Some(GeneratorCapability {
            apparent_va,
            power_w,
        }),
        ..generator()
    };
    for (case, g) in [
        ("no-apparent-power", capability(0.0, 1.0)),
        ("no-power", capability(1.0, 0.0)),
        ("not-finite", capability(f64::NAN, 1.0)),
        ("power-above-apparent", capability(1.0, 1.1)),
        (
            "no-set-voltage",
            RegulatedGenerator {
                set_line_v: 0.0,
                ..generator()
            },
        ),
        (
            "no-rated-voltage",
            RegulatedGenerator {
                rated_line_v: -1.0,
                ..generator()
            },
        ),
    ] {
        let e = refusal(&g);
        verdict(
            &format!("refused/{case}"),
            matches!(&e, AcNetError::BadRegulatedGenerator { element, .. } if element == "g"),
            &e.to_string(),
        );
    }
    let e = refusal(&RegulatedGenerator {
        z2_ohm: C64::ZERO,
        ..generator()
    });
    verdict(
        "refused/no-z2",
        matches!(e, AcNetError::BadSequenceSource { .. }),
        &e.to_string(),
    );
}

#[test]
fn a_network_the_steady_state_does_not_describe_is_refused() {
    let light = || balanced(8_000.0, 0.8);
    let utility = Element {
        id: "utility".into(),
        kind: ElementKind::TheveninSource {
            pos: "a".into(),
            neg: "n".into(),
            emf: set(),
            z: C64::ONE,
        },
    };
    let mut two = light();
    two.push(utility);
    let e = hold(two, &controls()).expect_err("two sources");
    verdict(
        "network/another-source",
        matches!(&e, AcNetError::BadRegulatedGenerator { reason, .. } if reason.contains("another source")),
        &e.to_string(),
    );

    // The network of one machine and the description of another.
    let g = generator();
    let other = RegulatedGenerator {
        z2_ohm: Z2.scale(2.0),
        ..generator()
    };
    let spec = net(&g, light());
    let e =
        with_cx(|cx| hold_voltage(&spec, &other, &controls(), cx)).expect_err("another machine");
    verdict(
        "network/another-machine",
        matches!(&e, AcNetError::BadRegulatedGenerator { reason, .. } if reason.contains("built into")),
        &e.to_string(),
    );

    for (case, by) in [
        (
            "tolerance",
            VoltageHoldControls {
                voltage_tol_v: 0.0,
                ..controls()
            },
        ),
        (
            "no-solves",
            VoltageHoldControls {
                max_solves: 0,
                ..controls()
            },
        ),
        (
            "many-solves",
            VoltageHoldControls {
                max_solves: MAX_VOLTAGE_HOLD_SOLVES + 1,
                ..controls()
            },
        ),
    ] {
        let e = hold(light(), &by).expect_err("the controls are out of range");
        verdict(
            &format!("controls/{case}"),
            matches!(e, AcNetError::BadVoltageHoldControls { .. }),
            &e.to_string(),
        );
    }
}
