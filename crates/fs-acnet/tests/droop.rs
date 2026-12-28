//! fs-acnet's generators in parallel (FE bead B-W2-GEN.2). One JSONL verdict
//! per case.
//! - Two machines on one bus against the closed form of their droops, with a
//!   load that depends on the voltage and one that does not.
//! - An unbalanced load, whose negative sequence the machines split by their
//!   own impedances and not by droop.
//! - Two machines with a line between them: each on its droop, and the power
//!   balance over the network.
//! - The refusal without a droop, a machine above its capability, and each
//!   malformed value.
//!
//! No-claim boundary: single steady states. Nothing here says how the machines
//! get there or whether they stay in step.

use fs_acnet::{
    AcNetError, Droop, Element, ElementKind, GeneratorCapability, InductionMotor,
    LoadShareControls, LoadShareReport, NetworkSpec, NonlinearControls, ParallelGenerator,
    PhasorConvention, RegulatedGenerator, ShaftLoad, ShaftLoadControls, share_load,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

/// One JSONL verdict; the detail is written escaped.
fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/droop\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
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
                seed: 14,
                kernel_id: 4135,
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
/// 3 Hz and 19.2 V over 80 kW and 60 kvar, and half of that.
const FIRST: Droop = Droop {
    no_load_hz: 61.8,
    hz_per_w: 3.75e-5,
    v_per_var: 3.2e-4,
};
const SECOND: Droop = Droop {
    no_load_hz: 61.5,
    hz_per_w: 1.875e-5,
    v_per_var: 1.6e-4,
};

/// A 480 V machine at the nodes `{bus}a` to `{bus}c`.
fn machine(id: &str, bus: &str, z2: C64, droop: Option<Droop>) -> ParallelGenerator {
    ParallelGenerator {
        generator: RegulatedGenerator {
            id: id.into(),
            lines: LINES.map(|l| format!("{bus}{l}")),
            neutral: "n".into(),
            set_line_v: 480.0,
            rated_line_v: 480.0,
            z2_ohm: z2,
            z0_ohm: c(0.02, 0.07),
            capability: Some(GeneratorCapability {
                apparent_va: 100e3,
                power_w: 80e3,
            }),
        },
        droop,
    }
}

const Z2: [C64; 2] = [c(0.01, 0.3), c(0.02, 0.2)];

/// Both machines on the bus `x-`.
fn pair(droops: [Option<Droop>; 2]) -> Vec<ParallelGenerator> {
    vec![
        machine("g1", "x-", Z2[0], droops[0]),
        machine("g2", "x-", Z2[1], droops[1]),
    ]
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

/// Three loads of `ohm` from the lines of `bus` to the neutral.
fn loads(bus: &str, ohm: C64) -> Vec<Element> {
    LINES
        .iter()
        .map(|l| z(&format!("load-{bus}{l}"), &format!("{bus}{l}"), "n", ohm))
        .collect()
}

fn net(machines: &[ParallelGenerator], buses: &[&str], more: Vec<Element>) -> NetworkSpec {
    let mut nodes: Vec<String> = vec!["n".into()];
    for bus in buses {
        nodes.extend(LINES.map(|l| format!("{bus}{l}")));
    }
    let mut elements = Vec::new();
    for m in machines {
        let built = m.generator.elements().expect("the machine is well formed");
        nodes.extend(built.star);
        elements.extend(built.elements);
    }
    elements.extend(more);
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "n".into(),
        nodes,
        elements,
    }
}

fn controls(solve: Option<NonlinearControls>) -> LoadShareControls {
    LoadShareControls {
        voltage_tol_v: 1e-7,
        frequency_tol_hz: 1e-8,
        max_iterations: 30,
        solve,
        shaft_loads: None,
    }
}

fn share(
    spec: &NetworkSpec,
    machines: &[ParallelGenerator],
    by: &LoadShareControls,
) -> Result<LoadShareReport, AcNetError> {
    with_cx(|cx| share_load(spec, machines, by, cx))
}

#[test]
fn two_machines_on_one_bus_share_by_their_slopes() {
    let machines = pair([Some(FIRST), Some(SECOND)]);
    let spec = net(&machines, &["x-"], loads("x-", c(1.8, 0.9)));
    let r = share(&spec, &machines, &controls(None)).expect("they share it");
    // By hand: V = 480 - K Q with K the two slopes in parallel and Q = b V^2,
    // then P = g V^2 and the frequency both droops give.
    let (g, b) = (1.8 / 4.05, 0.9 / 4.05);
    let k = FIRST.v_per_var * SECOND.v_per_var / (FIRST.v_per_var + SECOND.v_per_var);
    let v = ((4.0 * k * b).mul_add(480.0, 1.0).sqrt() - 1.0) / (2.0 * k * b);
    let (weak, stiff) = (1.0 / FIRST.hz_per_w, 1.0 / SECOND.hz_per_w);
    let f = (FIRST.no_load_hz * weak + SECOND.no_load_hz * stiff - g * v * v) / (weak + stiff);
    close("bus/voltage-by-hand", v, 474.659_516_292_6, 1e-12);
    close("bus/frequency", r.frequency_hz, f, 1e-9);
    close("bus/frequency-number", r.frequency_hz, 60.348_324_131, 1e-9);
    for (s, d) in r.shares.iter().zip([FIRST, SECOND]) {
        close(
            &format!("bus/{}-voltage", s.id),
            s.voltage_v.positive.abs() * 3f64.sqrt(),
            v,
            1e-8,
        );
        close(
            &format!("bus/{}-power", s.id),
            s.load.power_w,
            (d.no_load_hz - f) / d.hz_per_w,
            1e-6,
        );
        close(
            &format!("bus/{}-reactive", s.id),
            s.reactive_var,
            (480.0 - v) / d.v_per_var,
            1e-6,
        );
    }
    let first = r.shares[0].voltage_v.positive;
    verdict(
        "bus/reference",
        first.im.abs() < 1e-9 && first.re > 0.0 && r.iterations <= 8,
        &format!("{first:?} after {} steps", r.iterations),
    );

    // Constant power: the frequency is known without the voltage.
    let kva = |l: &&str| Element {
        id: format!("pq-{l}"),
        kind: ElementKind::ZipLoad {
            a: format!("x-{l}"),
            b: "n".into(),
            v_ref_v: 277.0,
            s_ref_va: c(30e3, 10e3),
            zip_p: [0.0, 0.0, 1.0],
            zip_q: [0.0, 0.0, 1.0],
            v_min_v: 200.0,
        },
    };
    let spec = net(&machines, &["x-"], LINES.iter().map(kva).collect());
    let nonlinear = NonlinearControls {
        voltage_tol_v: 1e-10,
        power_tol_va: 1e-6,
        fixed_point_max_iterations: 500,
        anderson_depth: 4,
        newton_max_iterations: 30,
    };
    let r = share(&spec, &machines, &controls(Some(nonlinear))).expect("they share it");
    let f = (FIRST.no_load_hz * weak + SECOND.no_load_hz * stiff - 90e3) / (weak + stiff);
    close("constant-power/frequency", r.frequency_hz, f, 1e-9);
    let reactive: f64 = r.shares.iter().map(|s| s.reactive_var).sum();
    close("constant-power/reactive", reactive, 30e3, 1e-6);
    close("constant-power/split", r.shares[1].reactive_var, 20e3, 1e-6);
}

#[test]
fn an_unbalanced_load_splits_its_negative_sequence_by_impedance() {
    let machines = pair([Some(FIRST), Some(SECOND)]);
    let mut more = loads("x-", c(4.0, 1.0));
    more.push(z("single", "x-a", "x-b", c(9.0, 0.0)));
    let spec = net(&machines, &["x-"], more);
    let r = share(&spec, &machines, &controls(None)).expect("they share it");
    let [one, two] = [&r.shares[0], &r.shares[1]].map(|s| s.current_a.negative);
    verdict(
        "unbalanced/split",
        one.abs() > 1.0 && (one * Z2[0] - two * Z2[1]).abs() < 1e-8,
        &format!("{one:?} and {two:?}"),
    );
}

#[test]
fn with_a_line_between_them_each_machine_is_on_its_own_droop() {
    let machines = vec![
        machine("g1", "x-", Z2[0], Some(FIRST)),
        machine("g2", "y-", Z2[1], Some(SECOND)),
    ];
    let line = c(0.05, 0.03);
    let mut more = loads("x-", c(4.0, 1.0));
    more.extend(loads("y-", c(5.0, 3.0)));
    more.extend(LINES.map(|l| {
        z(
            &format!("tie-{l}"),
            &format!("x-{l}"),
            &format!("y-{l}"),
            line,
        )
    }));
    let spec = net(&machines, &["x-", "y-"], more);
    let r = share(&spec, &machines, &controls(None)).expect("they share it");
    for (s, d) in r.shares.iter().zip([FIRST, SECOND]) {
        close(
            &format!("tie/{}-frequency", s.id),
            d.no_load_hz - d.hz_per_w * s.load.power_w,
            r.frequency_hz,
            1e-9,
        );
        close(
            &format!("tie/{}-voltage", s.id),
            s.voltage_v.positive.abs() * 3f64.sqrt(),
            d.v_per_var.mul_add(-s.reactive_var, 480.0),
            1e-8,
        );
    }
    // Power by hand from the node voltages.
    let network = r.steady_state.network();
    let v = |node: String| {
        let found = network.node_voltages.iter().find(|n| n.node == node);
        found.expect("the node is reported").voltage
    };
    let taken: f64 = LINES
        .iter()
        .map(|l| {
            let (x, y) = (v(format!("x-{l}")), v(format!("y-{l}")));
            let of = |v: C64, z: C64| v.norm_sq() * z.re / z.norm_sq();
            of(x, c(4.0, 1.0)) + of(y, c(5.0, 3.0)) + of(x - y, line)
        })
        .sum();
    let given: f64 = r.shares.iter().map(|s| s.load.power_w).sum();
    close("tie/balance", given, taken, 1e-9);
}

/// Every trial of the slip solves the machines' droops again.
#[test]
fn a_motor_carries_its_load_while_the_machines_share_it() {
    const LOAD_W: f64 = 15e3;
    let machines = pair([Some(FIRST), Some(SECOND)]);
    let mut more = loads("x-", c(4.0, 1.0));
    more.push(Element {
        id: "m".into(),
        kind: ElementKind::InductionMotor(InductionMotor {
            lines: LINES.map(|l| format!("x-{l}")),
            stator_ohm: c(0.4, 0.5),
            magnetizing_ohm: c(0.0, 19.0),
            rotor_ohm: c(0.28, 0.8),
            slip: 1.0,
        }),
    });
    let spec = net(&machines, &["x-"], more);
    let by = LoadShareControls {
        shaft_loads: Some(ShaftLoadControls {
            motors: vec![ShaftLoad {
                element: "m".into(),
                converted_w: LOAD_W,
            }],
            power_tol_w: 1e-3,
            max_solves: 50,
            solve: None,
        }),
        ..controls(None)
    };
    let r = share(&spec, &machines, &by).expect("they share it");
    let carried = &r.shaft_loads.as_ref().expect("the slip is reported").motors[0];
    close("motor/converted", carried.converted_w, LOAD_W, 1e-6);
    let used = r.network.elements.iter().find_map(|e| match &e.kind {
        ElementKind::InductionMotor(m) => Some(m.slip),
        _ => None,
    });
    verdict(
        "motor/network",
        used == Some(carried.slip) && carried.slip < 0.05,
        &format!("{used:?}"),
    );
    // The resistors and the motor's converted power, with its losses above.
    let v = r.shares[0].voltage_v.positive.abs();
    let resistors = 3.0 * v * v * 4.0 / 17.0;
    let given: f64 = r.shares.iter().map(|s| s.load.power_w).sum();
    verdict(
        "motor/power",
        given > resistors + LOAD_W && given < resistors + 1.2 * LOAD_W,
        &format!("{given} W with {resistors} W in the resistors"),
    );
    for (s, d) in r.shares.iter().zip([FIRST, SECOND]) {
        close(
            &format!("motor/{}-frequency", s.id),
            d.no_load_hz - d.hz_per_w * s.load.power_w,
            r.frequency_hz,
            1e-9,
        );
    }
}

#[test]
fn a_droop_that_is_missing_or_a_share_too_large_is_a_finding() {
    let both = pair([Some(FIRST), Some(SECOND)]);
    let spec = net(&both, &["x-"], loads("x-", c(1.8, 0.9)));
    for (case, droops, named) in [
        ("one", [Some(FIRST), None], vec!["g2"]),
        ("both", [None, None], vec!["g1", "g2"]),
    ] {
        let result = share(&spec, &pair(droops), &controls(None));
        verdict(
            &format!("without-droop/{case}"),
            matches!(&result, Err(AcNetError::UnsupportedConfiguration { what, elements })
                if *what == "parallel_grid_forming_without_droop" && *elements == named),
            &format!("{:?}", result.map(|r| r.frequency_hz)),
        );
    }
    // The first machine set 0.8 Hz lower leaves the second one 82.7 kW.
    let low = Droop {
        no_load_hz: 61.0,
        ..FIRST
    };
    let result = share(&spec, &pair([Some(low), Some(SECOND)]), &controls(None));
    let high = Droop {
        no_load_hz: 61.9,
        ..SECOND
    };
    let over = share(&spec, &pair([Some(low), Some(high)]), &controls(None));
    verdict(
        "limit/below",
        result.is_ok(),
        &format!("{:?}", result.map(|r| r.frequency_hz)),
    );
    match over {
        Err(AcNetError::GeneratorLimitActive { element, load, .. }) => {
            assert_eq!(element, "g2");
            verdict(
                "limit/above",
                load.power_w > 82e3 && load.power_w < 83.5e3,
                &format!("{} W", load.power_w),
            );
        }
        other => panic!("the second machine is above 80 kW, got {other:?}"),
    }
}

#[test]
fn what_gives_no_common_state_is_refused() {
    let good = pair([Some(FIRST), Some(SECOND)]);
    let spec = net(&good, &["x-"], loads("x-", c(1.8, 0.9)));
    let by = controls(None);
    let flat = pair([
        Some(FIRST),
        Some(Droop {
            hz_per_w: 0.0,
            ..SECOND
        }),
    ]);
    let twice = vec![good[0].clone(), good[0].clone()];
    let mut none = by.clone();
    none.max_iterations = 0;
    let mut loose = by.clone();
    loose.voltage_tol_v = f64::NAN;
    for (case, result) in [
        ("one-machine", share(&spec, &good[..1], &by)),
        ("same-id", share(&spec, &twice, &by)),
        ("no-slope", share(&spec, &flat, &by)),
        ("no-steps", share(&spec, &good, &none)),
        ("no-tolerance", share(&spec, &good, &loose)),
    ] {
        verdict(
            &format!("refused/{case}"),
            matches!(result, Err(AcNetError::BadLoadShare { .. })),
            &format!("{:?}", result.map(|r| r.frequency_hz)),
        );
    }
    let mut third = spec.clone();
    third.elements.push(Element {
        id: "grid".into(),
        kind: ElementKind::TheveninSource {
            pos: "x-a".into(),
            neg: "n".into(),
            emf: c(277.0, 0.0),
            z: c(0.1, 0.0),
        },
    });
    let result = share(&third, &good, &by);
    verdict(
        "refused/third-source",
        matches!(result, Err(AcNetError::BadRegulatedGenerator { .. })),
        &format!("{:?}", result.map(|r| r.frequency_hz)),
    );
    let mut short = by;
    short.max_iterations = 1;
    let result = share(&spec, &good, &short);
    verdict(
        "refused/one-step",
        matches!(
            result,
            Err(AcNetError::LoadShareNotSettled {
                max_iterations: 1,
                ..
            })
        ),
        &format!("{:?}", result.map(|r| r.frequency_hz)),
    );
}
