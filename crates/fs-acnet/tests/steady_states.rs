//! Several steady states of one network (FE bead fe-o2mj), against closed
//! forms:
//!
//! - three constant-power loads on a floating star have the two roots of a
//!   quadratic, and the plain solve gives one of them;
//! - two like loads in series, part impedance and part power, have an equal
//!   state and an unequal pair;
//! - impedance loads have one;
//! - beside a motor that states its power, each state has its own slip,
//!   against values solved outside this workspace.
//!
//! One JSONL verdict per case. Nothing here says which state a network
//! takes, or that a search finds all of them.

use fs_acnet::{
    AcNetError, Element, ElementKind, InductionMotor, NetworkReport, NetworkSpec,
    NonlinearControls, PhasorConvention, START_SCALE, ShaftLoad, ShaftLoadCause, ShaftLoadControls,
    StateSearch, StateSearchReport, StateStart, carry_shaft_loads, same_state,
    search_steady_states, solve_nonlinear,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/steady-states\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn in_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let stream = StreamKey {
            seed: 7,
            kernel_id: 4114,
            tile: 0,
            iteration: 0,
        };
        f(&Cx::new(
            &gate,
            arena,
            stream,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

const CONTROLS: NonlinearControls = NonlinearControls {
    voltage_tol_v: 1e-7,
    power_tol_va: 1e-5,
    fixed_point_max_iterations: 100,
    anderson_depth: 4,
    newton_max_iterations: 60,
};

const fn real(v: f64) -> C64 {
    C64::new(v, 0.0)
}

/// One load of `(watts, impedance share)`, the rest constant power, from
/// each of `emfs` through 1 milliohm to `star`.
fn star(emfs: &[C64], loads: &[(f64, f64)], v_min_v: f64) -> NetworkSpec {
    let mut nodes = vec!["gnd".to_string(), "star".to_string()];
    let mut elements = Vec::new();
    for (i, (emf, (watts, z))) in emfs.iter().zip(loads).enumerate() {
        let (s, l) = (format!("s{i}"), format!("l{i}"));
        nodes.extend([s.clone(), l.clone()]);
        elements.extend([
            Element {
                id: format!("v{i}"),
                kind: ElementKind::IdealSource {
                    pos: s.clone(),
                    neg: "gnd".into(),
                    emf: *emf,
                },
            },
            Element {
                id: format!("z{i}"),
                kind: ElementKind::Impedance {
                    a: s,
                    b: l.clone(),
                    z: C64::new(1e-3, 2.5e-4),
                },
            },
            Element {
                id: format!("load{i}"),
                kind: ElementKind::ZipLoad {
                    a: l,
                    b: "star".into(),
                    v_ref_v: 120.0,
                    s_ref_va: real(*watts),
                    zip_p: [*z, 0.0, 1.0 - z],
                    zip_q: [*z, 0.0, 1.0 - z],
                    v_min_v,
                },
            },
        ]);
    }
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes,
        elements,
    }
}

fn three_lines() -> [C64; 3] {
    [0.0_f64, -120.0, -240.0].map(|deg| {
        let (sin, cos) = deg.to_radians().sin_cos();
        C64::new(114.0 * cos, 114.0 * sin)
    })
}

fn all(n: usize, distinct_voltage_v: f64) -> StateSearch {
    StateSearch {
        loads: (0..n).map(|i| format!("load{i}")).collect(),
        distinct_voltage_v,
    }
}

fn search(spec: &NetworkSpec, s: &StateSearch) -> Result<StateSearchReport, AcNetError> {
    in_cx(|cx| search_steady_states(spec, s, &CONTROLS, None, cx))
}

/// Each load's voltage magnitude.
fn volts(r: &NetworkReport, n: usize) -> Vec<f64> {
    let at = |name: &str| {
        r.node_voltages
            .iter()
            .find(|v| v.node == name)
            .expect("a declared node")
            .voltage
    };
    (0..n)
        .map(|i| (at(&format!("l{i}")) - at("star")).abs())
        .collect()
}

fn near(a: &[f64], b: &[f64], tol: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() <= tol)
}

/// The load voltages at the two roots of `sum P_i / (E_i - s) = 0`, lines
/// without impedance.
fn quadratic(e: [C64; 3], p: [f64; 3]) -> [Vec<f64>; 2] {
    let pair = |i: usize| (e[(i + 1) % 3], e[(i + 2) % 3]);
    let a = p[0] + p[1] + p[2];
    let b = (0..3).fold(C64::ZERO, |acc, i| {
        acc - (pair(i).0 + pair(i).1).scale(p[i])
    });
    let c = (0..3).fold(C64::ZERO, |acc, i| {
        acc + (pair(i).0 * pair(i).1).scale(p[i])
    });
    let d = b * b - c.scale(4.0 * a);
    // The principal square root in polar form.
    let (m, half) = (d.abs().sqrt(), d.im.atan2(d.re) / 2.0);
    let root = C64::new(m * half.cos(), m * half.sin());
    [root, C64::ZERO - root].map(|r| {
        let s = (r - b).scale(0.5 / a);
        e.iter().map(|&e| (e - s).abs()).collect()
    })
}

#[test]
fn three_constant_power_loads_have_both_roots_of_the_quadratic() {
    for watts in [[1200.0, 1200.0, 1000.0], [1200.0, 900.0, 600.0]] {
        let spec = star(&three_lines(), &watts.map(|p| (p, 0.0)), 30.0);
        let got = search(&spec, &all(3, 0.1)).expect("a search");
        let found: Vec<Vec<f64>> = got
            .states
            .iter()
            .map(|s| volts(&s.steady_state.network, 3))
            .collect();
        let want = quadratic(three_lines(), watts);
        verdict(
            &format!("quadratic/{watts:?}/both"),
            found.len() == 2
                && want.iter().all(|w| found.iter().any(|f| near(f, w, 0.1)))
                && got.starts == 7
                && got.unsolved.is_empty(),
            &format!("{found:?} against {want:?}, {} starts", got.starts),
        );
        // The planted difference: the plain solve gives one of the two.
        let plain = in_cx(|cx| solve_nonlinear(&spec, &CONTROLS, cx)).expect("a steady state");
        let alike = got
            .states
            .iter()
            .filter(|s| same_state(&s.steady_state.network, &plain.network, 0.1))
            .count();
        verdict(
            &format!("quadratic/{watts:?}/plain-gives-one"),
            alike == 1,
            &format!("{:?}", volts(&plain.network, 3)),
        );
    }
}

/// Equal loads give a double root. Newton stops short of it by a few
/// hundredths of a volt, from a different side for each start: one state at
/// a stated 0.1 V.
#[test]
fn a_double_root_is_one_state() {
    let spec = star(&three_lines(), &[(1200.0, 0.0); 3], 30.0);
    let got = search(&spec, &all(3, 0.1)).expect("a search");
    verdict(
        "double/one",
        got.states.len() == 1 && got.states[0].start == StateStart::Linear,
        &format!("{} states", got.states.len()),
    );
}

/// `I(v) = P (z v / v_ref^2 + p / v)` is equal for two loads in series at
/// `v_a = v_b`, and at `v_a v_b = (p / z) v_ref^2`: with z = 0.6 and p = 0.4
/// across 240 V, 189.28 and 50.72 V.
#[test]
fn two_like_loads_in_series_have_an_equal_and_an_unequal_state() {
    let spec = star(&[real(120.0), real(-120.0)], &[(1200.0, 0.6); 2], 30.0);
    let got = search(&spec, &all(2, 0.1)).expect("a search");
    let found: Vec<Vec<f64>> = got
        .states
        .iter()
        .map(|s| volts(&s.steady_state.network, 2))
        .collect();
    let off = (120.0_f64 * 120.0 - 0.4 / 0.6 * 120.0 * 120.0).sqrt();
    let want = [
        vec![120.0, 120.0],
        vec![120.0 - off, 120.0 + off],
        vec![120.0 + off, 120.0 - off],
    ];
    verdict(
        "series/three",
        found.len() == 3 && want.iter().zip(&found).all(|(w, f)| near(w, f, 0.1)),
        &format!("{found:?} against {want:?}"),
    );
    verdict(
        "series/first-start-named",
        got.states[1].start
            == StateStart::ScaledLoad {
                element: "load0".into(),
                scale: START_SCALE,
            },
        &format!("{:?}", got.states[1].start),
    );
}

#[test]
fn impedance_loads_have_one_state() {
    let spec = star(
        &three_lines(),
        &[(1200.0, 1.0), (900.0, 1.0), (600.0, 1.0)],
        30.0,
    );
    let got = search(&spec, &all(3, 0.1)).expect("a search");
    verdict(
        "impedance/one",
        got.states.len() == 1 && got.starts == 7 && got.unsolved.is_empty(),
        &format!("{} states", got.states.len()),
    );
}

/// With a 90 V minimum the second state of 1200, 1200 and 1000 W puts
/// `load2` at 82.8 V, outside its model. It is not a state to report, and
/// the search says so.
#[test]
fn a_state_outside_a_loads_model_is_named_not_reported() {
    let spec = star(
        &three_lines(),
        &[(1200.0, 0.0), (1200.0, 0.0), (1000.0, 0.0)],
        90.0,
    );
    let got = search(&spec, &all(3, 0.1)).expect("a search");
    let below: Vec<f64> = got
        .unsolved
        .iter()
        .filter_map(|u| match &u.refusal {
            AcNetError::ConstantPowerBelowMinimumVoltage {
                element, voltage_v, ..
            } if element == "load2" => Some(*voltage_v),
            _ => None,
        })
        .collect();
    verdict(
        "below-minimum/named",
        got.states.len() == 1
            && !below.is_empty()
            && below.len() == got.unsolved.len()
            && below.iter().all(|v| (v - 82.8).abs() < 0.1),
        &format!("{} states, {below:?}", got.states.len()),
    );
}

#[test]
fn a_search_repeats_and_ignores_the_order_of_its_loads() {
    let spec = star(
        &three_lines(),
        &[(1200.0, 0.0), (900.0, 0.0), (600.0, 0.0)],
        30.0,
    );
    let first = search(&spec, &all(3, 0.1)).expect("a search");
    let mut other = all(3, 0.1);
    other.loads.reverse();
    verdict(
        "repeat/equal",
        search(&spec, &all(3, 0.1)).as_ref() == Ok(&first)
            && search(&spec, &other).as_ref() == Ok(&first),
        &format!("{} states", first.states.len()),
    );
}

#[test]
fn a_search_that_cannot_run_is_refused() {
    let mut spec = star(&three_lines(), &[(1200.0, 0.0); 3], 30.0);
    if let ElementKind::ZipLoad { s_ref_va, .. } = &mut spec.elements[8].kind {
        *s_ref_va = C64::ZERO;
    }
    let named = |loads: &[&str], distinct_voltage_v: f64| StateSearch {
        loads: loads.iter().map(|s| (*s).to_string()).collect(),
        distinct_voltage_v,
    };
    for (case, s, element) in [
        ("unknown", named(&["load9"], 0.1), "load9"),
        ("not-a-load", named(&["z0"], 0.1), "z0"),
        ("no-power", named(&["load2"], 0.1), "load2"),
        ("twice", named(&["load0", "load0"], 0.1), "load0"),
        ("none", named(&[], 0.1), ""),
        ("finer-than-the-solve", named(&["load0"], 1e-9), ""),
        ("not-finite", named(&["load0"], f64::NAN), ""),
    ] {
        let got = search(&spec, &s);
        verdict(
            &format!("refuse/{case}"),
            matches!(&got, Err(AcNetError::BadStateSearch { element: e, .. }) if e == element),
            &format!("{got:?}"),
        );
    }
}

const LOAD_W: f64 = 3822.0;

/// Three constant-power loads on a floating star, 0.1 ohm in the first
/// line, and a motor on the same three lines that converts `converted_w`.
fn beside_a_motor(converted_w: f64) -> (NetworkSpec, ShaftLoadControls) {
    let watts = [1200.0, 1200.0, 1000.0].map(|p| (p, 0.0));
    let mut spec = star(&three_lines(), &watts, 30.0);
    for e in &mut spec.elements {
        if let ElementKind::Impedance { z, .. } = &mut e.kind
            && e.id == "z0"
        {
            *z = C64::new(0.1, 0.025);
        }
    }
    spec.elements.push(Element {
        id: "motor".into(),
        kind: ElementKind::InductionMotor(InductionMotor {
            lines: ["l0", "l1", "l2"].map(str::to_string),
            stator_ohm: C64::new(0.407, 0.528),
            magnetizing_ohm: C64::new(0.0, 19.1),
            rotor_ohm: C64::new(0.283, 0.792),
            slip: 1.0,
        }),
    });
    let shaft = ShaftLoadControls {
        motors: vec![ShaftLoad {
            element: "motor".into(),
            converted_w,
        }],
        power_tol_w: 1e-6,
        max_solves: 100,
        solve: Some(CONTROLS),
    };
    (spec, shaft)
}

/// The reference values come from a separate program: node currents by
/// Newton with a numerical Jacobian, the slip by bisection.
#[test]
fn each_state_has_the_slip_that_carries_the_motor_there() {
    let (declared, shaft) = beside_a_motor(LOAD_W);
    let settled = in_cx(|cx| carry_shaft_loads(&declared, &shaft, cx)).expect("the motor runs");
    let find = |shaft: Option<&ShaftLoadControls>| {
        in_cx(|cx| search_steady_states(&settled.network, &all(3, 0.1), &CONTROLS, shaft, cx))
            .expect("a search")
    };
    let got = find(Some(&shaft));
    let want = [
        ([103.333, 101.839, 138.900], 0.034_570_400),
        ([130.022, 133.581, 81.876], 0.034_544_068),
    ];
    let found: Vec<(Vec<f64>, f64, f64)> = got
        .states
        .iter()
        .map(|s| {
            let motor = &s.shaft_loads.as_ref().expect("the motor's row").motors[0];
            (
                volts(&s.steady_state.network, 3),
                motor.slip,
                motor.converted_w,
            )
        })
        .collect();
    verdict(
        "motor/both-with-their-own-slips",
        found.len() == 2
            && want.iter().all(|(v, slip)| {
                found
                    .iter()
                    .any(|f| near(&f.0, v, 2e-3) && (f.1 - slip).abs() < 1e-8)
            })
            && found.iter().all(|f| (f.2 - LOAD_W).abs() <= 1e-6),
        &format!("{found:?} against {want:?}"),
    );
    // The planted difference: at the reported state's slip the motor of the
    // other state is more than 2 W off its load.
    let off: Vec<f64> = find(None)
        .states
        .iter()
        .map(|s| {
            let ElementKind::InductionMotor(m) = &settled.network.elements.last().unwrap().kind
            else {
                panic!("the motor is the last element");
            };
            let o = m
                .operation("motor", &s.steady_state.network)
                .expect("an operating motor");
            (o.converted_w - LOAD_W).abs()
        })
        .collect();
    verdict(
        "motor/one-shared-slip-is-wrong",
        off.len() == 2 && off.iter().any(|w| *w <= 1e-3) && off.iter().any(|w| *w > 2.0),
        &format!("{off:?} W"),
    );
}

/// A state in which the motor cannot carry its load is listed as such.
#[test]
fn a_state_that_cannot_carry_the_motor_is_unsolved() {
    let (declared, mut shaft) = beside_a_motor(LOAD_W);
    let settled = in_cx(|cx| carry_shaft_loads(&declared, &shaft, cx)).expect("the motor runs");
    shaft.motors[0].converted_w = 1e5;
    let got = in_cx(|cx| {
        search_steady_states(&settled.network, &all(3, 0.1), &CONTROLS, Some(&shaft), cx)
    })
    .expect("a search");
    verdict(
        "motor/not-carried",
        got.states.is_empty()
            && got.unsolved.len() == 2
            && got.unsolved.iter().all(|u| {
                matches!(
                    u.refusal,
                    AcNetError::ShaftLoadNotCarried {
                        cause: ShaftLoadCause::BeyondLargestPower { .. }
                    }
                )
            }),
        &format!("{:?}", got.unsolved),
    );
    shaft.max_solves = 0;
    let refused = in_cx(|cx| {
        search_steady_states(&settled.network, &all(3, 0.1), &CONTROLS, Some(&shaft), cx)
    });
    verdict(
        "motor/bad-controls",
        matches!(refused, Err(AcNetError::BadShaftLoadControls { .. })),
        &format!("{refused:?}"),
    );
}
