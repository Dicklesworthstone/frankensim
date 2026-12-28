//! States the solver must not report, and the restart that finds the ones it
//! can (FE beads fe-btc5 and fe-99wp).
//!
//! Three constant-power loads run from three 114 V lines to one floating
//! point, as an open shared neutral leaves them. On these networks Anderson
//! mixing threw the floating point to 1e10 V and beyond, where the residual
//! rounds to zero, or left Newton at a point it could not leave.
//!
//! The oracle is the loads' own law at the printed voltages: `conj(S / V)`
//! summed at the floating point, which shares nothing with the solver's
//! residual. One JSONL verdict per case. Nothing here says which of several
//! solutions a real installation takes.

use fs_acnet::{
    AcNetError, Element, ElementKind, NetworkSpec, NonConvergenceCause, NonlinearControls,
    NonlinearReport, NonlinearStage, PhasorConvention, solve_nonlinear,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/nonlinear-restart\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn in_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let stream = StreamKey {
            seed: 7,
            kernel_id: 4113,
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

const POWER_TOL_VA: f64 = 1e-7;

struct Case {
    name: &'static str,
    watts: [f64; 3],
    ohms: [f64; 3],
    fixed_point: usize,
    depth: usize,
}

const fn case(
    name: &'static str,
    watts: [f64; 3],
    ohms: [f64; 3],
    fixed_point: usize,
    depth: usize,
) -> Case {
    Case {
        name,
        watts,
        ohms,
        fixed_point,
        depth,
    }
}

/// Networks on which the solver, before the check and the restart, reported
/// a state above 1e9 V (`far-*`) or stalled (`stall-*`).
const CASES: [Case; 6] = [
    case("far-1", [800.0, 1500.0, 1000.0], [0.47, 0.38, 0.68], 20, 8),
    case("far-2", [800.0, 1500.0, 1000.0], [0.74, 0.23, 0.12], 50, 8),
    case("far-3", [300.0, 500.0, 300.0], [0.2, 0.17, 0.18], 50, 8),
    case("far-4", [500.0, 500.0, 800.0], [0.17, 0.71, 0.59], 10, 8),
    case("stall-1", [800.0, 500.0, 500.0], [0.02, 0.1, 0.5], 100, 4),
    case("stall-2", [800.0, 500.0, 500.0], [0.05, 0.4, 0.6], 100, 2),
];

fn network(watts: [f64; 3], ohms: [f64; 3]) -> NetworkSpec {
    let mut elements = Vec::new();
    for (i, degrees) in [0.0_f64, -120.0, -240.0].into_iter().enumerate() {
        let (sin, cos) = degrees.to_radians().sin_cos();
        let (s, l) = (format!("s{i}"), format!("l{i}"));
        elements.push(Element {
            id: format!("v{i}"),
            kind: ElementKind::IdealSource {
                pos: s.clone(),
                neg: "gnd".into(),
                emf: C64::new(114.0 * cos, 114.0 * sin),
            },
        });
        elements.push(Element {
            id: format!("z{i}"),
            kind: ElementKind::Impedance {
                a: s,
                b: l.clone(),
                z: C64::new(ohms[i], ohms[i] / 4.0),
            },
        });
        elements.push(Element {
            id: format!("load{i}"),
            kind: ElementKind::ZipLoad {
                a: l,
                b: "star".into(),
                v_ref_v: 120.0,
                s_ref_va: C64::new(watts[i], 0.0),
                zip_p: [0.0, 0.0, 1.0],
                zip_q: [0.0, 0.0, 1.0],
                v_min_v: 60.0,
            },
        });
    }
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: ["gnd", "s0", "s1", "s2", "l0", "l1", "l2", "star"]
            .map(String::from)
            .to_vec(),
        elements,
    }
}

fn run(case: &Case, fixed_point: usize) -> Result<NonlinearReport, AcNetError> {
    let controls = NonlinearControls {
        voltage_tol_v: 1e-7,
        power_tol_va: POWER_TOL_VA,
        fixed_point_max_iterations: fixed_point,
        anderson_depth: case.depth,
        newton_max_iterations: 40,
    };
    in_cx(|cx| solve_nonlinear(&network(case.watts, case.ohms), &controls, cx))
}

fn node(r: &NonlinearReport, name: &str) -> C64 {
    r.network
        .node_voltages
        .iter()
        .find(|n| n.node == name)
        .expect("a declared node")
        .voltage
}

/// Each load's voltage, and the power by which the loads' own currents miss
/// balance at the floating point.
fn by_hand(r: &NonlinearReport, watts: [f64; 3]) -> ([f64; 3], f64) {
    let star = node(r, "star");
    let across = [0, 1, 2].map(|i| node(r, &format!("l{i}")) - star);
    let current = across.iter().zip(watts).fold(C64::ZERO, |sum, (v, p)| {
        sum + (C64::new(p, 0.0) / *v).conj()
    });
    let largest = across.iter().map(|v| v.abs()).fold(0.0, f64::max);
    (across.map(C64::abs), current.abs() * largest)
}

#[test]
fn a_reported_state_balances_the_loads_own_currents() {
    let mut restarted = 0;
    for case in &CASES {
        let linear = run(case, 0).expect("Newton settles from the linear solve");
        let got = run(case, case.fixed_point).expect("the restart settles");
        for (start, r) in [("linear", &linear), ("capped", &got)] {
            let (volts, miss_va) = by_hand(r, case.watts);
            verdict(
                &format!("{}/{start}-balances", case.name),
                miss_va <= 1e-3 && volts.iter().all(|v| (60.0..300.0).contains(v)),
                &format!("{volts:?} V, {miss_va} VA out of balance"),
            );
        }
        verdict(
            &format!("{}/only-a-second-run-is-named", case.name),
            !linear.restarted_from_linear_solve
                && linear.fixed_point_iterations == 0
                && got.fixed_point_iterations == case.fixed_point,
            &format!(
                "restarted {} after {} fixed-point iterations",
                got.restarted_from_linear_solve, got.fixed_point_iterations
            ),
        );
        if got.restarted_from_linear_solve {
            restarted += 1;
            let same = |name: &str| node(&got, name) == node(&linear, name);
            verdict(
                &format!("{}/the-restart-is-the-linear-start", case.name),
                got.newton_iterations == linear.newton_iterations
                    && ["star", "l0", "l1", "l2"].into_iter().all(same),
                &format!("{} Newton iterations", got.newton_iterations),
            );
        }
    }
    // Each of the six needed it when it was recorded. A platform whose
    // rounding differs may settle one of them at once.
    verdict(
        "restarts-happen",
        restarted >= 3,
        &format!("{restarted} of {} restarted", CASES.len()),
    );
}

/// Newton stalls on this network from the linear solve, and from the fixed
/// point's last iterate it met both tolerances at 1.27e10 V, where the loads
/// miss balance by all 1,800 VA. Neither is a state to report.
#[test]
fn a_state_only_rounding_balances_is_refused() {
    let far = case("far-5", [500.0, 800.0, 500.0], [0.6, 0.33, 0.74], 30, 2);
    let got = run(&far, far.fixed_point);
    verdict(
        "far-5/refused",
        matches!(
            got,
            Err(AcNetError::NonConvergence {
                stage: NonlinearStage::Newton,
                // Given only to an iterate that met both tolerances.
                cause: NonConvergenceCause::UnresolvedBalance,
                fixed_point_iterations: 30,
                ..
            })
        ),
        &format!("{got:?}"),
    );
}

/// Two constant-power loads in series between two 120 V lines of opposite
/// sign, as a lost neutral leaves them.
fn series(watts: [f64; 2], ohms: [f64; 2]) -> NetworkSpec {
    let mut elements = Vec::new();
    for (i, volts) in [120.0, -120.0].into_iter().enumerate() {
        let (s, l) = (format!("s{i}"), format!("l{i}"));
        elements.push(Element {
            id: format!("v{i}"),
            kind: ElementKind::IdealSource {
                pos: s.clone(),
                neg: "gnd".into(),
                emf: C64::new(volts, 0.0),
            },
        });
        elements.push(Element {
            id: format!("z{i}"),
            kind: ElementKind::Impedance {
                a: s,
                b: l.clone(),
                z: C64::new(ohms[i], ohms[i] / 4.0),
            },
        });
        let (a, b) = if i == 0 {
            (l, "mid".into())
        } else {
            ("mid".into(), l)
        };
        elements.push(Element {
            id: format!("load{i}"),
            kind: ElementKind::ZipLoad {
                a,
                b,
                v_ref_v: 120.0,
                s_ref_va: C64::new(watts[i], 0.0),
                zip_p: [0.0, 0.0, 1.0],
                zip_q: [0.0, 0.0, 1.0],
                v_min_v: 40.0,
            },
        });
    }
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: ["gnd", "s0", "s1", "l0", "l1", "mid"]
            .map(String::from)
            .to_vec(),
        elements,
    }
}

/// One current passes both loads, so their voltages are as their powers, and
/// together they are one load of `P` behind `R + jX` at 240 V:
/// `U^4 + (2PR - 240^2) U^2 + P^2 (R^2 + X^2) = 0`, the upper root.
fn series_by_hand(watts: [f64; 2], ohms: [f64; 2]) -> [f64; 2] {
    let (p, r) = (watts[0] + watts[1], ohms[0] + ohms[1]);
    let half = 0.5 * 240.0_f64.mul_add(240.0, -2.0 * p * r);
    let z_sq = r * r * (1.0 + 1.0 / 16.0);
    let together = (half + (half * half - p * p * z_sq).sqrt()).sqrt();
    watts.map(|w| together * w / p)
}

/// Newton stalls on these from the fixed point's last iterate and settles
/// from the linear solve. On the last it met both tolerances at 2.8e204 V,
/// where the loads' law overflows, and reported that point.
#[test]
fn two_loads_in_series_settle_at_their_closed_form() {
    let mut restarted = 0;
    for (name, watts, ohms, fixed_point, depth) in [
        ("series-1", [800.0, 500.0], [0.5, 0.5], 50, 8),
        ("series-2", [1200.0, 700.0], [0.8, 0.3], 50, 4),
        ("series-3", [1000.0, 600.0], [0.8, 0.3], 100, 4),
        ("series-4", [1500.0, 1000.0], [0.5, 0.5], 100, 8),
    ] {
        let controls = NonlinearControls {
            voltage_tol_v: 1e-7,
            power_tol_va: POWER_TOL_VA,
            fixed_point_max_iterations: fixed_point,
            anderson_depth: depth,
            newton_max_iterations: 40,
        };
        let got = in_cx(|cx| solve_nonlinear(&series(watts, ohms), &controls, cx))
            .expect("the restart settles");
        let mid = node(&got, "mid");
        let across = [node(&got, "l0") - mid, mid - node(&got, "l1")].map(C64::abs);
        let by_hand = series_by_hand(watts, ohms);
        verdict(
            &format!("{name}/closed-form"),
            across
                .iter()
                .zip(by_hand)
                .all(|(v, want)| (v - want).abs() < 1e-6),
            &format!("{across:?} V against {by_hand:?} V"),
        );
        restarted += usize::from(got.restarted_from_linear_solve);
    }
    // All four needed it when they were recorded.
    verdict(
        "series/restarts-happen",
        restarted >= 2,
        &format!("{restarted} of 4 restarted"),
    );
}

/// More power than the lines can carry: both runs fail, and the refusal is
/// the first run's, with its fixed-point count.
#[test]
fn when_both_runs_fail_the_first_refusal_stands() {
    let heavy = case("heavy", [9e4, 9e4, 9e4], [0.5, 0.5, 0.5], 5, 0);
    let from_linear = run(&heavy, 0);
    let got = run(&heavy, heavy.fixed_point);
    let refused = |r: &Result<NonlinearReport, AcNetError>, count: usize| {
        matches!(r, Err(AcNetError::NonConvergence {
            stage: NonlinearStage::Newton,
            cause: NonConvergenceCause::LineSearchStall
                | NonConvergenceCause::IterationCap
                | NonConvergenceCause::SingularJacobian,
            fixed_point_iterations,
            ..
        }) if *fixed_point_iterations == count)
    };
    verdict(
        "heavy/first-refusal",
        refused(&from_linear, 0) && refused(&got, 5),
        &format!("{from_linear:?} / {got:?}"),
    );
}

/// The check looks at what the loads draw, so a stiff, lightly loaded
/// network keeps its state: 1 W behind 10 micro-ohm at 480 V.
#[test]
fn a_stiff_lightly_loaded_network_is_still_solved() {
    let spec = NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: ["gnd", "s", "bus"].map(String::from).to_vec(),
        elements: vec![
            Element {
                id: "vs".into(),
                kind: ElementKind::IdealSource {
                    pos: "s".into(),
                    neg: "gnd".into(),
                    emf: C64::new(480.0, 0.0),
                },
            },
            Element {
                id: "line".into(),
                kind: ElementKind::Impedance {
                    a: "s".into(),
                    b: "bus".into(),
                    z: C64::new(1e-5, 0.0),
                },
            },
            Element {
                id: "load".into(),
                kind: ElementKind::ZipLoad {
                    a: "bus".into(),
                    b: "gnd".into(),
                    v_ref_v: 480.0,
                    s_ref_va: C64::new(1.0, 0.0),
                    zip_p: [0.0, 0.0, 1.0],
                    zip_q: [0.0, 0.0, 1.0],
                    v_min_v: 400.0,
                },
            },
        ],
    };
    let controls = NonlinearControls {
        voltage_tol_v: 1e-7,
        power_tol_va: 1e-3,
        fixed_point_max_iterations: 20,
        anderson_depth: 3,
        newton_max_iterations: 20,
    };
    let got = in_cx(|cx| solve_nonlinear(&spec, &controls, cx)).expect("an ordinary network");
    verdict(
        "stiff/solved",
        (node(&got, "bus").abs() - 480.0).abs() < 1e-6 && !got.restarted_from_linear_solve,
        &format!("{:?}", node(&got, "bus")),
    );
}
