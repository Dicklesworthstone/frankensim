//! `peak_multimode` (FE bead B-W1-ACNET-14; FE §6.3.1, App. B.16).
//!
//! O1: Counterexample E against its published factor, the single R-L factors
//! the plan keeps, parallel sources and a load against their closed forms.
//! O2: mutually coupled loops against fs-phs's matrix exponential of the
//! same equations written out by hand. Then the network forms (coupled units
//! against the circuits they stand for), the instant of closing, each
//! refusal, and the bound when the search is cut short.
//!
//! What is not here: AC decrement, arcs, saturation, capacitance, and any
//! comparison with a measured or published short-circuit waveform.

use core::f64::consts::{PI, SQRT_2, TAU};

use fs_acnet::{
    AcNetError, CoupledUnit, CurrentPeak, DrivingPoint, Element, ElementKind, FaultBranch,
    IndeterminateReason, LeakagePair, Magnetizing, MultimodeCause, MultimodeControls,
    MultimodeOutcome, MultimodePeak, NetworkSpec, PeakCurrent, PhasorConvention, TestBase, Winding,
    peak_equivalent_xr, peak_multimode, single_rl_peak_factor,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;
use fs_phs::linear_exact::exponential;

const HZ: f64 = 60.0;
const CONTROLS: MultimodeControls = MultimodeControls {
    max_states: 64,
    max_evaluations: 200_000,
    relative_gap: 1e-10,
};

/// One JSONL verdict; the detail is written escaped.
fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/multimode\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn near(case: &str, got: f64, want: f64, relative: f64) {
    verdict(
        case,
        (got - want).abs() <= relative * want.abs(),
        &format!("got {got:.15e}, want {want:.15e} within {relative:e}"),
    );
}

fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed: 11,
            kernel_id: 4119,
            tile: 0,
            iteration: 0,
        };
        f(&Cx::new(
            gate,
            arena,
            key,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

const fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

fn turn(magnitude: f64, angle: f64) -> C64 {
    c(magnitude * angle.cos(), magnitude * angle.sin())
}

fn net(elements: Vec<Element>) -> NetworkSpec {
    let mut nodes: Vec<String> = vec!["g".into()];
    for e in &elements {
        for t in e.kind.terminals() {
            if !nodes.iter().any(|n| n == t) {
                nodes.push(t.to_string());
            }
        }
    }
    NetworkSpec {
        frequency_hz: HZ,
        convention: PhasorConvention::ACNET,
        reference: "g".into(),
        nodes,
        elements,
    }
}

fn el(id: &str, kind: ElementKind) -> Element {
    Element {
        id: id.into(),
        kind,
    }
}

fn z(id: &str, a: &str, b: &str, z: C64) -> Element {
    el(
        id,
        ElementKind::Impedance {
            a: a.into(),
            b: b.into(),
            z,
        },
    )
}

fn source(id: &str, pos: &str, emf: C64, z: C64) -> Element {
    el(
        id,
        ElementKind::TheveninSource {
            pos: pos.into(),
            neg: "g".into(),
            emf,
            z,
        },
    )
}

fn bolted(id: &str, from: &str, to: &str) -> FaultBranch {
    through(id, from, to, C64::ZERO)
}

fn through(id: &str, from: &str, to: &str, z_ohm: C64) -> FaultBranch {
    FaultBranch {
        id: id.into(),
        from: from.into(),
        to: to.into(),
        z_ohm,
    }
}

fn run(
    spec: &NetworkSpec,
    fault: &[FaultBranch],
    controls: &MultimodeControls,
) -> Result<MultimodeOutcome, AcNetError> {
    with_cx(&CancelGate::new(), |cx| {
        peak_multimode(spec, fault, controls, cx)
    })
}

fn peaks(case: &str, spec: &NetworkSpec, fault: &[FaultBranch]) -> MultimodePeak {
    match run(spec, fault, &CONTROLS) {
        Ok(MultimodeOutcome::Computed(p)) => *p,
        other => {
            verdict(case, false, &format!("no peak: {other:?}"));
            unreachable!("a failing verdict panics")
        }
    }
}

fn computed(p: PeakCurrent) -> CurrentPeak {
    match p {
        PeakCurrent::Computed(p) => p,
        PeakCurrent::Indeterminate(reason) => panic!("indeterminate: {reason:?}"),
    }
}

/// The current into fault branch 0 at its `from`.
fn fault_current(p: &MultimodePeak) -> CurrentPeak {
    computed(p.branches[0].currents[0])
}

fn element(p: &MultimodePeak, id: &str, terminal: usize) -> CurrentPeak {
    let e = p.elements.iter().find(|e| e.id == id).expect("element");
    computed(e.currents[terminal])
}

/// The peak and bound of `p` against the largest `|z(x)|` on a fine grid: no
/// sample above the bound, and no peak above the samples by more than the
/// grid's spacing allows.
fn against_grid(case: &str, p: CurrentPeak, z: impl Fn(f64) -> C64) {
    let largest = (0..=400_000)
        .map(|i| z(f64::from(i) * 1e-4).abs())
        .fold(0.0_f64, f64::max)
        * SQRT_2;
    verdict(
        case,
        largest <= p.peak_bound_a * (1.0 + 1e-12)
            && p.peak_a <= largest * (1.0 + 4e-9)
            && p.peak_bound_a <= p.peak_a * (1.0 + 2e-10),
        &format!(
            "grid {largest:.12e}, peak {:.12e}, bound {:.12e}",
            p.peak_a, p.peak_bound_a
        ),
    );
}

fn counterexample_e() -> NetworkSpec {
    net(vec![
        source("s1", "f", c(1.0, 0.0), c(1.0, 0.1)),
        source("s2", "f", c(1.0, 0.0), c(0.1, 2.0)),
    ])
}

#[test]
fn counterexample_e_has_its_published_factor() {
    let spec = counterexample_e();
    let p = peaks("e/computed", &spec, &[bolted("fault", "f", "g")]);
    let i = fault_current(&p);
    // Z1 Z2 / (Z1 + Z2), as App. B.16 states it.
    let z_eq = c(0.731494662, 0.430782918);
    near("e/symmetrical", i.sym_rms_a, 1.0 / z_eq.abs(), 2e-9);
    near("e/multimode", i.factor.unwrap(), 1.381321159, 1e-9);
    let single = with_cx(&CancelGate::new(), |cx| {
        peak_equivalent_xr(&spec, &DrivingPoint::ToReference("f".into()), cx)
    })
    .unwrap();
    let single = single.complex_thevenin.unwrap().factor;
    near("e/single-branch", single, 1.014579196, 1e-9);
    verdict(
        "e/single-branch-is-26.6-percent-low",
        ((1.0 - single / i.factor.unwrap()) * 100.0 - 26.55).abs() < 0.05,
        &format!("{single} against {:?}", i.factor),
    );
    // Branch 2's own offset is the slower: R/X = 0.05 per radian.
    near(
        "e/slowest-offset",
        p.slowest_decay_per_s.unwrap(),
        0.05 * TAU * HZ,
        1e-10,
    );
    verdict("e/states", p.states == 2, &format!("{}", p.states));
    // The same current at both ends of the fault, half a turn apart.
    let [from, to] = [0, 1].map(|t| computed(p.terminals[t].current_into_fault));
    verdict(
        "e/terminals",
        (from.peak_a / i.peak_a - 1.0).abs() < 1e-12
            && (to.peak_a / from.peak_a - 1.0).abs() < 1e-12
            && ((to.closing_angle_rad - from.closing_angle_rad).abs() - PI).abs() < 1e-4,
        &format!("{from:?} {to:?}"),
    );
}

#[test]
fn one_branch_keeps_the_single_branch_factor() {
    let factor_at = |ratio: f64| {
        let spec = net(vec![source("s", "f", c(277.0, 0.0), c(0.01, 0.01 * ratio))]);
        let p = peaks("single/computed", &spec, &[bolted("fault", "f", "g")]);
        fault_current(&p).factor.unwrap()
    };
    for (ratio, factor) in [(2.0, 1.241760572), (4.0, 1.477393064), (20.0, 1.856621909)] {
        near(&format!("single/{ratio}"), factor_at(ratio), factor, 1e-9);
    }
    // Against the bisection of `peak.rs`, out to nearly no offset and to one
    // that outlasts the first second.
    for ratio in [1e-3, 2.0, 4.0, 20.0, 1e4] {
        near(
            &format!("single/{ratio:e}/bisection"),
            factor_at(ratio),
            single_rl_peak_factor(ratio).unwrap(),
            1.5e-10,
        );
    }
}

/// Branches that meet only at a bolted node are independent once it is at
/// 0 V: each has its own steady value and its own decaying difference from
/// its prefault current.
#[test]
fn unequal_branches_with_load_meet_their_closed_forms() {
    let emf = [turn(277.0, 0.0), turn(280.0, -0.2), turn(270.0, 0.1)];
    let zs = [c(0.02, 0.2), c(0.3, 0.05), c(0.01, 0.4)];
    let load = c(3.0, 1.0);
    let spec = net(vec![
        source("s0", "f", emf[0], zs[0]),
        source("s1", "f", emf[1], zs[1]),
        source("s2", "f", emf[2], zs[2]),
        z("load", "f", "g", load),
    ]);
    let admittance = zs.iter().fold(load.recip(), |y, z| y + z.recip());
    let v = (0..3).fold(C64::ZERO, |i, k| i + emf[k] * zs[k].recip()) * admittance.recip();
    let decaying = |i0: C64, z: C64, x: f64| i0.scale((-x * z.re / z.im).exp());
    let delivered = |k: usize, x: f64| {
        let steady = emf[k] * zs[k].recip();
        let before = (emf[k] - v) * zs[k].recip();
        steady * turn(1.0, x) + decaying(before - steady, zs[k], x)
    };
    let drawn = |x: f64| decaying(v * load.recip(), load, x);
    let p = peaks("load/computed", &spec, &[bolted("fault", "f", "g")]);
    for (k, id) in ["s0", "s1", "s2"].into_iter().enumerate() {
        against_grid(&format!("load/{id}"), element(&p, id, 1), |x| {
            delivered(k, x)
        });
    }
    against_grid("load/load", element(&p, "load", 0), drawn);
    against_grid("load/fault", fault_current(&p), |x| {
        (0..3).fold(-drawn(x), |i, k| i + delivered(k, x))
    });
    // The load has no source once its node is bolted: its peak is the current
    // it carried at the instant of closing.
    let at = element(&p, "load", 0);
    verdict(
        "load/peak-at-closing",
        at.time_s == 0.0
            && (at.peak_a / (SQRT_2 * at.prefault_rms_a) - 1.0).abs() < 1e-14
            && (at.prefault_rms_a / (v * load.recip()).abs() - 1.0).abs() < 1e-11
            && at.sym_rms_a < 1e-9 * at.prefault_rms_a,
        &format!("{at:?}"),
    );
}

/// Two coupled conductors from sources a quarter turn apart into a fault with
/// its own impedance: the loop equations by hand, stepped exactly by the
/// matrix exponential with the sources as two more states.
#[test]
#[allow(clippy::too_many_lines)]
fn coupled_loops_match_exact_propagation_at_every_closing_angle() {
    let (e1, e2) = (120.0, 90.0);
    // The series matrix, plus the fault's own R and X, which both loops share.
    let r = [[0.05 + 0.02, 0.01 + 0.02], [0.01 + 0.02, 0.06 + 0.02]];
    let xl = [[0.2 + 0.01, 0.08 + 0.01], [0.08 + 0.01, 0.25 + 0.01]];
    let ideal = |id: &str, pos: &str, emf| {
        el(
            id,
            ElementKind::IdealSource {
                pos: pos.into(),
                neg: "g".into(),
                emf,
            },
        )
    };
    let spec = net(vec![
        ideal("v1", "a1", c(e1, 0.0)),
        ideal("v2", "a2", c(0.0, e2)),
        el(
            "line",
            ElementKind::Series {
                from: vec!["a1".into(), "a2".into()],
                to: vec!["b1".into(), "b2".into()],
                z: vec![c(0.05, 0.2), c(0.01, 0.08), c(0.01, 0.08), c(0.06, 0.25)],
                shunt_half: None,
            },
        ),
    ]);
    let fault = [
        bolted("tie", "b1", "b2"),
        through("fault", "b1", "g", c(0.02, 0.01)),
    ];
    let p = peaks("coupled/computed", &spec, &fault);
    let i = computed(p.branches[1].currents[0]);

    // y' = X^-1 (e(x) - R y), e1 = sqrt2 E1 cos(x+a), e2 = -sqrt2 E2 sin(x+a);
    // states [y1, y2, cos(x+a), sin(x+a)].
    let det = xl[0][0] * xl[1][1] - xl[0][1] * xl[1][0];
    let inv = [
        [xl[1][1] / det, -xl[0][1] / det],
        [-xl[1][0] / det, xl[0][0] / det],
    ];
    let mut a = [0.0; 16];
    for row in 0..2 {
        for col in 0..2 {
            a[row * 4 + col] = -(inv[row][0] * r[0][col] + inv[row][1] * r[1][col]);
        }
        a[row * 4 + 2] = inv[row][0] * SQRT_2 * e1;
        a[row * 4 + 3] = -inv[row][1] * SQRT_2 * e2;
    }
    a[2 * 4 + 3] = -1.0;
    a[3 * 4 + 2] = 1.0;
    let over = |x: f64| exponential(&a.map(|v| v * x), 4).unwrap();
    let apply = |m: &[f64], s: [f64; 4]| -> [f64; 4] {
        core::array::from_fn(|i| (0..4).map(|j| m[i * 4 + j] * s[j]).sum())
    };
    let closed_at = |alpha: f64| [0.0, 0.0, alpha.cos(), alpha.sin()];

    // At the reported angle and time, the exact current is the peak.
    let x = i.time_s * TAU * HZ;
    let there = apply(&over(x), closed_at(i.closing_angle_rad));
    near("coupled/at-the-peak", there[0] + there[1], i.peak_a, 1e-9);
    // And no angle or time exceeds it.
    let step = over(TAU / 2000.0);
    let mut largest = 0.0_f64;
    for k in 0..48 {
        let mut s = closed_at(f64::from(k) * TAU / 48.0);
        for _ in 0..20_000 {
            s = apply(&step, s);
            largest = largest.max((s[0] + s[1]).abs());
        }
    }
    verdict(
        "coupled/no-angle-above",
        largest <= i.peak_bound_a * (1.0 + 1e-9) && largest >= i.peak_a * (1.0 - 5e-3),
        &format!(
            "largest of 48 angles {largest:.9}, peak {:.9}, bound {:.9}",
            i.peak_a, i.peak_bound_a
        ),
    );
}

fn unit(high: [&str; 2], low: [&str; 2], magnetizing: Option<Magnetizing>) -> ElementKind {
    let winding = |id: &str, ends: [&str; 2], v_rated_v| Winding {
        id: id.into(),
        pos: ends[0].into(),
        neg: ends[1].into(),
        v_rated_v,
        tap: 1.0,
    };
    ElementKind::CoupledUnit(CoupledUnit {
        s_rated_va: 50_000.0,
        windings: vec![winding("H", high, 480.0), winding("X", low, 120.0)],
        leakage: vec![LeakagePair {
            windings: ["H".into(), "X".into()],
            r_pct: 1.0,
            x_pct: 3.0,
            base: TestBase {
                s_va: 50_000.0,
                taps: [1.0, 1.0],
                reference_temperature_c: 75.0,
            },
        }],
        magnetizing,
    })
}

/// The unit's high-side base impedance, in ohms.
const BASE: f64 = 480.0 * 480.0 / 50_000.0;

/// A transformer is the series and shunt branches it stands for, seen from
/// its high side: the low side's quantities scale by the turns ratio.
#[test]
fn a_transformer_is_its_equivalent_circuit() {
    let (feed, load) = (c(0.01, 0.03), c(2.0, 1.0));
    let magnetizing = Magnetizing {
        winding: "H".into(),
        g_pct: 0.5,
        b_pct: 2.0,
    };
    let real = net(vec![
        source("s", "h", c(480.0, 0.0), feed),
        el("t", unit(["h", "g"], ["x", "g"], Some(magnetizing))),
        z("load", "x", "g", load),
    ]);
    let referred = net(vec![
        source("s", "h", c(480.0, 0.0), feed),
        z("core_loss", "h", "g", c(BASE / 0.005, 0.0)),
        z("core", "h", "g", c(0.0, BASE / 0.02)),
        z("t", "h", "x", c(0.01, 0.03).scale(BASE)),
        z("load", "x", "g", load.scale(16.0)),
    ]);
    let fault = [bolted("fault", "x", "g")];
    let p = peaks("transformer/unit", &real, &fault);
    let q = peaks("transformer/circuit", &referred, &fault);
    let (low, high) = (fault_current(&p), fault_current(&q));
    near("transformer/fault", low.peak_a, 4.0 * high.peak_a, 3e-10);
    near("transformer/fault-time", low.time_s, high.time_s, 1e-3);
    near(
        "transformer/source",
        element(&p, "s", 1).peak_a,
        element(&q, "s", 1).peak_a,
        3e-10,
    );
    verdict(
        "transformer/states",
        p.states == q.states,
        &format!("{} and {}", p.states, q.states),
    );
    // Without the core and the load there is one loop, whose factor is known.
    let alone = net(vec![
        source("s", "h", c(480.0, 0.0), feed),
        el("t", unit(["h", "g"], ["x", "g"], None)),
    ]);
    near(
        "transformer/one-loop-factor",
        fault_current(&peaks("transformer/alone", &alone, &fault))
            .factor
            .unwrap(),
        single_rl_peak_factor(3.0).unwrap(),
        1.5e-10,
    );
}

/// Both low-side ends float: only the windings link them to the source.
#[test]
fn an_ungrounded_winding_faults_line_to_line() {
    let spec = net(vec![
        source("s", "h", c(480.0, 0.0), c(0.02, 0.05)),
        el("t", unit(["h", "g"], ["x1", "x2"], None)),
        z("load", "x1", "x2", c(2.0, 0.5)),
    ]);
    let total = c(0.02 + 0.01 * BASE, 0.05 + 0.03 * BASE);
    let prefault = c(480.0, 0.0) * (total + c(32.0, 8.0)).recip();
    let steady = c(480.0, 0.0) * total.recip();
    let p = peaks("floating/computed", &spec, &[bolted("fault", "x1", "x2")]);
    against_grid("floating/primary", element(&p, "t", 0), |x| {
        steady * turn(1.0, x) + (prefault - steady).scale((-x * total.re / total.im).exp())
    });
}

#[test]
fn a_lossless_loop_keeps_its_offset_and_a_resistive_one_has_none() {
    let fault = [bolted("fault", "f", "g")];
    let bare = net(vec![source("s", "f", c(100.0, 0.0), c(0.0, 0.5))]);
    let i = fault_current(&peaks("lossless/bare", &bare, &fault));
    near("lossless/doubles", i.factor.unwrap(), 2.0, 1e-9);
    let heated = net(vec![
        source("s", "f", c(100.0, 0.0), c(0.0, 0.5)),
        z("heater", "f", "g", c(5.0, 0.0)),
    ]);
    let p = peaks("lossless/heater", &heated, &fault);
    verdict(
        "lossless/no-decay",
        p.slowest_decay_per_s == Some(0.0),
        &format!("{:?}", p.slowest_decay_per_s),
    );
    let resistive = net(vec![source("s", "f", c(100.0, 0.0), c(0.5, 0.0))]);
    let q = peaks("resistive/computed", &resistive, &fault);
    near(
        "resistive/no-offset",
        fault_current(&q).factor.unwrap(),
        1.0,
        2e-10,
    );
    verdict(
        "resistive/no-inductive-loop",
        q.slowest_decay_per_s.is_none() && q.states == 1,
        &format!("{:?}", q.slowest_decay_per_s),
    );
}

/// Each phase of a balanced three-phase fault has the same peak at its own
/// closing angle, a third of a turn from the next.
#[test]
fn balanced_phases_peak_at_their_own_closing_angles() {
    let phases = ["a", "b", "c"];
    let spec = net((0..3)
        .map(|k| {
            source(
                &format!("s{}", phases[k]),
                phases[k],
                turn(277.0, -TAU * k as f64 / 3.0),
                c(0.01, 0.08),
            )
        })
        .collect());
    let p = peaks(
        "balanced/computed",
        &spec,
        &[bolted("ab", "a", "b"), bolted("bc", "b", "c")],
    );
    let peak: Vec<CurrentPeak> = phases
        .iter()
        .map(|n| {
            let t = p.terminals.iter().find(|t| t.node == *n).unwrap();
            computed(t.current_into_fault)
        })
        .collect();
    for k in 0..3 {
        let next = peak[(k + 1) % 3];
        near("balanced/same-peak", peak[k].peak_a, next.peak_a, 2e-10);
        near(
            "balanced/own-angle",
            (next.closing_angle_rad - peak[k].closing_angle_rad).rem_euclid(TAU),
            TAU / 3.0,
            1e-3,
        );
    }
}

#[test]
fn a_bolted_ring_has_terminal_peaks_but_no_branch_peaks() {
    let spec = net(vec![
        source("sa", "a", turn(120.0, 0.0), c(0.01, 0.05)),
        source("sb", "b", turn(120.0, 2.0), c(0.02, 0.05)),
        source("sc", "c", turn(120.0, 4.0), c(0.03, 0.05)),
    ]);
    let pair = [bolted("ab", "a", "b"), bolted("bc", "b", "c")];
    let ring = [pair[0].clone(), pair[1].clone(), bolted("ca", "c", "a")];
    let p = peaks("ring/pair", &spec, &pair);
    let q = peaks("ring/ring", &spec, &ring);
    let undetermined = PeakCurrent::Indeterminate(IndeterminateReason::BoltedLoop);
    verdict(
        "ring/branches",
        q.branches
            .iter()
            .all(|b| b.currents.iter().all(|i| *i == undetermined)),
        &format!("{:?}", q.branches),
    );
    for t in &p.terminals {
        let same = q.terminals.iter().find(|o| o.node == t.node).unwrap();
        near(
            &format!("ring/{}", t.node),
            computed(same.current_into_fault).peak_a,
            computed(t.current_into_fault).peak_a,
            3e-10,
        );
    }
}

fn shunted(id: &str, kind: ElementKind) -> NetworkSpec {
    net(vec![
        source("s", "f", c(120.0, 0.0), c(0.1, 0.2)),
        el(id, kind),
    ])
}

fn to_ground(z: C64) -> ElementKind {
    ElementKind::Impedance {
        a: "f".into(),
        b: "g".into(),
        z,
    }
}

/// Two sources through a two-conductor line of matrix `z` to loads at `f`
/// and `f2`.
fn two_wire(z_line: [C64; 4], shunt_half: Option<Vec<C64>>) -> NetworkSpec {
    net(vec![
        source("s1", "a1", c(120.0, 0.0), c(0.1, 0.2)),
        source("s2", "a2", c(120.0, 0.0), c(0.1, 0.2)),
        el(
            "line",
            ElementKind::Series {
                from: vec!["a1".into(), "a2".into()],
                to: vec!["f".into(), "f2".into()],
                z: z_line.to_vec(),
                shunt_half,
            },
        ),
        z("load1", "f", "g", c(10.0, 3.0)),
        z("load2", "f2", "g", c(10.0, 3.0)),
    ])
}

/// `[self, mutual, mutual, self]` with the stated mutual reactances.
const fn mutual(ab: f64, ba: f64) -> [C64; 4] {
    [c(0.1, 0.3), c(0.0, ab), c(0.0, ba), c(0.1, 0.3)]
}

/// Bolted to ground at `f`, and at `f2` where the network has it.
fn grounded(spec: &NetworkSpec) -> Vec<FaultBranch> {
    [("fault", "f"), ("fault2", "f2")]
        .into_iter()
        .filter(|(_, n)| spec.nodes.iter().any(|o| o == n))
        .map(|(id, n)| bolted(id, n, "g"))
        .collect()
}

#[test]
#[allow(clippy::too_many_lines)]
fn each_model_outside_the_domain_is_named() {
    let cases: Vec<(&str, NetworkSpec, MultimodeCause)> = vec![
        (
            "capacitor",
            shunted("capacitor", to_ground(c(0.0, -20.0))),
            MultimodeCause::CapacitiveReactance,
        ),
        (
            "negative",
            shunted("negative", to_ground(c(-5.0, 1.0))),
            MultimodeCause::NegativeResistance,
        ),
        (
            "pv",
            shunted(
                "pv",
                ElementKind::CurrentSource {
                    from: "g".into(),
                    to: "f".into(),
                    current: c(5.0, 0.0),
                },
            ),
            MultimodeCause::CurrentSource,
        ),
        (
            "inverter",
            shunted(
                "inverter",
                ElementKind::CurrentLimitedSource {
                    pos: "f".into(),
                    neg: "g".into(),
                    s_va: c(500.0, 0.0),
                    i_limit_a: 10.0,
                },
            ),
            MultimodeCause::CurrentLimitedSource,
        ),
        (
            "zip",
            shunted(
                "zip",
                ElementKind::ZipLoad {
                    a: "f".into(),
                    b: "g".into(),
                    v_ref_v: 120.0,
                    s_ref_va: c(500.0, 100.0),
                    zip_p: [0.0, 0.0, 1.0],
                    zip_q: [0.0, 0.0, 1.0],
                    v_min_v: 60.0,
                },
            ),
            MultimodeCause::NonlinearLoad,
        ),
        (
            "line",
            two_wire(
                mutual(0.1, 0.1),
                Some(vec![c(0.0, 1e-6), C64::ZERO, C64::ZERO, c(0.0, 1e-6)]),
            ),
            MultimodeCause::ShuntAdmittance,
        ),
        (
            "line",
            two_wire(mutual(0.1, 0.2), None),
            MultimodeCause::NotReciprocal,
        ),
        // Mutual above self: the difference of the two currents has a
        // negative inductance.
        (
            "line",
            two_wire(mutual(0.9, 0.9), None),
            MultimodeCause::NotPassive,
        ),
    ];
    for (element, spec, cause) in cases {
        let out = run(&spec, &grounded(&spec), &CONTROLS);
        verdict(
            &format!("outside/{cause:?}"),
            matches!(&out, Ok(MultimodeOutcome::OutOfRange(o))
                if o.element.as_deref() == Some(element) && o.cause == cause),
            &format!("{out:?}"),
        );
    }
    // The same line without the planted term is computed, and an all-zero
    // shunt matrix is no shunt.
    for shunt in [None, Some(vec![C64::ZERO; 4])] {
        let spec = two_wire(mutual(0.1, 0.1), shunt);
        let i = fault_current(&peaks("outside/sound", &spec, &grounded(&spec)));
        verdict(
            "outside/sound-line",
            i.factor.is_some_and(|k| (1.0..2.0).contains(&k)),
            &format!("{i:?}"),
        );
    }
    let out = run(
        &shunted("load", to_ground(c(5.0, 1.0))),
        &[through("series-cap", "f", "g", c(0.0, -1.0))],
        &CONTROLS,
    );
    verdict(
        "outside/fault-branch",
        matches!(&out, Ok(MultimodeOutcome::OutOfRange(o))
            if o.element.as_deref() == Some("series-cap")
                && o.cause == MultimodeCause::CapacitiveReactance),
        &format!("{out:?}"),
    );
}

#[test]
fn the_limits_are_checked_and_reported() {
    let (spec, fault) = (counterexample_e(), [bolted("fault", "f", "g")]);
    let with = |max_states, max_evaluations, relative_gap| MultimodeControls {
        max_states,
        max_evaluations,
        relative_gap,
    };
    let out = run(&spec, &fault, &with(1, 1000, 1e-6));
    let refused = MultimodeCause::StateCount {
        states: 2,
        limit: 1,
    };
    verdict(
        "limits/states",
        matches!(&out, Ok(MultimodeOutcome::OutOfRange(o))
            if o.element.is_none() && o.cause == refused),
        &format!("{out:?}"),
    );
    for bad in [
        with(0, 1000, 1e-6),
        with(2, 0, 1e-6),
        with(2, 1000, 0.0),
        with(2, 1000, f64::NAN),
        with(2, 1000, 0.5),
    ] {
        let out = run(&spec, &fault, &bad);
        verdict(
            "limits/controls",
            matches!(out, Err(AcNetError::BadMultimodeControls { .. })),
            &format!("{bad:?}: {out:?}"),
        );
    }
    // A search cut short still bounds the peak, with the gap it reached.
    for budget in [1, 20, 70, 120] {
        let Ok(MultimodeOutcome::Computed(p)) = run(&spec, &fault, &with(2, budget, 1e-10)) else {
            panic!("computed");
        };
        let i = fault_current(&p);
        let peak = 1.381321159 * SQRT_2 * i.sym_rms_a;
        verdict(
            "limits/budget",
            i.evaluations <= budget
                && i.peak_a <= peak * (1.0 + 1e-9)
                && i.peak_bound_a >= peak * (1.0 - 1e-9)
                && i.peak_bound_a > i.peak_a * (1.0 + 1e-9),
            &format!(
                "budget {budget}: {} <= {peak} <= {}",
                i.peak_a, i.peak_bound_a
            ),
        );
    }
    let gate = CancelGate::new();
    gate.request();
    let out = with_cx(&gate, |cx| peak_multimode(&spec, &fault, &CONTROLS, cx));
    verdict(
        "limits/cancelled",
        matches!(out, Err(AcNetError::Cancelled)),
        &format!("{out:?}"),
    );
}

/// The result does not depend on the order the network is written in.
#[test]
fn element_order_does_not_change_a_bit() {
    let mut elements = vec![
        source("s1", "a", c(277.0, 0.0), c(0.02, 0.2)),
        source("s2", "b", turn(280.0, -0.1), c(0.05, 0.1)),
        z("feeder", "a", "b", c(0.01, 0.03)),
        z("branch", "b", "c", c(0.04, 0.01)),
        z("load", "c", "g", c(3.0, 1.0)),
    ];
    let fault = [through("fault", "c", "g", c(0.01, 0.0))];
    let p = peaks("order/first", &net(elements.clone()), &fault);
    elements.reverse();
    let q = peaks("order/reversed", &net(elements), &fault);
    verdict("order/same", p == q, "both orders give the same result");
}
