//! fs-acnet stalled motors with hysteresis (FE B-W1-ACNET-04C). O1: one
//! motor against the closed voltage divider, running and at locked rotor.
//! O0: the reported states against every set of the motors solved here one
//! by one, on a six-motor feeder where the bracket applies, on two like
//! motors sharing a neutral where only the one-motor check shows that it
//! does not, and beside a switched capacitor. The cascade finding with its
//! stiffer negative, a cap, a state with no equilibrium, every refusal and
//! cancellation. One JSONL verdict per case.
//!
//! No-claim boundary: self-consistent states of small declared networks. Not
//! evidence of a real motor's stall voltage, nor of which state occurs.

use fs_acnet::{
    AcNetError, BracketRefusal, BranchId, ContinuationControls, Element, ElementCurrents,
    ElementKind, NetworkReport, NetworkSpec, NonlinearControls, PhasorConvention, StallControls,
    StallModel, StallPath, StallReport, solve_nonlinear, solve_stall_states,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/stall\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 0,
                kernel_id: 0x04c0,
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

fn el(id: &str, kind: ElementKind) -> Element {
    Element {
        id: id.to_string(),
        kind,
    }
}

fn imp(id: &str, a: &str, b: &str, z: C64) -> Element {
    let (a, b) = (a.to_string(), b.to_string());
    el(id, ElementKind::Impedance { a, b, z })
}

fn src(id: &str, pos: &str, emf: C64) -> Element {
    let (pos, neg) = (pos.to_string(), "gnd".to_string());
    el(id, ElementKind::IdealSource { pos, neg, emf })
}

/// A running motor: 10 % constant impedance, 90 % constant power.
fn motor(id: &str, a: &str, b: &str, v_ref_v: f64, s_ref_va: C64) -> Element {
    el(
        id,
        ElementKind::ZipLoad {
            a: a.to_string(),
            b: b.to_string(),
            v_ref_v,
            s_ref_va,
            zip_p: [0.1, 0.0, 0.9],
            zip_q: [0.1, 0.0, 0.9],
            v_min_v: v_ref_v * 0.4,
        },
    )
}

fn model(
    id: &str,
    stall_below_v: f64,
    reaccelerate_at_v: f64,
    locked_rotor_ohm: C64,
) -> StallModel {
    StallModel {
        element: id.to_string(),
        stall_below_v,
        reaccelerate_at_v,
        locked_rotor_ohm,
    }
}

fn net(elements: Vec<Element>) -> NetworkSpec {
    let mut nodes = vec!["gnd".to_string()];
    for node in elements.iter().flat_map(|e| e.kind.terminals()) {
        if !nodes.iter().any(|n| n == node) {
            nodes.push(node.to_string());
        }
    }
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes,
        elements,
    }
}

const SOLVE: NonlinearControls = NonlinearControls {
    voltage_tol_v: 1e-7,
    power_tol_va: 1e-4,
    fixed_point_max_iterations: 400,
    anderson_depth: 3,
    newton_max_iterations: 40,
};

fn stall_controls(enumeration_cap: usize) -> StallControls {
    StallControls {
        solve: SOLVE,
        enumeration_cap,
        trace: None,
    }
}

fn study(spec: &NetworkSpec, models: &[StallModel], cap: usize) -> Result<StallReport, AcNetError> {
    let gate = CancelGate::new();
    with_cx(&gate, |cx| {
        solve_stall_states(spec, models, &stall_controls(cap), cx)
    })
}

fn volts(report: &NetworkReport, node: &str) -> C64 {
    let at = report.node_voltages.iter().find(|n| n.node == node);
    at.expect("a node of the network").voltage
}

fn amps(report: &NetworkReport, id: &str) -> f64 {
    let e = report.elements.iter().find(|e| e.id == id);
    match &e.expect("an element of the network").currents {
        ElementCurrents::Computed(i) => i[0].abs(),
        other @ ElementCurrents::Indeterminate(_) => panic!("{id}: {other:?}"),
    }
}

/// The stalled ids of each reported state.
fn sets(report: &StallReport) -> Vec<Vec<String>> {
    let stalled = |s: &fs_acnet::StallState| {
        let hit = s.motors.iter().filter(|m| m.stalled);
        hit.map(|m| m.element.clone()).collect()
    };
    report.states.iter().map(stalled).collect()
}

/// A set of the motors, whether it holds itself up, and each motor's
/// terminal voltage.
struct Candidate {
    stalled: Vec<String>,
    holds: bool,
    motor_v: Vec<f64>,
}

/// Every set of the motors, solved one by one on a network written here.
fn enumerate(spec: &NetworkSpec, models: &[StallModel]) -> Vec<Candidate> {
    let gate = CancelGate::new();
    let one = |mask: u32| {
        let mut with = spec.clone();
        for (k, m) in models.iter().enumerate() {
            if mask & (1 << k) != 0 {
                let e = with.elements.iter_mut().find(|e| e.id == m.element);
                let e = e.expect("the motor");
                let ends: Vec<String> = e
                    .kind
                    .terminals()
                    .iter()
                    .map(|t| (*t).to_string())
                    .collect();
                *e = imp(&m.element, &ends[0], &ends[1], m.locked_rotor_ohm);
            }
        }
        let report = with_cx(&gate, |cx| solve_nonlinear(&with, &SOLVE, cx)).expect("a solution");
        let motor_v: Vec<f64> = models
            .iter()
            .map(|m| {
                let e = with.elements.iter().find(|e| e.id == m.element);
                let ends = e.expect("the motor").kind.terminals();
                (volts(&report.network, ends[0]) - volts(&report.network, ends[1])).abs()
            })
            .collect();
        let holds = models.iter().zip(&motor_v).enumerate().all(|(k, (m, &v))| {
            if mask & (1 << k) != 0 {
                v < m.reaccelerate_at_v
            } else {
                v >= m.stall_below_v
            }
        });
        let on = models
            .iter()
            .enumerate()
            .filter(|(k, _)| mask & (1 << k) != 0);
        Candidate {
            stalled: on.map(|(_, m)| m.element.clone()).collect(),
            holds,
            motor_v,
        }
    };
    (0..1 << models.len()).map(one).collect()
}

/// The self-consistent sets of `all`, in the report's order.
fn holding(all: &[Candidate]) -> Vec<Vec<String>> {
    let held = all.iter().filter(|s| s.holds);
    let mut sets: Vec<Vec<String>> = held.map(|s| s.stalled.clone()).collect();
    sets.sort_by_key(|s| (s.len(), s.clone()));
    sets
}

/// One motor behind one impedance: both states are voltage dividers.
#[test]
fn a_locked_rotor_state_is_the_closed_divider() {
    let (e, line, locked) = (240.0, c(1.0, 0.3), c(2.0, 2.5));
    // 2400 + j1200 VA at 240 V, all constant impedance: 19.2 + j9.6 ohm.
    let mut running = motor("m", "bus", "gnd", 240.0, c(2400.0, 1200.0));
    if let ElementKind::ZipLoad { zip_p, zip_q, .. } = &mut running.kind {
        (*zip_p, *zip_q) = ([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    }
    let spec = net(vec![
        src("s", "src", c(e, 0.0)),
        imp("line", "src", "bus", line),
        running,
    ]);
    let v_run = e * c(19.2, 9.6).abs() / (c(19.2, 9.6) + line).abs();
    let i_locked = e / (locked + line).abs();
    let v_locked = i_locked * locked.abs();
    let r = study(&spec, &[model("m", 180.0, 200.0, locked)], 4).expect("two states");
    let ok = r.path == StallPath::Bracket
        && r.enumeration_closed
        && sets(&r) == [vec![], vec!["m".to_string()]]
        && (r.states[0].motors[0].voltage_v - v_run).abs() < 1e-6
        && !r.states[0].motors[0].in_band
        && (r.states[1].motors[0].voltage_v - v_locked).abs() < 1e-9
        && r.states[1].motors[0].in_band
        && (amps(&r.states[1].steady_state.network, "m") - i_locked).abs() < 1e-9
        && (r.least_stalled, r.most_stalled) == (Some(0), Some(1));
    verdict(
        "locked_rotor_divider",
        ok,
        &format!("running {v_run} V, stalled {v_locked} V and {i_locked} A"),
    );
    // Planted: the thresholds decide, not the iteration. A motor that
    // reaccelerates below its stalled voltage only runs; one that stalls
    // above its running voltage is only stalled.
    let only = |stall, again| {
        let r = study(&spec, &[model("m", stall, again, locked)], 4).expect("one state");
        sets(&r)
    };
    let ok = only(180.0, 185.0) == [Vec::<String>::new()]
        && only(230.0, 235.0) == [vec!["m".to_string()]];
    verdict("thresholds_decide", ok, "185 V releases, 230 V stalls");
}

/// Six motors on a feeder, each in its band at the all-stalled state.
fn feeder() -> (NetworkSpec, Vec<StallModel>) {
    let mut elements = vec![
        src("s", "b0", c(240.0, 0.0)),
        imp("heater", "b6", "gnd", c(57.6, 0.0)),
    ];
    let mut models = Vec::new();
    for (k, again) in [228.0, 215.0, 205.0, 198.0, 193.0, 190.0]
        .iter()
        .enumerate()
    {
        let (from, to, id) = (
            format!("b{k}"),
            format!("b{}", k + 1),
            format!("m{}", k + 1),
        );
        elements.push(imp(&format!("span{k}"), &from, &to, c(0.1, 0.05)));
        elements.push(motor(&id, &to, "gnd", 240.0, c(1500.0, 700.0)));
        models.push(model(&id, again - 16.0, *again, c(4.0, 5.0)));
    }
    (net(elements), models)
}

#[test]
fn six_in_band_motors_match_full_enumeration() {
    let (spec, models) = feeder();
    let all = enumerate(&spec, &models);
    let held = holding(&all);
    let r = study(&spec, &models, 6).expect("states");
    let (least, most) = (&all[0], &all[63]);
    let between = |s: &Candidate| {
        (s.motor_v.iter().zip(&least.motor_v)).all(|(v, hi)| *v <= hi + 1e-6)
            && (s.motor_v.iter().zip(&most.motor_v)).all(|(v, lo)| *v >= lo - 1e-6)
    };
    let in_band = r.states[r.most_stalled.expect("a most-stalled state")]
        .motors
        .iter()
        .all(|m| m.in_band);
    let ok = r.path == StallPath::Bracket
        && r.enumeration_closed
        && in_band
        && held.len() > 2
        && held.len() < 64
        && sets(&r) == held
        && held.first() == Some(&least.stalled)
        && held.last() == Some(&most.stalled)
        && all.iter().filter(|s| s.holds).all(between);
    verdict(
        "six_motor_bracket",
        ok,
        &format!("{} of 64 sets hold themselves up", held.len()),
    );
    // A constant impedance draws most in another state than the most-stalled.
    let heater: Vec<f64> = r
        .states
        .iter()
        .map(|s| amps(&s.steady_state.network, "heater"))
        .collect();
    let top = (0..heater.len()).max_by(|&a, &b| heater[a].total_cmp(&heater[b]));
    verdict(
        "heater_current_state",
        top == r.least_stalled && top != r.most_stalled,
        &format!("highest in state {top:?}"),
    );
    // The order of the request changes nothing.
    let mut turned = (spec.clone(), models.clone());
    turned.0.elements.reverse();
    turned.1.reverse();
    let again = study(&turned.0, &turned.1, 6).expect("states");
    verdict(
        "order_independent",
        sets(&again) == held,
        "reversed request",
    );
    // Six motors differ between the ends: a cap of five leaves the ends only.
    let capped = study(&spec, &models, 5).expect("states");
    let ok = !capped.enumeration_closed
        && capped.path == StallPath::Bracket
        && sets(&capped).first() == held.first()
        && sets(&capped).last() == held.last()
        && sets(&capped).iter().all(|s| held.contains(s));
    verdict("cap_reported", ok, "enumeration_closed false at a cap of 5");
}

/// Two like motors on opposite legs of a shared neutral. Along both
/// iterations they move together and no voltage rises with a stall, yet
/// either one stalled alone holds itself up and raises the other's voltage.
#[test]
fn a_shared_neutral_is_enumerated() {
    let legs = |zn: C64| {
        net(vec![
            src("s1", "l1", c(120.0, 0.0)),
            src("s2", "l2", c(-120.0, 0.0)),
            imp("w1", "l1", "p1", c(0.15, 0.05)),
            imp("w2", "l2", "p2", c(0.15, 0.05)),
            imp("wn", "gnd", "n", zn),
            motor("a", "p1", "n", 120.0, c(1000.0, 500.0)),
            motor("b", "p2", "n", 120.0, c(1000.0, 500.0)),
        ])
    };
    let models: Vec<StallModel> = ["a", "b"]
        .iter()
        .map(|id| model(id, 90.0, 100.0, c(0.8, 1.0)))
        .collect();
    let spec = legs(c(0.3, 0.05));
    let all = enumerate(&spec, &models);
    let held = holding(&all);
    let r = study(&spec, &models, 4).expect("states");
    let names = |s: &str| s.split_whitespace().map(str::to_string).collect::<Vec<_>>();
    let ok = held == [names(""), names("a"), names("b")]
        && sets(&r) == held
        && r.enumeration_closed
        && r.most_stalled.is_none()
        && all[1].motor_v[1] > all[0].motor_v[1] + 10.0
        && matches!(
            &r.path,
            StallPath::JointEnumeration {
                because: BracketRefusal::VoltageRoseWithStall { .. }
            }
        );
    verdict(
        "shared_neutral",
        ok,
        &format!(
            "b rises from {} to {} V",
            all[0].motor_v[1], all[1].motor_v[1]
        ),
    );
    // A cap below the number of motors: only the ends, and not closed.
    let r = study(&spec, &models, 1).expect("states");
    let ok = !r.enumeration_closed && sets(&r).iter().all(|s| held.contains(s));
    verdict("shared_neutral_capped", ok, "enumeration_closed false");
}

#[test]
fn a_switched_capacitor_is_enumerated() {
    let line = c(0.3, 0.3);
    let build = |capacitor: bool| {
        let mut elements = vec![
            src("s", "b0", c(240.0, 0.0)),
            imp("w1", "b0", "b1", line),
            imp("w2", "b1", "b2", line),
            motor("m1", "b1", "gnd", 240.0, c(1500.0, 700.0)),
            motor("m2", "b2", "gnd", 240.0, c(1500.0, 700.0)),
        ];
        if capacitor {
            let (a, b) = ("b2".to_string(), "bank".to_string());
            elements.push(el("sw", ElementKind::Switch { a, b, closed: true }));
            elements.push(imp("cap", "bank", "gnd", c(0.0, -15.0)));
        }
        net(elements)
    };
    let models: Vec<StallModel> = ["m1", "m2"]
        .iter()
        .map(|id| model(id, 190.0, 225.0, c(4.0, 5.0)))
        .collect();
    let spec = build(true);
    let held = holding(&enumerate(&spec, &models));
    let r = study(&spec, &models, 4).expect("states");
    let because = BracketRefusal::Capacitance {
        element: "cap".to_string(),
    };
    let ok = r.path == StallPath::JointEnumeration { because }
        && r.enumeration_closed
        && held.len() == 3
        && sets(&r) == held;
    verdict("switched_capacitor", ok, &format!("{held:?}"));
    // A capacitor in series counts in every form it can be written in.
    let series = ElementKind::Series {
        from: vec!["b0".to_string()],
        to: vec!["b1".to_string()],
        z: vec![c(0.3, -0.3)],
        shunt_half: None,
    };
    let source = ElementKind::TheveninSource {
        pos: "b0".to_string(),
        neg: "gnd".to_string(),
        emf: c(240.0, 0.0),
        z: c(0.01, -0.1),
    };
    for (id, kind) in [("w1", series), ("s", source)] {
        let mut spec = build(false);
        let at = spec.elements.iter().position(|e| e.id == id).expect("id");
        spec.elements[at].kind = kind;
        let r = study(&spec, &models, 4).expect("states");
        let element = id.to_string();
        let because = BracketRefusal::Capacitance { element };
        verdict(
            &format!("series_capacitor_{id}"),
            r.path == StallPath::JointEnumeration { because },
            &format!("{:?}", r.path),
        );
    }
    let bare = study(&build(false), &models, 4).expect("states");
    verdict(
        "no_capacitor",
        bare.path == StallPath::Bracket,
        "the same feeder without it keeps the bracket",
    );
}

/// `a`'s stall pulls `b`, running, below its stall voltage.
#[test]
fn a_dragged_motor_is_a_cascade() {
    let build = |feeder: C64| {
        net(vec![
            src("s", "b0", c(240.0, 0.0)),
            imp("feeder", "b0", "b1", feeder),
            imp("branch", "b1", "b2", c(0.1, 0.05)),
            imp("heater", "b2", "gnd", c(57.6, 0.0)),
            motor("a", "b1", "gnd", 240.0, c(3000.0, 1500.0)),
            motor("b", "b2", "gnd", 240.0, c(1500.0, 700.0)),
        ])
    };
    let models = [
        model("a", 190.0, 215.0, c(1.5, 2.0)),
        model("b", 203.0, 222.0, c(4.0, 5.0)),
    ];
    let spec = build(c(0.4, 0.2));
    let all = enumerate(&spec, &models);
    let r = study(&spec, &models, 4).expect("states");
    let (before, after) = (all[0].motor_v[1], all[1].motor_v[1]);
    let ok = r.cascade.len() == 1
        && r.cascade[0].element == "b"
        && (r.cascade[0].voltage_before_v - before).abs() < 1e-6
        && (r.cascade[0].voltage_after_v - after).abs() < 1e-6
        && before >= 203.0
        && after < 203.0
        && r.cascade_not_computed.is_empty()
        && sets(&r) == holding(&all);
    verdict("cascade", ok, &format!("b from {before} to {after} V"));
    let stiff = study(&build(c(0.3, 0.15)), &models, 4).expect("states");
    let ok = stiff.cascade.is_empty() && stiff.cascade_not_computed.is_empty();
    verdict("no_cascade", ok, "a stiffer feeder keeps b above 203 V");
}

/// With `big` running there is no equilibrium: its constant power is past
/// what the feeder can carry. The states with it stalled are still found.
#[test]
fn a_state_without_an_equilibrium_is_named() {
    let mut big = motor("big", "b1", "gnd", 240.0, c(20000.0, 9000.0));
    if let ElementKind::ZipLoad { zip_p, zip_q, .. } = &mut big.kind {
        (*zip_p, *zip_q) = ([0.0, 0.0, 1.0], [0.0, 0.0, 1.0]);
    }
    let spec = net(vec![
        src("s", "b0", c(240.0, 0.0)),
        imp("feeder", "b0", "b1", c(0.8, 0.4)),
        imp("branch", "b1", "b2", c(0.1, 0.05)),
        big,
        motor("small", "b2", "gnd", 240.0, c(1500.0, 700.0)),
    ]);
    let models = [
        model("big", 150.0, 190.0, c(1.5, 2.0)),
        model("small", 150.0, 190.0, c(4.0, 5.0)),
    ];
    let r = study(&spec, &models, 4).expect("the states with big stalled");
    let names = |s: &str| s.split_whitespace().map(str::to_string).collect::<Vec<_>>();
    let unsolved: Vec<&Vec<String>> = r.unsolved.iter().map(|u| &u.stalled).collect();
    let ok = !r.enumeration_closed
        && sets(&r) == [names("big"), names("big small")]
        && unsolved == [&names(""), &names("small")]
        && (r.unsolved.iter()).all(|u| matches!(u.refusal, AcNetError::NonConvergence { .. }))
        && matches!(
            &r.path,
            StallPath::JointEnumeration {
                because: BracketRefusal::StateNotSolved { .. }
            }
        )
        && r.cascade.is_empty()
        && r.cascade_not_computed == names("big");
    verdict(
        "no_equilibrium",
        ok,
        &format!("{:?} {unsolved:?}", sets(&r)),
    );
}

#[test]
fn refusals_and_cancellation() {
    type Edit = fn(&mut Vec<StallModel>);
    let (spec, models) = feeder();
    let refused = |edit: &dyn Fn(&mut Vec<StallModel>), cap: usize| {
        let mut models = models.clone();
        edit(&mut models);
        study(&spec, &models, cap).expect_err("a refusal")
    };
    let bad: [(&str, Edit); 9] = [
        ("nope", |m| m[0].element = "nope".into()),
        ("heater", |m| m[0].element = "heater".into()),
        ("m1", |m| m[1].element = "m1".into()),
        ("m1", |m| m[0].stall_below_v = 0.0),
        ("m1", |m| m[0].reaccelerate_at_v = m[0].stall_below_v),
        // The motor's constant-power law has no value below 96 V.
        ("m1", |m| m[0].stall_below_v = 90.0),
        ("m1", |m| m[0].locked_rotor_ohm = C64::ZERO),
        ("m1", |m| m[0].locked_rotor_ohm = c(-1.0, 5.0)),
        ("", Vec::clear),
    ];
    for (k, (id, edit)) in bad.iter().enumerate() {
        let e = refused(edit, 6);
        let ok = matches!(&e, AcNetError::BadStallModel { element, .. } if element == id);
        verdict(&format!("bad_model_{k}"), ok, &e.to_string());
    }
    for cap in [0, 11] {
        let e = refused(&|_| {}, cap);
        let ok = matches!(e, AcNetError::BadNonlinearControls { .. });
        verdict(&format!("bad_cap_{cap}"), ok, &e.to_string());
    }
    let gate = CancelGate::new();
    gate.request();
    let e = with_cx(&gate, |cx| {
        solve_stall_states(&spec, &models, &stall_controls(6), cx)
    });
    verdict(
        "cancelled",
        e == Err(AcNetError::Cancelled),
        "before the first solve",
    );
}

const TRACE: ContinuationControls = ContinuationControls {
    initial_step: 0.05,
    min_step: 1e-9,
    max_step: 0.05,
    max_steps: 2000,
    nose_load_factor_tol: 1e-6,
};

fn traced(
    spec: &NetworkSpec,
    models: &[StallModel],
    cap: usize,
) -> Result<StallReport, AcNetError> {
    let gate = CancelGate::new();
    let controls = StallControls {
        trace: Some(TRACE),
        ..stall_controls(cap)
    };
    with_cx(&gate, |cx| solve_stall_states(spec, models, &controls, cx))
}

/// The states are those of the untraced study; only then does each name its branch.
#[test]
fn a_traced_study_names_the_branch_of_every_state() {
    let (spec, models) = feeder();
    let plain = study(&spec, &models, 6).expect("the feeder's states");
    let followed = traced(&spec, &models, 6).expect("the feeder's states");
    let volts = |r: &StallReport| -> Vec<f64> {
        let motors = r.states.iter().flat_map(|s| &s.motors);
        motors.map(|m| m.voltage_v).collect()
    };
    let near = |(a, b): (&f64, &f64)| (a - b).abs() < 1e-5;
    let branches = |r: &StallReport, branch: &BranchId| {
        let mut states = r.states.iter();
        states.all(|s| s.steady_state.branch_id == *branch)
    };
    let ok = !followed.states.is_empty()
        && sets(&followed) == sets(&plain)
        && volts(&followed).iter().zip(&volts(&plain)).all(near)
        && (followed.enumeration_closed, followed.path == plain.path) == (true, true)
        && branches(&followed, &BranchId::UpperVoltageContinuation)
        && !branches(&plain, &BranchId::UpperVoltageContinuation);
    verdict("traced_feeder", ok, &format!("{:?}", sets(&followed)));
}

/// 20 kW cannot be drawn through this feeder: its nose is near 0.85 of the demand.
#[test]
fn a_traced_state_that_folds_is_unsolved_with_its_nose() {
    let mut big = motor("big", "b1", "gnd", 240.0, c(20000.0, 0.0));
    if let ElementKind::ZipLoad { zip_p, zip_q, .. } = &mut big.kind {
        (*zip_p, *zip_q) = ([0.0, 0.0, 1.0], [0.0, 0.0, 1.0]);
    }
    let feeder = c(0.8, 0.4);
    let spec = net(vec![
        src("s", "b0", c(240.0, 0.0)),
        imp("feeder", "b0", "b1", feeder),
        big,
    ]);
    // Unity power factor: E^2 / (2 (R + |Z|)) is the most the feeder delivers.
    let nose = 240.0 * 240.0 / (2.0 * (feeder.re + feeder.abs())) / 20000.0;
    let r = traced(&spec, &[model("big", 150.0, 190.0, c(1.5, 2.0))], 4).expect("big stalled");
    let factor = |u: &fs_acnet::UnsolvedState| match &u.refusal {
        AcNetError::FoldBeforeDemand {
            nose_load_factor, ..
        } => *nose_load_factor,
        other => panic!("{other}"),
    };
    let ok = !r.enumeration_closed
        && sets(&r) == [vec!["big".to_string()]]
        && r.unsolved.len() == 1
        && r.unsolved[0].stalled.is_empty()
        && (factor(&r.unsolved[0]) - nose).abs() < 1e-4;
    verdict(
        "traced_fold",
        ok,
        &format!("nose at {nose}: {:?}", r.unsolved),
    );

    // With the motor beside a load that folds alone, no state is left, and that is a finding.
    let mut elements = spec.elements.clone();
    elements.push(motor("small", "b1", "gnd", 240.0, c(300.0, 100.0)));
    let spec = net(elements);
    let models = [model("small", 100.0, 190.0, c(40.0, 50.0))];
    let r = traced(&spec, &models, 4).expect("a report without a state");
    let ok = r.states.is_empty()
        && !r.enumeration_closed
        && (r.least_stalled, r.most_stalled) == (None, None)
        && r.unsolved.len() == 2
        && r.unsolved.iter().all(|u| factor(u) < 1.0);
    verdict("every_state_folds", ok, &format!("{:?}", r.unsolved));
    let plain = study(&spec, &models, 4);
    let ok = matches!(plain, Err(AcNetError::NonConvergence { .. }));
    verdict("untraced_refusal", ok, "Newton alone finds no state");
}
