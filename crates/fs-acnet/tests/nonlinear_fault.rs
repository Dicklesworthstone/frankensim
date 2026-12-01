//! fs-acnet nonlinear fault solve and current-limited source (FE
//! B-W1-ACNET-13 slice 3; plan §6.3.1 [R04]). On App. B.1's phase a (277 V
//! behind the 2,000 kVA unit's 5.75 %) with a 100 kW + 20 kvar
//! current-limited source limited to 400 A at the bus:
//! - O1: a fault through 0.002 ohm at the bus activates the limit, and the
//!   bus voltage equals the closed form of KCL with the limited current
//!   `k V / |V|`; one-shot compensation with the source as a linear
//!   Thevenin equivalent gives a source current above the limit (the R04
//!   case), and compensation on the prepared network is refused;
//! - the fixed point and Newton alone (no fixed-point iterations) each meet
//!   the law on both sides of the kink (1.1 % over and 0.4 % under the
//!   knee, chosen with an independent scalar iteration), Newton in at most
//!   4 iterations (quadratic convergence on the exact Jacobian); the active
//!   side equals the closed form;
//! - an inactive limit delivers the declared power, and KCL closes;
//! - a kept constant-power load absorbs its declared power under the fault,
//!   unlike its constant-impedance preparation; on a linear prepared
//!   network the nonlinear fault solve equals compensation (O0);
//! - a bolted fault at the source's terminals, a frozen limit and every
//!   malformed declaration are refused, each typed. One JSONL verdict per
//!   case.
//!
//! No-claim boundary: these cases show that the solve applies the stated
//! constant-PQ, proportionally limited law and the declared
//! representations on small networks with known answers. They are not
//! evidence of any inverter's fault response (its response envelope is
//! B-W2-INV-ENV), and a source current here is never the current available
//! to operate a protective device.

use fs_acnet::{
    AcNetError, ContinuationControls, ControlFaultModel, ControlState, Element, ElementCurrents,
    ElementKind, FaultBranch, FaultPreparation, FaultRegime, FaultRepresentation, LoadFaultModel,
    LoadRepresentation, MAX_CONDUCTORS, MotorFaultModel, NONLINEAR_FAULT_METHOD,
    NONLINEAR_FAULT_NO_CLAIM, NetworkReport, NetworkSpec, NonlinearControls, NonlinearFaultReport,
    NonlinearStage, PhasorConvention, Prefault, PreparedFault, prepare_fault, solve,
    trace_load_family,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

/// One JSONL verdict; the detail is written escaped.
fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/nonlinear-fault\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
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
    el(
        id,
        ElementKind::Impedance {
            a: a.into(),
            b: b.into(),
            z,
        },
    )
}

fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 7,
                kernel_id: 4114,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

const CONTROLS: NonlinearControls = NonlinearControls {
    voltage_tol_v: 1e-11,
    power_tol_va: 1e-7,
    fixed_point_max_iterations: 200,
    anderson_depth: 3,
    newton_max_iterations: 30,
};

fn close(a: C64, b: C64, rel: f64) -> bool {
    (a - b).abs() <= rel * b.abs().max(1.0)
}

fn voltage(r: &NetworkReport, node: &str) -> C64 {
    r.node_voltages
        .iter()
        .find(|v| v.node == node)
        .map_or(C64::ZERO, |v| v.voltage)
}

/// The current into element `id` at its terminal `k`.
fn into(r: &NetworkReport, id: &str, k: usize) -> C64 {
    r.elements
        .iter()
        .find(|e| e.id == id)
        .and_then(|e| match &e.currents {
            ElementCurrents::Computed(c) => c.get(k).copied(),
            ElementCurrents::Indeterminate(_) => None,
        })
        .unwrap_or(c(f64::NAN, f64::NAN))
}

fn e_a() -> C64 {
    c(480.0 / 3.0_f64.sqrt(), 0.0)
}
const Z_T: C64 = c(0.0, 0.0575 * 480.0 * 480.0 / 2.0e6);
const S: C64 = c(100e3, 20e3);
const LIMIT: f64 = 400.0;
const JUSTIFICATION: &str = "the inverter's current limit acts within the first cycle";

/// The limited source's bus voltage in closed form: with the delivered
/// current `k V / |V|`, `k = LIMIT conj(S) / |S|`, KCL at the bus is
/// `V Y - k V / |V| = E / Z_T` with `Y = 1/Z_T + 1/z_p` (`z_p` the path to
/// the reference), so `r = |V|` solves `|r Y - k| = |E / Z_T|` and
/// `V = r (E / Z_T) / (r Y - k)`.
fn limited_bus_voltage(z_p: C64) -> C64 {
    let one = c(1.0, 0.0);
    let y = one / Z_T + one / z_p;
    let k = S.conj().scale(LIMIT / S.abs());
    let b = e_a() / Z_T;
    let re = (y * k.conj()).re;
    let y2 = y.norm_sq();
    let r = (re + (re * re - y2 * (k.norm_sq() - b.norm_sq())).sqrt()) / y2;
    (b / (y.scale(r) - k)).scale(r)
}

fn source(id: &str, s: C64, limit: f64) -> Element {
    el(
        id,
        ElementKind::CurrentLimitedSource {
            pos: "a".into(),
            neg: "gnd".into(),
            s_va: s,
            i_limit_a: limit,
        },
    )
}

/// Phase a of B.1 with `extra` elements on `nodes` (gnd, s and a always).
fn network(nodes: &[&str], extra: Vec<Element>) -> NetworkSpec {
    let mut elements = vec![
        el(
            "v",
            ElementKind::IdealSource {
                pos: "s".into(),
                neg: "gnd".into(),
                emf: e_a(),
            },
        ),
        imp("x", "s", "a", Z_T),
    ];
    elements.extend(extra);
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: ["gnd", "s", "a"]
            .iter()
            .chain(nodes)
            .map(|s| (*s).to_string())
            .collect(),
        elements,
    }
}

/// The bus with the source `g`, and `extra`.
fn with_source(nodes: &[&str], extra: Vec<Element>) -> NetworkSpec {
    let mut all = vec![source("g", S, LIMIT)];
    all.extend(extra);
    network(nodes, all)
}

fn control(id: &str, state: ControlState) -> ControlFaultModel {
    ControlFaultModel {
        element: id.into(),
        state,
        justification: JUSTIFICATION.into(),
    }
}

fn preparation(
    prefault: Prefault,
    loads: Vec<LoadFaultModel>,
    controls: Vec<ControlFaultModel>,
) -> FaultPreparation {
    FaultPreparation {
        regime: FaultRegime::FirstCycle,
        prefault,
        loads,
        motors: vec![],
        controls,
    }
}

fn limited() -> FaultPreparation {
    preparation(
        Prefault::Solved(CONTROLS),
        vec![],
        vec![control("g", ControlState::Solved)],
    )
}

fn prepare(spec: &NetworkSpec, p: &FaultPreparation) -> Result<PreparedFault, AcNetError> {
    with_cx(&CancelGate::new(), |cx| prepare_fault(spec, p, cx))
}

fn branch(id: &str, from: &str, z: C64) -> FaultBranch {
    FaultBranch {
        id: id.into(),
        from: from.into(),
        to: "gnd".into(),
        z_ohm: z,
    }
}

fn nonlinear_fault(
    p: &PreparedFault,
    branches: &[FaultBranch],
) -> Result<NonlinearFaultReport, AcNetError> {
    with_cx(&CancelGate::new(), |cx| {
        p.solve_fault(branches, &CONTROLS, cx)
    })
}

fn summary(r: &NonlinearFaultReport) -> String {
    let s = &r.steady_state;
    format!(
        "{:?} after {} fixed-point and {} Newton iterations; limits {:?}",
        s.stage, s.fixed_point_iterations, s.newton_iterations, r.limits
    )
}

#[test]
fn the_limit_activates_under_a_close_fault_and_one_shot_compensation_overshoots_it() {
    let spec = with_source(&[], vec![]);
    let p = prepare(&spec, &limited()).expect("prepared");
    let record = p
        .elements
        .iter()
        .find(|e| e.element == "g")
        .map(|e| &e.representation);
    let (v_pre, i_pre, active, state, justification) = match record {
        Some(FaultRepresentation::CurrentLimited {
            v_pre,
            i_pre,
            limit_active_at_prefault,
            state,
            declared_justification,
        }) => (
            *v_pre,
            *i_pre,
            *limit_active_at_prefault,
            Some(*state),
            declared_justification.as_str(),
        ),
        _ => (c(f64::NAN, f64::NAN), c(f64::NAN, f64::NAN), true, None, ""),
    };
    verdict(
        "prefault/record",
        close(v_pre * i_pre.conj(), S, 1e-9)
            && i_pre.abs() < LIMIT
            && !active
            && state == Some(ControlState::Solved)
            && justification == JUSTIFICATION,
        &format!("{record:?}: i_pre {} A, limit active {active}", i_pre.abs()),
    );
    let z_f = c(0.002, 0.0);
    let r = nonlinear_fault(&p, &[branch("f", "a", z_f)]).expect("fault");
    let want = limited_bus_voltage(z_f);
    let v = voltage(&r.steady_state.network, "a");
    let limit = &r.limits[0];
    let k = S.conj().scale(LIMIT / S.abs());
    verdict(
        "r04/limited-closed-form",
        close(v, want, 1e-9)
            && r.limits.len() == 1
            && limit.active
            && limit.unlimited_a > 3.0 * LIMIT
            && close(limit.current, k * v.scale(1.0 / v.abs()), 1e-9)
            && r.method == NONLINEAR_FAULT_METHOD,
        &format!("V_a {v:?} (closed form {want:?}); {}", summary(&r)),
    );
    let i_f = into(&r.steady_state.network, "f", 0);
    verdict(
        "r04/branch",
        r.branches.len() == 1 && r.branches[0].id == "f" && close(i_f, v / z_f, 1e-9),
        &format!("I_F {i_f:?} vs {:?}", v / z_f),
    );
    // The same source as a linear Thevenin equivalent with the same
    // prefault state, E = v_pre + z i_pre behind z = j0.2 ohm, by one-shot
    // compensation: its current is not limited.
    let z_g = c(0.0, 0.2);
    let linear = network(
        &[],
        vec![el(
            "g",
            ElementKind::TheveninSource {
                pos: "a".into(),
                neg: "gnd".into(),
                emf: v_pre + z_g * i_pre,
                z: z_g,
            },
        )],
    );
    let one_shot = with_cx(&CancelGate::new(), |cx| {
        fs_acnet::factor(&linear, cx)?.fault(&[branch("f", "a", z_f)], cx)
    })
    .expect("compensation");
    let i_linear = -into(&one_shot.network, "g", 0);
    let v_linear = voltage(&one_shot.network, "a");
    verdict(
        "r04/one-shot-linear-overshoots",
        i_linear.abs() > LIMIT && (v_linear - v).abs() > 1.0,
        &format!(
            "linear {} A at V_a {} V; limited {} A at {} V",
            i_linear.abs(),
            v_linear.abs(),
            limit.current.abs(),
            v.abs()
        ),
    );
    let refused = with_cx(&CancelGate::new(), |cx| p.factor(cx)).err();
    verdict(
        "r04/compensation-refused",
        matches!(&refused, Some(AcNetError::OutsideCompensationDomain { elements }) if elements == &["g"])
            && p.nonlinear_elements() == ["g"],
        &format!("{refused:?}"),
    );
}

#[test]
fn an_inactive_limit_delivers_the_declared_power() {
    let spec = with_source(&["far"], vec![imp("ln", "a", "far", c(0.1, 0.05))]);
    let p = prepare(&spec, &limited()).expect("prepared");
    let r = nonlinear_fault(&p, &[branch("f", "far", C64::ZERO)]).expect("fault");
    let limit = &r.limits[0];
    verdict(
        "inactive/delivers-s",
        !limit.active
            && limit.unlimited_a < LIMIT
            && close(limit.voltage * limit.current.conj(), S, 1e-9),
        &summary(&r),
    );
    // KCL at the bus over the currents into x (at its terminal a), g and ln.
    let net = &r.steady_state.network;
    let kcl = into(net, "x", 1) + into(net, "g", 0) + into(net, "ln", 0);
    verdict(
        "inactive/kcl",
        kcl.abs() <= 1e-9 * into(net, "ln", 0).abs(),
        &format!("{kcl:?}"),
    );
}

/// The most Newton iterations the Newton route may take at the kink.
const NEWTON_QUADRATIC_MAX: usize = 4;

/// Each route to the faulted state: the fixed point (which reaches every
/// case here on its own), and Newton alone from the solver's starting point
/// (no fixed-point iterations), so Newton's Jacobian of the limited law is
/// what converges at the kink.
const ROUTES: [(&str, NonlinearControls, NonlinearStage); 2] = [
    ("fixed-point", CONTROLS, NonlinearStage::FixedPoint),
    (
        "newton",
        NonlinearControls {
            fixed_point_max_iterations: 0,
            ..CONTROLS
        },
        NonlinearStage::Newton,
    ),
];

#[test]
fn both_routes_meet_the_law_on_both_sides_of_the_kink() {
    for (side, z_ln, active) in [
        ("active-side", c(0.03, 0.015), true),
        ("inactive-side", c(0.035, 0.0175), false),
    ] {
        let spec = with_source(&["far"], vec![imp("ln", "a", "far", z_ln)]);
        let p = prepare(&spec, &limited()).expect("prepared");
        for (route, controls, stage) in ROUTES {
            let r = with_cx(&CancelGate::new(), |cx| {
                p.solve_fault(&[branch("f", "far", C64::ZERO)], &controls, cx)
            })
            .expect("fault");
            let limit = &r.limits[0];
            let ratio = limit.unlimited_a / LIMIT;
            let law = if active {
                close(limit.voltage, limited_bus_voltage(z_ln), 1e-9)
                    && (limit.current.abs() - LIMIT).abs() <= 1e-9 * LIMIT
            } else {
                close(limit.voltage * limit.current.conj(), S, 1e-9)
            };
            let s = &r.steady_state;
            // Newton with the limited law's exact Jacobian converges
            // quadratically: 3 iterations on each side here. A Jacobian of
            // the unlimited law, or one with its conjugate term's sign
            // flipped, still converges, but in 6 and 7.
            let ran = match stage {
                NonlinearStage::Newton => (1..=NEWTON_QUADRATIC_MAX).contains(&s.newton_iterations),
                _ => s.fixed_point_iterations > 0,
            };
            verdict(
                &format!("kink/{side}/{route}"),
                s.stage == stage
                    && ran
                    && limit.active == active
                    && law
                    && (ratio - 1.0).abs() < 0.02,
                &format!("unlimited / limit {ratio}; {}", summary(&r)),
            );
        }
    }
}

#[test]
fn a_kept_load_keeps_its_law_under_the_fault() {
    let s_l = c(40e3, 15e3);
    let load = el(
        "l",
        ElementKind::ZipLoad {
            a: "a".into(),
            b: "gnd".into(),
            v_ref_v: 277.0,
            s_ref_va: s_l,
            zip_p: [0.0, 0.0, 1.0],
            zip_q: [0.0, 0.0, 1.0],
            v_min_v: 100.0,
        },
    );
    let spec = network(&[], vec![load]);
    let as_load = |representation| {
        prepare(
            &spec,
            &preparation(
                Prefault::Solved(CONTROLS),
                vec![LoadFaultModel {
                    element: "l".into(),
                    representation,
                }],
                vec![],
            ),
        )
        .expect("prepared")
    };
    let fault = [branch("f", "a", c(0.02, 0.0))];
    let kept = nonlinear_fault(&as_load(LoadRepresentation::Kept), &fault).expect("fault");
    let v = voltage(&kept.steady_state.network, "a");
    let s_kept = v * into(&kept.steady_state.network, "l", 0).conj();
    verdict(
        "kept/constant-power-under-fault",
        close(s_kept, s_l, 1e-9) && v.abs() < 270.0,
        &format!("S {s_kept:?} at {} V; {}", v.abs(), summary(&kept)),
    );
    let fixed = as_load(LoadRepresentation::ConstantImpedanceAtPrefault);
    let by_solve = nonlinear_fault(&fixed, &fault).expect("fault");
    let v_fixed = voltage(&by_solve.steady_state.network, "a");
    let s_fixed = v_fixed * into(&by_solve.steady_state.network, "l", 0).conj();
    verdict(
        "kept/differs-from-constant-impedance",
        (s_fixed - s_l).abs() > 0.01 * s_l.abs(),
        &format!("constant impedance absorbs {s_fixed:?}, kept {s_kept:?}"),
    );
    // O0: on that linear prepared network the nonlinear fault solve equals
    // one-shot compensation.
    let one_shot = with_cx(&CancelGate::new(), |cx| fixed.factor(cx)?.fault(&fault, cx))
        .expect("compensation");
    // Both reports carry each fault branch in `branches`.
    let into_branch = |b: &[fs_acnet::ElementResult]| match b.first().map(|r| &r.currents) {
        Some(ElementCurrents::Computed(c)) => c[0],
        _ => c(f64::NAN, f64::NAN),
    };
    let i_solve = into_branch(&by_solve.branches);
    let i_comp = into_branch(&one_shot.branches);
    verdict(
        "o0/nonlinear-equals-compensation-on-linear",
        close(v_fixed, voltage(&one_shot.network, "a"), 1e-9) && close(i_solve, i_comp, 1e-9),
        &format!(
            "V_a {v_fixed:?} vs {:?}; I_F {i_solve:?} vs {i_comp:?}",
            voltage(&one_shot.network, "a")
        ),
    );
}

#[test]
fn a_no_load_prefault_removes_the_source_before_the_fault() {
    let spec = with_source(&[], vec![]);
    let p = prepare(
        &spec,
        &preparation(
            Prefault::NoLoad,
            vec![],
            vec![control("g", ControlState::Solved)],
        ),
    )
    .expect("prepared");
    let record = p
        .elements
        .iter()
        .find(|e| e.element == "g")
        .map(|e| &e.representation);
    verdict(
        "no-load/record",
        matches!(record, Some(FaultRepresentation::CurrentLimited { v_pre, i_pre, limit_active_at_prefault: false, .. })
            if close(*v_pre, e_a(), 1e-12) && *i_pre == C64::ZERO)
            && !p.prefault_state.elements.iter().any(|e| e.id == "g"),
        &format!("{record:?}"),
    );
    let z_f = c(0.002, 0.0);
    let r = nonlinear_fault(&p, &[branch("f", "a", z_f)]).expect("fault");
    verdict(
        "no-load/fault-same-law",
        r.limits[0].active && close(r.limits[0].voltage, limited_bus_voltage(z_f), 1e-9),
        &summary(&r),
    );
}

#[test]
fn a_bolted_fault_at_the_source_is_refused() {
    let p = prepare(&with_source(&[], vec![]), &limited()).expect("prepared");
    let got = nonlinear_fault(&p, &[branch("f", "a", C64::ZERO)]).err();
    verdict(
        "refuse/bolted-at-source",
        matches!(&got, Some(AcNetError::CurrentLimitedSourceAngleUndefined { element, .. }) if element == "g"),
        &format!("{got:?}"),
    );
}

fn refuse(name: &str, got: Option<AcNetError>, ok: impl Fn(&AcNetError) -> bool) {
    let name = format!("refuse/{name}");
    match got {
        Some(e) => verdict(&name, ok(&e), &format!("{e:?}")),
        None => verdict(&name, false, "accepted"),
    }
}

fn bad(id: &'static str) -> impl Fn(&AcNetError) -> bool {
    move |e| matches!(e, AcNetError::BadFaultPreparation { element, .. } if element == id)
}

#[test]
fn declarations_are_refused_typed() {
    let spec = with_source(&[], vec![]);
    let frozen = preparation(
        Prefault::Solved(CONTROLS),
        vec![],
        vec![control("g", ControlState::Frozen)],
    );
    refuse("frozen-limit", prepare(&spec, &frozen).err(), bad("g"));
    refuse(
        "undeclared-source",
        prepare(
            &spec,
            &preparation(Prefault::Solved(CONTROLS), vec![], vec![]),
        )
        .err(),
        |e| matches!(e, AcNetError::MissingInput { element, input: "fault_representation" } if element == "g"),
    );
    let as_load = preparation(
        Prefault::Solved(CONTROLS),
        vec![LoadFaultModel {
            element: "g".into(),
            representation: LoadRepresentation::Kept,
        }],
        vec![],
    );
    refuse("source-as-load", prepare(&spec, &as_load).err(), bad("g"));
    let as_motor = FaultPreparation {
        motors: vec![MotorFaultModel {
            element: "g".into(),
            z_subtransient_ohm: c(0.0, 0.2),
        }],
        ..preparation(Prefault::Solved(CONTROLS), vec![], vec![])
    };
    refuse("source-as-motor", prepare(&spec, &as_motor).err(), bad("g"));
    let on_impedance = preparation(
        Prefault::Solved(CONTROLS),
        vec![],
        vec![
            control("g", ControlState::Solved),
            control("x", ControlState::Solved),
        ],
    );
    refuse(
        "control-on-impedance",
        prepare(&spec, &on_impedance).err(),
        bad("x"),
    );
    let twice = preparation(
        Prefault::Solved(CONTROLS),
        vec![],
        vec![
            control("g", ControlState::Solved),
            control("g", ControlState::Solved),
        ],
    );
    refuse("declared-twice", prepare(&spec, &twice).err(), bad("g"));
    for (name, s, limit) in [
        ("limit-zero", S, 0.0),
        ("limit-nan", S, f64::NAN),
        ("s-zero", C64::ZERO, LIMIT),
    ] {
        let malformed = network(&[], vec![source("g", s, limit)]);
        refuse(
            &format!("source-{name}"),
            prepare(&malformed, &limited()).err(),
            |e| matches!(e, AcNetError::BadCurrentLimitedSource { element, .. } if element == "g"),
        );
    }
}

#[test]
fn entry_points_and_faults_are_refused_typed() {
    let spec = with_source(&[], vec![]);
    refuse(
        "linear-solve",
        with_cx(&CancelGate::new(), |cx| solve(&spec, cx)).err(),
        |e| matches!(e, AcNetError::NonlinearElement { element } if element == "g"),
    );
    let trace = ContinuationControls {
        initial_step: 0.05,
        min_step: 1e-9,
        max_step: 0.2,
        max_steps: 500,
        nose_load_factor_tol: 1e-11,
    };
    refuse(
        "traced-family",
        with_cx(&CancelGate::new(), |cx| {
            trace_load_family(&spec, &CONTROLS, &trace, cx)
        })
        .err(),
        |e| matches!(e, AcNetError::Unsupported { element: Some(id), .. } if id == "g"),
    );
    let p = prepare(&spec, &limited()).expect("prepared");
    let many: Vec<FaultBranch> = (0..=MAX_CONDUCTORS)
        .map(|i| branch(&format!("f{i}"), "a", c(1.0, 0.0)))
        .collect();
    refuse("too-many-branches", nonlinear_fault(&p, &many).err(), |e| {
        matches!(e, AcNetError::TooLarge { .. })
    });
    refuse(
        "branch-id-taken",
        nonlinear_fault(&p, &[branch("x", "a", c(1.0, 0.0))]).err(),
        |e| matches!(e, AcNetError::DuplicateElement { id } if id == "x"),
    );
    let gate = CancelGate::new();
    gate.request();
    refuse(
        "cancelled",
        with_cx(&gate, |cx| {
            p.solve_fault(&[branch("f", "a", c(0.002, 0.0))], &CONTROLS, cx)
        })
        .err(),
        |e| *e == AcNetError::Cancelled,
    );
}

#[test]
fn labels_name_the_method_and_hold_no_claim_words() {
    let p = prepare(&with_source(&[], vec![]), &limited()).expect("prepared");
    let r = nonlinear_fault(&p, &[branch("f", "a", c(0.002, 0.0))]).expect("fault");
    let s = &r.steady_state;
    verdict(
        "labels/method-and-domain",
        r.method == NONLINEAR_FAULT_METHOD
            && r.no_claim == NONLINEAR_FAULT_NO_CLAIM
            && r.regime == FaultRegime::FirstCycle
            && NONLINEAR_FAULT_NO_CLAIM.contains("not an inverter response envelope")
            && NONLINEAR_FAULT_NO_CLAIM
                .contains("never the current available to operate a protective device")
            && s.fixed_point_iterations + s.newton_iterations > 0,
        &summary(&r),
    );
    let mut texts: Vec<String> = vec![
        NONLINEAR_FAULT_METHOD.into(),
        NONLINEAR_FAULT_NO_CLAIM.into(),
    ];
    texts.extend(p.elements.iter().map(|e| e.justification.to_string()));
    let frozen = preparation(
        Prefault::Solved(CONTROLS),
        vec![],
        vec![control("g", ControlState::Frozen)],
    );
    texts.extend(
        prepare(&with_source(&[], vec![]), &frozen)
            .err()
            .map(|e| e.to_string()),
    );
    texts.extend(
        nonlinear_fault(&p, &[branch("f", "a", C64::ZERO)])
            .err()
            .map(|e| e.to_string()),
    );
    texts.extend(
        with_cx(&CancelGate::new(), |cx| p.factor(cx))
            .err()
            .map(|e| e.to_string()),
    );
    texts.extend(
        prepare(&network(&[], vec![source("g", S, 0.0)]), &limited())
            .err()
            .map(|e| e.to_string()),
    );
    texts.extend(
        with_cx(&CancelGate::new(), |cx| {
            solve(&with_source(&[], vec![]), cx)
        })
        .err()
        .map(|e| e.to_string()),
    );
    let barred = [
        "verified",
        "compliant",
        "certified",
        "guaranteed",
        "safe",
        "complete",
        "unverified",
    ];
    let found: Vec<&String> = texts
        .iter()
        .filter(|t| {
            t.to_lowercase()
                .split(|ch: char| !ch.is_alphanumeric())
                .any(|w| barred.contains(&w))
        })
        .collect();
    verdict(
        "claim-words",
        found.is_empty() && texts.len() == 10,
        &format!("{found:?} of {}", texts.len()),
    );
}
