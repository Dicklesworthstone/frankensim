//! fs-acnet fault-model preparation and the compensation domain (FE
//! B-W1-ACNET-13 slice 2; plan §6.3.1 [R04]). O1 oracles are closed forms
//! computed here: App. B.1's switchboard (phase a) with its 1,500 kVA motor
//! group declared as a motor on its running load. From the no-load
//! prefault, `E''` is the source EMF and the bolted current is B.1's
//! 52,450 A. From a solved prefault with the group running, `E'' = V_pre +
//! z'' I_pre` and both contributions follow the loaded divider. O0: the
//! prepared network reproduces the prefault voltages; a constant-power load
//! prepared at its prefault voltage draws its declared power there; one-shot
//! compensation on the prepared network equals direct insertion of the
//! fault. A kept load is outside the compensation domain. Every refusal
//! carries its typed error. One JSONL verdict per case.
//!
//! No-claim boundary: these cases show that the preparation applies the
//! declared representations and the stated `E''` formula on small networks
//! with known answers. They are not evidence that a constant-impedance or
//! subtransient representation is right for any real load or machine.

use fs_acnet::{
    AcNetError, Element, ElementCurrents, ElementKind, FaultBranch, FaultPreparation, FaultRegime,
    FaultRepresentation, LoadFaultModel, LoadRepresentation, MotorFaultModel, NetworkReport,
    NetworkSpec, NonlinearControls, PhasorConvention, Prefault, PreparedFault, TerminalCurrent,
    prepare_fault, solve,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

/// One JSONL verdict; the detail is written escaped.
fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/prepare\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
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

/// A ZIP load from `a` to the reference: reference voltage, power at it,
/// the same shares for P and Q, and its minimum voltage.
fn zip(id: &str, a: &str, v_ref: f64, s: C64, shares: [f64; 3], v_min: f64) -> Element {
    el(
        id,
        ElementKind::ZipLoad {
            a: a.into(),
            b: "gnd".into(),
            v_ref_v: v_ref,
            s_ref_va: s,
            zip_p: shares,
            zip_q: shares,
            v_min_v: v_min,
        },
    )
}

const Z_ONLY: [f64; 3] = [1.0, 0.0, 0.0];
const P_ONLY: [f64; 3] = [0.0, 0.0, 1.0];

fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 7,
                kernel_id: 4113,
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
        .map_or(c(f64::NAN, f64::NAN), |v| v.voltage)
}

/// The current into element `id` at its first terminal.
fn current_in(r: &NetworkReport, id: &str) -> C64 {
    r.elements
        .iter()
        .find(|e| e.id == id)
        .and_then(|e| match &e.currents {
            ElementCurrents::Computed(c) => c.first().copied(),
            ElementCurrents::Indeterminate(_) => None,
        })
        .unwrap_or(c(f64::NAN, f64::NAN))
}

// App. B.1, phase a: 277 V behind the 2,000 kVA unit's 5.75 % reactance,
// and the 1,500 kVA motor group's X''d = 0.17 pu on its own base.
fn e_a() -> C64 {
    c(480.0 / 3.0_f64.sqrt(), 0.0)
}
const Z_T: C64 = c(0.0, 0.0575 * 480.0 * 480.0 / 2.0e6);
const Z_M: C64 = c(0.0, 0.17 * 480.0 * 480.0 / 1.5e6);

/// The motor group's running load per phase: 500 kVA at 0.85 power factor
/// lagging, as a constant impedance at 277 V (so the prefault is a divider).
fn running() -> C64 {
    let s = 1.5e6 / 3.0;
    c(0.85 * s, s * (1.0 - 0.85_f64 * 0.85).sqrt())
}

/// Phase a of B.1: the source, the transformer, the motor group's running
/// load `m`, and `extra` loads at the bus.
fn b1(extra: Vec<Element>) -> NetworkSpec {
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
        zip("m", "a", e_a().re, running(), Z_ONLY, 100.0),
    ];
    elements.extend(extra);
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: ["gnd", "s", "a"].iter().map(|s| (*s).to_string()).collect(),
        elements,
    }
}

fn motor() -> MotorFaultModel {
    MotorFaultModel {
        element: "m".into(),
        z_subtransient_ohm: Z_M,
    }
}

fn load(id: &str, representation: LoadRepresentation) -> LoadFaultModel {
    LoadFaultModel {
        element: id.into(),
        representation,
    }
}

fn preparation(prefault: Prefault, loads: Vec<LoadFaultModel>) -> FaultPreparation {
    FaultPreparation {
        regime: FaultRegime::FirstCycle,
        prefault,
        loads,
        motors: vec![motor()],
        controls: vec![],
    }
}

fn prepare(spec: &NetworkSpec, p: &FaultPreparation) -> Result<PreparedFault, AcNetError> {
    with_cx(&CancelGate::new(), |cx| prepare_fault(spec, p, cx))
}

/// The bolted current from `a` into the fault, and the faulted network's
/// current out of the motor at `a`, by one-shot compensation.
fn bolted(p: &PreparedFault) -> Result<(C64, C64), AcNetError> {
    let branch = FaultBranch {
        id: "f".into(),
        from: "a".into(),
        to: "gnd".into(),
        z_ohm: C64::ZERO,
    };
    let r = with_cx(&CancelGate::new(), |cx| {
        p.factor(cx)?.fault(std::slice::from_ref(&branch), cx)
    })?;
    let into = r
        .terminals
        .iter()
        .find(|t| t.node == "a")
        .and_then(|t| match t.current_into_fault {
            TerminalCurrent::Computed(i) => Some(i),
            TerminalCurrent::Indeterminate(_) => None,
        })
        .unwrap_or(c(f64::NAN, f64::NAN));
    Ok((into, -current_in(&r.network, "m")))
}

fn subtransient(p: &PreparedFault) -> Option<(C64, C64, C64)> {
    p.elements
        .iter()
        .find(|e| e.element == "m")
        .and_then(|e| match e.representation {
            FaultRepresentation::Subtransient {
                v_pre, i_pre, emf, ..
            } => Some((v_pre, i_pre, emf)),
            _ => None,
        })
}

#[test]
fn b1_from_the_no_load_prefault_is_the_printed_case() {
    let p = prepare(&b1(vec![]), &preparation(Prefault::NoLoad, vec![])).expect("prepared");
    let (v_pre, i_pre, emf) = subtransient(&p).expect("motor prepared");
    verdict(
        "b1/no-load/e-pp",
        close(v_pre, e_a(), 1e-12) && i_pre == C64::ZERO && emf == v_pre,
        &format!("v_pre {v_pre:?} i_pre {i_pre:?} emf {emf:?}"),
    );
    let (i_f, i_m) = bolted(&p).expect("fault");
    let closed = e_a() / Z_T + emf / Z_M;
    verdict(
        "b1/no-load/bolted",
        close(i_f, closed, 1e-12)
            && close(i_m, emf / Z_M, 1e-12)
            && (i_f.abs() - 52_450.0).abs() <= 1.0,
        &format!(
            "I_F {i_f:?} ({} A) closed {closed:?}; motor {i_m:?}",
            i_f.abs()
        ),
    );
    verdict(
        "b1/no-load/record",
        p.regime == FaultRegime::FirstCycle
            && p.prefault == Prefault::NoLoad
            && p.elements
                .iter()
                .map(|e| e.element.as_str())
                .eq(["v", "x", "m"])
            && p.elements[..2]
                .iter()
                .all(|e| e.representation == FaultRepresentation::AsDeclared)
            && p.elements.iter().all(|e| !e.justification.is_empty()),
        &format!("{:?}", p.elements),
    );
}

#[test]
fn a_loaded_prefault_changes_e_pp_and_the_motor_contribution() {
    let spec = b1(vec![]);
    let p = prepare(&spec, &preparation(Prefault::Solved(CONTROLS), vec![])).expect("prepared");
    // The divider with the running load as its impedance at 277 V.
    let z_l = c(e_a().re * e_a().re, 0.0) / running().conj();
    let v = e_a() * z_l / (Z_T + z_l);
    let i_out = -(v / z_l);
    let e_pp = v + Z_M * i_out;
    let (v_pre, i_pre, emf) = subtransient(&p).expect("motor prepared");
    verdict(
        "loaded/e-pp",
        close(v_pre, v, 1e-12) && close(i_pre, i_out, 1e-12) && close(emf, e_pp, 1e-12),
        &format!("v_pre {v_pre:?} ({v:?}) i_pre {i_pre:?} ({i_out:?}) E'' {emf:?} ({e_pp:?})"),
    );
    // The prepared network holds the prefault state: E'' behind z'' drives
    // the running current at V_pre.
    let again = with_cx(&CancelGate::new(), |cx| solve(&p.network, cx)).expect("solved");
    verdict(
        "loaded/prefault-reproduced",
        close(voltage(&again, "a"), v, 1e-12) && close(-current_in(&again, "m"), i_out, 1e-12),
        &format!("V_a {:?} vs {v:?}", voltage(&again, "a")),
    );
    let (i_f, i_m) = bolted(&p).expect("fault");
    let (i_f0, i_m0) =
        bolted(&prepare(&spec, &preparation(Prefault::NoLoad, vec![])).expect("prepared"))
            .expect("fault");
    verdict(
        "loaded/bolted",
        close(i_f, e_a() / Z_T + e_pp / Z_M, 1e-12)
            && close(i_m, e_pp / Z_M, 1e-12)
            && i_m.abs() < i_m0.abs()
            && i_f.abs() < i_f0.abs(),
        &format!(
            "I_F {} A (no load {} A); motor {} A (no load {} A)",
            i_f.abs(),
            i_f0.abs(),
            i_m.abs(),
            i_m0.abs()
        ),
    );
}

#[test]
fn load_representations_are_applied_and_recorded() {
    // A constant-power load beside the motor group, prepared three ways.
    let spec = b1(vec![zip("l", "a", 277.0, c(40e3, 15e3), P_ONLY, 100.0)]);
    let as_impedance = prepare(
        &spec,
        &preparation(
            Prefault::Solved(CONTROLS),
            vec![load("l", LoadRepresentation::ConstantImpedanceAtPrefault)],
        ),
    )
    .expect("prepared");
    let (v_pre, z) = match as_impedance
        .elements
        .iter()
        .find(|e| e.element == "l")
        .map(|e| &e.representation)
    {
        Some(FaultRepresentation::ConstantImpedanceAtPrefault {
            v_pre,
            z_ohm: Some(z),
        }) => (*v_pre, *z),
        other => panic!("{other:?}"),
    };
    // Constant power: the impedance at V_pre draws the declared power there.
    let s = v_pre * (v_pre / z).conj();
    let stamped =
        as_impedance.network.elements.iter().any(|e| {
            e.id == "l" && matches!(e.kind, ElementKind::Impedance { z: zz, .. } if zz == z)
        });
    verdict(
        "loads/constant-impedance",
        close(s, c(40e3, 15e3), 1e-12)
            && stamped
            && close(v_pre, voltage(&as_impedance.prefault_state, "a"), 0.0),
        &format!("S at V_pre {s:?}; z {z:?}"),
    );
    // The prepared linear network reproduces the solved prefault to the
    // nonlinear solve's tolerance.
    let again = with_cx(&CancelGate::new(), |cx| solve(&as_impedance.network, cx)).expect("solved");
    verdict(
        "loads/prefault-reproduced",
        close(voltage(&again, "a"), v_pre, 1e-12),
        &format!("{:?} vs {v_pre:?}", voltage(&again, "a")),
    );
    let omitted = prepare(
        &spec,
        &preparation(
            Prefault::Solved(CONTROLS),
            vec![load("l", LoadRepresentation::Omitted)],
        ),
    )
    .expect("prepared");
    verdict(
        "loads/omitted",
        !omitted.network.elements.iter().any(|e| e.id == "l")
            && omitted
                .elements
                .iter()
                .any(|e| e.element == "l" && e.representation == FaultRepresentation::Omitted),
        &format!("{:?}", omitted.elements),
    );
    let kept = prepare(
        &spec,
        &preparation(
            Prefault::Solved(CONTROLS),
            vec![load("l", LoadRepresentation::Kept)],
        ),
    )
    .expect("prepared");
    let refused = with_cx(&CancelGate::new(), |cx| kept.factor(cx)).err();
    verdict(
        "loads/kept-outside-compensation-domain",
        kept.nonlinear_elements() == ["l"]
            && kept
                .network
                .elements
                .iter()
                .any(|e| e.id == "l" && matches!(e.kind, ElementKind::ZipLoad { .. }))
            && matches!(&refused, Some(AcNetError::OutsideCompensationDomain { elements }) if elements == &["l"]),
        &format!("{refused:?}"),
    );
    // A load drawing nothing at its prefault voltage is left open.
    let idle = b1(vec![zip("l", "a", 277.0, C64::ZERO, Z_ONLY, 100.0)]);
    let open = prepare(
        &idle,
        &preparation(
            Prefault::Solved(CONTROLS),
            vec![load("l", LoadRepresentation::ConstantImpedanceAtPrefault)],
        ),
    )
    .expect("prepared");
    verdict(
        "loads/open-when-idle",
        !open.network.elements.iter().any(|e| e.id == "l")
            && open.elements.iter().any(|e| {
                e.element == "l"
                    && matches!(
                        e.representation,
                        FaultRepresentation::ConstantImpedanceAtPrefault { z_ohm: None, .. }
                    )
            }),
        &format!("{:?}", open.elements),
    );
}

#[test]
fn compensation_on_a_prepared_network_equals_direct_insertion() {
    let spec = b1(vec![zip("l", "a", 277.0, c(40e3, 15e3), P_ONLY, 100.0)]);
    let p = prepare(
        &spec,
        &preparation(
            Prefault::Solved(CONTROLS),
            vec![load("l", LoadRepresentation::ConstantImpedanceAtPrefault)],
        ),
    )
    .expect("prepared");
    let rf = c(0.01, 0.002);
    let branch = FaultBranch {
        id: "f".into(),
        from: "a".into(),
        to: "gnd".into(),
        z_ohm: rf,
    };
    let compensated = with_cx(&CancelGate::new(), |cx| {
        p.factor(cx)?.fault(std::slice::from_ref(&branch), cx)
    })
    .expect("fault");
    let mut inserted = p.network.clone();
    inserted.elements.push(imp("f", "a", "gnd", rf));
    let direct = with_cx(&CancelGate::new(), |cx| solve(&inserted, cx)).expect("solved");
    let ids = ["x", "m", "l"];
    let agree = close(
        voltage(&compensated.network, "a"),
        voltage(&direct, "a"),
        1e-12,
    ) && ids.iter().all(|id| {
        close(
            current_in(&compensated.network, id),
            current_in(&direct, id),
            1e-12,
        )
    });
    verdict(
        "compensation-equals-insertion",
        agree && compensated.method.contains("compensation"),
        &format!(
            "V_a {:?} vs {:?}; method {}",
            voltage(&compensated.network, "a"),
            voltage(&direct, "a"),
            compensated.method
        ),
    );
}

/// One refusal verdict: `prepare` on `s` as `p` declares fails as `ok`
/// accepts.
fn refuse(name: &str, s: &NetworkSpec, p: &FaultPreparation, ok: &dyn Fn(&AcNetError) -> bool) {
    let e = prepare(s, p).err();
    verdict(
        &format!("refuse/{name}"),
        e.as_ref().is_some_and(ok),
        &format!("{e:?}"),
    );
}

fn missing(input: &'static str, id: &'static str) -> impl Fn(&AcNetError) -> bool {
    move |e| matches!(e, AcNetError::MissingInput { element, input: i } if element == id && *i == input)
}

fn bad(id: &'static str) -> impl Fn(&AcNetError) -> bool {
    move |e| matches!(e, AcNetError::BadFaultPreparation { element, .. } if element == id)
}

#[test]
fn regimes_and_prefaults_are_refused_typed() {
    for regime in [
        FaultRegime::Interrupting,
        FaultRegime::TimeDelayed,
        FaultRegime::Steady,
    ] {
        refuse(
            &format!("motor-in-{}", regime.name()),
            &b1(vec![]),
            &FaultPreparation {
                regime,
                ..preparation(Prefault::NoLoad, vec![])
            },
            &missing("decrement_data", "m"),
        );
    }
    // The regime is refused before the prefault solve, which would poll
    // the already-cancelled gate.
    let gate = CancelGate::new();
    gate.request();
    let steady = FaultPreparation {
        regime: FaultRegime::Steady,
        ..preparation(Prefault::Solved(CONTROLS), vec![])
    };
    let got = with_cx(&gate, |cx| prepare_fault(&b1(vec![]), &steady, cx)).err();
    verdict(
        "refuse/decrement-before-prefault-solve",
        got.as_ref().is_some_and(missing("decrement_data", "m")),
        &format!("{got:?}"),
    );
    // Under the no-load prefault a constant-power load's voltage is the
    // source's 277 V, below this load's 300 V minimum.
    let low = b1(vec![zip("l", "a", 480.0, c(40e3, 15e3), P_ONLY, 300.0)]);
    refuse(
        "no-load-below-minimum",
        &low,
        &preparation(
            Prefault::NoLoad,
            vec![load("l", LoadRepresentation::ConstantImpedanceAtPrefault)],
        ),
        &|e| matches!(e, AcNetError::ConstantPowerBelowMinimumVoltage { element, .. } if element == "l"),
    );
    let got = with_cx(&gate, |cx| {
        prepare_fault(
            &b1(vec![]),
            &preparation(Prefault::Solved(CONTROLS), vec![]),
            cx,
        )
    });
    verdict(
        "refuse/cancelled",
        got.err() == Some(AcNetError::Cancelled),
        "cancelled before the prefault solve",
    );
}

#[test]
fn declarations_are_refused_typed() {
    let spec = b1(vec![zip("l", "a", 277.0, c(40e3, 15e3), P_ONLY, 100.0)]);
    refuse(
        "undeclared-load",
        &spec,
        &preparation(Prefault::Solved(CONTROLS), vec![]),
        &missing("fault_representation", "l"),
    );
    let with_load = |l: LoadFaultModel| {
        preparation(
            Prefault::NoLoad,
            vec![load("l", LoadRepresentation::Omitted), l],
        )
    };
    refuse(
        "unknown-element",
        &spec,
        &with_load(load("nope", LoadRepresentation::Omitted)),
        &bad("nope"),
    );
    refuse(
        "not-a-zip-load",
        &spec,
        &with_load(load("x", LoadRepresentation::Omitted)),
        &bad("x"),
    );
    refuse(
        "declared-twice",
        &spec,
        &with_load(load("l", LoadRepresentation::Kept)),
        &bad("l"),
    );
    refuse(
        "load-and-motor",
        &b1(vec![]),
        &preparation(
            Prefault::NoLoad,
            vec![load("m", LoadRepresentation::Omitted)],
        ),
        &bad("m"),
    );
    for (name, z) in [
        ("zero", C64::ZERO),
        ("nan", c(f64::NAN, 0.1)),
        ("negative-r", c(-0.001, 0.02)),
    ] {
        refuse(
            &format!("motor-z-{name}"),
            &b1(vec![]),
            &FaultPreparation {
                motors: vec![MotorFaultModel {
                    element: "m".into(),
                    z_subtransient_ohm: z,
                }],
                ..preparation(Prefault::NoLoad, vec![])
            },
            &bad("m"),
        );
    }
}

#[test]
fn records_are_labelled_without_claim_words() {
    let spec = b1(vec![zip("l", "a", 277.0, c(40e3, 15e3), P_ONLY, 100.0)]);
    let mut texts = Vec::new();
    for representation in [
        LoadRepresentation::ConstantImpedanceAtPrefault,
        LoadRepresentation::Omitted,
        LoadRepresentation::Kept,
    ] {
        let p = prepare(
            &spec,
            &preparation(Prefault::Solved(CONTROLS), vec![load("l", representation)]),
        )
        .expect("prepared");
        texts.extend(p.elements.iter().map(|e| e.justification.to_string()));
    }
    texts.push(
        AcNetError::OutsideCompensationDomain {
            elements: vec!["l".into()],
        }
        .to_string(),
    );
    texts.push(
        AcNetError::BadFaultPreparation {
            element: "l".into(),
            reason: "declared more than once",
        }
        .to_string(),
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
        found.is_empty() && texts.len() == 14,
        &format!("{found:?} of {}", texts.len()),
    );
}
