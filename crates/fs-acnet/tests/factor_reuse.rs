//! fs-acnet factor reuse (FE B-W1-ACNET-13 slice 4, GO (f); plan §6.3.1
//! [R04] "factor-reuse invalidation"). A factor is reused for a presented
//! network only when that network assembles to exactly the values it
//! factored ([`FactoredNetwork::reuse_for`]); otherwise the call is
//! refused with `FactoredValuesMismatch` naming the first difference. On
//! App. B.1's phase a (277 V behind the 2,000 kVA unit's 5.75 %) feeding a
//! 30 m two-conductor copper segment:
//! - the same network, cloned or rebuilt from the same inputs, reuses the
//!   factor, and a fault from it is bitwise the fault from a fresh factor;
//! - the segment's resistivity at 90 °C instead of 20 °C (the pattern
//!   unchanged) is refused naming the segment, and the stale factor's
//!   fault current differs from a fresh one's;
//! - a coupled unit's tap, the frequency, a source's EMF, an impedance, a
//!   source's representation, a switch and an added element are each
//!   refused, typed; a reordered declaration is not a change (assembly
//!   takes elements in id order) and reuses the factor; a nonlinear network
//!   presented is refused as the assembly refuses it; cancellation. One
//!   JSONL verdict per case.
//!
//! No-claim boundary: equal assembled values mean every solve from the
//! factor is a solve of the presented network's matrix; nothing here
//! updates a factor (no Woodbury, no assembly reuse), and the 90 °C
//! resistivity is test input from the stated linear coefficient, not
//! material data.

use fs_acnet::line::{BundleConductor, segment_impedance};
use fs_acnet::{
    AcNetError, CoupledUnit, Element, ElementCurrents, ElementKind, FactoredNetwork, FaultBranch,
    FaultReport, LeakagePair, NetworkSpec, PhasorConvention, TestBase, ValueChange, Winding,
    factor,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

/// One JSONL verdict; the detail is written escaped.
fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/factor-reuse\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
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
                kernel_id: 4115,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        f(&cx)
    })
}

/// Annealed copper at 20 °C, ohm m.
const RHO_20: f64 = 1.724e-8;
/// Its linear temperature coefficient at 20 °C, per kelvin (test input).
const ALPHA_20: f64 = 0.003_93;
const LENGTH_M: f64 = 30.0;

/// The resistivity at `t_c` by the linear coefficient.
fn rho(t_c: f64) -> f64 {
    RHO_20 * ALPHA_20.mul_add(t_c - 20.0, 1.0)
}

/// The go-and-return segment, conductor `a` to `far` and `gnd` to `far_n`,
/// at resistivity `rho`, as an element.
fn segment(rho: f64, frequency_hz: f64) -> Element {
    let conductor = |u: f64| BundleConductor {
        position_m: [u, 0.0],
        radius_m: 6.5e-3,
        resistivity_ohm_m: rho,
        stranding: None,
    };
    segment_impedance(&[conductor(0.0), conductor(0.02)], LENGTH_M, frequency_hz)
        .expect("segment")
        .series_element(
            "seg",
            vec!["a".into(), "gnd".into()],
            vec!["far".into(), "far_n".into()],
        )
        .expect("element")
}

/// The inputs a feeder network is built from.
#[derive(Clone, Copy)]
struct Feeder {
    frequency_hz: f64,
    emf: C64,
    z_t: C64,
    t_c: f64,
}

const BASE: Feeder = Feeder {
    frequency_hz: 60.0,
    emf: c(277.128_129_211_020_4, 0.0),
    z_t: c(0.0, 0.0575 * 480.0 * 480.0 / 2.0e6),
    t_c: 20.0,
};

/// The feeder from `f`, with an open switch at the far end and `extra`.
fn feeder(f: Feeder, extra: Vec<Element>) -> NetworkSpec {
    let mut elements = vec![
        el(
            "v",
            ElementKind::IdealSource {
                pos: "s".into(),
                neg: "gnd".into(),
                emf: f.emf,
            },
        ),
        imp("x", "s", "a", f.z_t),
        segment(rho(f.t_c), f.frequency_hz),
        imp("load", "far", "far_n", c(2.0, 0.5)),
        el(
            "sw",
            ElementKind::Switch {
                a: "far".into(),
                b: "far_n".into(),
                closed: false,
            },
        ),
    ];
    elements.extend(extra);
    NetworkSpec {
        frequency_hz: f.frequency_hz,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: ["gnd", "s", "a", "far", "far_n"].map(String::from).to_vec(),
        elements,
    }
}

fn factored(spec: &NetworkSpec) -> FactoredNetwork {
    with_cx(&CancelGate::new(), |cx| factor(spec, cx)).expect("factor")
}

fn reuse(f: &FactoredNetwork, spec: &NetworkSpec) -> Result<(), AcNetError> {
    with_cx(&CancelGate::new(), |cx| f.reuse_for(spec, cx).map(|_| ()))
}

/// A bolted fault across the far end.
fn far_fault(f: &FactoredNetwork) -> FaultReport {
    let branch = FaultBranch {
        id: "f".into(),
        from: "far".into(),
        to: "far_n".into(),
        z_ohm: C64::ZERO,
    };
    with_cx(&CancelGate::new(), |cx| f.fault(&[branch], cx)).expect("fault")
}

fn fault_current(r: &FaultReport) -> C64 {
    match r.branches.first().map(|b| &b.currents) {
        Some(ElementCurrents::Computed(c)) => c[0],
        _ => c(f64::NAN, f64::NAN),
    }
}

fn refused(case: &str, got: Result<(), AcNetError>, want: &ValueChange) {
    match got {
        Err(AcNetError::FactoredValuesMismatch { change }) => {
            verdict(case, &change == want, &format!("{change:?}"));
        }
        other => verdict(case, false, &format!("{other:?}")),
    }
}

#[test]
fn the_same_network_reuses_its_factor() {
    let spec = feeder(BASE, vec![]);
    let f = factored(&spec);
    let clone = reuse(&f, &spec.clone());
    let rebuilt = reuse(&f, &feeder(BASE, vec![]));
    let fresh = fault_current(&far_fault(&factored(&feeder(BASE, vec![]))));
    let reused = fault_current(&far_fault(&f));
    verdict(
        "same/reused",
        clone.is_ok() && rebuilt.is_ok() && reused == fresh && reused.abs() > 1.0,
        &format!("clone {clone:?}, rebuilt {rebuilt:?}; I_F reused {reused:?}, fresh {fresh:?}"),
    );
}

#[test]
fn a_conductor_at_another_temperature_is_refused() {
    let f = factored(&feeder(BASE, vec![]));
    let hot = Feeder { t_c: 90.0, ..BASE };
    let hot_spec = feeder(hot, vec![]);
    refused(
        "temperature/refused",
        reuse(&f, &hot_spec),
        &ValueChange::Element { id: "seg".into() },
    );
    // What the refusal prevents: the stale factor's fault is not the hot
    // network's.
    let stale = fault_current(&far_fault(&f));
    let fresh = fault_current(&far_fault(&factored(&hot_spec)));
    verdict(
        "temperature/stale-differs",
        (stale - fresh).abs() > 1e-3 * fresh.abs() && fresh.abs() < stale.abs(),
        &format!(
            "rho 20 C {} ohm m, 90 C {} ohm m; I_F stale {} A, fresh {} A",
            rho(20.0),
            rho(90.0),
            stale.abs(),
            fresh.abs()
        ),
    );
}

#[test]
fn each_other_change_is_refused_typed() {
    let f = factored(&feeder(BASE, vec![]));
    // The segment's reactance moves with the frequency too; the frequency
    // is named first.
    refused(
        "frequency",
        reuse(
            &f,
            &feeder(
                Feeder {
                    frequency_hz: 50.0,
                    ..BASE
                },
                vec![],
            ),
        ),
        &ValueChange::Frequency {
            factored_hz: 60.0,
            presented_hz: 50.0,
        },
    );
    refused(
        "source-emf",
        reuse(
            &f,
            &feeder(
                Feeder {
                    emf: c(270.0, 0.0),
                    ..BASE
                },
                vec![],
            ),
        ),
        &ValueChange::Element { id: "v".into() },
    );
    refused(
        "impedance",
        reuse(
            &f,
            &feeder(
                Feeder {
                    z_t: c(0.001, 0.0662),
                    ..BASE
                },
                vec![],
            ),
        ),
        &ValueChange::Element { id: "x".into() },
    );
    let mut thevenin = feeder(BASE, vec![]);
    thevenin.elements[0] = el(
        "v",
        ElementKind::TheveninSource {
            pos: "s".into(),
            neg: "gnd".into(),
            emf: BASE.emf,
            z: c(0.0, 1e-4),
        },
    );
    refused(
        "source-representation",
        reuse(&f, &thevenin),
        &ValueChange::Structure,
    );
    let mut closed = feeder(BASE, vec![]);
    closed.elements[4] = el(
        "sw",
        ElementKind::Switch {
            a: "far".into(),
            b: "far_n".into(),
            closed: true,
        },
    );
    refused("switch-closed", reuse(&f, &closed), &ValueChange::Structure);
    refused(
        "element-added",
        reuse(
            &f,
            &feeder(BASE, vec![imp("cap", "a", "gnd", c(0.0, -50.0))]),
        ),
        &ValueChange::Structure,
    );
}

#[test]
fn declaration_order_is_not_a_change() {
    // Assembly takes the elements in id order, so a reordered declaration
    // assembles to the factored values and reuses the factor.
    let f = factored(&feeder(BASE, vec![]));
    let mut reordered = feeder(BASE, vec![]);
    reordered.elements.swap(1, 3);
    let got = reuse(&f, &reordered);
    let fresh = fault_current(&far_fault(&factored(&reordered)));
    let reused = fault_current(&far_fault(&f));
    verdict(
        "element-order/reused",
        got.is_ok() && reused == fresh,
        &format!("{got:?}; I_F reused {reused:?}, fresh {fresh:?}"),
    );
}

/// A 25 kVA 7,200/240 V unit at 2 % (X/R 3), its X winding at `tap` with
/// its pair stated at that tap.
fn unit_network(tap: f64) -> NetworkSpec {
    let r = 2.0 / 10.0_f64.sqrt();
    let unit = CoupledUnit {
        s_rated_va: 25_000.0,
        windings: vec![
            Winding {
                id: "H".into(),
                pos: "H1".into(),
                neg: "gnd".into(),
                v_rated_v: 7_200.0,
                tap: 1.0,
            },
            Winding {
                id: "X".into(),
                pos: "X1".into(),
                neg: "gnd".into(),
                v_rated_v: 240.0,
                tap,
            },
        ],
        leakage: vec![LeakagePair {
            windings: ["H".into(), "X".into()],
            r_pct: r,
            x_pct: 3.0 * r,
            base: TestBase {
                s_va: 25_000.0,
                taps: [1.0, tap],
                reference_temperature_c: 85.0,
            },
        }],
        magnetizing: None,
    };
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: ["gnd", "H1", "X1"].map(String::from).to_vec(),
        elements: vec![
            el(
                "utility",
                ElementKind::IdealSource {
                    pos: "H1".into(),
                    neg: "gnd".into(),
                    emf: c(7_200.0, 0.0),
                },
            ),
            el("t1", ElementKind::CoupledUnit(unit)),
            imp("load", "X1", "gnd", c(2.0, 0.5)),
        ],
    }
}

#[test]
fn a_tap_change_is_refused() {
    let f = factored(&unit_network(1.0));
    let same = reuse(&f, &unit_network(1.0));
    verdict("tap/same", same.is_ok(), &format!("{same:?}"));
    refused(
        "tap/changed",
        reuse(&f, &unit_network(1.025)),
        &ValueChange::Element { id: "t1".into() },
    );
}

#[test]
fn assembly_refusals_and_cancellation_pass_through() {
    let f = factored(&feeder(BASE, vec![]));
    let zip = el(
        "zip",
        ElementKind::ZipLoad {
            a: "a".into(),
            b: "gnd".into(),
            v_ref_v: 277.0,
            s_ref_va: c(10e3, 2e3),
            zip_p: [0.0, 0.0, 1.0],
            zip_q: [0.0, 0.0, 1.0],
            v_min_v: 100.0,
        },
    );
    let got = reuse(&f, &feeder(BASE, vec![zip]));
    verdict(
        "refuse/nonlinear-presented",
        matches!(&got, Err(AcNetError::NonlinearElement { element }) if element == "zip"),
        &format!("{got:?}"),
    );
    let gate = CancelGate::new();
    gate.request();
    let spec = feeder(BASE, vec![]);
    let got = with_cx(&gate, |cx| f.reuse_for(&spec, cx).map(|_| ()));
    verdict(
        "refuse/cancelled",
        got == Err(AcNetError::Cancelled),
        &format!("{got:?}"),
    );
    let texts: Vec<String> = [
        ValueChange::Frequency {
            factored_hz: 60.0,
            presented_hz: 50.0,
        },
        ValueChange::Structure,
        ValueChange::Element { id: "seg".into() },
    ]
    .into_iter()
    .map(|change| AcNetError::FactoredValuesMismatch { change }.to_string())
    .collect();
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
        found.is_empty() && texts.iter().all(|t| t.contains("new factor")),
        &format!("{found:?} of {texts:?}"),
    );
}
