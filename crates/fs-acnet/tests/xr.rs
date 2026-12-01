//! fs-acnet X/R at a driving point, both ways (B-W1-ACNET-06 slice 2). One
//! JSONL verdict per case.
//! - App. B.16's two branches: complex Thevenin X/R 0.588908 and
//!   separate-R/X 22/21.
//! - Closed forms where both definitions agree: one path, a coupled
//!   two-conductor loop and a network whose elements share one X/R.
//! - Line shunt admittance enters the complex X/R and not the separate one.
//! - Metamorphic relations: bitwise under `Z x 2^k`, element order, the
//!   driving point's two orders and against the reference.
//! - Every undefined case named as the approved rule names it, with the
//!   first responsible element in sorted id order.
//! - ZIP loads and cancellation, and no text says `unverified` or uses
//!   L-5's claim words.
//!
//! No-claim boundary: ratios of one linear network's impedances at its one
//! frequency. Neither says which definition a procedure needs, nor any
//! peak, decrement or device duty.

use fs_acnet::{
    AcNetError, COMPLEX_THEVENIN_DOMAIN, ComplexXrUndefined, DrivingPoint, DrivingPointXr, Element,
    ElementKind, NetworkSpec, PhasorConvention, SEPARATE_RX_DOMAIN, SeparateRx,
    SeparateRxUndefined, SplitCause, SplitCulprit, SplitPart, x_over_r,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

/// One JSONL verdict; the detail is written escaped.
fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/xr\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 7,
                kernel_id: 4116,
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
    el(
        id,
        ElementKind::Impedance {
            a: a.into(),
            b: b.into(),
            z,
        },
    )
}

fn source(id: &str, pos: &str) -> Element {
    el(
        id,
        ElementKind::IdealSource {
            pos: pos.into(),
            neg: "gnd".into(),
            emf: c(1.0, 0.0),
        },
    )
}

fn spec(nodes: &[&str], elements: Vec<Element>) -> NetworkSpec {
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: nodes.iter().map(|n| (*n).to_string()).collect(),
        elements,
    }
}

fn at(node: &str) -> DrivingPoint {
    DrivingPoint::ToReference(node.into())
}

fn xr(s: &NetworkSpec, dp: &DrivingPoint) -> Result<DrivingPointXr, AcNetError> {
    with_cx(&CancelGate::new(), |cx| x_over_r(s, dp, cx))
}

/// Both ratios of a result that must have them, or a failing verdict.
fn both(case: &str, r: &DrivingPointXr) -> (f64, SeparateRx) {
    if let (Ok(complex), Ok(separate)) = (&r.complex_thevenin, &r.separate_rx) {
        (*complex, separate.clone())
    } else {
        verdict(case, false, &format!("a ratio is not computed: {r:?}"));
        unreachable!("a failing verdict panics")
    }
}

fn rel(x: f64, y: f64) -> f64 {
    (x - y).abs() / x.abs().max(y.abs())
}

const Z1: C64 = c(1.0, 0.1);
const Z2: C64 = c(0.1, 2.0);

/// App. B.16: two in-phase ideal sources feed node `f` through `Z1` and
/// `Z2`.
fn b16() -> NetworkSpec {
    spec(
        &["gnd", "s1", "s2", "f"],
        vec![
            source("e1", "s1"),
            source("e2", "s2"),
            imp("z1", "s1", "f", Z1),
            imp("z2", "s2", "f", Z2),
        ],
    )
}

#[test]
fn app_b16_both_ways() {
    let r = xr(&b16(), &at("f")).unwrap();
    // Independent of the nodal solve: Z1 Z2 / (Z1 + Z2).
    let zeq = Z1 * Z2 / (Z1 + Z2);
    let (complex, s) = both("b16/computed", &r);
    let pass = (r.z_ohm - zeq).abs() <= 1e-14
        && (r.z_ohm.re - 0.731_494_662).abs() <= 5e-10
        && (r.z_ohm.im - 0.430_782_918).abs() <= 5e-10
        && rel(complex, zeq.im / zeq.re) <= 1e-14
        && (complex - 0.588_908).abs() <= 5e-7;
    verdict(
        "b16/complex-thevenin",
        pass,
        &format!(
            "Z {:?} vs Z1 Z2 / (Z1 + Z2) {zeq:?}; X/R {complex} vs {} (B.16: 0.588908)",
            r.z_ohm,
            zeq.im / zeq.re
        ),
    );
    // R_sep = 1 || 0.1 = 1/11, X_sep = 0.1 || 2 = 2/21.
    let pass = rel(s.r_sep_ohm, 1.0 / 11.0) <= 1e-14
        && rel(s.x_sep_ohm, 2.0 / 21.0) <= 1e-14
        && rel(s.x_over_r, 22.0 / 21.0) <= 1e-14
        && s.shorted_in_r_network.is_empty()
        && s.shorted_in_x_network.is_empty();
    verdict(
        "b16/separate-rx",
        pass,
        &format!(
            "R_sep {} vs 1/11; X_sep {} vs 2/21; X/R {} vs 22/21 = {}; shorted {:?} {:?}",
            s.r_sep_ohm,
            s.x_sep_ohm,
            s.x_over_r,
            22.0 / 21.0,
            s.shorted_in_r_network,
            s.shorted_in_x_network
        ),
    );
}

/// A feeder to `u`, a line on to `f`, and at `u` two resistive loads
/// (declared `m_load` first) and a shunt reactor.
fn shorted_upstream() -> NetworkSpec {
    spec(
        &["gnd", "s", "u", "f"],
        vec![
            source("e", "s"),
            imp("feed", "s", "u", c(0.1, 0.5)),
            imp("line", "u", "f", c(0.05, 0.2)),
            imp("m_load", "u", "gnd", c(5.0, 0.0)),
            imp("c_load", "u", "gnd", c(3.0, 0.0)),
            imp("a_reactor", "u", "gnd", c(0.0, 8.0)),
        ],
    )
}

#[test]
fn separate_rx_lists_the_elements_it_shorted() {
    // The definition shorts a zeroed part wherever it is: here the reactor
    // shorts `u` in the resistance network and both loads short it in the
    // reactance network, which leaves only the line, R 0.05 and X 0.2.
    let r = xr(&shorted_upstream(), &at("f")).unwrap();
    let (_, s) = both("shorted/upstream-computed", &r);
    let pass = rel(s.r_sep_ohm, 0.05) <= 1e-14
        && rel(s.x_sep_ohm, 0.2) <= 1e-14
        && s.shorted_in_r_network == ["a_reactor"]
        && s.shorted_in_x_network == ["c_load", "m_load"];
    verdict("shorted/upstream-lists-sorted", pass, &format!("{s:?}"));
    let mut reversed = shorted_upstream();
    reversed.elements.reverse();
    verdict(
        "shorted/declared-order-irrelevant",
        xr(&reversed, &at("f")).unwrap() == r,
        &format!("{:?}", xr(&reversed, &at("f"))),
    );
    let (_, plain) = both(
        "shorted/one-path-computed",
        &xr(&one_path(None), &at("f")).unwrap(),
    );
    verdict(
        "shorted/none-when-nothing-is-zeroed",
        plain.shorted_in_r_network.is_empty() && plain.shorted_in_x_network.is_empty(),
        &format!("{plain:?}"),
    );
}

fn series(id: &str, from: &[&str], to: &[&str], z: Vec<C64>, shunt: Option<Vec<C64>>) -> Element {
    el(
        id,
        ElementKind::Series {
            from: from.iter().map(|n| (*n).to_string()).collect(),
            to: to.iter().map(|n| (*n).to_string()).collect(),
            z,
            shunt_half: shunt,
        },
    )
}

/// A Thevenin source and one series branch: both definitions are
/// `(X_s + X_l) / (R_s + R_l)`.
fn one_path(shunt: Option<Vec<C64>>) -> NetworkSpec {
    spec(
        &["gnd", "s", "f"],
        vec![
            el(
                "src",
                ElementKind::TheveninSource {
                    pos: "s".into(),
                    neg: "gnd".into(),
                    emf: c(277.0, 0.0),
                    z: c(0.01, 0.05),
                },
            ),
            series("line", &["s"], &["f"], vec![c(0.1, 0.08)], shunt),
        ],
    )
}

/// Two coupled conductors from the reference to `a` and `b`.
fn loop_pair() -> NetworkSpec {
    let m = c(0.05, 0.3);
    spec(
        &["gnd", "a", "b"],
        vec![series(
            "pair",
            &["gnd", "gnd"],
            &["a", "b"],
            vec![c(0.2, 0.5), m, m, c(0.25, 0.55)],
            None,
        )],
    )
}

/// A meshed network: a Thevenin source, a bridge, a coupled pair, two
/// loads and a current source (open for X/R), each impedance
/// `xr_of(r, x)` from its base `(r, x)`.
fn mesh(xr_of: impl Fn(f64, f64) -> C64) -> NetworkSpec {
    spec(
        &["gnd", "s", "a", "b", "f", "g"],
        vec![
            el(
                "src",
                ElementKind::TheveninSource {
                    pos: "s".into(),
                    neg: "gnd".into(),
                    emf: c(480.0, 0.0),
                    z: xr_of(0.02, 0.1),
                },
            ),
            imp("sa", "s", "a", xr_of(0.05, 0.2)),
            imp("sb", "s", "b", xr_of(0.08, 0.15)),
            imp("ab", "a", "b", xr_of(0.3, 0.1)),
            series(
                "feeder",
                &["a", "b"],
                &["f", "g"],
                vec![
                    xr_of(0.04, 0.12),
                    xr_of(0.01, 0.05),
                    xr_of(0.01, 0.05),
                    xr_of(0.06, 0.09),
                ],
                None,
            ),
            imp("load", "f", "gnd", xr_of(5.0, 2.0)),
            imp("tie", "g", "gnd", xr_of(4.0, 1.0)),
            el(
                "inj",
                ElementKind::CurrentSource {
                    from: "a".into(),
                    to: "gnd".into(),
                    current: c(3.0, -1.0),
                },
            ),
        ],
    )
}

#[test]
fn closed_forms_where_both_definitions_agree() {
    let r = xr(&one_path(None), &at("f")).unwrap();
    let (complex, s) = both("closed-form/one-path", &r);
    let pass = rel(complex, 0.13 / 0.11) <= 1e-14
        && rel(s.r_sep_ohm, 0.11) <= 1e-14
        && rel(s.x_sep_ohm, 0.13) <= 1e-14
        && rel(s.x_over_r, 0.13 / 0.11) <= 1e-14;
    verdict(
        "closed-form/one-path",
        pass,
        &format!("{:?} and {s:?} vs 0.13/0.11", r.complex_thevenin),
    );
    // Z_loop = Z11 + Z22 - Z12 - Z21 = 0.35 + j0.45 between a and b.
    let r = xr(&loop_pair(), &DrivingPoint::Between("a".into(), "b".into())).unwrap();
    let (complex, s) = both("closed-form/coupled-loop", &r);
    let pass = (r.z_ohm - c(0.35, 0.45)).abs() <= 1e-14
        && rel(complex, 9.0 / 7.0) <= 1e-14
        && rel(s.r_sep_ohm, 0.35) <= 1e-14
        && rel(s.x_sep_ohm, 0.45) <= 1e-14
        && rel(s.x_over_r, 9.0 / 7.0) <= 1e-14;
    verdict(
        "closed-form/coupled-loop",
        pass,
        &format!(
            "Z {:?} vs 0.35 + j0.45; {:?} and {s:?} vs 9/7",
            r.z_ohm, r.complex_thevenin
        ),
    );
    // Every element R (1 + 3 j): one X/R, so both definitions are 3.
    let uniform = mesh(|r, _| c(r, 3.0 * r));
    for node in ["f", "g", "a"] {
        let r = xr(&uniform, &at(node)).unwrap();
        let (complex, s) = both(&format!("closed-form/uniform-x-over-r/{node}"), &r);
        let pass = rel(complex, 3.0) <= 1e-13 && rel(s.x_over_r, 3.0) <= 1e-13;
        verdict(
            &format!("closed-form/uniform-x-over-r/{node}"),
            pass,
            &format!("complex {:?}, separate {}", r.complex_thevenin, s.x_over_r),
        );
    }
}

#[test]
fn shunt_admittance_enters_only_the_complex_ratio() {
    let shunt = Some(vec![c(0.0, 0.4)]);
    let with = xr(&one_path(shunt), &at("f")).unwrap();
    let without = xr(&one_path(None), &at("f")).unwrap();
    let pass = with.separate_rx == without.separate_rx
        && with.z_ohm != without.z_ohm
        && with.complex_thevenin != without.complex_thevenin;
    verdict(
        "shunt-half/excluded-from-separate",
        pass,
        &format!(
            "separate {:?} vs {:?}; complex {:?} vs {:?}",
            with.separate_rx, without.separate_rx, with.complex_thevenin, without.complex_thevenin
        ),
    );
    verdict(
        "shunt-half/domains-say-so",
        COMPLEX_THEVENIN_DOMAIN
            .contains("shunt admittance (line shunt_half, coupled-unit magnetizing) included")
            && SEPARATE_RX_DOMAIN
                .contains("shunt admittance (line shunt_half, coupled-unit magnetizing) excluded"),
        &format!("{COMPLEX_THEVENIN_DOMAIN} | {SEPARATE_RX_DOMAIN}"),
    );
}

fn scaled(s: &NetworkSpec, k: f64) -> NetworkSpec {
    let mut out = s.clone();
    for e in &mut out.elements {
        match &mut e.kind {
            ElementKind::Impedance { z, .. } | ElementKind::TheveninSource { z, .. } => {
                *z = z.scale(k);
            }
            ElementKind::Series { z, shunt_half, .. } => {
                for v in z.iter_mut() {
                    *v = v.scale(k);
                }
                for y in shunt_half.iter_mut().flatten() {
                    *y = y.scale(1.0 / k);
                }
            }
            _ => {}
        }
    }
    out
}

#[test]
fn exact_transformations_change_the_result_bitwise() {
    let base = mesh(c);
    for node in ["f", "g", "b"] {
        let r = xr(&base, &at(node)).unwrap();
        let (_, s) = both(&format!("bitwise/{node}/computed"), &r);
        for e in [-20, -1, 1, 20] {
            let k = 2f64.powi(e);
            let q = xr(&scaled(&base, k), &at(node)).unwrap();
            let (_, t) = both(&format!("bitwise/{node}/z-x2^{e}"), &q);
            let pass = q.z_ohm == r.z_ohm.scale(k)
                && q.complex_thevenin == r.complex_thevenin
                && t.r_sep_ohm.to_bits() == (s.r_sep_ohm * k).to_bits()
                && t.x_sep_ohm.to_bits() == (s.x_sep_ohm * k).to_bits()
                && t.x_over_r.to_bits() == s.x_over_r.to_bits();
            verdict(&format!("bitwise/{node}/z-x2^{e}"), pass, &format!("{q:?}"));
        }
        let mut reversed = base.clone();
        reversed.elements.reverse();
        verdict(
            &format!("bitwise/{node}/element-order"),
            xr(&reversed, &at(node)).unwrap() == r,
            "",
        );
    }
    let ab = xr(&base, &DrivingPoint::Between("f".into(), "g".into())).unwrap();
    let ba = xr(&base, &DrivingPoint::Between("g".into(), "f".into())).unwrap();
    verdict(
        "bitwise/between-either-order",
        ab.z_ohm == ba.z_ohm
            && ab.complex_thevenin == ba.complex_thevenin
            && ab.separate_rx == ba.separate_rx,
        &format!("{ab:?} vs {ba:?}"),
    );
    let to_ref = xr(&base, &at("f")).unwrap();
    let between = xr(&base, &DrivingPoint::Between("f".into(), "gnd".into())).unwrap();
    verdict(
        "bitwise/between-node-and-reference",
        to_ref.z_ohm == between.z_ohm
            && to_ref.complex_thevenin == between.complex_thevenin
            && to_ref.separate_rx == between.separate_rx,
        &format!("{to_ref:?} vs {between:?}"),
    );
}

fn undefined(part: SplitPart, cause: SplitCause, culprit: SplitCulprit) -> SeparateRxUndefined {
    SeparateRxUndefined {
        part,
        cause,
        culprit,
    }
}

fn named(id: &str) -> SplitCulprit {
    SplitCulprit::Element(id.into())
}

fn with(mut s: NetworkSpec, extra: Vec<Element>, nodes: &[&str]) -> NetworkSpec {
    s.elements.extend(extra);
    s.nodes.extend(nodes.iter().map(|n| (*n).to_string()));
    s
}

/// Name, network, driving point, and the separate-R/X refusal it must give.
type Undefined = (&'static str, NetworkSpec, DrivingPoint, SeparateRxUndefined);

/// A feeder to `p`, a pure-reactance tie `p`-`q` and a load at `q`.
fn tie() -> NetworkSpec {
    spec(
        &["gnd", "s", "p", "q"],
        vec![
            source("e", "s"),
            imp("feed", "s", "p", c(0.1, 0.2)),
            imp("tie", "p", "q", c(0.0, 0.3)),
            imp("load", "q", "gnd", c(2.0, 1.0)),
        ],
    )
}

/// A two-conductor branch `cable2` with matrix `z` from a source to two
/// loaded nodes.
fn pair(z: Vec<C64>) -> NetworkSpec {
    spec(
        &["gnd", "s", "a", "b"],
        vec![
            source("e", "s"),
            series("cable2", &["s", "s"], &["a", "b"], z, None),
            imp("la", "a", "gnd", c(1.0, 0.5)),
            imp("lb", "b", "gnd", c(1.0, 0.5)),
        ],
    )
}

fn undefined_cases() -> Vec<Undefined> {
    use SplitCause::{NotSeparable, ShortedAtDrivingPoint};
    use SplitPart::{Reactance, Resistance};
    let pure_x = c(0.0, 5.0);
    let pure_r = c(5.0, 0.0);
    vec![
        (
            "reactor-at-the-driving-point",
            with(b16(), vec![imp("x_shunt", "f", "gnd", pure_x)], &[]),
            at("f"),
            undefined(Resistance, ShortedAtDrivingPoint, named("x_shunt")),
        ),
        (
            "resistor-at-the-driving-point",
            with(b16(), vec![imp("r_shunt", "f", "gnd", pure_r)], &[]),
            at("f"),
            undefined(Reactance, ShortedAtDrivingPoint, named("r_shunt")),
        ),
        (
            "two-reactors-in-parallel",
            with(
                b16(),
                vec![imp("x1", "f", "gnd", pure_x), imp("x2", "f", "gnd", pure_x)],
                &[],
            ),
            at("f"),
            undefined(
                Resistance,
                ShortedAtDrivingPoint,
                SplitCulprit::DrivingPoint,
            ),
        ),
        (
            // Both are needed for the short; the first in sorted id order
            // is named, not the first declared.
            "two-reactors-in-series-sorted-order",
            with(
                b16(),
                vec![
                    imp("z_late", "f", "m", pure_x),
                    imp("a_early", "m", "gnd", pure_x),
                ],
                &["m"],
            ),
            at("f"),
            undefined(Resistance, ShortedAtDrivingPoint, named("a_early")),
        ),
        (
            "pure-reactance-tie-between-the-pair",
            tie(),
            DrivingPoint::Between("p".into(), "q".into()),
            undefined(Resistance, ShortedAtDrivingPoint, named("tie")),
        ),
        (
            "two-conductors-without-resistance",
            pair(vec![c(0.0, 0.5), c(0.0, 0.1), c(0.0, 0.1), c(0.0, 0.6)]),
            at("a"),
            undefined(Resistance, NotSeparable, named("cable2")),
        ),
        (
            "two-conductors-with-a-singular-resistance-matrix",
            pair(vec![c(1.0, 0.5), c(1.0, 0.1), c(1.0, 0.1), c(1.0, 0.6)]),
            at("a"),
            undefined(Resistance, NotSeparable, named("cable2")),
        ),
        (
            "source-without-resistance-at-its-terminal",
            spec(
                &["gnd", "s", "f"],
                vec![
                    el(
                        "src",
                        ElementKind::TheveninSource {
                            pos: "s".into(),
                            neg: "gnd".into(),
                            emf: c(1.0, 0.0),
                            z: c(0.0, 0.1),
                        },
                    ),
                    imp("line", "s", "f", c(0.1, 0.2)),
                    imp("load", "f", "gnd", c(1.0, 0.5)),
                ],
            ),
            at("s"),
            undefined(Resistance, ShortedAtDrivingPoint, named("src")),
        ),
    ]
}

#[test]
fn undefined_cases_name_the_first_responsible_element() {
    for (name, network, dp, want) in undefined_cases() {
        let r = xr(&network, &dp).unwrap();
        let pass = r.separate_rx.as_ref() == Err(&want) && r.complex_thevenin.is_ok();
        verdict(
            &format!("undefined/{name}"),
            pass,
            &format!(
                "{:?} vs {want:?}; complex {:?}",
                r.separate_rx, r.complex_thevenin
            ),
        );
    }
}

#[test]
fn undefined_cases_where_the_declared_network_decides() {
    // A bolted short at the driving point: neither ratio exists, and no
    // zeroed part is responsible.
    let bolted = with(
        b16(),
        vec![el(
            "bolt",
            ElementKind::IdealConnection {
                a: "f".into(),
                b: "gnd".into(),
            },
        )],
        &[],
    );
    let r = xr(&bolted, &at("f")).unwrap();
    let pass = r.complex_thevenin == Err(ComplexXrUndefined::ZeroResistance)
        && r.separate_rx
            == Err(undefined(
                SplitPart::Resistance,
                SplitCause::ShortedAtDrivingPoint,
                SplitCulprit::DrivingPoint,
            ));
    verdict("undefined/bolted-driving-point", pass, &format!("{r:?}"));
    // A lossless path: R_th is exactly zero, and the reactor is the short.
    let lossless = spec(
        &["gnd", "s", "f"],
        vec![source("e", "s"), imp("reactor", "s", "f", c(0.0, 0.5))],
    );
    let r = xr(&lossless, &at("f")).unwrap();
    let pass = r.complex_thevenin == Err(ComplexXrUndefined::ZeroResistance)
        && r.separate_rx
            == Err(undefined(
                SplitPart::Resistance,
                SplitCause::ShortedAtDrivingPoint,
                named("reactor"),
            ));
    verdict("undefined/lossless-path", pass, &format!("{r:?}"));
    // A resistor across an ideal source: the X network shorts the source,
    // and assembly refuses it.
    let across = spec(
        &["gnd", "s", "f"],
        vec![
            source("e", "s"),
            imp("r_across", "s", "gnd", c(10.0, 0.0)),
            imp("feed", "s", "f", c(0.1, 0.3)),
            imp("load", "f", "gnd", c(3.0, 1.0)),
        ],
    );
    let r = xr(&across, &at("f")).unwrap();
    let pass = r.complex_thevenin.is_ok()
        && matches!(
            &r.separate_rx,
            Err(SeparateRxUndefined {
                part: SplitPart::Reactance,
                cause: SplitCause::Refused(AcNetError::InconsistentIdealSource { .. }),
                culprit: SplitCulprit::Element(id),
            }) if id == "r_across"
        );
    verdict(
        "undefined/resistor-across-an-ideal-source",
        pass,
        &format!("{r:?}"),
    );
}

#[test]
fn zip_loads_unknown_nodes_and_cancellation_are_refused() {
    let zip = with(
        b16(),
        vec![el(
            "motor",
            ElementKind::ZipLoad {
                a: "f".into(),
                b: "gnd".into(),
                v_ref_v: 1.0,
                s_ref_va: c(0.1, 0.05),
                zip_p: [0.0, 0.0, 1.0],
                zip_q: [0.0, 0.0, 1.0],
                v_min_v: 0.1,
            },
        )],
        &[],
    );
    let out = xr(&zip, &at("f"));
    verdict(
        "refuse/zip-load",
        matches!(&out, Err(AcNetError::NonlinearElement { element }) if element == "motor"),
        &format!("{out:?}"),
    );
    let out = xr(&b16(), &at("nowhere"));
    verdict(
        "refuse/unknown-driving-point",
        matches!(&out, Err(AcNetError::UnknownTerminal { node }) if node == "nowhere"),
        &format!("{out:?}"),
    );
    let gate = CancelGate::new();
    gate.request();
    let out = with_cx(&gate, |cx| x_over_r(&mesh(c), &at("f"), cx));
    verdict(
        "refuse/cancelled",
        matches!(out, Err(AcNetError::Cancelled)),
        &format!("{out:?}"),
    );
}

const L5_WORDS: [&str; 6] = [
    "verified",
    "compliant",
    "certified",
    "guaranteed",
    "safe",
    "complete",
];

#[test]
fn no_text_says_unverified_or_uses_a_claim_word() {
    let mut texts = vec![
        COMPLEX_THEVENIN_DOMAIN.to_string(),
        SEPARATE_RX_DOMAIN.to_string(),
        format!("{:?}", xr(&b16(), &at("f"))),
    ];
    for (_, network, dp, _) in undefined_cases() {
        texts.push(format!("{:?}", xr(&network, &dp)));
    }
    let mut hits = Vec::new();
    let mut count = 0;
    for text in &texts {
        for t in text
            .split(|ch: char| !ch.is_ascii_alphanumeric())
            .filter(|t| !t.is_empty())
            .map(str::to_ascii_lowercase)
        {
            count += 1;
            if t == "unverified" || L5_WORDS.contains(&t.as_str()) {
                hits.push(t);
            }
        }
    }
    verdict(
        "words/domains-and-results",
        hits.is_empty() && count > 300,
        &format!("{} texts, {count} tokens; hits {hits:?}", texts.len()),
    );
}
