//! fs-acnet harmonic current injection, tier H0 (FE B-W1-HARM-01). O1: the
//! triplen neutral current of FE App. B.8, one source into a known impedance,
//! a triplen set held in a delta winding, and a motor's two slips at the 5th
//! and 7th against its circuit written again here. O3: App. B.8's two loads on
//! one phase (9.90 A) and its mixed references (14.0 A, which the wrong sign
//! of the displacement turns into 0 A), a load between two lines, and a
//! rotation of every source. O0: the two references' twins, and the four
//! normalizations. The bound for unknown angles is held against the largest
//! current over a grid of angles on a network that amplifies one. Refusals: a
//! resonance in the band, both voltage limits, a load with no harmonic model
//! and malformed studies. FE B-W1-HARM-02: a load in phase at the fundamental
//! keeps its power there and draws more current in all, and a fixed phasor and
//! a constant magnitude answer a turned source differently. One JSONL verdict
//! per case.
//!
//! No-claim boundary: prescribed currents on a linear network.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_6, TAU};

use fs_acnet::line::{BundleConductor, ProximityModel, segment_impedance_with};
use fs_acnet::{
    AcNetError, AngleReference, BackgroundVoltage, BankSide, Connection, CoreType, Element,
    ElementCurrents, ElementKind, HarmonicDomain, HarmonicDomainCause, HarmonicQuantity,
    HarmonicReport, HarmonicSpectrum, HarmonicStudy, InductionMotor, MagnitudeNormalization,
    NetworkReport, NetworkSpec, NonlinearControls, OrderCurrents, PassiveLoad, PassiveModel,
    PhasorConvention, SpectrumLine, TestBase, ThreePhaseBank, inject_harmonics,
    inject_harmonics_with_losses, solve, solve_nonlinear,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/harmonic\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn near(case: &str, found: f64, expected: f64, tolerance: f64) {
    verdict(
        case,
        (found - expected).abs() <= tolerance,
        &format!("found {found}, expected {expected} within {tolerance}"),
    );
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 0,
                kernel_id: 0x4a01,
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

fn polar(magnitude: f64, angle: f64) -> C64 {
    c(magnitude * angle.cos(), magnitude * angle.sin())
}

fn el(id: &str, kind: ElementKind) -> Element {
    Element {
        id: id.into(),
        kind,
    }
}

fn z(id: &str, a: &str, b: &str, z: C64) -> Element {
    let (a, b) = (a.into(), b.into());
    el(id, ElementKind::Impedance { a, b, z })
}

fn ideal(id: &str, pos: &str, emf: C64) -> Element {
    let (pos, neg) = (pos.into(), "gnd".into());
    el(id, ElementKind::IdealSource { pos, neg, emf })
}

fn thevenin(id: &str, pos: &str, emf: C64, z: C64) -> Element {
    let (pos, neg) = (pos.into(), "gnd".into());
    el(id, ElementKind::TheveninSource { pos, neg, emf, z })
}

fn network(nodes: &[&str], elements: Vec<Element>) -> NetworkSpec {
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: nodes.iter().map(|n| (*n).to_string()).collect(),
        elements,
    }
}

/// Amperes at the stated orders, with angles from `reference`.
fn spectrum(
    element: &str,
    reference: Option<AngleReference>,
    lines: &[(f64, f64, Option<f64>)],
) -> HarmonicSpectrum {
    HarmonicSpectrum {
        element: element.into(),
        reference,
        normalization: MagnitudeNormalization::AbsoluteAmperes,
        lines: lines
            .iter()
            .map(|&(order, magnitude, angle_rad)| SpectrumLine {
                order,
                magnitude,
                angle_rad,
            })
            .collect(),
    }
}

const VOLTAGE: Option<AngleReference> = Some(AngleReference::FundamentalVoltage);
const CURRENT: Option<AngleReference> = Some(AngleReference::FundamentalCurrent);

/// Limits that a case about something else does not meet.
const WIDE: HarmonicDomain = HarmonicDomain {
    thd_v_max: 10.0,
    individual_v_max: 10.0,
    band_orders: 0.25,
    band_samples: 9,
    nonlinear_share_screen: None,
};

fn study(spectra: Vec<HarmonicSpectrum>) -> HarmonicStudy {
    HarmonicStudy {
        spectra,
        passive: Vec::new(),
        background: Vec::new(),
        domain: WIDE,
    }
}

/// The study on a linear network's steady state.
fn run(spec: &NetworkSpec, study: &HarmonicStudy) -> Result<HarmonicReport, AcNetError> {
    with_cx(|cx| {
        let fundamental = solve(spec, cx)?;
        inject_harmonics(spec, &fundamental, study, &|_, _| Ok(None), cx)
    })
}

fn at(report: &HarmonicReport, order: f64, id: &str, terminal: usize) -> HarmonicQuantity {
    let o = report
        .orders
        .iter()
        .find(|o| (o.order - order).abs() < 1e-12)
        .expect("the order");
    let (_, currents) = o.elements.iter().find(|(e, _)| e == id).expect("element");
    match currents {
        OrderCurrents::Computed(c) => c[terminal],
        OrderCurrents::Indeterminate(why) => panic!("{id}: {why:?}"),
    }
}

fn phasor(q: HarmonicQuantity) -> C64 {
    match q {
        HarmonicQuantity::Phasor(z) => z,
        HarmonicQuantity::Bound(b) => panic!("a bound, {b}"),
    }
}

const PHASES: [&str; 3] = ["a", "b", "c"];

/// Three equal loads of 10 A on 120 V phases that share a neutral of
/// `neutral_ohm`, as FE App. B.8 states them.
fn shared_neutral(neutral_ohm: C64) -> NetworkSpec {
    let mut elements = vec![z("neutral", "n", "gnd", neutral_ohm)];
    for (k, phase) in PHASES.iter().enumerate() {
        let emf = polar(120.0, -(k as f64) * TAU / 3.0);
        elements.push(ideal(&format!("v{phase}"), &format!("s{phase}"), emf));
        elements.push(z(
            &format!("line-{phase}"),
            &format!("s{phase}"),
            phase,
            c(0.05, 0.02),
        ));
        elements.push(z(&format!("load-{phase}"), phase, "n", c(11.95, -0.02)));
    }
    network(&["gnd", "n", "sa", "sb", "sc", "a", "b", "c"], elements)
}

#[test]
fn a_shared_neutral_carries_three_times_the_third_harmonic() {
    let spec = shared_neutral(c(0.05, 0.02));
    let loads = PHASES.map(|p| spectrum(&format!("load-{p}"), VOLTAGE, &[(3.0, 7.0, Some(0.0))]));
    let r = run(&spec, &study(loads.to_vec())).expect("solves");
    near(
        "b8/neutral-third",
        at(&r, 3.0, "neutral", 0).magnitude(),
        21.0,
        1e-9,
    );
    let rms = |id: &str| {
        let t = r.totals.iter().find(|t| t.id == id).expect("totals");
        t.terminals.as_ref().expect("computed")[0]
    };
    near(
        "b8/neutral-fundamental",
        rms("neutral").fundamental_a,
        0.0,
        1e-9,
    );
    near("b8/neutral-rms", rms("neutral").rms_a, 21.0, 1e-9);
    near("b8/phase-rms", rms("line-a").rms_a, 149f64.sqrt(), 1e-9);
    verdict(
        "b8/phasors",
        !rms("neutral").bound && !at(&r, 3.0, "neutral", 0).is_bound(),
        "every angle is stated",
    );
    // The 5th of the same loads returns through the other phases.
    let loads = PHASES.map(|p| spectrum(&format!("load-{p}"), VOLTAGE, &[(5.0, 7.0, Some(0.0))]));
    let r = run(&spec, &study(loads.to_vec())).expect("solves");
    near(
        "b8/neutral-fifth",
        at(&r, 5.0, "neutral", 0).magnitude(),
        0.0,
        1e-9,
    );
    // Without its angles the 5th could add up like the 3rd: 21 A is the bound.
    let loads = PHASES.map(|p| spectrum(&format!("load-{p}"), None, &[(5.0, 7.0, Some(0.0))]));
    let r = run(&spec, &study(loads.to_vec())).expect("solves");
    let q = at(&r, 5.0, "neutral", 0);
    near("b8/neutral-fifth-unreferenced", q.magnitude(), 21.0, 1e-9);
    verdict(
        "b8/neutral-fifth-is-a-bound",
        q.is_bound(),
        "no angle reference",
    );
}

/// Two loads on one 120 V phase: 10 A in phase, and 10 A lagging by 30°.
fn one_phase() -> NetworkSpec {
    network(
        &["gnd", "s", "a"],
        vec![
            ideal("v", "s", c(120.0, 0.0)),
            el(
                "feeder",
                ElementKind::IdealConnection {
                    a: "s".into(),
                    b: "a".into(),
                },
            ),
            z("p", "a", "gnd", c(12.0, 0.0)),
            z("q", "a", "gnd", polar(12.0, FRAC_PI_6)),
        ],
    )
}

fn feeder_third(p: HarmonicSpectrum, q: HarmonicSpectrum) -> f64 {
    let r = run(&one_phase(), &study(vec![p, q])).expect("solves");
    at(&r, 3.0, "feeder", 0).magnitude()
}

#[test]
fn each_spectrum_is_turned_by_its_own_reference() {
    let line = |angle: f64| [(3.0, 7.0, Some(angle))];
    let both = |r| feeder_third(spectrum("p", r, &line(0.0)), spectrum("q", r, &line(0.0)));
    near("two-loads/current", both(CURRENT), 98f64.sqrt(), 1e-9);
    near("two-loads/voltage", both(VOLTAGE), 14.0, 1e-9);
    // The lagging load sits at -90°. The opposite sign of the displacement
    // would put it at +90° and cancel the other.
    let mixed = |angle| {
        feeder_third(
            spectrum("p", VOLTAGE, &line(angle)),
            spectrum("q", CURRENT, &line(0.0)),
        )
    };
    near("mixed/right-sign", mixed(-FRAC_PI_2), 14.0, 1e-9);
    near("mixed/planted-wrong-sign", mixed(FRAC_PI_2), 0.0, 1e-9);
    // A current-referenced spectrum and its twin converted by hand.
    for (id, lag) in [("p", 0.0), ("q", FRAC_PI_6)] {
        let injected = |s| {
            let r = run(
                &one_phase(),
                &study(vec![
                    s,
                    spectrum(if id == "p" { "q" } else { "p" }, None, &[]),
                ]),
            );
            phasor(at(&r.expect("solves"), 3.0, id, 0))
        };
        let of_current = injected(spectrum(id, CURRENT, &line(0.4)));
        let of_voltage = injected(spectrum(id, VOLTAGE, &line(0.4 - 3.0 * lag)));
        near(
            &format!("twin/{id}"),
            (of_current - of_voltage).abs(),
            0.0,
            1e-9,
        );
        near(
            &format!("twin/{id}/hand"),
            (of_current - polar(7.0, 0.4 - 3.0 * lag)).abs(),
            0.0,
            1e-9,
        );
    }
}

#[test]
fn a_load_between_two_lines_is_referenced_to_its_own_voltage() {
    let mut spec = shared_neutral(c(0.05, 0.02));
    spec.elements.push(z("ab", "sa", "sb", c(20.0, 0.0)));
    let mut spectra: Vec<_> = PHASES
        .iter()
        .map(|p| spectrum(&format!("load-{p}"), None, &[]))
        .collect();
    spectra.push(spectrum(
        "ab",
        VOLTAGE,
        &[(3.0, 7.0, Some(0.0)), (5.0, 2.0, Some(0.0))],
    ));
    let r = run(&spec, &study(spectra)).expect("solves");
    // V_AB leads V_AN by 30°: the 3rd turns by 90°, the 5th by 150°.
    for (order, amperes) in [(3.0, 7.0), (5.0, 2.0)] {
        let hand = polar(amperes, order * FRAC_PI_6);
        near(
            &format!("line-to-line/{order}"),
            (phasor(at(&r, order, "ab", 0)) - hand).abs(),
            0.0,
            1e-9,
        );
    }
}

#[test]
fn a_source_meets_the_impedance_at_its_own_frequency() {
    let spec = network(
        &["gnd", "a"],
        vec![
            thevenin("v", "a", c(120.0, 0.0), c(0.1, 0.2)),
            z("load", "a", "gnd", c(12.0, 0.0)),
            z("heater", "a", "gnd", c(30.0, 0.0)),
            z("capacitor", "a", "gnd", c(0.0, -600.0)),
        ],
    );
    let s = spectrum("load", VOLTAGE, &[(5.0, 3.0, Some(0.0))]);
    let r = run(&spec, &study(vec![s])).expect("solves");
    let y = c(0.1, 1.0).recip() + c(30.0, 0.0).recip() + c(0.0, -120.0).recip();
    let hand = 3.0 * y.recip().abs();
    let load = &r.loads[0];
    near("known/voltage", load.orders[0].1.magnitude(), hand, 1e-9);
    near(
        "known/driving-point",
        load.driving_point_ohm[0].1,
        hand / 3.0,
        1e-9,
    );
    near("known/thd", load.thd_v, hand / load.fundamental_v, 1e-12);
    near("known/frequency", r.orders[0].frequency_hz, 300.0, 1e-9);
    // Turning every source by one angle turns every current with it.
    let two = |turn: f64| {
        let spectra = vec![
            spectrum("load", VOLTAGE, &[(5.0, 3.0, Some(0.3 + turn))]),
            spectrum("heater", VOLTAGE, &[(5.0, 1.0, Some(1.9 + turn))]),
        ];
        phasor(at(
            &run(&spec, &study(spectra)).expect("solves"),
            5.0,
            "v",
            0,
        ))
    };
    near(
        "rotation",
        (two(0.8) - two(0.0) * polar(1.0, 0.8)).abs(),
        0.0,
        1e-9,
    );
}

/// Two buses joined by a line, a stiff source at the first and a capacitor at
/// the second: the source's branch carries more than a load near the
/// resonance injects.
fn resonant(capacitor_ohm: f64) -> NetworkSpec {
    network(
        &["gnd", "s", "one", "two"],
        vec![
            ideal("v", "s", c(120.0, 0.0)),
            z("source", "s", "one", c(0.02, 0.06)),
            z("tie", "one", "two", c(0.01, 0.04)),
            z("capacitor", "two", "gnd", c(0.0, -capacitor_ohm)),
            z("p", "one", "gnd", c(12.0, 0.0)),
            z("q", "two", "gnd", c(12.0, 0.0)),
        ],
    )
}

#[test]
fn the_bound_for_unknown_angles_is_the_largest_over_them() {
    let spec = resonant(3.6);
    let source = |a, b| {
        let spectra = vec![
            spectrum("p", VOLTAGE, &[(5.0, 1.0, a)]),
            spectrum("q", VOLTAGE, &[(5.0, 1.0, b)]),
        ];
        at(
            &run(&spec, &study(spectra)).expect("solves"),
            5.0,
            "source",
            0,
        )
    };
    // The gains at the 5th, from the two-node network by hand.
    let (y_s, y_t, y_c) = (
        c(0.02, 0.30).recip(),
        c(0.01, 0.20).recip(),
        c(0.0, -0.72).recip(),
    );
    let (y11, y22) = (y_s + y_t, y_t + y_c);
    let det = y11 * y22 - y_t * y_t;
    let gains = [(y_s * y22 / det).abs(), (y_s * y_t / det).abs()];
    verdict(
        "bound/network-amplifies",
        gains[0] > 1.0 && gains[1] > 1.0,
        &format!("gains {gains:?}"),
    );
    let bound = source(None, None);
    verdict("bound/labelled", bound.is_bound(), "no angle is stated");
    near("bound/hand", bound.magnitude(), gains[0] + gains[1], 1e-9);
    let grid = (0..72)
        .map(|k| source(Some(0.0), Some(f64::from(k) * TAU / 72.0)).magnitude())
        .fold(0.0, f64::max);
    verdict(
        "bound/grid",
        grid <= bound.magnitude() + 1e-9 && grid > 0.999 * bound.magnitude(),
        &format!("largest over the grid {grid}, bound {}", bound.magnitude()),
    );
    verdict(
        "bound/plain-sum-understates",
        grid > 2.0,
        &format!("1 A + 1 A against {grid} A"),
    );
    // One known and one unknown angle: the known one keeps its phasor.
    near(
        "bound/one-known",
        source(Some(0.7), None).magnitude(),
        gains[0] + gains[1],
        1e-9,
    );
    // On a radial neutral every gain is one, and the plain sum is the bound.
    let radial = shared_neutral(c(0.05, 0.02));
    let loads = PHASES.map(|p| spectrum(&format!("load-{p}"), None, &[(3.0, 7.0, None)]));
    let r = run(&radial, &study(loads.to_vec())).expect("solves");
    near(
        "bound/radial",
        at(&r, 3.0, "neutral", 0).magnitude(),
        21.0,
        1e-9,
    );
    // An interharmonic never has a known angle.
    let s = spectrum("p", VOLTAGE, &[(5.5, 1.0, Some(0.0))]);
    let mut wide = study(vec![s, spectrum("q", None, &[])]);
    wide.domain.band_orders = 0.05;
    let r = run(&spec, &wide).expect("solves");
    verdict(
        "bound/interharmonic",
        at(&r, 5.5, "source", 0).is_bound(),
        "order 5.5 with a stated angle",
    );
}

#[test]
fn a_study_outside_its_domain_reports_nothing() {
    let refusal = |spec: &NetworkSpec, s: &HarmonicStudy| match run(spec, s) {
        Err(AcNetError::HarmonicInjectionDomain { element, cause }) => (element, cause),
        other => panic!("{other:?}"),
    };
    let at_fifth = || {
        study(vec![
            spectrum("p", VOLTAGE, &[(5.0, 1.0, Some(0.0))]),
            spectrum("q", None, &[]),
        ])
    };
    // sqrt(2.55 / 0.1) = 5.05: the peak is inside 5 ± 0.25.
    let (element, cause) = refusal(&resonant(2.55), &at_fifth());
    let HarmonicDomainCause::DrivingPointPeak {
        order, peak_order, ..
    } = cause
    else {
        panic!("{cause:?}");
    };
    verdict(
        "domain/resonance",
        element == "p" && (order - 5.0).abs() < 1e-12 && (peak_order - 5.05).abs() < 0.07,
        &format!("{element} at {order}, peak at {peak_order}"),
    );
    // The same network with its resonance at 6 is admitted.
    let far = run(&resonant(3.6), &at_fifth()).expect("no peak in the band");
    let ratio = far.loads[0].thd_v;
    let mut s = at_fifth();
    s.domain.individual_v_max = 0.99 * ratio;
    let (_, cause) = refusal(&resonant(3.6), &s);
    verdict(
        "domain/individual",
        matches!(cause, HarmonicDomainCause::IndividualVoltage { order, .. } if (order - 5.0).abs() < 1e-12),
        &format!("{cause:?}"),
    );
    // Two orders that each pass and together do not.
    let mut s = at_fifth();
    s.spectra[0].lines.push(SpectrumLine {
        order: 3.0,
        magnitude: 1.0,
        angle_rad: Some(0.0),
    });
    let both = run(&resonant(3.6), &s).expect("solves").loads[0].clone();
    let largest = both
        .orders
        .iter()
        .map(|(_, v)| v.magnitude() / both.fundamental_v)
        .fold(0.0, f64::max);
    s.domain.individual_v_max = largest;
    s.domain.thd_v_max = 0.5 * (largest + both.thd_v);
    let (_, cause) = refusal(&resonant(3.6), &s);
    verdict(
        "domain/total",
        matches!(cause, HarmonicDomainCause::TotalDistortion { .. }),
        &format!("{cause:?}"),
    );
}

#[test]
fn a_delta_winding_holds_the_triplen_currents() {
    let side = |lines: [&str; 3], connection, v_line_v| BankSide {
        lines: lines.map(String::from),
        connection,
        v_line_v,
        tap: 1.0,
    };
    let bank = ThreePhaseBank {
        s_rated_va: 75e3,
        high: side(["ha", "hb", "hc"], Connection::Delta, 480.0),
        low: side(
            ["a", "b", "c"],
            Connection::Wye {
                neutral: "n".into(),
            },
            208.0,
        ),
        clock: 1,
        core: CoreType::SinglePhase,
        r_pct: 1.5,
        x_pct: 3.0,
        base: TestBase {
            s_va: 75e3,
            taps: [1.0, 1.0],
            reference_temperature_c: 75.0,
        },
        magnetizing: None,
    };
    let mut elements = bank.elements("t").expect("a bank").elements;
    elements.push(el(
        "bond",
        ElementKind::IdealConnection {
            a: "n".into(),
            b: "gnd".into(),
        },
    ));
    for (k, phase) in PHASES.iter().enumerate() {
        let emf = polar(480.0 / 3f64.sqrt(), -(k as f64) * TAU / 3.0);
        elements.push(thevenin(
            &format!("v{phase}"),
            &format!("h{phase}"),
            emf,
            c(0.01, 0.05),
        ));
        elements.push(z(&format!("load-{phase}"), phase, "n", c(12.0, 0.0)));
    }
    let spec = network(&["gnd", "n", "ha", "hb", "hc", "a", "b", "c"], elements);
    let loads = PHASES.map(|p| {
        let id = format!("load-{p}");
        spectrum(
            &id,
            VOLTAGE,
            &[(3.0, 7.0, Some(0.0)), (5.0, 7.0, Some(0.0))],
        )
    });
    let r = run(&spec, &study(loads.to_vec())).expect("solves");
    let ratio = 208.0 / 3f64.sqrt() / 480.0;
    for phase in PHASES {
        near(
            &format!("delta/line-{phase}"),
            at(&r, 3.0, &format!("v{phase}"), 0).magnitude(),
            0.0,
            1e-9,
        );
        // Winding H's current balances the ampere-turns of winding X's 7 A.
        near(
            &format!("delta/winding-{phase}"),
            at(&r, 3.0, &format!("t.{phase}"), 0).magnitude(),
            7.0 * ratio,
            1e-9,
        );
    }
    // The 5th is no triplen: it reaches the lines, as sqrt(3) windings' worth.
    near(
        "delta/fifth-in-the-line",
        at(&r, 5.0, "va", 0).magnitude(),
        7.0 * ratio * 3f64.sqrt(),
        1e-9,
    );
    // The triplen currents return to the windings' neutral, not to ground.
    near("delta/bond", at(&r, 3.0, "bond", 0).magnitude(), 0.0, 1e-9);
}

#[test]
fn a_motor_turns_against_each_order_at_its_own_slip() {
    let (r1, x1, xm, r2, x2, slip) = (0.407, 0.528, 19.1, 0.283, 0.792, 0.03);
    let mut elements = vec![el(
        "motor",
        ElementKind::InductionMotor(InductionMotor {
            lines: PHASES.map(String::from),
            stator_ohm: c(r1, x1),
            magnetizing_ohm: c(0.0, xm),
            rotor_ohm: c(r2, x2),
            slip,
        }),
    )];
    let feeder = c(0.05, 0.10);
    for (k, phase) in PHASES.iter().enumerate() {
        let emf = polar(120.0, -(k as f64) * TAU / 3.0);
        elements.push(thevenin(&format!("v{phase}"), phase, emf, feeder));
        elements.push(z(&format!("load-{phase}"), phase, "gnd", c(12.0, 0.0)));
    }
    let spec = network(&["gnd", "a", "b", "c"], elements);
    let loads = PHASES.map(|p| {
        let id = format!("load-{p}");
        spectrum(
            &id,
            VOLTAGE,
            &[(5.0, 7.0, Some(0.0)), (7.0, 7.0, Some(0.0))],
        )
    });
    let r = run(&spec, &study(loads.to_vec())).expect("solves");
    // The 5th turns backwards and the 7th forwards.
    for (h, s) in [
        (5.0, 1.0 + (1.0 - slip) / 5.0),
        (7.0, 1.0 - (1.0 - slip) / 7.0),
    ] {
        let magnetizing = c(0.0, h * xm);
        let rotor = c(r2 / s, h * x2);
        let motor = c(r1, h * x1) + magnetizing * rotor / (magnetizing + rotor);
        let source = c(feeder.re, h * feeder.im);
        let hand = 7.0 * (source * motor / (source + motor)).abs();
        let load = &r.loads[0];
        let (_, v) = load
            .orders
            .iter()
            .find(|(o, _)| (o - h).abs() < 1e-12)
            .expect("order");
        near(&format!("motor/{h}"), v.magnitude(), hand, 1e-9);
    }
}

#[test]
fn magnitudes_are_read_against_what_they_are_stated_against() {
    let r3 = 0.6;
    // 10 A with 6 A of 3rd harmonic is sqrt(136) A in all.
    let total = 136f64.sqrt();
    for (name, normalization, magnitude) in [
        (
            "per_fundamental",
            MagnitudeNormalization::PerFundamental,
            r3,
        ),
        (
            "per_total_rms",
            MagnitudeNormalization::PerTotalRms,
            6.0 / total,
        ),
        (
            "per_rated",
            MagnitudeNormalization::PerRated { rated_a: 15.0 },
            0.4,
        ),
        ("absolute", MagnitudeNormalization::AbsoluteAmperes, 6.0),
    ] {
        let mut s = spectrum("p", VOLTAGE, &[(3.0, magnitude, Some(0.0))]);
        s.normalization = normalization;
        let r = run(&one_phase(), &study(vec![s, spectrum("q", None, &[])])).expect("solves");
        near(
            &format!("normalization/{name}"),
            at(&r, 3.0, "p", 0).magnitude(),
            6.0,
            1e-9,
        );
        near(
            &format!("normalization/{name}/share"),
            r.nonlinear_share.expect("loads"),
            0.5,
            1e-9,
        );
    }
}

fn zip(id: &str, a: &str, watts: f64, vars: f64) -> Element {
    el(
        id,
        ElementKind::ZipLoad {
            a: a.into(),
            b: "gnd".into(),
            v_ref_v: 120.0,
            s_ref_va: c(watts, vars),
            zip_p: [0.0, 0.0, 1.0],
            zip_q: [0.0, 0.0, 1.0],
            v_min_v: 90.0,
        },
    )
}

const CONTROLS: NonlinearControls = NonlinearControls {
    voltage_tol_v: 1e-10,
    power_tol_va: 1e-8,
    fixed_point_max_iterations: 200,
    anderson_depth: 3,
    newton_max_iterations: 20,
};

#[test]
fn every_load_needs_a_harmonic_model() {
    let spec = network(
        &["gnd", "a"],
        vec![
            thevenin("v", "a", c(120.0, 0.0), c(0.1, 0.2)),
            zip("lamp", "a", 600.0, 0.0),
            zip("fan", "a", 400.0, 300.0),
        ],
    );
    let run = |s: &HarmonicStudy| {
        with_cx(|cx| {
            let fundamental = solve_nonlinear(&spec, &CONTROLS, cx)?.network;
            let load = fundamental.node_voltages.iter().find(|v| v.node == "a");
            let v = load.expect("the bus").voltage;
            inject_harmonics(&spec, &fundamental, s, &|_, _| Ok(None), cx).map(|r| (r, v))
        })
    };
    let lamp = spectrum("lamp", VOLTAGE, &[(5.0, 2.0, Some(0.0))]);
    let missing = run(&study(vec![lamp.clone()]));
    verdict(
        "model/missing",
        matches!(&missing, Err(AcNetError::MissingInput { element, input })
            if element == "fan" && *input == "harmonic_model"),
        &format!("{missing:?}"),
    );
    // The fan at the 5th by hand, from the voltage it runs at.
    for model in [PassiveModel::Series, PassiveModel::Parallel] {
        let mut s = study(vec![lamp.clone()]);
        s.passive = vec![PassiveLoad {
            element: "fan".into(),
            model,
        }];
        let (r, v) = run(&s).expect("solves");
        let square = v.norm_sq();
        let fan = match model {
            PassiveModel::Series => {
                let z = c(400.0, 300.0).scale(square / 250_000.0);
                c(z.re, 5.0 * z.im)
            }
            PassiveModel::Parallel => c(400.0 / square, -300.0 / square / 5.0).recip(),
        };
        let hand = 2.0 * (c(0.1, 1.0).recip() + fan.recip()).recip().abs();
        near(
            &format!("model/{}", model.name()),
            r.loads[0].orders[0].1.magnitude(),
            hand,
            1e-6,
        );
        near(
            &format!("model/{}/share", model.name()),
            r.nonlinear_share.expect("loads"),
            600.0 / 1100.0,
            1e-6,
        );
    }
}

/// A load whose fundamental is in phase draws more current than its power
/// shows, and none of that is fundamental reactive power.
#[test]
fn a_load_in_phase_keeps_its_fundamental_power_beside_its_harmonics() {
    let spec = network(
        &["gnd", "a"],
        vec![
            thevenin("v", "a", c(120.0, 0.0), c(0.1, 0.2)),
            zip("lamp", "a", 1200.0, 0.0),
        ],
    );
    let mut lamp = spectrum("lamp", VOLTAGE, &[(5.0, 0.4, Some(0.0))]);
    lamp.normalization = MagnitudeNormalization::PerFundamental;
    let (v, i, r) = with_cx(|cx| {
        let report = solve_nonlinear(&spec, &CONTROLS, cx)
            .expect("solves")
            .network;
        let bus = report.node_voltages.iter().find(|v| v.node == "a");
        let load = report.elements.iter().find(|e| e.id == "lamp");
        let ElementCurrents::Computed(currents) = &load.expect("the load").currents else {
            panic!("the load's current is determined");
        };
        let r = inject_harmonics(&spec, &report, &study(vec![lamp]), &|_, _| Ok(None), cx);
        (
            bus.expect("the bus").voltage,
            currents[0],
            r.expect("solves"),
        )
    });
    let fundamental = v * i.conj();
    near("in-phase/watts", fundamental.re, 1200.0, 1e-6);
    near("in-phase/vars", fundamental.im, 0.0, 1e-6);
    let total = r.totals.iter().find(|t| t.id == "lamp").expect("totals");
    let total = total.terminals.as_ref().expect("computed")[0];
    near("in-phase/fundamental", total.fundamental_a, i.abs(), 1e-12);
    near("in-phase/rms", total.rms_a, 1.16f64.sqrt() * i.abs(), 1e-9);
    // At the 5th the load returns what the source impedance takes: 0.1 + j1 ohm.
    let fifth = phasor(at(&r, 5.0, "lamp", 0));
    let power = phasor(r.loads[0].orders[0].1) * fifth.conj();
    let square = 0.16 * i.norm_sq();
    near("in-phase/fifth-watts", power.re, -0.1 * square, 1e-9);
    near("in-phase/fifth-vars", power.im, -square, 1e-9);
}

/// 10 A each at the start, behind 0.5 + j0.5 ohm. A fixed phasor keeps its
/// angle on the network's reference, and a constant magnitude follows its own
/// terminal voltage.
#[test]
fn a_fixed_phasor_and_a_constant_magnitude_answer_an_angle_differently() {
    let volts = |report: NetworkReport| {
        let bus = report.node_voltages.iter().find(|v| v.node == "a");
        bus.expect("the bus").voltage.abs()
    };
    let with = |angle: f64, load: Element| {
        let source = thevenin("v", "a", polar(120.0, angle), c(0.5, 0.5));
        network(&["gnd", "a"], vec![source, load])
    };
    let fixed = |angle: f64| {
        let (from, to) = ("a".into(), "gnd".into());
        let current = c(10.0, 0.0);
        let load = el("load", ElementKind::CurrentSource { from, to, current });
        volts(with_cx(|cx| solve(&with(angle, load), cx)).expect("solves"))
    };
    let follows = |angle: f64| {
        let mut load = zip("load", "a", 1200.0, 0.0);
        if let ElementKind::ZipLoad { zip_p, zip_q, .. } = &mut load.kind {
            (*zip_p, *zip_q) = ([0.0, 1.0, 0.0], [0.0, 1.0, 0.0]);
        }
        let solved = with_cx(|cx| solve_nonlinear(&with(angle, load), &CONTROLS, cx));
        volts(solved.expect("solves").network)
    };
    // |120 - (5 + j5)|, and the same 5 + j5 against a source turned by 30 degrees.
    near("angle/fixed", fixed(0.0), 13_250f64.sqrt(), 1e-9);
    let turned = (polar(120.0, FRAC_PI_6) - c(5.0, 5.0)).abs();
    near("angle/fixed-turned", fixed(FRAC_PI_6), turned, 1e-9);
    verdict(
        "angle/fixed-moves",
        (fixed(0.0) - turned).abs() > 1.9,
        &format!("{} V, then {turned} V", fixed(0.0)),
    );
    // (|V| + 5)^2 + 5^2 = 120^2 whatever the source's angle is.
    let hand = 14_375f64.sqrt() - 5.0;
    near("angle/follows", follows(0.0), hand, 1e-6);
    near("angle/follows-turned", follows(FRAC_PI_6), hand, 1e-6);
}

#[test]
fn the_screen_is_a_flag_and_never_a_refusal() {
    for (screen, expected) in [
        (Some(0.4), Some(true)),
        (Some(0.6), Some(false)),
        (None, None),
    ] {
        let p = spectrum("p", VOLTAGE, &[(3.0, 6.0, Some(0.0))]);
        let mut s = study(vec![p, spectrum("q", None, &[])]);
        s.domain.nonlinear_share_screen = screen;
        // The two loads take equal parts of the volt-amperes.
        let r = run(&one_phase(), &s).expect("solves");
        verdict(
            &format!("screen/{screen:?}"),
            r.above_screen == expected,
            &format!("{:?} of {:?}", r.above_screen, r.nonlinear_share),
        );
    }
}

#[test]
fn a_background_voltage_adds_to_the_loads() {
    let spec = network(
        &["gnd", "a"],
        vec![
            thevenin("v", "a", polar(120.0, 0.2), c(0.1, 0.2)),
            z("load", "a", "gnd", c(12.0, 0.0)),
            z("heater", "a", "gnd", c(10.0, 0.0)),
        ],
    );
    let current = |angle_rad| {
        let mut s = study(vec![spectrum("load", VOLTAGE, &[(5.0, 3.0, Some(0.0))])]);
        s.background = vec![BackgroundVoltage {
            element: "v".into(),
            order: 5.0,
            volts: 2.0,
            angle_rad,
        }];
        at(&run(&spec, &s).expect("solves"), 5.0, "heater", 0)
    };
    let (source, heater) = (c(0.1, 1.0), c(10.0, 0.0));
    let bus = c(120.0, 0.0)
        * polar(1.0, 0.2)
        * ((c(0.1, 0.2) * (c(12.0, 0.0).recip() + heater.recip())) + C64::ONE).recip();
    let theta = bus.im.atan2(bus.re);
    let of_load = polar(3.0, 5.0 * theta) * source / (source + heater);
    let gain = (source + heater).recip().scale(2.0);
    let known = current(Some(0.6));
    let hand = gain * polar(1.0, 5.0 * 0.2 + 0.6) - of_load;
    near("background/known", (phasor(known) - hand).abs(), 0.0, 1e-9);
    let unknown = current(None);
    verdict(
        "background/labelled",
        unknown.is_bound(),
        "no angle is stated",
    );
    near(
        "background/unknown",
        unknown.magnitude(),
        of_load.abs() + gain.abs(),
        1e-9,
    );
}

#[test]
fn a_line_heats_by_its_resistance_at_each_order() {
    let branch = |r: f64, x: f64| ElementKind::Series {
        from: vec!["s".into(), "gnd".into()],
        to: vec!["a".into(), "n".into()],
        z: vec![c(r, x), c(0.0, 0.3 * x), c(0.0, 0.3 * x), c(r, x)],
        shunt_half: None,
    };
    let spec = network(
        &["gnd", "s", "a", "n"],
        vec![
            ideal("v", "s", c(120.0, 0.0)),
            el("cable", branch(0.1, 0.02)),
            z("load", "a", "n", c(12.0, 0.0)),
        ],
    );
    let s = study(vec![spectrum("load", VOLTAGE, &[(3.0, 4.0, Some(0.0))])]);
    let heating = |skin: bool| {
        let r = with_cx(|cx| {
            let fundamental = solve(&spec, cx).expect("solves");
            let at = |e: &Element, hz: f64| {
                // 25 % more resistance at the 3rd, as a skin effect would give.
                Ok((skin && e.id == "cable").then(|| {
                    let h = hz / 60.0;
                    branch(0.1 * (1.0 + 0.125 * (h - 1.0)), 0.02 * h)
                }))
            };
            inject_harmonics(&spec, &fundamental, &s, &at, cx)
        })
        .expect("solves");
        let cable = r.totals.iter().find(|t| t.id == "cable").expect("cable");
        let first = cable.terminals.as_ref().expect("computed")[0].fundamental_a;
        (cable.heating_w.clone().expect("a series branch"), first)
    };
    for (name, skin, r3) in [("held", false, 0.1), ("supplied", true, 0.125)] {
        let (watts, first) = heating(skin);
        for (i, w) in watts.iter().enumerate() {
            near(
                &format!("heating/{name}/{i}"),
                *w,
                0.1 * first * first + r3 * 16.0,
                1e-9,
            );
        }
    }
}

/// Out, back and an idle third conductor side by side, 2 mm apart. Its heat is
/// held against the power `Re(I^H Z I)` that its impedance takes at each
/// frequency, which knows nothing of the split between the conductors.
#[test]
fn a_bundle_heats_by_what_its_impedance_takes() {
    let bundle = [0.0, 0.012, 0.024].map(|x| BundleConductor {
        position_m: [x, 0.0],
        radius_m: 5e-3,
        resistivity_ohm_m: 1.9e-8,
        stranding: None,
    });
    let segment = |hz: f64| {
        segment_impedance_with(&bundle, 30.0, hz, ProximityModel::Multipole).expect("resolved")
    };
    let line = |hz: f64| {
        let ends = |names: [&str; 3]| names.map(String::from).to_vec();
        let (from, to) = (ends(["s", "gnd", "gnd"]), ends(["a", "n", "g"]));
        segment(hz).series_element("cable", from, to).expect("fits")
    };
    let spec = network(
        &["gnd", "s", "a", "n", "g"],
        vec![
            ideal("v", "s", c(120.0, 0.0)),
            line(60.0),
            z("load", "a", "n", c(1.2, 0.0)),
        ],
    );
    let solved = |angle: Option<f64>, stated: bool| {
        let s = study(vec![spectrum(
            "load",
            VOLTAGE,
            &[(3.0, 60.0, angle), (5.0, 20.0, angle)],
        )]);
        let cable = |e: &Element| e.id == "cable";
        let at = |e: &Element, hz: f64| Ok(cable(e).then(|| line(hz).kind));
        let loss = |e: &Element, hz: f64| {
            Ok((stated && cable(e)).then(|| segment(hz).conductor_loss_forms().expect("modelled")))
        };
        with_cx(|cx| {
            let fundamental = solve(&spec, cx).expect("solves");
            let report = inject_harmonics_with_losses(&spec, &fundamental, &s, &at, &loss, cx)
                .expect("solves");
            (fundamental, report)
        })
    };
    let heat = |r: &HarmonicReport| {
        let cable = r.totals.iter().find(|t| t.id == "cable").expect("cable");
        cable.heating_w.clone()
    };
    let (fundamental, report) = solved(Some(0.3), true);
    let watts = heat(&report).expect("losses are stated");
    let cable = fundamental.elements.iter().find(|e| e.id == "cable");
    let ElementCurrents::Computed(first) = &cable.expect("cable").currents else {
        panic!("the cable's currents are determined");
    };
    let taken = |hz: f64, i: &[C64]| -> f64 {
        let z = segment(hz).z_ohm;
        (0..9).map(|e| (i[e / 3].conj() * z[e] * i[e % 3]).re).sum()
    };
    let mut hand = taken(60.0, first);
    for order in [3.0, 5.0] {
        let i: Vec<C64> = (0..3)
            .map(|t| phasor(at(&report, order, "cable", t)))
            .collect();
        hand += taken(60.0 * order, &i);
    }
    near(
        "bundle_heat/balance",
        watts.iter().sum::<f64>() / hand,
        1.0,
        1e-9,
    );
    verdict(
        "bundle_heat/idle_conductor",
        watts[2] > 1e-3 * watts[0] && first[2].abs() < 1e-9 * first[0].abs(),
        &format!("{watts:?} W, idle current {:?} A", first[2]),
    );
    // Without angles the same currents are bounds, and so is the heat.
    let most = heat(&solved(None, true).1).expect("losses are stated");
    verdict(
        "bundle_heat/bound",
        most.iter().zip(&watts).all(|(m, w)| m >= w) && most[0] < 2.0 * watts[0],
        &format!("at most {most:?} W, {watts:?} W with angles"),
    );
    // Planted: resistive coupling with no stated losses has no heat to give.
    verdict(
        "bundle_heat/not_stated",
        heat(&solved(Some(0.3), false).1).is_none(),
        "the resistances alone do not say it",
    );
    let short = with_cx(|cx| {
        let s = study(vec![spectrum("load", VOLTAGE, &[(3.0, 60.0, None)])]);
        let loss = |_: &Element, _: f64| Ok(Some(vec![C64::ONE; 9]));
        inject_harmonics_with_losses(&spec, &fundamental, &s, &|_, _| Ok(None), &loss, cx)
    });
    verdict(
        "bundle_heat/one_form_for_three",
        matches!(short, Err(AcNetError::BadHarmonicStudy { .. })),
        &format!("{short:?}"),
    );
}

type Change = fn(&mut HarmonicStudy);

#[test]
fn malformed_studies_are_refused() {
    let base = || {
        study(vec![
            spectrum("p", VOLTAGE, &[(3.0, 1.0, Some(0.0))]),
            spectrum("q", None, &[]),
        ])
    };
    run(&one_phase(), &base()).expect("the unchanged study solves");
    let cases: [(&str, Change); 14] = [
        ("direct current", |s| s.spectra[0].lines[0].order = 0.0),
        ("order one", |s| s.spectra[0].lines[0].order = 1.0),
        ("order beyond the cap", |s| {
            s.spectra[0].lines[0].order = 101.0;
        }),
        ("not a number", |s| s.spectra[0].lines[0].order = f64::NAN),
        ("negative magnitude", |s| {
            s.spectra[0].lines[0].magnitude = -1.0;
        }),
        ("order twice", |s| {
            let line = s.spectra[0].lines[0];
            s.spectra[0].lines.push(line);
        }),
        ("no fundamental left", |s| {
            s.spectra[0].normalization = MagnitudeNormalization::PerTotalRms;
        }),
        ("zero rating", |s| {
            s.spectra[0].normalization = MagnitudeNormalization::PerRated { rated_a: 0.0 };
        }),
        ("load twice", |s| s.spectra[1].element = "p".into()),
        ("unknown element", |s| s.spectra[1].element = "r".into()),
        ("a source as a load", |s| s.spectra[1].element = "v".into()),
        ("even samples", |s| s.domain.band_samples = 8),
        ("band past the fundamental", |s| s.domain.band_orders = 2.0),
        ("no order", |s| s.spectra[0].lines.clear()),
    ];
    for (name, change) in cases {
        let mut s = base();
        change(&mut s);
        let found = run(&one_phase(), &s);
        verdict(
            &format!("malformed/{name}"),
            matches!(found, Err(AcNetError::BadHarmonicStudy { .. })),
            &format!("{found:?}"),
        );
    }
}
