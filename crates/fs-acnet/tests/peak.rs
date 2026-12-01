//! fs-acnet `peak_equivalent_xr` (B-W1-ACNET-06 slice 3). One JSONL verdict
//! per case.
//! - App. B.16's single R–L factors at X/R 2, 4 and 20, and Counterexample
//!   E's single equivalent 1.014579196, labelled an estimate.
//! - The half-cycle approximation (1.208 at X/R 2) is not the factor.
//! - The factor against a direct maximization of the closing-angle-reduced
//!   amplitude, and against a closing-angle grid.
//! - Bounds `1 + e^(−π/ρ) ≤ κ < 2`, `κ(0) = 1`, monotone in `ρ`; refusals.
//! - `exact(single_rl)` only for one R–L model from zero prefault current;
//!   each estimate reason, named in sorted id order; the `1e-12` ratio
//!   tolerance from both sides.
//! - The factors follow both X/R and their failures; bitwise relations
//!   under impedance and EMF scaling and element order.
//! - ZIP loads, unknown nodes and cancellation, and no text says
//!   `unverified` or uses L-5's claim words.
//!
//! No-claim boundary: a single-branch factor and a bolted-fault current at
//! one frequency. The multimode peak (B-W1-ACNET-14), device currents and
//! listing factors are not here.

use core::f64::consts::{PI, SQRT_2};

use fs_acnet::{
    AcNetError, DrivingPoint, Element, ElementKind, EstimateReason, NetworkSpec,
    PEAK_EQUIVALENT_XR_DOMAIN, PeakEquivalentXr, PeakFactor, PeakFactorUndefined, PeakLabel,
    PhasorConvention, peak_equivalent_xr, single_rl_peak_factor, x_over_r,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

/// One JSONL verdict; the detail is written escaped.
fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/peak\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

/// The value of a result that must have one, or a failing verdict.
fn ok<T, E: core::fmt::Debug>(case: &str, r: Result<T, E>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => {
            verdict(case, false, &format!("not computed: {e:?}"));
            unreachable!("a failing verdict panics")
        }
    }
}

fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            gate,
            arena,
            StreamKey {
                seed: 7,
                kernel_id: 4117,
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

fn source(id: &str, pos: &str, emf: C64) -> Element {
    el(
        id,
        ElementKind::IdealSource {
            pos: pos.into(),
            neg: "gnd".into(),
            emf,
        },
    )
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

fn spec(nodes: &[&str], elements: Vec<Element>) -> NetworkSpec {
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: nodes.iter().map(|n| (*n).to_string()).collect(),
        elements,
    }
}

fn with(mut s: NetworkSpec, extra: Vec<Element>, nodes: &[&str]) -> NetworkSpec {
    s.elements.extend(extra);
    s.nodes.extend(nodes.iter().map(|n| (*n).to_string()));
    s
}

fn at(node: &str) -> DrivingPoint {
    DrivingPoint::ToReference(node.into())
}

fn peak(s: &NetworkSpec, dp: &DrivingPoint) -> Result<PeakEquivalentXr, AcNetError> {
    with_cx(&CancelGate::new(), |cx| peak_equivalent_xr(s, dp, cx))
}

fn kappa(rho: f64) -> f64 {
    ok(&format!("kappa/{rho}"), single_rl_peak_factor(rho))
}

/// Both factors of a result that must have them, or a failing verdict.
fn factors(case: &str, r: &PeakEquivalentXr) -> (PeakFactor, PeakFactor) {
    (ok(case, r.complex_thevenin), ok(case, r.separate_rx))
}

fn rel(x: f64, y: f64) -> f64 {
    (x - y).abs() / x.abs().max(y.abs())
}

fn estimate(reason: EstimateReason) -> PeakLabel {
    PeakLabel::EstimateSingleRlEquivalent(reason)
}

// ---------------------------------------------------------------- factor

#[test]
fn single_branch_factors_match_app_b16() {
    for (rho, expected) in [
        (2.0, 1.241_760_572),
        (4.0, 1.477_393_064),
        (20.0, 1.856_621_909),
    ] {
        let k = kappa(rho);
        verdict(
            &format!("o1/single-rl-x-over-r-{rho}"),
            (k - expected).abs() <= 1e-9,
            &format!("kappa({rho}) = {k} vs App. B.16 {expected}"),
        );
    }
    // The half-cycle approximation 1 + e^(-pi/rho) is a lower bound, not
    // the factor: 1.208 against 1.242 at X/R 2.
    let half = 1.0 + (-PI / 2.0).exp();
    let k = kappa(2.0);
    verdict(
        "o1/half-cycle-approximation-is-not-the-factor",
        (half - 1.208).abs() <= 5e-4 && k - half >= 0.03,
        &format!("half-cycle {half} vs kappa {k}"),
    );
    // Counterexample E's single equivalent: Z1 || Z2 of App. B.16.
    let (z1, z2) = (c(1.0, 0.1), c(0.1, 2.0));
    let zeq = z1 * z2 / (z1 + z2);
    let k = kappa(zeq.im / zeq.re);
    verdict(
        "o1/counterexample-e-single-equivalent",
        (k - 1.014_579_196).abs() <= 1e-9,
        &format!(
            "Zeq {zeq:?}, X/R {}, kappa {k} vs 1.014579196",
            zeq.im / zeq.re
        ),
    );
}

/// The closing-angle-reduced amplitude of a single R–L branch at `x = ωt`,
/// with the standard library's functions.
fn amplitude(rho: f64, x: f64) -> f64 {
    let e = (-x / rho).exp();
    (1.0 - 2.0 * x.cos() * e + e * e).sqrt()
}

/// The maximum of `amplitude` over `(0, π]`: a grid, then golden-section
/// refinement around the best grid point.
fn direct_maximum(rho: f64) -> f64 {
    let n = 20_000;
    let h = PI / f64::from(n);
    let best = (1..=n)
        .map(|i| f64::from(i) * h)
        .max_by(|&a, &b| amplitude(rho, a).total_cmp(&amplitude(rho, b)))
        .unwrap_or(PI);
    let (mut lo, mut hi) = ((best - h).max(0.0), (best + h).min(PI));
    let g = (5f64.sqrt() - 1.0) / 2.0;
    for _ in 0..200 {
        let (a, b) = (hi - g * (hi - lo), lo + g * (hi - lo));
        if amplitude(rho, a) < amplitude(rho, b) {
            lo = a;
        } else {
            hi = b;
        }
    }
    amplitude(rho, lo).max(amplitude(rho, hi))
}

#[test]
fn the_factor_against_a_direct_maximization() {
    for rho in [0.05, 0.3, 1.0, 2.0, 4.0, 20.0, 100.0] {
        let k = kappa(rho);
        let m = direct_maximum(rho);
        verdict(
            &format!("oracle/direct-maximum/{rho}"),
            rel(k, m) <= 1e-13,
            &format!("kappa {k} vs direct maximum {m}"),
        );
    }
    // The closing angle itself, on a grid: |i| never exceeds kappa, and the
    // grid comes within its spacing of it.
    let rho = 2.0;
    let k = kappa(rho);
    let phi = rho.atan();
    let mut max = 0.0_f64;
    for ia in 0..720 {
        let beta = f64::from(ia) * PI / 360.0 - phi;
        for ix in 1..=2000 {
            let x = f64::from(ix) * PI / 2000.0;
            let i = ((x + beta).sin() - beta.sin() * (-x / rho).exp()).abs();
            max = max.max(i);
        }
    }
    verdict(
        "oracle/closing-angle-grid/2",
        max <= k + 1e-12 && k - max <= 1e-4,
        &format!("grid maximum {max} vs kappa {k}"),
    );
}

#[test]
fn bounds_limits_and_refusals_of_the_factor() {
    verdict(
        "bounds/resistive-branch-is-one",
        kappa(0.0).to_bits() == 1f64.to_bits() && kappa(-0.0).to_bits() == 1f64.to_bits(),
        &format!("{} {}", kappa(0.0), kappa(-0.0)),
    );
    let sweep = [1e-3, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 1e3, 1e6];
    // Increasing wherever it exceeds 1 in double precision: at X/R 0.01 and
    // below, its excess (about rho e^(-pi/(2 rho))) is under half an ulp of 1.
    let mut previous = 1.0;
    for rho in sweep {
        let k = kappa(rho);
        let half = 1.0 + (-PI / rho).exp();
        verdict(
            &format!("bounds/{rho}"),
            half <= k && k < 2.0 && (k > previous || k.to_bits() == 1f64.to_bits()),
            &format!("half-cycle {half} <= kappa {k} < 2, after {previous}"),
        );
        previous = k;
    }
    for rho in [1e12, 1e300, f64::MAX] {
        let k = kappa(rho);
        verdict(
            &format!("bounds/huge/{rho:e}"),
            (2.0 - 1e-9..=2.0).contains(&k),
            &format!("kappa {k}"),
        );
    }
    for (rho, expected) in [
        (f64::NAN, PeakFactorUndefined::NonFiniteRatio),
        (f64::INFINITY, PeakFactorUndefined::NonFiniteRatio),
        (-1e-300, PeakFactorUndefined::NegativeRatio),
        (-2.0, PeakFactorUndefined::NegativeRatio),
    ] {
        let out = single_rl_peak_factor(rho);
        verdict(
            &format!("refuse/ratio-{rho}"),
            out == Err(expected),
            &format!("{out:?}"),
        );
    }
}

// --------------------------------------------------------------- networks

const RHO: f64 = 4.0;

/// An impedance of resistance `r` at X/R 4 (exactly: `4 r`).
fn rl_z(r: f64) -> C64 {
    c(r, RHO * r)
}

/// One R–L model: a Thevenin source, a feeder to `u` and a line on to `f`,
/// every impedance at X/R 4, unloaded.
fn rl() -> NetworkSpec {
    spec(
        &["gnd", "s", "u", "f"],
        vec![
            el(
                "src",
                ElementKind::TheveninSource {
                    pos: "s".into(),
                    neg: "gnd".into(),
                    emf: c(277.0, 0.0),
                    z: rl_z(0.02),
                },
            ),
            imp("feed", "s", "u", rl_z(0.1)),
            series("line", &["u"], &["f"], vec![rl_z(0.05)], None),
        ],
    )
}

/// App. B.16: two in-phase ideal sources feed `f` through `Z1` and `Z2`.
fn b16() -> NetworkSpec {
    spec(
        &["gnd", "s1", "s2", "f"],
        vec![
            source("e1", "s1", c(1.0, 0.0)),
            source("e2", "s2", c(1.0, 0.0)),
            imp("z1", "s1", "f", c(1.0, 0.1)),
            imp("z2", "s2", "f", c(0.1, 2.0)),
        ],
    )
}

/// Two sources 30° apart feeding `p` and `q`, which only a fault between
/// them connects.
fn two_phases() -> NetworkSpec {
    spec(
        &["gnd", "s1", "s2", "p", "q"],
        vec![
            source("e1", "s1", c(1.0, 0.0)),
            source("e2", "s2", c(0.866_025_403_784_438_6, 0.5)),
            imp("z1", "s1", "p", rl_z(1.0)),
            imp("z2", "s2", "q", rl_z(0.5)),
        ],
    )
}

/// Two parallel paths whose X/R differ by a relative `delta`.
fn near_ratio(delta: f64) -> NetworkSpec {
    spec(
        &["gnd", "s", "f"],
        vec![
            source("e", "s", c(1.0, 0.0)),
            imp("z1", "s", "f", c(1.0, 4.0)),
            imp("z2", "s", "f", c(2.0, 8.0 * (1.0 + delta))),
        ],
    )
}

#[test]
fn exact_only_for_one_r_l_model_from_zero_prefault_current() {
    let r = ok("exact/rl", peak(&rl(), &at("f")));
    let (complex, separate) = factors("exact/rl", &r);
    let k = kappa(RHO);
    let i_sym = 277.0 / (0.17 * 17f64.sqrt());
    let pass = r.label == PeakLabel::ExactSingleRl
        && r.label.label() == "exact(single_rl)"
        && r.i_sym_a.is_some_and(|i| rel(i, i_sym) <= 1e-14)
        && rel(complex.factor, k) <= 1e-14
        && rel(separate.factor, k) <= 1e-14
        && rel(complex.peak_a, k * SQRT_2 * i_sym) <= 1e-14
        && rel(separate.peak_a, k * SQRT_2 * i_sym) <= 1e-14;
    verdict(
        "exact/one-path-x-over-r-4",
        pass,
        &format!("{r:?}; kappa(4) {k}, I_sym {i_sym}"),
    );
    // Each factor is the single-branch factor of its own X/R, bitwise.
    let pass = complex.factor.to_bits() == kappa(complex.x_over_r).to_bits()
        && separate.factor.to_bits() == kappa(separate.x_over_r).to_bits()
        && Ok(complex.x_over_r) == r.xr.complex_thevenin
        && r.xr.separate_rx.as_ref().map(|s| s.x_over_r) == Ok(separate.x_over_r);
    verdict("exact/factors-of-their-own-ratios", pass, &format!("{r:?}"));
    let r = ok(
        "exact/two-phases",
        peak(
            &two_phases(),
            &DrivingPoint::Between("p".into(), "q".into()),
        ),
    );
    let (complex, _) = factors("exact/two-phases", &r);
    // |1 - 1∠30°| = 2 sin 15°, over |Z1 + Z2| = 1.5 |1 + 4j|.
    let i_sym = 2.0 * (PI / 12.0).sin() / (1.5 * 17f64.sqrt());
    verdict(
        "exact/sources-at-two-phases-joined-only-by-the-fault",
        r.label == PeakLabel::ExactSingleRl
            && r.i_sym_a.is_some_and(|i| rel(i, i_sym) <= 1e-13)
            && rel(complex.factor, k) <= 1e-14,
        &format!("{r:?}; I_sym {i_sym}"),
    );
    let in_phase = spec(
        &["gnd", "s1", "s2", "f"],
        vec![
            source("e1", "s1", c(1.0, 0.0)),
            source("e2", "s2", c(1.0, 0.0)),
            imp("z1", "s1", "f", rl_z(1.0)),
            imp("z2", "s2", "f", rl_z(0.5)),
        ],
    );
    let r = ok("exact/in-phase", peak(&in_phase, &at("f")));
    verdict(
        "exact/in-phase-sources-carry-no-prefault-current",
        r.label == PeakLabel::ExactSingleRl,
        &format!("{r:?}"),
    );
    for (delta, exact) in [(1e-13, true), (1e-11, false)] {
        let r = ok("tolerance", peak(&near_ratio(delta), &at("f")));
        let expected = if exact {
            PeakLabel::ExactSingleRl
        } else {
            estimate(EstimateReason::SeveralRatios {
                first: "z1".into(),
                second: "z2".into(),
            })
        };
        verdict(
            &format!("tolerance/ratios-apart-by-{delta:e}"),
            r.label == expected,
            &format!("{:?}", r.label),
        );
    }
}

#[test]
fn estimates_name_their_first_reason() {
    let r = ok("estimate/b16", peak(&b16(), &at("f")));
    let (complex, separate) = factors("estimate/b16", &r);
    let pass = r.label
        == estimate(EstimateReason::SeveralRatios {
            first: "z1".into(),
            second: "z2".into(),
        })
        && r.label.label() == "estimate(single_rl_equivalent)"
        && (complex.factor - 1.014_579_196).abs() <= 1e-9
        && complex.factor.to_bits() == kappa(complex.x_over_r).to_bits()
        && separate.factor.to_bits() == kappa(separate.x_over_r).to_bits()
        && rel(separate.factor, kappa(22.0 / 21.0)) <= 1e-14;
    verdict(
        "estimate/counterexample-e-two-ratios",
        pass,
        &format!("{r:?}"),
    );
    for (case, network, dp, reason) in estimate_cases() {
        let r = ok(case, peak(&network, &dp));
        let (complex, separate) = factors(case, &r);
        let pass = r.label == estimate(reason.clone())
            && complex.factor.to_bits() == kappa(complex.x_over_r).to_bits()
            && separate.factor.to_bits() == kappa(separate.x_over_r).to_bits();
        verdict(
            &format!("estimate/{case}"),
            pass,
            &format!("{:?} vs {reason:?}; {r:?}", r.label),
        );
    }
}

/// One network per estimate reason after App. B.16's, with its driving
/// point and the reason it must give.
fn estimate_cases() -> Vec<(&'static str, NetworkSpec, DrivingPoint, EstimateReason)> {
    vec![
        (
            "line-shunt-admittance",
            {
                let mut s = rl();
                if let ElementKind::Series { shunt_half, .. } = &mut s.elements[2].kind {
                    *shunt_half = Some(vec![c(0.0, 1e-4)]);
                }
                s
            },
            at("f"),
            EstimateReason::ShuntAdmittance {
                element: "line".into(),
            },
        ),
        (
            "current-source",
            with(
                rl(),
                vec![el(
                    "inj",
                    ElementKind::CurrentSource {
                        from: "gnd".into(),
                        to: "u".into(),
                        current: c(1.0, 0.0),
                    },
                )],
                &[],
            ),
            at("f"),
            EstimateReason::CurrentSource {
                element: "inj".into(),
            },
        ),
        (
            "two-ratios-first-in-sorted-order",
            spec(
                &["gnd", "s", "u", "f"],
                vec![
                    el(
                        "src",
                        ElementKind::TheveninSource {
                            pos: "s".into(),
                            neg: "gnd".into(),
                            emf: c(277.0, 0.0),
                            z: rl_z(0.02),
                        },
                    ),
                    imp("z_late", "s", "u", rl_z(0.1)),
                    imp("a_early", "u", "f", c(0.05, 0.1)),
                ],
            ),
            at("f"),
            EstimateReason::SeveralRatios {
                first: "a_early".into(),
                second: "src".into(),
            },
        ),
        (
            "mutual-terms-at-another-ratio",
            spec(
                &["gnd", "s", "a", "b"],
                vec![
                    source("e", "s", c(1.0, 0.0)),
                    series(
                        "cable2",
                        &["s", "s"],
                        &["a", "b"],
                        vec![rl_z(0.1), c(0.02, 0.02), c(0.02, 0.02), rl_z(0.1)],
                        None,
                    ),
                    imp("la", "a", "gnd", rl_z(1.0)),
                    imp("lb", "b", "gnd", rl_z(1.0)),
                ],
            ),
            at("a"),
            EstimateReason::SeveralRatios {
                first: "cable2".into(),
                second: "cable2".into(),
            },
        ),
        (
            "prefault-load-current",
            with(rl(), vec![imp("load", "u", "gnd", rl_z(2.0))], &[]),
            at("f"),
            EstimateReason::PrefaultCurrent {
                element: "feed".into(),
            },
        ),
    ]
}

#[test]
fn the_factors_follow_both_ratios_and_their_failures() {
    for (case, network, dp) in [
        ("rl", rl(), at("f")),
        ("b16", b16(), at("f")),
        (
            "two-phases",
            two_phases(),
            DrivingPoint::Between("p".into(), "q".into()),
        ),
    ] {
        let r = ok(case, peak(&network, &dp));
        let xr = ok(
            case,
            with_cx(&CancelGate::new(), |cx| x_over_r(&network, &dp, cx)),
        );
        verdict(
            &format!("follow/xr-equals-x-over-r/{case}"),
            r.xr == xr,
            &format!("{:?} vs {xr:?}", r.xr),
        );
    }
    let lossless = spec(
        &["gnd", "s", "f"],
        vec![
            source("e", "s", c(1.0, 0.0)),
            imp("reactor", "s", "f", c(0.0, 0.5)),
        ],
    );
    let r = ok("follow/lossless", peak(&lossless, &at("f")));
    verdict(
        "follow/no-ratio-no-factor",
        r.complex_thevenin == Err(PeakFactorUndefined::RatioNotComputed)
            && r.separate_rx == Err(PeakFactorUndefined::RatioNotComputed)
            && r.xr.complex_thevenin.is_err()
            && r.xr.separate_rx.is_err(),
        &format!("{r:?}"),
    );
    let capacitive = spec(
        &["gnd", "s", "f"],
        vec![
            source("e", "s", c(1.0, 0.0)),
            imp("cap", "s", "f", c(1.0, -2.0)),
        ],
    );
    let r = ok("follow/capacitive", peak(&capacitive, &at("f")));
    verdict(
        "follow/negative-ratio-no-factor",
        r.complex_thevenin == Err(PeakFactorUndefined::NegativeRatio)
            && r.separate_rx == Err(PeakFactorUndefined::NegativeRatio),
        &format!("{r:?}"),
    );
    let bolted = with(
        rl(),
        vec![el(
            "bolt",
            ElementKind::IdealConnection {
                a: "f".into(),
                b: "gnd".into(),
            },
        )],
        &[],
    );
    let r = ok("follow/bolted", peak(&bolted, &at("f")));
    verdict(
        "follow/shorted-driving-point-has-no-current",
        r.i_sym_a.is_none()
            && r.complex_thevenin == Err(PeakFactorUndefined::RatioNotComputed)
            && r.separate_rx == Err(PeakFactorUndefined::RatioNotComputed),
        &format!("{r:?}"),
    );
}

fn scaled(s: &NetworkSpec, k: f64, emf_k: f64) -> NetworkSpec {
    let mut out = s.clone();
    for e in &mut out.elements {
        match &mut e.kind {
            ElementKind::Impedance { z, .. } => *z = z.scale(k),
            ElementKind::TheveninSource { z, emf, .. } => {
                *z = z.scale(k);
                *emf = emf.scale(emf_k);
            }
            ElementKind::IdealSource { emf, .. } => *emf = emf.scale(emf_k),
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
    let loaded = with(rl(), vec![imp("load", "u", "gnd", rl_z(2.0))], &[]);
    for (case, network) in [("rl", rl()), ("b16", b16()), ("loaded", loaded)] {
        let r = ok(case, peak(&network, &at("f")));
        let (complex, separate) = factors(case, &r);
        let i = r.i_sym_a.unwrap_or(f64::NAN);
        for e in [-20, -1, 1, 20] {
            let (k, m) = (2f64.powi(e), 2f64.powi(-e));
            for (what, s, i_k) in [
                ("z", scaled(&network, k, 1.0), m),
                ("emf", scaled(&network, 1.0, k), k),
            ] {
                let q = ok(case, peak(&s, &at("f")));
                let (qc, qs) = factors(case, &q);
                let pass = q.label == r.label
                    && q.i_sym_a.map(f64::to_bits) == Some((i * i_k).to_bits())
                    && qc.factor.to_bits() == complex.factor.to_bits()
                    && qs.factor.to_bits() == separate.factor.to_bits()
                    && qc.peak_a.to_bits() == (complex.peak_a * i_k).to_bits()
                    && qs.peak_a.to_bits() == (separate.peak_a * i_k).to_bits();
                verdict(
                    &format!("bitwise/{case}/{what}-x2^{e}"),
                    pass,
                    &format!("{q:?} vs {r:?}"),
                );
            }
        }
        let mut reversed = network.clone();
        reversed.elements.reverse();
        let q = ok(case, peak(&reversed, &at("f")));
        verdict(
            &format!("bitwise/{case}/element-order"),
            q == r,
            &format!("{q:?} vs {r:?}"),
        );
    }
}

#[test]
fn zip_loads_unknown_nodes_and_cancellation_are_refused() {
    let zip = with(
        rl(),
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
    let out = peak(&zip, &at("f"));
    verdict(
        "refuse/zip-load",
        matches!(&out, Err(AcNetError::NonlinearElement { element }) if element == "motor"),
        &format!("{out:?}"),
    );
    let out = peak(&rl(), &at("nowhere"));
    verdict(
        "refuse/unknown-driving-point",
        matches!(&out, Err(AcNetError::UnknownTerminal { node }) if node == "nowhere"),
        &format!("{out:?}"),
    );
    let gate = CancelGate::new();
    gate.request();
    let out = with_cx(&gate, |cx| peak_equivalent_xr(&b16(), &at("f"), cx));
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
        PEAK_EQUIVALENT_XR_DOMAIN.to_string(),
        PeakLabel::ExactSingleRl.label().to_string(),
        estimate(EstimateReason::CurrentSource {
            element: "x".into(),
        })
        .label()
        .to_string(),
    ];
    for network in [rl(), b16(), near_ratio(1e-11)] {
        texts.push(format!("{:?}", peak(&network, &at("f"))));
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
        "words/domain-labels-and-results",
        hits.is_empty() && count > 200,
        &format!("{} texts, {count} tokens; hits {hits:?}", texts.len()),
    );
}
