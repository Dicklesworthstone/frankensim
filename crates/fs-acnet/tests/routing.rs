//! Backend selection from the assembled matrix (FE B-W1-ACNET-16, plan
//! §6.3.2 and §6.9).
//!
//! - Explicit delta-wye and wye-delta windings at clock numbers 1 and 11, with
//!   each neutral grounding, assemble symmetric: the sparse `LDLᵀ` factor and
//!   dense LU agree on the steady state and on ground faults on both sides.
//! - The clock number chooses nothing: every odd one takes the same backend at
//!   the same size.
//! - A complex-ratio equivalent is not symmetric: dense LU takes it, against
//!   its closed form, and the sparse factor refuses it by name.
//!
//! No-claim boundary: declared `%Z` at one frequency and synthetic networks.
//! One JSONL verdict per case.

use fs_acnet::{
    AcNetError, BackendKind, BankSide, Connection, CoreType, DENSE_N_MAX, Element, ElementKind,
    FaultBranch, NetworkReport, NetworkSpec, PhasorConvention, Symmetry, TerminalCurrent, TestBase,
    ThreePhaseBank, factor, factor_with_backend,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/routing\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 16,
                kernel_id: 0x0b16,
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

fn polar(mag: f64, deg: f64) -> C64 {
    let r = deg.to_radians();
    c(mag * r.cos(), mag * r.sin())
}

fn el(id: &str, kind: ElementKind) -> Element {
    Element {
        id: id.to_string(),
        kind,
    }
}

fn imp(id: &str, a: &str, b: &str, z: C64) -> Element {
    let (a, b) = (a.into(), b.into());
    el(id, ElementKind::Impedance { a, b, z })
}

/// An open-circuit voltage behind an impedance, from `pos` to ground.
fn thevenin(id: &str, pos: &str, emf: C64, z: C64) -> Element {
    let (pos, neg) = (pos.into(), "gnd".into());
    el(id, ElementKind::TheveninSource { pos, neg, emf, z })
}

fn net(nodes: Vec<String>, elements: Vec<Element>) -> NetworkSpec {
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes,
        elements,
    }
}

fn volt(r: &NetworkReport, node: &str) -> C64 {
    let at = r.node_voltages.iter().find(|v| v.node == node);
    at.expect("node").voltage
}

/// The network by one backend: its steady state, and a bolted fault from each
/// of `faulted` to ground.
fn by(spec: &NetworkSpec, backend: BackendKind, faulted: &[&str]) -> (NetworkReport, Vec<C64>) {
    with_cx(|cx| {
        let f = factor_with_backend(spec, backend, cx).expect("a factor");
        let currents = faulted
            .iter()
            .map(|node| {
                let branch = FaultBranch {
                    id: "f".into(),
                    from: (*node).into(),
                    to: "gnd".into(),
                    z_ohm: C64::ZERO,
                };
                let r = f.fault(&[branch], cx).expect("a fault");
                match r.terminals[0].current_into_fault {
                    TerminalCurrent::Computed(i) => i,
                    other @ TerminalCurrent::Indeterminate(_) => panic!("{node}: {other:?}"),
                }
            })
            .collect();
        (f.solve(cx).expect("a solution"), currents)
    })
}

const HIGH_V: f64 = 4_160.0;
const LOW_V: f64 = 480.0;

/// How the wye side's neutral is grounded.
#[derive(Clone, Copy, Debug)]
enum Grounding {
    Solid,
    Impedance,
    Ungrounded,
}

/// A 500 kVA unit behind a grounded 4,160 V source, one side in delta and the
/// other in wye. Both sides carry a line-to-ground charging reactance, which
/// is an ungrounded system's only path to ground, and an unbalanced load.
fn unit(wye_low: bool, clock: u8, grounding: Grounding) -> NetworkSpec {
    let nodes = ["gnd", "H1", "H2", "H3", "a", "b", "c", "n"];
    let wye = Connection::Wye {
        neutral: "n".into(),
    };
    let (high, low) = if wye_low {
        (Connection::Delta, wye)
    } else {
        (wye, Connection::Delta)
    };
    let side = |lines: [&str; 3], connection, v_line_v| BankSide {
        lines: lines.map(String::from),
        connection,
        v_line_v,
        tap: 1.0,
    };
    let bank = ThreePhaseBank {
        s_rated_va: 500_000.0,
        high: side(["H1", "H2", "H3"], high, HIGH_V),
        low: side(["a", "b", "c"], low, LOW_V),
        clock,
        core: CoreType::SinglePhase,
        r_pct: 1.0,
        x_pct: 4.9,
        base: TestBase {
            s_va: 500_000.0,
            taps: [1.0, 1.0],
            reference_temperature_c: 85.0,
        },
        magnetizing: None,
    };
    let mut elements: Vec<Element> = (0..3)
        .map(|k| {
            let emf = polar(HIGH_V / 3f64.sqrt(), -120.0 * f64::from(k));
            let pos = format!("H{}", k + 1);
            thevenin(&format!("s{k}"), &pos, emf, c(0.2, 1.4))
        })
        .collect();
    elements.extend(bank.elements("t").expect("a bank").elements);
    for (k, line) in ["a", "b", "c"].into_iter().enumerate() {
        let next = ["b", "c", "a"][k];
        let r = [2.0, 2.6, 3.1][k];
        elements.push(imp(&format!("x{line}"), line, "gnd", c(0.0, -900.0)));
        elements.push(imp(&format!("load{line}"), line, next, c(r, 0.5)));
    }
    elements.push(match grounding {
        Grounding::Solid => el(
            "g",
            ElementKind::IdealConnection {
                a: "n".into(),
                b: "gnd".into(),
            },
        ),
        Grounding::Impedance => imp("g", "n", "gnd", c(0.4, 1.2)),
        // The neutral's own stray reactance.
        Grounding::Ungrounded => imp("g", "n", "gnd", c(0.0, -40_000.0)),
    });
    net(nodes.map(String::from).to_vec(), elements)
}

/// `angle` in (-180, 180].
fn wrap(angle: f64) -> f64 {
    let turned = angle.rem_euclid(360.0);
    if turned > 180.0 {
        turned - 360.0
    } else {
        turned
    }
}

#[test]
fn explicit_windings_agree_between_the_backends_whatever_their_clock_and_grounding() {
    let units = [
        ("Dyn1", true, 1),
        ("Dyn11", true, 11),
        ("Yd1", false, 1),
        ("Yd11", false, 11),
    ];
    for (name, wye_low, clock) in units {
        for grounding in [
            Grounding::Solid,
            Grounding::Impedance,
            Grounding::Ungrounded,
        ] {
            let case = format!("{name}/{grounding:?}");
            let spec = unit(wye_low, clock, grounding);
            let faulted = ["a", "H1"];
            let (dense, on_dense) = by(&spec, BackendKind::DenseLu, &faulted);
            let (sparse, on_sparse) = by(&spec, BackendKind::SparseLdlt, &faulted);

            let symmetric = [&dense, &sparse].into_iter().all(|r| {
                matches!(r.symmetry, Symmetry::ComplexSymmetric { .. })
                    && r.nonreciprocal_elements.is_empty()
            });
            verdict(
                &format!("{case}/symmetric"),
                symmetric,
                &format!("{:?}", dense.symmetry),
            );

            let gap = dense
                .node_voltages
                .iter()
                .zip(&sparse.node_voltages)
                .fold(0.0, |m, (d, s)| f64::max(m, (d.voltage - s.voltage).abs()));
            let apart = on_dense
                .iter()
                .zip(&on_sparse)
                .fold(0.0, |m, (d, s)| f64::max(m, (*d - *s).abs() / d.abs()));
            verdict(
                &format!("{case}/agree"),
                gap < 1e-9 * HIGH_V && apart < 1e-9,
                &format!("{gap:e} V and {apart:e} of the fault currents apart"),
            );

            // The unit does displace: the low line voltage lags the high one
            // by 30 degrees for each hour, up to the load's drop.
            let line = |x, y| volt(&dense, x) - volt(&dense, y);
            let angle = |v: C64| v.im.atan2(v.re).to_degrees();
            let lag = wrap(angle(line("H1", "H2")) - angle(line("a", "b")));
            let hour = wrap(30.0 * f64::from(clock));
            verdict(
                &format!("{case}/displacement"),
                (lag - hour).abs() < 5.0,
                &format!("{lag} degrees at clock {clock}"),
            );
        }
    }
}

/// `spec` with `links` impedances of `z` in series from `from`, and a load at
/// their end, `end`.
fn with_chain(mut spec: NetworkSpec, from: &str, links: usize, z: C64) -> NetworkSpec {
    let mut last = from.to_string();
    for k in 0..links {
        let next = if k + 1 == links {
            "end".to_string()
        } else {
            format!("k{k}")
        };
        spec.elements
            .push(imp(&format!("link{k}"), &last, &next, z));
        spec.nodes.push(next.clone());
        last = next;
    }
    spec.elements.push(imp("tail", "end", "gnd", c(20.0, 5.0)));
    spec
}

#[test]
fn a_clock_number_never_chooses_the_backend() {
    let z = c(1e-3, 2e-3);
    let total = z.scale(DENSE_N_MAX as f64);
    for clock in [1, 3, 5, 7, 9, 11] {
        let base = || unit(true, clock, Grounding::Solid);
        let solved =
            |spec: &NetworkSpec| with_cx(|cx| factor(spec, cx)?.solve(cx)).expect("a solution");
        let small = solved(&with_chain(base(), "a", 1, total));
        let large = solved(&with_chain(base(), "a", DENSE_N_MAX, z));
        verdict(
            &format!("clock{clock}/backend"),
            small.backend == BackendKind::DenseLu
                && large.backend == BackendKind::SparseLdlt
                && large.unknowns > DENSE_N_MAX,
            &format!(
                "{:?} for {} and {:?} for {} unknowns",
                small.backend, small.unknowns, large.backend, large.unknowns
            ),
        );
        // The chain is one impedance of its links' sum.
        let gap = ["a", "b", "c", "end"].into_iter().fold(0.0, |m, n| {
            f64::max(m, (volt(&small, n) - volt(&large, n)).abs())
        });
        verdict(
            &format!("clock{clock}/lumped"),
            gap < 1e-7 * LOW_V && volt(&small, "end").abs() > 0.5 * LOW_V / 3f64.sqrt(),
            &format!("{gap:e} V apart"),
        );
    }
}

/// A positive-sequence phase shifter: series admittance `y` behind an ideal
/// ratio `a : 1`, with exciting admittance `ym` at `h`. Its admittance matrix
/// `[[y / |a|² + ym, -y / a*], [-y / a, y]]` is given to a two-conductor
/// series element to ground as the inverse impedance.
fn complex_ratio(a: C64, y: C64, ym: C64) -> ([C64; 4], Element) {
    let own = y.scale(1.0 / a.norm_sq()) + ym;
    let admittance = [own, -(y / a.conj()), -(y / a), y];
    let det = y * ym;
    let z = vec![
        y / det,
        -admittance[1] / det,
        -admittance[2] / det,
        own / det,
    ];
    let kind = ElementKind::Series {
        from: vec!["h".into(), "x".into()],
        to: vec!["gnd".into(), "gnd".into()],
        z,
        shunt_half: None,
    };
    (admittance, el("shifter", kind))
}

#[test]
fn a_complex_ratio_equivalent_takes_dense_lu() {
    let (y, ym) = (c(4.0, -12.0), c(0.02, -0.15));
    let (admittance, shifter) = complex_ratio(polar(1.0, 30.0), y, ym);
    let (zs, zl) = (c(0.05, 0.2), c(6.0, 1.5));
    let nodes = || ["gnd", "h", "x"].map(String::from).to_vec();
    let spec = net(
        nodes(),
        vec![
            thevenin("s", "h", c(240.0, 0.0), zs),
            shifter.clone(),
            imp("load", "x", "gnd", zl),
        ],
    );
    let r = with_cx(|cx| factor(&spec, cx)?.solve(cx)).expect("a solution");
    let named = r.nonreciprocal_elements == ["shifter"];
    let class = matches!(r.symmetry, Symmetry::Nonsymmetric { .. });
    verdict(
        "shifter/dense",
        r.backend == BackendKind::DenseLu && class && named,
        &format!("{:?} {:?}", r.symmetry, r.nonreciprocal_elements),
    );

    // Closed form: eliminate x, then h.
    let one = C64::ONE;
    let [hh, hx, xh, xx] = admittance;
    let across = -xh / (xx + one / zl);
    let vh = c(240.0, 0.0) / zs / (one / zs + hh + hx * across);
    let vx = across * vh;
    let gap = (volt(&r, "h") - vh).abs().max((volt(&r, "x") - vx).abs());
    let lag = wrap((vh / vx).im.atan2((vh / vx).re).to_degrees());
    verdict(
        "shifter/closed_form",
        gap < 1e-9 * 240.0 && (lag - 30.0).abs() < 3.0,
        &format!("{gap:e} V apart, {lag} degrees"),
    );

    let refused = |spec: &NetworkSpec, stated: bool| {
        with_cx(|cx| {
            if stated {
                factor_with_backend(spec, BackendKind::SparseLdlt, cx).err()
            } else {
                factor(spec, cx).err()
            }
        })
    };
    for (case, spec, stated) in [
        ("shifter/sparse_refused", spec.clone(), true),
        (
            "shifter/large_refused",
            with_chain(spec.clone(), "x", DENSE_N_MAX, c(1e-3, 2e-3)),
            false,
        ),
    ] {
        let e = refused(&spec, stated);
        let named = matches!(&e, Some(AcNetError::SparseNonsymmetric { row, column, elements, .. })
            if row == "h" && column == "x" && elements == &["shifter"]);
        verdict(case, named, &format!("{e:?}"));
    }

    // With h held by an ideal source, the one unknown makes a symmetric
    // matrix: the matrix decides, and both backends take it.
    let held = net(
        nodes(),
        vec![
            el(
                "s",
                ElementKind::IdealSource {
                    pos: "h".into(),
                    neg: "gnd".into(),
                    emf: c(240.0, 0.0),
                },
            ),
            shifter,
            imp("load", "x", "gnd", zl),
        ],
    );
    let expect = across * c(240.0, 0.0);
    for backend in [BackendKind::DenseLu, BackendKind::SparseLdlt] {
        let (r, _) = by(&held, backend, &[]);
        let ok = matches!(r.symmetry, Symmetry::ComplexSymmetric { .. })
            && r.nonreciprocal_elements == ["shifter"]
            && (volt(&r, "x") - expect).abs() < 1e-9 * 240.0;
        verdict(
            &format!("shifter/held/{backend:?}"),
            ok,
            &format!("{:?} V, {:?}", volt(&r, "x"), r.symmetry),
        );
    }
}
