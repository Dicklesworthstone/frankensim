//! fs-acnet cascade (B-W0-ACNET-01): series elements whose from-side terminals
//! are unknown nodes. In the other suites every series element's from-side
//! sits on a source or a bonded node, so assembly drops the from-rows and the
//! from→to off-diagonal block never enters a solve. Here it does: a source,
//! then series Z1 to a middle node, then series Z2 to the load. V_mid comes
//! from the hand divider, each series element without shunt carries
//! I_from = -I_to, and a reciprocal network assembles to a bitwise-symmetric Y.
//!
//! No-claim boundary: these cases show the series stamp and the solve close on
//! small networks with known answers. They are not evidence that any real
//! installation's impedances, or the linear model, are right.

use fs_acnet::{
    AcNetError, Element, ElementCurrents, ElementKind, NetworkReport, NetworkSpec,
    PhasorConvention, Symmetry, assemble, solve,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/cascade\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":\"{detail}\"}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

const fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

fn close(a: C64, b: C64, tol: f64) -> bool {
    (a - b).abs() <= tol * a.abs().max(b.abs()).max(1.0)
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

fn src(id: &str, pos: &str, emf: C64) -> Element {
    el(
        id,
        ElementKind::IdealSource {
            pos: pos.into(),
            neg: "gnd".into(),
            emf,
        },
    )
}

fn series(id: &str, from: &[&str], to: &[&str], z: Vec<C64>) -> Element {
    el(
        id,
        ElementKind::Series {
            from: from.iter().map(|s| (*s).into()).collect(),
            to: to.iter().map(|s| (*s).into()).collect(),
            z,
            shunt_half: None,
        },
    )
}

fn spec(nodes: &[&str], elements: Vec<Element>) -> NetworkSpec {
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: nodes.iter().map(|s| (*s).to_string()).collect(),
        elements,
    }
}

fn run(spec: &NetworkSpec) -> Result<NetworkReport, AcNetError> {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 7,
                kernel_id: 4101,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        solve(spec, &cx)
    })
}

fn v(r: &NetworkReport, node: &str) -> C64 {
    r.node_voltages
        .iter()
        .find(|n| n.node == node)
        .map(|n| n.voltage)
        .expect("node in report")
}

fn computed(r: &NetworkReport, id: &str) -> Vec<C64> {
    match &r
        .elements
        .iter()
        .find(|e| e.id == id)
        .expect("element in report")
        .currents
    {
        ElementCurrents::Computed(c) => c.clone(),
        other @ ElementCurrents::Indeterminate(..) => panic!("{id}: {other:?}"),
    }
}

fn integrity(case: &str, r: &NetworkReport) {
    verdict(
        &format!("{case}/kcl"),
        r.residuals.kcl_relative <= 1e-12,
        &format!("{:e}", r.residuals.kcl_relative),
    );
    if let Some(p) = r.residuals.power_balance_relative {
        verdict(
            &format!("{case}/power-balance"),
            p <= 1e-12,
            &format!("{p:e}"),
        );
    }
}

/// Every series element without shunt carries the same current in at its
/// from-terminals as out at its to-terminals: `I_from[i] = -I_to[i]`.
fn through_current(case: &str, r: &NetworkReport, id: &str, conductors: usize) -> Vec<C64> {
    let i = computed(r, id);
    verdict(
        &format!("{case}/{id}-terminals"),
        i.len() == 2 * conductors,
        &format!("{} terminal currents", i.len()),
    );
    for k in 0..conductors {
        verdict(
            &format!("{case}/{id}-through-{k}"),
            close(i[k], -i[conductors + k], 1e-12),
            &format!("from {:?} to {:?}", i[k], i[conductors + k]),
        );
    }
    i
}

#[test]
fn o1_cascaded_series_divider() {
    // vs -> Z1 (series) -> mid -> Z2 (series) -> ld -> Z_L -> gnd. Z2's
    // from-side is the unknown node `mid`, so its from-row is solved.
    let vs = c(240.0, 0.0);
    let (z1, z2, zl) = (c(0.12, 0.35), c(0.2, 0.45), c(8.0, 3.0));
    let s = spec(
        &["gnd", "src", "mid", "ld"],
        vec![
            src("vs", "src", vs),
            series("z1", &["src"], &["mid"], vec![z1]),
            series("z2", &["mid"], &["ld"], vec![z2]),
            imp("load", "ld", "gnd", zl),
        ],
    );
    let r = run(&s).unwrap();
    let total = z1 + z2 + zl;
    let i = vs / total;
    verdict(
        "o1-cascade/v-mid",
        close(v(&r, "mid"), vs * (z2 + zl) / total, 1e-12),
        &format!("{:?}", v(&r, "mid")),
    );
    verdict(
        "o1-cascade/v-load",
        close(v(&r, "ld"), vs * zl / total, 1e-12),
        &format!("{:?}", v(&r, "ld")),
    );
    for id in ["z1", "z2"] {
        let terminals = through_current("o1-cascade", &r, id, 1);
        verdict(
            &format!("o1-cascade/{id}-current"),
            close(terminals[0], i, 1e-12),
            "I = V_s / (Z1 + Z2 + Z_L) in at the from-terminal",
        );
    }
    integrity("o1-cascade", &r);
}

#[test]
fn o0_reciprocal_mutual_line_behind_impedances_is_symmetric() {
    // Two sources each reach a mutually coupled two-conductor line through
    // their own impedance, so both of the line's from-nodes are unknowns.
    let (z11, z12, z22) = (c(0.2, 0.6), c(0.05, 0.25), c(0.25, 0.55));
    let s = spec(
        &["gnd", "s1", "s2", "a1", "a2", "b1", "b2"],
        vec![
            src("v1", "s1", c(120.0, 0.0)),
            src("v2", "s2", c(-60.0, 103.923_048_454_132_6)),
            imp("za", "s1", "a1", c(0.05, 0.1)),
            imp("zb", "s2", "a2", c(0.06, 0.12)),
            series(
                "line",
                &["a1", "a2"],
                &["b1", "b2"],
                vec![z11, z12, z12, z22],
            ),
            imp("l1", "b1", "gnd", c(10.0, 2.0)),
            imp("l2", "b2", "gnd", c(12.0, -1.0)),
        ],
    );
    let asm = assemble(&s).unwrap();
    let n = asm.unknowns();
    let m = asm.matrix();
    verdict(
        "o0-mutual-behind/unknowns",
        n == 4,
        &format!("{n} unknowns: a1, a2, b1, b2"),
    );
    let symmetric = (0..n).all(|r| (0..n).all(|k| m[r * n + k] == m[k * n + r]));
    verdict(
        "o0-mutual-behind/reciprocal-is-symmetric",
        symmetric,
        "bitwise Y = Y^T with the line's from-rows assembled",
    );
    let r = run(&s).unwrap();
    verdict(
        "o0-mutual-behind/symmetry-reported",
        matches!(r.symmetry, Symmetry::ComplexSymmetric { .. }),
        &format!("{:?}", r.symmetry),
    );
    let line = through_current("o0-mutual-behind", &r, "line", 2);
    // The line's from-currents are what each feeder impedance delivers.
    let feed_a = (v(&r, "s1") - v(&r, "a1")) / c(0.05, 0.1);
    let feed_b = (v(&r, "s2") - v(&r, "a2")) / c(0.06, 0.12);
    verdict(
        "o0-mutual-behind/feeder-continuity",
        close(line[0], feed_a, 1e-12) && close(line[1], feed_b, 1e-12),
        "I_from equals each feeder's (V_s - V_a) / Z",
    );
    integrity("o0-mutual-behind", &r);
}
