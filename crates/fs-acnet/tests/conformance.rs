//! fs-acnet conformance (B-W0-ACNET-01, B-W1-ACNET-02 slice 1): O0
//! structural invariants, O1 closed-form oracles computed independently of
//! the nodal solve, and planted negatives for every refusal class. The
//! constraint-stamped solve is held to the node-merging one on the same
//! networks, and to the same refusals. One JSONL verdict per case.
//!
//! No-claim boundary: these cases show the linear algebra and the merging
//! close on small networks with known answers. They are not evidence that
//! any real installation's impedances, or the linear model, are right.

use fs_acnet::{
    AcNetError, Element, ElementCurrents, ElementKind, IndeterminateReason, NetworkReport,
    NetworkSpec, PhasorConvention, Symmetry, assemble, solve, solve_constraint_stamped,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;
use fs_qty::semantic::{PhasorAmplitude, PhasorTimeSign};

/// One JSONL verdict. The detail is written escaped, since Debug text of
/// reports and errors carries quotes.
fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/conformance\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

const fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

fn polar(mag: f64, deg: f64) -> C64 {
    let r = deg.to_radians();
    c(mag * r.cos(), mag * r.sin())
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

fn tie(id: &str, a: &str, b: &str) -> Element {
    el(
        id,
        ElementKind::IdealConnection {
            a: a.into(),
            b: b.into(),
        },
    )
}

fn draw(id: &str, from: &str, current: C64) -> Element {
    el(
        id,
        ElementKind::CurrentSource {
            from: from.into(),
            to: "gnd".into(),
            current,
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
    run_by(spec, solve)
}

/// A solve entry point: [`solve`] or [`solve_constraint_stamped`].
type Solver = fn(&NetworkSpec, &Cx<'_>) -> Result<NetworkReport, AcNetError>;

fn run_by(spec: &NetworkSpec, solver: Solver) -> Result<NetworkReport, AcNetError> {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 7,
                kernel_id: 4100,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        solver(spec, &cx)
    })
}

fn v(r: &NetworkReport, node: &str) -> C64 {
    r.node_voltages
        .iter()
        .find(|n| n.node == node)
        .map(|n| n.voltage)
        .expect("node in report")
}

fn currents<'a>(r: &'a NetworkReport, id: &str) -> &'a ElementCurrents {
    &r.elements
        .iter()
        .find(|e| e.id == id)
        .expect("element in report")
        .currents
}

fn computed(r: &NetworkReport, id: &str) -> Vec<C64> {
    match currents(r, id) {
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

#[test]
fn o1_voltage_divider() {
    let (z1, z2) = (c(1.0, 1.0), c(2.0, 0.0));
    let s = spec(
        &["gnd", "src", "mid"],
        vec![
            src("vs", "src", c(120.0, 0.0)),
            imp("z1", "src", "mid", z1),
            imp("z2", "mid", "gnd", z2),
        ],
    );
    let r = run(&s).unwrap();
    let expect = c(120.0, 0.0) * z2 / (z1 + z2);
    verdict(
        "o1-divider/v-mid",
        close(v(&r, "mid"), expect, 1e-13),
        &format!("{:?}", v(&r, "mid")),
    );
    let i = c(120.0, 0.0) / (z1 + z2);
    verdict(
        "o1-divider/source-current",
        close(computed(&r, "vs")[0], -i, 1e-13),
        "source delivers I = V/(z1+z2)",
    );
    integrity("o1-divider", &r);
}

#[test]
fn o1_radial_path_sum_drop() {
    // Feeder n0 -> n1 -> n2 -> n3 with fixed-phasor branch loads. The drop
    // to node k is sum over segments s <= k of z_s times the current
    // carried by s (all loads at or beyond s).
    let segs = [c(0.05, 0.02), c(0.08, 0.03), c(0.1, 0.04)];
    let loads = [c(30.0, -10.0), c(20.0, -5.0), c(12.0, -8.0)];
    let mut e = vec![src("vs", "n0", c(240.0, 0.0))];
    for k in 0..3 {
        e.push(imp(
            &format!("seg{k}"),
            &format!("n{k}"),
            &format!("n{}", k + 1),
            segs[k],
        ));
        e.push(draw(&format!("load{k}"), &format!("n{}", k + 1), loads[k]));
    }
    let r = run(&spec(&["gnd", "n0", "n1", "n2", "n3"], e)).unwrap();
    let mut drop = C64::ZERO;
    for k in 0..3 {
        let carried = loads[k..].iter().fold(C64::ZERO, |a, &b| a + b);
        drop = drop + segs[k] * carried;
        let node = format!("n{}", k + 1);
        verdict(
            "o1-radial/node-voltage",
            close(v(&r, &node), c(240.0, 0.0) - drop, 1e-13),
            &node,
        );
    }
    integrity("o1-radial", &r);
}

#[test]
fn o1_mutual_coupling_induced_voltage() {
    // Conductor 1 feeds a load; conductor 2 is grounded at the sending end
    // and open at the far end, so I2 = 0 and V_r2 = -Z21 * I1.
    let (z11, z21, z22) = (c(0.2, 0.6), c(0.05, 0.25), c(0.2, 0.6));
    let zl = c(10.0, 2.0);
    let line = el(
        "line",
        ElementKind::Series {
            from: vec!["s1".into(), "s2".into()],
            to: vec!["r1".into(), "r2".into()],
            z: vec![z11, z21, z21, z22],
            shunt_half: None,
        },
    );
    let s = spec(
        &["gnd", "s1", "s2", "r1", "r2"],
        vec![
            src("vs", "s1", c(120.0, 0.0)),
            tie("bond", "s2", "gnd"),
            line,
            imp("load", "r1", "gnd", zl),
        ],
    );
    let r = run(&s).unwrap();
    let i1 = c(120.0, 0.0) / (z11 + zl);
    verdict(
        "o1-mutual/load-voltage",
        close(v(&r, "r1"), zl * i1, 1e-12),
        "V_r1 = Z_L I1",
    );
    verdict(
        "o1-mutual/induced-voltage",
        close(v(&r, "r2"), -(z21 * i1), 1e-12),
        &format!("{:?}", v(&r, "r2")),
    );
    verdict(
        "o1-mutual/symmetric-assembly",
        matches!(r.symmetry, Symmetry::ComplexSymmetric { .. }),
        "Z21 = Z12",
    );
    integrity("o1-mutual", &r);
}

#[test]
fn o1_split_phase_neutral_current() {
    // 120/240 split phase referenced to the neutral (gnd): L1-N, L2-N and
    // L1-L2 loads. The neutral carries I_a + I_b (the leg imbalance).
    let (v1, v2) = (c(120.0, 0.0), c(-120.0, 0.0));
    let (za, zb, zc) = (c(14.4, 2.0), c(28.8, 0.0), c(9.6, 4.0));
    let s = spec(
        &["gnd", "l1", "l2"],
        vec![
            src("leg1", "l1", v1),
            src("leg2", "l2", v2),
            imp("a", "l1", "gnd", za),
            imp("b", "l2", "gnd", zb),
            imp("c", "l1", "l2", zc),
        ],
    );
    let r = run(&s).unwrap();
    let (ia, ib, ic) = (v1 / za, v2 / zb, (v1 - v2) / zc);
    let i1 = computed(&r, "leg1")[0];
    let i2 = computed(&r, "leg2")[0];
    verdict(
        "o1-split/leg1",
        close(-i1, ia + ic, 1e-13),
        "L1 delivers I_a + I_c",
    );
    verdict(
        "o1-split/leg2",
        close(-i2, ib - ic, 1e-13),
        "L2 delivers I_b - I_c",
    );
    verdict(
        "o1-split/neutral",
        close(-(i1 + i2), ia + ib, 1e-13),
        "neutral return = I_a + I_b",
    );
    integrity("o1-split", &r);
}

#[test]
fn o1_lost_neutral_shift_millman() {
    // The load-side neutral m reaches the source neutral only through Z_n.
    // Millman: V_m = (V1/Za + V2/Zb) / (1/Za + 1/Zb + 1/Zn). A large Z_n
    // (a failing neutral) shifts the lightly loaded leg toward 240 V.
    let (v1, v2) = (c(120.0, 0.0), c(-120.0, 0.0));
    let (za, zb) = (c(7.2, 0.0), c(72.0, 0.0));
    for (label, zn) in [("sound", c(0.01, 0.0)), ("failing", c(50.0, 0.0))] {
        let s = spec(
            &["gnd", "l1", "l2", "m"],
            vec![
                src("leg1", "l1", v1),
                src("leg2", "l2", v2),
                imp("a", "l1", "m", za),
                imp("b", "l2", "m", zb),
                imp("neutral", "m", "gnd", zn),
            ],
        );
        let r = run(&s).unwrap();
        let num = v1 / za + v2 / zb;
        let den = za.recip() + zb.recip() + zn.recip();
        let vm = num / den;
        verdict("o1-neutral/millman", close(v(&r, "m"), vm, 1e-12), label);
        let leg_b = (v2 - v(&r, "m")).abs();
        let ok = if label == "failing" {
            leg_b > 180.0
        } else {
            (leg_b - 120.0).abs() < 1.0
        };
        verdict(
            "o1-neutral/leg-b-voltage",
            ok,
            &format!("{label} {leg_b:.2} V"),
        );
        integrity("o1-neutral", &r);
    }
}

#[test]
fn o1_three_phase_unbalanced_wye() {
    // 208Y/120 source, unbalanced wye load whose star point s is tied to
    // the source neutral through Z_n. Millman for V_s; line currents from
    // (V_k - V_s)/Z_k.
    let vs = [polar(120.0, 0.0), polar(120.0, -120.0), polar(120.0, 120.0)];
    let zl = [c(10.0, 3.0), c(6.0, 1.0), c(15.0, -2.0)];
    let zn = c(0.5, 0.2);
    let mut e = Vec::new();
    for k in 0..3 {
        e.push(src(&format!("ph{k}"), &format!("p{k}"), vs[k]));
        e.push(imp(&format!("load{k}"), &format!("p{k}"), "s", zl[k]));
    }
    e.push(imp("zn", "s", "gnd", zn));
    let r = run(&spec(&["gnd", "p0", "p1", "p2", "s"], e)).unwrap();
    let num = (0..3).fold(C64::ZERO, |a, k| a + vs[k] / zl[k]);
    let den = (0..3).fold(zn.recip(), |a, k| a + zl[k].recip());
    let star = num / den;
    verdict(
        "o1-wye/star-point",
        close(v(&r, "s"), star, 1e-12),
        "Millman",
    );
    let mut sum = C64::ZERO;
    for k in 0..3 {
        let i = (vs[k] - star) / zl[k];
        sum = sum + i;
        verdict(
            "o1-wye/line-current",
            close(computed(&r, &format!("load{k}"))[0], i, 1e-12),
            &format!("phase {k}"),
        );
    }
    verdict(
        "o1-wye/neutral-current",
        close(computed(&r, "zn")[0], sum, 1e-12),
        "I_n = sum of line currents",
    );
    // Balanced load: the star point sits at the neutral.
    let mut e = Vec::new();
    for (k, vk) in vs.iter().copied().enumerate() {
        e.push(src(&format!("ph{k}"), &format!("p{k}"), vk));
        e.push(imp(
            &format!("load{k}"),
            &format!("p{k}"),
            "s",
            c(10.0, 3.0),
        ));
    }
    e.push(imp("zn", "s", "gnd", zn));
    let r = run(&spec(&["gnd", "p0", "p1", "p2", "s"], e)).unwrap();
    verdict(
        "o1-wye/balanced-star-at-neutral",
        v(&r, "s").abs() < 1e-11,
        &format!("{:e}", v(&r, "s").abs()),
    );
    integrity("o1-wye", &r);
}

#[test]
fn o1_thevenin_source() {
    let (emf, zs, zl) = (c(240.0, 0.0), c(0.1, 0.3), c(5.0, 1.0));
    let s = spec(
        &["gnd", "t"],
        vec![
            el(
                "gen",
                ElementKind::TheveninSource {
                    pos: "t".into(),
                    neg: "gnd".into(),
                    emf,
                    z: zs,
                },
            ),
            imp("load", "t", "gnd", zl),
        ],
    );
    let r = run(&s).unwrap();
    let i = emf / (zs + zl);
    verdict(
        "o1-thevenin/terminal",
        close(v(&r, "t"), zl * i, 1e-13),
        "V = Z_L I",
    );
    let p_load = r
        .elements
        .iter()
        .find(|e| e.id == "load")
        .unwrap()
        .power_absorbed
        .unwrap();
    let p_gen = r
        .elements
        .iter()
        .find(|e| e.id == "gen")
        .unwrap()
        .power_absorbed
        .unwrap();
    verdict(
        "o1-thevenin/source-absorbs",
        close(p_gen, -(emf * i.conj()) + zs.scale(i.norm_sq()), 1e-12) && p_gen.re < 0.0,
        "-(E conj I) + |I|^2 Z_s, net delivering",
    );
    verdict(
        "o1-thevenin/closure",
        (p_gen + p_load).abs() <= 1e-12 * p_load.abs(),
        "source + load = 0",
    );
    integrity("o1-thevenin", &r);
}

#[test]
fn o0_passivity_and_balance() {
    // Passive network: every impedance absorbs P >= 0 and the sources
    // supply exactly what the network absorbs.
    let s = spec(
        &["gnd", "a", "b", "c", "d"],
        vec![
            src("vs", "a", polar(277.0, 10.0)),
            imp("ab", "a", "b", c(0.3, 0.9)),
            imp("bc", "b", "c", c(0.4, -0.2)),
            imp("bd", "b", "d", c(0.2, 0.5)),
            imp("cg", "c", "gnd", c(12.0, 4.0)),
            imp("dg", "d", "gnd", c(8.0, -6.0)),
            imp("cd", "c", "d", c(3.0, 0.0)),
        ],
    );
    let r = run(&s).unwrap();
    let passive = r
        .elements
        .iter()
        .filter(|e| e.id != "vs")
        .all(|e| e.power_absorbed.unwrap().re >= 0.0);
    verdict(
        "o0-passivity/p-nonnegative",
        passive,
        "every impedance absorbs",
    );
    integrity("o0-passivity", &r);
    verdict(
        "o0-passivity/evidence-estimated",
        matches!(&r.evidence, fs_evidence::Color::Estimated { dispersion, .. } if dispersion.is_infinite()),
        "never Verified",
    );
}

#[test]
fn o0_symmetry_detected_from_assembly() {
    let mk = |z12: C64, z21: C64| {
        spec(
            &["gnd", "s1", "s2", "r1", "r2"],
            vec![
                src("v1", "s1", c(120.0, 0.0)),
                src("v2", "s2", c(0.0, 120.0)),
                el(
                    "line",
                    ElementKind::Series {
                        from: vec!["s1".into(), "s2".into()],
                        to: vec!["r1".into(), "r2".into()],
                        z: vec![c(0.2, 0.5), z12, z21, c(0.2, 0.5)],
                        shunt_half: Some(vec![c(0.0, 1e-4), C64::ZERO, C64::ZERO, c(0.0, 1e-4)]),
                    },
                ),
                imp("l1", "r1", "gnd", c(10.0, 0.0)),
                imp("l2", "r2", "gnd", c(10.0, 0.0)),
            ],
        )
    };
    let sym = assemble(&mk(c(0.05, 0.2), c(0.05, 0.2))).unwrap();
    let n = sym.unknowns();
    let m = sym.matrix();
    let exact = (0..n).all(|r| (0..n).all(|k| m[r * n + k] == m[k * n + r]));
    verdict(
        "o0-symmetry/reciprocal-is-symmetric",
        exact,
        "bitwise Y = Y^T",
    );
    let r = run(&mk(c(0.05, 0.2), c(0.07, 0.1))).unwrap();
    verdict(
        "o0-symmetry/nonreciprocal-detected",
        matches!(r.symmetry, Symmetry::Nonsymmetric { .. }),
        &format!("{:?}", r.symmetry),
    );
    integrity("o0-symmetry", &r);
}

#[test]
fn o0_permutation_invariance() {
    let base = || {
        vec![
            src("vs", "a", c(120.0, 0.0)),
            imp("ab", "a", "b", c(0.3, 0.4)),
            imp("bg", "b", "gnd", c(6.0, 2.0)),
            imp("bc", "b", "c", c(0.2, 0.1)),
            imp("cg", "c", "gnd", c(4.0, -1.0)),
            tie("cd", "c", "d"),
        ]
    };
    let r1 = run(&spec(&["gnd", "a", "b", "c", "d"], base())).unwrap();
    let mut rev = base();
    rev.reverse();
    let r2 = run(&spec(&["d", "c", "b", "a", "gnd"], rev.clone())).unwrap();
    verdict(
        "o0-permutation/bitwise-identical",
        r1 == r2,
        "reordered nodes and elements",
    );
    let r3 = run_by(
        &spec(&["gnd", "a", "b", "c", "d"], base()),
        solve_constraint_stamped,
    );
    let r4 = run_by(
        &spec(&["d", "c", "b", "a", "gnd"], rev),
        solve_constraint_stamped,
    );
    verdict(
        "o0-permutation/stamped-bitwise-identical",
        r3.is_ok() && r3 == r4,
        "reordered nodes and elements",
    );
}

#[test]
fn o0_exact_ideal_merging() {
    let s = spec(
        &["gnd", "a", "b", "c"],
        vec![
            src("vs", "a", c(120.0, 0.0)),
            imp("ab", "a", "b", c(1.0, 0.0)),
            tie("bus", "b", "c"),
            imp("cg", "c", "gnd", c(3.0, 0.0)),
            el(
                "sw",
                ElementKind::Switch {
                    a: "a".into(),
                    b: "c".into(),
                    closed: false,
                },
            ),
        ],
    );
    let r = run(&s).unwrap();
    verdict(
        "o0-merge/bitwise-equal-voltages",
        v(&r, "b") == v(&r, "c"),
        "b and c are one group",
    );
    verdict(
        "o0-merge/divider",
        close(v(&r, "c"), c(90.0, 0.0), 1e-13),
        "120 * 3/4",
    );
    verdict(
        "o0-merge/groups-reported",
        r.merged_groups == vec![vec!["b".to_string(), "c".to_string()]],
        &format!("{:?}", r.merged_groups),
    );
    // The tie feeds cg alone: 90 V / 3 ohm, from b into c.
    let bus = computed(&r, "bus");
    verdict(
        "o0-merge/tie-current-by-kcl",
        close(bus[0], c(30.0, 0.0), 1e-13) && bus[1] == -bus[0],
        &format!("{bus:?}"),
    );
    verdict(
        "o0-merge/open-switch-carries-nothing",
        computed(&r, "sw") == vec![C64::ZERO, C64::ZERO],
        "open",
    );
    // Closing the switch shorts z_ab: c rises to the source voltage.
    let mut closed = s.clone();
    closed.elements[4].kind = ElementKind::Switch {
        a: "a".into(),
        b: "c".into(),
        closed: true,
    };
    let r = run(&closed).unwrap();
    verdict(
        "o0-merge/closed-switch",
        v(&r, "c") == c(120.0, 0.0),
        &format!("{:?}", v(&r, "c")),
    );
}

#[test]
fn o0_parallel_ideal_sources() {
    let s = spec(
        &["gnd", "a", "b"],
        vec![
            src("v1", "a", c(120.0, 0.0)),
            src("v2", "b", c(120.0, 0.0)),
            tie("t", "a", "b"),
            imp("load", "a", "gnd", c(10.0, 0.0)),
        ],
    );
    let r = run(&s).unwrap();
    verdict(
        "o0-parallel/indeterminate-split",
        matches!(
            currents(&r, "v1"),
            ElementCurrents::Indeterminate(IndeterminateReason::ParallelIdealSources)
        ) && r.residuals.power_balance_abs.is_none(),
        "split undetermined; balance not claimed",
    );
    verdict(
        "o0-parallel/tie-on-the-source-loop",
        matches!(
            currents(&r, "t"),
            ElementCurrents::Indeterminate(IndeterminateReason::ParallelIdealSources)
        ),
        &format!("{:?}", currents(&r, "t")),
    );
}

/// An ideal source from `pos` to `neg` (`src` fixes `neg` at gnd).
fn src_on(id: &str, pos: &str, neg: &str, emf: C64) -> Element {
    el(
        id,
        ElementKind::IdealSource {
            pos: pos.into(),
            neg: neg.into(),
            emf,
        },
    )
}

#[test]
fn o1_tie_currents_by_kcl() {
    // A tie chain b - c - d - e behind z_ab, a load to gnd at each node.
    // The group voltage is the divider over the parallel loads, and each
    // tie carries the loads beyond it. "ed" runs against the chain, so
    // the current into it at e is negative.
    let (rb, rc, rd, re) = (2.0, 4.0, 5.0, 10.0);
    let s = spec(
        &["gnd", "a", "b", "c", "d", "e"],
        vec![
            src("vs", "a", c(100.0, 0.0)),
            imp("ab", "a", "b", c(1.0, 0.0)),
            tie("bc", "b", "c"),
            tie("cd", "c", "d"),
            tie("ed", "e", "d"),
            imp("bg", "b", "gnd", c(rb, 0.0)),
            imp("cg", "c", "gnd", c(rc, 0.0)),
            imp("dg", "d", "gnd", c(rd, 0.0)),
            imp("eg", "e", "gnd", c(re, 0.0)),
        ],
    );
    let r = run(&s).unwrap();
    let g = 1.0 / rb + 1.0 / rc + 1.0 / rd + 1.0 / re;
    let vg = 100.0 * (1.0 / g) / (1.0 + 1.0 / g);
    let want = [
        ("bc", vg * (1.0 / rc + 1.0 / rd + 1.0 / re)),
        ("cd", vg * (1.0 / rd + 1.0 / re)),
        ("ed", -vg / re),
    ];
    for (id, i) in want {
        let got = computed(&r, id);
        verdict(
            &format!("o1-tie-chain/{id}"),
            close(got[0], c(i, 0.0), 1e-13) && got[1] == -got[0],
            &format!("{got:?} vs {i}"),
        );
    }
    integrity("o1-tie-chain", &r);

    // An ideal source whose negative terminal is bonded to the reference
    // through a tie: the load current comes back through the bond, so the
    // bond's current at n equals the source's at pos.
    let z = c(8.0, 6.0);
    let s = spec(
        &["gnd", "a", "n"],
        vec![
            src_on("vs", "a", "n", c(120.0, 0.0)),
            tie("bond", "n", "gnd"),
            imp("ld", "a", "gnd", z),
        ],
    );
    let r = run(&s).unwrap();
    let (bond, vs) = (computed(&r, "bond"), computed(&r, "vs"));
    verdict(
        "o1-bonded-neg/bond-returns-the-load",
        close(bond[0], -(c(120.0, 0.0) / z), 1e-13) && close(bond[0], vs[0], 1e-13),
        &format!("bond {bond:?}, vs {vs:?}"),
    );
    integrity("o1-bonded-neg", &r);
}

#[test]
fn o1_tie_loops_are_indeterminate_and_their_bridges_are_not() {
    // Two parallel bonds x = y, and the tail y - z beyond them.
    let s = spec(
        &["gnd", "a", "x", "y", "z"],
        vec![
            src("vs", "a", c(120.0, 0.0)),
            imp("ax", "a", "x", c(1.0, 0.0)),
            tie("p1", "x", "y"),
            tie("p2", "y", "x"),
            imp("yg", "y", "gnd", c(5.0, 0.0)),
            tie("tail", "y", "z"),
            imp("zg", "z", "gnd", c(7.0, 0.0)),
        ],
    );
    let r = run(&s).unwrap();
    let element = |id: &str| r.elements.iter().find(|e| e.id == id).unwrap();
    for id in ["p1", "p2"] {
        verdict(
            &format!("o1-bond-loop/{id}-indeterminate"),
            matches!(
                currents(&r, id),
                ElementCurrents::Indeterminate(IndeterminateReason::IdealLoop)
            ) && element(id).power_absorbed == Some(C64::ZERO),
            &format!("{:?}", element(id)),
        );
    }
    let tail = computed(&r, "tail");
    verdict(
        "o1-bond-loop/tail-by-kcl",
        close(tail[0], v(&r, "z") / c(7.0, 0.0), 1e-13),
        &format!("{tail:?}"),
    );
    integrity("o1-bond-loop", &r);
}

/// The largest deviation between two solves of one network, relative to
/// each value's scale (at least 1).
fn deviation(a: &NetworkReport, b: &NetworkReport) -> Option<f64> {
    let rel = |x: C64, y: C64| (x - y).abs() / x.abs().max(y.abs()).max(1.0);
    let mut worst = 0.0_f64;
    for (p, q) in a.node_voltages.iter().zip(&b.node_voltages) {
        if p.node != q.node {
            return None;
        }
        worst = worst.max(rel(p.voltage, q.voltage));
    }
    for (p, q) in a.elements.iter().zip(&b.elements) {
        if p.id != q.id {
            return None;
        }
        match (&p.currents, &q.currents) {
            (ElementCurrents::Computed(x), ElementCurrents::Computed(y)) if x.len() == y.len() => {
                for (&i, &j) in x.iter().zip(y) {
                    worst = worst.max(rel(i, j));
                }
            }
            (ElementCurrents::Indeterminate(x), ElementCurrents::Indeterminate(y)) if x == y => {}
            _ => return None,
        }
        match (p.power_absorbed, q.power_absorbed) {
            (Some(x), Some(y)) => worst = worst.max(rel(x, y)),
            (None, None) => {}
            _ => return None,
        }
    }
    (a.node_voltages.len() == b.node_voltages.len() && a.elements.len() == b.elements.len())
        .then_some(worst)
}

/// O0: node merging and constraint stamping agree on `s`: every voltage,
/// every element's currents (or the same reason) and power, to rounding.
fn merging_equals_stamping(case: &str, s: &NetworkSpec) -> NetworkReport {
    let merged = run(s).unwrap();
    let stamped = run_by(s, solve_constraint_stamped).unwrap();
    let worst = deviation(&merged, &stamped);
    verdict(
        &format!("o0-stamping/{case}/agrees"),
        worst.is_some_and(|w| w <= 1e-11),
        &format!("{worst:?}"),
    );
    verdict(
        &format!("o0-stamping/{case}/models"),
        merged.domain.model == "linear-phasor-nodal-v1"
            && stamped.domain.model == "linear-phasor-mna-v1",
        stamped.domain.model,
    );
    integrity(&format!("o0-stamping/{case}/merged"), &merged);
    integrity(&format!("o0-stamping/{case}/stamped"), &stamped);
    merged
}

#[test]
#[allow(clippy::too_many_lines)] // One network per constraint pattern.
fn o0_merging_equals_stamping() {
    // A 120/240 service: the neutral n bonded to gnd by the main bonding
    // jumper, feeders to a subpanel whose neutral sn and ground bar sg are
    // kept apart, and a 1 kohm insulation fault from s1 to the subpanel
    // enclosure. The fault current comes home over the EGC and the MBJ.
    let feeder = c(0.05, 0.02);
    let service = spec(
        &["gnd", "n", "l1", "l2", "s1", "s2", "sn", "sg", "encl"],
        vec![
            tie("mbj", "n", "gnd"),
            src_on("leg1", "l1", "n", c(120.0, 0.0)),
            src_on("leg2", "l2", "n", c(-120.0, 0.0)),
            imp("f1", "l1", "s1", feeder),
            imp("f2", "l2", "s2", feeder),
            imp("fn", "n", "sn", feeder),
            imp("egc", "gnd", "sg", c(0.08, 0.02)),
            tie("bar", "sg", "encl"),
            imp("la", "s1", "sn", c(14.4, 2.0)),
            imp("lb", "s2", "sn", c(28.8, 0.0)),
            imp("lc", "s1", "s2", c(9.6, 4.0)),
            imp("leak", "s1", "encl", c(1000.0, 0.0)),
        ],
    );
    let r = merging_equals_stamping("service", &service);
    let (mbj, egc, bar, leak) = (
        computed(&r, "mbj"),
        computed(&r, "egc"),
        computed(&r, "bar"),
        computed(&r, "leak"),
    );
    // The fault current leaves leak into encl and enters bar there (KCL at
    // encl); the MBJ current is a KCL difference of leg currents near 25 A,
    // hence the absolute 1e-11 A.
    verdict(
        "o0-stamping/service/fault-path",
        close(mbj[0], egc[0], 1e-11) && close(bar[1], -leak[1], 1e-12),
        &format!("mbj {mbj:?} egc {egc:?} bar {bar:?} leak {leak:?}"),
    );

    // A line with shunt admittance at both ends; the source's negative is
    // bonded to gnd, so the bond returns exactly the line's charging current.
    let line = spec(
        &["gnd", "n", "a", "b"],
        vec![
            src_on("vs", "a", "n", c(240.0, 0.0)),
            tie("bond", "n", "gnd"),
            el(
                "line",
                ElementKind::Series {
                    from: vec!["a".into()],
                    to: vec!["b".into()],
                    z: vec![c(0.2, 0.5)],
                    shunt_half: Some(vec![c(0.0, 1e-3)]),
                },
            ),
            imp("ld", "b", "n", c(10.0, 3.0)),
        ],
    );
    let r = merging_equals_stamping("line-shunt", &line);
    let (bond, ln) = (computed(&r, "bond"), computed(&r, "line"));
    verdict(
        "o0-stamping/line-shunt/bond-returns-charging",
        close(bond[1], ln[0] + ln[1], 1e-12),
        &format!("bond {bond:?} line {ln:?}"),
    );

    // Two parallel bonds and a tie triangle: loops, with a bridge between.
    let loops = spec(
        &["gnd", "a", "x", "y", "p", "q", "r"],
        vec![
            src("vs", "a", c(120.0, 0.0)),
            imp("ax", "a", "x", c(1.0, 0.5)),
            tie("p1", "x", "y"),
            tie("p2", "y", "x"),
            imp("yg", "y", "gnd", c(5.0, 0.0)),
            tie("yp", "y", "p"),
            tie("pq", "p", "q"),
            tie("qr", "q", "r"),
            tie("rp", "r", "p"),
            imp("qg", "q", "gnd", c(7.0, 1.0)),
        ],
    );
    let r = merging_equals_stamping("loops", &loops);
    verdict(
        "o0-stamping/loops/bridge-between-loops",
        close(computed(&r, "yp")[0], v(&r, "q") / c(7.0, 1.0), 1e-12),
        &format!("{:?}", currents(&r, "yp")),
    );

    // Parallel ideal sources, and a three-terminal Series with mutual
    // coupling, both solved by each path.
    let parallel = spec(
        &["gnd", "a", "b"],
        vec![
            src("v1", "a", c(120.0, 0.0)),
            src("v2", "b", c(120.0, 0.0)),
            tie("t", "a", "b"),
            imp("load", "a", "gnd", c(10.0, 0.0)),
        ],
    );
    merging_equals_stamping("parallel-sources", &parallel);
    let coupled = spec(
        &["gnd", "a1", "a2", "b1", "b2", "m"],
        vec![
            src("v1", "a1", polar(120.0, 0.0)),
            src("v2", "a2", polar(120.0, -120.0)),
            el(
                "pair",
                ElementKind::Series {
                    from: vec!["a1".into(), "a2".into()],
                    to: vec!["b1".into(), "b2".into()],
                    z: vec![c(0.3, 0.8), c(0.0, 0.3), c(0.0, 0.3), c(0.3, 0.8)],
                    shunt_half: None,
                },
            ),
            tie("b2m", "b2", "m"),
            imp("l1", "b1", "gnd", c(12.0, 4.0)),
            imp("l2", "m", "gnd", c(9.0, 0.0)),
            imp("l12", "b1", "m", c(30.0, -5.0)),
        ],
    );
    merging_equals_stamping("coupled", &coupled);
}

#[test]
fn o0_stamping_refuses_a_system_past_the_dense_limit() {
    // 2050 nodes in one tie chain: one unknown group when merged, but
    // 2051 voltages (every node but gnd) and 2050 constraint currents (the
    // source and 2049 ties) when stamped.
    let names: Vec<String> = (0..2050).map(|i| format!("n{i:04}")).collect();
    let mut nodes: Vec<&str> = vec!["gnd", "a"];
    nodes.extend(names.iter().map(String::as_str));
    let mut elements = vec![
        src("vs", "a", c(10.0, 0.0)),
        imp("feed", "a", "n0000", c(1.0, 0.0)),
        imp("load", "n2049", "gnd", c(1.0, 0.0)),
    ];
    elements.extend(
        names
            .windows(2)
            .map(|w| tie(&format!("t{}", &w[0][1..]), &w[0], &w[1])),
    );
    let s = spec(&nodes, elements);
    let merged = run(&s);
    let stamped = run_by(&s, solve_constraint_stamped);
    verdict(
        "o0-stamping/too-large",
        merged.is_ok()
            && matches!(stamped, Err(AcNetError::TooLarge { count, .. }) if count == 2051 + 2050),
        &format!("{:?}", stamped.err()),
    );
}

/// A planted negative: label, the spec, and the refusal it must produce.
type Case = (&'static str, NetworkSpec, fn(&AcNetError) -> bool);

#[test]
#[allow(clippy::too_many_lines)] // One planted negative per refusal variant.
fn refusals_are_typed() {
    let ok = || {
        vec![
            src("vs", "a", c(120.0, 0.0)),
            imp("ag", "a", "gnd", c(10.0, 0.0)),
        ]
    };
    let nodes = ["gnd", "a"];
    let mut cases: Vec<Case> = Vec::new();

    let mut s = spec(&nodes, ok());
    s.convention.time_sign = PhasorTimeSign::MinusIOmegaT;
    cases.push(("convention-time-sign", s, |e| {
        matches!(e, AcNetError::ConventionMismatch { .. })
    }));
    let mut s = spec(&nodes, ok());
    s.convention.amplitude = PhasorAmplitude::Peak;
    cases.push(("convention-amplitude", s, |e| {
        matches!(e, AcNetError::ConventionMismatch { .. })
    }));
    let mut s = spec(&nodes, ok());
    s.frequency_hz = 0.0;
    cases.push(("frequency", s, |e| {
        matches!(e, AcNetError::InvalidFrequency { .. })
    }));
    let mut s = spec(&nodes, ok());
    s.reference = "earth".into();
    cases.push(("reference", s, |e| {
        matches!(e, AcNetError::UnknownReference { .. })
    }));
    cases.push(("duplicate-node", spec(&["gnd", "a", "a"], ok()), |e| {
        matches!(e, AcNetError::DuplicateNode { .. })
    }));
    let mut e = ok();
    e.push(imp("ag", "a", "gnd", c(5.0, 0.0)));
    cases.push(("duplicate-element", spec(&nodes, e), |e| {
        matches!(e, AcNetError::DuplicateElement { .. })
    }));
    let mut e = ok();
    e.push(imp("ax", "a", "x", c(5.0, 0.0)));
    cases.push(("unknown-node", spec(&nodes, e), |e| {
        matches!(e, AcNetError::UnknownNode { .. })
    }));
    cases.push(("floating-node", spec(&["gnd", "a", "lonely"], ok()), |e| {
        matches!(e, AcNetError::FloatingNode { .. })
    }));
    let mut e = ok();
    e.push(imp("zero", "a", "gnd", C64::ZERO));
    cases.push(("zero-impedance", spec(&nodes, e), |e| {
        matches!(e, AcNetError::ZeroImpedance { .. })
    }));
    let mut e = ok();
    e.push(imp("nan", "a", "gnd", c(f64::NAN, 0.0)));
    cases.push(("non-finite", spec(&nodes, e), |e| {
        matches!(e, AcNetError::NonFinite { .. })
    }));
    let mut e = ok();
    e.push(imp("self", "a", "a", c(1.0, 0.0)));
    cases.push(("self-loop", spec(&nodes, e), |e| {
        matches!(e, AcNetError::DegenerateElement { .. })
    }));
    let mut e = ok();
    e.push(imp("pq", "p", "q", c(1.0, 0.0)));
    cases.push(("floating-island", spec(&["gnd", "a", "p", "q"], e), |e| {
        matches!(e, AcNetError::FloatingIsland { nodes } if nodes == &["p".to_string(), "q".to_string()])
    }));
    let mut e = ok();
    e.push(src("vs2", "b", c(100.0, 0.0)));
    e.push(tie("ab", "a", "b"));
    cases.push(("inconsistent-ideal", spec(&["gnd", "a", "b"], e), |e| {
        matches!(e, AcNetError::InconsistentIdealSource { .. })
    }));
    let mut e = ok();
    e.push(tie("short", "a", "gnd"));
    cases.push(("shorted-ideal", spec(&nodes, e), |e| {
        matches!(e, AcNetError::InconsistentIdealSource { .. })
    }));
    let mut e = ok();
    e.push(el(
        "float-src",
        ElementKind::IdealSource {
            pos: "a".into(),
            neg: "b".into(),
            emf: c(1.0, 0.0),
        },
    ));
    e.push(imp("bg", "b", "gnd", c(1.0, 0.0)));
    cases.push(("ideal-not-referenced", spec(&["gnd", "a", "b"], e), |e| {
        matches!(e, AcNetError::Unsupported { .. })
    }));
    let mut e = ok();
    e.push(el(
        "sing",
        ElementKind::Series {
            from: vec!["a".into(), "a".into()],
            to: vec!["b".into(), "b".into()],
            z: vec![c(1.0, 0.0), c(1.0, 0.0), c(1.0, 0.0), c(1.0, 0.0)],
            shunt_half: None,
        },
    ));
    e.push(imp("bg", "b", "gnd", c(1.0, 0.0)));
    cases.push(("singular-series", spec(&["gnd", "a", "b"], e), |e| {
        matches!(e, AcNetError::SingularSeriesImpedance { .. })
    }));
    let mut e = ok();
    e.push(el(
        "shape",
        ElementKind::Series {
            from: vec!["a".into()],
            to: vec!["b".into()],
            z: vec![c(1.0, 0.0), c(1.0, 0.0)],
            shunt_half: None,
        },
    ));
    cases.push(("series-shape", spec(&["gnd", "a", "b"], e), |e| {
        matches!(e, AcNetError::BadSeriesShape { .. })
    }));
    // Parallel LC exactly resonant at the solve frequency, driven by a
    // current source: y = -j/2 + j/2 = 0 exactly.
    cases.push((
        "resonant-rank-loss",
        spec(
            &["gnd", "a"],
            vec![
                imp("l", "a", "gnd", c(0.0, 2.0)),
                imp("c", "a", "gnd", c(0.0, -2.0)),
                draw("drive", "a", c(1.0, 0.0)),
            ],
        ),
        |e| matches!(e, AcNetError::NumericalRankLoss { .. }),
    ));

    for (name, s, check) in cases {
        let got = run(&s);
        let pass = got.as_ref().err().is_some_and(check);
        verdict(&format!("refuse/{name}"), pass, &format!("{got:?}"));
        // The constraint-stamped solve refuses the same input the same way.
        let stamped = run_by(&s, solve_constraint_stamped);
        verdict(
            &format!("refuse/{name}/stamped"),
            stamped.as_ref().err().is_some_and(check),
            &format!("{stamped:?}"),
        );
    }
}

#[test]
fn cancellation_is_honoured() {
    let gate = CancelGate::new();
    gate.request();
    let s = spec(
        &["gnd", "a"],
        vec![
            src("vs", "a", c(1.0, 0.0)),
            imp("ag", "a", "gnd", c(1.0, 0.0)),
        ],
    );
    let got = ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 7,
                kernel_id: 4100,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        );
        (solve(&s, &cx), solve_constraint_stamped(&s, &cx))
    });
    verdict(
        "cancel/requested-before-solve",
        got == (Err(AcNetError::Cancelled), Err(AcNetError::Cancelled)),
        &format!("{got:?}"),
    );
}
