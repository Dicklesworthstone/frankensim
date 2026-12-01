//! fs-acnet conformance (B-W0-ACNET-01, B-W1-ACNET-02 slices 1 to 3): O0
//! structural invariants, O1 closed-form oracles computed independently of
//! the nodal solve, and planted negatives for every refusal class. The
//! constraint-stamped solve is held to the node-merging one on the same
//! networks, and to the same refusals. Thevenin equivalents are held to
//! closed forms (App. B.1), to inserted injections and to the theorem with
//! loads attached. Faults by compensation are held to closed forms
//! (split-phase loops, return splits, App. B.1) and to direct insertion,
//! and bolted canonicalization to its typed outcomes. One JSONL verdict per
//! case.
//!
//! No-claim boundary: these cases show the linear algebra and the merging
//! close on small networks with known answers. They are not evidence that
//! any real installation's impedances, or the linear model, are right.

use fs_acnet::{
    AcNetError, CONDITION_LIMIT, ConditionMethod, Element, ElementCurrents, ElementKind,
    FLOATING_GAUGE_PREDICATE, FaultBranch, FaultReport, GaugeIsland, IndeterminateReason,
    IslandLink, MAX_CONDUCTORS, NetworkReport, NetworkSpec, PhasorConvention, RedundantConstraint,
    RedundantKind, Symmetry, TerminalCurrent, TheveninAtBus, assemble, factor, solve,
    solve_constraint_stamped,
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
    with_cx(&CancelGate::new(), |cx| solver(spec, cx))
}

/// Run `f` with a deterministic execution context polling `gate`.
fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            gate,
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
        f(&cx)
    })
}

/// The Thevenin equivalent of `spec` at `terminals`, from a fresh factor.
fn thevenin_at(spec: &NetworkSpec, terminals: &[&str]) -> Result<TheveninAtBus, AcNetError> {
    let terminals: Vec<String> = terminals.iter().map(|t| (*t).to_string()).collect();
    with_cx(&CancelGate::new(), |cx| {
        factor(spec, cx)?.thevenin(&terminals, cx)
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
    merging_equals_stamping("coupled", &coupled_pair());
}

/// Two phases through a mutually coupled pair (reciprocal: the mutual
/// terms are equal), one far end tied on, loads between them and to gnd.
fn coupled_pair() -> NetworkSpec {
    spec(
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
    )
}

#[test]
fn o1_thevenin_divider_and_held_terminals() {
    let (z1, z2) = (c(1.0, 1.0), c(2.0, 0.0));
    let s = spec(
        &["gnd", "src", "mid"],
        vec![
            src("vs", "src", c(120.0, 0.0)),
            imp("z1", "src", "mid", z1),
            imp("z2", "mid", "gnd", z2),
        ],
    );
    let t = thevenin_at(&s, &["mid", "src", "gnd"]).unwrap();
    // The divider's driving point is z1 || z2 behind 120 z2 / (z1 + z2).
    verdict(
        "o1-thevenin-divider/driving-point",
        close(t.z_ohm[0], z1 * z2 / (z1 + z2), 1e-13),
        &format!("{:?}", t.z_ohm[0]),
    );
    verdict(
        "o1-thevenin-divider/open-circuit",
        close(t.v_open[0], c(120.0, 0.0) * z2 / (z1 + z2), 1e-13)
            && t.v_open[0] == v(&run(&s).unwrap(), "mid"),
        &format!("{:?}", t.v_open),
    );
    // src is held by the ideal source and gnd is the reference: their rows
    // and columns are exactly zero, and their open-circuit voltages exact.
    let held = (1..9).all(|e| t.z_ohm[e] == C64::ZERO);
    verdict(
        "o1-thevenin-divider/held-terminals",
        held && t.v_open[1] == c(120.0, 0.0) && t.v_open[2] == C64::ZERO,
        &format!("{:?}", t.z_ohm),
    );
}

/// App. B.1's switchboard: three 277 V phases, each an ideal source behind
/// the transformer's series reactance, and with `motors` the 1,500 kVA
/// motor group (X''d = 0.17 pu on its own base, E'' equal to the no-load
/// prefault voltage) as a Thevenin source at each phase of the bus.
fn b1_switchboard(z_pct: f64, pu: f64, motors: bool) -> NetworkSpec {
    let v = pu * 480.0 / 3.0_f64.sqrt();
    let z_t = c(0.0, z_pct * 480.0 * 480.0 / 2.0e6);
    let z_m = c(0.0, 0.17 * 480.0 * 480.0 / 1.5e6);
    let mut elements = Vec::new();
    for (p, deg) in [("a", 0.0), ("b", -120.0), ("c", 120.0)] {
        let emf = polar(v, deg);
        elements.push(src(&format!("v{p}"), &format!("s{p}"), emf));
        elements.push(imp(&format!("x{p}"), &format!("s{p}"), p, z_t));
        if motors {
            elements.push(el(
                &format!("m{p}"),
                ElementKind::TheveninSource {
                    pos: p.into(),
                    neg: "gnd".into(),
                    emf,
                    z: z_m,
                },
            ));
        }
    }
    spec(&["gnd", "sa", "sb", "sc", "a", "b", "c"], elements)
}

/// One App. B.1 case: name, %Z, prefault voltage in pu, with the motor
/// group, the closed-form bolted current per phase, and B.1's printed value.
type B1Case = (&'static str, f64, f64, bool, f64, f64);

/// App. B.1's eight corner cases. I_FL = 2,000 kVA / (sqrt 3 x 480 V), and
/// the motor group adds 1,500 kVA / (sqrt 3 x 480 V x 0.17). B.1 prints
/// the currents rounded to the ampere (47,490 and 58,634 from rounded
/// intermediates).
fn b1_cases() -> [B1Case; 8] {
    let i_fl = 2.0e6 / (3.0_f64.sqrt() * 480.0);
    let i_m = 1.5e6 / (3.0_f64.sqrt() * 480.0 * 0.17);
    let (c57, ul) = (0.0575 * 0.925, 0.0575 * 0.90);
    [
        ("c57-nameplate", 0.0575, 1.0, false, i_fl / 0.0575, 41_837.0),
        ("c57-z-low", c57, 1.0, false, i_fl / c57, 45_229.0),
        ("c57-corner", c57, 1.05, false, 1.05 * i_fl / c57, 47_490.0),
        ("ul1561-z-low", ul, 1.0, false, i_fl / ul, 46_486.0),
        ("ul1561-corner", ul, 1.05, false, 1.05 * i_fl / ul, 48_810.0),
        (
            "c57-nameplate-motors",
            0.0575,
            1.0,
            true,
            i_fl / 0.0575 + i_m,
            52_450.0,
        ),
        (
            "c57-z-low-motors",
            c57,
            1.0,
            true,
            i_fl / c57 + i_m,
            55_842.0,
        ),
        (
            "c57-corner-motors",
            c57,
            1.05,
            true,
            1.05 * (i_fl / c57 + i_m),
            58_634.0,
        ),
    ]
}

#[test]
fn o1_b1_transformer_on_an_infinite_bus() {
    // The bolted three-phase current of each phase is |V_open / Z_th|.
    for (name, z_pct, pu, motors, want, printed) in b1_cases() {
        let t = thevenin_at(&b1_switchboard(z_pct, pu, motors), &["a", "b", "c"]).unwrap();
        let currents: Vec<f64> = (0..3)
            .map(|i| (t.v_open[i] / t.z_ohm[i * 3 + i]).abs())
            .collect();
        // The phases share no impedance: every transfer term is exactly 0.
        let decoupled = (0..9)
            .filter(|e| e % 4 != 0)
            .all(|e| t.z_ohm[e] == C64::ZERO);
        verdict(
            &format!("o1-b1/{name}"),
            decoupled
                && currents
                    .iter()
                    .all(|&i| (i - want).abs() <= 1e-12 * want && (i - printed).abs() <= 1.0),
            &format!("{currents:?} vs {want} (printed {printed})"),
        );
    }
}

/// A network that is not reciprocal (the Series' mutual terms differ), with
/// a Thevenin source, a current source, a grounded shunt and a tie.
fn nonreciprocal_network() -> NetworkSpec {
    spec(
        &["gnd", "s", "a1", "a2", "x", "y", "w", "n"],
        vec![
            src("vs", "s", c(230.0, 0.0)),
            imp("fa1", "s", "a1", c(0.1, 0.2)),
            el(
                "ts",
                ElementKind::TheveninSource {
                    pos: "a2".into(),
                    neg: "gnd".into(),
                    emf: polar(230.0, -120.0),
                    z: c(0.2, 0.6),
                },
            ),
            el(
                "pair",
                ElementKind::Series {
                    from: vec!["a1".into(), "a2".into()],
                    to: vec!["x".into(), "y".into()],
                    z: vec![c(0.4, 0.9), c(0.05, 0.3), c(0.1, 0.2), c(0.5, 1.1)],
                    shunt_half: Some(vec![c(0.0, 1e-3), C64::ZERO, C64::ZERO, c(0.0, 1.5e-3)]),
                },
            ),
            imp("xn", "x", "n", c(8.0, 2.0)),
            imp("ng", "n", "gnd", c(0.5, 0.0)),
            tie("yw", "y", "w"),
            imp("wg", "w", "gnd", c(12.0, -3.0)),
            draw("d", "x", c(3.0, -1.0)),
        ],
    )
}

#[test]
fn o0_thevenin_columns_are_injection_responses() {
    // Column j is the change of every terminal voltage when one ampere is
    // injected at terminal j: checked against solves with the injection
    // inserted. The network is not reciprocal, so a transposed or
    // mis-indexed matrix fails.
    let s = nonreciprocal_network();
    let terminals = ["x", "y", "w", "n"];
    let k = terminals.len();
    let t = thevenin_at(&s, &terminals).unwrap();
    let base = run(&s).unwrap();
    let mut worst = 0.0_f64;
    for (j, tj) in terminals.iter().enumerate() {
        let mut injected = s.clone();
        injected.elements.push(el(
            "inject",
            ElementKind::CurrentSource {
                from: "gnd".into(),
                to: (*tj).into(),
                current: C64::ONE,
            },
        ));
        let r = run(&injected).unwrap();
        for (i, ti) in terminals.iter().enumerate() {
            let dv = v(&r, ti) - v(&base, ti);
            worst = worst.max((dv - t.z_ohm[i * k + j]).abs());
        }
    }
    verdict(
        "o0-thevenin/columns-are-injections",
        worst <= 1e-10,
        &format!("largest |dV - Z| {worst:e} V on node voltages near 230 V"),
    );
    let asymmetry = (t.z_ohm[1] - t.z_ohm[k]).abs();
    verdict(
        "o0-thevenin/network-is-nonreciprocal",
        asymmetry > 1e-3,
        &format!("|Z_xy - Z_yx| = {asymmetry:e} ohm"),
    );
    // y and w are one merged node: identical rows, columns and voltages.
    let merged = (0..k).all(|j| t.z_ohm[k + j] == t.z_ohm[2 * k + j])
        && (0..k).all(|i| t.z_ohm[i * k + 1] == t.z_ohm[i * k + 2])
        && t.v_open[1] == t.v_open[2];
    verdict(
        "o0-thevenin/merged-terminals",
        merged,
        &format!("{:?}", t.z_ohm),
    );

    // Thevenin's theorem: loads Z_x (x-gnd), Z_y (y-gnd) and Z_xy (x-y)
    // give V = (I + Z Y_L)^-1 V_open at x and y, by Cramer's rule here.
    let t2 = thevenin_at(&s, &["x", "y"]).unwrap();
    let (zx, zy, zxy) = (c(20.0, 5.0), c(15.0, -2.0), c(40.0, 10.0));
    let one = C64::ONE;
    let yl = [
        one / zx + one / zxy,
        -(one / zxy),
        -(one / zxy),
        one / zy + one / zxy,
    ];
    let z = &t2.z_ohm;
    let m = [
        one + z[0] * yl[0] + z[1] * yl[2],
        z[0] * yl[1] + z[1] * yl[3],
        z[2] * yl[0] + z[3] * yl[2],
        one + z[2] * yl[1] + z[3] * yl[3],
    ];
    let det = m[0] * m[3] - m[1] * m[2];
    let vx = (t2.v_open[0] * m[3] - m[1] * t2.v_open[1]) / det;
    let vy = (m[0] * t2.v_open[1] - m[2] * t2.v_open[0]) / det;
    let mut loaded = s.clone();
    loaded.elements.extend([
        imp("lx", "x", "gnd", zx),
        imp("ly", "y", "gnd", zy),
        imp("lxy", "x", "y", zxy),
    ]);
    let r = run(&loaded).unwrap();
    verdict(
        "o0-thevenin/theorem-with-loads",
        close(v(&r, "x"), vx, 1e-12) && close(v(&r, "y"), vy, 1e-12),
        &format!("x {:?} vs {vx:?}, y {:?} vs {vy:?}", v(&r, "x"), v(&r, "y")),
    );
}

#[test]
fn o0_factor_reuse_and_reciprocity() {
    let s = nonreciprocal_network();
    let terminals = vec!["x".to_string(), "n".to_string()];
    let (r1, r2, t1, t2) = with_cx(&CancelGate::new(), |cx| {
        let f = factor(&s, cx).unwrap();
        (
            f.solve(cx),
            f.solve(cx),
            f.thevenin(&terminals, cx),
            f.thevenin(&terminals, cx),
        )
    });
    verdict(
        "o0-factor/reuse-bitwise",
        r1.is_ok() && r1 == r2 && r1 == run(&s) && t1.is_ok() && t1 == t2,
        "two solves and two Thevenin calls from one factor, and solve()",
    );
    // A reciprocal network has a symmetric impedance matrix.
    let t = thevenin_at(&coupled_pair(), &["b1", "b2", "m"]).unwrap();
    let scale = t.z_ohm.iter().fold(0.0_f64, |m, z| m.max(z.abs()));
    let asymmetry = (0..3)
        .flat_map(|i| (0..3).map(move |j| (i, j)))
        .fold(0.0_f64, |m, (i, j)| {
            m.max((t.z_ohm[i * 3 + j] - t.z_ohm[j * 3 + i]).abs())
        });
    verdict(
        "o0-thevenin/reciprocal-is-symmetric",
        asymmetry <= 1e-12 * scale,
        &format!("max |Z_ij - Z_ji| {asymmetry:e} of {scale:e} ohm"),
    );
}

#[test]
fn thevenin_refusals_and_cancellation() {
    let s = nonreciprocal_network();
    let got = thevenin_at(&s, &["x", "nowhere"]);
    verdict(
        "thevenin-refuse/unknown-terminal",
        matches!(&got, Err(AcNetError::UnknownTerminal { node }) if node == "nowhere"),
        &format!("{got:?}"),
    );
    let got = thevenin_at(&s, &vec!["x"; MAX_CONDUCTORS + 1]);
    verdict(
        "thevenin-refuse/too-many-terminals",
        matches!(got, Err(AcNetError::TooLarge { count, limit, .. })
            if count == MAX_CONDUCTORS + 1 && limit == MAX_CONDUCTORS),
        &format!("{got:?}"),
    );
    // Cancelled after the factor exists: the Thevenin solves poll it.
    let gate = CancelGate::new();
    let got = with_cx(&gate, |cx| {
        let f = factor(&s, cx)?;
        gate.request();
        f.thevenin(&["x".to_string()], cx)
    });
    verdict(
        "thevenin-cancel/after-factor",
        got == Err(AcNetError::Cancelled),
        &format!("{got:?}"),
    );
}

fn through(id: &str, from: &str, to: &str, z: C64) -> FaultBranch {
    FaultBranch {
        id: id.into(),
        from: from.into(),
        to: to.into(),
        z_ohm: z,
    }
}

fn bolted(id: &str, from: &str, to: &str) -> FaultBranch {
    through(id, from, to, C64::ZERO)
}

/// `branches` applied to `spec` by compensation, from a fresh factor.
fn fault_on(spec: &NetworkSpec, branches: &[FaultBranch]) -> Result<FaultReport, AcNetError> {
    with_cx(&CancelGate::new(), |cx| {
        factor(spec, cx)?.fault(branches, cx)
    })
}

fn into_fault(r: &FaultReport, node: &str) -> TerminalCurrent {
    r.terminals
        .iter()
        .find(|t| t.node == node)
        .expect("terminal in report")
        .current_into_fault
}

fn terminal(r: &FaultReport, node: &str) -> C64 {
    match into_fault(r, node) {
        TerminalCurrent::Computed(i) => i,
        other @ TerminalCurrent::Indeterminate(_) => panic!("{node}: {other:?}"),
    }
}

fn branch<'a>(r: &'a FaultReport, id: &str) -> &'a ElementCurrents {
    &r.branches
        .iter()
        .find(|b| b.id == id)
        .expect("branch in report")
        .currents
}

/// The fault's labels, its branch laws, and the post-fault network's KCL
/// and power balance (fault branches included).
fn fault_integrity(case: &str, r: &FaultReport) {
    let scale = r
        .network
        .node_voltages
        .iter()
        .fold(1.0_f64, |m, n| m.max(n.voltage.abs()));
    verdict(
        &format!("{case}/branch-law"),
        r.branch_law_max_abs <= 1e-12 * scale,
        &format!("{:e} V of {scale} V", r.branch_law_max_abs),
    );
    verdict(
        &format!("{case}/labels"),
        r.method == "compensation_incidence"
            && r.fault_model == "as_declared(fixed_linear)"
            && r.network.domain.model == "linear-phasor-fault-compensation-v1"
            && r.network
                .domain
                .predicates
                .contains(&"fault.fixed_linear_as_declared")
            && !r.no_claim.is_empty(),
        r.network.domain.model,
    );
    integrity(case, &r.network);
}

/// The branches inserted as elements: a bolted one as an ideal
/// connection, an impedance one as an impedance.
fn inserted(s: &NetworkSpec, branches: &[FaultBranch]) -> NetworkSpec {
    let mut s = s.clone();
    for b in branches {
        s.elements.push(if b.z_ohm == C64::ZERO {
            tie(&b.id, &b.from, &b.to)
        } else {
            imp(&b.id, &b.from, &b.to, b.z_ohm)
        });
    }
    s
}

/// O0: compensation equals a direct solve with the branches inserted, in
/// every voltage and every determined current (fault branches included),
/// and the two agree on which currents are indeterminate.
fn compensation_equals_insertion(
    case: &str,
    s: &NetworkSpec,
    branches: &[FaultBranch],
) -> FaultReport {
    let r = fault_on(s, branches).unwrap();
    let direct = run(&inserted(s, branches)).unwrap();
    let rel = |x: C64, y: C64| (x - y).abs() / x.abs().max(y.abs()).max(1.0);
    let mut worst = 0.0_f64;
    let mut differ = Vec::new();
    for n in &direct.node_voltages {
        worst = worst.max(rel(v(&r.network, &n.node), n.voltage));
    }
    for e in &direct.elements {
        let ours = r
            .network
            .elements
            .iter()
            .chain(&r.branches)
            .find(|x| x.id == e.id)
            .expect("element or branch");
        match (&ours.currents, &e.currents) {
            (ElementCurrents::Computed(a), ElementCurrents::Computed(b)) => {
                for (&x, &y) in a.iter().zip(b) {
                    worst = worst.max(rel(x, y));
                }
            }
            (ElementCurrents::Indeterminate(_), ElementCurrents::Indeterminate(_)) => {}
            _ => differ.push(e.id.clone()),
        }
    }
    verdict(
        &format!("o0-compensation/{case}/equals-insertion"),
        differ.is_empty() && worst <= 1e-10,
        &format!("largest relative deviation {worst:e}, determinacy differs at {differ:?}"),
    );
    fault_integrity(&format!("o0-compensation/{case}"), &r);
    r
}

/// A hand-built 120/240 V split-phase source: two ideal 120 V legs on a
/// common neutral (the reference), each leg and the neutral behind its own
/// impedance. The service neutral n is bonded to the ground bar g by the
/// main bonding jumper; feeders run to a subpanel whose neutral bar pn and
/// ground bar pe are kept apart. pe is fed by the EGC, and with `raceway`
/// also by a metal raceway in parallel. `loads` adds L1-N, L2-N and L1-L2
/// loads at the subpanel.
fn split_phase_service(loads: bool, raceway: bool) -> NetworkSpec {
    let mut elements = vec![
        src("leg1", "s1", c(120.0, 0.0)),
        src("leg2", "s2", c(-120.0, 0.0)),
        imp("zt1", "s1", "l1", c(0.01, 0.03)),
        imp("zt2", "s2", "l2", c(0.012, 0.032)),
        imp("ztn", "gnd", "n", c(0.008, 0.01)),
        tie("mbj", "n", "g"),
        imp("f1", "l1", "p1", c(0.05, 0.02)),
        imp("f2", "l2", "p2", c(0.055, 0.021)),
        imp("fn", "n", "pn", c(0.05, 0.02)),
        imp("egc", "g", "pe", c(0.08, 0.025)),
    ];
    if raceway {
        elements.push(imp("rw", "g", "pe", c(0.2, 0.15)));
    }
    if loads {
        elements.extend([
            imp("ld1", "p1", "pn", c(14.4, 2.0)),
            imp("ld2", "p2", "pn", c(28.8, 0.0)),
            imp("ld12", "p1", "p2", c(9.6, 4.0)),
        ]);
    }
    spec(
        &[
            "gnd", "s1", "s2", "l1", "l2", "n", "g", "p1", "p2", "pn", "pe",
        ],
        elements,
    )
}

#[test]
fn o1_split_phase_faults_at_a_subpanel() {
    // With no load, each fault current is its source EMF over the series
    // impedance of its loop. The subpanel's N bar is not the reference.
    let (z1, z2, zn) = (c(0.01, 0.03), c(0.012, 0.032), c(0.008, 0.01));
    let (f1, f2, fneu, egc, rw) = (
        c(0.05, 0.02),
        c(0.055, 0.021),
        c(0.05, 0.02),
        c(0.08, 0.025),
        c(0.2, 0.15),
    );
    let (v1, v2) = (c(120.0, 0.0), c(-120.0, 0.0));
    let s = split_phase_service(false, false);

    let r = fault_on(&s, &[bolted("F", "p1", "p2")]).unwrap();
    let want = (v1 - v2) / (z1 + f1 + f2 + z2);
    verdict(
        "o1-split-fault/l1-l2",
        close(terminal(&r, "p1"), want, 1e-12)
            && close(terminal(&r, "p2"), -want, 1e-12)
            && close(computed(&r.network, "fn")[0], C64::ZERO, 1e-12),
        &format!("{:?} vs {want:?}", r.terminals),
    );
    fault_integrity("o1-split-fault/l1-l2", &r);

    for (name, from, emf, leg) in [("l1-n", "p1", v1, z1 + f1), ("l2-n", "p2", v2, z2 + f2)] {
        let r = fault_on(&s, &[bolted("F", from, "pn")]).unwrap();
        let want = emf / (leg + fneu + zn);
        // The neutral feeder brings it back from pn to n.
        verdict(
            &format!("o1-split-fault/{name}"),
            close(terminal(&r, from), want, 1e-12)
                && close(computed(&r.network, "fn")[1], want, 1e-12),
            &format!("{:?} vs {want:?}", r.terminals),
        );
        fault_integrity(&format!("o1-split-fault/{name}"), &r);
    }

    // L1 to the subpanel enclosure: home over the EGC, the MBJ and the
    // neutral impedance; the subpanel neutral carries nothing.
    let r = fault_on(&s, &[bolted("F", "p1", "pe")]).unwrap();
    let want = v1 / (z1 + f1 + egc + zn);
    verdict(
        "o1-split-fault/l1-egc",
        close(terminal(&r, "p1"), want, 1e-12)
            && close(computed(&r.network, "mbj")[1], want, 1e-12)
            && close(computed(&r.network, "fn")[0], C64::ZERO, 1e-12),
        &format!("{:?} vs {want:?}", r.terminals),
    );
    fault_integrity("o1-split-fault/l1-egc", &r);

    // With a raceway beside the EGC, the return splits inversely to their
    // impedances, and the MBJ still carries all of it.
    let r = fault_on(
        &split_phase_service(false, true),
        &[bolted("F", "p1", "pe")],
    )
    .unwrap();
    let parallel = egc * rw / (egc + rw);
    let want = v1 / (z1 + f1 + parallel + zn);
    let (by_egc, by_rw) = (want * rw / (egc + rw), want * egc / (egc + rw));
    verdict(
        "o1-split-fault/return-split",
        close(terminal(&r, "p1"), want, 1e-12)
            && close(computed(&r.network, "egc")[1], by_egc, 1e-12)
            && close(computed(&r.network, "rw")[1], by_rw, 1e-12)
            && close(computed(&r.network, "mbj")[1], want, 1e-12),
        &format!(
            "egc {:?} vs {by_egc:?}, raceway {:?} vs {by_rw:?}",
            computed(&r.network, "egc"),
            computed(&r.network, "rw")
        ),
    );
    fault_integrity("o1-split-fault/return-split", &r);

    // An impedance fault adds its impedance to the loop.
    let rf = c(0.5, 0.0);
    let r = fault_on(&s, &[through("F", "p1", "pn", rf)]).unwrap();
    let want = v1 / (z1 + f1 + fneu + zn + rf);
    let power = r.branches[0].power_absorbed.unwrap();
    verdict(
        "o1-split-fault/l1-n-through-rf",
        close(terminal(&r, "p1"), want, 1e-12) && close(power, rf * want * want.conj(), 1e-12),
        &format!("{:?} vs {want:?}, absorbing {power:?}", r.terminals),
    );
    fault_integrity("o1-split-fault/l1-n-through-rf", &r);
}

#[test]
fn o0_compensation_equals_insertion() {
    let s = split_phase_service(true, true);
    for (case, branches) in [
        ("l1-l2", vec![bolted("F", "p1", "p2")]),
        ("l1-n", vec![bolted("F", "p1", "pn")]),
        ("l2-n", vec![bolted("F", "p2", "pn")]),
        ("l1-egc", vec![bolted("F", "p1", "pe")]),
        ("l1-n-rf", vec![through("F", "p1", "pn", c(0.4, 0.1))]),
        (
            "l1-egc-and-l2-n-rf",
            vec![
                bolted("Fa", "p1", "pe"),
                through("Fb", "p2", "pn", c(0.3, 0.0)),
            ],
        ),
        ("service-l1-to-ground", vec![bolted("F", "l1", "gnd")]),
    ] {
        compensation_equals_insertion(&format!("split/{case}"), &s, &branches);
    }
    // A nonreciprocal network: compensation needs no symmetry.
    let s = nonreciprocal_network();
    for (case, branches) in [
        ("x-gnd", vec![bolted("F", "x", "gnd")]),
        ("x-y", vec![bolted("F", "x", "y")]),
        ("n-w-rf", vec![through("F", "n", "w", c(2.0, -1.0))]),
        (
            "x-n-and-y-gnd-rf",
            vec![
                bolted("Fa", "x", "n"),
                through("Fb", "y", "gnd", c(0.7, 0.2)),
            ],
        ),
    ] {
        compensation_equals_insertion(&format!("nonreciprocal/{case}"), &s, &branches);
    }
}

#[test]
fn o0_bolted_canonicalization() {
    let s = split_phase_service(true, true);

    // L1-L2, L2-N and N-L1 pairwise: rank 2, so N-L1 is a redundant chord.
    // The three branches' split is indeterminate; the terminals' currents
    // equal the one three-terminal fault's, which has the same columns.
    let looped = [
        bolted("A", "p1", "p2"),
        bolted("B", "p2", "pn"),
        bolted("C", "pn", "p1"),
    ];
    let r = compensation_equals_insertion("split/bolted-loop", &s, &looped);
    let three = fault_on(&s, &looped[..2]).unwrap();
    let all_loop = ["A", "B", "C"].iter().all(|id| {
        *branch(&r, id) == ElementCurrents::Indeterminate(IndeterminateReason::BoltedLoop)
    });
    let same_terminals = ["p1", "p2", "pn"]
        .iter()
        .all(|t| close(terminal(&r, t), terminal(&three, t), 1e-12));
    verdict(
        "o0-canonical/bolted-loop",
        all_loop
            && same_terminals
            && r.columns == 2
            && r.diagnoses
                == vec![RedundantConstraint {
                    branch: "C".into(),
                    terminals: ["pn".into(), "p1".into()],
                    kind: RedundantKind::Loop,
                }]
            && r.network.node_voltages == three.network.node_voltages,
        &format!("{:?} / {:?}", r.terminals, r.diagnoses),
    );

    // The same L1-N branch twice: redundant, and the single branch's result.
    let single = fault_on(&s, &[bolted("A", "p1", "pn")]).unwrap();
    let twice = fault_on(&s, &[bolted("A", "p1", "pn"), bolted("B", "p1", "pn")]).unwrap();
    verdict(
        "o0-canonical/repeated-branch",
        twice.diagnoses.len() == 1
            && twice.diagnoses[0].kind == RedundantKind::Loop
            && twice.network.node_voltages == single.network.node_voltages
            && close(terminal(&twice, "p1"), terminal(&single, "p1"), 1e-12)
            && *branch(&twice, "A")
                == ElementCurrents::Indeterminate(IndeterminateReason::BoltedLoop),
        &format!("{:?} vs {:?}", twice.terminals, single.terminals),
    );

    // Across the MBJ's two ends: one node group already. Nothing changes.
    let r = fault_on(&s, &[bolted("F", "n", "g")]).unwrap();
    let base = run(&s).unwrap();
    verdict(
        "o0-canonical/fault-across-ideal-connection",
        r.diagnoses.len() == 1
            && r.diagnoses[0].kind == RedundantKind::FaultAcrossIdealConnection
            && r.columns == 0
            && deviation(&r.network, &base) == Some(0.0)
            && into_fault(&r, "n")
                == TerminalCurrent::Indeterminate(IndeterminateReason::FaultAcrossIdealConnection),
        &format!("{:?} / {:?}", r.diagnoses, r.terminals),
    );

    // Bolted across an ideal source, or between the two legs' sources:
    // no finite solution in the ideal model, refused naming the branch.
    for (case, from, to, residual) in [
        ("across-a-source", "s1", "gnd", 120.0),
        ("between-sources", "s1", "s2", 240.0),
    ] {
        let got = fault_on(&s, &[bolted("F", from, to)]);
        verdict(
            &format!("o0-canonical/{case}"),
            matches!(&got, Err(AcNetError::InconsistentIdealSource { element, emf_residual })
                if element == "F" && (emf_residual - residual).abs() <= 1e-12 * residual),
            &format!("{got:?}"),
        );
    }

    // Two ideal sources at one EMF, bolted together: consistent, so the
    // branch is a redundant chord and nothing else changes.
    let twin = spec(
        &["gnd", "a", "b"],
        vec![
            src("va", "a", c(120.0, 0.0)),
            src("vb", "b", c(120.0, 0.0)),
            imp("la", "a", "gnd", c(10.0, 0.0)),
            imp("lb", "b", "gnd", c(20.0, 0.0)),
        ],
    );
    let r = fault_on(&twin, &[bolted("F", "a", "b")]).unwrap();
    verdict(
        "o0-canonical/between-equal-sources",
        r.diagnoses.len() == 1
            && r.diagnoses[0].kind == RedundantKind::Loop
            && *branch(&r, "F") == ElementCurrents::Indeterminate(IndeterminateReason::BoltedLoop)
            && v(&r.network, "a") == c(120.0, 0.0)
            && v(&r.network, "b") == c(120.0, 0.0),
        &format!("{:?}", r.network.elements),
    );
}

#[test]
fn o1_b1_bolted_faults_by_compensation() {
    // The B.1 switchboard faulted three ways: all three phases authored
    // pairwise (AB, BC, CA: CA is redundant), the three-terminal fault
    // (AB, BC), and line to ground. Every phase's terminal current is the
    // closed form.
    for (name, z_pct, pu, motors, want, printed) in b1_cases() {
        let s = b1_switchboard(z_pct, pu, motors);
        let looped = fault_on(
            &s,
            &[
                bolted("AB", "a", "b"),
                bolted("BC", "b", "c"),
                bolted("CA", "c", "a"),
            ],
        )
        .unwrap();
        let three = fault_on(&s, &[bolted("AB", "a", "b"), bolted("BC", "b", "c")]).unwrap();
        let ground = fault_on(&s, &[bolted("AG", "a", "gnd")]).unwrap();
        let currents: Vec<f64> = ["a", "b", "c"]
            .iter()
            .map(|p| terminal(&looped, p).abs())
            .collect();
        let agree = ["a", "b", "c"]
            .iter()
            .all(|p| close(terminal(&looped, p), terminal(&three, p), 1e-12));
        let to_ground = terminal(&ground, "a").abs();
        verdict(
            &format!("o1-b1-fault/{name}"),
            agree
                && looped.diagnoses.len() == 1
                && currents
                    .iter()
                    .chain([&to_ground])
                    .all(|&i| (i - want).abs() <= 1e-12 * want && (i - printed).abs() <= 1.0),
            &format!(
                "three-phase {currents:?}, to ground {to_ground} vs {want} (printed {printed})"
            ),
        );
        fault_integrity(&format!("o1-b1-fault/{name}/three-phase"), &looped);

        // All three phases to ground, with a redundant AB closing a loop
        // through the reference: a and b come from KCL at their buses, and
        // the reference's share is minus the phases' (balanced: zero).
        let grounded = fault_on(
            &s,
            &[
                bolted("AG", "a", "gnd"),
                bolted("BG", "b", "gnd"),
                bolted("CG", "c", "gnd"),
                bolted("AB", "a", "b"),
            ],
        )
        .unwrap();
        let phases: Vec<f64> = ["a", "b", "c"]
            .iter()
            .map(|p| terminal(&grounded, p).abs())
            .collect();
        let at_reference = terminal(&grounded, "gnd").abs();
        let looped_through_reference = ["AG", "BG", "AB"].iter().all(|id| {
            *branch(&grounded, id)
                == ElementCurrents::Indeterminate(IndeterminateReason::BoltedLoop)
        });
        verdict(
            &format!("o1-b1-fault/{name}/three-phase-to-ground"),
            looped_through_reference
                && phases.iter().all(|&i| (i - want).abs() <= 1e-12 * want)
                && at_reference <= 1e-12 * want,
            &format!("phases {phases:?}, reference {at_reference:e} vs {want}"),
        );

        // Unbalanced: A and B to ground with a redundant AB. Every terminal,
        // the reference's included, equals the loop-free fault's direct sum.
        let ab_g = [bolted("AG", "a", "gnd"), bolted("BG", "b", "gnd")];
        let tree = fault_on(&s, &ab_g).unwrap();
        let looped = fault_on(
            &s,
            &[ab_g[0].clone(), ab_g[1].clone(), bolted("AB", "a", "b")],
        )
        .unwrap();
        verdict(
            &format!("o1-b1-fault/{name}/two-phase-to-ground-loop"),
            looped.diagnoses.len() == 1
                && ["a", "b", "gnd"]
                    .iter()
                    .all(|t| close(terminal(&looped, t), terminal(&tree, t), 1e-12)),
            &format!("{:?} vs {:?}", looped.terminals, tree.terminals),
        );
    }
}

#[test]
fn o0_many_faults_reuse_one_factor() {
    // One factor serves every fault in turn, each bitwise equal to a fault
    // from a fresh factor, and the factor's own steady state is untouched.
    let s = split_phase_service(true, true);
    let faults = [
        vec![bolted("F", "p1", "p2")],
        vec![bolted("F", "p1", "pn")],
        vec![bolted("F", "p2", "pe")],
        vec![through("F", "p1", "pe", c(0.2, 0.0))],
    ];
    let (reused, steady) = with_cx(&CancelGate::new(), |cx| {
        let f = factor(&s, cx).unwrap();
        let reused: Vec<_> = faults.iter().map(|b| f.fault(b, cx)).collect();
        (reused, f.solve(cx))
    });
    let fresh: Vec<_> = faults.iter().map(|b| fault_on(&s, b)).collect();
    verdict(
        "o0-fault/one-factor-many-faults",
        reused.iter().all(Result::is_ok) && reused == fresh && steady == run(&s),
        "four faults from one factor equal fresh factors; its steady state is unchanged",
    );
}

#[test]
fn fault_refusals_and_cancellation() {
    let s = split_phase_service(true, false);
    for (case, branches, ok) in [
        (
            "unknown-node",
            vec![bolted("F", "p1", "nowhere")],
            (|e: &AcNetError| matches!(e, AcNetError::UnknownNode { element, node } if element == "F" && node == "nowhere"))
                as fn(&AcNetError) -> bool,
        ),
        (
            "coincident-terminals",
            vec![bolted("F", "p1", "p1")],
            |e| matches!(e, AcNetError::DegenerateElement { element, .. } if element == "F"),
        ),
        (
            "non-finite-impedance",
            vec![through("F", "p1", "pn", c(f64::NAN, 0.0))],
            |e| matches!(e, AcNetError::NonFinite { field: "z_ohm", .. }),
        ),
        ("empty-id", vec![bolted("", "p1", "pn")], |e| {
            matches!(
                e,
                AcNetError::EmptyName {
                    what: "fault branch",
                    index: 0
                }
            )
        }),
        (
            "duplicate-id",
            vec![bolted("F", "p1", "pn"), bolted("F", "p2", "pn")],
            |e| matches!(e, AcNetError::DuplicateElement { id } if id == "F"),
        ),
        (
            "too-many-branches",
            (0..=MAX_CONDUCTORS)
                .map(|k| bolted(&format!("F{k}"), "p1", "pn"))
                .collect(),
            |e| {
                matches!(
                    e,
                    AcNetError::TooLarge {
                        what: "fault branches",
                        ..
                    }
                )
            },
        ),
    ] {
        let got = fault_on(&s, &branches);
        verdict(
            &format!("fault-refuse/{case}"),
            got.as_ref().is_err_and(ok),
            &format!("{got:?}"),
        );
    }

    // A fault impedance that cancels the driving point: Z_F + A^T Z A = 0
    // exactly, refused as rank loss, never read as a short.
    let divider = spec(
        &["gnd", "src", "mid"],
        vec![
            src("vs", "src", c(120.0, 0.0)),
            imp("z1", "src", "mid", c(1.0, 0.0)),
            imp("z2", "mid", "gnd", c(1.0, 0.0)),
        ],
    );
    // A negative resistance cancels a positive one: both dissipate, with
    // opposite signs, so the mode is not lossless.
    let got = fault_on(&divider, &[through("F", "mid", "gnd", c(-0.5, 0.0))]);
    verdict(
        "fault-refuse/rank-loss",
        matches!(&got, Err(AcNetError::FaultRankLoss(r))
            if r.method == ConditionMethod::ExactZeroPivot
                && r.terminals == ["gnd", "mid"]
                && !r.lossless_resonance_suspected),
        &format!("{got:?}"),
    );
    // A lossless LC path resonant at the solve frequency, no ideal source
    // anywhere (plan §6.3.5, R04): the inductor's Thevenin j2 ohm against
    // a -j2 ohm fault. Rank loss with the hint, never an inconsistent
    // ideal source.
    let tank = spec(
        &["gnd", "mid"],
        vec![
            imp("l", "mid", "gnd", c(0.0, 2.0)),
            draw("drive", "mid", c(1.0, 0.0)),
        ],
    );
    let got = fault_on(&tank, &[through("F", "mid", "gnd", c(0.0, -2.0))]);
    verdict(
        "fault-refuse/lossless-resonance",
        matches!(&got, Err(AcNetError::FaultRankLoss(r))
            if r.method == ConditionMethod::ExactZeroPivot
                && r.terminals == ["gnd", "mid"]
                && r.lossless_resonance_suspected),
        &format!("{got:?}"),
    );

    let gate = CancelGate::new();
    let got = with_cx(&gate, |cx| {
        let f = factor(&s, cx)?;
        gate.request();
        f.fault(&[bolted("F", "p1", "pn")], cx)
    });
    verdict(
        "fault-cancel/after-factor",
        got == Err(AcNetError::Cancelled),
        &format!("{got:?}"),
    );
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
        |e| {
            matches!(e, AcNetError::NumericalRankLoss(r)
                if r.method == ConditionMethod::ExactZeroPivot
                    && r.condition_estimate.is_infinite()
                    && r.terminals == ["a"]
                    && r.lossless_resonance_suspected)
        },
    ));
    // The same tank between a and b, one ulp off resonance (y = -j 2^-53
    // S), with b held near the reference by 100 S: no pivot is zero, but
    // κ₁ ≈ 100 / 2^-53, about 9e17, is past the limit of 2^53. The
    // near-null vector is a alone (b carries y/100 of it).
    cases.push((
        "near-resonant-rank-loss",
        spec(
            &["gnd", "a", "b"],
            vec![
                imp("l", "a", "b", c(0.0, 2.0)),
                // 2 + 2^-51, one ulp above 2.
                imp("c", "a", "b", c(0.0, -(2.0 + 2.0 * f64::EPSILON))),
                imp("bg", "b", "gnd", c(0.01, 0.0)),
                draw("drive", "a", c(1.0, 0.0)),
            ],
        ),
        |e| {
            matches!(e, AcNetError::NumericalRankLoss(r)
                if r.method == ConditionMethod::HagerHigham1Norm
                    && r.condition_estimate > CONDITION_LIMIT
                    && r.condition_estimate.is_finite()
                    && r.terminals == ["a"]
                    && r.lossless_resonance_suspected)
        },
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

/// A node set with no admittance path to the reference or an ideal source,
/// and no winding linking it to one (plan §6.3.1 `floating_gauge`, R07): it
/// is solved with its first node by name held at 0 V, never refused and
/// never reported singular, and every quantity that would depend on its
/// common-mode voltage is refused.
#[test]
#[allow(clippy::too_many_lines)] // One network, its gauge shift and its guards.
fn an_isolated_island_is_gauge_fixed_and_guarded() {
    let (z, i) = (c(3.0, 4.0), c(2.0, -1.0));
    // The energized part, and an island p-q that a current source inside
    // it drives: drawn from p, delivered into q, so V_q - V_p = I Z.
    let island = |p: &str, q: &str| {
        spec(
            &["gnd", "a", p, q],
            vec![
                src("vs", "a", c(120.0, 0.0)),
                imp("ag", "a", "gnd", c(10.0, 0.0)),
                imp("pq", p, q, z),
                el(
                    "loop",
                    ElementKind::CurrentSource {
                        from: p.into(),
                        to: q.into(),
                        current: i,
                    },
                ),
            ],
        )
    };
    let s = island("p", "q");
    let r = run(&s).expect("an isolated island solves");
    integrity("isolated", &r);
    verdict(
        "isolated/island",
        r.gauge_islands
            == [GaugeIsland {
                gauge: "p".into(),
                nodes: vec!["p".into(), "q".into()],
                link: IslandLink::Isolated,
            }],
        &format!("{:?}", r.gauge_islands),
    );
    let lv = v(&r, "q") - v(&r, "p");
    verdict(
        "isolated/voltages",
        v(&r, "p") == C64::ZERO && close(lv, i * z, 1e-12) && v(&r, "a") == c(120.0, 0.0),
        &format!(
            "p {:?} q-p {lv:?} (I Z {:?}) a {:?}",
            v(&r, "p"),
            i * z,
            v(&r, "a")
        ),
    );
    let predicates = &r.domain.predicates;
    verdict(
        "isolated/predicate",
        predicates.contains(&FLOATING_GAUGE_PREDICATE)
            && !predicates.contains(&"topology.no_floating_island"),
        &format!("{predicates:?}"),
    );
    // The constraint-stamped solve holds the same gauge node.
    let stamped = run_by(&s, solve_constraint_stamped).expect("stamped solve");
    verdict(
        "isolated/stamped",
        ["a", "p", "q"]
            .iter()
            .all(|n| close(v(&stamped, n), v(&r, n), 1e-12))
            && stamped.gauge_islands == r.gauge_islands,
        &format!("{:?}", stamped.node_voltages),
    );

    // R07: the same island with its other node first by name (s after q)
    // is gauged at q. Shifting every potential by a constant changes no
    // line-to-line voltage, branch current or power.
    let shifted = run(&island("s", "q")).expect("the shifted island solves");
    let same = |id: &str| {
        let (a, b) = (
            r.elements.iter().find(|e| e.id == id).expect("element"),
            shifted
                .elements
                .iter()
                .find(|e| e.id == id)
                .expect("element"),
        );
        let currents = computed(&r, id)
            .iter()
            .zip(computed(&shifted, id))
            .all(|(x, y)| close(*x, y, 1e-12));
        let power = match (a.power_absorbed, b.power_absorbed) {
            (Some(x), Some(y)) => close(x, y, 1e-12),
            (x, y) => x == y,
        };
        currents && power
    };
    verdict(
        "isolated/gauge-shift",
        v(&shifted, "q") == C64::ZERO
            && close(v(&shifted, "q") - v(&shifted, "s"), lv, 1e-12)
            && same("pq")
            && same("loop")
            && shifted.gauge_islands[0].gauge == "q",
        &format!("{:?}", shifted.node_voltages),
    );

    // The guards: a quantity against the reference or across the
    // boundary is refused; one inside the island is computed.
    let refused = |got: Result<(), AcNetError>, node: &str| matches!(&got, Err(AcNetError::IslandCommonMode { node: n, gauge }) if n == node && gauge == "p");
    verdict(
        "isolated/guard-thevenin",
        refused(thevenin_at(&s, &["q"]).map(|_| ()), "q"),
        "thevenin at q",
    );
    verdict(
        "isolated/guard-ground-fault",
        refused(fault_on(&s, &[bolted("F", "q", "gnd")]).map(|_| ()), "q"),
        "q to the reference",
    );
    verdict(
        "isolated/guard-boundary-fault",
        refused(fault_on(&s, &[bolted("F", "p", "a")]).map(|_| ()), "p"),
        "p to a",
    );
    let mut feed = island("p", "q");
    feed.elements.push(el(
        "feed",
        ElementKind::CurrentSource {
            from: "gnd".into(),
            to: "q".into(),
            current: c(1.0, 0.0),
        },
    ));
    verdict(
        "isolated/guard-injection",
        refused(run(&feed).map(|_| ()), "q"),
        "a current source from the reference into q",
    );
    // A bolted fault across the island's impedance carries the loop's
    // whole current: the source delivers I into q, the shorted impedance
    // carries none, so I enters the fault at q and leaves it at p.
    let inside = fault_on(&s, &[bolted("F", "p", "q")]);
    verdict(
        "isolated/fault-inside",
        inside
            .as_ref()
            .is_ok_and(|f| close(terminal(f, "q"), i, 1e-12) && close(terminal(f, "p"), -i, 1e-12)),
        &format!("{inside:?}"),
    );
}
