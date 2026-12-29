//! The remaining transformer configurations and system groundings (FE
//! B-W1-ACNET-11, plan §6.3.1), each built from the general coupled unit and
//! ordinary elements, with no element kind of its own (L-10). O1: each
//! against a closed form written here: open delta, open wye-open delta,
//! high-leg delta, Scott-T, a zigzag grounding unit, a buck-boost
//! autotransformer, and a derived system's ground fault for each grounding
//! (solid, high-resistance, impedance, ungrounded, corner-grounded).
//! Planted: wrong connections of the same units. One JSONL verdict per case.
//!
//! No-claim boundary: declared `%Z` at one frequency, independent cores. Not
//! evidence of any real unit's impedances or of a permitted grounding.

use fs_acnet::{
    AcNetError, BankMagnetizing, BankSide, Connection, CoreType, CoupledUnit, Element,
    ElementCurrents, ElementKind, FaultBranch, LeakagePair, Magnetizing, NetworkReport,
    NetworkSpec, PhasorConvention, Rotation, Side, TerminalCurrent, TestBase, ThreePhaseBank,
    Winding, ZERO_SEQUENCE_NOTE, ZeroSequenceMagnetizing, factor, sequence_components, solve,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/configurations\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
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
                seed: 11,
                kernel_id: 0x0b11,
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

fn near(a: C64, b: C64, rel: f64) -> bool {
    (a - b).abs() <= rel * a.abs().max(b.abs())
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

fn tie(id: &str, a: &str, b: &str) -> Element {
    let (a, b) = (a.into(), b.into());
    el(id, ElementKind::IdealConnection { a, b })
}

fn source(id: &str, pos: &str, emf: C64) -> Element {
    let (pos, neg) = (pos.into(), "gnd".into());
    el(id, ElementKind::IdealSource { pos, neg, emf })
}

/// `480Y/277` V, the line-to-neutral voltage of each configuration's supply.
fn v_ln() -> f64 {
    480.0 / 3f64.sqrt()
}

/// Ideal positive-sequence sources on H1, H2 and H3.
fn supply() -> Vec<Element> {
    (0..3)
        .map(|k| {
            let emf = polar(v_ln(), -120.0 * f64::from(k));
            source(&format!("s{k}"), &format!("H{}", k + 1), emf)
        })
        .collect()
}

/// One core of `s_va`: windings `(id, pos, neg, volts)`, and every pair's
/// `(R%, X%)` in the order 01, 02, 12.
fn unit(s_va: f64, windings: &[(&str, &str, &str, f64)], pct: &[(f64, f64)]) -> CoupledUnit {
    let ids: Vec<&str> = windings.iter().map(|w| w.0).collect();
    let pairs = (0..ids.len()).flat_map(|i| (i + 1..ids.len()).map(move |j| (i, j)));
    let pairs: Vec<(usize, usize)> = pairs.collect();
    assert_eq!(pairs.len(), pct.len(), "one %Z per pair");
    CoupledUnit {
        s_rated_va: s_va,
        windings: windings
            .iter()
            .map(|&(id, pos, neg, v_rated_v)| Winding {
                id: id.into(),
                pos: pos.into(),
                neg: neg.into(),
                v_rated_v,
                tap: 1.0,
            })
            .collect(),
        leakage: pairs
            .iter()
            .zip(pct)
            .map(|(&(i, j), &(r_pct, x_pct))| LeakagePair {
                windings: [ids[i].into(), ids[j].into()],
                r_pct,
                x_pct,
                base: TestBase {
                    s_va,
                    taps: [1.0, 1.0],
                    reference_temperature_c: 85.0,
                },
            })
            .collect(),
        magnetizing: None,
    }
}

fn core(id: &str, unit: CoupledUnit) -> Element {
    el(id, ElementKind::CoupledUnit(unit))
}

/// `%Z` in ohms on `v` and `s_va`.
fn ohm((r, x): (f64, f64), v: f64, s_va: f64) -> C64 {
    c(r, x).scale(v * v / s_va / 100.0)
}

fn net(nodes: &[&str], elements: Vec<Element>) -> NetworkSpec {
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".into(),
        nodes: nodes.iter().map(|n| (*n).to_string()).collect(),
        elements,
    }
}

fn run(spec: &NetworkSpec) -> NetworkReport {
    with_cx(|cx| solve(spec, cx)).expect("a solution")
}

fn volt(r: &NetworkReport, node: &str) -> C64 {
    let at = r.node_voltages.iter().find(|v| v.node == node);
    at.expect("node").voltage
}

/// The current into element `id` at its first terminal.
fn amp(r: &NetworkReport, id: &str) -> C64 {
    let e = r.elements.iter().find(|e| e.id == id).expect("element");
    match &e.currents {
        ElementCurrents::Computed(i) => i[0],
        ElementCurrents::Indeterminate(why) => panic!("{id}: {why:?}"),
    }
}

/// A wye load of `z` per phase on a, b and c, with its neutral floating.
fn wye_load(z: C64) -> Vec<Element> {
    ["a", "b", "c"]
        .map(|p| imp(&format!("l{p}"), p, "m", z))
        .to_vec()
}

const S: f64 = 50_000.0;
const PCT: (f64, f64) = (1.2, 1.6);
const LOAD: C64 = c(2.0, 1.0);

/// Two units of `v_h` to 240 V across `h` on the high side and a-b, b-c on
/// the low, corner b grounded, under a wye load; against the closed form for
/// open-circuit voltages `e_ab` and `e_bc` behind each unit's impedance:
/// `(z + 2Z) I_a + Z I_c = E_ab` and `Z I_a + (z + 2Z) I_c = -E_bc`.
fn open_delta(case: &str, h: [(&str, &str); 2], v_h: f64, nodes: &[&str], more: Vec<Element>) {
    let two = |(pos, neg), (x, y)| {
        let windings = [("H", pos, neg, v_h), ("X", x, y, 240.0)];
        unit(S, &windings, &[PCT])
    };
    let mut elements = supply();
    elements.push(core("ab", two(h[0], ("a", "b"))));
    elements.push(core("bc", two(h[1], ("b", "c"))));
    elements.push(tie("corner", "b", "gnd"));
    elements.extend(wye_load(LOAD));
    elements.extend(more);
    let r = run(&net(nodes, elements));
    let open = |(pos, neg)| (volt(&r, pos) - volt(&r, neg)).scale(240.0 / v_h);
    let (e_ab, e_bc) = (open(h[0]), open(h[1]));
    let p = ohm(PCT, 240.0, S) + LOAD.scale(2.0);
    let d = p * p - LOAD * LOAD;
    let ia = (p * e_ab + LOAD * e_bc) / d;
    let ic = -(p * e_bc + LOAD * e_ab) / d;
    let balanced = (e_ab.abs() - 240.0).abs() < 1e-9 && ((e_ab + e_bc).abs() - 240.0).abs() < 1e-9;
    let ok = balanced && near(amp(&r, "la"), ia, 1e-11) && near(amp(&r, "lc"), ic, 1e-11);
    verdict(case, ok, &format!("{} and {} A", ia.abs(), ic.abs()));
}

#[test]
fn open_delta_and_open_wye_banks_follow_their_closed_form() {
    let nodes = ["gnd", "H1", "H2", "H3", "a", "b", "c", "m"];
    open_delta(
        "open_delta",
        [("H1", "H2"), ("H2", "H3")],
        480.0,
        &nodes,
        vec![],
    );
    // Two phases and the neutral on the high side still give a balanced
    // three-phase 240 V set.
    let nodes = ["gnd", "H1", "H2", "H3", "N", "a", "b", "c", "m"];
    open_delta(
        "open_wye_open_delta",
        [("H1", "N"), ("H2", "N")],
        v_ln(),
        &nodes,
        vec![tie("hn", "N", "gnd")],
    );
}

#[test]
fn a_high_leg_delta_has_one_leg_at_root_three_times_120() {
    let bank = |swap: bool| {
        let lighting = unit(
            S,
            &[
                ("H", "H1", "H2", 480.0),
                ("X1X2", "a", "gnd", 120.0),
                ("X2X3", "gnd", "b", 120.0),
            ],
            // The half-to-half pair at 1.5 R and 1.2 X on each half.
            &[(1.8, 1.92), (1.8, 1.92), (2.4, 1.28)],
        );
        let (x, y) = if swap { ("c", "b") } else { ("b", "c") };
        let power = |h: [&str; 2], x: [&str; 2]| {
            unit(
                S,
                &[("H", h[0], h[1], 480.0), ("X", x[0], x[1], 240.0)],
                &[PCT],
            )
        };
        let mut elements = supply();
        elements.push(core("ab", lighting));
        elements.push(core("bc", power(["H2", "H3"], [x, y])));
        elements.push(core("ca", power(["H3", "H1"], ["c", "a"])));
        run(&net(&["gnd", "H1", "H2", "H3", "a", "b", "c"], elements))
    };
    let r = bank(false);
    let v = ["a", "b", "c"].map(|n| volt(&r, n).abs());
    let high = 120.0 * 3f64.sqrt();
    let idle = r.elements.iter().find(|e| e.id == "bc").expect("bc");
    let idle = match &idle.currents {
        ElementCurrents::Computed(i) => i.iter().map(|i| i.abs()).fold(0.0, f64::max),
        ElementCurrents::Indeterminate(_) => f64::NAN,
    };
    let ok = (v[0] - 120.0).abs() < 1e-9
        && (v[1] - 120.0).abs() < 1e-9
        && (v[2] - high).abs() < 1e-9
        && idle < 1e-6;
    verdict("high_leg", ok, &format!("{v:?} V, {idle} A circulating"));
    // Planted: one winding of the closed delta reversed drives a large
    // current round it with nothing connected.
    let circulating = amp(&bank(true), "ca").abs();
    verdict(
        "high_leg_reversed",
        circulating > 100.0,
        &format!("{circulating} A"),
    );
}

#[test]
fn a_scott_t_pair_turns_three_phases_into_two() {
    let tiny = (1e-4, 1e-4);
    let height = 480.0 * 3f64.sqrt() / 2.0;
    let bank = |teaser_v: f64, loads: &[&str]| {
        let main = unit(
            S,
            &[
                ("P1", "H2", "O", 240.0),
                ("P2", "O", "H3", 240.0),
                ("S", "main", "gnd", 120.0),
            ],
            &[tiny, tiny, tiny],
        );
        let windings = [("P", "H1", "O", teaser_v), ("S", "teaser", "gnd", 120.0)];
        let mut elements = supply();
        elements.push(core("m", main));
        elements.push(core("t", unit(S, &windings, &[tiny])));
        for n in loads {
            elements.push(imp(&format!("l.{n}"), n, "gnd", c(3.0, 1.0)));
        }
        run(&net(
            &["gnd", "H1", "H2", "H3", "O", "main", "teaser"],
            elements,
        ))
    };
    let two_phase = |r: &NetworkReport| volt(r, "main") / volt(r, "teaser");
    let r = bank(height, &[]);
    let ok = near(volt(&r, "teaser"), c(120.0, 0.0), 1e-9)
        && near(two_phase(&r), c(0.0, -1.0), 1e-9)
        && near(volt(&r, "O"), polar(v_ln() / 2.0, 180.0), 1e-9);
    verdict("scott_t_voltages", ok, "120 V and 120 V, a quarter turn");
    // Planted: a teaser at the full 480 V turns, not 0.866 of them.
    let short = volt(&bank(480.0, &[]), "teaser").abs();
    let ok = (short - 60.0 * 3f64.sqrt()).abs() < 1e-6;
    verdict("scott_t_full_turns", ok, &format!("{short} V"));

    // Equal loads on both secondaries draw a balanced three-phase current;
    // one load alone does not.
    let unbalance = |loads: &[&str]| {
        let r = bank(height, loads);
        let i = ["s0", "s1", "s2"].map(|id| amp(&r, id));
        let set = sequence_components(i, Rotation::Abc).expect("components");
        set.negative.abs() / set.positive.abs()
    };
    // 2 x (120 V)^2 / |3 + j1 ohm| from three lines at 480 V.
    let lines = 2.0 * 14_400.0 / c(3.0, 1.0).abs() / (3f64.sqrt() * 480.0);
    let r = bank(height, &["main", "teaser"]);
    let i = ["s0", "s1", "s2"].map(|id| amp(&r, id).abs());
    let ok = i.iter().all(|i| (i - lines).abs() < 1e-6 * lines);
    verdict(
        "scott_t_loaded",
        ok,
        &format!("{i:?} A against {lines} A without leakage"),
    );
    let (both, one) = (unbalance(&["main", "teaser"]), unbalance(&["main"]));
    verdict(
        "scott_t_balance",
        both < 1e-4 && (one - 1.0).abs() < 1e-4,
        &format!("I2/I1 {both} with both loads, {one} with one"),
    );
}

#[test]
fn a_zigzag_unit_grounds_an_ungrounded_system() {
    // Each line's path is one core's first winding and the next core's
    // second, reversed. Per phase, with leakage z between a core's windings
    // and magnetizing admittance y across one: Z_0 = z, Z_1 = z + 3/y.
    let (s_core, v_w, pct, rn) = (15_000.0, 160.0, (1.0, 3.0), 1.0);
    let zs = c(0.02, 0.1);
    let grounded = |zigzag: bool| {
        let lines = ["a", "b", "c"];
        let mut elements: Vec<Element> = (0..3)
            .map(|k| {
                el(
                    &format!("s{k}"),
                    ElementKind::TheveninSource {
                        pos: lines[k].into(),
                        neg: "sn".into(),
                        emf: polar(v_ln(), [0.0, -120.0, -240.0][k]),
                        z: zs,
                    },
                )
            })
            .collect();
        for (k, line) in lines.into_iter().enumerate() {
            let own = format!("x{k}");
            let before = format!("x{}", (k + 2) % 3);
            let second = if zigzag {
                ("G", "N", before.as_str(), v_w)
            } else {
                // Planted: the second winding of the same core, not the next.
                ("G", "N", own.as_str(), v_w)
            };
            let windings = [("Z", line, own.as_str(), v_w), second];
            let mut u = unit(s_core, &windings, &[pct]);
            u.magnetizing = Some(Magnetizing {
                winding: "Z".into(),
                g_pct: 0.1,
                b_pct: 0.5,
            });
            elements.push(core(&format!("z{k}"), u));
        }
        elements.push(imp("rn", "N", "gnd", c(rn, 0.0)));
        elements.push(tie("fault", "a", "gnd"));
        let nodes = ["gnd", "a", "b", "c", "sn", "N", "x0", "x1", "x2"];
        amp(&run(&net(&nodes, elements)), "rn").abs()
    };
    let base = v_w * v_w / s_core;
    let z = c(pct.0, pct.1).scale(base / 100.0);
    let y = c(0.001, -0.005).scale(1.0 / base);
    let zm = z + c(3.0, 0.0) / y;
    let z1 = zs * zm / (zs + zm);
    let e = (zm / (zs + zm)).scale(v_ln());
    let expect = (e.scale(3.0) / (z1.scale(2.0) + z + c(3.0 * rn, 0.0))).abs();
    let got = grounded(true);
    verdict(
        "zigzag_ground_fault",
        (got - expect).abs() < 1e-9 * expect,
        &format!("{got} A against {expect}"),
    );
    let wrong = grounded(false);
    verdict(
        "zigzag_miswired",
        (wrong - expect).abs() > 0.05 * expect,
        &format!("{wrong} A"),
    );
}

#[test]
fn a_buck_boost_unit_is_an_autotransformer() {
    // 240 V to 24 V, 1 kVA, its low winding in series with the load.
    let pct = (2.0, 3.0);
    let load = c(10.0, 4.0);
    for (case, x, turns) in [("boost", ("out", "in"), 1.1), ("buck", ("in", "out"), 0.9)] {
        let windings = [("H", "in", "gnd", 240.0), ("X", x.0, x.1, 24.0)];
        let r = run(&net(
            &["gnd", "in", "out"],
            vec![
                source("s", "in", c(240.0, 0.0)),
                core("t", unit(1_000.0, &windings, &[pct])),
                imp("load", "out", "gnd", load),
            ],
        ));
        let i = c(turns * 240.0, 0.0) / (ohm(pct, 24.0, 1_000.0) + load);
        let ok = near(amp(&r, "load"), i, 1e-11) && near(amp(&r, "s"), -i.scale(turns), 1e-11);
        verdict(case, ok, &format!("{} V", volt(&r, "out").abs()));
    }
}

#[test]
fn two_windings_in_series_are_an_autotransformer() {
    // 480 V across two 240 V windings of 10 kVA, 10 ohm from their joint to
    // ground. Each winding carries I and the load 2 I, so 480 V is
    // (4 x 10 ohm + z) I with z the leakage referred to one winding.
    let (pct, load) = ((2.0, 3.0), c(10.0, 0.0));
    let amps = |low: (&str, &str)| {
        let windings = [("A", "in", "tap", 240.0), ("B", low.0, low.1, 240.0)];
        let r = run(&net(
            &["gnd", "in", "tap"],
            vec![
                source("s", "in", c(480.0, 0.0)),
                core("t", unit(10_000.0, &windings, &[pct])),
                imp("load", "tap", "gnd", load),
            ],
        ));
        (amp(&r, "s"), amp(&r, "load"))
    };
    let i = c(480.0, 0.0) / (ohm(pct, 240.0, 10_000.0) + load.scale(4.0));
    let (from_source, to_load) = amps(("tap", "gnd"));
    verdict(
        "autotransformer",
        near(to_load, i.scale(2.0), 1e-11) && near(from_source, -i, 1e-11),
        &format!("{} A to the load", to_load.abs()),
    );
    // Planted: one winding reversed leaves only the leakage across 480 V.
    let (short, _) = amps(("gnd", "tap"));
    verdict(
        "autotransformer_reversed",
        short.abs() > 1_000.0,
        &format!("{} A", short.abs()),
    );
}

/// A 500 kVA, 5 % unit from a 4,160 V delta, and what `extra` grounds.
fn derived(low: Connection, clock: u8, extra: Vec<Element>) -> NetworkSpec {
    let mut nodes = vec!["gnd", "H1", "H2", "H3", "a", "b", "c"];
    if matches!(low, Connection::Wye { .. }) {
        nodes.push("n");
    }
    let side = |lines: [&str; 3], connection, v_line_v| BankSide {
        lines: lines.map(String::from),
        connection,
        v_line_v,
        tap: 1.0,
    };
    let bank = ThreePhaseBank {
        s_rated_va: 500_000.0,
        high: side(["H1", "H2", "H3"], Connection::Delta, 4_160.0),
        low: side(["a", "b", "c"], low, 480.0),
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
            let emf = polar(4_160.0 / 3f64.sqrt(), -120.0 * f64::from(k));
            source(&format!("s{k}"), &format!("H{}", k + 1), emf)
        })
        .collect();
    elements.extend(bank.elements("t").expect("a bank").elements);
    elements.extend(extra);
    net(&nodes, elements)
}

/// The current of a bolted fault from line a to ground.
fn ground_fault(spec: &NetworkSpec) -> Result<f64, AcNetError> {
    let branch = FaultBranch {
        id: "f".into(),
        from: "a".into(),
        to: "gnd".into(),
        z_ohm: C64::ZERO,
    };
    let f = with_cx(|cx| factor(spec, cx)?.fault(&[branch], cx))?;
    match f.terminals.first().map(|t| t.current_into_fault) {
        Some(TerminalCurrent::Computed(i)) => Ok(i.abs()),
        other => panic!("{other:?}"),
    }
}

#[test]
fn each_system_grounding_sets_its_ground_fault_current() {
    let wye = || Connection::Wye {
        neutral: "n".into(),
    };
    let z = ohm((1.0, 4.9), 480.0, 500_000.0);
    // With the delta blocking zero sequence, Z_0 = Z_1 = Z_2 = z, so a
    // neutral impedance adds itself once.
    let cases = [
        ("solid", tie("g", "n", "gnd"), C64::ZERO),
        ("hrg", imp("g", "n", "gnd", c(55.4, 0.0)), c(55.4, 0.0)),
        ("impedance", imp("g", "n", "gnd", c(0.1, 0.4)), c(0.1, 0.4)),
    ];
    for (case, ground, zn) in cases {
        let got = ground_fault(&derived(wye(), 1, vec![ground])).expect("a fault");
        let expect = v_ln() / (z + zn).abs();
        let ok = (got - expect).abs() < 1e-9 * expect;
        verdict(case, ok, &format!("{got} A against {expect}"));
    }

    // Ungrounded: no quantity against ground is computed until something
    // ties the system to it. A first ground fault then carries no current
    // and puts the other lines at line-to-line voltage.
    let e = ground_fault(&derived(wye(), 1, vec![])).expect_err("a refusal");
    let refused = matches!(e, AcNetError::IslandCommonMode { .. });
    verdict("ungrounded_refused", refused, &e.to_string());
    let r = run(&derived(wye(), 1, vec![tie("first", "a", "gnd")]));
    let v = ["a", "b", "c", "n"].map(|n| volt(&r, n).abs());
    let ok = v[0] == 0.0
        && (v[1] - 480.0).abs() < 1e-7
        && (v[2] - 480.0).abs() < 1e-7
        && (v[3] - v_ln()).abs() < 1e-7;
    verdict("ungrounded_first_fault", ok, &format!("{v:?} V"));

    // Corner-grounded delta: a ground fault on another line is a
    // line-to-line fault, 480 V across two per-phase impedances.
    let corner = derived(Connection::Delta, 0, vec![tie("g", "b", "gnd")]);
    let got = ground_fault(&corner).expect("a fault");
    let expect = 480.0 / z.scale(2.0).abs();
    let ok = (got - expect).abs() < 1e-9 * expect;
    verdict("corner_grounded", ok, &format!("{got} A against {expect}"));
}

/// A 480 V to 240 V, 300 kVA wye-wye unit, its high neutral floating and its
/// low neutral grounded.
fn wye_wye(core: CoreType, magnetizing: Option<BankMagnetizing>) -> ThreePhaseBank {
    let side = |lines: [&str; 3], neutral: &str, v_line_v| BankSide {
        lines: lines.map(String::from),
        connection: Connection::Wye {
            neutral: neutral.into(),
        },
        v_line_v,
        tap: 1.0,
    };
    ThreePhaseBank {
        s_rated_va: 300_000.0,
        high: side(["H1", "H2", "H3"], "N", 480.0),
        low: side(["a", "b", "c"], "n", 240.0),
        clock: 0,
        core,
        r_pct: 1.0,
        x_pct: 4.0,
        base: TestBase {
            s_va: 300_000.0,
            taps: [1.0, 1.0],
            reference_temperature_c: 85.0,
        },
        magnetizing,
    }
}

#[test]
fn a_three_limb_wye_wye_unit_uses_its_stated_zero_sequence_impedance() {
    let stated = |side, zero: Option<(f64, f64)>| {
        Some(BankMagnetizing {
            side,
            g_pct: 0.2,
            b_pct: 1.5,
            zero_sequence: zero.map(|(r_pct, x_pct)| ZeroSequenceMagnetizing { r_pct, x_pct }),
        })
    };
    let fault = |bank: &ThreePhaseBank| {
        let mut elements = supply();
        elements.extend(bank.elements("t").expect("a bank").elements);
        elements.push(tie("xn", "n", "gnd"));
        let nodes = ["gnd", "H1", "H2", "H3", "N", "a", "b", "c", "n"];
        ground_fault(&net(&nodes, elements)).expect("a fault")
    };
    // Per phase on the low side. The high neutral floats, so zero-sequence
    // current returns only through the core's magnetizing impedance.
    let base = 240.0 * 240.0 / 300_000.0;
    let z = c(1.0, 4.0).scale(base / 100.0);
    let zm1 = c(100.0 * base, 0.0) / c(0.2, -1.5);
    let zm0 = c(5.0, 50.0).scale(base / 100.0);
    let v = 240.0 / 3f64.sqrt();
    // Across the high winding the branch is beyond the leakage; across the
    // low winding it is ahead of it, and shunts the positive sequence too.
    let high = 3.0 * v / (z.scale(3.0) + zm0).abs();
    let z1 = z * zm1 / (z + zm1);
    let low = 3.0 * v * (zm1 / (z + zm1)).abs() / (z1.scale(2.0) + zm0).abs();
    for (case, side, expect) in [("high", Side::High, high), ("low", Side::Low, low)] {
        let bank = wye_wye(CoreType::ThreeLimb, stated(side, Some((5.0, 50.0))));
        let got = fault(&bank);
        let notes = bank.elements("t").expect("a bank").notes;
        let ok = (got - expect).abs() < 1e-9 * expect && notes == [ZERO_SEQUENCE_NOTE];
        verdict(
            &format!("three_limb_{case}"),
            ok,
            &format!("{got} A against {expect}"),
        );
    }

    // Without it the unit is refused, whether or not its positive-sequence
    // branch is stated, and never computed with that branch in its place:
    // three separate cores let through a small part of the current.
    for (case, m) in [("bare", None), ("z1_only", stated(Side::High, None))] {
        let e = wye_wye(CoreType::ThreeLimb, m).elements("t");
        let refused = matches!(&e, Err(AcNetError::MissingInput { input, .. })
            if *input == "zero_sequence_magnetizing");
        verdict(
            &format!("three_limb_{case}_refused"),
            refused,
            &format!("{e:?}"),
        );
    }
    let separate = fault(&wye_wye(CoreType::SinglePhase, stated(Side::High, None)));
    verdict(
        "separate_cores",
        separate < 0.05 * high,
        &format!("{separate} A against {high}"),
    );

    let refused = |core, zero| {
        let e = wye_wye(core, stated(Side::High, Some(zero))).elements("t");
        match e {
            Err(AcNetError::BadCoupledUnit { reason, .. }) => reason.to_string(),
            Err(AcNetError::NonFinite { field, .. }) => field.to_string(),
            other => panic!("{other:?}"),
        }
    };
    let shared = refused(CoreType::SinglePhase, (5.0, 50.0));
    verdict(
        "single_phase_shares_no_flux",
        shared.contains("share no flux"),
        &shared,
    );
    for (case, zero) in [("zero", (0.0, 0.0)), ("negative", (-1.0, 50.0))] {
        let why = refused(CoreType::ThreeLimb, zero);
        verdict(case, why.contains("not both zero"), &why);
    }
    let why = refused(CoreType::ThreeLimb, (f64::NAN, 50.0));
    verdict("not_finite", why == "magnetizing", &why);
}
