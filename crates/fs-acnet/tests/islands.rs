//! Open conductors and islands (FE B-W1-ACNET-05, plan §6.3.1 and §6.3.5).
//!
//! - O1: the lost service neutral with and without a parallel path `R_p`
//!   (App. B.2, B.2a, at nominal and at the band top) and a single-phased
//!   delta load, against closed forms and the appendix's printed values.
//! - O0 (R07): an ungrounded delta secondary is found and gauge-fixed, and a
//!   declared high-impedance path to earth gives it an earth reference.
//! - De-energized sets: zero inside a stated scope, never where a declared
//!   coupling reaches, and never a claim that a capacitor is discharged.
//! - O3: the neutral-current falsifier (App. B.6).
//!
//! One JSONL verdict per case. These cases show the solve and its island
//! report agree with circuits whose answers are known. They are not evidence
//! about any installation, and no transient is computed.

use fs_acnet::{
    AcNetError, COUPLING_EXCLUDED, CoupledUnit, DeEnergizedIsland, Element, ElementCurrents,
    ElementKind, IslandReport, LeakagePair, LikelyCause, NetworkReport, NetworkSpec,
    PhasorConvention, StoredEnergy, TestBase, UngroundedSubnetwork, Winding, factor, island_report,
    solve,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/islands\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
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

fn near(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * a.abs().max(b.abs())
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

fn switch(id: &str, a: &str, b: &str, closed: bool) -> Element {
    el(
        id,
        ElementKind::Switch {
            a: a.into(),
            b: b.into(),
            closed,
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

fn in_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let stream = StreamKey {
            seed: 7,
            kernel_id: 4100,
            tile: 0,
            iteration: 0,
        };
        f(&Cx::new(
            &gate,
            arena,
            stream,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn run(spec: &NetworkSpec) -> NetworkReport {
    in_cx(|cx| solve(spec, cx)).expect("the network solves")
}

fn v(r: &NetworkReport, node: &str) -> C64 {
    r.node_voltages
        .iter()
        .find(|n| n.node == node)
        .expect("node")
        .voltage
}

fn current(r: &NetworkReport, id: &str) -> C64 {
    match &r
        .elements
        .iter()
        .find(|e| e.id == id)
        .expect("element")
        .currents
    {
        ElementCurrents::Computed(i) => i[0],
        other @ ElementCurrents::Indeterminate(_) => panic!("{id}: {other:?}"),
    }
}

/// `spec` with every switch in `closed` closed: the state before they opened.
fn before(spec: &NetworkSpec, closed: &[&str]) -> NetworkSpec {
    let mut out = spec.clone();
    for e in &mut out.elements {
        if let ElementKind::Switch { closed: state, .. } = &mut e.kind {
            *state |= closed.contains(&e.id.as_str());
        }
    }
    out
}

fn names(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// App. B.2 and B.2a: leg A 10 ohm, leg B 40 ohm, the service neutral an open
/// switch, and `r_p` from the panel neutral to the utility's.
fn lost_neutral(leg_v: f64, r_p: Option<f64>) -> NetworkSpec {
    let mut e = vec![
        src("leg1", "l1", c(leg_v, 0.0)),
        src("leg2", "l2", c(-leg_v, 0.0)),
        imp("a", "l1", "n", c(10.0, 0.0)),
        imp("b", "l2", "n", c(40.0, 0.0)),
        switch("neutral", "n", "gnd", false),
    ];
    if let Some(r) = r_p {
        e.push(imp("path", "n", "gnd", c(r, 0.0)));
    }
    spec(&["gnd", "l1", "l2", "n"], e)
}

#[test]
fn a_lost_neutral_is_the_appendix_divider_with_and_without_a_parallel_path() {
    // (leg volts, R_p, V_A, V_B, path current): App. B.2, then B.2a at
    // nominal and at the band top, to the digits it prints.
    for (leg, r_p, va, vb, path) in [
        (120.0, None, 48.0, 192.0, 0.0),
        (120.0, Some(25.0), 65.5, 174.5, 2.2),
        (120.0, Some(1.0), 112.0, 128.0, 8.0),
        (126.0, Some(25.0), 68.7, 183.3, 2.3),
        (126.0, Some(1.0), 117.6, 134.4, 8.4),
    ] {
        let s = lost_neutral(leg, r_p);
        let r = run(&s);
        let g_p = r_p.map_or(0.0, f64::recip);
        let vn = (leg / 10.0 - leg / 40.0) / (0.1 + 0.025 + g_p);
        let (a, b) = (
            (v(&r, "l1") - v(&r, "n")).abs(),
            (v(&r, "l2") - v(&r, "n")).abs(),
        );
        let i = r_p.map_or(0.0, |_| current(&r, "path").abs());
        let case = format!("leg {leg} V, R_p {r_p:?}: A {a} V, B {b} V, path {i} A");
        verdict(
            "lost-neutral/closed-form",
            near(a, leg - vn, 1e-12) && near(b, leg + vn, 1e-12) && (i - vn * g_p).abs() < 1e-11,
            &case,
        );
        verdict(
            "lost-neutral/appendix",
            (a - va).abs() < 0.0501 && (b - vb).abs() < 0.0501 && (i - path).abs() < 0.0501,
            &case,
        );
        // The panel is fed from both legs: it is neither dead nor ungrounded.
        let islands = island_report(&s, None).expect("report");
        verdict(
            "lost-neutral/no-island",
            islands.de_energized.is_empty() && islands.ungrounded.is_empty(),
            &format!("{islands:?}"),
        );
    }
    // Planted: with the neutral closed the legs are at 120 V.
    let sound = run(&before(&lost_neutral(120.0, None), &["neutral"]));
    verdict(
        "lost-neutral/planted-closed",
        v(&sound, "n") == C64::ZERO,
        &format!("{:?}", v(&sound, "n")),
    );
}

#[test]
fn a_single_phased_delta_load_divides_the_remaining_line_voltage() {
    // A balanced delta of R on a 208Y/120 source with phase c open: c' floats
    // between a and b through equal arms, at their midpoint.
    let phase = |deg: f64| polar(120.0, deg);
    let s = spec(
        &["gnd", "a", "b", "c", "m"],
        vec![
            src("ea", "a", phase(0.0)),
            src("eb", "b", phase(-120.0)),
            src("ec", "c", phase(120.0)),
            switch("open_c", "c", "m", false),
            imp("ab", "a", "b", c(30.0, 0.0)),
            imp("bc", "b", "m", c(30.0, 0.0)),
            imp("ca", "m", "a", c(30.0, 0.0)),
        ],
    );
    let r = run(&s);
    let mid = (phase(0.0) + phase(-120.0)).scale(0.5);
    let vab = 120.0 * 3.0_f64.sqrt();
    verdict(
        "single-phasing/midpoint",
        (v(&r, "m") - mid).abs() < 1e-12 * vab,
        &format!("{:?} against {mid:?}", v(&r, "m")),
    );
    verdict(
        "single-phasing/currents",
        near(current(&r, "ab").abs(), vab / 30.0, 1e-12)
            && near(current(&r, "bc").abs(), vab / 60.0, 1e-12),
        &format!("ab {:?} bc {:?}", current(&r, "ab"), current(&r, "bc")),
    );
}

/// A 480 V single-phase unit whose primary is on the source and whose
/// secondary `x1`-`x2` is bonded nowhere, with a load; `extra` is added.
fn ungrounded_secondary(extra: Vec<Element>) -> NetworkSpec {
    let winding = |id: &str, pos: &str, neg: &str| Winding {
        id: id.into(),
        pos: pos.into(),
        neg: neg.into(),
        v_rated_v: 480.0,
        tap: 1.0,
    };
    let unit = CoupledUnit {
        s_rated_va: 25_000.0,
        windings: vec![winding("H", "h", "gnd"), winding("X", "x1", "x2")],
        leakage: vec![LeakagePair {
            windings: ["H".into(), "X".into()],
            r_pct: 1.0,
            x_pct: 2.0,
            base: TestBase {
                s_va: 25_000.0,
                taps: [1.0, 1.0],
                reference_temperature_c: 75.0,
            },
        }],
        magnetizing: None,
    };
    let mut e = vec![
        src("vs", "h", c(480.0, 0.0)),
        el("t1", ElementKind::CoupledUnit(unit)),
        imp("load", "x1", "x2", c(20.0, 0.0)),
    ];
    e.extend(extra);
    spec(&["gnd", "h", "x1", "x2"], e)
}

#[test]
fn an_ungrounded_secondary_is_found_and_a_measurement_path_grounds_it() {
    let floating = ungrounded_secondary(vec![]);
    let found = island_report(&floating, None).expect("report");
    let island = |cause: LikelyCause| UngroundedSubnetwork {
        gauge: "x1".into(),
        nodes: names(&["x1", "x2"]),
        likely_cause: cause,
    };
    verdict(
        "ungrounded/no-bond",
        found
            == IslandReport {
                de_energized: vec![],
                ungrounded: vec![island(LikelyCause::NoBond(names(&["t1"])))],
            },
        &format!("{found:?}"),
    );
    // Its line-to-line voltage is computed; one to the reference is refused.
    let r = run(&floating);
    let line = v(&r, "x1") - v(&r, "x2");
    let to_earth = in_cx(|cx| {
        factor(&floating, cx)?
            .thevenin(&names(&["x1"]), cx)
            .map(|_| ())
    });
    verdict(
        "ungrounded/earth-quantity-refused",
        matches!(&to_earth, Err(AcNetError::IslandCommonMode { node, .. }) if node == "x1"),
        &format!("{to_earth:?}"),
    );

    // An opened bond is the likely cause when there is one.
    let opened = ungrounded_secondary(vec![switch("bond", "x2", "gnd", false)]);
    let found = island_report(&opened, None).expect("report");
    verdict(
        "ungrounded/open-bond",
        found.ungrounded == [island(LikelyCause::OpenSwitch(names(&["bond"])))],
        &format!("{:?}", found.ungrounded),
    );
    let closed = island_report(&before(&opened, &["bond"]), None).expect("report");
    verdict(
        "ungrounded/planted-bond-closed",
        closed.ungrounded.is_empty(),
        &format!("{closed:?}"),
    );

    // R07: equal 1 Mohm paths from each line are an earth reference. The
    // lines then stand at plus and minus half the line voltage, and the
    // line-to-line voltage moves only by the paths' own current.
    let measured = ungrounded_secondary(vec![
        imp("m1", "x1", "gnd", c(1e6, 0.0)),
        imp("m2", "x2", "gnd", c(1e6, 0.0)),
    ]);
    let m = run(&measured);
    let found = island_report(&measured, None).expect("report");
    let (p, q) = (v(&m, "x1"), v(&m, "x2"));
    verdict(
        "ungrounded/measurement-path",
        found.ungrounded.is_empty()
            && m.gauge_islands.is_empty()
            && (p + q).abs() < 1e-6 * line.abs()
            && (p - q - line).abs() < 1e-6 * line.abs(),
        &format!("x1 {p:?} x2 {q:?} line {line:?}"),
    );
    let to_earth = in_cx(|cx| {
        factor(&measured, cx)?
            .thevenin(&names(&["x1"]), cx)
            .map(|_| ())
    });
    verdict(
        "ungrounded/earth-quantity-computed",
        to_earth.is_ok(),
        &format!("{to_earth:?}"),
    );
}

/// A 120 V feeder with a switch, a load and a capacitor of reactance `xc`
/// beyond it.
fn switched_capacitor(xc: f64) -> NetworkSpec {
    spec(
        &["gnd", "s", "bus"],
        vec![
            src("vs", "s", c(120.0, 0.0)),
            switch("breaker", "s", "bus", false),
            imp("load", "bus", "gnd", c(10.0, 0.0)),
            imp("cap", "bus", "gnd", c(0.0, -xc)),
        ],
    )
}

#[test]
fn a_dead_set_with_a_charged_capacitor_is_never_reported_discharged() {
    let s = switched_capacitor(20.0);
    let r = run(&s);
    let prefault = run(&before(&s, &["breaker"]));
    let island = |stored_energy| {
        vec![DeEnergizedIsland {
            nodes: names(&["bus"]),
            gauges: vec![],
            open_switches: names(&["breaker"]),
            stored_energy,
        }]
    };
    let found = island_report(&s, Some(&prefault)).expect("report");
    // At the voltage crest: C V_rms^2 = V^2 / (w Xc).
    let joules = 120.0 * 120.0 / (core::f64::consts::TAU * 60.0 * 20.0);
    let StoredEnergy::Present {
        elements,
        prefault_energy_j,
    } = &found.de_energized[0].stored_energy
    else {
        panic!("{found:?}")
    };
    verdict(
        "dead/stored-energy",
        elements == &names(&["cap"]) && near(*prefault_energy_j, joules, 1e-12),
        &format!("{prefault_energy_j} J against {joules} J"),
    );
    verdict(
        "dead/zero-within-scope",
        v(&r, "bus") == C64::ZERO
            && current(&r, "load") == C64::ZERO
            && COUPLING_EXCLUDED.contains(&"stored_energy"),
        &format!("{:?}", v(&r, "bus")),
    );
    // Without the earlier state the energy is a missing input, not zero.
    let found = island_report(&s, None).expect("report");
    verdict(
        "dead/prefault-state-missing",
        found.de_energized
            == island(StoredEnergy::NotComputed {
                missing_input: "prefault_state",
                elements: names(&["cap"]),
            }),
        &format!("{found:?}"),
    );
    // An earlier state that was already dead charged nothing.
    let found = island_report(&s, Some(&r)).expect("report");
    verdict(
        "dead/uncharged",
        found.de_energized
            == island(StoredEnergy::Uncharged {
                elements: names(&["cap"]),
            }),
        &format!("{found:?}"),
    );
    // Planted: an inductor in its place stores nothing at a phasor's zero.
    let found = island_report(&switched_capacitor(-20.0), Some(&prefault)).expect("report");
    verdict(
        "dead/planted-inductor",
        found.de_energized == island(StoredEnergy::NoCapacitance),
        &format!("{found:?}"),
    );
    // Planted: closed, there is no de-energized set at all.
    let found = island_report(&before(&s, &["breaker"]), None).expect("report");
    verdict(
        "dead/planted-closed",
        found.de_energized.is_empty(),
        &format!("{found:?}"),
    );
    // A report of another network is refused by the node it lacks.
    let other = run(&lost_neutral(120.0, None));
    let refused = island_report(&s, Some(&other));
    verdict(
        "dead/foreign-prefault",
        matches!(&refused, Err(AcNetError::UnknownNode { element, node }) if element == "cap" && node == "bus"),
        &format!("{refused:?}"),
    );
}

#[test]
fn the_stored_energy_is_the_largest_at_one_instant() {
    // A balanced ungrounded delta bank holds 1.5 C V_LL^2 at every instant,
    // half the sum of its three capacitors' own largest values.
    let (xc, omega) = (30.0, core::f64::consts::TAU * 60.0);
    let mut e = Vec::new();
    for (k, deg) in [0.0, -120.0, 120.0].into_iter().enumerate() {
        e.push(src(
            &format!("e{k}"),
            &format!("s{k}"),
            polar(277.128_129, deg),
        ));
        e.push(switch(
            &format!("sw{k}"),
            &format!("s{k}"),
            &format!("b{k}"),
            false,
        ));
        e.push(imp(
            &format!("cap{k}"),
            &format!("b{k}"),
            &format!("b{}", (k + 1) % 3),
            c(0.0, -xc),
        ));
    }
    let s = spec(&["gnd", "s0", "s1", "s2", "b0", "b1", "b2"], e);
    let prefault = run(&before(&s, &["sw0", "sw1", "sw2"]));
    let found = island_report(&s, Some(&prefault)).expect("report");
    let v_ll = 277.128_129 * 3.0_f64.sqrt();
    let joules = 1.5 * v_ll * v_ll / (omega * xc);
    let [island] = &found.de_energized[..] else {
        panic!("{found:?}")
    };
    verdict(
        "delta-bank/energy",
        matches!(&island.stored_energy, StoredEnergy::Present { prefault_energy_j, .. } if near(*prefault_energy_j, joules, 1e-12)),
        &format!("{:?} against {joules} J", island.stored_energy),
    );
    verdict(
        "delta-bank/gauge",
        island.gauges == names(&["b0"]) && island.open_switches == names(&["sw0", "sw1", "sw2"]),
        &format!("{island:?}"),
    );

    // Cable charge: the shunt admittance of a two-conductor branch, against
    // one capacitor to the reference at each of its four ends.
    let b_half = 1e-4;
    let cable = |shunt: C64| {
        spec(
            &["gnd", "s", "p", "q"],
            vec![
                src("vs", "s", c(120.0, 0.0)),
                switch("sw", "s", "p", false),
                el(
                    "cable",
                    ElementKind::Series {
                        from: names(&["p"]),
                        to: names(&["q"]),
                        z: vec![c(1e-6, 0.0)],
                        shunt_half: Some(vec![shunt]),
                    },
                ),
            ],
        )
    };
    let s = cable(c(0.0, b_half));
    let prefault = run(&before(&s, &["sw"]));
    let found = island_report(&s, Some(&prefault)).expect("report");
    let joules = 2.0 * 120.0 * 120.0 * b_half / omega;
    verdict(
        "cable-charge/energy",
        matches!(&found.de_energized[..], [d] if matches!(&d.stored_energy, StoredEnergy::Present { prefault_energy_j, .. } if near(*prefault_energy_j, joules, 1e-9))),
        &format!("{found:?} against {joules} J"),
    );
    let found = island_report(&cable(c(1e-6, 0.0)), Some(&prefault)).expect("report");
    verdict(
        "cable-charge/planted-conductance",
        found.de_energized[0].stored_energy == StoredEnergy::NoCapacitance,
        &format!("{found:?}"),
    );
}

#[test]
fn a_conductor_coupled_to_an_energized_one_is_not_dead() {
    // Two conductors with a mutual term. The second is open at its sending
    // end and loaded: conduction does not reach it, the mutual term does.
    let pair = |mutual: C64| {
        spec(
            &["gnd", "s", "r", "d", "e"],
            vec![
                src("vs", "s", c(120.0, 0.0)),
                el(
                    "run",
                    ElementKind::Series {
                        from: names(&["s", "d"]),
                        to: names(&["r", "e"]),
                        z: vec![c(0.1, 0.2), mutual, mutual, c(0.1, 0.2)],
                        shunt_half: None,
                    },
                ),
                imp("live", "r", "gnd", c(10.0, 0.0)),
                imp("bond", "d", "gnd", c(1.0, 0.0)),
                imp("dead", "e", "gnd", c(1000.0, 0.0)),
            ],
        )
    };
    let coupled = pair(c(0.0, 0.1));
    let found = island_report(&coupled, None).expect("report");
    let induced = v(&run(&coupled), "e").abs();
    verdict(
        "induced/not-dead",
        found.de_energized.is_empty() && induced > 0.5,
        &format!("{found:?}, {induced} V induced"),
    );
    let apart = pair(C64::ZERO);
    let found = island_report(&apart, None).expect("report");
    verdict(
        "induced/planted-no-mutual",
        matches!(&found.de_energized[..], [d] if d.nodes == names(&["d", "e"]))
            && v(&run(&apart), "e") == C64::ZERO,
        &format!("{found:?}"),
    );
}

#[test]
fn a_unit_behind_an_open_switch_is_one_dead_set_with_its_floating_side_named() {
    let mut s = ungrounded_secondary(vec![switch("primary", "s", "h", false)]);
    s.nodes.push("s".into());
    let ElementKind::IdealSource { pos, .. } = &mut s.elements[0].kind else {
        unreachable!()
    };
    *pos = "s".into();
    let found = island_report(&s, None).expect("report");
    verdict(
        "dead-unit/one-set",
        found
            == IslandReport {
                de_energized: vec![DeEnergizedIsland {
                    nodes: names(&["h", "x1", "x2"]),
                    gauges: names(&["x1"]),
                    open_switches: names(&["primary"]),
                    stored_energy: StoredEnergy::NoCapacitance,
                }],
                ungrounded: vec![],
            },
        &format!("{found:?}"),
    );
}

#[test]
fn the_neutral_current_falsifier() {
    // App. B.6 on 208Y/120 V: equal resistive loads on the phases of `on`.
    let neutral = |on: [bool; 3]| {
        let mut e = vec![imp("neutral", "n", "gnd", c(1e-3, 0.0))];
        for (k, deg) in [0.0, -120.0, 120.0].into_iter().enumerate() {
            e.push(src(&format!("e{k}"), &format!("p{k}"), polar(120.0, deg)));
            // An off load is an open switch in front of the same resistance.
            e.push(switch(
                &format!("sw{k}"),
                &format!("p{k}"),
                &format!("l{k}"),
                on[k],
            ));
            e.push(imp(
                &format!("load{k}"),
                &format!("l{k}"),
                "n",
                c(12.0, 0.0),
            ));
        }
        let r = run(&spec(&["gnd", "p0", "p1", "p2", "l0", "l1", "l2", "n"], e));
        (current(&r, "neutral").abs(), current(&r, "load0").abs())
    };
    let (three, phase) = neutral([true, true, true]);
    verdict(
        "neutral/three-equal-loads",
        three < 1e-12 * phase,
        &format!("neutral {three} A, phase {phase} A"),
    );
    let (one, phase) = neutral([true, false, false]);
    verdict(
        "neutral/one-loaded-phase",
        near(one, phase, 1e-12) && near(phase, 120.0 / 12.001, 1e-12),
        &format!("neutral {one} A, phase {phase} A"),
    );
    let (two, _) = neutral([true, true, false]);
    // The neutral resistance r carries both loads' currents:
    // |I_N| = |E_a + E_b| / (R + 2 r) = 120 / (12 + 2e-3).
    verdict(
        "neutral/two-loaded-phases",
        near(two, 120.0 / 12.002, 1e-12) && near(two, phase, 2e-4),
        &format!("neutral {two} A, one phase alone {phase} A"),
    );
}
