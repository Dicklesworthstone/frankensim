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
    // Seen from x1 the two paths are in parallel, 500 kohm, and both lines
    // stand at half of 477.778 V, the loaded secondary's voltage.
    let at = in_cx(|cx| factor(&measured, cx)?.thevenin(&names(&["x1"]), cx)).expect("x1");
    let half = 480.0 * 20.0 / c(20.0 + 0.092_16, 0.184_32).abs() / 2.0;
    verdict(
        "ungrounded/earth-quantity-computed",
        near(at.z_ohm[0].abs(), 5e5, 1e-6)
            && near(at.v_open[0].abs(), half, 1e-6)
            && near(p.abs(), half, 1e-6)
            && near(q.abs(), half, 1e-6),
        &format!("{at:?} against {half} V"),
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
    // An earlier state that was already dead says nothing either: what the
    // state before that one left in the capacitor is still there.
    let found = island_report(&s, Some(&r)).expect("report");
    verdict(
        "dead/dead-before-too",
        found.de_energized
            == island(StoredEnergy::NotComputed {
                missing_input: "prefault_state",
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
fn a_capacitor_without_voltage_before_is_not_computed() {
    // Source - first - mid - second - bus, a capacitor on mid and one on bus.
    let feeder = |first: bool, second: bool| {
        spec(
            &["gnd", "s", "mid", "bus"],
            vec![
                src("vs", "s", c(120.0, 0.0)),
                switch("first", "s", "mid", first),
                switch("second", "mid", "bus", second),
                imp("cap.mid", "mid", "gnd", c(0.0, -30.0)),
                imp("cap.bus", "bus", "gnd", c(0.0, -20.0)),
            ],
        )
    };
    let stored = |now: (bool, bool), then: (bool, bool)| -> Vec<StoredEnergy> {
        let earlier = run(&feeder(then.0, then.1));
        let found = island_report(&feeder(now.0, now.1), Some(&earlier)).expect("report");
        let sets = found.de_energized.into_iter();
        sets.map(|d| d.stored_energy).collect()
    };
    let unknown = |ids: &[&str]| StoredEnergy::NotComputed {
        missing_input: "prefault_state",
        elements: names(ids),
    };
    let crest = |x: f64| 120.0 * 120.0 / (core::f64::consts::TAU * 60.0 * x);
    let held = |s: &StoredEnergy, id: &str, x: f64| {
        matches!(s, StoredEnergy::Present { elements, prefault_energy_j }
            if elements == &names(&[id]) && near(*prefault_energy_j, crest(x), 1e-12))
    };
    // Both open now. Sets come by first node: bus, then mid.
    let got = stored((false, false), (false, true));
    verdict(
        "dead-before/both",
        got == [unknown(&["cap.bus"]), unknown(&["cap.mid"])],
        &format!("{got:?}"),
    );
    let got = stored((false, false), (true, false));
    verdict(
        "dead-before/one",
        got.len() == 2 && got[0] == unknown(&["cap.bus"]) && held(&got[1], "cap.mid", 30.0),
        &format!("{got:?}"),
    );
    // Now one dead set of two capacitors, of which one was dead before: the
    // energy of the other alone would understate what is there.
    let got = stored((false, true), (true, false));
    verdict(
        "dead-before/joined",
        got == [unknown(&["cap.bus"])],
        &format!("{got:?}"),
    );
    // Planted: with both closed before, each held its crest energy.
    let got = stored((false, false), (true, true));
    verdict(
        "dead-before/planted-energized",
        got.len() == 2 && held(&got[0], "cap.bus", 20.0) && held(&got[1], "cap.mid", 30.0),
        &format!("{got:?}"),
    );

    // Shorted by a closed switch on nodes that were at 120 V: no voltage
    // across it, and still nothing said of what it held.
    let shorted = spec(
        &["gnd", "s", "bus", "y"],
        vec![
            src("vs", "s", c(120.0, 0.0)),
            switch("breaker", "s", "bus", false),
            switch("short", "bus", "y", true),
            imp("cap", "bus", "y", c(0.0, -20.0)),
            imp("load", "y", "gnd", c(10.0, 0.0)),
        ],
    );
    let earlier = run(&before(&shorted, &["breaker"]));
    let found = island_report(&shorted, Some(&earlier)).expect("report");
    verdict(
        "no-voltage/shorted",
        found.de_energized.len() == 1 && found.de_energized[0].stored_energy == unknown(&["cap"]),
        &format!("{found:?}"),
    );
}

#[test]
fn a_capacitor_on_an_open_end_is_not_computed() {
    // Source - lead - breaker - b (10 ohm) - capacitor - m - switch - 10 ohm.
    let feeder = |breaker: bool, end: bool| {
        spec(
            &["gnd", "s", "t", "b", "m", "l"],
            vec![
                src("vs", "s", c(120.0, 0.0)),
                imp("lead", "s", "t", c(0.1, 0.2)),
                switch("breaker", "t", "b", breaker),
                imp("near", "b", "gnd", c(10.0, 0.0)),
                imp("cap", "b", "m", c(0.0, -20.0)),
                switch("end", "m", "l", end),
                imp("far", "l", "gnd", c(10.0, 0.0)),
            ],
        )
    };
    let stored = |then: (bool, bool)| {
        let earlier = run(&feeder(then.0, then.1));
        let found = island_report(&feeder(false, false), Some(&earlier)).expect("report");
        let set = |d: &DeEnergizedIsland| d.nodes == names(&["b", "m"]);
        let at = found.de_energized.iter().position(set).expect("the set");
        (
            found.de_energized[at].stored_energy.clone(),
            (v(&earlier, "b") - v(&earlier, "m")).abs(),
        )
    };
    // The end was open already: both of its nodes stood at 119 V and no
    // current flowed, which a charge of any size would not have changed.
    let (energy, across) = stored((true, false));
    verdict(
        "open-end/not-computed",
        across < 1e-9
            && energy
                == StoredEnergy::NotComputed {
                    missing_input: "prefault_state",
                    elements: names(&["cap"]),
                },
        &format!("{energy:?} with {across} V across it"),
    );
    // Planted: closed before, it carried the far load's current.
    let (energy, _) = stored((true, true));
    let branch = c(10.0, -20.0);
    let both = c(10.0, 0.0) * branch / (c(10.0, 0.0) + branch);
    let volts = c(120.0, 0.0) * both / (both + c(0.1, 0.2)) * c(0.0, -20.0) / branch;
    let joules = volts.abs().powi(2) / (core::f64::consts::TAU * 60.0 * 20.0);
    verdict(
        "open-end/planted-closed",
        matches!(&energy, StoredEnergy::Present { prefault_energy_j, .. } if near(*prefault_energy_j, joules, 1e-10)),
        &format!("{energy:?} against {joules} J"),
    );
}

/// The phasors of a balanced 120 V system.
fn phases() -> [C64; 3] {
    [0.0, -120.0, 120.0].map(|deg| polar(120.0, deg))
}

/// `emf` behind the open switches `sw0`..`sw2`, each on its line `b0`..`b2`.
fn switched_lines(emf: [C64; 3], more: Vec<Element>, nodes: &[&str]) -> NetworkSpec {
    let mut e = Vec::new();
    for (k, emf) in emf.into_iter().enumerate() {
        let (s, b) = (format!("s{k}"), format!("b{k}"));
        e.push(src(&format!("e{k}"), &s, emf));
        e.push(switch(&format!("sw{k}"), &s, &b, false));
    }
    e.extend(more);
    let mut all = vec!["gnd", "s0", "s1", "s2", "b0", "b1", "b2"];
    all.extend(nodes);
    spec(&all, e)
}

/// A three-conductor branch from `b0`..`b2` to `to` with a diagonal `z`.
fn three(to: [&str; 3], z: [C64; 3], shunt_half: Option<Vec<C64>>) -> Element {
    let mut full = vec![C64::ZERO; 9];
    for (k, z) in z.into_iter().enumerate() {
        full[4 * k] = z;
    }
    el(
        "bank",
        ElementKind::Series {
            from: names(&["b0", "b1", "b2"]),
            to: names(&to),
            z: full,
            shunt_half,
        },
    )
}

/// The energy of the set that `node` is in.
fn energy_at(now: &NetworkSpec, then: &NetworkSpec, node: &str) -> StoredEnergy {
    let found = island_report(now, Some(&run(then))).expect("report");
    let mut sets = found.de_energized.into_iter();
    let set = sets.find(|d| d.nodes.iter().any(|n| n == node));
    set.expect("the set").stored_energy
}

fn holds(energy: &StoredEnergy, id: &str, joules: f64) -> bool {
    matches!(energy, StoredEnergy::Present { elements, prefault_energy_j }
        if elements == &names(&[id]) && near(*prefault_energy_j, joules, 1e-9))
}

#[test]
fn conductors_an_element_does_not_couple_hold_their_own_energy() {
    let omega = core::f64::consts::TAU * 60.0;
    let crest = |x: f64| 120.0 * 120.0 / (omega * x);
    // One element is a three-phase capacitor bank. Open on all three lines,
    // each phase is a dead set with the energy of its own capacitor.
    let bank = three(["gnd"; 3], [c(0.0, -20.0); 3], None);
    let s = switched_lines(phases(), vec![bank], &[]);
    let then = before(&s, &["sw0", "sw1", "sw2"]);
    for node in ["b0", "b1", "b2"] {
        let e = energy_at(&s, &then, node);
        verdict(
            &format!("apart/{node}"),
            holds(&e, "bank", crest(20.0)),
            &format!("{e:?} against {} J", crest(20.0)),
        );
    }
    // A phase that is still fed adds nothing to the others.
    let fed = before(&s, &["sw2"]);
    let e = energy_at(&fed, &then, "b0");
    verdict(
        "apart/one-still-fed",
        holds(&e, "bank", crest(20.0)),
        &format!("{e:?}"),
    );
    // Two phases of which one was dead before, tied together now: the energy
    // of the other alone would understate what is there.
    let bank = three(
        ["gnd"; 3],
        [c(0.0, -20.0), c(0.0, -30.0), c(1.0, 5.0)],
        None,
    );
    let tied = switched_lines(phases(), vec![bank, switch("tie", "b0", "b1", true)], &[]);
    let mut then = before(&tied, &["sw0"]);
    for e in &mut then.elements {
        if let (true, ElementKind::Switch { closed, .. }) = (e.id == "tie", &mut e.kind) {
            *closed = false;
        }
    }
    let e = energy_at(&tied, &then, "b0");
    verdict(
        "apart/one-dead-before",
        e == StoredEnergy::NotComputed {
            missing_input: "prefault_state",
            elements: names(&["bank"]),
        },
        &format!("{e:?}"),
    );
    // Planted: with both fed from one line before, the two add.
    let then = before(&tied, &["sw0"]);
    let e = energy_at(&tied, &then, "b0");
    verdict(
        "apart/planted-tied-before",
        holds(&e, "bank", crest(20.0) + crest(30.0)),
        &format!("{e:?}"),
    );
}

/// The susceptances of a delta: `b[k]` siemens from conductor `k` to the next.
fn delta(b: [f64; 3]) -> Vec<C64> {
    let mut y = vec![C64::ZERO; 9];
    for (k, b) in b.into_iter().enumerate() {
        let m = (k + 1) % 3;
        for (at, b) in [(4 * k, b), (4 * m, b), (3 * k + m, -b), (3 * m + k, -b)] {
            y[at] = y[at] + c(0.0, b);
        }
    }
    y
}

/// The set's energy is not computed for want of an earlier state's.
fn wants_earlier(energy: &StoredEnergy, id: &str) -> bool {
    *energy
        == StoredEnergy::NotComputed {
            missing_input: "prefault_state",
            elements: names(&[id]),
        }
}

/// A cable `b0`..`b2` to `t0`..`t2` behind three open switches, with 1e-4 S
/// from each phase to the screen `n` to `m` at each end. `bond` ties the
/// screen to the reference at both ends.
fn screened_cable(bond: bool) -> NetworkSpec {
    let half = 1e-4;
    let mut z = vec![C64::ZERO; 16];
    let mut shunt = vec![C64::ZERO; 16];
    for k in 0..4 {
        z[5 * k] = c(0.1, 0.0);
    }
    for k in 0..3 {
        shunt[5 * k] = c(0.0, half);
        shunt[4 * k + 3] = c(0.0, -half);
        shunt[12 + k] = c(0.0, -half);
    }
    shunt[15] = c(0.0, 3.0 * half);
    let cable = ElementKind::Series {
        from: names(&["b0", "b1", "b2", "n"]),
        to: names(&["t0", "t1", "t2", "m"]),
        z,
        shunt_half: Some(shunt),
    };
    let more = vec![
        el("cable", cable),
        switch("bond_n", "n", "gnd", bond),
        switch("bond_m", "m", "gnd", bond),
    ];
    switched_lines(phases(), more, &["n", "t0", "t1", "t2", "m"])
}

#[test]
fn a_bonded_screen_does_not_join_the_phases_of_a_cable() {
    // C V^2 of one phase, both ends of the cable.
    let own = 2.0 * 120.0 * 120.0 * 1e-4 / (core::f64::consts::TAU * 60.0);
    let now = screened_cable(true);
    let all = before(&now, &["sw0", "sw1", "sw2"]);
    let first = before(&now, &["sw0"]);
    for node in ["b0", "b1", "b2"] {
        let e = energy_at(&now, &all, node);
        verdict(
            &format!("screen/all-opened-{node}"),
            holds(&e, "cable", own),
            &format!("{e:?} against {own} J"),
        );
    }
    let e = energy_at(&now, &first, "b0");
    verdict(
        "screen/fed-alone",
        holds(&e, "cable", own),
        &format!("{e:?}"),
    );
    // The phases that were not fed must not answer with the first one's
    // energy, whether that one is dead now or still fed.
    for (case, now) in [("dead", &now), ("live", &first)] {
        let e = energy_at(now, &first, "b1");
        verdict(
            &format!("screen/unfed-beside-a-{case}-phase"),
            wants_earlier(&e, "cable"),
            &format!("{e:?}"),
        );
    }
    // Planted: a screen that floats does join them, and a balanced set holds
    // 1.5 times what one phase does.
    let floating = screened_cable(false);
    let e = energy_at(&floating, &before(&floating, &["sw0", "sw1", "sw2"]), "b0");
    verdict(
        "screen/planted-floating",
        holds(&e, "cable", 1.5 * own),
        &format!("{e:?} against {} J", 1.5 * own),
    );
    // A screen that floated at the phase's own voltage and is bonded by the
    // switching: there was no voltage across the capacitors to it.
    let e = energy_at(&now, &before(&floating, &["sw0"]), "b0");
    verdict(
        "screen/bonded-by-the-switching",
        wants_earlier(&e, "cable"),
        &format!("{e:?}"),
    );
}

#[test]
fn a_delta_in_one_element_is_the_delta_of_three() {
    // Before the switching one line fed the bank: all its terminals stood at
    // one voltage, and the products of its matrix cancel only to rounding.
    let bank = |b: [f64; 3]| {
        let ends = ["t0", "t1", "t2"];
        let more = vec![
            three(ends, [c(0.1, 0.0); 3], Some(delta(b))),
            imp("load", "b0", "gnd", c(7.0, 3.0)),
        ];
        switched_lines(phases(), more, &ends)
    };
    let apart = |b: [f64; 3]| {
        let mut more = vec![imp("load", "b0", "gnd", c(7.0, 3.0))];
        for (k, b) in b.into_iter().enumerate() {
            let (p, q) = (format!("b{k}"), format!("b{}", (k + 1) % 3));
            more.push(imp(&format!("cap{k}"), &p, &q, c(0.0, -0.5 / b)));
        }
        switched_lines(phases(), more, &[])
    };
    let joules = |e: &StoredEnergy| match e {
        StoredEnergy::Present {
            prefault_energy_j, ..
        } => *prefault_energy_j,
        other => panic!("{other:?}"),
    };
    let mut rounded = 0;
    for i in 0..24 {
        let i = f64::from(i);
        let b = [1.0 + 0.37 * i, 1.9 + 0.11 * i, 0.7 + 0.23 * i].map(|b| 1e-4 * b);
        let off = |r: &[C64]| r.iter().fold(0.0, |sum, y| sum + y.im) != 0.0;
        rounded += usize::from(delta(b).chunks(3).any(off));
        let (one, three) = (bank(b), apart(b));
        let e = energy_at(&one, &before(&one, &["sw0"]), "b0");
        verdict(
            &format!("delta/one-voltage-{i}"),
            wants_earlier(&e, "bank"),
            &format!("{e:?}"),
        );
        // Planted: fed on all lines it holds what three capacitors hold.
        let all = ["sw0", "sw1", "sw2"];
        let e = joules(&energy_at(&one, &before(&one, &all), "b0"));
        let same = joules(&energy_at(&three, &before(&three, &all), "b0"));
        verdict(
            &format!("delta/planted-fed-{i}"),
            near(e, same, 1e-7) && e > 1e-3,
            &format!("{e} J against {same} J"),
        );
    }
    verdict(
        "delta/rounding-is-there",
        rounded > 12,
        &format!("{rounded} of 24 matrices have rows that sum to rounding"),
    );
}

#[test]
fn a_delta_in_one_element_grounds_nothing() {
    // A floating secondary with a capacitor bank between its nodes. The rows
    // of the bank's matrix sum to rounding, which is no path to earth.
    let shunt = delta([1e-4, 2e-4, 3e-4]);
    let bank = |shunt: Vec<C64>| {
        let mut z = vec![C64::ZERO; 9];
        for k in 0..3 {
            z[4 * k] = c(0.1, 0.0);
        }
        let kind = ElementKind::Series {
            from: names(&["x1", "x2", "x3"]),
            to: names(&["y1", "y2", "y3"]),
            z,
            shunt_half: Some(shunt),
        };
        let extra = vec![imp("mid", "x2", "x3", c(30.0, 0.0)), el("bank", kind)];
        let mut s = ungrounded_secondary(extra);
        s.nodes.extend(names(&["x3", "y1", "y2", "y3"]));
        s
    };
    let sums = shunt.chunks(3).map(|r| r.iter().fold(0.0, |s, y| s + y.im));
    let sums: Vec<f64> = sums.collect();
    verdict(
        "delta-ground/rounding-is-there",
        sums.iter().any(|s| *s != 0.0),
        &format!("{sums:?} S"),
    );
    let floating = bank(shunt.clone());
    let found = island_report(&floating, None).expect("report");
    let island = UngroundedSubnetwork {
        gauge: "x1".into(),
        nodes: names(&["x1", "x2", "x3", "y1", "y2", "y3"]),
        likely_cause: LikelyCause::NoBond(names(&["t1"])),
    };
    verdict(
        "delta-ground/still-floating",
        found.ungrounded == [island],
        &format!("{found:?}"),
    );
    // The gauge-fixed solve is the one with three capacitors.
    let caps = [("x1", "x2", 1e-4), ("x2", "x3", 2e-4), ("x3", "x1", 3e-4)];
    let mut extra = vec![imp("mid", "x2", "x3", c(30.0, 0.0))];
    for (k, (p, q, b)) in caps.into_iter().enumerate() {
        extra.push(imp(&format!("cap{k}"), p, q, c(0.0, -0.5 / b)));
    }
    let mut same = ungrounded_secondary(extra);
    same.nodes.push("x3".into());
    let (one, three) = (run(&floating), run(&same));
    for (p, q) in [("x1", "x2"), ("x2", "x3")] {
        let d = (v(&one, p) - v(&one, q)) - (v(&three, p) - v(&three, q));
        verdict(
            &format!("delta-ground/{p}-{q}"),
            d.abs() < 1e-3 && (v(&one, p) - v(&one, q)).abs() > 1.0,
            &format!("{} V apart", d.abs()),
        );
    }
    // Planted: 1e-9 S from one conductor to earth is a declared path.
    let mut leaky = shunt;
    leaky[0] = leaky[0] + c(1e-9, 0.0);
    let found = island_report(&bank(leaky), None).expect("report");
    verdict(
        "delta-ground/planted-leak",
        found.ungrounded.is_empty(),
        &format!("{found:?}"),
    );
}

#[test]
fn a_coil_never_subtracts_from_a_capacitor() {
    let omega = core::f64::consts::TAU * 60.0;
    let b = 1e-4;
    let wire = [c(1e-3, 0.0); 3];
    let far = ["f0", "f1", "f2"];
    let line = |emf: [C64; 3], y: [f64; 9]| {
        let y = y.map(|v| c(0.0, b * v)).to_vec();
        let s = switched_lines(emf, vec![three(far, wire, Some(y))], &far);
        let then = before(&s, &["sw0", "sw1", "sw2"]);
        ["b0", "b1", "b2"].map(|node| energy_at(&s, &then, node))
    };
    // A capacitor on one phase and coils on the others: two ends of C V^2.
    let e = line(phases(), [1.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, -3.0]);
    let joules = 2.0 * 120.0 * 120.0 * b / omega;
    verdict(
        "coil/other-phases",
        holds(&e[0], "bank", joules)
            && e[1] == StoredEnergy::NoCapacitance
            && e[2] == StoredEnergy::NoCapacitance,
        &format!("{e:?} against {joules} J"),
    );
    // Two legs at 120 and -120 V, coupled: b from each to the reference and
    // b between them, 240 V apart. All three crest together.
    let legs = [c(120.0, 0.0), c(-120.0, 0.0), c(120.0, 0.0)];
    let e = line(legs, [2.0, -1.0, 0.0, -1.0, 2.0, 0.0, 0.0, 0.0, 0.0]);
    let joules = 2.0 * b / omega * (2.0 * 120.0 * 120.0 + 240.0 * 240.0);
    verdict(
        "coil/coupled-capacitors",
        holds(&e[0], "bank", joules) && e[1] == e[0] && e[2] == StoredEnergy::NoCapacitance,
        &format!("{e:?} against {joules} J"),
    );
    // Coupled coils hold none, and a pair that is neither states none.
    let e = line(legs, [-2.0, 1.0, 0.0, 1.0, -2.0, 0.0, 0.0, 0.0, 0.0]);
    verdict(
        "coil/coupled-coils",
        e == [const { StoredEnergy::NoCapacitance }; 3],
        &format!("{e:?}"),
    );
    let e = line(legs, [1.0, 2.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    let unstated = StoredEnergy::NotComputed {
        missing_input: "element_capacitance",
        elements: names(&["bank"]),
    };
    verdict(
        "coil/neither",
        e[0] == unstated && e[1] == unstated && e[2] == StoredEnergy::NoCapacitance,
        &format!("{e:?}"),
    );
}

#[test]
fn a_series_branch_of_negative_reactance_is_a_capacitor() {
    // One branch from two buses to ground, each behind its own breaker.
    let energy = |z: [C64; 4]| {
        let s = spec(
            &["gnd", "s", "b1", "b2"],
            vec![
                src("vs", "s", c(120.0, 0.0)),
                switch("sw1", "s", "b1", false),
                switch("sw2", "s", "b2", false),
                imp("tie", "b1", "b2", c(50.0, 0.0)),
                el(
                    "branch",
                    ElementKind::Series {
                        from: names(&["b1", "b2"]),
                        to: names(&["gnd", "gnd"]),
                        z: z.to_vec(),
                        shunt_half: None,
                    },
                ),
            ],
        );
        let earlier = run(&before(&s, &["sw1", "sw2"]));
        let mut found = island_report(&s, Some(&earlier)).expect("report");
        assert_eq!(found.de_energized.len(), 1, "{found:?}");
        found.de_energized.remove(0).stored_energy
    };
    let (zero, coil) = (C64::ZERO, c(1.0, 5.0));
    let crest = |x: f64| 120.0 * 120.0 / (core::f64::consts::TAU * 60.0 * x);
    let present = |s: &StoredEnergy, joules: f64| {
        matches!(s, StoredEnergy::Present { elements, prefault_energy_j }
            if elements == &names(&["branch"]) && near(*prefault_energy_j, joules, 1e-12))
    };
    let one = energy([c(0.0, -20.0), zero, zero, coil]);
    verdict(
        "series/one-conductor",
        present(&one, crest(20.0)),
        &format!("{one:?} against {} J", crest(20.0)),
    );
    let two = energy([c(0.0, -20.0), zero, zero, c(0.0, -30.0)]);
    verdict(
        "series/both-conductors",
        present(&two, crest(20.0) + crest(30.0)),
        &format!("{two:?}"),
    );
    // Coupled conductors state an impedance matrix, not capacitances.
    let mutual = c(0.0, 1.0);
    let coupled = energy([c(0.0, -20.0), mutual, mutual, coil]);
    verdict(
        "series/coupled",
        coupled
            == StoredEnergy::NotComputed {
                missing_input: "element_capacitance",
                elements: names(&["branch"]),
            },
        &format!("{coupled:?}"),
    );
    // Nor do two equal coils whose mutual reactance exceeds their own: no
    // pair of coils is that.
    let beyond = energy([c(0.0, 1.0), c(0.0, 2.0), c(0.0, 2.0), c(0.0, 1.0)]);
    verdict(
        "series/mutual-beyond-self",
        beyond == coupled,
        &format!("{beyond:?}"),
    );
    // Planted: coils only, coupled or not, hold no charge.
    let coils = energy([coil, mutual, mutual, coil]);
    verdict(
        "series/planted-coils",
        coils == StoredEnergy::NoCapacitance,
        &format!("{coils:?}"),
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

    // Cable charge: the shunt admittance of a one-conductor branch, against
    // one capacitor to the reference at each of its two ends.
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
