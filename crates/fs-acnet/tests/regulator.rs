//! Step voltage regulators (FE bead B-W1-ACNET-10; FE §6.3.1).
//!
//! O1: a radial feeder with a regulator has a closed form at every tap,
//! linear and with a constant-power load. The element is held to it at fixed
//! taps, and the settled taps to a scan of it: the band, the tap that stops
//! the search from each side, a tap at its limit, line-drop compensation, and
//! the refusals when no tap can hold the band. Then the element's own two
//! equations between phases, and the same network at its settled taps in the
//! fault, X/R and peak studies.
//!
//! What is not here: time delays, reverse power, the change of impedance with
//! the tap, and any comparison with a manufacturer's or a field record.

use core::f64::consts::TAU;

use fs_acnet::{
    AcNetError, DrivingPoint, Element, ElementCurrents, ElementKind, FaultBranch, MAX_TAP_CHANGES,
    MultimodeControls, MultimodeOutcome, NetworkReport, NetworkSpec, NonlinearControls,
    PeakCurrent, PhasorConvention, RegulationControls, RegulationReport, RegulatorCause,
    RegulatorControl, StepRegulator, TapPosition, factor, peak_multimode, settle_regulators, solve,
    x_over_r,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

/// The usual 32-step, plus or minus 10 % regulator's step.
const STEP: f64 = 0.00625;
const SOLVE: NonlinearControls = NonlinearControls {
    voltage_tol_v: 1e-7,
    power_tol_va: 1e-3,
    fixed_point_max_iterations: 400,
    anderson_depth: 3,
    newton_max_iterations: 40,
};

/// One JSONL verdict; the detail is written escaped.
fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/regulator\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn near(case: &str, got: f64, want: f64, relative: f64) {
    verdict(
        case,
        (got - want).abs() <= relative * want.abs(),
        &format!("got {got:.15e}, want {want:.15e} within {relative:e}"),
    );
}

fn near_c(case: &str, got: C64, want: C64, relative: f64) {
    verdict(
        case,
        (got - want).abs() <= relative * want.abs(),
        &format!("got {got:?}, want {want:?} within {relative:e}"),
    );
}

fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let key = StreamKey {
            seed: 13,
            kernel_id: 4121,
            tile: 0,
            iteration: 0,
        };
        f(&Cx::new(
            gate,
            arena,
            key,
            Budget::INFINITE,
            ExecMode::Deterministic,
        ))
    })
}

fn cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    with_cx(&CancelGate::new(), f)
}

const fn c(re: f64, im: f64) -> C64 {
    C64::new(re, im)
}

fn net(elements: Vec<Element>) -> NetworkSpec {
    let mut nodes: Vec<String> = vec!["g".into()];
    for e in &elements {
        for t in e.kind.terminals() {
            if !nodes.iter().any(|n| n == t) {
                nodes.push(t.to_string());
            }
        }
    }
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "g".into(),
        nodes,
        elements,
    }
}

fn el(id: &str, kind: ElementKind) -> Element {
    Element {
        id: id.into(),
        kind,
    }
}

fn source(id: &str, pos: &str, emf: C64, z: C64) -> Element {
    el(
        id,
        ElementKind::TheveninSource {
            pos: pos.into(),
            neg: "g".into(),
            emf,
            z,
        },
    )
}

fn impedance(id: &str, a: &str, b: &str, z: C64) -> Element {
    el(
        id,
        ElementKind::Impedance {
            a: a.into(),
            b: b.into(),
            z,
        },
    )
}

fn regulator(id: &str, [s, l, common]: [&str; 3], tap: i32, z: C64) -> Element {
    el(
        id,
        ElementKind::StepRegulator(StepRegulator {
            source: s.into(),
            load: l.into(),
            common: common.into(),
            ratio_per_step: STEP,
            tap,
            z_ohm: z,
        }),
    )
}

fn control(element: &str, setpoint_v: f64, bandwidth_v: f64) -> RegulatorControl {
    RegulatorControl {
        element: element.into(),
        tap_min: -16,
        tap_max: 16,
        setpoint_v,
        bandwidth_v,
        line_drop_ohm: C64::ZERO,
    }
}

fn controls(regulators: Vec<RegulatorControl>) -> RegulationControls {
    RegulationControls {
        regulators,
        max_tap_changes: 200,
        solve: None,
    }
}

fn settle(
    spec: &NetworkSpec,
    controls: &RegulationControls,
) -> Result<RegulationReport, AcNetError> {
    cx(|cx| settle_regulators(spec, controls, cx))
}

fn voltage(r: &NetworkReport, node: &str) -> C64 {
    r.node_voltages
        .iter()
        .find(|v| v.node == node)
        .expect("node")
        .voltage
}

fn currents(r: &NetworkReport, id: &str) -> Vec<C64> {
    match &r
        .elements
        .iter()
        .find(|e| e.id == id)
        .expect("element")
        .currents
    {
        ElementCurrents::Computed(i) => i.clone(),
        ElementCurrents::Indeterminate(why) => panic!("{id}: {why:?}"),
    }
}

fn ratio(tap: i32) -> f64 {
    1.0 + f64::from(tap) * STEP
}

/// A source behind `zs`, the regulator, and a load, all to the reference.
#[derive(Clone, Copy)]
struct Radial {
    emf: C64,
    zs: C64,
    z: C64,
    load: C64,
}

const FEEDER: Radial = Radial {
    emf: c(7200.0, 0.0),
    zs: c(0.5, 2.0),
    z: c(0.02, 0.15),
    load: c(30.0, 12.0),
};

impl Radial {
    /// The current out of the regulator at `tap`, by referring the source to
    /// its load side.
    fn current(&self, tap: i32) -> C64 {
        let a = ratio(tap);
        self.emf.scale(a) / (self.load + self.z + self.zs.scale(a * a))
    }

    fn load_v(&self, tap: i32) -> f64 {
        (self.current(tap) * self.load).abs()
    }

    /// Nodes `s{tag}` and `l{tag}`, elements `src{tag}`, `reg{tag}` and
    /// `load{tag}`.
    fn elements(&self, tag: &str, tap: i32) -> Vec<Element> {
        let (s, l) = (format!("s{tag}"), format!("l{tag}"));
        vec![
            source(&format!("src{tag}"), &s, self.emf, self.zs),
            regulator(&format!("reg{tag}"), [&s, &l, "g"], tap, self.z),
            impedance(&format!("load{tag}"), &l, "g", self.load),
        ]
    }

    fn net(&self, tap: i32) -> NetworkSpec {
        net(self.elements("", tap))
    }
}

/// The first tap in the band, going from `start` towards it.
fn first_in_band(v: impl Fn(i32) -> f64, start: i32, setpoint: f64, bandwidth: f64) -> i32 {
    let mut tap = start;
    while (v(tap) - setpoint).abs() > 0.5 * bandwidth {
        tap += if v(tap) < setpoint { 1 } else { -1 };
        assert!((-16..=16).contains(&tap), "the case has a tap in its band");
    }
    tap
}

#[test]
fn a_fixed_tap_is_the_closed_form() {
    for tap in [-16, -3, 0, 1, 16] {
        let r = cx(|cx| solve(&FEEDER.net(tap), cx)).expect("solves");
        let out = FEEDER.current(tap);
        let i = currents(&r, "reg");
        near_c(&format!("fixed/{tap}/out"), -i[1], out, 1e-12);
        near_c(
            &format!("fixed/{tap}/in"),
            i[0],
            out.scale(ratio(tap)),
            1e-12,
        );
        near_c(
            &format!("fixed/{tap}/load-v"),
            voltage(&r, "l"),
            out * FEEDER.load,
            1e-12,
        );
        let sum = i[0] + i[1] + i[2];
        verdict(
            &format!("fixed/{tap}/currents-sum"),
            sum.abs() <= 1e-12 * out.abs(),
            &format!("{sum:?}"),
        );
        // It absorbs its series loss and nothing else.
        let absorbed = r
            .elements
            .iter()
            .find(|e| e.id == "reg")
            .and_then(|e| e.power_absorbed)
            .expect("power");
        near_c(
            &format!("fixed/{tap}/loss"),
            absorbed,
            FEEDER.z.scale(out.norm_sq()),
            1e-8,
        );
    }
}

/// `[source, load]` currents and the two equations of the element, from the
/// reported voltages and currents alone.
fn two_port(case: &str, r: &NetworkReport, id: &str, nodes: [&str; 3], tap: i32, z: C64) {
    let i = currents(r, id);
    let [s, l, common] = nodes.map(|n| voltage(r, n));
    let a = ratio(tap);
    near_c(
        &format!("{case}/voltage"),
        l - common - z * i[1],
        (s - common).scale(a),
        1e-11,
    );
    near_c(&format!("{case}/ampere-turns"), i[0], -i[1].scale(a), 1e-10);
}

/// Three phases, an open-delta pair of regulators, and a delta load.
fn open_delta(taps: [i32; 2]) -> NetworkSpec {
    let phase = |k: f64| {
        let angle = -TAU * k / 3.0;
        c(7200.0 * angle.cos(), 7200.0 * angle.sin())
    };
    let z = FEEDER.z;
    net(vec![
        source("ea", "a", phase(0.0), c(0.3, 1.1)),
        source("eb", "b", phase(1.0), c(0.3, 1.1)),
        source("ec", "c", phase(2.0), c(0.3, 1.1)),
        regulator("rab", ["a", "ra", "b"], taps[0], z),
        regulator("rcb", ["c", "rc", "b"], taps[1], z),
        impedance("lab", "ra", "b", c(90.0, 30.0)),
        impedance("lbc", "b", "rc", c(70.0, 45.0)),
        impedance("lca", "rc", "ra", c(110.0, 20.0)),
    ])
}

#[test]
fn an_open_delta_pair_regulates_two_line_voltages() {
    let r = cx(|cx| solve(&open_delta([5, -7]), cx)).expect("solves");
    two_port("open-delta/ab", &r, "rab", ["a", "ra", "b"], 5, FEEDER.z);
    two_port("open-delta/cb", &r, "rcb", ["c", "rc", "b"], -7, FEEDER.z);

    let request = controls(vec![
        control("rcb", 12_470.0, 160.0),
        control("rab", 12_470.0, 160.0),
    ]);
    let settled = settle(&open_delta([0, 0]), &request).expect("settles");
    let v = settled.steady_state.network();
    for (state, node) in settled.regulators.iter().zip(["ra", "rc"]) {
        let line = (voltage(v, node) - voltage(v, "b")).abs();
        near(
            &format!("open-delta/{node}/relay"),
            state.relay_v,
            line,
            1e-12,
        );
        verdict(
            &format!("open-delta/{node}/band"),
            state.in_band && (line - 12_470.0).abs() <= 80.0 && state.tap > 0,
            &format!("{state:?}"),
        );
    }
}

#[test]
fn the_settled_tap_is_the_first_in_the_band_from_either_side() {
    let (setpoint, bandwidth) = (7200.0, 110.0);
    let mut reached = Vec::new();
    for start in [-16, 0, 16] {
        let want = first_in_band(|t| FEEDER.load_v(t), start, setpoint, bandwidth);
        let r = settle(
            &FEEDER.net(start),
            &controls(vec![control("reg", setpoint, bandwidth)]),
        )
        .expect("settles");
        let state = &r.regulators[0];
        verdict(
            &format!("band/from {start}"),
            state.tap == want
                && state.tap_start == start
                && state.in_band
                && state.position == TapPosition::Within
                && r.tap_changes == want.abs_diff(start) as usize,
            &format!("want tap {want}: {state:?}, {} changes", r.tap_changes),
        );
        near(
            &format!("band/from {start}/volts"),
            state.regulated_v,
            FEEDER.load_v(want),
            1e-12,
        );
        verdict(
            &format!("band/from {start}/network"),
            r.network == FEEDER.net(want),
            "the declared network with only the tap changed",
        );
        reached.push(state.tap);
    }
    // Hysteresis: the band holds more than one tap, and each side stops at
    // its own.
    verdict(
        "band/hysteresis",
        reached[0] == reached[1] && reached[1] < reached[2],
        &format!("{reached:?}"),
    );
    // A regulator already in its band does not move.
    let still = settle(
        &FEEDER.net(reached[2]),
        &controls(vec![control("reg", setpoint, bandwidth)]),
    )
    .expect("settles");
    verdict(
        "band/no-move",
        still.tap_changes == 0 && still.regulators[0].tap == reached[2],
        &format!("{:?}", still.regulators),
    );
}

#[test]
fn a_tap_at_its_limit_says_whether_the_band_is_met() {
    let at = |setpoint: f64, tap_min: i32, tap_max: i32| {
        let request = RegulatorControl {
            tap_min,
            tap_max,
            ..control("reg", setpoint, 110.0)
        };
        let r = settle(&FEEDER.net(0), &controls(vec![request])).expect("settles");
        r.regulators[0].clone()
    };
    let high = at(9000.0, -16, 16);
    verdict(
        "limit/high",
        high.tap == 16 && high.position == TapPosition::AtMaximum && !high.in_band,
        &format!("{high:?}"),
    );
    near("limit/high/volts", high.relay_v, FEEDER.load_v(16), 1e-12);
    let low = at(5000.0, -16, 16);
    verdict(
        "limit/low",
        low.tap == -16 && low.position == TapPosition::AtMinimum && !low.in_band,
        &format!("{low:?}"),
    );
    // The last tap is also the first in the band: at the limit, and held.
    let want = first_in_band(|t| FEEDER.load_v(t), 0, 7200.0, 110.0);
    let held = at(7200.0, -16, want);
    verdict(
        "limit/held",
        held.tap == want && held.position == TapPosition::AtMaximum && held.in_band,
        &format!("{held:?}"),
    );
    // One tap fewer, and it is not.
    let short = at(7200.0, -16, want - 1);
    verdict(
        "limit/one-short",
        short.tap == want - 1 && !short.in_band,
        &format!("{short:?}"),
    );
}

#[test]
fn line_drop_compensation_holds_the_far_end() {
    let line = c(0.8, 1.6);
    let far = |tap: i32| {
        let mut elements = FEEDER.elements("", tap);
        elements.pop();
        elements.push(impedance("line", "l", "f", line));
        elements.push(impedance("load", "f", "g", FEEDER.load));
        net(elements)
    };
    let request = |line_drop_ohm: C64| {
        controls(vec![RegulatorControl {
            line_drop_ohm,
            ..control("reg", 7200.0, 110.0)
        }])
    };
    let compensated = settle(&far(0), &request(line)).expect("settles");
    let v = compensated.steady_state.network();
    let state = &compensated.regulators[0];
    near(
        "line-drop/relay-is-the-far-end",
        state.relay_v,
        voltage(v, "f").abs(),
        1e-11,
    );
    near(
        "line-drop/regulated-is-the-terminal",
        state.regulated_v,
        voltage(v, "l").abs(),
        1e-12,
    );
    verdict(
        "line-drop/band",
        state.in_band && (voltage(v, "f").abs() - 7200.0).abs() <= 55.0,
        &format!("{state:?}"),
    );
    // Without it the terminal is held and the far end is below the band.
    let plain = settle(&far(0), &request(C64::ZERO)).expect("settles");
    let low = voltage(plain.steady_state.network(), "f").abs();
    verdict(
        "line-drop/without",
        plain.regulators[0].in_band && plain.regulators[0].tap < state.tap && low < 7145.0,
        &format!("{:?}, far end {low} V", plain.regulators),
    );
}

#[test]
fn a_band_narrower_than_a_tap_is_refused_as_hunting() {
    // Halfway between two taps, with a band that holds neither.
    let below = first_in_band(|t| FEEDER.load_v(t), 0, 7200.0, 110.0);
    let setpoint = 0.5 * (FEEDER.load_v(below) + FEEDER.load_v(below + 1));
    let gap = FEEDER.load_v(below + 1) - FEEDER.load_v(below);
    let run = |bandwidth: f64| {
        settle(
            &FEEDER.net(0),
            &controls(vec![control("reg", setpoint, bandwidth)]),
        )
    };
    let refused = run(0.9 * gap);
    let named = match &refused {
        Err(AcNetError::RegulatorNonConvergence {
            cause: RegulatorCause::Hunting(taps),
        }) => {
            taps.len() == 1
                && taps[0].element == "reg"
                && taps[0].low == below
                && taps[0].high == below + 1
        }
        _ => false,
    };
    verdict("hunting/refused", named, &format!("{refused:?}"));
    let text = refused.expect_err("refused").to_string();
    verdict(
        "hunting/message",
        text.contains("\"reg\"") && text.contains(&format!("{below} and {}", below + 1)),
        &text,
    );
    let wider = run(1.1 * gap).expect("a band wider than the tap settles");
    verdict(
        "hunting/wider",
        wider.regulators[0].in_band && wider.regulators[0].tap == below,
        &format!("{:?}", wider.regulators),
    );
}

#[test]
fn the_tap_change_limit_is_exact() {
    let want = first_in_band(|t| FEEDER.load_v(t), 0, 7200.0, 110.0).unsigned_abs() as usize;
    let run = |max_tap_changes: usize| {
        settle(
            &FEEDER.net(0),
            &RegulationControls {
                max_tap_changes,
                ..controls(vec![control("reg", 7200.0, 110.0)])
            },
        )
    };
    let enough = run(want).expect("just enough");
    verdict(
        "tap-changes/enough",
        want > 1 && enough.tap_changes == want,
        &format!("{want} needed, {} made", enough.tap_changes),
    );
    let short = run(want - 1);
    verdict(
        "tap-changes/one-short",
        matches!(
            &short,
            Err(AcNetError::RegulatorNonConvergence {
                cause: RegulatorCause::TapChangeLimit(n),
            }) if *n == want - 1
        ),
        &format!("{short:?}"),
    );
}

#[test]
fn several_regulators_settle_together_in_any_order() {
    let phases = [
        ("a", FEEDER),
        (
            "b",
            Radial {
                load: c(18.0, 9.0),
                ..FEEDER
            },
        ),
        (
            "c",
            Radial {
                load: c(200.0, 10.0),
                ..FEEDER
            },
        ),
    ];
    let mut elements: Vec<Element> = phases
        .iter()
        .flat_map(|(tag, f)| f.elements(tag, 0))
        .collect();
    let mut wanted: Vec<RegulatorControl> = phases
        .iter()
        .map(|(tag, _)| control(&format!("reg{tag}"), 7200.0, 110.0))
        .collect();
    let first = settle(&net(elements.clone()), &controls(wanted.clone())).expect("settles");
    for ((tag, f), state) in phases.iter().zip(&first.regulators) {
        let want = first_in_band(|t| f.load_v(t), 0, 7200.0, 110.0);
        verdict(
            &format!("wye/{tag}"),
            state.element == format!("reg{tag}") && state.tap == want && state.in_band,
            &format!("want tap {want}: {state:?}"),
        );
    }
    let same_nodes = net(elements.clone()).nodes;
    elements.reverse();
    wanted.rotate_left(1);
    let mut shuffled = net(elements);
    shuffled.nodes = same_nodes;
    let second = settle(&shuffled, &controls(wanted)).expect("settles");
    verdict(
        "wye/order",
        first.regulators == second.regulators && first.tap_changes == second.tap_changes,
        &format!("{:?}", second.regulators),
    );

    // In series: the second sees the first's taps.
    let series = |taps: [i32; 2]| {
        net(vec![
            source("src", "s", FEEDER.emf, FEEDER.zs),
            regulator("r1", ["s", "m", "g"], taps[0], FEEDER.z),
            impedance("line", "m", "n", c(1.0, 2.0)),
            regulator("r2", ["n", "l", "g"], taps[1], FEEDER.z),
            impedance("load", "l", "g", FEEDER.load),
        ])
    };
    let request = controls(vec![
        control("r1", 7200.0, 110.0),
        control("r2", 7200.0, 110.0),
    ]);
    let r = settle(&series([0, 0]), &request).expect("settles");
    let taps = [r.regulators[0].tap, r.regulators[1].tap];
    let frozen = cx(|cx| solve(&series(taps), cx)).expect("solves");
    let held = ["m", "l"].map(|n| voltage(&frozen, n).abs());
    verdict(
        "series/both-held",
        held.iter().all(|v| (v - 7200.0).abs() <= 55.0) && taps[0] > 0 && taps[1] > 0,
        &format!("taps {taps:?}, volts {held:?}"),
    );
}

/// The upper voltage of a constant-power load `s` behind the regulator, from
/// `|V|^4 + |V|^2 (2 (P R + Q X) - |E|^2) + |s|^2 |Z|^2 = 0`.
fn constant_power_v(tap: i32, s: C64) -> f64 {
    let a = ratio(tap);
    let z = FEEDER.z + FEEDER.zs.scale(a * a);
    let e = a * FEEDER.emf.abs();
    let half = 0.5 * (e * e) - (s.re * z.re + s.im * z.im);
    let product = s.norm_sq() * z.norm_sq();
    (half + (half * half - product).sqrt()).sqrt()
}

#[test]
fn a_constant_power_load_settles_through_the_nonlinear_solve() {
    let s = c(1.4e6, 0.6e6);
    let mut elements = FEEDER.elements("", 0);
    elements[2] = el(
        "load",
        ElementKind::ZipLoad {
            a: "l".into(),
            b: "g".into(),
            v_ref_v: 7200.0,
            s_ref_va: s,
            zip_p: [0.0, 0.0, 1.0],
            zip_q: [0.0, 0.0, 1.0],
            v_min_v: 3000.0,
        },
    );
    let spec = net(elements);
    let request = RegulationControls {
        solve: Some(SOLVE),
        ..controls(vec![control("reg", 7200.0, 110.0)])
    };
    let r = settle(&spec, &request).expect("settles");
    let want = first_in_band(|t| constant_power_v(t, s), 0, 7200.0, 110.0);
    let state = &r.regulators[0];
    verdict(
        "constant-power/tap",
        state.tap == want && want > 0 && state.in_band,
        &format!("want tap {want}: {state:?}"),
    );
    near(
        "constant-power/volts",
        state.regulated_v,
        constant_power_v(want, s),
        1e-9,
    );
    // Without the nonlinear controls the load is refused, not linearized.
    let linear = settle(&spec, &controls(vec![control("reg", 7200.0, 110.0)]));
    verdict(
        "constant-power/needs-controls",
        matches!(&linear, Err(AcNetError::NonlinearElement { element }) if element == "load"),
        &format!("{linear:?}"),
    );
}

#[test]
fn other_studies_take_the_settled_taps_as_frozen() {
    let r = settle(
        &FEEDER.net(0),
        &controls(vec![control("reg", 7200.0, 110.0)]),
    )
    .expect("settles");
    let a = r.regulators[0].ratio;
    let bolt = [FaultBranch {
        id: "bolt".into(),
        from: "l".into(),
        to: "g".into(),
        z_ohm: C64::ZERO,
    }];
    let fault = cx(|cx| factor(&r.network, cx)?.fault(&bolt, cx)).expect("fault");
    let behind = FEEDER.z + FEEDER.zs.scale(a * a);
    let ElementCurrents::Computed(i) = &fault.branches[0].currents else {
        panic!("{:?}", fault.branches);
    };
    near_c("frozen/fault", i[0], FEEDER.emf.scale(a) / behind, 1e-11);

    // The driving point at the load terminal, source side referred by a^2.
    let mut unloaded = r.network.clone();
    unloaded.elements.pop();
    let at = DrivingPoint::ToReference("l".into());
    let xr = cx(|cx| x_over_r(&unloaded, &at, cx)).expect("x/r");
    near_c("frozen/driving-point", xr.z_ohm, behind, 1e-11);
    let split = xr.separate_rx.expect("separate");
    near("frozen/r-sep", split.r_sep_ohm, behind.re, 1e-11);
    near("frozen/x-sep", split.x_sep_ohm, behind.im, 1e-11);

    // With no resistance of its own, its R-only network does not exist.
    for e in &mut unloaded.elements {
        if let ElementKind::StepRegulator(s) = &mut e.kind {
            s.z_ohm = c(0.0, 0.15);
        }
    }
    let xr = cx(|cx| x_over_r(&unloaded, &at, cx)).expect("x/r");
    verdict(
        "frozen/no-resistance",
        xr.separate_rx.is_err() && xr.complex_thevenin.is_ok(),
        &format!("{xr:?}"),
    );
}

#[test]
fn the_multimode_peak_is_that_of_the_referred_network() {
    let tap = 9;
    let a = ratio(tap);
    let station = c(4.0, 1.0);
    let with = net(vec![
        source("src", "s", FEEDER.emf, FEEDER.zs),
        impedance("station", "s", "g", station),
        regulator("reg", ["s", "l", "g"], tap, FEEDER.z),
        impedance("load", "l", "g", FEEDER.load),
    ]);
    let referred = net(vec![
        source("src", "s", FEEDER.emf.scale(a), FEEDER.zs.scale(a * a)),
        impedance("station", "s", "g", station.scale(a * a)),
        impedance("reg", "s", "l", FEEDER.z),
        impedance("load", "l", "g", FEEDER.load),
    ]);
    let peak = |spec: &NetworkSpec| {
        let limits = MultimodeControls {
            max_states: 16,
            max_evaluations: 200_000,
            relative_gap: 1e-10,
        };
        let bolt = [FaultBranch {
            id: "bolt".into(),
            from: "l".into(),
            to: "g".into(),
            z_ohm: C64::ZERO,
        }];
        let outcome = cx(|cx| peak_multimode(spec, &bolt, &limits, cx)).expect("peak");
        let MultimodeOutcome::Computed(p) = outcome else {
            panic!("{outcome:?}");
        };
        let PeakCurrent::Computed(current) = &p.terminals[0].current_into_fault else {
            panic!("{:?}", p.terminals);
        };
        *current
    };
    let (got, want) = (peak(&with), peak(&referred));
    near("multimode/peak", got.peak_a, want.peak_a, 1e-8);
    near("multimode/rms", got.sym_rms_a, want.sym_rms_a, 1e-10);
    // Nothing flows into a fault before it: what is left is rounding on the
    // fault current's scale.
    let rest = got.prefault_rms_a.max(want.prefault_rms_a);
    verdict(
        "multimode/prefault",
        rest <= 1e-10 * want.sym_rms_a,
        &format!("{rest:e} A before a fault of {} A", want.sym_rms_a),
    );
}

#[test]
fn malformed_regulators_and_controls_are_refused_by_name() {
    type Change = Box<dyn Fn(&mut StepRegulator)>;
    let element = |change: &dyn Fn(&mut StepRegulator)| {
        let mut spec = FEEDER.net(0);
        for e in &mut spec.elements {
            if let ElementKind::StepRegulator(r) = &mut e.kind {
                change(r);
            }
        }
        cx(|cx| solve(&spec, cx))
    };
    let changes: Vec<(&str, Change)> = vec![
        ("same-node", Box::new(|r| r.load = "s".into())),
        ("zero-step", Box::new(|r| r.ratio_per_step = 0.0)),
        ("nan-step", Box::new(|r| r.ratio_per_step = f64::NAN)),
        ("negative-ratio", Box::new(|r| r.tap = -200)),
        ("zero-z", Box::new(|r| r.z_ohm = C64::ZERO)),
        ("negative-r", Box::new(|r| r.z_ohm = c(-0.1, 0.2))),
        ("negative-x", Box::new(|r| r.z_ohm = c(0.1, -0.2))),
    ];
    for (name, change) in &changes {
        let got = element(change);
        verdict(
            &format!("bad-element/{name}"),
            matches!(&got, Err(AcNetError::BadStepRegulator { element, .. }) if element == "reg"),
            &format!("{got:?}"),
        );
    }

    let good = control("reg", 7200.0, 110.0);
    let named = |change: &dyn Fn(&mut RegulatorControl)| {
        let mut one = good.clone();
        change(&mut one);
        vec![one]
    };
    let cases = [
        ("unknown", named(&|r| r.element = "nothing".into())),
        ("not-a-regulator", named(&|r| r.element = "load".into())),
        ("twice", vec![good.clone(), good.clone()]),
        (
            "limits-crossed",
            named(&|r| (r.tap_min, r.tap_max) = (4, -4)),
        ),
        ("start-outside", named(&|r| r.tap_min = 1)),
        ("setpoint", named(&|r| r.setpoint_v = 0.0)),
        ("bandwidth", named(&|r| r.bandwidth_v = 0.0)),
        ("line-drop", named(&|r| r.line_drop_ohm = c(f64::NAN, 0.0))),
    ];
    for (name, regulators) in cases {
        let want = regulators[0].element.clone();
        let got = settle(&FEEDER.net(0), &controls(regulators));
        verdict(
            &format!("bad-control/{name}"),
            matches!(&got, Err(AcNetError::BadRegulatorControl { element, .. }) if *element == want),
            &format!("{got:?}"),
        );
    }
    for limit in [0, MAX_TAP_CHANGES + 1] {
        let got = settle(
            &FEEDER.net(0),
            &RegulationControls {
                max_tap_changes: limit,
                ..controls(vec![good.clone()])
            },
        );
        verdict(
            &format!("bad-control/limit-{limit}"),
            matches!(&got, Err(AcNetError::BadTapChangeLimit { max_tap_changes }) if *max_tap_changes == limit),
            &format!("{got:?}"),
        );
    }

    let gate = CancelGate::new();
    gate.request();
    let got = with_cx(&gate, |cx| {
        settle_regulators(&FEEDER.net(0), &controls(vec![good.clone()]), cx)
    });
    verdict(
        "cancelled",
        matches!(got, Err(AcNetError::Cancelled)),
        &format!("{got:?}"),
    );
}
