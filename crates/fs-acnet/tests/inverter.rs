//! fs-acnet's inverters in the steady state (FE bead B-W2-PV.2). One JSONL
//! verdict per case.
//! - A motor start on an island: below the inverter's figure for the start's
//!   duration the terminal voltages, above it the demand and the limit and no
//!   voltage.
//! - An unbalanced split-phase load against Ohm's law.
//! - More active power than the DC side has.
//! - A grid-following inverter at its current limit, at its DC side's power,
//!   and beside a grid-forming one.
//! - Each malformed value and network.
//!
//! No-claim boundary: single steady states. Nothing here says what an inverter
//! does in a fault, beyond its limit, or beside another that forms a grid.

use fs_acnet::{
    AcNetError, CurrentLimit, DcSupply, Element, ElementKind, GridFollowingInverter,
    GridFormingInverter, InductionMotor, InverterSystem, IslandControls, IslandSolution,
    NetworkReport, NetworkSpec, NonlinearControls, PhasorConvention, ShaftLoad, ShaftLoadControls,
    SurgeFigure, solve_island, solve_nonlinear,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

/// One JSONL verdict; the detail is written escaped.
fn verdict(case: &str, pass: bool, detail: &str) {
    println!(
        "{{\"suite\":\"fs-acnet/inverter\",\"case\":\"{case}\",\"verdict\":\"{}\",\"detail\":{detail:?}}}",
        if pass { "pass" } else { "fail" }
    );
    assert!(pass, "case {case}: {detail}");
}

fn close(case: &str, got: f64, want: f64, tolerance: f64) {
    verdict(
        case,
        (got - want).abs() <= tolerance,
        &format!("got {got}, want {want} within {tolerance}"),
    );
}

fn near(case: &str, got: C64, want: C64) {
    close(case, (got - want).abs() / want.abs(), 0.0, 1e-9);
}

fn with_cx<R>(f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let gate = CancelGate::new();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        let cx = Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 12,
                kernel_id: 4133,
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

const LINES: [&str; 3] = ["a", "b", "c"];

/// 60 A for ever, 120 A for 10 s and 180 A for 1 s.
fn inverter(system: InverterSystem) -> GridFormingInverter {
    let lines = match system {
        InverterSystem::SinglePhase => 1,
        InverterSystem::SplitPhase => 2,
        InverterSystem::Wye => 3,
    };
    GridFormingInverter {
        id: "inv".into(),
        system,
        lines: LINES[..lines].iter().map(ToString::to_string).collect(),
        neutral: "n".into(),
        line_to_neutral_v: 120.0,
        continuous_a: 60.0,
        surge: vec![
            SurgeFigure {
                current_a: 120.0,
                duration_s: 10.0,
            },
            SurgeFigure {
                current_a: 180.0,
                duration_s: 1.0,
            },
        ],
        dc: None,
    }
}

fn z(id: &str, a: &str, b: &str, z: C64) -> Element {
    Element {
        id: id.into(),
        kind: ElementKind::Impedance {
            a: a.into(),
            b: b.into(),
            z,
        },
    }
}

fn net(from: &GridFormingInverter, nodes: &[&str], more: Vec<Element>) -> NetworkSpec {
    let mut elements = from.elements().expect("the inverter is well formed");
    elements.extend(more);
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "n".into(),
        nodes: ["n".to_string()]
            .into_iter()
            .chain(from.lines.iter().cloned())
            .chain(nodes.iter().map(ToString::to_string))
            .collect(),
        elements,
    }
}

fn lasting(duration_s: Option<f64>) -> IslandControls {
    IslandControls {
        duration_s,
        solve: None,
        shaft_loads: None,
    }
}

fn nonlinear() -> NonlinearControls {
    NonlinearControls {
        voltage_tol_v: 1e-9,
        power_tol_va: 1e-6,
        fixed_point_max_iterations: 200,
        anderson_depth: 4,
        newton_max_iterations: 30,
    }
}

fn island(
    spec: &NetworkSpec,
    from: &GridFormingInverter,
    by: &IslandControls,
) -> Result<IslandSolution, AcNetError> {
    with_cx(|cx| solve_island(spec, from, by, cx))
}

fn voltage(report: &NetworkReport, node: &str) -> C64 {
    let found = report.node_voltages.iter().find(|n| n.node == node);
    found.expect("the node is reported").voltage
}

const STATOR: C64 = c(0.407, 0.528);
const MAGNETIZING: C64 = c(0.0, 19.1);
const ROTOR: C64 = c(0.283, 0.792);
const FEEDER: C64 = c(0.05, 0.02);

fn motor(id: &str, slip: f64) -> Element {
    Element {
        id: id.into(),
        kind: ElementKind::InductionMotor(InductionMotor {
            lines: LINES.map(|l| format!("{l}-motor")),
            stator_ohm: STATOR,
            magnetizing_ohm: MAGNETIZING,
            rotor_ohm: ROTOR,
            slip,
        }),
    }
}

/// `motors` like motors behind one feeder of the wye inverter.
fn motors(motors: Vec<Element>) -> NetworkSpec {
    let mut more: Vec<Element> = LINES
        .iter()
        .map(|l| z(&format!("feeder-{l}"), l, &format!("{l}-motor"), FEEDER))
        .collect();
    more.extend(motors);
    let nodes = LINES.map(|l| format!("{l}-motor"));
    net(
        &inverter(InverterSystem::Wye),
        &nodes.each_ref().map(String::as_str),
        more,
    )
}

fn over(result: Result<IslandSolution, AcNetError>) -> (f64, CurrentLimit, Option<f64>) {
    match result {
        Err(AcNetError::SourceCurrentLimitExceeded {
            element,
            demand_a,
            limit,
            duration_s,
        }) => {
            assert_eq!(element, "inv");
            (demand_a, limit, duration_s)
        }
        other => panic!("the demand is above the limit, got {other:?}"),
    }
}

#[test]
fn a_motor_start_beyond_the_figure_is_a_finding_and_no_dip() {
    let inverter = inverter(InverterSystem::Wye);
    // One motor at standstill, by hand.
    let locked = STATOR + ROTOR * MAGNETIZING / (ROTOR + MAGNETIZING);
    let one = 120.0 / (locked + FEEDER).abs();
    assert!(one > 60.0 && one < 90.0, "{one}");
    let start = motors(vec![motor("m1", 1.0)]);
    let r = island(&start, &inverter, &lasting(Some(5.0))).expect("120 A for 10 s is enough");
    close("start/demand", r.demand_a, one, 1e-9);
    assert_eq!(
        r.limit,
        CurrentLimit {
            current_a: 120.0,
            duration_s: Some(10.0)
        }
    );
    let network = r.steady_state.network();
    for (k, line) in LINES.iter().enumerate() {
        close(
            &format!("start/held-{line}"),
            voltage(network, line).abs(),
            120.0,
            1e-9,
        );
        let motor = voltage(network, &format!("{line}-motor"));
        close(
            &format!("start/motor-{line}"),
            motor.abs(),
            one * locked.abs(),
            1e-9,
        );
        close(
            &format!("start/line-{line}"),
            r.lines[k].current_a.abs(),
            one,
            1e-9,
        );
    }
    // The same start for longer than any figure lasts, and for ever.
    for duration in [Some(15.0), None] {
        let (demand, limit, asked) = over(island(&start, &inverter, &lasting(duration)));
        close("long-start/demand", demand, one, 1e-9);
        close("long-start/limit", limit.current_a, 60.0, 0.0);
        assert_eq!((limit.duration_s, asked), (None, duration));
    }
    // Two motors together pass the ten-second figure and not the one-second
    // one.
    let both = motors(vec![motor("m1", 1.0), motor("m2", 1.0)]);
    let two = 120.0 / (locked.scale(0.5) + FEEDER).abs();
    let (demand, limit, _) = over(island(&both, &inverter, &lasting(Some(5.0))));
    close("two-starts/demand", demand, two, 1e-9);
    close("two-starts/limit", limit.current_a, 120.0, 0.0);
    let short = island(&both, &inverter, &lasting(Some(0.5))).expect("180 A for 1 s is enough");
    close("two-starts/short", short.demand_a, two, 1e-9);
}

#[test]
fn an_unbalanced_split_phase_load_leaves_the_voltages_alone() {
    let mut inverter = inverter(InverterSystem::SplitPhase);
    inverter.continuous_a = 150.0;
    inverter.surge.clear();
    let loads = vec![
        z("first", "a", "n", c(1.5, 0.0)),
        z("second", "b", "n", c(3.0, 0.0)),
        z("across", "a", "b", c(4.0, 0.0)),
    ];
    let spec = net(&inverter, &[], loads);
    let r = island(&spec, &inverter, &lasting(None)).expect("the load is below the limit");
    near("split/first", r.lines[0].current_a, c(140.0, 0.0));
    near("split/second", r.lines[1].current_a, c(-100.0, 0.0));
    near(
        "split/second-voltage",
        voltage(r.steady_state.network(), "b"),
        c(-120.0, 0.0),
    );
    close("split/demand", r.demand_a, 140.0, 1e-9);
    close("split/power", r.power_w, 28_800.0, 1e-6);

    // 28.8 kW from a DC side with 30 kW, 96.5 % of which arrives.
    let dc = |available_w| {
        let mut with = inverter.clone();
        with.dc = Some(DcSupply {
            available_w,
            efficiency: 0.965,
        });
        island(&spec, &with, &lasting(None))
    };
    let r = dc(30_000.0).expect("28.95 kW is enough");
    close(
        "dc/available",
        r.available_w.expect("it is stated"),
        28_950.0,
        1e-9,
    );
    match dc(29_800.0) {
        Err(AcNetError::SourcePowerExceeded {
            element,
            demand_w,
            available_w,
        }) => {
            assert_eq!(element, "inv");
            close("dc/demand", demand_w, 28_800.0, 1e-6);
            close("dc/short", available_w, 28_757.0, 1e-9);
        }
        other => panic!("28.757 kW is not enough, got {other:?}"),
    }
}

#[test]
fn a_loaded_motor_finds_its_slip_on_the_island() {
    let inverter = inverter(InverterSystem::Wye);
    let by = IslandControls {
        shaft_loads: Some(ShaftLoadControls {
            motors: vec![ShaftLoad {
                element: "m1".into(),
                converted_w: 3822.0,
            }],
            power_tol_w: 1e-6,
            max_solves: 50,
            solve: None,
        }),
        ..lasting(None)
    };
    let r = island(&motors(vec![motor("m1", 1.0)]), &inverter, &by).expect("it runs");
    let carried = &r
        .shaft_loads
        .as_ref()
        .expect("the slips are reported")
        .motors[0];
    close("motor/converted", carried.converted_w, 3822.0, 1e-6);
    verdict(
        "motor/running",
        carried.slip < 0.05 && r.demand_a < 20.0,
        &format!("slip {}, {} A", carried.slip, r.demand_a),
    );
    verdict(
        "motor/power",
        r.power_w > 3822.0 && r.power_w < 4400.0,
        &format!("{} W", r.power_w),
    );
}

/// Set to `p` W at unity power factor, with a limit of 30 A.
fn following(p: f64) -> GridFollowingInverter {
    GridFollowingInverter {
        id: "pv".into(),
        pos: "a".into(),
        neg: "n".into(),
        setpoint_va: c(p, 0.0),
        current_limit_a: 30.0,
        dc: None,
    }
}

#[test]
fn a_following_inverter_reports_what_limits_it() {
    let grid = |pv: &GridFollowingInverter| {
        let spec = NetworkSpec {
            frequency_hz: 60.0,
            convention: PhasorConvention::ACNET,
            reference: "n".into(),
            nodes: ["n", "a"].map(String::from).to_vec(),
            elements: vec![
                Element {
                    id: "grid".into(),
                    kind: ElementKind::TheveninSource {
                        pos: "a".into(),
                        neg: "n".into(),
                        emf: c(120.0, 0.0),
                        z: c(0.1, 0.0),
                    },
                },
                pv.element().expect("the inverter is well formed"),
            ],
        };
        let report = with_cx(|cx| solve_nonlinear(&spec, &nonlinear(), cx)).expect("it solves");
        pv.state(&report.network).expect("the network holds it")
    };
    // 4.8 kW would take about 39 A. The limit lifts the terminal by 3 V.
    let s = grid(&following(4_800.0));
    close("limit/current", s.current_a.abs(), 30.0, 1e-9);
    near("limit/voltage", s.voltage_v, c(123.0, 0.0));
    close("limit/power", s.power_va.re, 3_690.0, 1e-6);
    assert!(s.current_limited && !s.dc_power_limited);
    // 2.4 kW: v (v - 120) / 0.1 = 2400.
    let v = 60.0 + 3_840f64.sqrt();
    let s = grid(&following(2_400.0));
    close("free/voltage", s.voltage_v.re, v, 1e-8);
    close("free/power", s.power_va.re, 2_400.0, 1e-5);
    assert!(!s.current_limited && !s.dc_power_limited);
    // The array has 2.4 kW for the terminals; the setpoint asks for more.
    let mut cloudy = following(3_000.0);
    cloudy.dc = Some(DcSupply {
        available_w: 2_500.0,
        efficiency: 0.96,
    });
    let s = grid(&cloudy);
    close("array/voltage", s.voltage_v.re, v, 1e-8);
    close("array/power", s.power_va.re, 2_400.0, 1e-5);
    assert!(!s.current_limited && s.dc_power_limited);
    // An array with power to spare changes nothing.
    cloudy.dc = Some(DcSupply {
        available_w: 5_000.0,
        efficiency: 0.96,
    });
    let s = grid(&cloudy);
    close("array/spare", s.power_va.re, 3_000.0, 1e-5);
    assert!(!s.dc_power_limited);
}

#[test]
fn a_following_inverter_relieves_or_charges_the_forming_one() {
    let battery = inverter(InverterSystem::SinglePhase);
    let by = IslandControls {
        solve: Some(nonlinear()),
        ..lasting(None)
    };
    for (sun, left_w) in [(1_200.0, 1_200.0), (3_000.0, -600.0)] {
        let pv = following(sun);
        let load = z("load", "a", "n", c(6.0, 0.0));
        let spec = net(
            &battery,
            &[],
            vec![load, pv.element().expect("well formed")],
        );
        let r = island(&spec, &battery, &by).expect("10 A is below the limit");
        close("shared/power", r.power_w, left_w, 1e-4);
        close("shared/current", r.demand_a, left_w.abs() / 120.0, 1e-6);
        let s = pv.state(r.steady_state.network()).expect("it holds it");
        close("shared/sun", s.power_va.re, sun, 1e-4);
        assert!(!s.current_limited && !s.dc_power_limited);
    }
}

#[test]
fn what_an_inverter_cannot_be_is_refused() {
    let good = inverter(InverterSystem::Wye);
    let changed = |f: fn(&mut GridFormingInverter)| {
        let mut other = good.clone();
        f(&mut other);
        other.elements().map(|_| ())
    };
    let figure = |current_a, duration_s| SurgeFigure {
        current_a,
        duration_s,
    };
    let spec = motors(vec![motor("m1", 1.0)]);
    let beside = |kind: ElementKind| {
        let mut two = spec.clone();
        two.elements.push(Element {
            id: "other".into(),
            kind,
        });
        island(&two, &good, &lasting(Some(1.0))).map(|_| ())
    };
    let mut without = spec.clone();
    without.elements.remove(0);
    let cases = [
        ("two-lines", changed(|i| i.lines.truncate(2))),
        ("no-voltage", changed(|i| i.line_to_neutral_v = 0.0)),
        ("no-current", changed(|i| i.continuous_a = f64::NAN)),
        ("low-surge", {
            let mut other = good.clone();
            other.surge = vec![figure(60.0, 10.0)];
            other.elements().map(|_| ())
        }),
        ("endless-surge", {
            let mut other = good.clone();
            other.surge = vec![figure(90.0, f64::INFINITY)];
            other.elements().map(|_| ())
        }),
        (
            "efficiency",
            changed(|i| {
                i.dc = Some(DcSupply {
                    available_w: 1e4,
                    efficiency: 1.01,
                });
            }),
        ),
        (
            "dark-array",
            changed(|i| {
                i.dc = Some(DcSupply {
                    available_w: 0.0,
                    efficiency: 0.96,
                });
            }),
        ),
        (
            "second-source",
            beside(ElementKind::TheveninSource {
                pos: "a-motor".into(),
                neg: "n".into(),
                emf: c(120.0, 0.0),
                z: c(0.1, 0.0),
            }),
        ),
        (
            "current-source",
            beside(ElementKind::CurrentSource {
                from: "n".into(),
                to: "a-motor".into(),
                current: c(1.0, 0.0),
            }),
        ),
        (
            "not-its-network",
            island(&without, &good, &lasting(Some(1.0))).map(|_| ()),
        ),
        (
            "no-time",
            island(&spec, &good, &lasting(Some(0.0))).map(|_| ()),
        ),
    ];
    for (case, result) in cases {
        verdict(
            &format!("refused/{case}"),
            matches!(result, Err(AcNetError::BadInverter { .. })),
            &format!("{result:?}"),
        );
    }
    let mut dark = following(1_000.0);
    dark.dc = Some(DcSupply {
        available_w: -1.0,
        efficiency: 0.96,
    });
    verdict(
        "refused/following",
        matches!(dark.element(), Err(AcNetError::BadInverter { .. })),
        "a DC side with less than no power",
    );
}
