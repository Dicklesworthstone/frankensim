//! Electrothermal states against balances solved here by hand.
//!
//! The reference side has its own film, radiation and conduction laws and its
//! own circuit equations, and finds each state by bisection.

use core::f64::consts::PI;

use fs_acnet::{Element, ElementKind, NetworkSpec, NonlinearControls, PhasorConvention, solve};
use fs_acnet_thermal::{
    ConductorRun, ElectrothermalControls, ElectrothermalError, ElectrothermalReport, Installation,
    solve_electrothermal,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_conduction::ConductivityTable;
use fs_convection::cable::{
    AirGapLaw, AirPoint, AirTable, CableControls, CableError, CableLayer, CableProblem,
    CableSurroundings, CableUncertainty, ConductorHeat, Exposure, Raceway, RoundCable,
    solve_cables,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::c64::C64;

const SIGMA: f64 = 5.670_374_419e-8;
const GRAVITY: f64 = 9.80665;
const COPPER_K: f64 = 391.0;
const WIRE_M: f64 = 2.053e-3;
const CABLE_M: f64 = WIRE_M + 0.96e-3;
const AIR_K: f64 = 303.15;
const EMISSIVITY: f64 = 0.9;

fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let key = StreamKey {
            seed: 0x0000_E1EC_7207_4E12,
            kernel_id: 62,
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

fn run(
    spec: &NetworkSpec,
    installations: &[Installation],
    controls: &ElectrothermalControls,
) -> Result<ElectrothermalReport, ElectrothermalError> {
    with_cx(&CancelGate::new(), |cx| {
        solve_electrothermal(spec, installations, controls, cx)
    })
}

/// Dry air at 101325 Pa from the equations of the US Standard Atmosphere 1976.
fn standard_air(t: f64) -> [f64; 3] {
    let k = 2.646_38e-3 * t.powf(1.5) / (t + 245.4 * 10f64.powf(-12.0 / t));
    let mu = 1.458e-6 * t.powf(1.5) / (t + 110.4);
    let rho = 101_325.0 * 0.028_964_4 / (8.314_32 * t);
    let cp = 3.5 * 8.314_32 / 0.028_964_4;
    [k, mu / rho, k / (rho * cp)]
}

fn surroundings() -> CableSurroundings {
    let points = (0..=20).map(|i| {
        let t = 250.0 + 10.0 * f64::from(i);
        let [k, nu, alpha] = standard_air(t);
        AirPoint {
            temperature_k: t,
            conductivity_w_m_k: k,
            kinematic_viscosity_m2_s: nu,
            thermal_diffusivity_m2_s: alpha,
        }
    });
    CableSurroundings {
        properties: AirTable::new(points.collect()).unwrap(),
        air_k: AIR_K,
        gravity_m_s2: GRAVITY,
        exposure: Exposure::Enclosed {
            surroundings_k: AIR_K,
        },
    }
}

/// IACS copper of 3.31 mm2, ohm/m.
fn copper(t: f64) -> f64 {
    1.7241e-8 * (1.0 + 0.003_93 * (t - 293.15)) / 3.31e-6
}

fn layer(name: &str, thickness_m: f64, k: f64) -> CableLayer {
    CableLayer {
        name: name.to_string(),
        thickness_m,
        conductivity: ConductivityTable::declared(k).unwrap(),
    }
}

fn cable(id: &str) -> RoundCable {
    RoundCable {
        id: id.to_string(),
        conductor_diameter_m: WIRE_M,
        conductor_conductivity: ConductivityTable::declared(COPPER_K).unwrap(),
        layers: vec![
            layer("insulation", 0.38e-3, 0.17),
            layer("jacket", 0.10e-3, 0.25),
        ],
        heat: ConductorHeat {
            current_a: 0.0,
            resistance: [250.0, 540.0].map(|t| (t, copper(t))).to_vec(),
            added_w_per_m: 0.0,
        },
    }
}

fn exact() -> CableUncertainty {
    CableUncertainty {
        air_properties_rel: Some(0.0),
        emissivity_abs: Some(0.0),
        conductivity_rel: Some(0.0),
        resistance_rel: Some(0.0),
        dimension_rel: Some(0.0),
        interior_rel: Some(0.0),
        absorptivity_abs: None,
        irradiance_rel: None,
        wind_rel: None,
    }
}

fn in_air(id: &str, element: &str, length_m: f64) -> Installation {
    Installation {
        id: id.to_string(),
        cables: CableProblem {
            cables: vec![cable("cable")],
            raceway: None,
            emissivity: EMISSIVITY,
            surroundings: surroundings(),
        },
        uncertainty: exact(),
        runs: vec![ConductorRun {
            element: element.to_string(),
            conductor: 0,
            length_m,
        }],
    }
}

/// Three cables in one raceway, one conductor of each `run-<i>`.
fn in_raceway(length_m: f64) -> Installation {
    let gap = |a_k_m_per_w| AirGapLaw {
        a_k_m_per_w,
        b_per_m: 60.0,
        c_per_m_k: 0.5,
        reference_k: 293.15,
    };
    Installation {
        cables: CableProblem {
            cables: (0..3).map(|i| cable(&format!("cable-{i}"))).collect(),
            raceway: Some(Raceway {
                inner_diameter_m: 20.9e-3,
                wall: vec![layer("wall", 2.1e-3, 50.0)],
                cable_to_air: gap(0.6),
                air_to_wall: gap(0.3),
                shared_diameter_m: 10.45e-3,
            }),
            emissivity: 0.8,
            surroundings: surroundings(),
        },
        runs: (0..3)
            .map(|i| ConductorRun {
                element: format!("run-{i}"),
                conductor: 0,
                length_m,
            })
            .collect(),
        ..in_air("raceway", "run-0", length_m)
    }
}

fn controls() -> ElectrothermalControls {
    ElectrothermalControls {
        temperature_tolerance_k: 2e-6,
        max_iterations: 200,
        damping: 1.0,
        cable: CableControls {
            temperature_tolerance_k: 1e-7,
            max_solves: 400,
            temperature_range_k: [250.0, 540.0],
        },
        loads: None,
    }
}

fn impedance(id: &str, a: &str, b: &str, re: f64, im: f64) -> Element {
    Element {
        id: id.to_string(),
        kind: ElementKind::Impedance {
            a: a.to_string(),
            b: b.to_string(),
            z: C64::new(re, im),
        },
    }
}

/// An ideal source at `volts` on `bus`, and the given elements.
fn network(volts: f64, nodes: &[&str], elements: Vec<Element>) -> NetworkSpec {
    let mut all = vec![Element {
        id: "source".to_string(),
        kind: ElementKind::IdealSource {
            pos: "bus".to_string(),
            neg: "gnd".to_string(),
            emf: C64::new(volts, 0.0),
        },
    }];
    all.extend(elements);
    NetworkSpec {
        frequency_hz: 60.0,
        convention: PhasorConvention::ACNET,
        reference: "gnd".to_string(),
        nodes: ["gnd", "bus"]
            .iter()
            .chain(nodes)
            .map(ToString::to_string)
            .collect(),
        elements: all,
    }
}

/// The air table read by hand.
fn table_air(t: f64) -> [f64; 3] {
    let index = (((t - 250.0) / 10.0).floor() as usize).min(19);
    let low = 250.0 + 10.0 * index as f64;
    let (a, b) = (standard_air(low), standard_air(low + 10.0));
    let w = (t - low) / 10.0;
    [0, 1, 2].map(|i| a[i] + w * (b[i] - a[i]))
}

/// What the cable's surface loses in still air, W/m.
fn hand_loss(t: f64) -> f64 {
    let rise = t - AIR_K;
    let radiated = PI * CABLE_M * EMISSIVITY * SIGMA * (t.powi(4) - AIR_K.powi(4));
    if rise == 0.0 {
        return radiated;
    }
    let film = 0.5 * (t + AIR_K);
    let [k, nu, alpha] = table_air(film);
    let ra = GRAVITY * rise.abs() * CABLE_M.powi(3) / (film * nu * alpha);
    let shape = (1.0 + (0.559 * alpha / nu).powf(9.0 / 16.0)).powf(8.0 / 27.0);
    radiated + PI * k * (0.60 + 0.387 * ra.powf(1.0 / 6.0) / shape).powi(2) * rise
}

fn bisect(mut low: f64, mut high: f64, f: impl Fn(f64) -> f64) -> f64 {
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if f(middle) < 0.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    high
}

/// The conductor's temperature at a heat, W/m, by hand.
fn hand_conductor(heat: f64) -> f64 {
    let r0 = 0.5 * WIRE_M;
    let (r1, r2) = (r0 + 0.38e-3, r0 + 0.48e-3);
    let drop = 1.0 / (4.0 * PI * COPPER_K)
        + (r1 / r0).ln() / (2.0 * PI * 0.17)
        + (r2 / r1).ln() / (2.0 * PI * 0.25);
    bisect(AIR_K, 539.0, |t| hand_loss(t) - heat) + heat * drop
}

/// The temperature at which a conductor's heat keeps it there.
fn hand_state(heat_at: impl Fn(f64) -> f64) -> f64 {
    bisect(AIR_K, 535.0, |t| t - hand_conductor(heat_at(t)))
}

fn assert_near(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: {actual} against {expected}"
    );
}

#[test]
fn a_single_conductor_settles_where_the_hand_balance_does() {
    let (length, reactance, load) = (30.0, 0.004, 4.4);
    let spec = network(
        120.0,
        &["end"],
        vec![
            impedance("run", "bus", "end", 0.0, reactance),
            impedance("load", "end", "gnd", load, 0.0),
        ],
    );
    let report = run(&spec, &[in_air("air", "run", length)], &controls()).unwrap();
    let current = |t: f64| 120.0 / (load + length * copper(t)).hypot(reactance);
    let expected = hand_state(|t| current(t).powi(2) * copper(t));
    let state = &report.estimate.conductors[0];
    assert_near(state.temperature_k, expected, 1e-5, "temperature");
    assert_near(state.current_a, current(expected), 1e-6, "current");
    assert_near(
        state.resistance_ohm,
        length * copper(expected),
        1e-9,
        "resistance",
    );
    // The network that comes back holds that resistance, and solving it again
    // gives the same currents.
    let again = with_cx(&CancelGate::new(), |cx| solve(&report.estimate.spec, cx)).unwrap();
    assert_eq!(again, report.estimate.network);
    // At the surrounding air's temperature the current would be larger.
    assert!(current(AIR_K) - state.current_a > 0.05);
    // The gain is the slope of the hand-made map.
    let map = |t: f64| hand_conductor(current(t).powi(2) * copper(t));
    let slope = (map(expected + 0.01) - map(expected - 0.01)) / 0.02;
    let gain = report.gain.unwrap();
    assert_near(gain.spectral_radius, slope.abs(), 1e-4, "gain");
    assert!(gain.settled && slope > 0.0 && slope < 1.0);
    // The upper state has the smaller film and its own, lower, current.
    let upper = &report.upper.conductors[0];
    assert!(upper.temperature_k > state.temperature_k + 1.0);
    assert!(upper.current_a < state.current_a);
    assert_near(
        upper.current_a,
        current(upper.temperature_k),
        1e-6,
        "upper current",
    );
    assert_eq!(report.bases[0].film_uncertainty.len(), 1);
    assert!(report.bases[0].film.is_some());
}

/// Three circuits of one source, one run each in the shared raceway.
fn three_circuits(loads: [f64; 3]) -> NetworkSpec {
    let elements = (0..3)
        .flat_map(|i| {
            let end = format!("end-{i}");
            [
                impedance(&format!("run-{i}"), "bus", &end, 0.0, 0.004),
                impedance(&format!("load-{i}"), &end, "gnd", loads[i], 0.0),
            ]
        })
        .collect();
    network(120.0, &["end-0", "end-1", "end-2"], elements)
}

#[test]
fn the_gain_matches_a_finite_difference_jacobian_on_three_cables() {
    let (length, loads) = (25.0, [4.0, 5.0, 8.0]);
    let spec = three_circuits(loads);
    let installation = in_raceway(length);
    let report = run(&spec, core::slice::from_ref(&installation), &controls()).unwrap();
    let at: Vec<f64> = report
        .estimate
        .conductors
        .iter()
        .map(|c| c.temperature_k)
        .collect();
    // The map from the two public solvers, without this crate: the network at
    // the temperatures, then the cables at its currents' heat.
    let map = |t: &[f64]| -> Vec<f64> {
        let mut spec = spec.clone();
        for (i, &t) in t.iter().enumerate() {
            for element in &mut spec.elements {
                if element.id == format!("run-{i}") {
                    let ElementKind::Impedance { z, .. } = &mut element.kind else {
                        panic!("run-{i}");
                    };
                    z.re = length * copper(t);
                }
            }
        }
        let mut problem = installation.cables.clone();
        with_cx(&CancelGate::new(), |cx| {
            let network = solve(&spec, cx).unwrap();
            for (i, cable) in problem.cables.iter_mut().enumerate() {
                let voltage = network
                    .node_voltages
                    .iter()
                    .find(|v| v.node == format!("end-{i}"))
                    .unwrap()
                    .voltage
                    .abs();
                let current = voltage / loads[i];
                cable.heat.added_w_per_m = current * current * copper(t[i]);
            }
            solve_cables(cx, &problem, &exact(), &controls().cable)
                .unwrap()
                .estimate
                .cables
                .iter()
                .map(|c| c.conductor_k)
                .collect()
        })
    };
    for (next, t) in map(&at).iter().zip(&at) {
        assert_near(*next, *t, 1e-5, "fixed point");
    }
    let step = 0.05;
    let columns: Vec<Vec<f64>> = (0..3)
        .map(|j| {
            let moved = |sign: f64| {
                let mut t = at.clone();
                t[j] += sign * step;
                map(&t)
            };
            moved(1.0)
                .iter()
                .zip(moved(-1.0))
                .map(|(a, b)| (a - b) / (2.0 * step))
                .collect()
        })
        .collect();
    // Heating one cable warms the others, so the off-diagonal terms count.
    assert!(
        columns[0][1] > 0.015 && columns[0][2] > 0.015,
        "{columns:?}"
    );
    let mut direction = [1.0; 3];
    let mut radius = 0.0;
    for _ in 0..500 {
        let product = [0, 1, 2].map(|i| (0..3).map(|j| columns[j][i] * direction[j]).sum::<f64>());
        radius = product.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        direction = product.map(|v| v / radius);
    }
    let gain = report.gain.unwrap();
    assert!(gain.settled);
    assert_near(gain.spectral_radius, radius, 1e-4, "spectral radius");
    // The largest single entry is a different, smaller number.
    let diagonal = (0..3).map(|i| columns[i][i]).fold(0.0, f64::max);
    assert!(radius > diagonal + 0.01, "{radius} {diagonal}");
}

/// A conductor whose resistance rises tenfold between 330 and 350 K.
fn steep(t: f64) -> f64 {
    5e-3 + 4.5e-2 * ((t - 330.0) / 20.0).clamp(0.0, 1.0)
}

#[test]
fn an_iteration_that_diverges_is_no_statement_about_the_state() {
    // 0.45 V along each metre. The balance is an ordinary one near 340 K: a
    // warmer conductor draws less. The undamped map has a slope of about
    // -2.5 there and swings between two temperatures for ever.
    let length = 20.0;
    let spec = network(
        0.45 * length,
        &["middle"],
        vec![
            impedance("run", "bus", "gnd", 0.0, 1e-6),
            // Beside it, so that the network has a node to solve for.
            impedance("other-a", "bus", "middle", 1.0, 0.0),
            impedance("other-b", "middle", "gnd", 1.0, 0.0),
        ],
    );
    let mut installation = in_air("air", "run", length);
    installation.cables.cables[0].heat.resistance =
        [250.0, 330.0, 350.0, 540.0].map(|t| (t, steep(t))).to_vec();
    let installations = [installation];
    match run(&spec, &installations, &controls()) {
        Err(ElectrothermalError::NumericalNonconvergence {
            iterations: 200,
            last_change_k,
        }) => assert!(last_change_k > 100.0, "{last_change_k}"),
        other => panic!("{other:?}"),
    }
    let mut damped = controls();
    damped.damping = 0.2;
    let report = run(&spec, &installations, &damped).unwrap();
    let expected = hand_state(|t| 0.45 * 0.45 / steep(t));
    let state = &report.estimate.conductors[0];
    assert_near(state.temperature_k, expected, 1e-5, "temperature");
    assert!(expected > 339.0 && expected < 342.0, "{expected}");
    // The gain names the reason, and still belongs to the iteration.
    let gain = report.gain.unwrap();
    assert!(gain.spectral_radius > 2.0 && gain.spectral_radius < 3.0);
    // Another damping, the same state.
    damped.damping = 0.35;
    let again = run(&spec, &installations, &damped).unwrap();
    assert_near(
        again.estimate.conductors[0].temperature_k,
        state.temperature_k,
        1e-5,
        "damping",
    );
}

#[test]
fn a_conductor_through_two_places_adds_its_two_resistances() {
    let spec = network(
        120.0,
        &["end"],
        vec![
            impedance("run-0", "bus", "end", 0.0, 0.004),
            impedance("load", "end", "gnd", 4.4, 0.0),
        ],
    );
    let mut hot = in_air("hot", "run-0", 10.0);
    hot.cables.surroundings.air_k = 325.0;
    hot.cables.surroundings.exposure = Exposure::Enclosed {
        surroundings_k: 325.0,
    };
    let report = run(&spec, &[in_air("cool", "run-0", 20.0), hot], &controls()).unwrap();
    let [cool, hot] = &report.estimate.conductors[..] else {
        panic!("two parts");
    };
    assert!(hot.temperature_k > cool.temperature_k + 15.0);
    assert_near(cool.current_a, hot.current_a, 0.0, "one current");
    let total = 20.0 * copper(cool.temperature_k) + 10.0 * copper(hot.temperature_k);
    assert_near(
        cool.current_a,
        120.0 / (4.4 + total).hypot(0.004),
        1e-6,
        "current",
    );
}

#[test]
fn a_series_branch_binds_each_of_its_conductors() {
    // Line and return of one circuit as one branch with a mutual reactance.
    let spec = network(
        120.0,
        &["end", "back"],
        vec![
            Element {
                id: "pair".to_string(),
                kind: ElementKind::Series {
                    from: vec!["bus".to_string(), "gnd".to_string()],
                    to: vec!["end".to_string(), "back".to_string()],
                    z: [0.006, 0.002, 0.002, 0.006]
                        .map(|x| C64::new(0.0, x))
                        .to_vec(),
                    shunt_half: None,
                },
            },
            impedance("load", "end", "back", 4.4, 0.0),
        ],
    );
    let side = |id: &str, conductor: usize| {
        let mut installation = in_air(id, "pair", 15.0);
        installation.runs[0].conductor = conductor;
        installation
    };
    let report = run(&spec, &[side("line", 0), side("return", 1)], &controls()).unwrap();
    // Out and back: twice the resistance, and 2 (x - m) of reactance.
    let current = |t: f64| 120.0 / (4.4 + 30.0 * copper(t)).hypot(2.0 * (0.006 - 0.002));
    let expected = hand_state(|t| current(t).powi(2) * copper(t));
    for conductor in &report.estimate.conductors {
        assert_near(conductor.temperature_k, expected, 1e-5, "temperature");
        assert_near(conductor.current_a, current(expected), 1e-6, "current");
    }
}

#[test]
fn a_constant_power_load_draws_more_as_its_conductor_warms() {
    let (length, power) = (30.0, 2600.0);
    let spec = network(
        120.0,
        &["end"],
        vec![
            impedance("run", "bus", "end", 0.0, 1e-9),
            Element {
                id: "load".to_string(),
                kind: ElementKind::ZipLoad {
                    a: "end".to_string(),
                    b: "gnd".to_string(),
                    v_ref_v: 120.0,
                    s_ref_va: C64::new(power, 0.0),
                    zip_p: [0.0, 0.0, 1.0],
                    zip_q: [0.0, 0.0, 1.0],
                    v_min_v: 60.0,
                },
            },
        ],
    );
    let mut nonlinear = controls();
    nonlinear.loads = Some(NonlinearControls {
        voltage_tol_v: 1e-10,
        power_tol_va: 1e-6,
        fixed_point_max_iterations: 200,
        anderson_depth: 3,
        newton_max_iterations: 30,
    });
    let report = run(&spec, &[in_air("air", "run", length)], &nonlinear).unwrap();
    // P = I (V - I R), the smaller current.
    let current = |t: f64| {
        let r = length * copper(t);
        (120.0 - (120.0f64 * 120.0 - 4.0 * power * r).sqrt()) / (2.0 * r)
    };
    let expected = hand_state(|t| current(t).powi(2) * copper(t));
    let state = &report.estimate.conductors[0];
    assert_near(state.temperature_k, expected, 1e-5, "temperature");
    assert_near(state.current_a, current(expected), 1e-6, "current");
    assert!(state.current_a > current(AIR_K) + 0.05);
    assert!(report.upper.conductors[0].current_a > state.current_a);
}

#[test]
fn requests_that_state_a_quantity_twice_or_not_at_all_are_refused() {
    let spec = network(
        120.0,
        &["end"],
        vec![
            impedance("run", "bus", "end", 0.0, 0.004),
            impedance("load", "end", "gnd", 4.4, 0.0),
        ],
    );
    let base = in_air("air", "run", 30.0);
    let refused = |edit: &dyn Fn(&mut Installation, &mut ElectrothermalControls)| {
        let (mut installation, mut limits) = (base.clone(), controls());
        edit(&mut installation, &mut limits);
        match run(&spec, &[installation], &limits) {
            Err(ElectrothermalError::Invalid { what, .. }) => what,
            other => panic!("{other:?}"),
        }
    };
    // The load's own resistance would be counted beside the run's.
    assert!(refused(&|i, _| i.runs[0].element = "load".to_string()).contains("must be zero"));
    assert!(refused(&|i, _| i.runs[0].element = "gone".to_string()).contains("no element"));
    assert!(refused(&|i, _| i.runs[0].element = "source".to_string()).contains("series branch"));
    assert!(refused(&|i, _| i.runs[0].conductor = 1).contains("series branch"));
    assert!(refused(&|i, _| i.runs[0].length_m = 0.0).contains("length"));
    assert!(refused(&|i, _| i.runs.clear()).contains("exactly one"));
    assert!(refused(&|i, _| i.cables.cables[0].heat.current_a = 9.0).contains("the network"));
    assert!(refused(&|_, c| c.damping = 0.0).contains("damping"));
    assert!(refused(&|_, c| c.max_iterations = 0).contains("iteration limit"));
    assert!(refused(&|_, c| c.temperature_tolerance_k = 1e-7).contains("ten times"));
    match run(&spec, &[base.clone(), base.clone()], &controls()) {
        Err(ElectrothermalError::Invalid { what, .. }) => assert!(what.contains("differ")),
        other => panic!("{other:?}"),
    }

    // A row left out of an installation's uncertainty.
    let mut silent = base.clone();
    silent.uncertainty.resistance_rel = None;
    match run(&spec, &[silent], &controls()) {
        Err(ElectrothermalError::Cable {
            source: CableError::MissingInput { name },
            ..
        }) => assert_eq!(name, "uncertainty.resistance_rel"),
        other => panic!("{other:?}"),
    }
    // One iteration cannot settle a loaded conductor.
    let mut once = controls();
    once.max_iterations = 1;
    assert!(matches!(
        run(&spec, core::slice::from_ref(&base), &once),
        Err(ElectrothermalError::NumericalNonconvergence { iterations: 1, .. })
    ));
    let gate = CancelGate::new();
    gate.request();
    let cancelled = with_cx(&gate, |cx| {
        solve_electrothermal(&spec, &[base], &controls(), cx)
    });
    assert_eq!(cancelled.unwrap_err(), ElectrothermalError::Cancelled);
}
