//! Electrothermal states against balances solved here by hand.
//!
//! The reference side has its own film, radiation and conduction laws and its
//! own circuit equations, and finds each state by bisection.

use core::f64::consts::PI;

use fs_acnet::{Element, ElementKind, NetworkSpec, NonlinearControls, PhasorConvention, solve};
use fs_acnet_thermal::stability::{
    ConductorBalance, Equilibrium, Outcome, Question, StabilityControls, TransientEnd, classify,
    march,
};
use fs_acnet_thermal::{
    Cables, ConductorRun, ElectrothermalControls, ElectrothermalError, ElectrothermalReport,
    Installation, ModelBasis, PartConductor, Temperatures, solve_electrothermal,
};
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_conduction::ConductivityTable;
use fs_convection::cable::{
    AirGapLaw, AirPoint, AirTable, CableControls, CableError, CableLayer, CableProblem,
    CableSurroundings, CableUncertainty, ConductorHeat, Exposure, Raceway, RoundCable,
    solve_cables,
};
use fs_convection::cable_section::{
    SectionControls, SectionError, SectionFace, SectionPart, SectionProblem, SectionShape,
    SectionUncertainty,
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
        cables: Cables::Air {
            problem: CableProblem {
                cables: vec![cable("cable")],
                raceway: None,
                emissivity: EMISSIVITY,
                surroundings: surroundings(),
            },
            uncertainty: exact(),
        },
        runs: vec![ConductorRun {
            element: element.to_string(),
            conductor: 0,
            length_m,
        }],
    }
}

/// The parts of an installation in air.
fn air(installation: &mut Installation) -> (&mut CableProblem, &mut CableUncertainty) {
    match &mut installation.cables {
        Cables::Air {
            problem,
            uncertainty,
        } => (problem, uncertainty),
        Cables::Insulation { .. } => panic!("not in air"),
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
        cables: Cables::Air {
            problem: CableProblem {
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
            uncertainty: exact(),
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

/// What a surface loses in still air, W/m.
fn hand_surface_loss(t: f64, diameter: f64, emissivity: f64) -> f64 {
    let rise = t - AIR_K;
    let radiated = PI
        * diameter
        * emissivity
        * SIGMA
        * (fs_math::det::powi(t, 4) - fs_math::det::powi(AIR_K, 4));
    if rise == 0.0 {
        return radiated;
    }
    let film = 0.5 * (t + AIR_K);
    let [k, nu, alpha] = table_air(film);
    let ra = GRAVITY * rise.abs() * diameter.powi(3) / (film * nu * alpha);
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

/// Thermal resistance from a surface to its conductor, K m/W.
fn hand_drop() -> f64 {
    let r0 = 0.5 * WIRE_M;
    let (r1, r2) = (r0 + 0.38e-3, r0 + 0.48e-3);
    1.0 / (4.0 * PI * COPPER_K)
        + (r1 / r0).ln() / (2.0 * PI * 0.17)
        + (r2 / r1).ln() / (2.0 * PI * 0.25)
}

/// The conductor's temperature at a heat, W/m, by hand.
fn hand_conductor(heat: f64) -> f64 {
    let surface = bisect(AIR_K, 539.0, |t| {
        hand_surface_loss(t, CABLE_M, EMISSIVITY) - heat
    });
    surface + heat * hand_drop()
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
    // The resistance is the conductor's at the temperature it reports; the 1e-5 K
    // above bounds how far that is from the hand state's.
    assert_near(
        state.resistance_ohm,
        length * copper(state.temperature_k),
        1e-12,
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
    let ModelBasis::Air {
        film,
        film_uncertainty,
        ..
    } = &report.bases[0].model
    else {
        panic!("in air");
    };
    assert_eq!(film_uncertainty.len(), 1);
    assert!(film.is_some());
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
        let mut problem = air(&mut installation.clone()).0.clone();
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
    air(&mut installation).0.cables[0].heat.resistance =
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
    let around = &mut air(&mut hot).0.surroundings;
    around.air_k = 325.0;
    around.exposure = Exposure::Enclosed {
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
    // The hand balance itself has the heated line draw more than 0.04 A over the cold one.
    let rise = current(expected) - current(AIR_K);
    assert!(rise > 0.04, "{rise}");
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
    assert!(refused(&|i, _| air(i).0.cables[0].heat.current_a = 9.0).contains("the network"));
    assert!(refused(&|_, c| c.damping = 0.0).contains("damping"));
    assert!(refused(&|_, c| c.max_iterations = 0).contains("iteration limit"));
    assert!(refused(&|_, c| c.temperature_tolerance_k = 1e-7).contains("ten times"));
    match run(&spec, &[base.clone(), base.clone()], &controls()) {
        Err(ElectrothermalError::Invalid { what, .. }) => assert!(what.contains("differ")),
        other => panic!("{other:?}"),
    }

    // A row left out of an installation's uncertainty.
    let mut silent = base.clone();
    air(&mut silent).1.resistance_rel = None;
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

/// Heat capacity of 3.31 mm2 of copper, J/(m K).
const CAPACITY: f64 = 8960.0 * 385.0 * 3.31e-6;

fn search() -> StabilityControls {
    StabilityControls {
        temperature_tolerance_k: 1e-6,
        newton_max_iterations: 20,
        least_current_step: 1e-3,
        largest_jump_k: 20.0,
        transient_tolerance_k: 2e-2,
        end_time_s: 1e5,
        max_time_steps: 5_000,
    }
}

fn outcome(
    spec: &NetworkSpec,
    installations: &[Installation],
    limit_k: f64,
    near_k: Option<&[f64]>,
) -> Outcome {
    searched(spec, installations, limit_k, near_k, &search())
}

fn searched(
    spec: &NetworkSpec,
    installations: &[Installation],
    limit_k: f64,
    near_k: Option<&[f64]>,
    search: &StabilityControls,
) -> Outcome {
    let runs: usize = installations.iter().map(|i| i.runs.len()).sum();
    let controls = controls();
    let limits_k = vec![limit_k; runs];
    let question = Question {
        limits_k: &limits_k,
        start_k: None,
        near_k,
    };
    with_cx(&CancelGate::new(), |cx| {
        let capacity = vec![CAPACITY; runs];
        let balance = ConductorBalance::new(spec, installations, &controls, capacity, cx)?;
        classify(&balance, &question, search, cx)
    })
    .unwrap()
}

fn within(outcome: Outcome) -> Equilibrium {
    match outcome {
        Outcome::EquilibriumWithinLimit(state) => state,
        other => panic!("{other:?}"),
    }
}

/// A cable in still air whose conductor has the steep resistance.
fn steep_cable(length_m: f64) -> Installation {
    let mut installation = in_air("air", "run", length_m);
    air(&mut installation).0.cables[0].heat.resistance =
        [250.0, 330.0, 350.0, 540.0].map(|t| (t, steep(t))).to_vec();
    installation
}

/// `(dP/dT - dQ/dT) / C` from the hand laws.
fn hand_rate(at: f64, heat_at: impl Fn(f64) -> f64) -> f64 {
    let gained = (heat_at(at + 1e-3) - heat_at(at - 1e-3)) / 2e-3;
    let q = heat_at(at);
    let resistance = (hand_conductor(q + 1e-3) - hand_conductor(q - 1e-3)) / 2e-3;
    (gained - 1.0 / resistance) / CAPACITY
}

#[test]
fn a_cable_whose_iteration_diverges_is_stable_all_the_same() {
    let length = 20.0;
    let spec = network(
        0.45 * length,
        &["middle"],
        vec![
            impedance("run", "bus", "gnd", 0.0, 1e-6),
            impedance("other-a", "bus", "middle", 1.0, 0.0),
            impedance("other-b", "middle", "gnd", 1.0, 0.0),
        ],
    );
    let installations = [steep_cable(length)];
    assert!(matches!(
        run(&spec, &installations, &controls()),
        Err(ElectrothermalError::NumericalNonconvergence { .. })
    ));
    let heat = |t: f64| 0.45 * 0.45 / steep(t);
    let expected = hand_state(heat);
    let state = within(outcome(&spec, &installations, 363.15, None));
    assert_near(state.temperatures_k[0], expected, 1e-5, "temperature");
    let stability = state.stability;
    let rate = hand_rate(expected, heat);
    assert_near(stability.largest_real_part_per_s, rate, 1e-5, "rate");
    assert!(rate < -0.06);
    assert_eq!(stability.negative_definite, Some(true));
}

#[test]
fn a_steep_resistance_has_a_state_that_is_no_operating_point() {
    // A load of 100 ohm holds the current near 24 A. Three states balance.
    let length = 20.0;
    let fed = |volts: f64| {
        network(
            volts,
            &["end"],
            vec![
                impedance("run", "bus", "end", 0.0, 1e-6),
                impedance("load", "end", "gnd", 100.0, 0.0),
            ],
        )
    };
    let installations = [steep_cable(length)];
    let heat = |t: f64| (2400.0 / length.mul_add(steep(t), 100.0)).powi(2) * steep(t);
    let gap = |t: f64| t - hand_conductor(heat(t));
    let (low, middle) = (bisect(310.0, 328.0, gap), bisect(328.0, 340.0, |t| -gap(t)));
    let state = within(outcome(&fed(2400.0), &installations, 363.15, None));
    assert_near(state.temperatures_k[0], low, 1e-5, "lowest");
    match outcome(&fed(2400.0), &installations, 363.15, Some(&[332.0])) {
        Outcome::UnstableEquilibrium {
            equilibrium,
            transient,
        } => {
            assert_near(equilibrium.temperatures_k[0], middle, 1e-5, "middle");
            let rate = equilibrium.stability.largest_real_part_per_s;
            assert_near(rate, hand_rate(middle, heat), 1e-5, "rate");
            assert!(rate > 0.09, "{rate}");
            match transient.end {
                TransientEnd::Settled(state) => {
                    assert_near(state.temperatures_k[0], low, 1e-5, "from the air");
                }
                other => panic!("{other:?}"),
            }
        }
        other => panic!("{other:?}"),
    }
    // Near 35 A the lowest branch has ended. The conductor passes 90 C on its
    // way to the only state left, which the same hand balance places.
    match outcome(&fed(3500.0), &installations, 363.15, None) {
        Outcome::RunawayDemonstrated {
            conductor: 0,
            rising_since_s,
            least_rate_k_per_s,
            trajectory,
        } => {
            assert_near(rising_since_s, 0.0, 0.0, "rising since");
            assert!(least_rate_k_per_s > 0.1, "{least_rate_k_per_s}");
            assert!(trajectory.last().unwrap().temperatures_k[0] > 363.15);
        }
        other => panic!("{other:?}"),
    }
    let hot_heat = |t: f64| (3500.0 / length.mul_add(steep(t), 100.0)).powi(2) * steep(t);
    let hot = within(outcome(&fed(3500.0), &installations, 535.0, None));
    assert_near(
        hot.temperatures_k[0],
        hand_state(hot_heat),
        1e-5,
        "the hot state",
    );
}

/// What each of three conductors gives off in the raceway at these
/// temperatures, W/m, by hand.
fn hand_raceway_heats(t: &[f64]) -> [f64; 3] {
    let (inner, outer) = (20.9e-3, 25.1e-3f64);
    let gap = |a: f64, t: f64, d: f64| a / 0.5f64.mul_add(t - 293.15, 60.0).mul_add(d, 1.0);
    let wall = (outer / inner).ln() / (2.0 * PI * 50.0);
    let at = |surface: f64| {
        let total = hand_surface_loss(surface, outer, 0.8);
        let inside = total.mul_add(wall, surface);
        let mut air = inside;
        for _ in 0..20 {
            air = total.mul_add(gap(0.3, air, 10.45e-3), inside);
        }
        let own = gap(0.6, air, CABLE_M) + hand_drop();
        (total, [0, 1, 2].map(|i| (t[i] - air) / own))
    };
    let surface = bisect(AIR_K, 440.0, |s| {
        let (total, heats) = at(s);
        total - heats.iter().sum::<f64>()
    });
    at(surface).1
}

#[test]
fn three_cables_settle_where_an_independent_integration_does() {
    let length = 25.0;
    for loads in [[4.0, 5.0, 8.0], [5.0; 3]] {
        let spec = three_circuits(loads);
        let installations = [in_raceway(length)];
        let settled = run(&spec, &installations, &controls()).unwrap();
        let state = within(outcome(&spec, &installations, 348.15, None));
        for (t, conductor) in state
            .temperatures_k
            .iter()
            .zip(&settled.estimate.conductors)
        {
            assert_near(*t, conductor.temperature_k, 1e-4, "fixed point");
        }
        // The interior air's law couples unequal cables without symmetry.
        let equal = loads[0].to_bits() == loads[2].to_bits();
        let stability = state.stability;
        assert_eq!(stability.negative_definite, equal.then_some(true));
        assert!(stability.stable && stability.largest_real_part_per_s < -0.018);

        let controls = controls();
        let transient = with_cx(&CancelGate::new(), |cx| {
            let capacity = vec![CAPACITY; 3];
            let balance = ConductorBalance::new(&spec, &installations, &controls, capacity, cx)?;
            march(&balance, &[348.15; 3], None, &search(), cx)
        })
        .unwrap();
        assert!(matches!(transient.end, TransientEnd::Settled(_)));
        // Runge-Kutta on the hand laws, over the same times.
        let rate = |t: [f64; 3]| -> [f64; 3] {
            let heats = hand_raceway_heats(&t);
            [0, 1, 2].map(|i| {
                let current = 120.0 / length.mul_add(copper(t[i]), loads[i]).hypot(0.004);
                (current * current).mul_add(copper(t[i]), -heats[i]) / CAPACITY
            })
        };
        let ahead = |t: [f64; 3], r: [f64; 3], h: f64| [0, 1, 2].map(|i| h.mul_add(r[i], t[i]));
        let (mut t, mut time) = ([AIR_K; 3], 0.0);
        for point in &transient.trajectory[1..] {
            let steps = ((point.time_s - time) / 4.0).ceil();
            let span = (point.time_s - time) / steps;
            for _ in 0..steps as usize {
                let first = rate(t);
                let second = rate(ahead(t, first, 0.5 * span));
                let third = rate(ahead(t, second, 0.5 * span));
                let last = rate(ahead(t, third, span));
                t = [0, 1, 2].map(|i| {
                    let sum = 2.0f64.mul_add(second[i] + third[i], first[i] + last[i]);
                    span.mul_add(sum / 6.0, t[i])
                });
            }
            time = point.time_s;
            for (own, hand) in point.temperatures_k.iter().zip(t) {
                assert_near(*own, hand, 0.03, "trajectory");
            }
        }
        for (own, hand) in state.temperatures_k.iter().zip(t) {
            assert_near(*own, hand, 0.03, "settled");
        }
    }
}

#[test]
fn each_run_needs_its_own_heat_capacity() {
    let spec = three_circuits([4.0, 5.0, 8.0]);
    let installations = [in_raceway(25.0)];
    let settings = controls();
    with_cx(&CancelGate::new(), |cx| {
        let capacity = vec![CAPACITY; 2];
        let refused = ConductorBalance::new(&spec, &installations, &settings, capacity, cx);
        assert!(matches!(
            refused.err(),
            Some(ElectrothermalError::Invalid { .. })
        ));
    });
}

const LAYER_K: f64 = 0.04;
/// How far the wire lies from the one open face, m.
const COVER_M: f64 = 0.1;
/// arccosh(d / r) / (2 pi k): Kennelly's cylinder near an isothermal plane, K m/W.
fn kennelly() -> f64 {
    (COVER_M / (0.5 * WIRE_M)).acosh() / (2.0 * PI * LAYER_K)
}

/// The bare wire of `run-0` in a thick layer. The film of its one open face is
/// so good that the face has the surroundings' temperature.
fn in_insulation(length_m: f64) -> Installation {
    let table = |k| ConductivityTable::declared(k).unwrap();
    let face = |coefficient_w_m2_k| SectionFace {
        ambient_k: AIR_K,
        coefficient_w_m2_k,
    };
    Installation {
        id: "attic".to_string(),
        cables: Cables::Insulation {
            problem: SectionProblem {
                depth_m: 1.6,
                insulation: table(LAYER_K),
                lower: face(1_000.0),
                upper: face(0.0),
                margin_m: 1.6,
                parts: vec![SectionPart {
                    name: "wire".to_string(),
                    shape: SectionShape::Round {
                        centre_m: [0.0, COVER_M],
                        diameter_m: WIRE_M,
                    },
                    conductivity: table(COPPER_K),
                }],
            },
            controls: SectionControls {
                chords: 16,
                refinements: 1,
                max_vertices: 60_000,
            },
            conductors: vec![PartConductor {
                part: "wire".to_string(),
                heat: ConductorHeat {
                    current_a: 0.0,
                    resistance: [250.0, 540.0].map(|t| (t, copper(t))).to_vec(),
                    added_w_per_m: 0.0,
                },
            }],
            uncertainty: SectionUncertainty {
                conductivity_rel: Some(0.1),
                film_rel: Some(0.1),
                resistance_rel: Some(0.05),
            },
        },
        runs: vec![ConductorRun {
            element: "run-0".to_string(),
            conductor: 0,
            length_m,
        }],
    }
}

#[test]
fn a_wire_in_insulation_settles_on_kennellys_balance() {
    let spec = network(
        120.0,
        &["end"],
        vec![
            impedance("run-0", "bus", "end", 0.0, 0.004),
            impedance("load", "end", "gnd", 6.0, 0.0),
        ],
    );
    // The first part of the same wire lies in air.
    let installations = [in_air("room", "run-0", 20.0), in_insulation(15.0)];
    let report = run(&spec, &installations, &controls()).unwrap();
    let mut rises = Vec::new();
    for (state, resistance, heat) in [
        (&report.estimate, kennelly(), 1.0),
        (&report.upper, kennelly() / 0.9, 1.05),
    ] {
        let [room, attic] = &state.conductors[..] else {
            panic!("two parts");
        };
        assert_eq!((attic.cable.as_str(), attic.conductor), ("wire", 0));
        // T - T_air = R I^2 r(T), with r linear in T.
        let slope = 1.7241e-8 * 0.003_93 / 3.31e-6;
        let drive = resistance * heat * attic.current_a * attic.current_a;
        let hand = drive * copper(AIR_K) / (1.0 - drive * slope);
        let own = attic.temperature_k - AIR_K;
        println!(
            "{{\"suite\":\"fs-acnet-thermal/fixed_point\",\"case\":\"in_insulation\",\
             \"rise_k\":{own},\"by_hand_k\":{hand},\"current_a\":{}}}",
            attic.current_a
        );
        assert!(
            own > 20.0 && (own / hand - 1.0).abs() < 1.5e-2,
            "{own} {hand}"
        );
        assert_near(room.current_a, attic.current_a, 0.0, "one current");
        let series = room.resistance_ohm + 15.0 * copper(attic.temperature_k) + 6.0;
        assert_near(
            attic.current_a,
            120.0 / series.hypot(0.004),
            1e-6,
            "current",
        );
        rises.push(own);
    }
    assert!(rises[1] > 1.1 * rises[0], "{rises:?}");
    let [Temperatures::Air(_), Temperatures::Insulation(sections)] =
        &report.estimate.installations[..]
    else {
        panic!("one in air and one in insulation");
    };
    assert_eq!(sections.len(), 1);
    assert!(sections[0].heat_balance_w_per_m.abs() < 1e-6);

    // The energy balance behind the stability question is of the same section.
    let state = within(outcome(&spec, &installations, 500.0, None));
    for (t, conductor) in state.temperatures_k.iter().zip(&report.estimate.conductors) {
        assert_near(*t, conductor.temperature_k, 1e-3, "equilibrium");
    }
    assert!(state.stability.stable);
}

#[test]
fn an_installation_in_insulation_is_refused_by_its_own_rule() {
    let spec = network(
        120.0,
        &["end"],
        vec![
            impedance("run-0", "bus", "end", 0.0, 0.004),
            impedance("load", "end", "gnd", 6.0, 0.0),
        ],
    );
    let refused = |change: &dyn Fn(&mut PartConductor, &mut SectionUncertainty)| {
        let mut installation = in_insulation(15.0);
        let Cables::Insulation {
            conductors,
            uncertainty,
            ..
        } = &mut installation.cables
        else {
            panic!("in insulation");
        };
        change(&mut conductors[0], uncertainty);
        run(&spec, &[installation], &controls()).unwrap_err()
    };
    let section = |e: ElectrothermalError| match e {
        ElectrothermalError::Section {
            installation,
            source,
        } => {
            assert_eq!(installation, "attic");
            *source
        }
        other => panic!("{other:?}"),
    };
    assert_eq!(
        section(refused(&|_, rows| rows.film_rel = None)),
        SectionError::MissingInput {
            name: "uncertainty.film_rel"
        }
    );
    let gone = section(refused(&|c, _| c.part = "wires".to_string()));
    assert!(matches!(gone, SectionError::NoSuchPart { .. }), "{gone}");
    let own = refused(&|c, _| c.heat.current_a = 9.0);
    assert!(own.to_string().contains("the network"), "{own}");
    let falling = refused(&|c, _| c.heat.resistance.reverse());
    assert!(matches!(falling, ElectrothermalError::Cable { .. }));
    // The table ends below the temperature the current needs.
    let short = refused(&|c, _| c.heat.resistance[1] = (AIR_K + 5.0, copper(AIR_K + 5.0)));
    assert!(
        matches!(short, ElectrothermalError::OutsideResistance { ref cable, .. } if cable == "wire")
    );
}

#[test]
fn a_layer_whose_table_ends_first_shows_neither_a_state_nor_runaway() {
    let spec = network(
        120.0,
        &["end"],
        vec![
            impedance("run-0", "bus", "end", 0.0, 0.004),
            impedance("load", "end", "gnd", 2.0, 0.0),
        ],
    );
    let mut installation = in_insulation(15.0);
    let Cables::Insulation {
        problem, controls, ..
    } = &mut installation.cables
    else {
        panic!("in insulation");
    };
    problem.depth_m = 0.2;
    problem.margin_m = 0.3;
    controls.chords = 8;
    let table = vec![(AIR_K - 20.0, LAYER_K), (AIR_K + 15.0, LAYER_K)];
    problem.insulation = ConductivityTable::declared_curve(table).unwrap();
    // Each step solves the section, so the search is a coarse one.
    let search = StabilityControls {
        least_current_step: 0.1,
        transient_tolerance_k: 0.2,
        ..search()
    };
    match searched(&spec, &[installation], 500.0, None, &search) {
        Outcome::CardDomainExhausted { end, trajectory } => {
            assert!(matches!(end, ElectrothermalError::Section { .. }), "{end}");
            let last = trajectory.last().unwrap().temperatures_k[0];
            assert!(last > AIR_K + 14.5 && last < AIR_K + 15.1, "{last}");
        }
        other => panic!("{other:?}"),
    }
}
