//! Cable temperatures against heat balances worked here by separate code.
//!
//! The reference side writes the Churchill-Chu relation, the radiation law and
//! the raceway's network out by hand and solves them by bisection.

use core::f64::consts::PI;

use fs_alloc::{ArenaConfig, ArenaPool};
use fs_conduction::ConductivityTable;
use fs_convection::cable::{
    AirGapLaw, AirPoint, AirTable, CableControls, CableError, CableLayer, CableProblem,
    CableSurroundings, CableThermalReport, CableUncertainty, ConductorHeat, Exposure, FilmDriver,
    MAX_RACEWAY_CABLES, Raceway, Rooftop, RooftopWind, RoundCable, cable_temperatures,
    solve_cables,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_math::det::powi;

const SIGMA: f64 = 5.670_374_419e-8;
const GRAVITY: f64 = 9.80665;
const COPPER_K: f64 = 391.0;
/// 12 AWG.
const WIRE_M: f64 = 2.053e-3;

fn with_cx<R>(gate: &CancelGate, f: impl FnOnce(&Cx<'_>) -> R) -> R {
    let pool = ArenaPool::new(ArenaConfig::default());
    pool.scope(|arena| {
        let key = StreamKey {
            seed: 0x0000_CAB1_E000_0000,
            kernel_id: 61,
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

fn solve(
    problem: &CableProblem,
    uncertainty: &CableUncertainty,
    controls: &CableControls,
) -> Result<CableThermalReport, CableError> {
    with_cx(&CancelGate::new(), |cx| {
        solve_cables(cx, problem, uncertainty, controls)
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

/// Points every 10 K from 250 to 450 K, the conductivity times `factor`.
fn air_points(factor: f64) -> Vec<AirPoint> {
    (0..=20)
        .map(|i| {
            let t = 250.0 + 10.0 * f64::from(i);
            let [k, nu, alpha] = standard_air(t);
            AirPoint {
                temperature_k: t,
                conductivity_w_m_k: factor * k,
                kinematic_viscosity_m2_s: nu,
                thermal_diffusivity_m2_s: alpha,
            }
        })
        .collect()
}

fn still_air(air_k: f64) -> CableSurroundings {
    CableSurroundings {
        properties: AirTable::new(air_points(1.0)).unwrap(),
        air_k,
        gravity_m_s2: GRAVITY,
        exposure: Exposure::Enclosed {
            surroundings_k: air_k,
        },
    }
}

/// IACS copper of 3.31 mm2: linear in temperature, so two points are exact.
fn copper_resistance(t: f64) -> f64 {
    1.7241e-8 * (1.0 + 0.003_93 * (t - 293.15)) / 3.31e-6
}

fn copper_heat(current_a: f64) -> ConductorHeat {
    ConductorHeat {
        current_a,
        resistance: [250.0, 440.0].map(|t| (t, copper_resistance(t))).to_vec(),
        added_w_per_m: 0.0,
    }
}

fn layer(name: &str, thickness_m: f64, k: f64) -> CableLayer {
    CableLayer {
        name: name.to_string(),
        thickness_m,
        conductivity: ConductivityTable::declared(k).unwrap(),
    }
}

fn bare(current_a: f64) -> RoundCable {
    RoundCable {
        id: "bare".to_string(),
        conductor_diameter_m: WIRE_M,
        conductor_conductivity: ConductivityTable::declared(COPPER_K).unwrap(),
        layers: Vec::new(),
        heat: copper_heat(current_a),
    }
}

/// Two layers with declared constant conductivities.
fn insulated(id: &str, current_a: f64) -> RoundCable {
    RoundCable {
        id: id.to_string(),
        layers: vec![
            layer("insulation", 0.38e-3, 0.17),
            layer("jacket", 0.10e-3, 0.25),
        ],
        ..bare(current_a)
    }
}

fn alone(cable: RoundCable, emissivity: f64, surroundings: CableSurroundings) -> CableProblem {
    CableProblem {
        cables: vec![cable],
        raceway: None,
        emissivity,
        surroundings,
    }
}

const INNER_M: f64 = 20.9e-3;
const WALL_M: f64 = 2.1e-3;
const WALL_K: f64 = 50.0;

/// Interior coefficients made up for these tests.
fn gap(a_k_m_per_w: f64) -> AirGapLaw {
    AirGapLaw {
        a_k_m_per_w,
        b_per_m: 60.0,
        c_per_m_k: 0.5,
        reference_k: 293.15,
    }
}

fn in_raceway(currents: &[f64]) -> CableProblem {
    CableProblem {
        cables: currents
            .iter()
            .enumerate()
            .map(|(i, &a)| insulated(&format!("cable-{i}"), a))
            .collect(),
        raceway: Some(Raceway {
            inner_diameter_m: INNER_M,
            wall: vec![layer("wall", WALL_M, WALL_K)],
            cable_to_air: gap(0.6),
            air_to_wall: gap(0.3),
            shared_diameter_m: 0.5 * INNER_M,
        }),
        emissivity: 0.8,
        surroundings: still_air(303.15),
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
        absorptivity_abs: Some(0.0),
        irradiance_rel: Some(0.0),
        wind_rel: Some(0.0),
    }
}

fn controls() -> CableControls {
    CableControls {
        temperature_tolerance_k: 1e-7,
        max_solves: 400,
        temperature_range_k: [250.0, 440.0],
    }
}

/// The same air table, read by hand.
fn table_air(t: f64) -> [f64; 3] {
    let index = (((t - 250.0) / 10.0).floor() as usize).min(19);
    let low = 250.0 + 10.0 * index as f64;
    let (a, b) = (standard_air(low), standard_air(low + 10.0));
    let w = (t - low) / 10.0;
    [0, 1, 2].map(|i| a[i] + w * (b[i] - a[i]))
}

/// What a surface loses, W/m.
fn reference_loss(t: f64, diameter: f64, air_k: f64, far_k: f64, emissivity: f64) -> f64 {
    let radiated = PI * diameter * emissivity * SIGMA * (powi(t, 4) - powi(far_k, 4));
    let rise = t - air_k;
    if rise == 0.0 {
        return radiated;
    }
    let film = 0.5 * (t + air_k);
    let [k, nu, alpha] = table_air(film);
    let ra = GRAVITY * rise.abs() * diameter.powi(3) / (film * nu * alpha);
    let shape = (1.0 + (0.559 * alpha / nu).powf(9.0 / 16.0)).powf(8.0 / 27.0);
    let nusselt = (0.60 + 0.387 * ra.powf(1.0 / 6.0) / shape).powi(2);
    radiated + PI * k * nusselt * rise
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

fn insulated_drop(heat: f64) -> f64 {
    let r0 = 0.5 * WIRE_M;
    let (r1, r2) = (r0 + 0.38e-3, r0 + 0.48e-3);
    heat * (1.0 / (4.0 * PI * COPPER_K)
        + (r1 / r0).ln() / (2.0 * PI * 0.17)
        + (r2 / r1).ln() / (2.0 * PI * 0.25))
}

fn assert_near(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: {actual} against {expected}"
    );
}

#[test]
fn a_bare_conductor_balances_joule_heat_with_convection_and_radiation() {
    for (current, air, far, emissivity) in [
        (20.0, 313.15, 313.15, 0.6),
        (40.0, 313.15, 313.15, 0.6),
        (40.0, 303.15, 293.15, 0.05),
        (30.0, 293.15, 323.15, 0.9),
    ] {
        let mut surroundings = still_air(air);
        surroundings.exposure = Exposure::Enclosed {
            surroundings_k: far,
        };
        let report = solve(
            &alone(bare(current), emissivity, surroundings),
            &exact(),
            &controls(),
        )
        .unwrap();
        // One equation in the conductor's hottest temperature.
        let expected = bisect(f64::min(air, far), 439.0, |t| {
            let heat = current * current * copper_resistance(t);
            let surface = t - heat / (4.0 * PI * COPPER_K);
            reference_loss(surface, WIRE_M, air, far, emissivity) - heat
        });
        let cable = &report.estimate.cables[0];
        assert_near(cable.conductor_k, expected, 1e-6, "conductor");
        assert_near(
            cable.heat_w_per_m,
            current * current * copper_resistance(expected),
            1e-6,
            "heat",
        );
        assert!(report.estimate.heat_balance_w_per_m.abs() < 1e-9);
        assert_eq!(report.estimate.raceway, None);
        // Leaving radiation out is a different answer, so the check has teeth.
        let unradiated = solve(
            &alone(bare(current), 0.0, still_air(air)),
            &exact(),
            &controls(),
        )
        .unwrap();
        assert!((unradiated.estimate.cables[0].conductor_k - expected).abs() > 0.05);
    }
}

#[test]
fn a_layered_cable_has_the_closed_forms_drop() {
    for added in [0.5, 4.0, 12.0] {
        let mut cable = insulated("layered", 0.0);
        cable.heat.added_w_per_m = added;
        let diameter = cable.outer_diameter_m();
        assert_near(diameter, WIRE_M + 0.96e-3, 1e-15, "diameter");
        let report = solve(&alone(cable, 0.9, still_air(303.15)), &exact(), &controls()).unwrap();
        let cable = &report.estimate.cables[0];
        assert_near(
            cable.conductor_k - cable.surface_k,
            insulated_drop(added),
            1e-9,
            "drop",
        );
        assert_near(
            reference_loss(cable.surface_k, diameter, 303.15, 303.15, 0.9),
            added,
            1e-8,
            "loss",
        );
    }
}

/// The raceway's network by hand: wall, shared air, surfaces, conductors.
fn reference_raceway(problem: &CableProblem) -> (Vec<f64>, f64) {
    let raceway = problem.raceway.as_ref().unwrap();
    let outer = INNER_M + 2.0 * WALL_M;
    let resistance = |law: AirGapLaw, d: f64, t: f64| {
        law.a_k_m_per_w / (1.0 + (law.b_per_m + law.c_per_m_k * (t - law.reference_k)) * d)
    };
    let mut conductors = vec![303.15; problem.cables.len()];
    let mut air = 0.0;
    for _ in 0..200 {
        let heats: Vec<f64> = problem
            .cables
            .iter()
            .zip(&conductors)
            .map(|(c, &t)| c.heat.current_a.powi(2) * copper_resistance(t) + c.heat.added_w_per_m)
            .collect();
        let total: f64 = heats.iter().sum();
        let surface = bisect(303.15, 439.0, |t| {
            reference_loss(t, outer, 303.15, 303.15, problem.emissivity) - total
        });
        let wall = surface + total * (outer / INNER_M).ln() / (2.0 * PI * WALL_K);
        air = bisect(wall, wall + 200.0, |t| {
            t - wall - total * resistance(raceway.air_to_wall, raceway.shared_diameter_m, t)
        });
        conductors = heats
            .iter()
            .map(|&q| {
                air + q * resistance(raceway.cable_to_air, WIRE_M + 0.96e-3, air)
                    + insulated_drop(q)
            })
            .collect();
    }
    (conductors, air)
}

#[test]
fn cables_in_one_raceway_share_its_interior_air() {
    for currents in [
        vec![20.0],
        vec![20.0; 3],
        vec![30.0, 10.0, 10.0],
        vec![20.0; 6],
        vec![16.0; 9],
    ] {
        let problem = in_raceway(&currents);
        let report = solve(&problem, &exact(), &controls()).unwrap();
        let (expected, air) = reference_raceway(&problem);
        for (cable, &t) in report.estimate.cables.iter().zip(&expected) {
            assert_near(cable.conductor_k, t, 1e-6, &cable.id);
        }
        let interior = report.estimate.raceway.unwrap();
        assert_near(interior.air_k, air, 1e-6, "interior air");
        assert!(interior.inner_wall_k > report.estimate.outer_surface_k);
        assert!(interior.air_k > interior.inner_wall_k);
    }
    // The planted mistake: each cable solved as if it had the raceway to
    // itself. Three equal cables come out more than 6 K too cold.
    let together = solve(&in_raceway(&[20.0; 3]), &exact(), &controls()).unwrap();
    let single = solve(&in_raceway(&[20.0]), &exact(), &controls()).unwrap();
    let missed = together.estimate.cables[0].conductor_k - single.estimate.cables[0].conductor_k;
    assert!(missed > 6.0, "{missed}");
    // An unloaded cable takes the interior air's temperature.
    let mixed = solve(&in_raceway(&[20.0, 0.0]), &exact(), &controls()).unwrap();
    let air = mixed.estimate.raceway.unwrap().air_k;
    assert_near(mixed.estimate.cables[1].conductor_k, air, 1e-9, "unloaded");
}

#[test]
fn the_published_group_form_is_a_special_case() {
    // One resistance from the cables' common surface to the wall, at an
    // equivalent diameter: n q a / (1 + (b + c T) D_e).
    let equivalent = 2.15 * (WIRE_M + 0.96e-3);
    let mut problem = in_raceway(&[20.0; 3]);
    let raceway = problem.raceway.as_mut().unwrap();
    raceway.cable_to_air = gap(0.0);
    raceway.air_to_wall = gap(0.6);
    raceway.shared_diameter_m = equivalent;
    let state = solve(&problem, &exact(), &controls()).unwrap().estimate;
    let interior = state.raceway.unwrap();
    for cable in &state.cables {
        let resistance = 0.6 / (1.0 + (60.0 + 0.5 * (cable.surface_k - 293.15)) * equivalent);
        assert_near(
            cable.surface_k - interior.inner_wall_k,
            3.0 * cable.heat_w_per_m * resistance,
            1e-8,
            "group drop",
        );
    }
}

#[test]
fn more_heat_never_makes_any_cable_colder() {
    // The same cables, raceway and surroundings: only heat is added.
    for count in 1..=MAX_RACEWAY_CABLES {
        let problem = in_raceway(&vec![12.0; count]);
        let before = solve(&problem, &exact(), &controls()).unwrap().estimate;
        for heated in 0..count {
            let mut more = problem.clone();
            more.cables[heated].heat.added_w_per_m = 1.5;
            let after = solve(&more, &exact(), &controls()).unwrap().estimate;
            for (a, b) in after.cables.iter().zip(&before.cables) {
                assert!(a.conductor_k > b.conductor_k, "{count} {heated} {}", a.id);
                assert!(a.surface_k > b.surface_k);
            }
        }
    }
    let conductor = |current: f64, air: f64| {
        solve(
            &alone(insulated("one", current), 0.9, still_air(air)),
            &exact(),
            &controls(),
        )
        .unwrap()
        .estimate
        .cables[0]
            .conductor_k
    };
    for step in 0..12 {
        let current = 4.0 * f64::from(step);
        assert!(conductor(current + 4.0, 303.15) > conductor(current, 303.15));
        let air = 273.15 + 4.0 * f64::from(step);
        assert!(conductor(20.0, air + 4.0) > conductor(20.0, air));
    }
}

#[test]
fn every_combination_inside_the_stated_ranges_stays_below_the_upper_temperatures() {
    let rows = CableUncertainty {
        air_properties_rel: Some(0.04),
        emissivity_abs: Some(0.1),
        conductivity_rel: Some(0.15),
        resistance_rel: Some(0.03),
        dimension_rel: Some(0.05),
        interior_rel: Some(0.25),
        ..exact()
    };
    let loads = [24.0, 18.0, 6.0];
    let problem = in_raceway(&loads);
    let report = solve(&problem, &rows, &controls()).unwrap();
    assert_eq!(
        report.film_uncertainty[0].card,
        "convection.churchill-chu-horizontal-cylinder"
    );
    assert_eq!(report.film_uncertainty.len(), 1);
    let film_rel = report.film_uncertainty[0].discrepancy_rel;
    assert!(film_rel > 0.0);
    // The film coefficient is proportional to the air's conductivity when
    // viscosity and diffusivity stay put, so scaling the one scales the other.
    let mut hottest = vec![0.0f64; loads.len()];
    for corner in 0..256u32 {
        let end = |bit: u32| if (corner >> bit) & 1 == 1 { 1.0 } else { -1.0 };
        let mut p = problem.clone();
        let film = (1.0 + film_rel * end(0)) * (1.0 + 0.04 * end(1));
        p.surroundings.properties = AirTable::new(air_points(film)).unwrap();
        p.emissivity += 0.1 * end(2);
        let raceway = p.raceway.as_mut().unwrap();
        for law in [&mut raceway.cable_to_air, &mut raceway.air_to_wall] {
            law.a_k_m_per_w *= 1.0 + 0.25 * end(3);
        }
        raceway.inner_diameter_m *= 1.0 + 0.05 * end(4);
        raceway.shared_diameter_m *= 1.0 + 0.05 * end(4);
        raceway.wall[0].thickness_m *= 1.0 + 0.05 * end(5);
        for cable in &mut p.cables {
            cable.conductor_diameter_m *= 1.0 + 0.05 * end(4);
            for point in &mut cable.heat.resistance {
                point.1 *= 1.0 + 0.03 * end(6);
            }
            for l in &mut cable.layers {
                l.thickness_m *= 1.0 + 0.05 * end(5);
                let k = l.conductivity.knots()[0].1;
                l.conductivity = ConductivityTable::declared(k * (1.0 + 0.15 * end(7))).unwrap();
            }
        }
        let state = solve(&p, &exact(), &controls()).unwrap().estimate;
        for ((cable, upper), hot) in state
            .cables
            .iter()
            .zip(&report.upper.cables)
            .zip(&mut hottest)
        {
            assert!(
                cable.conductor_k <= upper.conductor_k,
                "corner {corner}: {} at {} above {}",
                cable.id,
                cable.conductor_k,
                upper.conductor_k
            );
            *hot = hot.max(cable.conductor_k);
        }
    }
    for ((upper, estimate), hot) in report
        .upper
        .cables
        .iter()
        .zip(&report.estimate.cables)
        .zip(&hottest)
    {
        let margin = upper.conductor_k - estimate.conductor_k;
        assert!(margin > 1.0, "{margin}");
        // It is not far above the hottest corner either.
        assert!(upper.conductor_k - hot < 0.2 * margin, "{hot} {margin}");
    }
}

#[test]
fn exact_inputs_leave_only_the_correlations_own_discrepancy() {
    let report = solve(
        &alone(insulated("one", 25.0), 0.9, still_air(303.15)),
        &exact(),
        &controls(),
    )
    .unwrap();
    let film = report.film.unwrap();
    let state = &report.estimate;
    let diameter = WIRE_M + 0.96e-3;
    let radiated = PI * diameter * 0.9 * SIGMA * (powi(state.outer_surface_k, 4) - powi(303.15, 4));
    let convected = PI * diameter * film.coefficient_w_m2_k * (state.outer_surface_k - 303.15);
    assert_near(convected + radiated, state.heat_w_per_m, 1e-9, "film");
    assert_near(
        film.film_k,
        0.5 * (state.outer_surface_k + 303.15),
        1e-12,
        "film temperature",
    );
    assert!(report.upper.cables[0].conductor_k > state.cables[0].conductor_k + 0.5);
}

#[test]
fn a_missing_uncertainty_row_refuses_the_request() {
    let named =
        |problem: &CableProblem, rows: CableUncertainty| match solve(problem, &rows, &controls()) {
            Err(CableError::MissingInput { name }) => name,
            other => panic!("{other:?}"),
        };
    let single = alone(insulated("one", 20.0), 0.9, still_air(303.15));
    let group = in_raceway(&[20.0, 20.0]);
    let all = exact();
    for problem in [&single, &group] {
        let mut rows = all;
        rows.air_properties_rel = None;
        assert_eq!(named(problem, rows), "uncertainty.air_properties_rel");
        let mut rows = all;
        rows.emissivity_abs = None;
        assert_eq!(named(problem, rows), "uncertainty.emissivity_abs");
        let mut rows = all;
        rows.conductivity_rel = None;
        assert_eq!(named(problem, rows), "uncertainty.conductivity_rel");
        let mut rows = all;
        rows.resistance_rel = None;
        assert_eq!(named(problem, rows), "uncertainty.resistance_rel");
        let mut rows = all;
        rows.dimension_rel = None;
        assert_eq!(named(problem, rows), "uncertainty.dimension_rel");
    }
    let mut rows = all;
    rows.interior_rel = None;
    assert_eq!(named(&group, rows), "uncertainty.interior_rel");
    // A cable in free air has no raceway to be uncertain about.
    assert!(solve(&single, &rows, &controls()).is_ok());
}

/// A resistance that rises fivefold between 345 and 355 K.
fn steep(current_a: f64) -> RoundCable {
    let mut cable = bare(current_a);
    cable.heat.resistance = vec![
        (250.0, 5e-3),
        (345.0, 5e-3),
        (355.0, 2.5e-2),
        (440.0, 2.5e-2),
    ];
    cable
}

#[test]
fn the_lowest_of_several_equilibria_is_reported() {
    let resistance = |t: f64| 5e-3 + 2e-2 * ((t - 345.0) / 10.0).clamp(0.0, 1.0);
    let excess = |t: f64| {
        let heat = 24.0 * 24.0 * resistance(t);
        let surface = t - heat / (4.0 * PI * COPPER_K);
        reference_loss(surface, WIRE_M, 313.15, 313.15, 0.6) - heat
    };
    let grid: Vec<f64> = (0..2400).map(|i| 313.2 + 0.05 * f64::from(i)).collect();
    let crossings: Vec<f64> = grid
        .windows(2)
        .filter(|pair| (excess(pair[0]) < 0.0) != (excess(pair[1]) < 0.0))
        .map(|pair| pair[0])
        .collect();
    assert_eq!(crossings.len(), 3, "{crossings:?}");
    let problem = |current| alone(steep(current), 0.6, still_air(313.15));
    let expected = bisect(crossings[0], crossings[0] + 0.1, excess);
    let report = solve(&problem(24.0), &exact(), &controls()).unwrap();
    let estimate = report.estimate.cables[0].conductor_k;
    assert_near(estimate, expected, 1e-6, "lowest equilibrium");
    // The film's discrepancy moves it, on the same branch.
    let upper = report.upper.cables[0].conductor_k;
    assert!(upper > expected + 1.0 && upper < 345.0, "{upper}");
    // Past the fold there is no equilibrium in the stated range. That is said
    // as a range that was left, not as a failed iteration.
    match solve(&problem(34.0), &exact(), &controls()) {
        Err(CableError::OutsideRange { .. }) => {}
        other => panic!("{other:?}"),
    }
}

#[test]
fn an_iteration_limit_is_only_a_numerical_outcome() {
    let mut limits = controls();
    limits.max_solves = 3;
    let problem = alone(insulated("one", 25.0), 0.9, still_air(303.15));
    match solve(&problem, &exact(), &limits) {
        Err(CableError::NotConverged {
            max_solves: 3,
            last_change_k,
        }) => assert!(last_change_k > 0.0 && last_change_k < 100.0),
        other => panic!("{other:?}"),
    }
    let gate = CancelGate::new();
    gate.request();
    let cancelled = with_cx(&gate, |cx| {
        solve_cables(cx, &problem, &exact(), &controls())
    });
    assert_eq!(cancelled.unwrap_err(), CableError::Cancelled);
}

#[test]
fn an_unloaded_cable_sits_between_the_air_and_its_surroundings() {
    let mut surroundings = still_air(300.0);
    let idle = solve(
        &alone(insulated("idle", 0.0), 0.9, surroundings.clone()),
        &exact(),
        &controls(),
    )
    .unwrap();
    assert_near(idle.estimate.cables[0].conductor_k, 300.0, 1e-9, "at rest");
    assert_eq!(idle.film, None);
    surroundings.exposure = Exposure::Enclosed {
        surroundings_k: 330.0,
    };
    let warmed = solve(
        &alone(insulated("idle", 0.0), 0.9, surroundings),
        &exact(),
        &controls(),
    )
    .unwrap();
    let t = warmed.estimate.outer_surface_k;
    assert!(t > 301.0 && t < 329.0);
    assert_near(
        reference_loss(t, WIRE_M + 0.96e-3, 300.0, 330.0, 0.9),
        0.0,
        1e-9,
        "balance",
    );
    // Warmed by its surroundings, it is warmest with the LEAST film.
    assert!(warmed.upper.outer_surface_k > t);
}

fn refused(problem: &CableProblem, limits: &CableControls) -> &'static str {
    match solve(problem, &exact(), limits) {
        Err(CableError::Invalid { what }) => what,
        other => panic!("{other:?}"),
    }
}

#[test]
fn what_the_model_does_not_cover_is_refused() {
    let limits = controls();
    let single = alone(insulated("one", 20.0), 0.9, still_air(303.15));
    // Two cables beside each other in free air.
    let mut p = single.clone();
    p.cables.push(insulated("two", 20.0));
    assert!(refused(&p, &limits).contains("exactly one cable"));
    let p = in_raceway(&vec![1.0; MAX_RACEWAY_CABLES + 1]);
    assert!(refused(&p, &limits).contains("1 to 9"));
    let mut p = in_raceway(&[20.0; 9]);
    p.raceway.as_mut().unwrap().inner_diameter_m = 8.0e-3;
    p.raceway.as_mut().unwrap().shared_diameter_m = 8.0e-3;
    assert!(refused(&p, &limits).contains("do not fit"));
    let mut p = in_raceway(&[20.0]);
    p.raceway.as_mut().unwrap().wall.clear();
    assert!(refused(&p, &limits).contains("needs a wall"));
    let mut p = in_raceway(&[20.0]);
    p.raceway.as_mut().unwrap().air_to_wall.b_per_m = -1.0;
    assert!(refused(&p, &limits).contains("must not be negative"));
    // A law under which warmer interior air would leave a loaded cable colder.
    let mut p = in_raceway(&[40.0]);
    p.raceway.as_mut().unwrap().cable_to_air = AirGapLaw {
        a_k_m_per_w: 40.0,
        b_per_m: 0.0,
        c_per_m_k: 40.0,
        reference_k: 303.15,
    };
    assert!(refused(&p, &limits).contains("leave a cable colder"));
    let mut p = single.clone();
    p.cables[0].heat.resistance[1].1 = 1e-3;
    assert!(refused(&p, &limits).contains("not falling"));
    let mut p = single.clone();
    p.emissivity = 1.1;
    assert!(refused(&p, &limits).contains("emissivity"));
    let mut p = single.clone();
    p.cables[0].heat.added_w_per_m = -1.0;
    assert!(refused(&p, &limits).contains("must not be negative"));
    let mut wide = limits;
    wide.temperature_range_k = [250.0, 2000.0];
    assert!(refused(&single, &wide).contains("1.8 times"));

    // Tables end where they end.
    let quantity = |problem: &CableProblem| match solve(problem, &exact(), &limits) {
        Err(CableError::OutsideRange {
            quantity, range_k, ..
        }) => (quantity, range_k),
        other => panic!("{other:?}"),
    };
    let mut p = single.clone();
    p.cables[0].heat = ConductorHeat {
        resistance: vec![(293.15, 5.0e-3), (310.0, 5.4e-3)],
        ..copper_heat(35.0)
    };
    assert_eq!(quantity(&p), ("conductor resistance", [293.15, 310.0]));
    let mut p = single.clone();
    p.cables[0].heat = copper_heat(35.0);
    p.cables[0].layers[0].conductivity =
        ConductivityTable::declared_curve(vec![(293.15, 0.17), (310.0, 0.17)]).unwrap();
    assert_eq!(quantity(&p), ("thermal conductivity", [293.15, 310.0]));
    let mut p = single;
    p.cables[0].heat = copper_heat(45.0);
    let short: Vec<AirPoint> = air_points(1.0)
        .into_iter()
        .filter(|a| a.temperature_k <= 310.0)
        .collect();
    p.surroundings.properties = AirTable::new(short).unwrap();
    assert_eq!(quantity(&p), ("air properties", [250.0, 310.0]));
}

#[test]
fn an_air_table_must_rise_and_not_too_steeply() {
    let table = |edit: &dyn Fn(&mut Vec<AirPoint>)| {
        let mut points = air_points(1.0);
        edit(&mut points);
        AirTable::new(points)
    };
    let [low, high] = table(&|_| {}).unwrap().range_k();
    assert_near(low, 250.0, 0.0, "first point");
    assert_near(high, 450.0, 0.0, "last point");
    assert!(table(&|p| p.truncate(1)).is_err());
    assert!(table(&|p| p.swap(3, 4)).is_err());
    assert!(table(&|p| p[4].conductivity_w_m_k *= 0.5).is_err());
    assert!(table(&|p| p[20].kinematic_viscosity_m2_s *= 1.5).is_err());
    assert!(table(&|p| p[0].thermal_diffusivity_m2_s = f64::NAN).is_err());
}

/// The rooftop balance's inputs. The hand computation below uses the same
/// numbers and agrees within 1e-6 K.
const ROOF: Rooftop = Rooftop {
    sky_k: 285.0,
    roof_k: 340.0,
    sky_view: 0.5,
    irradiance_w_m2: 900.0,
    absorptivity: 0.7,
    wind: None,
};
const ROOF_AIR_K: f64 = 308.15;
const ROOF_EMISSIVITY: f64 = 0.8;
const OUTER_M: f64 = INNER_M + 2.0 * WALL_M;

/// 5 m/s at 10 m, a quarter of it at 0.3 m, of which 0.05 m/s is certain.
const WIND: RooftopWind = RooftopWind {
    speed_m_s: 5.0,
    height_m: 10.0,
    surface_height_m: 0.3,
    height_factor: 0.25,
    least_m_s: Some(0.05),
};

fn on_roof(roof: Rooftop) -> CableProblem {
    let mut problem = in_raceway(&[20.0, 20.0, 20.0]);
    problem.emissivity = ROOF_EMISSIVITY;
    problem.surroundings.air_k = ROOF_AIR_K;
    problem.surroundings.exposure = Exposure::Rooftop(roof);
    problem
}

/// Film coefficients at a surface temperature: buoyancy alone, wind alone.
fn hand_films(t: f64, speed: f64) -> [f64; 2] {
    let film = 0.5 * (t + ROOF_AIR_K);
    let [k, nu, alpha] = table_air(film);
    let pr = nu / alpha;
    let ra = GRAVITY * (t - ROOF_AIR_K).abs() * OUTER_M.powi(3) / (film * nu * alpha);
    let natural =
        0.60 + 0.387 * ra.powf(1.0 / 6.0) / (1.0 + (0.559 / pr).powf(9.0 / 16.0)).powf(8.0 / 27.0);
    let re = speed * OUTER_M / nu;
    let forced = 0.3
        + 0.62 * re.sqrt() * pr.cbrt() / (1.0 + (0.4 / pr).powf(2.0 / 3.0)).powf(0.25)
            * (1.0 + (re / 282_000.0).powf(5.0 / 8.0)).powf(0.8);
    [natural * natural, forced].map(|nusselt| nusselt * k / OUTER_M)
}

/// The surface temperature at which the roof's balance closes by hand.
fn hand_surface(roof: Rooftop, heat: f64, film: impl Fn(f64) -> f64) -> f64 {
    bisect(roof.sky_k, 430.0, |t| {
        let radiated = ROOF_EMISSIVITY
            * SIGMA
            * (roof.sky_view * (powi(t, 4) - powi(roof.sky_k, 4))
                + (1.0 - roof.sky_view) * (powi(t, 4) - powi(roof.roof_k, 4)));
        PI * OUTER_M * (film(t) * (t - ROOF_AIR_K) + radiated)
            - roof.absorptivity * roof.irradiance_w_m2 * OUTER_M
            - heat
    })
}

#[test]
fn a_raceway_on_a_roof_balances_sun_sky_roof_and_air() {
    // Still air.
    let state = solve(&on_roof(ROOF), &exact(), &controls()).unwrap();
    let surface = state.estimate.outer_surface_k;
    let hand = hand_surface(ROOF, state.estimate.heat_w_per_m, |t| hand_films(t, 1.0)[0]);
    assert_near(surface, hand, 1e-6, "still");
    assert!(surface > ROOF_AIR_K + 20.0, "{surface}");
    assert!(matches!(
        state.film.unwrap().driver,
        FilmDriver::Buoyancy { .. }
    ));
    assert_eq!(state.film_uncertainty.len(), 1);

    // Wind: 1.25 m/s reaches the surface, and it outdoes buoyancy.
    let windy = Rooftop {
        wind: Some(WIND),
        ..ROOF
    };
    let state = solve(&on_roof(windy), &exact(), &controls()).unwrap();
    let larger = |t: f64| {
        let [natural, forced] = hand_films(t, 1.25);
        natural.max(forced)
    };
    let hand = hand_surface(windy, state.estimate.heat_w_per_m, larger);
    assert_near(state.estimate.outer_surface_k, hand, 1e-6, "wind");
    assert!(state.estimate.outer_surface_k < surface - 5.0);
    let film = state.film.unwrap();
    assert!(matches!(film.driver, FilmDriver::Wind { reynolds } if reynolds > 1000.0));
    assert_eq!(
        state.film_uncertainty[1].card,
        "convection.churchill-bernstein-cylinder"
    );
    // The planted mistake: the wind as measured, 10 m up.
    let raw = hand_surface(windy, state.estimate.heat_w_per_m, |t| {
        hand_films(t, 5.0)[1]
    });
    assert!(raw < hand - 3.0, "{raw} {hand}");
}

#[test]
fn the_upper_temperatures_take_the_smaller_film() {
    let film_rel = 0.2;
    let upper = |wind: Option<RooftopWind>| {
        let roof = Rooftop { wind, ..ROOF };
        let report = solve(&on_roof(roof), &exact(), &controls()).unwrap();
        assert!(
            report
                .film_uncertainty
                .iter()
                .all(|row| (row.discrepancy_rel - film_rel).abs() < 1e-12)
        );
        report.upper
    };
    let least = |speed: f64| {
        Some(RooftopWind {
            least_m_s: Some(speed),
            ..WIND
        })
    };
    // No wind, or a wind with nothing certain about it: buoyancy alone.
    let still = upper(None);
    let hand = hand_surface(ROOF, still.heat_w_per_m, |t| {
        (1.0 - film_rel) * hand_films(t, 1.0)[0]
    });
    assert_near(still.outer_surface_k, hand, 1e-6, "still");
    let uncertain = upper(Some(RooftopWind {
        least_m_s: None,
        ..WIND
    }));
    assert_near(uncertain.outer_surface_k, hand, 1e-6, "uncertain wind");
    // A certain wind of 1 m/s would cool more than buoyancy, and is not used.
    assert_near(upper(least(1.0)).outer_surface_k, hand, 1e-6, "breeze");
    // One of 0.05 m/s has the smaller film, and is.
    let slow = upper(least(0.05));
    let hand_slow = hand_surface(ROOF, slow.heat_w_per_m, |t| {
        (1.0 - film_rel) * hand_films(t, 0.05)[1]
    });
    assert_near(slow.outer_surface_k, hand_slow, 1e-6, "slow");
    assert!(hand_slow > hand + 1.0);
}

#[test]
fn more_sun_a_warmer_sky_or_a_hotter_roof_never_cools_a_cable() {
    let conductor = |roof: Rooftop| {
        let report = solve(&on_roof(roof), &exact(), &controls()).unwrap();
        [&report.estimate, &report.upper].map(|state| state.cables[0].conductor_k)
    };
    for wind in [None, Some(WIND)] {
        let base = Rooftop { wind, ..ROOF };
        for step in 0..6 {
            let more = f64::from(step);
            let changes = [0.0, 1.0].map(|next| {
                [
                    Rooftop {
                        irradiance_w_m2: 200.0 * (more + next),
                        ..base
                    },
                    Rooftop {
                        sky_k: 265.0 + 8.0 * (more + next),
                        ..base
                    },
                    Rooftop {
                        roof_k: 300.0 + 8.0 * (more + next),
                        ..base
                    },
                ]
            });
            for (before, after) in changes[0].into_iter().zip(changes[1]) {
                let (cooler, warmer) = (conductor(before), conductor(after));
                assert!(warmer[0] > cooler[0] && warmer[1] > cooler[1]);
            }
        }
    }
}

#[test]
fn a_roofs_ranges_stay_below_the_upper_temperatures() {
    let roof = Rooftop {
        wind: Some(WIND),
        ..ROOF
    };
    let rows = CableUncertainty {
        emissivity_abs: Some(0.1),
        absorptivity_abs: Some(0.15),
        irradiance_rel: Some(0.1),
        wind_rel: Some(0.5),
        ..exact()
    };
    let report = solve(&on_roof(roof), &rows, &controls()).unwrap();
    for corner in 0..32u32 {
        let end = |bit: u32| if (corner >> bit) & 1 == 1 { 1.0 } else { -1.0 };
        let mut p = on_roof(Rooftop {
            absorptivity: 0.7 + 0.15 * end(0),
            irradiance_w_m2: 900.0 * (1.0 + 0.1 * end(1)),
            wind: Some(RooftopWind {
                height_factor: 0.25 * (1.0 + 0.5 * end(2)),
                ..WIND
            }),
            ..ROOF
        });
        p.emissivity += 0.1 * end(3);
        p.surroundings.properties = AirTable::new(air_points(1.0 + 0.2 * end(4))).unwrap();
        let state = solve(&p, &exact(), &controls()).unwrap().estimate;
        assert!(
            state.cables[0].conductor_k <= report.upper.cables[0].conductor_k,
            "corner {corner}"
        );
    }
}

#[test]
fn a_roof_states_its_rows_and_brings_its_wind_down() {
    let limits = controls();
    let windy = |edit: &dyn Fn(&mut RooftopWind)| {
        let mut wind = WIND;
        edit(&mut wind);
        on_roof(Rooftop {
            wind: Some(wind),
            ..ROOF
        })
    };
    let missing =
        |problem: &CableProblem, rows: CableUncertainty| match solve(problem, &rows, &limits) {
            Err(CableError::MissingInput { name }) => name,
            other => panic!("{other:?}"),
        };
    let mut rows = exact();
    rows.absorptivity_abs = None;
    assert_eq!(
        missing(&on_roof(ROOF), rows),
        "uncertainty.absorptivity_abs"
    );
    let mut rows = exact();
    rows.irradiance_rel = None;
    assert_eq!(missing(&on_roof(ROOF), rows), "uncertainty.irradiance_rel");
    let mut rows = exact();
    rows.wind_rel = None;
    assert_eq!(missing(&windy(&|_| {}), rows), "uncertainty.wind_rel");
    assert!(solve(&on_roof(ROOF), &rows, &limits).is_ok());

    // A 10 m wind that nobody brought down to the raceway.
    assert!(refused(&windy(&|w| w.height_factor = 1.0), &limits).contains("brings it down"));
    // Measured at the raceway, it needs no factor.
    let measured = windy(&|w| {
        w.height_m = 0.3;
        w.height_factor = 1.0;
        w.speed_m_s = 1.25;
    });
    let there = solve(&measured, &exact(), &limits).unwrap().estimate;
    let brought = solve(&windy(&|_| {}), &exact(), &limits).unwrap().estimate;
    assert_eq!(there, brought);
    assert!(refused(&windy(&|w| w.least_m_s = Some(2.0)), &limits).contains("least wind"));
    assert!(refused(&windy(&|w| w.speed_m_s = 0.0), &limits).contains("positive speeds"));
    let mut dark = ROOF;
    dark.irradiance_w_m2 = -1.0;
    assert!(refused(&on_roof(dark), &limits).contains("irradiance"));
    let mut wide = ROOF;
    wide.sky_view = 1.2;
    assert!(refused(&on_roof(wide), &limits).contains("view share"));
}

#[test]
fn given_heats_have_the_same_temperatures() {
    let problem = in_raceway(&[30.0, 10.0, 10.0]);
    let at = |heats: &[f64]| {
        with_cx(&CancelGate::new(), |cx| {
            cable_temperatures(cx, &problem, &controls(), heats)
        })
    };
    let settled = solve(&problem, &exact(), &controls()).unwrap().estimate;
    let heats: Vec<f64> = settled.cables.iter().map(|c| c.heat_w_per_m).collect();
    let state = at(&heats).unwrap();
    assert_eq!(state.cables, settled.cables);
    assert_eq!(state.solves, 1);
    // The stated currents play no part.
    let warmed = at(&[4.0, -0.5, 0.0]).unwrap();
    let air = warmed.raceway.unwrap().air_k;
    assert_near(warmed.cables[2].conductor_k, air, 1e-9, "without heat");
    assert!(warmed.cables[1].conductor_k < air - 0.1);
    assert_near(warmed.heat_w_per_m, 3.5, 1e-12, "total");
    for wrong in [
        &[4.0, 1.0][..],
        &[1.0, -2.0, 0.0],
        &[1.0, f64::NAN, 0.0],
        &[f64::INFINITY, 0.0, 0.0],
    ] {
        assert!(matches!(at(wrong), Err(CableError::Invalid { .. })));
    }
}
