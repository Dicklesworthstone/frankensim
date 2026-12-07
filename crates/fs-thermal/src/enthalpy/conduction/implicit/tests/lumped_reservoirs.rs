//! Original total-conductance reservoirs, without invented bulk resistance.
use super::super::boundary::{BathTemperatureKnot, BathTemperatureSchedule};
use super::super::equilibrium::ThermalOperatingControls;
use super::super::harmonic::{ThermalImpedanceBudget, driven::ThermalBathChannel};
use super::*;
use fs_math::c64::C64;

fn single_cell(law: &Law, conductance: f64) -> (DepositionSimulation<'_>, ConductionObserver<'_>) {
    let (mut thermal, _) = setup(law, &[400.0], None, vec![]);
    thermal.cells.get_mut(&CellId(0)).unwrap().boundary = Boundary {
        ambient_k: 300.0,
        htc_w_m2_k: 2.0,
        source_w: 0.0,
        reservoir: Some(Reservoir {
            area_m2: 0.5,
            conductance_w_k: conductance,
            temperature_k: 200.0,
        }),
    };
    // A declared total G needs no conductivity binding or half-cell geometry.
    let observer = ConductionObserver::new(&thermal, &[], &[], &[], || Ok(())).unwrap();
    (thermal, observer)
}

fn advance<'a>(
    law: &'a Law,
    thermal: &DepositionSimulation<'a>,
    observer: &ConductionObserver<'a>,
    graph: bool,
    sdirk: bool,
) -> (DepositionSimulation<'a>, ImplicitConductionReport) {
    let mut workspace = ImplicitConductionWorkspace::new(thermal.cells.len()).unwrap();
    let controls = controls(0.05);
    if graph {
        let owner = ImplicitConductionGraph::new(
            thermal,
            observer,
            &[(MaterialId(0), law)],
            ImplicitConductionLinearControls::default(),
            || Ok(()),
        )
        .unwrap();
        if sdirk {
            owner
                .advance_sdirk2_to(thermal, 0.05, controls, &mut workspace, || Ok(()))
                .unwrap()
        } else {
            owner
                .advance_to(thermal, 0.05, controls, &mut workspace, || Ok(()))
                .unwrap()
        }
    } else {
        let owner =
            ImplicitConductionChain::new(thermal, observer, &[(MaterialId(0), law)], || Ok(()))
                .unwrap();
        if sdirk {
            owner
                .advance_sdirk2_to(thermal, 0.05, controls, &mut workspace, || Ok(()))
                .unwrap()
        } else {
            owner
                .advance_to(thermal, 0.05, controls, &mut workspace, || Ok(()))
                .unwrap()
        }
    }
}

#[test]
fn native_reservoirs_preserve_coverage_and_distinct_bath_entropy() {
    let law = Law {
        nonlinear_k: true,
        plateau: false,
    };
    for conductance in [0.0, 1.0] {
        let (thermal, observer) = single_cell(&law, conductance);
        let original = thermal.cells().clone();
        // The zero-G reservoir still excludes its half-square-metre coverage.
        // The remaining ambient conductance is 2*(2-0.5) = 3 W/K.
        for graph in [false, true] {
            for sdirk in [false, true] {
                let gamma = if sdirk {
                    1.0 - 1.0 / 2.0_f64.sqrt()
                } else {
                    1.0
                };
                let stage = |rhs, dt| {
                    (rhs + dt * (900.0 + 200.0 * conductance)) / (1.0 + dt * (3.0 + conductance))
                };
                let first = stage(400.0, 0.05 * gamma);
                let first_power = 3.0 * (300.0 - first) + conductance * (200.0 - first);
                let expected = stage(400.0 + 0.05 * (1.0 - gamma) * first_power, 0.05 * gamma);
                let mean = (1.0 - gamma) * first + gamma * expected;
                let ambient_heat = 0.05 * 3.0 * (300.0 - mean);
                let reservoir_heat = 0.05 * conductance * (200.0 - mean);
                let (next, report) = advance(&law, &thermal, &observer, graph, sdirk);
                near(next.temperature_k(CellId(0)).unwrap(), expected, 1e-10);
                near(
                    report.energy.external_heat_j,
                    ambient_heat + reservoir_heat,
                    1e-10,
                );
                near(
                    report.energy.stored_energy_change_j,
                    expected - 400.0,
                    1e-10,
                );
                near(
                    report.entropy.reservoir_entropy_input_j_k,
                    ambient_heat / 300.0 + reservoir_heat / 200.0,
                    1e-12,
                );
                assert_eq!(
                    next.cells()[&CellId(0)].boundary,
                    original[&CellId(0)].boundary
                );
                assert_eq!(report.energy.substeps, 1);
            }
        }
        assert_eq!(thermal.cells(), &original);
        assert_eq!(thermal.time_s(), 0.0);
    }
}

#[test]
fn authored_and_geometric_reservoirs_share_one_conservative_graph() {
    let law = Law {
        nonlinear_k: false,
        plateau: false,
    };
    let (mut thermal, observer) = setup(&law, &[400.0, 200.0], Some(300.0), vec![]);
    thermal
        .cells
        .get_mut(&CellId(1))
        .unwrap()
        .boundary
        .reservoir = Some(Reservoir {
        area_m2: 0.5,
        conductance_w_k: 2.0,
        temperature_k: 500.0,
    });
    let graph = ImplicitConductionGraph::new(
        &thermal,
        &observer,
        &[(MaterialId(0), &law)],
        ImplicitConductionLinearControls::default(),
        || Ok(()),
    )
    .unwrap();
    let (next, report) = graph
        .advance_to(
            &thermal,
            0.1,
            controls(0.1),
            &mut ImplicitConductionWorkspace::new(2).unwrap(),
            || Ok(()),
        )
        .unwrap();
    // Geometric G0=1, authored G1=2 and internal G=1:
    // 1.2*T0 - 0.1*T1 = 430; -0.1*T0 + 1.3*T1 = 300.
    near(next.temperature_k(CellId(0)).unwrap(), 380.0, 1e-10);
    near(next.temperature_k(CellId(1)).unwrap(), 260.0, 1e-10);
    near(report.energy.external_heat_j, 40.0, 1e-10);
    near(
        report.entropy.reservoir_entropy_input_j_k,
        -8.0 / 300.0 + 48.0 / 500.0,
        1e-12,
    );
}

#[test]
fn lumped_reservoir_histories_use_the_actual_implicit_stage_times() {
    let law = Law {
        nonlinear_k: true,
        plateau: false,
    };
    let (thermal, observer) = single_cell(&law, 1.0);
    let history = BathTemperatureSchedule::new(
        vec![
            BathTemperatureKnot {
                time_s: 0.0,
                temperature_k: 200.0,
            },
            BathTemperatureKnot {
                time_s: 0.05,
                temperature_k: 201.0,
            },
        ],
        2,
        || Ok(()),
    )
    .unwrap();
    let graph = ImplicitConductionGraph::new(
        &thermal,
        &observer,
        &[(MaterialId(0), &law)],
        ImplicitConductionLinearControls::default(),
        || Ok(()),
    )
    .unwrap()
    .with_bath_temperature_histories(&thermal, &[(CellId(0), &history)], &[], || Ok(()))
    .unwrap();
    for sdirk in [false, true] {
        let gamma = if sdirk {
            1.0 - 1.0 / 2.0_f64.sqrt()
        } else {
            1.0
        };
        let first_bath = 200.0 + gamma;
        let first = (400.0 + gamma * 0.05 * (900.0 + first_bath)) / (1.0 + gamma * 0.2);
        let first_power = 3.0 * (300.0 - first) + first_bath - first;
        let expected = (400.0 + 0.05 * (1.0 - gamma) * first_power + gamma * 0.05 * 1101.0)
            / (1.0 + gamma * 0.2);
        let entropy = 0.05
            * ((1.0 - gamma) * (3.0 * (300.0 - first) / 300.0 + (first_bath - first) / first_bath)
                + gamma * (3.0 * (300.0 - expected) / 300.0 + (201.0 - expected) / 201.0));
        let mut workspace = ImplicitConductionWorkspace::new(1).unwrap();
        let (next, report) = if sdirk {
            graph.advance_sdirk2_to(&thermal, 0.05, controls(0.05), &mut workspace, || Ok(()))
        } else {
            graph.advance_to(&thermal, 0.05, controls(0.05), &mut workspace, || Ok(()))
        }
        .unwrap();
        near(next.temperature_k(CellId(0)).unwrap(), expected, 1e-10);
        near(report.entropy.reservoir_entropy_input_j_k, entropy, 1e-12);
        assert_eq!(
            next.cells()[&CellId(0)].boundary,
            thermal.cells()[&CellId(0)].boundary
        );
    }
}

#[test]
fn lumped_reservoir_binding_and_cancellation_refuse_without_publishing_state() {
    let law = Law {
        nonlinear_k: false,
        plateau: false,
    };
    let (thermal, observer) = single_cell(&law, 1.0);
    let original = thermal.cells().clone();
    let chain =
        ImplicitConductionChain::new(&thermal, &observer, &[(MaterialId(0), &law)], || Ok(()))
            .unwrap();
    let graph = ImplicitConductionGraph::new(
        &thermal,
        &observer,
        &[(MaterialId(0), &law)],
        ImplicitConductionLinearControls::default(),
        || Ok(()),
    )
    .unwrap();
    let mut workspace = ImplicitConductionWorkspace::new(1).unwrap();
    for reservoir in [
        None,
        Some(Reservoir {
            area_m2: 0.75,
            conductance_w_k: 1.0,
            temperature_k: 200.0,
        }),
    ] {
        let mut changed = thermal.clone();
        changed
            .cells
            .get_mut(&CellId(0))
            .unwrap()
            .boundary
            .reservoir = reservoir;
        assert!(
            chain
                .advance_to(&changed, 0.05, controls(0.05), &mut workspace, || Ok(()))
                .is_err()
        );
        assert!(
            graph
                .advance_to(&changed, 0.05, controls(0.05), &mut workspace, || Ok(()))
                .is_err()
        );
        let mut scheduled = thermal.clone();
        let mut boundary = scheduled.cells()[&CellId(0)].boundary;
        boundary.reservoir = reservoir;
        Rc::make_mut(&mut scheduled.schedule).push(TimedEvent {
            time_s: 0.025,
            event: Event::Boundary(CellId(0), boundary),
        });
        assert!(
            chain
                .advance_to(&scheduled, 0.05, controls(0.05), &mut workspace, || Ok(()))
                .is_err()
        );
        assert!(
            chain
                .advance_sdirk2_to(&scheduled, 0.05, controls(0.05), &mut workspace, || Ok(()))
                .is_err()
        );
        assert!(
            graph
                .advance_sdirk2_to(&scheduled, 0.05, controls(0.05), &mut workspace, || Ok(()))
                .is_err()
        );
        assert_eq!(scheduled.cells(), &original);
        assert_eq!(scheduled.time_s(), 0.0);
    }
    let mut completed_polls = 0;
    let (expected, _) = chain
        .advance_to(&thermal, 0.05, controls(0.05), &mut workspace, || {
            completed_polls += 1;
            Ok(())
        })
        .unwrap();
    let mut polls = 0;
    assert!(
        chain
            .advance_to(&thermal, 0.05, controls(0.05), &mut workspace, || {
                polls += 1;
                if polls == completed_polls / 2 {
                    Err(DepositionError::Cancelled)
                } else {
                    Ok(())
                }
            })
            .is_err()
    );
    assert_eq!(thermal.cells(), &original);
    assert_eq!(thermal.time_s(), 0.0);
    let (retry, _) = chain
        .advance_to(&thermal, 0.05, controls(0.05), &mut workspace, || Ok(()))
        .unwrap();
    assert_eq!(retry.cells(), expected.cells());
    near(
        retry.temperature_k(CellId(0)).unwrap(),
        379.1666666666667,
        1e-10,
    );
}

#[test]
fn authored_reservoir_anchors_stationary_and_harmonic_response() {
    let law = Law {
        nonlinear_k: true,
        plateau: false,
    };
    let (mut thermal, observer) = single_cell(&law, 1.0);
    thermal
        .cells
        .get_mut(&CellId(0))
        .unwrap()
        .boundary
        .htc_w_m2_k = 0.0;
    let graph = ImplicitConductionGraph::new(
        &thermal,
        &observer,
        &[(MaterialId(0), &law)],
        ImplicitConductionLinearControls::default(),
        || Ok(()),
    )
    .unwrap();
    let point = graph
        .solve_operating_point(
            &thermal,
            ThermalOperatingControls {
                maximum_newton_iterations: 8,
                maximum_backtracks: 8,
                maximum_residual_evaluations: 32,
                cell_tolerance_w: 1e-10,
                total_tolerance_w: 1e-10,
            },
            &mut ImplicitConductionWorkspace::new(1).unwrap(),
            || Ok(()),
        )
        .unwrap();
    near(point.temperatures_k()[0], 200.0, 1e-10);
    let model = point
        .prepare_driven_thermal_impedance(
            ThermalImpedanceBudget {
                maximum_cells: 1,
                maximum_dense_bytes: 4096,
                maximum_dense_work: 1000,
                equilibrium_tolerance_w: 1e-9,
                relative_residual_tolerance: 1e-12,
            },
            0,
            || Ok(()),
        )
        .unwrap();
    let bath = BTreeMap::from([(
        (CellId(0), ThermalBathChannel::Reservoir),
        C64::new(3.0, 0.0),
    )]);
    let response = model
        .factor(2.0, || Ok(()))
        .unwrap()
        .response(&[C64::ONE], &bath, &BTreeMap::new(), C64::ZERO, || Ok(()))
        .unwrap();
    // C=G=1: one watt and three kelvins at the reservoir give 4/(1-2i).
    let expected = C64::new(4.0, 0.0) / C64::new(1.0, -2.0);
    assert!((response.field.temperature_k[0] - expected).abs() < 1e-12);
    assert_eq!(thermal.time_s(), 0.0);
    near(thermal.temperature_k(CellId(0)).unwrap(), 400.0, 0.0);
}
