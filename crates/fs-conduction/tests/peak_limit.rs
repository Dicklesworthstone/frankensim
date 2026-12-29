#![cfg(feature = "thermal-verification")]
//! A guaranteed range for the hottest point, from the physical solver's own
//! field and dual fields.
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_conduction::fixtures::{box_grid, on_box_face};
use fs_conduction::verification::region::GoalResidualLimits;
use fs_conduction::verification::region::peak::{
    PeakBudget, PeakConfig, PeakError, bound_peak_temperature,
};
use fs_conduction::verification::{FluxBudget, TetError};
use fs_conduction::{
    ConductionMesh, ConductionProblem, ConductivityModel, ConductivityTable, ElementMaterials,
    MaterialId, MaterialTable, ScalarField, SolveConfig, ThermalBc, ThermalBoundary,
    ThermalBoundaryBuilder,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use std::collections::BTreeMap;

const AIR: f64 = 300.0;

fn with_cx(f: impl FnOnce(&Cx<'_>)) {
    let gate = CancelGate::new_clock_free();
    ArenaPool::new(ArenaConfig::default()).scope(|arena| {
        f(&Cx::new(
            &gate,
            arena,
            StreamKey {
                seed: 73,
                kernel_id: 12,
                tile: 0,
                iteration: 0,
            },
            Budget::INFINITE,
            ExecMode::Deterministic,
        ));
    });
}

/// A 12 x 12 x 6 mm plate, a quarter of its underside heated, cooled on top.
fn plate(n: usize) -> (ConductionMesh, ThermalBoundary) {
    heated_plate(n, 0.006)
}

/// The same plate heated over a square of side `part` in a corner.
fn heated_plate(n: usize, part: f64) -> (ConductionMesh, ThermalBoundary) {
    let (complex, points) = box_grid([2 * n, 2 * n, n], [0.012, 0.012, 0.006]);
    let mesh = ConductionMesh::new(complex, points).unwrap();
    let boundary = ThermalBoundaryBuilder::new(&mesh)
        .region(
            "heated",
            |f| on_box_face(f.centroid[2], 0.0) && f.centroid[0] < part && f.centroid[1] < part,
            ThermalBc::neumann(-2e4).unwrap(),
        )
        .unwrap()
        .region(
            "cooled",
            |f| on_box_face(f.centroid[2], 0.006),
            ThermalBc::robin(500.0, AIR).unwrap(),
        )
        .unwrap()
        .adiabatic_remainder()
        .finish()
        .unwrap();
    (mesh, boundary)
}

fn solve(cx: &Cx<'_>, problem: ConductionProblem<'_>) -> Vec<f64> {
    let mut config = SolveConfig::default();
    config.nonlinearity = fs_conduction::Nonlinearity::FixedPoint {
        relaxation: 1.0,
        max_backtracks: 8,
    };
    config.linear.tolerance = 1e-12;
    fs_conduction::solve(cx, problem, config)
        .unwrap()
        .temperature
}

fn work(vertices: usize) -> PeakConfig {
    PeakConfig {
        dual: SolveConfig::default().linear,
        residual_limits: GoalResidualLimits {
            max_rows: vertices,
            max_nonzeros: 64 * vertices,
        },
        peak: PeakBudget {
            flux: FluxBudget {
                max_cells: 4096,
                max_iterations: 128,
            },
            max_duals: 2,
            max_patches: 60,
            tolerance: 0.05,
            min_radius: 1e-4,
        },
        surroundings_error: [0.0, 0.0],
    }
}

#[test]
fn the_hottest_point_of_a_partly_heated_plate_lies_in_its_guaranteed_range() {
    with_cx(|cx| {
        let source = ScalarField::Uniform(0.0);
        let material = ConductivityModel::isotropic_declared(15.0).unwrap();
        let hottest = |n: usize| {
            let (mesh, boundary) = plate(n);
            let field = solve(
                cx,
                ConductionProblem {
                    mesh: &mesh,
                    boundary: &boundary,
                    material: &material,
                    element_materials: None,
                    source: &source,
                },
            );
            field.into_iter().fold(f64::NEG_INFINITY, f64::max)
        };
        let fine = hottest(6);
        let (mesh, boundary) = plate(2);
        let problem = ConductionProblem {
            mesh: &mesh,
            boundary: &boundary,
            material: &material,
            element_materials: None,
            source: &source,
        };
        let field = solve(cx, problem);
        let config = work(mesh.vertex_count());
        let peak = bound_peak_temperature(cx, problem, &[], &field, config)
            .unwrap()
            .limit;
        assert!(peak.lower < fine && fine < peak.upper, "{fine}: {peak:?}");
        // Not merely true: well inside the rise over the air on both sides.
        assert!(
            peak.upper - fine < fine - AIR && fine - peak.lower < 0.6 * (fine - AIR),
            "{fine}: {peak:?}"
        );
        // The answer rests on the problem, not on the field being solved well: it holds for any
        // field, down to the air's temperature everywhere. A field off by 2 % is off by less than
        // this mesh already is, so its range is no wider; a clearly wrong one pays for it.
        let width = |rise: f64| {
            let field: Vec<f64> = field.iter().map(|t| AIR + rise * (t - AIR)).collect();
            let limit = bound_peak_temperature(cx, problem, &[], &field, config)
                .unwrap()
                .limit;
            println!(
                "rise x {rise}: {}..{} K, fine mesh {fine}",
                limit.lower, limit.upper
            );
            assert!(
                limit.lower < fine && fine < limit.upper,
                "{fine}: {limit:?}"
            );
            limit.upper - limit.lower
        };
        width(0.98);
        width(1.5);
        let (computed, poor, none) = (peak.upper - peak.lower, width(0.7), width(0.0));
        assert!(
            1.2 * computed < poor && 1.5 * poor < none,
            "{computed} {poor} {none}"
        );
        for bad in [vec![], vec![f64::NAN; field.len()]] {
            assert!(bound_peak_temperature(cx, problem, &[], &bad, config).is_err());
        }
        // Heat made inside the plate can peak away from the skin.
        let inside = ScalarField::Uniform(1e5);
        assert!(matches!(
            bound_peak_temperature(
                cx,
                ConductionProblem {
                    source: &inside,
                    ..problem
                },
                &[],
                &field,
                config
            ),
            Err(PeakError::Verification(TetError::Unsupported(_)))
        ));
    });
}

#[test]
fn a_range_that_leaves_the_material_data_is_not_a_result() {
    with_cx(|cx| {
        let source = ScalarField::Uniform(0.0);
        let (mesh, boundary) = plate(2);
        let declared = |low: f64, high: f64| {
            ConductivityModel::isotropic(
                ConductivityTable::declared_curve(vec![(low, 15.0), (high, 15.0)]).unwrap(),
            )
        };
        let broad = declared(250.0, 500.0);
        let problem = ConductionProblem {
            mesh: &mesh,
            boundary: &boundary,
            material: &broad,
            element_materials: None,
            source: &source,
        };
        let field = solve(cx, problem);
        let config = work(mesh.vertex_count());
        let peak = bound_peak_temperature(cx, problem, &[], &field, config).unwrap();
        // Data that end between the computed and the guaranteed maximum.
        let narrow = declared(250.0, 0.5 * (peak.limit.candidate_max + peak.limit.upper));
        assert!(matches!(
            bound_peak_temperature(
                cx,
                ConductionProblem {
                    material: &narrow,
                    ..problem
                },
                &[],
                &field,
                config
            ),
            Err(PeakError::Verification(TetError::Unsupported(_)))
        ));
    });
}

/// Conductivity of 15 W/(m K) at the air's temperature that changes by `slope`
/// of that per kelvin, from data between 250 K and `top`.
fn varying(slope: f64, top: f64) -> ConductivityModel {
    let at = |t: f64| (t, 15.0 * (1.0 + slope * (t - AIR)));
    ConductivityModel::isotropic(
        ConductivityTable::declared_curve(vec![at(250.0), at(top)]).unwrap(),
    )
}

#[test]
fn g1_a_conductivity_that_varies_with_temperature_keeps_the_hottest_point_in_the_range() {
    with_cx(|cx| {
        let source = ScalarField::Uniform(0.0);
        let bound = |part: f64, n: usize, material: &ConductivityModel| {
            let (mesh, boundary) = heated_plate(n, part);
            let problem = ConductionProblem {
                mesh: &mesh,
                boundary: &boundary,
                material,
                element_materials: None,
                source: &source,
            };
            let field = solve(cx, problem);
            let hottest = field.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let peak = bound_peak_temperature(cx, problem, &[], &field, work(mesh.vertex_count()));
            (hottest, peak)
        };
        let constant = ConductivityModel::isotropic_declared(15.0).unwrap();
        for slope in [0.003, -0.003] {
            let material = varying(slope, 400.0);
            // Heated all over the underside, no temperature varies along the plate. The cooled side
            // is 2e4 / 500 = 40 K above the air, and with k = 15 (1 + slope u), u over the air,
            // int k du = 2e4 * 0.006 = 120 W/m gives the heated side.
            let half = 0.5 * slope;
            let right = 40.0 + half * 40.0 * 40.0 + 120.0 / 15.0;
            let exact = AIR + ((1.0 + 4.0 * half * right).sqrt() - 1.0) / (2.0 * half);
            // Heated over a quarter: there is only a finer mesh to compare with.
            let (fine, _) = bound(0.006, 6, &material);
            for (part, truth) in [(0.012, exact), (0.006, fine)] {
                let (_, peak) = bound(part, 2, &material);
                let peak = peak.unwrap();
                let limit = &peak.limit;
                assert!(
                    limit.lower < truth && truth < limit.upper,
                    "{part} {slope}: {truth} {limit:?}"
                );
                // The transform did something, and enclosed no change at the anchor.
                let varying = peak.varying.unwrap();
                assert!(varying.shift[0] <= 0.0 && 0.0 <= varying.shift[1]);
                assert!(varying.shift[1] - varying.shift[0] > 0.1, "{varying:?}");
                // It costs little: a constant conductivity has about the same range here. The
                // shift, 0.5 slope / k(anchor) times the square of the distance to the anchor,
                // stays below 3 K.
                let (_, plain) = bound(part, 2, &constant);
                let plain = plain.unwrap();
                assert!(plain.varying.is_none());
                assert!(
                    limit.upper - limit.lower < 1.5 * (plain.limit.upper - plain.limit.lower) + 3.0,
                    "{part} {slope}: {limit:?} {:?}",
                    plain.limit
                );
            }
        }
    });
}

#[test]
fn g0_a_varying_conductivity_is_refused_where_the_transform_does_not_hold() {
    with_cx(|cx| {
        let source = ScalarField::Uniform(0.0);
        let (mesh, boundary) = plate(2);
        let material = varying(0.003, 400.0);
        let problem = ConductionProblem {
            mesh: &mesh,
            boundary: &boundary,
            material: &material,
            element_materials: None,
            source: &source,
        };
        let field = solve(cx, problem);
        let config = work(mesh.vertex_count());
        let refused = |problem: ConductionProblem<'_>| {
            matches!(
                bound_peak_temperature(cx, problem, &[], &field, config),
                Err(PeakError::Verification(TetError::Unsupported(_)))
            )
        };
        let peak = bound_peak_temperature(cx, problem, &[], &field, config).unwrap();
        let limit = &peak.limit;
        // The same law up to a temperature between the computed and the proven maximum.
        let narrow = varying(0.003, 0.5 * (limit.candidate_max + limit.upper));
        assert!(refused(ConductionProblem {
            material: &narrow,
            ..problem
        }));
        // Beside another material the transformed temperature would jump.
        let labels = |second: ConductivityModel| {
            let models = BTreeMap::from([
                (MaterialId(0), varying(0.003, 400.0)),
                (MaterialId(1), second),
            ]);
            let of_element = (0..mesh.element_count())
                .map(|e| MaterialId(u32::from(e % 2 == 1)))
                .collect();
            ElementMaterials::new(MaterialTable::new(models).unwrap(), of_element).unwrap()
        };
        let other = labels(ConductivityModel::isotropic_declared(15.0).unwrap());
        assert!(refused(ConductionProblem {
            element_materials: Some(&other),
            ..problem
        }));
        // Two names for one law are one material.
        let same = labels(varying(0.003, 400.0));
        let again = bound_peak_temperature(
            cx,
            ConductionProblem {
                element_materials: Some(&same),
                ..problem
            },
            &[],
            &field,
            config,
        )
        .unwrap();
        assert_eq!(
            (again.limit.lower, again.limit.upper),
            (limit.lower, limit.upper)
        );
    });
}

#[test]
fn g0_air_that_may_be_warmer_or_colder_moves_the_range_by_as_much() {
    with_cx(|cx| {
        let source = ScalarField::Uniform(0.0);
        let (mesh, boundary) = plate(2);
        let constant = ConductivityModel::isotropic_declared(15.0).unwrap();
        // With a varying conductivity the transform's own shift moves a little too.
        for (material, close) in [(&constant, 1e-6), (&varying(0.003, 400.0), 0.25)] {
            let problem = ConductionProblem {
                mesh: &mesh,
                boundary: &boundary,
                material,
                element_materials: None,
                source: &source,
            };
            let field = solve(cx, problem);
            let range = |error: [f64; 2]| {
                let mut config = work(mesh.vertex_count());
                config.surroundings_error = error;
                bound_peak_temperature(cx, problem, &[], &field, config)
            };
            let exact = range([0.0, 0.0]).unwrap().limit;
            let wider = range([-2.0, 1.0]).unwrap().limit;
            assert!((wider.upper - exact.upper - 1.0).abs() < close, "{wider:?}");
            assert!((exact.lower - wider.lower - 2.0).abs() < close, "{wider:?}");
            assert!(
                (exact.coldest - wider.coldest - 2.0).abs() < 1e-9,
                "{wider:?}"
            );
            for bad in [
                [0.5, 1.0],
                [-1.0, -0.5],
                [f64::NAN, 0.0],
                [0.0, f64::INFINITY],
            ] {
                assert!(matches!(
                    range(bad),
                    Err(PeakError::Verification(TetError::Invalid(_)))
                ));
            }
        }
    });
}
