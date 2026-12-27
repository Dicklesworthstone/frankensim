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
    ConductionMesh, ConductionProblem, ConductivityModel, ConductivityTable, ScalarField,
    SolveConfig, ThermalBc, ThermalBoundary, ThermalBoundaryBuilder,
};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};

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
    let (complex, points) = box_grid([2 * n, 2 * n, n], [0.012, 0.012, 0.006]);
    let mesh = ConductionMesh::new(complex, points).unwrap();
    let boundary = ThermalBoundaryBuilder::new(&mesh)
        .region(
            "heated",
            |f| on_box_face(f.centroid[2], 0.0) && f.centroid[0] < 0.006 && f.centroid[1] < 0.006,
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
