//! Mixed steady-Stokes boundaries: physical traction, pressure datum and flux.

use fs_flux::{
    FluxParams, FluxSystem, StokesBoundary, StokesBoundaryError, StokesPressureReference, TriMesh,
};
use fs_solid::Mesh2;
use std::cell::Cell;

#[path = "stokes_boundary/flow_control.rs"]
mod flow_control;
#[path = "stokes_boundary/navier_stokes.rs"]
mod navier_stokes;
#[path = "stokes_boundary/power.rs"]
mod power;
#[path = "stokes_boundary/reaction.rs"]
mod reaction;
#[path = "stokes_boundary/transient.rs"]
mod transient;
#[path = "stokes_boundary/thermal_dilation.rs"]
mod thermal_dilation;

fn velocity_boundaries<'a>(
    mesh: &TriMesh,
    value: &'a dyn Fn([f64; 2]) -> [f64; 2],
) -> Vec<StokesBoundary<'a>> {
    mesh.edges
        .iter()
        .enumerate()
        .filter(|(edge, _)| mesh.is_boundary(*edge))
        .map(|(edge, _)| StokesBoundary::Velocity { edge, value })
        .collect()
}

fn separate_domains() -> TriMesh {
    let mut mesh = Mesh2::triangles(1.0, 1.0, 2, 2);
    let second = Mesh2::triangles(1.0, 1.0, 2, 2);
    let offset = mesh.nodes.len();
    mesh.nodes
        .extend(second.nodes.iter().map(|p| [p[0] + 3.0, p[1]]));
    mesh.elems.extend(
        second
            .elems
            .iter()
            .map(|e| e.iter().map(|i| i + offset).collect()),
    );
    TriMesh::from_mesh2(&mesh)
}

/// The original RHS norm alone cannot detect a pressure gradient lost when a
/// large datum is restored. This minimal velocity/pressure system has the exact
/// equations u-p0+p1=epsilon, p0=P, u=0, hence p1-p0=epsilon. All unused velocity
/// moments are fixed to zero. Both pressures belong to the SAME fluid component.
#[test]
fn linear_pressure_restoration_refuses_an_unrepresentable_gradient() {
    let mesh = TriMesh::from_mesh2(&Mesh2::triangles(1.0, 1.0, 1, 1));
    let system = FluxSystem::new(&mesh);
    assert_eq!(system.pressure_component_count(), 1);
    assert_eq!(system.n - system.n_u, 2);
    let p0 = system.n_u;
    let p1 = p0 + 1;
    let mut matrix = fs_sparse::Coo::new(system.n, system.n);
    for row in 0..system.n_u {
        matrix.push(row, row, 1.0);
    }
    matrix.push(0, p0, -1.0);
    matrix.push(0, p1, 1.0);
    matrix.push(p0, p0, 1.0);
    matrix.push(p1, 0, 1.0);
    let matrix = matrix.assemble();
    let params = FluxParams {
        tol: 1e-11,
        ..FluxParams::default()
    };
    for datum in [0.0, 134_217_728.0] {
        for gradient in [0.125, 1e-10] {
            let mut rhs = vec![0.0; system.n];
            rhs[0] = gradient;
            rhs[p0] = datum;
            for (solver, solution) in [
                ("dense", system.solve_linear(&matrix, &rhs, params)),
                ("sparse", system.solve_sparse(&matrix, &rhs, params)),
            ] {
                assert!(
                    solution.rel_residual < params.tol,
                    "{solver}: the large original load hides this gradient defect"
                );
                let returned_gradient = solution.x[p1] - solution.x[p0];
                if datum == 0.0 || gradient == 0.125 {
                    assert!(
                        solution.converged(params.tol),
                        "{solver}: representable pressure gradient must converge"
                    );
                    assert!((returned_gradient - gradient).abs() <= params.tol * gradient);
                    if datum == 0.0 && solver == "dense" {
                        assert_eq!(
                            solution.x[p1].to_bits(),
                            gradient.to_bits(),
                            "zero-origin dense arithmetic preserves the exact pressure difference"
                        );
                    }
                } else {
                    assert_eq!(
                        returned_gradient, 0.0,
                        "{solver}: this gradient is below the datum's ulp"
                    );
                    assert!(
                        !solution.converged(params.tol),
                        "{solver}: an internally resolved gradient must not certify a rounded-away returned gradient"
                    );
                    assert!(solution.scaled_rel_residual > 0.5);
                }
            }
        }
    }
}

/// Pure constant-pressure traction rest on a slanted boundary (including
/// irrational edge length sqrt(2)) has zero physical driving load beneath its
/// datum; both dense and sparse solves must accept exact rest rather than
/// dividing assembly cancellation roundoff by itself.
#[test]
fn pure_hydrostatic_traction_rest_converges_in_dense_and_sparse_routes() {
    let mesh = TriMesh::from_mesh2(&Mesh2 {
        nodes: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        elems: vec![vec![0, 1, 2]],
        patches: Vec::new(),
    });
    let system = FluxSystem::new(&mesh);
    let params = FluxParams::default();
    let zero = |_: [f64; 2]| [0.0; 2];
    let datum = 7.0_f64;
    let traction = |_: [f64; 2], n: [f64; 2]| [-datum * n[0], -datum * n[1]];
    let boundaries: Vec<_> = mesh
        .edges
        .iter()
        .enumerate()
        .map(|(edge, geom)| {
            if geom.normal[0] > 0.5 && geom.normal[1] > 0.5 {
                StokesBoundary::TotalTraction {
                    edge,
                    value: &traction,
                }
            } else {
                StokesBoundary::Velocity { edge, value: &zero }
            }
        })
        .collect();
    let assembly = system
        .assemble_stokes_mixed(params, &zero, &boundaries)
        .unwrap();
    for (solver, solution) in [
        (
            "dense",
            system.solve_linear(assembly.matrix(), assembly.rhs(), params),
        ),
        (
            "sparse",
            system.solve_sparse(assembly.matrix(), assembly.rhs(), params),
        ),
    ] {
        assert!(
            solution.converged(params.tol),
            "{solver}: pure rest failed: rel={:e}, scaled={:e}",
            solution.rel_residual,
            solution.scaled_rel_residual
        );
        assert!(
            solution.x[..system.n_u].iter().all(|u| u.abs() < 1e-13),
            "{solver}: nonzero velocity in pure rest"
        );
        assert!(
            (solution.x[system.n_u] - datum).abs() < 1e-13,
            "{solver}: lost pressure datum"
        );
    }
}

/// Adding a constant to mechanical pressure changes the natural traction, but
/// cannot change this exact affine shear flow or its zero divergence. The
/// ambient load is deliberately much larger than the driving viscous load.
#[test]
fn sparse_weak_flow_is_resolved_beneath_large_traction_pressure() {
    let mesh = TriMesh::from_mesh2(&Mesh2::triangles(1.0, 1.0, 4, 4));
    let system = FluxSystem::new(&mesh);
    let params = FluxParams {
        nu: 0.7,
        tol: 1e-6,
        max_iters: 1200,
        ..FluxParams::default()
    };
    let amplitude = 1e-4;
    let velocity = |point: [f64; 2]| [amplitude * (0.2 + 1.3 * point[1]), 0.0];
    let zero = |_: [f64; 2]| [0.0; 2];
    for datum in [0.0_f64, 65_536.0] {
        // Keep the requested accuracy above the absolute pressure quantum:
        // at this datum ulp(p) is about 1.5e-11, below tol * nu * amplitude.
        // The separate gradient test deliberately crosses that limit and must
        // refuse; this positive flow fixture must remain representable.
        let pressure_ulp = f64::from_bits(datum.to_bits() + 1) - datum;
        assert!(pressure_ulp < params.tol * params.nu * amplitude);
        let traction = |_: [f64; 2], normal: [f64; 2]| {
            let shear = params.nu * amplitude * 1.3;
            [
                shear * normal[1] - datum * normal[0],
                shear * normal[0] - datum * normal[1],
            ]
        };
        let boundaries: Vec<_> = (0..mesh.edges.len())
            .filter(|&edge| mesh.is_boundary(edge))
            .map(|edge| {
                if mesh.edges[edge].normal[0] < -0.5 {
                    StokesBoundary::Velocity {
                        edge,
                        value: &velocity,
                    }
                } else {
                    StokesBoundary::TotalTraction {
                        edge,
                        value: &traction,
                    }
                }
            })
            .collect();
        let assembly = system
            .assemble_stokes_mixed(params, &zero, &boundaries)
            .unwrap();
        let solution = system.solve_sparse(assembly.matrix(), assembly.rhs(), params);
        assert!(
            solution.converged(params.tol),
            "datum={datum}, iterations={}, original={}, translated/scaled={}",
            solution.iters,
            solution.rel_residual,
            solution.scaled_rel_residual
        );
        let (error, divergence) = system.velocity_error(&solution.x, &velocity);
        // Large-datum boundary assembly still has finite f64 precision; this
        // bound is on physical flow, not on a residual divided by ambient p.
        assert!(
            error < 2e-8 && divergence < 2e-8,
            "datum={datum}, velocity error={error}, divergence={divergence}"
        );
        for &pressure in &solution.x[system.n_u..] {
            assert!(
                (pressure - datum).abs() < 2e-6,
                "physical traction pressure was not restored: {pressure} vs {datum}"
            );
        }
    }
}

/// An open component's ambient pressure cannot set the stopping scale of a
/// disconnected sealed component, whose own pressure gauge remains pinned.
#[test]
fn sparse_large_traction_datum_does_not_hide_disconnected_hydrostatic_balance() {
    let mesh = separate_domains();
    let system = FluxSystem::new(&mesh);
    let params = FluxParams {
        tol: 1e-9,
        max_iters: 1200,
        ..FluxParams::default()
    };
    let zero = |_: [f64; 2]| [0.0; 2];
    let force = |point: [f64; 2]| {
        if point[0] < 2.0 {
            [2.0, -3.0]
        } else {
            [0.0; 2]
        }
    };
    let datum = 65_536.0;
    let traction = |_: [f64; 2], normal: [f64; 2]| normal.map(|n| -datum * n);
    let boundaries: Vec<_> = (0..mesh.edges.len())
        .filter(|&edge| mesh.is_boundary(edge))
        .map(|edge| {
            if mesh.edges[edge].mid[0] < 2.0 || mesh.edges[edge].normal[0] < -0.5 {
                StokesBoundary::Velocity { edge, value: &zero }
            } else {
                StokesBoundary::TotalTraction {
                    edge,
                    value: &traction,
                }
            }
        })
        .collect();
    let assembly = system
        .assemble_stokes_mixed(params, &force, &boundaries)
        .unwrap();
    let solution = system.solve_sparse(assembly.matrix(), assembly.rhs(), params);
    assert!(solution.converged(params.tol));
    let (error, divergence) = system.velocity_error(&solution.x, &zero);
    assert!(error < 2e-8 && divergence < 2e-8, "{error}, {divergence}");
    let mean_zero = system.pressure(&solution.x);
    for (cell, point) in mesh.centroids.iter().enumerate() {
        if system.pressure_components()[cell] == 0 {
            let exact = 2.0 * (point[0] - 0.5) - 3.0 * (point[1] - 0.5);
            assert!((mean_zero[cell] - exact).abs() < 2e-7);
        } else {
            assert!((solution.x[system.n_u + cell] - datum).abs() < 2e-6);
        }
    }
}

/// G1: two independent hydrostatic-gradient equilibria need two independent
/// pressure gauges. Exact affine pressure is represented by its cell averages.
#[test]
fn disconnected_closed_domains_balance_independent_pressure_gradients() {
    let mesh = separate_domains();
    let system = FluxSystem::new(&mesh);
    assert_eq!(system.pressure_component_count(), 2);
    let params = FluxParams::default();
    let force = |p: [f64; 2]| if p[0] < 2.0 { [2.0, -3.0] } else { [-4.0, 1.0] };
    let zero = |_: [f64; 2]| [0.0; 2];
    let boundaries = velocity_boundaries(&mesh, &zero);
    let assembled = system
        .assemble_stokes_mixed(params, &force, &boundaries)
        .unwrap();
    let solution = assembled.solve().unwrap();
    let (velocity_error, divergence) = system.velocity_error(&solution.field.x, &zero);
    assert!(velocity_error < 1e-12 && divergence < 1e-12);
    let mut means = [0.0; 2];
    for (cell, &component) in system.pressure_components().iter().enumerate() {
        let p = mesh.centroids[cell];
        let gradient = force(p);
        let center_x = if component == 0 { 0.5 } else { 3.5 };
        let exact = gradient[0] * (p[0] - center_x) + gradient[1] * (p[1] - 0.5);
        assert!((solution.pressure[cell] - exact).abs() < 2e-11);
        means[component] += mesh.areas[cell] * solution.pressure[cell];
        assert_eq!(
            solution.pressure_reference_per_cell[cell],
            StokesPressureReference::MeanZero
        );
    }
    assert!(means.iter().all(|value| value.abs() < 1e-13));

    // The legacy assembly and sparse solver consume the same component pins.
    let (matrix, rhs) =
        system.assemble_variable_viscosity(params, &|_, _| params.nu, &force, &zero, None);
    let sparse = system.solve_sparse(&matrix, &rhs, params);
    assert!(sparse.converged(params.tol));
    for (actual, expected) in system.pressure(&sparse.x).iter().zip(&solution.pressure) {
        assert!((actual - expected).abs() < 2e-9);
    }
}

/// G3: an open chamber owns its traction datum; its pressure offset cannot
/// ground or move a disconnected sealed chamber.
#[test]
fn disconnected_open_and_closed_domains_retain_local_pressure_datums() {
    let mesh = separate_domains();
    let system = FluxSystem::new(&mesh);
    let params = FluxParams {
        nu: 0.7,
        ..FluxParams::default()
    };
    let velocity = |p: [f64; 2]| {
        if p[0] < 2.0 {
            [0.0; 2]
        } else {
            [0.2 + 1.3 * p[1], 0.0]
        }
    };
    let force = |p: [f64; 2]| if p[0] < 2.0 { [2.0, -3.0] } else { [0.0; 2] };
    let mut previous: Option<Vec<f64>> = None;
    for pressure in [7.0, 32.0] {
        let traction = |_: [f64; 2], n: [f64; 2]| {
            let shear = params.nu * 1.3;
            [
                -pressure * n[0] + shear * n[1],
                shear * n[0] - pressure * n[1],
            ]
        };
        let boundaries: Vec<_> = mesh
            .edges
            .iter()
            .enumerate()
            .filter(|(edge, _)| mesh.is_boundary(*edge))
            .map(|(edge, geometry)| {
                if geometry.mid[0] < 2.0 || geometry.normal[0] < -0.5 {
                    StokesBoundary::Velocity {
                        edge,
                        value: &velocity,
                    }
                } else {
                    StokesBoundary::TotalTraction {
                        edge,
                        value: &traction,
                    }
                }
            })
            .collect();
        let assembly = system
            .assemble_stokes_mixed(params, &force, &boundaries)
            .unwrap();
        assert_eq!(
            assembly.pressure_reference(),
            StokesPressureReference::Componentwise
        );
        let solution = assembly.solve().unwrap();
        let (error, divergence) = system.velocity_error(&solution.field.x, &velocity);
        assert!(error < 1e-11 && divergence < 1e-11);
        for (cell, &component) in system.pressure_components().iter().enumerate() {
            let (expected, reference) = if component == 0 {
                let p = mesh.centroids[cell];
                (
                    2.0 * (p[0] - 0.5) - 3.0 * (p[1] - 0.5),
                    StokesPressureReference::MeanZero,
                )
            } else {
                (pressure, StokesPressureReference::TractionDatum)
            };
            assert!((solution.pressure[cell] - expected).abs() < 2e-10);
            assert_eq!(assembly.pressure_reference_at(cell), Some(reference));
            assert_eq!(solution.pressure_reference_per_cell[cell], reference);
        }
        if let Some(old) = &previous {
            assert!(
                old.iter()
                    .zip(&solution.field.x[..system.n_u])
                    .all(|(a, b)| (a - b).abs() < 1e-11)
            );
        }
        previous = Some(solution.field.x[..system.n_u].to_vec());
    }
}

/// G0: opposite leaks in disconnected chambers cannot cancel, and an open
/// boundary in the other chamber cannot repair a sealed chamber's leak.
#[test]
fn disconnected_pressure_pins_require_local_flux_compatibility() {
    let mesh = separate_domains();
    let system = FluxSystem::new(&mesh);
    let params = FluxParams::default();
    let incompatible = |p: [f64; 2]| {
        if p[0] < 2.0 {
            [p[0], 0.0]
        } else {
            [3.0 - p[0], 0.0]
        }
    };
    let traction = |_: [f64; 2], _: [f64; 2]| [0.0; 2];
    for open_second in [false, true] {
        let boundaries: Vec<_> = mesh
            .edges
            .iter()
            .enumerate()
            .filter(|(edge, _)| mesh.is_boundary(*edge))
            .map(|(edge, geometry)| {
                if open_second && geometry.mid[0] > 3.5 {
                    StokesBoundary::TotalTraction {
                        edge,
                        value: &traction,
                    }
                } else {
                    StokesBoundary::Velocity {
                        edge,
                        value: &incompatible,
                    }
                }
            })
            .collect();
        assert!(matches!(
            system.assemble_stokes_mixed(params, &|_| [0.0; 2], &boundaries),
            Err(StokesBoundaryError::IncompatibleFlux { component: 0, net_flux, .. })
                if (net_flux - 1.0).abs() < 1e-13
        ));
    }
    let previous = vec![0.0; system.n_u];
    let result = system.bdf1_rheology_step(
        params,
        &|_, _, _| 1.0,
        &|_| [0.0; 2],
        &incompatible,
        &previous,
        0.1,
        4,
        1e-8,
    );
    assert!(matches!(
        result,
        Err(fs_flux::FluxRheologyError::IncompatibleBoundaryFlux { component: 0, .. })
    ));
}

/// G3: the original transposed operator includes every pressure gauge. A
/// local pressure-difference sensitivity agrees with independently re-solved
/// load perturbations and does not couple the two disconnected domains.
#[test]
fn disconnected_pressure_adjoint_matches_independent_load_perturbations() {
    let mesh = separate_domains();
    let system = FluxSystem::new(&mesh);
    let params = FluxParams::default();
    let zero = |_: [f64; 2]| [0.0; 2];
    let assemble = |scale: f64| {
        system.assemble_variable_viscosity(
            params,
            &|_, _| 1.0,
            &|p| {
                if p[0] < 2.0 {
                    [2.0 * scale, -3.0 * scale]
                } else {
                    [-4.0, 1.0]
                }
            },
            &zero,
            None,
        )
    };
    let (matrix, rhs) = assemble(1.0);
    let mut objective = vec![0.0; system.n];
    objective[system.n_u] = -1.0;
    objective[system.n_u + 1] = 1.0;
    let adjoint = system
        .solve_adjoint_checked(&matrix, &objective, params)
        .unwrap();
    let h = 1e-4;
    let (plus_a, plus_b) = assemble(1.0 + h);
    let (minus_a, minus_b) = assemble(1.0 - h);
    let plus = system.solve_linear(&plus_a, &plus_b, params);
    let minus = system.solve_linear(&minus_a, &minus_b, params);
    let finite_difference = ((plus.x[system.n_u + 1] - plus.x[system.n_u])
        - (minus.x[system.n_u + 1] - minus.x[system.n_u]))
        / (2.0 * h);
    let sensitivity: f64 = adjoint
        .multipliers
        .iter()
        .zip(plus_b.iter().zip(&minus_b))
        .map(|(lambda, (plus, minus))| lambda * (plus - minus) / (2.0 * h))
        .sum();
    assert!((sensitivity - finite_difference).abs() < 1e-9);
    let exact = 2.0 * (mesh.centroids[1][0] - mesh.centroids[0][0])
        - 3.0 * (mesh.centroids[1][1] - mesh.centroids[0][1]);
    assert!((sensitivity - exact).abs() < 1e-9);
    assert!(
        system
            .solve_linear(&matrix, &rhs, params)
            .converged(params.tol)
    );
}

/// Independent fully developed solution: u=y(1-y), p=5.3-0.8x,
/// nu=0.4 on [0,2]x[0,1], hence -nu*u''+p'=0 and Q=1/6.
/// The end's TOTAL stress includes its tangential viscous traction.
#[test]
fn pressure_driven_channel_refines_and_conserves_mass() {
    let mut errors = Vec::new();
    for n in [3, 6] {
        let mesh = TriMesh::from_mesh2(&Mesh2::triangles(2.0, 1.0, 2 * n, n));
        let system = FluxSystem::new(&mesh);
        let params = FluxParams {
            nu: 0.4,
            ..FluxParams::default()
        };
        let wall = |_: [f64; 2]| [0.0; 2];
        let traction = |x: [f64; 2], normal: [f64; 2]| {
            let pressure = 5.3 - 0.8 * x[0];
            let shear = 0.4 * (1.0 - 2.0 * x[1]);
            [
                -pressure * normal[0] + shear * normal[1],
                shear * normal[0] - pressure * normal[1],
            ]
        };
        let boundaries: Vec<_> = mesh
            .edges
            .iter()
            .enumerate()
            .filter(|(edge, _)| mesh.is_boundary(*edge))
            .map(|(edge, geometry)| {
                if geometry.normal[0].abs() > 0.5 {
                    StokesBoundary::TotalTraction {
                        edge,
                        value: &traction,
                    }
                } else {
                    StokesBoundary::Velocity { edge, value: &wall }
                }
            })
            .collect();
        let assembly = system
            .assemble_stokes_mixed(params, &|_| [0.0; 2], &boundaries)
            .expect("admit pressure-driven channel");
        let solution = assembly.solve().expect("solve pressure-driven channel");
        assert_eq!(
            solution.pressure_reference,
            StokesPressureReference::TractionDatum
        );
        let (error, divergence) =
            system.velocity_error(&solution.field.x, &|x| [x[1] * (1.0 - x[1]), 0.0]);
        assert!(divergence < 2e-10, "n={n}, divergence={divergence:e}");
        assert!(solution.field.rel_residual <= params.tol);
        let mut inward = 0.0;
        let mut outward = 0.0;
        for (edge, geometry) in mesh.edges.iter().enumerate() {
            if !mesh.is_boundary(edge) {
                continue;
            }
            let flux = geometry.len * solution.field.x[2 * edge];
            if geometry.normal[0] < -0.5 {
                inward -= flux;
            } else if geometry.normal[0] > 0.5 {
                outward += flux;
            }
        }
        assert!((inward - outward).abs() < 2e-11);
        if n == 6 {
            assert!(error < 0.02, "channel velocity L2={error:e}");
            assert!((outward - 1.0 / 6.0).abs() < 0.008, "outlet Q={outward:e}");
            let mean = solution
                .pressure
                .iter()
                .zip(&mesh.areas)
                .map(|(pressure, area)| pressure * area)
                .sum::<f64>()
                / mesh.areas.iter().sum::<f64>();
            assert!((mean - 4.5).abs() < 0.05, "pressure datum mean={mean}");
        }
        errors.push(error);
    }
    assert!(errors[0] / errors[1] > 2.5, "channel errors={errors:?}");
}

/// One velocity edge family anchors affine shear; every other edge carries
/// the exact total stress. A pressure shift must change traction by -dp*n
/// while leaving the velocity and per-cell continuity unchanged.
#[test]
fn mixed_affine_traction_patch_retains_pressure_datum_and_shift() {
    let mesh = TriMesh::from_mesh2(&Mesh2::triangles(1.0, 1.0, 3, 3));
    let system = FluxSystem::new(&mesh);
    let params = FluxParams {
        nu: 0.7,
        ..FluxParams::default()
    };
    let velocity = |x: [f64; 2]| [0.2 + 1.3 * x[1], 0.0];
    let mut previous: Option<Vec<f64>> = None;
    for pressure in [7.0, 32.0] {
        let traction = |_: [f64; 2], normal: [f64; 2]| {
            let shear = params.nu * 1.3;
            [
                -pressure * normal[0] + shear * normal[1],
                shear * normal[0] - pressure * normal[1],
            ]
        };
        let boundaries: Vec<_> = mesh
            .edges
            .iter()
            .enumerate()
            .filter(|(edge, _)| mesh.is_boundary(*edge))
            .map(|(edge, geometry)| {
                if geometry.normal[0] < -0.5 {
                    StokesBoundary::Velocity {
                        edge,
                        value: &velocity,
                    }
                } else {
                    StokesBoundary::TotalTraction {
                        edge,
                        value: &traction,
                    }
                }
            })
            .collect();
        let solution = system
            .assemble_stokes_mixed(params, &|_| [0.0; 2], &boundaries)
            .expect("admit mixed patch")
            .solve()
            .expect("solve mixed patch");
        let (error, divergence) = system.velocity_error(&solution.field.x, &velocity);
        assert!(
            error < 5e-11 && divergence < 5e-11,
            "error={error:e}, div={divergence:e}"
        );
        assert!(
            solution
                .pressure
                .iter()
                .all(|value| (value - pressure).abs() < 5e-10)
        );
        assert_eq!(
            solution.pressure_reference,
            StokesPressureReference::TractionDatum
        );
        if let Some(old) = previous.as_ref() {
            assert!(
                old.iter()
                    .zip(&solution.field.x[..system.n_u])
                    .all(|(a, b)| (a - b).abs() < 5e-11)
            );
        }
        previous = Some(solution.field.x[..system.n_u].to_vec());
    }
}

/// New all-velocity admission delegates to the same symmetric-stress kernel;
/// it cannot perturb the established matrix, force or accepted solution.
#[test]
fn all_velocity_partition_preserves_existing_operator_bits() {
    let mesh = TriMesh::from_mesh2(&Mesh2::triangles(1.0, 1.0, 2, 2));
    let system = FluxSystem::new(&mesh);
    let params = FluxParams {
        nu: 0.37,
        ..FluxParams::default()
    };
    let velocity = |x: [f64; 2]| [0.3 - x[1], x[0] - 0.2];
    let force = |x: [f64; 2]| [x[0] - 0.4, -2.0 * x[1]];
    let boundaries = velocity_boundaries(&mesh, &velocity);
    let (matrix, rhs) =
        system.assemble_variable_viscosity(params, &|_, _| params.nu, &force, &velocity, None);
    let mixed = system
        .assemble_stokes_mixed(params, &force, &boundaries)
        .expect("compatible prescribed velocities");
    assert_eq!(
        mixed.pressure_reference(),
        StokesPressureReference::MeanZero
    );
    for row in 0..matrix.nrows() {
        let (old_columns, old_values) = matrix.row(row);
        let (new_columns, new_values) = mixed.matrix().row(row);
        assert_eq!(old_columns, new_columns);
        assert_eq!(
            old_values.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            new_values.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        );
    }
    assert_eq!(
        rhs.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        mixed.rhs().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
    );
    let old = system.solve_linear(&matrix, &rhs, params);
    let new = mixed.solve().expect("compatible all-velocity solve");
    assert_eq!(
        old.x.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        new.field.x.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
    );
    assert_eq!(new.pressure, system.pressure(&old.x));
}

#[test]
fn boundary_ownership_and_closed_domain_flux_are_checked_before_solve() {
    let mesh = TriMesh::from_mesh2(&Mesh2::triangles(1.0, 1.0, 2, 2));
    let system = FluxSystem::new(&mesh);
    let params = FluxParams::default();
    let calls = Cell::new(0_usize);
    let velocity = |_: [f64; 2]| {
        calls.set(calls.get() + 1);
        [0.0; 2]
    };
    let boundaries = velocity_boundaries(&mesh, &velocity);
    let mut duplicate = boundaries.clone();
    duplicate.push(boundaries[0]);
    assert!(matches!(
        system.assemble_stokes_mixed(params, &|_| [0.0; 2], &duplicate),
        Err(StokesBoundaryError::DuplicateEdge { .. })
    ));
    assert!(matches!(
        system.assemble_stokes_mixed(params, &|_| [0.0; 2], &boundaries[1..]),
        Err(StokesBoundaryError::MissingEdge { .. })
    ));
    let interior = (0..mesh.edges.len())
        .find(|edge| !mesh.is_boundary(*edge))
        .unwrap();
    let mut wrong_owner = boundaries.clone();
    wrong_owner.push(StokesBoundary::Velocity {
        edge: interior,
        value: &velocity,
    });
    assert!(matches!(
        system.assemble_stokes_mixed(params, &|_| [0.0; 2], &wrong_owner),
        Err(StokesBoundaryError::InteriorEdge { .. })
    ));
    assert_eq!(
        calls.get(),
        0,
        "ownership must fail before callback evaluation"
    );

    let outward = |x: [f64; 2]| x;
    let incompatible = velocity_boundaries(&mesh, &outward);
    assert!(matches!(
        system.assemble_stokes_mixed(params, &|_| [0.0; 2], &incompatible),
        Err(StokesBoundaryError::IncompatibleFlux { .. })
    ));
    let zero_traction = |_: [f64; 2], _: [f64; 2]| [0.0; 2];
    let unanchored: Vec<_> = mesh
        .edges
        .iter()
        .enumerate()
        .filter(|(edge, _)| mesh.is_boundary(*edge))
        .map(|(edge, _)| StokesBoundary::TotalTraction {
            edge,
            value: &zero_traction,
        })
        .collect();
    assert!(matches!(
        system.assemble_stokes_mixed(params, &|_| [0.0; 2], &unanchored),
        Err(StokesBoundaryError::NoVelocityBoundary)
    ));
    assert!(matches!(
        system.assemble_stokes_mixed(params, &|_| [f64::NAN, 0.0], &boundaries),
        Err(StokesBoundaryError::NonFiniteForce)
    ));
}

/// A natural boundary removes the pressure pin. Above the dense cutoff the
/// block Schur solve must recover that physical datum, not a mean-zero shift.
#[test]
fn sparse_mixed_traction_retains_pressure_datum_and_short_budgets_refuse() {
    let mesh = TriMesh::from_mesh2(&Mesh2::triangles(1.0, 1.0, 16, 16));
    let system = FluxSystem::new(&mesh);
    assert!(system.n > 1500);
    let params = FluxParams {
        nu: 0.7,
        tol: 1e-13,
        max_iters: 4000,
        ..FluxParams::default()
    };
    let pressure = 7.0;
    let velocity = |x: [f64; 2]| [0.2 + 1.3 * x[1], 0.0];
    let traction = |_: [f64; 2], normal: [f64; 2]| {
        let shear = params.nu * 1.3;
        [
            -pressure * normal[0] + shear * normal[1],
            shear * normal[0] - pressure * normal[1],
        ]
    };
    let boundaries: Vec<_> = mesh
        .edges
        .iter()
        .enumerate()
        .filter(|(edge, _)| mesh.is_boundary(*edge))
        .map(|(edge, geometry)| {
            if geometry.normal[0] < -0.5 {
                StokesBoundary::Velocity {
                    edge,
                    value: &velocity,
                }
            } else {
                StokesBoundary::TotalTraction {
                    edge,
                    value: &traction,
                }
            }
        })
        .collect();
    let assembly = system
        .assemble_stokes_mixed(params, &|_| [0.0; 2], &boundaries)
        .unwrap();
    assert_eq!(
        assembly.pressure_reference(),
        StokesPressureReference::TractionDatum
    );
    let solution = assembly.solve().unwrap();
    let (error, divergence) = system.velocity_error(&solution.field.x, &velocity);
    let pressure_error = solution
        .pressure
        .iter()
        .fold(0.0_f64, |error, value| error.max((value - pressure).abs()));
    eprintln!(
        "sparse mixed Stokes: dofs={}, iterations={}, L2={error:e}, div={divergence:e}, pressure={pressure_error:e}, residual={:e}, scaled={:e}",
        system.n,
        solution.field.iters,
        solution.field.rel_residual,
        solution.field.scaled_rel_residual,
    );
    assert!(solution.field.iters > 0 && solution.field.iters <= params.max_iters);
    assert!(solution.field.converged(params.tol));
    assert!(error < 2e-10 && divergence < 2e-9);
    assert!(pressure_error < 2e-9);

    // A partial restart is admitted and bounded; it must not be rounded up
    // to an old 100-iteration cycle or published as a converged flow.
    let short = system
        .assemble_stokes_mixed(
            FluxParams {
                max_iters: 1,
                ..params
            },
            &|_| [0.0; 2],
            &boundaries,
        )
        .unwrap();
    assert!(matches!(
        short.solve(),
        Err(StokesBoundaryError::NotConverged {
            iterations,
            relative_residual,
            scaled_relative_residual,
        }) if iterations <= 1
            && (relative_residual > params.tol || scaled_relative_residual > params.tol)
    ));
}

/// A pressure gradient drives two aligned viscosity layers. Integrating
/// nu(y) u'(y) = C - G*y gives a continuous piecewise quadratic profile,
/// continuous shear stress, and an analytic volume flux. Both open ends
/// carry total stress; no inlet velocity supplies the answer.
#[test]
fn variable_viscosity_pressure_channel_refines_with_continuous_stress() {
    let height = 0.5;
    let lower_nu = 0.2;
    let upper_nu = 4.0;
    let gradient = 0.8;
    let stress_constant = gradient
        * (height * height / (2.0 * lower_nu) + (1.0 - height * height) / (2.0 * upper_nu))
        / (height / lower_nu + (1.0 - height) / upper_nu);
    let offset = (stress_constant * height - 0.5 * gradient * height * height)
        * (1.0 / lower_nu - 1.0 / upper_nu);
    let exact = |point: [f64; 2]| {
        let y = point[1];
        let primitive = stress_constant * y - 0.5 * gradient * y * y;
        [
            if y <= height {
                primitive / lower_nu
            } else {
                primitive / upper_nu + offset
            },
            0.0,
        ]
    };
    let exact_flux = (0.5 * stress_constant * height * height
        - gradient * height * height * height / 6.0)
        / lower_nu
        + (0.5 * stress_constant * (1.0 - height * height)
            - gradient * (1.0 - height * height * height) / 6.0)
            / upper_nu
        + offset * (1.0 - height);
    let mut errors = Vec::new();
    let mut pressure_errors = Vec::new();
    for n in [8, 16] {
        let mesh = TriMesh::from_mesh2(&Mesh2::triangles(2.0, 1.0, 2 * n, n));
        let system = FluxSystem::new(&mesh);
        let params = FluxParams {
            nu: f64::NAN,
            max_iters: 6000,
            ..FluxParams::default()
        };
        let viscosity = |cell: usize, _: [f64; 2]| {
            let y = mesh.tris[cell]
                .iter()
                .map(|&v| mesh.verts[v][1])
                .sum::<f64>()
                / 3.0;
            if y < height { lower_nu } else { upper_nu }
        };
        let wall = |_: [f64; 2]| [0.0; 2];
        let traction = |point: [f64; 2], normal: [f64; 2]| {
            let pressure = 5.3 - gradient * point[0];
            let shear = stress_constant - gradient * point[1];
            [
                -pressure * normal[0] + shear * normal[1],
                shear * normal[0] - pressure * normal[1],
            ]
        };
        let boundaries: Vec<_> = mesh
            .edges
            .iter()
            .enumerate()
            .filter(|(edge, _)| mesh.is_boundary(*edge))
            .map(|(edge, geometry)| {
                if geometry.normal[0].abs() > 0.5 {
                    StokesBoundary::TotalTraction {
                        edge,
                        value: &traction,
                    }
                } else {
                    StokesBoundary::Velocity { edge, value: &wall }
                }
            })
            .collect();
        let solution = system
            .assemble_stokes_mixed_variable_viscosity(
                params,
                &viscosity,
                &|_| [0.0; 2],
                &boundaries,
            )
            .unwrap()
            .solve()
            .unwrap();
        let (error, divergence) = system.velocity_error(&solution.field.x, &exact);
        assert!(solution.field.converged(params.tol));
        assert_eq!(
            solution.pressure_reference,
            StokesPressureReference::TractionDatum
        );
        assert!(divergence < 2e-10, "n={n}, div={divergence:e}");
        let mut inward = 0.0;
        let mut outward = 0.0;
        for (edge, geometry) in mesh.edges.iter().enumerate() {
            if !mesh.is_boundary(edge) {
                continue;
            }
            let flux = geometry.len * solution.field.x[2 * edge];
            if geometry.normal[0] < -0.5 {
                inward -= flux;
            } else if geometry.normal[0] > 0.5 {
                outward += flux;
            }
        }
        let pressure_mean = solution
            .pressure
            .iter()
            .zip(&mesh.areas)
            .map(|(p, area)| p * area)
            .sum::<f64>()
            / mesh.areas.iter().sum::<f64>();
        eprintln!(
            "layered pressure channel n={n}, dofs={}, iterations={}: L2={error:e}, div={divergence:e}, Q={outward:e}, exact Q={exact_flux:e}, mean p={pressure_mean:e}",
            system.n, solution.field.iters
        );
        assert!((inward - outward).abs() < 2e-11);
        pressure_errors.push((pressure_mean - 4.5).abs());
        if n == 16 {
            assert!(
                system.n > 1500,
                "fine channel exercises the sparse mixed solve"
            );
            assert!((pressure_mean - 4.5).abs() < 0.001);
            assert!(error < 0.003, "fine velocity error={error:e}");
            assert!(
                (outward / exact_flux - 1.0).abs() < 0.01,
                "fine flux={outward:e}"
            );
        } else {
            let frozen = system
                .assemble_stokes_mixed_variable_viscosity(
                    params,
                    &|_, _| lower_nu,
                    &|_| [0.0; 2],
                    &boundaries,
                )
                .unwrap()
                .solve()
                .unwrap();
            let frozen_error = system.velocity_error(&frozen.field.x, &exact).0;
            assert!(
                frozen_error > 5.0 * error,
                "a single reference viscosity must miss the layered flow"
            );
        }
        errors.push(error);
    }
    assert!(
        pressure_errors[1] < 0.5 * pressure_errors[0],
        "pressure datum error must decrease with spatial refinement: {pressure_errors:?}"
    );
    let refinement = errors[0] / errors[1];
    assert!(
        (3.48..4.60).contains(&refinement),
        "second-order layered channel errors={errors:?}, ratio={refinement}"
    );
}

/// The affine profile changes slope by 100:1 while its physical shear
/// traction is the same on both sides of the material interface. BDM1 can
/// represent this field exactly, exposing a wrong trace or averaging law.
#[test]
fn variable_viscosity_mixed_patch_preserves_one_sided_stress() {
    let mesh = TriMesh::from_mesh2(&Mesh2::triangles(1.0, 1.0, 4, 4));
    let system = FluxSystem::new(&mesh);
    let params = FluxParams {
        nu: f64::NAN,
        ..FluxParams::default()
    };
    let layer_nu: Vec<_> = mesh
        .tris
        .iter()
        .map(|tri| {
            let y = tri.iter().map(|&v| mesh.verts[v][1]).sum::<f64>() / 3.0;
            if y < 0.5 { 0.1 } else { 10.0 }
        })
        .collect();
    let lower_traces = Cell::new(0usize);
    let upper_traces = Cell::new(0usize);
    let viscosity = |cell: usize, point: [f64; 2]| {
        if (point[1] - 0.5).abs() < 1e-14 {
            let counter = if layer_nu[cell] < 1.0 {
                &lower_traces
            } else {
                &upper_traces
            };
            counter.set(counter.get() + 1);
        }
        layer_nu[cell]
    };
    let shear = 0.3;
    let pressure = 7.0;
    let velocity = |point: [f64; 2]| {
        let y = point[1];
        [
            0.2 + shear * (y.min(0.5) / 0.1 + (y - 0.5).max(0.0) / 10.0),
            0.0,
        ]
    };
    let traction = |_: [f64; 2], normal: [f64; 2]| {
        [
            -pressure * normal[0] + shear * normal[1],
            shear * normal[0] - pressure * normal[1],
        ]
    };
    let boundaries: Vec<_> = mesh
        .edges
        .iter()
        .enumerate()
        .filter(|(edge, _)| mesh.is_boundary(*edge))
        .map(|(edge, geometry)| {
            if geometry.normal[0] < -0.5 {
                StokesBoundary::Velocity {
                    edge,
                    value: &velocity,
                }
            } else {
                StokesBoundary::TotalTraction {
                    edge,
                    value: &traction,
                }
            }
        })
        .collect();
    let solution = system
        .assemble_stokes_mixed_variable_viscosity(params, &viscosity, &|_| [0.0; 2], &boundaries)
        .unwrap()
        .solve()
        .unwrap();
    assert!(lower_traces.get() > 0 && upper_traces.get() > 0);
    let (error, divergence) = system.velocity_error(&solution.field.x, &velocity);
    let mut stress_error = 0.0_f64;
    for (cell, nu) in layer_nu.iter().enumerate() {
        let mut shear_gradient = 0.0;
        for basis in 0..6 {
            let edge = mesh.tri_edges[cell][basis / 2].0;
            let dof = 2 * edge + basis % 2;
            let gradient = system.bases[cell].grad[basis];
            shear_gradient += solution.field.x[dof] * (gradient[0][1] + gradient[1][0]);
        }
        stress_error = stress_error.max((nu * shear_gradient - shear).abs());
    }
    let pressure_error = solution
        .pressure
        .iter()
        .fold(0.0_f64, |e, p| e.max((p - pressure).abs()));
    eprintln!(
        "layered mixed patch: L2={error:e}, div={divergence:e}, shear error={stress_error:e}, pressure error={pressure_error:e}"
    );
    assert!(error < 1e-10 && divergence < 1e-10);
    assert!(stress_error < 1e-9 && pressure_error < 1e-8);
}

#[test]
fn mixed_variable_constant_law_preserves_existing_operator_bits() {
    let mesh = TriMesh::from_mesh2(&Mesh2::triangles(1.0, 1.0, 2, 2));
    let system = FluxSystem::new(&mesh);
    let params = FluxParams {
        nu: 0.37,
        ..FluxParams::default()
    };
    let velocity = |point: [f64; 2]| [0.3 - point[1], point[0] - 0.2];
    let force = |point: [f64; 2]| [point[0] - 0.4, -2.0 * point[1]];
    let boundaries = velocity_boundaries(&mesh, &velocity);
    let constant = system
        .assemble_stokes_mixed(params, &force, &boundaries)
        .unwrap();
    let variable = system
        .assemble_stokes_mixed_variable_viscosity(
            FluxParams {
                nu: f64::NAN,
                ..params
            },
            &|_, _| params.nu,
            &force,
            &boundaries,
        )
        .unwrap();
    assert_eq!(constant.pressure_reference(), variable.pressure_reference());
    for row in 0..system.n {
        let (columns, values) = constant.matrix().row(row);
        let (other_columns, other_values) = variable.matrix().row(row);
        assert_eq!(columns, other_columns);
        assert!(
            values
                .iter()
                .zip(other_values)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    assert!(
        constant
            .rhs()
            .iter()
            .zip(variable.rhs())
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

#[test]
fn variable_viscosity_refuses_bad_samples_without_publishing_fallbacks() {
    let mesh = TriMesh::from_mesh2(&Mesh2::triangles(1.0, 1.0, 2, 2));
    let system = FluxSystem::new(&mesh);
    let params = FluxParams {
        nu: f64::NAN,
        ..FluxParams::default()
    };
    let velocity = |_: [f64; 2]| [0.0; 2];
    let boundaries = velocity_boundaries(&mesh, &velocity);
    let calls = Cell::new(0usize);
    let counted = |_: usize, _: [f64; 2]| {
        calls.set(calls.get() + 1);
        0.1
    };
    assert!(matches!(
        system.assemble_stokes_mixed_variable_viscosity(
            params,
            &counted,
            &|_| [0.0; 2],
            &boundaries[1..]
        ),
        Err(StokesBoundaryError::MissingEdge { .. })
    ));
    assert_eq!(
        calls.get(),
        0,
        "boundary admission precedes constitutive queries"
    );
    for bad in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        calls.set(0);
        let invalid = |_: usize, _: [f64; 2]| {
            calls.set(calls.get() + 1);
            bad
        };
        let result = system.assemble_stokes_mixed_variable_viscosity(
            params,
            &invalid,
            &|_| [0.0; 2],
            &boundaries,
        );
        assert!(
            matches!(result, Err(StokesBoundaryError::InvalidViscosity { cell: 0, point, value })
            if point.iter().all(|x| x.is_finite()) && value.to_bits() == bad.to_bits())
        );
        assert_eq!(
            calls.get(),
            1,
            "no constitutive queries after the first refusal"
        );
    }
    // A source can admit every interior point yet reject its high-side
    // interface trace. That actual one-sided refusal must remain visible.
    let restricted = |cell: usize, point: [f64; 2]| {
        let y = mesh.tris[cell]
            .iter()
            .map(|&v| mesh.verts[v][1])
            .sum::<f64>()
            / 3.0;
        if y > 0.5 && (point[1] - 0.5).abs() < 1e-14 {
            -1.0
        } else {
            0.1
        }
    };
    assert!(matches!(
        system.assemble_stokes_mixed_variable_viscosity(params, &restricted, &|_| [0.0; 2], &boundaries),
        Err(StokesBoundaryError::InvalidViscosity { cell, point, value })
            if mesh.tris[cell].iter().map(|&v| mesh.verts[v][1]).sum::<f64>() / 3.0 > 0.5
                && (point[1] - 0.5).abs() < 1e-14 && value == -1.0
    ));
}
